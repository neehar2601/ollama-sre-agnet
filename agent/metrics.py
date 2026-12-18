"""
Prometheus metrics for the agent: LLM calls, agent runs and tool calls.

Model name and token usage are auto-detected from the response object, so
nothing is hardcoded. Supported shapes (objects or plain dicts):

  OpenAI-compatible : usage.prompt_tokens / completion_tokens, model
  Anthropic         : usage.input_tokens / output_tokens, model
  Ollama            : prompt_eval_count / eval_count / eval_duration, model
  Google Gemini     : usage_metadata.prompt_token_count / candidates_token_count
"""
import functools
import time

import ollama
from prometheus_client import Counter, Gauge, Histogram

# --- LLM level ---------------------------------------------------------------
LLM_REQUESTS = Counter("llm_requests_total", "LLM calls", ["model", "status"])
LLM_TOKENS = Counter("llm_tokens_total", "Tokens consumed", ["model", "type"])  # type=input|output
LLM_LATENCY = Histogram(
    "llm_request_duration_seconds", "LLM call latency", ["model"],
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300),
)
LLM_SPEED = Histogram(
    "llm_generation_tokens_per_second", "Output tokens/second as reported by Ollama", ["model"],
    buckets=(1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200),
)
LLM_USAGE_MISSING = Counter(
    "llm_usage_missing_total", "Responses with no recognizable token usage", ["model"]
)

# --- Agent level -------------------------------------------------------------
AGENT_RUNS = Counter("agent_runs_total", "Agent runs by outcome", ["status"])  # success|max_steps|error
AGENT_RUN_LATENCY = Histogram(
    "agent_run_duration_seconds", "End-to-end agent run time",
    buckets=(1, 2, 5, 10, 30, 60, 120, 300, 600),
)
AGENT_STEPS = Histogram(
    "agent_steps_per_run", "LLM round-trips per agent run",
    buckets=(1, 2, 3, 4, 5, 6, 8, 10, 15),
)
AGENT_ACTIVE = Gauge("agent_active_runs", "Agent runs currently in progress")
AGENT_SESSIONS = Gauge("agent_sessions", "Chat sessions held in memory")

TOOL_CALLS = Counter("agent_tool_calls_total", "Tool calls", ["tool", "status"])  # ok|error|declined|unknown
TOOL_LATENCY = Histogram(
    "agent_tool_duration_seconds", "Tool execution time", ["tool"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30),
)

# --- Ollama health, evaluated at scrape time ----------------------------------
OLLAMA_UP = Gauge("agent_ollama_up", "1 if the Ollama server responds, else 0")
_probe = ollama.Client(timeout=2)


def ollama_is_up() -> bool:
    try:
        _probe.list()
        return True
    except Exception:
        return False


OLLAMA_UP.set_function(lambda: 1.0 if ollama_is_up() else 0.0)

# --- Response inspection -------------------------------------------------------
# (input path, output path); the first shape that matches wins.
USAGE_SHAPES = [
    (("usage", "prompt_tokens"), ("usage", "completion_tokens")),
    (("usage", "input_tokens"), ("usage", "output_tokens")),
    (("prompt_eval_count",), ("eval_count",)),
    (("usage_metadata", "prompt_token_count"), ("usage_metadata", "candidates_token_count")),
]
MODEL_PATHS = [("model",), ("model_version",), ("modelVersion",)]


def _get(obj, path):
    for key in path:
        if obj is None:
            return None
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


def detect_model(response, fallback="unknown"):
    for path in MODEL_PATHS:
        value = _get(response, path)
        if isinstance(value, str) and value:
            return value.removeprefix("models/")
    return fallback


def detect_usage(response):
    """(input_tokens, output_tokens), or None if the response shape isn't recognized."""
    for in_path, out_path in USAGE_SHAPES:
        tin, tout = _get(response, in_path), _get(response, out_path)
        if isinstance(tin, int) or isinstance(tout, int):
            return tin or 0, tout or 0
    return None


def detect_speed(response):
    """Output tokens/second from Ollama's eval_count and eval_duration (nanoseconds)."""
    count, duration = _get(response, ("eval_count",)), _get(response, ("eval_duration",))
    if isinstance(count, int) and isinstance(duration, int) and count > 0 and duration > 0:
        return count / (duration / 1e9)
    return None


def record(response, fallback_model="unknown"):
    """Record token metrics for one response. Returns (model, usage_or_None)."""
    model = detect_model(response, fallback_model)
    usage = detect_usage(response)
    if usage is None:
        LLM_USAGE_MISSING.labels(model).inc()
        return model, None
    LLM_TOKENS.labels(model, "input").inc(usage[0])
    LLM_TOKENS.labels(model, "output").inc(usage[1])
    speed = detect_speed(response)
    if speed:
        LLM_SPEED.labels(model).observe(speed)
    return model, usage


def instrument(fn=None, *, model=None):
    """Decorator for a function that returns a raw LLM response object.

    Times the call, counts success/error and records tokens. `model` (or a
    `model=` keyword argument) is only a fallback label for failed calls.
    """
    def wrap(f):
        @functools.wraps(f)
        def inner(*args, **kwargs):
            label = model or kwargs.get("model") or "unknown"
            start = time.perf_counter()
            try:
                response = f(*args, **kwargs)
            except Exception:
                LLM_REQUESTS.labels(label, "error").inc()
                raise
            resolved, _ = record(response, label)
            LLM_LATENCY.labels(resolved).observe(time.perf_counter() - start)
            LLM_REQUESTS.labels(resolved, "success").inc()
            return response
        return inner
    return wrap(fn) if fn else wrap
