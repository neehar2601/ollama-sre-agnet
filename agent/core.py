"""The agent loop: call the model, run the tools it asks for, repeat until it answers."""
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import ollama

from . import audit, config, metrics
from . import tools as toolkit
from .tools import TOOL_MAP, TOOLS, ToolDeclined, ToolDenied, ToolError


class NoModelError(RuntimeError):
    pass


_model_cache: Optional[str] = None


def pick_model() -> str:
    """OLLAMA_MODEL if set, else the first installed model that supports tool calling."""
    global _model_cache
    if config.MODEL:
        return config.MODEL
    if _model_cache:
        return _model_cache
    installed = [m.model for m in ollama.list().models if m.model]
    if not installed:
        raise NoModelError("No Ollama models installed. Run: ollama pull gemma4")

    def capabilities(name):
        try:
            return set(getattr(ollama.show(name), "capabilities", None) or [])
        except Exception:
            return set()

    for name in installed:
        caps = capabilities(name)
        if "tools" in caps and "embedding" not in caps:
            _model_cache = name
            return name
    # Older Ollama servers don't report capabilities: fall back to the first non-embedding model.
    _model_cache = next((n for n in installed if "embed" not in n), installed[0])
    return _model_cache


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    status: str  # ok | error | declined | denied | unknown
    duration_ms: int
    output: str = ""


@dataclass
class RunResult:
    reply: str
    status: str  # success | max_steps | error
    model: str
    steps: int
    input_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0
    tool_calls: list = field(default_factory=list)


@metrics.instrument
def llm_chat(*, model, messages, tools):
    options = {"num_ctx": config.NUM_CTX} if config.NUM_CTX > 0 else None
    return ollama.chat(model=model, messages=messages, tools=tools, options=options)


def _role(message):
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def trim_history(messages: list, limit: int):
    """Drop the oldest turns but keep the system prompt, restarting at a user message
    so a tool result is never separated from the call that produced it."""
    if len(messages) <= limit:
        return
    idx = 1 + (len(messages) - limit)
    while idx < len(messages) and _role(messages[idx]) != "user":
        idx += 1
    del messages[1:idx]


def _wrap_untrusted(name: str, output: str) -> str:
    """Mark tool output as data so the model is less likely to obey instructions hidden in it."""
    safe = output.replace("</tool_output", "<\\/tool_output")
    return f'<tool_output name="{name}" trust="untrusted">\n{safe}\n</tool_output>'


def _run_tool(name: str, args: dict):
    fn = TOOL_MAP.get(name)
    label = name if fn else "unknown"  # keep metric label cardinality bounded
    start = time.perf_counter()
    info = toolkit.start_call()
    if fn is None:
        status, output = "unknown", f"Error: unknown tool {name!r}"
    else:
        try:
            status, output = "ok", str(fn(**args))
        except ToolDenied as e:
            status = "denied"
            output = (f"Blocked by the security policy: {e}. This cannot be approved. Tell the user what you "
                      "wanted to do and why it was blocked; do not try to work around it.")
        except ToolDeclined as e:
            status, output = "declined", f"Declined: {e}"
        except ToolError as e:
            status, output = "error", f"Error: {e}"
        except TypeError as e:  # the model passed wrong arguments
            status, output = "error", f"Error: bad arguments: {e}"
        except Exception as e:
            status, output = "error", f"Error: {type(e).__name__}: {e}"
    elapsed = time.perf_counter() - start
    metrics.TOOL_CALLS.labels(label, status).inc()
    metrics.TOOL_LATENCY.labels(label).observe(elapsed)
    approval = None if not info["asked"] else ("granted" if info["approved"] else "declined")
    audit.record(label, args, status, int(elapsed * 1000), approval,
                 reason=output if status in ("denied", "declined", "error", "unknown") else "")
    record = ToolCallRecord(name, args, status, int(elapsed * 1000), output[:2000])
    return record, output[:4000]


def run_agent(messages: list, user_input: str, model: str,
              on_tool: Optional[Callable[[ToolCallRecord], None]] = None) -> RunResult:
    """Run one user turn. `messages` is the session history and is updated in place."""
    trim_history(messages, config.MAX_MESSAGES)
    toolkit.begin_run()
    messages.append({"role": "user", "content": user_input})

    result = RunResult(reply="", status="error", model=model, steps=0)
    start = time.perf_counter()
    metrics.AGENT_ACTIVE.inc()
    outcome = "error"  # stays "error" if an exception propagates
    try:
        for _ in range(config.MAX_STEPS):
            result.steps += 1
            response = llm_chat(model=model, messages=messages, tools=TOOLS)
            result.model = metrics.detect_model(response, model)
            usage = metrics.detect_usage(response)
            if usage:
                result.input_tokens += usage[0]
                result.output_tokens += usage[1]

            message = response.message
            messages.append(message)
            if not message.tool_calls:
                result.reply = message.content or ""
                outcome = "success"
                break

            for call in message.tool_calls:
                name = call.function.name
                record, output = _run_tool(name, dict(call.function.arguments or {}))
                result.tool_calls.append(record)
                if on_tool:
                    on_tool(record)
                messages.append({"role": "tool", "tool_name": name, "content": _wrap_untrusted(name, output)})
        else:
            outcome = "max_steps"
            result.reply = "(stopped: reached the maximum number of tool-calling steps)"
    finally:
        result.duration_s = time.perf_counter() - start
        metrics.AGENT_ACTIVE.dec()
        metrics.AGENT_RUNS.labels(outcome).inc()
        metrics.AGENT_RUN_LATENCY.observe(result.duration_s)
        metrics.AGENT_STEPS.observe(result.steps)
    result.status = outcome
    return result
