"""Offline tests: Ollama is replaced by a scripted fake, so no model or server is needed."""
import ollama
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from agent import config, core, metrics, server, tools
from conftest import authed_client

TC = ollama.Message.ToolCall
TCF = ollama.Message.ToolCall.Function


def reply(content="", calls=None, model="gemma4:latest", pin=10, pout=5):
    tool_calls = [TC(function=TCF(name=n, arguments=a)) for n, a in (calls or [])] or None
    return ollama.ChatResponse(
        model=model,
        message=ollama.Message(role="assistant", content=content, tool_calls=tool_calls),
        prompt_eval_count=pin, eval_count=pout, eval_duration=int(1e9),
    )


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def script(monkeypatch):
    queue = []

    def fake_chat(**kwargs):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(ollama, "chat", fake_chat)
    monkeypatch.setattr(config, "MODEL", "gemma4:latest")
    return queue


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKDIR", tmp_path.resolve())
    tools.set_confirmer(None)
    yield tmp_path
    tools.set_confirmer(None)


# ---- tools ---------------------------------------------------------------
def test_calculator():
    assert tools.calculator("2 + 2 * 3") == "8"
    for bad in ("__import__('os')", "9**9**9", "1/0"):
        with pytest.raises(tools.ToolError):
            tools.calculator(bad)


def test_path_confinement(workdir):
    (workdir / "a.txt").write_text("hello")
    assert tools.read_file("a.txt") == "hello"
    for bad in ("../x", "/etc/passwd"):
        with pytest.raises(tools.ToolError):
            tools.read_file(bad)


def test_command_gating():
    tools.run_command("ls")  # read-only commands run without approval
    for risky in ("rm -rf x", "ls; whoami", "kubectl get secrets", "cat /etc/hostname"):
        with pytest.raises(tools.ToolDeclined):
            tools.run_command(risky)
    tools.set_confirmer(lambda msg: True)
    assert tools.run_command("echo hi") == "hi"
    tools.set_confirmer(lambda msg: False)
    with pytest.raises(tools.ToolDeclined):
        tools.write_file("x.txt", "data")


def test_write_requires_approval(workdir):
    tools.set_confirmer(lambda msg: True)
    tools.write_file("sub/x.txt", "data")
    assert (workdir / "sub" / "x.txt").read_text() == "data"


def test_tool_schemas_build():
    from ollama._utils import convert_function_to_tool
    for fn in tools.TOOLS:
        schema = convert_function_to_tool(fn)
        assert schema.function.name == fn.__name__ and schema.function.description


# ---- metrics detection -----------------------------------------------------
def test_usage_shapes():
    from types import SimpleNamespace as NS
    cases = [
        (NS(model="gpt-4o", usage=NS(prompt_tokens=1, completion_tokens=2)), "gpt-4o", (1, 2)),
        ({"model": "claude-x", "usage": {"input_tokens": 3, "output_tokens": 4}}, "claude-x", (3, 4)),
        (NS(model="gemma4", prompt_eval_count=5, eval_count=6), "gemma4", (5, 6)),
        (NS(model_version="models/gemini", usage_metadata=NS(prompt_token_count=7, candidates_token_count=8)),
         "gemini", (7, 8)),
    ]
    for response, model, usage in cases:
        assert metrics.detect_model(response) == model
        assert metrics.detect_usage(response) == usage
    assert metrics.detect_usage({"nothing": 1}) is None


# ---- agent loop -------------------------------------------------------------
def test_agent_uses_tool_then_answers(script):
    script += [reply(calls=[("calculator", {"expression": "6*7"})]), reply("The answer is 42.")]
    before = sample("agent_tool_calls_total", tool="calculator", status="ok")
    tokens_before = sample("llm_tokens_total", model="gemma4:latest", type="input")
    messages = [{"role": "system", "content": "s"}]

    result = core.run_agent(messages, "what is 6*7?", "gemma4:latest")

    assert result.status == "success" and result.reply == "The answer is 42."
    assert result.steps == 2
    assert (result.input_tokens, result.output_tokens) == (20, 10)
    assert result.tool_calls[0].status == "ok"
    assert "42" in messages[-2]["content"] and "untrusted" in messages[-2]["content"]  # fed back, marked as data
    assert sample("agent_tool_calls_total", tool="calculator", status="ok") == before + 1
    assert sample("llm_tokens_total", model="gemma4:latest", type="input") == tokens_before + 20


def test_unknown_tool_and_bad_args(script):
    script += [reply(calls=[("nope", {}), ("calculator", {"wrong": 1})]), reply("ok")]
    result = core.run_agent([{"role": "system", "content": "s"}], "x", "gemma4:latest")
    assert [t.status for t in result.tool_calls] == ["unknown", "error"]
    assert sample("agent_tool_calls_total", tool="unknown", status="unknown") >= 1


def test_max_steps(script, monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 3)
    script += [reply(calls=[("get_current_time", {})]) for _ in range(3)]
    result = core.run_agent([{"role": "system", "content": "s"}], "loop", "gemma4:latest")
    assert result.status == "max_steps" and result.steps == 3


def test_error_is_counted_and_raised(script):
    script.append(ConnectionError("down"))
    before = sample("agent_runs_total", status="error")
    with pytest.raises(ConnectionError):
        core.run_agent([{"role": "system", "content": "s"}], "x", "gemma4:latest")
    assert sample("agent_runs_total", status="error") == before + 1
    assert sample("agent_active_runs") == 0


def test_trim_history_keeps_turns_intact():
    msgs = [{"role": "system", "content": "s"}]
    for i in range(10):
        msgs += [{"role": "user", "content": str(i)},
                 {"role": "assistant", "content": "a"},
                 {"role": "tool", "content": "t"}]
    core.trim_history(msgs, 10)
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and len(msgs) <= 10


# ---- HTTP API -----------------------------------------------------------------
def test_chat_endpoint_and_sessions(script):
    client = authed_client()
    script += [reply("hello"), reply("again")]
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "hello" and body["model"] == "gemma4:latest"
    assert body["input_tokens"] == 10 and body["output_tokens"] == 5
    sid = body["session_id"]

    r2 = client.post("/chat", json={"message": "more", "session_id": sid})
    assert r2.json()["session_id"] == sid
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.delete(f"/sessions/{sid}").status_code == 404


def test_chat_validation_and_errors(script):
    client = authed_client()
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x", "session_id": "bad id!"}).status_code == 422
    script.append(ConnectionError("refused"))
    assert client.post("/chat", json={"message": "x"}).status_code == 503
    script.append(ollama.ResponseError("model not found", 404))
    assert client.post("/chat", json={"message": "x"}).status_code == 502


def test_health_and_metrics_endpoint(script, monkeypatch):
    monkeypatch.setattr(metrics, "ollama_is_up", lambda: True)
    client = authed_client()
    assert client.get("/health").json() == {"status": "ok", "ollama": True, "model": "gemma4:latest",
                                            "workdir": str(config.WORKDIR), "mode": "ask"}
    assert "llm_tokens_total" in client.get("/metrics/").text
