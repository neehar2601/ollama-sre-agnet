"""Tests for the web UI backend: static page, SSE streaming, approvals, localhost protection."""
import json
import threading
import time

import ollama
import pytest
from fastapi.testclient import TestClient

from agent import config, server, tools
from conftest import authed_client

TC, TCF = ollama.Message.ToolCall, ollama.Message.ToolCall.Function


def reply(content="", calls=None):
    return ollama.ChatResponse(
        model="gemma4:latest",
        message=ollama.Message(role="assistant", content=content,
                               tool_calls=[TC(function=TCF(name=n, arguments=a)) for n, a in calls] if calls else None),
        prompt_eval_count=10, eval_count=5, eval_duration=int(1e9))


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((name, data))
    return events


@pytest.fixture
def client():
    return authed_client()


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
    monkeypatch.setattr(config, "WORKDIR", config.WORKDIR)
    tools.set_confirmer(None)
    return queue


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "<title>Local agent</title>" in r.text and "/chat/stream" in r.text


def test_foreign_host_and_origin_are_rejected(client, script):
    assert authed_client(base_url="http://evil.example").get("/health").status_code == 400
    r = client.post("/chat", json={"message": "hi"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    script.append(reply("ok"))
    r = client.post("/chat", json={"message": "hi"}, headers={"origin": "http://127.0.0.1:8000"})
    assert r.status_code == 200


def test_stream_plain_answer(client, script):
    script.append(reply("hello"))
    r = client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e[0] for e in events] == ["session", "done"]
    done = events[-1][1]
    assert done["reply"] == "hello" and done["session_id"] == events[0][1]["session_id"]
    assert done["input_tokens"] == 10 and done["output_tokens"] == 5


def test_stream_reports_tools_with_output(client, script):
    script += [reply(calls=[("calculator", {"expression": "6*7"})]), reply("42")]
    events = parse_sse(client.post("/chat/stream", json={"message": "x"}).text)
    assert [e[0] for e in events] == ["session", "tool", "done"]
    assert events[1][1]["name"] == "calculator" and events[1][1]["output"] == "42"
    assert events[2][1]["tool_calls"][0]["output"] == "42"


def test_unapproved_action_times_out_as_declined(client, script, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WORKDIR", tmp_path.resolve())
    monkeypatch.setattr(config, "APPROVAL_TIMEOUT", 0.2)
    script += [reply(calls=[("write_file", {"path": "a.txt", "content": "x"})]), reply("could not write")]
    events = parse_sse(client.post("/chat/stream", json={"message": "write"}).text)
    names = [e[0] for e in events]
    assert names == ["session", "approval", "tool", "done"]
    assert events[2][1]["status"] == "declined" and not (tmp_path / "a.txt").exists()
    assert not server.pending  # nothing left behind


def approve_when_pending(decision):
    def run():
        for _ in range(200):
            if server.pending:
                aid = next(iter(server.pending))
                authed_client().post(
                    f"/approvals/{aid}", json={"approve": decision})
                return
            time.sleep(0.02)
    t = threading.Thread(target=run)
    t.start()
    return t


@pytest.mark.parametrize("decision", [True, False])
def test_approval_flow(client, script, monkeypatch, tmp_path, decision):
    monkeypatch.setattr(config, "WORKDIR", tmp_path.resolve())
    script += [reply(calls=[("write_file", {"path": "a.txt", "content": "x"})]), reply("done")]
    helper = approve_when_pending(decision)
    events = parse_sse(client.post("/chat/stream", json={"message": "write"}).text)
    helper.join()
    tool = next(d for n, d in events if n == "tool")
    assert tool["status"] == ("ok" if decision else "declined")
    assert (tmp_path / "a.txt").exists() is decision


def test_unknown_approval_is_404(client):
    assert client.post("/approvals/nope", json={"approve": True}).status_code == 404


def test_stream_errors_are_events_not_hangs(client, script):
    script.append(ConnectionError("down"))
    events = parse_sse(client.post("/chat/stream", json={"message": "x"}).text)
    assert events[-1][0] == "error" and "Ollama" in events[-1][1]["detail"]
    script.append(ollama.ResponseError("model does not support tools", 400))
    events = parse_sse(client.post("/chat/stream", json={"message": "x"}).text)
    assert events[-1] == ("error", {"detail": "model does not support tools"})
