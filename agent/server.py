"""
HTTP API and web UI for the agent.

    uvicorn agent.server:app --host 127.0.0.1 --port 8000

GET  /              chat UI
POST /chat          one-shot JSON reply (risky actions are declined)
POST /chat/stream   server-sent events: tool calls live, approval requests, final answer
POST /approvals/ID  approve or decline a pending action from the UI
GET  /health        Ollama reachability, selected model, working folder
GET  /docs          interactive API docs

Prometheus metrics are served on METRICS_ADDR:METRICS_PORT (default 127.0.0.1:8001)
and also at /metrics on the API port.
"""
import hmac
import json
import queue
import secrets
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import ollama
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response,
                               StreamingResponse)
from prometheus_client import make_asgi_app, start_http_server
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import audit, config, metrics, policy, tools
from .core import NoModelError, pick_model, run_agent

STATIC = Path(__file__).parent / "static"
OLLAMA_DOWN = "Cannot reach Ollama. Is it running? (systemctl status ollama)"


class Session:
    def __init__(self):
        self.messages = [{"role": "system", "content": config.SYSTEM_PROMPT}]
        self.lock = threading.Lock()


class SessionStore:
    """In-memory sessions with LRU eviction."""

    def __init__(self, limit: int):
        self.limit = limit
        self._items: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: Optional[str]):
        with self._lock:
            sid = session_id or uuid.uuid4().hex[:12]
            if sid in self._items:
                self._items.move_to_end(sid)
            else:
                self._items[sid] = Session()
                while len(self._items) > self.limit:
                    self._items.popitem(last=False)
            return sid, self._items[sid]

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._items.pop(session_id, None) is not None

    def __len__(self):
        return len(self._items)


store = SessionStore(config.MAX_SESSIONS)
metrics.AGENT_SESSIONS.set_function(lambda: len(store))
pending: dict = {}  # approval id -> {"event": threading.Event, "approved": bool}


@asynccontextmanager
async def lifespan(_app):
    policy.check_config()  # raises ConfigError (and aborts startup) for an unsafe configuration
    for warning in policy.startup_warnings():
        print(f"[security] {warning}")
    print(f"[security] open the UI with this link (it contains your access token): "
          f"{config.PUBLIC_URL}/?token={config.AUTH_TOKEN}")
    try:
        start_http_server(config.METRICS_PORT, addr=config.METRICS_ADDR)
        print(f"[metrics] serving on http://{config.METRICS_ADDR}:{config.METRICS_PORT}/metrics")
    except OSError as e:
        print(f"[metrics] could not bind {config.METRICS_ADDR}:{config.METRICS_PORT}: {e}")
    yield


app = FastAPI(title="Local Ollama Agent", lifespan=lifespan)
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
PUBLIC_PATHS = ("/", "/favicon.ico")  # "/" decides for itself: it shows a locked page without the token
LOCKED_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Local agent (locked)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<body style="font:16px/1.6 system-ui,sans-serif;max-width:34rem;margin:12vh auto;padding:0 1rem">
<h1 style="font-size:1.4rem">This agent is locked</h1>
<p>Open the link printed in the terminal where the server was started. It ends in <code>/?token=&hellip;</code>
and signs this browser in. Without it, the page and the API refuse to talk to you.</p></body></html>"""
INDEX_CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
             "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _authorized(request: Request) -> bool:
    supplied = ""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        supplied = header[7:].strip()
    supplied = supplied or request.cookies.get("agent_token", "")
    return bool(supplied) and hmac.compare_digest(supplied.encode(), config.AUTH_TOKEN.encode())


@app.middleware("http")
async def guard(request: Request, call_next):
    """Layers, outermost first: Host check (TrustedHost) -> Origin check -> token -> route."""
    origin = request.headers.get("origin")
    if origin and request.method not in SAFE_METHODS and urlparse(origin).hostname not in config.ALLOWED_HOSTS:
        return JSONResponse({"detail": "cross-origin request blocked"}, status_code=403)
    if request.url.path not in PUBLIC_PATHS and not _authorized(request):
        return JSONResponse({"detail": "unauthorized: open the link printed by the server (it ends in /?token=...) "
                                       "or send an Authorization: Bearer header"}, status_code=401)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"  # nobody can frame the UI and trick you into clicking Approve
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# Added last, so it is the outermost layer and rejects foreign Host headers (DNS rebinding) first.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.ALLOWED_HOSTS)


app.mount("/metrics", make_asgi_app())


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class ToolCallInfo(BaseModel):
    name: str
    arguments: dict
    status: str
    duration_ms: int
    output: str = ""


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    status: str
    model: str
    steps: int
    input_tokens: int
    output_tokens: int
    duration_s: float
    tool_calls: list[ToolCallInfo]


class ApprovalDecision(BaseModel):
    approve: bool


def _resolve_model() -> str:
    try:
        return pick_model()
    except NoModelError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ConnectionError:
        raise HTTPException(status_code=503, detail=OLLAMA_DOWN)


def _to_response(session_id: str, result) -> ChatResponse:
    return ChatResponse(
        session_id=session_id, reply=result.reply, status=result.status, model=result.model,
        steps=result.steps, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        duration_s=round(result.duration_s, 3),
        tool_calls=[ToolCallInfo(**vars(t)) for t in result.tool_calls],
    )


@app.get("/", include_in_schema=False)
def index(request: Request, token: Optional[str] = None):
    if token is not None:  # login: exchange the one-time link for an HttpOnly cookie, then drop it from the URL
        if hmac.compare_digest(token.encode(), config.AUTH_TOKEN.encode()):
            response = RedirectResponse("/", status_code=303)
            response.set_cookie("agent_token", config.AUTH_TOKEN, httponly=True, samesite="strict", path="/")
            return response
        return HTMLResponse(LOCKED_PAGE, status_code=401)
    if not _authorized(request):
        return HTMLResponse(LOCKED_PAGE, status_code=401)
    return FileResponse(STATIC / "index.html",
                        headers={"Cache-Control": "no-store", "Content-Security-Policy": INDEX_CSP})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    up = metrics.ollama_is_up()
    model = None
    if up:
        try:
            model = pick_model()
        except NoModelError:
            pass
    return {"status": "ok" if up and model else "degraded", "ollama": up, "model": model,
            "workdir": str(config.WORKDIR), "mode": config.MODE}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    model = _resolve_model()
    session_id, session = store.get(req.session_id)
    with session.lock:  # one run at a time per session
        try:
            result = run_agent(session.messages, req.message, model)
        except ConnectionError:
            raise HTTPException(status_code=503, detail=OLLAMA_DOWN)
        except ollama.ResponseError as e:
            raise HTTPException(status_code=502, detail=e.error)
    return _to_response(session_id, result)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Run the agent in a worker thread and stream what happens as server-sent events."""
    model = _resolve_model()
    session_id, session = store.get(req.session_id)
    events: "queue.Queue" = queue.Queue()

    def confirm(message: str) -> bool:
        approval_id = secrets.token_urlsafe(12)
        entry = {"event": threading.Event(), "approved": False}
        pending[approval_id] = entry
        events.put(("approval", {"id": approval_id, "message": message, "timeout": config.APPROVAL_TIMEOUT}))
        answered = entry["event"].wait(config.APPROVAL_TIMEOUT)
        pending.pop(approval_id, None)
        return answered and entry["approved"]

    def worker():
        tools.set_confirmer(confirm)  # scoped to this thread
        try:
            with session.lock:
                result = run_agent(session.messages, req.message, model,
                                   on_tool=lambda t: events.put(("tool", vars(t))))
            events.put(("done", _to_response(session_id, result).model_dump()))
        except ConnectionError:
            events.put(("error", {"detail": OLLAMA_DOWN}))
        except ollama.ResponseError as e:
            events.put(("error", {"detail": e.error}))
        except Exception as e:  # never leave the stream hanging
            events.put(("error", {"detail": f"{type(e).__name__}: {e}"}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        yield _sse("session", {"session_id": session_id})
        while (item := events.get()) is not None:
            yield _sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/approvals/{approval_id}")
def decide(approval_id: str, decision: ApprovalDecision):
    entry = pending.get(approval_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="no such pending approval (it may have expired)")
    entry["approved"] = decision.approve
    entry["event"].set()
    return {"ok": True}


@app.get("/audit")
def get_audit(limit: int = 50):
    """The most recent tool calls: what ran, what was blocked, and what you approved."""
    return audit.tail(min(max(limit, 1), 500))


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    if not store.delete(session_id):
        raise HTTPException(status_code=404, detail="unknown session")
    return {"deleted": session_id}
