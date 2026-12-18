"""Append-only audit trail of every tool call: what, when, and who allowed it."""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from . import config

_lock = threading.Lock()
_REDACTIONS = [
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)(password|passwd|pwd|token|secret|api[_-]?key|access[_-]?key|authorization|bearer)(\s*[=:]\s*|\s+)([^\s'\"]+)"),
     r"\1\2[REDACTED]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(-----END [A-Z ]*PRIVATE KEY-----|$)"), "[REDACTED_PRIVATE_KEY]"),
]


def redact(text: str) -> str:
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def _clean_args(tool: str, args: dict) -> dict:
    out = {}
    for key, value in (args or {}).items():
        text = str(value)
        if tool == "write_file" and key == "content":  # never keep file contents, only a fingerprint
            out[key] = f"<{len(text)} chars, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}>"
        else:
            out[key] = redact(text)[:500]
    return out


def record(tool: str, args: dict, status: str, duration_ms: int, approval, reason: str = ""):
    """approval is 'granted', 'declined' or None (no approval was needed or asked)."""
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": tool, "arguments": _clean_args(tool, args),
             "status": status, "approval": approval, "duration_ms": duration_ms, "mode": config.MODE}
    if reason:
        entry["detail"] = redact(reason)[:300]
    try:
        path = Path(config.AUDIT_LOG)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _lock:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # auditing must never break the agent, but a missing log is visible in `ls`


def tail(limit: int = 50) -> list:
    try:
        with open(config.AUDIT_LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512_000))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out
