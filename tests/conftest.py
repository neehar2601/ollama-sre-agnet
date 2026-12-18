import pytest
from fastapi.testclient import TestClient

from agent import config

TOKEN = "test-token-0123456789abcdef"


@pytest.fixture(autouse=True)
def security_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_TOKEN", TOKEN)
    monkeypatch.setattr(config, "MODE", "ask")
    monkeypatch.setattr(config, "AUDIT_LOG", str(tmp_path / "audit.jsonl"))


def authed_client(base_url="http://localhost", **kwargs):
    from agent import server
    return TestClient(server.app, base_url=base_url, headers={"Authorization": f"Bearer {TOKEN}"}, **kwargs)
