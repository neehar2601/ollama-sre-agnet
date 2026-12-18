"""Container healthcheck: exit 0 if the API answers at all.

A 401 counts as healthy: it proves the server is up and enforcing its access token. Ollama's own
status is exported as the agent_ollama_up metric, so it is deliberately not part of this check.
"""
import sys
import urllib.error
import urllib.request

try:
    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=4)
except urllib.error.HTTPError as e:
    sys.exit(0 if e.code == 401 else 1)
except Exception:
    sys.exit(1)
