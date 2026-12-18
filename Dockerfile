# The agent (API + web UI + metrics server). Build: docker compose --profile agent build
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

# ps, free and ip are what the agent's read-only commands use; the slim image doesn't ship them.
RUN apt-get update \
 && apt-get install -y --no-install-recommends procps iproute2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY agent ./agent
COPY deploy/healthcheck.py ./healthcheck.py

# Unprivileged user. /workspace is the only folder the file tools can see; /audit holds the audit log.
RUN useradd --uid 10001 --no-create-home agent \
 && mkdir /workspace /audit && chown agent /workspace /audit
USER agent
WORKDIR /workspace

# HOME is set explicitly because compose runs this as your own UID, which has no passwd entry
# here, and the startup safety check needs a home directory to compare the working folder against.
# Defaults assume host networking (see docker-compose.yml): Ollama and Prometheus are on localhost.
ENV HOME=/tmp \
    AGENT_WORKDIR=/workspace \
    AGENT_AUDIT_LOG=/audit/audit.jsonl \
    AGENT_KNOWLEDGE_DIR=/knowledge \
    OLLAMA_HOST=http://127.0.0.1:11434 \
    PROMETHEUS_URL=http://127.0.0.1:9090 \
    AGENT_BIND=127.0.0.1

EXPOSE 8000 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "/app/healthcheck.py"]

CMD ["sh", "-c", "exec uvicorn agent.server:app --host ${AGENT_BIND} --port 8000"]
