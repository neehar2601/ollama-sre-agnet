# Local Ollama Agent + Monitoring

A tool-using AI agent that runs on your own Ollama models, with Prometheus and Grafana
dashboards for token usage, latency, tool calls, errors and host load.

```
browser / curl ──► FastAPI  (127.0.0.1:8000)  ──► agent loop ──► Ollama (127.0.0.1:11434)
                  │                              │
                  │                              └─► tools: files, safe commands, PromQL
                  └─ metrics (127.0.0.1:8001) ◄── Prometheus (:9090) ──► Grafana (:3000)
                                                       ▲
                                                node-exporter (:9100)
```

The agent runs on the host (its tools need to see your files and commands). Prometheus,
Grafana and node-exporter run in Docker on the host network, and every port is bound to
127.0.0.1 only.

## Quick start

```bash
# 1. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. A model that supports tool calling
ollama pull gemma4            # or: ollama pull gpt-oss:20b

# 3. Monitoring stack
docker compose up -d

# 4a. Web UI + API server. It prints a login link containing your access token: open that link
uvicorn agent.server:app --host 127.0.0.1 --port 8000
# 4b. or terminal chat (can ask you to approve writes / risky commands)
python -m agent.cli
```

Open Grafana at http://127.0.0.1:3000 (login `admin` / `admin`, or set `GRAFANA_PASSWORD`
before `docker compose up`). The dashboard is under **Local LLM Agent**.
Interactive API docs: http://127.0.0.1:8000/docs

## Web UI

Open http://127.0.0.1:8000 once the server is running.

- **Live tool trace:** each tool call appears as it finishes. Click one to see its arguments and its result.
- **Approvals in the page:** a write or a non-read-only command shows an *Approval needed* card with
  **Decline** (focused by default) and **Approve**. If you do nothing it is declined after
  `AGENT_APPROVAL_TIMEOUT` seconds (default 120).
- **Where the time went:** under each answer a bar splits the run into model time and tool time.
- **Header:** the detected model and Ollama status, tokens used in this chat, and links to Grafana and the API docs.
- **New chat** drops the server-side session. The conversation survives a page refresh (kept in
  `sessionStorage`) but not a server restart.

## Containerize a project (local folder or GitHub repo)

Ask in the UI, for example:

- *"Detect the tech stack of the project in the working folder and write a Dockerfile for it."*
- *"Containerize https://github.com/docker/awesome-compose/tree/master/flask"*

What happens: `fetch_github_repo` (GitHub only; asks for approval) downloads the repo into
`<working folder>/.agent-repos/`, `analyze_project` detects the stack, and `create_dockerfile` writes a multi-stage
`Dockerfile` and `.dockerignore` next to the code (each write asks for approval), lints the result and lists its
assumptions and the build and run commands. An existing Dockerfile is never replaced: the new one goes to
`Dockerfile.generated`. A repo you already downloaded is reused, because a re-download would delete files generated
inside it (`refresh=true` replaces it, and the approval says so).

- **Local folders:** the agent can only see `AGENT_WORKDIR` (default: where you started it). Start it in the folder that
  contains your projects, e.g. `cd ~/projects && uvicorn agent.server:app ...`, or point `AGENT_WORKDIR` at it.
- **Detection:** reads manifests and entry points only (package.json, requirements.txt, pyproject.toml, go.mod, pom.xml,
  build.gradle...), never `.env` or anything the security policy marks sensitive, and executes nothing. An existing
  Dockerfile's `EXPOSE` port is trusted; a guessed port is called out in the notes.
- **Stacks with a template:** Python (pip, poetry; Django, Flask, FastAPI, Streamlit, scripts), Node (npm, yarn classic,
  pnpm; servers, NestJS and other compiled TypeScript, Next.js with or without `standalone`, static sites such as Vite,
  CRA and Angular served by unprivileged nginx), Go (static or cgo), Spring Boot (Maven, Gradle).
  Everything is multi-stage, non-root, pinned and has a healthcheck where the runtime image allows one.
- **Not yet:** .NET, Rust, Ruby, PHP, non-Spring Java, Yarn Berry, uv, pipenv, Nuxt, SvelteKit, Remix, Astro. The agent
  is told to fall back to `analyze_project` + `search_dockerfiles` + `write_file` for these.
- **Monorepos:** if a folder holds several components, the tool lists them and asks for one path at a time.
- **Context window:** `AGENT_NUM_CTX` (default 8192) is sent to Ollama. Its own default (4096) is smaller than the agent's
  fixed prompt plus tool definitions need. A larger window costs RAM; set 0 to leave Ollama's default.
- The result is generated from vetted templates, checked with the built-in linter (and, in testing, with hadolint) but
  **not built with Docker by the agent**. Build and run it before you trust it.

## Teaching the agent to write Dockerfiles

The agent writes better Dockerfiles when it can look at real ones. This is done with a local, searchable
library of examples, not by training a model (which would need a GPU).

```bash
python -m agent.knowledge fetch          # one-time download from GitHub, a few MB, no GPU needed
python -m agent.knowledge stats          # what you have
python -m agent.knowledge search "python flask"
```

Then ask in the UI: *"Create a Dockerfile for the project in the working folder."* The agent reads your
dependency files, calls `search_dockerfiles`, writes a `Dockerfile` and `.dockerignore` (each write needs your
approval), runs `lint_dockerfile`, and fixes what it reports.

- **Sources:** `docker/awesome-compose` (CC0-1.0), `dockersamples/example-voting-app` (Apache-2.0) and six
  pages of the official Docker build docs (Apache-2.0), split into sections. Add any public repo with
  `fetch --repo owner/name@branch`; its license is recorded as "unknown" until you check it. Search results
  show each example's source and license, and the agent adapts examples instead of pasting them.
- **The agent never touches the internet.** Only you run `fetch`, which is limited to GitHub, size-capped,
  and keeps only small text Dockerfiles and compose files. Example content is passed to the model marked as
  untrusted, like any file it reads.
- **Linter:** `lint_dockerfile` is a small built-in rule set (unpinned `FROM`, running as root, apt/pip caches,
  secrets in `ENV`, `COPY .` before installing dependencies, missing `.dockerignore`...). It is not hadolint.
- **Learning from your own work:** after you have built and reviewed a generated Dockerfile, run
  `python -m agent.knowledge learn path/to/Dockerfile` (or a folder of projects). Lint-clean ones are added, tagged with
  the detected stack, and rank above the public examples. This improves retrieval; no model weights change.
  See `docs/ROADMAP.md` for where this is heading.
- **In Docker:** run `fetch` on the host (`mkdir -p knowledge` first), and compose mounts `./knowledge` read-only.
- **Quality:** a small local model will still make mistakes. The examples and the linter raise the floor, so
  read what it writes before you build it.

## Running the agent in Docker

```bash
cp .env.example .env                   # then put a token in .env (command inside the file)
mkdir -p workspace audit               # create them yourself so they belong to you, not root
# stop any `uvicorn` you started on the host first: both would use ports 8000 and 8001
docker compose --profile agent up -d --build
docker compose logs agent | grep "open the UI"      # the login link, if you did not set AGENT_TOKEN
```

Open the link (it ends in `/?token=...`). Plain `docker compose up -d` still starts only the monitoring
stack; the agent is opt-in through the `agent` profile.

- **Networking:** host networking, so the container reaches Ollama at `localhost:11434` (the default
  Ollama bind) and Prometheus scrapes it at `localhost:8001` unchanged.
- **Hardening:** runs as your UID/GID (`AGENT_UID`, `AGENT_GID`), read-only root filesystem, all
  capabilities dropped, `no-new-privileges`.
- **What it can see:** only `./workspace` (files) and its own container (commands). There is no
  `docker` or `kubectl` inside, and `ps` shows the container's processes. To have the agent inspect
  your machine, run it on the host as in the quick start instead.
- **Audit log:** `./audit/audit.jsonl`, outside the folder the agent's file tools can reach.
- **Healthcheck:** the container is "healthy" when the API answers (a 401 counts, since the token is
  required). Ollama status is the `agent_ollama_up` metric, not part of the healthcheck.
- Pin a model with `OLLAMA_MODEL=gemma4` in `.env`.

## Using the API directly

```bash
# the API needs your token (set your own with AGENT_TOKEN, or copy the one the server prints)
curl -s localhost:8000/chat -H "Authorization: Bearer $AGENT_TOKEN" -H 'content-type: application/json' \
  -d '{"message": "How much disk and memory is free?"}'

# continue the same conversation with the returned session_id
curl -s localhost:8000/chat -H "Authorization: Bearer $AGENT_TOKEN" -H 'content-type: application/json' \
  -d '{"message": "And which process uses most memory?", "session_id": "<id>"}'
```

The response includes the reply, model, steps, token counts and every tool call made.
Good prompts once traffic exists: *"How many tokens did I use in the last 24 hours?"*,
*"Is any tool failing?"*, *"Summarize the files in this folder."* (the agent can query
Prometheus itself through its `prometheus_query` tool).

## Tools

| Tool | Notes |
|---|---|
| `get_current_time`, `calculator` | calculator uses a safe AST evaluator, never `eval` |
| `list_files`, `read_file` | confined to `AGENT_WORKDIR` (default: the directory you start from) |
| `write_file` | always needs approval; the card shows the content, a backup of any overwritten file is kept in `.agent-backups/`, startup files and git hooks are blocked |
| `run_command` | provably read-only commands run directly (see Security); everything else needs approval; dangerous ones are blocked; no shell; scrubbed environment |
| `prometheus_query` | instant PromQL against `PROMETHEUS_URL` |

**Approval:** the CLI asks you `[y/N]` and the web UI shows an approval card. The one-shot
`POST /chat` endpoint has nobody to ask, so it **declines** those actions and tells the model. Add a tool by writing a function with a docstring
(with an `Args:` section) and appending it to `TOOLS` in `agent/tools.py`.

## Metrics

| Metric | Labels | Meaning |
|---|---|---|
| `llm_tokens_total` | model, type | input/output tokens, model auto-detected from the response |
| `llm_requests_total` | model, status | LLM calls (success/error) |
| `llm_request_duration_seconds` | model | LLM latency histogram |
| `llm_generation_tokens_per_second` | model | generation speed from Ollama's `eval_duration` |
| `llm_usage_missing_total` | model | responses with no usable usage data |
| `agent_runs_total` | status | success / max_steps / error |
| `agent_run_duration_seconds`, `agent_steps_per_run` | | per-run latency and LLM round-trips |
| `agent_tool_calls_total`, `agent_tool_duration_seconds` | tool, status | ok / error / declined / unknown |
| `agent_active_runs`, `agent_sessions`, `agent_ollama_up` | | live state; `agent_ollama_up` probes Ollama at scrape time |

Alerts (`monitoring/alert_rules.yml`, visible at http://127.0.0.1:9090/alerts): AgentDown,
OllamaDown, HighLLMErrorRate, SlowLLMResponses, TokenUsageSpike, ToolFailures,
AgentActionBlocked, AgentHittingStepLimit, HostMemoryLow. There is no Alertmanager, so they show in
Prometheus and Grafana only; add Alertmanager when you want email/Slack notifications.

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `OLLAMA_MODEL` | auto-detect | first installed model that supports tools |
| `AGENT_WORKDIR` | current dir | root for file tools and commands |
| `AGENT_MAX_STEPS` | 8 | tool-calling rounds per question |
| `AGENT_MAX_SESSIONS` / `AGENT_MAX_MESSAGES` | 100 / 40 | in-memory session limits |
| `METRICS_ADDR` / `METRICS_PORT` | 127.0.0.1 / 8001 | metrics server |
| `PROMETHEUS_URL` | http://localhost:9090 | used by `prometheus_query` |
| `AGENT_APPROVAL_TIMEOUT` | 120 | seconds the UI has to approve an action |
| `AGENT_NUM_CTX` | 8192 | context window requested from Ollama (0 = Ollama default) |
| `AGENT_ALLOWED_HOSTS` | localhost,127.0.0.1 | Host/Origin names accepted by the API |
| `AGENT_MODE` | ask | `readonly`, `ask` or `strict` (see Security) |
| `AGENT_TOKEN` | random each start | access token for the UI and API (16+ characters if you set it) |
| `AGENT_PASS_ENV` | none | extra environment variables commands may see, e.g. `AWS_PROFILE` |
| `AGENT_EXTRA_PATH` | none | extra directories to find commands in, e.g. `/home/you/.local/bin` |
| `AGENT_AUDIT_LOG` | `~/.local/share/ollama-agent/audit.jsonl` | audit trail location |
| `AGENT_COMMAND_TIMEOUT` / `AGENT_LIMIT_CPU_SECONDS` / `AGENT_LIMIT_FILE_MB` | 30 / 30 / 50 | limits for each command |
| `AGENT_ALLOW_BROAD_WORKDIR` | off | set to `1` to allow a working folder like your home directory (not recommended) |

## Tests

```bash
pytest -q       # 146 offline tests; Ollama is faked, no model needed
```

## Security

The agent is a language model that can be wrong, manipulated by text it reads (prompt injection), or
simply misunderstand you. So the design assumes **it may try anything**, and puts the controls outside the model.

### What it can do

| | Examples | Needs your approval? |
|---|---|---|
| **Runs on its own** | read, list and search files *inside the working folder*; `ls`, `cat`, `grep`, `df`, `free`, `ps aux`, `docker ps`, `kubectl get pods`, `ollama list`; calculator; PromQL queries | no (unless `AGENT_MODE=strict`) |
| **Asks first** | writing any file; any other command (`git`, `curl`, `pip install`, `kubectl delete`, `python3 ...`); reading `.env`, `*.tfstate`, `*secret*` | **yes, every time** |
| **Never** (approval cannot override) | `sudo`/`su`, shells (`bash -c`), disk tools (`dd`, `mkfs`), `shutdown`, ssh/aws/gcloud credentials and private keys, `rm -r` outside the working folder, `docker --privileged` or mounting `/`, setuid bits, shell startup files, git hooks, `find -exec`, `kubectl --token/--kubeconfig` | blocked; the model is told it cannot be approved |

Read-only commands are allowed by checking **arguments, not just the program name**: `ls` may only look inside the
working folder, `tail -f`, `date -s`, `ps e`, `kubectl get secrets` and `kubectl -o yaml` all fall back to asking.

### Controls

1. **You approve changes.** The approval card shows the exact command, folder and user, or the file path and a
   content preview, plus warnings (network, installs, deletes). If the agent read files earlier in the same
   run, the card says so: that content may be steering it. Unanswered requests are declined after 2 minutes.
2. **Hard deny rules** run before any prompt, so a hasty click cannot approve `rm -rf ~`.
3. **Locked-down execution.** Commands run without a shell, found only in trusted system directories (never the
   working folder), with a scrubbed environment (your `AWS_*`, `GITHUB_TOKEN` etc. are *not* passed), under
   `no_new_privs` (so `sudo`/setuid cannot elevate even if approved), CPU and file-size limits, no core dumps, a
   hard timeout that kills the whole process group, and capped output.
4. **Files stay in one folder.** Paths are resolved (symlinks included) and must stay inside `AGENT_WORKDIR`. The
   agent **refuses to start** if that folder is `/`, your home directory, a system directory, or contains
   `.ssh`/`.aws`/`.kube`.
5. **Only you can talk to it.** The UI and API need an access token (random per start, shown in the terminal link,
   stored as an HttpOnly SameSite=Strict cookie), so other local users cannot approve actions. Requests with a
   foreign `Host` or `Origin` are rejected, the page cannot be framed (no click-jacking of Approve), and it ships
   a restrictive Content-Security-Policy.
6. **Audit trail.** Every tool call is logged to `audit.jsonl` (mode 0600): what ran, whether you approved, and
   what was blocked. Secrets are redacted and file contents are stored only as a fingerprint. View it at
   `GET /audit`. Prometheus counts blocked actions and `AgentActionBlocked` alerts on them.
7. **Tool output is treated as data.** It is wrapped as untrusted and the model is told not to follow instructions
   found in it. This is a soft defence, the approval and deny rules above are what actually protect you.

### Modes

```bash
AGENT_MODE=readonly   # nothing that changes anything can run; the safest way to explore
AGENT_MODE=ask        # default
AGENT_MODE=strict     # even reads and metrics queries need your approval
```
The terminal chat also takes `--readonly` and `--strict`.

### Honest limits

- **Approval is the real control for anything that runs code.** `python3 -c`, `pip install`, `terraform apply`
  and friends can do anything your user can once you approve them. Read the card.
- The deny list is a backstop for obvious mistakes, not a sandbox; a determined attacker who can also get you to
  approve something could find gaps.
- Anything running as **your user** on this machine can read the token if it can read this process's
  environment or terminal. The token protects against other users and other websites, not against malware already
  running as you.
- Files inside the working folder are readable by the agent, and their contents go to your model. Keep secrets out
  of that folder, and keep `OLLAMA_HOST` local (the server warns if it is not).
- Over plain HTTP on localhost the token travels unencrypted; do not expose the port to a network.

### Strongest option: run it as a separate account

OS-level isolation beats any in-app check. `deploy/ollama-agent.service` runs the server as a dedicated
no-login user with no access to your home directory, read-write access to one folder only, no privilege
escalation, a syscall filter and memory/task limits. **It is a template I could not test here**; check it with
`systemd-analyze security ollama-agent` and adjust paths. Because that user has no docker group, kubeconfig or
cloud credentials, even an approved command cannot touch them.

```bash
sudo useradd --system --home-dir /nonexistent --shell /usr/sbin/nologin agent
sudo install -d -o agent -g agent -m 700 /srv/agent-work /var/lib/ollama-agent
echo "AGENT_TOKEN=$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')" | sudo tee /etc/ollama-agent.env
sudo chmod 600 /etc/ollama-agent.env
```

## Notes and limits

- Run **one uvicorn worker** (the default): sessions and metrics live in process memory.
- Sessions are in memory and lost on restart; the page keeps the visible conversation across a refresh.
- Host networking in `docker-compose.yml` is Linux-only. On port conflicts (3000, 9090, 9100) change the ports in
  `docker-compose.yml` and `monitoring/prometheus.yml`.
- The monitoring stack (Prometheus, Grafana) is separate from the agent and holds no agent credentials; its ports
  are bound to 127.0.0.1.

## Troubleshooting

- **Grafana shows "No data":** check http://127.0.0.1:9090/targets: `agent` must be UP.
  The agent exports metrics only while the API server or CLI is running.
- **`node` target DOWN:** node-exporter container is not running (`docker compose ps`).
- **`agent_ollama_up` is 0:** `systemctl status ollama`.
- **Model never calls tools:** pick one with tool support (`gpt-oss:20b`, recent `qwen3`/`llama3.x`/`gemma4`).
- **"Address already in use" on 8001:** another agent process owns the metrics port; the CLI
  then runs without exporting.
