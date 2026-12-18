# Roadmap: from a Dockerfile agent to an SRE agent

Goal: one local agent (Ollama, CPU only) with *skills*: Dockerfiles, images, Kubernetes manifests, Helm,
and later diagnosis and controlled changes, so it can help manage apps and infrastructure.

## Principles
- **Deterministic first, model second.** Facts (stack, ports, versions) come from code; structure comes from vetted
  templates; the model explains, adapts and handles the unusual. A small CPU model is unreliable at structure.
- **Every skill has a checker** (linter, schema, dry-run). Generate, check, fix is what makes a weak model dependable.
- **One safety layer for everything:** modes (readonly / ask / strict), approvals, audit log, sandbox. Content from files,
  libraries and tools is untrusted data. Network access is explicit, narrow and approved.
- **Small context.** Each skill shows only its own tools and examples. Tool definitions cost tokens on every call.
- **Measure.** A test set with automatic scoring decides what helps (more data, bigger context, another model).

## Status
| Stage | What | State |
|---|---|---|
| Foundation | Agent loop, tools, web UI, Prometheus/Grafana monitoring, token auth, audit, Docker packaging | done |
| A. Containerize a project | Local folder or GitHub repo in; stack detected; multi-stage Dockerfile + .dockerignore out; Dockerfile example library; lint; `learn` from reviewed Dockerfiles | **done** |
| 0. Measure | `num_ctx` set (default 8192). Still to do: task set with automatic scoring, run on the real machine/model, benchmark models | next |
| 1. Better library | More sources with license detection, per-example tags (language, stages, non-root), lint-clean ranking, hand-checked templates | partly (learn, license recorded per source) |
| 2. Skills framework | Skill folders (prompt + tools + library slice + tests), a router, library kinds for k8s / helm / terraform, pluggable checkers | not started |
| 2b. MCP client | Consume MCP servers through the same policy layer (see below) | not started |
| 3. Authoring skills | Kubernetes manifests (kubeconform / dry-run), Helm (lint, template), images (build, size, vulnerability scan) | not started |
| 4. Read-only SRE work | kubectl get/describe/logs/events/top, Prometheus queries, rollout status; evidence, then hypothesis, then fix | not started |
| 5. Controlled changes | apply / helm upgrade only after a dry-run diff and approval, context + namespace allowlist, audit; Terraform plan only | not started |

## What stage A measured (real repos)
- On docker/awesome-compose, example-voting-app and microservices-demo: 45 components found, 33 Dockerfiles generated,
  0 crashes, 0 hadolint errors, 0 missing COPY sources, port agrees with the project's own Dockerfile in 18 of 19 cases
  (the one difference is by design: static sites are served by nginx on 8080).
- The starting library already held 26 build-then-copy-runtime examples out of 37 Dockerfiles, so "not enough multi-stage
  samples" was probably not the real limit. Suspect number one is the model's context window: 12 tool definitions plus
  the system prompt use about 2,200 tokens before any conversation, and Ollama's default window is 4,096.
  Stage 0 confirms or rules this out on the real model.
- Public example Dockerfiles often run as root and have no healthcheck (35 of 37). That is why templates and the linter
  matter more than volume.

## How the agent "learns"
No weights change (CPU only). It improves by retrieval:
1. The agent generates a Dockerfile (templates + model adaptation) and lints it.
2. **You build and run it, and review it.**
3. `python -m agent.knowledge learn <Dockerfile or folder>` adds lint-clean ones to the library, tagged with the detected
   stack and ranked above generic public examples. Poor ones are refused unless `--force`.
Later (stage 0/1): a build check (docker build, image size, non-root, healthcheck) before an example may be learned,
and the task set tracks whether answers improve. Fine-tuning stays out of scope unless a GPU appears.

## MCP plan (stage 2b)
Direction 1, **agent as MCP client**: get new content and ready-made tools.
- Each allowed MCP tool becomes an ordinary agent tool, so modes, approvals, audit, metrics and untrusted-output marking
  all apply. Config lists exact tools per skill (never a whole server): dozens of tool definitions would flood the context.
- Servers are code that runs on this machine: pin versions, pass only the environment they need, run them sandboxed,
  record tool descriptions and flag changes (a changed description is a known injection route).
- New library content goes through a gate: the agent may *propose* a source; ingestion (license check, size cap, lint,
  your approval) adds it. Browsing never writes straight into the library.
- Kubernetes: a ready-made read-only server for diagnosis (stage 4); our own thin wrappers for anything that changes
  the cluster (stage 5), with dry-run diffs and approval.
Direction 2, **agent as MCP server**: expose skills (`search_dockerfiles`, `lint_dockerfile`, `create_dockerfile`,
later the k8s and Helm checkers) to IDEs and other assistants. Streamable HTTP or stdio, localhost only, existing token.
Use the official Python SDK, pinned (its v2 line is current).

## Needed from the user to start stage 0
RAM size; `ollama --version` and `ollama ps` with a model loaded; the model name in use; whether docker, kubectl, helm
and kind are installed.
