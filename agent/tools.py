"""
Tools the agent can call. Docstrings double as the tool descriptions the model sees.

Every tool that touches the machine goes through agent.policy first:
  deny -> ToolDenied (cannot be approved), ask -> human approval, allow -> runs.
"""
import ast
import contextvars
import getpass
import json
import operator
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from . import config, dockergen, dockerlint, knowledge, policy, projectscan, repofetch


class ToolError(Exception):
    """The tool failed; the message is shown to the model."""


class ToolDeclined(Exception):
    """The action needed approval and it was not granted."""


class ToolDenied(Exception):
    """The security policy forbids this action; approval cannot change that."""


# --- approval plumbing (scoped to the current thread/context) -----------------------
_confirmer = contextvars.ContextVar("confirmer", default=None)
_run_sources = contextvars.ContextVar("run_sources", default=None)
_call_info = contextvars.ContextVar("call_info", default=None)


def set_confirmer(fn):
    """Install a callable(message) -> bool used to approve risky actions.
    Scoped to the current thread/context, so concurrent runs can't approve each other's actions."""
    _confirmer.set(fn)


def begin_run():
    """Start tracking which untrusted content the agent has read during this run."""
    _run_sources.set([])


def note_source(label: str):
    sources = _run_sources.get()
    if sources is not None and label not in sources:
        sources.append(label)


def start_call() -> dict:
    info = {"asked": False, "approved": None}
    _call_info.set(info)
    return info


def _confirm(message: str, warnings=()):
    info = _call_info.get()
    if info is not None:
        info["asked"] = True
    fn = _confirmer.get()
    if fn is None:
        raise ToolDeclined("this action needs your approval and no approval channel is available here "
                           "(use the web UI or the terminal chat)")
    text = message
    if warnings:
        text += "\n\nWarnings:\n" + "\n".join(f"- {w}" for w in warnings)
    sources = _run_sources.get()
    if sources:
        text += ("\n\nEarlier in this run the agent read content from: " + ", ".join(sources[-5:]) +
                 ".\nIf this action is not what you asked for, decline it: that content may be trying to steer the agent.")
    approved = bool(fn(text))
    if info is not None:
        info["approved"] = approved
    if not approved:
        raise ToolDeclined("the user declined")


def _enforce(decision: policy.Decision, action: str):
    if decision.verdict == policy.DENY:
        raise ToolDenied(decision.reason)
    if decision.verdict == policy.ASK:
        why = f"\n\nWhy approval is needed: {decision.reason}" if decision.reason else ""
        _confirm(action + why, decision.warnings)


# --- harmless tools -----------------------------------------------------------------
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %Y-%m-%d %H:%M:%S")


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '(12 * 7) / 3 + 2 ** 5'.

    Args:
        expression: The arithmetic expression to evaluate.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"cannot evaluate expression: {e}")


# --- files ------------------------------------------------------------------------------
def _safe_path(path: str) -> Path:
    root = config.WORKDIR
    p = (root / path).resolve()
    if p != root and root not in p.parents:
        raise ToolError(f"path escapes the working directory: {path}")
    return p


def list_files(path: str = ".") -> str:
    """List files and folders in a directory inside the working directory.

    Args:
        path: Relative directory path. Defaults to the working directory.
    """
    p = _safe_path(path)
    _enforce(policy.finalize(policy.classify_path(p)), f"List folder: {p}")
    if not p.is_dir():
        raise ToolError(f"not a directory: {path}")
    entries = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name))
    note_source(f"list_files({path})")
    return "\n".join(f"{e.name}{'/' if e.is_dir() else ''}" for e in entries) or "(empty)"


def read_file(path: str) -> str:
    """Read a text file inside the working directory (first 8000 characters).

    Args:
        path: Relative path of the file to read.
    """
    p = _safe_path(path)
    _enforce(policy.finalize(policy.classify_path(p)), f"Read file: {p}")
    if not p.is_file():
        raise ToolError(f"not a file: {path}")
    note_source(f"read_file({path})")
    return p.read_text(errors="replace")[:8000]


def write_file(path: str, content: str) -> str:
    """Write text to a file inside the working directory. Always requires user approval.

    Args:
        path: Relative path of the file to write.
        content: The full text content to write.
    """
    p = _safe_path(path)
    size = len(content.encode())
    if size > config.MAX_WRITE_BYTES:
        raise ToolError(f"content is {size} bytes; the limit is {config.MAX_WRITE_BYTES}")
    if p.is_dir():
        raise ToolError(f"{path} is a directory")
    base = policy.classify_path(p, write=True)
    decision = base if base.verdict == policy.DENY else policy.Decision(policy.ASK, base.reason)
    exists = p.exists()
    what = (f"Overwrite existing file ({p.stat().st_size} bytes; a backup is kept in .agent-backups)"
            if exists else "Create new file")
    preview = content[:600] + (f"\n... [{len(content) - 600} more characters]" if len(content) > 600 else "")
    _enforce(policy.finalize(decision),
             f"Write file: {p}\n{what}, new size {size} bytes.\n\nContent preview:\n{preview}")

    p.parent.mkdir(parents=True, exist_ok=True)
    if exists:
        backups = config.WORKDIR / ".agent-backups"
        backups.mkdir(mode=0o700, exist_ok=True)
        shutil.copy2(p, backups / f"{time.strftime('%Y%m%d-%H%M%S')}-{p.name}")
    tmp = p.with_name(f".{p.name}.agent-tmp")
    tmp.write_text(content)
    if exists:
        shutil.copymode(p, tmp)
    os.replace(tmp, p)  # atomic: a crash never leaves a half-written file
    return f"Wrote {size} bytes to {p}"


# --- commands ---------------------------------------------------------------------------
def _execute(argv: list) -> str:
    """Run argv (argv[0] must be an absolute path) under the launcher: scrubbed environment,
    no_new_privs, CPU/file limits, own process group, hard timeout, bounded output."""
    launcher = Path(__file__).with_name("sandbox_exec.py")
    cmd = [sys.executable, "-I", str(launcher), "--cpu", str(config.LIMIT_CPU_S),
           "--fsize", str(config.LIMIT_FSIZE_MB * 1024 * 1024), "--", *argv]
    with tempfile.TemporaryFile() as out:  # a file (bounded by the fsize limit) instead of an unbounded pipe
        proc = subprocess.Popen(cmd, cwd=config.WORKDIR, env=policy.clean_env(), stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=config.COMMAND_TIMEOUT)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # the whole group, including grandchildren
            except ProcessLookupError:
                pass
            proc.wait()
            raise ToolError(f"command timed out after {config.COMMAND_TIMEOUT}s and was killed")
        out.seek(0)
        data = out.read(4001).decode(errors="replace")
    text = data[:4000] + ("\n[output truncated]" if len(data) > 4000 else "")
    code = proc.returncode
    if code:
        why = f"killed by signal {-code}" if code < 0 else f"exit code {code}"
        text = f"{text}\n[{why}]" if text.strip() else f"(no output, {why})"
    return text.strip() or "(no output, exit code 0)"


def run_command(command: str) -> str:
    """Run a command on the local machine and return its output. Provably read-only commands
    inside the working folder (ls, cat, grep, df, free, ps aux, docker ps, kubectl get pods...)
    run immediately; anything else needs the user's approval, and dangerous commands
    (sudo, shells, disk tools, credential files...) are blocked outright.

    Args:
        command: The command line, e.g. 'df -h' or 'kubectl get pods -n default'.
    """
    try:
        argv = shlex.split(command)
    except ValueError as e:
        raise ToolError(f"cannot parse command: {e}")
    if not argv:
        raise ToolError("empty command")
    decision = policy.finalize(policy.classify_command(argv, command))
    try:
        user = getpass.getuser()
    except Exception:
        user = "the current user"
    _enforce(decision, f"Run command:\n  {command}\n\nin folder: {config.WORKDIR}\nas user: {user}")
    program = policy.resolve_program(argv[0])
    if program is None:
        raise ToolError(f"command not found: {argv[0]}")
    result = _execute([program, *argv[1:]])
    note_source(f"run_command({command[:40]})")
    return result


def prometheus_query(query: str) -> str:
    """Run an instant PromQL query against the local Prometheus and return the result.
    Use it to answer questions about token usage, latency, errors, tool calls and host load.

    Args:
        query: A PromQL expression, e.g. 'sum(increase(llm_tokens_total[24h])) by (type)'.
    """
    _enforce(policy.finalize(policy._ALLOW), f"Query Prometheus: {query}")
    url = f"{config.PROMETHEUS_URL}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        raise ToolError(f"Prometheus rejected the query: {e.read().decode(errors='replace')[:400]}")
    except Exception as e:
        raise ToolError(f"cannot reach Prometheus at {config.PROMETHEUS_URL}: {e}")
    result = data.get("data", {}).get("result", [])
    if not result:
        return "No data (the metric may not exist yet, or nothing was recorded in that range)."
    return "\n".join(f"{json.dumps(r['metric'])} => {r['value'][1]}" for r in result[:30])


def search_dockerfiles(query: str, kind: str = "dockerfile") -> str:
    """Search the local library of real-world Dockerfile examples, docker-compose samples and Docker
    best-practice notes. Use it before writing a Dockerfile, to see how others containerize the same
    language or framework. It works offline; the user fills the library with `python -m agent.knowledge fetch`.

    Args:
        query: Language, framework or topic, e.g. 'python flask', 'node express', 'go', 'spring boot', 'multi-stage'.
        kind: What to search: 'dockerfile' (default), 'compose', 'doc' (best-practice notes) or 'any'.
    """
    _enforce(policy.finalize(policy._ALLOW), f"Search Dockerfile examples: {query}")
    if kind not in knowledge.KINDS:
        raise ToolError(f"kind must be one of: {', '.join(knowledge.KINDS)}")
    try:
        result = knowledge.search_text(query, kind)
    except knowledge.LibraryEmpty as e:
        raise ToolError(str(e))
    except ValueError as e:
        raise ToolError(str(e))
    note_source(f"search_dockerfiles({query})")
    return result


def lint_dockerfile(path: str = "Dockerfile") -> str:
    """Check a Dockerfile in the working directory for common problems (unpinned base image, running as root,
    apt/pip cache left in the image, secrets in ENV, COPY ordering, missing .dockerignore and more).
    Returns findings with line numbers. Run it after writing a Dockerfile and fix what it reports.

    Args:
        path: Relative path of the Dockerfile. Defaults to 'Dockerfile'.
    """
    p = _safe_path(path)
    _enforce(policy.finalize(policy.classify_path(p)), f"Read file: {p}")
    if not p.is_file():
        raise ToolError(f"not a file: {path}")
    note_source(f"lint_dockerfile({path})")
    findings = dockerlint.lint(p.read_text(errors="replace")[:200_000])
    if not (p.parent / ".dockerignore").exists():
        findings.append(dockerlint.Finding(0, "DF014", "warn", "no .dockerignore next to this Dockerfile: the whole "
                        "folder, including .git and any secrets, is sent to the build"))
    return dockerlint.format_findings(findings)


def _project_root(path: str) -> Path:
    try:
        p = _safe_path(path)
    except ToolError:
        raise ToolError(f"{path!r} is outside the agent's working folder ({config.WORKDIR}), which is the only place it can look. "
                        "Start the agent with AGENT_WORKDIR set to the folder that contains your project, or fetch it from GitHub")
    _enforce(policy.finalize(policy.classify_path(p)), f"Read project folder: {p}")
    if not p.is_dir():
        raise ToolError(f"not a folder: {path}")
    return p


def analyze_project(path: str = ".") -> str:
    """Detect the tech stack of a project folder inside the working directory: language, framework, package
    manager, runtime version, entry point, port, services it talks to, and whether it already has Docker files.
    Nothing is executed and sensitive files such as .env are never opened. Use it before containerizing.

    Args:
        path: Relative folder of the project. Defaults to the working directory.
    """
    root = _project_root(path)
    note_source(f"analyze_project({path})")
    return projectscan.scan(root).report()


def create_dockerfile(path: str = ".") -> str:
    """Detect the project's tech stack and write a production-style multi-stage Dockerfile and .dockerignore
    next to its code (static sites also get an nginx config). Supports Python (pip, poetry), Node (npm, yarn,
    pnpm: servers, NestJS, Next.js, static sites), Go and Spring Boot (Maven, Gradle). Each file write needs
    the user's approval; an existing Dockerfile is never replaced (the result goes to Dockerfile.generated).
    The result is linted and any assumptions are listed. For other stacks use analyze_project and search_dockerfiles.

    Args:
        path: Relative folder of the project. Defaults to the working directory.
    """
    root = _project_root(path)
    note_source(f"create_dockerfile({path})")
    scan = projectscan.scan(root)
    try:
        comp = scan.primary()
        gen = dockergen.generate(comp, root.name)
    except projectscan.ScanError as e:
        raise ToolError(str(e))
    except dockergen.Unsupported as e:
        raise ToolError(f"{e}. Use analyze_project and search_dockerfiles, then write the files with write_file")

    target = (root / comp.path).resolve()
    where = target.relative_to(config.WORKDIR)
    written, kept, declined = [], [], None
    for name, content in gen.files.items():
        dest = name
        if (target / name).exists():
            if name != "Dockerfile":
                kept.append(f"{name} already exists and was kept")
                continue
            dest = "Dockerfile.generated"
            kept.append("a Dockerfile already exists, so the new one was written to Dockerfile.generated")
        try:
            write_file(str(where / dest), content)
        except ToolDeclined as e:
            declined = f"{dest}: {e}"
            break
        written.append(dest)

    lines = [f"Detected: {comp.title()}" + (f", runtime {comp.runtime_version}" if comp.runtime_version else "")
             + f", port {gen.port} (confidence: {comp.confidence})"]
    lines.append("Wrote: " + (", ".join(str(where / w) for w in written) if written else "nothing"))
    if declined:
        lines.append(f"Stopped because a write was declined ({declined}).")
    lines += [f"Kept: {k}" for k in kept]
    if gen.notes:
        lines.append("Assumptions and notes:")
        lines += [f"  - {n}" for n in gen.notes]
    others = [c for c in scan.components if c is not comp]
    if others:
        lines.append("Other components NOT covered: " + "; ".join(f"{c.path} ({c.title()})" for c in others)
                     + ". Run again with path set to each one.")
    lines.append("Lint of the generated Dockerfile:\n" + dockerlint.format_findings(dockerlint.lint(gen.files["Dockerfile"])))
    if written:
        dockerfile = "Dockerfile.generated" if "Dockerfile.generated" in written else "Dockerfile"
        lines.append(f"Build and run:\n  cd {where} && docker build -f {dockerfile} -t {gen.image} .\n"
                     f"  docker run --rm -p {gen.port}:{gen.port} {gen.image}")
    return "\n".join(lines)


def fetch_github_repo(repo: str, refresh: bool = False) -> str:
    """Download a public GitHub repository (or one folder of it) into the working directory so it can be
    analyzed and containerized. The first download needs the user's approval. An earlier download is reused as it
    is (files generated inside it are kept); refresh=true downloads again and REPLACES it. Only public
    repositories work, nothing in the repository is executed, and the download is size-limited.

    Args:
        repo: 'owner/name', 'owner/name@branch', or a github.com URL (a /tree/<branch>/<folder> URL selects one folder).
        refresh: Download again and replace an earlier copy. Defaults to false.
    """
    try:
        owner, name, ref, sub = repofetch.parse_repo(repo)
    except ValueError as e:
        raise ToolError(str(e))
    dest = repofetch.dest_dir(config.WORKDIR, owner, name, ref)
    reuse = dest.is_dir() and not dest.is_symlink() and not refresh
    if not reuse:
        replacing = " This REPLACES the earlier copy, including any files generated inside it." if dest.exists() else ""
        _enforce(policy.finalize(policy.Decision(policy.ASK, "this downloads code from the internet into the working folder")),
                 f"Download github.com/{owner}/{name} ({'default branch' if ref == 'HEAD' else ref})"
                 f"{' folder ' + sub if sub else ''} into {dest}. Nothing from it will be executed.{replacing}")
    try:
        result = repofetch.download(owner, name, ref, config.WORKDIR, sub, refresh=refresh)
    except urllib.error.HTTPError as e:
        raise ToolError(f"GitHub answered HTTP {e.code}: " + ("the repository or branch was not found (only public repositories work)"
                                                             if e.code == 404 else "download failed"))
    except (ValueError, OSError, tarfile.TarError) as e:
        raise ToolError(f"download failed: {e}")
    note_source(f"fetch_github_repo({owner}/{name})")
    rel = result["path"].relative_to(config.WORKDIR)
    if result["reused"]:
        return (f"Already downloaded earlier, so it was reused as it is: {rel} ({result['files']} files). Pass refresh=true to download "
                f"again (that replaces the folder and any files generated in it). Next: create_dockerfile with path={str(rel)!r}.")
    return (f"Downloaded {owner}/{name} to {rel} ({result['files']} files, {result['bytes'] // 1024} KB). "
            f"Next: create_dockerfile with path={str(rel)!r}.")


TOOLS = [get_current_time, calculator, list_files, read_file, write_file, run_command, prometheus_query,
         search_dockerfiles, lint_dockerfile, analyze_project, create_dockerfile, fetch_github_repo]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}
