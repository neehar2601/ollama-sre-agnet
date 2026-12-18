"""
A small, dependency-free Dockerfile checker. It catches the mistakes that matter most in practice and
reports line numbers so the agent can fix them. It is not a replacement for hadolint, which has far more rules.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    line: int
    rule: str
    severity: str  # error | warn | info
    message: str


_INSTALL_CMDS = re.compile(r"\b(pip3?\s+install|npm\s+(ci|install)|yarn\s+install|yarn\s*(?:$|&&|;)|pnpm\s+install|go\s+mod\s+download|"
                           r"mvn|gradle|bundle\s+install|composer\s+install|cargo\s+(build|fetch)|dotnet\s+restore)\b")
_SECRET_NAME = re.compile(r"(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY)", re.I)


def instructions(text: str) -> list:
    """Logical instructions as (first line number, KEYWORD, arguments), with continuations joined."""
    out, buf, start = [], "", None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if line.lstrip().startswith("#") or (not buf and not line.strip()):
            continue
        if start is None:
            start = number
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        m = re.match(r"\s*([A-Za-z]+)\s*(.*)$", buf, re.S)
        if m:
            out.append((start, m.group(1).upper(), m.group(2).strip()))
        buf, start = "", None
    if buf.strip():
        m = re.match(r"\s*([A-Za-z]+)\s*(.*)$", buf, re.S)
        if m:
            out.append((start, m.group(1).upper(), m.group(2).strip()))
    return out


def _stages(instrs: list) -> list:
    stages = []
    for line, kw, args in instrs:
        if kw == "FROM":
            tokens = [t for t in args.split() if not t.startswith("--")]
            name = tokens[2].lower() if len(tokens) >= 3 and tokens[1].lower() == "as" else None
            stages.append({"line": line, "image": tokens[0] if tokens else "", "name": name, "instrs": []})
        elif stages:
            stages[-1]["instrs"].append((line, kw, args))
    return stages


def lint(text: str) -> list:
    instrs = instructions(text)
    stages = _stages(instrs)
    if not stages:
        return [Finding(1, "DF020", "error", "no FROM instruction: a Dockerfile must start from a base image")]
    findings = []
    add = lambda line, rule, sev, msg: findings.append(Finding(line, rule, sev, msg))  # noqa: E731
    names = {s["name"] for s in stages if s["name"]}
    pip_cache_off = any(kw == "ENV" and "PIP_NO_CACHE_DIR" in args for _, kw, args in instrs)

    for stage in stages:
        image = stage["image"]
        base = image.lower()
        if base != "scratch" and base not in names and "$" not in image and "@sha256:" not in base:
            last = base.rsplit("/", 1)[-1]
            if ":" not in last:
                add(stage["line"], "DF001", "warn", f"base image '{image}' has no tag, so it means :latest; pin a version")
            elif last.endswith(":latest"):
                add(stage["line"], "DF001", "warn", f"base image '{image}' uses :latest; pin a version")

    for stage in stages:
        copied_all_at = None
        for line, kw, args in stage["instrs"]:
            if kw == "RUN":
                low = args.lower()
                if re.search(r"\bapt(-get)?\s+install\b", low):
                    if "--no-install-recommends" not in low:
                        add(line, "DF003", "warn", "apt-get install without --no-install-recommends pulls in extra packages")
                    if not re.search(r"(\s-[a-z]*y[a-z]*\b|--yes|\s-qq)", low):
                        add(line, "DF019", "error", "apt-get install needs -y, otherwise the build stops at the prompt")
                    if "/var/lib/apt/lists" not in low:
                        add(line, "DF005", "info", "remove /var/lib/apt/lists/* in the same RUN to keep the layer small")
                    if not re.search(r"\bapt(-get)?\s+update\b", low):
                        add(line, "DF004", "warn", "apt-get install without apt-get update in the same RUN can use a stale package index")
                elif re.search(r"\bapt(-get)?\s+update\b", low):
                    add(line, "DF004", "warn", "apt-get update alone in a RUN gets cached and goes stale; combine it with install")
                if re.search(r"\bpip3?\s+install\b", low) and "--no-cache-dir" not in low and not pip_cache_off \
                        and "type=cache" not in low:
                    add(line, "DF007", "info", "pip install without --no-cache-dir (or PIP_NO_CACHE_DIR=1) keeps the download cache in the image")
                if re.search(r"(curl|wget)[^|;&]*\|\s*(sudo\s+)?(ba|z)?sh\b", low):
                    add(line, "DF008", "warn", "piping a download straight into a shell runs unverified code; download, check a checksum, then run")
                if re.search(r"\bsudo\b", low):
                    add(line, "DF012", "warn", "sudo is not needed in a Dockerfile: build steps already run as root")
                if re.search(r"chmod\s+(-[a-z]+\s+)*0?777", low):
                    add(line, "DF017", "warn", "chmod 777 makes files writable by everyone; grant only what is needed")
                if _INSTALL_CMDS.search(low) and copied_all_at is not None:
                    add(copied_all_at, "DF010", "info",
                        "COPY of the whole folder comes before the dependency install, so any code change re-installs "
                        "everything; copy only the dependency manifest first")
                    copied_all_at = None
            elif kw in ("COPY", "ADD"):
                sources = [t for t in args.split() if not t.startswith("--")][:-1]
                if kw == "ADD" and sources:
                    src = sources[0]
                    if src.startswith(("http://", "https://")):
                        add(line, "DF006", "info", "ADD from a URL is not verified or cached well; use curl/wget with a checksum")
                    elif not re.search(r"\.(tar|tar\.gz|tgz|tar\.xz|tar\.bz2)$", src):
                        add(line, "DF006", "warn", "use COPY for local files; ADD has extra behaviour (URLs, unpacking) you rarely want")
                if sources and sources[0] in (".", "./") and copied_all_at is None:
                    copied_all_at = line
            elif kw in ("ENV", "ARG"):
                for name, value in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|\S*)", args) or \
                        ([tuple(args.split(None, 1))] if kw == "ENV" and len(args.split(None, 1)) == 2 else []):
                    value = value.strip("\"'")
                    if _SECRET_NAME.search(name) and value and not value.startswith("$"):
                        add(line, "DF009", "error", f"{name} holds a literal secret that stays in the image history; "
                                                    "pass it at runtime or use a build secret (RUN --mount=type=secret)")
            elif kw in ("CMD", "ENTRYPOINT") and args and not args.lstrip().startswith("["):
                add(line, "DF015", "info", f"{kw} in shell form: signals (docker stop) won't reach your process; use the JSON array form")

    final = stages[-1]
    users = [args.split()[0].split(":")[0] for _, kw, args in final["instrs"] if kw == "USER" and args.split()]
    if not users:
        add(final["line"], "DF002", "warn", "the final image runs as root; add a USER instruction with an unprivileged user")
    elif users[-1] in ("root", "0"):
        add(final["line"], "DF002", "warn", "the final stage switches back to root")
    if not any(kw == "HEALTHCHECK" for _, kw, _ in final["instrs"]):
        add(final["line"], "DF011", "info", "no HEALTHCHECK in the final stage (useful for long-running services)")
    return sorted(findings, key=lambda f: (f.line, f.rule))


def format_findings(findings: list) -> str:
    if not findings:
        return ("No issues found by the built-in checks. This is a small rule set, not a full linter: "
                "hadolint covers far more.")
    counts = {s: sum(1 for f in findings if f.severity == s) for s in ("error", "warn", "info")}
    lines = [f"{len(findings)} finding(s): {counts['error']} error, {counts['warn']} warning, {counts['info']} info"]
    for f in findings[:30]:
        where = f"line {f.line}" if f.line else "project"
        lines.append(f"{where} [{f.rule}] {f.severity}: {f.message}")
    if len(findings) > 30:
        lines.append(f"... and {len(findings) - 30} more")
    return "\n".join(lines)
