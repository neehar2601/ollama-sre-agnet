"""
Detect a project's tech stack from its files, deterministically (no model involved).

It reads only well-known manifest and entry-point files, size-capped, and never executes anything.
Files the security policy treats as sensitive (.env, *secret*, keys...) are never opened.
The result is a list of components (a repo can hold several, e.g. backend/ and frontend/) with the facts
a Dockerfile needs: language, framework, package manager, runtime version, entry point and port.
"""
import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import policy

SKIP_DIRS = {"node_modules", "venv", "env", "__pycache__", "target", "dist", "build", "vendor", "site-packages",
             "coverage", "bin", "obj", "out"}
MAX_READ = 256 * 1024
MAX_DEPTH = 3
MAX_ENTRIES = 5000
DEFAULT_PORTS = {"django": 8000, "fastapi": 8000, "flask": 5000, "streamlit": 8501}
SERVICE_HINTS = {
    "postgres": ("psycopg2", "psycopg2-binary", "psycopg", "asyncpg", "pg", "pg-promise", "postgres", "lib/pq", "pgx", "postgresql"),
    "mysql": ("mysqlclient", "pymysql", "aiomysql", "mysql2", "mysql", "go-sql-driver/mysql", "mysql-connector-j"),
    "mongodb": ("pymongo", "motor", "mongoose", "mongodb", "mongo-driver"),
    "redis": ("redis", "ioredis", "go-redis", "spring-boot-starter-data-redis", "jedis", "lettuce"),
    "rabbitmq": ("pika", "amqplib", "amqp091-go", "spring-boot-starter-amqp"),
    "kafka": ("kafka-python", "confluent-kafka", "kafkajs", "sarama", "spring-kafka"),
}


class ScanError(Exception):
    """The folder cannot be analyzed (nothing recognizable, or it needs the user to choose a component)."""


@dataclass
class Component:
    path: str  # relative to the scanned root; "." for the root itself
    language: str  # python | node | go | java | rust | ruby | php | dotnet
    framework: str = ""
    kind: str = "server"  # server | static | worker | cli
    package_manager: str = ""
    runtime_version: str = ""
    build_cmd: str = ""
    start_cmd: str = ""
    entry: str = ""
    port: int = 0
    deps: list = field(default_factory=list)
    services: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)  # data the Dockerfile templates need
    unsupported: str = ""  # why no template exists yet (empty = a template can be generated)
    confidence: str = "high"

    def title(self) -> str:
        fw = f" / {self.framework}" if self.framework else ""
        pm = f" ({self.package_manager})" if self.package_manager else ""
        return f"{self.language}{fw}{pm}"

    def weight(self) -> int:
        return (2 if self.framework else 0) + (1 if self.entry or self.start_cmd else 0) + (1 if self.port else 0)


@dataclass
class ProjectScan:
    root: Path
    components: list
    has_dockerfile: bool = False
    has_dockerignore: bool = False
    has_compose: bool = False
    skipped: int = 0
    notes: list = field(default_factory=list)

    def primary(self) -> Component:
        if not self.components:
            raise ScanError("no recognizable project files (package.json, requirements.txt, pyproject.toml, go.mod, "
                            "pom.xml, build.gradle...) were found in this folder or the folders directly under it")
        at_root = [c for c in self.components if c.path == "."]
        pool = at_root or (self.components if len(self.components) == 1 else [])
        if len(pool) > 1:
            best = max(c.weight() for c in pool)
            top = [c for c in pool if c.weight() == best]
            if len(top) == 1:
                return top[0]
        if len(pool) == 1:
            return pool[0]
        listing = "; ".join(f"{c.path} ({c.title()})" for c in self.components)
        raise ScanError(f"this folder holds several components: {listing}. Run again with path set to the one to containerize")

    def report(self) -> str:
        lines = [f"Project folder: {self.root.name}  ({len(self.components)} component(s) found)"]
        for i, c in enumerate(self.components, 1):
            lines.append(f"[{i}] {c.path}: {c.title()}" + (f", {c.language} {c.runtime_version}" if c.runtime_version else ""))
            facts = [("kind", c.kind), ("entry", c.entry), ("start", c.start_cmd), ("build", c.build_cmd),
                     ("port", c.port or ""), ("services used", ", ".join(c.services)), ("confidence", c.confidence)]
            lines.append("    " + "; ".join(f"{k}: {v}" for k, v in facts if v))
            if c.unsupported:
                lines.append(f"    no Dockerfile template yet: {c.unsupported}")
            lines += [f"    note: {n}" for n in c.notes]
        lines.append(f"Existing Docker files in the root: Dockerfile {'yes' if self.has_dockerfile else 'no'}, "
                     f".dockerignore {'yes' if self.has_dockerignore else 'no'}, compose {'yes' if self.has_compose else 'no'}")
        if self.skipped:
            lines.append(f"({self.skipped} sensitive-looking file(s) were skipped and never opened)")
        lines += self.notes
        return "\n".join(lines)


class _Reader:
    def __init__(self, root: Path):
        self.root, self.skipped = root.resolve(), 0

    def read(self, p: Path, limit: int = MAX_READ):
        try:
            rp = p.resolve()
            if rp != self.root and self.root not in rp.parents:
                return None
            if not rp.is_file():
                return None
            if policy.classify_path(rp).verdict != policy.ALLOW:
                self.skipped += 1
                return None
            with open(rp, "rb") as f:
                return f.read(limit).decode("utf-8", "replace")
        except OSError:
            return None


def _walk(root: Path):
    """Yield (directory, relative path, file names) breadth-first, skipping build and vendored folders."""
    count, queue = 0, [(root, 0)]
    while queue:
        d, depth = queue.pop(0)
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            continue
        names = set()
        for e in entries:
            count += 1
            if count > MAX_ENTRIES:
                return
            if e.is_dir(follow_symlinks=False):
                if depth < MAX_DEPTH and e.name not in SKIP_DIRS and not e.name.startswith("."):
                    queue.append((Path(e.path), depth + 1))
            elif e.is_file(follow_symlinks=False):
                names.add(e.name)
        rel = str(d.relative_to(root)) if d != root else "."
        yield d, rel, names


def _sources(d: Path, exts, limit: int = 60, depth: int = 2):
    out = []
    for dirpath, dirnames, filenames in os.walk(d):
        rel_depth = len(Path(dirpath).relative_to(d).parts)
        dirnames[:] = sorted(x for x in dirnames if x not in SKIP_DIRS and not x.startswith(".")) if rel_depth < depth else []
        for f in sorted(filenames):
            if f.endswith(exts):
                out.append(Path(dirpath) / f)
        if len(out) >= limit:
            break
    return sorted(out, key=lambda p: (len(p.relative_to(d).parts), str(p)))[:limit]


def _services(deps) -> list:
    low = [x.lower() for x in deps]
    return sorted(s for s, keys in SERVICE_HINTS.items() if any(k in x for k in keys for x in low))


def _port_in(text: str):
    for pat in (r"\.listen\(\s*(?:process\.env\.PORT\s*(?:\|\||\?\?)\s*)?(\d{2,5})", r"\bport\s*[=:]\s*(\d{2,5})",
                r"--port[= ](\d{2,5})", r"PORT\s*(?:\|\||\?\?|=)\s*['\"]?(\d{2,5})", r"ListenAndServe\(\s*\"[^\"]*:(\d{2,5})\"",
                r"\.Run\(\s*\"[^\"]*:(\d{2,5})\"", r"server\.port\s*[=:]\s*(\d{2,5})"):
        m = re.search(pat, text, re.I)
        if m and 1024 <= int(m.group(1)) <= 65535:
            return int(m.group(1))
    return 0


# ---------------------------------------------------------------------------------------------- Python
def _py_version(spec: str):
    default, exact, lower, upper = (3, 12), None, None, None
    for op, a, b in re.findall(r"(>=|<=|==|~=|!=|<|>|\^|~)?\s*(\d+)\.(\d+)", spec or ""):
        v = (int(a), int(b))
        if op in ("", "==", "~"):
            exact = v
        elif op in (">=", ">", "^", "~="):
            lower = v
        elif op in ("<", "<="):
            upper = v
    pick = exact or default
    if not exact:
        if lower and pick < lower:
            pick = lower
        if upper and pick >= upper and upper[1] > 0:
            pick = (upper[0], upper[1] - (1 if upper else 0))
    pick = max((3, 8), min((3, 14), pick))
    return f"{pick[0]}.{pick[1]}"


def _req_names(text: str):
    names, includes, local = [], False, False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r", "--requirement", "-c", "--constraint")):
            includes = True
        elif line.startswith(("-e", "./", "git+", "http")) or line == ".":
            local = True
        elif not line.startswith("-"):
            m = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", line)
            if m:
                names.append(m.group(1).lower().replace("_", "-"))
    return names, includes, local


def _python(rd: _Reader, d: Path, rel: str, names: set):
    c = Component(rel, "python")
    deps, version_spec = [], ""
    req = rd.read(d / "requirements.txt") if "requirements.txt" in names else None
    pyproject = {}
    if "pyproject.toml" in names:
        try:
            pyproject = tomllib.loads(rd.read(d / "pyproject.toml") or "")
        except tomllib.TOMLDecodeError:
            c.notes.append("pyproject.toml could not be parsed")
    poetry = pyproject.get("tool", {}).get("poetry", {})
    project = pyproject.get("project", {})
    if req is not None:
        found, includes, local = _req_names(req)
        deps += found
        if includes or local:
            c.extra["copy_all_for_install"] = True
            c.notes.append("requirements.txt includes other files or local paths, so the whole folder is copied before installing "
                           "dependencies (slower rebuilds)")
    if project.get("dependencies"):
        deps += [re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", x).group(0).lower().replace("_", "-")
                 for x in project["dependencies"] if re.match(r"[A-Za-z0-9]", x)]
        version_spec = project.get("requires-python", "")
    if poetry.get("dependencies"):
        deps += [k.lower().replace("_", "-") for k in poetry["dependencies"] if k.lower() != "python"]
        version_spec = str(poetry["dependencies"].get("python", "")) or version_spec
    if "Pipfile" in names:
        c.unsupported = "Pipfile (pipenv) projects are not supported yet; export a requirements.txt (pipenv requirements > requirements.txt)"
    c.deps = sorted(set(deps))
    for f, rx in ((".python-version", r"(\d+\.\d+)"), ("runtime.txt", r"python-(\d+\.\d+)")):
        if f in names:
            m = re.search(rx, rd.read(d / f) or "")
            if m:
                version_spec = m.group(1)
    c.runtime_version = _py_version(version_spec)
    if not version_spec:
        c.notes.append("no Python version is declared; using 3.12 (declare one in .python-version or pyproject.toml)")
        c.confidence = "medium"

    if poetry and ("poetry.lock" in names or not project):
        c.package_manager = "poetry"
        c.extra["has_lock"] = "poetry.lock" in names
        if not c.extra["has_lock"]:
            c.notes.append("no poetry.lock: dependency versions are resolved at build time and may change")
    elif "uv.lock" in names:
        c.unsupported = c.unsupported or "uv projects are not supported yet; export requirements.txt (uv export --no-dev > requirements.txt)"
    elif req is not None:
        c.package_manager = "pip"
    elif project or "setup.py" in names:
        c.package_manager = "pip (pyproject)"
        c.extra["copy_all_for_install"] = True
    else:
        c.unsupported = c.unsupported or "no requirements.txt or pyproject.toml dependencies were found"

    # framework and entry point
    fw = next((f for f in ("django", "fastapi", "flask", "streamlit", "sanic", "aiohttp", "tornado", "starlette") if f in c.deps), "")
    c.framework = fw
    if "celery" in c.deps and not fw:
        c.kind = "worker"
    srcs = _sources(d, (".py",))
    texts = {p: (rd.read(p, 128 * 1024) or "") for p in srcs}
    mod = lambda p: ".".join(p.relative_to(d).with_suffix("").parts)  # noqa: E731
    entry_file = None
    if fw == "django":
        wsgi = next((p for p in srcs if p.name == "wsgi.py"), None)
        if wsgi:
            c.entry = f"{mod(wsgi)}:application"
            entry_file = wsgi
        else:
            c.notes.append("Django detected but no wsgi.py was found")
    elif fw in ("fastapi", "flask"):
        cls = "FastAPI" if fw == "fastapi" else "Flask"
        for p, t in texts.items():
            m = re.search(rf"^(\w+)\s*(?::[^=\n]+)?=\s*{cls}\(", t, re.M)
            if m:
                c.entry, entry_file = f"{mod(p)}:{m.group(1)}", p
                break
        if not c.entry and fw == "flask":
            for p, t in texts.items():
                if re.search(r"^def create_app\(", t, re.M):
                    c.entry, entry_file = f"{mod(p)}:create_app()", p
                    break
    elif fw == "streamlit":
        entry_file = next((p for p, t in texts.items() if re.search(r"^\s*import streamlit|^\s*from streamlit", t, re.M)), None)
        if entry_file:
            c.entry = str(entry_file.relative_to(d))
    if not c.entry and not fw:
        guess = next((n for n in ("main.py", "app.py", "run.py", "server.py", "__main__.py") if n in names), "")
        if not guess:  # any script that runs itself, preferring names that suggest the main program
            runnable = [p for p, t in texts.items() if re.search(r"^if\s+__name__\s*==\s*['\"]__main__['\"]", t, re.M)
                        and "test" not in p.name.lower()]
            runnable.sort(key=lambda p: (len(p.relative_to(d).parts), not re.search(r"server|main|app|run|serve", p.name), p.name))
            guess = str(runnable[0].relative_to(d)) if runnable else ""
        c.entry = guess
    if not c.entry and c.kind != "worker":
        c.notes.append("could not find the entry point; the CMD in the Dockerfile needs checking")
        c.confidence = "low"
    text = texts.get(entry_file, "") if entry_file else (rd.read(d / c.entry) or "" if c.entry and "." in c.entry and ":" not in c.entry else "")
    found_port = _port_in(text)
    c.port = found_port or DEFAULT_PORTS.get(fw, 8000)
    c.extra["port_guessed"] = not found_port
    c.start_cmd = f"gunicorn/uvicorn/python on port {c.port}" if c.entry else ""
    c.services = _services(c.deps)
    for dep, hint in (("psycopg2", "psycopg2 compiles against libpq; the Dockerfile installs build and runtime libraries "
                                   "(psycopg2-binary avoids this)"),
                      ("mysqlclient", "mysqlclient compiles against the MySQL client library; the Dockerfile installs build "
                                      "and runtime libraries")):
        if dep in c.deps:
            c.notes.append(hint)
    return c


# ----------------------------------------------------------------------------------------------- Node
NODE_LTS = [18, 20, 22, 24]


def _node_major(spec: str):
    """Pick an LTS major from an engines/.nvmrc spec. Returns (major, note)."""
    nums = [int(x) for x in re.findall(r"(\d+)", spec or "")]
    if not nums:
        return 22, "no Node version is declared; using 22 (declare one in .nvmrc or package.json engines)"
    if "||" in spec:
        want = max(nums[:: 3] if len(nums) > 3 else nums)
    elif spec.strip().startswith((">=", ">")):
        want = max(nums[0], 22)
    else:
        want = nums[0]
    pick = next((m for m in NODE_LTS if m >= want), NODE_LTS[-1])
    lt = re.search(r"<\s*=?\s*(\d+)", spec)
    if lt and pick >= int(lt.group(1)):
        below = [m for m in NODE_LTS if m < int(lt.group(1))]
        pick = below[-1] if below else pick
    return pick, ""


def _node(rd: _Reader, d: Path, rel: str, names: set):
    c = Component(rel, "node")
    try:
        pkg = json.loads(rd.read(d / "package.json") or "{}")
    except ValueError:
        pkg = {}
        c.notes.append("package.json could not be parsed")
    scripts = pkg.get("scripts", {}) or {}
    deps = sorted({*(pkg.get("dependencies") or {}), *(pkg.get("devDependencies") or {})})
    c.deps = deps
    has = lambda *n: any(x in deps for x in n)  # noqa: E731

    lock = [f for f in ("package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "bun.lock") if f in names]
    pm_field = str(pkg.get("packageManager", ""))
    if "pnpm-lock.yaml" in lock or pm_field.startswith("pnpm"):
        c.package_manager = "pnpm"
    elif "yarn.lock" in lock or pm_field.startswith("yarn"):
        c.package_manager = "yarn"
        if ".yarnrc.yml" in names or re.match(r"yarn@([2-9]|\d{2})", pm_field):
            c.unsupported = "Yarn 2+ (Berry) projects are not supported yet"
    elif any(x.startswith("bun") for x in lock):
        c.unsupported = "Bun projects are not supported yet"
        c.package_manager = "bun"
    else:
        c.package_manager = "npm"
    c.extra["lock_files"] = [f for f in lock if f in ("package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml")]
    if not c.extra["lock_files"]:
        c.notes.append("no lockfile: dependency versions are resolved at build time and may change")
        c.confidence = "medium"

    spec = str(((pkg.get("engines") or {}).get("node")) or "")
    for f in (".nvmrc", ".node-version"):
        if f in names:
            spec = (rd.read(d / f) or "").strip() or spec
    major, note = _node_major(spec)
    c.runtime_version = str(major)
    if note:
        c.notes.append(note)
        c.confidence = "medium"
    native = [x for x in ("sharp", "bcrypt", "canvas", "sqlite3", "better-sqlite3", "node-sass", "argon2") if x in deps]
    c.extra["variant"] = "bookworm-slim" if native else "alpine"
    if native:
        c.notes.append(f"native modules ({', '.join(native)}) need glibc and build tools, so a Debian-based image is used")
    if "prisma" in deps or "@prisma/client" in deps:
        c.notes.append("Prisma detected: add `npx prisma generate` to the build stage and make sure OpenSSL is available; review the Dockerfile")
        c.confidence = "medium"

    fw_order = [("next", "next"), ("nuxt", "nuxt"), ("@nestjs/core", "nestjs"), ("@sveltejs/kit", "sveltekit"), ("astro", "astro"),
                ("@remix-run/node", "remix"), ("@angular/core", "angular"), ("react-scripts", "react (CRA)"),
                ("@vue/cli-service", "vue (CLI)"), ("gatsby", "gatsby"), ("vite", "vite"), ("express", "express"),
                ("fastify", "fastify"), ("koa", "koa"), ("@hapi/hapi", "hapi"), ("hono", "hono")]
    c.framework = next((label for dep, label in fw_order if dep in deps), "")
    c.services = _services(deps)
    c.build_cmd = "npm run build" if "build" in scripts else ""
    ts = has("typescript") or "tsconfig.json" in names
    c.extra.update(build_script="build" in scripts, public="public" in {e.name for e in os.scandir(d) if e.is_dir()})

    if c.framework in ("nuxt", "sveltekit", "astro", "remix"):
        c.unsupported = c.unsupported or f"{c.framework} (server-rendered framework) needs framework-specific build output; use search_dockerfiles for examples"
    static = c.framework in ("angular", "react (CRA)", "vue (CLI)", "gatsby") or (c.framework == "vite" and not has("express", "fastify", "koa", "@nestjs/core"))
    if static:
        c.kind, c.port = "static", 8080
        out = {"react (CRA)": "build", "gatsby": "public"}.get(c.framework, "dist")
        if c.framework == "vite":
            cfg = next((rd.read(d / n) for n in ("vite.config.ts", "vite.config.js", "vite.config.mjs") if n in names), "") or ""
            m = re.search(r"outDir\s*:\s*['\"]([^'\"]+)['\"]", cfg)
            out = m.group(1) if m else "dist"
        if c.framework == "angular":
            ang = {}
            try:
                ang = json.loads(rd.read(d / "angular.json") or "{}")
            except ValueError:
                pass
            proj = next(iter((ang.get("projects") or {}).values()), {})
            opts = ((proj.get("architect") or {}).get("build") or {})
            o = (opts.get("options") or {}).get("outputPath")
            base = o.get("base") if isinstance(o, dict) else o
            out = (base or "dist") + ("/browser" if isinstance(o, str) and "application" in str(opts.get("builder", "")) else "")
            if not base:
                c.notes.append("could not read the Angular output path from angular.json; check the COPY --from=build line")
                c.confidence = "medium"
        c.extra["out_dir"] = out.strip("./") or "dist"
        c.start_cmd = "nginx serves the built files"
        if not c.extra["build_script"]:
            c.unsupported = c.unsupported or "no \"build\" script in package.json"
        return c

    # servers
    main_field = str(pkg.get("main") or "")
    start = scripts.get("start:prod") or scripts.get("start") or ""
    m = re.match(r"^node\s+([\w./-]+)\s*$", start.strip())
    argv = ["node", m.group(1)] if m else None
    if not argv and main_field and c.framework != "next":
        argv = ["node", main_field]
    if not argv and c.framework != "next":
        guess = next((f for f in ("server.js", "index.js", "app.js", "main.js", "src/index.js", "src/server.js") if (d / f).is_file()), "")
        argv = ["node", guess] if guess and not (ts and "build" in scripts) else None
    compiled = c.framework == "nestjs" or (ts and "build" in scripts and c.framework != "next")
    if c.framework == "next":
        cfg = next((rd.read(d / n) for n in ("next.config.js", "next.config.mjs", "next.config.ts") if n in names), "") or ""
        c.extra["standalone"] = bool(re.search(r"output\s*:\s*['\"]standalone['\"]", cfg))
        c.extra["next_configs"] = [n for n in ("next.config.js", "next.config.mjs", "next.config.ts") if n in names]
        c.port, c.start_cmd = 3000, "next start" if not c.extra["standalone"] else "node server.js (standalone output)"
        if not c.extra["build_script"]:
            c.unsupported = c.unsupported or "no \"build\" script in package.json"
        return c
    if compiled:
        out = "dist"
        tsc = rd.read(d / "tsconfig.json") or ""
        m2 = re.search(r"\"outDir\"\s*:\s*\"([^\"]+)\"", tsc)
        if m2:
            out = m2.group(1).strip("./") or "dist"
        c.extra.update(compiled=True, out_dir=out)
        if not argv and c.framework == "nestjs":
            argv = ["node", f"{out}/main.js"]
        if not c.extra["build_script"]:
            c.unsupported = c.unsupported or "TypeScript project without a \"build\" script"
    if not argv:
        argv = ["npm", "start"]
        c.notes.append("could not find a plain `node <file>` start command, so the container runs `npm start` "
                       "(npm does not forward stop signals; consider switching CMD to node <file>)")
        c.confidence = "medium" if c.confidence == "high" else c.confidence
        if not start:
            c.unsupported = c.unsupported or "no start script and no entry file (server.js, index.js, app.js) were found"
    c.entry, c.start_cmd = " ".join(argv), " ".join(argv)
    c.extra["argv"] = argv
    sample = [rd.read(d / f) or "" for f in (argv[1] if len(argv) > 1 else "", "src/main.ts", "src/index.ts", "src/server.ts", "server.js", "index.js", "app.js") if f and (d / f).is_file()]
    found_port = next((p for p in map(_port_in, sample) if p), 0)
    c.port = found_port or 3000
    c.extra["port_guessed"] = not found_port
    return c


# ------------------------------------------------------------------------------------------------- Go
def _go(rd: _Reader, d: Path, rel: str, names: set):
    c = Component(rel, "go", package_manager="go modules")
    mod = rd.read(d / "go.mod") or ""
    m = re.search(r"^go\s+(\d+\.\d+)", mod, re.M)
    c.runtime_version = m.group(1) if m else "1.22"
    if not m:
        c.notes.append("go.mod has no go directive; using 1.22")
        c.confidence = "medium"
    c.deps = sorted(set(re.findall(r"^\s*(?:require\s+)?([\w.-]+\.[\w.-]+/[\w./-]+)\s+v", mod, re.M)))
    c.framework = next((n for k, n in (("gin-gonic/gin", "gin"), ("labstack/echo", "echo"), ("gofiber/fiber", "fiber"),
                                       ("go-chi/chi", "chi"), ("gorilla/mux", "gorilla/mux")) if k in mod), "")
    c.services = _services(c.deps)
    c.extra["has_sum"] = "go.sum" in names
    def main_file(folder: Path):
        """The .go file that holds `package main` and `func main()` (usually main.go, but not always)."""
        try:
            candidates = sorted(f for f in folder.iterdir() if f.suffix == ".go" and not f.name.endswith("_test.go"))
        except OSError:
            return None
        candidates.sort(key=lambda f: f.name != "main.go")
        for f in candidates:
            t = rd.read(f) or ""
            if re.search(r"^package main\b", t, re.M) and re.search(r"^func main\(\)", t, re.M):
                return f
        return None

    mains, main_src = [], {}
    if main_file(d):
        mains.append(".")
        main_src["."] = main_file(d)
    cmd = d / "cmd"
    if cmd.is_dir():
        for sub in sorted(x for x in cmd.iterdir() if x.is_dir()):
            if main_file(sub):
                mains.append(f"./cmd/{sub.name}")
                main_src[f"./cmd/{sub.name}"] = main_file(sub)
    if not mains:
        c.unsupported = "no main package was found (main.go at the root or cmd/<name>/main.go)"
        return c
    c.extra["target"] = mains[0]
    c.entry = c.start_cmd = mains[0]
    if len(mains) > 1:
        c.notes.append(f"several main packages found ({', '.join(mains)}); the Dockerfile builds {mains[0]}")
    src = rd.read(main_src[mains[0]]) or ""
    c.port = _port_in(src) or 8080
    c.extra["port_guessed"] = not _port_in(src)
    cgo = bool(re.search(r"^import\s+\"C\"|^\s*\"C\"$", src, re.M)) or any(k in mod for k in ("mattn/go-sqlite3", "confluent-kafka-go"))
    c.extra["cgo"] = cgo
    if cgo:
        c.notes.append("cgo is needed (C dependency detected), so a glibc runtime image is used instead of a static one")
    return c


# ----------------------------------------------------------------------------------------------- Java
def _lts(n: int, floor: int = 8):
    n = max(n, floor)
    return next((x for x in (8, 11, 17, 21) if x >= n), 21)


def _java(rd: _Reader, d: Path, rel: str, names: set):
    c = Component(rel, "java")
    maven = "pom.xml" in names
    text = rd.read(d / ("pom.xml" if maven else ("build.gradle.kts" if "build.gradle.kts" in names else "build.gradle"))) or ""
    c.package_manager = "maven" if maven else "gradle"
    boot = bool(re.search(r"spring-boot-starter-parent|spring-boot-maven-plugin|org\.springframework\.boot", text))
    c.framework = "spring boot" if boot else ""
    want = 0
    for rx in (r"<java\.version>\s*(?:1\.)?(\d+)", r"<maven\.compiler\.(?:release|source|target)>\s*(?:1\.)?(\d+)", r"<release>\s*(\d+)",
               r"JavaVersion\.VERSION_(?:1_)?(\d+)", r"jvmToolchain\(\s*(\d+)", r"JavaLanguageVersion\.of\(\s*(\d+)",
               r"sourceCompatibility\s*=\s*['\"]?(?:1\.)?(\d+)"):
        m = re.search(rx, text)
        if m:
            want = int(m.group(1))
            break
    parent = re.search(r"spring-boot-starter-parent</artifactId>\s*<version>\s*(\d+)\.", text)
    plugin = re.search(r"org\.springframework\.boot['\"]?\)?\s*(?:version)?\s*['\"](\d+)\.", text)
    boot_major = int((parent or plugin).group(1)) if (parent or plugin) else 0
    floor = 17 if boot_major >= 3 else 8
    v = _lts(want or (17 if boot_major >= 3 else 21), floor)
    c.runtime_version = str(v)
    if not want:
        c.notes.append(f"no Java version is declared; using {v}")
        c.confidence = "medium"
    elif want > 21:
        c.notes.append(f"Java {want} is declared; the newest LTS image used here is 21")
    c.deps = sorted(set(re.findall(r"<artifactId>([\w.-]+)</artifactId>", text)))
    c.services = _services(c.deps + re.findall(r"['\"][\w.-]+:([\w.-]+):", text))
    if not boot:
        c.unsupported = "only Spring Boot projects have a template so far (plain, Quarkus and Micronaut builds differ)"
        return c
    c.extra["has_src"] = (d / "src").is_dir()
    if maven and "<modules>" in text:
        c.unsupported = "multi-module Maven project: run again with path set to the module that builds the application"
        return c
    if not c.extra["has_src"]:
        c.unsupported = "no src/ folder next to the build file"
        return c
    if maven and re.search(r"<packaging>\s*war", text):
        c.unsupported = "WAR packaging needs a servlet container image; not supported yet"
        return c
    actuator = "spring-boot-starter-actuator" in text
    c.extra["actuator"] = actuator
    c.build_cmd = "mvn package -DskipTests" if maven else "gradle bootJar -x test"
    c.entry = c.start_cmd = "java -jar app.jar"
    port = 0
    for f in ("src/main/resources/application.properties", "src/main/resources/application.yml", "src/main/resources/application.yaml"):
        t = rd.read(d / f) or ""
        port = port or _port_in(t) or (lambda m: int(m.group(1)) if m else 0)(re.search(r"^server:\s*\n(?:[ \t]+.*\n)*?[ \t]+port:\s*(\d+)", t, re.M))
    c.port = port or 8080
    if not actuator:
        c.notes.append("spring-boot-starter-actuator is not a dependency, so the image has no HEALTHCHECK (add it for /actuator/health)")
    return c


def _other(rel: str, language: str, why: str) -> Component:
    return Component(rel, language, unsupported=why)


def _use_existing_dockerfile(rd: _Reader, d: Path, c: Component):
    """A port declared in the project's own Dockerfile beats a guess; otherwise say that the port is a default."""
    if c.unsupported or c.kind == "static":
        return
    text = rd.read(d / "Dockerfile") or ""
    m = re.search(r"^\s*EXPOSE\s+(\d{2,5})", text, re.M | re.I)
    if m and 1 <= int(m.group(1)) <= 65535:
        c.port = int(m.group(1))
        c.extra.update(port_from_dockerfile=True, port_guessed=False)
        c.notes.append(f"port {c.port} was taken from the EXPOSE line of the existing Dockerfile")
        if c.port < 1024:
            c.notes.append(f"port {c.port} is privileged: a non-root container can bind it on plain Docker but usually not on "
                           "Kubernetes; consider moving the app to a port above 1024")
    elif c.extra.get("port_guessed"):
        c.notes.append(f"port {c.port} is a default: it was not found in the code. If your app listens elsewhere (often set through "
                       "the PORT environment variable), change EXPOSE, the HEALTHCHECK and the CMD")
        c.confidence = "medium" if c.confidence == "high" else c.confidence


# -------------------------------------------------------------------------------------------- scanning
def scan(root: Path) -> ProjectScan:
    root = root.resolve()
    rd = _Reader(root)
    comps = []
    result = ProjectScan(root, comps)
    for d, rel, names in _walk(root):
        if d == root:
            result.has_dockerfile = any(n == "Dockerfile" or n.startswith("Dockerfile.") or n.endswith(".Dockerfile") for n in names)
            result.has_dockerignore = ".dockerignore" in names
            result.has_compose = any(re.match(r"(docker-)?compose(\..+)?\.ya?ml$", n) for n in names)
        py_ok = ("requirements.txt" in names or "Pipfile" in names or "setup.py" in names
                 or ("pyproject.toml" in names and re.search(r"^\[(project|tool\.poetry)\]", rd.read(d / "pyproject.toml") or "", re.M)))
        if "package.json" in names:
            comps.append(_node(rd, d, rel, names))
        if py_ok:
            comps.append(_python(rd, d, rel, names))
        if "go.mod" in names:
            comps.append(_go(rd, d, rel, names))
        if "pom.xml" in names or "build.gradle" in names or "build.gradle.kts" in names:
            comps.append(_java(rd, d, rel, names))
        for fname, lang in (("Cargo.toml", "rust"), ("Gemfile", "ruby"), ("composer.json", "php")):
            if fname in names:
                comps.append(_other(rel, lang, f"{lang} has no Dockerfile template yet; use search_dockerfiles for examples"))
        if any(n.endswith((".csproj", ".fsproj")) for n in names):
            comps.append(_other(rel, "dotnet", ".NET has no Dockerfile template yet; use search_dockerfiles for examples"))
    for c in comps:
        _use_existing_dockerfile(rd, root / c.path, c)
    result.components = comps
    result.skipped = rd.skipped
    return result
