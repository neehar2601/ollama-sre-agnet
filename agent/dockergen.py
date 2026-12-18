"""
Turn a detected project component into a production-style, multi-stage Dockerfile and .dockerignore.

These are deterministic templates, not model output, so the structure is always sound: pinned base image
tags, dependency-cache-friendly layer order, a slim runtime stage, an unprivileged user and a HEALTHCHECK
where the runtime image allows one. The agent can still adapt the result for unusual projects.
"""
import re
from dataclasses import dataclass, field

from .projectscan import Component


class Unsupported(Exception):
    pass


@dataclass
class Generated:
    files: dict  # file name -> content, relative to the component folder
    notes: list = field(default_factory=list)
    port: int = 0
    image: str = "app"


def _join(*blocks) -> str:
    return "\n".join(b for b in blocks if b is not None).strip() + "\n"


def _stage(*lines) -> str:
    return "\n".join(x for x in lines if x is not None) + "\n"


def _json(argv) -> str:
    return "[" + ", ".join('"' + a.replace("\\", "\\\\").replace('"', '\\"') + '"' for a in argv) + "]"


COMMON_IGNORE = [".git", ".gitignore", "Dockerfile*", ".dockerignore", "docker-compose*.yml", "compose*.yaml", ".env", ".env.*",
                 "!.env.example", ".vscode", ".idea", ".DS_Store", ".agent-backups", ".agent-repos"]
LANG_IGNORE = {
    "python": ["__pycache__/", "*.pyc", ".venv/", "venv/", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", "*.egg-info/"],
    "node": ["node_modules", "npm-debug.log*", "yarn-error.log", ".next", "dist", "build", "coverage"],
    "go": ["bin/", "*.test", "*.out"],
    "java": ["target/", "build/", ".gradle/", "*.iml"],
}


def _ignore(language: str) -> str:
    return "\n".join(COMMON_IGNORE + LANG_IGNORE.get(language, [])) + "\n"


# ------------------------------------------------------------------------------------------------ Python
SYSTEM_LIBS = {
    "psycopg2": (["gcc", "libpq-dev"], ["libpq5"]),
    "mysqlclient": (["gcc", "default-libmysqlclient-dev", "pkg-config"], ["libmariadb3"]),
}


def _apt(packages) -> str:
    return ("RUN apt-get update \\\n && apt-get install -y --no-install-recommends " + " ".join(packages) +
            " \\\n && rm -rf /var/lib/apt/lists/*")


def _py_cmd(c: Component):
    fw, e, port = c.framework, c.entry, c.port
    if fw in ("django", "flask") and e:
        return ["gunicorn", "--bind", f"0.0.0.0:{port}", e], "gunicorn"
    if fw == "fastapi" and e:
        return ["uvicorn", e, "--host", "0.0.0.0", "--port", str(port)], "uvicorn"
    if fw == "streamlit" and e:
        return ["streamlit", "run", e, f"--server.port={port}", "--server.address=0.0.0.0"], None
    if e and ":" not in e:
        return ["python", e], None
    raise Unsupported("no entry point was found for this Python project")


def _python(c: Component, name: str) -> Generated:
    if c.kind == "worker" and not c.entry:
        raise Unsupported("this looks like a background worker without an entry point")
    cmd, server = _py_cmd(c)
    v, port = c.runtime_version, c.port
    build_libs = sorted({p for d, (b, r) in SYSTEM_LIBS.items() if d in c.deps for p in b})
    run_libs = sorted({p for d, (b, r) in SYSTEM_LIBS.items() if d in c.deps for p in r})
    g = Generated({}, list(c.notes), port, name)
    extra_pkg = server if server and server not in c.deps else None
    if extra_pkg:
        g.notes.append(f"{extra_pkg} is not in your dependencies; the Dockerfile installs the latest release. "
                       f"Add it to your dependency file to pin the version")
    poetry = c.package_manager == "poetry"
    if poetry:
        venv, copy_in = "/app/.venv", ["pyproject.toml"] + (["poetry.lock"] if c.extra.get("has_lock") else [])
        builder = [
            f"FROM python:{v}-slim AS builder",
            "ENV PIP_NO_CACHE_DIR=1 \\\n    PIP_DISABLE_PIP_VERSION_CHECK=1 \\\n    POETRY_NO_INTERACTION=1 \\\n    POETRY_VIRTUALENVS_IN_PROJECT=1",
            _apt(build_libs) if build_libs else None,
            "WORKDIR /app",
            "RUN pip install poetry",
            f"COPY {' '.join(copy_in)} ./",
            "RUN poetry install --only main --no-root",
            f"RUN {venv}/bin/pip install {extra_pkg}" if extra_pkg else None,
        ]
    else:
        venv = "/opt/venv"
        pip_target = "-r requirements.txt" if c.package_manager == "pip" else "."
        copy_all = c.extra.get("copy_all_for_install")
        builder = [
            f"FROM python:{v}-slim AS builder",
            "ENV PIP_NO_CACHE_DIR=1 \\\n    PIP_DISABLE_PIP_VERSION_CHECK=1",
            _apt(build_libs) if build_libs else None,
            "WORKDIR /app",
            f"RUN python -m venv {venv}",
            f'ENV PATH="{venv}/bin:$PATH"',
            "COPY . ." if copy_all else "COPY requirements.txt ./",
            f"RUN pip install {pip_target}",
            f"RUN pip install {extra_pkg}" if extra_pkg else None,
        ]
    final = [
        f"FROM python:{v}-slim",
        f'ENV PYTHONDONTWRITEBYTECODE=1 \\\n    PYTHONUNBUFFERED=1 \\\n    PATH="{venv}/bin:$PATH"',
        _apt(run_libs) if run_libs else None,
        "RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app",
        "WORKDIR /app",
        f"COPY --from=builder {venv} {venv}",
        "COPY --chown=app:app . .",
        "USER app",
        f"EXPOSE {port}",
        "HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \\\n"
        f"  CMD python -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 2)\"",
        f"CMD {_json(cmd)}",
    ]
    g.files = {"Dockerfile": _join("\n".join(x for x in builder if x) + "\n", "\n".join(x for x in final if x) + "\n"),
               ".dockerignore": _ignore("python")}
    if c.framework == "django":
        g.notes.append("Django: static files are not collected or served. Add WhiteNoise or a front proxy, and set ALLOWED_HOSTS")
    return g


# -------------------------------------------------------------------------------------------------- Node
def _pm(c: Component) -> dict:
    pm, locked = c.package_manager, bool(c.extra.get("lock_files"))
    if pm == "pnpm":
        pre = "corepack enable pnpm && "
        return {"all": pre + ("pnpm install --frozen-lockfile" if locked else "pnpm install"),
                "prod": pre + ("pnpm install --frozen-lockfile --prod" if locked else "pnpm install --prod"), "build": "pnpm run build"}
    if pm == "yarn":
        return {"all": "yarn install --frozen-lockfile" if locked else "yarn install",
                "prod": "yarn install --frozen-lockfile --production" if locked else "yarn install --production", "build": "yarn build"}
    return {"all": "npm ci" if locked else "npm install", "prod": "npm ci --omit=dev" if locked else "npm install --omit=dev",
            "build": "npm run build"}


def _node_health(port: int) -> str:
    return ("HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \\\n"
            f"  CMD node -e \"require('net').connect({port},'127.0.0.1').on('connect',()=>process.exit(0)).on('error',()=>process.exit(1))\"")


def _node(c: Component, name: str) -> Generated:
    major, variant, port = c.runtime_version, c.extra.get("variant", "alpine"), c.port
    img = f"node:{major}-{variant}"
    cmds = _pm(c)
    manifests = " ".join(["package.json"] + c.extra.get("lock_files", []))
    g = Generated({}, list(c.notes), port, name)
    g.files[".dockerignore"] = _ignore("node")

    if c.kind == "static":
        out = c.extra["out_dir"]
        g.port = 8080
        g.files["nginx.default.conf"] = ("server {\n  listen 8080;\n  root /usr/share/nginx/html;\n  index index.html;\n\n"
                                         "  location / {\n    try_files $uri $uri/ /index.html;\n  }\n}\n")
        g.files["Dockerfile"] = _join(
            _stage(f"FROM {img} AS build", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['all']}", "COPY . .",
                   f"RUN {cmds['build']}"),
            _stage("FROM nginxinc/nginx-unprivileged:1.27-alpine",
                   "COPY nginx.default.conf /etc/nginx/conf.d/default.conf",
                   f"COPY --from=build /app/{out} /usr/share/nginx/html",
                   "USER nginx", "EXPOSE 8080",
                   "HEALTHCHECK --interval=30s --timeout=3s --retries=3 \\\n  CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1",
                   'CMD ["nginx", "-g", "daemon off;"]'))
        g.notes.append(f"static site: built files are taken from /app/{out}; nginx serves them with a single-page-app fallback to index.html")
        return g

    if c.framework == "next":
        public = c.extra.get("public")
        cfgs = c.extra.get("next_configs", [])
        build = _stage(f"FROM {img} AS build", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['all']}", "COPY . .",
                       "ENV NEXT_TELEMETRY_DISABLED=1", f"RUN {cmds['build']}")
        if c.extra.get("standalone"):
            run = _stage(f"FROM {img}", "ENV NODE_ENV=production \\\n    NEXT_TELEMETRY_DISABLED=1 \\\n    HOSTNAME=0.0.0.0 \\\n    "
                         f"PORT={port}", "WORKDIR /app",
                         "COPY --from=build --chown=node:node /app/.next/standalone ./",
                         "COPY --from=build --chown=node:node /app/.next/static ./.next/static",
                         "COPY --from=build --chown=node:node /app/public ./public" if public else None,
                         "USER node", f"EXPOSE {port}", _node_health(port), 'CMD ["node", "server.js"]')
            g.files["Dockerfile"] = _join(build, run)
        else:
            deps = _stage(f"FROM {img} AS prod-deps", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['prod']}")
            run = _stage(f"FROM {img}", "ENV NODE_ENV=production \\\n    NEXT_TELEMETRY_DISABLED=1", "WORKDIR /app",
                         "COPY --from=prod-deps --chown=node:node /app/node_modules ./node_modules",
                         "COPY --from=build --chown=node:node /app/.next ./.next",
                         "COPY --from=build --chown=node:node /app/public ./public" if public else None,
                         f"COPY --chown=node:node package.json {' '.join(cfgs)} ./".replace("  ", " "),
                         "USER node", f"EXPOSE {port}", _node_health(port),
                         f'CMD ["node_modules/.bin/next", "start", "-p", "{port}"]')
            g.files["Dockerfile"] = _join(build, deps, run)
            g.notes.append("Next.js without output: 'standalone' ships node_modules in the image; set output: 'standalone' in "
                           "next.config for a much smaller image")
        return g

    argv = c.extra["argv"]
    node_env = "ENV NODE_ENV=production" + (f" \\\n    PORT={port}" if c.extra.get("port_from_dockerfile") else "")
    if c.extra.get("compiled"):
        out = c.extra["out_dir"]
        g.files["Dockerfile"] = _join(
            _stage(f"FROM {img} AS build", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['all']}", "COPY . .", f"RUN {cmds['build']}"),
            _stage(f"FROM {img} AS prod-deps", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['prod']}"),
            _stage(f"FROM {img}", node_env, "WORKDIR /app",
                   "COPY --from=prod-deps --chown=node:node /app/node_modules ./node_modules",
                   f"COPY --from=build --chown=node:node /app/{out} ./{out}",
                   "COPY --chown=node:node package.json ./",
                   "USER node", f"EXPOSE {port}", _node_health(port), f"CMD {_json(argv)}"))
        return g
    g.files["Dockerfile"] = _join(
        _stage(f"FROM {img} AS deps", "WORKDIR /app", f"COPY {manifests} ./", f"RUN {cmds['prod']}"),
        _stage(f"FROM {img}", node_env, "WORKDIR /app",
               "COPY --from=deps --chown=node:node /app/node_modules ./node_modules",
               "COPY --chown=node:node . .", "USER node", f"EXPOSE {port}", _node_health(port), f"CMD {_json(argv)}"))
    return g


# ---------------------------------------------------------------------------------------------------- Go
def _go(c: Component, name: str) -> Generated:
    cgo, v, port, target = c.extra.get("cgo"), c.runtime_version, c.port, c.extra["target"]
    builder = f"golang:{v}-bookworm" if cgo else f"golang:{v}-alpine"
    runtime = "gcr.io/distroless/base-debian12:nonroot" if cgo else "gcr.io/distroless/static-debian12:nonroot"
    mods = "go.mod go.sum" if c.extra.get("has_sum") else "go.mod"
    g = Generated({}, list(c.notes), port, name)
    g.files["Dockerfile"] = _join(
        _stage(f"FROM {builder} AS build", "WORKDIR /src", f"COPY {mods} ./", "RUN go mod download", "COPY . .",
               f"RUN CGO_ENABLED={'1' if cgo else '0'} go build -trimpath -ldflags=\"-s -w\" -o /out/app {target}"),
        _stage(f"FROM {runtime}", "COPY --from=build /out/app /app", "USER nonroot", f"EXPOSE {port}", 'ENTRYPOINT ["/app"]'))
    g.files[".dockerignore"] = _ignore("go")
    g.notes.append("no HEALTHCHECK: the distroless runtime has no shell or curl. Use Kubernetes probes or have the app expose a "
                   "health endpoint and check it from outside")
    return g


# -------------------------------------------------------------------------------------------------- Java
def _java(c: Component, name: str) -> Generated:
    v, port = c.runtime_version, c.port
    g = Generated({}, list(c.notes), port, name)
    run = [f"FROM eclipse-temurin:{v}-jre-alpine", "RUN addgroup -S app && adduser -S -u 10001 -G app app", "WORKDIR /app"]
    if c.package_manager == "maven":
        build = _stage(f"FROM maven:3.9-eclipse-temurin-{v} AS build", "WORKDIR /src", "COPY pom.xml ./",
                       "RUN mvn -B -q dependency:go-offline", "COPY src ./src", "RUN mvn -B -q package -DskipTests")
        run.append("COPY --from=build /src/target/*.jar app.jar")
    else:
        build = _stage(f"FROM gradle:8-jdk{v} AS build", "WORKDIR /home/gradle/src", "COPY --chown=gradle:gradle . .",
                       "RUN gradle --no-daemon -q bootJar -x test")
        run.append("COPY --from=build /home/gradle/src/build/libs/*.jar app.jar")
        g.notes.append("Gradle: the whole project is copied before building, so dependencies are not cached between builds")
    run += ["USER app", f"EXPOSE {port}"]
    if c.extra.get("actuator"):
        run.append(f"HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \\\n"
                   f"  CMD wget -q -O /dev/null http://127.0.0.1:{port}/actuator/health || exit 1")
    run.append('ENTRYPOINT ["java", "-XX:MaxRAMPercentage=75.0", "-jar", "app.jar"]')
    g.files["Dockerfile"] = _join(build, _stage(*run))
    g.files[".dockerignore"] = _ignore("java")
    g.notes.append("the JVM is limited to 75% of the container memory; set a memory limit on the container")
    return g


def generate(c: Component, project_name: str = "app") -> Generated:
    if c.unsupported:
        raise Unsupported(c.unsupported)
    name = re.sub(r"[^a-z0-9._-]+", "-", (project_name if c.path in (".", "") else c.path.split("/")[-1]).lower()).strip("-.") or "app"
    maker = {"python": _python, "node": _node, "go": _go, "java": _java}.get(c.language)
    if not maker:
        raise Unsupported(f"{c.language} has no Dockerfile template yet")
    g = maker(c, name)
    g.image = name
    return g
