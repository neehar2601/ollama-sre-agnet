"""Stack detection, Dockerfile generation, GitHub download and learning: offline tests with synthetic projects."""
import io
import json
import tarfile

import ollama
import pytest

from agent import config, dockergen, dockerlint, knowledge, projectscan, repofetch, tools


def put(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


PROJECTS = {
    "flask": {"requirements.txt": "flask==3.0.3\npsycopg2==2.9.9\n", ".python-version": "3.11\n",
              "app.py": "from flask import Flask\napp = Flask(__name__)\nif __name__ == '__main__':\n    app.run(host='0.0.0.0', port=5050)\n",
              ".env": "PORT=9999\nSECRET=hunter2\n"},
    "fastapi": {"requirements.txt": "fastapi\nuvicorn[standard]\n", "api/main.py": "from fastapi import FastAPI\napp: FastAPI = FastAPI()\n"},
    "django": {"requirements.txt": "django\ngunicorn\n", "manage.py": "", "mysite/wsgi.py": "application = None\n"},
    "poetry": {"pyproject.toml": "[tool.poetry]\nname='x'\n[tool.poetry.dependencies]\npython='^3.10'\nfastapi='*'\n", "poetry.lock": "",
               "main.py": "from fastapi import FastAPI\napp = FastAPI()\n"},
    "pyproject": {"pyproject.toml": "[project]\nname='x'\nrequires-python='>=3.9,<3.12'\ndependencies=['flask']\n",
                  "app.py": "from flask import Flask\napp = Flask(__name__)\n"},
    "express": {"package.json": json.dumps({"name": "api", "main": "server.js", "scripts": {"start": "node server.js"},
                                            "dependencies": {"express": "^4", "pg": "^8"}, "engines": {"node": ">=18"}}),
                "package-lock.json": "{}", "server.js": "app.listen(process.env.PORT || 4000)\n"},
    "nest": {"package.json": json.dumps({"scripts": {"build": "nest build", "start:prod": "node dist/main"},
                                         "dependencies": {"@nestjs/core": "^10"}, "devDependencies": {"typescript": "^5"}}),
             "package-lock.json": "{}", "tsconfig.json": "{}", "src/main.ts": "await app.listen(3001);\n"},
    "vite": {"package.json": json.dumps({"scripts": {"build": "vite build"}, "dependencies": {"react": "^18"}, "devDependencies": {"vite": "^5"}}),
             "pnpm-lock.yaml": "", "index.html": "<html></html>"},
    "next-standalone": {"package.json": json.dumps({"scripts": {"build": "next build"}, "dependencies": {"next": "14"}}),
                        "package-lock.json": "{}", "next.config.js": "module.exports = { output: 'standalone' }\n", "public/robots.txt": "x"},
    "next-classic": {"package.json": json.dumps({"scripts": {"build": "next build"}, "dependencies": {"next": "14"}}),
                     "yarn.lock": "", "next.config.js": "module.exports = {}\n"},
    "go": {"go.mod": "module example.com/svc\n\ngo 1.22\n\nrequire github.com/gin-gonic/gin v1.9.1\n", "go.sum": "",
           "main.go": "package main\nfunc main() { http.ListenAndServe(\":8081\", nil) }\n"},
    "go-cgo": {"go.mod": "module x\n\ngo 1.21\n\nrequire github.com/mattn/go-sqlite3 v1.14.0\n", "cmd/api/main.go": "package main\n\nfunc main() {}\n"},
    "maven": {"pom.xml": "<project><parent><artifactId>spring-boot-starter-parent</artifactId><version>3.2.0</version></parent>"
                         "<properties><java.version>21</java.version></properties><dependencies>"
                         "<artifactId>spring-boot-starter-actuator</artifactId></dependencies></project>",
              "src/main/resources/application.properties": "server.port=9090\n"},
    "maven-old-java": {"pom.xml": "<project><parent><artifactId>spring-boot-starter-parent</artifactId><version>3.1.0</version></parent>"
                                  "<properties><java.version>11</java.version></properties></project>", "src/x.txt": ""},
    "gradle": {"build.gradle": "plugins { id 'org.springframework.boot' version '3.1.0' }\nsourceCompatibility = '17'\n", "src/x.txt": ""},
}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKDIR", tmp_path.resolve())
    monkeypatch.setattr(config, "KNOWLEDGE_DIR", str(tmp_path / "kb"))
    knowledge._cache.update(key=None, index=None)
    tools.set_confirmer(None)
    yield
    tools.set_confirmer(None)


def project(tmp_path, name):
    return put(tmp_path / name, PROJECTS[name])


# ---- detection --------------------------------------------------------------------------------------
@pytest.mark.parametrize("spec, expected", [(">=3.9,<3.12", "3.11"), ("^3.10", "3.12"), ("~3.10", "3.10"), ("==3.9.*", "3.9"),
                                            (">=3.13", "3.13"), ("", "3.12"), ("3.11.4", "3.11"), (">=3.8", "3.12"), (">=3.99", "3.14")])
def test_python_version_choice(spec, expected):
    assert projectscan._py_version(spec) == expected


@pytest.mark.parametrize("spec, expected", [("", 22), (">=18", 22), ("^18.2.0", 18), ("18.x", 18), ("v20.11.0", 20), ("19", 20),
                                            (">=18 <21", 20), ("^16 || ^18 || ^20", 20), (">=30", 24)])
def test_node_version_choice(spec, expected):
    assert projectscan._node_major(spec)[0] == expected


def comp(tmp_path, name):
    return projectscan.scan(project(tmp_path, name)).primary()


def test_flask_detection_ignores_env_files(tmp_path):
    c = comp(tmp_path, "flask")
    assert (c.language, c.framework, c.entry, c.port, c.runtime_version) == ("python", "flask", "app:app", 5050, "3.11")
    assert c.services == ["postgres"] and c.package_manager == "pip"


def test_other_python_stacks(tmp_path):
    fa, dj, po = comp(tmp_path, "fastapi"), comp(tmp_path, "django"), comp(tmp_path, "poetry")
    assert (fa.framework, fa.entry, fa.port) == ("fastapi", "api.main:app", 8000)
    assert (dj.framework, dj.entry) == ("django", "mysite.wsgi:application")
    assert (po.package_manager, po.runtime_version) == ("poetry", "3.12")
    assert comp(tmp_path, "pyproject").runtime_version == "3.11"


def test_node_go_java_detection(tmp_path):
    ex, ne, vi = comp(tmp_path, "express"), comp(tmp_path, "nest"), comp(tmp_path, "vite")
    assert (ex.framework, ex.port, ex.runtime_version, ex.extra["argv"]) == ("express", 4000, "22", ["node", "server.js"])
    assert ex.services == ["postgres"]
    assert ne.extra["compiled"] and ne.extra["argv"] == ["node", "dist/main"] and ne.port == 3001
    assert (vi.kind, vi.package_manager, vi.extra["out_dir"], vi.port) == ("static", "pnpm", "dist", 8080)
    go, cgo = comp(tmp_path, "go"), comp(tmp_path, "go-cgo")
    assert (go.framework, go.port, go.extra["target"], go.extra["cgo"]) == ("gin", 8081, ".", False)
    assert cgo.extra["cgo"] and cgo.extra["target"] == "./cmd/api"
    mv, old, gr = comp(tmp_path, "maven"), comp(tmp_path, "maven-old-java"), comp(tmp_path, "gradle")
    assert (mv.runtime_version, mv.port, mv.extra["actuator"]) == ("21", 9090, True)
    assert old.runtime_version == "17"  # Spring Boot 3 needs Java 17 even though 11 was declared
    assert (gr.package_manager, gr.runtime_version) == ("gradle", "17")


def test_monorepo_and_unsupported(tmp_path):
    root = tmp_path / "mono"
    put(root / "backend", PROJECTS["flask"])
    put(root / "frontend", PROJECTS["vite"])
    scan = projectscan.scan(root)
    assert {c.path for c in scan.components} == {"backend", "frontend"}
    with pytest.raises(projectscan.ScanError, match="several components"):
        scan.primary()
    assert projectscan.scan(root / "backend").primary().framework == "flask"
    rust = put(tmp_path / "rust", {"Cargo.toml": "[package]\nname='x'\n"})
    with pytest.raises(dockergen.Unsupported, match="search_dockerfiles"):
        dockergen.generate(projectscan.scan(rust).primary())
    with pytest.raises(projectscan.ScanError, match="no recognizable"):
        projectscan.scan(put(tmp_path / "empty", {"README.md": "hi"})).primary()


def test_skip_dirs_and_broken_manifests(tmp_path):
    root = put(tmp_path / "p", {"package.json": "{ not json", "node_modules/x/package.json": "{}", "requirements.txt": "flask\n"})
    langs = sorted(c.language for c in projectscan.scan(root).components)
    assert langs == ["node", "python"]  # node_modules is not scanned; broken JSON does not crash


# ---- generation ---------------------------------------------------------------------------------------
def copy_sources_exist(dockerfile, directory, generated):
    for _line, kw, args in dockerlint.instructions(dockerfile):
        if kw != "COPY" or "--from=" in args:
            continue
        tokens = [t for t in args.split() if not t.startswith("--")]
        for src in tokens[:-1]:
            if src not in (".", "./") and not list(directory.glob(src)) and src not in generated:
                return src
    return None


@pytest.mark.parametrize("name", [n for n in PROJECTS])
def test_every_template_is_multistage_nonroot_lint_clean_and_copies_real_files(tmp_path, name):
    d = project(tmp_path, name)
    c = projectscan.scan(d).primary()
    g = dockergen.generate(c, d.name)
    text = g.files["Dockerfile"]
    assert text.count("\nFROM ") + text.startswith("FROM ") >= 2, "multi-stage"
    findings = dockerlint.lint(text)
    assert [f for f in findings if f.severity in ("error", "warn")] == [], dockerlint.format_findings(findings)
    assert copy_sources_exist(text, d, g.files) is None
    assert ".dockerignore" in g.files and f"EXPOSE {g.port}" in text


def test_generated_content_details(tmp_path):
    fl = dockergen.generate(comp(tmp_path, "flask"), "flask").files["Dockerfile"]
    assert "FROM python:3.11-slim AS builder" in fl and "libpq-dev" in fl and "libpq5" in fl and "RUN pip install gunicorn" in fl
    assert 'CMD ["gunicorn", "--bind", "0.0.0.0:5050", "app:app"]' in fl and "USER app" in fl
    ex = dockergen.generate(comp(tmp_path, "express"), "x").files["Dockerfile"]
    assert "FROM node:22-alpine AS deps" in ex and "npm ci --omit=dev" in ex and 'CMD ["node", "server.js"]' in ex and "USER node" in ex
    vi = dockergen.generate(comp(tmp_path, "vite"), "x")
    assert "corepack enable pnpm && pnpm install --frozen-lockfile" in vi.files["Dockerfile"] and "nginx.default.conf" in vi.files
    assert "USER nginx" in vi.files["Dockerfile"] and "/app/dist /usr/share/nginx/html" in vi.files["Dockerfile"]
    assert 'CMD ["node", "server.js"]' in dockergen.generate(comp(tmp_path, "next-standalone"), "x").files["Dockerfile"]
    classic = dockergen.generate(comp(tmp_path, "next-classic"), "x").files["Dockerfile"]
    assert "yarn install --frozen-lockfile --production" in classic and "next.config.js" in classic
    go = dockergen.generate(comp(tmp_path, "go"), "x").files["Dockerfile"]
    assert "golang:1.22-alpine" in go and "COPY go.mod go.sum ./" in go and "distroless/static-debian12:nonroot" in go and "CGO_ENABLED=0" in go
    assert "golang:1.21-bookworm" in dockergen.generate(comp(tmp_path, "go-cgo"), "x").files["Dockerfile"]
    mv = dockergen.generate(comp(tmp_path, "maven"), "x").files["Dockerfile"]
    assert "maven:3.9-eclipse-temurin-21" in mv and "eclipse-temurin:21-jre-alpine" in mv and "actuator/health" in mv
    assert "COPY --chown=gradle:gradle . ." in dockergen.generate(comp(tmp_path, "gradle"), "x").files["Dockerfile"]


# ---- the tools ----------------------------------------------------------------------------------------
def test_analyze_and_create_dockerfile_tools(tmp_path):
    project(tmp_path, "flask")
    report = tools.analyze_project("flask")
    assert "python / flask (pip)" in report and "port: 5050" in report and "hunter2" not in report
    tools.set_confirmer(lambda *a: True)
    out = tools.create_dockerfile("flask")
    assert "Wrote: flask/Dockerfile, flask/.dockerignore" in out and "docker build" in out and "-p 5050:5050" in out
    assert "FROM python:3.11-slim" in (tmp_path / "flask" / "Dockerfile").read_text()
    # an existing Dockerfile is never replaced
    (tmp_path / "flask" / "Dockerfile").write_text("FROM scratch\n")
    out2 = tools.create_dockerfile("flask")
    assert (tmp_path / "flask" / "Dockerfile").read_text() == "FROM scratch\n"
    assert (tmp_path / "flask" / "Dockerfile.generated").exists() and "Dockerfile.generated" in out2


def test_declined_write_stops_cleanly(tmp_path):
    project(tmp_path, "express")
    tools.set_confirmer(lambda *a: False)
    out = tools.create_dockerfile("express")
    assert "Wrote: nothing" in out and "declined" in out and not (tmp_path / "express" / "Dockerfile").exists()


def test_tool_errors_are_actionable(tmp_path):
    with pytest.raises(tools.ToolError, match="AGENT_WORKDIR"):
        tools.analyze_project("/etc")
    put(tmp_path / "mono" / "a", PROJECTS["flask"]); put(tmp_path / "mono" / "b", PROJECTS["vite"])
    with pytest.raises(tools.ToolError, match="several components"):
        tools.create_dockerfile("mono")
    put(tmp_path / "rs", {"Cargo.toml": "[package]\n"})
    with pytest.raises(tools.ToolError, match="write_file"):
        tools.create_dockerfile("rs")


# ---- GitHub download ----------------------------------------------------------------------------------
def make_tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "file":
                raw = data.encode() if isinstance(data, str) else data
                info.size, info.mode = len(raw), 0o755
                tar.addfile(info, io.BytesIO(raw))
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tar.addfile(info)
    return io.BytesIO(buf.getvalue())


@pytest.mark.parametrize("text, expected", [
    ("docker/awesome-compose", ("docker", "awesome-compose", "HEAD", "")),
    ("docker/awesome-compose@master", ("docker", "awesome-compose", "master", "")),
    ("https://github.com/docker/awesome-compose", ("docker", "awesome-compose", "HEAD", "")),
    ("https://github.com/docker/awesome-compose.git", ("docker", "awesome-compose", "HEAD", "")),
    ("github.com/docker/awesome-compose/tree/master/flask/app", ("docker", "awesome-compose", "master", "flask/app")),
])
def test_parse_repo(text, expected):
    assert repofetch.parse_repo(text) == expected


@pytest.mark.parametrize("bad", ["", "justaname", "../x/y", "/abs/path", "./a/b", "https://evil.example/a/b", "a/b/c",
                                 "https://github.com/a/b/tree/main/../../etc", "a/b@bad ref"])
def test_parse_repo_rejects(bad):
    with pytest.raises(ValueError):
        repofetch.parse_repo(bad)


def test_extraction_is_safe(tmp_path):
    members = [("r-main", "", "dir"), ("r-main/app", "", "dir"), ("r-main/app/run.sh", "#!/bin/sh\n", "file"),
               ("r-main/../evil.txt", "x", "file"), ("r-main/.git/config", "x", "file"), ("r-main/link", "", "link"),
               ("r-main/big.bin", b"0" * (repofetch.MAX_FILE_BYTES + 1), "file"), ("r-main/ok/Dockerfile", "FROM x\n", "file")]
    dest = tmp_path / "out"; dest.mkdir()
    files, _ = repofetch._extract(make_tar(members), dest)
    found = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    assert found == ["app/run.sh", "ok/Dockerfile"] and files == 2
    assert not (tmp_path / "evil.txt").exists() and not (dest / "link").exists()
    assert (dest / "app" / "run.sh").stat().st_mode & 0o111 == 0  # never executable


def test_extraction_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(repofetch, "MAX_FILES", 2)
    members = [(f"r-main/f{i}.txt", "x", "file") for i in range(3)]
    dest = tmp_path / "out"; dest.mkdir()
    with pytest.raises(ValueError, match="too large"):
        repofetch._extract(make_tar(members), dest)


def test_download_reuses_existing_copy_unless_refreshed(tmp_path, monkeypatch):
    first = [("r-main/a/Dockerfile", "FROM x\n", "file"), ("r-main/old.txt", "1", "file")]
    second = [("r-main/a/Dockerfile", "FROM y\n", "file")]
    queue = [make_tar(first), make_tar(second)]
    monkeypatch.setattr(repofetch, "_get", lambda url: queue.pop(0))
    res = repofetch.download("o", "n", "main", tmp_path)
    assert (res["path"] / "old.txt").exists() and not res["reused"]
    (res["path"] / "a" / "Dockerfile.generated").write_text("generated by the agent")
    again = repofetch.download("o", "n", "main", tmp_path, sub="a")  # no network call: the queue still holds one archive
    assert again["reused"] and len(queue) == 1 and (again["path"] / "Dockerfile.generated").exists()
    fresh = repofetch.download("o", "n", "main", tmp_path, sub="a", refresh=True)
    assert not fresh["reused"] and not (fresh["path"] / "Dockerfile.generated").exists() and not (tmp_path / ".agent-repos" / "o__n" / "old.txt").exists()
    with pytest.raises(ValueError, match="does not exist"):
        repofetch.download("o", "n", "main", tmp_path, sub="missing")
    assert repofetch.dest_dir(tmp_path, "o", "n", "feature/x").name == "o__n__feature-x"
    monkeypatch.setattr(repofetch, "_get", lambda url: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(OSError):
        repofetch.download("o", "other", "main", tmp_path)
    assert not list((tmp_path / ".agent-repos").glob(".*.part"))  # no half-downloaded leftovers


def test_fetch_tool_needs_approval_and_respects_readonly(tmp_path, monkeypatch):
    monkeypatch.setattr(repofetch, "_get", lambda url: make_tar([("r-main/Dockerfile", "FROM x\n", "file"), ("r-main/app.py", "x", "file")]))
    with pytest.raises(tools.ToolDeclined):
        tools.fetch_github_repo("acme/demo")
    assert not (tmp_path / ".agent-repos").exists()
    tools.set_confirmer(lambda *a: True)
    out = tools.fetch_github_repo("https://github.com/acme/demo")
    assert ".agent-repos/acme__demo" in out and "create_dockerfile" in out
    # a second request reuses the copy: no download, so no approval is asked for and generated files survive
    (tmp_path / ".agent-repos" / "acme__demo" / "Dockerfile.generated").write_text("mine")
    tools.set_confirmer(lambda *a: pytest.fail("a reused download must not ask for approval"))
    again = tools.fetch_github_repo("acme/demo")
    assert "reused" in again and (tmp_path / ".agent-repos" / "acme__demo" / "Dockerfile.generated").read_text() == "mine"
    tools.set_confirmer(lambda message, *a: "REPLACES" in message)  # refresh warns what will be lost
    assert "Downloaded" in tools.fetch_github_repo("acme/demo", refresh=True)
    assert not (tmp_path / ".agent-repos" / "acme__demo" / "Dockerfile.generated").exists()
    monkeypatch.setattr(config, "MODE", "readonly")
    with pytest.raises(tools.ToolDenied):
        tools.fetch_github_repo("acme/demo", refresh=True)
    with pytest.raises(tools.ToolError, match="owner/name"):
        tools.fetch_github_repo("not a repo")


# ---- learning from your own Dockerfiles -----------------------------------------------------------------
def test_learn_adds_only_clean_dockerfiles_and_ranks_them_first(tmp_path):
    good = project(tmp_path / "mine", "flask")
    (good / "Dockerfile").write_text(dockergen.generate(projectscan.scan(good).primary(), "flask").files["Dockerfile"])
    bad = put(tmp_path / "mine" / "legacy", {"Dockerfile": "FROM python\nCOPY . .\nCMD python app.py\n", "requirements.txt": "flask\n"})
    rep = knowledge.learn([tmp_path / "mine"])
    assert [a[1].split(" (")[0] for a in rep["added"]] == ["python flask pip 2-stage"]
    assert any("lint:" in why for _p, why in rep["skipped"]) and (bad / "Dockerfile").exists()
    assert knowledge.learn([tmp_path / "mine"])["added"] == []  # already there
    assert len(knowledge.learn([tmp_path / "mine"], force=True)["added"]) == 1

    public = knowledge.tarball_docs(make_tar([("r-main/flask/Dockerfile", "FROM python:3.12\nRUN pip install flask\n", "file")]), knowledge.Source("pub", "a/b", "main", "MIT"))
    knowledge.save_docs(public + knowledge.load_docs(), {})
    top = knowledge.get_index().search("python flask")[0][1]
    assert top["source"] == "learned" and top["verified"] in ("lint-clean", "forced")
    assert "(from your own projects)" in knowledge.search_text("python flask")


def test_fetching_a_source_keeps_learned_examples(tmp_path, monkeypatch):
    good = project(tmp_path / "mine", "express")
    (good / "Dockerfile").write_text(dockergen.generate(projectscan.scan(good).primary(), "x").files["Dockerfile"])
    knowledge.learn([good])
    src = knowledge.Source("pub", "a/b", "main", "MIT")
    monkeypatch.setattr(knowledge, "fetch_source", lambda s, mb: knowledge.tarball_docs(make_tar([("r-main/Dockerfile", "FROM x\n", "file")]), s))
    assert knowledge.fetch([src]) == 0
    assert {d["source"] for d in knowledge.load_docs()} == {"learned", "pub"}


def test_chat_requests_ask_for_a_larger_context(monkeypatch):
    seen = {}
    monkeypatch.setattr(ollama, "chat", lambda **kw: seen.update(kw) or (_ for _ in ()).throw(RuntimeError("stop")))
    from agent import core
    with pytest.raises(RuntimeError):
        core.llm_chat(model="m", messages=[], tools=[])
    assert seen["options"] == {"num_ctx": config.NUM_CTX} and config.NUM_CTX >= 8192


# ---- improvements found by running on real repositories ---------------------------------------------------
def test_existing_dockerfile_port_wins_and_node_gets_a_port_variable(tmp_path):
    d = put(tmp_path / "svc", {**PROJECTS["express"], "Dockerfile": "FROM node:18\nEXPOSE 80\n"})
    c = projectscan.scan(d).primary()
    assert c.port == 80 and c.extra["port_from_dockerfile"]
    assert any("EXPOSE line of the existing Dockerfile" in n for n in c.notes) and any("privileged" in n for n in c.notes)
    text = dockergen.generate(c, "svc").files["Dockerfile"]
    assert "PORT=80" in text and "EXPOSE 80" in text
    assert [f for f in dockerlint.lint(text) if f.severity in ("error", "warn")] == []


def test_guessed_ports_are_called_out(tmp_path):
    c = projectscan.scan(project(tmp_path, "fastapi")).primary()
    assert c.port == 8000 and c.extra["port_guessed"] and c.confidence == "medium"
    assert any("is a default" in n for n in c.notes)
    assert not any("is a default" in n for n in comp(tmp_path, "flask").notes)  # port 5050 was found in the code


def test_python_entry_falls_back_to_a_self_running_script(tmp_path):
    d = put(tmp_path / "grpc", {"requirements.txt": "grpcio\n", "email_server.py": "def serve(): pass\nif __name__ == '__main__':\n    serve()\n",
                                "test_helper.py": "if __name__ == '__main__':\n    pass\n"})
    c = projectscan.scan(d).primary()
    assert c.entry == "email_server.py"
    assert 'CMD ["python", "email_server.py"]' in dockergen.generate(c, "grpc").files["Dockerfile"]


def test_go_main_package_does_not_have_to_be_main_go(tmp_path):
    d = put(tmp_path / "svc", {"go.mod": "module x\n\ngo 1.22\n", "server.go": "package main\n\nfunc main() {}\n",
                               "helper.go": "package main\n", "server_test.go": "package main\n\nfunc main() {}\n"})
    c = projectscan.scan(d).primary()
    assert c.extra["target"] == "." and not c.unsupported
    assert not projectscan.scan(put(tmp_path / "lib", {"go.mod": "module x\n\ngo 1.22\n", "lib.go": "package lib\n"})).primary().extra.get("target")
