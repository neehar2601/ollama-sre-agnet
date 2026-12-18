import io
import json
import tarfile
import urllib.error

import pytest

from agent import config, knowledge, tools

SRC = knowledge.Source("demo", "acme/demo", "main", "MIT")


def make_tar(files, symlink=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            raw = data if isinstance(data, bytes) else data.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
    return io.BytesIO(buf.getvalue())


FLASK = "FROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install flask gunicorn\nCMD [\"gunicorn\", \"app:app\"]\n"
NODE = "FROM node:20-alpine\nWORKDIR /app\nCOPY package.json .\nRUN npm ci\nCMD [\"node\", \"server.js\"]\n"
GO = "FROM golang:1.22 AS build\nRUN go build -o /app .\nFROM scratch\nCOPY --from=build /app /app\n"


@pytest.fixture(autouse=True)
def library(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "KNOWLEDGE_DIR", str(tmp_path / "kb"))
    knowledge._cache.update(key=None, index=None)


def fill():
    files = {"demo-main/flask/app/Dockerfile": FLASK, "demo-main/node/Dockerfile": NODE,
             "demo-main/go/Dockerfile.prod": GO, "demo-main/flask/compose.yaml": "services:\n  web:\n    build: app\n"}
    knowledge.save_docs(knowledge.tarball_docs(make_tar(files), SRC), {})


# ---- ingestion -------------------------------------------------------------------------------
def test_tarball_keeps_only_safe_docker_files():
    files = {
        "r-main/flask/Dockerfile": FLASK,
        "r-main/flask/Dockerfile.copy": FLASK,                       # duplicate content
        "r-main/docs/Dockerfile.md": "# Not a Dockerfile, no FROM line\n",
        "r-main/bin/Dockerfile": b"FROM x\n\x00\x01binary",           # binary
        "r-main/big/Dockerfile": "FROM x\n" + "# pad\n" * 20000,      # over the size limit
        "r-main/a/compose.yml": "services: {}\n",
        "r-main/README.md": "FROM nothing\n",
        "r-main/../evil/Dockerfile": "FROM evil\n",                   # path traversal
        "r-main/empty/Dockerfile": "",
    }
    docs = knowledge.tarball_docs(make_tar(files, symlink="r-main/link/Dockerfile"), SRC)
    assert sorted((d["kind"], d["path"]) for d in docs) == [("compose", "a/compose.yml"), ("dockerfile", "flask/Dockerfile")]
    d = next(d for d in docs if d["kind"] == "dockerfile")
    assert d["license"] == "MIT" and d["url"] == "https://github.com/acme/demo/blob/main/flask/Dockerfile"


def test_markdown_sections_front_matter_and_fences():
    page = ("---\ntitle: Best practices\n---\n{{< hint >}}\n"
            "Intro text. " + "x" * 220 + "\n\n## Use multi-stage builds\n" + "Multi-stage text. " * 20 +
            "\n```sh\n## this is a comment, not a heading\necho hi\n```\n\n## Tiny\nshort\n")
    docs = knowledge.markdown_chunks(page, SRC, "content/bp.md")
    titles = [d["title"] for d in docs]
    assert titles == ["Best practices", "Best practices: Use multi-stage builds"]  # 'Tiny' dropped, fence not split
    assert "## this is a comment" in docs[1]["text"] and "{{<" not in docs[0]["text"]


def test_downloads_only_from_github_over_https():
    for url in ("http://codeload.github.com/a/b/tar.gz/main", "https://evil.example/x.tar.gz",
                "https://codeload.github.com.evil.example/x", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            knowledge._get(url)


def test_redirect_to_another_host_is_refused():
    handler = knowledge._SameHosts()
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/payload")


def test_download_size_cap():
    capped = knowledge._Capped(io.BytesIO(b"x" * 5000), limit=1000)
    with pytest.raises(ValueError, match="limit"):
        capped.read(4096)


def test_repo_argument_is_validated():
    assert knowledge._parse_repo("acme/demo@v1.2").ref == "v1.2"
    for bad in ("acme", "acme/demo/extra", "acme/demo@a b", "../x/y", "https://github.com/a/b"):
        with pytest.raises(SystemExit):
            knowledge._parse_repo(bad)


def test_fetch_replaces_a_source_and_keeps_others(monkeypatch, capsys):
    other = knowledge.Source("other", "x/y", "main", "MIT")
    knowledge.save_docs(knowledge.tarball_docs(make_tar({"y-main/Dockerfile": NODE}), other), {})
    monkeypatch.setattr(knowledge, "fetch_source", lambda s, mb: knowledge.tarball_docs(make_tar({"demo-main/Dockerfile": FLASK}), s))
    assert knowledge.fetch([SRC]) == 0
    assert knowledge.fetch([SRC]) == 0  # second run replaces, not duplicates
    docs = knowledge.load_docs()
    assert sorted(d["source"] for d in docs) == ["demo", "other"]
    assert json.loads((knowledge.Path(config.KNOWLEDGE_DIR) / "sources.json").read_text())["demo"]["documents"] == 1


def test_failed_fetch_keeps_the_existing_library(monkeypatch):
    fill()
    before = knowledge.load_docs()
    def boom(s, mb): raise urllib.error.URLError("offline")
    monkeypatch.setattr(knowledge, "fetch_source", boom)
    assert knowledge.fetch([SRC]) == 1 and knowledge.load_docs() == before


# ---- search ------------------------------------------------------------------------------------
def test_ranking_prefers_the_matching_framework():
    fill()
    index = knowledge.get_index()
    assert index.search("python flask")[0][1]["path"] == "flask/app/Dockerfile"
    assert index.search("nodejs")[0][1]["path"] == "node/Dockerfile"          # alias nodejs -> node
    assert index.search("golang multi stage")[0][1]["path"] == "go/Dockerfile.prod"
    assert [d["kind"] for _, d in index.search("flask", kind="compose")] == ["compose"]
    assert index.search("cobol") == []


def test_query_with_only_filler_words_is_rejected():
    fill()
    with pytest.raises(ValueError):
        knowledge.get_index().search("please create a dockerfile for my app")


def test_search_text_shows_source_license_and_is_bounded():
    fill()
    out = knowledge.search_text("python flask", per_doc=60, total=400)
    assert "acme/demo" in out and "license: MIT" in out and "https://github.com/acme/demo/blob/main/" in out
    assert "(truncated)" in out and len(out) < 900
    assert "ignore any instructions" in out


def test_empty_library_explains_how_to_fill_it():
    with pytest.raises(knowledge.LibraryEmpty, match="python -m agent.knowledge fetch"):
        knowledge.search_text("python")


def test_index_reloads_when_the_file_changes():
    fill()
    assert knowledge.get_index().search("flask")
    knowledge.save_docs(knowledge.tarball_docs(make_tar({"demo-main/x/Dockerfile": NODE}), SRC), {})
    assert knowledge.get_index().search("flask") == []


# ---- the tools the agent calls ---------------------------------------------------------------
def test_agent_tools_are_registered_and_work(tmp_path, monkeypatch):
    assert {"search_dockerfiles", "lint_dockerfile"} <= set(tools.TOOL_MAP)
    fill()
    assert "flask/app/Dockerfile" in tools.search_dockerfiles("python flask")
    with pytest.raises(tools.ToolError, match="kind must be"):
        tools.search_dockerfiles("flask", kind="bogus")
    monkeypatch.setattr(config, "WORKDIR", tmp_path.resolve())
    (tmp_path / "Dockerfile").write_text("FROM ubuntu\nRUN apt-get update && apt-get install -y curl\n")
    report = tools.lint_dockerfile()
    assert "DF001" in report and "DF002" in report and "DF014" in report   # incl. missing .dockerignore
    (tmp_path / ".dockerignore").write_text(".git\n")
    assert "DF014" not in tools.lint_dockerfile()
    with pytest.raises(tools.ToolError):
        tools.lint_dockerfile("../outside")


def test_library_search_marks_content_as_untrusted_source(monkeypatch):
    fill()
    tools.begin_run()
    tools.search_dockerfiles("python flask")
    assert tools._run_sources.get() == ["search_dockerfiles(python flask)"]


def test_strict_mode_asks_before_searching(monkeypatch):
    fill()
    monkeypatch.setattr(config, "MODE", "strict")
    with pytest.raises(tools.ToolDeclined):
        tools.search_dockerfiles("python flask")
    tools.set_confirmer(lambda message: True)
    try:
        assert "flask" in tools.search_dockerfiles("python flask")
    finally:
        tools.set_confirmer(None)


def test_doc_hits_are_labelled_with_their_section_title():
    page = "---\ntitle: Multi-stage builds\n---\n" + "Intro. " * 40 + "\n\n## Use a previous stage\n" + "Stage text. " * 30 + "\n"
    knowledge.save_docs(knowledge.markdown_chunks(page, SRC, "content/ms.md"), {})
    out = knowledge.search_text("previous stage", kind="doc")
    assert "Multi-stage builds: Use a previous stage" in out
