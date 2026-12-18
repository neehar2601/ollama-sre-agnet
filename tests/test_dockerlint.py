import pytest

from agent import dockerlint


def rules(text):
    return {f.rule for f in dockerlint.lint(text)}


GOOD = """\
FROM python:3.12-slim AS base
ENV PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN useradd -u 10001 app
USER app
HEALTHCHECK CMD python -c "print(1)"
CMD ["python", "app.py"]
"""


def test_clean_dockerfile_has_no_findings():
    assert dockerlint.lint(GOOD) == []
    assert "No issues" in dockerlint.format_findings([])


@pytest.mark.parametrize("snippet, rule", [
    ("FROM ubuntu\nUSER a\nHEALTHCHECK NONE\n", "DF001"),
    ("FROM node:latest\nUSER a\nHEALTHCHECK NONE\n", "DF001"),
    ("FROM alpine:3.20\nHEALTHCHECK NONE\n", "DF002"),
    ("FROM alpine:3.20\nUSER root\nHEALTHCHECK NONE\n", "DF002"),
    ("FROM debian:12\nRUN apt-get update && apt-get install -y curl\nUSER a\n", "DF003"),
    ("FROM debian:12\nRUN apt-get install curl\nUSER a\n", "DF019"),
    ("FROM debian:12\nRUN apt-get update\nUSER a\n", "DF004"),
    ("FROM debian:12\nRUN apt-get update && apt-get install -y --no-install-recommends curl\nUSER a\n", "DF005"),
    ("FROM debian:12\nADD app.py /app/\nUSER a\n", "DF006"),
    ("FROM python:3.12\nRUN pip install flask\nUSER a\n", "DF007"),
    ("FROM debian:12\nRUN curl -fsSL https://x.sh | sh\nUSER a\n", "DF008"),
    ("FROM alpine:3.20\nENV API_TOKEN=abc123\nUSER a\n", "DF009"),
    ("FROM python:3.12\nCOPY . .\nRUN pip install -r requirements.txt\nUSER a\n", "DF010"),
    ("FROM alpine:3.20\nUSER a\n", "DF011"),
    ("FROM debian:12\nRUN sudo make\nUSER a\n", "DF012"),
    ("FROM alpine:3.20\nUSER a\nCMD python app.py\n", "DF015"),
    ("FROM alpine:3.20\nRUN chmod -R 777 /app\nUSER a\n", "DF017"),
    ("RUN echo hi\n", "DF020"),
])
def test_each_rule_fires(snippet, rule):
    assert rule in rules(snippet)


def test_no_false_positives_on_common_good_patterns():
    text = """\
FROM golang:1.22 AS build
RUN go build -o /out/app .
FROM gcr.io/distroless/static:nonroot
COPY --from=build /out/app /app
USER nonroot
HEALTHCHECK NONE
ENTRYPOINT ["/app"]
"""
    assert dockerlint.lint(text) == []
    # secrets passed by reference, stage names as base images, scratch, digests
    assert "DF009" not in rules("FROM alpine:3.20\nARG TOKEN\nENV X_TOKEN=$TOKEN\nUSER a\n")
    assert "DF001" not in rules("FROM alpine:3.20 AS a\nFROM a\nUSER u\nFROM scratch\nUSER u\n")
    assert "DF001" not in rules("FROM alpine@sha256:" + "a" * 64 + "\nUSER u\n")


def test_continuations_comments_and_line_numbers():
    text = "# comment\nFROM debian:12\nRUN apt-get update \\\n    # inline comment\n    && apt-get install -y curl\nUSER a\nHEALTHCHECK NONE\n"
    found = {f.rule: f.line for f in dockerlint.lint(text)}
    assert found["DF003"] == 3  # reported at the first line of the joined instruction
