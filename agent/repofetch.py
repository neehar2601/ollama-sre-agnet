"""
Download a public GitHub repository (or one folder of it) into the agent's working folder, safely.

Only codeload.github.com is contacted (via knowledge._get, which refuses every other host and every
redirect elsewhere). The archive is streamed with a size cap and unpacked by hand: regular files and
folders only (no symlinks, devices or hard links), no path may leave the destination, nothing is made
executable, and the .git folder is skipped. Nothing in the repository is ever run.
"""
import re
import shutil
import tarfile
from pathlib import Path

from .knowledge import _Capped, _get

MAX_FILES = 20000
MAX_TOTAL_BYTES = 200 * 1024 * 1024
MAX_FILE_BYTES = 10 * 1024 * 1024

_URL = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/tree/([\w.-]+)(?:/(.+?))?)?/?$")
_SHORT = re.compile(r"^([\w.-]+)/([\w.-]+?)(?:@([\w./-]+))?$")
_SUB_PART = re.compile(r"^[\w.@+-]+$")


def parse_repo(text: str):
    """'owner/name', 'owner/name@ref' or a github.com URL -> (owner, name, ref, subfolder)."""
    text = (text or "").strip()
    m = _URL.match(text)
    if m:
        owner, name, ref, sub = m.group(1), m.group(2), m.group(3) or "HEAD", m.group(4) or ""
    else:
        m = _SHORT.match(text)
        if not m or text.startswith((".", "/", "~")):
            raise ValueError("give the repository as owner/name, owner/name@branch, or a github.com URL")
        owner, name, ref, sub = m.group(1), m.group(2), m.group(3) or "HEAD", ""
    if owner in (".", "..") or name in (".", ".."):
        raise ValueError("invalid repository name")
    parts = [p for p in sub.strip("/").split("/") if p]
    if any(p in (".", "..") or not _SUB_PART.match(p) for p in parts):
        raise ValueError("invalid folder inside the repository")
    return owner, name, ref, "/".join(parts)


def _extract(stream, dest: Path):
    files = total = 0
    root = dest.resolve()
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")[1:]  # drop the archive's top-level folder
            if not parts or any(p in ("", ".", "..") for p in parts) or parts[0] == ".git":
                continue
            target = (root.joinpath(*parts)).resolve()
            if root not in target.parents:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                if member.size > MAX_FILE_BYTES:
                    continue
                files += 1
                total += member.size
                if files > MAX_FILES or total > MAX_TOTAL_BYTES:
                    raise ValueError("the repository is too large to download here "
                                     f"(limit: {MAX_FILES} files or {MAX_TOTAL_BYTES // (1024 * 1024)} MB)")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                target.chmod(0o644)
    return files, total


def dest_dir(workdir: Path, owner: str, name: str, ref: str) -> Path:
    suffix = "" if ref == "HEAD" else "__" + re.sub(r"[^\w.-]+", "-", ref)
    return workdir / ".agent-repos" / f"{owner}__{name}{suffix}"


def _count(folder: Path):
    files = [p for p in folder.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def download(owner: str, name: str, ref: str, workdir: Path, sub: str = "", max_mb: int = 50, refresh: bool = False) -> dict:
    """Fetch the repository into <workdir>/.agent-repos/<owner>__<name>[__<ref>].

    An existing copy is reused as it is, because files generated inside it (a new Dockerfile, say) would be lost
    by a re-download. Pass refresh=True to replace it."""
    repos = workdir / ".agent-repos"
    if repos.is_symlink():
        raise ValueError(f"{repos} is a symlink; refusing to write through it")
    repos.mkdir(exist_ok=True)
    dest = dest_dir(workdir, owner, name, ref)
    tmp = repos / f".{dest.name}.part"
    reused = dest.is_dir() and not dest.is_symlink() and not refresh
    if reused:
        files, total = _count(dest)
    else:
        for old in (dest, tmp):
            if old.is_symlink():
                old.unlink()
            elif old.exists():
                shutil.rmtree(old)
        tmp.mkdir()
        try:
            with _get(f"https://codeload.github.com/{owner}/{name}/tar.gz/{ref}") as response:
                files, total = _extract(_Capped(response, max_mb * 1024 * 1024), tmp)
            tmp.rename(dest)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    project = (dest / sub).resolve() if sub else dest
    if dest.resolve() not in (project, *project.parents) or not project.is_dir():
        raise ValueError(f"the folder {sub!r} does not exist in {owner}/{name}")
    return {"path": project, "files": files, "bytes": total, "reused": reused}
