"""
Security policy. Every tool call is judged here before anything happens.

  allow : runs immediately
  ask   : runs only if the human approves it
  deny  : never runs; approval cannot override this

Deny rules are a backstop for obvious foot-guns, not a sandbox: the approval prompt is the
primary control for anything that can run arbitrary code (python, pip, terraform...).
"""
import fnmatch
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from . import config

ALLOW, ASK, DENY = "allow", "ask", "deny"
MODES = ("readonly", "ask", "strict")


class ConfigError(RuntimeError):
    """The agent is configured in a way that is unsafe to start."""


@dataclass(frozen=True)
class Decision:
    verdict: str
    reason: str = ""
    warnings: tuple = ()


_ALLOW = Decision(ALLOW)


def _ask(reason="", warnings=()):
    return Decision(ASK, reason, tuple(warnings))


def _deny(reason):
    return Decision(DENY, reason)


def finalize(d: Decision) -> Decision:
    """Apply the global mode to a decision."""
    if d.verdict == ASK and config.MODE == "readonly":
        return _deny("read-only mode is on, so anything that changes or exposes more than the basics is blocked")
    if d.verdict == ALLOW and config.MODE == "strict":
        return _ask("strict mode is on: every action needs your approval", d.warnings)
    return d


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NEVER_DIRS = {".ssh", ".gnupg", ".aws", ".kube", ".azure", ".password-store", ".gcloud"}
NEVER_SEQUENCES = [(".config", "gcloud"), (".config", "gh"), (".docker", "config.json"),
                   (".terraform.d", "credentials.tfrc.json")]
NEVER_NAMES = ("id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "*.pem", "*.p12", "*.pfx", "*.key", "*.kdbx",
               "*.keystore", "*.jks", "*.gpg", ".netrc", ".git-credentials", ".pgpass", "shadow", "gshadow", "sudoers")
NEVER_ABSOLUTE = ("/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/ssh/ssh_host_*", "/proc/*/environ",
                  "/proc/*/mem", "/var/run/docker.sock", "/run/docker.sock", "/root")
ASK_NAMES = (".env", ".env.*", "*.env", "*.tfstate", "*.tfstate.*", "*.tfvars", "*.tfvars.json", "*secret*",
             "*token*", "*password*", "*credential*", "kubeconfig", "*.kubeconfig")
WRITE_NEVER_NAMES = {".bashrc", ".bash_profile", ".bash_login", ".bash_logout", ".profile", ".zshrc", ".zprofile",
                     ".zshenv", ".zlogin", "authorized_keys", "crontab", "ld.so.preload", ".npmrc", ".pypirc",
                     ".gitconfig"}
WRITE_NEVER_SEQUENCES = [(".git", "hooks"), (".git", "config")]
SYSTEM_DIRS = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys", "/dev", "/root", "/run")


def _has_sequence(parts, seq) -> bool:
    return any(tuple(parts[i:i + len(seq)]) == seq for i in range(len(parts) - len(seq) + 1))


def inside_workdir(p: Path, allow_root: bool = True) -> bool:
    root = config.WORKDIR
    try:
        p = p.resolve()
    except OSError:
        return False
    return (allow_root and p == root) or root in p.parents


def classify_path(path, write: bool = False) -> Decision:
    try:
        p = Path(os.path.expanduser(str(path))).resolve()
    except OSError:
        p = Path(os.path.expanduser(str(path)))
    s, name = str(p), p.name.lower()
    parts = [x.lower() for x in p.parts]
    for pat in NEVER_ABSOLUTE:
        if fnmatch.fnmatch(s, pat) or s == pat or s.startswith(pat.rstrip("*") + "/"):
            return _deny(f"{s} is a protected system or credential location")
    if NEVER_DIRS & set(parts) or any(_has_sequence(parts, q) for q in NEVER_SEQUENCES):
        return _deny("this path is inside a credentials folder (ssh, aws, kube, gcloud, gpg...)")
    if any(fnmatch.fnmatch(name, pat) for pat in NEVER_NAMES):
        return _deny("this looks like a private key or credential file")
    if write:
        if name in WRITE_NEVER_NAMES or any(_has_sequence(parts, q) for q in WRITE_NEVER_SEQUENCES):
            return _deny("this file runs automatically (shell startup, git hooks, ssh keys, cron), so writing it is blocked")
        if ".agent-backups" in parts:
            return _deny("the agent's own backups are read-only")
    if any(fnmatch.fnmatch(name, pat) for pat in ASK_NAMES):
        return _ask("the name suggests it may contain secrets")
    return _ALLOW


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
TRUSTED_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin"
DEFAULT_PASS_ENV = ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ", "KUBECONFIG", "DOCKER_HOST",
                    "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION")


def trusted_path() -> str:
    return TRUSTED_PATH + (":" + config.EXTRA_PATH if config.EXTRA_PATH else "")


def clean_env() -> dict:
    """The only environment commands see: no tokens, keys or LD_PRELOAD unless you opt in."""
    env = {k: os.environ[k] for k in DEFAULT_PASS_ENV + tuple(config.PASS_ENV) if k in os.environ}
    env.update(PATH=trusted_path(), TERM="dumb", PAGER="cat", GIT_PAGER="cat", GIT_TERMINAL_PROMPT="0")
    return env


def resolve_program(name: str) -> Optional[str]:
    """Bare names are looked up only in trusted system directories, never in the working folder."""
    if "/" in name:
        p = Path(name)
        p = p if p.is_absolute() else config.WORKDIR / p
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    return shutil.which(name, path=trusted_path())


DENY_PROGRAMS = {
    "sudo", "su", "doas", "pkexec", "run0", "fdisk", "sfdisk", "cfdisk", "parted", "wipefs", "shred", "dd",
    "mount", "umount", "swapon", "swapoff", "losetup", "cryptsetup", "shutdown", "reboot", "poweroff", "halt",
    "init", "telinit", "passwd", "chpasswd", "chage", "useradd", "userdel", "usermod", "groupadd", "groupdel",
    "groupmod", "adduser", "deluser", "visudo", "crontab", "at", "batch", "nc", "ncat", "netcat", "socat",
    "nsenter", "chroot", "unshare", "insmod", "rmmod", "modprobe", "iptables", "ip6tables", "nft", "ufw",
    "setcap", "capsh", "gpg", "gpg2", "ssh-keygen", "ssh-add", "ssh-agent",
}
SHELLS = {"sh", "bash", "dash", "zsh", "fish", "ksh", "csh", "tcsh", "ash", "busybox"}
WRAPPERS = {"env", "nohup", "nice", "ionice", "timeout", "time", "stdbuf", "xargs", "setsid", "watch", "command",
            "exec", "flock", "script", "strace", "ltrace", "gdb", "taskset", "chrt"}
MUTATORS = {"rm", "rmdir", "mv", "cp", "ln", "chmod", "chown", "chgrp", "touch", "mkdir", "truncate", "tee",
            "install", "rsync", "sed", "ed", "patch", "unlink"}
WRITERS = MUTATORS | {"curl", "wget", "tar", "unzip", "scp"}
POWER_VERBS = {"poweroff", "reboot", "halt", "kexec", "suspend", "hibernate", "isolate", "rescue", "emergency"}
KUBECTL_DENY_FLAGS = ("--token", "--kubeconfig", "--as", "--as-group", "--as-uid", "--server", "-s",
                      "--insecure-skip-tls-verify", "--client-key", "--client-certificate")
FIND_DENY = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
SHELL_CHARS = set(";&|><`$\n")
NETWORK = {"curl", "wget", "scp", "sftp", "ssh", "rsync", "ftp", "telnet"}
INTERPRETERS = {"python", "python3", "perl", "ruby", "node", "php", "lua", "awk", "gawk"}
INSTALLERS = {"apt", "apt-get", "dpkg", "snap", "pip", "pip3", "npm", "yarn", "gem", "cargo", "go"}
RISKY_WORDS = {"delete", "destroy", "rm", "remove", "prune", "terminate", "drop", "purge", "uninstall", "apply",
               "reset", "kill", "stop", "restart"}


def _to_path(piece: str) -> Path:
    p = Path(os.path.expanduser(piece))
    return p if p.is_absolute() else config.WORKDIR / p


def _paths_in(argv) -> Iterator[Path]:
    """Filesystem paths hidden in arguments: plain paths, --flag=path, host:container mounts, @file."""
    for arg in argv[1:]:
        if "://" in arg:
            continue
        for piece in re.split(r"[=:,]", arg.lstrip("@")):
            piece = piece.strip()
            if not piece or piece.startswith("-"):
                continue
            if piece.startswith(("/", "~", "./", "../")) or piece in (".", "..") or "/" in piece \
                    or (config.WORKDIR / piece).exists():
                yield _to_path(piece)


def _docker_mount_sources(args) -> Iterator[str]:
    for i, a in enumerate(args):
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if a in ("-v", "--volume"):
            yield nxt.split(":")[0]
        elif a.startswith("--volume="):
            yield a.split("=", 1)[1].split(":")[0]
        elif a.startswith("-v") and not a.startswith("--") and len(a) > 2:
            yield a[2:].split(":")[0]
        elif a in ("--mount",) or a.startswith("--mount="):
            val = nxt if a == "--mount" else a.split("=", 1)[1]
            for part in val.split(","):
                key, _, v = part.partition("=")
                if key in ("src", "source"):
                    yield v


def _hard_deny(argv, prog: str) -> Optional[str]:
    low, args = prog.lower(), argv[1:]
    if low in DENY_PROGRAMS or low.startswith("mkfs"):
        return f"`{prog}` is never allowed (privilege, disk, network-shell or system-control command)"
    if low in SHELLS:
        return "shell interpreters are blocked because they hide what really runs; call the program directly"
    if low in WRAPPERS:
        return f"`{prog}` wraps another command and is blocked; call the command directly"
    if low == "systemctl" and args and args[0] in POWER_VERBS:
        return "powering off or rebooting the machine is blocked"
    for p in _paths_in(argv):
        d = classify_path(p, write=low in WRITERS)
        if d.verdict == DENY:
            return f"{p}: {d.reason}"
    if low in MUTATORS or low == "rm":
        for a in args:
            if a.startswith("~") and os.path.expanduser(a) == a:
                return "cannot resolve ~ safely, so this is blocked"
        for p in _paths_in(argv):
            if not inside_workdir(p):
                return f"{low} may only change files inside the working folder ({config.WORKDIR}), not {p}"
        if low == "rm" and any(re.fullmatch(r"-[a-zA-Z]*[rR][a-zA-Z]*", a) or a == "--recursive" for a in args):
            targets = [a for a in args if not a.startswith("-")]
            if not targets:
                return "recursive rm without a target is blocked"
            for t in targets:
                if not inside_workdir(_to_path(t), allow_root=False):
                    return f"recursive rm may only target things inside the working folder, not {t}"
    if low == "chmod":
        for a in args:
            if not a.startswith("-") and (re.search(r"[+=][rwxXt]*s", a) or (re.fullmatch(r"[0-7]{4}", a) and a[0] in "2467")):
                return "setting setuid/setgid/sticky bits is blocked"
    if low == "find" and any(a in FIND_DENY for a in args):
        return "find -exec/-delete and friends are blocked because they run other commands"
    if low == "kubectl" and any(a == f or a.startswith(f + "=") for a in args for f in KUBECTL_DENY_FLAGS):
        return "kubectl flags that change credentials or the target cluster are blocked"
    if low == "aws" and args[:1] == ["configure"]:
        return "changing AWS credentials is blocked"
    if low == "docker":
        if any(a in ("--privileged", "--pid=host", "--ipc=host", "--uts=host", "--userns=host") or
               a.startswith(("--cap-add", "--device", "--security-opt")) for a in args):
            return "privileged docker options are blocked"
        if any("docker.sock" in a for a in args):
            return "access to the docker socket is blocked (it is root on this machine)"
        for src in _docker_mount_sources(args):
            if src.startswith(("/", "~", ".")) and not inside_workdir(_to_path(src)):
                return f"mounting {src} into a container is blocked; only the working folder may be mounted"
    return None


# --- commands that are provably read-only -----------------------------------
_FILE_FLAGS = {"ls": r"-[a-zA-Z1]{1,8}", "cat": r"-[nAbsETv]+", "head": r"-[nqvc]", "tail": r"-[nqvc]",
               "wc": r"-[lwcmL]+", "stat": r"-L", "file": r"-[bLi]+", "du": r"-[hsckmxa]+|--max-depth=\d+"}


def _path_ok(arg: str) -> bool:
    p = _to_path(arg) if arg.startswith("/") else config.WORKDIR / arg
    return inside_workdir(p) and classify_path(p).verdict == ALLOW


def _file_cmd_safe(prog, args) -> bool:
    flag = re.compile(_FILE_FLAGS[prog])
    for a in args:
        if re.fullmatch(r"[+-]?\d+", a):
            continue
        if a.startswith("-"):
            if not flag.fullmatch(a):
                return False
        elif not _path_ok(a):
            return False
    return True


def _grep_safe(args) -> bool:
    flag, pattern_seen = re.compile(r"-[inrlcvwFEhHsoI]+"), False
    for a in args:
        if a.startswith("-") and not pattern_seen:
            if not flag.fullmatch(a):
                return False
        elif not pattern_seen:
            pattern_seen = True  # the first non-flag argument is the search pattern, not a path
        elif not _path_ok(a):
            return False
    return pattern_seen


def _find_safe(args) -> bool:
    i = 0
    while i < len(args) and not args[i].startswith(("-", "!", "(")):
        if not _path_ok(args[i]):
            return False
        i += 1
    with_value = {"-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth", "-size", "-mtime", "-mmin"}
    bare = {"-empty", "-print"}
    while i < len(args):
        if args[i] in bare:
            i += 1
        elif args[i] in with_value and i + 1 < len(args):
            i += 2
        else:
            return False
    return True


def _docker_safe(args) -> bool:
    return bool(args) and args[0] in ("ps", "images") and all(a in ("-a", "-q", "-aq", "-qa", "--no-trunc") for a in args[1:])


def _kubectl_safe(args) -> bool:
    if not args or args[0] not in ("get", "describe"):
        return False
    i, positional = 1, 0
    while i < len(args):
        a = args[i]
        if a in ("-A", "--all-namespaces", "--show-labels"):
            i += 1
        elif a in ("-n", "--namespace") and i + 1 < len(args) and re.fullmatch(r"[a-z0-9-]+", args[i + 1]):
            i += 2
        elif re.fullmatch(r"--namespace=[a-z0-9-]+", a):
            i += 1
        elif a in ("-o", "--output") and i + 1 < len(args) and args[i + 1] in ("wide", "name"):
            i += 2
        elif re.fullmatch(r"(-o|--output)=(wide|name)", a):
            i += 1
        elif not a.startswith("-") and re.fullmatch(r"[a-z0-9][a-z0-9./,_-]*", a) \
                and "secret" not in a and "token" not in a:
            positional += 1
            i += 1
        else:
            return False
    return positional > 0


def _is_safe(argv) -> bool:
    prog, args = argv[0], argv[1:]
    if prog in ("pwd", "whoami", "id", "hostname"):
        return not args
    if prog == "uptime":
        return all(re.fullmatch(r"-[ps]", a) for a in args)
    if prog == "date":
        return not args or (len(args) == 1 and args[0].startswith("+"))
    if prog == "uname":
        return all(re.fullmatch(r"-[asnrvmo]+", a) for a in args)
    if prog == "df":
        return all(re.fullmatch(r"-[hTiPk]+", a) for a in args)
    if prog == "free":
        return all(re.fullmatch(r"-[hmgkbwt]+|--human|--si", a) for a in args)
    if prog == "ps":
        return all(a in ("aux", "auxf", "auxww", "ax", "-ef", "-eF", "-e", "-A", "-ax") for a in args)
    if prog == "nvidia-smi":
        return not args or args == ["-L"]
    if prog == "ollama":
        return args in (["list"], ["ps"], ["--version"])
    if prog == "ip":
        return args in (["addr"], ["a"], ["route"], ["link"], ["-br", "addr"], ["-br", "a"], ["-br", "link"])
    if prog == "systemctl":
        return len(args) >= 2 and args[0] == "status" and all(re.fullmatch(r"-l|--no-pager|[A-Za-z0-9_.@:-]+", a) for a in args[1:])
    if prog in _FILE_FLAGS:
        return _file_cmd_safe(prog, args)
    if prog == "grep":
        return _grep_safe(args)
    if prog == "find":
        return _find_safe(args)
    if prog == "docker":
        return _docker_safe(args)
    if prog == "kubectl":
        return _kubectl_safe(args)
    return False


def _warnings(argv) -> list:
    prog, args, out = Path(argv[0]).name.lower(), argv[1:], []
    if prog in NETWORK:
        out.append("sends or fetches data over the network")
    if prog in INTERPRETERS:
        out.append("runs code that can do anything your user account can")
    if prog in INSTALLERS:
        out.append("installs or changes software")
    if prog in RISKY_WORDS or any(a.lower() in RISKY_WORDS for a in args):
        out.append("may delete or change things")
    if any(not inside_workdir(p) for p in _paths_in(argv)):
        out.append("touches paths outside the working folder")
    if "/" in argv[0]:
        out.append("runs a program by path, so it is not checked against the known-safe list")
    return out


def classify_command(argv, command: str) -> Decision:
    prog = Path(argv[0]).name
    reason = _hard_deny(argv, prog)
    if reason:
        return _deny(reason)
    if "/" not in argv[0] and not any(c in SHELL_CHARS for c in command) and _is_safe(argv):
        return _ALLOW
    return _ask(warnings=_warnings(argv))


# ---------------------------------------------------------------------------
# Startup checks
# ---------------------------------------------------------------------------
def check_config():
    """Refuse to start in a configuration that defeats the safety model."""
    if config.MODE not in MODES:
        raise ConfigError(f"AGENT_MODE must be one of {', '.join(MODES)}, not {config.MODE!r}")
    if config.ALLOW_BROAD_WORKDIR:
        return
    wd, home = config.WORKDIR, Path.home().resolve()
    if wd == Path(wd.anchor):
        raise ConfigError("the working folder is the filesystem root; start the agent in a project folder")
    if wd == home or wd in home.parents:
        raise ConfigError(f"the working folder {wd} contains your whole home directory (ssh keys, cloud credentials, "
                          "shell history). Start the agent in a project folder, or set AGENT_ALLOW_BROAD_WORKDIR=1")
    if any(str(wd) == d or str(wd).startswith(d + "/") for d in SYSTEM_DIRS):
        raise ConfigError(f"the working folder {wd} is a system directory")
    for d in NEVER_DIRS:
        if (wd / d).exists():
            raise ConfigError(f"the working folder {wd} contains {d}, a credentials folder")


def _is_loopback(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1", "[::1]") or host.startswith("127.")


def startup_warnings() -> list:
    from urllib.parse import urlparse
    out = []
    ollama_host = os.getenv("OLLAMA_HOST", "")
    if ollama_host:
        host = urlparse(ollama_host if "//" in ollama_host else "//" + ollama_host).hostname or ""
        if not _is_loopback(host):
            out.append(f"OLLAMA_HOST points at {host}: file contents and command output the agent sees are sent there")
    if not _is_loopback(config.METRICS_ADDR):
        out.append(f"metrics are exposed on {config.METRICS_ADDR}, not only on this machine")
    if urlparse(config.PROMETHEUS_URL).hostname and not _is_loopback(urlparse(config.PROMETHEUS_URL).hostname):
        out.append("PROMETHEUS_URL is not local: queries (and results) travel over the network")
    if os.getenv("AGENT_TOKEN") and len(os.environ["AGENT_TOKEN"]) < 16:
        out.append("AGENT_TOKEN is short; use at least 16 random characters")
    if config.PASS_ENV:
        out.append("commands can see these environment variables: " + ", ".join(config.PASS_ENV))
    out.append(f"mode: {config.MODE}; working folder: {config.WORKDIR}")
    return out
