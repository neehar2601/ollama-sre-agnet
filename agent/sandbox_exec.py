"""
Launcher for commands the agent runs. Usage: python -I sandbox_exec.py --cpu N --fsize BYTES -- cmd args...

It runs in its own process (no threads), so it is safe to set process-wide limits here before
exec'ing the real command:
  * no_new_privs: sudo, su and setuid binaries cannot gain privileges, even if approved
  * CPU time and file-size limits, and no core dumps
  * a restrictive umask
If the privilege lock cannot be applied the command is NOT run.
"""
import ctypes
import os
import resource
import sys


def main():
    args = sys.argv[1:]
    limits = {}
    while args and args[0] != "--":
        limits[args[0]] = int(args[1])
        args = args[2:]
    cmd = args[1:]
    if not cmd:
        sys.exit("usage: sandbox_exec.py [--cpu N] [--fsize BYTES] -- command [args...]")

    if "--cpu" in limits:
        resource.setrlimit(resource.RLIMIT_CPU, (limits["--cpu"], limits["--cpu"]))
    if "--fsize" in limits:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits["--fsize"], limits["--fsize"]))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o027)

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        sys.stderr.write("refusing to run: could not enable no_new_privs\n")
        sys.exit(126)
    try:
        os.execv(cmd[0], cmd)
    except OSError as e:
        sys.stderr.write(f"cannot execute {cmd[0]}: {e}\n")
        sys.exit(127)


if __name__ == "__main__":
    main()
