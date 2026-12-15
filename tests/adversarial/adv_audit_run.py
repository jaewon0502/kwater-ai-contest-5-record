"""Run a script under the verifier's own audit hook (independent of tests/audit_preload.py). Test helper, not shipped.

    .venv/bin/python tests/adversarial/adv_audit_run.py LOG.jsonl -- main.py --input-dir IN --output-dir OUT

Run it with the submission folder as the working directory. Every event of interest is appended to
LOG.jsonl through a descriptor opened before the hook is installed, so os._exit() loses nothing.
Recorded kinds: read / write (open), list, process, network, chdir, dlopen.
"""

import json
import os
import runpy
import sys

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
PATH_EVENTS = {
    "os.listdir": ("list", (0,)), "os.scandir": ("list", (0,)), "os.walk": ("list", (0,)), "os.fwalk": ("list", (0,)),
    "glob.glob": ("list", (0,)), "glob.glob/2": ("list", (0, 2)), "pathlib.Path.glob": ("list", (0,)),
    "pathlib.Path.rglob": ("list", (0,)),
    "os.mkdir": ("write", (0,)), "os.rmdir": ("write", (0,)), "os.remove": ("write", (0,)), "os.rename": ("write", (0, 1)),
    "os.truncate": ("write", (0,)), "os.chmod": ("write", (0,)), "os.chown": ("write", (0,)), "os.symlink": ("write", (1,)),
    "os.link": ("write", (1,)), "os.utime": ("write", (0,)), "os.mkfifo": ("write", (0,)), "os.mknod": ("write", (0,)),
    "shutil.copyfile": ("write", (1,)), "shutil.copytree": ("write", (1,)), "shutil.move": ("write", (0, 1)),
    "shutil.rmtree": ("write", (0,)), "tempfile.mkstemp": ("write", (0,)), "tempfile.mkdtemp": ("write", (0,)),
    "sqlite3.connect": ("write", (0,)), "os.chdir": ("chdir", (0,)),
}
PROCESS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn")
NETWORK = ("socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.", "ssl.")
LOCAL_SOCKET_EVENTS = ("socket.gethostname",)


def _text(value):
    if value is None:
        return None
    if isinstance(value, int):
        return f"<fd {value}>"
    try:
        value = os.fspath(value)
    except TypeError:
        return repr(value)[:200]
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return os.path.abspath(value) if value else os.getcwd()


def install(log_path):
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

    def emit(kind, event, paths=(), extra=None):
        record = {"kind": kind, "event": event, "paths": [path for path in paths if path], "extra": extra}
        os.write(descriptor, (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", "replace"))

    def hook(event, args):
        try:
            if event == "open":
                path, mode, flags = (tuple(args) + (None, None, None))[:3]
                writing = (isinstance(flags, int) and bool(flags & WRITE_FLAGS)) or (isinstance(mode, str) and any(c in mode for c in "wax+"))
                emit("write" if writing else "read", event, [_text(path)], str(mode))
            elif event in PATH_EVENTS:
                kind, indexes = PATH_EVENTS[event]
                emit(kind, event, [_text(args[index]) for index in indexes if index < len(args)] or [os.getcwd()])
            elif event.startswith(PROCESS):
                emit("process", event, extra=repr(args)[:300])
            elif event.startswith(NETWORK) and event not in LOCAL_SOCKET_EVENTS:
                emit("network", event, extra=repr(args)[:300])
            elif event == "ctypes.dlopen":
                emit("dlopen", event, extra=repr(args)[:200])
        except Exception as exc:              # the recorder must never change the run
            emit("hook_error", event, extra=repr(exc)[:200])

    sys.addaudithook(hook)


def read_events(log_path):
    with open(log_path, encoding="utf-8") as handle:
        return [json.loads(row) for row in handle if row.strip()]


if __name__ == "__main__":
    assert sys.argv[2] == "--", "usage: adv_audit_run.py LOG.jsonl -- SCRIPT [arguments]"
    target, target_args = sys.argv[3], sys.argv[4:]
    install(sys.argv[1])
    sys.argv = [target] + target_args
    sys.path[0] = os.path.dirname(os.path.abspath(target))
    runpy.run_path(target, run_name="__main__")
