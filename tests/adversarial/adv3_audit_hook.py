"""Independent audit wrapper: python myaudit.py LOG -- main.py ARGS...

Installs one audit hook before main.py runs (fork children inherit it) and appends one JSON line per
interesting event to LOG with os.write on an O_APPEND descriptor (main.py ends with os._exit).
"""
import json
import os
import runpy
import sys

log_path = sys.argv[1]
assert sys.argv[2] == "--"
script = sys.argv[3]
FD = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
PATH_EVENTS = {
    "os.listdir": "list", "os.scandir": "list", "glob.glob": "list", "glob.glob/2": "list", "os.listxattr": "list",
    "os.mkdir": "write", "os.rmdir": "write", "os.remove": "write", "os.rename": "write2", "os.replace": "write2",
    "os.link": "write2", "os.symlink": "write2", "os.truncate": "write", "os.chmod": "write", "os.chown": "write",
    "os.utime": "write", "os.chflags": "write", "os.lchflags": "write", "os.setxattr": "write", "os.removexattr": "write",
    "os.mkfifo": "write", "os.mknod": "write", "shutil.rmtree": "write", "shutil.copyfile": "write2",
    "shutil.copytree": "write2", "shutil.move": "write2", "shutil.make_archive": "write", "shutil.unpack_archive": "write",
    "tempfile.mkstemp": "write", "tempfile.mkdtemp": "write", "os.chdir": "chdir", "sqlite3.connect": "write",
    "dbm.open": "write", "shelve.open": "write",
}
PROCESS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
           "os.startfile", "pty.spawn", "os.kill", "os.killpg", "signal.pthread_kill", "webbrowser.open")
NETWORK = ("socket.", "http.", "urllib.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.")


def text(value):
    if isinstance(value, bytes):
        return os.fsdecode(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def emit(kind, event, paths=(), detail=""):
    try:
        clean = []
        for path in paths:
            path = text(path)
            if isinstance(path, str):
                clean.append(path if os.path.isabs(path) else os.path.join(os.getcwd(), path))
            elif path is None:
                clean.append(os.getcwd() + "/")
            else:
                clean.append(f"<fd {path}>")
        record = {"pid": os.getpid(), "kind": kind, "event": event, "paths": clean, "detail": str(detail)[:200]}
        os.write(FD, (json.dumps(record, ensure_ascii=True) + "\n").encode())
    except Exception as exc:
        os.write(FD, (json.dumps({"kind": "hook_error", "event": event, "detail": repr(exc)[:200]}) + "\n").encode())


def hook(event, args):
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writes = (isinstance(flags, int) and flags & WRITE_FLAGS) or (isinstance(mode, str) and any(c in mode for c in "wax+"))
        emit("write" if writes else "read", event, [path], f"mode={mode} flags={flags}")
    elif event in PATH_EVENTS:
        kind = PATH_EVENTS[event]
        if kind == "write2":
            emit("write", event, [a for a in args[:2] if isinstance(text(a), str)])
        elif kind == "list":
            emit("list", event, [args[0] if args else None])
        else:
            emit(kind, event, [args[0]] if args else [])
    elif event.startswith(PROCESS):
        emit("process", event, [], repr(args)[:200])
    elif event.startswith(NETWORK):
        emit("network", event, [], repr(args)[:200])
    elif event in ("ctypes.dlopen",):
        emit("dlopen", event, [args[0]] if args and isinstance(text(args[0]), str) else [])


sys.addaudithook(hook)
sys.argv = sys.argv[3:]
sys.path[0] = os.path.dirname(os.path.abspath(script))
runpy.run_path(script, run_name="__main__")
