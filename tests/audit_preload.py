"""Run a script under an audit hook and record what it does to the network, to other processes and
to the file system. Test helper (not shipped).

    .venv/bin/python tests/audit_preload.py EVENTS.jsonl SCRIPT [script arguments...]

The hook is installed before SCRIPT starts and every event of interest is appended to EVENTS.jsonl
the moment it happens, so nothing is lost when the script ends with os._exit(). Recorded:
    network    socket.* (connect, bind, sendto, sendmsg, name lookups, socket creation with its
               family), urllib.Request, http.client.*, ftplib / smtplib / poplib / imaplib / nntplib
    process    subprocess.Popen, os.system, os.exec*, os.posix_spawn, os.spawn*, os.fork, pty.spawn
    write      files opened for writing, and os.mkdir / remove / rename / rmdir / truncate / chmod /
               chown / symlink / link / utime / mkfifo / mknod, shutil.*, tempfile.*
    list       os.listdir, os.scandir, os.walk, os.fwalk, glob.glob, pathlib.Path.glob / rglob

classify() sorts a recorded log against the folders a run may read and write.
"""

import json
import os
import sys

AF_UNIX = 1
NETWORK_PREFIXES = ("socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.")
LOCAL_SOCKET_EVENTS = ("socket.gethostname", "socket.sethostname", "socket.getservbyname", "socket.getservbyport")
PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                  "pty.spawn", "os.startfile")
# event -> indexes of the arguments that name something being modified
WRITE_EVENTS = {
    "os.mkdir": (0,), "os.rmdir": (0,), "os.remove": (0,), "os.rename": (0, 1), "os.truncate": (0,),
    "os.chmod": (0,), "os.chown": (0,), "os.symlink": (1,), "os.link": (1,), "os.utime": (0,),
    "os.mkfifo": (0,), "os.mknod": (0,), "os.setxattr": (0,), "os.removexattr": (0,),
    "shutil.copyfile": (1,), "shutil.copymode": (1,), "shutil.copystat": (1,), "shutil.copytree": (1,),
    "shutil.move": (0, 1), "shutil.rmtree": (0,), "shutil.chown": (0,), "shutil.make_archive": (0,),
    "shutil.unpack_archive": (1,), "tempfile.mkstemp": (0,), "tempfile.mkdtemp": (0,),
}
LIST_EVENTS = ("os.listdir", "os.scandir", "os.walk", "os.fwalk", "glob.glob", "glob.glob/2",
               "pathlib.Path.glob", "pathlib.Path.rglob")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
DEVICES = ("/dev/null", "/dev/tty", "/dev/stdout", "/dev/stderr")


def _path(value):
    """An absolute path for a path-like audit argument; None for descriptors and non-paths."""
    if value is None:
        return os.getcwd()
    if isinstance(value, int):
        return None
    try:
        value = os.fspath(value)
    except TypeError:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return os.path.abspath(value) if value else os.getcwd()


def _glob_base(pattern, root=None):
    """The folder a glob pattern starts listing in."""
    try:
        pattern = os.fspath(pattern)
    except TypeError:
        return None
    if isinstance(pattern, bytes):
        pattern = pattern.decode("utf-8", "replace")
    head = pattern
    for position, char in enumerate(pattern):
        if char in "*?[":
            head = pattern[:position]
            break
    head = head if head.endswith(os.sep) or head == pattern else os.path.dirname(head)
    base = _path(root) if root is not None else os.getcwd()
    return os.path.abspath(os.path.join(base, head)) if base else None


def install(log_path):
    """Start recording into log_path. Returns the hook (kept only for the tests of this module)."""
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    def emit(kind, event, paths=(), extra=None):
        record = {"kind": kind, "event": event, "paths": [path for path in paths if path], "extra": extra}
        os.write(descriptor, (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", "replace"))

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(flags, int) and flags & WRITE_FLAGS) or (isinstance(mode, str) and any(c in mode for c in "wax+"))
            if writing and not isinstance(path, int):
                emit("write", event, [_path(path)], str(mode))
        elif event in LIST_EVENTS:
            if event.startswith("glob."):
                emit("list", event, [_glob_base(args[0], args[2] if len(args) > 2 else None)])
            else:
                emit("list", event, [_path(args[0] if args else None)])
        elif event in WRITE_EVENTS:
            emit("write", event, [_path(args[index]) for index in WRITE_EVENTS[event] if index < len(args) and args[index] is not None])
        elif event in PROCESS_EVENTS or event.startswith(("os.exec", "os.spawn")):
            emit("process", event, extra=repr(args[0])[:200] if args else "")
        elif event.startswith(NETWORK_PREFIXES) and event not in LOCAL_SOCKET_EVENTS:
            if event == "socket.__new__":
                family = int(args[1]) if len(args) > 1 else -1
                emit("socket_new", event, extra=family)
            else:
                own_socket = event in ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg")
                emit("network", event, extra=repr(args[1:] if own_socket else args)[:200])

    sys.addaudithook(hook)
    return hook


def read_events(log_path):
    with open(log_path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def interpreter_roots():
    """Installation folders of this interpreter: prefixes, standard library and site-packages."""
    import site
    import sysconfig
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *sysconfig.get_paths().values()}
    roots.update(site.getsitepackages())
    roots.add(os.path.dirname(os.path.realpath(sys.executable)))
    return sorted({os.path.realpath(root) for root in roots if root})


def _inside(path, roots):
    real = os.path.realpath(path)
    return any(real == root or real.startswith(root.rstrip(os.sep) + os.sep) for root in roots)


def classify(events, read_roots, write_roots):
    """Sort recorded events. read_roots / write_roots: folders the run may list / modify.

    Returns {"counts": {...}, "network": [...], "inet_sockets": [...], "process": [...],
             "writes_outside": [...], "listings_outside": [...]}.
    A socket created with a family other than AF_UNIX is listed under inet_sockets; calls made on a
    socket (connect, bind, ...) and name lookups are listed under network.
    """
    read_roots = [os.path.realpath(root) for root in read_roots]
    write_roots = [os.path.realpath(root) for root in write_roots]
    result = {"network": [], "inet_sockets": [], "process": [], "writes_outside": [], "listings_outside": []}
    counts = {"events": len(events), "network": 0, "inet_sockets": 0, "unix_sockets": 0, "process": 0,
              "writes": 0, "writes_outside": 0, "listings": 0, "listings_outside": 0}
    for record in events:
        kind = record["kind"]
        if kind == "network":
            result["network"].append(record)
        elif kind == "socket_new":
            if record["extra"] in (AF_UNIX, -1):
                counts["unix_sockets"] += 1
            else:
                result["inet_sockets"].append(record)
        elif kind == "process":
            result["process"].append(record)
        elif kind == "write":
            counts["writes"] += 1
            if any(path not in DEVICES and not _inside(path, write_roots) for path in record["paths"]):
                result["writes_outside"].append(record)
        elif kind == "list":
            counts["listings"] += 1
            if any(not _inside(path, read_roots) for path in record["paths"]):
                result["listings_outside"].append(record)
    for name in result:
        counts[name] = len(result[name])
    result["counts"] = counts
    return result


def main(argv):
    if len(argv) < 2:
        print("usage: audit_preload.py EVENTS.jsonl SCRIPT [arguments...]")
        return 2
    log_path, script = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    with open(script, "rb") as handle:
        code = compile(handle.read(), script, "exec")
    # What `python SCRIPT ...` would have set up: the script's folder first on sys.path, its own argv.
    sys.argv = [script] + list(argv[2:])
    sys.path[0] = os.path.dirname(script)
    install(log_path)
    exec(code, {"__name__": "__main__", "__file__": script, "__builtins__": __builtins__})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
