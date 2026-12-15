"""Offline environment for the scoring run: no network, every cache and config home inside TMPDIR.

Runtime module, shipped in the submission ZIP: standard library only. Import it before torch,
transformers or huggingface_hub: those libraries read the variables once, at import time.

The scoring server runs main.py as uid 10001 with HOME=TMPDIR=/scratch (32GiB), a 64MB /tmp, a
read-only submission folder and no network (localhost included). So:
  apply()          forces the offline / no-telemetry switches and points every cache or config home
                   at <TMPDIR>/kw_cache.
  block_network()  refuses, inside Python, to create a non-UNIX socket or resolve a host name. The
                   server's sandbox answers such a call with EACCES anyway; refusing earlier means
                   no attempt ever reaches the operating system. Call it from the entry point only:
                   an audit hook cannot be removed again.

Print what would be set (nothing is changed outside this process):
    .venv/bin/python -m kw.rt.offline
"""

import os
import sys
import tempfile

CACHE_FOLDER = "kw_cache"

# Forced, whatever the caller's environment says.
SWITCHES = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "HF_HUB_DISABLE_EXPERIMENTAL_WARNING": "1",
    "HF_HUB_DISABLE_XET": "1",
    "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "WANDB_SILENT": "true",
    "TOKENIZERS_PARALLELISM": "false",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PYTHONDONTWRITEBYTECODE": "1",      # for child processes; main.py sets sys.dont_write_bytecode itself
}

# Variable -> folder below <TMPDIR>/kw_cache.
CACHE_HOMES = {
    "HF_HOME": "hf",
    "HF_HUB_CACHE": "hf/hub",
    "HF_ASSETS_CACHE": "hf/assets",
    "HF_XET_CACHE": "hf/xet",
    "HF_MODULES_CACHE": "hf/modules",
    "HF_TOKEN_PATH": "hf/token",
    "HF_DATASETS_CACHE": "hf/datasets",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "xdg-cache",
    "XDG_CONFIG_HOME": "xdg-config",
    "XDG_DATA_HOME": "xdg-data",
    "MPLCONFIGDIR": "matplotlib",
    "TRITON_CACHE_DIR": "triton",
    # Without this torch names the folder after getpass.getuser(), which raises for a uid that has
    # no passwd entry (uid 10001 on the server).
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "PYTORCH_KERNEL_CACHE_PATH": "torch-kernels",
    "CUDA_CACHE_PATH": "nv-compute-cache",
    "NUMBA_CACHE_DIR": "numba",
    "WANDB_DIR": "wandb",
    "WANDB_CACHE_DIR": "wandb-cache",
    "WANDB_CONFIG_DIR": "wandb-config",
}

# Could send a cache, a request or a credential somewhere else: removed.
REMOVED = (
    "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE",   # deprecated; warn when set
    "HUGGINGFACE_HUB_CACHE", "HUGGINGFACE_ASSETS_CACHE",
    "HF_ENDPOINT", "HF_INFERENCE_ENDPOINT", "HUGGINGFACE_CO_RESOLVE_ENDPOINT",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_ENABLE_HF_TRANSFER",
    "WANDB_API_KEY", "WANDB_BASE_URL",
)

_USER_VARIABLES = ("LOGNAME", "USER", "LNAME", "USERNAME")     # what getpass.getuser() reads before the passwd file


def tmp_root(explicit=None):
    """The folder the run may write to: the argument, else TMPDIR, else what tempfile picks."""
    for candidate in (explicit, os.environ.get("TMPDIR")):
        if candidate:
            return os.path.abspath(os.fspath(candidate))
    return os.path.abspath(tempfile.gettempdir())


def plan(explicit_tmp_root=None):
    """{variable: value} that apply() would set. Pure: reads the environment, changes nothing."""
    base = os.path.join(tmp_root(explicit_tmp_root), CACHE_FOLDER)
    values = dict(SWITCHES)
    for name, folder in CACHE_HOMES.items():
        values[name] = os.path.join(base, *folder.split("/"))
    return values


def apply(explicit_tmp_root=None):
    """Set the offline switches and cache homes in os.environ. Idempotent, never raises.

    Returns {"tmp_root", "cache_root", "set": {variable: value}, "removed": [variable, ...]}.
    """
    root = tmp_root(explicit_tmp_root)
    values = plan(root)
    removed = []
    try:
        for name, value in values.items():
            os.environ[name] = value
        for name in REMOVED:
            if os.environ.pop(name, None) is not None:
                removed.append(name)
        os.environ.setdefault("TMPDIR", root)
        os.environ.setdefault("HOME", root)       # "~" must never fall back to a passwd lookup
        if not any(os.environ.get(name) for name in _USER_VARIABLES):
            os.environ["USER"] = "kw"
        os.makedirs(os.path.join(root, CACHE_FOLDER), exist_ok=True)
    except Exception:            # a read-only TMPDIR must not stop the run; the libraries create what they need
        pass
    return {"tmp_root": root, "cache_root": os.path.join(root, CACHE_FOLDER), "set": values, "removed": removed}


# ----------------------------------------------------------------------------------------------
# In-process network refusal.

_blocked = []              # (event, detail) per refused call, for the run log
_installed = False
_AF_UNIX = 1
_NAME_LOOKUPS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo")
_SOCKET_CALLS = ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg")


def _refuse(event, detail):
    _blocked.append((event, detail))
    raise PermissionError(13, f"network use is disabled in this run ({event})")


def _hook(event, args):
    if not event.startswith(("socket.", "urllib.", "http.")):
        return
    if event == "socket.__new__":
        family = args[1] if len(args) > 1 else -1
        if family not in (_AF_UNIX, -1):             # -1: wrapping an existing descriptor
            _refuse(event, f"family={int(family)}")
    elif event in _NAME_LOOKUPS:
        _refuse(event, "")
    elif event in _SOCKET_CALLS:
        if getattr(args[0], "family", _AF_UNIX) != _AF_UNIX:
            _refuse(event, "")
    elif event == "http.client.connect":
        _refuse(event, "")
    elif event == "urllib.Request":
        scheme = str(args[0]).split(":", 1)[0].strip().lower() if args else ""
        if scheme not in ("file", "data"):
            _refuse(event, f"scheme={scheme[:8]}")


def block_network():
    """Refuse non-UNIX sockets, name lookups and http/urllib requests for the rest of the process."""
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True


def blocked_calls():
    """[(event, detail), ...] refused so far (urllib3 probes IPv6 once at import: one entry is normal)."""
    return list(_blocked)


def main():
    info_now = plan()
    print(f"쓰기 가능한 임시 폴더: {tmp_root()}")
    for name in sorted(info_now):
        print(f"  {name}={info_now[name]}")
    print("지우는 변수: " + ", ".join(REMOVED))
    return 0


if __name__ == "__main__":
    sys.exit(main())
