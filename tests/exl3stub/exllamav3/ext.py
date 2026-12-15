"""exllamav3.ext: the compiled extension; only hgemm_f16acc_status is reached by big/exl3gen.py."""
from types import SimpleNamespace

from exllamav3 import _engine

exllamav3_ext = SimpleNamespace(hgemm_f16acc_status=lambda device=0: _engine.hgemm_f16acc_status(device))
