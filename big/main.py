"""Entry point of the large-model test submission (branch big-exl3).

    python main.py --input-dir /input --output-dir /output

The usual main.py (copied next to this file as base_main.py, unchanged) with one difference: kw.rt.runner
builds the ExLlamaV3 generator of big.exl3gen instead of the transformers one. Post-processing, the
time budget, the child process and the fallback lines are the usual ones.
"""
import time

_T0 = time.monotonic()

import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.abspath(__file__))
while ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)

import base_main  # noqa: E402  (submission_template/main.py)

base_main._T0 = _T0


def build_exl3(cfg, root):
    import torch
    if not torch.cuda.is_available():
        return None, "CUDA 없음"
    from big import exl3gen
    return exl3gen.load_generator(cfg, root), "ExLlamaV3"


def main(argv):
    try:
        from kw.rt import runner
        runner.build_generator = build_exl3
    except BaseException as exc:
        base_main.say(f"주의: 실행 모듈을 바꾸지 못했습니다 ({base_main.kind(exc)})")
    base_main.main(argv)


if __name__ == "__main__":
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except Exception:
                pass
        main(sys.argv[1:])
    except BaseException:
        pass
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)
