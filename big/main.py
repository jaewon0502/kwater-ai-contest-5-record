"""Entry point of the 27B submission (Qwen3.8-27B EXL3 + LoRA, branch big-exl3).

    python main.py --input-dir /input --output-dir /output

The usual main.py (copied next to this file as base_main.py, unchanged) with one difference: kw.rt.runner
builds the ExLlamaV3 generator of big.exl3gen instead of the transformers one. Post-processing, the
time budget, the child process and the fallback lines are the usual ones.

knobs.json (big/knobs.py, p10): read once here. Off (absent, empty, {} or invalid) means the code of today runs as it
was: no overlay, the generator built exactly as before. On, its "kw" section overlays kw_config.json after the
runner reads it (and after any KW_* variable), and the generator gets the whole set (members, kNN, classifier).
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
KNOBS = {}


def build_exl3(cfg, root):
    import torch
    if not torch.cuda.is_available():
        return None, "CUDA 없음"
    from big import exl3gen
    if not KNOBS:
        return exl3gen.load_generator(cfg, root), "ExLlamaV3"
    return exl3gen.load_generator(cfg, root, knobs=KNOBS), "ExLlamaV3"


def _early_terms_hook(runner):
    """(big-p10, 12/03) runner._model wrapped so the kNN / classifier terms run before the 27B loads, in the process
    that builds the generator (the forked child when generation is isolated: CUDA must not start in the parent)."""
    original = runner._model

    def _model_with_early_terms(run, items):
        if not items:          # no photo: _model_isolated runs this in the parent; nothing to compute anyway
            return original(run, items)
        try:
            from big import exl3gen

            def seed():
                runner.seed_everything(runner.resolve_seed(run.root)[0])
            line = exl3gen.early_terms(ROOT, KNOBS, list(items), seed=seed)
            if line:
                base_main.say(line)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            base_main.say(f"주의: 분류기·kNN을 먼저 돌리지 못했습니다 ({base_main.kind(exc)})")
        return original(run, items)
    runner._model = _model_with_early_terms


def _overlay_config(runner, kw):
    """runner.load_config with knobs.json's "kw" section applied on top (dataclasses.replace)."""
    import dataclasses
    load = runner.load_config

    def load_config(root):
        return dataclasses.replace(load(root), **kw)
    runner.load_config = load_config


def main(argv):
    global KNOBS
    try:
        from kw.rt import runner
        runner.build_generator = build_exl3
    except BaseException as exc:
        base_main.say(f"주의: 실행 모듈을 바꾸지 못했습니다 ({base_main.kind(exc)})")
    try:
        from big import knobs
        KNOBS, notes = knobs.load(ROOT)
        if KNOBS:            # on: checked again against the header codes, as the assembly and the swap check it
            import json
            from kw.rt import header
            with open(os.path.join(ROOT, "kw_config.json"), encoding="utf-8") as handle:
                values = json.load(handle)
            KNOBS, notes = knobs.load(ROOT, codes=list(header.header_codes(values if isinstance(values, dict) else {})))
        for note in notes:
            base_main.say(f"주의: {note}")
        if KNOBS.get("kw"):
            _overlay_config(runner, dict(KNOBS["kw"]))
        if "blend" in KNOBS and ("knn" in KNOBS or "classifier" in KNOBS):
            _early_terms_hook(runner)
    except BaseException as exc:
        KNOBS = {}
        base_main.say(f"주의: knobs.json 을 쓰지 못했습니다 ({base_main.kind(exc)}). 기본 설정으로 합니다")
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
