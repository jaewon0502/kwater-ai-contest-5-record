"""Write the session configs and wrappers of the next 27B training run (03_계획/다음학습_설계/실행절차.md).

    .venv/bin/python tools/next27_configs.py          writes colab/v1/next27_<id>.json and colab/session_n27_<id>.sh
    .venv/bin/python tools/next27_configs.py --check  exit 1 when a written file differs from what this would write

Every config is colab/v1/big27.json (model, expected LoRA counts) with one recipe and one fold; the autopilot job
session:n27_<id> runs colab/session_n27_<id>.sh → colab/session_next27.sh (A100 80GB only, gates) → colab/session_q35.sh.

Stage 0  p          no training: the B0 fold-0 adapter at 384 and 1024 tokens (fold 0) and on its training photos
                    (folds 1, 2) → $KW_PERSIST/sessions/n27_p/gates.json (r1024, dmix, any)
Stage 1  c0         B0 retrained in this runtime, fold 0 (environment control); runs when any gate passed
         a          C2 r1024, fold 0 (requires r1024)
         b          C3 dmix20, fold 0 (requires dmix)
Stage 2  <r>_f1, <r>_f2 (and ab_f0)   the recipe that passed (a, b, or both = ab) on the other folds, with the HF B0
                    adapter of the same fold validated in the same runtime (extra_vals b0e3)
Stage 3  <r>_all    the recipe on every row (no validation)
Stage 2 and 3 have no "requires": the execution session starts them by hand after reading the fold-0 gate
(tools/next27_compare.py ap), as 실행절차.md says.
Dev-only (not shipped).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V1 = REPO / "colab" / "v1"
INPUTS = "next27_in"          # under $KW_PERSIST (Drive kwater/expB/next27_in): B0 adapters uploaded from the Mac
LOG = "--log-decision-loss"
RECIPES = {
    "a": {"kw_tag": "n27a", "args": "--max-pixels 1048576", "note": "C2 r1024: max_pixels 1024·32·32 (학습과 추론)"},
    "b": {"kw_tag": "n27b", "args": "--decision-mix 0.2", "note": "C3 dmix20: 판정 8토큰 손실 몫 0.2"},
    "ab": {"kw_tag": "n27ab", "args": "--max-pixels 1048576 --decision-mix 0.2", "note": "C2 + C3"},
    "c0": {"kw_tag": "n27c0", "args": "", "note": "B0 그대로, 이 런타임에서 다시 학습 (환경 대조군)"},
}


def base():
    big = json.loads((V1 / "big27.json").read_text(encoding="utf-8"))
    return {"model": big["model"], "expect": big["expect"],
            "jit_probe": {"images": "", "max_new_tokens": 8},
            "bench": {"epoch": 3, "header_thresholds_source": big["bench"]["header_thresholds_source"],
                      "header_thresholds": big["bench"]["header_thresholds"], "runs": []},
            "korean": big["korean"]}


def config(cid, note, fold, kw_tag, train_args, epochs, requires=None, extra=None, skip=False, probe=False):
    cfg = {"tag": f"n27_{cid}", "note": note + " (03_계획/다음학습_설계/실행절차.md)"}
    cfg.update(base())
    cfg["train"] = {"fold": fold, "kw_tag": kw_tag, "train_args": " ".join(a for a in (train_args, LOG) if a)}
    if skip:
        cfg["train"]["skip"] = True
    cfg["validate"] = {"fold": 0 if fold == "none" else fold, "epochs": epochs}
    if requires:
        cfg["requires"] = requires
    if extra:
        cfg["extra_vals"] = extra
    if probe:
        cfg["probe_gates"] = True
    return cfg


def all_configs():
    out = {}
    adapter0 = f"{INPUTS}/f0_e3_bf16.tar"
    out["p"] = config("p", "0단계 탐침: B0 fold 0 어댑터를 384·1024 토큰으로, 학습 사진(fold 1·2)으로 검증. 학습 없음",
                      0, "n27p", "", [], skip=True, probe=True, extra=[
                          {"tag": "p384", "adapter": adapter0},
                          {"tag": "p1024", "adapter": adapter0, "infer_args": "--max-pixels 1048576 --allow-prompt-mismatch"},
                          {"tag": "pin1", "adapter": adapter0, "fold": 1, "infer_args": "--allow-train-overlap"},
                          {"tag": "pin2", "adapter": adapter0, "fold": 2, "infer_args": "--allow-train-overlap"}])
    out["p"]["probe_hf_ref"] = f"{INPUTS}/b0_f0_val_e3_hdr.jsonl"   # the HF A100 record of the same adapter (reading only)
    out["c0"] = config("c0", "1단계: " + RECIPES["c0"]["note"], 0, RECIPES["c0"]["kw_tag"], "", [3], requires=["any"])
    out["a"] = config("a", "1단계: " + RECIPES["a"]["note"], 0, RECIPES["a"]["kw_tag"], RECIPES["a"]["args"], [3],
                      requires=["r1024"])
    out["b"] = config("b", "1단계: " + RECIPES["b"]["note"], 0, RECIPES["b"]["kw_tag"], RECIPES["b"]["args"], [2, 3],
                      requires=["dmix"])
    for r in ("a", "b", "ab"):
        folds = (0, 1, 2) if r == "ab" else (1, 2)
        for k in folds:
            out[f"{r}_f{k}"] = config(f"{r}_f{k}", f"2단계: {RECIPES[r]['note']}, fold {k}", k, RECIPES[r]["kw_tag"],
                                      RECIPES[r]["args"], [3], extra=[{"tag": "b0e3", "adapter": f"{INPUTS}/f{k}_e3_bf16.tar"}])
        out[f"{r}_all"] = config(f"{r}_all", f"3단계: {RECIPES[r]['note']}, 전체 데이터", "none", RECIPES[r]["kw_tag"],
                                 RECIPES[r]["args"], [])
    return out


def wrapper(cid):
    return ("#!/usr/bin/env bash\n"
            f"# autopilot 작업 session:n27_{cid} → colab/session_next27.sh (설정 colab/v1/next27_{cid}.json). tools/next27_configs.py 가 쓴 파일.\n"
            f'KW_N27={cid} exec bash "$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)/session_next27.sh" "$@"\n')


def files():
    out = {}
    for cid, cfg in all_configs().items():
        out[V1 / f"next27_{cid}.json"] = json.dumps(cfg, ensure_ascii=False, indent=1) + "\n"
        out[REPO / "colab" / f"session_n27_{cid}.sh"] = wrapper(cid)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    bad = []
    for path, text in files().items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                bad.append(str(path.relative_to(REPO)))
        else:
            path.write_text(text, encoding="utf-8")
            if path.suffix == ".sh":
                path.chmod(0o755)
    if bad:
        print("다른 파일: " + ", ".join(bad))
        return 1
    print(("확인" if args.check else "썼습니다") + f": {len(files())}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
