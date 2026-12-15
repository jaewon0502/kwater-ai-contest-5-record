"""Pre-registered gates of the external-data 27B run (03_계획/다음학습_설계/외부데이터_실행절차.md 3절).

    KW_DATA_DIR=<data> python tools/ext27_gate.py fold0 --b0 B0_F0_RAW --c0 C0_F0_RAW --ext EXT_F0_RAW --json out.json
    KW_DATA_DIR=<data> python tools/ext27_gate.py final --ext 0=R0 --ext 1=R1 --ext 2=R2 \
        --b0 0=B0 --b0 1=B1 --b0 2=B2 --json out.json

Every input is a kw.infer_val header-only raw.jsonl of the provided out-of-fold photos (folds_v1_k3_seed42), measured
in the same runtime: b0 = the current adapter set (HF-trained B0), c0 = the B0 recipe retrained on this server
(fold 0 only, the environment control), ext = the run with the external photos. Numbers come from
tools/next27_compare.py (macro AP×70 of one fold; nested macro F1×70 of three folds, thresholds of the other two
folds, at most 3 codes, paired photo bootstrap 2,000 resamples, seed 0).

fold0  env:  |c0 − b0| macro AP×70 <= ENV_MAX, else verdict stop_env (this runtime cannot resolve the gate).
       harm: ext − b0 macro AP×70 <= HARM_MAX, else verdict stop_harm. Otherwise continue (folds 1 and 2).
final  adopt:  nested all(ext) − all(b0) >= ADOPT_MIN, bootstrap 2.5% > 0, and the four codes without external
               labels lose at most GUARD_MAX of the 8-code macro F1×70 (70/8 × sum of their F1 differences).
       gray:   not adopt, difference >= GRAY_MIN and the guard holds: reported to the user, no automatic full run.
       reject: otherwise.
Both: a record without all 8 header probabilities (scored as P = 0 by the shared tools) makes the verdict invalid,
which stops the server script like any other verdict that is not continue / adopt.
Fixed before any number is seen; nothing here picks among variants. Reads text records only. Dev-only (not shipped).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import next27_compare as nc  # noqa: E402

EXT_CODES = ("fall_height", "struck_by_lifting", "fire_explosion", "other")     # codes the 71407 selection labels
NO_EXT_CODES = tuple(c for c in MAJOR_CODES if c not in EXT_CODES)
ENV_MAX, HARM_MAX = 1.5, -1.0
ADOPT_MIN, GRAY_MIN, GUARD_MAX = 1.5, 0.5, 1.0


def n_missing(value):
    """Total count in a missing_header_probs entry of tools/next27_compare.py (ints, lists of ids, nested dicts)."""
    if isinstance(value, dict):
        return sum(n_missing(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return int(value or 0)


def cmd_fold0(args):
    ap = lambda cand, base: nc.cmd_ap(argparse.Namespace(cand=cand, base=base, fold=0, folds_file=None))  # noqa: E731
    env, ext_b0, ext_c0 = ap(args.c0, args.b0), ap(args.ext, args.b0), ap(args.ext, args.c0)
    d_env, d_ext = env["diff"]["macro_ap70"], ext_b0["diff"]["macro_ap70"]
    missing = {k: r["missing_header_probs"] for k, r in (("c0_b0", env), ("ext_b0", ext_b0))}
    verdict = ("invalid" if n_missing(missing) else "stop_env" if abs(d_env) > ENV_MAX
               else "stop_harm" if d_ext <= HARM_MAX else "continue")
    return {
        "rule": f"|c0 − b0| <= {ENV_MAX} else stop_env; ext − b0 <= {HARM_MAX} → stop_harm; else continue",
        "verdict": verdict, "missing_header_probs": missing,
        "macro_ap70": {"b0": ext_b0["base"]["macro_ap70"], "c0": env["cand"]["macro_ap70"], "ext": ext_b0["cand"]["macro_ap70"]},
        "c0_minus_b0": {"macro_ap70": d_env, "boot": env["boot_macro_diff"]},
        "ext_minus_b0": {"macro_ap70": d_ext, "per_code_ap": ext_b0["diff"]["per_code_ap"], "boot": ext_b0["boot_macro_diff"]},
        "ext_minus_c0": {"macro_ap70": ext_c0["diff"]["macro_ap70"], "boot": ext_c0["boot_macro_diff"]},
    }


def contribution(per_code_f1, codes):
    """Points of the 8-code macro F1×70 that `codes` moved: 70 / 8 × sum of their F1 differences."""
    return round(70.0 / len(MAJOR_CODES) * sum(per_code_f1[c] for c in codes), 3)


def verdict_of(diff_all, boot_lo, guard):
    if diff_all >= ADOPT_MIN and boot_lo > 0 and guard >= -GUARD_MAX:
        return "adopt"
    if diff_all >= GRAY_MIN and guard >= -GUARD_MAX:
        return "gray"
    return "reject"


def cmd_final(args):
    nested = nc.cmd_nested(argparse.Namespace(cand=args.ext, base=args.b0))
    per = nested["diff"]["per_code_f1"]
    guard, gain = contribution(per, NO_EXT_CODES), contribution(per, EXT_CODES)
    d_all, lo = nested["diff"]["all"], nested["boot_all_diff"]["lo"]
    return {
        "rule": (f"adopt: ext − b0 nested all >= +{ADOPT_MIN}, bootstrap 2.5% > 0, codes without external labels "
                 f"{list(NO_EXT_CODES)} lose <= {GUARD_MAX}; gray: not adopt, >= +{GRAY_MIN} and the same guard; else reject"),
        "verdict": "invalid" if n_missing(nested["missing_header_probs"]) else verdict_of(d_all, lo, guard),
        "nested_all": {"ext": nested["cand"]["all"], "b0": nested["base"]["all"], "diff": d_all, "boot": nested["boot_all_diff"]},
        "nested_lenient": nested["lenient"],
        "points_from_codes": {"without_external_labels": guard, "with_external_labels": gain},
        "per_code_f1_diff": per, "core_diff": nested["diff"]["core"], "core_main_diff": nested["diff"]["core_main"],
        "missing_header_probs": nested["missing_header_probs"], "thresholds": nested["thresholds"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fold0", help="fold 0 뒤: 환경 대조와 해로움 확인")
    a.add_argument("--b0", type=Path, required=True)
    a.add_argument("--c0", type=Path, required=True)
    a.add_argument("--ext", type=Path, required=True)
    a.add_argument("--json", type=Path)
    b = sub.add_parser("final", help="3 fold 뒤: 중첩 macro F1×70 판정")
    b.add_argument("--ext", action="append", required=True, metavar="FOLD=RAW")
    b.add_argument("--b0", action="append", required=True, metavar="FOLD=RAW")
    b.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = cmd_fold0(args) if args.cmd == "fold0" else cmd_final(args)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"VERDICT {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
