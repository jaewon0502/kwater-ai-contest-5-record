"""Pre-registered gates of LoRA_cls_v2 (03_계획/세션_프롬프트_20261130/3_분류_교사증류_반사실짝_LoRA_cls_v2.md, 2-4).

    KW_DATA_DIR=<data> python tools/cls_v2_gate.py fold0 --b0 B0_F0_RAW --c0 C0_F0_RAW --cand CAND_F0_RAW [--json OUT]
    KW_DATA_DIR=<data> python tools/cls_v2_gate.py final --cand 0=R0 --cand 1=R1 --cand 2=R2 \
        --b0 0=B0 --b0 1=B1 --b0 2=B2 [--json OUT]

Inputs are kw.infer_val header-only raw.jsonl files of the provided out-of-fold photos, measured in one runtime:
b0 = the current adapter set, c0 = the B0 recipe retrained in that runtime (fold 0), cand = the candidate. The
original labels are the truth everywhere (teacher labels never reach validation).

fold0  the ext27 rules (tools/ext27_gate.py): |c0 − b0| macro AP×70 <= 1.5 else stop_env; cand − b0 <= −1.0 →
       stop_harm; otherwise continue. AP has no decision, so only the strict value exists here.
fold0  --c5 (02_검증/분류_v2_20261130/prereg_C5.md, the all-in plan): stop_env as above; then pass when
       cand − b0 >= +1.2 (paired SD about 0.6), otherwise fail (the next run drops an ingredient).
final  adopt when all hold: nested macro F1×70 cand − b0 >= +1.5 strict with the bootstrap 2.5% point > 0; the same
       decisions scored under rev.94 (lenient) >= +1.0; no code falls by more than 1.0 point of the 70-point macro
       (70/8 × its strict F1 difference >= −1.0). Otherwise reject. A record without all 8 header probabilities makes
       either verdict invalid.
Fixed before any candidate is measured; nothing here picks among variants. Dev-only (not shipped).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw.rt.codes import MAJOR_CODES  # noqa: E402
from tools import ext27_gate as eg  # noqa: E402
from tools import next27_compare as nc  # noqa: E402

STRICT_MIN, LENIENT_MIN, CODE_DROP_MAX = 1.5, 1.0, 1.0
C5_PASS = 1.2


def code_points(per_code_f1):
    """Each code's move in points of the 8-code macro F1×70: 70 / 8 × its F1 difference."""
    return {c: round(70.0 / len(MAJOR_CODES) * per_code_f1[c], 3) for c in MAJOR_CODES}


def verdict_of(strict, boot_lo, lenient, worst_code):
    ok = strict >= STRICT_MIN and boot_lo > 0 and lenient >= LENIENT_MIN and worst_code >= -CODE_DROP_MAX
    return "adopt" if ok else "reject"


def cmd_fold0(args):
    if args.c0 is None:     # trained in the B0 image on HF: no c0 retrain; the envcheck step compares b0 with its HF record
        ap = nc.cmd_ap(argparse.Namespace(cand=args.cand, base=args.b0, fold=0, folds_file=None))
        diff, missing = ap["diff"]["macro_ap70"], {"cand_b0": ap["missing_header_probs"]}
        verdict = ("invalid" if eg.n_missing(missing) else "stop_harm" if diff <= eg.HARM_MAX else "continue")
        report = {"rule": f"no c0 (same image as B0); cand − b0 <= {eg.HARM_MAX} → stop_harm; else continue",
                  "verdict": verdict, "missing_header_probs": missing,
                  "macro_ap70": {"b0": ap["base"]["macro_ap70"], "cand": ap["cand"]["macro_ap70"]},
                  "cand_minus_b0": {"macro_ap70": diff, "per_code_ap": ap["diff"]["per_code_ap"], "boot": ap["boot_macro_diff"]}}
        if getattr(args, "c5", False) and verdict == "continue":
            report.update(rule=f"prereg_C5 without c0: cand − b0 >= +{C5_PASS} → pass, else fail",
                          verdict="pass" if diff >= C5_PASS else "fail")
        elif getattr(args, "c5", False) and verdict == "stop_harm":
            report["verdict"] = "fail"
        return report
    report = eg.cmd_fold0(argparse.Namespace(b0=args.b0, c0=args.c0, ext=args.cand))
    report = dict(report, rule=report["rule"].replace("ext", "cand"))
    if getattr(args, "c5", False) and report["verdict"] not in ("stop_env", "invalid"):
        diff = report["ext_minus_b0"]["macro_ap70"]
        report.update(rule=f"prereg_C5: |c0 − b0| <= {eg.ENV_MAX} else stop_env; cand − b0 >= +{C5_PASS} → pass, else fail",
                      verdict="pass" if diff >= C5_PASS else "fail")
    return report


def cmd_final(args):
    nested = nc.cmd_nested(argparse.Namespace(cand=args.cand, base=args.b0))
    points = code_points(nested["diff"]["per_code_f1"])
    worst = min(points.values())
    strict, lo, lenient = nested["diff"]["all"], nested["boot_all_diff"]["lo"], nested["lenient"]["diff"]
    verdict = "invalid" if eg.n_missing(nested["missing_header_probs"]) else verdict_of(strict, lo, lenient, worst)
    return {
        "rule": (f"adopt: strict >= +{STRICT_MIN} with bootstrap 2.5% > 0, lenient >= +{LENIENT_MIN}, "
                 f"every code >= -{CODE_DROP_MAX} point (70/8 x F1 difference); else reject"),
        "verdict": verdict,
        "strict": {"cand": nested["cand"]["all"], "b0": nested["base"]["all"], "diff": strict, "boot": nested["boot_all_diff"]},
        "lenient": nested["lenient"], "code_points": points, "worst_code_points": worst,
        "core_diff": nested["diff"]["core"], "core_main_diff": nested["diff"]["core_main"],
        "missing_header_probs": nested["missing_header_probs"], "thresholds": nested["thresholds"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fold0")
    a.add_argument("--b0", type=Path, required=True)
    a.add_argument("--c0", type=Path, help="같은 런타임에서 다시 학습한 B0 (없으면 환경 대조 없이 판정)")
    a.add_argument("--cand", type=Path, required=True)
    a.add_argument("--c5", action="store_true", help="prereg_C5 판정 (+1.2 이상이면 pass)")
    a.add_argument("--json", type=Path)
    b = sub.add_parser("final")
    b.add_argument("--cand", action="append", required=True, metavar="FOLD=RAW")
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
