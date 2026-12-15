"""Write colab/v1/<tag>.json (the rehearsal settings of colab/rehearse_v1.sh) from a kw.expb_judge result.

    .venv/bin/python tools/make_v1_config.py --tag v1b --judge data/expb/judge/results.json \
        --adapter data/expb/adapters/expB_v1h_v1c_all/epoch-3 [--epoch 3] [--variant B_thr]

Dev-only. The kw_config of both submissions (normal, min_text) carries the shipped thresholds
(Fan & Lin mean over all folds, `ship_<variant>_e<epoch>` in the judge result); the header-only forced
check of each fold uses that fold's nested thresholds (the ones its validation score was computed with).
The same file is read by the Mac packing step (--print-config normal|min), so the ZIPs and the
rehearsal cannot drift apart.

A text-test variant of an existing tag (same model, adapter, thresholds and min pair; only the "normal"
submission's text_mode differs) is copied, not rebuilt from the judge result:
    .venv/bin/python tools/make_v1_config.py --tag v1b_mev --from-tag v1b --text-mode min_evidence
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def build(tag, judge, adapter, epoch, variant, prompt, fusion=None, assets_json="submission_v1/assets.json",
          readme="submission_v1/README.md"):
    """fusion = None, or {"probe": local .npz, "name": name in the submission, "src": its path on Colab,
    "weight": fusion_weight_a} for an A·B variant (no per-fold forced check: A has no per-fold probes)."""
    r = json.loads(Path(judge).read_text(encoding="utf-8"))
    ship = r["thresholds"][f"ship_{variant}_e{epoch}"]
    nested = r["thresholds"].get(f"{variant}_e{epoch}", {})
    folds = r["folds"]
    meta = json.loads((Path(adapter) / "kw_train_meta.json").read_text(encoding="utf-8"))
    if meta.get("epoch") != epoch:
        raise SystemExit(f"{adapter}: kw_train_meta.json says epoch {meta.get('epoch')}, not {epoch}")
    common = {"header_thresholds": {c: round(float(t), 6) for c, t in ship.items()}}
    if fusion:
        common.update(fusion_probe=fusion["name"], fusion_weight_a=float(fusion["weight"]))
        if fusion.get("mode", "prob") != "prob":
            common["fusion_mode"] = fusion["mode"]
        if fusion.get("codes"):
            common["fusion_codes"] = list(fusion["codes"])
    out = {
        "tag": tag, "variant": variant, "judge": str(judge), "judge_folds": folds, "partial": r["partial"],
        "adapter_run": "expB_v1h_v1c_all", "epoch": epoch,
        "adapter_sha256": sha256(Path(adapter) / "adapter_model.safetensors"),
        "prompt": prompt, "assets_json": assets_json, "readme": readme,
        "config": {"normal": dict(common), "min": dict(common, text_mode="min_text")},
        "forced": {"epoch": epoch, "folds": folds,
                   "thresholds": {f"f{k}": {c: round(float(v[i]), 6) for c, v in nested.items()} for i, k in enumerate(folds)}},
    }
    if fusion:
        del out["forced"]
        out.update(fusion_probe_src=fusion["src"], fusion_probe_sha256=sha256(fusion["probe"]))
    return out


TEXT_VARIANT_README = "submission_v1t/README.md"   # submission_v1/README.md with every text_mode described
CASELIB_SRC = "submission_v1t/caselib_v1.json"     # byte copy of 03_계획/사례집_v1.json (text mode caselib)
CASELIB_FILE = "caselib.json"                      # its name inside the submission
CASELIB2_SRC = "submission_v1t/caselib_v2.json"   # byte copy of 03_계획/사례집_v2.json (text mode caselib2)
CASELIB2_OUTCOME_SRC = "submission_v1t/caselib_v2_outcome.json"   # v2 + outcome sentences (text mode caselib2_outcome);
                                                   # its ZIP needs an assets.json naming this file by sha256 (pack_zip)
OUTCOME_MIN_PROB = 0.5                             # its gate: header P(Y) >= 0.5 (fixed, outc27 verify/1_*; not fitted)
CASELIB_SRCS = {"caselib": CASELIB_SRC, "caselib2": CASELIB2_SRC, "caselib2_outcome": CASELIB2_OUTCOME_SRC}


def derive(source, tag, text_mode, readme=TEXT_VARIANT_README):
    """A copy of the config `source` (dict) with only its tag, the "normal" submission's text_mode and the README
    changed. The README is the v1 one with the text_mode row describing every mode (min_evidence, min_lowconf,
    augment and its generative-AI note); the shipped v1b keeps submission_v1/README.md. readme=None keeps the
    source's. The result's normal config must pass tools/assemble_submission.check_config (min_lowconf needs
    thresholds)."""
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import assemble_submission           # puts the repository on sys.path itself
    finally:
        sys.path.remove(str(REPO / "tools"))
    out = json.loads(json.dumps(source))
    out["tag"] = tag
    if readme is not None:
        out["readme"] = readme
    out["config"]["normal"]["text_mode"] = text_mode
    if text_mode == "normal":
        del out["config"]["normal"]["text_mode"]
    if text_mode in CASELIB_SRCS:
        # the casebook ships as caselib.json; caselib_src is what tools/pack_zip.py --caselib copies
        out["config"]["normal"]["caselib_file"] = CASELIB_FILE
        out["caselib_src"] = CASELIB_SRCS[text_mode]
    if text_mode == "caselib2_outcome":
        out["config"]["normal"]["outcome_min_prob"] = OUTCOME_MIN_PROB
    try:
        assemble_submission.check_config(out["config"]["normal"])
    except assemble_submission.AssembleError as exc:
        raise SystemExit(f"{tag}: {exc}") from None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--judge", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--epoch", type=int, default=3)
    p.add_argument("--variant", default="B_thr")
    p.add_argument("--prompt", default="prompts/system_prompt_v1c_h.txt")
    p.add_argument("--fusion-probe", type=Path, help="A·B variant: the local probe .npz that is shipped")
    p.add_argument("--fusion-name", default="probe_a.npz", help="its file name inside the submission")
    p.add_argument("--fusion-src", default="", help="its path on Colab (e.g. /content/drive/MyDrive/kwater/code/<name>)")
    p.add_argument("--fusion-weight", type=float, default=0.5)
    p.add_argument("--fusion-mode", default="prob", choices=("prob", "logit"))
    p.add_argument("--fusion-codes", default="", help="comma-separated codes that are fused (others use B alone); empty = all")
    p.add_argument("--assets-json", default="submission_v1/assets.json")
    p.add_argument("--readme", default="submission_v1/README.md")
    p.add_argument("--print-config", choices=("normal", "min"), help="print the kw_config overrides of an existing tag")
    p.add_argument("--from-tag", help="copy colab/v1/<from-tag>.json and change only the normal text_mode (--text-mode)")
    p.add_argument("--text-mode", help="with --from-tag: text_mode of the normal submission (kw.rt.textmode.MODES)")
    args = p.parse_args(argv)
    out = REPO / "colab" / "v1" / f"{args.tag}.json"
    if args.print_config:
        print(json.dumps(json.loads(out.read_text(encoding="utf-8"))["config"][args.print_config], ensure_ascii=False))
        return 0
    if args.from_tag or args.text_mode:
        if not (args.from_tag and args.text_mode):
            p.error("--from-tag and --text-mode go together")
        source = json.loads((REPO / "colab" / "v1" / f"{args.from_tag}.json").read_text(encoding="utf-8"))
        cfg = derive(source, args.tag, args.text_mode)
        out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{out}: {args.from_tag} with normal text_mode {args.text_mode!r} · {cfg['config']['normal']}")
        return 0
    if args.judge is None or args.adapter is None:
        p.error("--judge and --adapter are needed to write a config")
    fusion = None
    if args.fusion_probe:
        if not args.fusion_src:
            p.error("--fusion-src is needed with --fusion-probe")
        fusion = {"probe": args.fusion_probe, "name": args.fusion_name, "src": args.fusion_src, "weight": args.fusion_weight,
                  "mode": args.fusion_mode, "codes": [c for c in args.fusion_codes.split(",") if c]}
    cfg = build(args.tag, args.judge, args.adapter, args.epoch, args.variant, args.prompt, fusion, args.assets_json, args.readme)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: adapter {cfg['adapter_sha256'][:12]}… · thresholds {cfg['config']['normal']['header_thresholds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
