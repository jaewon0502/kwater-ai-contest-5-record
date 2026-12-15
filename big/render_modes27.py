"""Re-render a 27B run's submission lines in several text modes, on the Mac, from the runner's raw records (no GPU).

Phase 0-2 (03_계획/세션_프롬프트_20261130/1_큰모델_안전판_런타임.md): kwater_27b_v2_det (text_mode caselib2),
v2_min_text and v2 normal differ only in kw_config text_mode. kw.rt.textmode rewrites finished lines and never
touches status, codes or risk levels, and the model's generation does not depend on the mode, so one GPU run's raw
records (image_id, text, header_probs) give all three files. This runs the runner's own steps on them:
kw.rt.postprocess.finalize with the codes the forced header kept (kw.rt.runner._threshold_codes), then
kw.rt.runner._apply_text_mode with the folder's casebook, then postprocess.write_submission.

    python -m big.render_modes27 --root dist/zip27/submission --raw dist/final27/out/raw_strict1.jsonl \
        --ids-from dist/final27/out/submission_strict1.jsonl --out <dir> \
        --expect caselib2=dist/final27/out/submission_strict1.jsonl

--expect MODE=FILE checks that the re-rendered MODE file is byte-identical to a file the runner wrote (proves the
offline path equals the GPU run's). The report compares the classification part of every line across modes
(status, codes, risk levels, evidence, scene_evidence) and counts differences; it never prints texts.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODES = ("caselib2", "min_text", "normal")      # caselib2_outcome on request (--modes)


def _jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def render(root, raw_path, ids, modes):
    """{mode: bytes of submission.jsonl} for the folder at root (its kw_config, laws, casebook)."""
    from kw.rt import postprocess, runner
    from kw.rt.laws import LawIndex
    root = Path(root)
    base_cfg = runner.load_config(str(root))
    records = {r["image_id"]: r for r in _jsonl(raw_path)}
    run = SimpleNamespace(cfg=base_cfg, root=str(root), records=records, fusion_applied=False, casebook=None,
                          header_forced=bool(base_cfg.header_thresholds))
    laws_file = str(base_cfg.laws_file or "").strip()
    laws = LawIndex.load(root / laws_file if laws_file else None)
    raw_by_id = {i: records[i].get("text") for i in ids if i in records}
    lines, _ = postprocess.finalize(ids, raw_by_id, base_cfg, laws, codes_by_id=runner._threshold_codes(run, raw_by_id))
    out = {}
    for mode in modes:
        cfg = SimpleNamespace(**{**vars(base_cfg), "text_mode": mode})
        mrun = SimpleNamespace(cfg=cfg, root=str(root), casebook=None)
        runner._load_casebook(mrun)
        moded = runner._apply_text_mode(cfg, lines, check=getattr(postprocess, "line_problem", None),
                                        probs=runner._text_mode_probs(SimpleNamespace(**{**vars(run), "cfg": cfg}), raw_by_id),
                                        casebook=mrun.casebook)      # the probs the runner passes in this mode
        with tempfile.TemporaryDirectory(prefix="kw_render_") as tmp:
            path = postprocess.write_submission(tmp, moded)
            out[mode] = Path(path).read_bytes()
    return out


def classification(line):
    """The part of a line the text modes must not change: status and, per code, the risk level."""
    hazards = line.get("hazards") or {}
    return {"status": line.get("status"), "codes": {c: (h or {}).get("risk_level") for c, h in hazards.items()}}


def texts(line):
    hazards = line.get("hazards") or {}
    return {"evidence": {c: (h or {}).get("evidence") for c, h in hazards.items()},
            "scene_evidence": line.get("scene_evidence")}


def compare(files):
    """Counts of lines whose classification (and evidence / scene_evidence) differ between each pair of modes."""
    parsed = {m: [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()] for m, b in files.items()}
    report = {}
    modes = list(parsed)
    for i, a in enumerate(modes):
        for b in modes[i + 1:]:
            la, lb = parsed[a], parsed[b]
            same_ids = [x.get("image_id") for x in la] == [x.get("image_id") for x in lb]
            report[f"{a}~{b}"] = {
                "same_image_order": same_ids,
                "classification_differs": sum(classification(x) != classification(y) for x, y in zip(la, lb)),
                "evidence_or_scene_differs": sum(texts(x) != texts(y) for x, y in zip(la, lb)),
                "lines": len(la)}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--root", type=Path, required=True, help="assembled submission folder (kw_config, laws, caselib)")
    p.add_argument("--raw", type=Path, required=True, help="the runner's raw records of one run")
    p.add_argument("--ids-from", type=Path, required=True, help="a submission.jsonl of that run (the line order)")
    p.add_argument("--modes", nargs="+", default=list(MODES))
    p.add_argument("--expect", action="append", default=[], metavar="MODE=FILE")
    p.add_argument("--out", type=Path, required=True, help="folder for <mode>.jsonl and render.json")
    a = p.parse_args(argv)
    ids = [x["image_id"] for x in _jsonl(a.ids_from)]
    files = render(a.root, a.raw, ids, a.modes)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"root": str(a.root), "raw": str(a.raw), "lines": len(ids), "files": {}, "expect": {}}
    for mode, data in files.items():
        (a.out / f"{mode}.jsonl").write_bytes(data)
        report["files"][mode] = hashlib.sha256(data).hexdigest()
    for spec in a.expect:
        mode, path = spec.split("=", 1)
        report["expect"][spec] = files.get(mode) == Path(path).read_bytes()
    report["compare"] = compare(files)
    (a.out / "render.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"expect": report["expect"], "compare": report["compare"]}, indent=1))
    return 0 if all(report["expect"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
