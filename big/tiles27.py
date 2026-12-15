"""E1-tiles (multi-stage pipeline, stage 2): re-score large and borderline photos from 2x2 native-resolution tiles.

Fixed before any result is seen (planner 12/01, 02_검증/다음개선_조사_20261201/res_final.md; geometry and output format
as session C registered them, 02_검증/타일재검_E1_20261201/prereg_e1_tiles.md 1절, next-train tools/e1_tiles_judge.py):
- targets, fold k photos scored with the fold k adapter. "Large" = W*H > 393,216 px (smaller photos gain nothing).
  (a) every photo with sqrt(W*H / 393,216) > 2
  (b) large photos with |logit(P) - logit(t)| <= 1.0 for some code, t = that fold's nested threshold
      (dist/oof27/select.json nested.per_fold), P = the oof27 header P(Y)
  (c) per fold, the floor(n * 0.25) large photos with the smallest min_abs_d (the primary arm of the analysis)
  (d) per fold, the floor(n * 0.25) large photos with the largest scale (exploratory arm Y1)
  Collected: the union. min_abs_d = min over codes of |logit(P) - logit(t)|, P clipped to [1e-6, 1 - 1e-6].
- tiles: 2x2, tile side ceil(0.55 * side) (neighbours overlap by 10 % of the photo side), order top-left, top-right,
  bottom-left, bottom-right; cut from the photo as the runtime loads it, lossless PNG on the GPU machine only; each
  tile goes through the runtime's own resize (<= 384 tokens).
- control: per fold 50 photos of arm (c), fixed by a hash of the image id, re-run as whole photos in the same job
  (batch 50). Kept when 48 of 50 reproduce the oof27 log-odds within 0.05 on every code; a fold whose control fails
  is discarded, and the job does not pay for its tiles.
- record: the 8-code header P(Y) of every photo and tile: tiles.jsonl {"image_id", "tile", "box", "header_probs"},
  controls.jsonl {"image_id", "header_probs"}, records.jsonl (per photo: oof27 + its 4 tiles). The analysis
  (gate G-INF) is session C's.

Subcommands (never prints a label or a photo):
    plan     (Mac)     targets, tiles, controls (with their oof27 P(Y)), the time and cost estimate -> targets.json
    make     (sandbox) eval-format input folders (manifest.jsonl + images/) for the controls and the tiles
    run      (sandbox) one fold: its inputs, the control run, the control check, then the tile run (big.exl3_val with
                       the argument shape of the oof27 header runs, big/sandbox_l4.sh); its tile images are deleted
    collect  (Mac)     tiles.jsonl, controls.jsonl, records.jsonl, control.json

    python -m big.tiles27 plan --oof 0=R0 --oof 1=R1 --oof 2=R2 --select dist/oof27/select.json \
        --idmap ../06_코드/data/val/idmap.csv --folds splits/folds_v1_k3_seed42.json --out dist/tiles27/targets.json
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BUDGET_PX = 384 * 32 * 32          # kw.rt.config max_pixels: 384 vision tokens
SCALE_MIN = 2.0                    # (a)
BAND = 1.0                         # (b)
SHARE = 0.25                       # (c), (d): floor(n * 0.25) per fold
OVERLAP = 0.10                     # of the photo side
CONTROL_N = 50
CONTROL_TOL = 0.05                 # |delta logit| per code
CONTROL_MIN_OK = 48                # of CONTROL_N photos, every code within CONTROL_TOL
EPS = 1e-6                         # the clip of min_abs_d (as session C's judge)
# HF l4x1 sandbox, measured (dist/l4_measure, dist/l4_oof, 11/29): header-only, largest call 2.37 s per photo; setup
# wheelhouse 10 s, model 66 s, install 7 s, gcc 21 s; first model load 81 s, later 8.5 s; upload about 1.5 MB/s
SEC_PER_IMAGE = 2.37
SETUP_SEC = 10 + 66 + 7 + 21 + 120          # + about two minutes to unpack inputs and cast the adapters
SANDBOX_START_SEC = 300
UPLOAD_MB_PER_SEC = 1.5
POLL_SEC = 300                              # the Mac loop's pull interval: DONE is seen up to this late
USD_PER_HOUR = 0.80


class TileError(ValueError):
    pass


def logit(p):
    """Clipped log-odds (min_abs_d, the selection)."""
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log(p / (1 - p))


def exact_logit(p):
    """Log-odds without the 1e-6 clip (the control check sees differences below it)."""
    p = min(max(float(p), 1e-300), 1 - 1e-16)
    return math.log(p) - math.log1p(-p)


def tile_boxes(width, height, overlap=OVERLAP):
    """Session C's registered geometry (next-train tools/e1_tiles_judge.py 1d682c6), copied unchanged:
    tile side ceil((1 + overlap) / 2 * side), [left, top, right, bottom], TL, TR, BL, BR."""
    tw, th = math.ceil((1 + overlap) / 2 * width), math.ceil((1 + overlap) / 2 * height)
    return [[x0, y0, x0 + tw, y0 + th] for y0 in (0, height - th) for x0 in (0, width - tw)]


def tile_id(image_id, index):
    """A 32-hex id for tile `index` of `image_id` (the input format wants the organiser's id pattern)."""
    return hashlib.sha256(f"{image_id}:tile{index}".encode()).hexdigest()[:32]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def read_idmap(path):
    import csv
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["image_id"]: r for r in csv.DictReader(handle)}


def fold_pairs(values, what):
    out = {}
    for value in values or ():
        fold, _, path = value.partition("=")
        if not fold.isdigit() or not path:
            raise TileError(f"{what}: expected FOLD=PATH, got {value!r}")
        out[int(fold)] = Path(path)
    return out


def plan(oofs, per_fold_thresholds, idmap, fold_of, budget=BUDGET_PX, scale_min=SCALE_MIN, band=BAND, share=SHARE,
         control_n=CONTROL_N, control_min_ok=CONTROL_MIN_OK):
    """{"folds": {k: {"thresholds", "targets", "control_image_ids", "control_reference"}}, "counts", "estimate",
    "rule"}. control_reference holds the oof27 P(Y) of the control photos (model outputs, for the in-job check)."""
    folds, counts = {}, {"photos": 0, "targets": 0, "a": 0, "b": 0, "c": 0, "d": 0, "a_and_b": 0, "b_tight": 0,
                         "tiles": 0, "control": 0, "too_small_but_near": 0, "by_fold": {}}
    pixels = []
    for fold in sorted(oofs):
        thr = per_fold_thresholds[str(fold)]
        codes = list(thr)
        rows = []
        for raw in oofs[fold]:
            image_id = raw["image_id"]
            row = idmap.get(image_id)
            if row is None:
                raise TileError(f"fold {fold}: a photo is not in the id map")
            if fold_of.get(row["sample_id"]) != fold:
                raise TileError(f"fold {fold}: a photo of fold {fold_of.get(row['sample_id'])}")
            probs = raw.get("header_probs")
            if not isinstance(probs, dict) or set(probs) != set(codes):
                raise TileError(f"fold {fold}: a photo without header P(Y) for every code")
            w, h = int(row["width"]), int(row["height"])
            gap = {c: round(logit(probs[c]) - logit(thr[c]), 6) for c in codes}
            rows.append({"image_id": image_id, "sample_id": row["sample_id"], "width": w, "height": h,
                         "large": w * h > budget, "scale": math.sqrt(w * h / budget), "gap": gap,
                         "min_abs_d": min(abs(v) for v in gap.values()), "probs": probs})
        n_share = int(len(rows) * share)
        large = [r for r in rows if r["large"]]
        arm_c = {r["image_id"] for r in sorted(large, key=lambda r: (r["min_abs_d"], r["image_id"]))[:n_share]}
        arm_d = {r["image_id"] for r in sorted(large, key=lambda r: (-r["scale"], r["image_id"]))[:n_share]}
        targets = []
        for r in rows:
            counts["photos"] += 1
            near = r["min_abs_d"] <= band
            counts["too_small_but_near"] += near and not r["large"]
            flags = {"a": r["scale"] > scale_min, "b": near and r["large"], "c": r["image_id"] in arm_c,
                     "d": r["image_id"] in arm_d}
            if not any(flags.values()):
                continue
            boxes = tile_boxes(r["width"], r["height"])
            targets.append({"image_id": r["image_id"], "sample_id": r["sample_id"], "fold": fold, "width": r["width"],
                            "height": r["height"], "scale": round(r["scale"], 4), **flags,
                            "min_abs_d": round(r["min_abs_d"], 6), "gap": r["gap"],
                            "tiles": [{"tile": i, "tile_id": tile_id(r["image_id"], i), "box": box}
                                      for i, box in enumerate(boxes)]})
            for key in ("a", "b", "c", "d"):
                counts[key] += flags[key]
            counts["a_and_b"] += flags["a"] and flags["b"]
            counts["b_tight"] += flags["b"] and r["min_abs_d"] <= 0.693
            counts["tiles"] += len(boxes)
            pixels += [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        control = sorted(arm_c, key=lambda i: hashlib.sha256(f"control:{i}".encode()).hexdigest())[:control_n]
        by_id = {r["image_id"]: r for r in rows}
        folds[str(fold)] = {"thresholds": thr, "targets": targets, "control_image_ids": control,
                            "control_reference": {i: by_id[i]["probs"] for i in control},
                            "share_n": n_share, "cutoff_c": round(max((by_id[i]["min_abs_d"] for i in arm_c), default=0), 6)}
        counts["targets"] += len(targets)
        counts["control"] += len(control)
        counts["by_fold"][str(fold)] = {"targets": len(targets), "tiles": 4 * len(targets), "control": len(control),
                                        "share_n": n_share}
    pixels.sort()
    counts["tile_pixels"] = {"min": pixels[0] if pixels else 0, "median": pixels[len(pixels) // 2] if pixels else 0,
                             "max": pixels[-1] if pixels else 0, "over_budget": sum(1 for p in pixels if p > budget)}
    rule = {"budget_px": budget, "scale_min": scale_min, "band": band, "share": share, "overlap": OVERLAP,
            "geometry": "tile side ceil((1 + overlap) / 2 * side), TL TR BL BR", "control_n": control_n,
            "control_tol": CONTROL_TOL, "control_min_ok": control_min_ok}
    return {"folds": folds, "counts": counts, "estimate": estimate(counts), "rule": rule}


def estimate(counts, upload_mb=0.0):
    """L4 seconds and USD for the job from the measured rates (SEC_PER_IMAGE is the largest call measured). The
    upload (after the sandbox exists) and the Mac loop's poll delay are billed too; upload_mb is filled by the
    launcher's pack step when known."""
    images = counts["tiles"] + counts["control"]
    gen = images * SEC_PER_IMAGE
    folds = max(1, len(counts.get("by_fold", {})) or 3)
    loads = 81 + (2 * folds - 1) * 9
    upload = upload_mb / UPLOAD_MB_PER_SEC
    total = SANDBOX_START_SEC + upload + SETUP_SEC + loads + gen + POLL_SEC
    return {"images": images, "generation_sec": round(gen), "loads_sec": loads, "setup_sec": SETUP_SEC,
            "start_sec": SANDBOX_START_SEC, "upload_sec": round(upload), "poll_sec": POLL_SEC,
            "total_sec": round(total), "total_min": round(total / 60, 1), "usd": round(total / 3600 * USD_PER_HOUR, 2),
            "usd_per_hour": USD_PER_HOUR, "sec_per_image": SEC_PER_IMAGE}


def make(targets_path, val_dir, out_dir, folds=None):
    """Input folders on the GPU machine: <out>/control/fold<k>/ and <out>/tiles/fold<k>/, each manifest.jsonl +
    images/. Controls are the photos' own JPEG bytes; tiles are cut from the photo as the runtime loads it
    (kw.rt.vlm.load_image) and saved as lossless PNG. Returns counts."""
    from kw.rt import vlm
    data = json.loads(Path(targets_path).read_text(encoding="utf-8"))
    paths = {p.stem: p for p in Path(val_dir).glob("*/images/*.jpg")}
    out, counts = Path(out_dir), {"control": 0, "tiles": 0, "missing": 0}
    for fold, spec in sorted(data["folds"].items()):
        if folds is not None and int(fold) not in folds:
            continue
        for kind in ("control", "tiles"):
            folder = out / kind / f"fold{fold}"
            (folder / "images").mkdir(parents=True, exist_ok=True)
            lines = []
            if kind == "control":
                for image_id in spec["control_image_ids"]:
                    src = paths.get(image_id)
                    if src is None:
                        counts["missing"] += 1
                        continue
                    (folder / "images" / f"{image_id}.jpg").write_bytes(src.read_bytes())
                    lines.append({"image_id": image_id})
                    counts["control"] += 1
            else:
                for target in spec["targets"]:
                    src = paths.get(target["image_id"])
                    if src is None:
                        counts["missing"] += 1
                        continue
                    image = vlm.load_image(src)
                    if image.size != (target["width"], target["height"]):
                        raise TileError(f"fold {fold}: a photo's size differs from the id map")
                    for tile in target["tiles"]:
                        image.crop(tuple(tile["box"])).save(folder / "images" / f"{tile['tile_id']}.png", "PNG")
                        lines.append({"image_id": tile["tile_id"]})
                        counts["tiles"] += 1
            (folder / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return counts


CONTROL_RULES = ("photos", "mean_dp")
CONTROL_MEAN_DP = 0.01       # session C's registered validity (prereg_e1_tiles.md): mean |dP| vs oof27 <= 0.01


def control_check(reference, raws, rule, control_rule="photos"):
    """{"ok", "of", "kept", "max_gap", "missing", "mean_abs_dp", "control_rule"}: a photo is ok when every code's exact
    log-odds is within rule control_tol of the reference. control_rule "photos" (the in-job rule of 12/01): the fold is
    kept with at least control_min_ok of control_n ok. "mean_dp" (session C's registered validity, adopted after the
    r1b run showed the photos rule too strict: a forced earlier header line that flips near its threshold moves the
    later codes): kept when every control photo is there and the mean |dP| over photos and codes is at most 0.01."""
    if control_rule not in CONTROL_RULES:
        raise TileError(f"control rule {control_rule!r}: one of {CONTROL_RULES}")
    got = {r["image_id"]: r.get("header_probs") for r in raws}
    ok, gaps, dps, missing = 0, [], [], 0
    for image_id, ref in reference.items():
        new = got.get(image_id)
        if not isinstance(ref, dict) or not isinstance(new, dict) or set(new) != set(ref):
            missing += 1
            continue
        gap = max(abs(exact_logit(ref[c]) - exact_logit(new[c])) for c in ref)
        gaps.append(gap)
        dps += [abs(ref[c] - new[c]) for c in ref]
        ok += gap <= rule.get("control_tol", CONTROL_TOL)
    mean_dp = sum(dps) / len(dps) if dps else None
    if control_rule == "mean_dp":
        kept = (missing == 0 and len(reference) >= rule.get("control_n", CONTROL_N) and mean_dp is not None
                and mean_dp <= CONTROL_MEAN_DP)
    else:
        kept = ok >= rule.get("control_min_ok", CONTROL_MIN_OK) and len(reference) == rule.get("control_n", CONTROL_N)
    return {"ok": ok, "of": len(reference), "kept": kept, "control_rule": control_rule,
            "mean_dp_limit": CONTROL_MEAN_DP if control_rule == "mean_dp" else None,
            "tolerance": rule.get("control_tol", CONTROL_TOL),
            "need": rule.get("control_min_ok", CONTROL_MIN_OK), "missing": missing,
            "max_gap": round(max(gaps), 6) if gaps else None,
            "mean_abs_dp": round(sum(dps) / len(dps), 6) if dps else None}


def exl3_val_argv(model, adapter, input_dir, out, concurrency=16):
    """The arguments of one header-only big.exl3_val run, as big/sandbox_l4.sh ran the oof27 folds (concurrency 16,
    LoRA call counts, no y/n head, batch 50), on an eval-format folder instead of --folds-file."""
    return ["--exl3-model", str(model), "--exl3-adapter", str(adapter), "--concurrency", str(concurrency), "--lora-count",
            "--", "--input-dir", str(input_dir), "--no-score", "--max-new-tokens", "header", "--batch-size", "50",
            "--adapter", str(adapter), "--model", str(model), "--out", str(out)]


def subprocess_runner(argv, log_path):
    """One big.exl3_val run in a fresh process (as the oof27 runs were). Returns its exit code."""
    import subprocess
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.run([sys.executable, "-m", "big.exl3_val", *argv], cwd=str(REPO), stdout=log,
                              stderr=subprocess.STDOUT).returncode


def run_fold(fold, targets_path, val_dir, model, adapter, work_dir, out_dir, runner=subprocess_runner, concurrency=16,
             control_rule="photos"):
    """One fold: its inputs, the control run and its check, the tile run when the control is kept, then its tile images
    deleted (disk). A run with summary.json is finished and skipped on a restart; any other is (re)started (kw.infer_val
    resumes by batch under the same signature). Returns {"made", "control", "control_check", "tiles"}; writes
    <out>/control_f<k>/, <out>/tiles_f<k>/, <out>/fold<k>.json."""
    import shutil
    data = json.loads(Path(targets_path).read_text(encoding="utf-8"))
    spec, rule = data["folds"][str(fold)], data.get("rule", {})
    work, out = Path(work_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = make(targets_path, val_dir, work, folds={int(fold)})
    result: dict = {"made": made}

    def one(kind):
        dest = out / f"{kind}_f{fold}"
        if (dest / "summary.json").is_file():
            return "done"
        return runner(exl3_val_argv(model, adapter, work / kind / f"fold{fold}", dest, concurrency),
                      out / f"{kind}_f{fold}.log")

    result["control"] = one("control")
    raws = read_jsonl(out / f"control_f{fold}" / "raw.jsonl") if (out / f"control_f{fold}" / "raw.jsonl").is_file() else []
    result["control_check"] = control_check(spec["control_reference"], raws, rule, control_rule)
    if result["control"] in (0, "done") and result["control_check"]["kept"]:
        result["tiles"] = one("tiles")
    else:
        result["tiles"] = "skipped: control not reproduced"
    shutil.rmtree(work / "tiles" / f"fold{fold}", ignore_errors=True)
    (out / f"fold{fold}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def collect(targets_path, oofs, control_raws, tile_raws, oof_paths=None, control_rule="photos"):
    """(tiles lines, controls lines, records, control report). Stops when an --oof file is not the one planned."""
    data = json.loads(Path(targets_path).read_text(encoding="utf-8"))
    rule = data.get("rule", {})
    for k, path in (oof_paths or {}).items():
        want = data.get("inputs", {}).get("oof", {}).get(str(k))
        if want and sha256(path) != want:
            raise TileError(f"--oof {k}: not the oof27 raw the plan was made from")
    tiles_out, controls_out, records, control = [], [], [], {}
    for fold, spec in sorted(data["folds"].items()):
        k = int(fold)
        full = {r["image_id"]: r.get("header_probs") for r in oofs[k]}
        control[fold] = control_check(spec["control_reference"], control_raws.get(k, []), rule, control_rule)
        controls_out += [{"image_id": r["image_id"], "fold": k, "header_probs": r.get("header_probs")}
                         for r in control_raws.get(k, [])]
        tiles = {r["image_id"]: r.get("header_probs") for r in tile_raws.get(k, [])}
        missing_tiles = 0
        for target in spec["targets"]:
            got = []
            for t in target["tiles"]:
                probs = tiles.get(t["tile_id"])
                missing_tiles += probs is None
                got.append(probs)
                tiles_out.append({"image_id": target["image_id"], "tile": t["tile"], "box": t["box"], "fold": k,
                                  "header_probs": probs})
            records.append({"image_id": target["image_id"], "fold": k, "a": target["a"], "b": target["b"],
                            "c": target["c"], "d": target["d"], "min_abs_d": target["min_abs_d"],
                            "scale": target["scale"], "fold_kept": control[fold]["kept"],
                            "full": full.get(target["image_id"]), "tiles": got})
        control[fold]["missing_tiles"] = missing_tiles
    return tiles_out, controls_out, records, control


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--oof", action="append", required=True, help="FOLD=raw.jsonl of the oof27 header-only run")
    a.add_argument("--select", type=Path, required=True, help="dist/oof27/select.json (nested.per_fold thresholds)")
    a.add_argument("--idmap", type=Path, required=True)
    a.add_argument("--folds", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("make")
    m.add_argument("--targets", type=Path, required=True)
    m.add_argument("--val-dir", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--fold", type=int, required=True)
    r.add_argument("--targets", type=Path, required=True)
    r.add_argument("--val-dir", type=Path, required=True)
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--adapter", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--control-rule", choices=CONTROL_RULES, default="photos")
    c = sub.add_parser("collect")
    c.add_argument("--targets", type=Path, required=True)
    c.add_argument("--oof", action="append", required=True)
    c.add_argument("--control", action="append", required=True, help="FOLD=raw.jsonl of the control run")
    c.add_argument("--tiles", action="append", default=[], help="FOLD=raw.jsonl of the tile run (absent if skipped)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--control-rule", choices=CONTROL_RULES, default="photos")
    args = p.parse_args(argv)
    try:
        if args.cmd == "plan":
            sel = json.loads(args.select.read_text(encoding="utf-8"))
            per_fold = {k: v["thresholds"] for k, v in sel["nested"]["per_fold"].items()}
            fold_of = {s: int(f) for s, f in json.loads(args.folds.read_text(encoding="utf-8"))["fold_of"].items()}
            oof_paths = fold_pairs(args.oof, "--oof")
            result = plan({k: read_jsonl(v) for k, v in oof_paths.items()}, per_fold, read_idmap(args.idmap), fold_of)
            result["inputs"] = {"oof": {str(k): sha256(v) for k, v in oof_paths.items()}, "select": sha256(args.select),
                                "idmap": sha256(args.idmap), "folds": sha256(args.folds)}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({"counts": result["counts"], "estimate": result["estimate"]}))
        elif args.cmd == "make":
            print(json.dumps(make(args.targets, args.val_dir, args.out)))
        elif args.cmd == "run":
            result = run_fold(args.fold, args.targets, args.val_dir, args.model, args.adapter, args.work, args.out,
                              control_rule=args.control_rule)
            print(json.dumps(result))
            done = (0, "done")
            return 0 if result["control"] in done and (result["tiles"] in done or result["tiles"].startswith("skipped")) else 1
        else:
            oof_paths = fold_pairs(args.oof, "--oof")
            oofs = {k: read_jsonl(v) for k, v in oof_paths.items()}
            ctl = {k: read_jsonl(v) for k, v in fold_pairs(args.control, "--control").items()}
            til = {k: read_jsonl(v) for k, v in fold_pairs(args.tiles, "--tiles").items()}
            tiles_out, controls_out, records, control = collect(args.targets, oofs, ctl, til, oof_paths,
                                                                control_rule=args.control_rule)
            args.out.mkdir(parents=True, exist_ok=True)
            for name, rows in (("tiles.jsonl", tiles_out), ("controls.jsonl", controls_out), ("records.jsonl", records)):
                (args.out / name).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            (args.out / "control.json").write_text(json.dumps(control, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({"records": len(records), "tiles": len(tiles_out), "controls": len(controls_out),
                              "control": control}))
    except TileError as exc:
        print(f"멈춤: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
