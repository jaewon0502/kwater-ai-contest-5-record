"""Q21 8B on the shared 3-fold split: fit the A probe on the 8B tower, choose the fusion weight and the header
thresholds out of fold, write the q21c session config, and judge the header-forced runs against v1b.

    .venv/bin/python tools/q21b_judge.py check4b                  # reproduce the 4B ABc numbers (tool check)
    .venv/bin/python tools/q21b_judge.py select [--write-config]  # 8B: probes, nested weight + thresholds
    .venv/bin/python tools/q21b_judge.py forced                   # 8B forced runs vs the forced v1b / v1c

Dev-only (not shipped). 03_계획/지금_할_일.md 분류 갈래 1·3번.

The candidate is fixed before any score is read: the 8B adapter of each fold (epoch 3), the per-code log-odds
fusion of 실험 A (fire, chemical, electrical stay on B alone, as v1c), the A weight chosen out of fold from
WEIGHTS, thresholds = mean of the per-fold optima of the other folds (kw.expa.probe "foldmean"), at most 3 codes,
and the submission's batching (batch 4, pool_below 4; batch 8 / pool 8 only if batch 4 misses the time limit) in the forced runs. Nothing is chosen on the scored fold:

  * fold k (scored): the weight maximises the inner score of the other two folds (each of them scored with the
    best thresholds of the other one), then its thresholds are the foldmean over those two folds at that weight.
  * shipped (all-data adapter): the weight maximises the nested 3-fold score, thresholds = foldmean over 3 folds.

The forced judgment reads the hazards of output/submission.jsonl of each header-forced run (what the runtime
ships), checks them against the Y lines of raw.jsonl, and compares with the forced v1b (44.63) and v1c (46.04)
through kw.expb_judge (official scorer, paired group bootstrap). Variants other than the candidate are printed
for the record only; they never replace it.
"""

import argparse
import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import expb_judge as bj  # noqa: E402
from kw.expa import embed, probe  # noqa: E402
from kw.expa import run as expa  # noqa: E402
from kw.paths import DATA  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402
from kw.rt.header import RATIO_FLOOR  # noqa: E402

RUNS = DATA / "expb" / "runs"
OUT = DATA / "expb" / "q21b_judge"
TAG8 = "q21a8b"
RUN8 = "expB_v1h_v1c_f{fold}_" + TAG8
HDR = "val_e3_hdr47"                     # unforced header-only records (q21a fold 0, q21b folds 1-2)
FORCED8 = "val_e3_fused47_b4p4"          # header-forced runs of session q21c (batch 4, pool_below 4)
ENC8, FEAT = "qwen3vl8b-tower", "lastmean+mergermean"
FUSED_CODES = tuple(c for c in MAJOR_CODES if c not in bj.B_ONLY_CODES)
WEIGHTS = tuple(round(0.1 * i, 1) for i in range(0, 9))          # 0.0 (B alone) .. 0.8
LOGIT_CLIP = 1e-9
SUBMIT_BATCH = 4                         # 11/29 계획 세션: 배치 8·묶기 8 은 21.18GiB 로 여유가 얇아, 배치 4 가 24분 안이면 배치 4
SUBMIT_POOL = SUBMIT_BATCH               # pool_below = batch: full batches stay one grid, only the remainders are pooled
                                         # (kw.rt.vlm.plan_grid_batches; pool 8 at batch 4 would pool every photo)
FOLDS = (0, 1, 2)
REF_V1B = ("expB_v1h_v1c_f{fold}", "val_e3_forced47")             # shipped v1b, forced (44.63)
REF_V1C = ("expB_v1h_v1c_f{fold}", "val_e3_fused47")              # v1c, forced (46.04)
MODEL = {  # colab/v1/q21b.json "model" block (q21c re-checks the weights if the runtime is new)
    "repo": "Qwen/Qwen3-VL-8B-Instruct", "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "local_dir": "/content/models/Qwen3-VL-8B-Instruct", "license": "apache-2.0",
    "index_total_size": 17534247392, "safetensors_bytes": 17534339512,
    "safetensors_sha256": {
        "model-00001-of-00004.safetensors": "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa",
        "model-00002-of-00004.safetensors": "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5",
        "model-00003-of-00004.safetensors": "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192",
        "model-00004-of-00004.safetensors": "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5"}}


# ----------------------------------------------------------------------------- inputs

def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_header(ds, fold, run_name, sub, folds=FOLDS, runs=RUNS):
    """P(Y) (n, 8) from the raw.jsonl of each fold; a record without all 8 header probabilities gets 0 (the
    q21_judge rule) and is listed."""
    row = {i: n for n, i in enumerate(ds.image_ids)}
    prob = np.full((len(ds.image_ids), len(MAJOR_CODES)), np.nan)
    missing = []
    for k in folds:
        path = Path(runs) / run_name.format(fold=k) / sub / "raw.jsonl"
        recs = _jsonl(path)
        ids = [r["image_id"] for r in recs]
        expected = {ds.image_ids[i] for i in np.flatnonzero(fold == k)}
        if len(ids) != len(set(ids)) or set(ids) != expected:
            raise ValueError(f"{path}: photos differ from fold {k} ({len(set(ids))} listed, {len(expected)} expected)")
        for r in recs:
            hp = r.get("header_probs")
            if isinstance(hp, dict) and all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES):
                prob[row[r["image_id"]]] = [float(hp[c]) for c in MAJOR_CODES]
            else:
                prob[row[r["image_id"]]] = 0.0
                missing.append(r["image_id"])
    rows = np.isin(fold, folds)
    if np.isnan(prob[rows]).any():
        raise ValueError("header probabilities missing")
    return prob, missing


def fuse(pa, pb, weight, codes=FUSED_CODES):
    """kw.rt.fusion 'logit' mode on matrices: sigmoid(w logit pA + (1 - w) logit pB) on `codes`, pB elsewhere.
    weight 0 is B alone (pA is not read)."""
    pb = np.asarray(pb, dtype=np.float64)
    if weight == 0:
        return pb.copy()
    lg = lambda p: np.log(np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP) / (1 - np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)))
    fused = 1.0 / (1.0 + np.exp(-(weight * lg(np.asarray(pa, dtype=np.float64)) + (1 - weight) * lg(pb))))
    mask = np.array([c in codes for c in MAJOR_CODES])
    return np.where(mask, fused, pb)


def thresholds_from(prob, y, fold, folds):
    """Mean in logit space of the best threshold of each fold in `folds` (kw.expa.probe foldmean), per code."""
    return np.array([probe._fold_mean_threshold(prob[:, c], y[:, c], fold, list(folds)) for c in range(prob.shape[1])])


def major8(ds, pred, rows):
    return expa.quick(ds, pred, rows)["major8_score"]


def inner_score(ds, prob, fold, folds):
    """Score on the rows of `folds`, each fold decided with thresholds from the other folds of `folds`."""
    pred = np.zeros(prob.shape, dtype=bool)
    rows = np.isin(fold, folds)
    for j in folds:
        thr = thresholds_from(prob, ds.y, fold, [i for i in folds if i != j])
        r = fold == j
        pred[r] = probe.decide(prob[r], thr)
    return major8(ds, pred, rows)


def pick_weight(ds, pa, pb, fold, folds, weights=WEIGHTS):
    """(weight, {w: score}) maximising inner_score over `folds`; ties go to the weight nearest 0.5."""
    scores = {w: inner_score(ds, fuse(pa, pb, w), fold, folds) for w in weights}
    best = max(scores.values())
    tied = [w for w, s in scores.items() if s >= best - 1e-9]
    return min(tied, key=lambda w: (abs(w - 0.5), w)), scores


def nested_candidate(ds, pa, pb, fold, weights=WEIGHTS, fixed_weight=None):
    """The candidate's out-of-fold prediction: per scored fold, weight and thresholds from the other folds."""
    pred = np.zeros(pb.shape, dtype=bool)
    per_fold = {}
    for k in FOLDS:
        others = [j for j in FOLDS if j != k]
        if fixed_weight is None:
            w, scores = pick_weight(ds, pa, pb, fold, others, weights)
        else:
            w, scores = fixed_weight, {}
        prob = fuse(pa, pb, w)
        thr = thresholds_from(prob, ds.y, fold, others)
        r = fold == k
        pred[r] = probe.decide(prob[r], thr)
        per_fold[k] = {"weight": w, "inner_scores": {str(a): round(b, 3) for a, b in scores.items()},
                       "thresholds": {c: round(float(t), 6) for c, t in zip(MAJOR_CODES, thr)}}
    return pred, per_fold


def shipped(ds, pa, pb, fold, weights=WEIGHTS):
    """Weight and thresholds for the all-data adapter: nested 3-fold score, foldmean over all three folds."""
    scores = {}
    for w in weights:
        prob = fuse(pa, pb, w)
        scores[w] = inner_score(ds, prob, fold, list(FOLDS))
    best = max(scores.values())
    w = min([a for a, s in scores.items() if s >= best - 1e-9], key=lambda a: (abs(a - 0.5), a))
    thr = thresholds_from(fuse(pa, pb, w), ds.y, fold, list(FOLDS))
    return w, {str(a): round(s, 3) for a, s in scores.items()}, {c: round(float(t), 6) for c, t in zip(MAJOR_CODES, thr)}


def a_probe(ds, fold, encoder=ENC8, jobs=4, cache_dir=None):
    """(features, cross_fit result, all-data model) of the A probe on `encoder` lastmean+mergermean.
    With cache_dir, the fits are kept in <cache_dir>/a_probe_<encoder>_<features sha256[:16]>.pkl (dev only) and
    reused while the features are byte-identical."""
    import pickle
    ids, x = expa.features_of([(encoder, FEAT)])
    if ids != ds.image_ids:
        raise ValueError("embedding cache is not in idmap order")
    key = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
    cache = Path(cache_dir) / f"a_probe_{encoder}_{key}.pkl" if cache_dir else None
    if cache is not None and cache.is_file():
        with open(cache, "rb") as handle:
            cf, full = pickle.load(handle)
        return x, cf, full
    cf = probe.cross_fit(x, ds.y, fold, ds.groups, seed=expa.SEED, n_jobs=jobs)
    full = probe.fit_probe(x, ds.y, ds.groups, seed=expa.SEED, n_jobs=jobs)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as handle:
            pickle.dump((cf, full), handle)
    return x, cf, full


def probe_info(encoder, **extra):
    spec = embed.SPECS[encoder]
    info = {"name": f"{encoder}:{FEAT}", "inputs": [[encoder, FEAT]], "encoder": encoder, "feature": FEAT,
            "encoders": {encoder: {"key": spec.key, "hf_name": spec.hf_name, "revision": spec.revision,
                                   "license": spec.license, "preproc": spec.preproc}},
            "max_codes": probe.MAX_CODES, "trained_on": "data/val JPG re-encodes (8B tower, float32 on L4)"}
    info.update(extra)
    return info


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- commands

def scores_block(ds, pred):
    return {"all": major8(ds, pred, None), "core": major8(ds, pred, ds.core),
            "core_main": round(bj.core_main_score(ds, pred), 4), "n_codes": int(pred.sum()),
            "f1": expa.quick(ds, pred)["f1"]}


def cmd_check4b(args):
    """The tool on 4B inputs must give the numbers already on record (ABc logit w=0.5: 45.57; q16 thresholds)."""
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    pb, missing = load_header(ds, fold, "expB_v1h_v1c_f{fold}", "val_e3")
    pa_stored, _ = bj.load_a(ds, fold)
    pred, per_fold = nested_candidate(ds, pa_stored, pb, fold, fixed_weight=0.5)
    out = {"ABc_w0.5_stored_oof": scores_block(ds, pred), "per_fold": per_fold, "missing_header": len(missing)}
    if args.refit:
        _, cf, _ = a_probe(ds, fold, encoder="qwen3vl4b-tower", jobs=args.jobs)
        out["refit_vs_stored_max_abs"] = float(np.max(np.abs(cf["prob"] - pa_stored)))
    q16 = json.loads((REPO / "colab" / "v1" / "q16q17.json").read_text(encoding="utf-8"))["q16"]["thresholds"]
    out["max_gap_vs_q16_thresholds"] = max(abs(per_fold[k]["thresholds"][c] - q16[f"f{k}"][c]) for k in FOLDS for c in MAJOR_CODES)
    pred_b, _ = nested_candidate(ds, pa_stored, pb, fold, fixed_weight=0.0)
    out["B_thr"] = scores_block(ds, pred_b)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = abs(out["ABc_w0.5_stored_oof"]["all"] - 45.57) < 0.01 and out["max_gap_vs_q16_thresholds"] < 1e-5 \
        and abs(out["B_thr"]["all"] - 43.76) < 0.01
    print("CHECK", "OK" if ok else "DIFFERS")
    return 0 if ok else 1


def cmd_select(args):
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pb, missing = load_header(ds, fold, RUN8, HDR)
    x, cf, full = a_probe(ds, fold, jobs=args.jobs, cache_dir=out_dir)
    pa = cf["prob"]
    report = {"inputs": {"b": f"{RUN8}/{HDR}", "a": f"{ENC8}:{FEAT} cross_fit seed {expa.SEED}",
                         "missing_header_probs": missing, "weights": list(WEIGHTS), "fused_codes": list(FUSED_CODES)}}
    # the candidate (nested weight + nested thresholds) and, for the record only, other rows
    cand, per_fold = nested_candidate(ds, pa, pb, fold)
    report["candidate"] = {"scores": scores_block(ds, cand), "per_fold": per_fold}
    report["record_only"] = {}
    for name, w in (("B_thr_8B", 0.0), ("ABc_8B_w0.5", 0.5)):
        p, _ = nested_candidate(ds, pa, pb, fold, fixed_weight=w)
        report["record_only"][name] = scores_block(ds, p)
    report["record_only"]["A_8B_alone"] = scores_block(ds, nested_candidate(ds, pa, pa, fold, fixed_weight=0.0)[0])
    w_ship, w_scores, thr_ship = shipped(ds, pa, pb, fold)
    report["shipped"] = {"weight": w_ship, "nested_scores": w_scores, "thresholds": thr_ship}
    # probes: fold k = cross_fit model k (never saw fold k), all = fit on every photo
    probes = {}
    for k in FOLDS:
        model = dict(cf["models"][k])
        model.update(probe_info(ENC8, excludes_fold=int(k), split="k3", n_train=int((fold != k).sum()),
                                chosen=cf["chosen"][k], seed=int(expa.SEED + 1000 * k),
                                thresholds_from="inner OOF (not used by fusion; header_thresholds decide)"))
        path = out_dir / f"probe_a8b_f{k}.npz"
        probe.save_model(path, model)
        held = fold == k
        if not np.allclose(probe.apply_probe(x[held], probe.load_model(path)), pa[held], atol=1e-12):
            raise AssertionError(f"saved probe f{k} does not reproduce the OOF probabilities")
        probes[str(k)] = {"file": path.name, "sha256": sha256(path)}
    model = {key: full[key] for key in ("W", "b", "mean", "std", "thresholds", "codes")}
    model.update(probe_info(ENC8, split="all", n_train=int(len(x)), chosen=full["chosen"], seed=int(expa.SEED),
                            thresholds_from="inner OOF (not used by fusion; header_thresholds decide)"))
    path = out_dir / "probe_a8b_all.npz"
    probe.save_model(path, model)
    probes["all"] = {"file": path.name, "sha256": sha256(path)}
    report["probes"] = probes
    (out_dir / "select.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.write_config:
        cfg = {"tag": "q21c", "note": f"8B candidate, nested weight per fold {[per_fold[k]['weight'] for k in FOLDS]}, "
                                      f"shipped weight {w_ship}; tools/q21b_judge.py select",
               "model": MODEL, "adapter_tag": TAG8, "epoch": 3,
               "adapter_sha256": {k: args.adapter_sha.get(k) for k in ("0", "1", "2", "none")},
               "fusion": {"mode": "logit", "codes": list(FUSED_CODES)},
               "forced": {"folds": [str(k) for k in FOLDS], "out_tag": FORCED8.replace("val_e3_", ""),
                          "batch_size": SUBMIT_BATCH, "pool_below": SUBMIT_POOL, "max_new_tokens": 47},
               "folds": {str(k): {"thresholds": per_fold[k]["thresholds"], "weight_a": per_fold[k]["weight"],
                                  "probe": probes[str(k)]["file"] if per_fold[k]["weight"] > 0 else None,
                                  "probe_sha256": probes[str(k)]["sha256"] if per_fold[k]["weight"] > 0 else None}
                         for k in FOLDS},
               "bench": {"runs": [{"tag": "q21c_b4p4", "batch_size": 4, "pool_below": 4},
                                  {"tag": "q21c_b8p8", "batch_size": 8, "pool_below": 8}],
                         "thresholds": thr_ship, "weight_a": w_ship,
                         "probe": probes["all"]["file"] if w_ship > 0 else None,
                         "probe_sha256": probes["all"]["sha256"] if w_ship > 0 else None}}
        (out_dir / "q21c.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    c = report["candidate"]
    print(f"candidate (offline, nested): all {c['scores']['all']:.2f} · core {c['scores']['core']:.2f} · "
          f"core_main {c['scores']['core_main']:.2f} · weights {[per_fold[k]['weight'] for k in FOLDS]} · shipped w {w_ship}")
    for name, s in report["record_only"].items():
        print(f"  record only {name:<14} all {s['all']:.2f} · core {s['core']:.2f} · core_main {s['core_main']:.2f}")
    return 0


def load_forced(ds, fold, run_name, sub, runs=RUNS):
    """(pred (n, 8) bool, notes): hazards of output/submission.jsonl of each fold's forced run, checked against
    the Y lines of raw.jsonl (more than 3 Y cut to 3 by the fused or header value / threshold, as kw.rt.header)."""
    row = {i: n for n, i in enumerate(ds.image_ids)}
    pred = np.zeros((len(ds.image_ids), len(MAJOR_CODES)), dtype=bool)
    notes = {"mismatch_lines_vs_header": 0, "capped": 0, "n": 0}
    for k in FOLDS:
        base = Path(runs) / run_name.format(fold=k) / sub
        summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
        thr = summary["config"]["header_thresholds_effective"]
        raws = {r["image_id"]: r for r in _jsonl(base / "raw.jsonl")}
        subs = {r["image_id"]: r for r in _jsonl(base / "output" / "submission.jsonl")}
        expected = {ds.image_ids[i] for i in np.flatnonzero(fold == k)}
        if set(raws) != expected or set(subs) != expected:
            raise ValueError(f"{base}: photos differ from fold {k}")
        for image_id, r in raws.items():
            ys = [c for c in MAJOR_CODES if f"{c}: Y" in r["text"].splitlines()]
            values = r.get("fused_probs") or r["header_probs"]
            if len(ys) > probe.MAX_CODES:
                notes["capped"] += 1
                ys = sorted(ys, key=lambda c: -values[c] / max(thr[c], RATIO_FLOOR))[:probe.MAX_CODES]
            shipped_codes = sorted(c for c in (subs[image_id].get("hazards") or {}) if c in MAJOR_CODES)
            if sorted(ys) != shipped_codes:
                notes["mismatch_lines_vs_header"] += 1
            pred[row[image_id]] = [c in shipped_codes for c in MAJOR_CODES]
            notes["n"] += 1
    return pred, notes


def cmd_forced(args):
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    out_dir = Path(args.out)
    weights = probe.group_bootstrap_weights(ds.groups, bj.N_BOOT)
    cand, notes = load_forced(ds, fold, RUN8, FORCED8)
    preds = {"q21_8B_forced": cand}
    from kw.expc import judge as cj
    thr_b = probe.nested_thresholds(load_header(ds, fold, "expB_v1h_v1c_f{fold}", "val_e3")[0], ds.y, fold)
    preds["v1b_forced"], _ = cj.load_forced_v1b(ds, fold, thr_b)
    try:
        preds["v1c_forced"], _ = load_forced(ds, fold, *REF_V1C)
    except (OSError, KeyError, ValueError) as exc:
        print(f"v1c forced not read: {exc}")
    points = {name: bj.score_variant(ds, p, out_dir, name) for name, p in preds.items()}
    result = {"notes": notes, "points": points,
              "intervals": {name: bj.intervals(ds, p, weights) for name, p in preds.items()},
              "diff_vs_v1b": bj.difference(ds, cand, preds["v1b_forced"], weights, points["q21_8B_forced"], points["v1b_forced"])}
    if "v1c_forced" in preds:
        result["diff_vs_v1c"] = bj.difference(ds, cand, preds["v1c_forced"], weights, points["q21_8B_forced"], points["v1c_forced"])
    (out_dir / "forced.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, p in points.items():
        print(f"{name:<15} all {p['all']['major8']:.2f} · core {p['core']['major8']:.2f} · core_main {p['core_main']['score']:.2f} "
              f"· codes {p['n_predicted_codes']}")
    d = result["diff_vs_v1b"]
    print(f"8B − v1b: all {d['all']['major8']['delta']:+.2f} ({d['all']['major8']['low']:+.2f}~{d['all']['major8']['high']:+.2f}) "
          f"· core_main {d['core_main']['delta']:+.2f} · notes {notes}")
    print("per-code (support, predicted, TP, FP, FN, F1):")
    for code, r in points["q21_8B_forced"]["all"]["codes"].items():
        print(f"  {code:<20} {r['support']:>4} {r['predicted']:>4} {r['tp']:>4} {r['fp']:>4} {r['fn']:>4} {r['f1']}")
    return 0


def cmd_files(args):
    """After select: fill submission_q21/assets.json and README.md (probe sha256, casebook sha256, A weight) and
    write colab/v1/q21cl2.json, the v1 config the rehearsal (colab/rehearse_v1.sh) and the Mac packing read."""
    sel = json.loads((Path(args.out) / "select.json").read_text(encoding="utf-8"))
    w, thr = sel["shipped"]["weight"], sel["shipped"]["thresholds"]
    if not w > 0:
        raise SystemExit("shipped weight is 0 (B alone): the fusion entries of the declaration files must be removed by hand")
    probe_sha = sel["probes"]["all"]["sha256"]
    casebook = REPO / "submission_v1t" / "caselib_v2.json"
    sub = REPO / "submission_q21"
    text = (sub / "assets.template.json").read_text(encoding="utf-8")
    text = text.replace("{probe_sha256}", probe_sha).replace("{caselib_sha256}", sha256(casebook)).replace("{weight_a}", f"{w:g}")
    assert "{" not in text.replace("{\n", "").replace('{"', ""), "unfilled placeholder in assets.json"
    json.loads(text)
    (sub / "assets.json").write_text(text, encoding="utf-8")
    readme = (sub / "README.md").read_text(encoding="utf-8")
    if "{weight_a}" in readme:
        (sub / "README.md").write_text(readme.replace("{weight_a}", f"{w:g}"), encoding="utf-8")
    normal = {"header_thresholds": thr, "fusion_probe": "probe_a.npz", "fusion_weight_a": w, "fusion_mode": "logit",
              "fusion_codes": list(FUSED_CODES), "batch_size": SUBMIT_BATCH, "pool_below": SUBMIT_POOL,
              "text_mode": "caselib2", "caselib_file": "caselib.json"}
    cfg = {"tag": "q21cl2", "variant": "8B_ABc_nestedw", "judge": os.path.relpath(Path(args.out) / "select.json", REPO),
           "judge_folds": list(FOLDS), "partial": False, "adapter_run": "expB_v1h_v1c_all_" + TAG8, "epoch": 3,
           "adapter_sha256": args.adapter_sha, "prompt": "prompts/system_prompt_v1c_h.txt",
           "assets_json": "submission_q21/assets.json", "readme": "submission_q21/README.md",
           "rehearse_variants": ["normal"], "base_model_dir": MODEL["local_dir"],
           "config": {"normal": normal}, "caselib_src": "submission_v1t/caselib_v2.json",
           "fusion_probe_src": "/content/drive/MyDrive/kwater/expB/configs/q21c/" + sel["probes"]["all"]["file"],
           "fusion_probe_sha256": probe_sha}
    (REPO / "colab" / "v1" / "q21cl2.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"assets.json, README.md, colab/v1/q21cl2.json: weight {w}, probe {probe_sha[:12]}, adapter {str(args.adapter_sha)[:12]}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check4b")
    c.add_argument("--refit", action="store_true", help="also refit the 4B probe and compare with the stored OOF")
    c.add_argument("--jobs", type=int, default=4)
    s = sub.add_parser("select")
    s.add_argument("--out", default=str(OUT))
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--write-config", action="store_true")
    s.add_argument("--adapter-sha", type=json.loads, default={}, help='{"0": sha, "1": sha, "2": sha, "none": sha}')
    f = sub.add_parser("forced")
    f.add_argument("--out", default=str(OUT))
    g = sub.add_parser("files")
    g.add_argument("--out", default=str(OUT))
    g.add_argument("--adapter-sha", required=True, help="sha256 of the all-data adapter (q21c adapters.txt)")
    args = p.parse_args(argv)
    return {"check4b": cmd_check4b, "select": cmd_select, "forced": cmd_forced, "files": cmd_files}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
