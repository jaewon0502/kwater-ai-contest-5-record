"""실험 A, step 2 driver: everything from the cached embeddings to scores, intervals and the exported probe.

    .venv/bin/python -m kw.expa.run                     # full run -> data/expa/main/
    .venv/bin/python -m kw.expa.run --name dev --no-log --only qwen3vl4b-tower:mergermean   # a quick partial run

Dev-only (not shipped). What one full run does, in this order:
  1. every cached (encoder, feature) and a few concatenations: probe on the shared 3-fold split, scored
     with nested thresholds under two scenarios (all photos / S and stage families only);
  2. per encoder the best feature is kept; the best overall and the Qwen tower's best go on to the
     5-fold split and to 3 other grouped fold assignments;
  3. paired group bootstrap (groups of splits/groups_v1.csv) for every score and for the differences;
  4. late fusion (mean of calibrated log-odds) and early fusion (concatenation) of the best two encoders;
  5. PNG-versus-JPG effect for every encoder that also has a `png` cache;
  6. family-shortcut control and the per-family table of the minority codes;
  7. exported probes (.npz: W, b, mean, std, thresholds) fitted on all photos, plus their probabilities
     on the kit's 10 photos as the reference for the Mac-versus-L4 check.
Predictions become submission lines through kw.rt.postprocess and are scored by kw.scoring; the numpy
scorer used inside the bootstrap is asserted equal to it on every headline prediction.
"""

import argparse
import inspect
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kw import scoring, splits
from kw.expa import embed, probe
from kw.paths import DATA, SPLITS, VAL_DIR
from kw.rt import postprocess
from kw.rt.codes import ALL_CODES, MAJOR_CODES
from kw.rt.config import RuntimeConfig

EXPA_DIR = DATA / "expa"
SEED = 42
ALT_SEEDS = (101, 102, 103)                 # the other grouped fold assignments
N_BOOT = 2000
CORE_FAMILIES = ("S", "stage")              # scenario 2: the evaluation set may hold these families only
MINORITY_CODES = ("struck_by_lifting", "caught_in_machine", "electrical_energy", "fire_explosion", "chemical_exposure")
ADOPT_DELTA = 1.5                           # 리서치_판단 #15: delta >= 1.5 and bootstrap lower bound > 0
REFERENCE_ENCODER = "qwen3vl4b-tower"       # ships anyway, so every other encoder has to beat it
CONCATS = {                                 # extra feature expressions tried per encoder
    "qwen3vl4b-tower": ("lastmean+mergermean", "mergermean+deep5mean+deep11mean+deep17mean"),
    "siglip2-so400m-384": ("pooled+patchmean",),
    "siglip2-so400m-naflex576": ("pooled+patchmean",),
    "siglip2-so400m-naflex1024": ("pooled+patchmean",),
    "dinov2-reg-large-448": ("cls+patchmean",),
    "siglip2-so400m-512": ("pooled+patchmean",),          # 실험 C (Q14); kw.expc.judge is its own driver
}
SYNTHETIC_EVIDENCE = "실험 A 분류기가 고른 위험 유형입니다(채점용 합성 문장)."
SYNTHETIC_PREVENTION = "해당 위험 유형의 예방조치를 확인합니다(채점용 합성 문장)."


# ----------------------------------------------------------------------------- data

@dataclass
class Dataset:
    image_ids: list
    sample_ids: list
    truth: np.ndarray            # (n, 11) over ALL_CODES
    y: np.ndarray                # (n, 8) over the major codes
    groups: np.ndarray
    family: np.ndarray
    folds: dict = field(default_factory=dict)      # split name -> (n,) fold numbers

    @property
    def core(self):
        return np.isin(self.family, CORE_FAMILIES)


def load_dataset():
    """Ids in data/val/idmap.csv order, gold codes from data/val/all/truth.jsonl, groups, families, folds."""
    rows = embed.idmap_rows()
    image_ids = [r["image_id"] for r in rows]
    sample_ids = [r["sample_id"] for r in rows]
    gold = scoring.load_truth(VAL_DIR / "all" / "truth.jsonl")
    if set(gold) != set(image_ids):
        raise ValueError("truth.jsonl and idmap.csv list different photos")
    truth = np.array([[code in gold[i]["hazards"] for code in ALL_CODES] for i in image_ids], dtype=bool)
    y = truth[:, [ALL_CODES.index(code) for code in MAJOR_CODES]]
    info = {r["sample_id"]: r for r in splits.load_group_rows()}
    ds = Dataset(image_ids, sample_ids, truth, y,
                 np.array([info[s]["group_id"] for s in sample_ids]), np.array([info[s]["family"] for s in sample_ids]))
    for k in (3, 5):
        fold_of = splits.load_folds(splits.folds_path(k, SEED))
        ds.folds[f"k{k}"] = np.array([fold_of[s] for s in sample_ids])
    return ds


def alt_folds(ds, k, seed):
    """Another grouped fold assignment. kw.splits.make_folds returns the same folds for every seed, so this
    uses a shuffled StratifiedGroupKFold on each photo's rarest code and insists on a positive in every cell."""
    from sklearn.model_selection import StratifiedGroupKFold
    by_rarity = np.argsort(ds.y.sum(0), kind="stable")
    label = np.full(len(ds.y), len(MAJOR_CODES))
    for j in by_rarity[::-1]:
        label[ds.y[:, j]] = j
    for attempt in range(50):
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + 1000 * attempt)
        fold = np.empty(len(label), dtype=int)
        for index, (_, held) in enumerate(splitter.split(np.zeros(len(label)), label, ds.groups)):
            fold[held] = index
        if all(ds.y[fold == f].sum(0).min() > 0 for f in range(k)):
            return fold
    raise RuntimeError("no fold assignment with a positive of every code in every fold")


def features_of(inputs, source="val"):
    """Concatenate the cached features of [(encoder, expr), ...] after checking the row order."""
    blocks, ids = [], None
    for encoder, expr in inputs:
        image_ids, _, matrix = embed.load_features(encoder, expr, source)
        if ids is not None and image_ids != ids:
            raise ValueError("embedding caches list photos in different orders")
        ids = image_ids
        blocks.append(matrix)
    return ids, np.concatenate(blocks, axis=1)


def val_digest():
    """Digest of the data/val build the embeddings were made from (kw.evalinput writes it)."""
    info = VAL_DIR / "build_info.json"
    return json.loads(info.read_text(encoding="utf-8")).get("digest") if info.is_file() else None


def variant_name(inputs):
    return "|".join(f"{encoder}:{expr}" for encoder, expr in inputs)


def slug(name):
    return name.replace(":", "__").replace("|", "--").replace("+", "_")


# ----------------------------------------------------------------------------- scoring through the real scorer

_HAS_OVERRIDE = "codes_override" in inspect.signature(postprocess.to_line).parameters


def to_lines(image_ids, code_lists):
    """Submission lines for the given code sets, through kw.rt.postprocess (codes_override when it exists)."""
    cfg = RuntimeConfig()
    lines = []
    for image_id, codes in zip(image_ids, code_lists):
        if _HAS_OVERRIDE:
            line, _ = postprocess.to_line(image_id, None, cfg, codes_override=list(codes))
        else:
            raw = {"scene_state": "hazard" if codes else "no_visible_hazard", "scene_note": SYNTHETIC_EVIDENCE,
                   "hazards": [{"code": code, "evidence": SYNTHETIC_EVIDENCE, "prevention": SYNTHETIC_PREVENTION,
                                "likelihood_score": 3, "severity_score": 2} for code in codes]}
            line, _ = postprocess.to_line(image_id, raw, cfg)
        if sorted(line["hazards"]) != sorted(codes):
            raise AssertionError(f"post-processing changed the code set of {image_id}")
        lines.append(line)
    return lines


def official_score(ds, pred8, path, rows=None):
    """Write the lines for `pred8` (n, 8) and score them with kw.scoring. `rows` restricts the photos scored."""
    index = np.arange(len(ds.image_ids)) if rows is None else np.flatnonzero(rows)
    ids = [ds.image_ids[i] for i in index]
    lines = to_lines(ids, probe.codes_of(pred8[index]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(postprocess.dump_line(line) + "\n" for line in lines), encoding="utf-8")
    report = scoring.score([path], VAL_DIR / "all" / "truth.jsonl", manifest_ids=ids, idmap_path=VAL_DIR / "idmap.csv")
    if report["n_invalid"] or report["n_missing"] or report["file_error"]:
        raise AssertionError(f"{path.name}: the scorer found invalid or missing lines")
    fast = probe.fast_scores(ds.truth[index], probe.to_all_codes(pred8[index]))
    if abs(fast["rule_score"] - report["rule_score"]) > 1e-9 or abs(fast["major8_score"] - report["major8_score"]) > 1e-9:
        raise AssertionError("numpy scorer and kw.scoring disagree")
    return report


def summarise(report):
    """The part of a kw.scoring report that goes into results.json."""
    return {
        "rule_score": round(report["rule_score"], 4), "major8_score": round(report["major8_score"], 4),
        "n_images": report["n_images"], "exact_match": round(report["exact_match"], 4),
        "per_code": {code: {"tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "support": r["support"],
                            "f1": None if r["f1"] is None else round(r["f1"], 4)}
                     for code, r in report["per_code"].items() if r["f1"] is not None},
    }


def quick(ds, pred8, rows=None):
    """major8 / rule score of a prediction without writing lines (same formula, checked in official_score)."""
    index = slice(None) if rows is None else rows
    out = probe.fast_scores(ds.truth[index], probe.to_all_codes(pred8[index]))
    major = [ALL_CODES.index(code) for code in MAJOR_CODES]
    return {"major8_score": round(out["major8_score"], 4), "rule_score": round(out["rule_score"], 4),
            "f1": {code: (None if np.isnan(out["f1"][j]) else round(float(out["f1"][j]), 4))
                   for code, j in zip(MAJOR_CODES, major)}}


def predictions(ds, prob, fold, inner_thresholds=None):
    """All threshold variants of one OOF probability matrix -> {name: (n, 8) boolean}."""
    core = ds.core
    out = {}
    for method in probe.THRESHOLD_METHODS:
        thr = probe.nested_thresholds(prob, ds.y, fold, method)
        out["nested" if method == probe.PRIMARY_THRESHOLDS else f"nested_{method}"] = probe.decide(
            prob, probe.per_row_thresholds(thr, fold))
    # scenario 2 with thresholds that also come from S/stage rows only (rows of the other folds, as always)
    thr_core = probe.nested_thresholds(prob[core], ds.y[core], fold[core], probe.PRIMARY_THRESHOLDS)
    pred_core = np.zeros_like(ds.y)
    pred_core[core] = probe.decide(prob[core], probe.per_row_thresholds(thr_core, fold[core]))
    out["nested_core_thresholds"] = pred_core
    if inner_thresholds is not None:
        out["inner"] = probe.decide(prob, probe.per_row_thresholds(inner_thresholds, fold))
    out["optimistic_same_data"] = probe.decide(prob, probe.same_data_thresholds(prob, ds.y))
    return out


def ranking_metrics(ds, prob):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {code: {"ap": round(float(average_precision_score(ds.y[:, j], prob[:, j])), 4),
                   "auc": round(float(roc_auc_score(ds.y[:, j], prob[:, j])), 4)}
            for j, code in enumerate(MAJOR_CODES)}


# ----------------------------------------------------------------------------- one probe run

def probe_run(ds, inputs, split, fold, out_dir, jobs, log_runs, seed=SEED, keep_models=False):
    """Cross-fit one feature set on one fold assignment, score it every way, save OOF probabilities."""
    from kw import explog
    name = variant_name(inputs)
    ids, x = features_of(inputs)
    if ids != ds.image_ids:
        raise ValueError(f"{name}: the embedding cache is not in idmap order")
    started = time.time()
    fit = probe.cross_fit(x, ds.y, fold, ds.groups, seed=seed, n_jobs=jobs)
    seconds = time.time() - started
    prob = fit["prob"]
    preds = predictions(ds, prob, fold, fit["inner_thresholds"])
    core = ds.core
    stem = f"{slug(name)}__{split}"
    report_all = official_score(ds, preds["nested"], out_dir / "pred" / f"{stem}__all.jsonl")
    report_core = official_score(ds, preds["nested"], out_dir / "pred" / f"{stem}__core.jsonl", rows=core)
    thresholds = probe.nested_thresholds(prob, ds.y, fold)
    result = {
        "name": name, "inputs": [list(pair) for pair in inputs], "dim": int(x.shape[1]), "split": split,
        "seed": seed, "not_converged": fit["not_converged"],
        "nested": {"all": summarise(report_all), "core": summarise(report_core)},
        "nested_core_thresholds": {"core": quick(ds, preds["nested_core_thresholds"], core)},
        "nested_pooled": {"all": quick(ds, preds["nested_pooled"]), "core": quick(ds, preds["nested_pooled"], core)},
        "inner": {"all": quick(ds, preds["inner"]), "core": quick(ds, preds["inner"], core)},
        "optimistic_same_data": {"all": quick(ds, preds["optimistic_same_data"]),
                                 "core": quick(ds, preds["optimistic_same_data"], core)},
        "thresholds_nested": {code: [round(float(t), 4) for t in thresholds[:, j]] for j, code in enumerate(MAJOR_CODES)},
        "chosen": {str(k): v for k, v in fit["chosen"].items()},
        "ranking": ranking_metrics(ds, prob),
        "photos_over_max_codes": int(((prob >= probe.per_row_thresholds(thresholds, fold)).sum(1) > probe.MAX_CODES).sum()),
        "fp_sample_ids": {c: report_all["fp_sample_ids"][c] for c in MAJOR_CODES},
        "fn_sample_ids": {c: report_all["fn_sample_ids"][c] for c in ALL_CODES if report_all["fn_sample_ids"][c]},
    }
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "oof" / f"{stem}.npz", prob=prob.astype(np.float64), fold=fold, pred_nested=preds["nested"],
             image_ids=np.array(ds.image_ids), sample_ids=np.array(ds.sample_ids), codes=np.array(MAJOR_CODES))
    if log_runs:
        explog.append(
            experiment="expA_probe", seed=seed, split=split, duration_sec=seconds,
            config={"inputs": result["inputs"], "dim": result["dim"], "C_grid": list(probe.C_GRID),
                    "weightings": list(probe.WEIGHTINGS), "inner_folds": probe.INNER_FOLDS,
                    "thresholds": "nested " + probe.PRIMARY_THRESHOLDS, "max_codes": probe.MAX_CODES,
                    "encoders": {e: embed.SPECS[e].key for e, _ in inputs}, "image_source": "data/val JPG",
                    "val_digest": val_digest()},
            scores={"headline": result["nested"]["all"]["major8_score"],
                    "major8_score": result["nested"]["all"]["major8_score"],
                    "rule_score": result["nested"]["all"]["rule_score"],
                    "major8_score_core_families": result["nested"]["core"]["major8_score"],
                    "rule_score_core_families": result["nested"]["core"]["rule_score"],
                    "optimistic_same_data_major8": result["optimistic_same_data"]["all"]["major8_score"],
                    "per_code_f1": {c: result["nested"]["all"]["per_code"].get(c, {}).get("f1") for c in MAJOR_CODES}},
            notes="실험 A: 고정 인코더 임베딩 + 코드별 L2 로지스틱. headline 은 중첩 임계값 major8 (전체 사진).")
    state = {"prob": prob, "pred": preds["nested"], "fold": fold, "fit_sec": round(seconds, 1)}
    if keep_models:
        state["models"] = fit["models"]
    return result, state


# ----------------------------------------------------------------------------- uncertainty

def boot_scores(ds, pred8, weights, rows=None):
    w = weights if rows is None else weights * rows
    return probe.fast_scores(ds.truth, probe.to_all_codes(pred8), w)


def interval_block(values):
    low, high = probe.interval(values)
    return {"mean": round(float(np.mean(values)), 3), "low": round(low, 3), "high": round(high, 3)}


def bootstrap_table(ds, states, weights):
    """Per variant: 95% interval of major8 / rule score in both scenarios."""
    table = {}
    for name, state in states.items():
        row = {}
        for scope, rows in (("all", None), ("core", ds.core)):
            scores = boot_scores(ds, state["pred"], weights, rows)
            row[scope] = {"major8_score": interval_block(scores["major8_score"]),
                          "rule_score": interval_block(scores["rule_score"])}
        table[name] = row
    return table


def paired_difference(ds, pred_a, pred_b, weights, point_a, point_b):
    """a minus b on the same resamples, both scenarios; `adopt` applies the local adoption rule to a."""
    out = {}
    for scope, rows in (("all", None), ("core", ds.core)):
        a = boot_scores(ds, pred_a, weights, rows)["major8_score"]
        b = boot_scores(ds, pred_b, weights, rows)["major8_score"]
        low, high = probe.interval(a - b)
        delta = point_a[scope] - point_b[scope]
        out[scope] = {"delta_major8": round(delta, 3), "low": round(low, 3), "high": round(high, 3),
                      "share_positive": round(float((a - b > 0).mean()), 3),
                      "adopt": bool(delta >= ADOPT_DELTA and low > 0)}
    return out


# ----------------------------------------------------------------------------- controls

def family_control(ds, x, fold):
    """Can the source family be read off the embedding? OOF multinomial logistic regression, no tuning."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    names = sorted(set(ds.family.tolist()))
    label = np.array([names.index(f) for f in ds.family])
    prob = np.zeros((len(label), len(names)))
    for k in sorted(set(fold.tolist())):
        train, held = fold != k, fold == k
        mean, std = probe.fit_scaler(x[train])
        z, basis = probe.reduce_to_row_space((x[train] - mean) / std)
        z_held = (x[held] - mean) / std
        if basis is not None:
            z_held = z_held @ basis
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(z, label[train])
        prob[np.ix_(held, clf.classes_)] = clf.predict_proba(z_held)
    predicted = prob.argmax(1)
    recall = {name: round(float((predicted[label == i] == i).mean()), 4) for i, name in enumerate(names)}
    supplementary = ~ds.core
    core_columns = [i for i, name in enumerate(names) if name in CORE_FAMILIES]
    add = names.index("ADD")
    return {
        "accuracy": round(float((predicted == label).mean()), 4),
        "balanced_accuracy": round(float(np.mean(list(recall.values()))), 4),
        "recall_per_family": recall, "n_per_family": {name: int((label == i).sum()) for i, name in enumerate(names)},
        "auc_supplementary_vs_core": round(float(roc_auc_score(supplementary, 1 - prob[:, core_columns].sum(1))), 4),
        "auc_add_vs_rest": round(float(roc_auc_score(label == add, prob[:, add])), 4),
        "supplementary_called_core": int((np.isin(predicted, core_columns) & supplementary).sum()),
        "core_called_supplementary": int((~np.isin(predicted, core_columns) & ds.core).sum()),
    }


def family_only_baseline(ds, fold):
    """Codes predicted from the family alone: P(code | family) on the training folds, nested thresholds."""
    names = sorted(set(ds.family.tolist()))
    prob = np.zeros(ds.y.shape)
    for k in sorted(set(fold.tolist())):
        train, held = fold != k, fold == k
        prior = ds.y[train].mean(0)
        for name in names:
            members = train & (ds.family == name)
            prob[held & (ds.family == name)] = (ds.y[members].sum(0) + prior) / (members.sum() + 1.0)
    thresholds = probe.nested_thresholds(prob, ds.y, fold)
    pred = probe.decide(prob, probe.per_row_thresholds(thresholds, fold))
    return {"all": quick(ds, pred), "core": quick(ds, pred, ds.core)}, pred


def within_family_ranking(ds, prob):
    """AUC / AP of the OOF probabilities inside one family block, where both classes are present."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    blocks = {"core(S+stage)": ds.core, "supplementary": ~ds.core, "ADD": ds.family == "ADD"}
    out = {}
    for code in MINORITY_CODES:
        j = MAJOR_CODES.index(code)
        row = {}
        for block, rows in blocks.items():
            y = ds.y[rows, j]
            if 0 < y.sum() < len(y):
                row[block] = {"n": int(len(y)), "pos": int(y.sum()),
                              "auc": round(float(roc_auc_score(y, prob[rows, j])), 4),
                              "ap": round(float(average_precision_score(y, prob[rows, j])), 4),
                              "base_rate": round(float(y.mean()), 4)}
        out[code] = row
    return out


def family_breakdown(ds, pred8):
    """Per minority code and family: support, TP, FN, FP under the nested predictions."""
    out = {}
    for code in MINORITY_CODES:
        j = MAJOR_CODES.index(code)
        out[code] = {}
        for name in sorted(set(ds.family.tolist())):
            rows = ds.family == name
            y, p = ds.y[rows, j], pred8[rows, j]
            out[code][name] = {"photos": int(rows.sum()), "support": int(y.sum()), "tp": int((y & p).sum()),
                               "fn": int((y & ~p).sum()), "fp": int((~y & p).sum())}
    return out


def png_effect(ds, inputs, state):
    """Same fold models, PNG originals instead of the JPG re-encodes: how much do predictions move?"""
    ids, x_png = features_of(inputs, "png")
    _, x_jpg = features_of(inputs, "val")
    if ids != ds.image_ids:
        raise ValueError("png cache is not in idmap order")
    fold = state["fold"]
    prob_png = probe.apply_fold_models(x_png, fold, state["models"])
    prob_jpg = state["prob"]
    thresholds = probe.per_row_thresholds(probe.nested_thresholds(prob_jpg, ds.y, fold), fold)
    pred_png, pred_jpg = probe.decide(prob_png, thresholds), probe.decide(prob_jpg, thresholds)
    mean, std = probe.fit_scaler(x_jpg)
    cosine = embed.row_cosine((x_jpg - mean) / std, (x_png - mean) / std)
    gap = np.abs(prob_png - prob_jpg)
    changed = (pred_png != pred_jpg).any(1)
    return {
        "n": len(ids), "photos_with_changed_codes": int(changed.sum()),
        "share_changed": round(float(changed.mean()), 4),
        "code_flips": {code: int((pred_png[:, j] != pred_jpg[:, j]).sum()) for j, code in enumerate(MAJOR_CODES)},
        "prob_gap_mean": round(float(gap.mean()), 5), "prob_gap_p99": round(float(np.percentile(gap, 99)), 4),
        "prob_gap_max": round(float(gap.max()), 4),
        "standardised_cosine_median": round(float(np.median(cosine)), 4),
        "standardised_cosine_p01": round(float(np.percentile(cosine, 1)), 4),
        "standardised_cosine_min": round(float(cosine.min()), 4),
        "score_jpg": quick(ds, pred_jpg), "score_png_input": quick(ds, pred_png),
    }


# ----------------------------------------------------------------------------- export

def export_probe(ds, inputs, oof_prob, fold, split, out_dir, jobs):
    """Fit on all photos, thresholds = mean of the per-fold optima of the given OOF run, save .npz."""
    name = variant_name(inputs)
    _, x = features_of(inputs)
    model = probe.fit_probe(x, ds.y, ds.groups, seed=SEED, n_jobs=jobs)
    model["thresholds"] = probe.final_thresholds(oof_prob, ds.y, fold)
    keep = {key: model[key] for key in ("W", "b", "mean", "std", "thresholds", "codes")}
    keep.update({
        "name": name, "inputs": [list(pair) for pair in inputs], "encoder": inputs[0][0], "feature": inputs[0][1],
        "encoders": {e: {"key": embed.SPECS[e].key, "hf_name": embed.SPECS[e].hf_name,
                         "revision": embed.SPECS[e].revision, "license": embed.SPECS[e].license,
                         "preproc": embed.SPECS[e].preproc} for e, _ in inputs},
        "chosen": model["chosen"], "thresholds_from": f"OOF {split}, mean of per-fold optima",
        "n_train": int(len(x)), "max_codes": probe.MAX_CODES, "trained_on": "data/val JPG re-encodes, all folds",
    })
    path = out_dir / f"probe_{slug(name)}.npz"
    probe.save_model(path, keep)
    loaded = probe.load_model(path)
    if not np.allclose(probe.apply_probe(x[:20], loaded), probe.apply_probe(x[:20], model), atol=1e-12):
        raise AssertionError("exported probe does not reproduce the fitted one")
    info = {"path": str(path.relative_to(DATA.parent)) if path.is_relative_to(DATA.parent) else str(path),
            "thresholds": {c: round(float(t), 4) for c, t in zip(MAJOR_CODES, model["thresholds"])},
            "chosen": model["chosen"], "size_bytes": path.stat().st_size}
    try:
        kit_ids, kit_x = features_of(inputs, "kit10")
    except FileNotFoundError:
        return info
    kit_prob = probe.apply_probe(kit_x, loaded)
    info["kit10_reference"] = {"image_ids": kit_ids, "prob": np.round(kit_prob, 6).tolist(),
                               "codes": probe.codes_of(probe.decide(kit_prob, loaded["thresholds"]))}
    info["kit10_vs_val"] = kit_versus_val(ds, x, kit_x, loaded)
    return info


def kit_versus_val(ds, x, kit_x, model):
    """The kit's 10 photos are the organiser's own JPEG files of 10 training photos; data/val holds our
    re-encodes of the same photos. Each kit photo is paired with its nearest validation photo (standardised
    cosine) and the two are compared: a 10-photo estimate of what the remaining encoder difference does.
    (The exported model was trained on these photos, so this says nothing about accuracy.)"""
    z, kit_z = probe.standardise(x, model), probe.standardise(kit_x, model)
    z_unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    kit_unit = kit_z / np.linalg.norm(kit_z, axis=1, keepdims=True)
    cosine = kit_unit @ z_unit.T
    nearest = cosine.argmax(1)
    second = np.sort(cosine, axis=1)[:, -2]
    prob_val, prob_kit = probe.apply_probe(x[nearest], model), probe.apply_probe(kit_x, model)
    changed = (probe.decide(prob_val, model["thresholds"]) != probe.decide(prob_kit, model["thresholds"])).any(1)
    return {"matched_sample_ids": [ds.sample_ids[i] for i in nearest],
            "cosine_to_match_min": round(float(cosine.max(1).min()), 4),
            "cosine_to_runner_up_max": round(float(second.max()), 4),
            "prob_gap_max": round(float(np.abs(prob_val - prob_kit).max()), 4),
            "prob_gap_mean": round(float(np.abs(prob_val - prob_kit).mean()), 5),
            "photos_with_changed_codes": int(changed.sum()), "n": int(len(kit_x))}


# ----------------------------------------------------------------------------- the run

def states_of(wanted, first_name, first_state, second_state):
    """Pick the state that belongs to `wanted` out of a (first, second) pair."""
    return first_state if wanted == first_name else second_state


def plan_variants(only=None):
    """[(inputs)] for step 1: every cached feature and the configured concatenations, in registry order."""
    cached = embed.cached_features("val")
    variants = [((encoder, feature),) for encoder, feature in cached]
    have = set(cached)
    for encoder, exprs in CONCATS.items():
        for expr in exprs:
            if all((encoder, part) in have for part in expr.split("+")):
                variants.append(((encoder, expr),))
    if only:
        variants = [v for v in variants if variant_name(v) in only]
    order = list(embed.SPECS)
    return sorted(variants, key=lambda v: (order.index(v[0][0]), "+" in v[0][1]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.expa.run", description="실험 A 전체를 캐시된 임베딩에서 다시 돌린다.")
    parser.add_argument("--name", default="main", help="결과 폴더 이름 (data/expa/<name>)")
    parser.add_argument("--only", nargs="*", default=None, help="이 이름의 변형만 (예: qwen3vl4b-tower:mergermean)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--boot", type=int, default=N_BOOT)
    parser.add_argument("--no-log", action="store_true", help="실험 기록(experiments/log.jsonl)을 남기지 않는다")
    args = parser.parse_args(argv)

    out_dir = EXPA_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_runs = not args.no_log
    started = time.time()
    ds = load_dataset()
    say = lambda text: print(text, file=sys.stderr, flush=True)
    results = {"n_images": len(ds.image_ids), "n_groups": int(len(set(ds.groups.tolist()))),
               "n_core": int(ds.core.sum()), "codes": list(MAJOR_CODES),
               "positives": {c: int(ds.y[:, j].sum()) for j, c in enumerate(MAJOR_CODES)},
               "positives_core": {c: int(ds.y[ds.core, j].sum()) for j, c in enumerate(MAJOR_CODES)},
               "val_digest": val_digest(),
               "protocol": {"C_grid": list(probe.C_GRID), "weightings": list(probe.WEIGHTINGS),
                            "inner_folds": probe.INNER_FOLDS, "primary_thresholds": probe.PRIMARY_THRESHOLDS,
                            "max_codes": probe.MAX_CODES, "n_boot": args.boot, "adopt_delta": ADOPT_DELTA,
                            "lines_via": "postprocess.to_line(codes_override)" if _HAS_OVERRIDE
                            else "postprocess.to_line(synthetic parsed output)"},
               "embeddings": {}, "runs": []}
    for spec in embed.SPECS.values():
        for source in ("val", "png", "kit10"):
            try:
                results["embeddings"][f"{spec.name}/{source}"] = embed.read_meta(spec.name, source)
            except FileNotFoundError:
                pass

    # 1. every variant on the shared 3-fold split
    states, by_name, timings = {}, {}, {}
    for inputs in plan_variants(args.only):
        name = variant_name(inputs)
        result, state = probe_run(ds, inputs, "k3", ds.folds["k3"], out_dir, args.jobs, log_runs, keep_models=True)
        results["runs"].append(result)
        states[name], by_name[name] = state, result
        timings[f"k3 {name}"] = state["fit_sec"]
        say(f"k3 {name:<62} major8 {result['nested']['all']['major8_score']:6.2f}  core {result['nested']['core']['major8_score']:6.2f}"
            f"  optimistic {result['optimistic_same_data']['all']['major8_score']:6.2f}  {state['fit_sec']:.0f}s")
    if not states:
        raise SystemExit("캐시된 임베딩이 없습니다. 먼저 python -m kw.expa.embed run ... 을 돌리세요.")

    # 2. best feature per encoder, overall best, reference
    headline = lambda name: by_name[name]["nested"]["all"]["major8_score"]
    best_of = {}
    for name in states:
        encoder = by_name[name]["inputs"][0][0]
        if encoder not in best_of or headline(name) > headline(best_of[encoder]):
            best_of[encoder] = name
    ranked = sorted(best_of.values(), key=lambda n: -headline(n))
    best = ranked[0]
    reference = best_of.get(REFERENCE_ENCODER, best)
    results["selection"] = {"best_per_encoder": best_of, "best": best, "reference": reference,
                            "note": "encoder 대표와 best 는 k3 중첩 major8(전체 사진)으로 골랐다. 고른 값 자체는 낙관적이다."}

    # 3. bootstrap intervals and paired differences
    weights = probe.group_bootstrap_weights(ds.groups, args.boot)
    results["bootstrap"] = bootstrap_table(ds, states, weights)
    point = lambda name: {scope: by_name[name]["nested"][scope]["major8_score"] for scope in ("all", "core")}
    results["differences"] = {}
    for name in ranked:
        if name != reference:
            results["differences"][f"{name} - {reference}"] = paired_difference(
                ds, states[name]["pred"], states[reference]["pred"], weights, point(name), point(reference))
    if len(ranked) > 1 and f"{ranked[0]} - {ranked[1]}" not in results["differences"] and ranked[1] != reference:
        results["differences"][f"{ranked[0]} - {ranked[1]}"] = paired_difference(
            ds, states[ranked[0]]["pred"], states[ranked[1]]["pred"], weights, point(ranked[0]), point(ranked[1]))

    # 4. 5-fold and other fold assignments for the best and the reference
    finalists = list(dict.fromkeys([best, reference]))
    results["k5"], results["alt_folds"], k5_states = {}, {}, {}
    for name in finalists:
        inputs = tuple(tuple(pair) for pair in by_name[name]["inputs"])
        result, k5_states[name] = probe_run(ds, inputs, "k5", ds.folds["k5"], out_dir, args.jobs, log_runs)
        results["k5"][name] = result
        timings[f"k5 {name}"] = k5_states[name]["fit_sec"]
        say(f"k5 {name:<62} major8 {result['nested']['all']['major8_score']:6.2f}  core {result['nested']['core']['major8_score']:6.2f}")
    results["bootstrap_k5"] = bootstrap_table(ds, k5_states, weights)
    if best != reference:
        results["differences_k5"] = {f"{best} - {reference}": paired_difference(
            ds, k5_states[best]["pred"], k5_states[reference]["pred"], weights,
            {s: results["k5"][best]["nested"][s]["major8_score"] for s in ("all", "core")},
            {s: results["k5"][reference]["nested"][s]["major8_score"] for s in ("all", "core")})}
    alt_states = {}
    for seed in ALT_SEEDS:
        fold = alt_folds(ds, 3, seed)
        for name in finalists:
            inputs = tuple(tuple(pair) for pair in by_name[name]["inputs"])
            result, alt_states[(seed, name)] = probe_run(ds, inputs, f"alt3_seed{seed}", fold, out_dir, args.jobs,
                                                         log_runs, seed=seed)
            results["alt_folds"].setdefault(name, []).append(
                {"seed": seed, "all": result["nested"]["all"]["major8_score"], "core": result["nested"]["core"]["major8_score"],
                 "rule_all": result["nested"]["all"]["rule_score"],
                 "optimistic_all": result["optimistic_same_data"]["all"]["major8_score"],
                 "f1": {c: result["nested"]["all"]["per_code"].get(c, {}).get("f1") for c in MAJOR_CODES}})
            say(f"alt3 seed {seed} {name:<52} major8 {result['nested']['all']['major8_score']:6.2f}")

    # 5. fusion of the best two encoders
    results["fusion"] = {}
    if len(ranked) > 1:
        a, b = ranked[0], ranked[1]
        fold = ds.folds["k3"]
        pair = [states[a]["prob"], states[b]["prob"]]
        mean_prob = probe.fuse_mean(pair)
        late = {"late_mean": (predictions(ds, mean_prob, fold)["nested"], mean_prob),
                "late_platt": probe.fuse_platt_nested(pair, ds.y, fold)}
        for kind, (pred, fused) in late.items():
            report_all = official_score(ds, pred, out_dir / "pred" / f"fusion_{kind}__k3__all.jsonl")
            report_core = official_score(ds, pred, out_dir / "pred" / f"fusion_{kind}__k3__core.jsonl", rows=ds.core)
            np.savez(out_dir / "oof" / f"fusion_{kind}__k3.npz", prob=fused, fold=fold, pred_nested=pred,
                     image_ids=np.array(ds.image_ids), sample_ids=np.array(ds.sample_ids), codes=np.array(MAJOR_CODES))
            here = {"all": report_all["major8_score"], "core": report_core["major8_score"]}
            results["fusion"][kind] = {
                "of": [a, b], "nested": {"all": summarise(report_all), "core": summarise(report_core)},
                "vs_best": paired_difference(ds, pred, states[a]["pred"], weights, here, point(a)),
                "vs_reference": paired_difference(ds, pred, states[reference]["pred"], weights, here, point(reference))}
        early_inputs = tuple(tuple(pair) for pair in by_name[a]["inputs"] + by_name[b]["inputs"])
        early, early_state = probe_run(ds, early_inputs, "k3", ds.folds["k3"], out_dir, args.jobs, log_runs)
        here = {s: early["nested"][s]["major8_score"] for s in ("all", "core")}
        results["fusion"]["early"] = {
            "of": [a, b], "nested": early["nested"], "run": early,
            "vs_best": paired_difference(ds, early_state["pred"], states[a]["pred"], weights, here, point(a)),
            "vs_reference": paired_difference(ds, early_state["pred"], states[reference]["pred"], weights, here,
                                              point(reference))}
        say("fusion  " + "  ".join(f"{kind} {v['nested']['all']['major8_score']:.2f}" for kind, v in results["fusion"].items()))
        if {a, b} == set(finalists):
            # the same parameter-free fusion on every other fold assignment the two finalists were run on
            rows = [("k3", states[a], states[b]), ("k5", k5_states[a], k5_states[b])]
            rows += [(f"alt3_seed{seed}", alt_states[(seed, a)], alt_states[(seed, b)]) for seed in ALT_SEEDS]
            table = []
            for split, state_a, state_b in rows:
                fused = probe.fuse_mean([state_a["prob"], state_b["prob"]])
                pred = predictions(ds, fused, state_a["fold"])["nested"]
                score = {"all": quick(ds, pred)["major8_score"], "core": quick(ds, pred, ds.core)["major8_score"]}
                single = {name: {"all": quick(ds, st["pred"])["major8_score"],
                                 "core": quick(ds, st["pred"], ds.core)["major8_score"]}
                          for name, st in ((a, state_a), (b, state_b))}
                table.append({"split": split, "fused": score, "single": single,
                              "vs_best": paired_difference(ds, pred, state_a["pred"], weights, score, single[a]),
                              "vs_reference": paired_difference(ds, pred, states_of(reference, a, state_a, state_b)["pred"],
                                                                weights, score, single[reference])})
            results["fusion"]["late_mean_by_split"] = table

    # 6. PNG versus JPG, controls, per-family table
    results["png_vs_jpg"] = {}
    for name in ranked:
        inputs = tuple(tuple(pair) for pair in by_name[name]["inputs"])
        try:
            results["png_vs_jpg"][name] = png_effect(ds, inputs, states[name])
        except FileNotFoundError:
            continue
    results["family_control"], results["within_family"], results["family_breakdown"] = {}, {}, {}
    for name in finalists:
        inputs = tuple(tuple(pair) for pair in by_name[name]["inputs"])
        _, x = features_of(inputs)
        results["family_control"][name] = family_control(ds, x, ds.folds["k3"])
        results["within_family"][name] = within_family_ranking(ds, states[name]["prob"])
        results["family_breakdown"][name] = family_breakdown(ds, states[name]["pred"])
    baseline, _ = family_only_baseline(ds, ds.folds["k3"])
    results["family_only_baseline"] = baseline

    # 7. exported probes
    results["exports"] = {}
    for name in finalists:
        inputs = tuple(tuple(pair) for pair in by_name[name]["inputs"])
        results["exports"][name] = export_probe(ds, inputs, k5_states[name]["prob"], ds.folds["k5"], "k5",
                                                out_dir, args.jobs)

    path = out_dir / "results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    timings["total"] = round(time.time() - started, 1)          # wall-clock stays out of results.json
    (out_dir / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    say(f"저장: {path}  ({timings['total']:.0f}초)  best={best}  reference={reference}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
