"""Q2 of 03_계획/모델개선_운영계획.md: the experiment B verdict on the shared 3-fold split.

    .venv/bin/python -m kw.expb_judge                       # data/expb/runs -> data/expb/judge/
    .venv/bin/python -m kw.expb_judge --folds 0 1           # a preliminary verdict on the folds that exist

Dev-only (not shipped). Inputs, all out-of-fold:
  * B: data/expb/runs/expB_v1h_v1c_f{K}/val_e{E}/raw.jsonl (header_probs = P(Y) of each code, read off the
    Y/N header of the fold-K adapter) and .../output/submission.jsonl (the codes the model generated).
  * A: data/expa/splits4d9c/oof/qwen3vl4b-tower__lastmean_mergermean__k3.npz (the probe of 실험 A on the
    same folds, commit 4d9c0e2 splits).

Candidates (rows = photos of the folds given):
  B_gen     the codes B generated itself (no threshold; the path v0/S1 already ran on the server)
  B_thr     B's P(Y) with nested thresholds (thresholds of fold k from the other folds), at most 3 codes
  A         A's probabilities with nested thresholds, same rule
  AB_mean   plain mean of A and B probabilities, nested thresholds
  AB_platt  mean of Platt-calibrated log-odds, calibration and thresholds both nested (kw.expa.probe)
Scored with kw.scoring through kw.rt.postprocess lines (asserted equal to the numpy scorer) on all photos
and on S/stage families only; paired group bootstrap (splits/groups_v1.csv groups, 2000 resamples).
The verdict applies the "실험 B" rows of section 6 of the plan; it never looks at Public scores.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from kw.expa import probe
from kw.expa import run as expa
from kw.paths import DATA
from kw.rt.codes import MAJOR_CODES

RUNS = DATA / "expb" / "runs"
OUT = DATA / "expb" / "judge"
A_OOF = DATA / "expa" / "splits4d9c" / "oof" / "qwen3vl4b-tower__lastmean_mergermean__k3.npz"
RUN_NAME = "expB_v1h_v1c_f{fold}"
EPOCHS = (3, 2)
N_BOOT = 2000
ADOPT_DELTA = expa.ADOPT_DELTA          # 1.5 points, lower bound of the 95% interval > 0
CORE_TOLERANCE = 1.0                    # gate A: not more than 1.0 point worse on S/stage only
EPOCH_TIE = 1.5                         # section 6: the higher epoch; under 1.5 points apart, epoch 3
# Q15 (plan 4절, 11/28 16시): A is not used for codes whose S·stage F1 is >0.15 below their overall F1
B_ONLY_CODES = ("fire_explosion", "chemical_exposure", "electrical_energy")
CORE_MAIN_MIN_POS = 20                  # "S·stage 주요 코드": codes with at least 20 S·stage positives


# ----------------------------------------------------------------------------- inputs

def _jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_b(ds, fold, folds, epoch, runs=RUNS):
    """(prob (n, 8) float, gen (n, 8) bool, notes) for the photos of `folds`; other rows stay NaN / False."""
    n = len(ds.image_ids)
    prob = np.full((n, len(MAJOR_CODES)), np.nan)
    gen = np.zeros((n, len(MAJOR_CODES)), dtype=bool)
    row_of = {image_id: i for i, image_id in enumerate(ds.image_ids)}
    notes = {"missing_header_probs": [], "rare_codes_generated": 0, "files": {}}
    for k in folds:
        base = Path(runs) / RUN_NAME.format(fold=k) / f"val_e{epoch}"
        raw_path, sub_path = base / "raw.jsonl", base / "output" / "submission.jsonl"
        raw, sub = _jsonl(raw_path), _jsonl(sub_path)
        expected = {ds.image_ids[i] for i in np.flatnonzero(fold == k)}
        for name, rows in (("raw.jsonl", raw), ("submission.jsonl", sub)):
            ids = [r["image_id"] for r in rows]
            if len(ids) != len(set(ids)) or set(ids) != expected:
                raise ValueError(f"{base / name}: photos differ from fold {k} of the k3 split "
                                 f"({len(set(ids))} listed, {len(expected)} expected)")
        notes["files"][f"f{k}_e{epoch}"] = {"raw": str(raw_path), "submission": str(sub_path), "n": len(raw)}
        for r in raw:
            i = row_of[r["image_id"]]
            hp = r.get("header_probs")
            if isinstance(hp, dict) and all(isinstance(hp.get(c), (int, float)) for c in MAJOR_CODES):
                prob[i] = [float(hp[c]) for c in MAJOR_CODES]
            else:
                notes["missing_header_probs"].append(r["image_id"])
                prob[i] = 0.0          # no header read: the photo predicts nothing under thresholds
        for line in sub:
            i = row_of[line["image_id"]]
            codes = set((line.get("hazards") or {}).keys())
            notes["rare_codes_generated"] += len(codes - set(MAJOR_CODES))
            gen[i] = [c in codes for c in MAJOR_CODES]
    return prob, gen, notes


def load_a(ds, fold, path=A_OOF):
    z = np.load(path, allow_pickle=False)
    if list(z["codes"]) != list(MAJOR_CODES):
        raise ValueError(f"{path}: codes differ from MAJOR_CODES")
    order = {image_id: i for i, image_id in enumerate(z["image_ids"].tolist())}
    if set(order) != set(ds.image_ids):
        raise ValueError(f"{path}: photos differ from data/val")
    index = np.array([order[i] for i in ds.image_ids])
    if not np.array_equal(z["fold"][index], fold):
        raise ValueError(f"{path}: fold assignment differs from splits/folds_v1_k3_seed42.json")
    return z["prob"][index].astype(np.float64), z["pred_nested"][index].astype(bool)


# ----------------------------------------------------------------------------- scoring

def nested_pred(prob, y, fold):
    thr = probe.nested_thresholds(prob, y, fold)
    return probe.decide(prob, probe.per_row_thresholds(thr, fold)), thr


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def percode_logit(prob_a, prob_b, b_only=B_ONLY_CODES):
    """Q15: codes in b_only keep B's P(Y); the others get sigmoid(mean of A's and B's log-odds)."""
    fused = 1.0 / (1.0 + np.exp(-(_logit(prob_a) + _logit(prob_b)) / 2))
    keep_b = np.array([c in b_only for c in MAJOR_CODES])
    return np.where(keep_b, np.asarray(prob_b, dtype=np.float64), fused)


def percode_platt_nested(prob_a, prob_b, y, fold, b_only=B_ONLY_CODES):
    """Q15 with Platt-calibrated log-odds for the fused codes, nested like probe.fuse_platt_nested: for
    the fold being scored, calibration maps and thresholds come from the other folds only."""
    fold = np.asarray(fold)
    y = np.asarray(y, dtype=bool)
    folds = sorted(set(fold.tolist()))
    keep_b = np.array([c in b_only for c in MAJOR_CODES])
    pred = np.zeros(y.shape, dtype=bool)
    for k in folds:
        train = fold != k
        mean_logit = np.zeros(y.shape)
        for prob in (prob_a, prob_b):
            slope, intercept = probe.platt_fit(np.asarray(prob)[train], y[train])
            mean_logit += (probe.raw_logit(prob) * slope + intercept) / 2
        matrix = np.where(keep_b, np.asarray(prob_b, dtype=np.float64), 1.0 / (1.0 + np.exp(-mean_logit)))
        others = [j for j in folds if j != k]
        thresholds = np.array([probe._fold_mean_threshold(matrix[:, c], y[:, c], fold, others)
                               for c in range(y.shape[1])])
        rows = fold == k
        pred[rows] = probe.decide(matrix[rows], thresholds)
    return pred


def core_main_codes(ds):
    """Major codes with at least CORE_MAIN_MIN_POS positives among the S/stage photos."""
    counts = ds.y[ds.core].sum(0)
    return [c for c, n in zip(MAJOR_CODES, counts) if n >= CORE_MAIN_MIN_POS]


def core_main_score(ds, pred, weights=None, codes=None):
    """70 × mean F1 over the S·stage main codes on the S/stage photos (one number, or one per bootstrap row)."""
    from kw.rt.codes import ALL_CODES
    idx = [ALL_CODES.index(c) for c in (core_main_codes(ds) if codes is None else codes)]
    if weights is None:
        f1 = probe.fast_scores(ds.truth[ds.core], probe.to_all_codes(pred[ds.core]))["f1"][idx]
        return float(np.nanmean(f1) * 70.0)
    f1 = probe.fast_scores(ds.truth, probe.to_all_codes(pred), weights * ds.core)["f1"][:, idx]
    return np.nanmean(f1, axis=1) * 70.0


def code_table(report):
    out = {}
    for code in MAJOR_CODES:
        r = report["per_code"].get(code)
        if r is None:
            continue
        out[code] = {"support": r["support"], "predicted": r["tp"] + r["fp"], "tp": r["tp"], "fp": r["fp"],
                     "fn": r["fn"], "f1": None if r["f1"] is None else round(r["f1"], 4)}
    return out


def score_variant(ds, pred, out_dir, name):
    rep_all = expa.official_score(ds, pred, out_dir / "pred" / f"{name}__all.jsonl")
    rep_core = expa.official_score(ds, pred, out_dir / "pred" / f"{name}__core.jsonl", rows=ds.core)
    return {"all": {"major8": round(rep_all["major8_score"], 4), "rule": round(rep_all["rule_score"], 4),
                    "codes": code_table(rep_all)},
            "core": {"major8": round(rep_core["major8_score"], 4), "rule": round(rep_core["rule_score"], 4),
                     "codes": code_table(rep_core)},
            "core_main": {"score": round(core_main_score(ds, pred), 4), "codes": core_main_codes(ds)},
            "n_predicted_codes": int(pred.sum()), "photos_with_codes": int(pred.any(1).sum())}


def subset(ds, rows):
    """The Dataset restricted to `rows` (boolean), folds included."""
    index = np.flatnonzero(rows)
    sub = expa.Dataset([ds.image_ids[i] for i in index], [ds.sample_ids[i] for i in index], ds.truth[index],
                       ds.y[index], ds.groups[index], ds.family[index])
    sub.folds = {key: value[index] for key, value in ds.folds.items()}
    return sub


def difference(ds, pred_a, pred_b, weights, point_a, point_b):
    """a minus b, both scopes, major8 and rule; adopt = delta >= 1.5 and lower bound > 0 (major8)."""
    out = {}
    for scope, rows in (("all", None), ("core", ds.core)):
        block = {}
        for metric, key in (("major8", "major8_score"), ("rule", "rule_score")):
            a = expa.boot_scores(ds, pred_a, weights, rows)[key]
            b = expa.boot_scores(ds, pred_b, weights, rows)[key]
            low, high = probe.interval(a - b)
            delta = point_a[scope][metric] - point_b[scope][metric]
            block[metric] = {"delta": round(delta, 3), "low": round(low, 3), "high": round(high, 3),
                             "share_positive": round(float((a - b > 0).mean()), 3)}
        block["adopt"] = bool(block["major8"]["delta"] >= ADOPT_DELTA and block["major8"]["low"] > 0)
        out[scope] = block
    a, b = core_main_score(ds, pred_a, weights), core_main_score(ds, pred_b, weights)
    low, high = probe.interval(a - b)
    out["core_main"] = {"delta": round(core_main_score(ds, pred_a) - core_main_score(ds, pred_b), 3),
                        "low": round(low, 3), "high": round(high, 3)}
    return out


def intervals(ds, pred, weights):
    out = {}
    for scope, rows in (("all", None), ("core", ds.core)):
        s = expa.boot_scores(ds, pred, weights, rows)
        out[scope] = {"major8": expa.interval_block(s["major8_score"]), "rule": expa.interval_block(s["rule_score"])}
    out["core_main"] = expa.interval_block(core_main_score(ds, pred, weights))
    return out


# ----------------------------------------------------------------------------- verdict (section 6, "실험 B")

def verdict(diff_bthr_a, epoch_diff, best_epoch_pair):
    d = diff_bthr_a["all"]
    if d["adopt"]:
        config, rule = "B_thr", "B + 임계값이 A보다 1.5점 이상 높고 구간 하한이 0보다 큼 → v1은 B + 임계값"
    elif d["major8"]["delta"] <= -ADOPT_DELTA:
        config, rule = "A_codes_B_text", "B가 A보다 1.5점 이상 낮음 → 코드는 A, 문장은 B(머리줄 고정). 원인 조사를 대기열 맨 위로"
    else:
        config, rule = "AB_mean", "차이가 기준에 못 미침 → v1은 A·B 평균"
    core_drop = diff_bthr_a["core"]["major8"]["delta"]
    return {"config": config, "rule": rule, "b_thr_minus_a_all": d["major8"],
            "b_thr_minus_a_core": diff_bthr_a["core"]["major8"],
            "core_condition_ok": bool(core_drop >= -CORE_TOLERANCE),
            "epoch": best_epoch_pair, "epoch_rule": epoch_diff}


# ----------------------------------------------------------------------------- main

def judge(folds=(0, 1, 2), epochs=EPOCHS, runs=RUNS, out_dir=OUT, n_boot=N_BOOT):
    full = expa.load_dataset()
    fold_all = full.folds["k3"]
    rows = np.isin(fold_all, list(folds))
    ds = subset(full, rows)
    fold = ds.folds["k3"]
    out_dir = Path(out_dir)
    prob_a_full, pred_a_saved = load_a(full, fold_all)
    prob_a = prob_a_full[rows]
    pred_a, thr_a = nested_pred(prob_a, ds.y, fold)
    if len(folds) == 3 and not np.array_equal(pred_a, pred_a_saved[rows]):
        raise AssertionError("A's nested prediction differs from the one saved by kw.expa.run")
    weights = probe.group_bootstrap_weights(ds.groups, N_BOOT if n_boot is None else n_boot)

    result = {"folds": list(folds), "n_images": len(ds.image_ids), "n_core": int(ds.core.sum()),
              "n_groups": int(len(set(ds.groups.tolist()))), "n_boot": int(weights.shape[0]),
              "partial": len(folds) < 3, "variants": {}, "thresholds": {}, "differences": {}, "intervals": {},
              "notes": {}}
    preds = {"A": pred_a}
    result["thresholds"]["A"] = {c: [round(float(t), 4) for t in thr_a[:, j]] for j, c in enumerate(MAJOR_CODES)}
    for epoch in epochs:
        prob_b_full, gen_full, notes = load_b(full, fold_all, folds, epoch, runs)
        prob_b, gen = prob_b_full[rows], gen_full[rows]
        result["notes"][f"e{epoch}"] = {"missing_header_probs": len(notes["missing_header_probs"]),
                                        "rare_codes_generated": notes["rare_codes_generated"], "files": notes["files"]}
        pred_thr, thr_b = nested_pred(prob_b, ds.y, fold)
        fused = probe.fuse_mean([prob_a, prob_b])
        pred_mean, thr_mean = nested_pred(fused, ds.y, fold)
        pred_platt, _ = probe.fuse_platt_nested([prob_a, prob_b], ds.y, fold)
        percode = percode_logit(prob_a, prob_b)
        pred_pc, thr_pc = nested_pred(percode, ds.y, fold)
        result["thresholds"][f"ABc_logit_e{epoch}"] = {c: [round(float(t), 6) for t in thr_pc[:, j]]
                                                       for j, c in enumerate(MAJOR_CODES)}
        # Q16 (plan 5절, 11/28 19시): electrical fused too (B alone only for fire and chemical), and all 8 codes fused
        percode_e = percode_logit(prob_a, prob_b, b_only=("fire_explosion", "chemical_exposure"))
        all8 = percode_logit(prob_a, prob_b, b_only=())
        pred_pe, _ = nested_pred(percode_e, ds.y, fold)
        pred_a8, _ = nested_pred(all8, ds.y, fold)
        preds.update({f"B_gen_e{epoch}": gen, f"B_thr_e{epoch}": pred_thr, f"AB_mean_e{epoch}": pred_mean,
                      f"AB_platt_e{epoch}": pred_platt, f"ABc_logit_e{epoch}": pred_pc,
                      f"ABc_platt_e{epoch}": percode_platt_nested(prob_a, prob_b, ds.y, fold),
                      f"ABe_logit_e{epoch}": pred_pe, f"AB8_logit_e{epoch}": pred_a8})
        for key, matrix in (("ABe_logit", percode_e), ("AB8_logit", all8)):
            result["thresholds"][f"ship_{key}_e{epoch}"] = {
                c: round(float(t), 6) for c, t in zip(MAJOR_CODES, probe.final_thresholds(matrix, ds.y, fold))}
        result["thresholds"][f"ship_ABc_logit_e{epoch}"] = {
            c: round(float(t), 6) for c, t in zip(MAJOR_CODES, probe.final_thresholds(percode, ds.y, fold))}
        result["thresholds"][f"B_thr_e{epoch}"] = {c: [round(float(t), 4) for t in thr_b[:, j]]
                                                   for j, c in enumerate(MAJOR_CODES)}
        result["thresholds"][f"AB_mean_e{epoch}"] = {c: [round(float(t), 4) for t in thr_mean[:, j]]
                                                     for j, c in enumerate(MAJOR_CODES)}
        # thresholds to ship with the all-data adapter: Fan & Lin mean over every fold given
        result["thresholds"][f"ship_B_thr_e{epoch}"] = {
            c: round(float(t), 6) for c, t in zip(MAJOR_CODES, probe.final_thresholds(prob_b, ds.y, fold))}
        result["thresholds"][f"ship_AB_mean_e{epoch}"] = {
            c: round(float(t), 6) for c, t in zip(MAJOR_CODES, probe.final_thresholds(fused, ds.y, fold))}
        result["ranking"] = result.get("ranking", {})
        result["ranking"][f"B_e{epoch}"] = expa.ranking_metrics(ds, prob_b)
    result["ranking"]["A"] = expa.ranking_metrics(ds, prob_a)

    for name, pred in preds.items():
        result["variants"][name] = score_variant(ds, pred, out_dir, name)
        result["intervals"][name] = intervals(ds, pred, weights)
    point = {name: {scope: {m: v[scope][m] for m in ("major8", "rule")} for scope in ("all", "core")}
             for name, v in result["variants"].items()}

    def diff(a, b):
        result["differences"][f"{a} - {b}"] = difference(ds, preds[a], preds[b], weights, point[a], point[b])
        return result["differences"][f"{a} - {b}"]

    for epoch in epochs:
        for name in ("B_gen", "B_thr", "AB_mean", "AB_platt"):
            diff(f"{name}_e{epoch}", "A")
        diff(f"B_thr_e{epoch}", f"B_gen_e{epoch}")
        diff(f"AB_mean_e{epoch}", f"B_thr_e{epoch}")
        diff(f"AB_platt_e{epoch}", f"B_thr_e{epoch}")
        for name in ("ABc_logit", "ABc_platt", "ABe_logit", "AB8_logit"):
            diff(f"{name}_e{epoch}", "A")
            diff(f"{name}_e{epoch}", f"B_thr_e{epoch}")
        for name in ("ABe_logit", "AB8_logit"):
            diff(f"{name}_e{epoch}", f"ABc_logit_e{epoch}")
    if len(epochs) == 2:
        e_hi, e_lo = max(epochs), min(epochs)
        for name in ("B_gen", "B_thr", "AB_mean"):
            diff(f"{name}_e{e_hi}", f"{name}_e{e_lo}")
        d = result["differences"][f"B_thr_e{e_hi} - B_thr_e{e_lo}"]["all"]["major8"]["delta"]
        best_epoch = e_lo if d <= -EPOCH_TIE else e_hi
        epoch_rule = (f"B_thr e{e_hi} − e{e_lo} = {d:+.2f}: " +
                      ("1.5점 넘게 낮아 에폭 %d" % e_lo if best_epoch == e_lo else "차이가 1.5점 미만이거나 높아 에폭 %d" % e_hi))
    else:
        best_epoch, epoch_rule = epochs[0], "에폭 하나만 비교"
    result["verdict"] = verdict(result["differences"][f"B_thr_e{best_epoch} - A"], epoch_rule, best_epoch)
    q = {}
    for name in ("ABc_logit", "ABc_platt"):
        d = result["differences"][f"{name}_e{best_epoch} - B_thr_e{best_epoch}"]
        ok_all = d["all"]["adopt"]
        ok_core = d["core_main"]["delta"] >= -CORE_TOLERANCE
        q[name] = {"all": d["all"]["major8"], "core_main": d["core_main"], "adopt": bool(ok_all and ok_core),
                   "why": ("전체 1.5점 이상·하한 0 초과" if ok_all else "전체 기준 미달") + " · " +
                          ("S·stage 주요 코드 1.0점 넘게 나빠지지 않음" if ok_core else "S·stage 주요 코드 1.0점 넘게 나빠짐")}
    result["q15"] = {"epoch": best_epoch, "core_main_codes": core_main_codes(ds), "b_only": list(B_ONLY_CODES), **q}
    cands = {}
    for name in ("ABe_logit", "AB8_logit"):
        v = result["variants"][f"{name}_e{best_epoch}"]
        d = result["differences"][f"{name}_e{best_epoch} - ABc_logit_e{best_epoch}"]
        cands[name] = {"all": v["all"]["major8"], "core": v["core"]["major8"], "core_main": v["core_main"]["score"],
                       "vs_abc": d["all"]["major8"], "vs_abc_core_main": d["core_main"],
                       "beats_abc": bool(d["all"]["adopt"])}
    result["q16"] = {"epoch": best_epoch, "candidates": cands}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(report(result), encoding="utf-8")
    ship = result["thresholds"][f"ship_B_thr_e{best_epoch}"]
    (out_dir / f"ship_thresholds_B_e{best_epoch}.json").write_text(json.dumps(ship, indent=1) + "\n", encoding="utf-8")
    return result


# ----------------------------------------------------------------------------- report

def _f(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def report(r):
    lines = [f"# 실험 B 판정 (Q2)\n", f"fold {r['folds']} · 사진 {r['n_images']}장 (S·stage {r['n_core']}장) · "
             f"묶음 {r['n_groups']}개 · 부트스트랩 {r['n_boot']}회" + (" · **fold 일부만 있는 예비 판정**" if r["partial"] else "") + "\n"]
    lines.append("## 점수 (중첩 임계값, ×70)\n")
    lines.append("| 후보 | major8 전체 | 95% 구간 | major8 S·stage | 95% 구간 | S·stage 주요 코드 | 규정 전체 | 규정 S·stage | 예측 코드 수 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, v in r["variants"].items():
        ia, ic = r["intervals"][name]["all"]["major8"], r["intervals"][name]["core"]["major8"]
        lines.append(f"| {name} | {_f(v['all']['major8'])} | {_f(ia['low'])}~{_f(ia['high'])} | {_f(v['core']['major8'])} | "
                     f"{_f(ic['low'])}~{_f(ic['high'])} | {_f(v['core_main']['score'])} | {_f(v['all']['rule'])} | {_f(v['core']['rule'])} | {v['n_predicted_codes']} |")
    lines.append("\n## 짝 비교 (앞 − 뒤, major8)\n")
    lines.append("| 비교 | 전체 Δ | 95% 구간 | 채택 기준 | S·stage Δ | 95% 구간 | S·stage 주요 코드 Δ | 95% 구간 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, d in r["differences"].items():
        a, c = d["all"]["major8"], d["core"]["major8"]
        lines.append(f"| {name} | {a['delta']:+.2f} | {a['low']:+.2f}~{a['high']:+.2f} | {'넘음' if d['all']['adopt'] else '못 넘음'} | "
                     f"{c['delta']:+.2f} | {c['low']:+.2f}~{c['high']:+.2f} | {d['core_main']['delta']:+.2f} | "
                     f"{d['core_main']['low']:+.2f}~{d['core_main']['high']:+.2f} |")
    v = r["verdict"]
    lines.append("\n## 판정 (6절 실험 B 줄)\n")
    lines.append(f"- 에폭: {v['epoch_rule']} → **에폭 {v['epoch']}**")
    lines.append(f"- B_thr − A (전체): {v['b_thr_minus_a_all']['delta']:+.2f} ({v['b_thr_minus_a_all']['low']:+.2f}~"
                 f"{v['b_thr_minus_a_all']['high']:+.2f}), S·stage {v['b_thr_minus_a_core']['delta']:+.2f}")
    lines.append(f"- {v['rule']} → **{v['config']}**")
    lines.append(f"- S·stage 조건(1.0점 넘게 나빠지지 않음): {'지킴' if v['core_condition_ok'] else '어김'}")
    if "q15" in r:
        q = r["q15"]
        lines.append(f"\n## Q15 코드별 융합 (관문 A, 에폭 {q['epoch']})\n")
        lines.append(f"- B만으로 정하는 코드: {', '.join(q['b_only'])} · S·stage 주요 코드(양성 20장 이상): {', '.join(q['core_main_codes'])}")
        for name in ("ABc_logit", "ABc_platt"):
            x = q[name]
            lines.append(f"- {name} − B_thr: 전체 {x['all']['delta']:+.2f} ({x['all']['low']:+.2f}~{x['all']['high']:+.2f}), "
                         f"S·stage 주요 코드 {x['core_main']['delta']:+.2f} ({x['core_main']['low']:+.2f}~{x['core_main']['high']:+.2f}) → "
                         f"**{'채택' if x['adopt'] else '채택 안 함'}** ({x['why']})")
    if "q16" in r:
        lines.append(f"\n## Q16 융합 후보의 심사 (오프라인, 에폭 {r['q16']['epoch']}; 코드별 융합 ABc 대비)\n")
        for name, x in r["q16"]["candidates"].items():
            lines.append(f"- {name}: 전체 {x['all']:.2f} · S·stage {x['core']:.2f} · S·stage 주요 코드 {x['core_main']:.2f} | "
                         f"− ABc 전체 {x['vs_abc']['delta']:+.2f} ({x['vs_abc']['low']:+.2f}~{x['vs_abc']['high']:+.2f}), "
                         f"주요 코드 {x['vs_abc_core_main']['delta']:+.2f} ({x['vs_abc_core_main']['low']:+.2f}~{x['vs_abc_core_main']['high']:+.2f}) → "
                         f"강제 조건에서 잴 대상: {'예' if x['beats_abc'] else '아니오'}")
    lines.append("\n## 코드별 표 (전체 사진)\n")
    for name, var in r["variants"].items():
        lines.append(f"### {name}\n")
        lines.append("| 코드 | 정답 | 예측 | TP | FP | FN | F1 | F1 S·stage |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for code in MAJOR_CODES:
            row = var["all"]["codes"].get(code)
            core = var["core"]["codes"].get(code, {})
            if row:
                lines.append(f"| {code} | {row['support']} | {row['predicted']} | {row['tp']} | {row['fp']} | {row['fn']} | "
                             f"{_f(row['f1'])} | {_f(core.get('f1'))} |")
        lines.append("")
    lines.append("## 순위 지표 (AP / AUC)\n")
    lines.append("| 코드 | " + " | ".join(r["ranking"]) + " |")
    lines.append("|---|" + "---|" * len(r["ranking"]))
    for code in MAJOR_CODES:
        lines.append(f"| {code} | " + " | ".join(f"{m[code]['ap']:.3f} / {m[code]['auc']:.3f}" for m in r["ranking"].values()) + " |")
    lines.append("\n## 내보낼 임계값 (전체 fold 평균, 전체 데이터 어댑터에 그대로 씀)\n")
    for key, thr in r["thresholds"].items():
        if key.startswith("ship_"):
            lines.append(f"- {key}: " + ", ".join(f"{c} {t:.3f}" for c, t in thr.items()))
    lines.append("\n## 입력 메모\n")
    for key, note in r["notes"].items():
        lines.append(f"- {key}: 헤더 확률 없는 사진 {note['missing_header_probs']}장, 생성된 희귀 코드 {note['rare_codes_generated']}개")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, nargs="+", default=list(EPOCHS))
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args(argv)
    if len(args.folds) < 2:
        p.error("nested thresholds need at least two folds")
    r = judge(tuple(sorted(args.folds)), tuple(args.epochs), args.runs, args.out, args.n_boot)
    print(report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
