"""Q18 of 03_계획/모델개선_운영계획.md: how much the thresholds depend on the rev.94 multi-answer rule.

    .venv/bin/python -m kw.expb_q18                          # -> data/expb/q18/results.json, report.md
    .venv/bin/python -m kw.expb_q18 --n-boot 2000

Dev-only (not shipped), offline, no GPU. Writes nothing outside data/expb/q18/.

Rule of rev.94: a photo with several acceptable code sets is scored against the set that overlaps the
prediction most. We do not know the other sets, so the most lenient reading is taken, exactly as in the
verification memo of 01_리서치/24 (vci_lenient.py, zero_mode "first"):
  * every non-empty subset of a multi-code truth is acceptable; the max-overlap one is chosen and ties
    go to the smallest set, i.e. truth := truth ∩ prediction when they overlap;
  * with no overlap the truth becomes its first code in official order;
  * photos with fewer than two major codes keep their truth. Only the 8 major codes count (major8 ×70).

Two nested threshold rules (thresholds for fold k come from the other folds only, "foldmean" = mean in
logit space of the per-fold optima, as kw.expa.probe.nested_thresholds):
  S  strict: probe.nested_thresholds, i.e. per-code best_threshold on each other fold;
  L  lenient: on each other fold, the 8 thresholds that maximise the lenient macro F1 of the full decision
     (probe.decide, at most 3 codes per photo). The lenient truth depends on every code's prediction, so
     this is coordinate ascent: start at that fold's strict optimum, try every best_threshold-style cut
     (midpoints between neighbouring distinct probabilities) for one code at a time, move only on a strict
     gain (the middle of equally good cuts, as best_threshold), stop when a pass changes nothing or after
     5 passes. The fold optima are then averaged in logit space across the other folds.

Candidates: B+임계값 (B epoch 3, header P(Y) recorded without forcing) and ABc (kw.expb_judge.percode_logit,
fire / chemical / electrical from B alone). For each: the 2×2 table (thresholds S/L × scored strict/lenient)
on all photos, S·stage photos and S·stage main codes; the loss of the other row in each column with a paired
group bootstrap interval; per-code threshold differences L − S; and the verdict of the 6절 Q18 rows.
Control row Sc (cells only): the same ascent with the strict objective, to show how much of L − S comes from
putting the 3-code cap into the objective rather than from the lenient truth. Reference only: the shipped v1b decisions (header forced with the strict fold thresholds,
val_e3_forced47) scored both ways. Nothing is tuned on the forced records.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from kw import expb_judge as judge
from kw.expa import probe
from kw.expa import run as expa
from kw.paths import DATA
from kw.rt.codes import ALL_CODES, MAJOR_CODES
from kw.rt.header import RATIO_FLOOR

OUT = DATA / "expb" / "q18"
EPOCH = 3
N_BOOT = 1000
BOOT_SEED = 20261127                   # the seed probe.group_bootstrap_weights uses by default
MAX_PASSES = 5
TOL = 1e-9
# 6절, 임계값 민감도(Q18): one side loses at most 0.5 in the other scoring, the other side at least 1.5
SMALL_LOSS, LARGE_LOSS = 0.5, 1.5
MAJOR_IDX = [ALL_CODES.index(c) for c in MAJOR_CODES]
SCOPES = ("all", "core", "core_main")
# sanity references: 01_리서치/24 verification memo (vci_lenient.py, nested strict thresholds, all photos)
MEMO = {"B_thr": {"strict": 43.76, "gain": 3.22}, "ABc": {"strict": 45.57, "gain": 3.32},
        "forced_v1b": {"strict": 44.69, "gain": 3.64}}


# ----------------------------------------------------------------------------- the lenient truth and scores

def lenient_truth(y, pred):
    """y (n, 8) strict truth, pred (..., n, 8) -> the truth each photo is scored against under rev.94."""
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    multi = (y.sum(-1) >= 2)[:, None]
    inter = y & pred
    first = np.zeros_like(y)
    first[np.arange(len(y)), y.argmax(1)] = True               # first code in official order (only used if multi)
    chosen = np.where(inter.any(-1, keepdims=True), inter, first)
    return np.where(multi, chosen, np.broadcast_to(y, chosen.shape))


def macro70(truth, pred):
    """70 × mean F1 over the codes in truth or prediction; truth, pred (..., n, 8) -> (...)."""
    tp = (truth & pred).sum(-2)
    fp = (~truth & pred).sum(-2)
    fn = (truth & ~pred).sum(-2)
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    count = (den > 0).sum(-1)
    return np.where(count > 0, f1.sum(-1) / np.maximum(count, 1), 0.0) * 70.0


def decide_many(prob, thr, max_codes=probe.MAX_CODES):
    """probe.decide for many threshold rows at once: prob (n, 8), thr (m, 8) -> (m, n, 8) bool."""
    chosen = prob[None] >= thr[:, None, :]
    ratio = np.where(chosen, prob[None] / np.maximum(thr[:, None, :], RATIO_FLOOR), -np.inf)
    order = np.argsort(-ratio, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1, kind="stable")
    return chosen & (rank < max_codes)


def objective(prob, y, thr, mode, max_codes=probe.MAX_CODES):
    """major8 ×70 of the decisions under each threshold row: thr (m, 8) -> (m,)."""
    pred = decide_many(prob, thr, max_codes)
    truth = lenient_truth(y, pred) if mode == "lenient" else np.broadcast_to(y, pred.shape)
    return macro70(truth, pred)


# ----------------------------------------------------------------------------- lenient thresholds

def cuts(p):
    """best_threshold's candidate cuts: midpoints between neighbouring distinct values, the last one over 0."""
    u = np.unique(p)[::-1]
    return (u + np.r_[u[1:], 0.0]) / 2


def strict_fold_optimum(prob, y):
    """Per-code best_threshold on these rows (the per-fold optima that foldmean averages)."""
    out = np.ones(prob.shape[1])
    for c in range(prob.shape[1]):
        t, _ = probe.best_threshold(prob[:, c], y[:, c])
        out[c] = 1.0 if t is None else t
    return out


def coordinate_ascent(prob, y, start, mode="lenient", max_codes=probe.MAX_CODES, max_passes=MAX_PASSES):
    """Maximise objective() one code at a time from `start`; returns (thresholds, score, log)."""
    t = np.array(start, dtype=np.float64)
    candidates = [cuts(prob[:, c]) for c in range(prob.shape[1])]
    current = float(objective(prob, y, t[None], mode, max_codes)[0])
    log = {"start": round(current, 4), "passes": 0, "moves": []}
    for n_pass in range(1, max_passes + 1):
        log["passes"] = n_pass
        moved = False
        for c, cand in enumerate(candidates):
            rows = np.repeat(t[None], len(cand), axis=0)
            rows[:, c] = cand
            scores = objective(prob, y, rows, mode, max_codes)
            best = float(scores.max())
            if best > current + TOL:
                winners = np.flatnonzero(scores >= best - TOL)
                pick = winners[(len(winners) - 1) // 2]
                log["moves"].append({"pass": n_pass, "code": MAJOR_CODES[c], "from": round(float(t[c]), 6),
                                     "to": round(float(cand[pick]), 6), "gain": round(float(scores[pick]) - current, 4)})
                t[c] = cand[pick]
                current = float(scores[pick])
                moved = True
        if not moved:
            break
    log["end"] = round(current, 4)
    log["converged"] = not moved
    return t, current, log


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def foldmean(optima, folds):
    """nested[k] = sigmoid(mean logit of optima[j], j != k); ship = mean over every fold."""
    lo = logit(optima)
    nested = np.stack([sigmoid(lo[[j for j in range(len(folds)) if j != i]].mean(0)) for i in range(len(folds))])
    return nested, sigmoid(lo.mean(0))


# ----------------------------------------------------------------------------- scoring with bootstrap rows

def truth11(ds, pred, mode):
    """(n, 11) truth: strict, or with the major columns replaced by the lenient truth for this prediction."""
    out = ds.truth.copy()
    if mode == "lenient":
        out[:, MAJOR_IDX] = lenient_truth(ds.y, pred)
    return out


def scores(ds, pred, mode, weights, main_idx):
    """{scope: (B,)} major8 ×70 on all photos, S·stage photos, and S·stage main codes."""
    t = truth11(ds, pred, mode)
    p = probe.to_all_codes(pred)
    all_ = probe.fast_scores(t, p, weights)
    core = probe.fast_scores(t, p, weights * ds.core)
    with np.errstate(invalid="ignore"):
        main = np.nanmean(core["f1"][:, main_idx], axis=1) * 70.0
    return {"all": all_["major8_score"], "core": core["major8_score"], "core_main": main}


def table(ds, preds, weights, main_idx):
    """2×2 cells (point, interval) and, per column, native row − other row with a paired interval."""
    ones = np.ones((1, len(ds.image_ids)))
    point = {r: {m: {s: float(v[0]) for s, v in scores(ds, preds[r], m, ones, main_idx).items()}
                 for m in ("strict", "lenient")} for r in preds}
    boot = {r: {m: scores(ds, preds[r], m, weights, main_idx) for m in ("strict", "lenient")} for r in preds}
    cells = {r: {m: {s: {"score": round(point[r][m][s], 3),
                         "low": round(probe.interval(boot[r][m][s])[0], 3),
                         "high": round(probe.interval(boot[r][m][s])[1], 3)} for s in SCOPES}
                 for m in ("strict", "lenient")} for r in preds}
    losses = {}
    for column, native, other in (("strict", "S", "L"), ("lenient", "L", "S")):
        block = {}
        for s in SCOPES:
            d = boot[native][column][s] - boot[other][column][s]
            low, high = probe.interval(d)
            best = native if point[native][column][s] >= point[other][column][s] else other
            block[s] = {"loss_of_other": round(point[native][column][s] - point[other][column][s], 3),
                        "low": round(low, 3), "high": round(high, 3), "best_row": best,
                        "share_other_worse": round(float((d > 0).mean()), 3)}
        losses[column] = {"native": native, "other": other, **block}
    return cells, losses


def verdict(losses):
    """6절 임계값 민감도(Q18), applied literally on the all-photos major8 points.

    loss_L = strict(S) − strict(L): what the lenient-chosen thresholds lose under the strict scorer;
    loss_S = lenient(L) − lenient(S): what the strict-chosen (current) thresholds lose under the lenient one.
    """
    loss_l = losses["strict"]["all"]["loss_of_other"]
    loss_s = losses["lenient"]["all"]["loss_of_other"]
    if loss_l <= SMALL_LOSS and loss_s >= LARGE_LOSS:
        decision, why = "switch_to_L", "L이 엄격 채점에서 0.5점 이하로 잃고 S가 너그러운 채점에서 1.5점 이상 잃음 → L로 바꾼다(다음 분류 후보부터)"
    elif loss_s <= SMALL_LOSS and loss_l >= LARGE_LOSS:
        decision, why = "keep_S", "S가 너그러운 채점에서 0.5점 이하로 잃고 L이 엄격 채점에서 1.5점 이상 잃음 → 덜 잃는 쪽은 지금 임계값(S), 유지"
    else:
        decision, why = "keep_S", "그 밖 → 지금 임계값 유지"
    return {"loss_L_in_strict": loss_l, "loss_S_in_lenient": loss_s, "decision": decision, "rule": why}


# ----------------------------------------------------------------------------- inputs

def load_pred_file(ds, path):
    """(n, 8) bool from a stored kw.expb_judge prediction file."""
    row = {i: n for n, i in enumerate(ds.image_ids)}
    pred = np.zeros((len(ds.image_ids), len(MAJOR_CODES)), dtype=bool)
    for line in judge._jsonl(path):
        pred[row[line["image_id"]]] = [c in (line.get("hazards") or {}) for c in MAJOR_CODES]
    return pred


def load_forced(ds, fold, nested_s, runs=judge.RUNS, epoch=EPOCH):
    """The shipped v1b decisions: Y lines of the header forced with each fold's strict thresholds; more than 3 Y
    are cut to 3 by P(Y) / threshold (the runner rule) with the nested strict thresholds of that fold. Only
    fold 0 kept its summary.json; where it exists, its stored thresholds are compared with nested_s."""
    row = {i: n for n, i in enumerate(ds.image_ids)}
    pred = np.zeros((len(ds.image_ids), len(MAJOR_CODES)), dtype=bool)
    folds = sorted(set(fold.tolist()))
    seen, gaps, n_capped = set(), {}, 0
    for k in folds:
        base = Path(runs) / judge.RUN_NAME.format(fold=k) / f"val_e{epoch}_forced47"
        thr = dict(zip(MAJOR_CODES, nested_s[folds.index(k)]))
        if (base / "summary.json").is_file():
            stored = json.loads((base / "summary.json").read_text(encoding="utf-8"))["config"]["header_thresholds_effective"]
            gaps[f"f{k}"] = round(max(abs(stored[c] - thr[c]) for c in MAJOR_CODES), 5)
        for r in judge._jsonl(base / "raw.jsonl"):
            ys = []
            for text_line in r["text"].splitlines():
                code, _, value = text_line.partition(":")
                if code.strip() in MAJOR_CODES and value.strip() == "Y":
                    ys.append(code.strip())
            if len(ys) > probe.MAX_CODES:
                n_capped += 1
                ys = sorted(ys, key=lambda c: -r["header_probs"][c] / max(thr[c], RATIO_FLOOR))[:probe.MAX_CODES]
            i = row[r["image_id"]]
            if fold[i] != k:
                raise ValueError(f"{r['image_id']} is in fold {fold[i]}, listed under fold {k}")
            seen.add(r["image_id"])
            pred[i] = [c in ys for c in MAJOR_CODES]
    if seen != set(ds.image_ids):
        raise ValueError(f"forced records cover {len(seen)} of {len(ds.image_ids)} photos")
    return pred, gaps, n_capped


# ----------------------------------------------------------------------------- one candidate

def analyse(ds, prob, fold, weights, main_idx, stored=None):
    folds = sorted(set(fold.tolist()))
    y = ds.y
    t0 = time.perf_counter()
    thr_s = probe.nested_thresholds(prob, y, fold)
    opt_s = np.stack([strict_fold_optimum(prob[fold == k], y[fold == k]) for k in folds])
    mine_s, ship_s = foldmean(opt_s, folds)
    if not np.allclose(mine_s, thr_s, rtol=0, atol=1e-12):
        raise AssertionError("foldmean of the strict fold optima differs from probe.nested_thresholds")
    opt_l, opt_sc, logs, check, capped = [], [], {}, {}, {}
    for k in folds:
        rows = fold == k
        start = opt_s[folds.index(k)]
        # check of the objective: without the 3-code cap the strict objective is separable, so its value at the
        # strict optimum must equal 70 × mean of best_threshold's F1s
        f1s = [probe.best_threshold(prob[rows, c], y[rows, c])[1] for c in range(y.shape[1])]
        value = float(objective(prob[rows], y[rows], start[None], "strict", max_codes=len(MAJOR_CODES))[0])
        check[f"f{k}"] = {"objective": round(value, 6), "best_threshold_macro": round(70 * float(np.mean(f1s)), 6)}
        if abs(value - 70 * float(np.mean(f1s))) > 1e-9:
            raise AssertionError(f"fold {k}: strict objective {value} != best_threshold macro {70 * np.mean(f1s)}")
        t, _, log = coordinate_ascent(prob[rows], y[rows], start, "lenient")
        opt_l.append(t)
        logs[f"f{k}"] = log
        # diagnostic: the same ascent with the STRICT objective (cap on), to see how much of L − S the cap alone explains
        t_c, _, log_c = coordinate_ascent(prob[rows], y[rows], start, "strict")
        opt_sc.append(t_c)
        capped[f"f{k}"] = {"start": log_c["start"], "end": log_c["end"], "moves": log_c["moves"]}
    opt_l = np.stack(opt_l)
    thr_l, ship_l = foldmean(opt_l, folds)
    thr_sc, _ = foldmean(np.stack(opt_sc), folds)
    pred_s = probe.decide(prob, probe.per_row_thresholds(thr_s, fold))
    pred_l = probe.decide(prob, probe.per_row_thresholds(thr_l, fold))
    pred_sc = probe.decide(prob, probe.per_row_thresholds(thr_sc, fold))   # control row "Sc", cells only
    if stored is not None and not np.array_equal(pred_s, stored):
        raise AssertionError("S prediction differs from the one stored by kw.expb_judge")
    for k in folds:                      # the vectorised decide must equal probe.decide
        rows = fold == k
        for thr in (thr_s, thr_l):
            if not np.array_equal(decide_many(prob[rows], thr[folds.index(k)][None])[0],
                                  probe.decide(prob[rows], thr[folds.index(k)])):
                raise AssertionError("decide_many differs from probe.decide")
    cells, losses = table(ds, {"S": pred_s, "L": pred_l, "Sc": pred_sc}, weights, main_idx)
    per_code = {}
    for j, c in enumerate(MAJOR_CODES):
        per_code[c] = {
            "ship_S": round(float(ship_s[j]), 4), "ship_L": round(float(ship_l[j]), 4),
            "ship_dlogit": round(float(logit(ship_l[j]) - logit(ship_s[j])), 3),
            "ship_dprob": round(float(ship_l[j] - ship_s[j]), 4),
            "nested_dlogit": [round(float(logit(thr_l[i, j]) - logit(thr_s[i, j])), 3) for i in range(len(folds))],
            "nested_dprob": [round(float(thr_l[i, j] - thr_s[i, j]), 4) for i in range(len(folds))],
            "fold_opt_S": [round(float(x), 4) for x in opt_s[:, j]],
            "fold_opt_L": [round(float(x), 4) for x in opt_l[:, j]],
            "n_pred_S": int(pred_s[:, j].sum()), "n_pred_L": int(pred_l[:, j].sum()),
        }
    return {"cells": cells, "losses": losses, "verdict": verdict(losses), "per_code": per_code,
            "thresholds": {"nested_S": thr_s.round(6).tolist(), "nested_L": thr_l.round(6).tolist(),
                           "fold_opt_S": opt_s.round(6).tolist(), "fold_opt_L": opt_l.round(6).tolist(),
                           "ship_S": ship_s.round(6).tolist(), "ship_L": ship_l.round(6).tolist()},
            "ascent": logs, "ascent_strict_with_cap": capped, "objective_check": check,
            "n_predicted": {"S": int(pred_s.sum()), "L": int(pred_l.sum()), "Sc": int(pred_sc.sum())},
            "photos_changed": int((pred_s != pred_l).any(1).sum()),
            "seconds": round(time.perf_counter() - t0, 2)}, pred_s


# ----------------------------------------------------------------------------- main

def run(out_dir=OUT, n_boot=N_BOOT):
    t_start = time.perf_counter()
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    folds = sorted(set(fold.tolist()))
    prob_b, _, notes = judge.load_b(ds, fold, folds, EPOCH)
    if notes["missing_header_probs"]:
        raise ValueError(f"{len(notes['missing_header_probs'])} photos have no header probabilities")
    prob_a, _ = judge.load_a(ds, fold)
    weights = probe.group_bootstrap_weights(ds.groups, n_boot, seed=BOOT_SEED)
    main_codes = judge.core_main_codes(ds)
    main_idx = [ALL_CODES.index(c) for c in main_codes]
    pred_dir = judge.OUT / "pred"
    result = {"n_images": len(ds.image_ids), "n_core": int(ds.core.sum()),
              "n_groups": len(set(ds.groups.tolist())), "n_boot": int(n_boot), "boot_seed": BOOT_SEED,
              "multi_code_photos": int((ds.y.sum(1) >= 2).sum()),
              "multi_code_core": int((ds.y[ds.core].sum(1) >= 2).sum()),
              "core_main_codes": main_codes, "epoch": EPOCH, "candidates": {}}
    inputs = {"B_thr": (prob_b, pred_dir / f"B_thr_e{EPOCH}__all.jsonl"),
              "ABc": (judge.percode_logit(prob_a, prob_b), pred_dir / f"ABc_logit_e{EPOCH}__all.jsonl")}
    preds_s = {}
    for name, (prob, stored_path) in inputs.items():
        stored = load_pred_file(ds, stored_path) if stored_path.is_file() else None
        result["candidates"][name], preds_s[name] = analyse(ds, prob, fold, weights, main_idx, stored)
        result["candidates"][name]["checked_against_stored"] = stored is not None
        point = result["candidates"][name]["cells"]["S"]["strict"]
        if abs(point["core_main"]["score"] - judge.core_main_score(ds, preds_s[name])) > 1e-3:
            raise AssertionError("core_main score differs from kw.expb_judge.core_main_score")
    # reference: the shipped v1b (header forced with the strict fold thresholds); S row only, nothing tuned
    thr_s_b = probe.nested_thresholds(prob_b, ds.y, fold)
    forced, gaps, n_capped = load_forced(ds, fold, thr_s_b)
    ones = np.ones((1, len(ds.image_ids)))
    fpoint = {m: {s: round(float(v[0]), 3) for s, v in scores(ds, forced, m, ones, main_idx).items()}
              for m in ("strict", "lenient")}
    fboot = {m: scores(ds, forced, m, weights, main_idx)["all"] for m in ("strict", "lenient")}
    low, high = probe.interval(fboot["lenient"] - fboot["strict"])
    result["forced_v1b_reference"] = {
        "cells_S": fpoint, "lenient_gain_all": [round(fpoint["lenient"]["all"] - fpoint["strict"]["all"], 3),
                                                round(low, 3), round(high, 3)],
        "photos_capped_to_3": n_capped, "n_predicted": int(forced.sum()),
        "photos_differing_from_offline_S": int((forced != preds_s["B_thr"]).any(1).sum()),
        "max_abs_gap_stored_forcing_thresholds_vs_nested_S": gaps}
    # sanity against the verification memo of 01_리서치/24
    sanity = {}
    for name, ref in (("B_thr", MEMO["B_thr"]), ("ABc", MEMO["ABc"])):
        c = result["candidates"][name]["cells"]["S"]
        gain = c["lenient"]["all"]["score"] - c["strict"]["all"]["score"]
        sanity[name] = {"strict": c["strict"]["all"]["score"], "lenient": c["lenient"]["all"]["score"],
                        "gain": round(gain, 3), "memo_strict": ref["strict"], "memo_gain": ref["gain"],
                        "memo_lenient": round(ref["strict"] + ref["gain"], 2),
                        "within_0.05": bool(abs(gain - ref["gain"]) <= 0.05)}
    f = result["forced_v1b_reference"]
    sanity["forced_v1b"] = {"strict": f["cells_S"]["strict"]["all"], "gain": f["lenient_gain_all"][0],
                            "memo_strict": MEMO["forced_v1b"]["strict"], "memo_gain": MEMO["forced_v1b"]["gain"]}
    result["sanity"] = sanity
    result["seconds_total"] = round(time.perf_counter() - t_start, 2)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(report(result), encoding="utf-8")
    return result


# ----------------------------------------------------------------------------- report

NAMES = {"B_thr": "B+임계값 (에폭 3, 강제 없이 기록한 확률)", "ABc": "코드별 융합 ABc (화재·화학·감전은 B만)"}
SCOPE_KO = {"all": "전체", "core": "S·stage", "core_main": "S·stage 주요 코드"}


def report(r):
    lines = ["# Q18 임계값 민감도 (rev.94 다중 정답 규칙)\n",
             (f"사진 {r['n_images']}장(S·stage {r['n_core']}장), 여러 코드 사진 {r['multi_code_photos']}장"
              f"(S·stage {r['multi_code_core']}장), 묶음 {r['n_groups']}개, 부트스트랩 {r['n_boot']}회. "
              f"S·stage 주요 코드: {', '.join(r['core_main_codes'])}. 실행 {r['seconds_total']:.0f}초.\n"),
             ("너그러운 채점은 24번 문서 검증 메모의 방식이다. 여러 코드 사진은 정답과 예측이 겹치면 겹친 코드만 정답으로, "
              "겹치지 않으면 공식 순서의 첫 코드 하나만 정답으로 본다. S는 지금의 중첩 임계값(엄격 채점으로 고름), "
              "L은 같은 중첩 방식으로 너그러운 채점의 매크로 F1을 코드별 좌표 상승으로 최대화한 임계값이다. "
              "점수는 major8 ×70, 강제 없이 기록한 확률로 낸 판정이다.\n"), "## 결론\n"]
    for name, c in r["candidates"].items():
        v, lo = c["verdict"], c["losses"]
        lines.append(f"- {NAMES[name]}: L의 엄격 손실 {v['loss_L_in_strict']:+.2f}, S의 너그러운 손실 "
                     f"{v['loss_S_in_lenient']:+.2f}(전체 사진) → **{'L로 바꿈' if v['decision'] == 'switch_to_L' else '지금 임계값 유지'}**. "
                     f"S·stage 주요 코드만 보면 L의 엄격 손실 {lo['strict']['core_main']['loss_of_other']:+.2f}, "
                     f"S의 너그러운 손실 {lo['lenient']['core_main']['loss_of_other']:+.2f}"
                     f"({lo['lenient']['core_main']['low']:+.2f}~{lo['lenient']['core_main']['high']:+.2f}).")
    lines.append("- 규칙은 전체 사진 점수로 읽었다. 규정의 다른 조합이 정말 정답의 부분집합인지, 몇 장인지 모르므로 "
                 "너그러운 쪽은 상한 가정이다.\n")
    for name, c in r["candidates"].items():
        lines.append(f"## {NAMES[name]}\n")
        lines.append("| 임계값 | 엄격 전체 | 엄격 S·stage | 엄격 주요 | 너그러움 전체 | 너그러움 S·stage | 너그러움 주요 | 예측 코드 수 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for row in ("S", "L"):
            cell = c["cells"][row]
            vals = " | ".join(f"{cell[m][s]['score']:.2f}" for m in ("strict", "lenient") for s in SCOPES)
            lines.append(f"| {row} | {vals} | {c['n_predicted'][row]} |")
        lo = c["losses"]
        lines.append("")
        for column, ko in (("strict", "엄격 채점"), ("lenient", "너그러운 채점")):
            x = lo[column]
            parts = [f"{SCOPE_KO[s]} {x[s]['loss_of_other']:+.2f} ({x[s]['low']:+.2f}~{x[s]['high']:+.2f})" for s in SCOPES]
            subject = {"S": "S가", "L": "L이"}[x["other"]]
            lines.append(f"- {ko}에서 {subject} {x['native']}보다 잃는 점수: " + ", ".join(parts))
        v = c["verdict"]
        lines.append(f"- 6절 판정: L의 엄격 손실 {v['loss_L_in_strict']:+.2f}, S의 너그러운 손실 {v['loss_S_in_lenient']:+.2f} → "
                     f"**{'L로 바꿈' if v['decision'] == 'switch_to_L' else '지금 임계값 유지'}** ({v['rule']})")
        lines.append(f"- 판정이 바뀐 사진 {c['photos_changed']}장\n")
        lines.append("| 코드 | S(전체 fold 평균) | L | Δ로짓 | Δ확률 | fold별 중첩 Δ로짓 | 예측 수 S → L |")
        lines.append("|---|---|---|---|---|---|---|")
        for code, p in c["per_code"].items():
            lines.append(f"| {code} | {p['ship_S']:.3f} | {p['ship_L']:.3f} | {p['ship_dlogit']:+.2f} | {p['ship_dprob']:+.3f} | "
                         f"{' / '.join(f'{d:+.2f}' for d in p['nested_dlogit'])} | {p['n_pred_S']} → {p['n_pred_L']} |")
        moves = sum(len(log["moves"]) for log in c["ascent"].values())
        conv = all(log["converged"] for log in c["ascent"].values())
        cap_moves = sum(len(log["moves"]) for log in c["ascent_strict_with_cap"].values())
        sc = c["cells"]["Sc"]
        lines.append("\n좌표 상승: fold별 시작 → 끝(너그러운 점수) "
                     + ", ".join(f"{k} {log['start']:.2f} → {log['end']:.2f} ({log['passes']}회)" for k, log in c["ascent"].items())
                     + f". 움직임 {moves}번, {'모두 수렴' if conv else '5회 안에 수렴 못 한 fold 있음'}. "
                     f"대조로 같은 상승을 엄격 채점(3개 상한 포함)으로 돌린 Sc는 움직임 {cap_moves}번, "
                     f"엄격 {sc['strict']['all']['score']:.2f} / 너그러움 {sc['lenient']['all']['score']:.2f}"
                     f"(예측 {c['n_predicted']['Sc']}개). L과 S의 차이 일부는 3개 상한을 목적에 넣은 몫이다.\n")
    f = r["forced_v1b_reference"]
    lines.append("## 참고: 실제로 낸 v1b(머리줄 강제, S 임계값)\n")
    lines.append(f"엄격 {f['cells_S']['strict']['all']:.2f} / S·stage {f['cells_S']['strict']['core']:.2f} / 주요 "
                 f"{f['cells_S']['strict']['core_main']:.2f}, 너그러움 {f['cells_S']['lenient']['all']:.2f} / "
                 f"{f['cells_S']['lenient']['core']:.2f} / {f['cells_S']['lenient']['core_main']:.2f}. "
                 f"전체 이득 {f['lenient_gain_all'][0]:+.2f} ({f['lenient_gain_all'][1]:+.2f}~{f['lenient_gain_all'][2]:+.2f}). "
                 f"L 줄은 강제 기록으로 만들 수 없어 내지 않는다(강제 뒤 확률은 앞 판정에 따라 바뀜).\n")
    lines.append("## 검산\n")
    for name, s in r["sanity"].items():
        lines.append(f"- {name}: 엄격 {s['strict']:.2f} → 너그러움 이득 {s['gain']:+.2f} (메모 {s['memo_strict']:.2f}, "
                     f"{s['memo_gain']:+.2f})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args(argv)
    r = run(args.out, args.n_boot)
    print(report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
