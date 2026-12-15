"""실험 C (Q14) verdict: classification-only candidates, alone and fused with B, under gate A.

    .venv/bin/python -m kw.expc.judge                       # cached C features -> data/expc/judge/
    .venv/bin/python -m kw.expc.judge --oof S512_head=data/expc/runs/S512_head_mac/oof.npz   # path as given, from the cwd
    .venv/bin/python -m kw.expc.judge --no-log --n-boot 200 # a quick look

Dev-only (not shipped). Everything is out-of-fold on the shared 3-fold split (splits/folds_v1_k3_seed42.json),
1,045 photos of data/val, nested thresholds (fold k scored with thresholds from the other folds), at most 3
codes per photo, paired group bootstrap on splits/groups_v1.csv with the resampling seed of kw.expb_judge,
so every interval here is paired with the ones in data/expb/judge/.

Comparators (recomputed, and checked against data/expb/judge/results.json):
  v1b_forced the shipped v1b as it runs: B epoch 3 with the header forced by each fold's nested thresholds
             (data/expb/runs/expB_v1h_v1c_f{k}/val_e3_forced47/raw.jsonl, Y lines; more than 3 cut to 3 by
             P(Y) / threshold, the runner rule). Plan section 4 (11/28 19시): comparisons use the conditions that
             are actually submitted, so this is the comparator that decides; the rows against B_thr and
             ABc_logit (offline against offline) are preliminary. The candidates here are offline records; a
             header-forced run of a fused candidate needs the GPU (as Q16 does for ABc).
  A          실험 A probe on the Qwen tower (lastmean+mergermean)
  B_thr      B epoch 3 P(Y) with nested thresholds, offline (the v1b thresholds, without forcing)
  ABc_logit  Q15: fire, chemical, electrical from B alone; the other codes sigmoid(mean of A and B log-odds)

Candidates (C = a classification-only model):
  <C>            C alone, nested thresholds
  <C>+B_q15      the Q15 rule with C in place of A
  <C>+B_rule     B alone also for the codes where C's own S·stage F1 is more than 0.15 below its overall F1
                 (plan section 4); only listed when that set differs from the Q15 set
  A+<C>+B_q15    three-way log-odds mean on the non-B-only codes (secondary)
C comes from the cached frozen features of kw.expa.embed (linear probe of kw.expa.probe, primary feature
fixed before any C score was seen) or from an OOF file written by kw.expc.train_cls (--oof name=path).

Gate A (plan section 4) against v1b_forced (decisive), B_thr and ABc_logit (preliminary): overall major8
delta >= 1.5 with the 95% lower bound > 0, and the "S·stage 주요 코드" score (codes with >= 20 S·stage
positives) not more than 1.0 worse. It never looks at Public scores.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from kw import expb_judge as bj
from kw.expa import embed, probe
from kw.expa import run as expa
from kw.paths import DATA
from kw.rt.codes import MAJOR_CODES
from kw.rt.header import RATIO_FLOOR

OUT = DATA / "expc" / "judge"
EPOCH_B = 3
N_BOOT = bj.N_BOOT
RULE4_GAP = 0.15                     # plan section 4: S·stage F1 more than 0.15 below the overall F1
FORCED_TAG = "forced47"              # header-only forced runs of the shipped v1b (plan Q3 check, 11/28)
FORCED_V1B_MEMO = 44.63              # plan section 9, Q3 check row: forced v1b major8 on the 1,045 photos
BASES = ("v1b_forced", "B_thr", "ABc_logit")   # gate A comparators; the first one decides
# encoder -> (primary feature, secondary features). The primary was fixed before any C score existed: on the
# rebuilt splits of 실험 A the pooled (MAP head) output was SigLIP 2's best single feature at NaFlex 576 and
# 1024 and within 1 point of the best at 384. ConvNeXt V2's primary is the multi-scale average (the point of
# candidate 2); its weights are blocked (licence), see kw.expa.embed.
CANDIDATE_FEATURES = {
    "siglip2-so400m-512": ("pooled", ("patchmean", "mid18mean", "pooled+patchmean")),
    "convnextv2-large-512": ("ms234", ("gap4",)),
    "convnextv2-large-384": ("ms234", ("gap4",)),
}
SHORT = {"siglip2-so400m-512": "S512", "convnextv2-large-512": "CNX512", "convnextv2-large-384": "CNX384"}


# ----------------------------------------------------------------------------- fusion

def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def percode_mean_logit(probs, prob_b, b_only):
    """Codes in `b_only` keep B's probability; the others get sigmoid(mean of the log-odds of `probs`).
    With probs = [A, B] and the Q15 set this is kw.expb_judge.percode_logit."""
    fused = 1.0 / (1.0 + np.exp(-np.mean([_logit(p) for p in probs], axis=0)))
    keep_b = np.array([c in b_only for c in MAJOR_CODES])
    return np.where(keep_b, np.asarray(prob_b, dtype=np.float64), fused)


def rule4_codes(variant):
    """Plan section 4 applied to a classifier's own table: codes whose S·stage F1 is more than 0.15 below the
    overall F1 (a code without an S·stage F1 counts as 0 there)."""
    out = []
    for code in MAJOR_CODES:
        overall = (variant["all"]["codes"].get(code) or {}).get("f1")
        core = (variant["core"]["codes"].get(code) or {}).get("f1")
        if overall is not None and overall - (core or 0.0) > RULE4_GAP + 1e-12:
            out.append(code)
    return out


def ordered(codes):
    return [c for c in MAJOR_CODES if c in set(codes)]


# ----------------------------------------------------------------------------- inputs

def load_oof(ds, path):
    """OOF probabilities of an external run (kw.expc.train_cls or kw.expa format), rows in ds order."""
    z = np.load(path, allow_pickle=False)
    if [str(c) for c in z["codes"]] != list(MAJOR_CODES):
        raise ValueError(f"{path}: codes differ from MAJOR_CODES")
    order = {str(i): k for k, i in enumerate(z["image_ids"].tolist())}
    if set(order) != set(ds.image_ids):
        raise ValueError(f"{path}: photos differ from data/val ({len(order)} listed)")
    index = np.array([order[i] for i in ds.image_ids])
    if not np.array_equal(np.asarray(z["fold"])[index], ds.folds["k3"]):
        raise ValueError(f"{path}: fold assignment differs from splits/folds_v1_k3_seed42.json")
    prob = np.asarray(z["prob"], dtype=np.float64)[index]
    if not np.isfinite(prob).all():
        raise ValueError(f"{path}: non-finite probabilities")
    return prob


def load_forced_v1b(ds, fold, thr_b, runs=bj.RUNS, epoch=EPOCH_B, tag=FORCED_TAG):
    """(pred (n, 8) bool, notes) of the shipped v1b: the Y lines of the header-forced records of each fold.
    `thr_b` are B's nested thresholds (thr_b[i] scores the i-th fold in sorted order), the ones the forced
    runs used; more than 3 Y are cut to 3 by P(Y) / max(threshold, RATIO_FLOOR) (kw.rt.header). Where a
    fold kept its summary.json, the largest gap between its stored thresholds and thr_b is reported."""
    row = {i: n for n, i in enumerate(ds.image_ids)}
    pred = np.zeros((len(ds.image_ids), len(MAJOR_CODES)), dtype=bool)
    folds = sorted(set(np.asarray(fold).tolist()))
    seen, notes = set(), {"threshold_gap": {}, "n_capped_to_3": 0, "files": {}}
    for index, k in enumerate(folds):
        base = Path(runs) / bj.RUN_NAME.format(fold=k) / f"val_e{epoch}_{tag}"
        thr = dict(zip(MAJOR_CODES, np.asarray(thr_b)[index]))
        summary = base / "summary.json"
        if summary.is_file():
            stored = json.loads(summary.read_text(encoding="utf-8"))["config"]["header_thresholds_effective"]
            notes["threshold_gap"][f"f{k}"] = float(max(abs(stored[c] - thr[c]) for c in MAJOR_CODES))
        records = bj._jsonl(base / "raw.jsonl")
        notes["files"][f"f{k}"] = {"raw": str(base / "raw.jsonl"), "n": len(records)}
        for r in records:
            i = row[r["image_id"]]
            if fold[i] != k or r["image_id"] in seen:
                raise ValueError(f"{base}: {r['image_id']} is in fold {fold[i]} or listed twice")
            ys = []
            for text_line in r["text"].splitlines():
                code, _, value = text_line.partition(":")
                if code.strip() in MAJOR_CODES and value.strip() == "Y":
                    ys.append(code.strip())
            if len(ys) > probe.MAX_CODES:
                notes["n_capped_to_3"] += 1
                ys = sorted(ys, key=lambda c: -r["header_probs"][c] / max(thr[c], RATIO_FLOOR))[:probe.MAX_CODES]
            seen.add(r["image_id"])
            pred[i] = [c in ys for c in MAJOR_CODES]
    if seen != set(ds.image_ids):
        raise ValueError(f"forced records cover {len(seen)} of {len(ds.image_ids)} photos")
    return pred, notes


def reference_scores(path=bj.OUT / "results.json"):
    if not Path(path).is_file():
        return None
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: r["variants"][key]["all"]["major8"] for name, key in
            (("A", "A"), ("B_thr", f"B_thr_e{EPOCH_B}"), ("ABc_logit", f"ABc_logit_e{EPOCH_B}"))
            if key in r.get("variants", {})}


# ----------------------------------------------------------------------------- main

def judge(oof=(), out_dir=OUT, n_boot=N_BOOT, jobs=8, log_runs=True, say=print):
    out_dir = Path(out_dir)
    ds = expa.load_dataset()
    fold = ds.folds["k3"]
    weights = probe.group_bootstrap_weights(ds.groups, n_boot)
    result = {"n_images": len(ds.image_ids), "n_core": int(ds.core.sum()), "n_groups": int(len(set(ds.groups.tolist()))),
              "n_boot": int(weights.shape[0]), "epoch_b": EPOCH_B, "b_only_q15": list(bj.B_ONLY_CODES),
              "core_main_codes": bj.core_main_codes(ds), "positives": {c: int(ds.y[:, j].sum()) for j, c in enumerate(MAJOR_CODES)},
              "positives_core": {c: int(ds.y[ds.core, j].sum()) for j, c in enumerate(MAJOR_CODES)},
              "val_digest": expa.val_digest(), "variants": {}, "intervals": {}, "differences": {}, "candidates": {},
              "probe_features": {}, "skipped": {}, "gate": {}}

    # comparators
    prob_a, pred_a_saved = bj.load_a(ds, fold)
    pred_a, _ = bj.nested_pred(prob_a, ds.y, fold)
    if not np.array_equal(pred_a, pred_a_saved):
        raise AssertionError("A's nested prediction differs from the one saved by kw.expa.run")
    prob_b, _, notes = bj.load_b(ds, fold, (0, 1, 2), EPOCH_B)
    if notes["missing_header_probs"]:
        raise ValueError(f"B: {len(notes['missing_header_probs'])} photos without header_probs")
    abc = percode_mean_logit([prob_a, prob_b], prob_b, bj.B_ONLY_CODES)
    if not np.allclose(abc, bj.percode_logit(prob_a, prob_b), rtol=0, atol=1e-12):
        raise AssertionError("percode_mean_logit differs from kw.expb_judge.percode_logit")
    pred_b, thr_b = bj.nested_pred(prob_b, ds.y, fold)
    pred_forced, result["forced_v1b"] = load_forced_v1b(ds, fold, thr_b)
    result["forced_v1b"]["photos_differing_from_B_thr"] = int((pred_forced != pred_b).any(1).sum())
    preds = {"v1b_forced": pred_forced, "A": pred_a, "B_thr": pred_b, "ABc_logit": bj.nested_pred(abc, ds.y, fold)[0]}
    probs = {"A": prob_a, "B": prob_b}
    kinds = {"v1b_forced": "comparator (shipped, header forced)", "A": "comparator", "B_thr": "comparator (offline)",
             "ABc_logit": "comparator (offline)"}

    # C from cached frozen features: linear probe through the 실험 A pipeline
    candidates = []
    for encoder, (primary, secondary) in CANDIDATE_FEATURES.items():
        spec = embed.SPECS[encoder]
        if spec.blocked:
            result["skipped"][encoder] = "blocked: " + spec.blocked
            continue
        for feature in (primary,) + tuple(secondary):
            try:
                run_result, state = expa.probe_run(ds, ((encoder, feature),), "k3", fold, out_dir, jobs, log_runs)
            except FileNotFoundError:
                result["skipped"][f"{encoder}:{feature}"] = "no cached embedding (python -m kw.expa.embed run ...)"
                continue
            name = f"{SHORT[encoder]}_{feature.replace('+', '_')}_lin"
            result["probe_features"][name] = {
                "encoder": encoder, "feature": feature, "primary": feature == primary, "dim": run_result["dim"],
                "all": run_result["nested"]["all"]["major8_score"], "core": run_result["nested"]["core"]["major8_score"],
                "optimistic_all": run_result["optimistic_same_data"]["all"]["major8_score"],
                "chosen": run_result["chosen"], "ranking": run_result["ranking"],
                "not_converged": run_result["not_converged"]}
            say(f"probe {name:<28} major8 {run_result['nested']['all']['major8_score']:6.2f}  "
                f"S·stage {run_result['nested']['core']['major8_score']:6.2f}  ({state['fit_sec']:.0f}s)")
            if feature == primary:
                candidates.append((name, state["prob"], f"linear probe on {encoder}:{feature} (frozen)"))
            else:
                preds[name] = state["pred"]
                kinds[name] = "secondary feature (C alone)"
    for name, path in oof:
        candidates.append((name, load_oof(ds, path), f"OOF file {path}"))

    for name, prob_c, origin in candidates:
        probs[name] = prob_c
        preds[name] = bj.nested_pred(prob_c, ds.y, fold)[0]
        kinds[name] = "C alone"
        alone = bj.score_variant(ds, preds[name], out_dir, name)
        own = rule4_codes(alone)
        b_rule = ordered(set(bj.B_ONLY_CODES) | set(own))
        result["candidates"][name] = {"origin": origin, "rule4_codes": own, "b_only_rule": b_rule,
                                      "rule4_table": {c: {"all": (alone["all"]["codes"].get(c) or {}).get("f1"),
                                                          "core": (alone["core"]["codes"].get(c) or {}).get("f1")}
                                                      for c in MAJOR_CODES}}
        preds[f"{name}+B_q15"] = bj.nested_pred(percode_mean_logit([prob_c, prob_b], prob_b, bj.B_ONLY_CODES), ds.y, fold)[0]
        kinds[f"{name}+B_q15"] = "C fused with B (Q15 rule)"
        if set(b_rule) != set(bj.B_ONLY_CODES):
            preds[f"{name}+B_rule"] = bj.nested_pred(percode_mean_logit([prob_c, prob_b], prob_b, b_rule), ds.y, fold)[0]
            kinds[f"{name}+B_rule"] = "C fused with B (Q15 set + C's own section-4 codes)"
        preds[f"A+{name}+B_q15"] = bj.nested_pred(
            percode_mean_logit([prob_a, prob_c, prob_b], prob_b, bj.B_ONLY_CODES), ds.y, fold)[0]
        kinds[f"A+{name}+B_q15"] = "three-way, secondary"

    for name, pred in preds.items():
        result["variants"][name] = bj.score_variant(ds, pred, out_dir, name.replace("+", "_plus_"))
        result["variants"][name]["kind"] = kinds[name]
        result["intervals"][name] = bj.intervals(ds, pred, weights)
    ref = reference_scores()
    result["reference_check"] = {}
    if ref:
        for name, value in ref.items():
            got = result["variants"][name]["all"]["major8"]
            result["reference_check"][name] = {"expb_judge": value, "here": got}
            if abs(got - value) > 1e-3:
                raise AssertionError(f"{name}: {got} here, {value} in data/expb/judge/results.json")
    got = result["variants"]["v1b_forced"]["all"]["major8"]
    result["reference_check"]["v1b_forced"] = {"plan": FORCED_V1B_MEMO, "here": got}
    if abs(got - FORCED_V1B_MEMO) > 0.006:
        raise AssertionError(f"v1b_forced: {got} here, {FORCED_V1B_MEMO} in the plan (Q3 check)")
    point = {name: {scope: {m: v[scope][m] for m in ("major8", "rule")} for scope in ("all", "core")}
             for name, v in result["variants"].items()}

    def diff(a, b):
        d = bj.difference(ds, preds[a], preds[b], weights, point[a], point[b])
        result["differences"][f"{a} - {b}"] = d
        return d

    diff("ABc_logit", "B_thr")
    diff("ABc_logit", "v1b_forced")
    diff("v1b_forced", "B_thr")
    for name in result["candidates"]:
        diff(name, "A")
        for variant in (name, f"{name}+B_q15", f"{name}+B_rule", f"A+{name}+B_q15"):
            if variant not in preds:
                continue
            for base in BASES:
                d = diff(variant, base)
                ok_all = d["all"]["adopt"]
                ok_core = d["core_main"]["delta"] >= -bj.CORE_TOLERANCE
                result["gate"][f"{variant} vs {base}"] = {
                    "all": d["all"]["major8"], "core_main": d["core_main"], "core": d["core"]["major8"],
                    "adopt": bool(ok_all and ok_core), "decisive": base == BASES[0],
                    "why": ("전체 1.5점 이상·하한 0 초과" if ok_all else "전체 기준 미달") + " · " +
                           ("S·stage 주요 코드 1.0점 넘게 나빠지지 않음" if ok_core else "S·stage 주요 코드 1.0점 넘게 나빠짐")}
    for name in [n for n in result["probe_features"] if n in preds]:
        diff(name, "A")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(report(result), encoding="utf-8")
    np.savez(out_dir / "oof_inputs.npz", image_ids=np.array(ds.image_ids), fold=fold, codes=np.array(MAJOR_CODES),
             **{f"prob_{k.replace('+', '_plus_')}": v for k, v in probs.items()})
    if log_runs:
        from kw import explog
        explog.append(
            experiment="expC_judge", seed=expa.SEED, split="k3", duration_sec=None,
            config={"candidates": {k: v["origin"] for k, v in result["candidates"].items()}, "epoch_b": EPOCH_B,
                    "b_only_q15": list(bj.B_ONLY_CODES), "n_boot": result["n_boot"], "val_digest": result["val_digest"],
                    "skipped": result["skipped"], "decisive_comparator": BASES[0],
                    "forced_v1b_files": result["forced_v1b"]["files"]},
            scores={"headline": {k: v["all"]["major8"] for k, v in result["variants"].items()},
                    "core": {k: v["core"]["major8"] for k, v in result["variants"].items()},
                    "core_main": {k: v["core_main"]["score"] for k, v in result["variants"].items()},
                    "gate": {k: v["adopt"] for k, v in result["gate"].items()}},
            notes="실험 C (Q14): 분류 전용 후보 단독·B 융합을 관문 A로 판정 (공용 3-fold, 중첩 임계값, 묶음 부트스트랩)")
    return result


# ----------------------------------------------------------------------------- report

def _f(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def report(r):
    lines = [f"# 실험 C 판정 (Q14)\n",
             f"사진 {r['n_images']}장 (S·stage {r['n_core']}장) · 묶음 {r['n_groups']}개 · 부트스트랩 {r['n_boot']}회 · "
             f"B 에폭 {r['epoch_b']} · S·stage 주요 코드: {', '.join(r['core_main_codes'])}\n"]
    if r["skipped"]:
        lines.append("## 돌리지 않은 것\n")
        lines += [f"- {k}: {v}" for k, v in r["skipped"].items()]
        lines.append("")
    if r.get("reference_check"):
        lines.append("비교 기준 재계산 확인(data/expb/judge/results.json, v1b_forced는 운영계획 Q3 확인 줄과 같음): " + ", ".join(
            f"{k} {v['here']:.2f}" for k, v in r["reference_check"].items()) + "\n")
    f = r.get("forced_v1b")
    if f:
        files = ", ".join("%s %d장" % (k, v["n"]) for k, v in f["files"].items())
        gaps = ", ".join("%s %.1e" % (k, v) for k, v in f["threshold_gap"].items()) or "기록 없음"
        lines.append(f"v1b_forced: 머리줄 강제 기록({files}), 4개 이상 Y를 3개로 줄인 사진 {f['n_capped_to_3']}장, "
                     f"B_thr와 판정이 다른 사진 {f['photos_differing_from_B_thr']}장, "
                     f"저장된 임계값과의 최대 차 {gaps}\n")
    lines.append("## 점수 (중첩 임계값, major8 ×70)\n")
    lines.append("| 후보 | 종류 | 전체 | 95% 구간 | S·stage | 95% 구간 | S·stage 주요 코드 | 낙하·비래 S·stage F1 | 예측 코드 수 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, v in r["variants"].items():
        ia, ic = r["intervals"][name]["all"]["major8"], r["intervals"][name]["core"]["major8"]
        sbl = (v["core"]["codes"].get("struck_by_lifting") or {}).get("f1")
        lines.append(f"| {name} | {v['kind']} | {_f(v['all']['major8'])} | {_f(ia['low'])}~{_f(ia['high'])} | "
                     f"{_f(v['core']['major8'])} | {_f(ic['low'])}~{_f(ic['high'])} | {_f(v['core_main']['score'])} | "
                     f"{_f(sbl)} | {v['n_predicted_codes']} |")
    if r["probe_features"]:
        lines.append("\n## 선형 분류기 특징별 (C 단독)\n")
        lines.append("| 이름 | 특징 | 주 특징 | 차원 | 전체 | S·stage | 같은 데이터 임계값(낙관) |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, p in r["probe_features"].items():
            lines.append(f"| {name} | {p['feature']} | {'예' if p['primary'] else ''} | {p['dim']} | {_f(p['all'])} | "
                         f"{_f(p['core'])} | {_f(p['optimistic_all'])} |")
    lines.append("\n## 관문 A\n")
    lines.append(f"판정은 실제로 내는 v1b(머리줄 강제, {BASES[0]}) 대비 줄로 합니다(운영계획 4절, 11/28 19시). "
                 "B_thr·ABc_logit 대비 줄은 오프라인끼리 비교한 예비 판정입니다.\n")
    lines.append("| 비교 | 전체 Δ | 95% 구간 | S·stage Δ | S·stage 주요 코드 Δ | 95% 구간 | 판정 |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, g in r["gate"].items():
        a, m, c = g["all"], g["core_main"], g["core"]
        verdict = ("채택" if g["adopt"] else "채택 안 함") if g.get("decisive") else \
            ("예비: 넘음" if g["adopt"] else "예비: 못 넘음")
        lines.append(f"| {name} | {a['delta']:+.2f} | {a['low']:+.2f}~{a['high']:+.2f} | {c['delta']:+.2f} | "
                     f"{m['delta']:+.2f} | {m['low']:+.2f}~{m['high']:+.2f} | **{verdict}** ({g['why']}) |")
    lines.append("\n## 4절 규칙을 후보 자신에게 적용 (S·stage F1이 전체 F1보다 0.15 넘게 낮은 코드)\n")
    for name, c in r["candidates"].items():
        lines.append(f"- {name}: {', '.join(c['rule4_codes']) or '없음'} → B만으로 정하는 코드 {', '.join(c['b_only_rule'])}"
                     f" ({c['origin']})")
        lines.append("  - " + ", ".join(f"{code} {_f(t['all'])}→{_f(t['core'])}" for code, t in c["rule4_table"].items()))
    lines.append("\n## 짝 비교 전체 (앞 − 뒤, major8)\n")
    lines.append("| 비교 | 전체 Δ | 95% 구간 | 채택 기준 | S·stage Δ | 95% 구간 | S·stage 주요 코드 Δ | 95% 구간 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, d in r["differences"].items():
        a, c = d["all"]["major8"], d["core"]["major8"]
        lines.append(f"| {name} | {a['delta']:+.2f} | {a['low']:+.2f}~{a['high']:+.2f} | {'넘음' if d['all']['adopt'] else '못 넘음'} | "
                     f"{c['delta']:+.2f} | {c['low']:+.2f}~{c['high']:+.2f} | {d['core_main']['delta']:+.2f} | "
                     f"{d['core_main']['low']:+.2f}~{d['core_main']['high']:+.2f} |")
    lines.append("\n## 코드별 표\n")
    for name, var in r["variants"].items():
        lines.append(f"### {name}\n")
        lines.append("| 코드 | 정답 | 예측 | TP | FP | FN | F1 | S·stage 정답 | S·stage 예측 | S·stage TP | S·stage F1 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for code in MAJOR_CODES:
            row = var["all"]["codes"].get(code)
            core = var["core"]["codes"].get(code) or {}
            if row:
                lines.append(f"| {code} | {row['support']} | {row['predicted']} | {row['tp']} | {row['fp']} | {row['fn']} | "
                             f"{_f(row['f1'])} | {core.get('support', '—')} | {core.get('predicted', '—')} | "
                             f"{core.get('tp', '—')} | {_f(core.get('f1'))} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--oof", nargs="*", default=[], metavar="NAME=PATH",
                   help="kw.expc.train_cls 가 쓴 OOF 파일을 후보로 더한다")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--no-log", action="store_true", help="실험 기록(experiments/log.jsonl)을 남기지 않는다")
    args = p.parse_args(argv)
    oof = []
    for item in args.oof:
        name, _, path = item.partition("=")
        if not name or not path:
            p.error(f"--oof 는 NAME=PATH 형식입니다: {item!r}")
        oof.append((name, Path(path)))
    r = judge(oof, args.out, args.n_boot, args.jobs, not args.no_log, say=lambda t: print(t, file=sys.stderr, flush=True))
    print(report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
