"""실험 A, step 3: the tables of docs/실험A_결과.md, rebuilt from data/expa/<name>/results.json.

    .venv/bin/python -m kw.expa.report                 # prints markdown, also writes data/expa/main/tables.md
    .venv/bin/python -m kw.expa.report --name main

Dev-only (not shipped). Only numbers and sample ids are printed; no label text and no pixels.
"""

import argparse
import json
import sys

from kw.expa.run import EXPA_DIR, MINORITY_CODES
from kw.rt.codes import MAJOR_CODES

SHORT = {"fall_height": "fall", "slip_trip": "slip", "caught_in_machine": "caught", "struck_by_lifting": "struck",
         "electrical_energy": "elec", "fire_explosion": "fire", "chemical_exposure": "chem", "other": "other"}
ID_LIMIT = 12


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _f(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def _ci(block):
    return f"{block['low']:.1f}~{block['high']:.1f}"


def embeddings_table(r, sources=None):
    rows = []
    for key, m in r["embeddings"].items():
        if sources and m["source"] not in sources:
            continue
        dims = ", ".join(f"{name} {dim}" for name, dim in sorted(m["features"].items()))
        rows.append([key, m["revision"][:8], m["preproc_tag"], m["n_images"], dims, m["tokens_mean"],
                     f"{m['device']} {m['dtype']}", m["load_sec"], m["embed_sec"], m["sec_per_image"],
                     m["peak_rss_gib"], m["accel_mem_peak_gib"]])
    return _table(["인코더/입력", "리비전", "전처리", "사진", "특징(차원)", "평균 토큰", "장치", "로드 초", "추출 초",
                   "장당 초", "최대 RSS GiB", "가속기 메모리 GiB"], rows)


def k3_table(r):
    rows = []
    for run in r["runs"]:
        name = run["name"]
        boot = r["bootstrap"][name]
        mark = " **(best)**" if name == r["selection"]["best"] else (" (기준)" if name == r["selection"]["reference"] else "")
        rows.append([
            name + mark, run["dim"],
            _f(run["nested"]["all"]["major8_score"]), _ci(boot["all"]["major8_score"]),
            _f(run["nested"]["all"]["rule_score"]),
            _f(run["nested"]["core"]["major8_score"]), _ci(boot["core"]["major8_score"]),
            _f(run["nested"]["core"]["rule_score"]),
            _f(run["nested_pooled"]["all"]["major8_score"]), _f(run["inner"]["all"]["major8_score"]),
            _f(run["optimistic_same_data"]["all"]["major8_score"]),
            _f(run["optimistic_same_data"]["all"]["major8_score"] - run["nested"]["all"]["major8_score"]),
        ])
    return _table(["인코더:특징", "차원", "major8 (전체)", "95% 구간", "규정 점수 (전체)", "major8 (S·stage)", "95% 구간",
                   "규정 점수 (S·stage)", "임계값 pooled", "임계값 내부CV", "낙관(같은 데이터)", "낙관 − 중첩"], rows)


def per_code_table(run, scope="all"):
    rows = []
    for j, code in enumerate(MAJOR_CODES):
        cell = run["nested"][scope]["per_code"].get(code)
        if cell is None:
            rows.append([code, 0, "-", "-", "-", "-", "-", "-", "-"])
            continue
        thresholds = " / ".join(f"{t:.2f}" for t in run["thresholds_nested"][code])
        rank = run["ranking"][code]
        rows.append([code, cell["support"], cell["tp"], cell["fp"], cell["fn"], _f(cell["f1"], 3), thresholds,
                     _f(rank["ap"], 3), _f(rank["auc"], 3)])
    return _table(["코드", "정답 수", "TP", "FP", "FN", "F1", "fold별 임계값", "AP(전체)", "AUC(전체)"], rows)


def f1_matrix(r):
    """One row per k3 variant, one column per code (nested thresholds, all photos)."""
    rows = []
    for run in r["runs"]:
        cells = [_f((run["nested"]["all"]["per_code"].get(code) or {}).get("f1"), 3) for code in MAJOR_CODES]
        rows.append([run["name"]] + cells)
    return _table(["인코더:특징"] + [SHORT[c] for c in MAJOR_CODES], rows)


def f1_matrix_core(r):
    rows = []
    for run in r["runs"]:
        cells = [_f((run["nested"]["core"]["per_code"].get(code) or {}).get("f1"), 3) for code in MAJOR_CODES]
        rows.append([run["name"]] + cells)
    return _table(["인코더:특징"] + [SHORT[c] for c in MAJOR_CODES], rows)


def differences_table(r, key="differences"):
    rows = []
    for name, d in (r.get(key) or {}).items():
        rows.append([name, _f(d["all"]["delta_major8"]), f"{d['all']['low']:.2f}~{d['all']['high']:.2f}",
                     "예" if d["all"]["adopt"] else "아니오",
                     _f(d["core"]["delta_major8"]), f"{d['core']['low']:.2f}~{d['core']['high']:.2f}",
                     "예" if d["core"]["adopt"] else "아니오"])
    return _table(["비교 (앞 − 뒤)", "Δ major8 (전체)", "95% 구간", "채택 기준 충족", "Δ major8 (S·stage)", "95% 구간",
                   "채택 기준 충족"], rows)


def stability_table(r):
    rows = []
    for name, k5 in r["k5"].items():
        k3 = next(run for run in r["runs"] if run["name"] == name)
        boot = r["bootstrap_k5"][name]
        rows.append([name, "k3 seed42 (공용)", _f(k3["nested"]["all"]["major8_score"]),
                     _f(k3["nested"]["core"]["major8_score"]), _f(k3["optimistic_same_data"]["all"]["major8_score"])])
        rows.append([name, "k5 seed42", f"{_f(k5['nested']['all']['major8_score'])} ({_ci(boot['all']['major8_score'])})",
                     f"{_f(k5['nested']['core']['major8_score'])} ({_ci(boot['core']['major8_score'])})",
                     _f(k5["optimistic_same_data"]["all"]["major8_score"])])
        for alt in r["alt_folds"].get(name, []):
            rows.append([name, f"k3 다른 배정 seed {alt['seed']}", _f(alt["all"]), _f(alt["core"]), _f(alt["optimistic_all"])])
    return _table(["인코더:특징", "분할", "major8 (전체)", "major8 (S·stage)", "낙관(같은 데이터)"], rows)


def delta_by_split(r):
    """best minus reference on every fold assignment that both were run on."""
    best, reference = r["selection"]["best"], r["selection"]["reference"]
    if best == reference:
        return "best 와 기준이 같은 특징이라 비교할 것이 없습니다."
    k3 = {run["name"]: run for run in r["runs"]}
    rows = [["k3 seed42 (공용)", _f(k3[best]["nested"]["all"]["major8_score"]), _f(k3[reference]["nested"]["all"]["major8_score"]),
             _f(k3[best]["nested"]["all"]["major8_score"] - k3[reference]["nested"]["all"]["major8_score"]),
             _f(k3[best]["nested"]["core"]["major8_score"] - k3[reference]["nested"]["core"]["major8_score"])],
            ["k5 seed42", _f(r["k5"][best]["nested"]["all"]["major8_score"]), _f(r["k5"][reference]["nested"]["all"]["major8_score"]),
             _f(r["k5"][best]["nested"]["all"]["major8_score"] - r["k5"][reference]["nested"]["all"]["major8_score"]),
             _f(r["k5"][best]["nested"]["core"]["major8_score"] - r["k5"][reference]["nested"]["core"]["major8_score"])]]
    for a, b in zip(r["alt_folds"].get(best, []), r["alt_folds"].get(reference, [])):
        rows.append([f"k3 다른 배정 seed {a['seed']}", _f(a["all"]), _f(b["all"]), _f(a["all"] - b["all"]), _f(a["core"] - b["core"])])
    deltas = [float(row[3]) for row in rows]
    rows.append(["평균", "", "", _f(sum(deltas) / len(deltas)), _f(sum(float(row[4]) for row in rows) / len(rows))])
    return _table(["분할", f"best ({best})", f"기준 ({reference})", "Δ major8 (전체)", "Δ major8 (S·stage)"], rows)


def fusion_table(r):
    labels = {"late_mean": "확률 평균 (보정 없음)", "late_platt": "Platt 보정 뒤 로그오즈 평균", "early": "특징 이어 붙이기"}
    rows = []
    for kind, label in labels.items():
        f = r["fusion"].get(kind)
        if not f:
            continue
        nested = f["nested"]
        rows.append([label, " + ".join(f["of"]), _f(nested["all"]["major8_score"]), _f(nested["core"]["major8_score"]),
                     f"{_f(f['vs_best']['all']['delta_major8'])} ({f['vs_best']['all']['low']:.2f}~{f['vs_best']['all']['high']:.2f})",
                     f"{_f(f['vs_reference']['all']['delta_major8'])} ({f['vs_reference']['all']['low']:.2f}~{f['vs_reference']['all']['high']:.2f})",
                     f"{_f(f['vs_reference']['core']['delta_major8'])} ({f['vs_reference']['core']['low']:.2f}~{f['vs_reference']['core']['high']:.2f})"])
    return _table(["방식", "대상", "major8 (전체)", "major8 (S·stage)", "best 대비 Δ (95%)", "기준 대비 Δ (95%)",
                   "기준 대비 Δ, S·stage (95%)"], rows)


def fusion_by_split_table(r):
    table = r["fusion"].get("late_mean_by_split")
    if not table:
        return "두 최종 후보의 결합을 다른 분할에서 재지 않았습니다."
    best, reference = r["selection"]["best"], r["selection"]["reference"]
    rows = []
    for row in table:
        vr, vb = row["vs_reference"]["all"], row["vs_best"]["all"]
        rows.append([row["split"], _f(row["fused"]["all"]), _f(row["single"][best]["all"]), _f(row["single"][reference]["all"]),
                     f"{_f(vr['delta_major8'])} ({vr['low']:.2f}~{vr['high']:.2f})", "예" if vr["adopt"] else "아니오",
                     f"{_f(vb['delta_major8'])} ({vb['low']:.2f}~{vb['high']:.2f})",
                     _f(row["fused"]["core"]), _f(row["vs_reference"]["core"]["delta_major8"])])
    n = len(table)
    rows.append(["평균", _f(sum(t["fused"]["all"] for t in table) / n), _f(sum(t["single"][best]["all"] for t in table) / n),
                 _f(sum(t["single"][reference]["all"] for t in table) / n),
                 _f(sum(t["vs_reference"]["all"]["delta_major8"] for t in table) / n), "",
                 _f(sum(t["vs_best"]["all"]["delta_major8"] for t in table) / n),
                 _f(sum(t["fused"]["core"] for t in table) / n),
                 _f(sum(t["vs_reference"]["core"]["delta_major8"] for t in table) / n)])
    return _table(["분할", "확률 평균", f"best 단독", "기준 단독", "기준 대비 Δ (95%)", "채택 기준 충족", "best 대비 Δ (95%)",
                   "확률 평균 (S·stage)", "기준 대비 Δ (S·stage)"], rows)


def family_tables(r):
    out = []
    rows = []
    for name, c in r["family_control"].items():
        recall = ", ".join(f"{fam} {val:.2f} (n={c['n_per_family'][fam]})" for fam, val in c["recall_per_family"].items())
        rows.append([name, _f(c["accuracy"], 3), _f(c["auc_supplementary_vs_core"], 4), _f(c["auc_add_vs_rest"], 4),
                     c["supplementary_called_core"], c["core_called_supplementary"], recall])
    out.append(_table(["인코더:특징", "계열 정확도", "AUC 보충 대 S·stage", "AUC ADD 대 나머지", "보충→S·stage 오분류",
                       "S·stage→보충 오분류", "계열별 재현율"], rows))
    base = r["family_only_baseline"]
    rows = [["계열만 보고 예측 (임베딩 없음)", _f(base["all"]["major8_score"]), _f(base["core"]["major8_score"])]
            + [_f(base["all"]["f1"][c], 3) for c in MAJOR_CODES]]
    for name in r["family_control"]:
        run = next(x for x in r["runs"] if x["name"] == name)
        rows.append([name, _f(run["nested"]["all"]["major8_score"]), _f(run["nested"]["core"]["major8_score"])]
                    + [_f((run["nested"]["all"]["per_code"].get(c) or {}).get("f1"), 3) for c in MAJOR_CODES])
    out.append(_table(["예측 방법", "major8 (전체)", "major8 (S·stage)"] + [SHORT[c] + " F1" for c in MAJOR_CODES], rows))
    for name, table in r["within_family"].items():
        rows = []
        for code in MINORITY_CODES:
            for block, v in table[code].items():
                rows.append([code, block, v["n"], v["pos"], _f(v["base_rate"], 3), _f(v["ap"], 3), _f(v["auc"], 3)])
        out.append(f"계열 안에서의 순위 성능: {name}\n\n" + _table(["코드", "범위", "사진", "양성", "양성 비율", "AP", "AUC"], rows))
    for name, table in r["family_breakdown"].items():
        rows = []
        for code in MINORITY_CODES:
            for fam, v in table[code].items():
                if v["support"] or v["fp"]:
                    rows.append([code, fam, v["photos"], v["support"], v["tp"], v["fn"], v["fp"]])
        out.append(f"소수 코드의 계열별 결과: {name}\n\n" + _table(["코드", "계열", "사진", "정답 수", "TP", "FN", "FP"], rows))
    return "\n\n".join(out)


def png_table(r):
    rows = []
    for name, p in r["png_vs_jpg"].items():
        rows.append([name, p["n"], p["photos_with_changed_codes"], f"{100 * p['share_changed']:.2f}%",
                     _f(p["prob_gap_mean"], 4), _f(p["prob_gap_p99"], 3), _f(p["prob_gap_max"], 3),
                     _f(p["standardised_cosine_median"], 4), _f(p["standardised_cosine_min"], 4),
                     _f(p["score_jpg"]["major8_score"]), _f(p["score_png_input"]["major8_score"])])
    return _table(["인코더:특징", "사진", "코드가 바뀐 사진", "비율", "확률 차 평균", "확률 차 99%", "확률 차 최대",
                   "표준화 코사인 중앙값", "최소", "major8 (JPG 입력)", "major8 (PNG 입력)"], rows)


def fpfn_table(run):
    rows = []
    for code in MAJOR_CODES:
        fp, fn = run["fp_sample_ids"].get(code, []), run["fn_sample_ids"].get(code, [])
        more_fp = f" 외 {len(fp) - ID_LIMIT}" if len(fp) > ID_LIMIT else ""
        more_fn = f" 외 {len(fn) - ID_LIMIT}" if len(fn) > ID_LIMIT else ""
        rows.append([code, len(fp), ", ".join(fp[:ID_LIMIT]) + more_fp, len(fn), ", ".join(fn[:ID_LIMIT]) + more_fn])
    return _table(["코드", "FP 수", "FP sample_id", "FN 수", "FN sample_id"], rows)


def exports_table(r):
    rows = []
    for name, e in r["exports"].items():
        chosen = ", ".join(f"{SHORT[c['code']]} C={c['C']:g}/{c['weighting']}" for c in e["chosen"])
        thresholds = ", ".join(f"{SHORT[c]} {t:.3f}" for c, t in e["thresholds"].items())
        rows.append([name, e["path"], e["size_bytes"], thresholds, chosen, "있음" if "kit10_reference" in e else "없음"])
    return _table(["인코더:특징", "파일", "바이트", "임계값 (k5 fold 평균)", "고른 C / 가중", "키트 10장 기준 확률"], rows)


def kit_table(r):
    rows = []
    for name, e in r["exports"].items():
        k = e.get("kit10_vs_val")
        if k:
            rows.append([name, k["n"], _f(k["cosine_to_match_min"], 4), _f(k["cosine_to_runner_up_max"], 4),
                         _f(k["prob_gap_mean"], 4), _f(k["prob_gap_max"], 3), k["photos_with_changed_codes"]])
    return _table(["인코더:특징", "사진", "짝 코사인 최소", "다른 사진과의 코사인 최대", "확률 차 평균", "확률 차 최대",
                   "코드가 바뀐 사진"], rows)


def build(r):
    best, reference = r["selection"]["best"], r["selection"]["reference"]
    run_of = {run["name"]: run for run in r["runs"]}
    parts = [
        "### 임베딩 추출\n\n" + embeddings_table(r),
        "### k3 공용 분할: 인코더·특징별 점수\n\n" + k3_table(r),
        "### k3: 코드별 F1 (중첩 임계값, 전체 사진)\n\n" + f1_matrix(r),
        "### k3: 코드별 F1 (중첩 임계값, S·stage 계열만)\n\n" + f1_matrix_core(r),
        f"### best 상세 ({best}), 전체 사진\n\n" + per_code_table(run_of[best]),
        f"### best 상세 ({best}), S·stage 계열만\n\n" + per_code_table(run_of[best], "core"),
    ]
    if reference != best:
        parts += [f"### 기준 상세 ({reference}), 전체 사진\n\n" + per_code_table(run_of[reference]),
                  f"### 기준 상세 ({reference}), S·stage 계열만\n\n" + per_code_table(run_of[reference], "core")]
    parts += [
        "### 인코더 사이의 차이 (묶음 부트스트랩, k3)\n\n" + differences_table(r),
        "### 인코더 사이의 차이 (묶음 부트스트랩, k5)\n\n" + differences_table(r, "differences_k5"),
        "### 분할을 바꿨을 때\n\n" + stability_table(r),
        "### 분할별 best − 기준\n\n" + delta_by_split(r),
        "### 두 인코더 결합\n\n" + fusion_table(r),
        "### 결합(확률 평균)을 분할마다\n\n" + fusion_by_split_table(r),
        "### 계열 지름길 점검\n\n" + family_tables(r),
        "### PNG 원본과 JPG 재저장본\n\n" + png_table(r),
        f"### 틀린 사진 ({best}, k3 중첩 임계값)\n\n" + fpfn_table(run_of[best]),
    ]
    if reference != best:
        parts.append(f"### 틀린 사진 ({reference}, k3 중첩 임계값)\n\n" + fpfn_table(run_of[reference]))
    parts.append("### 내보낸 분류기\n\n" + exports_table(r))
    parts.append("### 키트 예시 10장: 주최 측 JPG 대 우리 재저장 JPG\n\n" + kit_table(r))
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.expa.report", description="실험 A 결과 표를 마크다운으로 만든다.")
    parser.add_argument("--name", default="main")
    args = parser.parse_args(argv)
    folder = EXPA_DIR / args.name
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    text = build(results)
    (folder / "tables.md").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
