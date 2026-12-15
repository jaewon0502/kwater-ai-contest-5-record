"""tools/cls_v2_bundle.py: check and build of session B's teacher bundle (03_계획/다음학습_설계/학습입력_형식.md) on a
small synthetic bundle keyed to the first provided training rows. Pair photos are random arrays encoded with
kw.deid_guard.encode; no real photo is read and no label sentence is printed.

    KW_DATA_DIR=<data> .venv/bin/python -m pytest tests/test_cls_v2_bundle.py -q
"""
import hashlib
import json

import numpy as np
import pytest

from kw import cls_v2_format as fmt
from kw import deid_guard, paths
from kw.rt import header
from tools import cls_v2_bundle as cb

REAL_TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
GOOD = "사진 가운데에 철골 구조물 위에서 작업자 두 명이 서 있고, 가장자리에는 난간이 없으며 아래에 자재가 쌓여 있다."
TA, TB, TC = "org-a/TeacherA-72B", "org-b/TeacherB-38B", "org-c/TeacherC-7B"
REV = {TA: "a" * 40, TB: "b" * 40, TC: "c" * 40}
HAZARD = {"kind": "hazard_area", "box": [100, 120, 400, 500]}


@pytest.fixture(scope="module")
def train(tmp_path_factory):
    """The first 10 provided rows plus the first row with two or more codes, as a small train file."""
    if not REAL_TRAIN.is_file():
        pytest.skip(f"{REAL_TRAIN} not found (set KW_DATA_DIR)")
    lines = [line for line in REAL_TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    pick = list(range(10))
    multi = next(i for i, r in enumerate(rows) if len(r["codes"]) >= 2)
    if multi not in pick:
        pick.append(multi)
    path = tmp_path_factory.mktemp("train") / "train.jsonl"
    path.write_text("".join(lines[i] + "\n" for i in pick), encoding="utf-8")
    return cb.Train(path)


def _probs(sid, teacher, overrides=None):
    p = {c: 0.02 for c in fmt.MAJOR_CODES}
    p.update(overrides or {})
    return {"sample_id": sid, "image_id": cb.image_id_of(sid), "teacher": teacher, "revision": REV[teacher],
            "prompt_sha256": "d" * 64, "probs": p}


def _pair(pid, src, code, ok=True, passed=True, **extra):
    rec = {"pair_id": pid, "source_sample_id": src, "code": code, "edited_image": f"pairs/{pid}.jpg",
           "edit_model": "org-e/Editor-4B", "edit_revision": "e" * 40, "seed": 1, "prompt_sha256": "f" * 64,
           "edit_box": [100, 120, 400, 500],
           "deid": {"ok": ok, "kept_share": 0.8, "changed_outside_cells": 0, "changed_protected_cells": 0},
           "filter": {"teachers": [TA, TB], "orig_p": [0.93, 0.91], "edited_p": [0.04, 0.07], "pass": passed}}
    rec.update(extra)
    return rec


def base_records(train):
    sids = train.order
    pos_row = next(s for s in sids if train.positives[s])
    pos_code = next(c for c in train.codes if c in train.positives[pos_row])
    neg_code = next(c for c in train.codes if c not in train.positives[pos_row])
    other_row = next(s for s in sids if s != pos_row)
    other_neg = next(c for c in train.codes if c not in train.positives[other_row])
    multi = next(s for s in sids if len(train.positives[s]) >= 2)
    multi_codes = [c for c in train.codes if c in train.positives[multi]]
    probs = []
    for t in (TA, TB):
        for sid in sids:
            over = {}
            if sid == pos_row:      # label positive high (no line) and label negative high in both teachers (a line)
                over = {pos_code: 0.99, neg_code: 0.95 if t == TA else 0.91}
            elif sid == other_row:  # only one teacher above 0.85: no line
                over = {other_neg: 0.97 if t == TA else 0.85}
            probs.append(_probs(sid, t, over))
    analysis = [{"sample_id": sid, "image_id": cb.image_id_of(sid), "teacher": TA, "analysis": GOOD,
                 "boxes": [dict(HAZARD), {"kind": "person", "box": [500, 300, 620, 900]},
                           {"kind": "face", "box": [530, 310, 580, 360]}]} for sid in sids]
    analysis[-1].update(analysis=None, boxes=[])
    pairs = [_pair("P000001", multi, multi_codes[0], analysis=GOOD, boxes=[dict(HAZARD)]),
             _pair("P000002", pos_row, pos_code),
             _pair("P000003", pos_row, pos_code, ok=False, passed=False),
             _pair("P000004", multi, multi_codes[1], passed=False)]
    cands = [{"cand_id": "C1", "sample_id": pos_row, "image_id": cb.image_id_of(pos_row), "code": pos_code,
              "source": f"teacher:{TA}", "evidence": "e", "prevention": "p", "seed": 0, "prompt_sha256": "1" * 64},
             {"cand_id": "C2", "sample_id": pos_row, "image_id": cb.image_id_of(pos_row), "code": pos_code,
              "source": "b0_short", "evidence": "e", "prevention": "p", "seed": None, "prompt_sha256": "2" * 64}]
    scores = [{"cand_id": c, "judge": "org-j/Judge", "swap": s, "scores": {"evidence": 3, "prevention": 2.5}}
              for c in ("C1", "C2") for s in (False, True)]
    return {"probs": probs, "verdicts": {TA: {"verdict": "pass"}, TB: {"verdict": "pass"}}, "analysis": analysis,
            "pairs": pairs, "cands": cands, "scores": scores,
            "gate": {"swap_consistency": 0.9, "planted_wrong_lower_rate": 0.95, "pass": True}, "manifest": {},
            "meta": {"pos_row": pos_row, "pos_code": pos_code, "neg_code": neg_code, "multi": multi}}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def make_bundle(root, train, mutate=None, after=None):
    """Write a bundle (manifest last, listing every file); mutate(records) before writing, after(bundle, records)
    before the manifest. Returns (bundle path, records)."""
    rec = base_records(train)
    if mutate:
        mutate(rec)
    b = root / "bundle"
    (b / "pairs").mkdir(parents=True)
    _write_jsonl(b / cb.PROBS, rec["probs"])
    for t, v in rec["verdicts"].items():
        (b / f"teacher_verdict_{t.split('/')[-1]}.json").write_text(json.dumps(v, indent=1) + "\n", encoding="utf-8")
    _write_jsonl(b / cb.ANALYSIS, rec["analysis"])
    _write_jsonl(b / cb.PAIRS, rec["pairs"])
    rng = np.random.default_rng(0)
    for p in rec["pairs"]:
        if p["deid"]["ok"]:
            (b / p["edited_image"]).write_bytes(deid_guard.encode(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)))
    _write_jsonl(b / cb.CANDS, rec["cands"])
    _write_jsonl(b / cb.SCORES, rec["scores"])
    (b / cb.GATE).write_text(json.dumps(rec["gate"]) + "\n", encoding="utf-8")
    if after:
        after(b, rec)
    files = {}
    for path in sorted(p for p in b.rglob("*") if p.is_file()):
        entry = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if path.suffix in (".json", ".jsonl"):
            entry["lines"] = len(path.read_bytes().splitlines())
        files[path.relative_to(b).as_posix()] = entry
    manifest = {"files": files,
                "models": [{"id": t, "revision": REV[t], "license": "apache-2.0", "dtype": "bfloat16"} for t in (TA, TB)],
                "prompts": {"teacher_probs.txt": "d" * 64}, "seeds": {"probs": 0, "analysis": 1},
                "created_utc": "2026-11-30T12:00:00Z", "analysis_teacher": TA}
    manifest.update(rec["manifest"])
    (b / cb.MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return b, rec


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _failing(report):
    return {name for name, s in report["sections"].items() if not s["ok"]}


# ----------------------------------------------------------------------------- clean bundle

def test_clean_bundle_passes_and_build_writes_the_trainer_inputs(train, tmp_path):
    b, rec = make_bundle(tmp_path, train)
    report = cb.check_bundle(b, train)
    assert report["ok"], {k: v["problems"] for k, v in report["sections"].items() if not v["ok"]}
    assert report["pairs"]["n_usable"] == 2 and report["pairs"]["dropped_deid"] == 1
    assert report["pairs"]["dropped_filter"] == 1 and sum(report["pairs"]["usable_per_code"].values()) == 2
    assert report["text"]["present"] and report["text"]["gate_pass"] is True
    assert {t: v["verdict"] for t, v in report["teachers"].items()} == {TA: "pass", TB: "pass"}

    out = tmp_path / "out"
    summary = cb.build(b, out, train)
    assert sorted(p.name for p in out.iterdir()) == sorted([cb.OUT_SOFT, cb.OUT_ANALYSIS, cb.OUT_PAIRS, cb.OUT_SUMMARY])
    on_disk = json.loads((out / cb.OUT_SUMMARY).read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(summary, ensure_ascii=False))
    for name in (cb.OUT_SOFT, cb.OUT_ANALYSIS, cb.OUT_PAIRS):
        assert summary["outputs"][name]["sha256"] == cb.sha256_file(out / name)
        assert summary["outputs"][name]["lines"] == len(_read_jsonl(out / name))

    rows = _read_jsonl(out / cb.OUT_ANALYSIS)
    assert [r["sample_id"] for r in rows] == train.order
    assert all(set(r) == {"sample_id", "image_id", "analysis", "hazard_boxes"} for r in rows)
    assert rows[-1]["analysis"] is None and rows[-1]["hazard_boxes"] == []
    assert all(r["hazard_boxes"] == [HAZARD["box"]] and r["analysis"] == GOOD for r in rows[:-1])
    assert summary["outputs"][cb.OUT_ANALYSIS]["null_analysis"] == 1

    pairs = _read_jsonl(out / cb.OUT_PAIRS)
    assert [p["pair_id"] for p in pairs] == ["P000001", "P000002"]
    assert all(p["edited_image"].startswith("/") and cb.is_jpeg(p["edited_image"]) for p in pairs)
    assert pairs[0]["analysis"] == GOOD and pairs[0]["hazard_boxes"] == [HAZARD["box"]]
    assert "analysis" not in pairs[1] and "hazard_boxes" not in pairs[1]

    with pytest.raises(cb.Refused, match="not an empty folder"):
        cb.build(b, out, train)


def test_soft_target_values_follow_the_rule(train, tmp_path):
    b, rec = make_bundle(tmp_path, train)
    cb.build(b, tmp_path / "out", train)
    lines = _read_jsonl(tmp_path / "out" / cb.OUT_SOFT)
    m = rec["meta"]
    assert [line["sample_id"] for line in lines] == [m["pos_row"]]     # the one-teacher-high row gets nothing
    targets = lines[0]["targets"]
    assert set(targets) == {m["neg_code"]}                             # label positive never gets a line
    assert targets[m["neg_code"]] == pytest.approx(0.75 + 0.10 * (0.91 - 0.85) / 0.15)
    assert 0.75 <= targets[m["neg_code"]] <= 0.85
    for t in (TA, TB):
        assert f"{t}@{REV[t]}" in lines[0]["source"]
    for line in lines:
        assert not set(line["targets"]) & train.positives[line["sample_id"]]


def test_pairs_train_answers_drop_only_the_edited_code(train, tmp_path):
    b, rec = make_bundle(tmp_path, train)
    cb.build(b, tmp_path / "out", train)
    folds = json.loads((paths.SPLITS / "folds_v1_k3_seed42.json").read_text(encoding="utf-8"))["fold_of"]
    for p in _read_jsonl(tmp_path / "out" / cb.OUT_PAIRS):
        source = train.positives[p["source_sample_id"]]
        assert p["source_fold"] == folds[p["source_sample_id"]]
        assert len(p["answers"]) == len(train.codes) == 8
        for code, yes in zip(train.codes, p["answers"]):
            assert yes is (code in source and code != p["code"])
        assert p["answers"][train.codes.index(p["code"])] is False
        assert p["header_text"] == header.build_header([c for c in source if c != p["code"]])
    multi = next(p for p in _read_jsonl(tmp_path / "out" / cb.OUT_PAIRS) if p["pair_id"] == "P000001")
    assert sum(multi["answers"]) == len(train.positives[rec["meta"]["multi"]]) - 1 >= 1


def test_verdict_fail_writes_no_soft_targets_but_builds(train, tmp_path):
    b, _ = make_bundle(tmp_path, train, mutate=lambda r: r["verdicts"][TB].update(verdict="fail"))
    report = cb.check_bundle(b, train)
    assert report["ok"] and report["teachers"][TB]["verdict"] == "fail"
    summary = cb.build(b, tmp_path / "out", train)
    assert not (tmp_path / "out" / cb.OUT_SOFT).exists()
    assert summary["outputs"][cb.OUT_SOFT]["written"] is False and "fail" in summary["outputs"][cb.OUT_SOFT]["reason"]
    assert (tmp_path / "out" / cb.OUT_ANALYSIS).is_file() and (tmp_path / "out" / cb.OUT_PAIRS).is_file()


# ----------------------------------------------------------------------------- defects

def _pair_by_id(rec, pid):
    return next(p for p in rec["pairs"] if p["pair_id"] == pid)


def _set_pair(rec, pid, **kw):
    _pair_by_id(rec, pid).update(kw)


def _third_teacher(rec):
    rec["probs"] += [_probs(sid, TC) for sid in {p["sample_id"] for p in rec["probs"]}]


def _missing_code(rec):
    del rec["probs"][0]["probs"]["other"]


def _not_jpeg(b, rec):
    (b / "pairs" / "P000001.jpg").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))


def _leftover_deid_fail_image(b, rec):
    (b / "pairs" / "P000003.jpg").write_bytes(deid_guard.encode(np.zeros((32, 32, 3), dtype=np.uint8)))


DEFECTS = {
    "missing analysis row": (lambda r: r["analysis"].pop(3), None, {"analysis"}, "have no line"),
    "banned word in analysis": (lambda r: r["analysis"][0].update(analysis=GOOD + " 추락 가능성이 보인다."), None,
                                {"analysis"}, "banned words"),
    "box out of range": (lambda r: r["analysis"][1]["boxes"][0].update(box=[0, 0, 10, 1001]), None, {"analysis"},
                         "not four integers"),
    "too many hazard boxes": (lambda r: r["analysis"][2].update(
        boxes=[{"kind": "hazard_area", "box": [10 * i, 10, 10 * i + 5, 20]} for i in range(1, 5)]), None,
        {"analysis"}, "4 hazard_area boxes"),
    "pair code not a label positive": (lambda r: _set_pair(r, "P000002", code=r["meta"]["neg_code"]), None,
                                       {"pairs"}, "not a label positive"),
    "pair image missing": (None, lambda b, r: (b / "pairs" / "P000001.jpg").unlink(), {"pairs"}, "does not exist"),
    "non-JPEG pair image": (None, _not_jpeg, {"pairs"}, "is not a JPEG"),
    "deid-failed image left behind": (None, _leftover_deid_fail_image, {"pairs"}, "must be deleted"),
    "third teacher": (_third_teacher, None, {"probs", "verdicts"}, "3 teachers"),
    "probs missing a code": (_missing_code, None, {"probs"}, "exactly the 8 header codes"),
    "score cand_id unresolved": (lambda r: r["scores"][0].update(cand_id="C999"), None, {"text"}, "not a candidate"),
    "analysis teacher differs": (lambda r: r["manifest"].update(analysis_teacher=TB), None, {"analysis"},
                                 "analysis_teacher"),
}


@pytest.mark.parametrize("name", sorted(DEFECTS))
def test_each_defect_is_caught_and_build_refuses(train, tmp_path, name):
    mutate, after, sections, needle = DEFECTS[name]
    b, _ = make_bundle(tmp_path, train, mutate=mutate, after=after)
    report = cb.check_bundle(b, train)
    assert not report["ok"]
    assert _failing(report) == sections, {k: v["problems"] for k, v in report["sections"].items() if not v["ok"]}
    shown = [p for s in sections for p in report["sections"][s]["problems"]]
    assert any(needle in p for p in shown), shown
    with pytest.raises(cb.Refused, match="check failed"):
        cb.build(b, tmp_path / "out", train)
    assert not (tmp_path / "out").exists()


def test_hash_mismatch_is_caught(train, tmp_path):
    b, _ = make_bundle(tmp_path, train)
    verdict = next(b.glob(cb.VERDICT_GLOB))
    verdict.write_text(verdict.read_text(encoding="utf-8") + " ", encoding="utf-8")    # still valid JSON, same verdict
    report = cb.check_bundle(b, train)
    assert _failing(report) == {"manifest"}
    assert any("sha256 mismatch" in p and verdict.name in p for p in report["sections"]["manifest"]["problems"])
    with pytest.raises(cb.Refused):
        cb.build(b, tmp_path / "out", train)


def test_cli_exit_codes(train, tmp_path, capsys):
    b, _ = make_bundle(tmp_path, train)
    assert cb.main(["check", "--bundle", str(b), "--train-file", str(train.path), "--json", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["ok"] is True
    assert cb.main(["build", "--bundle", str(b), "--out", str(tmp_path / "out"), "--train-file", str(train.path)]) == 0
    assert (tmp_path / "out" / cb.OUT_SUMMARY).is_file()
    (b / "pairs" / "P000002.jpg").unlink()
    assert cb.main(["check", "--bundle", str(b), "--train-file", str(train.path)]) == 1
    assert cb.main(["build", "--bundle", str(b), "--out", str(tmp_path / "out2"), "--train-file", str(train.path)]) == 1
    assert "CHECK fail" in capsys.readouterr().out


def test_a_classification_only_bundle_passes_and_builds(train, tmp_path):
    """Session B may send the classification part (probs, verdicts, analysis, pairs) before the text part."""
    def drop_text(b, rec):
        for name in (cb.CANDS, cb.SCORES, cb.GATE):
            (b / name).unlink()
    b, _rec = make_bundle(tmp_path, train, after=drop_text)
    report = cb.check_bundle(b, train)
    assert report["ok"], {k: v["problems"] for k, v in report["sections"].items() if not v["ok"]}
    assert report["text"]["present"] is False
    summary = cb.build(b, tmp_path / "out", train)
    assert (tmp_path / "out" / cb.OUT_ANALYSIS).is_file() and (tmp_path / "out" / cb.OUT_PAIRS).is_file()
    assert summary["outputs"][cb.OUT_PAIRS]["lines"] == 2



def test_unreadable_teacher_cells_are_unknown(train, tmp_path, monkeypatch):
    """A null P(Y) (the teacher's Y/N could not be read) passes the check up to MAX_NULL_SHARE and never makes a
    soft target; a label-negative cell with both teachers above 0.85 still does."""
    def nulls(rec):
        sid = train.order[0]
        for r in rec["probs"]:
            if r["sample_id"] == sid and r["teacher"] == TA:
                r["probs"] = dict(r["probs"], other=None)
    monkeypatch.setattr(cb, "MAX_NULL_SHARE", 0.05)      # this small fixture has 88 cells; real bundles 8,352
    b, rec = make_bundle(tmp_path, train, mutate=nulls)
    report = cb.check_bundle(b, train)
    assert report["ok"], {k: v["problems"] for k, v in report["sections"].items() if not v["ok"]}
    assert report["teachers"][TA]["null_cells"] == 1 and report["teachers"][TB]["null_cells"] == 0
    cb.build(b, tmp_path / "out", train)
    soft = {r["sample_id"]: r["targets"] for r in _read_jsonl(tmp_path / "out" / cb.OUT_SOFT)} \
        if (tmp_path / "out" / cb.OUT_SOFT).is_file() else {}
    assert "other" not in soft.get(train.order[0], {})


def test_too_many_unreadable_cells_fail(train, tmp_path):
    def many(rec):
        for r in rec["probs"]:
            if r["teacher"] == TA:
                r["probs"] = {c: None for c in r["probs"]}
    b, _rec = make_bundle(tmp_path, train, mutate=many)
    report = cb.check_bundle(b, train)
    assert not report["ok"] and any("unreadable" in p for p in report["sections"]["probs"]["problems"])


def test_soft_target_rule_skips_unknown():
    assert fmt.soft_target(None, 0.99) is None and fmt.soft_target(0.99, None) is None


def test_empty_pairs_and_failed_verdicts_still_build_the_analysis_only_inputs(train, tmp_path):
    """11/30 night: both teachers failed screening, no pairs were made. The bundle has probs, two fail verdicts,
    the analysis rows and an empty pairs.jsonl with an empty pairs/ folder; check passes and build writes the analysis
    file, an empty pairs file and no soft targets."""
    def no_pairs(rec):
        rec["pairs"] = []
        for v in rec["verdicts"].values():
            v["verdict"] = "fail"
    b, _rec = make_bundle(tmp_path, train, mutate=no_pairs)
    report = cb.check_bundle(b, train)
    assert report["ok"], {k: v["problems"] for k, v in report["sections"].items() if not v["ok"]}
    cb.build(b, tmp_path / "out", train)
    assert (tmp_path / "out" / cb.OUT_ANALYSIS).is_file() and not (tmp_path / "out" / cb.OUT_SOFT).exists()
    assert (tmp_path / "out" / cb.OUT_PAIRS).read_text() == ""
