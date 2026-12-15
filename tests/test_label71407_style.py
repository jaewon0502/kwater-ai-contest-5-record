"""tools/label71407_style.py (labeler L1') on synthetic AI Hub 71407 labels, a synthetic candidate list and a synthetic
organizer table, all in tmp dirs. No real photo, label JSON or organizer sentence is read.

    cd 06_코드_next && PYTHONDONTWRITEBYTECODE=1 KW_DATA_DIR=../06_코드/data .venv/bin/python -m pytest \
        tests/test_label71407_style.py -q -p no:cacheprovider

The label JSONs imitate 02_검증/외부데이터_라벨링_20261130/tests/make_fixture_71407.py (same keys and layout).
"""

import collections
import csv
import json
import random
import re
import zlib
from pathlib import Path

import pytest

from kw import paths, train_lora
from kw.rt import header
from tools import label71407_style as S

PROVIDED = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
pytestmark = pytest.mark.skipif(not (S.LABELING_DIR / "label_71407.py").is_file(),
                                reason="L1 라벨링 폴더(label_71407.py)가 없습니다")

# sid -> (type letter, type name, key object, sites with their number of videos)
SCEN = {
    "N-03": ("A", "추락", "SO-19", {26: 6, 3: 1, 16: 1}), "Y-03": ("A", "추락", "SO-07", {26: 1, 18: 2}),
    "N-05": ("A", "추락", "SO-14", {3: 1, 16: 1}), "Y-05": ("A", "추락", "SO-02", {3: 1}),
    "N-07": ("A", "추락", "WO-05", {3: 1}), "Y-07": ("A", "추락", "WO-04", {3: 1}),
    "N-10": ("A", "추락", "WO-03", {3: 1}), "Y-10": ("A", "추락", "WO-03", {3: 1}),
    "N-15": ("B", "낙하", "SO-12", {21: 1, 3: 1}), "Y-15": ("B", "낙하", "SO-12", {21: 1}),
    "N-11": ("B", "낙하", "SO-30", {3: 1}), "Y-11": ("B", "낙하", "SO-03", {3: 1}),
    "N-20": ("B", "낙하", "WO-08", {16: 1}), "Y-20": ("B", "낙하", "SO-37", {16: 1}),
    "N-19": ("B", "낙하", "WO-08", {16: 1}),
    "N-28": ("C", "협착", "WO-07", {3: 1, 21: 1}), "Y-28": ("C", "협착", "WO-07", {3: 1}),
    "N-33": ("D", "화재", "SO-24", {3: 1}), "N-34": ("D", "화재", "SO-24", {16: 1}),
    "N-41": ("E", "전도", "SO-13", {21: 1}), "Y-41": ("E", "전도", "SO-17", {21: 1}),
    "N-42": ("E", "전도", "SO-15", {21: 1, 3: 1}), "Y-42": ("E", "전도", "SO-16", {21: 1}),
    "C-01": ("F", "주의요망작업", "WO-18", {3: 1}),
}
FRAMES = 16          # 1 s apart: the 4 s gap keeps k = 0, 4, 8 and the cap of 3 stops k = 12
DROPPED = {"N-11", "Y-11", "N-20", "Y-20", "N-19", "N-33", "N-34", "N-41", "Y-41", "Y-10", "C-01",
           "N-15", "Y-15", "N-07", "Y-07", "Y-28"}


def _video(sid, site, v):
    tl = SCEN[sid][0]
    return f"H-221201_{tl}{site:02d}_{sid}_{v:03d}"


def make_fixture(root, images=False):
    """Label JSONs (and small images for kept scenarios) + a candidate CSV. Returns per-frame facts."""
    rnd = random.Random(0)
    facts, cand_rows = {}, []
    for sid, (tl, tname, key, sites) in SCEN.items():
        for site, n_vid in sites.items():
            for v in range(n_vid):
                video = _video(sid, site, v)
                for k in range(FRAMES):
                    stem = f"{video}_{k:04d}"
                    anns = []
                    if k != 5:                                   # one frame per video lacks the key object
                        anns.append({"class_ID": key, "type": "polygon", "item_ID": "TYO",
                                     "value": [300.0, 400.0, 900.0, 400.0, 900.0, 800.0, 300.0, 800.0]})
                    anns.append({"class_ID": "WO-01", "type": "polygon", "item_ID": "TYO",
                                 "value": [1000.0, 300.0, 1100.0, 300.0, 1100.0, 700.0, 1000.0, 700.0]})
                    if k == 7:
                        box = [700.0, 350.0, 30.0, 20.0]             # tiny situation box
                    elif sid in ("N-05", "Y-05"):
                        box = [100.0, 300.0, 1700.0, 400.0]          # wider than any 4:3 window
                    elif k == 8:
                        box = [1700.0, 900.0, 200.0, 170.0]          # at the corner
                    else:
                        box = [float(rnd.choice([100, 700, 1300])), 350.0, float(rnd.randint(300, 600)),
                               float(rnd.randint(250, 500))]
                    anns.append({"class_ID": sid, "type": "bbox", "value": box})
                    t = 1.0 + k
                    rel = f"5대사고유형/{tname}/{'비정상' if sid[0] == 'N' else '정상'}/{sid}"
                    d = {
                        "Raw_Data_Info.": {"Raw_data_ID": video, "Location_ID": site, "type_ID": tl,
                                           "Resolution": "1920, 1080", "Main_class_ID": key, "Situation_ID": sid,
                                           "FPS": 30, "device": 1},
                        "Source_Data_Info.": {"Source_Data": stem, "Extraction_Time": f"00:00:{t:05.2f}",
                                              "File_extension": "jpg"},
                        "Learning_Data_Info.": {"Path": f"./{rel}/", "Json_Data_ID": stem, "File_Extension": "JSON",
                                                "Annotations": anns},
                    }
                    sub = root / "labels" / ("TL_" + sid)
                    sub.mkdir(parents=True, exist_ok=True)
                    (sub / f"{stem}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
                    facts[stem] = {"sid": sid, "site": str(site), "video": video, "k": k, "t": t, "box": box}
                    if not (sid == "N-28" and k == 0):           # not on the candidate list
                        split = "Validation" if sid == "Y-03" else "Training"
                        cand_rows.append([split, sid, f"{'VS' if split == 'Validation' else 'TS'}_{sid}.zip", stem, "jpg",
                                          video, site, k + 1])
                    if images and sid not in DROPPED:
                        twin = f"{video}_0000" if (sid == "N-10" and k == 4) else stem   # near-duplicate of frame 0
                        _image(root / "images" / rel / f"{stem}.jpg", seed=zlib.crc32(twin.encode()),
                               blur=(sid == "Y-03" and site == 18 and v == 0 and k == 0))
    with open(root / "cand.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "scenario", "zip", "stem", "ext", "video", "site", "rank"])
        w.writerows(cand_rows)
    with open(root / "sizes.csv", "w", encoding="utf-8-sig", newline="") as fh:   # AI Hub file list (MB)
        w = csv.writer(fh)
        w.writerow(["split", "kind", "scenario", "role", "code", "conf", "size_mb", "filekey", "zip"])
        for sid in SCEN:
            w.writerow(["Training", "원천", sid, "", "", "", 1024, 1, f"TS_{sid}.zip"])
            w.writerow(["Training", "라벨", sid, "", "", "", 9, 2, f"TL_{sid}.zip"])
        w.writerow(["Validation", "원천", "Y-03", "", "", "", 512, 3, "VS_Y-03.zip"])
    return facts


def _image(path, seed, blur):
    """A 192x108 noise picture standing for a 1920x1080 frame (crops are scaled to the file's size)."""
    import numpy as np
    from PIL import Image, ImageFilter
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.random.default_rng(seed).random((108, 192, 3)) * 255).astype("uint8"))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(8))
    im.save(path, quality=90)


def make_organizer(root):
    """30 synthetic organizer rows and a 3-fold file. Base rates: fall .2, struck .1, other ~.17, slip .3.
    Cue 굴착기: other twice (both fold 0), caught once (fold 1) -> leaving fold 0 out flips N-28 (not a tie).
    Cue 사다리: fall in folds 0 and 1, slip in fold 2 -> leaving fold 0 or 1 out gives a tie (N-08/09/10).
    Cue 차량: other in folds 0 and 2, slip in fold 1 -> ties for the dropped N-26/N-30."""
    rows, fold_of = [], {}
    plan = (["fall_height"] * 6 + ["struck_by_lifting"] * 3 + ["other"] * 6 + ["slip_trip"] * 9 + [None] * 6)
    words = {0: "개구부 덮개", 1: "개구부 단부", 2: "개구부 주변", 3: "사다리 위", 4: "사다리 발판", 17: "사다리 계단",
             9: "굴착기 선회", 10: "굴착기 반경", 11: "굴착기 협착", 12: "차량 반경", 14: "차량 후진", 16: "차량 통로"}
    for i, code in enumerate(plan):
        sid = f"S{i:03d}"
        fold = {9: 0, 10: 0, 11: 1}.get(i, i % 3)
        fold_of[sid] = fold
        hz = []
        if code:
            ev = words.get(i, "합성 문장")
            hz.append({"code": code if i != 11 else "caught_in_machine", "evidence": ev, "prevention": "합성",
                       "likelihood_score": 3, "severity_score": 3})
        codes = [h["code"] for h in hz]
        obj = {"scene_state": "x", "scene_note": "" if hz else "합성 위험없음", "hazards": hz}
        rows.append({"sample_id": sid, "codes": codes, "fold_k3": fold, "target": "HEADER\n" + json.dumps(obj, ensure_ascii=False)})
    (root / "org.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (root / "folds.json").write_text(json.dumps({"version": "2", "seed": 42, "n_folds": 3, "fold_of": fold_of}),
                                     encoding="utf-8")
    return rows


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_labeler(root, out, *extra, images=False):
    argv = ["--labels", str(root / "labels"), "--candidates", str(root / "cand.csv"), "--out", str(out),
            "--organizer-train", str(root / "org.jsonl"), "--folds", str(root / "folds.json"),
            "--zip-sizes", str(root / "sizes.csv"), *extra]
    if images:
        argv += ["--images", str(root / "images"), "--write-crops"]
    assert S.main(argv) == 0
    return {"heads": _jsonl(out / "head_labels.jsonl"), "train": _jsonl(out / "train_ext.jsonl"),
            "report": json.loads((out / "report.json").read_text(encoding="utf-8")), "out": out}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    root = tmp_path_factory.mktemp("l71407_style")
    facts = make_fixture(root, images=True)
    make_organizer(root)
    return {"root": root, "facts": facts, "base": run_labeler(root, root / "out")}


def _k(fx, h):
    return fx["facts"][h["sample_id"][len("AH71407_"):]]["k"]


def _load(res, mode="crop", images=None):
    return train_lora.load_external(res["out"] / "head_labels.jsonl", res["out"] / "train_ext.jsonl",
                                    images or res["out"] / "crops", mode, header.header_codes(), set())


# ----------------------------------------------------------------------------- scenarios

def test_scenario_plan_follows_the_12_1_decisions():
    plan = S.scenario_plan(S.load_l1().M.S)
    assert {s for s, p in plan.items() if p["role"] == "pos"} == {
        "N-01", "N-02", "N-03", "N-04", "N-05", "N-06", "N-08", "N-09", "N-10", "N-44",
        "N-28", "N-42", "N-45", "N-47"}
    assert {s for s, p in plan.items() if p["role"] == "neg"} == {
        "Y-01", "Y-02", "Y-03", "Y-04", "Y-05", "Y-06", "Y-08", "Y-09", "Y-44", "Y-42"}
    for sid in S.DOUBTFUL:
        assert plan[sid]["reason"] == "doubtful"
    assert plan["N-20"]["reason"] == "crane_n20"
    assert all(plan[f"{x}-{n}"]["reason"] == "fire" for x in "NY" for n in range(31, 41))
    assert {s for s, p in plan.items() if p["reason"] == "struck_dropped"} == {"N-15", "N-17"}
    assert {s for s, p in plan.items() if p["reason"] == "leak_dropped"} == {"N-07", "N-26", "N-30"}
    assert {s for s, p in plan.items() if p["reason"] == "neg_excluded"} == {"Y-26", "Y-28", "Y-30", "Y-45", "Y-47"}
    for sid in ("Y-07", "Y-15", "Y-17", "Y-20", "Y-11", "Y-41"):
        assert plan[sid]["reason"] == "pair_dropped"
    assert plan["Y-10"]["reason"] == "mapping_drop"
    assert not any(p["code"] == "struck_by_lifting" for p in plan.values() if p["role"] != "drop")


def test_drops_counted_by_reason(fx):
    heads, d = fx["base"]["heads"], fx["base"]["report"]["drops_by_reason"]
    assert not {h["scenario"] for h in heads} & DROPPED
    per = collections.Counter(f["sid"] for f in fx["facts"].values())
    assert d["doubtful"] == per["N-11"] + per["N-41"]
    assert d["fire"] == per["N-33"] + per["N-34"]
    assert d["crane_n20"] == per["N-20"]
    assert d["struck_dropped"] == per["N-15"]
    assert d["leak_dropped"] == per["N-07"]
    assert d["neg_excluded"] == per["Y-28"]
    assert d["pair_dropped"] == per["Y-11"] + per["Y-20"] + per["Y-41"] + per["Y-15"] + per["Y-07"]
    assert d["mapping_drop"] == per["N-19"] + per["Y-10"] + per["C-01"]


def test_one_core_code_per_scenario_rest_masked_and_struck_nowhere(fx):
    M = S.load_l1().M
    heads = fx["base"]["heads"]
    pos = [h for h in heads if h["role"] == "pos"]
    assert {h["scenario"] for h in pos} == {"N-03", "N-05", "N-10", "N-28", "N-42"}
    for h in pos:
        assert h["head_mask"] == [M.S[h["scenario"]]["code"]] == [h["code"]]
        assert h["labels"] == {h["code"]: 1} and h["in_train_ext"]
    assert not any("struck_by_lifting" in h["head_mask"] or "struck_by_lifting" in h["labels"] for h in heads)
    assert fx["base"]["report"]["struck_in_any_mask"] == 0
    train = {t["sample_id"]: t for t in fx["base"]["train"]}
    assert set(train) == {h["sample_id"] for h in pos}
    for h in pos:
        assert set(train[h["sample_id"]]["target"]["hazards"]) == {h["code"]}
    assert fx["base"]["report"]["prior"]["struck_by_lifting"]["known"] == 0


def test_negatives_only_from_kept_paired_y_and_two_codes(fx):
    neg = [h for h in fx["base"]["heads"] if h["role"] == "neg"]
    assert {h["scenario"] for h in neg} == {"Y-03", "Y-05", "Y-42"}
    for h in neg:
        assert h["head_mask"] == ["fall_height", "other"]
        assert h["labels"] == {"fall_height": 0, "other": 0}
        assert not h["in_train_ext"]


def test_no_weight_field(fx):
    assert not any("weight" in h or "weight_stratum" in h for h in fx["base"]["heads"])


def test_at_most_three_frames_per_video_and_gap(fx):
    by_video = collections.defaultdict(list)
    for h in fx["base"]["heads"]:
        by_video[(h["scenario"], h["video"])].append(h)
    assert max(len(v) for v in by_video.values()) == 3
    for rows in by_video.values():
        ts = sorted(h["t"] for h in rows)
        assert all(b - a >= 4.0 for a, b in zip(ts, ts[1:]))
    heads = fx["base"]["heads"]
    assert {_k(fx, h) for h in heads if h["scenario"] == "N-03"} == {0, 4, 8}
    n28 = [_k(fx, h) for h in heads if h["scenario"] == "N-28"]          # frame 0 is not a candidate
    assert 0 not in n28 and len(n28) == 6
    d = fx["base"]["report"]["drops_by_reason"]
    assert d["not_in_candidates"] == 2 and d["video_cap"] > 0
    assert d["no_key_object"] > 0 and d["small_or_no_region"] > 0


# ----------------------------------------------------------------------------- caps

def test_water_fill_and_site_order():
    assert S.water_fill({"26": 18, "3": 9, "16": 6}, 10) == {"26": 4, "3": 3, "16": 3}
    assert S.water_fill({"26": 18, "3": 9, "16": 6}, 20) == {"26": 7, "3": 7, "16": 6}
    assert S.water_fill({"26": 18, "3": 9, "16": 6}, 100) == {"26": 18, "3": 9, "16": 6}
    assert S.water_fill({"A": 5, "B": 5}, 5) == {"A": 3, "B": 2}               # remainder: tie -> site id
    assert S.water_fill({"A": 1, "B": 9, "C": 9}, 9) == {"A": 1, "B": 4, "C": 4}
    recs = [{"sid": "N-01", "video": v, "rank": r, "stem": f"{v}_{r}"}
            for v, r in (("v2", 2), ("v1", 3), ("v2", 1), ("v1", 1), ("v1", 2))]
    assert [x["stem"] for x in S.site_order(recs)] == ["v1_1", "v2_1", "v1_2", "v2_2", "v1_3"]
    recs += [{"sid": "N-02", "video": "b1", "rank": r, "stem": f"b1_{r}"} for r in (2, 1)]
    assert [x["stem"] for x in S.site_order(recs)] == ["v1_1", "b1_1", "v2_1", "b1_2", "v1_2", "v2_2", "v1_3"]


def test_caps_reached_with_site_water_filling(fx, tmp_path):
    res = run_labeler(fx["root"], tmp_path / "cap", "--cap", "fall_height=10", "--cap", "other=4")
    heads = res["heads"]
    fall = [h for h in heads if h["role"] == "pos" and h["code"] == "fall_height"]
    other = [h for h in heads if h["role"] == "pos" and h["code"] == "other"]
    assert len(fall) == 10 and len(other) == 4
    assert collections.Counter(h["site"] for h in fall) == {"26": 4, "3": 3, "16": 3}
    assert collections.Counter(h["site"] for h in other) == {"3": 2, "21": 2}
    s26 = [h for h in fall if h["site"] == "26"]                       # one best frame from each of 4 videos
    assert len({h["video"] for h in s26}) == 4 and {_k(fx, h) for h in s26} == {0}
    assert sorted(h["video"] for h in s26) == sorted({h["video"] for h in fx["base"]["heads"]
                                                      if h["site"] == "26" and h["scenario"] == "N-03"})[:4]
    assert len({h["video"] for h in other}) == 4
    caps = res["report"]["caps"]
    assert caps["fall_height"]["taken_by_site"] == {"16": 3, "26": 4, "3": 3} and caps["fall_height"]["available"] == 33
    assert res["report"]["drops_by_reason"]["over_cap"] == (33 - 10) + (12 - 4)
    per = res["report"]["per_code"]["fall_height"]
    assert per["site_share"]["share"] == 0.4 and per["site_share_before_cap"]["share"] > 0.5
    assert {h["sample_id"] for h in heads if h["role"] == "neg"} == \
           {h["sample_id"] for h in fx["base"]["heads"] if h["role"] == "neg"}   # negatives not capped
    assert max(collections.Counter((h["scenario"], h["video"]) for h in heads).values()) <= 3
    assert {t["sample_id"] for t in res["train"]} == {h["sample_id"] for h in fall + other}
    again = run_labeler(fx["root"], tmp_path / "cap2", "--cap", "fall_height=10", "--cap", "other=4")
    assert [h["sample_id"] for h in again["heads"]] == [h["sample_id"] for h in heads]       # reproducible
    with pytest.raises(SystemExit):
        S.parse_caps(["struck_by_lifting=5"])


def test_default_caps(fx):
    assert S.CAPS == {"fall_height": 224, "other": 168, "negative": 450}
    caps = fx["base"]["report"]["caps"]
    assert caps["fall_height"]["taken"] == caps["fall_height"]["available"] == 33
    assert caps["other"]["taken"] == caps["other"]["available"] == 12
    assert caps["negative"]["taken"] == caps["negative"]["available"] == 15


def test_negative_cap_with_site_water_filling(fx, tmp_path):
    res = run_labeler(fx["root"], tmp_path / "neg", "--cap", "negative=9")
    heads = res["heads"]
    neg = [h for h in heads if h["role"] == "neg"]
    assert len(neg) == 9                                               # available: 26 3, 18 6, 3 3, 21 3
    assert collections.Counter(h["site"] for h in neg) == {"26": 2, "18": 3, "3": 2, "21": 2}
    s18 = collections.Counter(h["video"] for h in neg if h["site"] == "18")
    assert s18 == {_video("Y-03", 18, 0): 2, _video("Y-03", 18, 1): 1}    # videos rotate before second frames
    assert {_k(fx, h) for h in neg if h["site"] != "18"} == {0, 4}         # best two candidates of each video
    assert max(collections.Counter((h["scenario"], h["video"]) for h in heads).values()) <= 3
    rep = res["report"]
    assert rep["caps"]["negative"]["taken_by_site"] == {"18": 3, "21": 2, "26": 2, "3": 2}
    nd = rep["negatives_detail"]
    assert nd["site_share_before_cap"] == {"top_site": "18", "share": 0.4}
    assert nd["site_share"]["top_site"] == "18" and nd["site_share"]["share"] == round(3 / 9, 4)
    assert rep["drops_by_reason"]["over_cap"] == 15 - 9
    assert {h["sample_id"] for h in heads if h["role"] == "pos"} == \
           {h["sample_id"] for h in fx["base"]["heads"] if h["role"] == "pos"}  # positives untouched
    assert rep["prior"]["fall_height"]["known"] == 33 + 9
    again = run_labeler(fx["root"], tmp_path / "neg2", "--cap", "negative=9")
    assert [h["sample_id"] for h in again["heads"]] == [h["sample_id"] for h in heads]       # reproducible


def test_keep_list_copies_candidate_lines(fx, tmp_path):
    keep = tmp_path / "keep" / "후보목록_L1p.csv"
    res = run_labeler(fx["root"], tmp_path / "out", "--cap", "negative=9", "--keep-list", str(keep))
    src = (fx["root"] / "cand.csv").read_bytes()
    got = keep.read_bytes()
    assert got.startswith(b"\xef\xbb\xbf") and src.startswith(b"\xef\xbb\xbf")
    src_lines = src[3:].decode("utf-8").splitlines(keepends=True)
    got_lines = got[3:].decode("utf-8").splitlines(keepends=True)
    assert got_lines[0] == src_lines[0] and all(ln.endswith("\r\n") for ln in got_lines)
    rows = got_lines[1:]
    assert len(rows) == len(res["heads"]) == res["report"]["keep_list"]["rows"]
    idx = [src_lines.index(ln) for ln in rows]
    assert idx == sorted(idx)                                          # same order as the candidate list
    with open(keep, encoding="utf-8-sig", newline="") as fh:
        stems = {r["stem"] for r in csv.DictReader(fh)}
    assert {"AH71407_" + st for st in stems} == {h["sample_id"] for h in res["heads"]}
    assert not (fx["base"]["out"] / "후보목록_L1p.csv").exists()          # off by default


# ----------------------------------------------------------------------------- crop

@pytest.mark.parametrize("box,mode", [
    ((900, 500, 930, 520), "4:3"),        # tiny box -> min height
    ((100, 300, 1800, 700), "wide"),      # wider than 1440 at full height
    ((0, 0, 1920, 1080), "wide"),         # whole frame -> 16:9
    ((1700, 900, 1900, 1070), "4:3"),     # corner -> shifted inside
    (None, "no_box"),
])
def test_crop_box_rules(box, mode):
    crop, got = S.crop_box(box, 1920, 1080)
    x1, y1, x2, y2 = crop
    w, h = x2 - x1, y2 - y1
    assert got == mode
    assert 0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080
    if mode in ("4:3", "no_box"):
        assert w * 3 == h * 4 and h >= 540
    else:
        assert h == 1080 and 4 / 3 < w / h <= 16 / 9 + 1e-9
    if box:
        assert x1 <= box[0] and y1 <= box[1] and x2 >= box[2] and y2 >= box[3]


def test_crops_in_outputs_are_4_3_or_wide_inside_frame(fx):
    heads = fx["base"]["heads"]
    modes = collections.Counter(h["crop_mode"] for h in heads)
    assert modes["4:3"] > 0 and modes["wide"] > 0 and not modes["box_cut"]
    for h in heads:
        x1, y1, x2, y2 = h["crop_box"]
        W, H = h["size"]
        assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
        a = (x2 - x1) / (y2 - y1)
        assert abs(a - 4 / 3) < 1e-9 if h["crop_mode"] == "4:3" else 4 / 3 < a <= 16 / 9 + 1e-9
        b = h["box"]
        assert x1 <= b[0] + 1 and y1 <= b[1] + 1 and x2 >= b[2] - 1 and y2 >= b[3] - 1
    assert all(h["crop_mode"] == "wide" for h in heads if h["scenario"] in ("N-05", "Y-05"))


# ----------------------------------------------------------------------------- prior, zips

def test_prior_ratio_flags():
    heads = [{"head_mask": ["fall_height"], "labels": {"fall_height": 1}}] * 5 + \
            [{"head_mask": ["fall_height", "other"], "labels": {"fall_height": 0, "other": 0}}] * 5 + \
            [{"head_mask": ["other"], "labels": {"other": 1}}] * 2
    org = {c: 0 for c in S.CODES} | {"fall_height": 20, "other": 20, "slip_trip": 30}
    pr = S.prior_check(heads, 100, org)
    assert pr["fall_height"]["ext_share"] == 0.5 and pr["fall_height"]["ratio"] == 2.5 and pr["fall_height"]["flag"]
    assert abs(pr["other"]["ratio"] - (2 / 7) / 0.2) < 1e-3 and not pr["other"]["flag"]
    assert pr["slip_trip"]["known"] == 0 and pr["slip_trip"]["ratio"] is None and not pr["slip_trip"]["flag"]
    assert abs(pr["fall_height"]["mixed_ratio"] - (25 / 110) / 0.2) < 1e-3


def test_prior_in_report_uses_organizer_counts(fx):
    pr = fx["base"]["report"]["prior"]
    assert fx["base"]["report"]["organizer_rows"] == 30
    assert pr["fall_height"]["base_rate"] == 0.2
    for c, v in pr.items():
        if v["known"]:
            assert c in ("fall_height", "other") and v["flag"] == (not 0.5 <= v["ratio"] <= 2.0)


def test_source_zip_sizes(fx):
    z = fx["base"]["report"]["source_zips"]
    heads = fx["base"]["heads"]
    assert z["zips"] == len({h["zip"] for h in heads}) and z["missing_size"] == []
    n_ts = len({h["zip"] for h in heads if h["split"] == "Training"})
    assert z["mb_by_split"] == {"Training": 1024 * n_ts, "Validation": 512}      # 라벨 rows are not counted
    assert z["gb_total"] == round((1024 * n_ts + 512) / 1024, 2)


# ----------------------------------------------------------------------------- leak check

def test_mapping_leak_check_counts_flips_and_ties(fx):
    lk = fx["base"]["report"]["leak"]
    assert lk["rows"] == 30 and lk["folds"] == [0, 1, 2] and lk["fold_mismatch_vs_row"] == 0
    n28 = lk["scenarios"]["N-28"]
    assert n28["decision_all"] == "other" and n28["decision_without_fold"] == ["caught_in_machine", "other", "other"]
    assert n28["flips"] == 1 and n28["tie_flips"] == 0
    for sid in ("N-08", "N-09", "N-10"):
        v = lk["scenarios"][sid]
        assert v["decision_without_fold"] == ["tie:fall_height+slip_trip", "tie:fall_height+slip_trip", "fall_height"]
        assert v["flips"] == v["tie_flips"] == 2
    assert lk["scenarios"]["N-03"]["flips"] == 0
    assert lk["flips_total"] == 7 and lk["tie_flips_total"] == 6
    assert lk["scenarios_flipped"] == ["N-08", "N-09", "N-10", "N-28"]
    assert lk["scenarios"]["N-26"]["status"] == "leak_dropped" and lk["scenarios"]["N-15"]["status"] == "struck_dropped"
    assert lk["flips_dropped"] == 4 and lk["tie_flips_dropped"] == 4                 # N-26, N-30 (cue 차량)
    assert {(d["scenario"], d["fold_left_out"], d["tie"]) for d in lk["flip_details"] if d["status"] != "kept"} == \
           {("N-26", 0, True), ("N-26", 2, True), ("N-30", 0, True), ("N-30", 2, True)}
    assert lk["scenarios"]["N-06"]["basis"] == "hand" and lk["scenarios"]["N-06"]["flips"] == 0


# ----------------------------------------------------------------------------- extra codes hook

def test_extra_codes_hook(fx, tmp_path):
    base = fx["base"]["heads"]
    pos28 = next(h for h in base if h["scenario"] == "N-28")
    neg03 = next(h for h in base if h["scenario"] == "Y-03")
    f = tmp_path / "extra.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in (
        {"sample_id": pos28["sample_id"], "codes": ["slip_trip", "other", "struck_by_lifting"]},
        {"sample_id": neg03["sample_id"], "codes": ["fall_height"]},
        {"sample_id": "AH71407_missing", "codes": ["other"]})), encoding="utf-8")
    res = run_labeler(fx["root"], tmp_path / "out", "--extra-codes", str(f))
    heads = {h["sample_id"]: h for h in res["heads"]}
    h = heads[pos28["sample_id"]]
    assert h["head_mask"] == ["slip_trip", "other"] and h["labels"] == {"slip_trip": 1, "other": 1}
    assert h["extra_codes"] == ["slip_trip"] and not h["in_train_ext"]
    assert pos28["sample_id"] not in {t["sample_id"] for t in res["train"]}
    n = heads[neg03["sample_id"]]
    assert n["head_mask"] == ["other"] and n["masked_by_extra"] == ["fall_height"]
    ex = res["report"]["extra_codes"]
    assert (ex["added_y"], ex["already_y"], ex["conflict_masked"], ex["unknown_frame"], ex["excluded_code"]) == (1, 1, 1, 1, 1)
    assert res["report"]["sync_after_hooks"]["left_train_ext"] == 1
    assert not any("struck_by_lifting" in x["head_mask"] for x in res["heads"])
    assert len(_load(res, "full", tmp_path)) == len(res["heads"])      # trainer checks still pass
    assert not any("extra_codes" in h for h in base)                   # off by default
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"sample_id": "x", "codes": ["thermal_weather"]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        S.read_extra_codes(bad)


# ----------------------------------------------------------------------------- fall file hook

def _fall_file(fx, path):
    base = fx["base"]["heads"]
    n03 = [h for h in base if h["scenario"] == "N-03"]
    pick = {"A": n03[0], "B": next(h for h in base if h["scenario"] == "N-28"),
            "C": next(h for h in base if h["scenario"] == "Y-03"), "D": next(h for h in base if h["scenario"] == "N-05"),
            "E": next(h for h in base if h["scenario"] == "N-42"), "F": n03[1],
            "G": next(h for h in base if h["scenario"] == "Y-05"), "H": next(h for h in base if h["scenario"] == "Y-42")}
    p = {"A": 0.5, "B": 0.5, "C": 0.1, "D": 0.09999, "E": 0.0, "F": 0.3, "G": 0.5, "H": 0.05}
    lines = [{"frame_id": pick[k]["sample_id"], "p_fall": p[k]} for k in pick] + [{"frame_id": "AH71407_nope", "p_fall": 0.9}]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return {k: h["sample_id"] for k, h in pick.items()}


@pytest.mark.parametrize("soft", [False, True])
def test_fall_claude_rules_for_positives_and_negatives(fx, tmp_path, soft):
    ids = _fall_file(fx, tmp_path / "pfall.jsonl")
    res = run_labeler(fx["root"], tmp_path / "out", "--fall-claude", str(tmp_path / "pfall.jsonl"),
                      *(["--fall-claude-soft"] if soft else []))
    heads = {h["sample_id"]: h for h in res["heads"]}
    train = {t["sample_id"] for t in res["train"]}
    a, b, c, d, e, hh = (heads[ids[k]] for k in "ABCDEH")
    # positives: >= 0.5 -> 1, < 0.1 -> 0, middle -> masked (nothing left -> dropped)
    assert a["labels"] == {"fall_height": 1} and a["in_train_ext"]
    assert b["labels"] == {"fall_height": 1, "other": 1} and not b["in_train_ext"] and ids["B"] not in train
    assert d["labels"] == {"fall_height": 0} and not d["in_train_ext"] and ids["D"] not in train
    assert e["labels"] == {"fall_height": 0, "other": 1} and e["in_train_ext"]
    assert ids["F"] not in heads and ids["F"] not in train
    # negatives: >= 0.5 -> frame dropped, < 0.1 -> fall stays 0, middle -> fall masked (other stays 0)
    assert ids["G"] not in heads
    assert hh["labels"] == {"fall_height": 0, "other": 0}
    assert c["head_mask"] == ["other"] and c["labels"] == {"other": 0}
    assert (c.get("soft") == {"fall_height": 0.1}) is soft
    fc = res["report"]["fall_claude"]
    assert (fc["pos_to_1"], fc["pos_to_0"], fc["pos_masked"], fc["no_code_left_dropped"]) == (2, 2, 1, 1)
    assert (fc["claude_fall_on_negative"], fc["neg_kept_0"], fc["neg_masked"]) == (1, 1, 1)
    assert (fc["unknown_frame"], fc["in_file"]) == (1, 9)
    assert fc.get("soft_kept", 0) == (2 if soft else 0)
    assert (fc["rule_1_to_1"], fc["rule_masked_to_1"], fc["rule_0_to_masked"], fc["rule_0_to_0"]) == (1, 1, 1, 1)
    assert res["report"]["sync_after_hooks"] == {"left_train_ext": 2, "dropped_empty_mask": 1}
    assert res["report"]["negatives"] == len([h for h in fx["base"]["heads"] if h["role"] == "neg"]) - 1
    base = {h["sample_id"]: h for h in fx["base"]["heads"]}
    for sid, h in heads.items():                                       # frames not in the file keep the rule
        if sid not in ids.values():
            assert (h["head_mask"], h["labels"], h["in_train_ext"]) == \
                   (base[sid]["head_mask"], base[sid]["labels"], base[sid]["in_train_ext"])
    assert len(_load(res, "full", tmp_path)) == len(res["heads"])      # load_external ignores the soft field


def test_fall_claude_file_is_validated(tmp_path):
    for bad in ({"frame_id": "a", "p_fall": 1.5}, {"frame_id": "a", "p_fall": True}, {"frame_id": 3, "p_fall": 0.2}):
        f = tmp_path / "bad.jsonl"
        f.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            S.read_fall_claude(f)
    f = tmp_path / "dup.jsonl"
    f.write_text(json.dumps({"frame_id": "a", "p_fall": 0.2}) + "\n" + json.dumps({"frame_id": "a", "p_fall": 0.3}) + "\n",
                 encoding="utf-8")
    with pytest.raises(ValueError):
        S.read_fall_claude(f)


# ----------------------------------------------------------------------------- trainer-side checks

def test_outputs_pass_load_external_without_images(fx):
    rows = _load(fx["base"], "full", fx["root"] / "images")
    assert len(rows) == len(fx["base"]["heads"])
    assert not (fx["base"]["out"] / "crops").exists()                  # no photo touched by default


def test_images_and_crops_pass_ext27_check(fx, tmp_path):
    if not PROVIDED.is_file():
        pytest.skip("KW_DATA_DIR 의 train_fmt/v1h_v1c/train.jsonl 이 없습니다")
    from tools import ext27_check
    res = run_labeler(fx["root"], tmp_path / "img", images=True)
    d = res["report"]["drops_by_reason"]
    assert d["blurry"] == 1 and d["near_duplicate"] == 1
    facts = fx["facts"]
    blurred = [_k(fx, h) for h in res["heads"] if facts[h["sample_id"][len("AH71407_"):]]["video"] == _video("Y-03", 18, 0)]
    assert sorted(blurred) == [4, 8]                                   # frame 0 is dropped, not replaced
    assert sorted(_k(fx, h) for h in res["heads"] if h["scenario"] == "N-10") == [0, 8]   # frame 4 = frame 0
    ic = res["report"]["image_checks"]
    assert ic["dropped"] == {"blurry": [f"AH71407_{_video('Y-03', 18, 0)}_0000"],
                             "near_duplicate": [f"AH71407_{_video('N-10', 3, 0)}_0004"]}
    assert ic["checked"] == len(fx["base"]["heads"]) and ic["kept"] == len(res["heads"]) == ic["checked"] - 2
    report = ext27_check.check(res["out"] / "head_labels.jsonl", res["out"] / "train_ext.jsonl",
                               res["out"] / "crops", "crop", PROVIDED)
    assert report["n_rows"] == len(res["heads"])
    want = collections.Counter(f"{c}:{'Y' if h['labels'][c] else 'N'}" for h in res["heads"] for c in h["head_mask"])
    assert report["supervised_code_answer"] == dict(sorted(want.items()))
    from PIL import Image
    for h in res["heads"]:
        x1, y1, x2, y2 = h["crop_box"]
        with Image.open(res["out"] / "crops" / f"{h['sample_id']}.jpg") as im:
            assert abs(im.width / im.height - (x2 - x1) / (y2 - y1)) < 0.05


def test_write_crops_needs_images(fx, tmp_path):
    with pytest.raises(SystemExit):
        S.main(["--labels", str(fx["root"] / "labels"), "--candidates", str(fx["root"] / "cand.csv"),
                "--out", str(tmp_path), "--write-crops"])


# ----------------------------------------------------------------------------- keep-list universe

def test_keep_list_universe_reproduces_and_never_replaces(fx, tmp_path):
    caps = ["--cap", "fall_height=10", "--cap", "negative=9"]
    first = run_labeler(fx["root"], tmp_path / "a", *caps, "--keep-list", str(tmp_path / "keep.csv"))
    argv = ["--labels", str(fx["root"] / "labels"), "--candidates", str(tmp_path / "keep.csv"),
            "--organizer-train", str(fx["root"] / "org.jsonl"), "--folds", str(fx["root"] / "folds.json"),
            "--zip-sizes", str(fx["root"] / "sizes.csv"), *caps]
    assert S.main(argv + ["--out", str(tmp_path / "b")]) == 0
    again = _jsonl(tmp_path / "b" / "head_labels.jsonl")
    assert [h["sample_id"] for h in again] == [h["sample_id"] for h in first["heads"]]
    assert [(h["head_mask"], h["labels"]) for h in again] == [(h["head_mask"], h["labels"]) for h in first["heads"]]
    blurred = f"AH71407_{_video('Y-03', 18, 0)}_0000"
    assert blurred in {h["sample_id"] for h in first["heads"]}
    assert S.main(argv + ["--out", str(tmp_path / "c"), "--images", str(fx["root"] / "images"), "--write-crops"]) == 0
    with_img = _jsonl(tmp_path / "c" / "head_labels.jsonl")
    assert {h["sample_id"] for h in with_img} == {h["sample_id"] for h in first["heads"]} - {blurred}
    rep = json.loads((tmp_path / "c" / "report.json").read_text(encoding="utf-8"))
    assert rep["image_checks"]["dropped"] == {"blurry": [blurred]} and rep["negatives"] == 8


REAL_LABELS = S.PROJECT / "00_원자료" / "aihub_71407" / "227.건설_현장_위험_상태_판단_데이터" / "01-1.정식개방데이터"
REAL_KEEP = S.PROJECT / "02_검증" / "외부라벨_주최식_20261201" / "후보목록_L1p_20261201.csv"


def test_real_keep_list_reproduces_the_842_selection(tmp_path):
    """The real label JSONs of the 842 keep-list frames (linked into a tmp folder) + the keep-list as candidates give
    the same 842 sample_ids, 224 fall / 168 other positives and 450 negatives. Ids and counts only."""
    if not (REAL_LABELS.is_dir() and REAL_KEEP.is_file() and S.ORGANIZER_TRAIN.is_file()):
        pytest.skip("실제 라벨 JSON, keep-list 또는 제공 학습 파일이 없습니다")
    with open(REAL_KEEP, encoding="utf-8-sig", newline="") as fh:
        stems = {r["stem"] for r in csv.DictReader(fh)}
    assert len(stems) == 842
    found = {}
    for folder, _, files in __import__("os").walk(REAL_LABELS):
        for f in files:
            if f.endswith(".json") and f[:-5] in stems:
                found.setdefault(f[:-5], Path(folder) / f)
    assert set(found) == stems
    labels = tmp_path / "labels"
    labels.mkdir()
    for stem, path in found.items():
        (labels / f"{stem}.json").symlink_to(path)
    assert S.main(["--labels", str(labels), "--candidates", str(REAL_KEEP), "--out", str(tmp_path / "out")]) == 0
    heads = _jsonl(tmp_path / "out" / "head_labels.jsonl")
    assert {h["sample_id"] for h in heads} == {S.sample_id_of(st) for st in stems}
    count = collections.Counter((h["role"], h["code"]) for h in heads)
    assert count == {("pos", "fall_height"): 224, ("pos", "other"): 168, ("neg", "fall_height"): count[("neg", "fall_height")],
                     ("neg", "other"): count[("neg", "other")]}
    assert sum(1 for h in heads if h["role"] == "neg") == 450


# ----------------------------------------------------------------------------- Claude frame list

def test_view_size_never_enlarges_and_keeps_the_budget():
    assert S.view_size(1440, 1080, 393216) == (724, 543)
    w, h = S.view_size(1920, 1080, 393216)
    assert w * h <= 393216 and abs(w / h - 16 / 9) < 0.01
    assert S.view_size(400, 300, 393216) == (400, 300)


@pytest.mark.parametrize("ids", ["opaque", "sample"])
def test_claude_list_has_no_label_fields(fx, tmp_path, ids):
    out = tmp_path / "cl"
    res = run_labeler(fx["root"], out, "--claude-list", str(out / "claude_frames.jsonl"), "--claude-view-px", "1000",
                      "--claude-ids", ids, images=True)
    rows = _jsonl(out / "claude_frames.jsonl")
    heads = {h["sample_id"]: h for h in res["heads"]}
    assert len(rows) == len(heads) == res["report"]["claude_list"]["rows"]
    assert [r["frame_id"] for r in rows] == sorted(r["frame_id"] for r in rows)
    from PIL import Image
    for r in rows:
        assert set(r) == {"frame_id", "image", "width", "height"}
        assert Path(r["image"]).is_absolute() and Path(r["image"]).name == r["frame_id"] + ".jpg"
        assert Path(r["image"]).parent == (out / "claude_view").resolve()
        assert r["width"] * r["height"] <= 1000
        with Image.open(r["image"]) as im:
            assert im.size == (r["width"], r["height"]) and not im.info.get("exif")
    if ids == "opaque":
        text = (out / "claude_frames.jsonl").read_text(encoding="utf-8").replace(str(out.resolve()), "<OUT>")
        assert not re.search(r"[NY]-\d\d|AH71407|H-221201|scenario|code|label", text)
        assert all(re.fullmatch(r"f[0-9a-f]{16}", r["frame_id"]) for r in rows)
        m = {x["frame_id"]: x["sample_id"] for x in _jsonl(out / "claude_id_map.jsonl")}
        assert set(m.values()) == set(heads) and set(m) == {r["frame_id"] for r in rows}
        for r in rows:                                                   # aspect of the crop is kept
            x1, y1, x2, y2 = heads[m[r["frame_id"]]]["crop_box"]
            assert abs(r["width"] / r["height"] - (x2 - x1) / (y2 - y1)) < 0.12
        pfile = tmp_path / "p.jsonl"                                     # the fall file may use the opaque ids
        fid = next(f for f, sid in m.items() if heads[sid]["role"] == "pos" and heads[sid]["code"] == "other")
        pfile.write_text(json.dumps({"frame_id": fid, "p_fall": 0.9}) + "\n", encoding="utf-8")
        res2 = run_labeler(fx["root"], tmp_path / "cl2", "--claude-list", str(tmp_path / "cl2" / "l.jsonl"),
                           "--fall-claude", str(pfile), images=True)
        h2 = {h["sample_id"]: h for h in res2["heads"]}[m[fid]]
        assert h2["labels"] == {"fall_height": 1, "other": 1}
    else:
        assert {r["frame_id"] for r in rows} == set(heads)
        assert not (out / "claude_id_map.jsonl").exists()


def test_claude_list_needs_images_and_crops(fx, tmp_path):
    with pytest.raises(SystemExit):
        run_labeler(fx["root"], tmp_path / "x", "--claude-list", str(tmp_path / "l.jsonl"))



def test_other_claude_rule():
    """Rule 11 (--other-claude): other-positive p < 0.1 masks other, negatives with p >= 0.75 are dropped."""
    from tools import label71407_style as ls
    heads = [
        {"sample_id": "a", "role": "pos", "labels": {"other": 1}, "head_mask": ["other"]},
        {"sample_id": "b", "role": "pos", "labels": {"other": 1, "fall_height": 0}, "head_mask": ["fall_height", "other"]},
        {"sample_id": "c", "role": "pos", "labels": {"other": 1}, "head_mask": ["other"]},
        {"sample_id": "d", "role": "pos", "labels": {"fall_height": 1}, "head_mask": ["fall_height"]},
        {"sample_id": "e", "role": "neg", "labels": {"fall_height": 0, "other": 0}, "head_mask": ["fall_height", "other"]},
        {"sample_id": "f", "role": "neg", "labels": {"fall_height": 0, "other": 0}, "head_mask": ["fall_height", "other"]},
    ]
    stats = ls.apply_other_claude(heads, {"a": 0.05, "b": 0.0999, "c": 0.1, "d": 0.01, "e": 0.75, "f": 0.7499})
    by = {h["sample_id"]: h for h in heads}
    assert "e" not in by and stats["other_claude_on_negative"] == 1 and stats["neg_other_kept"] == 1
    assert by["a"]["head_mask"] == [] and stats["no_code_left_dropped"] == 1
    assert by["b"]["head_mask"] == ["fall_height"] and "other" not in by["b"]["labels"]
    assert by["c"]["labels"]["other"] == 1 and by["d"]["labels"] == {"fall_height": 1} and by["f"]["labels"]["other"] == 0
    assert stats["pos_other_masked"] == 2 and stats["pos_other_kept"] == 1 and stats["pos_not_other"] == 1



def test_fall_claude_scenario_mode():
    """--fall-claude-mode scenario: a fall-scenario frame is a fall unless Claude is below 0.1 (then masked)."""
    from tools import label71407_style as ls
    heads = [
        {"sample_id": "a", "role": "pos", "labels": {"fall_height": 1}, "head_mask": ["fall_height"]},
        {"sample_id": "b", "role": "pos", "labels": {"fall_height": 1}, "head_mask": ["fall_height"]},
        {"sample_id": "c", "role": "pos", "labels": {"other": 1}, "head_mask": ["other"]},
        {"sample_id": "d", "role": "neg", "labels": {"fall_height": 0, "other": 0}, "head_mask": ["fall_height", "other"]},
    ]
    st = ls.apply_fall_claude(heads, {"a": 0.1, "b": 0.0999, "c": 0.3, "d": 0.3}, mode="scenario")
    by = {h["sample_id"]: h for h in heads}
    assert by["a"]["labels"]["fall_height"] == 1 and by["b"]["head_mask"] == []
    assert "fall_height" not in by["c"]["labels"] and by["d"]["head_mask"] == ["other"]     # three-way for the rest
    assert st["fallpos_kept_1"] == 1 and st["fallpos_masked"] == 1 and st["pos_masked"] == 1 and st["neg_masked"] == 1
    heads2 = [{"sample_id": "a", "role": "pos", "labels": {"fall_height": 1}, "head_mask": ["fall_height"]}]
    ls.apply_fall_claude(heads2, {"a": 0.3})
    assert heads2[0]["head_mask"] == []                                                     # default mode unchanged


def test_trim_to_ratio_cuts_positives_site_balanced():
    from tools import label71407_style as ls
    heads, picked = [], []
    for i in range(30):                                   # 30 positives over 3 sites, 20 negatives
        sid = f"p{i}"
        heads.append({"sample_id": sid, "role": "pos", "labels": {"fall_height": 1}, "head_mask": ["fall_height"]})
        picked.append({"sample_id": sid, "site": str(i % 3), "sid": "N-01", "video": f"v{i}", "rank": 0, "stem": sid})
    for i in range(20):
        heads.append({"sample_id": f"n{i}", "role": "neg", "labels": {"fall_height": 0}, "head_mask": ["fall_height"]})
    org = {c: 0 for c in ls.CODES}
    org["fall_height"] = 215
    st = ls.trim_to_ratio(heads, picked, "fall_height", 1000, org)           # base 0.215 -> y <= 0.43*20/0.57 = 15
    kept = [h for h in heads if h["labels"].get("fall_height") == 1]
    assert st["max_positives"] == 15 and len(kept) == 15 and st["trimmed"] == 15
    assert sorted(st["taken_by_site"].values()) == [5, 5, 5]
    assert ls.trim_to_ratio(heads, picked, "fall_height", 1000, org) is None    # already within 2.0
