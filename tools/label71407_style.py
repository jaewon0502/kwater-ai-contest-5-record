"""Organizer-style labels for AI Hub 71407 frames (labeler L1'), from the label JSONs and the candidate list.

    PYTHONDONTWRITEBYTECODE=1 06_코드/.venv/bin/python -I -B 06_코드_next/tools/label71407_style.py \
        --labels <라벨 JSON 폴더> --candidates <후보목록 CSV> --out <출력 폴더> \
        [--images <사진 폴더> --write-crops [--claude-list FILE]] [--extra-codes FILE] \
        [--fall-claude FILE [--fall-claude-soft]] [--cap CODE=N | negative=N] [--zip-sizes 파일목록 CSV] \
        [--keep-list 후보목록_L1p.csv] [--compare-heads L1/head_labels.jsonl]

Spec: planning session 12/1 (02_검증/주최스타일_20261201/style_review.md part B, 다음개선_조사_20261201/res_final.md
item 4) and its decisions of 12/1 (struck out, five Y scenarios out, N-07/26/30 out, positive and negative caps, no
weight field, keep-list; then the photo flow below). The L1 labeler folder (02_검증/외부데이터_라벨링_20261130:
label_71407.py, mapping_71407.py, common.py) is imported read-only for JSON parsing, the scenario table, the
train_ext target builder and the photo statistics; nothing there is changed. Photos are opened only with --images
(crops, view copies and image checks; nothing looks at them). Outputs hold ids, codes, boxes and counts only.

Photo flow after the download (run from the project root, 수자원공사 AI 안전대회)
  받기_71407.py --keep-list 02_검증/외부라벨_주최식_20261201/후보목록_L1p_20261201.csv extracts only the listed photos,
  flat, into a folder named after each source ZIP where the ZIP was unpacked:
    <LBL>/Training/01.원천데이터/TS_5대사고유형_..._<scenario>/<stem>.jpg and <LBL>/Validation/01.원천데이터/VS_.../<stem>.jpg
  so --images is the labels root itself (only .jpg/.jpeg/.png files are indexed, by file stem).

    LBL="00_원자료/aihub_71407/227.건설_현장_위험_상태_판단_데이터/01-1.정식개방데이터"
    OUT="02_검증/외부라벨_주최식_20261201"
    # (A) crops + Claude view copies and frame list (the keep-list is the candidate universe: nothing is replaced)
    PYTHONDONTWRITEBYTECODE=1 06_코드/.venv/bin/python -I -B 06_코드_next/tools/label71407_style.py \
        --labels "$LBL" --candidates "$OUT/후보목록_L1p_20261201.csv" --images "$LBL" --write-crops \
        --claude-list "$OUT/claude_frames.jsonl" --out "$OUT"
    # (B) planning session: Claude fall labeler on $OUT/claude_frames.jsonl -> $OUT/claude_fall.jsonl,
    #     one line {"frame_id": ..., "p_fall": 0..1} per frame (frame_id as given in the list)
    # (C) final labels: the same command plus the fall file
    PYTHONDONTWRITEBYTECODE=1 06_코드/.venv/bin/python -I -B 06_코드_next/tools/label71407_style.py \
        --labels "$LBL" --candidates "$OUT/후보목록_L1p_20261201.csv" --images "$LBL" --write-crops \
        --claude-list "$OUT/claude_frames.jsonl" --out "$OUT" --fall-claude "$OUT/claude_fall.jsonl"
    # (D) trainer-side check of the final outputs and crops
    cd 06_코드_next && PYTHONDONTWRITEBYTECODE=1 KW_DATA_DIR=../06_코드/data .venv/bin/python -I -B tools/ext27_check.py \
        --heads "../$OUT/head_labels.jsonl" --train "../$OUT/train_ext.jsonl" --images "../$OUT/crops" \
        --image-mode crop --json "../$OUT/manifest_mac.json"
  The Claude list is written before --fall-claude is applied, so (C) rewrites the same list and view copies.

Rules
  1. scenario  every kept scenario has ONE core code (mapping_71407.S[sid]['code']), Y on its positive frames;
               every other header code is masked (left out of head_mask: unknown, no loss).
  2. drops     doubtful N-11, 12, 13, 14, 16, 24, 41, 43; every fire scenario (N/Y-31..40); the crane N-20;
               N-07, N-26, N-30 (their code decisions flip when a fold is left out, see 8); every scenario whose core
               code is struck_by_lifting (V4(e): 28 positive videos < 30), so struck is masked in every external row;
               the mapping's own drops (signalman, caution work, Y-10, ...). A Y scenario whose N partner is dropped
               gives nothing.
  3. negatives frames of the paired Y scenario of a kept positive scenario (mapping role 'neg'), except Y-26, Y-28,
               Y-30, Y-45, Y-47 (people next to a machine: the organizer tends to call that `other`). Labeled 0 on
               fall_height and other; the other six codes are masked. At most 450 negatives, chosen by the same
               site water-filling as the positives (rule 6): uncapped, site 26 held 38% of the negatives but 14% of
               the positives, so "looks like site 26" would teach "no hazard". Negatives are not written to
               train_ext.jsonl: a no_visible_hazard target would claim all eight codes absent.
  4. frames    the scenario's key object is annotated; a positive needs a situation box >= --min-area of the frame;
               the frame must be on the candidate list (the photos that will be downloaded); per video at most
               --per-video frames >= --min-gap s apart, taken in candidate rank order (label_71407.py's rule).
               With --images the checks run after the caps (rule 6) on the selected frames only: a frame whose
               photo is missing, unreadable, blurry (--min-sharp) or badly exposed is dropped, then within each
               (scenario, site) a frame whose dHash is within --dhash-dist of a better-ranked kept frame is dropped
               as a near-duplicate. A dropped frame is never replaced, so with the keep-list as --candidates the
               result is the keep-list minus the dropped frames (listed by reason in the report).
  5. crop      crop_box(): the situation box grown by --crop-margin of its size per side, at least --crop-min-h of
               the frame height, in a 4:3 window centred on the box and shifted inside the frame. If the grown box
               is wider than the tallest 4:3 window, the window keeps the full height and widens to the box, up to
               16:9 (mode 'wide'). Pixel [x1, y1, x2, y2]. Defaults: margin 0.05, min height 0.5 (540 px of 1080:
               a 720x540 crop is about the trainer's max_pixels 393,216, so no crop is upscaled). The situation
               boxes are already large (median 1,033 px wide on the real selection); L1's margin 0.3 would push 59%
               of the frames out of 4:3, 0.05 leaves 34% wide (box alone: 28%), and small boxes get their context
               from the minimum height.
  6. caps      cap_frames(): positives of fall_height <= 224 and other <= 168 frames (the organizer's positive
               counts), negatives <= 450 frames (one group); --cap CODE=N / negative=N overrides. Site balance
               comes from the selection, not from weights:
               water_fill() gives every site an equal share of the cap (integer floor); a site with fewer frames
               than its share keeps them all and its unused room is shared again among the remaining sites; the
               last remainder (fewer frames than sites) goes one frame each to the sites with the most frames left,
               ties by site id. Inside a site, frames are taken round-robin over its scenarios (sorted by id), and
               inside a scenario round-robin over its videos (sorted by video id), each video in candidate rank order
               (first every video's best frame, then the second, ...), so a site spends its share on as many
               scenarios and videos as possible; the per-video cap of rule 4 still holds.
               Everything is sorted, so the result is reproducible.
  7. prior     per code: external positive share among known rows vs the organizer base rate (codes counted in
               the provided train.jsonl, 1,044 rows); ratio outside 0.5-2.0 is flagged. The review's mixed ratio
               r_c = P(Y | known, provided + external) / P(Y | provided) is reported alongside.
  8. leak      mapping_leak_check(): the hand table cites scene-word -> code counts over all organizer rows. For
               each kept positive scenario with such a cue (and, for the record, the ones dropped by rule 2 for the
               leak or for struck), the plurality code among organizer hazard entries whose evidence holds a cue is
               recomputed from the rows of folds != k (folds_v1_k3_seed42.json); a fold whose plurality differs
               from the all-row plurality is a flip, and a flip whose plurality is a tie is marked as a tie.
               Scenarios decided without organizer counts are listed as hand (0 flips by construction).
  9. extras    --extra-codes FILE (off by default): JSONL lines {"sample_id": ..., "codes": [...]}. Each code is
               merged as an extra Y label (added to head_mask); struck_by_lifting is skipped (masked everywhere).
               A code the frame already has as 0 is a conflict and becomes masked.
 10. fall      --fall-claude FILE (off by default, applied after the extras): JSONL lines {"frame_id", "p_fall": 0..1};
               frame_id is the sample_id or the opaque id of the Claude list. Positive-scenario frame: p >= 0.5 ->
               fall_height 1, p < 0.1 -> 0 (both in head_mask), otherwise masked (a frame left with no supervised
               code is dropped). Negative (paired Y) frame: p >= 0.5 drops the frame (claude_fall_on_negative),
               p < 0.1 keeps fall_height 0, otherwise fall_height is masked (other stays 0). With --fall-claude-soft
               a masked cell keeps "soft": {"fall_height": p} (load_external ignores unknown fields). Frames not in
               the file keep the rules above. Counts per rule go to report.json (fall_claude).
 10b. fall     --fall-claude-mode scenario (12/02, the user's judgement): fall-positive scenario frames keep fall = 1
               when p >= 0.1 and get fall masked when p < 0.1; other frames as rule 10. Then, if the fall share
               exceeds 2.0 x the organiser base rate, positives are cut site-balanced (water_fill + site_order) to the
               largest count that fits (trim_to_ratio); report.json ratio_trim.
 11. other     --other-claude FILE (off by default, applied after --fall-claude): JSONL lines {"frame_id", "p_other"};
               an other-positive frame with p < 0.1 has other masked (no code left -> dropped); other positives keep 1;
               a negative frame with p >= 0.75 is dropped, otherwise other stays 0. The 0.1 cut was fixed beforehand,
               0.75 was picked on fold 0 (optimistic). Counts go to report.json (other_claude).
 11. claude    --claude-list FILE (needs --images --write-crops): one line per output frame, sorted by frame_id:
               {"frame_id", "image": absolute path of <out>/claude_view/<frame_id>.jpg, "width", "height"}. The view
               copy is the crop resized (aspect kept, never enlarged) to width*height <= --claude-view-px (393,216,
               the student resolution of the earlier Claude labeling), JPEG quality 92, no EXIF. Nothing in a line
               reveals the label. By default frame_id is opaque ("f" + 16 hex of sha256(sample_id)), because the
               sample_id holds the scenario id (N-xx / Y-xx) and the accident-type letter; the opaque -> sample_id
               map goes to <out>/claude_id_map.jsonl, which must not be shown to the labeler. --claude-ids sample
               uses the sample_id instead.
  After 9-10 a frame whose positive set no longer matches its train_ext target leaves train_ext.jsonl (no text
  for the changed code), and a frame left with an empty head_mask is dropped (load_external refuses it).

Outputs (in --out)
  head_labels.jsonl  one line per frame: sample_id, image, source, group (site), head_mask, labels, in_train_ext,
                     plus scenario, role, code, video, site, t, split, zip, rank, box, crop_box, crop_mode,
                     crop_aspect, size (and extra_codes / masked_by_extra, fall_claude / soft when those files are
                     given). No weight field: the trainer does not read one.
  train_ext.jsonl    positives in the provided train.jsonl format (sample_id, image, target, notes); the target
                     text is a format placeholder from mapping_71407 (training is header-only).
  report.json, report.md (count_report.md if report.md cannot be written)   counts only, incl. the source ZIPs
                     needed and their size from --zip-sizes.
  crops/<sample_id>.jpg  only with --images --write-crops; claude_view/<frame_id>.jpg and the --claude-list file
                     (+ claude_id_map.jsonl) only with --claude-list.
  --keep-list FILE   the candidate file's header and the lines of the final frames, byte for byte (same columns,
                     order, encoding and line ends as the candidate list), for 받기_71407.py --keep-list.
"""
import argparse
import codecs
import collections
import csv
import hashlib
import importlib
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True        # -I ignores PYTHONDONTWRITEBYTECODE; write no .pyc anywhere
REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from kw.rt.codes import MAJOR_CODES  # noqa: E402

LABELING_DIR = Path(os.environ.get("KW_LABELING_DIR") or PROJECT / "02_검증" / "외부데이터_라벨링_20261130")
DATA_DIR = Path(os.environ.get("KW_DATA_DIR") or PROJECT / "06_코드" / "data")
ORGANIZER_TRAIN = DATA_DIR / "train_fmt" / "v1h_v1c" / "train.jsonl"
FOLDS = REPO / "splits" / "folds_v1_k3_seed42.json"
ZIP_SIZES = PROJECT / "02_검증" / "토큰개선_20261130" / "aihub71407" / "파일목록_20261130.csv"

CODES = tuple(MAJOR_CODES)
DOUBTFUL = frozenset({"N-11", "N-12", "N-13", "N-14", "N-16", "N-24", "N-41", "N-43"})
CRANE = "N-20"
LEAK_DROPPED = frozenset({"N-07", "N-26", "N-30"})
EXCLUDED_CODES = frozenset({"struck_by_lifting"})          # masked in every external row
NEG_EXCLUDED = frozenset({"Y-26", "Y-28", "Y-30", "Y-45", "Y-47"})
NEG_CODES = tuple(c for c in CODES if c in ("fall_height", "other"))
NEG_GROUP = "negative"
CAPS = {"fall_height": 224, "other": 168,                  # organizer positives per code (train.jsonl, 1,044 rows)
        NEG_GROUP: 450}                                    # all negatives together (planning session 12/1)
PRIOR_BAND = (0.5, 2.0)
FORBIDDEN_PAIRS = (("fall_height", "electrical_energy"), ("fall_height", "caught_in_machine"),
                   ("caught_in_machine", "struck_by_lifting"))   # style_review.md R3, assertion only
SOURCE, LABELER = "aihub-71407", "L1prime"
A43, A169 = 4 / 3, 16 / 9

# Scene words behind each positive scenario's code (mapping_71407.py docstring and `why`).
# cited: the mapping quotes an organizer count for the word; reconstructed: the word is named without a count.
LEAK_CUES = {
    "N-01": (("작업발판",), "cited"), "N-02": (("개구부", "작업발판"), "cited"), "N-03": (("개구부",), "cited"),
    "N-04": (("개구부", "안전난간"), "cited"), "N-05": (("안전난간",), "cited"), "N-07": (("이동식",), "reconstructed"),
    "N-08": (("사다리",), "cited"), "N-09": (("사다리",), "cited"), "N-10": (("사다리",), "cited"),
    "N-15": (("적재", "낙하"), "reconstructed"), "N-17": (("인양",), "cited"), "N-26": (("차량",), "reconstructed"),
    "N-28": (("굴착기", "굴삭기"), "cited"), "N-30": (("차량",), "reconstructed"), "N-42": (("붕괴", "거푸집"), "cited"),
    "N-45": (("전도",), "cited"), "N-47": (("전도",), "cited"),
}
LEAK_HAND = {"N-06": "OSH-43 조문 근거(주최 행 집계 없음)", "N-44": "말비계 주최 행 0건, 추론만"}


# ------------------------------------------------------------------ L1 helpers (read-only import)

def load_l1(labeling_dir=LABELING_DIR):
    """label_71407 (parse, _union, build_target, image checks, M = mapping, common), imported without writing .pyc."""
    sys.dont_write_bytecode = True
    folder = str(Path(labeling_dir).resolve())
    if not (Path(folder) / "label_71407.py").is_file():
        raise SystemExit(f"라벨링 폴더에 label_71407.py 가 없습니다: {folder}")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module("label_71407")


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ 1-3. scenarios

def is_fire(sid, spec):
    return (sid[:2] in ("N-", "Y-") and 31 <= int(sid[2:]) <= 40) or spec.get("code") == "fire_explosion"


def scenario_plan(S):
    """sid -> {'role': 'pos' | 'neg' | 'drop', 'code': core code (pos/neg), 'reason': drop reason}."""
    plan = {}
    for sid, spec in S.items():
        if not sid.startswith("N-"):
            continue
        if is_fire(sid, spec):
            reason = "fire"
        elif sid == CRANE:
            reason = "crane_n20"
        elif sid in DOUBTFUL:
            reason = "doubtful"
        elif sid in LEAK_DROPPED:
            reason = "leak_dropped"
        elif spec.get("code") in EXCLUDED_CODES:
            reason = "struck_dropped"
        elif spec["role"] != "pos":
            reason = "mapping_drop"
        else:
            plan[sid] = {"role": "pos", "code": spec["code"], "reason": ""}
            continue
        plan[sid] = {"role": "drop", "code": spec.get("code"), "reason": reason}
    for sid, spec in S.items():
        if sid.startswith("N-"):
            continue
        pair = plan.get("N-" + sid[2:]) if sid.startswith("Y-") else None
        if sid.startswith("Y-") and is_fire(sid, spec):
            reason = "fire"
        elif spec["role"] != "neg":
            reason = "mapping_drop"
        elif sid in NEG_EXCLUDED:
            reason = "neg_excluded"
        elif not pair or pair["role"] != "pos":
            reason = "pair_dropped"
        else:
            if spec["code"] != pair["code"]:
                raise SystemExit(f"{sid}: 짝 코드 {spec['code']} 가 N 쪽 {pair['code']} 와 다릅니다")
            plan[sid] = {"role": "neg", "code": pair["code"], "reason": ""}
            continue
        plan[sid] = {"role": "drop", "code": spec.get("code"), "reason": reason}
    return plan


# ------------------------------------------------------------------ 4. frames

def scan_labels(L, labels_dir, plan, bbox_format, min_area, drops):
    """Parse every label JSON; keep frames of kept scenarios that pass the key-object and box filters."""
    fmt_stats, seen, kept, n_json = collections.Counter(), collections.Counter(), {}, 0
    for root, dirs, files in os.walk(labels_dir):
        dirs.sort()
        for f in sorted(files):
            if not f.lower().endswith(".json"):
                continue
            n_json += 1
            try:
                rec = L.parse(os.path.join(root, f), bbox_format, fmt_stats)
            except (OSError, ValueError, AttributeError, TypeError):
                drops["?"]["bad_json"] += 1
                continue
            sid = rec["sid"]
            seen[sid] += 1
            p = plan.get(sid)
            if p is None:
                drops[sid or "?"]["scenario_unknown"] += 1
                continue
            if p["role"] == "drop":
                drops[sid][p["reason"]] += 1
                continue
            key = L.M.S[sid]["key"]
            if not any(rec["classes"].get(k) for k in key):
                drops[sid]["no_key_object"] += 1
                continue
            box = rec["sit_box"] or L._union(rec["obj_boxes"], key)
            area = 0.0
            if box:
                area = max(0.0, (box[2] - box[0]) * (box[3] - box[1])) / (rec["W"] * rec["H"])
            if p["role"] == "pos" and (not box or area < min_area):
                drops[sid]["small_or_no_region"] += 1
                continue
            if rec["stem"] in kept:
                drops[sid]["duplicate_stem"] += 1
                continue
            rec["obj_boxes"] = {k: rec["obj_boxes"][k] for k in key if k in rec["obj_boxes"]}
            del rec["classes"]
            rec.update(role=p["role"], code=p["code"], box=box, area=min(area, 1.0))
            kept[rec["stem"]] = rec
    return kept, seen, n_json, fmt_stats


def read_candidates(path):
    """stem -> candidate row (split, scenario, zip, stem, ext, video, site, rank:int)."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    need = {"split", "scenario", "zip", "stem", "ext", "video", "site", "rank"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"{path}: 후보 목록 열이 {sorted(need)} 와 다릅니다")
    cand = {}
    for r in rows:
        if r["stem"] in cand:
            raise SystemExit(f"{path}: stem {r['stem']} 이 두 번 나옵니다")
        cand[r["stem"]] = dict(r, rank=int(r["rank"]))
    return cand


IMAGE_EXT = (".jpg", ".jpeg", ".png")


def image_index(root):
    """{lower-case file stem: path} of the photos under root (other files, e.g. label JSONs, are ignored)."""
    index = {}
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMAGE_EXT:
                index.setdefault(stem.lower(), os.path.join(folder, f))
    return index


def sample_id_of(stem):
    return "AH71407_" + re.sub(r"[^0-9A-Za-z_-]", "_", stem)


def image_check(L, rec, index, min_sharp):
    """'' if the photo is usable (sets rec['image_path'], rec['dhash']), else the drop reason."""
    path = index.get(rec["stem"].lower())
    if not path:
        return "missing_image"
    try:
        st = L.image_stats(path)
    except OSError:
        return "unreadable_image"
    if st["sharp"] < min_sharp:
        return "blurry"
    if not 35 <= st["mean"] <= 225:
        return "exposure"
    rec["image_path"], rec["dhash"] = path, st["dhash"]
    return ""


def image_filter(L, picked, args, drops):
    """Photo checks on the selected frames, no replacement: missing / unreadable / blurry / exposure, then dHash
    near-duplicates within (scenario, site), better candidate rank kept first."""
    index = image_index(args.images)
    dropped = collections.defaultdict(list)
    ok = []
    for r in sorted(picked, key=lambda r: (r["sid"], r["video"], r["rank"], r["stem"])):
        reason = image_check(L, r, index, args.min_sharp)
        if reason:
            drops[r["sid"]][reason] += 1
            dropped[reason].append(sample_id_of(r["stem"]))
        else:
            ok.append(r)
    out = []
    groups = collections.defaultdict(list)
    for r in ok:
        groups[(r["sid"], r["site"])].append(r)
    for key in sorted(groups):
        hashes = []
        for r in sorted(groups[key], key=lambda r: (r["rank"], r["video"], r["stem"])):
            if args.dhash_dist >= 0 and any(bin(r["dhash"] ^ h).count("1") <= args.dhash_dist for h in hashes):
                drops[r["sid"]]["near_duplicate"] += 1
                dropped["near_duplicate"].append(sample_id_of(r["stem"]))
                continue
            hashes.append(r["dhash"])
            out.append(r)
    return out, {"checked": len(picked), "kept": len(out), "photos_indexed": len(index),
                 "dropped": {k: sorted(v) for k, v in sorted(dropped.items())},
                 "dropped_counts": {k: len(v) for k, v in sorted(dropped.items())}}


def select_frames(kept, cand, args, drops):
    """At most --per-video frames per (scenario, video), >= --min-gap s apart, in candidate rank order."""
    by_video = collections.defaultdict(list)
    for stem, rec in kept.items():
        c = cand.get(stem)
        if c is None:
            drops[rec["sid"]]["not_in_candidates"] += 1
            continue
        rec.update(split=c["split"], zip=c["zip"], rank=c["rank"])
        by_video[(rec["sid"], rec["video"])].append(rec)
    picked_all = []
    for key in sorted(by_video):
        picked = []
        for r in sorted(by_video[key], key=lambda r: (r["rank"], r["stem"])):
            if len(picked) >= args.per_video or (r["t"] is not None and any(
                    p["t"] is not None and abs(p["t"] - r["t"]) < args.min_gap for p in picked)):
                drops[r["sid"]]["video_cap"] += 1
                continue
            picked.append(r)
        picked_all += picked
    return picked_all


# ------------------------------------------------------------------ 6. positive caps

def water_fill(avail, cap):
    """{site: frames taken} for a cap: equal integer shares; a site with fewer frames keeps all and its unused room
    is shared again; the remainder goes one each to the sites with the most frames left (ties by site id)."""
    if sum(avail.values()) <= cap:
        return dict(avail)
    take, active, room = {}, sorted(avail), cap
    while active:
        share = room // len(active)
        small = [s for s in active if avail[s] <= share]
        if small:
            for s in small:
                take[s] = avail[s]
                room -= avail[s]
            active = [s for s in active if s not in small]
            continue
        for s in active:
            take[s] = share
        room -= share * len(active)
        for s in sorted(active, key=lambda s: (-(avail[s] - share), s))[:room]:
            take[s] += 1
        break
    return take


def _round_robin(lists):
    return [lst[i] for i in range(max(map(len, lists), default=0)) for lst in lists if i < len(lst)]


def site_order(recs):
    """A site's frames: round-robin over its scenarios (sorted by id); inside a scenario round-robin over its videos
    (sorted by video id), each video in candidate rank order. No scenario or video of the site is skipped while
    another one gives a second frame."""
    by_sid = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        by_sid[r["sid"]][r["video"]].append(r)
    per_sid = [_round_robin([sorted(vids[v], key=lambda r: (r["rank"], r["stem"])) for v in sorted(vids)])
               for _, vids in sorted(by_sid.items())]
    return _round_robin(per_sid)


def cap_group(r):
    """The cap group of a frame: its core code for a positive, NEG_GROUP for every negative."""
    return r["code"] if r["role"] == "pos" else NEG_GROUP


def cap_frames(picked, caps, drops):
    """Keep at most caps[group] frames per capped group, site-balanced (water_fill + site_order)."""
    out = [r for r in picked if cap_group(r) not in caps]
    stats = {}
    for code in sorted(caps):
        by_site = collections.defaultdict(list)
        for r in picked:
            if cap_group(r) == code:
                by_site[r["site"]].append(r)
        take = water_fill({s: len(v) for s, v in by_site.items()}, caps[code])
        kept_n = 0
        for site in sorted(by_site):
            order = site_order(by_site[site])
            out += order[:take[site]]
            kept_n += take[site]
            for r in order[take[site]:]:
                drops[r["sid"]]["over_cap"] += 1
        stats[code] = {"cap": caps[code], "available": sum(len(v) for v in by_site.values()), "taken": kept_n,
                       "available_by_site": {s: len(by_site[s]) for s in sorted(by_site)},
                       "taken_by_site": {s: take[s] for s in sorted(by_site)}}
    return out, stats


# ------------------------------------------------------------------ 5. crop

def crop_box(box, W, H, margin=0.05, min_h=0.5):
    """([x1, y1, x2, y2] ints inside the frame, mode). mode: '4:3' (exact 4:3), 'wide' (full height, 4:3 < aspect
    <= 16:9, contains the grown box), 'box_cut' (the grown box cannot fit even at 16:9; largest window centred on
    it), 'no_box' (no region: the tallest centred 4:3 window)."""
    hmax = min(H, int(W * 3 / 4))
    hmax -= hmax % 3                                   # tallest 4:3 window with integer sides
    if not box:
        ch, cw, cx, cy, mode = hmax, hmax // 3 * 4, W / 2, H / 2, "no_box"
    else:
        x1, y1, x2, y2 = max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        gx1, gx2 = max(0.0, x1 - margin * bw), min(float(W), x2 + margin * bw)
        gy1, gy2 = max(0.0, y1 - margin * bh), min(float(H), y2 + margin * bh)
        gw, gh = gx2 - gx1, gy2 - gy1
        cx, cy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
        need = max(gh, gw * 3 / 4, min_h * H)
        ch = 3 * math.ceil(need / 3 - 1e-9)
        if ch <= hmax:
            cw, mode = ch // 3 * 4, "4:3"
        elif W >= H * A43 and gh <= H:
            ch = H
            lo, hi = math.ceil(H * A43), min(W, math.floor(H * A169))
            cw = min(max(math.ceil(gw - 1e-9), lo), hi)
            mode = "wide" if cw >= gw - 1e-6 else "box_cut"
        else:
            ch, cw, mode = hmax, hmax // 3 * 4, "box_cut"
    x0 = min(max(0, round(cx - cw / 2)), W - cw)
    y0 = min(max(0, round(cy - ch / 2)), H - ch)
    return [int(x0), int(y0), int(x0 + cw), int(y0 + ch)], mode


def site_shares(rows):
    """Top site by frames and its share (counts only)."""
    if not rows:
        return None
    n = collections.Counter(r["site"] for r in rows)
    top = max(n, key=lambda s: (n[s], s))
    return {"top_site": top, "share": round(n[top] / len(rows), 4), "n_sites": len(n)}


# ------------------------------------------------------------------ 7. prior

def organizer_counts(path):
    """(rows, {code: rows carrying it}) from the provided train.jsonl ('codes' field; counts only)."""
    rows = _jsonl(path)
    counts = collections.Counter()
    for r in rows:
        if "codes" not in r:
            raise SystemExit(f"{path}: 'codes' 필드가 없는 행이 있습니다")
        counts.update(set(r["codes"]))
    return len(rows), {c: counts.get(c, 0) for c in CODES}


def prior_check(heads, n_org, org_counts, band=PRIOR_BAND):
    out = {}
    for c in CODES:
        known = [h for h in heads if c in h["head_mask"]]
        base = org_counts[c] / n_org if n_org else 0.0
        entry = {"known": len(known), "y": 0, "ext_share": None, "org_y": org_counts[c], "base_rate": round(base, 4),
                 "ratio": None, "flag": False, "mixed_ratio": None, "mixed_flag": False}
        if known:
            y = sum(h["labels"][c] for h in known)
            share = y / len(known)
            ratio = share / base if base > 0 else math.inf
            mixed = ((org_counts[c] + y) / (n_org + len(known))) / base if base > 0 else math.inf
            entry.update(y=y, ext_share=round(share, 4), ratio=round(ratio, 3), flag=not band[0] <= ratio <= band[1],
                         mixed_ratio=round(mixed, 3), mixed_flag=not band[0] <= mixed <= band[1])
        out[c] = entry
    return out


# ------------------------------------------------------------------ 8. mapping leak (F1)

def _top(counter):
    if not counter:
        return "none_found"
    best = max(counter.values())
    tops = sorted(c for c, n in counter.items() if n == best)
    return tops[0] if len(tops) == 1 else "tie:" + "+".join(tops)


def mapping_leak_check(org_path, folds_path, plan, cues=LEAK_CUES, hand=LEAK_HAND):
    """Recompute each positive scenario's cue-plurality code without fold k; count flips (ties marked). Counts only.
    Kept positives decide the leak; scenarios dropped for the leak or for struck are listed for the record."""
    rows = _jsonl(org_path)
    with open(folds_path, encoding="utf-8") as fh:
        fold_of = json.load(fh)["fold_of"]
    entries, fold_mismatch, no_fold = [], 0, 0
    for r in rows:
        k = fold_of.get(r.get("sample_id"))
        if k is None:
            no_fold += 1
        elif "fold_k3" in r and r["fold_k3"] != k:
            fold_mismatch += 1
        target = r["target"]
        obj = json.loads(target[target.find("{"):]) if isinstance(target, str) else target
        hz = obj.get("hazards") or []
        items = [(h["code"], h.get("evidence") or "") for h in hz] if isinstance(hz, list) else \
            [(c, (h or {}).get("evidence") or "") for c, h in hz.items()]
        note = "" if items else (obj.get("scene_note") or obj.get("scene_evidence") or "")
        entries.append((k, items, note))
    folds = sorted({k for k, _, _ in entries if k is not None})

    def tally(words, skip=None):
        cnt, none = collections.Counter(), 0
        for k, items, note in entries:
            if skip is not None and k == skip:
                continue
            for code, ev in items:
                if any(w in ev for w in words):
                    cnt[code] += 1
            if note and any(w in note for w in words):
                none += 1
        return cnt, none

    listed = sorted(s for s, p in plan.items()
                    if p["role"] == "pos" or p["reason"] in ("leak_dropped", "struck_dropped"))
    result, details = {}, []
    for sid in listed:
        status = "kept" if plan[sid]["role"] == "pos" else plan[sid]["reason"]
        mapped = plan[sid]["code"]
        if sid not in cues:
            result[sid] = {"mapped": mapped, "status": status, "basis": "hand",
                           "why": hand.get(sid, "주최 행 집계 인용 없음"), "flips": 0, "tie_flips": 0}
            continue
        words, basis = cues[sid]
        cnt, none = tally(words)
        dec_all = _top(cnt)
        by_fold = [_top(tally(words, skip=k)[0]) for k in folds]
        flips = [(k, d) for k, d in zip(folds, by_fold) if d != dec_all]
        for k, d in flips:
            details.append({"scenario": sid, "status": status, "fold_left_out": k, "decision": d,
                            "decision_all": dec_all, "tie": d.startswith("tie:")})
        result[sid] = {"mapped": mapped, "status": status, "basis": basis, "cues": list(words),
                       "all_counts": dict(cnt.most_common()), "none_count": none, "decision_all": dec_all,
                       "decision_without_fold": by_fold, "flips": len(flips),
                       "tie_flips": sum(d.startswith("tie:") for _, d in flips),
                       "all_rows_agree_with_mapping": dec_all == mapped}
    kept = {s: v for s, v in result.items() if v["status"] == "kept"}
    derived = [s for s, v in kept.items() if v["basis"] != "hand"]
    return {"rows": len(rows), "folds": folds, "fold_mismatch_vs_row": fold_mismatch, "rows_without_fold": no_fold,
            "scenarios": result, "flip_details": details, "derived": len(derived), "hand": len(kept) - len(derived),
            "flips_total": sum(v["flips"] for v in kept.values()),
            "tie_flips_total": sum(v["tie_flips"] for v in kept.values()),
            "scenarios_flipped": sorted(s for s, v in kept.items() if v["flips"]),
            "flips_dropped": sum(v["flips"] for s, v in result.items() if s not in kept),
            "tie_flips_dropped": sum(v["tie_flips"] for s, v in result.items() if s not in kept),
            "all_rows_disagree": sorted(s for s in derived if not kept[s]["all_rows_agree_with_mapping"])}


# ------------------------------------------------------------------ 9. extra codes

def read_extra_codes(path):
    """{sample_id: [codes]} from JSONL lines {"sample_id": str, "codes": [code, ...]}; unknown codes are errors."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            sid, codes = d.get("sample_id"), d.get("codes")
            if not isinstance(sid, str) or not isinstance(codes, list):
                raise ValueError(f"{path}:{i}: sample_id(str) 와 codes(list) 가 필요합니다")
            bad = [c for c in codes if c not in CODES]
            if bad:
                raise ValueError(f"{path}:{i}: 머리줄 코드가 아닙니다 {bad}")
            out.setdefault(sid, []).extend(codes)
    return out


def merge_extra_codes(heads, extra):
    """Merge extra Y codes in place; returns counts. A known 0 that an extra calls Y becomes masked; excluded codes
    (struck_by_lifting) are skipped."""
    stats = collections.Counter()
    by_id = {h["sample_id"]: h for h in heads}
    stats["unknown_frame"] = sum(1 for s in extra if s not in by_id)
    for sid in sorted(set(extra) & set(by_id)):
        h = by_id[sid]
        added = []
        for c in dict.fromkeys(extra[sid]):
            if c in EXCLUDED_CODES:
                stats["excluded_code"] += 1
            elif h["labels"].get(c) == 1:
                stats["already_y"] += 1
            elif h["labels"].get(c) == 0:
                del h["labels"][c]
                h["head_mask"].remove(c)
                h.setdefault("masked_by_extra", []).append(c)
                stats["conflict_masked"] += 1
            else:
                h["labels"][c] = 1
                h["head_mask"].append(c)
                added.append(c)
                stats["added_y"] += 1
        h["head_mask"] = [c for c in CODES if c in h["head_mask"]]
        h["labels"] = {c: h["labels"][c] for c in h["head_mask"]}
        if added:
            h["extra_codes"] = added
            stats["frames_changed"] += 1
    return dict(stats)


# ------------------------------------------------------------------ 10. fall cell from a Claude file

FALL, FALL_HI, FALL_LO = "fall_height", 0.5, 0.1
OTHER, OTHER_LO, OTHER_NEG_DROP = "other", 0.1, 0.75     # rule 11 (--other-claude; 0.75 picked on fold 0, optimistic)


def read_fall_claude(path):
    """{frame_id: p_fall} from JSONL lines {"frame_id": str, "p_fall": number in [0, 1]}; duplicates are errors."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            fid, p = d.get("frame_id"), d.get("p_fall")
            if not isinstance(fid, str) or isinstance(p, bool) or not isinstance(p, (int, float)) \
                    or not 0.0 <= p <= 1.0:
                raise ValueError(f"{path}:{i}: frame_id(str) 와 0~1 사이 p_fall 이 필요합니다")
            if fid in out:
                raise ValueError(f"{path}:{i}: frame_id {fid} 가 두 번 나옵니다")
            out[fid] = float(p)
    return out


def apply_fall_claude(heads, pfall, soft=False, alias=None, mode="threeway"):
    """Set the fall_height cell of every frame in `pfall` (rule 10); negatives with p >= 0.5 are dropped.
    `alias` maps Claude-list frame ids to sample_ids. mode "scenario" (12/02, the user's judgement: an ambiguous frame
    of a fall scenario is still a fall for training): a frame of a fall-positive scenario (fall = 1 before) keeps
    fall = 1 when p >= 0.1 and has fall masked when p < 0.1 (never taught 0); other frames follow the three-way rule."""
    stats = collections.Counter()
    by_id = {h["sample_id"]: h for h in heads}
    alias = alias or {}
    resolved = {}
    for fid, p in pfall.items():
        sid = fid if fid in by_id else alias.get(fid)
        if sid is None:
            stats["unknown_frame"] += 1
            continue
        if sid in resolved:
            raise ValueError(f"{fid}: 같은 프레임의 p_fall 이 두 번 있습니다")
        resolved[sid] = p
    stats["in_file"] = len(pfall)
    tag = {1: "1", 0: "0", None: "masked"}
    drop = set()
    for h in heads:
        p = resolved.get(h["sample_id"])
        if p is None:
            stats["frames_not_in_file"] += 1
            continue
        before = h["labels"].get(FALL)
        h["fall_claude"] = p
        if h["role"] == "neg":
            if p >= FALL_HI:
                drop.add(h["sample_id"])
                stats["claude_fall_on_negative"] += 1
                continue
            new = 0 if p < FALL_LO else None
            stats["neg_kept_0" if new == 0 else "neg_masked"] += 1
        elif mode == "scenario" and before == 1:
            new = 1 if p >= FALL_LO else None
            stats["fallpos_kept_1" if new == 1 else "fallpos_masked"] += 1
        else:
            new = 1 if p >= FALL_HI else 0 if p < FALL_LO else None
            stats["pos_to_1" if new == 1 else "pos_to_0" if new == 0 else "pos_masked"] += 1
        if new is None:
            h["labels"].pop(FALL, None)
            if FALL in h["head_mask"]:
                h["head_mask"].remove(FALL)
            stats["masked"] += 1
            if soft:
                h["soft"] = {FALL: p}
                stats["soft_kept"] += 1
        else:
            h["labels"][FALL] = new
            if FALL not in h["head_mask"]:
                h["head_mask"].append(FALL)
            stats["to_1" if new else "to_0"] += 1
        stats[f"rule_{tag[before]}_to_{tag[new]}"] += 1
        h["head_mask"] = [c for c in CODES if c in h["head_mask"]]
        h["labels"] = {c: h["labels"][c] for c in h["head_mask"]}
        if not h["head_mask"]:
            stats["no_code_left_dropped"] += 1           # removed by sync_rows
    heads[:] = [h for h in heads if h["sample_id"] not in drop]
    return dict(stats)


def read_other_claude(path):
    """{frame_id: p_other} from JSONL lines {"frame_id": str, "p_other": number in [0, 1], ...} (other keys, e.g. the
    per-run values and crop_ok flags, are ignored); duplicates are errors."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            fid, p = d.get("frame_id"), d.get("p_other")
            if not isinstance(fid, str) or isinstance(p, bool) or not isinstance(p, (int, float)) \
                    or not 0.0 <= p <= 1.0:
                raise ValueError(f"{path}:{i}: frame_id(str) 와 0~1 사이 p_other 가 필요합니다")
            if fid in out:
                raise ValueError(f"{path}:{i}: frame_id {fid} 가 두 번 나옵니다")
            out[fid] = float(p)
    return out


def apply_other_claude(heads, pother, alias=None):
    """Rule 11 (--other-claude, planning session 12/02): an other-positive frame (other = 1) with p_other < 0.1 has
    its other cell masked (a frame left with no supervised code is dropped by sync_rows); every other positive keeps
    other = 1. A negative frame with p_other >= 0.75 is dropped; otherwise other stays 0. Other frames are untouched."""
    stats = collections.Counter()
    by_id = {h["sample_id"]: h for h in heads}
    alias = alias or {}
    resolved = {}
    for fid, p in pother.items():
        sid = fid if fid in by_id else alias.get(fid)
        if sid is None:
            stats["unknown_frame"] += 1
            continue
        if sid in resolved:
            raise ValueError(f"{fid}: 같은 프레임의 p_other 가 두 번 있습니다")
        resolved[sid] = p
    stats["in_file"] = len(pother)
    drop = set()
    for h in heads:
        p = resolved.get(h["sample_id"])
        if p is None:
            stats["frames_not_in_file"] += 1
            continue
        h["other_claude"] = p
        if h["role"] == "neg":
            if p >= OTHER_NEG_DROP:
                drop.add(h["sample_id"])
                stats["other_claude_on_negative"] += 1
            else:
                stats["neg_other_kept"] += 1
            continue
        if h["labels"].get(OTHER) != 1:
            stats["pos_not_other"] += 1
            continue
        if p < OTHER_LO:
            h["labels"].pop(OTHER, None)
            if OTHER in h["head_mask"]:
                h["head_mask"].remove(OTHER)
            stats["pos_other_masked"] += 1
            if not h["head_mask"]:
                stats["no_code_left_dropped"] += 1        # removed by sync_rows
        else:
            stats["pos_other_kept"] += 1
    heads[:] = [h for h in heads if h["sample_id"] not in drop]
    return dict(stats)


def trim_to_ratio(heads, picked, code, n_org, org_counts, hi=None):
    """When the external positive share of `code` over its known rows exceeds hi × the organiser base rate, keep only
    the largest number of positives that fits (y <= hi·b·N / (1 − hi·b), N = known negatives), chosen site-balanced
    with the cap rule (water_fill + site_order over the frames' selection records); the others get `code` masked
    (frames left with no code are dropped by sync_rows). Returns the stats, or None when nothing was trimmed."""
    hi = PRIOR_BAND[1] if hi is None else hi
    base = org_counts[code] / n_org if n_org else 0.0
    pos = [h for h in heads if h["labels"].get(code) == 1]
    neg = sum(1 for h in heads if h["labels"].get(code) == 0)
    if not pos or base <= 0 or hi * base >= 1 or len(pos) / (len(pos) + neg) <= hi * base:
        return None
    max_y = int(hi * base * neg / (1 - hi * base))
    rec = {r["sample_id"]: r for r in picked if r.get("sample_id")}
    by_site = collections.defaultdict(list)
    for h in pos:
        by_site[rec[h["sample_id"]]["site"]].append(rec[h["sample_id"]])
    take = water_fill({s: len(v) for s, v in by_site.items()}, max_y)
    keep = set()
    for site in sorted(by_site):
        keep.update(r["sample_id"] for r in site_order(by_site[site])[:take[site]])
    trimmed = 0
    for h in pos:
        if h["sample_id"] not in keep:
            h["labels"].pop(code, None)
            if code in h["head_mask"]:
                h["head_mask"].remove(code)
            trimmed += 1
    return {"code": code, "positives_before": len(pos), "negatives": neg, "max_positives": max_y, "trimmed": trimmed,
            "taken_by_site": {s: take[s] for s in sorted(by_site)}}


def sync_rows(heads, trains):
    """Drop frames left with no supervised code; take a frame whose positive set no longer equals its train_ext
    target's hazards out of train_ext (load_external refuses both)."""
    target_codes = {t["sample_id"]: set(t["target"].get("hazards") or {}) for t in trains}
    empty = {h["sample_id"] for h in heads if not h["head_mask"]}
    left = set()
    for h in heads:
        if h["in_train_ext"] and h["sample_id"] not in empty:
            if {c for c, v in h["labels"].items() if v == 1} != target_codes.get(h["sample_id"]):
                h["in_train_ext"] = False
                left.add(h["sample_id"])
    heads[:] = [h for h in heads if h["sample_id"] not in empty]
    trains[:] = [t for t in trains if t["sample_id"] not in left | empty]
    return {"left_train_ext": len(left), "dropped_empty_mask": len(empty)}


# ------------------------------------------------------------------ rows

def claude_frame_id(sample_id, mode="opaque"):
    return sample_id if mode == "sample" else "f" + hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]


def build_rows(L, picked, args, laws, validate, drops):
    heads, trains, views = [], [], {}
    for r in sorted(picked, key=lambda r: (r["sid"], r["video"], r["rank"], r["stem"])):
        sid = r["sid"]
        spec = L.M.S[sid]
        r["sample_id"] = sample_id_of(r["stem"])
        image = os.path.relpath(r["image_path"], args.images) if r.get("image_path") else \
            "/".join(x for x in (r["rel_dir"], f"{r['stem']}.{r['ext']}") if x)
        crop, mode = crop_box(r["box"], r["W"], r["H"], args.crop_margin, args.crop_min_h)
        if r["role"] == "pos":
            mask, labels = [r["code"]], {r["code"]: 1}
            target = L.build_target(r, spec, laws)
            errs = validate(target) if validate else []
            if errs:
                drops[sid]["schema_error"] += 1
                continue
            trains.append({"sample_id": r["sample_id"], "image": image, "target": target, "notes": {
                "scene_note": f"AI Hub 71407 {sid} (현장 {r['site']}), 라벨러 L1'",
                "uncertainty": "시나리오의 핵심 코드 하나만 표시. 다른 코드는 모름. 문장은 형식 자리채움(머리줄만 학습)."}})
        else:
            mask, labels = list(NEG_CODES), {c: 0 for c in NEG_CODES}
        heads.append({
            "sample_id": r["sample_id"], "image": image, "source": SOURCE, "labeler": LABELER,
            "scenario": sid, "role": r["role"], "code": r["code"], "conf": spec.get("conf"),
            "labels": labels, "head_mask": mask, "in_train_ext": r["role"] == "pos",
            "site": r["site"], "group": f"aihub71407-site{r['site']}", "video": r["video"], "t": r["t"],
            "split": r["split"], "zip": r["zip"], "rank": r["rank"],
            "box": [round(x) for x in r["box"]] if r["box"] else None, "crop_box": crop, "crop_mode": mode,
            "crop_aspect": round((crop[2] - crop[0]) / (crop[3] - crop[1]), 4), "size": [r["W"], r["H"]],
        })
        if args.write_crops and r.get("image_path"):
            view = None
            if args.claude_list:
                fid = claude_frame_id(r["sample_id"], args.claude_ids)
                view = Path(args.out).resolve() / "claude_view" / f"{fid}.jpg"
            size = write_crop(r["image_path"], crop, r["W"], r["H"], Path(args.out) / "crops" / f"{r['sample_id']}.jpg",
                              view, args.claude_view_px)
            if view:
                views[r["sample_id"]] = {"frame_id": fid, "image": str(view), "width": size[0], "height": size[1]}
    ids = [h["sample_id"] for h in heads]
    if len(ids) != len(set(ids)):
        raise SystemExit("sample_id 가 겹칩니다")
    return heads, trains, views


def view_size(w, h, max_px):
    """Largest (w', h') with the same aspect, never enlarged, w' * h' <= max_px."""
    s = min(1.0, math.sqrt(max_px / (w * h)))
    return max(1, math.floor(w * s)), max(1, math.floor(h * s))


def write_crop(src, crop, W, H, dst, view=None, max_px=393216):
    """Save the crop (native resolution); with `view`, also a resized copy for the Claude labeler. Returns its size."""
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        sx, sy = im.width / W, im.height / H
        box = (round(crop[0] * sx), round(crop[1] * sy), round(crop[2] * sx), round(crop[3] * sy))
        cut = im.convert("RGB").crop(box)
    cut.save(dst, quality=92)
    if view is None:
        return None
    size = view_size(cut.width, cut.height, max_px)
    view.parent.mkdir(parents=True, exist_ok=True)
    (cut if size == cut.size else cut.resize(size, Image.LANCZOS)).save(view, quality=92)
    return size


def write_claude_list(heads, views, path, mode, out):
    """The Claude frame list (no label fields), sorted by frame_id; plus the id map for opaque ids."""
    rows = sorted((views[h["sample_id"]] for h in heads if h["sample_id"] in views), key=lambda v: v["frame_id"])
    _write_jsonl(path, [{"frame_id": v["frame_id"], "image": v["image"], "width": v["width"], "height": v["height"]}
                        for v in rows])
    if mode == "opaque":
        inv = {v["frame_id"]: sid for sid, v in views.items()}
        _write_jsonl(Path(out) / "claude_id_map.jsonl",
                     [{"frame_id": v["frame_id"], "sample_id": inv[v["frame_id"]]} for v in rows])
    return {"path": str(path), "rows": len(rows), "ids": mode, "without_view": sum(1 for h in heads if h["sample_id"] not in views),
            "max_px": max((v["width"] * v["height"] for v in rows), default=None)}


# ------------------------------------------------------------------ source ZIP sizes

def zip_sizes(heads, path):
    """Source ZIPs the selected frames need and their sizes (MB from the AI Hub file list; 원천 rows only)."""
    need = collections.Counter(h["zip"] for h in heads)
    split_of = {h["zip"]: h["split"] for h in heads}
    out = {"file": str(path) if path else None, "zips": len(need), "frames_by_split": dict(collections.Counter(
        h["split"] for h in heads)), "zips_by_split": dict(collections.Counter(split_of.values())), "mb_by_split": None,
        "gb_by_split": None, "mb_total": None, "gb_total": None, "missing_size": None, "per_zip": dict(sorted(need.items()))}
    if not path or not Path(path).is_file():
        return out
    sizes = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("kind", "원천") == "원천" and r.get("zip"):
                sizes[r["zip"]] = float(r["size_mb"])
    mb = collections.defaultdict(float)
    for z in need:
        if z in sizes:
            mb[split_of[z]] += sizes[z]
    total = sum(mb.values())
    out.update(mb_by_split={k: round(v) for k, v in sorted(mb.items())},
               gb_by_split={k: round(v / 1024, 2) for k, v in sorted(mb.items())},
               mb_total=round(total), gb_total=round(total / 1024, 2),
               missing_size=sorted(z for z in need if z not in sizes))
    return out


def write_keep_list(candidates_path, stems, dst):
    """Copy the candidate file's header and the lines whose stem is selected, byte for byte (BOM, column order,
    line ends and row order kept). Returns the number of rows written."""
    raw = Path(candidates_path).read_bytes()
    bom = raw.startswith(codecs.BOM_UTF8)
    lines = raw.decode("utf-8-sig").splitlines(keepends=True)
    col = next(csv.reader([lines[0]])).index("stem")
    rows = [ln for ln in lines[1:] if ln.strip() and next(csv.reader([ln]))[col] in stems]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes((codecs.BOM_UTF8 if bom else b"") + (lines[0] + "".join(rows)).encode("utf-8"))
    return len(rows)


# ------------------------------------------------------------------ report

def make_report(ctx):
    heads, plan = ctx["heads"], ctx["plan"]
    pos = [h for h in heads if h["role"] == "pos"]
    neg = [h for h in heads if h["role"] == "neg"]
    per_code = {}
    for c in CODES:
        p = [h for h in pos if h["code"] == c]
        if not p and c not in NEG_CODES:
            continue
        cap = ctx["cap_stats"].get(c) or {}
        avail = cap.get("available_by_site") or {}
        before = None
        if avail:
            top = max(avail, key=lambda s: (avail[s], s))
            before = {"top_site": top, "share": round(avail[top] / sum(avail.values()), 4)}
        per_code[c] = {"positives": len(p), "negatives": sum(1 for h in heads if h["labels"].get(c) == 0),
                       "pos_sites": len({h["site"] for h in p}), "pos_videos": len({(h["scenario"], h["video"]) for h in p}),
                       "pos_scenarios": sorted({h["scenario"] for h in p}), "site_share": site_shares(p),
                       "site_share_before_cap": before, "cap": cap or None}
    navail = (ctx["cap_stats"].get(NEG_GROUP) or {}).get("available_by_site") or {}
    ntop = max(navail, key=lambda s: (navail[s], s)) if navail else None
    neg_info = {"frames": len(neg), "sites": len({h["site"] for h in neg}),
                "videos": len({(h["scenario"], h["video"]) for h in neg}), "site_share": site_shares(neg),
                "site_share_before_cap": {"top_site": ntop, "share": round(navail[ntop] / sum(navail.values()), 4)}
                if ntop else None,
                "by_scenario": dict(sorted(collections.Counter(h["scenario"] for h in neg).items())),
                "by_paired_code": dict(collections.Counter(h["code"] for h in neg))}
    reasons, scen_reasons = collections.Counter(), collections.defaultdict(set)
    for sid, c in ctx["drops"].items():
        reasons.update(c)
        for k in c:
            scen_reasons[k].add(sid)
    plan_drop = collections.Counter(p["reason"] for p in plan.values() if p["role"] == "drop")
    modes = collections.Counter(h["crop_mode"] for h in heads)
    aspects = [h["crop_aspect"] for h in heads]
    sel = collections.Counter(h["scenario"] for h in heads)
    vids = collections.defaultdict(set)
    sites = collections.defaultdict(set)
    for h in heads:
        vids[h["scenario"]].add(h["video"])
        sites[h["scenario"]].add(h["site"])
    scenarios = []
    for sid in sorted(plan, key=lambda s: (s[0] != "N", s[0] != "Y", int(s[2:]) if s[2:].isdigit() else 0, s)):
        p = plan[sid]
        if p["role"] == "drop" and not ctx["seen"].get(sid):
            continue
        scenarios.append({"sid": sid, "role": p["role"], "code": p["code"], "reason": p["reason"],
                          "read": ctx["seen"].get(sid, 0), "passed_filters": ctx["kept_by_sid"].get(sid, 0),
                          "selected": sel.get(sid, 0), "videos": len(vids[sid]), "sites": len(sites[sid]),
                          "drops": dict(ctx["drops"].get(sid, {}))})
    yes_sets = [frozenset(c for c, v in h["labels"].items() if v == 1) for h in heads]
    forbidden = sum(1 for s in yes_sets for a, b in FORBIDDEN_PAIRS if a in s and b in s)
    compare = None
    if ctx.get("compare"):
        old = ctx["compare"]
        compare = {"frames": len(old), "by_role_code": dict(sorted(collections.Counter(
            f"{h.get('role')}:{(h.get('head_mask') or ['?'])[0]}" for h in old).items())),
            "sites": len({h.get("site") for h in old}), "videos": len({h.get("video") for h in old})}
    return {
        "labeler": LABELER, "args": ctx["args"], "n_json": ctx["n_json"], "bbox_format": dict(ctx["fmt"]),
        "selected": len(heads), "positives": len(pos), "negatives": len(neg), "train_ext": len(ctx["trains"]),
        "sites": len({h["site"] for h in heads}), "videos": len({(h["scenario"], h["video"]) for h in heads}),
        "schema_validated": ctx["validated"], "per_code": per_code, "negatives_detail": neg_info,
        "excluded_codes": sorted(EXCLUDED_CODES), "struck_in_any_mask": sum(1 for h in heads if "struck_by_lifting" in h["head_mask"]),
        "prior": ctx["prior"], "organizer_rows": ctx["n_org"], "caps": ctx["cap_stats"],
        "crop": {"modes": dict(modes), "aspect_min": min(aspects, default=None),
                 "aspect_median": statistics.median(aspects) if aspects else None,
                 "aspect_max": max(aspects, default=None)},
        "drops_by_reason": dict(reasons.most_common()),
        "drop_reason_scenarios": {k: len(v) for k, v in scen_reasons.items()},
        "scenario_plan_drops": dict(plan_drop),
        "scenario_plan_drop_ids": {k: sorted(s for s, p in plan.items() if p["reason"] == k) for k in plan_drop},
        "kept_pos_scenarios": sorted(s for s, p in plan.items() if p["role"] == "pos"),
        "kept_neg_scenarios": sorted(s for s, p in plan.items() if p["role"] == "neg"),
        "candidates": ctx["cand_stats"], "leak": ctx["leak"], "extra_codes": ctx["extra_stats"],
        "fall_claude": ctx["fall_stats"], "other_claude": ctx.get("other_stats"), "ratio_trim": ctx.get("ratio_trim"),
        "sync_after_hooks": ctx["sync"],
        "image_checks": ctx.get("image_stats"),
        "claude_list": ctx.get("claude"),
        "forbidden_pairs": forbidden, "frames_over_3_codes": sum(1 for s in yes_sets if len(s) > 3),
        "scenarios": scenarios, "source_zips": ctx["zips"], "keep_list": ctx.get("keep"), "compare_l1": compare,
    }


def _pct(x):
    return "-" if x is None else f"{x * 100:.0f}%"


def report_md(rep):
    a = rep["args"]
    L = ["# AI Hub 71407 주최식 라벨 (라벨러 L1′) 집계", "",
         "라벨 JSON과 후보 목록만으로 만들었습니다. 사진은 열지 않았고, 라벨 문장은 읽기만 하고 내보내지 않았습니다.", "",
         f"- 읽은 라벨 JSON {rep['n_json']:,}개 → 선택 {rep['selected']:,}장 (양성 {rep['positives']:,}, 음성 {rep['negatives']:,}), "
         f"train_ext {rep['train_ext']:,}장, 현장 {rep['sites']}곳, 영상 {rep['videos']:,}개",
         f"- 설정: 영상당 {a['per_video']}장, 간격 {a['min_gap']}초, 상황 박스 최소 {a['min_area']}, bbox {a['bbox_format']}, "
         f"잘림 여백 {a['crop_margin']}, 잘림 최소 높이 {a['crop_min_h']}, 양성 상한 {a['caps']}, "
         f"사진 검사 {'함' if a['images'] else '안 함(--images 없음)'}, 추가 코드 {'있음' if a['extra_codes'] else '없음'}, "
         f"fall 파일 {'있음' if a['fall_claude'] else '없음'}",
         f"- 외부 행에서 늘 가리는 코드: {', '.join(rep['excluded_codes'])} (head_mask에 든 행 {rep['struck_in_any_mask']}개)",
         f"- train_ext 형식 검사: {'주최 prediction.schema.json으로 검사' if rep['schema_validated'] else 'jsonschema 없음, 생략'}",
         "", "## 코드별 장수", "",
         "| 코드 | 양성 | 음성(0) | 양성 현장 | 양성 영상 | 양성 시나리오 | 최대 현장 몫(상한 뒤) | 최대 현장 몫(상한 전) |",
         "|---|---:|---:|---:|---:|---|---|---|"]
    for c, v in rep["per_code"].items():
        s, b = v["site_share"] or {}, v["site_share_before_cap"] or {}
        L.append(f"| {c} | {v['positives']} | {v['negatives']} | {v['pos_sites']} | {v['pos_videos']} | "
                 f"{', '.join(v['pos_scenarios']) or '-'} | {s.get('top_site', '-')}: {_pct(s.get('share'))} | "
                 f"{b.get('top_site', '-')}: {_pct(b.get('share'))} |")
    n = rep["negatives_detail"]
    s = n["site_share"] or {}
    L += ["", f"음성은 {n['frames']}장, 현장 {n['sites']}곳, 영상 {n['videos']}개입니다. 음성 한 장은 {', '.join(NEG_CODES)} "
          f"두 코드에 모두 0이라 위 표의 음성 열은 두 코드가 같습니다. 최대 현장 몫은 상한 전 "
          f"{(n['site_share_before_cap'] or {}).get('top_site', '-')}: {_pct((n['site_share_before_cap'] or {}).get('share'))}, "
          f"상한 뒤 {s.get('top_site', '-')}: {_pct(s.get('share'))}입니다.", "",
          "| 음성 시나리오 | 장수 |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in n["by_scenario"].items()]
    L += ["", "## 상한과 현장 물채우기", "",
          "양성은 코드별로, 음성은 한 묶음으로 상한을 현장 수로 똑같이 나누고(정수 내림), 몫보다 프레임이 적은 현장은 다 가져가며 남는 자리는 나머지 현장에 다시 똑같이 나눕니다. "
          "마지막 나머지는 남은 프레임이 많은 현장부터 한 장씩(같으면 현장 번호순) 줍니다. 현장 안에서는 시나리오 번호순으로, 시나리오 안에서는 "
          "영상 이름순으로 돌아가며 각 영상의 후보 순위 1등, 다음 2등 … 순으로 뽑아 시나리오와 영상을 되도록 많이 씁니다. "
          "영상당 3장 상한은 그대로입니다.", "",
          "| 묶음 | 상한 | 후보 | 선택 | 현장별 후보 → 선택 |", "|---|---:|---:|---:|---|"]
    for c, v in rep["caps"].items():
        per = ", ".join(f"{k} {v['available_by_site'][k]}→{v['taken_by_site'][k]}" for k in v["available_by_site"])
        L.append(f"| {c} | {v['cap']} | {v['available']} | {v['taken']} | {per} |")
    L += ["", "## 사전확률 점검", "",
          f"외부 비율 = 그 코드가 머리줄 손실에 들어가는 외부 행 중 양성 비율. 주최 비율 = 제공 학습 행 {rep['organizer_rows']:,}개 중 그 코드가 붙은 행 비율. "
          f"비가 {PRIOR_BAND[0]}~{PRIOR_BAND[1]} 밖이면 표시합니다. 혼합 r_c는 리뷰(R6) 정의 (제공 + 외부) / 제공이며 참고로 둡니다.", "",
          "| 코드 | 외부 양성/아는 행 | 외부 비율 | 주최 양성 | 주최 비율 | 비 | 표시 | 혼합 r_c | 혼합 표시 |",
          "|---|---:|---:|---:|---:|---:|---|---:|---|"]
    for c, v in rep["prior"].items():
        if not v["known"]:
            L.append(f"| {c} | 0/0 | - | {v['org_y']} | {v['base_rate']:.3f} | - | 외부 감독 없음 | - | - |")
            continue
        L.append(f"| {c} | {v['y']}/{v['known']} | {v['ext_share']:.3f} | {v['org_y']} | {v['base_rate']:.3f} | "
                 f"{v['ratio']:.2f} | {'범위 밖' if v['flag'] else 'ok'} | {v['mixed_ratio']:.2f} | "
                 f"{'범위 밖' if v['mixed_flag'] else 'ok'} |")
    L += ["", "## 잘림 상자", "",
          f"- 방식별 장수: {', '.join(f'{k} {v}' for k, v in sorted(rep['crop']['modes'].items()))}",
          f"- 가로세로비: 최소 {rep['crop']['aspect_min']}, 중앙 {rep['crop']['aspect_median']}, 최대 {rep['crop']['aspect_max']}",
          "- 4:3: 상황 박스(여백 포함)가 4:3 창 안에 들어감. wide: 박스가 가장 큰 4:3 창(1440×1080)보다 넓어 높이는 그대로 두고 16:9까지 넓힘.",
          "", "## 버린 이유", "", "시나리오 단위 판정:", ""]
    L += [f"- {k}: {len(v)}개 ({', '.join(v)})" for k, v in sorted(rep["scenario_plan_drop_ids"].items())]
    L += ["", "| 이유 | 프레임 | 관련 시나리오 수 |", "|---|---:|---:|"]
    L += [f"| {k} | {v:,} | {rep['drop_reason_scenarios'].get(k, 0)} |" for k, v in rep["drops_by_reason"].items()]
    cs = rep["candidates"]
    L += ["", f"후보 목록 {cs['rows']:,}행 중 남긴 시나리오의 행 {cs['in_kept_scenarios']:,}, 그중 라벨 필터를 통과한 프레임과 맞지 않은 행 "
          f"{cs['kept_scenario_rows_unmatched']:,}. 후보 영상 이름과 라벨 영상 이름이 다른 행 {cs['video_mismatch']}.", ""]
    z = rep["source_zips"]
    L += ["## 받아야 할 원천 ZIP", "",
          f"- ZIP {z['zips']}개 (분할별 {z['zips_by_split']}), 프레임 분할별 {z['frames_by_split']}",
          (f"- 크기: 합계 {z['gb_total']} GB ({z['mb_total']:,} MB, GB = MB/1024), 분할별 GB {z['gb_by_split']}; "
           f"크기 없는 ZIP {len(z['missing_size'])}개. 크기 출처: {z['file']}" if z["gb_total"] is not None
           else "- 크기 파일이 없어 크기는 세지 않았습니다."),
          "- ZIP은 통째로 받아야 하므로 크기는 ZIP 전체 크기입니다. 목록은 report.json의 source_zips.per_zip.",
          (f"- 받을 사진 목록(keep-list): {rep['keep_list']['path']}, {rep['keep_list']['rows']:,}행" if rep.get("keep_list")
           else "- 받을 사진 목록(keep-list): 쓰지 않았습니다(--keep-list 없음)."), ""]
    lk = rep["leak"]
    L += ["## 매핑 누수 점검 (F1)", "",
          "mapping_71407.py는 손으로 쓴 고정 표지만, 판정 근거로 주최 행 전체의 장면어→코드 집계를 인용합니다. 그래서 장면어마다 "
          f"fold k를 뺀 주최 행으로 최다 코드를 다시 세었습니다(위험 항목 evidence 기준, 위험없음은 따로 셈). 주최 행 {lk['rows']:,}개, fold {lk['folds']}, "
          f"fold 파일과 행의 fold_k3 불일치 {lk['fold_mismatch_vs_row']}, fold 없는 행 {lk['rows_without_fold']}.", "",
          f"- 남긴 시나리오의 뒤집힘: {lk['flips_total']}건 (동점 {lk['tie_flips_total']}건), 시나리오 {lk['scenarios_flipped'] or '없음'}",
          f"- 이번에 뺀 시나리오(누수·struck)의 뒤집힘: {lk['flips_dropped']}건 (동점 {lk['tie_flips_dropped']}건)",
          f"- 남긴 시나리오 중 집계로 다시 센 판정 {lk['derived']}개, 집계 없이 정한 판정 {lk['hand']}개(구성상 0건)",
          f"- 남긴 시나리오 중 전체 행으로 세도 매핑 코드와 다른 것: {lk['all_rows_disagree'] or '없음'}", "",
          "뒤집힘 하나하나:", "", "| 시나리오 | 상태 | 뺀 fold | 그때 최다 | 전체 행 최다 | 동점 |", "|---|---|---:|---|---|---|"]
    L += [f"| {d['scenario']} | {d['status']} | {d['fold_left_out']} | {d['decision']} | {d['decision_all']} | "
          f"{'예' if d['tie'] else '아니오'} |" for d in lk["flip_details"]] or ["| - | - | - | - | - | - |"]
    L += ["", "| 시나리오 | 상태 | 매핑 코드 | 근거 | 장면어 | 전체 행 최다(상위 3) | 위험없음 언급 | fold 0/1/2 뺀 최다 | 뒤집힘(동점) |",
          "|---|---|---|---|---|---|---:|---|---:|"]
    for sid, v in lk["scenarios"].items():
        if v["basis"] == "hand":
            L.append(f"| {sid} | {v['status']} | {v['mapped']} | 손 판정: {v['why']} | - | - | - | - | 0 |")
            continue
        top3 = ", ".join(f"{c} {k}" for c, k in list(v["all_counts"].items())[:3]) or "0건"
        L.append(f"| {sid} | {v['status']} | {v['mapped']} | {v['basis']} | {'·'.join(v['cues'])} | {top3} | {v['none_count']} | "
                 f"{' / '.join(v['decision_without_fold'])} | {v['flips']}({v['tie_flips']}) |")
    ic, cl = rep.get("image_checks"), rep.get("claude_list")
    L += ["", "## 사진 검사", "",
          ("--images 없이 돌려 사진 검사를 하지 않았습니다." if ic is None else
           f"선택 {ic['checked']}장 중 {ic['kept']}장 남김 (색인한 사진 {ic['photos_indexed']:,}장). 빠진 프레임은 다른 후보로 채우지 않습니다. "
           f"이유별: {ic['dropped_counts'] or '없음'} (프레임 id는 report.json의 image_checks.dropped)."),
          "- Claude 목록: " + ("쓰지 않았습니다." if cl is None else
                              f"{cl['path']} {cl['rows']}행, frame_id {cl['ids']}, 가장 큰 보기 사본 {cl['max_px']} 픽셀, "
                              f"보기 사본 없는 행 {cl['without_view']}"), ""]
    ex, fc, sy = rep["extra_codes"], rep["fall_claude"], rep["sync_after_hooks"]
    L += ["", "## 추가 코드 훅과 fall 파일", "",
          "- 추가 코드: " + ("쓰지 않았습니다(기본값)." if ex is None else
                           ", ".join(f"{k} {v}" for k, v in sorted(ex.items()))),
          "- fall 파일(--fall-claude): " + ("쓰지 않았습니다(기본값)." if fc is None else
                                         ", ".join(f"{k} {v}" for k, v in sorted(fc.items()))),
          "- 추락 비 맞춤(--fall-claude-mode scenario): " + ("없음." if rep.get("ratio_trim") is None else
              f"양성 {rep['ratio_trim']['positives_before']} → 최대 {rep['ratio_trim']['max_positives']} "
              f"(가림 {rep['ratio_trim']['trimmed']}, 현장 고르게)"),
          "- other 파일(--other-claude): " + ("쓰지 않았습니다(기본값)." if rep.get("other_claude") is None else
                                          ", ".join(f"{k} {v}" for k, v in sorted(rep["other_claude"].items()))),
          f"- 훅 뒤 정리: train_ext에서 뺀 행 {sy['left_train_ext']}, 감독 코드가 없어 버린 행 {sy['dropped_empty_mask']}",
          f"- 금지 조합(FALL+ELEC, FALL+CAUGHT, CAUGHT+STRUCK) 양성 행: {rep['forbidden_pairs']}, 양성 코드 4개 이상 행: {rep['frames_over_3_codes']}",
          "", "## 시나리오별", "",
          "| 시나리오 | 역할 | 코드 | 버린 판정 | 읽음 | 필터 통과 | 선택 | 영상 | 현장 |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for s in rep["scenarios"]:
        L.append(f"| {s['sid']} | {s['role']} | {s['code'] or '-'} | {s['reason'] or '-'} | {s['read']:,} | "
                 f"{s['passed_filters']:,} | {s['selected']} | {s['videos']} | {s['sites']} |")
    if rep["compare_l1"]:
        c = rep["compare_l1"]
        L += ["", "## 기존 L1과 비교", "",
              f"L1 head_labels: {c['frames']:,}장, 현장 {c['sites']}곳, 영상 {c['videos']}개. 역할:첫 코드별 " +
              ", ".join(f"{k} {v}" for k, v in c["by_role_code"].items())]
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ main

def parse_caps(items):
    caps = dict(CAPS)
    for item in items:
        code, _, n = item.partition("=")
        if (code not in CODES and code != NEG_GROUP) or code in EXCLUDED_CODES or not n.isdigit():
            raise SystemExit(f"--cap {item!r}: CODE=N (CODE 는 {sorted(set(CODES) - EXCLUDED_CODES)} 또는 {NEG_GROUP})")
        caps[code] = int(n)
    return caps


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True, help="71407 라벨 JSON 폴더")
    ap.add_argument("--candidates", required=True, help="후보목록 CSV (split,scenario,zip,stem,ext,video,site,rank)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", help="원천 jpg 폴더 (주면 사진 검사, 기본은 안 씀)")
    ap.add_argument("--write-crops", action="store_true", help="--images 와 함께: crops/<sample_id>.jpg 저장")
    ap.add_argument("--extra-codes", help="프레임별 추가 Y 코드 JSONL (기본은 안 씀)")
    ap.add_argument("--fall-claude", help='프레임별 {"frame_id", "p_fall"} JSONL: fall_height 칸을 이 값으로 정함 (기본은 안 씀)')
    ap.add_argument("--claude-list", help="--images --write-crops 와 함께: Claude 라벨러용 프레임 목록 JSONL")
    ap.add_argument("--claude-view-px", type=int, default=393216, help="보기 사본의 가로x세로 상한 (기본 393216)")
    ap.add_argument("--claude-ids", choices=("opaque", "sample"), default="opaque",
                    help="목록의 frame_id: opaque(기본, 라벨을 드러내지 않음) 또는 sample(sample_id)")
    ap.add_argument("--dhash-dist", type=int, default=6, help="같은 (시나리오, 현장) 안 거의 같은 사진 기준, -1 이면 끔")
    ap.add_argument("--other-claude", help='프레임별 {"frame_id", "p_other"} JSONL: 기타 양성 p<0.1 은 기타를 가림, '
                                           '음성 p>=0.75 는 프레임을 뺌 (기본은 안 씀)')
    ap.add_argument("--fall-claude-mode", choices=("threeway", "scenario"), default="threeway",
                    help="scenario: 추락 양성 시나리오 프레임은 p>=0.1 이면 1, p<0.1 이면 가림 (12/02 본인 판단); "
                         "그 뒤 추락 비가 2.0 을 넘으면 현장 고르게 양성을 줄임")
    ap.add_argument("--fall-claude-soft", action="store_true",
                    help="0.1 <= p_fall < 0.5 인 칸을 가린 채 soft 필드에 p_fall 을 남김")
    ap.add_argument("--cap", action="append", default=[], metavar="CODE=N",
                    help=f"상한 바꾸기 (양성 코드 또는 {NEG_GROUP}, 기본 {CAPS}), 여러 번 줄 수 있음")
    ap.add_argument("--keep-list", help="최종 프레임만 남긴 후보목록 CSV를 여기에 씀 (받기_71407.py --keep-list 용)")
    ap.add_argument("--zip-sizes", default=str(ZIP_SIZES), help="AI Hub 파일 목록 CSV (split,kind,zip,size_mb)")
    ap.add_argument("--compare-heads", help="비교용 기존 head_labels.jsonl (개수만 셈)")
    ap.add_argument("--organizer-train", default=str(ORGANIZER_TRAIN))
    ap.add_argument("--folds", default=str(FOLDS))
    ap.add_argument("--labeling-dir", default=str(LABELING_DIR))
    ap.add_argument("--per-video", type=int, default=3)
    ap.add_argument("--min-gap", type=float, default=4.0)
    ap.add_argument("--min-area", type=float, default=0.01)
    ap.add_argument("--bbox-format", default="xywh", choices=("auto", "xyxy", "xywh"))
    ap.add_argument("--min-sharp", type=float, default=60.0)
    ap.add_argument("--crop-margin", type=float, default=0.05)
    ap.add_argument("--crop-min-h", type=float, default=0.5)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.write_crops and not args.images:
        raise SystemExit("--write-crops 는 --images 가 있어야 합니다")
    if args.claude_list and not (args.images and args.write_crops):
        raise SystemExit("--claude-list 는 --images 와 --write-crops 가 있어야 합니다")
    caps = parse_caps(args.cap)
    L = load_l1(args.labeling_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = scenario_plan(L.M.S)
    drops = collections.defaultdict(collections.Counter)
    kept, seen, n_json, fmt = scan_labels(L, args.labels, plan, args.bbox_format, args.min_area, drops)
    kept_by_sid = collections.Counter(r["sid"] for r in kept.values())
    cand = read_candidates(args.candidates)
    in_kept = [c for c in cand.values() if plan.get(c["scenario"], {}).get("role") in ("pos", "neg")]
    cand_stats = {"rows": len(cand), "in_kept_scenarios": len(in_kept),
                  "kept_scenario_rows_unmatched": sum(1 for c in in_kept if c["stem"] not in kept),
                  "video_mismatch": sum(1 for c in in_kept if c["stem"] in kept and kept[c["stem"]]["video"] != c["video"])}
    picked = select_frames(kept, cand, args, drops)
    picked, cap_stats = cap_frames(picked, caps, drops)
    img_stats = None
    if args.images:
        picked, img_stats = image_filter(L, picked, args, drops)
    laws = L.common.load_active_laws()
    validate = L.common.make_validator()
    heads, trains, views = build_rows(L, picked, args, laws, validate, drops)
    extra_stats = fall_stats = other_stats = claude = None
    if args.extra_codes:
        extra_stats = merge_extra_codes(heads, read_extra_codes(args.extra_codes))
    if args.claude_list:
        claude = write_claude_list(heads, views, args.claude_list, args.claude_ids, out)
    if args.fall_claude:
        alias = {claude_frame_id(h["sample_id"]): h["sample_id"] for h in heads}
        fall_stats = apply_fall_claude(heads, read_fall_claude(args.fall_claude), args.fall_claude_soft, alias,
                                       mode=args.fall_claude_mode)
    if args.other_claude:
        alias = {claude_frame_id(h["sample_id"]): h["sample_id"] for h in heads}
        other_stats = apply_other_claude(heads, read_other_claude(args.other_claude), alias)
    n_org, org_counts = organizer_counts(args.organizer_train)
    trim = None
    if args.fall_claude and args.fall_claude_mode == "scenario":
        trim = trim_to_ratio(heads, picked, FALL, n_org, org_counts)
    sync = sync_rows(heads, trains)
    prior = prior_check(heads, n_org, org_counts)
    leak = mapping_leak_check(args.organizer_train, args.folds, plan)
    compare = _jsonl(args.compare_heads) if args.compare_heads else None
    _write_jsonl(out / "head_labels.jsonl", heads)
    _write_jsonl(out / "train_ext.jsonl", trains)
    keep = None
    if args.keep_list:
        final = {h["sample_id"] for h in heads}
        stems = {r["stem"] for r in picked if r.get("sample_id") in final}
        keep = {"path": str(args.keep_list), "rows": write_keep_list(args.candidates, stems, args.keep_list)}
        if keep["rows"] != len(heads):
            raise SystemExit(f"keep-list 행 {keep['rows']} 가 선택 {len(heads)} 와 다릅니다")
    rep = make_report({
        "heads": heads, "trains": trains, "plan": plan, "drops": drops, "seen": seen, "kept_by_sid": kept_by_sid,
        "n_json": n_json, "fmt": fmt, "validated": validate is not None, "prior": prior, "n_org": n_org,
        "cap_stats": cap_stats, "leak": leak, "extra_stats": extra_stats, "fall_stats": fall_stats,
        "other_stats": other_stats, "sync": sync, "ratio_trim": trim,
        "cand_stats": cand_stats, "compare": compare, "zips": zip_sizes(heads, args.zip_sizes), "keep": keep,
        "image_stats": img_stats, "claude": claude,
        "args": {k: getattr(args, k) for k in ("per_video", "min_gap", "min_area", "bbox_format", "crop_margin",
                                              "crop_min_h", "min_sharp", "fall_claude_soft", "fall_claude_mode", "dhash_dist",
                                              "claude_view_px", "claude_ids")} |
                {"images": bool(args.images), "extra_codes": bool(args.extra_codes), "write_crops": args.write_crops,
                 "fall_claude": bool(args.fall_claude), "other_claude": bool(args.other_claude), "caps": caps},
    })
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = report_md(rep)
    try:
        (out / "report.md").write_text(md, encoding="utf-8")
    except OSError:
        (out / "count_report.md").write_text(md, encoding="utf-8")
    print(f"71407 L1': json {n_json}, selected {len(heads)} (pos {rep['positives']}, neg {rep['negatives']}), "
          f"train_ext {len(trains)}, flagged {[c for c, v in prior.items() if v['flag']]}, leak flips {leak['flips_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
