"""Evaluation-shaped validation input built from the training photos (contracts C2 and C3).

    .venv/bin/python -m kw.evalinput build    [--folds splits/folds_v1_k5_seed42.json] [--out data/val] [--encoder pil|sips]
    .venv/bin/python -m kw.evalinput verify   [--folds ...] [--out ...] [--rebuild]
    .venv/bin/python -m kw.evalinput evidence [--all]      # the tables quoted in docs/검증입력_만들기.md

Dev-only (not shipped). Photos are handled by script only: nothing here prints or exports pixels.
On Colab set KW_RAW_DIR and KW_DATA_DIR (kw.paths) and run the same commands.

Why: the scoring server gives main.py JPEG files named by a 32-hex image_id, while the training
photos are PNG files named by sample_id. Timings, the decode path and the output format can only be
checked locally on input of the server's shape.

What the organiser did to the photos (evidence in docs/검증입력_만들기.md): the ten kit samples are
byte-identical to `sips -s format jpeg -s formatOptions 90 <training png>`, i.e. Apple ImageIO at
quality 0.90. That is a baseline JPEG, 4:2:0, with Apple's own quantisation tables (no libjpeg
quality value produces them), standard Huffman tables and one restart marker per MCU row. The pixel
size is unchanged and pixel values are not colour-managed.

Encoders:
  pil   (default) Pillow with the recovered tables, 4:2:0 and the same restart interval. Runs on the
        Mac and on Colab and gives the same bytes for the same Pillow build. Same quantisation as
        the organiser's files but not the same encoder, so pixels differ by rounding noise.
  sips  macOS only: the organiser's exact conversion. Before it is used, the ten kit samples must
        come out byte-identical on this machine.

Output (contract C3), all lists sorted by image_id:
  <out>/fold{k}/manifest.jsonl, images/<image_id>.jpg, truth.jsonl
  <out>/all/truth.jsonl
  <out>/bench200/manifest.jsonl, images/, truth.jsonl     200 photos, seed 42, mirrors the label mix
  <out>/idmap.csv                                         image_id,sample_id,fold,group_id,source_image,width,height
  <out>/build_info.json                                   encoder, folds file, digest of every file above
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageChops, JpegImagePlugin, features

from kw import kitcheck, paths, splits
from kw.rt.codes import ALL_CODES

VERSION = "v1"
ID_PREFIX = "kwater-val-v1:"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
IDMAP_COLUMNS = ("image_id", "sample_id", "fold", "group_id", "source_image", "width", "height")
INFO_NAME = "build_info.json"
ENCODERS = ("pil", "sips")

BENCH_NAME = "bench200"
BENCH_N = 200                 # the Public leaderboard set has 200 photos
BENCH_SEED = 42
BENCH_WEIGHTS = {"code": 4, "no_visible": 4, "n_hazards": 2, "size": 1}   # the label mix comes first
BENCH_SCALE = 100_000         # integer stand-in for 1/total in the chi-square-like cost

# Quantisation tables found in all ten kit JPEGs, in natural (row) order, which is how PIL reports
# them in Image.quantization and expects them in save(qtables=...).
APPLE_Q90_LUMA = (
    1, 1, 1, 2, 3, 4, 5, 6,
    1, 1, 1, 2, 3, 4, 5, 6,
    1, 1, 2, 3, 4, 5, 6, 7,
    2, 2, 3, 4, 5, 6, 7, 8,
    3, 3, 4, 5, 6, 7, 8, 9,
    4, 4, 5, 6, 7, 8, 9, 9,
    5, 5, 6, 7, 8, 9, 9, 9,
    6, 6, 7, 8, 9, 9, 9, 9,
)
APPLE_Q90_CHROMA = (
    1, 1, 2, 4, 9, 9, 9, 9,
    1, 2, 2, 6, 9, 9, 9, 9,
    2, 2, 5, 9, 9, 9, 9, 9,
    4, 6, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
)
QTABLES = [list(APPLE_Q90_LUMA), list(APPLE_Q90_CHROMA)]
SUBSAMPLING = "4:2:0"
SIPS_QUALITY = "90"

# Kit sample (first 8 characters of its image_id) -> training photo it was made from.
# Source: 02_검증/데이터_베이스라인_검증.md section 4; `evidence` re-checks every pair.
KIT_SAMPLES = {
    "17320efc": "S50C208", "61f4a724": "S103C001", "707beacc": "S125C021", "8536a237": "S18C360",
    "be6ed807": "S39C040", "d0a83756": "S16C003", "d29f3325": "S129003C041", "d7e9713b": "S82C039",
    "f6451501": "S17C187", "f70acfc6": "stage3:T029",
}
MARKER_NAMES = {0xC0: "SOF0", 0xC2: "SOF2", 0xC4: "DHT", 0xDA: "SOS", 0xDB: "DQT", 0xDD: "DRI", 0xFE: "COM"}


# ----------------------------------------------------------------------------- ids and labels

def image_id(sample_id):
    """The validation image_id of a training photo (contract C3)."""
    return hashlib.md5((ID_PREFIX + sample_id).encode("utf-8")).hexdigest()


def load_rows(train_jsonl=None):
    """train.jsonl in file order: [{"sample_id", "image", "target"}]."""
    path = Path(train_jsonl or paths.TRAIN_JSONL)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: sample_id 가 중복됩니다")
    return rows


def source_path(train_dir, image):
    """Path of a training photo. The `image` field is data, so it must stay inside the training folder."""
    root = Path(train_dir).resolve()
    path = (root / image).resolve()
    if root not in path.parents:
        raise ValueError(f"학습 폴더 밖을 가리키는 image 값입니다: {image!r}")
    return path


def truth_line(target, new_id):
    """The training target with image_id replaced; keys keep their order, text is left as it is."""
    if "image_id" not in target:
        raise ValueError("target 에 image_id 가 없습니다")
    obj = dict(target)
    obj["image_id"] = new_id
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------- JPEG conversion

def encode_pil(src):
    """Training photo -> JPEG bytes with the recovered setting. No resize, no colour conversion."""
    with Image.open(src) as im:
        if im.mode != "RGB":
            # All 1,045 provided photos are 8-bit RGB. The kit shows nothing about other modes
            # (alpha, palette, grey), so stop instead of guessing what the organiser would do.
            raise ValueError(f"{Path(src).name}: RGB 가 아닌 사진입니다({im.mode}). 변환 규칙의 근거가 없어 멈춥니다.")
        buf = io.BytesIO()
        # No `quality`: with qtables it would rescale the tables. An embedded ICC profile is carried
        # over as metadata (sips does the same); the pixel values are never colour-managed.
        im.save(buf, "JPEG", qtables=QTABLES, subsampling=SUBSAMPLING, restart_marker_rows=1,
                optimize=False, progressive=False, icc_profile=im.info.get("icc_profile"))
    return buf.getvalue()


def sips_available():
    return sys.platform == "darwin" and shutil.which("sips") is not None


def encode_sips(src, work_dir):
    """Training photo -> JPEG bytes through Apple ImageIO at quality 0.90 (macOS only)."""
    out = Path(work_dir) / "sips_out.jpg"
    proc = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", SIPS_QUALITY, str(src), "--out", str(out)],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"sips 변환 실패: {Path(src).name}: {proc.stderr.strip()[:200]}")
    data = out.read_bytes()
    out.unlink()
    return data


def kit_pairs(rows=None, train_dir=None, kit_images=None):
    """[(kit jpg path, training png path, sample_id)] for the kit samples that are present."""
    rows = rows if rows is not None else load_rows()
    image_of = {row["sample_id"]: row["image"] for row in rows}
    kit_images = Path(kit_images or paths.KIT_SAMPLE_INPUT / "images")
    pairs = []
    for jpg in sorted(kit_images.glob("*.jpg")):
        sample_id = KIT_SAMPLES.get(jpg.name[:8])
        if sample_id in image_of:
            pairs.append((jpg, source_path(train_dir or paths.TRAIN_DIR, image_of[sample_id]), sample_id))
    return pairs


def sips_matches_kit(pairs, work_dir):
    """How many kit samples sips reproduces byte for byte on this machine: (same, total)."""
    same = sum(encode_sips(png, work_dir) == jpg.read_bytes() for jpg, png, _ in pairs)
    return same, len(pairs)


def jpeg_problem(im, size):
    """Why an opened JPEG does not have the recovered shape, or "" when it does. Header only."""
    if im.format != "JPEG":
        return f"JPEG 가 아님({im.format})"
    if im.mode != "RGB":
        return f"RGB 가 아님({im.mode})"
    if tuple(im.size) != tuple(size):
        return f"픽셀 크기 {im.size[0]}x{im.size[1]} (원본 {size[0]}x{size[1]})"
    if im.info.get("progressive"):
        return "progressive JPEG"
    if [list(im.quantization.get(0, ())), list(im.quantization.get(1, ()))] != QTABLES:
        return "양자화 표가 다름"
    if JpegImagePlugin.get_sampling(im) != 2:
        return "크로마 서브샘플링이 4:2:0 이 아님"
    return ""


# ----------------------------------------------------------------------------- the plan

def make_plan(folds_path=None, groups_path=None, train_jsonl=None, train_dir=None):
    """Everything about the output except the JPEG bytes -> (records sorted by image_id, n_folds).

    A record: image_id, sample_id, fold, group_id, source_image, width, height, target, bench.
    Width and height come from the PNG headers, so they are the sizes the JPEGs must have.
    """
    rows = load_rows(train_jsonl)
    fold_of = splits.load_folds(folds_path)
    group_of = splits.load_groups(groups_path)
    ids = [row["sample_id"] for row in rows]
    if sorted(fold_of) != sorted(ids):
        raise ValueError("fold 파일의 sample_id 가 train.jsonl 과 다릅니다")
    missing = [s for s in ids if s not in group_of]
    if missing:
        raise ValueError(f"그룹 파일에 없는 sample_id 가 {len(missing)}개 있습니다 (예: {missing[0]})")
    train_dir = Path(train_dir or paths.TRAIN_DIR)
    records = []
    for row in rows:
        with Image.open(source_path(train_dir, row["image"])) as im:
            width, height = im.size
        records.append({"image_id": image_id(row["sample_id"]), "sample_id": row["sample_id"],
                        "fold": fold_of[row["sample_id"]], "group_id": group_of[row["sample_id"]],
                        "source_image": row["image"], "width": width, "height": height, "target": row["target"]})
    records.sort(key=lambda r: r["image_id"])
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError("image_id 가 충돌합니다")       # md5 collision: not expected, never silent
    chosen = set(select_bench(records))
    for rec in records:
        rec["bench"] = rec["sample_id"] in chosen
    return records, len(set(fold_of.values()))


def manifest_text(records):
    return "".join('{"image_id":"%s"}\n' % r["image_id"] for r in records)


def truth_text(records):
    return "".join(truth_line(r["target"], r["image_id"]) + "\n" for r in records)


def idmap_text(records):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(IDMAP_COLUMNS)
    for r in records:
        writer.writerow([r[column] for column in IDMAP_COLUMNS])
    return buf.getvalue()


def subsets(records, n_folds):
    """{directory name: its records}: one per fold, then the timing set."""
    out = {f"fold{k}": [r for r in records if r["fold"] == k] for k in range(n_folds)}
    out[BENCH_NAME] = [r for r in records if r["bench"]]
    return out


# ----------------------------------------------------------------------------- the 200-photo timing set

def _bench_features(records):
    """0/1 features per photo, and their weights, that the timing set should hold in the whole set's proportion.

    Codes and no_visible are the requirement. The number of hazards per photo (length of the answer)
    and the pixel-count quartile (number of visual tokens) are added because both drive run time.
    """
    pixels = sorted(r["width"] * r["height"] for r in records)
    cuts = [pixels[len(pixels) * q // 4] for q in (1, 2, 3)]
    weights = ([BENCH_WEIGHTS["code"]] * len(ALL_CODES) + [BENCH_WEIGHTS["no_visible"]]
               + [BENCH_WEIGHTS["n_hazards"]] * 3 + [BENCH_WEIGHTS["size"]] * 4)
    rows = {}
    for r in records:
        codes = r["target"]["hazards"]
        quartile = sum(r["width"] * r["height"] >= cut for cut in cuts)
        rows[r["sample_id"]] = ([int(code in codes) for code in ALL_CODES]
                                + [int(r["target"]["status"] != "hazard")]
                                + [int(len(codes) == k) for k in (1, 2, 3)]
                                + [int(quartile == q) for q in range(4)])
    return rows, weights


def select_bench(records, n=BENCH_N, seed=BENCH_SEED):
    """sample_ids of the timing set: n photos whose feature counts are as close to proportional as swaps can get.

    Start from the first n photos of a seeded order, then keep applying the single swap (one photo
    out, one in) that lowers the cost most, until none does. Cost = sum over features of
    weight * (N * count_in_set - n * count_in_all)^2 / count_in_all, in integers, so the result is
    the same on every machine. Ties go to the earliest pair in the seeded order.
    """
    ids = sorted(r["sample_id"] for r in records)
    if n >= len(ids):
        return ids
    rng = random.Random(seed)                         # only .random() is stable across Python versions
    key = {sample_id: rng.random() for sample_id in ids}
    order = sorted(ids, key=lambda s: (key[s], s))
    rows, class_weights = _bench_features(records)
    x = np.array([rows[s] for s in order], dtype=np.int64)
    total = x.sum(axis=0)
    weight = np.array([w * (BENCH_SCALE // t) if t else 0 for w, t in zip(class_weights, total.tolist())], dtype=np.int64)
    big = len(ids)
    if (big * n) ** 2 * int(weight.max()) * len(class_weights) >= 2 ** 62:
        raise ValueError("사진이 너무 많아 정수 비용이 넘칩니다")       # int64 guard; far away at 1,045 photos
    chosen = np.zeros(big, dtype=bool)
    chosen[:n] = True
    while True:
        inside, outside = np.flatnonzero(chosen), np.flatnonzero(~chosen)
        deviation = big * x[inside].sum(axis=0) - n * total
        cost = int((weight * deviation * deviation).sum())
        after = deviation[None, None, :] + big * (x[outside][None, :, :] - x[inside][:, None, :])
        costs = (weight * after * after).sum(axis=-1)          # (photo out, photo in)
        best = int(costs.argmin())                             # first minimum: deterministic
        if int(costs.flat[best]) >= cost:
            break
        i, j = divmod(best, len(outside))
        chosen[inside[i]], chosen[outside[j]] = False, True
    return sorted(order[k] for k in np.flatnonzero(chosen))


def bench_table(records):
    """Markdown: counts in the whole set, the proportional expectation and the timing set, side by side."""
    bench = [r for r in records if r["bench"]]
    rows, _ = _bench_features(records)
    labels = (list(ALL_CODES) + ["위험 없음(no_visible_hazard)"] + [f"위험 {k}개인 사진" for k in (1, 2, 3)]
              + [f"픽셀 수 {q + 1}사분위" for q in range(4)])
    lines = [f"| 항목 | 전체 {len(records)}장 | 비례 기대값 | {BENCH_NAME} {len(bench)}장 | 차이 |", "|---|---|---|---|---|"]
    for j, label in enumerate(labels):
        whole = sum(rows[r["sample_id"]][j] for r in records)
        got = sum(rows[r["sample_id"]][j] for r in bench)
        expected = whole * len(bench) / len(records)
        lines.append(f"| {label} | {whole} | {expected:.2f} | {got} | {got - expected:+.2f} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- build

def _write(path, data):
    """Write through a temporary name so that an interrupted build never leaves a truncated file."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_hashes(out_dir):
    """{relative posix path: sha256} of every file under out_dir. Dot files (.DS_Store) are not ours."""
    out_dir = Path(out_dir)
    hashes = {}
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            hashes[path.relative_to(out_dir).as_posix()] = _sha256(path)
    return hashes


def content_digest(hashes):
    """One sha256 over all files except build_info.json (which stores this value)."""
    lines = "".join(f"{sha}  {name}\n" for name, sha in sorted(hashes.items()) if name != INFO_NAME)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def read_info(out_dir=None):
    """build_info.json of a built set, or None. Log its "digest" with experiments that use the set."""
    path = Path(out_dir or paths.VAL_DIR) / INFO_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def build(folds_path=None, out_dir=None, encoder="pil", groups_path=None, train_jsonl=None, train_dir=None, log=sys.stderr):
    """Build the whole C3 tree. Re-running it overwrites every file with the same bytes. Returns build_info."""
    if encoder not in ENCODERS:
        raise ValueError(f"encoder 는 {ENCODERS} 중 하나여야 합니다")
    folds_path = Path(folds_path or splits.folds_path())
    out_dir = Path(out_dir or paths.VAL_DIR)
    train_dir = Path(train_dir or paths.TRAIN_DIR)
    records, n_folds = make_plan(folds_path, groups_path, train_jsonl, train_dir)
    parts = subsets(records, n_folds)

    leftover = sorted(p.name for p in out_dir.glob("fold*") if p.name not in parts)
    if leftover:
        # A set built with another K. Deleting whole folders is left to the person.
        raise ValueError(f"{out_dir} 에 다른 fold 수로 만든 폴더가 남아 있습니다: {leftover}. 지우고 다시 실행하세요.")
    for name in parts:
        (out_dir / name / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "all").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kw-evalinput-") as work:
        if encoder == "sips":
            if not sips_available():
                raise RuntimeError("sips 는 macOS 에만 있습니다. --encoder pil 을 쓰세요.")
            same, total = sips_matches_kit(kit_pairs(load_rows(train_jsonl), train_dir), work)
            if total == 0 or same != total:
                raise RuntimeError(f"이 맥의 sips 가 키트 예시를 그대로 재현하지 못합니다({same}/{total}). --encoder pil 을 쓰세요.")
        for n, rec in enumerate(records, 1):
            src = source_path(train_dir, rec["source_image"])
            data = encode_pil(src) if encoder == "pil" else encode_sips(src, work)
            with Image.open(io.BytesIO(data)) as im:
                problem = jpeg_problem(im, (rec["width"], rec["height"]))
            if problem:
                raise RuntimeError(f"{rec['sample_id']}: 변환 결과가 기대와 다릅니다: {problem}")
            name = rec["image_id"] + ".jpg"
            _write(out_dir / f"fold{rec['fold']}" / "images" / name, data)
            if rec["bench"]:
                _write(out_dir / BENCH_NAME / "images" / name, data)
            if log and (n % 200 == 0 or n == len(records)):
                print(f"  변환 {n}/{len(records)}", file=log)

    for name, recs in parts.items():
        wanted = {r["image_id"] + ".jpg" for r in recs}
        for path in sorted((out_dir / name / "images").iterdir()):
            # Only our own leftovers are removed: photos that moved to another fold, and interrupted writes.
            stale = ID_PATTERN.fullmatch(path.stem) and path.suffix == ".jpg" and path.name not in wanted
            if stale or path.name.endswith(".jpg.part"):
                path.unlink()
        _write(out_dir / name / "manifest.jsonl", manifest_text(recs).encode("utf-8"))
        _write(out_dir / name / "truth.jsonl", truth_text(recs).encode("utf-8"))
    _write(out_dir / "all" / "truth.jsonl", truth_text(records).encode("utf-8"))
    _write(out_dir / "idmap.csv", idmap_text(records).encode("utf-8"))

    info = {
        "version": VERSION,
        "id_prefix": ID_PREFIX,
        "encoder": encoder,
        "jpeg": {"tables": "Apple ImageIO quality 0.90", "subsampling": SUBSAMPLING, "sips_format_options": SIPS_QUALITY},
        "pillow": PIL.__version__,
        "libjpeg_turbo": features.version("libjpeg_turbo"),
        "folds_file": folds_path.name,
        "folds_sha256": _sha256(folds_path),
        "n_folds": n_folds,
        "n_photos": len(records),
        "fold_sizes": [len(parts[f"fold{k}"]) for k in range(n_folds)],
        "bench": {"name": BENCH_NAME, "n": len(parts[BENCH_NAME]), "seed": BENCH_SEED},
        "digest": content_digest(file_hashes(out_dir)),
    }
    _write(out_dir / INFO_NAME, (json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return info


# ----------------------------------------------------------------------------- verify

class Report:
    """Named checks with a pass flag and a short detail line."""

    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append((name, bool(ok), str(detail)))

    @property
    def ok(self):
        return all(ok for _, ok, _ in self.items)

    def failed(self):
        return [name for name, ok, _ in self.items if not ok]

    def render(self):
        return "\n".join(f"[{'OK' if ok else '실패'}] {name}" + (f": {detail}" if detail else "") for name, ok, detail in self.items)


def _read_jsonl(path):
    """Objects of a JSONL file, or None when it is missing or unreadable (verify reports, it does not crash)."""
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return None


def _jpeg_file_problem(path, size):
    try:
        with Image.open(path) as im:
            return jpeg_problem(im, size)
    except OSError as exc:                       # missing, truncated or not an image
        return f"열 수 없음({type(exc).__name__})"


def _check_truth(report, label, truth_path, records, work):
    """A truth file must be a valid output for its own photos and equal the training labels apart from image_id."""
    ids = [r["image_id"] for r in records]
    objs = _read_jsonl(truth_path)
    if objs is None:
        report.add(f"{label} truth.jsonl", False, "파일이 없거나 JSON 으로 읽을 수 없음")
        return
    port = kitcheck.validate_file(ids, truth_path)
    # The organiser's own script, unchanged: truth.jsonl as the only file of an output folder.
    inp, out = Path(work) / "input", Path(work) / "output"
    for folder in (inp, out):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    (inp / "manifest.jsonl").write_text(manifest_text(records), encoding="utf-8")
    shutil.copyfile(truth_path, out / "submission.jsonl")
    kit = kitcheck.run_kit_script(inp, out)
    report.add(f"{label} truth.jsonl 유효 (kw.kitcheck / 키트 스크립트)", port.ok and not port.stray and kit.all_valid,
               f"{port.n_valid}/{port.total} / {kit.valid}/{kit.total}" + (f" 예: {list(port.invalid.items())[:1]}" if port.invalid else ""))
    same = 0
    if len(objs) == len(records):
        for obj, rec in zip(objs, records):
            if not isinstance(obj, dict) or obj.get("image_id") != rec["image_id"]:
                continue
            # Put the sample_id back and compare the whole object with the training target, key order included.
            same += dict(obj, image_id=rec["sample_id"]) == rec["target"] and list(obj) == list(rec["target"])
    report.add(f"{label} truth.jsonl = 학습 라벨(image_id 만 다름), image_id 순", same == len(records), f"{same}/{len(records)}줄 일치")


def verify(folds_path=None, out_dir=None, groups_path=None, train_jsonl=None, train_dir=None, rebuild=False, log=sys.stderr):
    """Check a built tree against the sources. Returns a Report; nothing is modified."""
    folds_path = Path(folds_path or splits.folds_path())
    out_dir = Path(out_dir or paths.VAL_DIR)
    train_dir = Path(train_dir or paths.TRAIN_DIR)
    report = Report()
    records, n_folds = make_plan(folds_path, groups_path, train_jsonl, train_dir)
    parts = subsets(records, n_folds)

    # idmap.csv, read back and compared field by field with the sources
    idmap_path = out_dir / "idmap.csv"
    table = []
    if idmap_path.is_file():
        with open(idmap_path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            table = list(reader)
            header_ok = tuple(reader.fieldnames or ()) == IDMAP_COLUMNS
    else:
        header_ok = False
    ids = [row.get("image_id") or "" for row in table]
    report.add("idmap.csv 열 이름", header_ok, ",".join(IDMAP_COLUMNS))
    report.add("idmap.csv 가 학습 사진 전부를 한 번씩 담음",
               sorted(row.get("sample_id") or "" for row in table) == sorted(r["sample_id"] for r in records),
               f"{len(table)}줄, 학습 사진 {len(records)}장")
    report.add("image_id 가 겹치지 않는 32자리 소문자 16진수", len(set(ids)) == len(ids) and all(ID_PATTERN.fullmatch(i) for i in ids),
               f"서로 다른 id {len(set(ids))}개")
    # The formula is spelled out here on purpose: this check must not depend on image_id().
    by_formula = sum(row.get("image_id") == hashlib.md5(("kwater-val-v1:" + (row.get("sample_id") or "")).encode("utf-8")).hexdigest() for row in table)
    report.add("image_id = md5('kwater-val-v1:' + sample_id)", bool(table) and by_formula == len(table), f"{by_formula}/{len(table)}줄")
    expected_rows = [{c: str(r[c]) for c in IDMAP_COLUMNS} for r in records]
    report.add("idmap.csv 의 fold·group_id·source_image·width·height 가 원본과 같고 image_id 순", table == expected_rows,
               f"{sum(a == b for a, b in zip(table, expected_rows))}/{len(records)}줄 일치")

    # every subset: manifest, images (header of every JPEG against its PNG), truth
    with tempfile.TemporaryDirectory(prefix="kw-evalinput-") as work:
        fold_jpgs_ok = 0
        for name, recs in parts.items():
            folder = out_dir / name
            want = [r["image_id"] for r in recs]
            manifest = folder / "manifest.jsonl"
            exact = manifest.is_file() and manifest.read_bytes() == manifest_text(recs).encode("utf-8")
            report.add(f"{name} manifest.jsonl 이 그 묶음의 사진과 같고 image_id 순", exact,
                       f"{len(_read_jsonl(manifest) or [])}줄, 기대 {len(want)}장")
            images = folder / "images"
            names = sorted(p.name for p in images.iterdir() if not p.name.startswith(".")) if images.is_dir() else []
            report.add(f"{name} images/ 에 <image_id>.jpg 만 있음", names == [i + ".jpg" for i in want], f"{len(names)}개, 기대 {len(want)}개")
            problems = []
            for r in recs:
                problem = _jpeg_file_problem(images / (r["image_id"] + ".jpg"), (r["width"], r["height"]))
                if problem:
                    problems.append(f"{r['sample_id']}: {problem}")
            if name != BENCH_NAME:
                fold_jpgs_ok += len(recs) - len(problems)
            report.add(f"{name} JPG 의 픽셀 크기가 원본 PNG 와 같고 복원한 설정(양자화 표, 4:2:0, baseline)임", not problems,
                       f"{len(recs) - len(problems)}/{len(recs)}장" + (f" 예: {problems[0]}" if problems else ""))
            _check_truth(report, name, folder / "truth.jsonl", recs, work)
        report.add("fold 전체에서 크기가 원본과 같다고 확인한 JPG 수 = 학습 사진 수", fold_jpgs_ok == len(records), f"{fold_jpgs_ok}/{len(records)}")
        _check_truth(report, "all", out_dir / "all" / "truth.jsonl", records, work)

    extra = sorted(p.name for p in out_dir.glob("fold*") if p.name not in parts)
    report.add("fold 폴더 수가 fold 파일과 같음", not extra and all((out_dir / f"fold{k}").is_dir() for k in range(n_folds)),
               f"{n_folds}개" + (f", 남는 폴더 {extra}" if extra else ""))
    bench = parts[BENCH_NAME]
    report.add(f"{BENCH_NAME} 사진 수", len(bench) == min(BENCH_N, len(records)), f"{len(bench)}장")
    copies = 0
    for r in bench:
        here = out_dir / BENCH_NAME / "images" / (r["image_id"] + ".jpg")
        there = out_dir / f"fold{r['fold']}" / "images" / (r["image_id"] + ".jpg")
        copies += here.is_file() and there.is_file() and here.read_bytes() == there.read_bytes()
    report.add(f"{BENCH_NAME} 의 JPG 가 fold 쪽 파일과 같은 바이트", copies == len(bench), f"{copies}/{len(bench)}")

    info = read_info(out_dir)
    hashes = file_hashes(out_dir)
    digest = content_digest(hashes)
    report.add("build_info.json 의 digest 가 지금 파일들과 같음", bool(info) and info.get("digest") == digest,
               f"{digest[:16]}… encoder={info.get('encoder') if info else '?'} 파일 {len(hashes)}개")
    report.add("build_info.json 의 fold 파일이 지금 fold 파일과 같음", bool(info) and info.get("folds_sha256") == _sha256(folds_path), folds_path.name)

    if rebuild:
        encoder = (info or {}).get("encoder", "pil")
        if encoder == "sips" and not sips_available():
            report.add("임시 폴더에 전부 다시 만든 결과와 sha256 이 같음", False, "sips 로 만든 묶음은 맥에서만 다시 만들 수 있음")
            return report
        # tempfile honours TMPDIR; the copy is removed again whatever happens.
        scratch = Path(tempfile.mkdtemp(prefix="kw-evalinput-rebuild-"))
        try:
            build(folds_path, scratch / "val", encoder, groups_path, train_jsonl, train_dir, log=log)
            again = file_hashes(scratch / "val")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        differing = sorted(name for name in set(hashes) | set(again) if hashes.get(name) != again.get(name))
        n_jpg = sum(name.endswith(".jpg") for name in again)
        report.add("임시 폴더에 전부 다시 만든 결과와 sha256 이 같음", not differing,
                   f"파일 {len(again)}개(JPG {n_jpg}개) 비교" + (f", 다른 파일 {len(differing)}개 예: {differing[0]}" if differing else ""))
    return report


# ----------------------------------------------------------------------------- evidence

def jpeg_segments(data):
    """[(marker, payload)] of the segments before the scan data."""
    segments, pos = [], 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        segments.append((marker, data[pos + 4:pos + 2 + length]))
        if marker == 0xDA:
            break
        pos += 2 + length
    return segments


def marker_signature(data):
    names = []
    for marker, _ in jpeg_segments(data):
        names.append(MARKER_NAMES.get(marker) or (f"APP{marker - 0xE0}" if 0xE0 <= marker <= 0xEF else f"0x{marker:02X}"))
    return " ".join(names)


def diff_stats(a, b):
    """Absolute difference of two same-size RGB images, summarised from its histogram: no pixel leaves this function."""
    hist = ImageChops.difference(a, b).histogram()               # three bands of 256 bins
    counts = [hist[v] + hist[256 + v] + hist[512 + v] for v in range(256)]
    total = sum(counts)
    weighted = sum(v * c for v, c in enumerate(counts))
    return {"n": total, "sum": weighted, "mad": weighted / total, "same": counts[0] / total,
            "max": max(v for v, c in enumerate(counts) if c)}


def _open_rgb(source):
    with Image.open(source) as im:
        im.load()
        return im.copy()


def _spread(values):
    """median / 95th percentile / max of a list."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2], ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], ordered[-1]


def pil_quality_scan():
    """libjpeg quality values whose tables equal the recovered ones, and the nearest value with its distance."""
    probe = Image.new("RGB", (16, 16))
    exact, nearest = [], None
    for quality in range(1, 101):
        buf = io.BytesIO()
        probe.save(buf, "JPEG", quality=quality, subsampling=SUBSAMPLING)
        with Image.open(buf) as im:
            tables = [list(im.quantization[0]), list(im.quantization[1])]
        distance = sum(abs(a - b) for table, ref in zip(tables, QTABLES) for a, b in zip(table, ref))
        if distance == 0:
            exact.append(quality)
        if nearest is None or distance < nearest[1]:
            nearest = (quality, distance)
    return exact, nearest


def kit_evidence(out=sys.stdout):
    """How the ten kit JPEGs were made, measured on the files themselves."""
    pairs = kit_pairs()
    print(f"## 키트 예시 {len(pairs)}장\n", file=out)
    if not pairs:
        print("키트 예시 사진이 없어 건너뜁니다 (kit_local/sample-input/images).", file=out)
        return
    use_sips = sips_available()
    signatures, restart_rows, tables_ok = set(), 0, 0
    lines = ["| 키트 image_id 앞 8자 | 학습 사진 | JPG 크기 | PNG 크기 | 표·4:2:0·baseline | sips 90 과 바이트 | 키트↔PNG 평균 차 / 최대 | PIL↔키트 평균 차 / 최대 | PIL↔PNG 평균 차 / 최대 |",
             "|---|---|---|---|---|---|---|---|---|"]
    with tempfile.TemporaryDirectory(prefix="kw-evalinput-") as work:
        for jpg, png, sample_id in pairs:
            data = jpg.read_bytes()
            signatures.add(marker_signature(data))
            source, kit = _open_rgb(png), _open_rgb(jpg)
            with Image.open(jpg) as im:
                problem = jpeg_problem(im, source.size)
                size = im.size
            tables_ok += not problem
            interval = [int.from_bytes(p[:2], "big") for m, p in jpeg_segments(data) if m == 0xDD]
            restart_rows += interval == [-(-size[0] // 16)]         # one MCU row of a 4:2:0 image
            ours = _open_rgb(io.BytesIO(encode_pil(png)))
            same = ("같음" if encode_sips(png, work) == data else "다름") if use_sips else "미확인"
            k, o, p = diff_stats(kit, source), diff_stats(ours, kit), diff_stats(ours, source)
            lines.append(f"| {jpg.name[:8]} | {sample_id} | {size[0]}x{size[1]} | {source.size[0]}x{source.size[1]} | {problem or '일치'} | {same} "
                         f"| {k['mad']:.3f} / {k['max']} | {o['mad']:.3f} / {o['max']} | {p['mad']:.3f} / {p['max']} |")
        print("\n".join(lines), file=out)
        print(f"\n- 양자화 표·4:2:0·baseline·픽셀 크기가 복원한 설정과 같은 사진: {tables_ok}/{len(pairs)}", file=out)
        print(f"- 마커 순서가 서로 다른 종류: {len(signatures)}가지 → {sorted(signatures)}", file=out)
        print(f"- 재시작 간격(DRI)이 MCU 한 줄인 사진: {restart_rows}/{len(pairs)}", file=out)
        exact, nearest = pil_quality_scan()
        print(f"- libjpeg(PIL) quality 1~100 중 표가 같은 값: {exact or '없음'} (가장 가까운 값 quality={nearest[0]}, 표 값 차이 합 {nearest[1]})", file=out)
        if use_sips:
            jpg, png, sample_id = min(pairs, key=lambda pair: pair[0].stat().st_size)
            reference = jpg.read_bytes()
            hits = []
            for quality in range(70, 101):
                made = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", str(quality), str(png), "--out", str(Path(work) / "scan.jpg")],
                                      capture_output=True)
                if made.returncode == 0 and (Path(work) / "scan.jpg").read_bytes() == reference:
                    hits.append(quality)
            print(f"- sips formatOptions 70~100 중 {sample_id} 의 키트 JPG 와 바이트가 같은 값: {hits}", file=out)
        else:
            print("- sips 가 없는 환경이라 바이트 재현은 확인하지 못했습니다.", file=out)


def all_photo_evidence(out=sys.stdout, log=sys.stderr):
    """PNG-to-JPG differences over every training photo (and against sips where it exists). Takes a few minutes."""
    rows = load_rows()
    use_sips = sips_available()
    names = ["PIL↔PNG"] + (["sips↔PNG", "PIL↔sips"] if use_sips else [])
    per_photo = {name: [] for name in names}
    sizes = {"png": 0, "pil": 0, "sips": 0}
    identical = 0
    icc = {"png": 0, "pil": 0, "sips": 0, "pil_mad": [], "sips_mad": []}
    worst = None                                   # (largest single-value difference, sample_id, png path)
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="kw-evalinput-") as work:
        for n, row in enumerate(rows, 1):
            png = source_path(paths.TRAIN_DIR, row["image"])
            source = _open_rgb(png)
            pil_bytes = encode_pil(png)
            ours = _open_rgb(io.BytesIO(pil_bytes))
            sizes["png"] += png.stat().st_size
            sizes["pil"] += len(pil_bytes)
            per_photo["PIL↔PNG"].append(diff_stats(ours, source))
            if worst is None or per_photo["PIL↔PNG"][-1]["max"] > worst[0]:
                worst = (per_photo["PIL↔PNG"][-1]["max"], row["sample_id"], png)
            tagged = "icc_profile" in source.info
            icc["png"] += tagged
            icc["pil"] += "icc_profile" in ours.info
            if tagged:
                icc["pil_mad"].append(per_photo["PIL↔PNG"][-1]["mad"])
            if use_sips:
                sips_bytes = encode_sips(png, work)
                apple = _open_rgb(io.BytesIO(sips_bytes))
                sizes["sips"] += len(sips_bytes)
                identical += sips_bytes == pil_bytes
                per_photo["sips↔PNG"].append(diff_stats(apple, source))
                per_photo["PIL↔sips"].append(diff_stats(ours, apple))
                icc["sips"] += "icc_profile" in apple.info
                if tagged:
                    icc["sips_mad"].append(per_photo["sips↔PNG"][-1]["mad"])
            if log and (n % 100 == 0 or n == len(rows)):
                print(f"  비교 {n}/{len(rows)} ({time.time() - started:.0f}초)", file=log)
    print(f"## 학습 사진 {len(rows)}장 전체의 픽셀 차이 (0~255 눈금, RGB 세 채널)\n", file=out)
    print("| 비교 | 사진 | 전체 평균 차 | 사진별 평균 차: 중앙값 / 95% / 최대 | 사진별 최대 차: 중앙값 / 95% / 최대 | 값이 같은 채널 값 비율 |", file=out)
    print("|---|---|---|---|---|---|", file=out)
    for name in names:
        stats = per_photo[name]
        overall = sum(s["sum"] for s in stats) / sum(s["n"] for s in stats)
        same = sum(s["same"] * s["n"] for s in stats) / sum(s["n"] for s in stats)
        mad, top = _spread([s["mad"] for s in stats]), _spread([s["max"] for s in stats])
        print(f"| {name} | {len(stats)} | {overall:.3f} | {mad[0]:.3f} / {mad[1]:.3f} / {mad[2]:.3f} | {top[0]} / {top[1]} / {top[2]} | {100 * same:.1f}% |", file=out)
    print(f"\n- 파일 크기 합계: PNG {sizes['png'] / 1e6:.1f} MB, PIL JPG {sizes['pil'] / 1e6:.1f} MB"
          + (f", sips JPG {sizes['sips'] / 1e6:.1f} MB (PIL/sips = {sizes['pil'] / sizes['sips']:.4f})" if use_sips else ""), file=out)
    # Same tables without chroma subsampling, for the photo with the largest single difference.
    source = _open_rgb(worst[2])
    buf = io.BytesIO()
    source.save(buf, "JPEG", qtables=QTABLES, subsampling="4:4:4")
    full_chroma = diff_stats(_open_rgb(io.BytesIO(buf.getvalue())), source)["max"]
    print(f"- 채널 값 차이가 가장 큰 사진({worst[1]}, 최대 {worst[0]})을 같은 표로 4:4:4 저장하면 최대 {full_chroma}: 큰 차이는 4:2:0 색차 축소에서 나온다", file=out)
    print(f"- ICC 프로파일이 들어 있는 PNG: {icc['png']}장 → PIL JPG 에 프로파일이 남은 사진 {icc['pil']}장, "
          f"그 사진들의 PIL↔PNG 평균 차 최대 {max(icc['pil_mad'], default=0):.3f}", file=out)
    if use_sips:
        gap = max((abs(a - b) for a, b in zip(icc["pil_mad"], icc["sips_mad"])), default=0)
        print(f"- 같은 사진들의 sips JPG: 프로파일이 남은 사진 {icc['sips']}장, sips↔PNG 평균 차 최대 {max(icc['sips_mad'], default=0):.3f}, "
              f"사진별로 PIL↔PNG 평균 차와 벌어진 정도는 최대 {gap:.3f} (색 변환을 하지 않는 PIL 과 같은 수준)", file=out)
        print(f"- PIL 과 sips 의 JPG 가 바이트까지 같은 사진: {identical}/{len(rows)}", file=out)


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.evalinput", description="학습 사진으로 채점 서버와 같은 모양의 검증 입력을 만든다.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="data/val 을 만든다 (다시 실행하면 같은 바이트)")
    p_verify = sub.add_parser("verify", help="만든 결과를 원본과 대조한다")
    for p in (p_build, p_verify):
        p.add_argument("--folds", default=None, help="fold 파일 (기본: splits/folds_v1_k5_seed42.json)")
        p.add_argument("--out", default=None, help="출력 폴더 (기본: data/val)")
        p.add_argument("--groups", default=None, help="그룹 파일 (기본: splits/groups_v1.csv)")
    p_build.add_argument("--encoder", choices=ENCODERS, default="pil", help="pil: 어디서나 같은 결과(기본), sips: 맥 전용, 주최 측 변환과 같은 바이트")
    p_verify.add_argument("--rebuild", action="store_true", help="임시 폴더에 전부 다시 만들어 sha256 을 비교한다 (약 1분)")
    p_evidence = sub.add_parser("evidence", help="문서에 실은 근거 표를 다시 뽑는다")
    p_evidence.add_argument("--all", action="store_true", help="학습 사진 전체의 픽셀 차이 통계까지 (수 분)")
    args = parser.parse_args(argv)

    if args.cmd == "build":
        started = time.time()
        info = build(args.folds, args.out, args.encoder, args.groups)
        out_dir = Path(args.out or paths.VAL_DIR)
        print(f"저장: {out_dir}  (encoder={info['encoder']}, {time.time() - started:.0f}초)")
        print(f"  사진 {info['n_photos']}장, fold별 {info['fold_sizes']}, {BENCH_NAME} {info['bench']['n']}장")
        print(f"  digest {info['digest']}")
        return 0
    if args.cmd == "verify":
        report = verify(args.folds, args.out, args.groups, rebuild=args.rebuild)
        print(report.render())
        print(f"\n{'모두 통과' if report.ok else '실패 ' + str(len(report.failed())) + '건'} ({len(report.items)}개 항목)")
        return 0 if report.ok else 1
    kit_evidence()
    records, _ = make_plan()
    print(f"\n## {BENCH_NAME}\n\n{bench_table(records)}")
    if args.all:
        print()
        all_photo_evidence()
    return 0


if __name__ == "__main__":
    sys.exit(main())
