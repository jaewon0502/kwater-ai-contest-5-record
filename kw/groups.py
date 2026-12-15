"""Group the 1,045 training photos so that near-identical photos never straddle a validation split.

    .venv/bin/python -m kw.groups build              # features (cached) -> pair scores (cached) -> splits/groups_v1.csv
    .venv/bin/python -m kw.groups evidence           # every table quoted in docs/분할기준.md (markdown on stdout)
    .venv/bin/python -m kw.groups crop-check         # recall of the detector on crops and layouts made from the photos
    .venv/bin/python -m kw.groups band-check [--all] # pixel evidence for PIXEL_LINKS; --all searches every wide photo

The usual entry point is `python -m kw.splits build`, which calls build_groups() and then makes the folds.
Dev-only (not shipped). Photos are handled by script only: nothing here prints or exports pixels.

Rule (v1); the evidence is in docs/분할기준.md:
  1. Two photos are linked when their visual score is >= T_STRONG, or >= T_WEAK and some metadata
     that needs no viewing agrees (pixel size within SIZE_TOLERANCE, adjacent ids, near-identical
     scene_note, pHash).
  1b. The pairs in PIXEL_LINKS are linked too: bands cut out of composite sheets, which the patch
     matcher cannot see (the 8 bands score 0.42-0.67 against their sheets) and which a pixel template
     search confirms (band-check).
  2. A group is a connected component of the links (union-find), anywhere in the data set. A photo
     with no link is a group of its own. group_id = the sample_id of the group's first photo.
  3. Neither the source family nor the S number is a grouping key. The S number was meant to be one
     (S18C077 -> S18), but it turned out to say little about what a photo shows (60 nearest neighbours
     in the same S number against 40.5 by chance):
     66 of the 73 strong links inside the S family join different S numbers, S-number groups leave
     72 of all 91 strong links across folds (K=5), and merging whole S numbers along the links puts
     78% of the data in one group. s_number_groups() keeps the S-number rule for comparison.
     The families ADD and SBE are visual clusters but are not kept in one fold either: they hold most
     fire/chemical/electrical positives, so one fold would get nearly all of them (docs/분할기준.md 3-4, 8).

The visual score comes from DINOv2-small (Apache-2.0, pinned revision, CPU float32, one photo per
forward pass): patch-to-patch matching at two input scales, which is what catches crops. Perceptual
hashes (pHash, dHash; whole photo and 18 sub-regions; PIL + numpy) are computed for every photo
too; on this data they only corroborate, because near-exact copies are almost absent.
Features and pair scores are cached under data/work/splits/, so a rebuild is fast and byte-identical.
A cache is used only when the sha256 of every photo still matches the one stored in it.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

from kw.paths import DATA, MODELS, SPLITS, TRAIN_DIR, TRAIN_JSONL
from kw.rt.codes import ALL_CODES

VERSION = "v1"
GROUPS_CSV = SPLITS / f"groups_{VERSION}.csv"
WORK = DATA / "work" / "splits"            # caches and evidence tables (git-ignored)

DINO_NAME = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_DIR = MODELS / "dinov2-small"
DINO_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"   # model.safetensors
PATCH = 14
SCALES = (224, 448)                        # long side in pixels; 448 vs 224 aligns a crop of about half the frame
TORCH_THREADS = 4                          # fixed so that a re-extraction repeats bit for bit on this machine

S129_MERGE = tuple(f"S129{n:03d}" for n in range(1, 8))   # used by the S-number comparison and the S129 evidence only


# ----------------------------------------------------------------------------- labels and ids

def family_of(sample_id):
    """Source family by the shape of the id (the organiser documents no source field)."""
    if sample_id.startswith("stage"):
        return "stage"
    for prefix in ("ADD", "SBE", "CNEW", "SBC"):
        if sample_id.startswith(prefix):
            return prefix
    if re.fullmatch(r"S\d+C\d+", sample_id):
        return "S"
    raise ValueError(f"unknown sample_id shape: {sample_id!r}")


def s_number(sample_id):
    """S18C077 -> S18, S129003C041 -> S129003."""
    return sample_id.split("C", 1)[0]


def id_series(sample_id):
    """(series, running number) used for the 'adjacent ids' corroboration: stage3:T029 -> ('stage3:T', 29)."""
    m = re.fullmatch(r"(.*?)(\d+)", sample_id)
    return m.group(1), int(m.group(2))


def load_rows():
    """train.jsonl in file order, reduced to what grouping and stratification need."""
    rows = []
    for line in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        target = rec["target"]
        hazards = target.get("hazards") or {}
        rows.append({
            "sample_id": rec["sample_id"],
            "image": rec["image"],
            "family": family_of(rec["sample_id"]),
            "status": target["status"],
            "codes": tuple(c for c in ALL_CODES if c in hazards),
            "scene_note": (rec.get("notes") or {}).get("scene_note") or "",
        })
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample_id in train.jsonl")
    return rows


# ----------------------------------------------------------------------------- perceptual hashes

# Sub-regions as (left, top, right, bottom) fractions. A crop that roughly coincides with one of
# them hashes like that region of the full photo; anything in between is left to the patch matcher.
def _regions():
    out = [(0.0, 0.0, 1.0, 1.0)]
    for size in (0.75, 0.5):
        steps = (0.0, (1 - size) / 2, 1 - size)
        for top in steps:
            for left in steps:
                out.append((left, top, left + size, top + size))
    return tuple(out)


REGIONS = _regions()                       # 1 whole + 9 at 75% + 9 at 50% of each side


def _dct_matrix(n):
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_DCT32 = _dct_matrix(32)


def _pack(bits):
    return np.packbits(np.asarray(bits, dtype=np.uint8).ravel())


def phash_bits(gray):
    """64-bit pHash: 32x32 luminance -> 2-D DCT -> 8x8 low frequencies against their median (DC excluded)."""
    from PIL import Image
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT32 @ small @ _DCT32.T)[:8, :8]
    return _pack(low > np.median(low.ravel()[1:]))


def dhash_bits(gray):
    """64-bit dHash: 9x8 luminance, each pixel against its right neighbour."""
    from PIL import Image
    small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return _pack(small[:, 1:] > small[:, :-1])


def image_hashes(img):
    """(len(REGIONS), 8) uint8 pHash and dHash arrays for one PIL image."""
    gray = img.convert("L")
    w, h = gray.size
    ph, dh = [], []
    for left, top, right, bottom in REGIONS:
        box = (int(round(left * w)), int(round(top * h)), max(int(round(right * w)), 1), max(int(round(bottom * h)), 1))
        region = gray if (left, top, right, bottom) == (0.0, 0.0, 1.0, 1.0) else gray.crop(box)
        ph.append(phash_bits(region))
        dh.append(dhash_bits(region))
    return np.stack(ph), np.stack(dh)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a, b):
    """Hamming distances between two sets of packed hashes: (n, 8) x (m, 8) -> (n, m)."""
    return _POPCOUNT[a[:, None, :] ^ b[None, :, :]].sum(axis=2, dtype=np.int32)


# ----------------------------------------------------------------------------- DINOv2 features

def _resize_for_vit(img, long_side):
    """Keep the aspect ratio, long side = long_side, both sides multiples of the patch size (at least 2 patches)."""
    from PIL import Image
    w, h = img.size
    scale = long_side / max(w, h)
    tw = max(int(round(w * scale / PATCH)), 2) * PATCH
    th = max(int(round(h * scale / PATCH)), 2) * PATCH
    return img.resize((tw, th), Image.Resampling.BICUBIC)


def _load_dino():
    import torch
    from transformers import Dinov2Model
    weights = DINO_DIR / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            f"{weights} 가 없습니다. {DINO_NAME} (revision {DINO_REVISION}, Apache-2.0)를 models/dinov2-small 에 받아 두세요.")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != DINO_SHA256:
        raise ValueError(f"model.safetensors sha256 {digest} != pinned {DINO_SHA256}")
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(0)
    model = Dinov2Model.from_pretrained(str(DINO_DIR), local_files_only=True, dtype=torch.float32)
    return model.eval()


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _embed(model, img):
    """{scale: (cls (384,), grid (h, w), patch tokens (h*w, 384) float16)} for one RGB PIL image."""
    import torch
    out = {}
    for s in SCALES:
        small = _resize_for_vit(img, s)
        x = (np.asarray(small, dtype=np.float32) / 255.0 - _MEAN) / _STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        with torch.inference_mode():
            hidden = model(pixel_values=x).last_hidden_state[0].numpy()     # batch of one: no batch-composition effects
        cls = hidden[0] / np.linalg.norm(hidden[0])
        patches = hidden[1:] / np.linalg.norm(hidden[1:], axis=1, keepdims=True)
        out[s] = (cls, (small.size[1] // PATCH, small.size[0] // PATCH), patches.astype(np.float16))
    return out


def _image_sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _cache_key(rows):
    """Names the cache file: changes when the id list, a file name or size, or an extraction parameter changes.

    A content change that keeps the byte length is not seen here; _load_cache catches it with the
    per-photo sha256 stored in the cache.
    """
    h = hashlib.sha256()
    h.update(json.dumps({"scales": SCALES, "patch": PATCH, "regions": REGIONS, "dino": DINO_REVISION,
                         "threads": TORCH_THREADS, "v": 1}, sort_keys=True).encode())
    for r in rows:
        path = TRAIN_DIR / r["image"]
        h.update(f"{r['sample_id']}|{r['image']}|{path.stat().st_size}\n".encode())
    return h.hexdigest()[:16]


_VERIFIED = set()           # (photo folder, file names and stats, cached sha256s) already checked in this process


def _files_match(rows, cached_sha):
    """True when every photo file has the sha256 stored in a cache (about 1 s for the 1.7 GB).

    A positive answer is remembered for the same files with the same size and mtime, so that the
    several cache loads of one run hash the photos once.
    """
    names = tuple(r["image"] for r in rows)
    stats = tuple((st.st_size, st.st_mtime_ns) for st in ((TRAIN_DIR / name).stat() for name in names))
    key = (str(TRAIN_DIR), names, stats, tuple(cached_sha))
    if key in _VERIFIED:
        return True
    ok = len(cached_sha) == len(rows) and all(_image_sha(TRAIN_DIR / name) == sha for name, sha in zip(names, cached_sha))
    if ok:
        _VERIFIED.add(key)
    return ok


def _load_cache(path, rows, log=sys.stderr):
    """The arrays of a cache file, or None when it is missing or no longer describes the current photos."""
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    out = {k: data[k] for k in data.files}
    out["ids"] = [str(x) for x in out["ids"]]
    out["sha"] = [str(x) for x in out["sha"]]
    if out["ids"] != [r["sample_id"] for r in rows]:
        return None
    if not _files_match(rows, out["sha"]):
        if log:
            print(f"[groups] {path.name}: 사진 내용(sha256)이 캐시와 달라 다시 계산합니다", file=log, flush=True)
        return None
    return out


def extract_features(rows=None, force=False, log=sys.stderr):
    """Hashes, image sizes and DINOv2 tokens for every photo, cached under data/work/splits/.

    Returns a dict:
      ids            list of sample_id (file order)
      size           (N, 2) int32  width, height
      sha            list of sha256 of the image files (exact-duplicate check)
      phash, dhash   (N, R, 8) uint8
      cls{S}         (N, 384) float32, L2-normalised CLS token at long side S
      grid{S}        (N, 2) int32 patch-grid height, width
      off{S}         (N + 1,) int64 offsets into tok{S}
      tok{S}         (sum patches, 384) float16, L2-normalised patch tokens
    """
    rows = rows or load_rows()
    WORK.mkdir(parents=True, exist_ok=True)
    key = _cache_key(rows)
    cache = WORK / f"features_{VERSION}_{key}.npz"
    if not force:
        feats = _load_cache(cache, rows, log)
        if feats is not None:
            return feats

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None          # provided photos go up to 7,127 px wide; they are trusted local files
    model = _load_dino()

    n = len(rows)
    size = np.zeros((n, 2), dtype=np.int32)
    sha, phash, dhash = [], [], []
    cls = {s: np.zeros((n, 384), dtype=np.float32) for s in SCALES}
    grid = {s: np.zeros((n, 2), dtype=np.int32) for s in SCALES}
    toks = {s: [] for s in SCALES}
    for i, r in enumerate(rows):
        path = TRAIN_DIR / r["image"]
        sha.append(_image_sha(path))
        with Image.open(path) as handle:
            img = handle.convert("RGB")
        size[i] = img.size
        ph, dh = image_hashes(img)
        phash.append(ph)
        dhash.append(dh)
        for s, (c, hw, patches) in _embed(model, img).items():
            cls[s][i] = c
            grid[s][i] = hw
            toks[s].append(patches)
        if log and (i + 1) % 100 == 0:
            print(f"[groups] features {i + 1}/{n}", file=log, flush=True)

    feats = {"ids": np.array([r["sample_id"] for r in rows]), "sha": np.array(sha), "size": size,
             "phash": np.stack(phash), "dhash": np.stack(dhash)}
    for s in SCALES:
        lengths = np.array([len(t) for t in toks[s]], dtype=np.int64)
        feats[f"cls{s}"] = cls[s]
        feats[f"grid{s}"] = grid[s]
        feats[f"off{s}"] = np.concatenate([[0], np.cumsum(lengths)])
        feats[f"tok{s}"] = np.concatenate(toks[s], axis=0)
    np.savez(cache, **feats)
    feats["ids"] = [str(x) for x in feats["ids"]]
    feats["sha"] = [str(x) for x in feats["sha"]]
    return feats


# ----------------------------------------------------------------------------- pair scores

def _pair_score(a_lo, a_hi, b_lo, b_hi):
    """(sym, crop) for two photos given their float32 patch tokens at the low and the high scale."""
    sym = 0.0
    for a, b in ((a_lo, b_lo), (a_hi, b_hi)):
        s = a @ b.T
        sym = max(sym, min(float(s.max(1).values.mean()), float(s.max(0).values.mean())))
    a_in_b = float((a_lo @ b_hi.T).max(1).values.mean())      # a (coarse) inside b (fine)
    b_in_a = float((a_hi @ b_lo.T).max(0).values.mean())      # b (coarse) inside a (fine)
    return sym, max(a_in_b, b_in_a)


def pair_scores(rows=None, force=False, log=sys.stderr):
    """Similarity of every pair of photos, cached under data/work/splits/. All matrices are (N, N), symmetric.

      cls     CLS cosine, the larger of the two scales
      sym     same-framing score: every patch of each photo finds a close patch in the other
              (min of the two directions, best of the two scales)
      crop    crop score: every patch of one photo at 224 finds a close patch in the other at 448
              (best of the two directions), i.e. one photo shows about half of the other's frame
      phash, dhash   whole-image Hamming distances (0..64)
      phash_region   smallest pHash distance between a sub-region of one photo and the whole of the other
    plus ids, size (N, 2) and sha for the metadata checks.
    """
    rows = rows or load_rows()
    WORK.mkdir(parents=True, exist_ok=True)
    cache = WORK / f"pairs_{VERSION}_{_cache_key(rows)}.npz"
    if not force:
        out = _load_cache(cache, rows, log)
        if out is not None:
            return out

    import torch
    feats = extract_features(rows, log=log)
    torch.set_num_threads(TORCH_THREADS)
    n = len(rows)
    lo, hi = SCALES
    cls = np.maximum(feats[f"cls{lo}"] @ feats[f"cls{lo}"].T, feats[f"cls{hi}"] @ feats[f"cls{hi}"].T)
    ph, dh = feats["phash"], feats["dhash"]
    phash = hamming(ph[:, 0], ph[:, 0]).astype(np.uint8)
    dhash = hamming(dh[:, 0], dh[:, 0]).astype(np.uint8)
    phash_region = np.full((n, n), 64, dtype=np.uint8)
    for r in range(1, ph.shape[1]):
        d = hamming(ph[:, r], ph[:, 0]).astype(np.uint8)
        phash_region = np.minimum(phash_region, np.minimum(d, d.T))

    tok = {s: torch.from_numpy(feats[f"tok{s}"].astype(np.float32)) for s in SCALES}
    off = {s: feats[f"off{s}"] for s in SCALES}

    def tokens(i, s):
        return tok[s][off[s][i]:off[s][i + 1]]

    sym = np.zeros((n, n), dtype=np.float32)
    crop = np.zeros((n, n), dtype=np.float32)
    with torch.inference_mode():
        for i in range(n):
            a_lo, a_hi = tokens(i, lo), tokens(i, hi)
            for j in range(i + 1, n):
                sym[i, j], crop[i, j] = _pair_score(a_lo, a_hi, tokens(j, lo), tokens(j, hi))
                sym[j, i], crop[j, i] = sym[i, j], crop[i, j]
            if log and (i + 1) % 100 == 0:
                print(f"[groups] pair scores {i + 1}/{n}", file=log, flush=True)

    out = {"ids": np.array(feats["ids"]), "sha": np.array(feats["sha"]), "size": feats["size"],
           "cls": cls.astype(np.float32), "sym": sym, "crop": crop,
           "phash": phash, "dhash": dhash, "phash_region": phash_region}
    np.savez(cache, **out)
    out["ids"] = list(feats["ids"])
    out["sha"] = list(feats["sha"])
    return out


def visual(scores):
    """The one number thresholds are applied to: same framing or crop, whichever is stronger."""
    return np.maximum(scores["sym"], scores["crop"])


# ----------------------------------------------------------------------------- links and groups

# Thresholds on visual(); how they were chosen is in docs/분할기준.md (similarity bands vs metadata agreement).
T_STRONG = 0.72        # at or above: linked on the image evidence alone
T_WEAK = 0.64          # [T_WEAK, T_STRONG): linked only when metadata that needs no viewing agrees
TEXT_JACCARD = 0.20    # scene_note character-trigram Jaccard counted as "near-identical sentence"
ADJACENT_IDS = 3       # same id series and running numbers at most this far apart
PHASH_SAME = 12        # whole-image pHash distance counted as "same picture"
SIZE_TOLERANCE = 1     # width and height each this close count as "same pixel size": 1 px is resize rounding
LINKS_CSV = WORK / f"links_{VERSION}.csv"

# Bands cut out of the composite sheets S146C002/4/5/6, linked whatever the patch score says (rule 1b).
# Each (band, sheet, evidence) was confirmed by pixel template matching of the band's fine detail inside the
# sheet; `python -m kw.groups band-check` re-measures them against a null of other wide photos in the same
# sheets, and `band-check --all` repeats the search of every wide photo inside every other photo.
PIXEL_LINKS = (
    ("S82C027", "S146C002", "ZNCC 0.95, 4/4 quarters in place"),
    ("S129002C036", "S146C002", "ZNCC 0.98, 4/4 quarters in place"),
    ("S28C042", "S146C004", "ZNCC 0.82, 4/4 quarters in place"),
    ("S129002C029", "S146C005", "ZNCC 0.52, 4/4 quarters in place"),
    ("S129006C038", "S146C005", "ZNCC 0.49, 4/4 quarters in place"),
    ("S87C040", "S146C006", "ZNCC 0.41, 4/4 quarters in place"),
    ("S129006C047", "S146C005", "ZNCC 0.65, 1/4 quarters; isolated full-width row 34 sd above the rest"),
    ("stage6:Q053", "S146C006", "ZNCC 0.30, 2/4 quarters; isolated full-width row 27 sd above the rest"),
)


def _trigrams(text):
    """Character trigrams without whitespace; a note shorter than 3 characters has none (no corroboration)."""
    text = re.sub(r"\s+", "", text)
    return frozenset(text[k:k + 3] for k in range(len(text) - 2))


def text_jaccard(a, b):
    ga, gb = _trigrams(a), _trigrams(b)
    union = len(ga | gb)
    return len(ga & gb) / union if union else 0.0


def same_size(a, b):
    """(width, height) pairs that count as the same camera output: each side within SIZE_TOLERANCE pixels."""
    return abs(int(a[0]) - int(b[0])) <= SIZE_TOLERANCE and abs(int(a[1]) - int(b[1])) <= SIZE_TOLERANCE


def corroboration(rows, scores, i, j):
    """Metadata agreements for one pair, as a tuple of names (empty = none). Needs no viewing."""
    out = []
    if same_size(scores["size"][i], scores["size"][j]):
        out.append("size")
    si, sj = id_series(rows[i]["sample_id"]), id_series(rows[j]["sample_id"])
    if si[0] == sj[0] and abs(si[1] - sj[1]) <= ADJACENT_IDS:
        out.append("adjacent")
    if text_jaccard(rows[i]["scene_note"], rows[j]["scene_note"]) >= TEXT_JACCARD:
        out.append("text")
    if int(scores["phash"][i, j]) <= PHASH_SAME:
        out.append("phash")
    return tuple(out)


def find_links(rows, scores, t_strong=T_STRONG, t_weak=T_WEAK, pixel_links=PIXEL_LINKS):
    """Near-duplicate links, sorted by (i, j) in file order. Each is a dict with the evidence for the link.

    reason: "visual" (>= t_strong), "visual+<meta>" (>= t_weak with metadata), "identical_file", "pixel_band".
    """
    vis = visual(scores)
    n = len(rows)
    links = []
    ii, jj = np.where(np.triu(vis >= min(t_weak, t_strong), 1))
    seen = set()
    for i, j in zip(ii.tolist(), jj.tolist()):
        v = float(vis[i, j])
        meta = corroboration(rows, scores, i, j)
        if v >= t_strong:
            reason = "visual"
        elif meta:
            reason = "visual+" + "+".join(meta)
        else:
            continue
        seen.add((i, j))
        links.append(_link(rows, scores, vis, i, j, "+".join(meta), reason))
    # Byte-identical files are linked whatever the scores say (there are none in the provided set).
    by_sha = {}
    for i, digest in enumerate(scores["sha"]):
        by_sha.setdefault(digest, []).append(i)
    for members in by_sha.values():
        for j in members[1:]:
            if (members[0], j) not in seen:
                seen.add((members[0], j))
                links.append(_link(rows, scores, vis, members[0], j, "", "identical_file"))
    # Bands of composite sheets (rule 1b), when both photos are in `rows`.
    index = {row["sample_id"]: k for k, row in enumerate(rows)}
    for a, b, _ in pixel_links:
        if a in index and b in index:
            i, j = sorted((index[a], index[b]))
            if (i, j) not in seen:
                seen.add((i, j))
                links.append(_link(rows, scores, vis, i, j, "", "pixel_band"))
    links.sort(key=lambda link: (link["i"], link["j"]))
    return links


def _link(rows, scores, vis, i, j, meta, reason):
    return {"i": i, "j": j, "a": rows[i]["sample_id"], "b": rows[j]["sample_id"], "visual": float(vis[i, j]),
            "sym": float(scores["sym"][i, j]), "crop": float(scores["crop"][i, j]), "cls": float(scores["cls"][i, j]),
            "phash": int(scores["phash"][i, j]), "dhash": int(scores["dhash"][i, j]), "meta": meta, "reason": reason}


def components(n, pairs):
    """Union-find. Returns a list: element -> smallest index of its component."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)       # the root is always the earliest photo in file order
    return [find(x) for x in range(n)]


def groups_from_links(rows, links):
    """{sample_id: group_id}; a group is named after its first photo in file order."""
    root = components(len(rows), [(link["i"], link["j"]) for link in links])
    return {row["sample_id"]: rows[root[k]]["sample_id"] for k, row in enumerate(rows)}


def s_number_groups(rows):
    """The S-number rule, kept for comparison only: S family by S number (S129001..7 merged), others alone."""
    out = {}
    for row in rows:
        sid = row["sample_id"]
        if row["family"] == "S":
            out[sid] = "S129" if s_number(sid) in S129_MERGE else s_number(sid)
        else:
            out[sid] = sid
    return out


def write_groups(rows, group_of, path=None):
    path = Path(path) if path else GROUPS_CSV
    size = {}
    for g in group_of.values():
        size[g] = size.get(g, 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sample_id", "group_id", "family", "rule"])
        for row in rows:
            g = group_of[row["sample_id"]]
            writer.writerow([row["sample_id"], g, row["family"], "neardup" if size[g] > 1 else "single"])
    return path


def write_links(links, path=None):
    """Evidence table for the links (ids and numbers only), kept next to the caches."""
    path = Path(path) if path else LINKS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["a", "b", "reason", "visual", "sym", "crop", "cls", "phash", "dhash"])
        for link in links:
            writer.writerow([link["a"], link["b"], link["reason"], f"{link['visual']:.4f}", f"{link['sym']:.4f}",
                             f"{link['crop']:.4f}", f"{link['cls']:.4f}", link["phash"], link["dhash"]])
    return path


def build_groups(out_path=None, log=sys.stderr, write=True):
    """Rebuild the grouping. Returns {sample_id: group_id}; writes splits/groups_v1.csv unless write=False."""
    rows = load_rows()
    scores = pair_scores(rows, log=log)
    links = find_links(rows, scores)
    group_of = groups_from_links(rows, links)
    if write:
        write_groups(rows, group_of, out_path)
        write_links(links)
    return group_of


# ----------------------------------------------------------------------------- evidence (docs/분할기준.md)

def _upper(matrix):
    n = matrix.shape[0]
    return matrix[np.triu_indices(n, 1)]


def poisson_sf(k, lam):
    """P(X >= k) for X ~ Poisson(lam): how surprising k observed is against lam expected."""
    term, below = float(np.exp(-lam)), 0.0
    for i in range(int(k)):
        below += term
        term *= lam / (i + 1)
    return max(0.0, 1.0 - below)


def _pair_meta(rows, scores):
    """Boolean vectors over all pairs (upper triangle, row-major): metadata that needs no viewing."""
    n = len(rows)
    iu = np.triu_indices(n, 1)
    size = scores["size"].astype(np.int64)
    size_close = (np.abs(size[iu[0]] - size[iu[1]]) <= SIZE_TOLERANCE).all(axis=1)
    series = [id_series(r["sample_id"]) for r in rows]
    name = np.array([s[0] for s in series])
    number = np.array([s[1] for s in series])
    same_series = name[iu[0]] == name[iu[1]]
    adjacent = same_series & (np.abs(number[iu[0]] - number[iu[1]]) <= ADJACENT_IDS)
    codes = np.array(["|".join(r["codes"]) for r in rows])
    same_codes = codes[iu[0]] == codes[iu[1]]
    return iu, {"size": size_close, "series": same_series, "adjacent": adjacent, "codes": same_codes}


def band_table(rows, scores, edges=(0.50, 0.55, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.80, 1.01)):
    """How often metadata agrees, by similarity band. The band where agreement leaves the base rate is the signal."""
    iu, meta = _pair_meta(rows, scores)
    vis = _upper(visual(scores))
    lines = [f"| visual 구간 | 쌍 수 | 픽셀 크기 같음(±{SIZE_TOLERANCE}px) | 같은 번호대·번호 차 3 이하 | 코드 조합 동일 |",
             "|---|---|---|---|---|"]

    def row(label, mask):
        k = int(mask.sum())
        if k == 0:
            return
        lines.append(f"| {label} | {k:,} | {meta['size'][mask].mean() * 100:.1f}% | "
                     f"{meta['adjacent'][mask].mean() * 100:.2f}% | {meta['codes'][mask].mean() * 100:.1f}% |")

    row("전체(기준선)", np.ones(len(vis), dtype=bool))
    for lo_edge, hi_edge in zip(edges[:-1], edges[1:]):
        label = f"{lo_edge:.2f}~{hi_edge:.2f}" if hi_edge <= 1 else f"{lo_edge:.2f} 이상"
        row(label, (vis >= lo_edge) & (vis < hi_edge))
    return "\n".join(lines)


def size_tolerance_table(scores, bands=((0.60, 0.64), (T_WEAK, T_STRONG), (T_STRONG, 1.01))):
    """Why a 1 px difference counts as the same size: enrichment over the base rate by size difference and band."""
    vis = _upper(visual(scores))
    size = scores["size"].astype(np.int64)
    iu = np.triu_indices(size.shape[0], 1)
    diff = np.abs(size[iu[0]] - size[iu[1]]).max(axis=1)
    head = "| 가로·세로 차이(큰 쪽) | 전체 쌍 중 비율 | " + " | ".join(
        f"visual {lo:.2f}~{hi:.2f}" if hi <= 1 else f"visual {lo:.2f} 이상" for lo, hi in bands) + " |"
    lines = [head, "|" + "---|" * (2 + len(bands))]
    for label, lo, hi in (("0px (완전히 같음)", 0, 0), ("1px", 1, 1), ("2px", 2, 2), ("3~5px", 3, 5)):
        mask = (diff >= lo) & (diff <= hi)
        base = mask.mean()
        cells = []
        for b_lo, b_hi in bands:
            band = (vis >= b_lo) & (vis < b_hi)
            k = int(mask[band].sum())
            cells.append(f"{k}쌍 ({mask[band].mean() / base:.1f}배)" if base else "-")
        lines.append(f"| {label} | {base * 100:.3f}% | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def null_table(scores, thresholds=(0.60, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.80)):
    """Observed pairs above a threshold against a normal fitted to the bulk (median and 90th percentile)."""
    from statistics import NormalDist
    vis = _upper(visual(scores))
    median = float(np.median(vis))
    sigma = (float(np.quantile(vis, 0.90)) - median) / NormalDist().inv_cdf(0.90)
    lines = [f"전체 {len(vis):,}쌍의 visual: 중앙값 {median:.3f}, 90% {np.quantile(vis, 0.9):.3f}, 99% {np.quantile(vis, 0.99):.3f}, "
             f"99.9% {np.quantile(vis, 0.999):.3f}, 최대 {vis.max():.3f}. 중앙값과 90% 지점으로 맞춘 정규분포의 표준편차 {sigma:.4f}.",
             "", "| 기준 | 실제 쌍 수 | 무관한 쌍만 있다면 기대되는 수 |", "|---|---|---|"]
    for t in thresholds:
        expected = len(vis) * (1 - NormalDist(median, sigma).cdf(t))
        lines.append(f"| {t:.2f} 이상 | {int((vis >= t).sum()):,} | {expected:.1f} |")
    return "\n".join(lines)


def sensitivity_table(rows, scores, strong=(0.80, 0.76, 0.74, 0.72, 0.70, 0.68, 0.66), weak=(None, 0.66, 0.64, 0.62, 0.60)):
    """Grouping across thresholds. weak=None means no metadata-corroborated band."""
    lines = ["| 강한 기준 | 보조 기준 | 링크 | 그룹 | 2장 이상 그룹 | 그 안의 사진 | 가장 큰 그룹 |", "|---|---|---|---|---|---|---|"]
    for ts in strong:
        for tw in weak:
            if tw is not None and tw >= ts:
                continue
            links = find_links(rows, scores, t_strong=ts, t_weak=ts if tw is None else tw)
            sizes = {}
            for g in groups_from_links(rows, links).values():
                sizes[g] = sizes.get(g, 0) + 1
            multi = [s for s in sizes.values() if s > 1]
            mark = " **(채택)**" if (ts, tw) == (T_STRONG, T_WEAK) else ""
            lines.append(f"| {ts:.2f} | {'없음' if tw is None else f'{tw:.2f}'}{mark} | {len(links)} | {len(sizes)} | "
                         f"{len(multi)} | {sum(multi)} | {max(sizes.values())} |")
    return "\n".join(lines)


def s_number_table(rows, scores):
    """Does the S number say anything about what a photo looks like? Nearest neighbour and link rates."""
    n = len(rows)
    vis = visual(scores).copy()
    np.fill_diagonal(vis, -1.0)
    nearest = vis.argmax(axis=1)
    snum = np.array([s_number(r["sample_id"]) if r["family"] == "S" else "" for r in rows])
    is_s = snum != ""
    lines = ["| S번호 | 사진 | 가장 닮은 사진이 같은 S번호 | 우연일 때 기대 |", "|---|---|---|---|"]
    obs_total = exp_total = 0.0
    for s in sorted(set(snum[is_s]), key=lambda x: (-int((snum == x).sum()), x)):
        members = np.where(snum == s)[0]
        obs = int(sum(snum[nearest[i]] == s for i in members))
        exp = len(members) * (len(members) - 1) / (n - 1)
        obs_total += obs
        exp_total += exp
        if len(members) >= 20:
            lines.append(f"| {s} | {len(members)} | {obs} ({obs / len(members) * 100:.0f}%) | {exp:.1f} ({exp / len(members) * 100:.0f}%) |")
    lines.append(f"| S 계열 전체 | {int(is_s.sum())} | {int(obs_total)} ({obs_total / is_s.sum() * 100:.1f}%) | "
                 f"{exp_total:.1f} ({exp_total / is_s.sum() * 100:.1f}%) |")
    lines += ["", f"S 계열 전체: 관측 {int(obs_total)}장 대 기대 {exp_total:.1f}장, {obs_total / exp_total:.2f}배 "
                  f"(포아송 근사 p = {poisson_sf(obs_total, exp_total):.3f})."]

    iu = np.triu_indices(n, 1)
    both_s = is_s[iu[0]] & is_s[iu[1]]
    same = both_s & (snum[iu[0]] == snum[iu[1]])
    cross = both_s & ~same
    in129 = np.array([s in S129_MERGE for s in snum])
    cross129 = cross & in129[iu[0]] & in129[iu[1]]
    cross_other = cross & ~cross129
    v = _upper(visual(scores))
    lines += ["", "| S 계열 안의 쌍 | 쌍 수 | visual 평균 | 0.66 이상 | 0.72 이상 |", "|---|---|---|---|---|"]
    for label, mask in (("같은 S번호", same), ("서로 다른 S12900x끼리", cross129), ("그 밖의 서로 다른 S번호", cross_other)):
        k = int(mask.sum())
        hi66, hi72 = int((v[mask] >= 0.66).sum()), int((v[mask] >= T_STRONG).sum())
        lines.append(f"| {label} | {k:,} | {v[mask].mean():.3f} | {hi66} ({hi66 / k * 100:.3f}%) | {hi72} ({hi72 / k * 100:.3f}%) |")
    excess = []
    for t in (T_WEAK, 0.66, 0.68, T_STRONG):
        seen, expected = int((v[cross129] >= t).sum()), float((v[cross_other] >= t).mean()) * int(cross129.sum())
        excess.append(f"{t:.2f} 이상 {seen}쌍 대 {expected:.1f}쌍({seen / expected:.2f}배, p = {poisson_sf(seen, expected):.3f})")
    lines += ["", "서로 다른 S12900x끼리를 그 밖의 서로 다른 S번호의 비율로 기대한 값과 비교하면: " + ", ".join(excess) + "."]

    idx129 = np.where(in129)[0]
    to_same = int(sum(snum[nearest[i]] == snum[i] for i in idx129))
    to_other129 = int(sum(in129[nearest[i]] and snum[nearest[i]] != snum[i] for i in idx129))
    exp_other129 = sum((in129.sum() - (snum == snum[i]).sum()) / (n - 1) for i in idx129)
    lines += ["", f"S129001~S129007 {len(idx129)}장: 가장 닮은 사진이 같은 S12900x 안에 있는 경우 {to_same}장, "
                  f"다른 S12900x에 있는 경우 {to_other129}장(우연일 때 기대 {exp_other129:.1f}장, "
                  f"p = {poisson_sf(to_other129, exp_other129):.3f}), "
                  f"S129 밖에 있는 경우 {len(idx129) - to_same - to_other129}장."]
    return "\n".join(lines)


def family_table(rows, scores, fold_ofs):
    """The section 3-1 test applied to the source families, and what the families hold. fold_ofs = {k: fold_of}."""
    from kw.rt.codes import MAJOR_CODES
    n = len(rows)
    vis = visual(scores).copy()
    np.fill_diagonal(vis, -1.0)
    nearest = vis.argmax(axis=1)
    fam = np.array([r["family"] for r in rows])
    ks = sorted(fold_ofs, reverse=True)
    lines = ["| 계열 | 사진 | 가장 닮은 사진이 같은 계열 | 우연일 때 기대 | " + " | ".join(f"걸친 fold 수 (K={k})" for k in ks) + " |",
             "|" + "---|" * (4 + len(ks))]
    for name in sorted(set(fam), key=lambda x: (-int((fam == x).sum()), x)):
        members = np.where(fam == name)[0]
        obs = int((fam[nearest[members]] == name).sum())
        exp = len(members) * (len(members) - 1) / (n - 1)
        spread = [str(len({fold_ofs[k][rows[i]["sample_id"]] for i in members})) for k in ks]
        lines.append(f"| {name} | {len(members)} | {obs} ({obs / len(members) * 100:.0f}%) | {exp:.1f} ({exp / len(members) * 100:.0f}%) | "
                     + " | ".join(spread) + " |")
    lines += ["", "| 코드 | 양성 | ADD | SBE | 둘의 합 |", "|---|---|---|---|---|"]
    for code in MAJOR_CODES:
        pos = [r["family"] for r in rows if code in r["codes"]]
        add, sbe = pos.count("ADD"), pos.count("SBE")
        lines.append(f"| {code} | {len(pos)} | {add} | {sbe} | {add + sbe} ({(add + sbe) / len(pos) * 100:.0f}%) |")
    return "\n".join(lines)


def s129_table(rows, scores):
    """S129001..S129007 against the other S numbers: numbering, image sizes, label-sentence overlap."""
    by_s = {}
    for k, row in enumerate(rows):
        if row["family"] == "S":
            by_s.setdefault(s_number(row["sample_id"]), []).append(k)
    lines = ["| S번호 | 사진 | C번호 범위 | 서로 다른 픽셀 크기 | 가로 중앙값 | 가로세로비 중앙값 |", "|---|---|---|---|---|---|"]

    def describe(label, members):
        c = sorted(int(rows[k]["sample_id"].split("C")[1]) for k in members)
        size = scores["size"][members]
        lines.append(f"| {label} | {len(members)} | {c[0]}~{c[-1]} | {len({tuple(x) for x in size.tolist()})} | "
                     f"{int(np.median(size[:, 0]))} | {np.median(size[:, 0] / size[:, 1]):.2f} |")

    for s in S129_MERGE:
        describe(s, by_s[s])
    for s in ("S73", "S82", "S87", "S91", "S121", "S125"):          # other batches numbered C001..C050, for comparison
        describe(s + " (비교)", by_s[s])
    used = {}
    for s in S129_MERGE:
        for k in by_s[s]:
            c = int(rows[k]["sample_id"].split("C")[1])
            used[c] = used.get(c, 0) + 1
    lines += ["", f"S129001~S129007 {sum(used.values())}장이 쓰는 C번호는 {len(used)}가지이고, 그중 {sum(1 for v in used.values() if v > 1)}가지가 "
                  "둘 이상의 S12900x에서 겹친다. 각 S12900x가 C001부터 따로 번호를 매긴 묶음이라는 뜻이다."]

    grams = {k: _trigrams(rows[k]["scene_note"]) for members in by_s.values() for k in members}
    stats = {"같은 S번호": [], "서로 다른 S12900x끼리": [], "그 밖의 서로 다른 S번호": []}
    names = sorted(by_s)
    for a_pos, a in enumerate(names):
        for b in names[a_pos:]:
            label = "같은 S번호" if a == b else ("서로 다른 S12900x끼리" if a in S129_MERGE and b in S129_MERGE else "그 밖의 서로 다른 S번호")
            bucket = stats[label]
            for x_pos, x in enumerate(by_s[a]):
                for y in (by_s[a][x_pos + 1:] if a == b else by_s[b]):
                    union = len(grams[x] | grams[y])
                    bucket.append(len(grams[x] & grams[y]) / union if union else 0.0)
    lines += ["", "| scene_note 문장 겹침(글자 3-gram Jaccard) | 쌍 수 | 평균 | 99.9% 지점 | 0.3 이상 |", "|---|---|---|---|---|"]
    for label, values in stats.items():
        v = np.array(values)
        lines.append(f"| {label} | {len(v):,} | {v.mean():.4f} | {np.quantile(v, 0.999):.3f} | {int((v >= 0.3).sum())} ({(v >= 0.3).mean() * 100:.4f}%) |")
    return "\n".join(lines)


def _strength(link):
    if link["reason"] == "visual":
        return "강한 기준"
    return "보조 기준" if link["reason"].startswith("visual+") else "픽셀 대조"


def link_summary(rows, links, group_of):
    """Counts quoted in the doc: links by kind, group sizes, how the minority codes are affected."""
    fam = {r["sample_id"]: r["family"] for r in rows}
    by_id = {r["sample_id"]: r for r in rows}
    kinds = {}
    for link in links:
        fa, fb = fam[link["a"]], fam[link["b"]]
        if fa == "S" and fb == "S":
            kind = "S–S 같은 S번호" if s_number(link["a"]) == s_number(link["b"]) else "S–S 다른 S번호"
        elif fa == "S" or fb == "S":
            kind = "S–비S"
        else:
            kind = "비S–비S 같은 계열" if fa == fb else "비S–비S 다른 계열"
        kinds.setdefault(kind, {"강한 기준": 0, "보조 기준": 0, "픽셀 대조": 0})[_strength(link)] += 1
    lines = ["| 링크 종류 | 강한 기준 | 보조 기준(메타데이터 일치) | 픽셀 대조(합성 사진의 띠) |", "|---|---|---|---|"]
    for kind in sorted(kinds):
        lines.append(f"| {kind} | {kinds[kind]['강한 기준']} | {kinds[kind]['보조 기준']} | {kinds[kind]['픽셀 대조']} |")
    lines.append("| 합계 | " + " | ".join(str(sum(k[s] for k in kinds.values())) for s in ("강한 기준", "보조 기준", "픽셀 대조")) + " |")
    meta = {}
    for link in links:
        if link["reason"].startswith("visual+"):
            meta[link["meta"]] = meta.get(link["meta"], 0) + 1
    lines += ["", "보조 기준 링크의 일치 정보: " + ", ".join(f"{k} {v}개" for k, v in sorted(meta.items(), key=lambda kv: (-kv[1], kv[0])))]

    members = {}
    for sid, g in group_of.items():
        members.setdefault(g, []).append(sid)
    hist = {}
    for m in members.values():
        hist[len(m)] = hist.get(len(m), 0) + 1
    lines += ["", "그룹 크기 분포: " + ", ".join(f"{size}장 {count}개" for size, count in sorted(hist.items()))]

    lines += ["", "| 그룹(첫 사진) | 사진 | 계열 구성 | S번호 수 | 코드(양성 수) |", "|---|---|---|---|---|"]
    for g, m in sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:12]:
        fams, codes = {}, {}
        for sid in m:
            fams[fam[sid]] = fams.get(fam[sid], 0) + 1
            for code in by_id[sid]["codes"]:
                codes[code] = codes.get(code, 0) + 1
        n_s = len({s_number(sid) for sid in m if fam[sid] == "S"})
        lines.append(f"| {g} | {len(m)} | {', '.join(f'{k} {v}' for k, v in sorted(fams.items()))} | {n_s} | "
                     f"{', '.join(f'{k} {v}' for k, v in sorted(codes.items(), key=lambda kv: -kv[1])) or '위험없음만'} |")

    lines += ["", "| 코드 | 양성 | 그중 2장 이상 그룹에 든 사진 | 한 그룹에 몰린 최대 양성 수 | 양성이 있는 그룹 수 |", "|---|---|---|---|---|"]
    for code in ("electrical_energy", "fire_explosion", "chemical_exposure", "caught_in_machine", "struck_by_lifting"):
        pos = [r["sample_id"] for r in rows if code in r["codes"]]
        per_group = {}
        for sid in pos:
            per_group[group_of[sid]] = per_group.get(group_of[sid], 0) + 1
        in_multi = sum(1 for sid in pos if len(members[group_of[sid]]) > 1)
        lines.append(f"| {code} | {len(pos)} | {in_multi} | {max(per_group.values())} | {len(per_group)} |")
    return "\n".join(lines)


def unlinked_band_summary(rows, scores, links, group_of, fold_ofs):
    """The pairs of the corroborated band that were not linked: how many, and how many straddle the folds."""
    vis = visual(scores)
    linked = {(link["i"], link["j"]) for link in links}
    ii, jj = np.where(np.triu((vis >= T_WEAK) & (vis < T_STRONG), 1))
    left = [(i, j) for i, j in zip(ii.tolist(), jj.tolist()) if (i, j) not in linked]
    ids = [r["sample_id"] for r in rows]
    same_group = sum(group_of[ids[i]] == group_of[ids[j]] for i, j in left)
    apart = {k: sum(fold_ofs[k][ids[i]] != fold_ofs[k][ids[j]] for i, j in left) for k in sorted(fold_ofs, reverse=True)}
    return (f"{T_WEAK:.2f}~{T_STRONG:.2f} 구간의 쌍 {len(ii):,}개 가운데 잇지 않은 쌍 {len(left):,}개: 다른 링크를 거쳐 이미 같은 그룹 "
            f"{same_group}개, " + ", ".join(f"K={k}에서 서로 다른 fold {n}개" for k, n in apart.items()) + ".")


def s_rule_comparison(rows, links, seed=42):
    """What the S-number rule would leave across folds: links whose two photos land in different folds."""
    from kw import splits
    lines = ["| 묶는 단위 | K | 그룹 | 가장 큰 그룹 | fold가 갈리는 링크 (강한 기준 / 전체) |", "|---|---|---|---|---|"]
    strong = [link for link in links if link["reason"] == "visual"]
    # The S-number rule taken literally: S numbers stay whole and every link merges whole groups.
    index = {row["sample_id"]: k for k, row in enumerate(rows)}
    first_of = {}
    chain = []
    base = s_number_groups(rows)
    for row in rows:
        g = base[row["sample_id"]]
        if g in first_of:
            chain.append((first_of[g], index[row["sample_id"]]))
        else:
            first_of[g] = index[row["sample_id"]]
    for label, used in (("S번호를 통째로 두고 강한 기준 링크로 그룹 병합", strong), ("S번호를 통째로 두고 모든 링크로 그룹 병합", links)):
        root = components(len(rows), chain + [(link["i"], link["j"]) for link in used])
        sizes = {}
        for r in root:
            sizes[r] = sizes.get(r, 0) + 1
        lines.append(f"| {label} | - | {len(sizes)} | {max(sizes.values())} | 0 (대신 한 그룹이 {max(sizes.values()) / len(rows) * 100:.0f}%) |")
    for label, group_of in (("S번호(S129 통합), 비S는 낱장", base), ("채택안(근접 중복 묶음)", groups_from_links(rows, links))):
        sizes = {}
        for g in group_of.values():
            sizes[g] = sizes.get(g, 0) + 1
        for k in (5, 3):
            fold_of = splits.make_folds(rows, group_of, k=k, seed=seed)
            cut_all = sum(fold_of[link["a"]] != fold_of[link["b"]] for link in links)
            cut_strong = sum(fold_of[link["a"]] != fold_of[link["b"]] for link in strong)
            lines.append(f"| {label} | {k} | {len(sizes)} | {max(sizes.values())} | {cut_strong}/{len(strong)} / {cut_all}/{len(links)} |")
    return "\n".join(lines)


def hash_table(scores):
    """Hash distances against the embedding: how many low-distance pairs the embedding also calls similar."""
    cls = _upper(scores["cls"])
    lines = ["| 해시 | 기준 | 쌍 수 | 그중 CLS 0.7 이상 | 그중 CLS 0.5 미만 |", "|---|---|---|---|---|"]
    for name, key, cuts in (("pHash 전체", "phash", (10, 12, 14, 16)), ("dHash 전체", "dhash", (8, 10, 12)),
                            ("pHash 부분 영역 대 전체", "phash_region", (10, 12, 14))):
        d = _upper(scores[key])
        for cut in cuts:
            mask = d <= cut
            lines.append(f"| {name} | {cut} 이하 | {int(mask.sum())} | {int((cls[mask] >= 0.7).sum())} | {int((cls[mask] < 0.5).sum())} |")
    return "\n".join(lines)


def self_crop_check(every=26, fractions=(0.85, 0.70, 0.50, 0.35), seed=0):
    """Recall on made-up near-duplicates: a window cut out of a photo, or a half-size JPEG copy, against its source.

    The variants live in memory only. Uses every `every`-th photo; needs the model, takes a minute or two.
    """
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    rows = load_rows()
    feats = extract_features(rows)
    model = _load_dino()
    rng = random.Random(seed)
    lo, hi = SCALES

    def cached(i, scale):
        start, stop = feats[f"off{scale}"][i], feats[f"off{scale}"][i + 1]
        return torch.from_numpy(feats[f"tok{scale}"][start:stop].astype(np.float32))

    names = [f"한 변의 {int(f * 100)}% 크롭" for f in fractions] + ["절반 크기 JPEG(품질 70)"]
    layouts = ["좌우 반전", "흑백", "흰 여백 20%", "전체 폭 띠 (높이 50%)", "전체 폭 띠 (높이 25%)", "전체 높이 띠 (폭 50%)",
               "전체 높이 띠 (폭 25%)", "2×2 판의 한 칸 (흰 간격)", "1×3 판의 가운데 칸"]
    layout_rng = random.Random(seed + 1)          # separate, so the crop windows above stay what they were
    results = {name: [] for name in names + layouts}
    for i in range(0, len(rows), every):
        with Image.open(TRAIN_DIR / rows[i]["image"]) as handle:
            img = handle.convert("RGB")
        w, h = img.size
        variants = {}
        for name, f in zip(names, fractions):
            cw, ch = max(int(w * f), 2 * PATCH), max(int(h * f), 2 * PATCH)
            left, top = int(rng.random() * (w - cw + 1)), int(rng.random() * (h - ch + 1))
            variants[name] = img.crop((left, top, left + cw, top + ch))
        buffer = io.BytesIO()
        img.resize((max(w // 2, 2 * PATCH), max(h // 2, 2 * PATCH)), Image.Resampling.BILINEAR).save(buffer, "JPEG", quality=70)
        variants[names[-1]] = Image.open(buffer).convert("RGB")
        variants.update(_layout_variants(img, i, rows, layout_rng, dict(zip(layouts, range(len(layouts))))))
        for name, variant in variants.items():
            emb = _embed(model, variant)
            sym, crop = _pair_score(cached(i, lo), cached(i, hi),
                                    torch.from_numpy(emb[lo][2].astype(np.float32)), torch.from_numpy(emb[hi][2].astype(np.float32)))
            results[name].append(max(sym, crop))
    lines = ["| 만든 변형 | 사진 수 | visual 중앙값 | 최소 | 0.72 이상 | 0.64 이상 |", "|---|---|---|---|---|---|"]
    for name in names + layouts:
        v = np.array(results[name])
        lines.append(f"| {name} | {len(v)} | {np.median(v):.3f} | {v.min():.3f} | {int((v >= T_STRONG).sum())} ({(v >= T_STRONG).mean() * 100:.0f}%) | "
                     f"{int((v >= T_WEAK).sum())} ({(v >= T_WEAK).mean() * 100:.0f}%) |")
    return "\n".join(lines)


def _layout_variants(img, i, rows, rng, order):
    """The photo mirrored, in grey, padded, as a full-width or full-height band, and as one panel of a sheet.

    The other panels of a sheet are other training photos resized to this photo's size. In memory only.
    """
    from PIL import Image, ImageOps
    names = sorted(order, key=order.get)
    w, h = img.size
    out = {names[0]: ImageOps.mirror(img), names[1]: img.convert("L").convert("RGB")}
    pad = Image.new("RGB", (int(w * 1.4), int(h * 1.4)), "white")
    pad.paste(img, (int(w * 0.2), int(h * 0.2)))
    out[names[2]] = pad
    for name, frac in ((names[3], 0.5), (names[4], 0.25)):
        band = max(int(h * frac), 2 * PATCH)
        top = int(rng.random() * (h - band + 1))
        out[name] = img.crop((0, top, w, top + band))
    for name, frac in ((names[5], 0.5), (names[6], 0.25)):
        band = max(int(w * frac), 2 * PATCH)
        left = int(rng.random() * (w - band + 1))
        out[name] = img.crop((left, 0, left + band, h))
    panels = [img]
    for k in range(1, 4):
        with Image.open(TRAIN_DIR / rows[(i + 7 * k + 3) % len(rows)]["image"]) as handle:
            panels.append(handle.convert("RGB").resize((w, h)))
    gap = max(w, h) // 40
    sheet = Image.new("RGB", (2 * w + 3 * gap, 2 * h + 3 * gap), "white")
    for k, panel in enumerate(panels):
        sheet.paste(panel, (gap + (k % 2) * (w + gap), gap + (k // 2) * (h + gap)))
    out[names[7]] = sheet
    strip = Image.new("RGB", (3 * w, h), "white")
    for k, panel in enumerate((panels[1], img, panels[2])):
        strip.paste(panel, (k * w, 0))
    out[names[8]] = strip
    return out


# ----------------------------------------------------------------------------- pixel band check (rule 1b)

WIDE = 2.2                 # width / height from which a photo is band-shaped (78 training photos)
BAND_WIDTH = 160           # band template width for the fine search
BAND_SHARES = tuple(np.geomspace(0.3, 1.0, 40))          # band width as a share of the sheet width
COARSE_WIDTH = 64          # template width for the all-pairs sweep
COARSE_SHARES = tuple(np.geomspace(0.4, 1.0, 14))


def _grey(path, long_side=1024):
    """Grey copy, long side at most long_side (detail is compared at a width of 533 px at most)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as handle:
        g = handle.convert("L")
    if max(g.size) > long_side:
        s = long_side / max(g.size)
        g = g.resize((max(int(round(g.size[0] * s)), 1), max(int(round(g.size[1] * s)), 1)), Image.Resampling.LANCZOS)
    return g


def _detail(gray, width, height):
    """Fine detail at the given size: the picture minus a blurred copy of itself."""
    from PIL import Image, ImageFilter
    small = gray.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float64) - np.asarray(small.filter(ImageFilter.GaussianBlur(2)), dtype=np.float64)


def _zncc_map(image, template):
    """Zero-mean normalised cross-correlation of the template at every position where it fits inside the image."""
    ih, iw = image.shape
    th, tw = template.shape
    t = template - template.mean()
    corr = np.fft.irfft2(np.fft.rfft2(image) * np.conj(np.fft.rfft2(t, s=image.shape)), s=image.shape)[:ih - th + 1, :iw - tw + 1]
    s1 = np.zeros((ih + 1, iw + 1))
    s2 = np.zeros((ih + 1, iw + 1))
    s1[1:, 1:] = image.cumsum(0).cumsum(1)
    s2[1:, 1:] = (image * image).cumsum(0).cumsum(1)

    def window(table):
        return table[th:, tw:] - table[:-th, tw:] - table[th:, :-tw] + table[:-th, :-tw]

    a, b = window(s1), window(s2)
    var = b - a * a / template.size
    flat = var <= 1e-6 * template.size                     # blank margins of a sheet: no detail to correlate with
    out = corr / (np.sqrt(np.where(flat, 1.0, var)) * np.sqrt((t * t).sum()) + 1e-12)
    out[flat] = 0.0
    return out


def _sheet_maps(sheet, width=BAND_WIDTH, shares=BAND_SHARES):
    """Detail maps of a sheet at every scale band_match tries (reused for every band searched in it)."""
    maps = []
    for share in shares:
        w = int(round(width / share))
        maps.append(_detail(sheet, w, max(int(round(w * sheet.size[1] / sheet.size[0])), 1)))
    return maps


def band_match(band, sheet_maps, width=BAND_WIDTH):
    """(peak ZNCC, quarters in place) of a band-shaped grey photo inside a sheet given by _sheet_maps.

    The band's detail at `width` is searched at every scale; then each of its four quarters is searched on its
    own at that scale, and counts when its best match is within 3 px of where the whole band predicts it.
    A cut-out band puts all four quarters in place; a look-alike rarely more than one.
    """
    th = max(int(round(width * band.size[1] / band.size[0])), 8)
    template = _detail(band, width, th)
    best = (-1.0, None, 0, 0)
    for image in sheet_maps:
        if image.shape[0] < th or image.shape[1] < width:
            continue
        m = _zncc_map(image, template)
        y, x = np.unravel_index(int(m.argmax()), m.shape)
        if m[y, x] > best[0]:
            best = (float(m[y, x]), image, int(x), int(y))
    peak, image, x, y = best
    if image is None:
        return peak, 0
    agree = 0
    for qy in (0, 1):
        for qx in (0, 1):
            sub = template[qy * th // 2:(qy + 1) * th // 2, qx * width // 2:(qx + 1) * width // 2]
            py, px = np.unravel_index(int(_zncc_map(image, sub).argmax()), (image.shape[0] - sub.shape[0] + 1, image.shape[1] - sub.shape[1] + 1))
            agree += abs(px - (x + qx * width // 2)) <= 3 and abs(py - (y + qy * th // 2)) <= 3
    return peak, agree


def band_isolation(band, sheet, width=384):
    """(peak, standard deviations above the other rows) of a band searched at 80-100% of the sheet's width.

    A band cut out of the sheet gives one sharp row; a look-alike gives a flat profile.
    """
    th = max(int(round(width * band.size[1] / band.size[0])), 8)
    template = _detail(band, width, th)
    best = (-1.0, 0.0)
    for share in np.arange(0.80, 1.0001, 0.01):
        w = int(round(width / share))
        h = int(round(w * sheet.size[1] / sheet.size[0]))
        if h < th or w < width:
            continue
        per_row = _zncc_map(_detail(sheet, w, h), template).max(axis=1)
        top = int(per_row.argmax())
        rest = per_row[np.abs(np.arange(len(per_row)) - top) > th // 2]
        if len(rest) > 20 and per_row[top] > best[0]:
            best = (float(per_row[top]), float((per_row[top] - rest.mean()) / max(float(rest.std()), 1e-6)))
    return best


def band_check(sweep=False, log=sys.stderr):
    """Pixel evidence for PIXEL_LINKS (markdown). sweep=True also searches every wide photo inside every other photo.

    Null: every wide photo outside PIXEL_LINKS searched in the same sheets. Takes about 2 minutes; the sweep
    about 10 more. Numbers and ids only.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    rows = load_rows()
    ids = [r["sample_id"] for r in rows]
    index = {sid: k for k, sid in enumerate(ids)}
    size = []
    for r in rows:
        with Image.open(TRAIN_DIR / r["image"]) as handle:
            size.append(handle.size)
    wide = [k for k, (w, h) in enumerate(size) if w / h >= WIDE]
    listed = {sid for a, b, _ in PIXEL_LINKS for sid in (a, b)}
    vis = None
    cache = WORK / f"pairs_{VERSION}_{_cache_key(rows)}.npz"
    if cache.is_file():
        vis = visual(pair_scores(rows, log=None))

    grey = {}

    def g(k):
        if k not in grey:
            grey[k] = _grey(TRAIN_DIR / rows[k]["image"])
        return grey[k]

    sheets = sorted({b for _, b, _ in PIXEL_LINKS})
    maps = {s: _sheet_maps(g(index[s])) for s in sheets}
    lines = [f"| 띠 사진 | 합성 사진 | 띠 크기 | ZNCC | 네 조각이 제자리 | 전체 폭 고립도(peak / 표준편차) | kw.groups visual |",
             "|---|---|---|---|---|---|---|"]
    for a, b, _ in PIXEL_LINKS:
        peak, agree = band_match(g(index[a]), maps[b])
        iso_peak, iso_sd = band_isolation(g(index[a]), g(index[b]))
        v = f"{vis[index[a], index[b]]:.3f}" if vis is not None else "-"
        lines.append(f"| {a} | {b} | {size[index[a]][0]}×{size[index[a]][1]} | {peak:.3f} | {agree}/4 | {iso_peak:.3f} / {iso_sd:.1f} | {v} |")
    null = []
    for k in wide:
        if ids[k] in listed:
            continue
        for s in sheets:
            peak, agree = band_match(g(k), maps[s])
            iso_peak, iso_sd = band_isolation(g(k), g(index[s]))
            null.append((peak, agree, iso_peak, iso_sd))
        if log:
            print(f"[groups] band-check null {ids[k]}", file=log, flush=True)
    null = np.array(null)
    hist = np.bincount(null[:, 1].astype(int), minlength=5).tolist()
    lines += ["", f"비교군: PIXEL_LINKS 밖의 띠 모양 사진 {len(null) // len(sheets)}장을 같은 합성 사진 {len(sheets)}장에서 찾은 {len(null)}회. "
                  f"ZNCC 최대 {null[:, 0].max():.3f}(중앙값 {np.median(null[:, 0]):.3f}), 네 조각이 제자리인 개수별 횟수 {hist}(0~4개), "
                  f"전체 폭 고립도 peak 최대 {null[:, 2].max():.3f}, 표준편차 배수 최대 {null[:, 3].max():.1f}."]
    if sweep:
        lines += ["", band_sweep(rows, size, wide, g, vis, log)]
    return "\n".join(lines)


def band_sweep(rows, size, wide, g, vis, log=sys.stderr, top=40):
    """Every wide photo as a band inside every other photo (coarse), the best `top` hits re-checked with band_match."""
    ids = [r["sample_id"] for r in rows]
    listed = {(a, b) for a, b, _ in PIXEL_LINKS}
    targets = []
    for k in range(len(rows)):
        img = g(k)
        maps = []
        for share in COARSE_SHARES:
            w = int(round(COARSE_WIDTH / share))
            h = int(round(w * img.size[1] / img.size[0]))
            maps.append(_detail(img, w, h) if h >= 4 else None)
        targets.append(maps)
        if log and (k + 1) % 100 == 0:
            print(f"[groups] band sweep targets {k + 1}/{len(rows)}", file=log, flush=True)
    hits = []
    for k in wide:
        th = max(int(round(COARSE_WIDTH * size[k][1] / size[k][0])), 3)
        template = _detail(g(k), COARSE_WIDTH, th)
        for j in range(len(rows)):
            if j == k:
                continue
            best = -1.0
            for image in targets[j]:
                if image is not None and image.shape[0] >= th and image.shape[1] >= COARSE_WIDTH:
                    best = max(best, float(_zncc_map(image, template).max()))
            hits.append((-best, k, j))
        if log:
            print(f"[groups] band sweep {ids[k]}", file=log, flush=True)
    hits.sort()
    lines = [f"띠 모양 사진 {len(wide)}장 × 다른 사진 {len(rows) - 1}장 = {len(hits):,}쌍을 거칠게 훑고, 상위 {top}쌍을 다시 쟀습니다.", "",
             "| 띠 사진 | 찾은 사진 | 거친 ZNCC | ZNCC | 네 조각이 제자리 | kw.groups visual | PIXEL_LINKS |", "|---|---|---|---|---|---|---|"]
    for neg, k, j in hits[:top]:
        peak, agree = band_match(g(k), _sheet_maps(g(j)))
        v = f"{vis[k, j]:.3f}" if vis is not None else "-"
        mark = "있음" if (ids[k], ids[j]) in listed else ""
        lines.append(f"| {ids[k]} | {ids[j]} | {-neg:.3f} | {peak:.3f} | {agree}/4 | {v} | {mark} |")
    return "\n".join(lines)


def evidence():
    """All the tables of docs/분할기준.md as one markdown string (numbers only; no pixels, no label text)."""
    from kw import splits
    rows = load_rows()
    scores = pair_scores(rows)
    links = find_links(rows, scores)
    group_of = groups_from_links(rows, links)
    fold_ofs = {k: splits.make_folds(rows, group_of, k=k) for k in splits.BUILD_KS}
    parts = [
        "## 유사도 분포와 우연 기대치", null_table(scores),
        "## 유사도 구간별 메타데이터 일치율", band_table(rows, scores),
        "## 픽셀 크기 차이별 일치율", size_tolerance_table(scores),
        "## 해시와 임베딩의 일치", hash_table(scores),
        "## S번호가 장면을 설명하는가", s_number_table(rows, scores),
        "## 계열이 장면을 설명하는가", family_table(rows, scores, fold_ofs),
        "## S129001~S129007", s129_table(rows, scores),
        "## 기준값에 따른 그룹 변화", sensitivity_table(rows, scores),
        "## 채택안의 링크와 그룹", link_summary(rows, links, group_of),
        "## 보조 기준 구간에서 잇지 않은 쌍", unlinked_band_summary(rows, scores, links, group_of, fold_ofs),
        "## S번호 규칙과의 비교", s_rule_comparison(rows, links),
    ]
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.groups", description="근접 중복 사진을 묶어 그룹을 만든다.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="splits/groups_v1.csv 를 다시 만든다")
    p_build.add_argument("--force-features", action="store_true", help="캐시를 무시하고 특징과 쌍 점수를 다시 뽑는다")
    sub.add_parser("evidence", help="docs/분할기준.md 에 넣는 표를 출력한다")
    sub.add_parser("crop-check", help="사진에서 잘라 만든 크롭과 배치 변형을 원본과 맞춰 보는 검출 점검 (모델 필요)")
    p_band = sub.add_parser("band-check", help="PIXEL_LINKS 의 픽셀 대조 근거를 다시 잰다 (약 2분)")
    p_band.add_argument("--all", action="store_true", help="띠 모양 사진 전부를 다른 사진 전부에서 찾는다 (약 10분 더)")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        if args.force_features:
            rows = load_rows()
            extract_features(rows, force=True)
            pair_scores(rows, force=True)
        group_of = build_groups()
        sizes = {}
        for g in group_of.values():
            sizes[g] = sizes.get(g, 0) + 1
        print(f"저장: {GROUPS_CSV.relative_to(SPLITS.parent)} (사진 {len(group_of)}장, 그룹 {len(sizes)}개, "
              f"2장 이상 그룹 {sum(1 for s in sizes.values() if s > 1)}개, 가장 큰 그룹 {max(sizes.values())}장)")
        return 0
    if args.cmd == "crop-check":
        print(self_crop_check())
        return 0
    if args.cmd == "band-check":
        print(band_check(sweep=args.all))
        return 0
    print(evidence(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
