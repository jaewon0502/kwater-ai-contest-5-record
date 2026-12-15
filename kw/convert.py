"""Training data for 실험 B: competition labels -> chat samples whose answer is the C6 object,
with the Y/N header of format v1h (CONTRACTS C9) in front when asked for.

    .venv/bin/python -m kw.convert build --format v1h --prompt v1c    # 실험 B default: data/train_fmt/v1h_v1c
    .venv/bin/python -m kw.convert build [--include-rare] [--out data/train_fmt/v1]    # first-wave layout
    .venv/bin/python -m kw.convert prompts [--write]   # token count of every prompt; --write rebuilds the *_h prompts
    .venv/bin/python -m kw.convert facts               # Y/N token ids, header token layout, decision steps
    .venv/bin/python -m kw.convert analyze             # label statistics behind the code definitions

`build` reads 00_원자료/data/kwater-train/train.jsonl (never written to) and writes four files:

    train.jsonl      one sample per line: sample_id, image, user_text, target, codes, fold, prompt_version
                     (with --format/--prompt also: format, fold_k3, fold_k5)
    dropped.jsonl    rows left out, with the reason (a row whose hazards were ALL rare codes)
    modified.jsonl   rows kept after losing a rare hazard item
    stats.json       counts and target-length statistics (characters and tokens); with --format/--prompt
                     also the header token layout and the recommended max_new_tokens

`target` is the exact string the model must emit: the baseline's training object (same keys, same
key order, compact separators) with the OFFICIAL code names of kw.rt.codes instead of the
baseline's eight internal names. Format v1h puts kw.rt.header.build_header(codes) in front of it.
The system prompt is not copied into the samples; the trainer reads
prompts/system_prompt_<prompt_version>.txt (v1, v1c, v1_h, v1c_h, v1_all11).

Output folder: without --format and --prompt the first-wave layout data/train_fmt/v1 (all11 below
it with --include-rare); with either of them data/train_fmt/<format>_<prompt>. No two variants
share a folder. Re-running gives byte-identical files.
Dev-only (not shipped).
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

from kw import paths
from kw.rt import codes as kwcodes
from kw.rt import header as kwheader
from kw.rt.config import EVIDENCE_MAX, MAX_HAZARDS, PREVENTION_MAX
from kw.rt.risk import build_risk_level

FORMAT_VERSION = "v1"                                            # contract C6 "v1"
USER_TEXT = "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다."   # baseline scripts/common.py encode_sample
STATUSES = ("hazard", "no_visible_hazard")
SCENE_NOTE_MAX = EVIDENCE_MAX                                    # becomes scene_evidence (max 240)
FOLDS_FILE = paths.SPLITS / "folds_v1_k5_seed42.json"            # contract C4
PROMPT_DIR = paths.REPO / "prompts"
TOKENIZER_DIR = paths.BASELINE_DIR / "base_model"                # tokenizer files only; weights are never read
DROP_ALL_RARE = "all_hazards_rare"
OUTPUT_FILES = ("train.jsonl", "dropped.jsonl", "modified.jsonl", "stats.json")
FORMATS = ("c6", "v1h")                                          # contracts C6 (JSON only) and C9 (Y/N header + JSON)
PROMPTS = ("v1", "v1c")                                          # full prompt and its compressed version
FOLD_COLUMNS = {"fold_k3": paths.SPLITS / "folds_v1_k3_seed42.json",    # 실험 B trains on the 3-fold split
                "fold_k5": paths.SPLITS / "folds_v1_k5_seed42.json"}
END_OF_TURN_TOKENS = 1                                           # <|im_end|>, generated after the answer
MAX_NEW_TOKENS_MARGIN = 32                                       # about one more short sentence than the longest label

# The kit rejects a text field that holds a control character or a Unicode line separator.
# A target containing one would teach the model to write an invalid line.
_FORBIDDEN_CHARS = re.compile("[\x00-\x1f\x7f\u2028\u2029]")


# --------------------------------------------------------------------------- inputs

def variant_of(fmt=None, prompt=None):
    """(format, prompt) with defaults filled in, or None for the first-wave layout (neither given)."""
    if fmt is None and prompt is None:
        return None
    fmt, prompt = fmt or FORMATS[0], prompt or PROMPTS[0]
    if fmt not in FORMATS or prompt not in PROMPTS:
        raise ValueError(f"format 은 {FORMATS}, prompt 는 {PROMPTS} 중 하나여야 합니다: {fmt!r}, {prompt!r}")
    return fmt, prompt


def prompt_version(include_rare_codes=False, fmt=None, prompt=None):
    """Name of the system prompt the samples are trained with: v1, v1c, v1_h, v1c_h (+ _all11)."""
    fmt, prompt = variant_of(fmt, prompt) or (FORMATS[0], PROMPTS[0])
    name = prompt + ("_h" if fmt == "v1h" else "")
    return name + "_all11" if include_rare_codes else name


def prompt_path(version):
    return PROMPT_DIR / f"system_prompt_{version}.txt"


def default_out(include_rare_codes=False, fmt=None, prompt=None):
    variant = variant_of(fmt, prompt)
    base = paths.DATA / "train_fmt" / (FORMAT_VERSION if variant is None else "_".join(variant))
    return base / "all11" if include_rare_codes else base


def load_rows(path=None):
    path = Path(path or paths.TRAIN_JSONL)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_folds(path=None):
    """{sample_id: fold} from the C4 file, or None while the split does not exist yet.

    Read directly (not through kw.splits) so that this module works before the split is built.
    """
    path = Path(path or FOLDS_FILE)
    if not path.is_file():
        return None
    return {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["fold_of"].items()}


# --------------------------------------------------------------------------- one row

def _text(sample_id, name, value, limit):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{sample_id}: {name} 이(가) 비어 있습니다")
    if len(value) > limit:
        raise ValueError(f"{sample_id}: {name} 이(가) {limit}자를 넘습니다 ({len(value)}자)")
    if _FORBIDDEN_CHARS.search(value):
        raise ValueError(f"{sample_id}: {name} 에 줄바꿈 또는 제어문자가 있습니다")
    return value


def build_target(row, include_rare_codes=False):
    """One label row -> (C6 object, removed rare codes, source of scene_note).

    The object is None when the row is a hazard row whose hazards are all rare codes: such a row
    must be dropped, never relabelled as no_visible_hazard. Anything else that does not fit the
    label format raises ValueError, because a silently skipped row would hide a changed data file.
    """
    sample_id = row["sample_id"]
    label = row["target"]
    status = label.get("status")
    hazards = label.get("hazards")
    if status not in STATUSES or not isinstance(hazards, dict):
        raise ValueError(f"{sample_id}: status 또는 hazards 형식이 다릅니다")
    if len(hazards) > MAX_HAZARDS:
        raise ValueError(f"{sample_id}: 위험 항목이 {MAX_HAZARDS}개를 넘습니다")
    active = kwcodes.active_codes(include_rare_codes)
    kept, removed = [], []
    for code, item in hazards.items():                      # label order, as the baseline does
        if code not in kwcodes.ALL_CODES:
            raise ValueError(f"{sample_id}: 공식 코드가 아닙니다: {code!r}")
        if code not in active:
            removed.append(code)
            continue
        level = item["risk_level"]
        likelihood, severity = level["likelihood"]["score"], level["severity"]["score"]
        if level != build_risk_level(likelihood, severity):
            raise ValueError(f"{sample_id}: {code} 의 risk_level 이 위험성 수준 표와 다릅니다")
        kept.append({
            "code": code,
            "evidence": _text(sample_id, f"{code}.evidence", item["evidence"], EVIDENCE_MAX),
            "prevention": _text(sample_id, f"{code}.prevention", item["prevention"], PREVENTION_MAX),
            "likelihood_score": likelihood,
            "severity_score": severity,
        })
    if status == "hazard":
        if not hazards or "scene_evidence" in label:
            raise ValueError(f"{sample_id}: hazard 행의 hazards 또는 scene_evidence 가 형식과 다릅니다")
        if not kept:
            return None, removed, None
        # Same fallback chain as the baseline's prepare_dataset.py.
        note, source = (row.get("notes") or {}).get("scene_note"), "notes.scene_note"
        if not note:
            note, source = kept[0]["evidence"], "first_evidence"
    else:
        if hazards:
            raise ValueError(f"{sample_id}: no_visible_hazard 행에 hazards 가 있습니다")
        # The only text the model writes for such a photo becomes scene_evidence in the submission,
        # so the target carries the label's scene_evidence. The baseline takes notes.scene_note
        # first; the two differ on 27 of the 315 rows (stats.json reports the count).
        note, source = label.get("scene_evidence"), "scene_evidence"
    obj = {"scene_state": status, "hazards": kept,
           "scene_note": _text(sample_id, "scene_note", note, SCENE_NOTE_MAX)}
    return obj, removed, source


def serialise(obj):
    """The exact answer string; same call as the baseline's encode_sample."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _safe_image(sample_id, value, train_dir):
    image = PurePosixPath(value) if isinstance(value, str) and value.strip() else None
    if image is None or image.is_absolute() or ".." in image.parts:
        raise ValueError(f"{sample_id}: image 경로가 학습 폴더 기준 상대 경로가 아닙니다: {value!r}")
    if train_dir is not None and not (Path(train_dir) / image).is_file():
        raise ValueError(f"{sample_id}: 사진 파일이 없습니다: {value}")
    return value


# --------------------------------------------------------------------------- all rows

def convert(rows, include_rare_codes=False, fold_of=None, train_dir=None, fmt=None, prompt=None, fold_columns=None):
    """Convert every row. Returns {"records", "dropped", "modified", "note_sources", "notes_differ"}.

    train_dir: when given, every image path must exist under it (existence only, files are not opened).
    fmt, prompt: see variant_of(). When either is given a record also carries `format` and one
    column per entry of fold_columns ({"fold_k3": {sample_id: fold} or None, ...}).
    """
    variant = variant_of(fmt, prompt)
    version = prompt_version(include_rare_codes, fmt, prompt)
    header_cfg = {"include_rare_codes": include_rare_codes}
    records, dropped, modified = [], [], []
    note_sources, notes_differ, seen = Counter(), 0, set()
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen:
            raise ValueError(f"sample_id 가 없거나 중복입니다: {sample_id!r}")
        seen.add(sample_id)
        image = _safe_image(sample_id, row.get("image"), train_dir)
        obj, removed, source = build_target(row, include_rare_codes)
        if obj is None:
            dropped.append({"sample_id": sample_id, "image": image, "reason": DROP_ALL_RARE,
                            "removed_codes": removed})
            continue
        if fold_of is not None and sample_id not in fold_of:
            raise ValueError(f"{sample_id}: fold 파일에 없는 sample_id 입니다")
        codes = [h["code"] for h in obj["hazards"]]
        target = serialise(obj)
        if variant is not None and variant[0] == "v1h":
            target = kwheader.build_header(codes, header_cfg) + target
        if removed:
            modified.append({"sample_id": sample_id, "image": image, "removed_codes": removed,
                             "kept_codes": codes})
        note_sources[source] += 1
        if source == "scene_evidence" and (row.get("notes") or {}).get("scene_note") != obj["scene_note"]:
            notes_differ += 1
        record = {
            "sample_id": sample_id,
            "image": image,
            "user_text": USER_TEXT,
            "target": target,
            "codes": codes,
            "fold": None if fold_of is None else fold_of[sample_id],
            "prompt_version": version,
        }
        if variant is not None:
            record["format"] = variant[0]
            for name, mapping in (fold_columns or {}).items():
                if mapping is not None and sample_id not in mapping:
                    raise ValueError(f"{sample_id}: {name} 분할 파일에 없는 sample_id 입니다")
                record[name] = None if mapping is None else mapping[sample_id]
        records.append(record)
    return {"records": records, "dropped": dropped, "modified": modified,
            "note_sources": dict(note_sources), "notes_differ": notes_differ}


# --------------------------------------------------------------------------- length statistics

def load_tokenizer(model_dir=None):
    """The base model's tokenizer from local files. No model weights are loaded."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir or TOKENIZER_DIR), local_files_only=True)


def summarise(values):
    """n, nearest-rank p50 / p95, max and mean of a list of integers."""
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}

    def rank(p):
        return ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1]

    return {"n": len(ordered), "p50": rank(50), "p95": rank(95), "max": ordered[-1],
            "mean": round(sum(ordered) / len(ordered), 1)}


def length_stats(records, lengths):
    """Overall and per-number-of-hazards summary of one length per record."""
    groups = {}
    for record, n in zip(records, lengths):
        groups.setdefault(len(record["codes"]), []).append(n)
    return {"all": summarise(lengths),
            "by_n_hazards": {str(k): summarise(v) for k, v in sorted(groups.items())}}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _relative(path):
    """Path as text without the machine-specific prefix (stats.json must not depend on the machine)."""
    path = Path(path)
    for root in (paths.REPO, paths.RAW):
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return path.name


def header_facts(tokenizer, include_rare_codes=False):
    """Token layout of the Y/N header, measured (and checked) with the given tokenizer."""
    cfg = {"include_rare_codes": include_rare_codes}
    codes = kwheader.header_codes(cfg)
    y_id, n_id = kwheader.yn_token_ids(tokenizer)
    steps = kwheader.decision_steps(tokenizer, cfg)
    return {
        "lines": len(codes),
        "tokens": kwheader.header_token_count(tokenizer, cfg),
        "yes_token_id": y_id,
        "no_token_id": n_id,
        "decision_steps": steps,
        "tokens_per_line": {code: end - start for code, start, end in zip(codes, [-2] + steps, steps)},
    }


def build_stats(rows, result, include_rare_codes, folds_path, tokenizer, train_jsonl, fmt=None, prompt=None,
                fold_files=None, margin=MAX_NEW_TOKENS_MARGIN):
    records = result["records"]
    variant = variant_of(fmt, prompt)
    version = prompt_version(include_rare_codes, fmt, prompt)
    prompt_file = prompt_path(version)
    prompt_text = prompt_file.read_text(encoding="utf-8")
    targets = [r["target"] for r in records]
    code_counts = Counter(code for r in records for code in r["codes"])
    stats = {
        "format_version": FORMAT_VERSION,
        "prompt_version": version,
        "include_rare_codes": bool(include_rare_codes),
        "source": {
            "train_jsonl": _relative(train_jsonl),
            "train_jsonl_sha256": _sha256(train_jsonl),
            "prompt_file": _relative(prompt_file),
            "prompt_sha256": _sha256(prompt_file),
            "folds_file": _relative(folds_path) if Path(folds_path).is_file() else None,
            "folds_sha256": _sha256(folds_path) if Path(folds_path).is_file() else None,
        },
        "counts": {
            "source_rows": len(rows),
            "converted": len(records),
            "dropped": len(result["dropped"]),
            "modified": len(result["modified"]),
            "converted_hazard": sum(bool(r["codes"]) for r in records),
            "converted_no_visible_hazard": sum(not r["codes"] for r in records),
            "hazard_items": sum(len(r["codes"]) for r in records),
            "rare_items_removed": sum(len(x["removed_codes"]) for x in result["dropped"] + result["modified"]),
        },
        "drop_reasons": dict(sorted(Counter(x["reason"] for x in result["dropped"]).items())),
        "code_counts": {c: code_counts[c] for c in kwcodes.ALL_CODES if code_counts[c]},
        "hazards_per_sample": {str(k): v for k, v in sorted(Counter(len(r["codes"]) for r in records).items())},
        "fold_counts": None,
        "scene_note_source": dict(sorted(result["note_sources"].items())),
        "scene_note_differs_from_notes": result["notes_differ"],
        "target_chars": length_stats(records, [len(t) for t in targets]),
        "target_tokens": None,
        "tokenizer": None,
    }
    if records and records[0]["fold"] is not None:
        stats["fold_counts"] = {str(k): v for k, v in sorted(Counter(r["fold"] for r in records).items())}
    if tokenizer is not None:
        def count(texts):
            return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

        stats["target_tokens"] = length_stats(records, count(targets))
        stats["tokenizer"] = {
            "source": _relative(TOKENIZER_DIR),
            "class": type(tokenizer).__name__,
            # Generation also emits the end-of-turn token; max_new_tokens must cover max + this.
            "end_of_turn_tokens_not_counted": 1,
            "system_prompt_tokens": count([prompt_text])[0],
            "user_text_tokens": count([USER_TEXT])[0],
        }
    if variant is not None:
        stats["format"], stats["prompt"] = variant
        stats["fold_columns"] = {}
        for name, path in sorted((fold_files or {}).items()):
            present = Path(path).is_file()
            stats["fold_columns"][name] = {
                "file": _relative(path) if present else None,
                "sha256": _sha256(path) if present else None,
                "counts": {str(k): v for k, v in sorted(Counter(r[name] for r in records).items())} if present else None,
            }
        stats["header"] = stats["max_new_tokens"] = None
        if tokenizer is not None:
            if variant[0] == "v1h":
                stats["header"] = header_facts(tokenizer, include_rare_codes)
            longest = stats["target_tokens"]["all"]["max"] or 0
            stats["max_new_tokens"] = {
                "target_tokens_max": longest,
                "end_of_turn_tokens": END_OF_TURN_TOKENS,
                "margin": margin,
                "recommended": longest + END_OF_TURN_TOKENS + margin,
            }
    return stats


# --------------------------------------------------------------------------- build

def _jsonl(items):
    return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)


def build(out=None, include_rare_codes=False, tokenizer="auto", train_jsonl=None, folds_path=None,
          check_images=True, fmt=None, prompt=None, fold_files=None, margin=MAX_NEW_TOKENS_MARGIN):
    """Write the four output files into `out` and return the stats dict.

    tokenizer: "auto" loads the local tokenizer when its folder exists, None skips token counts,
    anything else is used as the tokenizer (tests load it once and pass it in).
    fmt, prompt: answer format ("c6" or "v1h") and prompt ("v1" or "v1c"). With neither, the
    first-wave files are written unchanged. fold_files maps a column name to a split file
    (default FOLD_COLUMNS); a file that does not exist yet gives a null column.
    margin: tokens added to the longest target (plus the end-of-turn token) for max_new_tokens.
    """
    train_jsonl = Path(train_jsonl or paths.TRAIN_JSONL)
    folds_path = Path(folds_path or FOLDS_FILE)
    variant = variant_of(fmt, prompt)
    prompt_file = prompt_path(prompt_version(include_rare_codes, fmt, prompt))
    if not prompt_file.is_file():
        hint = " (희귀 코드 11종 프롬프트는 v1_all11 하나뿐이라 --include-rare 는 --format/--prompt 없이만 쓸 수 있습니다)"
        raise ValueError(f"프롬프트 파일이 없습니다: {_relative(prompt_file)}" + (hint if include_rare_codes else ""))
    fold_files = {} if variant is None else dict(FOLD_COLUMNS if fold_files is None else fold_files)
    out = Path(out) if out is not None else default_out(include_rare_codes, fmt, prompt)
    rows = load_rows(train_jsonl)
    result = convert(rows, include_rare_codes, load_folds(folds_path),
                     train_dir=train_jsonl.parent if check_images else None, fmt=fmt, prompt=prompt,
                     fold_columns={name: load_folds(path) for name, path in fold_files.items()})
    if len(result["records"]) + len(result["dropped"]) != len(rows):
        raise RuntimeError("변환된 행과 제외된 행의 합이 원본 행 수와 다릅니다")
    if isinstance(tokenizer, str):          # "auto"
        tokenizer = load_tokenizer() if (TOKENIZER_DIR / "tokenizer.json").is_file() else None
    stats = build_stats(rows, result, include_rare_codes, folds_path, tokenizer, train_jsonl, fmt=fmt, prompt=prompt,
                        fold_files=fold_files, margin=margin)
    out.mkdir(parents=True, exist_ok=True)
    contents = {
        "train.jsonl": _jsonl(result["records"]),
        "dropped.jsonl": _jsonl(result["dropped"]),
        "modified.jsonl": _jsonl(result["modified"]),
        "stats.json": json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    }
    for name in OUTPUT_FILES:
        with open(out / name, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(contents[name])
    return stats


# --------------------------------------------------------------------------- prompts
# A *_h prompt is its base prompt with the "one JSON object only" sentence replaced by the header
# rule, so the two can never drift apart: `python -m kw.convert prompts --write` rebuilds them.

JSON_ONLY = "다음 형식의 JSON 객체 하나만 출력한다."
HEADER_RULE = "먼저 아래 code {n}종을 순서대로 한 줄씩 `{first}: N`처럼 적는다. 위험이 보이면 Y, 아니면 N이다."
JSON_AFTER_HEADER = "이어서 다음 형식의 JSON 객체 하나를 출력한다. hazards에는 Y인 code만 모두 넣는다."
HEADER_PROMPTS = {"v1_h": "v1", "v1c_h": "v1c"}                  # header prompt -> its base prompt


def prompt_codes(text):
    """Codes a prompt defines, in the order of its "- code: ..." lines."""
    return re.findall(r"^- ([a-z_]+):", text, flags=re.M)


def header_prompt(base_text):
    """The v1h version of a prompt: the header rule in place of the JSON-only sentence."""
    lines = base_text.split("\n")
    codes = prompt_codes(base_text)
    hits = [i for i, line in enumerate(lines) if line.startswith(JSON_ONLY)]
    if len(hits) != 1 or not codes:
        raise ValueError("프롬프트에서 출력 형식 문장 또는 code 목록을 찾지 못했습니다")
    at = hits[0]
    lines[at:at + 1] = [HEADER_RULE.format(n=len(codes), first=codes[0]), JSON_AFTER_HEADER + lines[at][len(JSON_ONLY):]]
    return "\n".join(lines)


def write_header_prompts():
    """(Re)write prompts/system_prompt_<name>.txt for every entry of HEADER_PROMPTS. Returns the paths."""
    written = []
    for name, base in HEADER_PROMPTS.items():
        text = header_prompt(prompt_path(base).read_text(encoding="utf-8"))
        with open(prompt_path(name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(prompt_path(name))
    return written


def prompt_token_counts(tokenizer):
    """{prompt name: {"tokens", "chars", "lines"}} for every prompts/system_prompt_*.txt, sorted by name."""
    counts = {}
    for path in sorted(PROMPT_DIR.glob("system_prompt_*.txt")):
        text = path.read_text(encoding="utf-8")
        counts[path.stem[len("system_prompt_"):]] = {
            "tokens": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
            "chars": len(text),
            "lines": len(text.splitlines()),
        }
    return counts


# --------------------------------------------------------------------------- label analysis
# Evidence for the code definitions in prompts/system_prompt_v1*.txt; docs/other_정의_근거.md
# quotes these numbers. A label gets the first sub-type of its code's table that matches, by cited
# article first and by a keyword pattern on the evidence sentence second, so the counts of a code
# add up to its number of labels. It is a reading aid, not ground truth.

_EQUIP = "굴착기|굴착 장비|굴착 버킷|버킷|지게차|트럭|덤프|크레인|백호|로더|천공 장비|파쇄기|중장비|장비|차량|고소작업차|레미콘"
_MATERIAL = "판재|금속판|유리판|관|코일|목재|부재|용기|나무줄기|바위"
# code -> ((key, Korean name, articles that decide it, pattern on the evidence sentence), ...)
SUBTYPE_RULES = {
    "other": (
        ("sparks", "사람 몸으로 튀는 불티·고온 입자", (),
         "불티|고온 입자|튀는 입자|아크|토치"),
        ("sharp", "찔리거나 베일 수 있는 돌출물·파편·날", (),
         "철근 끝|철근 여러 개가 수직으로 돌출|베일|베이거나|찔|깨진 (유리|파란 용기)|톱니|원판"),
        ("tipover", "넘어졌거나 기울어진 장비, 파손된 장비", ("OSH-199", "OSH-147"),
         f"({_EQUIP}|차체|궤도|운전실|마스트)(이|가|과|와) [^.,]*(기울|넘어져|누워|전도|넘어질|꺾)|운전석 위 지붕"),
        ("vehicle", "장비의 선회·주행 범위 안에 있는 사람", ("OSH-200", "OSH-172", "OSH-89"),
         f"({_EQUIP}|붐)[^.]*(가까이|바로 앞|바로 옆|차단시설|막는 시설|균형추)"),
        ("ground", "굴착면·토사면·옹벽의 붕괴", ("OSH-339", "OSH-340", "OSH-50", "OSH-351", "OSH-347", "OSH-341"),
         "굴착면|굴착부|토사면|흙벽|비탈면|절개면|절토면|옹벽|석축|암반|막장"),
        ("structure", "비계·거푸집·철골·벽체 등 구조물의 붕괴·변형",
         ("OSH-52", "OSH-330", "OSH-51", "OSH-384", "OSH-54"),
         "(비계|거푸집|철골|지지대|지지재|가설|벽체|벽|슬래브|구조물|프레임|틀|거더|천장|콘크리트|지붕)"
         "[^.]*(기울|휘|무너|붕괴|처져|꺾|변형|파손|떨어져 나|쓰러|걸쳐)"),
        ("stacked", "세워 두거나 쌓아 둔 자재의 전도·구름", ("OSH-386", "OSH-392", "OSH-3"),
         f"({_MATERIAL})[^.]*(기대|세워|쌓|적재|구르|구름|포개|기울|겹쳐|놓여)|(겹쳐진|세워 둔|쌓인) ({_MATERIAL})"),
    ),
    "struck_by_lifting": (
        ("lift", "매달린 인양물, 훅·슬링", ("OSH-146", "OSH-137", "OSH-40", "OSH-221-5"),
         "매달|인양|줄걸이|훅|후크|슬링|호이스트|체인"),
        ("load", "차량·지게차에 실린 적재물", ("OSH-173", "OSH-172"),
         "적재함|지게차|포크|화물"),
        ("rock", "비탈면·굴착면의 낙석과 토석", ("OSH-351", "OSH-50"),
         "암석|암반|낙석|암편|토석|돌쌓기|사면|비탈"),
    ),
    "fall_height": (                                    # OSH-43 is cited almost everywhere: keywords only
        ("ladder", "사다리", (), "사다리"),
        ("roof", "지붕 가장자리", (), "지붕|처마|채광"),
        ("excavation", "굴착부·도랑 가장자리", (), "굴착|도랑"),
        ("scaffold", "비계·작업발판·작업대", (), "비계|발판|작업대"),
        ("opening", "바닥 개구부와 틈", (), "개구부|개방부|구멍|틈|덮개|열린|데크"),
        ("edge", "슬래브·구조물의 가장자리", (), "가장자리|난간|단부"),
    ),
}
SUBTYPE_REST = "rest"            # key of the labels that match no row of their code's table
SUBTYPE_REST_NAME = {
    "other": "그 밖",
    "struck_by_lifting": "위에 걸치거나 늘어진 부재, 가장자리에 놓인 자재 (위 세 가지 밖 전부)",
    "fall_height": "그 밖",
}

# Wordings that separate fall_height / struck_by_lifting / other: (name, sentence, pattern).
CONTRAST_GROUPS = (
    ("근거: 난간·개구부·가장자리·발판·사다리·지붕", "evidence", "난간|개구부|가장자리|덮개|발판|사다리|지붕|단부|낙차|높이 차"),
    ("근거: 매달림·인양·훅·슬링", "evidence", "매달|인양|줄걸이|훅|후크|슬링|크레인 줄|체인"),
    ("근거: 떨어짐·늘어짐·걸침", "evidence", "떨어|낙하|낙석|늘어져|처져|걸쳐|걸려|걸린"),
    ("근거: 기울다·휘다·무너지다", "evidence", "기울|휘|무너|붕괴|변형|꺾|쓰러|처지"),
    ("근거: 굴착기·지게차 등 장비", "evidence", "굴착기|버킷|장비|지게차|트럭|차량|크레인|백호|로더"),
    ("근거: 굴착면·토사·사면·옹벽", "evidence", "굴착|토사|흙벽|사면|비탈|흙막이|옹벽|석축|암반|절개"),
    ("근거: 암석·낙석·뜬돌·돌조각", "evidence", "암석|암반|낙석|암편|뜬돌|토석|돌조각|돌이 |돌과 "),
    ("예방: 난간·덮개·작업발판 설치", "prevention", "난간|덮개|작업발판|발끝막이|추락"),
    ("예방: 아래·하부·이동 경로 통제", "prevention", "아래|하부|이동 경로|낙하"),
    ("예방: 안정성 평가·보강·해체·흙막이", "prevention", "안정성|지지 상태|구조 (상태|안전)|보강|해체|안정화|흙막이|기울기|경사"),
    ("예방: 선회·주행 범위와 동선 분리", "prevention", "선회|작업반경|작업 반경|이동 범위|회전|동선|유도자|신호|분리"),
)
CONTRAST_CODES = ("fall_height", "struck_by_lifting", "other")


def law_titles(path=None):
    """{"OSH-43": "개구부 등의 방호 조치", ...} from the article records of laws.jsonl."""
    titles = {}
    for line in Path(path or paths.LAWS_JSONL).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        match = re.fullmatch(r"제(\d+)조(?:의(\d+))?", record.get("article") or "")
        if record.get("record_type") == "article" and match:
            titles[f"OSH-{match[1]}" + (f"-{match[2]}" if match[2] else "")] = record.get("title") or ""
    return titles


def subtype_keys(code, item):
    """Every matching sub-type key of one label of `code`, in table order (first = primary)."""
    cited = {ref["id"] for ref in item.get("references", [])}
    hits = [key for key, _, articles, pattern in SUBTYPE_RULES[code]
            if cited & set(articles) or re.search(pattern, item["evidence"])]
    return hits or [SUBTYPE_REST]


def analyze(rows=None, titles=None):
    """Per-code statistics of the training labels (see the comment above SUBTYPE_RULES)."""
    rows = load_rows() if rows is None else rows
    titles = law_titles() if titles is None else titles
    items = {code: [] for code in kwcodes.ALL_CODES}          # code -> [(row, hazard item)]
    for row in rows:
        for code, item in row["target"]["hazards"].items():
            items[code].append((row, item))

    def top_articles(pairs, k):
        counts = Counter(ref["id"] for _, item in pairs for ref in item.get("references", []))
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return [{"id": law_id, "title": titles.get(law_id, ""), "n": n} for law_id, n in ranked[:k]]

    def with_codes(pairs, own):
        together = Counter(c for row, _ in pairs for c in row["target"]["hazards"] if c != own)
        return {c: together[c] for c in kwcodes.ALL_CODES if together[c]}

    per_code = {}
    for code, pairs in items.items():
        per_code[code] = {
            "n": len(pairs),
            "n_without_reference": sum(not item.get("references") for _, item in pairs),
            "articles": top_articles(pairs, None),          # every cited article, most cited first
            "n_distinct_articles": len({ref["id"] for _, item in pairs for ref in item.get("references", [])}),
            "severity": {str(k): v for k, v in sorted(Counter(
                item["risk_level"]["severity"]["score"] for _, item in pairs).items())},
            "with_codes": with_codes(pairs, code),
        }

    subtypes = {}
    for code, rules in SUBTYPE_RULES.items():
        names = {key: name for key, name, _, _ in rules}
        names[SUBTYPE_REST] = SUBTYPE_REST_NAME[code]
        grouped, n_multi = {}, 0
        for row, item in items[code]:
            hits = subtype_keys(code, item)
            n_multi += len(hits) > 1
            grouped.setdefault(hits[0], []).append((row, item))
        subtypes[code] = {"n_multi_match": n_multi, "rows": [
            {"key": key, "name": names[key], "n": len(pairs), "articles": top_articles(pairs, 5),
             "with_codes": with_codes(pairs, code), "sample_ids": [row["sample_id"] for row, _ in pairs[:3]]}
            for key, pairs in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))]}

    contrast = [{"name": name, "counts": {
        code: sum(bool(re.search(pattern, item[field])) for _, item in items[code]) for code in CONTRAST_CODES}}
        for name, field, pattern in CONTRAST_GROUPS]
    return {"n_rows": len(rows), "per_code": per_code, "subtypes": subtypes, "contrast": contrast,
            "contrast_totals": {code: len(items[code]) for code in CONTRAST_CODES}}


def print_analysis(report):
    def articles(entries):
        return ", ".join(f"{a['id']} {a['title']} {a['n']}건" for a in entries) or "(인용 없음)"

    def pairs(counts):
        return ", ".join(f"{k} {v}" for k, v in counts.items()) or "없음"

    print(f"# 학습 라벨 분석 ({report['n_rows']}행)\n")
    print("## 코드별 건수와 인용 조문\n")
    for code, info in report["per_code"].items():
        shown = info["articles"] if code == "other" else info["articles"][:8]     # the full list for `other`
        print(f"- {code} {info['n']}건 (조문 없음 {info['n_without_reference']}건, 서로 다른 조문 "
              f"{info['n_distinct_articles']}개): {articles(shown)}")
        print(f"  함께 붙은 코드: {pairs(info['with_codes'])} / 중대성 점수별 건수: {pairs(info['severity'])}")
    for code, table in report["subtypes"].items():
        print(f"\n## {code} {report['per_code'][code]['n']}건의 하위 유형 (조문, 근거 문장 키워드 순으로 첫 일치)\n")
        print("| 하위 유형 | 건수 | 많이 인용한 조문 | 함께 붙은 코드 | 예시 sample_id |")
        print("|---|---|---|---|---|")
        for s in table["rows"]:
            print(f"| {s['name']} | {s['n']} | {articles(s['articles'][:3])} | {pairs(s['with_codes'])} | "
                  f"{', '.join(s['sample_ids'])} |")
        print(f"\n둘 이상의 하위 유형에 걸리는 라벨: {table['n_multi_match']}건")
    totals = report["contrast_totals"]
    print("\n## 표현 대비 (해당 표현이 들어간 라벨 수 / 그 코드의 라벨 수)\n")
    print("| 표현 | " + " | ".join(CONTRAST_CODES) + " |")
    print("|---|" + "---|" * len(CONTRAST_CODES))
    for row in report["contrast"]:
        cells = [f"{row['counts'][c]}/{totals[c]} ({100 * row['counts'][c] / totals[c]:.0f}%)" for c in CONTRAST_CODES]
        print(f"| {row['name']} | " + " | ".join(cells) + " |")


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description="학습 라벨을 실험 B 학습 형식(C6)으로 변환합니다.")
    commands = parser.add_subparsers(dest="command", required=True)
    build_cmd = commands.add_parser("build", help="train.jsonl, dropped.jsonl, modified.jsonl, stats.json 을 씁니다")
    build_cmd.add_argument("--include-rare", action="store_true",
                           help="희귀 코드 3종(confined_space, drowning_inundation, thermal_weather)도 정답에 넣습니다")
    build_cmd.add_argument("--out", type=Path, default=None,
                           help="출력 폴더 (기본: data/train_fmt/v1, --include-rare 이면 data/train_fmt/v1/all11, "
                                "--format/--prompt 를 주면 data/train_fmt/<format>_<prompt>)")
    build_cmd.add_argument("--format", choices=FORMATS, default=None, dest="fmt",
                           help="정답 형식: c6 는 JSON 만, v1h 는 Y/N 머리줄 + JSON (실험 B 기본은 v1h)")
    build_cmd.add_argument("--prompt", choices=PROMPTS, default=None,
                           help="시스템 프롬프트: v1 은 전체판, v1c 는 압축판 (실험 B 기본은 v1c)")
    build_cmd.add_argument("--margin", type=int, default=MAX_NEW_TOKENS_MARGIN,
                           help="max_new_tokens 권장값에 더할 여유 토큰 수")
    prompts_cmd = commands.add_parser("prompts", help="프롬프트 파일별 토큰 수를 출력합니다")
    prompts_cmd.add_argument("--write", action="store_true",
                             help="머리줄 프롬프트(v1_h, v1c_h)를 바탕 프롬프트에서 다시 만듭니다")
    commands.add_parser("facts", help="Y/N 토큰 번호, 머리줄 토큰 배치, 판정 위치를 출력합니다")
    commands.add_parser("analyze", help="코드 정의의 근거가 된 라벨 통계를 출력합니다")
    args = parser.parse_args(argv)
    if args.command == "analyze":
        print_analysis(analyze())
        return 0
    if args.command == "prompts" and args.write:
        for path in write_header_prompts():
            print(f"저장: {_relative(path)}")
    if args.command in ("prompts", "facts") and not (TOKENIZER_DIR / "tokenizer.json").is_file():
        print(f"토크나이저 폴더가 없어 토큰을 셀 수 없습니다: {_relative(TOKENIZER_DIR)}", file=sys.stderr)
        return 2
    if args.command == "prompts":
        for name, row in prompt_token_counts(load_tokenizer()).items():
            print(f"system_prompt_{name}.txt: {row['tokens']}토큰, {row['chars']}자, {row['lines']}줄")
        return 0
    if args.command == "facts":
        tokenizer = load_tokenizer()
        for include_rare in (False, True):
            facts = header_facts(tokenizer, include_rare)
            print(f"머리줄 {facts['lines']}줄: {facts['tokens']}토큰, ' Y'={facts['yes_token_id']}, ' N'={facts['no_token_id']}")
            print(f"  줄별 토큰 수: {facts['tokens_per_line']}")
            print(f"  Y/N 토큰 위치(생성 토큰 기준, 0부터): {facts['decision_steps']}")
        return 0
    try:
        out = args.out if args.out is not None else default_out(args.include_rare, args.fmt, args.prompt)
        stats = build(out, include_rare_codes=args.include_rare, fmt=args.fmt, prompt=args.prompt, margin=args.margin)
    except ValueError as error:
        print(f"오류: {error}", file=sys.stderr)
        return 2
    counts = stats["counts"]
    print(f"출력 폴더: {out}")
    print(f"원본 {counts['source_rows']}행 → 변환 {counts['converted']}행, 제외 {counts['dropped']}행, "
          f"희귀 항목만 뺀 행 {counts['modified']}행 (프롬프트 {stats['prompt_version']})")
    print(f"fold: {'있음 ' + str(stats['fold_counts']) if stats['fold_counts'] else '분할 파일이 아직 없어 null 로 기록'}")
    tokens = stats["target_tokens"]
    if tokens is None:
        print("토큰 통계: 토크나이저 폴더가 없어 건너뜀")
    else:
        print("정답 문자열 토큰 수 (끝 토큰 1개 제외)")
        for key, s in [("전체", tokens["all"])] + [(f"위험 {k}개", v) for k, v in tokens["by_n_hazards"].items()]:
            print(f"  {key}: n={s['n']} p50={s['p50']} p95={s['p95']} max={s['max']}")
    if "format" in stats:
        print(f"정답 형식 {stats['format']}, 프롬프트 {stats['prompt_version']}"
              + (f" ({stats['tokenizer']['system_prompt_tokens']}토큰)" if stats["tokenizer"] else ""))
        for name, column in stats["fold_columns"].items():
            print(f"  {name}: {column['counts'] if column['counts'] else '분할 파일이 없어 null 로 기록'}")
        if stats["header"]:
            print(f"  머리줄 {stats['header']['lines']}줄 = {stats['header']['tokens']}토큰")
        limit = stats["max_new_tokens"]
        if limit:
            print(f"  max_new_tokens 권장값: {limit['recommended']} "
                  f"(가장 긴 정답 {limit['target_tokens_max']} + 끝 토큰 {limit['end_of_turn_tokens']} + 여유 {limit['margin']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
