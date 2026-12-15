"""Session B's teacher bundle -> the inputs session C's trainer reads (03_계획/다음학습_설계/학습입력_형식.md, sections
0-3 and 6; FORMAT_VERSION in kw.cls_v2_format).

    KW_DATA_DIR=<data> python tools/cls_v2_bundle.py check --bundle DIR [--train-file F] [--json OUT]
    KW_DATA_DIR=<data> python tools/cls_v2_bundle.py build --bundle DIR --out OUTDIR [--train-file F] [--folds F]

The provided training rows are --train-file (default <KW_DATA_DIR>/train_fmt/v1h_v1c/train.jsonl), read with
kw.train_lora.load_rows; a row's label positives are its v1h header Y codes (kw.train_lora.decision_answers), which
must equal its "codes" field.

check  exit 0 only when every section passes:
  manifest  manifest.json has files, models (each id, revision, license), prompts {name: sha256}, seeds, created_utc
            and analysis_teacher (one of the models). files is {path: {"sha256", "lines"}} or [{"path", "sha256",
            "lines"}]; each path is inside the bundle, exists and has that sha256 and line count (len of
            bytes.splitlines(); required for .json/.jsonl, optional for binary files such as pair photos). Every data
            file present in the bundle is listed.
  probs     teacher_probs.jsonl: sample_id of a provided row, its image_id (md5 contract C3), teacher, revision (one
            per teacher, the manifest's), probs = exactly the 8 header codes with numbers in [0, 1]; one line per
            (teacher, sample_id); exactly two teachers, both models of the manifest.
  verdicts  one teacher_verdict_<short name>.json per teacher (its "teacher" key, else the short name found inside one
            teacher id), "verdict" pass or fail.
  analysis  analysis.jsonl: one line per provided row; teacher = analysis_teacher; analysis null or passing
            cls_v2_format.check_analysis; boxes of BOX_KINDS valid for format_box, at most MAX_BOXES hazard_area.
  pairs     pairs.jsonl: unique pair_id; source_sample_id a provided row; code a header code and a label positive of
            that row (the edit restores the guard of a hazard the label has); deid.ok and filter.pass booleans;
            edited_image a relative path inside the bundle. A usable pair (deid.ok and filter.pass) has its image
            starting with the JPEG SOI bytes and its analysis / boxes (when given) follow the analysis rules; a
            pair with deid.ok false must not leave its image behind (section 3: the photo is deleted).
  text      text_candidates.jsonl, judge_scores.jsonl, judge_gate.json: structure only (keys, scores 0..3, gate rates
            0..1, every scored cand_id a candidate). The three come together; all absent is reported, not a failure.
build  runs check (refuses on failure, or when OUTDIR has files), then writes into OUTDIR:
  soft_targets.jsonl    kw.soft_targets format from cls_v2_format.build_soft_targets, only when both verdicts are
                        pass and some cell qualifies (else no file, reason in the summary); reloaded with
                        kw.soft_targets.load_soft_targets before the build reports success.
  analysis_train.jsonl  {"sample_id", "image_id", "analysis", "hazard_boxes"} per provided row, train-file order.
  pairs_train.jsonl     usable pairs: absolute edited_image, source_fold (--folds, default splits k3), answers (header
                        order: source label codes minus the edited code), header_text, analysis / hazard_boxes when
                        the pair gives them.
  build_summary.json    counts per file and code, sha256 of every output and input, the rules applied.
Photos are not opened (a pair image's first three bytes are read); no label sentence is printed. Dev-only (not shipped).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import cls_v2_format as fmt  # noqa: E402
from kw import paths  # noqa: E402
from kw import soft_targets as soft  # noqa: E402
from kw import train_lora  # noqa: E402
from kw.rt import header  # noqa: E402

MANIFEST, PROBS, ANALYSIS, PAIRS = "manifest.json", "teacher_probs.jsonl", "analysis.jsonl", "pairs.jsonl"
CANDS, SCORES, GATE = "text_candidates.jsonl", "judge_scores.jsonl", "judge_gate.json"
TEXT_FILES = (CANDS, SCORES, GATE)
VERDICT_PREFIX, VERDICT_GLOB = "teacher_verdict_", "teacher_verdict_*.json"
OUT_SOFT, OUT_ANALYSIS, OUT_PAIRS, OUT_SUMMARY = ("soft_targets.jsonl", "analysis_train.jsonl", "pairs_train.jsonl",
                                                  "build_summary.json")
DEFAULT_TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
DEFAULT_FOLDS = paths.SPLITS / "folds_v1_k3_seed42.json"
MANIFEST_KEYS = ("files", "models", "prompts", "seeds", "created_utc", "analysis_teacher")
MODEL_KEYS = ("id", "revision", "license")
N_TEACHERS = 2
MAX_NULL_SHARE = 0.01     # a teacher's unreadable P(Y) cells ("null": the Y/N could not be read) may be at most 1%
JPEG_SOI = b"\xff\xd8\xff"
CAND_KEYS = ("cand_id", "sample_id", "image_id", "code", "source", "evidence", "prevention", "seed", "prompt_sha256")
CAND_SOURCES = ("b0_short", "bad_planted")             # or "teacher:<id>"
SCORE_KEYS, SCORE_FIELDS, SCORE_MAX = ("cand_id", "judge", "swap", "scores"), ("evidence", "prevention"), 3
GATE_RATES = ("swap_consistency", "planted_wrong_lower_rate")
REPORT_CAP = 30                                         # problems shown per section (the count is always full)
HEX64 = re.compile(r"[0-9a-f]{64}")


class Refused(Exception):
    """build will not write: the check failed, OUTDIR is not empty, or a fold is missing."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


# ----------------------------------------------------------------------------- inputs

def image_id_of(sample_id):
    """The validation image_id of a training photo (contract C3, the same rule as kw.evalinput.image_id)."""
    return hashlib.md5((train_lora.ID_PREFIX + sample_id).encode("utf-8")).hexdigest()


class Train:
    """The provided training rows, their header answers and label positives."""

    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_TRAIN)
        self.rows = train_lora.load_rows(self.path)
        self.answers = train_lora.decision_answers(self.rows)
        self.codes = tuple(header.header_codes())
        self.order = [row["sample_id"] for row in self.rows]
        self.positives, self.image_id = {}, {}
        for row, answer in zip(self.rows, self.answers):
            positive = frozenset(c for c, yes in zip(self.codes, answer) if yes)
            if "codes" in row and set(row["codes"]) != positive:
                raise ValueError(f"{row['sample_id']}: codes field and header positives differ")
            self.positives[row["sample_id"]] = positive
            self.image_id[row["sample_id"]] = image_id_of(row["sample_id"])


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def line_count(path):
    return len(Path(path).read_bytes().splitlines())


def read_json(path):
    """(object, problems); object is None when the file is missing or unreadable."""
    path = Path(path)
    if not path.is_file():
        return None, [f"{path.name}: missing"]
    try:
        return json.loads(path.read_text(encoding="utf-8")), []
    except UnicodeDecodeError:
        return None, [f"{path.name}: not UTF-8"]
    except json.JSONDecodeError as exc:
        return None, [f"{path.name}: not JSON ({exc.msg}, line {exc.lineno})"]


def read_jsonl(path):
    """(records, problems): one JSON object per line; blank or unparsable lines are problems."""
    path = Path(path)
    if not path.is_file():
        return [], [f"{path.name}: missing"]
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [], [f"{path.name}: not UTF-8"]
    records, problems = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            problems.append(f"{path.name}:{n}: blank line")
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{path.name}:{n}: not JSON ({exc.msg})")
            continue
        if not isinstance(record, dict):
            problems.append(f"{path.name}:{n}: not a JSON object")
            continue
        records.append(record)
    return records, problems


def _row(train, sample_id):
    """True when sample_id is a provided training row (any JSON value may arrive here)."""
    return isinstance(sample_id, str) and sample_id in train.positives


def _num_in(value, hi=1.0):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and 0.0 <= value <= hi)


def _short(value, n=60):
    text = repr(value)
    return text if len(text) <= n else text[:n] + "..."


def bundle_path(bundle, rel):
    """Absolute path of a relative path inside the bundle, or None (not a string, absolute, or escaping it)."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return None
    base = Path(bundle).resolve()
    full = (base / rel).resolve()
    return full if full.is_relative_to(base) and full != base else None


def is_jpeg(path):
    with open(path, "rb") as handle:
        return handle.read(len(JPEG_SOI)) == JPEG_SOI


# ----------------------------------------------------------------------------- checks (pure, each -> (problems, info))

def check_manifest(bundle, manifest):
    """manifest.json (parsed) against the files of the bundle. info: models {id: entry}, analysis_teacher, files."""
    bundle = Path(bundle)
    if not isinstance(manifest, dict):
        return [f"{MANIFEST}: not a JSON object"], {"models": None, "analysis_teacher": None}
    problems = [f"{MANIFEST}: key {k} missing or empty" for k in MANIFEST_KEYS
                if manifest.get(k) is None or manifest.get(k) in ("", [], {})]
    files = _manifest_files(manifest.get("files"), problems)
    for rel, entry in files.items():
        problems += _check_listed_file(bundle, rel, entry)
    present = [n for n in (PROBS, ANALYSIS, PAIRS) + TEXT_FILES if (bundle / n).is_file()]
    present += sorted(p.name for p in bundle.glob(VERDICT_GLOB))
    problems += [f"{MANIFEST}: {n} is in the bundle but not listed in files" for n in present if n not in files]
    models = _manifest_models(manifest.get("models"), problems)
    prompts = manifest.get("prompts")
    if prompts is not None and (not isinstance(prompts, dict)
                                or not all(isinstance(v, str) and HEX64.fullmatch(v) for v in prompts.values())):
        problems.append(f"{MANIFEST}: prompts must be {{file: sha256 (64 hex)}}")
    if manifest.get("created_utc") is not None and not isinstance(manifest["created_utc"], str):
        problems.append(f"{MANIFEST}: created_utc must be a string")
    teacher = manifest.get("analysis_teacher")
    if teacher is not None and (not isinstance(teacher, str) or (models is not None and teacher not in models)):
        problems.append(f"{MANIFEST}: analysis_teacher {_short(teacher)} is not one of the models")
    return problems, {"models": models, "analysis_teacher": teacher if isinstance(teacher, str) and teacher else None,
                      "files": sorted(files)}


def _manifest_files(files, problems):
    if isinstance(files, dict):
        items = list(files.items())
    elif isinstance(files, list):
        items = [(e.get("path"), e) if isinstance(e, dict) else (None, e) for e in files]
    else:
        return {}
    out = {}
    for rel, entry in items:
        if not isinstance(rel, str) or not isinstance(entry, dict):
            problems.append(f"{MANIFEST}: files entry {_short(rel)} is not a path with {{sha256, lines}}")
        elif rel in out:
            problems.append(f"{MANIFEST}: {rel} listed twice")
        else:
            out[rel] = entry
    return out


def _check_listed_file(bundle, rel, entry):
    path = bundle_path(bundle, rel)
    if path is None:
        return [f"{MANIFEST}: {rel} is not a relative path inside the bundle"]
    if not path.is_file():
        return [f"{MANIFEST}: listed file {rel} does not exist"]
    problems = []
    want = entry.get("sha256")
    if not (isinstance(want, str) and HEX64.fullmatch(want)):
        problems.append(f"{MANIFEST}: {rel} sha256 missing or not 64 hex")
    elif sha256_file(path) != want:
        problems.append(f"{MANIFEST}: {rel} sha256 mismatch")
    lines = entry.get("lines")
    if lines is None and path.suffix in (".json", ".jsonl"):
        problems.append(f"{MANIFEST}: {rel} line count missing")
    elif lines is not None:
        if not isinstance(lines, int) or isinstance(lines, bool):
            problems.append(f"{MANIFEST}: {rel} lines must be an integer")
        elif (have := line_count(path)) != lines:
            problems.append(f"{MANIFEST}: {rel} has {have} lines, manifest says {lines}")
    return problems


def _manifest_models(models, problems):
    if isinstance(models, dict):
        models = [dict(v, id=k) if isinstance(v, dict) else v for k, v in models.items()]
    if not isinstance(models, list):
        return None
    out = {}
    for entry in models:
        if not isinstance(entry, dict):
            problems.append(f"{MANIFEST}: models entry is not an object")
            continue
        bad = [k for k in MODEL_KEYS if not (isinstance(entry.get(k), str) and entry[k])]
        if bad:
            problems.append(f"{MANIFEST}: model {_short(entry.get('id'))} lacks {bad}")
        if isinstance(entry.get("id"), str):
            out[entry["id"]] = entry
    return out


def check_probs(records, train, models=None):
    """teacher_probs.jsonl records. info: teachers {id: {"revision", "probs": {sample_id: {code: P}}}}."""
    problems, teachers = [], {}
    for n, rec in enumerate(records, 1):
        where = f"{PROBS} record {n}"
        sid, teacher = rec.get("sample_id"), rec.get("teacher")
        if not _row(train, sid):
            problems.append(f"{where}: sample_id {_short(sid)} is not a provided training row")
            continue
        if rec.get("image_id") != train.image_id[sid]:
            problems.append(f"{where}: image_id missing or not that of {sid}")
        if not isinstance(teacher, str) or not teacher:
            problems.append(f"{where}: teacher missing")
            continue
        revision = rec.get("revision")
        if not isinstance(revision, str) or not revision:
            problems.append(f"{where}: revision missing")
        probs = rec.get("probs")
        if not isinstance(probs, dict) or set(probs) != set(fmt.MAJOR_CODES):
            have = set(probs) if isinstance(probs, dict) else set()
            problems.append(f"{where}: probs must hold exactly the 8 header codes (missing "
                            f"{sorted(set(fmt.MAJOR_CODES) - have)}, extra {sorted(map(str, have - set(fmt.MAJOR_CODES)))})")
            continue
        bad = [c for c in fmt.MAJOR_CODES if probs[c] is not None and not _num_in(probs[c])]
        if bad:
            problems.append(f"{where}: probs of {bad} are not numbers in [0, 1] or null")
            continue
        entry = teachers.setdefault(teacher, {"revisions": set(), "probs": {}})
        if sid in entry["probs"]:
            problems.append(f"{where}: second line for ({teacher}, {sid})")
            continue
        entry["probs"][sid] = {c: None if probs[c] is None else float(probs[c]) for c in fmt.MAJOR_CODES}
        if isinstance(revision, str) and revision:
            entry["revisions"].add(revision)
    if len(teachers) != N_TEACHERS:
        problems.append(f"{PROBS}: {len(teachers)} teachers {sorted(teachers)}, need exactly {N_TEACHERS}")
    info = {}
    for teacher, entry in sorted(teachers.items()):
        revisions = sorted(entry["revisions"])
        if len(revisions) != 1:
            problems.append(f"{PROBS}: teacher {teacher} has revisions {revisions}, need exactly one")
        if models is not None:
            if teacher not in models:
                problems.append(f"{PROBS}: teacher {teacher} is not a model of the manifest")
            elif revisions and models[teacher].get("revision") not in revisions:
                problems.append(f"{PROBS}: teacher {teacher} revision differs from the manifest's")
        cells = len(entry["probs"]) * len(fmt.MAJOR_CODES)
        nulls = sum(v is None for row in entry["probs"].values() for v in row.values())
        if cells and nulls / cells > MAX_NULL_SHARE:
            problems.append(f"{PROBS}: teacher {teacher} has {nulls} unreadable cells of {cells} (over {MAX_NULL_SHARE:.0%})")
        info[teacher] = {"revision": revisions[0] if len(revisions) == 1 else None, "probs": entry["probs"],
                         "null_cells": nulls, "cells": cells}
    return problems, {"teachers": info}


def _norm(text):
    return re.sub(r"[^0-9a-z]", "", str(text).lower())


def check_verdicts(bundle, teachers):
    """teacher_verdict_<short>.json files, one per teacher. info: verdicts {teacher: "pass" | "fail"}, files."""
    problems, verdicts, claimed = [], {}, {}
    for path in sorted(Path(bundle).glob(VERDICT_GLOB)):
        data, bad = read_json(path)
        if bad or not isinstance(data, dict):
            problems += bad or [f"{path.name}: not a JSON object"]
            continue
        verdict = data.get("verdict")
        if verdict not in ("pass", "fail"):
            problems.append(f"{path.name}: verdict {_short(verdict)} is not pass or fail")
        if "teacher" in data:
            matches = [data["teacher"]] if data["teacher"] in teachers else []
        else:
            short = _norm(path.name[len(VERDICT_PREFIX):-len(".json")])
            matches = [t for t in teachers if short and short in _norm(t)]
        if len(matches) != 1:
            problems.append(f"{path.name}: matches teachers {matches}, need exactly one of {list(teachers)}")
            continue
        if matches[0] in claimed:
            problems.append(f"{path.name} and {claimed[matches[0]]} are both for {matches[0]}")
            continue
        claimed[matches[0]] = path.name
        if verdict in ("pass", "fail"):
            verdicts[matches[0]] = verdict
    problems += [f"no {VERDICT_PREFIX}<short name>.json for teacher {t}" for t in teachers if t not in claimed]
    return problems, {"verdicts": verdicts, "files": claimed}


def box_problems(boxes):
    """Problems of a boxes list: kinds of BOX_KINDS, boxes valid for format_box, at most MAX_BOXES hazard_area."""
    if not isinstance(boxes, list):
        return ["boxes must be a list"]
    problems, n_hazard = [], 0
    for j, item in enumerate(boxes):
        if not isinstance(item, dict):
            problems.append(f"box {j} is not an object")
            continue
        kind = item.get("kind")
        if kind not in fmt.BOX_KINDS:
            problems.append(f"box {j} kind {_short(kind)} not in BOX_KINDS")
        try:
            fmt.format_box(item.get("box"))
        except (ValueError, TypeError):
            problems.append(f"box {j} {_short(item.get('box'))} is not four integers 0..1000 with x1<x2, y1<y2")
        n_hazard += kind == "hazard_area"
    if n_hazard > fmt.MAX_BOXES:
        problems.append(f"{n_hazard} hazard_area boxes, at most {fmt.MAX_BOXES}")
    return problems


def hazard_boxes(boxes):
    return [list(item["box"]) for item in boxes or [] if item.get("kind") == "hazard_area"]


def analysis_problems(text):
    if text is None:
        return []
    if not isinstance(text, str):
        return ["analysis must be a string or null"]
    return [f"analysis {p}" for p in fmt.check_analysis(text)]


def check_analysis_rows(records, train, analysis_teacher):
    """analysis.jsonl records: one per provided row. info: rows {sample_id: record} and counts."""
    problems, rows = [], {}
    for n, rec in enumerate(records, 1):
        sid = rec.get("sample_id")
        if not _row(train, sid):
            problems.append(f"{ANALYSIS} record {n}: sample_id {_short(sid)} is not a provided training row")
            continue
        if sid in rows:
            problems.append(f"{ANALYSIS}: second line for {sid}")
            continue
        rows[sid] = rec
        if rec.get("image_id") != train.image_id[sid]:
            problems.append(f"{ANALYSIS}: {sid} image_id missing or not that of the row")
        if analysis_teacher is not None and rec.get("teacher") != analysis_teacher:
            problems.append(f"{ANALYSIS}: {sid} teacher is not the manifest's analysis_teacher")
        if "analysis" not in rec:
            problems.append(f"{ANALYSIS}: {sid} has no analysis key (null when the teacher failed)")
        problems += [f"{ANALYSIS}: {sid} {p}" for p in analysis_problems(rec.get("analysis"))]
        problems += [f"{ANALYSIS}: {sid} {p}" for p in box_problems(rec.get("boxes"))]
    missing = [sid for sid in train.order if sid not in rows]
    if missing:
        problems.append(f"{ANALYSIS}: {len(missing)} provided rows have no line (e.g. {missing[:3]})")
    info = {"rows": rows, "lines": len(rows), "null_analysis": sum(r.get("analysis") is None for r in rows.values()),
            "hazard_boxes": sum(isinstance(i, dict) and i.get("kind") == "hazard_area" for r in rows.values()
                                if isinstance(r.get("boxes"), list) for i in r["boxes"])}
    return problems, info


def check_pairs(records, train, bundle):
    """pairs.jsonl records. info: usable records, usable_per_code and drop counts."""
    problems, seen, usable = [], set(), []
    per_code = {c: 0 for c in train.codes}
    dropped = {"deid": 0, "filter": 0}
    for n, rec in enumerate(records, 1):
        pid = rec.get("pair_id")
        where = f"pair {pid}" if isinstance(pid, str) and pid else f"{PAIRS} record {n}"
        if not isinstance(pid, str) or not pid:
            problems.append(f"{where}: pair_id missing")
        elif pid in seen:
            problems.append(f"{where}: pair_id repeated")
        else:
            seen.add(pid)
        mine = []
        src, code = rec.get("source_sample_id"), rec.get("code")
        if not _row(train, src):
            mine.append(f"source_sample_id {_short(src)} is not a provided training row")
        elif code not in train.codes:
            mine.append(f"code {_short(code)} is not a header code")
        elif code not in train.positives[src]:
            mine.append(f"code {code} is not a label positive of {src} (an edit restores the guard of a hazard the label has)")
        deid, filt = rec.get("deid"), rec.get("filter")
        ok = deid.get("ok") if isinstance(deid, dict) else None
        passed = filt.get("pass") if isinstance(filt, dict) else None
        if not isinstance(ok, bool):
            mine.append("deid.ok is not a boolean")
        if not isinstance(passed, bool):
            mine.append("filter.pass is not a boolean")
        is_usable = ok is True and passed is True
        image = bundle_path(bundle, rec.get("edited_image"))
        if image is None:
            mine.append(f"edited_image {_short(rec.get('edited_image'))} is not a relative path inside the bundle")
        elif is_usable and not image.is_file():
            mine.append(f"edited_image {rec['edited_image']} does not exist")
        elif is_usable and not is_jpeg(image):
            mine.append(f"edited_image {rec['edited_image']} is not a JPEG")
        elif ok is False and image.exists():
            mine.append(f"deid.ok is false but {rec['edited_image']} is still in the bundle (it must be deleted)")
        if is_usable:
            mine += analysis_problems(rec.get("analysis"))
            if "boxes" in rec:
                mine += box_problems(rec["boxes"])
            usable.append(rec)
            if isinstance(code, str) and code in per_code:
                per_code[code] += 1
        elif ok is False:
            dropped["deid"] += 1
        elif passed is False:
            dropped["filter"] += 1
        problems += [f"{where}: {p}" for p in mine]
    return problems, {"usable": usable, "lines": len(records), "n_usable": len(usable), "usable_per_code": per_code,
                      "dropped_deid": dropped["deid"], "dropped_filter": dropped["filter"]}


def check_text(cands, scores, gate, train):
    """Structure of the three text files; None = file absent. All three absent: skipped (not a problem)."""
    if cands is None and scores is None and gate is None:
        return [], {"present": False}
    problems = [f"{name}: missing (the text files come together)"
                for name, v in zip(TEXT_FILES, (cands, scores, gate)) if v is None]
    ids, sources = set(), {}
    for n, rec in enumerate(cands or [], 1):
        where = f"{CANDS} record {n}"
        missing = [k for k in CAND_KEYS if k not in rec]
        if missing:
            problems.append(f"{where}: keys {missing} missing")
            continue
        cid, sid = rec["cand_id"], rec["sample_id"]
        if not isinstance(cid, str) or not cid or cid in ids:
            problems.append(f"{where}: cand_id missing or repeated")
        else:
            ids.add(cid)
        if not _row(train, sid):
            problems.append(f"{where}: sample_id {_short(sid)} is not a provided training row")
        elif rec["image_id"] != train.image_id[sid]:
            problems.append(f"{where}: image_id is not that of {sid}")
        if rec["code"] not in fmt.MAJOR_CODES:
            problems.append(f"{where}: code {_short(rec['code'])} is not a header code")
        source = rec["source"]
        if not (source in CAND_SOURCES or (isinstance(source, str) and source.startswith("teacher:")
                                           and len(source) > len("teacher:"))):
            problems.append(f"{where}: source {_short(source)} is not teacher:<id>, b0_short or bad_planted")
        else:
            kind = source.split(":")[0]
            sources[kind] = sources.get(kind, 0) + 1
        if not isinstance(rec["evidence"], str) or not isinstance(rec["prevention"], str):
            problems.append(f"{where}: evidence / prevention must be strings")
    for n, rec in enumerate(scores or [], 1):
        where = f"{SCORES} record {n}"
        missing = [k for k in SCORE_KEYS if k not in rec]
        if missing:
            problems.append(f"{where}: keys {missing} missing")
            continue
        if not isinstance(rec["cand_id"], str) or rec["cand_id"] not in ids:
            problems.append(f"{where}: cand_id {_short(rec['cand_id'])} is not a candidate")
        if not isinstance(rec["judge"], str) or not rec["judge"]:
            problems.append(f"{where}: judge missing")
        if not isinstance(rec["swap"], bool):
            problems.append(f"{where}: swap is not a boolean")
        s = rec["scores"]
        if not isinstance(s, dict) or not all(_num_in(s.get(k), SCORE_MAX) for k in SCORE_FIELDS):
            problems.append(f"{where}: scores must hold evidence and prevention in 0..{SCORE_MAX}")
    if gate is not None:
        if not isinstance(gate, dict):
            problems.append(f"{GATE}: not a JSON object")
        else:
            problems += [f"{GATE}: {k} must be a number in 0..1" for k in GATE_RATES if not _num_in(gate.get(k))]
            if not isinstance(gate.get("pass"), bool):
                problems.append(f"{GATE}: pass is not a boolean")
    return problems, {"present": True, "candidates": len(cands or []), "scores": len(scores or []),
                      "candidates_per_source": dict(sorted(sources.items())),
                      "gate_pass": gate.get("pass") if isinstance(gate, dict) else None}


# ----------------------------------------------------------------------------- the whole bundle

def _section(problems):
    return {"ok": not problems, "n_problems": len(problems), "problems": problems[:REPORT_CAP]}


def _check(bundle, train):
    """(report, context) of the whole bundle; context holds the parsed records build uses."""
    bundle = Path(bundle)
    sections = {}
    manifest, bad = read_json(bundle / MANIFEST)
    if bad:
        sections["manifest"], minfo = bad, {"models": None, "analysis_teacher": None}
    else:
        sections["manifest"], minfo = check_manifest(bundle, manifest)
    records, bad = read_jsonl(bundle / PROBS)
    problems, pinfo = check_probs(records, train, minfo["models"])
    sections["probs"] = bad + problems
    teachers = sorted(pinfo["teachers"])
    sections["verdicts"], vinfo = check_verdicts(bundle, teachers)
    records, bad = read_jsonl(bundle / ANALYSIS)
    problems, ainfo = check_analysis_rows(records, train, minfo["analysis_teacher"])
    sections["analysis"] = bad + problems
    records, bad = read_jsonl(bundle / PAIRS)
    problems, qinfo = check_pairs(records, train, bundle)
    sections["pairs"] = bad + problems
    text, bad = [], []
    for name in TEXT_FILES:
        path = bundle / name
        if not path.exists():
            text.append(None)
        elif name.endswith(".jsonl"):
            data, more = read_jsonl(path)
            text.append(data)
            bad += more
        else:
            data, more = read_json(path)
            text.append({} if data is None else data)
            bad += more
    problems, tinfo = check_text(*text, train)
    sections["text"] = bad + problems
    report = {
        "format_version": fmt.FORMAT_VERSION, "bundle": str(bundle.resolve()), "train_file": str(train.path),
        "train_rows": len(train.rows), "ok": not any(sections.values()),
        "sections": {name: _section(p) for name, p in sections.items()},
        "teachers": {t: {"revision": pinfo["teachers"][t]["revision"], "n_samples": len(pinfo["teachers"][t]["probs"]),
                         "null_cells": pinfo["teachers"][t].get("null_cells", 0),
                         "verdict": vinfo["verdicts"].get(t)} for t in teachers},
        "analysis_teacher": minfo["analysis_teacher"],
        "analysis": {k: v for k, v in ainfo.items() if k != "rows"},
        "pairs": {k: v for k, v in qinfo.items() if k != "usable"},
        "text": tinfo,
    }
    context = {"teachers": pinfo["teachers"], "verdicts": vinfo["verdicts"], "analysis": ainfo["rows"],
               "usable_pairs": qinfo["usable"]}
    return report, context


def check_bundle(bundle, train_file=None):
    """The check report of a bundle; report["ok"] is True only when every section passes."""
    train = train_file if isinstance(train_file, Train) else Train(train_file)
    return _check(bundle, train)[0]


# ----------------------------------------------------------------------------- build

def soft_source(teachers):
    """Source string of the soft-target lines: both teachers with their revisions and the rule."""
    named = " + ".join(f"{t}@{info['revision']}" for t, info in sorted(teachers.items()))
    return (f"{fmt.FORMAT_VERSION} two-teacher rule (both P > {fmt.SOFT_P} on a label-negative code -> "
            f"{fmt.SOFT_LO}..{fmt.SOFT_HI}); teachers {named}")


def pair_answer(positives, code, codes):
    """(answers in header order, header_text) of an edited photo: the source label codes minus the edited code."""
    remaining = [c for c in codes if c in positives and c != code]
    return [c in remaining for c in codes], header.build_header(remaining)


def _write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


RULES = (
    "check: every section of tools/cls_v2_bundle.py check passed before anything was written",
    "soft_targets: written only when both teacher verdicts are pass; for a label-negative code where both teachers "
    "give P > 0.85, t = 0.75 + 0.10 * (min(P1, P2) - 0.85) / 0.15 (kw.cls_v2_format.soft_target); label positives "
    "get no line (fixed at 1.0); a photo needs both teachers' probabilities; no file when no cell qualifies",
    "analysis_train: one line per provided training row in train-file order; null analysis kept as null; "
    "hazard_boxes = the hazard_area boxes in bundle order",
    "pairs_train: only pairs with deid.ok and filter.pass; source_fold = the source photo's fold in the folds file "
    "(a fold-k run reads only pairs whose source_fold != k); answers = the source label codes minus the edited code "
    "in header order; header_text = kw.rt.header.build_header of the remaining codes",
)


def build(bundle, out, train_file=None, folds_file=None):
    """Check, then write the trainer's inputs into OUTDIR; returns the summary. Refused when nothing may be written."""
    bundle, out = Path(bundle), Path(out)
    train = train_file if isinstance(train_file, Train) else Train(train_file)
    report, ctx = _check(bundle, train)
    if not report["ok"]:
        failed = [name for name, s in report["sections"].items() if not s["ok"]]
        raise Refused(f"check failed in {failed}", report)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused(f"{out} is not an empty folder", report)
    folds_file = Path(folds_file or DEFAULT_FOLDS)
    fold_of, n_folds = train_lora.load_fold_of(folds_file)
    missing = [sid for sid in train.order if sid not in fold_of]
    if missing:
        raise Refused(f"{len(missing)} training rows have no fold in {folds_file} (e.g. {missing[:3]})", report)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}

    teachers, verdicts = ctx["teachers"], ctx["verdicts"]
    names = sorted(teachers)
    soft_info = {"written": False}
    if all(verdicts.get(t) == "pass" for t in names):
        source = soft_source(teachers)
        lines = fmt.build_soft_targets(teachers[names[0]]["probs"], teachers[names[1]]["probs"], train.positives, source)
        if lines:
            path = out / OUT_SOFT
            _write_jsonl(path, lines)
            loaded, skipped = soft.load_soft_targets(path, train.rows, train.answers, train.codes)
            if skipped or len(loaded) != len(lines):
                raise RuntimeError(f"{OUT_SOFT}: reload gave {len(loaded)} rows, {skipped} skipped, of {len(lines)}")
            values = [t for line in lines for t in line["targets"].values()]
            soft_info = {"written": True, "lines": len(lines), "sha256": sha256_file(path), "source": source,
                         "per_code": {c: sum(c in line["targets"] for line in lines) for c in train.codes},
                         "min": min(values), "max": max(values)}
        else:
            soft_info["reason"] = "both teachers passed, but no label-negative code has both P > 0.85"
        soft_info["rows_with_both_teachers"] = len(set(teachers[names[0]]["probs"]) & set(teachers[names[1]]["probs"]))
    else:
        soft_info["reason"] = ("teacher verdicts " + ", ".join(f"{t}: {verdicts.get(t)}" for t in names)
                               + "; soft labels are made only when both pass")
    outputs[OUT_SOFT] = soft_info

    rows = [{"sample_id": sid, "image_id": train.image_id[sid], "analysis": ctx["analysis"][sid]["analysis"],
             "hazard_boxes": hazard_boxes(ctx["analysis"][sid]["boxes"])} for sid in train.order]
    _write_jsonl(out / OUT_ANALYSIS, rows)
    outputs[OUT_ANALYSIS] = {"lines": len(rows), "sha256": sha256_file(out / OUT_ANALYSIS),
                             "null_analysis": sum(r["analysis"] is None for r in rows),
                             "with_hazard_boxes": sum(bool(r["hazard_boxes"]) for r in rows),
                             "hazard_boxes": sum(len(r["hazard_boxes"]) for r in rows)}

    pairs = []
    for rec in ctx["usable_pairs"]:
        src, code = rec["source_sample_id"], rec["code"]
        answers, header_text = pair_answer(train.positives[src], code, train.codes)
        row = {"pair_id": rec["pair_id"], "source_sample_id": src, "source_image_id": train.image_id[src],
               "code": code, "edited_image": str(bundle_path(bundle, rec["edited_image"])),
               "source_fold": fold_of[src], "answers": answers, "header_text": header_text}
        if "analysis" in rec:
            row["analysis"] = rec["analysis"]
        if "boxes" in rec:
            row["hazard_boxes"] = hazard_boxes(rec["boxes"])
        pairs.append(row)
    _write_jsonl(out / OUT_PAIRS, pairs)
    outputs[OUT_PAIRS] = {"lines": len(pairs), "sha256": sha256_file(out / OUT_PAIRS),
                          "per_code": {c: sum(p["code"] == c for p in pairs) for c in train.codes},
                          "per_source_fold": {str(k): sum(p["source_fold"] == k for p in pairs) for k in range(n_folds)}}

    summary = {
        "format_version": fmt.FORMAT_VERSION, "tool": "tools/cls_v2_bundle.py build",
        "inputs": {"bundle": str(bundle.resolve()), "manifest_sha256": sha256_file(bundle / MANIFEST),
                   "train_file": str(train.path), "train_sha256": sha256_file(train.path), "train_rows": len(train.rows),
                   "folds_file": str(folds_file), "folds_sha256": sha256_file(folds_file)},
        "teachers": report["teachers"], "analysis_teacher": report["analysis_teacher"],
        "pairs_in_bundle": report["pairs"], "text": report["text"],
        "outputs": outputs, "soft_rule": soft.SOFT_RULE, "rules": list(RULES),
    }
    (out / OUT_SUMMARY).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--train-file", type=Path)
    c.add_argument("--json", type=Path)
    b = sub.add_parser("build")
    b.add_argument("--bundle", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--train-file", type=Path)
    b.add_argument("--folds", type=Path)
    args = p.parse_args(argv)
    try:
        train = Train(args.train_file)
    except (OSError, ValueError) as exc:
        print(f"training rows unreadable: {exc}", file=sys.stderr)
        return 1
    if args.cmd == "check":
        report = check_bundle(args.bundle, train)
        text = json.dumps(report, ensure_ascii=False, indent=1)
        if args.json:
            args.json.write_text(text + "\n", encoding="utf-8")
        print(text)
        print(f"CHECK {'pass' if report['ok'] else 'fail'}")
        return 0 if report["ok"] else 1
    try:
        summary = build(args.bundle, args.out, train, args.folds)
    except Refused as exc:
        if exc.report is not None:
            print(json.dumps(exc.report, ensure_ascii=False, indent=1))
        print(f"BUILD refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("BUILD done" + ("" if summary["outputs"][OUT_SOFT]["written"] else f" (no {OUT_SOFT}: "
                          f"{summary['outputs'][OUT_SOFT]['reason']})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
