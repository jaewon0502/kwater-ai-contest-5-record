"""Validity of a submission.jsonl, decided the way the organiser kit decides it.

Two entry points:

* run_kit_script()  runs the kit's own check_output.py unchanged (the authority for pass/fail;
                    it prints only counts and one example per error kind).
* validate_bytes()  a line-by-line port of the same script that also returns WHICH image_ids are
                    valid. The scorer needs that list. tests/test_kitcheck.py asserts that both
                    agree on the valid count for every fixture.

Dev-only (not shipped). Keep this file in lock-step with kit_local/kit/check_output.py.
"""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from jsonschema import Draft202012Validator

from kw.paths import KIT_CHECK_OUTPUT, KIT_SCHEMA
from kw.rt.risk import RISK_BANDS

MIB = 1024 ** 2

_validator = None


def validator():
    global _validator
    if _validator is None:
        _validator = Draft202012Validator(json.loads(KIT_SCHEMA.read_text(encoding="utf-8")))
    return _validator


def risk_problem(obj):
    """Same rule as the kit: risk.score == likelihood x severity and risk.grade matches its band."""
    for code, h in (obj.get("hazards") or {}).items():
        r = h["risk_level"]
        product = r["likelihood"]["score"] * r["severity"]["score"]
        if r["risk"]["score"] != product:
            return f"{code} risk.score 가 가능성×중대성({product})과 다름"
        grade = next(g for top, g in RISK_BANDS if product <= top)
        if r["risk"]["grade"] != grade:
            return f"{code} risk.grade 가 점수 구간({grade})과 다름"
    return None


def _unique(pairs):
    seen = {}
    for k, v in pairs:
        if k in seen:
            raise ValueError("JSON 키 중복")
        seen[k] = v
    return seen


@dataclass
class Validation:
    ids: list                                   # manifest order
    valid: dict = field(default_factory=dict)   # image_id -> parsed object (scored)
    invalid: dict = field(default_factory=dict) # image_id -> reason (counts as "no prediction")
    stray: list = field(default_factory=list)   # (line number, reason) for lines tied to no manifest id
    file_error: str = ""                        # non-empty = E06, the whole run scores 0

    @property
    def n_valid(self):
        # Counted over the manifest list like the kit ("valid += 1" per manifest entry), so a repeated
        # manifest id with a valid line counts once per entry.
        return sum(1 for image_id in self.ids if image_id in self.valid)

    @property
    def total(self):
        return len(self.ids)

    @property
    def ok(self):
        return not self.file_error and self.n_valid == self.total


def read_manifest(input_dir):
    text = (Path(input_dir) / "manifest.jsonl").read_text(encoding="utf-8")
    return [json.loads(line)["image_id"] for line in text.splitlines() if line.strip()]


def _whole_file_fails(result, message):
    """E06 before the kit prints a count: no photo is valid, every one gets `message`."""
    result.file_error = message
    result.valid, result.stray = {}, []
    result.invalid = {i: message for i in result.ids}
    return result


def validate_bytes(ids, raw):
    """Port of check_output.py from `raw = path.read_bytes()` onward."""
    result = Validation(ids=list(ids))
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return _whole_file_fails(result, "submission.jsonl 이 UTF-8 이 아닙니다")
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    wanted = set(ids)
    lines_by_id = {}
    oversize = set()
    for n, line in enumerate(raw.split(b"\n"), 1):
        line = line.rstrip(b"\r")
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
            image_id = obj.get("image_id") if isinstance(obj, dict) else None
        except (ValueError, RecursionError):
            obj, image_id = None, None
        if obj is None:
            result.stray.append((n, "JSON 으로 읽을 수 없는 줄"))
            continue
        try:
            known = image_id in wanted
        except TypeError:
            # A list or an object as image_id: the kit script dies here with a TypeError before it prints
            # "유효 결과 N/M", so there is no count and the file is not usable. (It can also die AFTER the
            # count, printing a reason that quotes a lone surrogate; the count stands then, so that line
            # is only invalid and the file keeps no file_error.)
            return _whole_file_fails(result, f"{n}행의 image_id 가 목록·객체라 운영진 스크립트가 집계 전에 멈춥니다")
        if not known:
            result.stray.append((n, "manifest 에 없는 image_id"))
            continue
        if len(line) > MIB:
            oversize.add(image_id)
            lines_by_id.setdefault(image_id, []).append(None)
            continue
        lines_by_id.setdefault(image_id, []).append(obj)
    for image_id in ids:
        got = lines_by_id.get(image_id)
        if not got:
            result.invalid[image_id] = "예측 없음(줄 없음)"
            continue
        if len(got) > 1:
            result.invalid[image_id] = "같은 image_id 가 두 번 이상(모두 무효)"
            continue
        obj = got[0]
        if obj is None:
            result.invalid[image_id] = "한 줄 1 MiB 초과"
            continue
        errs = sorted(validator().iter_errors(obj), key=lambda e: (list(e.path) != ["status"], list(e.path)))
        if errs:
            where = ".".join(str(p) for p in errs[0].absolute_path) or "줄 전체"
            result.invalid[image_id] = f"스키마 오류: {where}: {errs[0].validator}"
            continue
        problem = risk_problem(obj)
        if problem:
            result.invalid[image_id] = "위험성 수준 오류: " + problem
            continue
        result.valid[image_id] = obj
    if not result.valid:
        result.file_error = "유효한 결과가 없습니다"
    return result


def validate_output_dir(input_dir, output_dir):
    """Port of the whole script, including the E06 checks on the output folder."""
    ids = read_manifest(input_dir)
    out = Path(output_dir)
    names = sorted(os.listdir(out))

    def fail(message):
        return Validation(ids=ids, invalid={i: message for i in ids}, file_error=message)

    if "submission.jsonl" not in names:
        return fail("결과 파일 submission.jsonl 이 없습니다")
    if names != ["submission.jsonl"]:
        return fail("출력 폴더에 submission.jsonl 외 항목이 있습니다")
    path = out / "submission.jsonl"
    st = os.lstat(path)
    if not (st.st_mode & 0o170000 == 0o100000) or st.st_nlink != 1:
        return fail("submission.jsonl 이 일반 파일이 아닙니다")
    return validate_bytes(ids, path.read_bytes())


def validate_file(ids, path):
    return validate_bytes(ids, Path(path).read_bytes())


@dataclass
class KitRun:
    exit_code: int
    valid: int       # N in "유효 결과 N/M"; -1 if the line is absent (E06 before counting)
    total: int
    stdout: str

    @property
    def all_valid(self):
        return self.valid >= 0 and self.valid == self.total and self.total > 0


def run_kit_script(input_dir, output_dir, python=None):
    """Run the organiser's check_output.py unchanged and parse "유효 결과 N/M".

    Judge pass/fail by KitRun.all_valid, never by the exit code: the script exits 0 as soon as
    a single line is valid.

    When it lists the reasons, the script quotes the bad value, so its output is not always UTF-8: a lone
    surrogate written with a JSON escape (e.g. "\\udc80") comes out as a raw byte under the
    surrogateescape handler of UTF-8 mode, or stops the script after the count under a strict one.
    `-X utf8` fixes the child's stdout to UTF-8 whatever the caller's locale (-I ignores PYTHONUTF8 and
    PYTHONIOENCODING, not -X), and the output is decoded with backslashreplace so a stray byte shows
    as "\\x80" instead of raising. Neither touches the count line, which holds only Korean text and digits.
    """
    proc = subprocess.run(
        [python or sys.executable, "-I", "-X", "utf8", str(KIT_CHECK_OUTPUT), str(input_dir), str(output_dir)],
        capture_output=True, text=True, encoding="utf-8", errors="backslashreplace",
    )
    match = re.search(r"유효 결과 (\d+)/(\d+)", proc.stdout)
    valid, total = (int(match.group(1)), int(match.group(2))) if match else (-1, len(read_manifest(input_dir)))
    return KitRun(exit_code=proc.returncode, valid=valid, total=total, stdout=proc.stdout + proc.stderr)
