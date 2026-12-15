"""Pre-submission gate: is every photo in the manifest answered by a line the scoring server accepts?

    .venv/bin/python -m kw.formatcheck --input-dir IN --output-dir OUT [--codes major|all] [--laws PATH] [--json REPORT.json]

Exit code 0 only when the organiser's check prints "유효 결과 N/N" with N = manifest size AND there is
no extra error. 1 = the output must not be submitted. 2 = the check itself could not run.

Where the verdict comes from
    The organiser's kit/check_output.py and prediction.schema.json, run unchanged through
    kw.kitcheck.run_kit_script. The verdict is read from the line "유효 결과 N/M", never from the exit
    code: that script exits 0 as soon as ONE line is valid, while every other photo scores 0.
    The per-photo reasons come from kw.kitcheck.validate_output_dir (a port of the same script).

What this module adds (only what the kit does not look at)
    extra errors (fail the gate)
        unknown_law        a law reference whose id is not an article of the provided statute file
        inactive_law       a law reference to an article that is deleted or moved (kw.rt.laws never
                           cites one, so such a line comes from a broken pipeline)
        code_not_allowed   a hazard code outside the allowed list (major = 8 codes, all = 11)
        kit_port_mismatch  the kit and its port disagree on the counts, so the reasons cannot be trusted
        kit_no_verdict     the kit ended without a "유효 결과" line although the folder looked fine
    warnings (never fail the gate)
        bom, crlf, stray_line, non_law_reference (kind case/catalog never occurs in the training labels),
        duplicate_reference, text_at_cap (a text cut at the limit usually ends mid-sentence),
        evidence_equals_prevention, broken_char, non_integer_score (the kit accepts "score": 2.0),
        law_file_unparsed, duplicate_manifest_id (the kit counts a repeated id once per manifest entry)
    These checks read only lines the kit accepts; a line the kit rejects is already a failure.
    The port's valid count is taken per manifest entry, as the kit counts it.

How text length is counted
    The schema's maxLength (240 for evidence and scene_evidence, 480 for prevention) is evaluated by
    python-jsonschema as len(str), i.e. the number of Unicode code points after JSON decoding. It is
    not bytes, not UTF-16 units and not what a reader sees as one character:
      * an astral-plane character (an emoji, U+1F600) counts 1, also when written as a \\ud83d\\ude00 pair;
      * a combining mark counts 1 on top of its base, so a decomposed (NFD) Hangul syllable counts
        2 or 3 where the composed (NFC) one counts 1.
    tests/test_formatcheck.py checks both against the kit script.

Statute ids
    One id per article of 「산업안전보건기준에 관한 규칙」 in laws.jsonl: "제43조" -> OSH-43,
    "제4조의2" -> OSH-4-2. The article grammar is the baseline's (scripts/rag.py _ARTICLE, a superset of
    osh() in its main.py), the id format is osh()'s. The provided file gives 690 ids: 669 active,
    18 deleted, 3 moved.

Dev-only (not shipped). Never writes into the output directory.
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from kw import kitcheck
from kw.paths import KIT_SCHEMA, LAWS_JSONL
from kw.rt.codes import ALL_CODES, MAJOR_CODES

CODE_SETS = {"major": MAJOR_CODES, "all": ALL_CODES}
BOM = b"\xef\xbb\xbf"

# Article grammar of the baseline's scripts/rag.py: 제43조, 43, 제4조의2, 4의2, 4-2.
_ARTICLE = re.compile(r"(?:제)?0*(\d+)(?:(?:조(?:의|-)?|의|-)(\d+))?(?:조)?")


def osh_id(article):
    """'제4조의2' -> 'OSH-4-2'. None when the value is not an article number."""
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(article if article is not None else "")))
    match = _ARTICLE.fullmatch(text)
    if not match:
        return None
    return f"OSH-{int(match.group(1))}" + (f"-{int(match.group(2))}" if match.group(2) else "")


def load_law_status(path=None):
    """Read the statute file -> ({OSH id: status of that article}, number of unreadable article values).

    The status is taken from the article-level record ("active", "deleted", "moved"). Paragraph, item
    and subitem records only fill in an article that has no record of its own.
    """
    article_level, lower_level, unparsed = {}, {}, 0
    for n, line in enumerate(Path(path or LAWS_JSONL).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"법령 파일 {n}행이 JSON 객체가 아닙니다: {path or LAWS_JSONL}")
        article = row.get("article")
        if article is None or not str(article).strip():   # supplements, annexes and forms carry no article
            continue
        law_id = osh_id(article)
        if law_id is None:
            unparsed += 1
            continue
        target = article_level if row.get("record_type") == "article" else lower_level
        if target.get(law_id) != "active":
            target[law_id] = str(row.get("status") or "unknown")
    status = {**lower_level, **article_level}
    if not status:
        # An empty set would turn every reference into an error; that is a broken tool, not a broken output.
        raise ValueError(f"법령 파일에서 조문을 하나도 읽지 못했습니다: {path or LAWS_JSONL}")
    return status, unparsed


def text_caps():
    """(evidence cap, prevention cap) read from the kit schema, the authority for both."""
    defs = json.loads(KIT_SCHEMA.read_text(encoding="utf-8"))["$defs"]
    return defs["evidence"]["maxLength"], defs["prevention"]["maxLength"]


@dataclass(frozen=True)
class Issue:
    kind: str        # machine-readable name, listed in the module docstring
    image_id: str    # "" for an issue about the file as a whole
    where: str       # e.g. "hazards.slip_trip.references[0]" or "3행"; "" when not applicable
    message: str     # Korean, for the participant

    def __str__(self):
        head = " ".join(part for part in (self.image_id, self.where) if part)
        return f"[{self.kind}] {head + ': ' if head else ''}{self.message}"


@dataclass
class Report:
    input_dir: str
    output_dir: str
    codes: str
    n_manifest: int
    n_law_ids: int
    kit: kitcheck.KitRun                           # the organiser script's run: valid, total, exit_code, stdout
    reasons: dict = field(default_factory=dict)    # image_id -> why its line does not count (manifest order)
    stray: list = field(default_factory=list)      # (line number, reason) for lines tied to no manifest id
    file_error: str = ""                           # non-empty = E06, the whole run scores 0
    port_valid: int = 0                            # valid count according to the port
    extra_errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return self.kit.all_valid and self.kit.total == self.n_manifest and not self.extra_errors

    def to_dict(self):
        return {
            "ok": self.ok,
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "codes": self.codes,
            "allowed_codes": list(CODE_SETS[self.codes]),
            "n_manifest": self.n_manifest,
            "n_law_ids": self.n_law_ids,
            "kit": {"valid": self.kit.valid, "total": self.kit.total, "all_valid": self.kit.all_valid,
                    "exit_code": self.kit.exit_code, "stdout": self.kit.stdout},
            "port": {"valid": self.port_valid, "file_error": self.file_error,
                     "stray": [{"line": n, "reason": reason} for n, reason in self.stray]},
            "reasons": dict(self.reasons),
            "extra_errors": [asdict(issue) for issue in self.extra_errors],
            "warnings": [asdict(issue) for issue in self.warnings],
        }


def content_issues(obj, allowed, law_status, evidence_cap, prevention_cap):
    """Checks the kit does not make, on one line the kit accepts. Returns (errors, warnings)."""
    image_id = obj["image_id"]
    errors, warnings = [], []

    def check_text(where, value, cap):
        if len(value) == cap:
            warnings.append(Issue("text_at_cap", image_id, where, f"정확히 상한 {cap}자입니다. 잘린 문장인지 확인하세요"))
        if "\ufffd" in value or any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
            warnings.append(Issue("broken_char", image_id, where, "깨진 글자(U+FFFD 또는 짝 없는 서로게이트)가 있습니다"))

    if "scene_evidence" in obj:
        check_text("scene_evidence", obj["scene_evidence"], evidence_cap)
    for code, item in obj["hazards"].items():
        base = f"hazards.{code}"
        if code not in allowed:
            errors.append(Issue("code_not_allowed", image_id, base, f"허용 목록({len(allowed)}종)에 없는 위험 유형 코드 {code}"))
        check_text(base + ".evidence", item["evidence"], evidence_cap)
        check_text(base + ".prevention", item["prevention"], prevention_cap)
        if item["evidence"].strip() == item["prevention"].strip():
            warnings.append(Issue("evidence_equals_prevention", image_id, base, "evidence 와 prevention 이 같은 문장입니다"))
        for part in ("likelihood", "severity", "risk"):
            # JSON Schema treats 2.0 as the integer 2, so the kit lets it through; the rules show integers.
            if type(item["risk_level"][part]["score"]) is not int:
                warnings.append(Issue("non_integer_score", image_id, f"{base}.risk_level.{part}.score", "점수가 정수 표기가 아닙니다(예: 2.0). 정수로 쓰세요"))
        seen = set()
        for n, ref in enumerate(item.get("references", [])):
            where = f"{base}.references[{n}]"
            kind, ref_id = ref["kind"], ref["id"]
            if (kind, ref_id) in seen:
                warnings.append(Issue("duplicate_reference", image_id, where, f"같은 출처가 한 위험 항목에 두 번 있습니다: {kind} {ref_id}"))
            seen.add((kind, ref_id))
            if kind != "law":
                warnings.append(Issue("non_law_reference", image_id, where, f"kind={kind} 은 학습 라벨에 한 번도 없는 출처 종류입니다: {ref_id}"))
            elif ref_id not in law_status:
                errors.append(Issue("unknown_law", image_id, where, f"법령 파일에 없는 조문 id {ref_id}"))
            elif law_status[ref_id] != "active":
                errors.append(Issue("inactive_law", image_id, where, f"{ref_id} 는 현행 조문이 아닙니다(상태 {law_status[ref_id]})"))
    return errors, warnings


def check(input_dir, output_dir, codes="major", laws_path=None):
    """Run the kit script and the extra checks on one output directory. Returns a Report; see Report.ok."""
    if codes not in CODE_SETS:
        raise ValueError(f"codes must be one of {sorted(CODE_SETS)}, got {codes!r}")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    ids = kitcheck.read_manifest(input_dir)
    law_status, unparsed = load_law_status(laws_path)
    evidence_cap, prevention_cap = text_caps()

    kit = kitcheck.run_kit_script(input_dir, output_dir)
    try:
        port = kitcheck.validate_output_dir(input_dir, output_dir)
    except OSError as exc:   # e.g. the output directory does not exist; the kit script has failed the same way
        message = f"출력 폴더를 읽을 수 없습니다 ({exc.__class__.__name__})"
        port = kitcheck.Validation(ids=ids, invalid={i: message for i in ids}, file_error=message)

    # The kit counts valid lines per manifest entry, so an id listed twice with a valid line counts twice.
    port_valid = sum(1 for image_id in port.ids if image_id in port.valid)
    report = Report(input_dir=str(input_dir), output_dir=str(output_dir), codes=codes, n_manifest=len(ids),
                    n_law_ids=len(law_status), kit=kit,
                    reasons={i: port.invalid[i] for i in dict.fromkeys(ids) if i in port.invalid},
                    stray=list(port.stray), file_error=port.file_error, port_valid=port_valid)
    errors, warnings = report.extra_errors, report.warnings

    # The kit gives the verdict and the port gives the reasons, so the two must tell the same story.
    if kit.valid < 0:
        if not port.file_error:
            errors.append(Issue("kit_no_verdict", "", "", f"키트가 '유효 결과 N/M' 줄 없이 끝났습니다(종료 코드 {kit.exit_code}). 아래 키트 출력을 확인하세요"))
    elif (kit.valid, kit.total) != (port_valid, port.total):
        errors.append(Issue("kit_port_mismatch", "", "", f"키트는 {kit.valid}/{kit.total}, 포팅본은 {port_valid}/{port.total} 로 셉니다. 사진별 사유를 믿을 수 없습니다"))

    repeated = len(ids) - len(set(ids))
    if repeated:
        warnings.append(Issue("duplicate_manifest_id", "", "", f"manifest 에 같은 image_id 가 {repeated}번 더 나옵니다. 키트는 그 줄을 manifest 항목마다 셉니다"))
    if unparsed:
        warnings.append(Issue("law_file_unparsed", "", "", f"법령 파일에서 조번호를 읽지 못한 레코드 {unparsed}건"))
    path = output_dir / "submission.jsonl"
    try:
        raw = path.read_bytes() if path.is_file() and not path.is_symlink() else b""
    except OSError:
        raw = b""
    if raw.startswith(BOM):
        warnings.append(Issue("bom", "", "", "파일이 BOM 으로 시작합니다. 키트는 떼고 읽지만 규정은 BOM 없는 UTF-8 입니다"))
    crlf = sum(1 for line in raw.split(b"\n") if line.endswith(b"\r"))
    if crlf:
        warnings.append(Issue("crlf", "", "", f"CR LF 로 끝나는 줄 {crlf}개. 줄바꿈은 LF 하나로 쓰세요"))
    for n, reason in port.stray:
        warnings.append(Issue("stray_line", "", f"{n}행", f"어느 사진에도 속하지 않는 줄: {reason}"))

    allowed = CODE_SETS[codes]
    for image_id in dict.fromkeys(ids):
        obj = port.valid.get(image_id)
        if obj is None:
            continue
        line_errors, line_warnings = content_issues(obj, allowed, law_status, evidence_cap, prevention_cap)
        errors.extend(line_errors)
        warnings.extend(line_warnings)
    return report


def render(report, limit=20):
    """The report as Korean text for the terminal. Long lists are cut at `limit`; --json keeps everything."""
    kit = report.kit
    out = [f"형식 점검: 입력 {report.input_dir} · 출력 {report.output_dir}",
           f"  manifest {report.n_manifest}장 · 허용 코드 {report.codes}({len(CODE_SETS[report.codes])}종) · 법령 조문 id {report.n_law_ids}개"]
    if kit.valid >= 0:
        out.append(f"키트 판정: 유효 결과 {kit.valid}/{kit.total} (키트 종료 코드 {kit.exit_code}, 판정에는 쓰지 않음)")
    else:
        out.append(f"키트 판정: '유효 결과' 줄 없음 (키트 종료 코드 {kit.exit_code})")
    out.extend("  | " + line for line in kit.stdout.splitlines())

    def section(title, rows):
        if not rows:
            return
        out.append(f"{title} {len(rows)}건")
        out.extend(f"  - {row}" for row in rows[:limit])
        if len(rows) > limit:
            out.append(f"  ... 외 {len(rows) - limit}건 (--json 으로 전체 확인)")

    if report.file_error:
        out.append(f"E06 (실행 전체 0점): {report.file_error}")
    # When the folder itself is refused every photo carries that same message; do not repeat it per photo.
    section("무효 사진", [f"{image_id}: {reason}" for image_id, reason in report.reasons.items() if reason != report.file_error])
    section("추가 오류", [str(issue) for issue in report.extra_errors])
    section("경고", [str(issue) for issue in report.warnings])
    if report.ok:
        out.append(f"판정: 통과 (유효 결과 {kit.valid}/{kit.total}, 추가 오류 0건, 경고 {len(report.warnings)}건)")
    else:
        why = []
        if not (kit.all_valid and kit.total == report.n_manifest):
            why.append(f"키트 기준 유효 줄이 manifest {report.n_manifest}장 전부가 아님")
        if report.extra_errors:
            why.append(f"추가 오류 {len(report.extra_errors)}건")
        out.append("판정: 불합격, 제출 금지 (" + ", ".join(why) + ")")
    return "\n".join(out)


def _printable(text):
    """A reason may quote a key from a broken line; a lone surrogate there must not crash the report."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _inside(path, folder):
    """Is `path` inside `folder`? Compared by spelling and by the folders' identity on disk, so a
    case-insensitive volume (out/ and OUT/ are one folder) or a symlinked parent cannot slip through."""
    path, folder = Path(path), Path(folder)
    if folder.resolve() == path.resolve() or folder.resolve() in path.resolve().parents:
        return True
    try:
        target = os.stat(folder)
    except OSError:
        return False
    absolute = Path(os.path.abspath(path))
    for parent in (absolute, *absolute.parents):
        try:
            if os.path.samestat(os.stat(parent), target):
                return True
        except OSError:
            continue                               # a parent that does not exist yet
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kw.formatcheck", description="제출 전 출력 형식 점검")
    parser.add_argument("--input-dir", type=Path, required=True, help="manifest.jsonl 이 있는 입력 폴더")
    parser.add_argument("--output-dir", type=Path, required=True, help="submission.jsonl 이 있는 출력 폴더")
    parser.add_argument("--codes", choices=sorted(CODE_SETS), default="major", help="허용할 위험 유형 코드 (기본 major 8종)")
    parser.add_argument("--laws", type=Path, default=None, help="법령 파일 (기본 kw.paths.LAWS_JSONL)")
    parser.add_argument("--json", type=Path, default=None, help="점검 결과를 JSON 으로 저장할 경로 (출력 폴더 밖)")
    args = parser.parse_args(argv)

    if args.json is not None and _inside(args.json, args.output_dir):
        # A second file in the output directory is E06 by itself.
        print(f"오류: --json 경로가 출력 폴더 안입니다. 다른 곳을 지정하세요: {args.json}", file=sys.stderr)
        return 2
    try:
        report = check(args.input_dir, args.output_dir, codes=args.codes, laws_path=args.laws)
    except Exception as exc:   # no manifest or statute file, unreadable JSON, a line that is not an object
        print(f"오류: 점검을 실행하지 못했습니다: {exc!r}", file=sys.stderr)
        return 2
    print(_printable(render(report)))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n"
        args.json.write_bytes(_printable(text).encode("utf-8"))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
