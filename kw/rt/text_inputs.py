"""Which article and which requirement the text pass (LoRA_text) reads for one hazard item.

Owned by the big-model session (A); the training session (C) copies this file unchanged after a sha256 check, so
training rows and the runtime pick the same inputs. The chat text itself is built by kw/cls_v2_format.py
text_pass_user_text (format cls_v2-2), which also cuts law_text to 600 and requirement to 300 characters.

Rule (agreed 11/30 night, planner relay of session C's answer):
  * The case is caselib2's: textmode.choose_case(casebook v2, code, evidence), the first case of the code (casebook
    order) whose keyword match holds on the item's evidence. An evidence equal to one of the runner's generic
    sentences (postprocess.GENERIC_EVIDENCE, the `generic` argument) chooses no case, as in caselib2.
  * A chosen case with a text ("case"): article = the case's first article; requirement = the "measure" of every
    clause of the case, in file order, joined with one space.
  * A chosen "keep" case, no matching case, a generic evidence, or a case whose first article is not in the statute
    file: article = LawIndex.default_refs(code, 1)[0] (the article the training labels cite most for the code);
    requirement = "" (no requirement line).
  * citation = the statute name of the article's record ("산업안전보건기준에 관한 규칙"); law_text = the article's whole
    "text" field in laws.jsonl (it starts with "제N조(제목)").
  * None when no article can be given (no default for the code, or its text is missing) and for a code outside
    MAJOR_CODES (cls_v2_format.text_pass_user_text takes major codes only): the item gets no text pass.
  * `generic` has no default on purpose: training (the CLI) and the runtime must pass the same sentences.

    python -m kw.rt.text_inputs --oof oof_evidence.jsonl --casebook caselib.json --laws laws.jsonl --out refs.jsonl

reads {"sample_id", "code", "evidence", ...} lines and writes one {"sample_id", "code", "citation", "law_text",
"requirement", "case_id", "article_id", "source"} line per item that gets inputs (tools/text_build.py --refs), and
prints counts only (no text).

Inference-safe: standard library and kw.rt only. Shipped inside the submission ZIP.
"""
import argparse
import json
import sys
from pathlib import Path

from kw.rt import textmode
from kw.rt.codes import MAJOR_CODES
from kw.rt.laws import LawIndex, normalise_ref

SOURCES = ("case", "keep", "no_case", "generic", "case_article_missing")


def read_articles(path):
    """Active articles of laws.jsonl as {id: {"law_name", "title", "text"}}, read as kw.rt.laws._read_statutes reads
    the file (ids "OSH-86", "OSH-4-2"; undecodable bytes replaced; lines that are not JSON skipped; the first record
    of an id wins). An article whose record has no text or no statute name keeps "" there and is never selected.
    Raises OSError when the file cannot be read."""
    articles = {}
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    for line in text.split("\n"):          # not splitlines(): a JSON string may hold U+2028 or U+0085
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("record_type") != "article":
            continue
        if record.get("status") not in (None, "active"):
            continue
        law_id = normalise_ref(record.get("article")) or normalise_ref(record.get("id"))
        if not law_id or law_id in articles:
            continue
        body, name, title = record.get("text"), record.get("law_name"), record.get("title")
        articles[law_id] = {"law_name": name.strip() if isinstance(name, str) else "",
                            "title": title if isinstance(title, str) else "",
                            "text": body if isinstance(body, str) and body.strip() else ""}
    return articles


def case_requirements(source):
    """{case id: requirement} of a casebook v2 (path or parsed object): each text case's clause measures, in file
    order, joined with one space ("" when it has none). ValueError for a clause list that is not a list of objects
    with a non-empty string "measure"."""
    if isinstance(source, dict):
        data = source
    else:
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
    out = {}
    for case in data.get("cases") or ():
        if not isinstance(case, dict) or case.get("action") == "keep":
            continue
        clauses = case.get("clauses") or []
        if not isinstance(clauses, list) or not all(
                isinstance(c, dict) and isinstance(c.get("measure"), str) and c["measure"].strip() for c in clauses):
            raise ValueError(f"casebook case {case.get('id')!r}: clauses must be objects with a non-empty measure")
        out[case.get("id")] = " ".join(c["measure"].strip() for c in clauses)
    return out


class TextSources:
    """What select_text_inputs reads: the casebook v2 (loaded as caselib2 loads it), its requirements, the active
    articles with their text, and the law index for the default article."""

    def __init__(self, book, requirements, articles, index):
        self.book, self.requirements, self.articles, self.index = book, dict(requirements), dict(articles), index

    @classmethod
    def load(cls, casebook_path, laws_path, defaults_path=None):
        data = json.loads(Path(casebook_path).read_text(encoding="utf-8"))
        book = textmode.load_casebook_for(textmode.CASELIB2, data)
        index = LawIndex.load(laws_path, defaults_path)
        if index.source != "file":
            raise ValueError(f"statute file not read: {index.error}")
        return cls(book, case_requirements(data), read_articles(laws_path), index)


def _inputs(sources, article_id, case_id, requirement, source):
    article = sources.articles[article_id]
    return {"case_id": case_id, "article_id": article_id, "citation": article["law_name"],
            "law_text": article["text"], "requirement": requirement, "source": source}


def _usable(sources, article_id):
    article = sources.articles.get(article_id)
    return bool(article and article["text"] and article["law_name"])


def select_text_inputs(code, evidence, sources, *, generic):
    """{"case_id", "article_id", "citation", "law_text", "requirement", "source"} for one hazard item, or None when
    no article can be given or the code is not a major code. `generic`: the runner's generic evidence sentences
    (tuple(postprocess.GENERIC_EVIDENCE.values())); required, so a caller cannot silently leave them out."""
    if code not in MAJOR_CODES:
        return None
    case, source = None, "no_case"
    if isinstance(evidence, str) and evidence in frozenset(g for g in generic if isinstance(g, str)):
        source = "generic"
    else:
        case = textmode.choose_case(sources.book, code, evidence)
        if case is not None and case["keep"]:
            source = "keep"
        elif case is not None:
            first = case["articles"][0]
            if _usable(sources, first):
                return _inputs(sources, first, case["id"], sources.requirements.get(case["id"], ""), "case")
            source = "case_article_missing"
    defaults = [a for a in sources.index.default_refs(code, 1) if _usable(sources, a)]
    if not defaults:
        return None
    return _inputs(sources, defaults[0], None if case is None else case["id"], "", source)


def build_refs(rows, sources, generic):
    """refs lines for tools/text_build.py --refs, and counts by source (plus "no_inputs" and "rows")."""
    out, counts = [], {"rows": 0, "no_inputs": 0, **{s: 0 for s in SOURCES}}
    for row in rows:
        counts["rows"] += 1
        picked = select_text_inputs(row.get("code"), row.get("evidence"), sources, generic=generic)
        if picked is None:
            counts["no_inputs"] += 1
            continue
        counts[picked["source"]] += 1
        out.append({"sample_id": row.get("sample_id"), "code": row.get("code"), **picked})
    return out, counts


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--oof", type=Path, required=True, help="JSONL with sample_id, code, evidence")
    p.add_argument("--casebook", type=Path, required=True, help="casebook v2 (the shipped caselib.json)")
    p.add_argument("--laws", type=Path, required=True, help="laws.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--law-defaults", type=Path, help="default: kw/rt/law_defaults.json (the shipped one)")
    a = p.parse_args(argv)
    from kw.rt.postprocess import GENERIC_EVIDENCE
    if a.law_defaults is not None and not a.law_defaults.is_file():
        p.error(f"--law-defaults {a.law_defaults} is not a file")       # LawIndex would read it as empty
    sources = TextSources.load(a.casebook, a.laws, a.law_defaults)
    rows = [json.loads(x) for x in a.oof.read_text(encoding="utf-8").split("\n") if x.strip()]
    refs, counts = build_refs(rows, sources, tuple(GENERIC_EVIDENCE.values()))
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in refs), encoding="utf-8")
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
