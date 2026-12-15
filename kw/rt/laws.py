"""Statute references (산업안전보건기준에 관한 규칙): existence check, id normalisation, per-code defaults.

Runtime module, shipped in the submission ZIP: standard library only, no network. It reads the
statute file it is given (the submission ships a copy of the organiser's laws.jsonl) and
law_defaults.json next to this file, nothing else.

Rebuild law_defaults.json from the training labels (dev machine only, reads kw.paths):
    .venv/bin/python -m kw.rt.laws --build
Check that the committed file still matches a rebuild:
    .venv/bin/python -m kw.rt.laws --check
"""

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from kw.rt.codes import ALL_CODES
from kw.rt.config import MAX_REFERENCES

DEFAULTS_PATH = Path(__file__).with_name("law_defaults.json")

# Digit counts are bounded on purpose: "OSH-99999999" must not be cut down to an id that exists,
# and neither may a citation that goes on past the number ("OSH-43-100", "OSH-1e2", "제43조의100").
_OSH_FORM = re.compile(
    r"OSH[\s_-]*([0-9]{1,4})(?:\s*[-_]\s*([0-9]{1,2}))?(?![0-9A-Za-z])(?!\s*[-_.]\s*[0-9])", re.IGNORECASE)
# The number must start the digit run ("제10043조" is not 제43조); "43조원" is an amount of money.
_ARTICLE_FORM = re.compile(
    r"제?\s*(?<![0-9])([0-9]{1,4})\s*조(?:\s*의\s*([0-9]{1,2}))?(?![0-9])(?!\s*의\s*[0-9])(?!\s*원)")
# "2인 1조", "2 인  1조", "3명 1조": a team of people, not an article.
_TEAM_FORM = re.compile(r"[0-9]+\s*(?:인|명)\s*[0-9]+\s*조")
_RECORD_FORM = re.compile(r"(?:^|:)article:([0-9]{1,4})(?:-([0-9]{1,2}))?(?=:|$)")   # laws.jsonl record id
_BARE_FORM = re.compile(r"([0-9]{1,4})(?:\s*[-_]\s*([0-9]{1,2}))?")
# "제38조" of another statute is a different article: an article number that follows a statute name
# (any "...법", "...법률", 시행령, 시행규칙) or the supplementary provisions and annexes (부칙, 별표,
# 별지), and not the rule's own name, is not ours. A bare "제43조" is taken as the rule's.
_OTHER_STATUTE = re.compile(
    r"[가-힣]*법률?(?![가-힣])|[가-힣]*법률?(?=[에의상과])|시행령|시행규칙|부칙|별표|별지"
    r"|중대재해|건설기술|건설산업|도로교통|전기사업|소방|고압가스|위험물안전")
# Words in 법 that name no statute: two syllables (방법, 공법, 기법, 용법) unless one of these,
# and anything ending in 방법 or 용법 (작업방법, 사용법, 착용법). "법" alone is the Act.
_TWO_SYLLABLE_STATUTES = ("민법", "형법", "헌법", "상법")
_METHOD_ENDINGS = ("방법", "용법")
_OWN_NAME = "기준에 관한 규칙"
_DICT_KEYS = ("id", "article", "citation", "ref", "name", "title", "text")   # never "law_id": that is the statute's id
_MAX_TEXT = 400


def _make(article, branch):
    article = int(article)
    if article <= 0:
        return None
    if branch is None:
        return f"OSH-{article}"
    if int(branch) <= 0:
        return None          # "제43조의0" is no article; it must not become 제43조
    return f"OSH-{article}-{int(branch)}"


def _order(law_id):
    """Sort key in statute order: OSH-4 < OSH-4-2 < OSH-5."""
    parts = law_id.split("-")
    return int(parts[1]), int(parts[2]) if len(parts) > 2 else 0


def _names_statute(word):
    """Does a match of _OTHER_STATUTE name another statute? "방법", "공법", "착용법" do not."""
    if not word.endswith(("법", "법률")):
        return True
    stem = word[:-1] if word.endswith("법률") else word
    if stem.endswith(_METHOD_ENDINGS):
        return False
    return len(stem) != 2 or stem in _TWO_SYLLABLE_STATUTES


def find_refs(text):
    """Every article cited in a free-text string, in order of appearance, as canonical ids."""
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKC", text[:_MAX_TEXT])
    hits = [(m.start(), _make(m.group(1), m.group(2))) for m in _OSH_FORM.finditer(text)]
    teams = [m.span() for m in _TEAM_FORM.finditer(text)]
    ours, previous = True, 0
    for m in _ARTICLE_FORM.finditer(text):
        if any(begin <= m.start(1) < end for begin, end in teams):
            continue
        # Which statute is being cited is decided by the last name written before the number;
        # "법 제38조, 제39조" keeps the statute of the first number for the second.
        context = text[previous:m.start()]
        other = max((hit.start() for hit in _OTHER_STATUTE.finditer(context) if _names_statute(hit.group(0))),
                    default=-1)
        own = context.rfind(_OWN_NAME)
        if other >= 0 or own >= 0:
            ours = own > other
        if ours:
            hits.append((m.start(), _make(m.group(1), m.group(2))))
        previous = m.end()
    found = []
    for _, law_id in sorted(hits, key=lambda hit: hit[0]):
        if law_id and law_id not in found:
            found.append(law_id)
    return found


def normalise_ref(value):
    """Canonical id ("OSH-43", "OSH-4-2") for one reference in any accepted form, else None.

    Accepts "OSH-43", "osh 43", "제43조", "제4조의2", "산업안전보건기준에 관한 규칙 제43조(...)",
    "273603:article:4-2:p:1", "43", 43, {"kind": "law", "id": "OSH-43"} and a laws.jsonl record
    ({"article": "제43조", ...}). It does not say whether the article exists: see LawIndex.exists().
    """
    if isinstance(value, dict):
        kind = value.get("kind")
        if isinstance(kind, str) and kind.strip().lower() not in ("", "law"):
            return None      # case / catalog ids cannot be verified against anything we ship
        for key in _DICT_KEYS:
            inner = value.get(key)
            if isinstance(inner, (str, int)) and not isinstance(inner, bool):
                law_id = normalise_ref(inner)
                if law_id:
                    return law_id
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return _make(value, None) if 0 < value < 10000 else None
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value[:_MAX_TEXT]).strip()
    record = _RECORD_FORM.search(text)
    if record:
        return _make(record.group(1), record.group(2))
    found = find_refs(text)
    if found:
        return found[0]
    bare = _BARE_FORM.fullmatch(text)
    return _make(bare.group(1), bare.group(2)) if bare else None


def _read_statutes(path):
    """Active articles of the statute file as {id: title}, plus the version fields of the file."""
    articles, meta = {}, {}
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    for line in text.split("\n"):      # not splitlines(): a JSON string may hold U+2028 or U+0085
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
            continue         # deleted or moved articles must not be cited
        law_id = normalise_ref(record.get("article")) or normalise_ref(record.get("id"))
        if not law_id:
            continue
        title = record.get("title")
        articles.setdefault(law_id, title if isinstance(title, str) else "")
        if not meta:
            meta = {key: record.get(key) for key in ("law_name", "law_version_id", "effective_date")}
    return articles, meta


def _read_defaults(path):
    """law_defaults.json as ({code: [id, ...]}, {id: title}); empty on any problem."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        defaults, titles = {}, {}
        for code, rows in data["codes"].items():
            ids = []
            for row in rows:
                law_id = normalise_ref(row.get("id"))
                if law_id and law_id == row.get("id") and law_id not in ids:
                    ids.append(law_id)
                    titles[law_id] = row.get("title") if isinstance(row.get("title"), str) else ""
            defaults[code] = ids
        return defaults, titles
    except Exception:        # a broken defaults file must not stop the run: references are optional
        return {}, {}


class LawIndex:
    """Which articles exist, and which ones to cite for a hazard code when the model cites none."""

    def __init__(self, articles, defaults, source, error="", meta=None):
        self._articles = dict(articles)      # id -> title, active articles only
        self._defaults = dict(defaults)      # code -> ids, most cited first
        self.source = source                 # "file" (statute file read) or "packaged" (see load)
        self.error = error                   # why the statute file was not used; "" when it was
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path=None, defaults_path=None):
        """Read the statute file. Never raises.

        If the file is missing or unreadable, fall back to the ids listed in law_defaults.json:
        each of them was checked against the statute file when the defaults were built, so the
        default references stay available and nothing unverified can be cited. `source` and
        `error` tell the caller which case happened.
        """
        defaults, titles = _read_defaults(defaults_path or DEFAULTS_PATH)
        if path is None:
            return cls(titles, defaults, "packaged", "no statute file given")
        try:
            articles, meta = _read_statutes(path)
        except Exception as exc:
            return cls(titles, defaults, "packaged", type(exc).__name__)
        if not articles:
            return cls(titles, defaults, "packaged", "no active article in the statute file")
        return cls(articles, defaults, "file", "", meta)

    @classmethod
    def packaged(cls):
        """Index built from law_defaults.json alone (used when no statute file is passed)."""
        return cls.load(None)

    def __len__(self):
        return len(self._articles)

    def ids(self):
        return sorted(self._articles, key=_order)

    def exists(self, law_id):
        """True only for the canonical id of an article that is in force ("OSH-43", "OSH-4-2")."""
        return isinstance(law_id, str) and law_id in self._articles

    def title(self, law_id):
        return self._articles.get(law_id) if isinstance(law_id, str) else None

    def normalise(self, value):
        return normalise_ref(value)

    def find_all(self, text):
        return find_refs(text)

    def default_refs(self, code, k):
        """Up to k (at most 3) ids for a code: the articles the training labels cite most, existing ones only."""
        try:
            k = 0 if isinstance(k, bool) else int(k)
        except (TypeError, ValueError):
            k = 0
        k = max(0, min(MAX_REFERENCES, k))
        if not isinstance(code, str):
            return []
        return [law_id for law_id in self._defaults.get(code, ()) if law_id in self._articles][:k]


# ----------------------------------------------------------------------------------------------
# Builder (dev machine only). Not used at inference time.

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_defaults(train_path, laws_path):
    """Per code, the existing articles cited in the training labels, most cited first."""
    index = LawIndex.load(laws_path)
    if index.source != "file":
        raise ValueError(f"법령 파일을 읽지 못했습니다: {index.error}")
    counts = {code: {} for code in ALL_CODES}
    absent = {}
    n_photos = n_items = 0
    for line in Path(train_path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        n_photos += 1
        for code, item in json.loads(line)["target"]["hazards"].items():
            n_items += 1
            cited = []
            for ref in item.get("references") or []:
                law_id = normalise_ref(ref)
                if law_id and law_id not in cited:
                    cited.append(law_id)        # one vote per hazard item
            for law_id in cited:
                bucket = counts[code] if index.exists(law_id) else absent
                bucket[law_id] = bucket.get(law_id, 0) + 1
    codes = {}
    for code in ALL_CODES:
        ranked = sorted(counts[code].items(), key=lambda kv: (-kv[1], _order(kv[0])))   # ties: statute order
        codes[code] = [{"id": law_id, "count": n, "title": index.title(law_id)} for law_id, n in ranked]
    return {
        "version": 1,
        "rule": "per hazard code: articles cited in the training labels that exist (active) in the statute "
                "file, most cited first, ties in statute order; one vote per hazard item",
        "source": {
            "labels": Path(train_path).name,
            "labels_sha256": _sha256(train_path),
            "n_photos": n_photos,
            "n_hazard_items": n_items,
            "statutes": Path(laws_path).name,
            "statutes_sha256": _sha256(laws_path),
            "law_name": index.meta.get("law_name"),
            "law_version_id": index.meta.get("law_version_id"),
            "effective_date": index.meta.get("effective_date"),
            "n_active_articles": len(index),
        },
        "cited_but_not_in_statute_file": {law_id: absent[law_id] for law_id in sorted(absent, key=_order)},
        "codes": codes,
    }


def render_defaults(train_path, laws_path):
    """Exact text of law_defaults.json (stable key order, no timestamps: a rebuild is byte-identical)."""
    return json.dumps(build_defaults(train_path, laws_path), ensure_ascii=False, indent=2) + "\n"


def _dev_paths():
    # kw.paths is dev-only and is not shipped; imported here so the runtime import graph stays clean.
    from kw import paths
    return paths.TRAIN_JSONL, paths.LAWS_JSONL


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="코드별 기본 법령 출처(law_defaults.json) 생성·점검")
    parser.add_argument("--build", action="store_true", help="law_defaults.json 을 다시 만든다")
    parser.add_argument("--check", action="store_true", help="저장된 파일이 다시 만든 결과와 같은지 확인한다")
    parser.add_argument("--train", type=Path, help="train.jsonl 경로 (기본: kw.paths.TRAIN_JSONL)")
    parser.add_argument("--laws", type=Path, help="laws.jsonl 경로 (기본: kw.paths.LAWS_JSONL)")
    parser.add_argument("--out", type=Path, default=DEFAULTS_PATH)
    args = parser.parse_args(argv)
    if not (args.build or args.check):
        parser.error("--build 또는 --check 중 하나를 고르세요")
    if args.train is None or args.laws is None:
        train_default, laws_default = _dev_paths()
        args.train, args.laws = args.train or train_default, args.laws or laws_default
    text = render_defaults(args.train, args.laws)
    data = json.loads(text)
    if args.check:
        same = args.out.is_file() and args.out.read_text(encoding="utf-8") == text
        print("law_defaults.json: " + ("다시 만든 결과와 같습니다" if same else "다시 만든 결과와 다릅니다 (--build 필요)"))
        return 0 if same else 1
    args.out.write_text(text, encoding="utf-8")
    print(f"저장: {args.out.name} · 조문 {data['source']['n_active_articles']}개 중 인용된 조문만 기록")
    for code in ALL_CODES:
        top = ", ".join(f"{row['id']}({row['count']})" for row in data["codes"][code][:3]) or "인용 없음"
        print(f"  {code}: {top}")
    if data["cited_but_not_in_statute_file"]:
        print(f"  법령 파일에 없는 인용(제외함): {data['cited_but_not_in_statute_file']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
