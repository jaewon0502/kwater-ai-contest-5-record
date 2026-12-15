"""Turn raw model output into submission.jsonl lines that always pass the organiser's format check.

Runtime module, shipped in the submission ZIP: standard library plus jsonschema (self-check only,
optional), no network, reads only the JSON files next to this file.

A format violation scores the photo 0 and F1 needs only the hazard code. So: keep every hazard whose
code is usable, repair or replace everything else, and never drop a line.

Answer format v1h (CONTRACTS C9) puts one "<code>: Y" or "<code>: N" line per active code before
the JSON object. When that header is complete it decides the code set: a Y code keeps the sentences
the JSON gives for it or gets the generic ones, and JSON items of N codes are dropped. The caller
can decide the code set itself (codes_override / codes_by_id, e.g. thresholds on the header
probabilities); it is applied the same way. Without either, the JSON alone decides, as before.

Post-process a file of raw outputs (one JSON object per line: {"image_id": ..., "raw": text or object}):
    .venv/bin/python -m kw.rt.postprocess --input-dir DIR --raw raw.jsonl --output-dir OUT --laws laws.jsonl
Rebuild hazard_defaults.json from the training labels (dev machine only, reads kw.paths):
    .venv/bin/python -m kw.rt.postprocess --build-defaults
"""

import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from itertools import islice
from pathlib import Path

from kw.rt.codes import ALL_CODES, BASELINE_ALIASES, RARE_CODES, active_codes, canonical
from kw.rt.config import EVIDENCE_MAX, MAX_HAZARDS, MAX_REFERENCES, PREVENTION_MAX, RuntimeConfig
from kw.rt.laws import LawIndex, find_refs, normalise_ref
from kw.rt.risk import LIKELIHOOD_GRADES, SEVERITY_GRADES, build_risk_level, coerce_score

SCHEMA_VERSION = "1.0"
MIB = 1024 ** 2
SCHEMA_PATH = Path(__file__).with_name("prediction.schema.json")            # copy of the kit schema
HAZARD_DEFAULTS_PATH = Path(__file__).with_name("hazard_defaults.json")

FALLBACK_SCENE = "사진에서 확인되는 범위에서는 뚜렷한 위험요인이 보이지 않는다."

# Used only when the model gave a usable code but no usable sentence for it.
GENERIC_EVIDENCE = {
    "fall_height": "높이차가 있는 작업 위치나 개구부 주변에서 추락할 수 있는 상태가 확인된다.",
    "slip_trip": "바닥의 자재·케이블·물기 등으로 미끄러지거나 걸려 넘어질 수 있는 상태가 확인된다.",
    "caught_in_machine": "기계·설비의 구동부나 회전체에 신체가 끼이거나 말려들 수 있는 상태가 확인된다.",
    "struck_by_lifting": "인양물이나 적재물, 상부 자재가 떨어지거나 날아와 맞을 수 있는 상태가 확인된다.",
    "electrical_energy": "전선이나 전기설비의 충전부에 접촉해 감전될 수 있는 상태가 확인된다.",
    "drowning_inundation": "수면이나 침수 구역 가까이에서 물에 빠질 수 있는 상태가 확인된다.",
    "fire_explosion": "불티·고온부와 가연물 또는 압력 설비로 화재나 폭발이 일어날 수 있는 상태가 확인된다.",
    "confined_space": "환기가 충분하지 않은 밀폐공간에 작업자가 들어가 있거나 들어갈 수 있는 상태가 확인된다.",
    "chemical_exposure": "분진이나 유해물질이 누출·비산되어 작업자가 접촉하거나 흡입할 수 있는 상태가 확인된다.",
    "thermal_weather": "고온·저온이나 기상 조건에 작업자가 그대로 노출될 수 있는 상태가 확인된다.",
    "other": "작업 구역의 통제나 구조물·장비 상태가 불안전하여 사고로 이어질 수 있는 상태가 확인된다.",
}
GENERIC_PREVENTION = {
    "fall_height": "추락 위험 구간에 안전난간이나 덮개를 설치하고 안전대를 걸고 작업한다.",
    "slip_trip": "통로의 자재와 케이블을 정리하고 물기와 이물질을 제거하여 보행로를 확보한다.",
    "caught_in_machine": "구동부에 덮개와 방호장치를 설치하고 점검·정비할 때는 전원을 차단한 뒤 작업한다.",
    "struck_by_lifting": "인양·적재 작업 반경의 출입을 통제하고 자재를 고정하며 낙하물 방지 조치를 한다.",
    "electrical_energy": "충전부를 절연·방호하고 전원을 차단한 뒤 작업하며 누전차단기와 접지 상태를 점검한다.",
    "drowning_inundation": "수변 작업 구간에 안전난간을 설치하고 구명조끼를 착용하며 구명 장비를 비치한다.",
    "fire_explosion": "화기 작업 주변의 가연물을 치우고 불티 비산 방지 조치를 하며 소화기와 화재감시자를 배치한다.",
    "confined_space": "진입 전에 산소와 유해가스 농도를 측정하고 환기를 실시하며 감시인을 배치한 뒤 작업한다.",
    "chemical_exposure": "분진·유해물질 발생원을 밀폐하거나 국소배기와 살수로 억제하고 알맞은 보호구를 착용한다.",
    "thermal_weather": "작업 시간을 조정하고 휴식 공간과 물을 제공하며 기상 조건에 맞는 보호 조치를 한다.",
    "other": "위험 구역의 출입을 통제하고 작업 전에 구조물과 장비 상태를 점검하여 불안전한 부분을 보완한다.",
}

# Raw output shape (CONTRACTS C6) and the aliases this module also accepts.
STATUS_KEYS = ("scene_state", "status", "state")
HAZARD_KEYS = ("hazards", "hazard", "risks")
SCENE_KEYS = ("scene_evidence", "scene_note", "scene", "note")
CODE_KEYS = ("code", "hazard_code", "hazard_type", "type", "category", "label")
EVIDENCE_KEYS = ("evidence", "reason", "rationale")
PREVENTION_KEYS = ("prevention", "prevention_measure", "measure", "countermeasure", "action")
REFERENCE_KEYS = ("references", "reference", "related_laws", "laws", "refs")
_TOP_KEYS = frozenset(STATUS_KEYS + HAZARD_KEYS + SCENE_KEYS)
_HAZARD_WORDS = frozenset(("hazard", "위험", "unsafe", "danger", "dangerous"))
_CLEAR_WORDS = frozenset(("no_visible_hazard", "안위험", "safe", "no_hazard", "none", "clear"))

# A real answer is a few thousand characters (max_new_tokens 900). Anything far beyond that is a
# runaway generation: parse only the head, so a 2 MB string costs milliseconds, not minutes.
_MAX_RAW_CHARS = 200_000
_MAX_CANDIDATES = 64
_MAX_DEPTH = 40
_MAX_STARTS = 8

_MISSING = object()
_NOT_A_CODE_SET = object()      # finalize: codes_by_id was given but is not a mapping
_KEY_TRIM = " \t\r\n\"'`"       # a key the model half-quoted (evidence": ...) is still that key


# ----------------------------------------------------------------------------------------------
# Text: only characters the kit schema accepts, single spaces, at most `cap` code points.

# Character sets copied from kit schema $defs.text (tests assert they still match the schema file).
SCHEMA_BLANK = r"\u0009-\u000D\u0020\u0085\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000\uFEFF"
SCHEMA_FORBIDDEN = r"\u0000-\u001F\u007F-\u009F\u2028\u2029"
_TO_SPACE = re.compile("[" + SCHEMA_BLANK + SCHEMA_FORBIDDEN + r"\u2800]+")
# Removed outright: lone surrogates (they cannot be encoded as UTF-8), invisible format characters,
# Hangul fillers (blank "letters" that would pass the schema while showing nothing) and noncharacters.
_TO_DROP = re.compile(
    r"[\uD800-\uDFFF\u00AD\u034F\u061C\u115F\u1160\u17B4\u17B5\u180B-\u180E\u200B\u200E\u200F"
    r"\u202A-\u202E\u2060-\u206F\u3164\uFDD0-\uFDEF\uFFA0\uFFF0-\uFFFB\uFFFE\uFFFF\U000E0000-\U000E007F]+"
)
_TEXT_HAS_CONTENT = re.compile("[^" + SCHEMA_BLANK + "]")
_TEXT_FORBIDDEN = re.compile("[" + SCHEMA_FORBIDDEN + "]")
_SENTENCE_END = re.compile(r"""[.!?。！？…]["'”’)\]]*(?= )""")
_DANGLING = " ,;:·-–—(/[{"
_VISIBLE_SCAN = 4096


def _as_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return " ".join(part for part in islice(value, 16) if isinstance(part, str))
    if isinstance(value, dict):
        for key in ("text", "value", "content", "description"):
            if isinstance(value.get(key), str):
                return value[key]
    return ""        # numbers, booleans and null are not sentences


def _has_words(text):
    """At least one letter or digit. Punctuation, symbols, marks and format characters alone say nothing."""
    return any(unicodedata.category(ch)[0] in "LN" for ch in text[:_VISIBLE_SCAN])


def _attaches(ch):
    """True for characters that belong to the character before them (combining marks, joiners)."""
    return unicodedata.category(ch)[0] == "M" or ch in "\u200D\uFE0E\uFE0F" or "\U0001F3FB" <= ch <= "\U0001F3FF"


def _clip(text, cap):
    """Cut cleaned text to at most cap code points, at a sentence end or a space when one is near."""
    floor = cap // 2                       # never give up more than half of the allowance for a nicer ending
    window = text[:cap + 1]                # one character of look-ahead: a boundary exactly at the cap counts
    cut = 0
    for match in _SENTENCE_END.finditer(window):
        if floor <= match.end() <= cap:
            cut = match.end()
    if not cut:
        space = window.rfind(" ")
        if space >= floor:
            cut = space
    if cut:
        clipped = text[:cut].rstrip(_DANGLING)
        if clipped:
            return clipped
    cut = cap
    while cut > 1 and _attaches(text[cut]):   # do not leave a base character without its marks
        cut -= 1
    if cut > 1 and text[cut - 1] == "\u200D":
        cut -= 1
    return text[:cut]


def clean_text(value, cap):
    """(text, was_clipped). text is "" when nothing readable is left; otherwise it satisfies the schema."""
    text = _as_text(value)
    if not text:
        return "", False
    text = " ".join(_TO_SPACE.sub(" ", _TO_DROP.sub("", text)).split())
    limit = cap * 8 + 64
    precut = len(text) > limit
    if precut:
        text = text[:limit]                # bound the work below; NFC shrinks text by 3x at the very most
    text = unicodedata.normalize("NFC", text)      # decomposed Hangul would triple the count
    if _TO_SPACE.search(text) or _TO_DROP.search(text):
        text = " ".join(_TO_SPACE.sub(" ", _TO_DROP.sub("", text)).split())
    if not _has_words(text):
        return "", False
    if len(text) <= cap:
        return text, precut
    clipped = _clip(text, cap)
    if _has_words(clipped):
        return clipped, True
    # The allowance went to punctuation or marks before the first word ("!!!... 작업자가"): start at the word.
    first = next((n for n, ch in enumerate(text) if unicodedata.category(ch)[0] in "LN"), None)
    text = text[first:] if first is not None else ""
    clipped = text if len(text) <= cap else _clip(text, cap)
    return (clipped, True) if _has_words(clipped) else ("", False)


# ----------------------------------------------------------------------------------------------
# Parsing: strict JSON first, then a forgiving single-pass reader, then patterns.

_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’"}
_PLAIN_RUN = {closer: re.compile("[^" + re.escape(closer) + r"\\]+") for closer in _QUOTES.values()}
_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
_BLANKS = re.compile(r"[\s\uFEFF\u200B]*")
_COLONS = ":：="                   # key/value separators; the full-width colon is accepted wherever ":" is
_KEY_AHEAD = re.compile(r"""["'“‘][A-Za-z_][A-Za-z0-9_]{0,40}["'”’]\s*[:：]""")
_NUMBER = re.compile(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
_BARE_WORDS = {"true": True, "false": False, "null": None, "none": None, "nil": None, "undefined": None, "": None,
               "nan": float("nan"), "infinity": float("inf"), "+infinity": float("inf"), "inf": float("inf"),
               "-infinity": float("-inf"), "-inf": float("-inf")}
_VALUE_STOPS, _KEY_STOPS = ",}]\n", _COLONS + ",}{[\n"
_BARE_RUN = {stops: re.compile("[^" + re.escape(stops) + "]*") for stops in (_VALUE_STOPS, _KEY_STOPS)}
_LIST_OPEN = re.compile(r"""\[\s*[\{"']""")

def _is_empty(value):
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def _merge_pairs(pairs):
    """Object from key/value pairs. A repeated key keeps the first value, but never loses items:
    two lists are joined, two objects are merged (first wins per key), and an empty first value
    gives way to the later one."""
    out = {}
    for key, value in pairs:
        if key not in out:
            out[key] = value
            continue
        old = out[key]
        if isinstance(old, list) and isinstance(value, list):
            out[key] = old + value
        elif isinstance(old, dict) and isinstance(value, dict):
            out[key] = {**value, **old}
        elif _is_empty(old):
            out[key] = value
    return out


_DECODER = json.JSONDecoder(object_pairs_hook=_merge_pairs, strict=False)   # strict=False: raw newlines in strings


class _Reader:
    """Forgiving JSON reader for damaged model output. One pass, never backtracks.

    Accepts trailing and doubled commas, single and typographic quotes, unquoted keys and values,
    NaN/Infinity, Python literals, raw control characters and unescaped quotes inside strings, a
    full-width colon, and input that stops anywhere (open strings, arrays and objects are closed
    where the text ends). An object that meets "{" or "[" where a key should be has lost its "}":
    it is closed there, so the enclosing array reads the next item as a sibling. Deeper than
    _MAX_DEPTH levels (a repetition loop of openers) the rest of the text is skipped; what was read
    up to there is kept.
    """

    def __init__(self, text, pos=0):
        self.text, self.pos, self.end = text, pos, len(text)

    def _blank(self):
        self.pos = _BLANKS.match(self.text, self.pos).end()

    def value(self, depth=0):
        self._blank()
        if self.pos >= self.end:
            return None
        ch = self.text[self.pos]
        if ch in "{[" and depth >= _MAX_DEPTH:
            self.pos = self.end
            return None
        if ch == "{":
            return self._object(depth + 1)
        if ch == "[":
            return self._array(depth + 1)
        if ch in _QUOTES:
            return self.string()
        return self._bare(_VALUE_STOPS)

    def _object(self, depth):
        self.pos += 1
        pairs = []
        while True:
            self._blank()
            if self.pos >= self.end:
                break                              # cut off: close the object here
            ch = self.text[self.pos]
            if ch == "}":
                self.pos += 1
                break
            if ch in "]{[":
                break                              # a stray closer, or the next item: both belong to the enclosing value
            if ch == ",":
                self.pos += 1
                continue
            start = self.pos
            key = self.string() if ch in _QUOTES else self._bare(_KEY_STOPS)
            self._blank()
            if self.pos < self.end and self.text[self.pos] in _COLONS:
                self.pos += 2 if self.text[self.pos:self.pos + 2] == "=>" else 1
                value = self.value(depth)
            else:
                value = None                       # key with nothing after it
            pairs.append((key if isinstance(key, str) else str(key), value))
            if self.pos == start:
                self.pos += 1                      # always move forward
        return _merge_pairs(pairs)

    def _array(self, depth):
        self.pos += 1
        items = []
        while True:
            self._blank()
            if self.pos >= self.end:
                break
            ch = self.text[self.pos]
            if ch == "]":
                self.pos += 1
                break
            if ch == "}":
                break
            if ch == ",":
                self.pos += 1
                continue
            start = self.pos
            items.append(self.value(depth))
            if self.pos == start:
                self.pos += 1
        return items

    def _bare(self, stops):
        match = _BARE_RUN[stops].match(self.text, self.pos)
        token = match.group(0).strip()
        self.pos = match.end()
        low = token.lower()
        if low in _BARE_WORDS:
            return _BARE_WORDS[low]
        if _NUMBER.fullmatch(token):
            try:
                return int(token)
            except ValueError:                     # a float, or more digits than int() accepts
                try:
                    return float(token)
                except ValueError:
                    return token
        return token

    def _closes(self, pos):
        """Is the quote at pos the end of the string, or a quote the model forgot to escape?"""
        after = _BLANKS.match(self.text, pos + 1).end()
        if after >= self.end or self.text[after] in ",}]" + _COLONS:
            return True
        if "\n" in self.text[pos + 1:after]:
            return True
        return self.text[after] in _QUOTES and _KEY_AHEAD.match(self.text, after) is not None   # missing comma

    def string(self):
        text = self.text
        closer = _QUOTES[text[self.pos]]
        plain = _PLAIN_RUN[closer]
        pos = self.pos + 1
        out = []
        while pos < self.end:
            run = plain.match(text, pos)
            if run:
                out.append(run.group(0))
                pos = run.end()
                if pos >= self.end:
                    break
            if text[pos] == "\\":
                pos = self._escape(pos, out)
            elif self._closes(pos):
                self.pos = pos + 1
                return "".join(out)
            else:
                out.append(text[pos])
                pos += 1
        self.pos = self.end                        # the answer was cut inside this string
        return "".join(out)

    def _escape(self, pos, out):
        text = self.text
        nxt = text[pos + 1:pos + 2]
        if nxt == "u":
            code = self._hex4(pos + 2)
            if code is None:
                out.append("u")
                return pos + 2
            pos += 6
            if 0xD800 <= code <= 0xDBFF and text[pos:pos + 2] == "\\u":
                low = self._hex4(pos + 2)
                if low is not None and 0xDC00 <= low <= 0xDFFF:
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    pos += 6
            out.append(chr(code))                  # a lone surrogate is removed later by clean_text
            return pos
        if nxt in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[nxt])
        else:
            out.append(nxt)                        # \" \\ \/ and unknown escapes: keep the character
        return pos + 2

    def _hex4(self, pos):
        digits = self.text[pos:pos + 4]
        if len(digits) == 4 and all(c in "0123456789abcdefABCDEF" for c in digits):
            return int(digits, 16)
        return None


def _keymap(obj):
    """Keys of a dict in lower case, without blanks or stray quotes around them (first one wins)."""
    out = {}
    for key, value in islice(obj.items(), 256):
        out.setdefault(str(key).strip(_KEY_TRIM).lower(), value)
    return out


def _first(keymap, names, default=_MISSING):
    for name in names:
        if name in keymap and keymap[name] is not None:
            return keymap[name]
    return default


_ALL_NAMES = sorted(ALL_CODES + tuple(BASELINE_ALIASES), key=len, reverse=True)
# A code name inside a decorated value ("fall_height.", "1. fall_height", "fall_height (추락)", "<Fall Height>").
_CODE_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(name.replace("_", r"[\s_\-]+") for name in _ALL_NAMES) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE)


def _canonical_code(token, loose=True):
    """The official code a token names, else None.

    Strict (loose=False, used for keys): the code itself, a baseline alias, or either with spaces or
    hyphens for "_". Loose (code values and listed codes) also reads full-width letters, invisible
    characters and decoration around exactly one code name; a value naming two codes stays None.
    """
    if isinstance(token, (list, tuple)) and token and isinstance(token[0], str):
        token = token[0]
    code = canonical(token)
    if code is None and isinstance(token, str):
        code = canonical(re.sub(r"[\s\-]+", "_", token.strip()))      # "Fall-Height", "slip trip"
        if code is None and loose:
            text = _TO_SPACE.sub(" ", _TO_DROP.sub("", unicodedata.normalize("NFKC", token[:200])))
            found = {canonical(re.sub(r"[\s_\-]+", "_", m.group(1))) for m in _CODE_IN_TEXT.finditer(text)}
            code = found.pop() if len(found) == 1 else None
    return code


def _is_item(keys):
    """A hazard item: a code field holding a real code, or a code field next to a sentence field."""
    code = _first(keys, CODE_KEYS)
    if code is _MISSING:
        return False
    return _canonical_code(code) is not None or any(name in keys for name in EVIDENCE_KEYS + PREVENTION_KEYS)


def _looks_like_output(obj):
    if isinstance(obj, dict):
        keys = _keymap(obj)
        return _is_item(keys) or any(k in _TOP_KEYS or _canonical_code(k, loose=False) for k in keys)
    if isinstance(obj, (list, tuple)):
        return any(
            (isinstance(el, dict) and _looks_like_output(el)) or (isinstance(el, str) and _canonical_code(el, loose=False))
            for el in islice(obj, 8)
        )
    return False


def _find_output(obj, depth=0, strings=True):
    """The object that carries the answer: obj itself, or one nested under wrapper keys
    ({"prediction": {...}}, a JSON string inside a field, [answer]). None when nothing fits."""
    if isinstance(obj, (list, tuple)):
        for element in islice(obj, 8):             # [answer]: a whole answer wrapped in a list
            if isinstance(element, dict):
                keys = _keymap(element)
                if not _is_item(keys) and any(name in keys for name in STATUS_KEYS + HAZARD_KEYS):
                    return element
    if _looks_like_output(obj):
        return obj
    if depth >= 3:
        return None
    if isinstance(obj, dict):
        children = list(islice(obj.values(), 32))
    elif isinstance(obj, (list, tuple)):
        children = list(islice(obj, 8))
    else:
        return None
    for child in children:
        if strings and isinstance(child, str) and child.lstrip()[:1] in ("{", "["):
            child, _ = _parse_text(child[:_MAX_RAW_CHARS], nested=True)
        if isinstance(child, (dict, list, tuple)):
            found = _find_output(child, depth + 1, strings)
            if found is not None:
                return found
    return None


def _first_start(text):
    """Where the answer may begin: a list opener before the first brace, else the first brace (-1: none)."""
    brace = text.find("{")
    opener = _LIST_OPEN.search(text)
    if opener and (brace < 0 or opener.start() < brace):
        return opener.start()
    return brace


def _usable(candidates):
    """True when at least one candidate is an item with a code this module can write."""
    return any(fields is not None and _canonical_code(token) is not None for token, fields in candidates)


def _is_whole(node):
    """A whole answer (it has a status or a hazards key), not a bare item or a code map."""
    return isinstance(node, dict) and any(name in _keymap(node) for name in STATUS_KEYS + HAZARD_KEYS)


def _answer_rank(node, level):
    """How much a parsed object looks like the answer, compared as a tuple (larger is better):
    it names a usable code; it is a whole answer (status or hazards key), not a bare item or a
    code map; JSON parsed it as it stands. A format example echoed from the prompt (code "코드")
    therefore loses to the real answer, and so does a code mentioned in text before it."""
    signal, candidates, _ = _collect_node(node)
    return 2 if _usable(candidates) else 1 if (signal or candidates) else 0, _is_whole(node), level == "extracted"


def _bare_item(node):
    return isinstance(node, dict) and _is_item(_keymap(node)) and _canonical_code(_first(_keymap(node), CODE_KEYS)) is not None


def _as_item(token, fields):
    """A (code token, fields) candidate written back as one hazard item that names its own code."""
    if not isinstance(fields, dict) or _first(_keymap(fields), CODE_KEYS, None) == token:
        return fields
    rest = {key: value for key, value in fields.items() if str(key).strip(_KEY_TRIM).lower() not in CODE_KEYS}
    return {"code": token, **rest}


def _with_items(node, items):
    """The whole answer `node` with bare items appended to its hazard list; codes it already has are skipped."""
    _, candidates, _ = _collect_node(node)
    have = {_canonical_code(token) for token, fields in candidates if fields is not None}
    hazards = [_as_item(token, fields) for token, fields in candidates]
    for item in items:
        code = _canonical_code(_first(_keymap(item), CODE_KEYS))
        if code not in have:
            have.add(code)
            hazards.append(item)
    merged = {key: value for key, value in node.items() if str(key).strip(_KEY_TRIM).lower() not in HAZARD_KEYS}
    merged["hazards"] = hazards
    return merged


# What may stand between an answer that a stray "}" or "]" closed too early and the items that follow it.
_ITEM_GAP = re.compile(r"[\s,\]}]*")


def _parse_text(text, nested=False):
    """(object or None, level). level: clean = the text is JSON as it stands, extracted = JSON with
    text or fences around it, repaired = the forgiving reader was needed, failed = no object.

    When the text holds more than one object (an echoed format example, notes, a draft, the
    answer), every one up to _MAX_STARTS is read, braces inside an object already read are
    skipped, and the best by _answer_rank wins; at equal rank the later one (the model's last
    word). Bare items written one after another ({item}\\n{item}) are joined into one list.
    Bare items that follow the best whole answer with only blanks, commas and closers between
    them were cut off from it by a stray "}" or "]" ([{item}}, {item}]): they are appended to its
    hazard list. A result put together from several objects is "repaired" when any object of the
    text needed the forgiving reader.
    """
    try:
        obj = _DECODER.decode(text)
    except (ValueError, RecursionError):
        obj = _MISSING
    if isinstance(obj, str) and not nested and obj.lstrip()[:1] in ("{", "["):     # JSON inside a JSON string
        inner, level = _parse_text(obj[:_MAX_RAW_CHARS], nested=True)
        if inner is not None:
            return inner, "extracted" if level == "clean" else level
    if isinstance(obj, (dict, list)):
        return obj, "clean"
    read = []                                      # (rank, object, answer node, level, start, end), in text order
    start, attempts = _first_start(text), 0
    while start >= 0 and attempts < _MAX_STARTS:
        attempts += 1
        try:
            obj, end = _DECODER.raw_decode(text, start)
            level = "extracted"
        except (ValueError, RecursionError):
            reader = _Reader(text, start)
            try:
                obj = reader.value()
            except RecursionError:
                obj = None
            end, level = reader.pos, "repaired"
        node = _find_output(obj, strings=not nested) if isinstance(obj, (dict, list)) else None
        if node is None:
            start = text.find("{", start + 1)
            continue
        read.append((_answer_rank(node, level), obj, node, level, start, end))
        start = text.find("{", max(end, start + 1))
    if not read:
        return None, "failed"
    best = max(range(len(read)), key=lambda n: (read[n][0], n))
    _, obj, node, level, _, end = read[best]
    damaged = any(entry[3] == "repaired" for entry in read)
    if _bare_item(node):
        items = [entry for entry in read if _bare_item(entry[2])]
        if len(items) > 1:
            return [entry[2] for entry in items], "repaired" if damaged else "extracted"
    elif _is_whole(node):
        items = []
        for entry in read[best + 1:]:
            if not _bare_item(entry[2]) or not _ITEM_GAP.fullmatch(text, end, entry[4]):
                break
            items.append(entry[2])
            end = entry[5]
        if items:
            return _with_items(node, items), "repaired"
    return obj, level


def _parse_raw(raw):
    """(object or None, level, text). text is "" unless raw was text."""
    if raw is None:
        return None, "missing", ""
    if isinstance(raw, (dict, list, tuple)):
        return raw, "clean", ""
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8", errors="replace")
    if not isinstance(raw, str):
        return None, "failed", ""
    text = raw.strip().lstrip("\uFEFF").strip()
    if not text:
        return None, "missing", ""
    if len(text) > _MAX_RAW_CHARS:
        start = max(_first_start(text), 0)
        text = text[start:start + _MAX_RAW_CHARS]
    obj, level = _parse_text(text)
    return obj, level, text


def _signal(value):
    if isinstance(value, bool):
        return "hazard" if value else "no_visible_hazard"
    if not isinstance(value, str):
        return None
    word = value.strip().strip("\"'`").lower()
    if word in _HAZARD_WORDS:
        return "hazard"
    if word in _CLEAR_WORDS:
        return "no_visible_hazard"
    return None


def _as_bool(value):
    """True / False for a bool or a numpy bool, else None."""
    if isinstance(value, bool):
        return value
    if type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"):
        return bool(value)
    return None


_NO_WORDS = frozenset(("n", "no", "false", "0", "none", "null", "nil", "아니오", "아니요", "없음"))
_YES_WORDS = frozenset(("y", "yes", "true", "1", "예", "네", "있음"))


def _keyed_fields(value):
    """Fields of a hazard given as the value under a code key; None when the value says "no"
    (false, null, 0, "N", "no"), as in {"fall_height": false, "slip_trip": true} or a Y/N map."""
    flag = _as_bool(value)
    if value is None or flag is False or (type(value) in (int, float) and value == 0):
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        word = value.strip().strip("\"'`").lower()
        if word in _NO_WORDS:
            return None
        return {} if word in _YES_WORDS else {"evidence": value}
    return {}


def _nested_items(value, depth):
    """Items that carry their own code under a key that is not a code: {"0": item}, {"items": [item, ...]}."""
    if isinstance(value, dict):
        return [(_first(_keymap(value), CODE_KEYS), value)] if _bare_item(value) else []
    if isinstance(value, (list, tuple)):
        return [(token, fields) for token, fields in _candidates(value, depth + 1)
                if fields is not None and _canonical_code(token) is not None]
    return []


_NOT_CODE_FIELDS = frozenset(EVIDENCE_KEYS + PREVENTION_KEYS + REFERENCE_KEYS + SCENE_KEYS)


def _code_in_value(keys):
    """The code of an item that has no code field but names an official code (or alias) as the whole
    value of another field ({"hazard": "slip_trip", "evidence": ...}); None when no field, or more
    than one code, is named that way. Sentence and reference fields are not read."""
    if _first(keys, CODE_KEYS) is not _MISSING:
        return None
    found = {}
    for name, value in keys.items():
        if name not in _NOT_CODE_FIELDS and isinstance(value, str):
            code = _canonical_code(value, loose=False)
            if code is not None:
                found.setdefault(code, value)
    return next(iter(found.values())) if len(found) == 1 else None


def _candidates(container, depth=0, top_level=False):
    """Hazard candidates in model order as (code token, fields) pairs, from any accepted shape:
    a list of items, an object keyed by code, a single item, a list of codes, a string.
    A code key whose value says "no" is not a candidate (see _keyed_fields)."""
    out = []
    if depth > 2 or container is None or isinstance(container, (bool, int, float)):
        return out
    if isinstance(container, str):
        inner = container.strip()
        if inner[:1] in ("{", "["):
            obj, _ = _parse_text(inner[:_MAX_RAW_CHARS], nested=True)
            if obj is not None:
                return _candidates(obj, depth + 1)
        for token in islice(re.split(r"[,;/|\s]+", inner[:4000]), _MAX_CANDIDATES):
            if _canonical_code(token):
                out.append((token, {}))            # words that are not codes ("없음", "none") are not items
        return out
    if isinstance(container, dict):
        keys = _keymap(container)
        if _is_item(keys):
            return [(_first(keys, CODE_KEYS), container)]
        if not top_level and any(name in keys for name in EVIDENCE_KEYS + PREVENTION_KEYS):
            token = _code_in_value(keys)
            if token is not None:
                return [(token, container)]        # one item whose code stands under another key
        for key, value in islice(container.items(), _MAX_CANDIDATES):
            if _canonical_code(key, loose=False) is None:
                if top_level:
                    # At the top level only real codes count as hazards, plus items that name their own
                    # code under a key the answer should not have: a damaged status string swallows the
                    # "hazards" key ('"scene_state":"hazard,"hazards":[...]') and leaves the list under "None".
                    out.extend(found for found in _nested_items(value, depth) if _bare_item(found[1]))
                    continue
                nested = _nested_items(value, depth)
                if nested:
                    out.extend(nested)
                    continue
            fields = _keyed_fields(value)
            if fields is not None:
                out.append((key, fields))
        return out[:_MAX_CANDIDATES]
    if not isinstance(container, (list, tuple)):
        return out
    for element in islice(container, _MAX_CANDIDATES):
        if isinstance(element, dict):
            keys = _keymap(element)
            if _is_item(keys):
                out.append((_first(keys, CODE_KEYS), element))
                continue
            keyed = [(k, v) for k, v in islice(element.items(), _MAX_CANDIDATES) if _canonical_code(k, loose=False)]
            if keyed:
                out.extend((k, fields) for k, v in keyed for fields in (_keyed_fields(v),) if fields is not None)
                continue
            nested = [found for v in islice(element.values(), _MAX_CANDIDATES) for found in _nested_items(v, depth)]
            if nested:
                out.extend(nested)
                continue
            token = _first(keys, CODE_KEYS, None)
            out.append((token if token is not None else _code_in_value(keys), element))      # unknown or missing code
        elif isinstance(element, str):
            if element.lstrip()[:1] in ("{", "["):
                out.extend(_candidates(element, depth + 1))
            else:
                out.append((element, {}))
        elif isinstance(element, (list, tuple)):
            out.extend(_candidates(element, depth + 1))
        else:
            out.append((None, None))               # number, null, boolean
    return out[:_MAX_CANDIDATES]


def _collect(obj, strings=True):
    """(signal, candidates, scene text or None) from a parsed answer."""
    node = _find_output(obj, strings=strings)
    if node is None:
        return None, [], None
    return _collect_node(node)


def _collect_node(node):
    if isinstance(node, (list, tuple)):
        return None, _candidates(node), None
    keys = _keymap(node)
    signal = _signal(_first(keys, STATUS_KEYS, None))
    scene = None
    for name in SCENE_KEYS:
        if not _is_empty(keys.get(name)) and _as_text(keys[name]).strip():
            scene = keys[name]
            break
    container = _first(keys, HAZARD_KEYS)
    if container is not _MISSING:
        return signal, _candidates(container), scene
    if _is_item(keys):
        return signal, [(_first(keys, CODE_KEYS), node)], scene       # the answer is one bare hazard item
    return signal, _candidates(node, top_level=True), scene           # the answer is keyed by code


# Pattern salvage: the text has no readable object, but hazard items can still be found by their keys.
_CODE_NAMES = "|".join(_ALL_NAMES)
_Q_OPEN, _Q_CLOSE = r"""\\*["'“‘`]?""", r"""\\*["'”’`]?"""
_P_CODE_FIELD = re.compile(
    r"(?<![A-Za-z_])(?:hazard_)?(?:code|type)" + _Q_CLOSE + r"\s*[:=：]\s*" + _Q_OPEN + r"\s*([A-Za-z]+(?:[_-][A-Za-z]+)*)",
    re.IGNORECASE)
_P_CODE_KEY = re.compile(r"""["'“‘](""" + _CODE_NAMES + r""")["'”’]\s*[:：]\s*\{""", re.IGNORECASE)
_P_STATE = re.compile(
    r"(?<![A-Za-z_])(?:scene_state|status)" + _Q_CLOSE + r"\s*[:=：]\s*" + _Q_OPEN + r"\s*([A-Za-z_가-힣]+)", re.IGNORECASE)
_UNQUOTED = re.compile(r"""[^\n"'{}\[\]]{1,600}""")


def _field_pattern(names):
    return re.compile(r"(?<![A-Za-z_])(?:" + "|".join(names) + ")" + _Q_CLOSE + r"\s*[:=：]\s*\\*", re.IGNORECASE)


def _score_pattern(name):
    return re.compile(
        r"(?<![A-Za-z_])" + name + r"(?:_score)?" + _Q_CLOSE + r"\s*[:=：]\s*" + _Q_OPEN
        + r"\s*(-?[0-9]{1,6}(?:\.[0-9]{1,6})?|[가-힣]{1,2})", re.IGNORECASE)


_P_EVIDENCE, _P_PREVENTION, _P_SCENE = _field_pattern(EVIDENCE_KEYS), _field_pattern(PREVENTION_KEYS), _field_pattern(SCENE_KEYS)
_P_LIKELIHOOD, _P_SEVERITY = _score_pattern("likelihood"), _score_pattern("severity")


def _text_after(pattern, segment):
    match = pattern.search(segment)
    if not match:
        return None
    pos = match.end()
    if pos < len(segment) and segment[pos] in _QUOTES:
        return _Reader(segment, pos).string()
    loose = _UNQUOTED.match(segment, pos)
    return loose.group(0).strip() if loose else None


def _salvage(text, escaped=True):
    """(signal, candidates, scene, hazard_like) recovered from text by key patterns.

    escaped=False skips code fields whose quotes are both escaped (\\"code\\": \\"x\\"), as a
    sentence holding such text is written in valid JSON; one stray backslash still counts.
    """
    state = _P_STATE.search(text)
    signal = _signal(state.group(1)) if state else None
    fields = [m for m in islice(_P_CODE_FIELD.finditer(text), _MAX_CANDIDATES)
              if escaped or text.count("\\", m.start(), m.start(1)) < 2]
    hits = sorted(
        [(m.start(), m.group(1)) for m in fields]
        + [(m.start(), m.group(1)) for m in islice(_P_CODE_KEY.finditer(text), _MAX_CANDIDATES)]
    )[:_MAX_CANDIDATES]
    # An item starts at its opening brace when there is one, so fields written before "code" are kept.
    begins, previous = [], 0
    for position, _ in hits:
        brace = text.rfind("{", previous, position)
        begins.append(brace if brace >= 0 else position)
        previous = position + 1
    candidates = []
    for n, (position, token) in enumerate(hits):
        segment = text[begins[n]:begins[n + 1] if n + 1 < len(hits) else len(text)]
        item = {}
        for key, pattern in (("evidence", _P_EVIDENCE), ("prevention", _P_PREVENTION)):
            value = _text_after(pattern, segment)
            if value:
                item[key] = value
        for key, pattern in (("likelihood_score", _P_LIKELIHOOD), ("severity_score", _P_SEVERITY)):
            match = pattern.search(segment)
            if match:
                item[key] = match.group(1)
        candidates.append((token, item))
    scene = _text_after(_P_SCENE, text)
    return signal, candidates, scene, signal == "hazard" or bool(hits)


def _without(fields, names):
    return {key: value for key, value in fields.items() if str(key).strip(_KEY_TRIM).lower() not in names}


def _completed(candidates, found):
    """The parsed candidates completed by the pattern reading of the same damaged text.

    A usable code the parsed object lacks is added (the first salvaged item of that code), and an
    item whose evidence or prevention came out empty takes the salvaged sentence of its code. The
    object's own text is never replaced. When every code of the object was also found by pattern,
    the items follow the text order of the patterns (it decides which three are kept); otherwise
    the added items come after the object's own. Without parsed candidates the salvaged ones are
    used as they are.
    """
    if not candidates:
        return found
    salvaged = {}
    for token, fields in found:
        code = _canonical_code(token)
        if code is not None and isinstance(fields, dict):
            salvaged.setdefault(code, fields)
    out, have = [], set()
    for token, fields in candidates:
        code = _canonical_code(token) if fields is not None else None
        if code in salvaged and isinstance(fields, dict):
            keys = _keymap(fields)
            for names, cap, name in ((EVIDENCE_KEYS, EVIDENCE_MAX, "evidence"), (PREVENTION_KEYS, PREVENTION_MAX, "prevention")):
                if name in salvaged[code] and not clean_text(_first(keys, names, None), cap)[0]:
                    fields = dict(_without(fields, names), **{name: salvaged[code][name]})
        if code is not None:
            have.add(code)
        out.append((code, token, fields))
    out.extend((code, code, fields) for code, fields in salvaged.items() if code not in have)
    if have <= salvaged.keys():
        position = {code: n for n, code in enumerate(salvaged)}
        out.sort(key=lambda entry: position.get(entry[0], len(position)))      # stable: repeats keep their order
    return [(token, fields) for _, token, fields in out]


# ----------------------------------------------------------------------------------------------
# Answer format v1h: the Y/N header in front of the JSON object (CONTRACTS C9).
# The reader lives here, not in kw.rt.header, because this module must not import other runtime
# modules beyond codes/config/laws/risk; kw.rt.header.parse_header calls split_header.

_HEADER_SCAN = 4000            # the header of all 11 codes is under 250 characters
_HEADER_TAIL = " \t\r\n,;."
_P_HEADER_LINE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(sorted(ALL_CODES, key=len, reverse=True)) + r")[\"'`*]*[ \t]*[:=：][ \t]*[\"'`*]*"
    r"(yes|no|y|n)(?![A-Za-z0-9_])", re.IGNORECASE)      # the answer stands on the line of its code
# What may stand between the start of a line (or the previous header answer on the same line) and a
# code: blanks, bullets, numbering, quotes, bold and fences. A code inside a sentence is not a header
# line: the v1h prompts themselves say "한 줄씩 `fall_height: N`처럼 적는다", and a model may echo that.
_HEADER_LEAD = re.compile(r"""[\s\-*•·>#`'"0-9.)(\[\],;|]*""")


def _header_lines(text):
    """({code: bool} for every header line before the first "{", first answer per code; end of the last one)."""
    brace = text.find("{", 0, _HEADER_SCAN)
    head = text[:_HEADER_SCAN] if brace < 0 else text[:brace]
    found, end = {}, 0
    for match in _P_HEADER_LINE.finditer(head):
        lead = max(head.rfind("\n", 0, match.start()) + 1, end)
        if not _HEADER_LEAD.fullmatch(head, lead, match.start()):
            continue
        found.setdefault(match.group(1).lower(), match.group(2)[0] in "yY")
        end = match.end()
    return found, end


def split_header(text, codes):
    """(decisions, rest) for an answer that may start with "<code>: Y|N" lines.

    decisions is {code: bool} for every code of `codes`, in that order, or None when at least one
    of them has no line (then rest is the text unchanged and the JSON alone decides). The header is
    looked for before the first "{"; lines may come in any order, with y/n in either case, yes/no,
    "=" for ":", bullets, numbering, quotes and other lines around them, and several answers may
    share one line. A code mentioned inside a sentence ("... `fall_height: N`처럼 적는다") is not a
    header line. A code written twice keeps its first answer. Lines of codes outside `codes` are
    skipped. rest is what follows the last header line.
    """
    if not isinstance(text, str):
        return None, text
    found, end = _header_lines(text)
    if any(code not in found for code in codes):
        return None, text
    return {code: found[code] for code in codes}, text[end:].lstrip(_HEADER_TAIL)


def _partial_header_yes(text, codes):
    """Codes answered Y by the header lines of an incomplete header (e.g. generation stopped inside it)."""
    if not isinstance(text, str):
        return []
    found, _ = _header_lines(text)
    return [code for code in codes if found.get(code)]


def _header_source(raw):
    """The text in which a header may stand (the same clean-up _parse_raw applies), or None."""
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8", errors="replace")
    if not isinstance(raw, str):
        return None
    return raw.strip().lstrip("\uFEFF").strip()


def _decided_codes(value, include_rare, max_hazards, info):
    """The caller's code set as a list in priority order, at most max_hazards long; None when no
    usable override was given. Unknown names, rare codes (unless switched on) and codes beyond
    the limit are left out and recorded like dropped items.

    Accepted: a list or tuple of code names (its order is the priority), a set, a numpy array of
    names, one code as a string, or {code: bool} (numpy bools too). Anything else is not a decision:
    {code: probability}, (code, value) pairs such as list(probs.items()), code indices, or a set in
    which no entry is a code name ("fall_height,slip_trip" as one string). It is ignored and flagged
    (override_ignored), so a wiring mistake cannot silently empty or fill every line.
    """
    if value is None:
        return None
    if type(value).__module__ == "numpy" and hasattr(value, "tolist"):
        value = value.tolist()                          # an array of names becomes a list of str
    ordered = True
    if isinstance(value, str):
        tokens = named = [value]
    elif isinstance(value, dict):
        pairs = list(islice(value.items(), _MAX_CANDIDATES))
        flags = [_as_bool(keep) for _, keep in pairs]
        if any(flag is None for flag in flags):
            info["override_ignored"] = True
            return None
        tokens = [key for (key, _), flag in zip(pairs, flags) if flag]
        named = [key for key, _ in pairs]
    elif isinstance(value, (list, tuple, set, frozenset)):
        tokens = named = list(islice(value, _MAX_CANDIDATES))
        ordered = isinstance(value, (list, tuple))
    else:
        info["override_ignored"] = True
        return None
    if named and not any(_override_code(token) for token in named):
        info["override_ignored"] = True                 # not one entry names a code: not a code set
        return None
    codes = []
    for token in tokens:
        code = _override_code(token)
        if code is None:
            info["dropped"].append(["unknown_code", _short(token)])
        elif code in RARE_CODES and not include_rare:
            info["rare_dropped"].append(code)
            info["dropped"].append(["rare_code", code])
        elif code not in codes:
            codes.append(code)
    if not ordered:
        codes.sort(key=ALL_CODES.index)                 # a set has no order of its own
    for code in codes[max_hazards:]:
        info["dropped"].append(["over_max", code])
    return codes[:max_hazards]


def _override_code(token):
    """The code a caller-given entry names; only a string can name one (a pair or an index cannot)."""
    return _canonical_code(token) if isinstance(token, str) else None


# ----------------------------------------------------------------------------------------------
# Building one line.

_GRADE_SCORES = {
    "likelihood": {grade: n for n, grade in enumerate(LIKELIHOOD_GRADES, 1)},
    "severity": {grade: n for n, grade in enumerate(SEVERITY_GRADES, 1)},
}
_SCORE_RANGE = {"likelihood": (1, 5), "severity": (1, 4)}
_BUILTIN_SCORES = (3, 2)       # only if hazard_defaults.json cannot be read
_HEX32 = re.compile(r"[0-9a-f]{32}")
_LAW_ID = re.compile(r"OSH-[0-9]+(-[0-9]+)?")

_cache = {}


def hazard_defaults():
    """{code: (likelihood, severity)}: the most frequent scores per code in the training labels."""
    if "scores" not in _cache:
        table = {code: _BUILTIN_SCORES for code in ALL_CODES}
        try:
            rows = json.loads(HAZARD_DEFAULTS_PATH.read_text(encoding="utf-8"))["codes"]
            for code in ALL_CODES:
                likelihood, severity = rows[code]["likelihood"], rows[code]["severity"]
                if type(likelihood) is int and type(severity) is int and 1 <= likelihood <= 5 and 1 <= severity <= 4:
                    table[code] = (likelihood, severity)
        except Exception:      # a missing or damaged file must not stop the run
            pass
        _cache["scores"] = table
    return _cache["scores"]


def _packaged_laws():
    if "laws" not in _cache:
        _cache["laws"] = LawIndex.packaged()
    return _cache["laws"]


def _schema_validator():
    """jsonschema validator for the shipped schema copy, or None when either is unavailable."""
    if "validator" not in _cache:
        try:
            from jsonschema import Draft202012Validator          # present in the scoring image
            _cache["validator"] = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
        except Exception:
            _cache["validator"] = None
    return _cache["validator"]


def _config_value(cfg, name, default):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _bounded(value, low, high, default):
    if isinstance(value, bool):
        return default
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def _switch(value):
    """A config switch: bools as they are, "true"/"1"/"yes"/"on" as text, non-zero numbers; anything
    else is off. kw_config.json values are not type-checked, and bool("false") would be True."""
    flag = _as_bool(value)
    if flag is not None:
        return flag
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    if type(value) in (int, float):
        return value == value and value != 0
    return False


def _settings(cfg):
    return (
        _switch(_config_value(cfg, "include_rare_codes", False)),
        _bounded(_config_value(cfg, "max_hazards", MAX_HAZARDS), 1, MAX_HAZARDS, MAX_HAZARDS),
        _bounded(_config_value(cfg, "max_refs", 1), 0, MAX_REFERENCES, 1),
    )


def include_rare_codes(cfg):
    """The include_rare_codes switch of a RuntimeConfig, a plain dict or None (False)."""
    return _settings(cfg)[0]


def _score(fields, kind, default):
    keys = _keymap(fields)
    value = _first(keys, (kind + "_score", kind), None)
    if value is None and isinstance(keys.get("risk_level"), dict):
        value = _first(_keymap(keys["risk_level"]), (kind, kind + "_score"), None)
    if isinstance(value, dict):                    # {"grade": "중", "score": 3}
        inner = _keymap(value)
        value = _first(inner, ("score", "value", "grade"), None)
    if isinstance(value, str):
        word = value.strip()[:64]
        if word in _GRADE_SCORES[kind]:
            value = _GRADE_SCORES[kind][word]
        else:
            try:
                float(word)
                value = word
            except ValueError:                     # "3점", "4/5", "상(4)": take the first number
                number = _NUMBER.search(word)
                value = number.group(0) if number else None
    low, high = _SCORE_RANGE[kind]
    return coerce_score(value, low, high, default)


def _reference_ids(fields, code, index, max_refs, info):
    """Ids to cite, at most max_refs: the valid ones the raw output carries, otherwise the defaults for the code."""
    raw = _first(_keymap(fields), REFERENCE_KEYS, None)
    entries = raw if isinstance(raw, (list, tuple)) else [] if raw is None else [raw]
    kept, dropped = [], 0
    for entry in islice(entries, 16):
        found = find_refs(entry)
        if not found:
            law_id = normalise_ref(entry)
            found = [law_id] if law_id else []
        if not found:
            dropped += 1
        for law_id in found:
            if index.exists(law_id) and law_id not in kept and len(kept) < max_refs:
                kept.append(law_id)
            else:
                dropped += 1                       # not in the statute file, repeated, or beyond max_refs
    dropped += max(0, len(entries) - 16)
    info["n_refs_dropped"] += dropped
    if kept:
        return kept
    defaults = index.default_refs(code, max_refs)
    if defaults:
        info["n_refs_default"] += 1
    return [law_id for law_id in defaults
            if isinstance(law_id, str) and _LAW_ID.fullmatch(law_id) and index.exists(law_id)][:MAX_REFERENCES]


def _minimal_item(code):
    likelihood, severity = hazard_defaults()[code]
    return {"evidence": GENERIC_EVIDENCE[code], "risk_level": build_risk_level(likelihood, severity),
            "prevention": GENERIC_PREVENTION[code]}


def _build_item(code, fields, index, max_refs, info):
    fields = fields if isinstance(fields, dict) else {}
    keys = _keymap(fields)
    evidence, cut = clean_text(_first(keys, EVIDENCE_KEYS, None), EVIDENCE_MAX)
    info["n_clipped"] += cut
    if not evidence:
        evidence = GENERIC_EVIDENCE[code]
        info["n_text_replaced"] += 1
    prevention, cut = clean_text(_first(keys, PREVENTION_KEYS, None), PREVENTION_MAX)
    info["n_clipped"] += cut
    if not prevention:
        prevention = GENERIC_PREVENTION[code]
        info["n_text_replaced"] += 1
    likelihood, severity = hazard_defaults()[code]
    item = {
        "evidence": evidence,
        "risk_level": build_risk_level(_score(fields, "likelihood", likelihood), _score(fields, "severity", severity)),
        "prevention": prevention,
    }
    try:
        refs = _reference_ids(fields, code, index, max_refs, info)
    except Exception:          # a faulty index costs the references, not the hazard
        refs = []
    if refs:
        item["references"] = [{"kind": "law", "id": law_id} for law_id in refs]
    return item


def _text_problem(value, cap):
    if not isinstance(value, str):
        return "문자열이 아님"
    if len(value) > cap:
        return f"{cap}자 초과"
    if not _TEXT_HAS_CONTENT.search(value) or _TEXT_FORBIDDEN.search(value):
        return "빈 문자열이거나 쓸 수 없는 글자"
    return ""


def _builtin_problem(line):
    """The kit rules written out by hand, for the shapes this module produces (law references only)."""
    if not isinstance(line, dict) or line.get("schema_version") != SCHEMA_VERSION:
        return "schema_version"
    if not isinstance(line.get("image_id"), str) or not _HEX32.fullmatch(line["image_id"]):
        return "image_id"
    hazards = line.get("hazards")
    if not isinstance(hazards, dict):
        return "hazards"
    if line.get("status") == "hazard":
        if set(line) != {"schema_version", "image_id", "status", "hazards"} or not 1 <= len(hazards) <= MAX_HAZARDS:
            return "hazard 줄의 구성"
    elif line.get("status") == "no_visible_hazard":
        if set(line) != {"schema_version", "image_id", "status", "hazards", "scene_evidence"} or hazards:
            return "no_visible_hazard 줄의 구성"
        return _text_problem(line["scene_evidence"], EVIDENCE_MAX) and "scene_evidence"
    else:
        return "status"
    for code, item in hazards.items():
        if code not in ALL_CODES or not isinstance(item, dict):
            return "위험 유형 코드"
        if not {"evidence", "risk_level", "prevention"} <= set(item) <= {"evidence", "risk_level", "prevention", "references"}:
            return f"{code} 항목의 구성"
        if _text_problem(item["evidence"], EVIDENCE_MAX) or _text_problem(item["prevention"], PREVENTION_MAX):
            return f"{code} 문장"
        level = item["risk_level"]
        try:
            expected = build_risk_level(level["likelihood"]["score"], level["severity"]["score"])
        except (KeyError, TypeError, ValueError):
            return f"{code} risk_level"
        if level != expected or any(type(level[k]["score"]) is not int for k in ("likelihood", "severity", "risk")):
            return f"{code} risk_level"
        refs = item.get("references", [])
        if not isinstance(refs, list) or len(refs) > MAX_REFERENCES:
            return f"{code} references"
        for ref in refs:
            if not isinstance(ref, dict) or set(ref) != {"kind", "id"} or ref["kind"] != "law":
                return f"{code} references"
            if not isinstance(ref["id"], str) or not _LAW_ID.fullmatch(ref["id"]):
                return f"{code} references"
    return ""


def line_problem(line):
    """"" when the line passes the self-check, otherwise a short reason.

    Checks: the hand-written rules above, the shipped schema copy through jsonschema when it is
    installed, UTF-8 encodability, and the 1 MiB limit.
    """
    problem = _builtin_problem(line)
    if problem:
        return problem
    validator = _schema_validator()
    if validator is not None:
        error = next(iter(validator.iter_errors(line)), None)
        if error is not None:
            return "스키마: " + (".".join(str(p) for p in error.absolute_path) or "줄 전체")
    try:
        size = len(dump_line(line).encode("utf-8"))
    except (ValueError, UnicodeError):
        return "UTF-8 로 쓸 수 없음"
    return "1 MiB 초과" if size > MIB else ""


def dump_line(line):
    """One compact JSON object, as written to submission.jsonl."""
    return json.dumps(line, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _clear_line(image_id, scene=FALLBACK_SCENE):
    return {"schema_version": SCHEMA_VERSION, "image_id": image_id, "status": "no_visible_hazard",
            "hazards": {}, "scene_evidence": scene}


def _hazard_line(image_id, hazards):
    return {"schema_version": SCHEMA_VERSION, "image_id": image_id, "status": "hazard", "hazards": hazards}


def _new_info():
    return {
        "status": "no_visible_hazard",
        "codes": [],                 # codes written, in order
        "parse": "missing",          # missing | clean | extracted | repaired | pattern | failed | header_only | header_partial
        "signalled_hazard": False,   # the output said "hazard" or carried hazard-like content
        "fell_back": False,          # signalled_hazard, yet no item could be saved
        "salvaged": False,           # strict JSON parsing failed, yet at least one item was saved
        "state_conflict": False,     # the output said no_visible_hazard and still listed usable items
        "dropped": [],               # [reason, code token] per dropped item
        "rare_dropped": [],
        "n_clipped": 0,
        "n_text_replaced": 0,        # sentences replaced by the generic one for the code
        "n_refs_dropped": 0,
        "n_refs_default": 0,         # items whose references are the defaults for the code
        "scene_fallback": False,     # scene_evidence is the fixed fallback sentence
        "selfcheck": "",             # reason when the built line failed the self-check (must stay "")
        "internal_error": "",        # exception name when something unexpected happened (must stay "")
        "bad_image_id": False,       # the manifest id itself is not 32 lowercase hex characters
        "code_source": "body",       # who decided the code set: body | header | override
        "header_found": False,       # the text began with a complete Y/N header
        "header_partial": False,     # no JSON and an incomplete header: its Y codes decided (parse "header_partial")
        "n_filled": 0,               # decided codes the body had no item for (written with generic sentences)
        "header_conflict": False,    # the header decided, and a complete body listed a different code set
        "override_ignored": False,   # codes_override was given in a shape that is not a code set (must stay False)
    }


def _short(token):
    return token[:40] if isinstance(token, str) else type(token).__name__


def _to_line(image_id, raw, cfg, laws, info, codes_override=None):
    include_rare, max_hazards, max_refs = _settings(cfg)
    index = laws if laws is not None else _packaged_laws()
    # Who decides the code set: the caller, else a complete header, else (decided is None) the body.
    decided = _decided_codes(codes_override, include_rare, max_hazards, info)
    if decided is not None:
        info["code_source"] = "override"
    header_text = _header_source(raw)
    if header_text:
        header, rest = split_header(header_text, active_codes(include_rare))
        if header is not None:
            info["header_found"] = True
            raw = rest
            if decided is None:
                decided = [code for code, yes in header.items() if yes]
                info["code_source"] = "header"
    obj, level, text = _parse_raw(raw)
    if info["header_found"] and level == "missing":
        level = "header_only"                          # the answer ended after the header
    signal, candidates, scene, hazard_like = None, [], None, False
    if obj is not None:
        signal, candidates, scene = _collect(obj)
    if text and (obj is None or level == "repaired" or (signal == "hazard" and not candidates)):
        # The key patterns are a second reading of the same text: when nothing could be parsed, when
        # the parsed answer says "hazard" and lists nothing, and whenever the text was damaged (the
        # reader may have lost items to a string that swallowed a key, or closed the answer early).
        # A clean answer is never searched. Only the first two cases read a code field written with
        # escaped quotes (\"code\": \"other\"); in a damaged answer that is text inside a sentence.
        escaped = obj is None or (signal == "hazard" and not candidates)
        found_signal, found, found_scene, hazard_like = _salvage(text, escaped=escaped)
        candidates = _completed(candidates, found)
        signal = signal or found_signal
        scene = scene if scene is not None else found_scene
        if obj is None and (found or found_signal or found_scene):
            level = "pattern"
    if decided is None and obj is None and header_text and not any(
            fields is not None and _canonical_code(token) in active_codes(include_rare) for token, fields in candidates):
        # No JSON at all, only header lines that do not cover every code: generation stopped inside
        # the header (max_time). The codes it already answered Y are the model's decision.
        partial = _partial_header_yes(header_text, active_codes(include_rare))
        if partial:
            decided, level = partial, "header_partial"
            info["code_source"], info["header_partial"] = "header", True
    info["parse"] = level

    hazards = {}
    excluded = "header_n" if info["code_source"] == "header" else "not_in_override"
    for token, fields in candidates:
        code = _canonical_code(token)
        if code is None:
            blank = token is None or (isinstance(token, str) and not token.strip())
            reason = "not_an_item" if fields is None else "missing_code" if blank else "unknown_code"
        elif code in RARE_CODES and not include_rare:
            reason = "rare_code"
            info["rare_dropped"].append(code)
        elif decided is not None and code not in decided:
            reason = excluded
        elif code in hazards:
            reason = "duplicate_code"
        elif len(hazards) >= max_hazards:
            reason = "over_max"
        else:
            try:
                hazards[code] = _build_item(code, fields, index, max_refs, info)
            except Exception:  # whatever is wrong with the fields, the code itself is usable
                hazards[code] = _minimal_item(code)
                info["n_text_replaced"] += 2
            continue
        info["dropped"].append([reason, _short(token)])
    from_body = len(hazards)
    # Decided codes the body said nothing usable about: the code is kept, with the generic sentences.
    # Items the model wrote come first, so with more decided codes than slots those are the ones kept.
    for code in decided or ():
        if code in hazards:
            continue
        if len(hazards) >= max_hazards:
            info["dropped"].append(["over_max", code])
            continue
        try:
            hazards[code] = _build_item(code, None, index, max_refs, info)
        except Exception:
            hazards[code] = _minimal_item(code)
            info["n_text_replaced"] += 2
        info["n_filled"] += 1
    if info["code_source"] == "header":
        # A missing item is a contradiction only when the body is complete; a cut-off body just ends early.
        info["header_conflict"] = (any(reason == excluded for reason, _ in info["dropped"])
                                   or (info["n_filled"] > 0 and level in ("clean", "extracted")))

    item_like = any(fields is not None for _, fields in candidates)       # [null] or [3] is not hazard content
    info["signalled_hazard"] = signal == "hazard" or item_like or hazard_like
    if hazards:
        line = _hazard_line(image_id, hazards)
        info["state_conflict"] = signal == "no_visible_hazard" and (decided is None or from_body > 0)
        info["salvaged"] = level in ("repaired", "pattern", "header_partial")
    else:
        scene_text, cut = clean_text(scene, EVIDENCE_MAX)
        info["n_clipped"] += cut
        info["scene_fallback"] = not scene_text
        line = _clear_line(image_id, scene_text or FALLBACK_SCENE)
        # With a decided code set an empty line is the decision itself, not a hazard that was lost.
        info["fell_back"] = info["signalled_hazard"] and decided is None
    return line


def _last_resort(image_id, raw, cfg, codes_override=None):
    """If the normal path itself fails: the decided codes (override, else a complete header), else
    codes found by pattern alone, with generic sentences."""
    try:
        include_rare, max_hazards, _ = _settings(cfg)
        if isinstance(raw, (bytes, bytearray)):
            raw = bytes(raw).decode("utf-8", errors="replace")
        try:
            decided = _decided_codes(codes_override, include_rare, max_hazards, _new_info())
        except Exception:
            decided = None
        if decided is None and isinstance(raw, str):
            header, _ = split_header(_header_source(raw), active_codes(include_rare))
            if header is not None:
                decided = [code for code, yes in header.items() if yes][:max_hazards]
        hazards = {}
        if decided is not None:
            hazards = {code: _minimal_item(code) for code in decided}
        elif isinstance(raw, str):
            for token, _ in _salvage(raw[:_MAX_RAW_CHARS])[1]:
                code = _canonical_code(token)
                if code and (include_rare or code not in RARE_CODES) and code not in hazards and len(hazards) < max_hazards:
                    hazards[code] = _minimal_item(code)
        return _hazard_line(image_id, hazards) if hazards else _clear_line(image_id)
    except Exception:
        return _clear_line(image_id)


def _checked(line, info):
    """The line itself when it passes the self-check; otherwise a line that is valid by construction."""
    image_id = line["image_id"]
    id_ok = isinstance(image_id, str) and _HEX32.fullmatch(image_id) is not None
    info["bad_image_id"] = not id_ok       # nothing can make such a line valid; the id is written as given
    probe = line if id_ok else dict(line, image_id="0" * 32)
    problem = line_problem(probe)
    if problem:
        info["selfcheck"] = problem
        codes = [code for code in line.get("hazards", {}) if code in ALL_CODES][:MAX_HAZARDS]
        line = _hazard_line(image_id, {code: _minimal_item(code) for code in codes}) if codes else _clear_line(image_id)
        if line_problem(line if id_ok else dict(line, image_id="0" * 32)):
            line = _clear_line(image_id)
        info["scene_fallback"] = line["status"] != "hazard"
    info["status"] = line["status"]
    info["codes"] = list(line["hazards"])
    if line["status"] != "hazard":
        info["salvaged"] = info["state_conflict"] = False
        info["fell_back"] = info["fell_back"] or bool(problem and info["signalled_hazard"])
    return line


def to_line(image_id, raw, cfg=None, laws=None, codes_override=None):
    """One submission line for one photo. Never raises; the line is valid whatever `raw` is.

    raw   the model's text, an already-parsed object, or None when there is no output.
    cfg   RuntimeConfig (include_rare_codes, max_hazards, max_refs); None means the defaults.
    laws  LawIndex; None means the ids packaged in law_defaults.json.
    codes_override  the code set decided outside (list, tuple, set or numpy array of code names, or
          {code: bool}); see _decided_codes for the shapes that are refused and flagged.
          None lets the answer decide: its Y/N header when complete, otherwise its JSON items
          (and when there is no JSON at all, the Y lines of an incomplete header).
          The line then holds exactly these codes (minus unknown names, rare codes while they are
          switched off, and codes beyond max_hazards in the given order): sentences come from the
          JSON item of the code, or are the generic ones when there is none.
    Returns (line, info); see _new_info() for the info fields.
    """
    info = _new_info()
    if not isinstance(image_id, (str, int)) or isinstance(image_id, bool):
        image_id = str(image_id)
    try:
        line = _to_line(image_id, raw, cfg, laws, info, codes_override)
    except Exception as exc:   # last line of defence: one odd output must not cost the whole run
        info["internal_error"] = type(exc).__name__
        line = _last_resort(image_id, raw, cfg, codes_override)
        info["scene_fallback"] = line["status"] != "hazard"
    try:
        return _checked(line, info), info
    except Exception as exc:
        info["internal_error"] = info["internal_error"] or type(exc).__name__
        info["status"], info["codes"] = "no_visible_hazard", []
        return _clear_line(image_id), info


# ----------------------------------------------------------------------------------------------
# Whole run.

def _new_summary():
    return {
        "n_total": 0,
        "n_hazard": 0,
        "n_no_visible": 0,
        "n_missing_output": 0,              # no output at all for the photo (None or blank)
        "n_parse_failed": 0,                # text that is not JSON even after removing what surrounds it
        "n_salvaged": 0,                    # of those, photos that still kept at least one hazard item
        "n_fell_back_to_no_visible": 0,     # hazard signalled, but NO item could be saved
        "n_state_conflict": 0,              # said no_visible_hazard, listed usable items (written as hazard)
        "n_header_used": 0,                 # photos whose code set came from a complete Y/N header
        "n_header_partial": 0,              # no JSON, incomplete header: its Y lines decided (generation cut inside it)
        "n_filled_from_header": 0,          # header-Y codes without a body item (generic sentences written)
        "n_header_body_conflict": 0,        # header decided, and a complete body listed a different code set
        "n_override_used": 0,               # photos whose code set was given by the caller
        "n_filled_from_override": 0,        # caller-decided codes without a body item (generic sentences written)
        "n_override_ignored": 0,            # code sets given in an unusable shape (must be 0)
        "n_items_kept": 0,
        "n_items_dropped": {},              # reason -> count
        "rare_codes_dropped": {},           # code -> count
        "n_clipped": 0,
        "n_text_replaced": 0,
        "n_refs_dropped": 0,
        "n_refs_default": 0,
        "n_scene_fallback": 0,
        "n_selfcheck_failed": 0,            # must be 0
        "n_internal_errors": 0,             # must be 0
        "n_bad_image_ids": 0,
        "n_duplicate_manifest_ids": 0,
        "n_unused_raw": 0,                  # raw outputs whose id is not in the manifest
        "parse": {},                        # level -> count
        "codes": {},                        # code -> photos
        "fell_back_ids": [],
        "selfcheck_failed_ids": [],
        "laws_source": "",
        "schema_check": "",
    }


def _bump(table, key, amount=1):
    table[key] = table.get(key, 0) + amount


def _add(summary, image_id, info):
    summary["n_total"] += 1
    summary["n_hazard" if info["status"] == "hazard" else "n_no_visible"] += 1
    summary["n_missing_output"] += info["parse"] == "missing"
    summary["n_parse_failed"] += info["parse"] in ("repaired", "pattern", "failed", "header_partial")
    summary["n_salvaged"] += info["salvaged"]
    summary["n_state_conflict"] += info["state_conflict"]
    if info["code_source"] == "header":
        summary["n_header_partial" if info["header_partial"] else "n_header_used"] += 1
        summary["n_filled_from_header"] += info["n_filled"]
        summary["n_header_body_conflict"] += info["header_conflict"]
    elif info["code_source"] == "override":
        summary["n_override_used"] += 1
        summary["n_filled_from_override"] += info["n_filled"]
    summary["n_override_ignored"] += info["override_ignored"]
    summary["n_items_kept"] += len(info["codes"])
    for reason, _ in info["dropped"]:
        _bump(summary["n_items_dropped"], reason)
    for code in info["rare_dropped"]:
        _bump(summary["rare_codes_dropped"], code)
    for key in ("n_clipped", "n_text_replaced", "n_refs_dropped", "n_refs_default"):
        summary[key] += info[key]
    summary["n_scene_fallback"] += info["scene_fallback"] and info["status"] != "hazard"
    summary["n_internal_errors"] += bool(info["internal_error"])
    summary["n_bad_image_ids"] += info["bad_image_id"]
    _bump(summary["parse"], info["parse"])
    for code in info["codes"]:
        _bump(summary["codes"], code)
    if info["fell_back"]:
        summary["n_fell_back_to_no_visible"] += 1
        summary["fell_back_ids"].append(image_id)
    if info["selfcheck"]:
        summary["n_selfcheck_failed"] += 1
        summary["selfcheck_failed_ids"].append(image_id)


def finalize(manifest_ids, raw_by_id, cfg=None, laws=None, codes_by_id=None):
    """Lines for a whole run: exactly one valid line per manifest id, in manifest order. Never raises.

    raw_by_id maps image_id to the raw output; ids without an entry get a no_visible_hazard line.
    codes_by_id maps image_id to a code set decided outside (see to_line's codes_override); an id
    without an entry, or with None, is decided by its own answer. A codes_by_id that is not a
    mapping (e.g. a list in manifest order) is a wiring mistake: every photo is decided by its own
    answer and counted in n_override_ignored.
    A manifest id listed twice gets one line (two lines for one id would both be void).
    Returns (lines, summary); see _new_summary() for the counters and format_summary() to print them.
    """
    summary = _new_summary()
    lines, seen = [], set()
    index = laws if laws is not None else _packaged_laws()
    summary["laws_source"] = str(getattr(index, "source", "custom"))
    summary["schema_check"] = "jsonschema" if _schema_validator() is not None else "builtin"
    lookup = getattr(raw_by_id, "get", None)
    if not callable(lookup):
        lookup = lambda _key: None             # not a mapping: every photo counts as "no output"
    decided = getattr(codes_by_id, "get", None)
    if codes_by_id is None:
        decided = lambda _key: None            # nothing given: every photo is decided by its own answer
    elif not callable(decided):
        decided = lambda _key: _NOT_A_CODE_SET
    try:
        entries = list(manifest_ids)
    except Exception:
        entries = []
    for entry in entries:
        image_id = entry.get("image_id") if isinstance(entry, dict) else entry
        if not isinstance(image_id, (str, int)) or isinstance(image_id, bool):
            image_id = str(image_id)
        if image_id in seen:
            summary["n_duplicate_manifest_ids"] += 1
            continue
        seen.add(image_id)
        try:
            raw = lookup(image_id)
        except Exception:
            raw = None
        try:
            codes = decided(image_id)
        except Exception:
            codes = _NOT_A_CODE_SET
        line, info = to_line(image_id, raw, cfg, index, codes)
        lines.append(line)
        _add(summary, image_id, info)
    try:
        summary["n_unused_raw"] = sum(1 for key in raw_by_id if not (isinstance(key, (str, int)) and key in seen))
    except Exception:                          # raw_by_id is not iterable, or iterating it fails
        pass
    for name in ("n_items_dropped", "rare_codes_dropped", "parse", "codes"):
        summary[name] = dict(sorted(summary[name].items()))
    return lines, summary


def format_summary(summary):
    """The counters as a few Korean lines for the participant's log."""
    def table(name):
        return " · ".join(f"{key} {count}" for key, count in summary[name].items()) or "없음"

    rows = [
        f"후처리 요약: 전체 {summary['n_total']}장 = 위험 {summary['n_hazard']}장 + 위험없음 {summary['n_no_visible']}장"
        f" (기록한 위험 항목 {summary['n_items_kept']}개)",
        f"  모델 출력 없음 {summary['n_missing_output']}장 · JSON 파싱 실패 {summary['n_parse_failed']}장"
        f" · 그중 항목을 살린 사진 {summary['n_salvaged']}장",
        f"  위험 신호가 있었지만 항목을 하나도 못 살려 위험없음으로 내린 사진"
        f" (n_fell_back_to_no_visible): {summary['n_fell_back_to_no_visible']}장",
        f"  버린 항목: {table('n_items_dropped')}",
        f"  버린 희귀 코드: {table('rare_codes_dropped')}",
        f"  글자 수 자름 {summary['n_clipped']}건 · 기본 문장 대체 {summary['n_text_replaced']}건"
        f" · 버린 출처 {summary['n_refs_dropped']}건 · 기본 출처 사용 {summary['n_refs_default']}건"
        f" · 장면 기본 문장 {summary['n_scene_fallback']}장",
        f"  위험없음이라 하고 항목을 낸 사진(위험으로 기록) {summary['n_state_conflict']}장"
        f" · manifest 중복 id {summary['n_duplicate_manifest_ids']}건 · manifest 에 없는 출력 {summary['n_unused_raw']}건",
        f"  코드를 정한 쪽: Y/N 머리줄 {summary['n_header_used']}장 · 외부 지정 {summary['n_override_used']}장"
        f" · 중간에 끊긴 머리줄 {summary['n_header_partial']}장"
        f" · 본문에 항목이 없어 기본 문장으로 채운 코드: 머리줄 {summary['n_filled_from_header']}개"
        f", 외부 지정 {summary['n_filled_from_override']}개",
        f"  머리줄과 본문의 코드가 어긋난 사진 {summary['n_header_body_conflict']}장"
        f" · 형식이 맞지 않아 쓰지 못한 외부 지정 {summary['n_override_ignored']}건",
        f"  파싱 단계: {table('parse')}",
        f"  코드별 사진 수: {table('codes')}",
        f"  자체 검사({summary['schema_check']}) 실패 {summary['n_selfcheck_failed']}건"
        f" · 내부 오류 {summary['n_internal_errors']}건 · 형식이 틀린 image_id {summary['n_bad_image_ids']}건"
        f" · 법령 색인 {summary['laws_source']}",
    ]
    return "\n".join(rows)


def write_submission(output_dir, lines):
    """Write <output_dir>/submission.jsonl and nothing else. Returns its path.

    UTF-8 without BOM, one compact JSON object per line. Written directly, with no temporary file:
    any second entry left in the output folder voids the whole run (E06).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission.jsonl"
    chunks = []
    for line in lines:
        try:
            chunks.append(dump_line(line).encode("utf-8"))
        except (ValueError, UnicodeError):     # not a line built here: keep the file writable anyway
            chunks.append(json.dumps(line, separators=(",", ":"), default=str).encode("ascii"))
    payload = b"".join(chunk + b"\n" for chunk in chunks)
    # The kit accepts only a regular file with a single link. Whatever else has that name (a symlink,
    # a hard link, a FIFO, a folder, a read-only file) is removed first; a symlink is never followed.
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists() and (not path.is_file() or os.stat(path).st_nlink != 1 or not os.access(path, os.W_OK)):
        path.unlink()
    with open(path, "wb") as handle:
        handle.write(payload)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    return path


# ----------------------------------------------------------------------------------------------
# Command line. --build-defaults / --check-defaults are for the dev machine only.

def build_hazard_defaults(train_path):
    """Per code, the most frequent likelihood and severity score in the training labels."""
    counts = {code: ({}, {}) for code in ALL_CODES}
    n_photos = n_items = 0
    for row in Path(train_path).read_text(encoding="utf-8").split("\n"):
        if not row.strip():
            continue
        n_photos += 1
        for code, item in json.loads(row)["target"]["hazards"].items():
            n_items += 1
            for table, kind in zip(counts[code], ("likelihood", "severity")):
                _bump(table, item["risk_level"][kind]["score"])
    codes = {}
    for code in ALL_CODES:
        likelihood, severity = counts[code]
        if not likelihood:
            raise ValueError(f"학습 라벨에 {code} 항목이 없습니다")
        codes[code] = {
            "likelihood": min(likelihood, key=lambda score: (-likelihood[score], score)),
            "severity": min(severity, key=lambda score: (-severity[score], score)),
            "n": sum(likelihood.values()),
            "likelihood_counts": {str(score): likelihood[score] for score in sorted(likelihood)},
            "severity_counts": {str(score): severity[score] for score in sorted(severity)},
        }
    return {
        "version": 1,
        "rule": "per hazard code: the most frequent likelihood score and severity score in the training labels; "
                "ties go to the lower score",
        "source": {"labels": Path(train_path).name,
                   "labels_sha256": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
                   "n_photos": n_photos, "n_hazard_items": n_items},
        "codes": codes,
    }


def render_hazard_defaults(train_path):
    """Exact text of hazard_defaults.json (no timestamps: a rebuild is byte-identical)."""
    return json.dumps(build_hazard_defaults(train_path), ensure_ascii=False, indent=2) + "\n"


def _read_raw_file(path):
    """{image_id: raw} from a JSONL file of raw outputs (also reads baseline rows: sample_id + prediction).
    An id written twice keeps its first row that has an answer (a row with null or "" does not count)."""
    raw_by_id = {}
    for row in Path(path).read_text(encoding="utf-8").split("\n"):     # not splitlines(): model text may hold U+2028
        try:
            record = json.loads(row)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        image_id = _first(record, ("image_id", "sample_id", "id"), None)
        if isinstance(image_id, str) and _is_empty(raw_by_id.get(image_id)):
            raw_by_id[image_id] = _first(record, ("raw", "text", "output", "response", "prediction"), None)
    return raw_by_id


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="모델 원출력을 submission.jsonl 로 바꾼다")
    parser.add_argument("--input-dir", type=Path, help="manifest.jsonl 이 있는 폴더")
    parser.add_argument("--raw", type=Path, help="원출력 JSONL (한 줄에 {\"image_id\":..., \"raw\":...})")
    parser.add_argument("--output-dir", type=Path, help="submission.jsonl 을 쓸 폴더 (이 파일만 씀)")
    parser.add_argument("--laws", type=Path, help="laws.jsonl 경로 (없으면 law_defaults.json 의 조문만 사용)")
    parser.add_argument("--config", type=Path, help="kw_config.json 경로")
    parser.add_argument("--build-defaults", action="store_true", help="hazard_defaults.json 을 다시 만든다 (개발용)")
    parser.add_argument("--check-defaults", action="store_true", help="hazard_defaults.json 이 다시 만든 결과와 같은지 본다")
    parser.add_argument("--train", type=Path, help="train.jsonl 경로 (기본: kw.paths.TRAIN_JSONL)")
    args = parser.parse_args(argv)

    if args.build_defaults or args.check_defaults:
        if args.train is None:
            from kw import paths       # dev-only module, not shipped; imported here to keep the runtime graph clean
            args.train = paths.TRAIN_JSONL
        text = render_hazard_defaults(args.train)
        if args.check_defaults:
            same = HAZARD_DEFAULTS_PATH.is_file() and HAZARD_DEFAULTS_PATH.read_text(encoding="utf-8") == text
            print("hazard_defaults.json: " + ("다시 만든 결과와 같습니다" if same else "다시 만든 결과와 다릅니다 (--build-defaults 필요)"))
            return 0 if same else 1
        HAZARD_DEFAULTS_PATH.write_text(text, encoding="utf-8")
        print(f"저장: {HAZARD_DEFAULTS_PATH.name}")
        for code, row in json.loads(text)["codes"].items():
            print(f"  {code}: 가능성 {row['likelihood']} · 중대성 {row['severity']} (항목 {row['n']}개)")
        return 0

    if not (args.input_dir and args.raw and args.output_dir):
        parser.error("--input-dir, --raw, --output-dir 를 모두 주거나 --build-defaults 를 쓰세요")
    manifest = (args.input_dir / "manifest.jsonl").read_text(encoding="utf-8")
    ids = [json.loads(row)["image_id"] for row in manifest.split("\n") if row.strip()]
    laws = LawIndex.load(args.laws)
    lines, summary = finalize(ids, _read_raw_file(args.raw), RuntimeConfig.load(args.config), laws)
    path = write_submission(args.output_dir, lines)
    print(format_summary(summary))
    if laws.error and args.laws is not None:
        print(f"  주의: 법령 파일을 읽지 못해 law_defaults.json 의 조문만 사용했습니다 ({laws.error})")
    print(f"저장: {path.name} {len(lines)}줄")
    return 0


if __name__ == "__main__":
    sys.exit(main())
