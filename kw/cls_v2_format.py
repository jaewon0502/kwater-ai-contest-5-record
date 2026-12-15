"""Strings that training (session C) and the runtime / one-shot pipeline (sessions A, B) must share character for
character: 03_계획/다음학습_설계/학습입력_형식.md (FORMAT_VERSION). Standard library only; no file access except
the text-pass system prompt read by text_system_prompt(). Sessions A and B copy this file unchanged; session C
changes it and tells the planning session first.

* classification answer (LoRA_cls_v2): "분석: <analysis>\\n영역: <boxes>\\n" + the v1h header + the JSON;
* boxes: [x1,y1,x2,y2] integers 0..1000 relative to the oriented photo, joined by ", ", "없음" when none;
* header_start: where the header's first token is, so the Y/N positions are header_start + decision_steps;
* soft targets from two teachers (rule fixed here), the two-look crop and its text line;
* the text pass (LoRA_text): system prompt file, user text with capped law / requirement, one-line JSON answer.
  Which article and requirement go in is decided by session A's kw/rt/text_inputs.py (select_text_inputs; owned by
  session A, copied here unchanged after a sha256 check); this file only formats them.
* cls_v2-2 (11/30 night, answers to session A): PREFIX_TOKEN_CAP and close_prefix (what the runtime forces when the
  two prefix lines are not closed in time), crop_pixels (0..1000 -> pixel box), the two-look row (first region box,
  crop at CROP_MAX_PIXELS, user text, header-only answer).
"""
import math
import hashlib
import json
import re
from pathlib import Path

from kw.rt.codes import ALL_CODES, KOREAN_NAME, MAJOR_CODES

FORMAT_VERSION = "cls_v2-2"
ANALYSIS_PREFIX, BOXES_PREFIX, NONE_TEXT = "분석: ", "영역: ", "없음"
ANALYSIS_MIN, ANALYSIS_MAX, MAX_BOXES = 20, 200, 3
# judgement words and code names must not appear in the neutral observation that precedes the header
ANALYSIS_BANNED = tuple(sorted(set(ALL_CODES) | {KOREAN_NAME[c] for c in MAJOR_CODES}
                               | {"위험", "추락", "낙하", "비래", "감전", "화재", "폭발", "끼임", "협착", "미끄러짐"}))
BOX_KINDS = ("hazard_area", "person", "face", "plate", "text", "masked")
SOFT_P, SOFT_LO, SOFT_HI = 0.85, 0.75, 0.85
CROP_MARGIN, CROP_MIN_SIDE = 0.20, 0.25
CROP_MAX_PIXELS = 393216          # the two-look crop is fed at 384 visual tokens, as the full photo
PREFIX_TOKEN_CAP = 192            # runtime cap on the freely generated prefix lines (training rows stay far below it)
TEXT_SYSTEM_FILE = Path(__file__).resolve().parents[1] / "prompts" / "system_prompt_text_v1.txt"
TEXT_SYSTEM_SHA256 = "dbb7b17d8491f8656de72a0a1388eba670dcb86be4aed539c98bea31c438302b"   # tests/test_cls_v2_format.py checks the file against it
LAW_CAP, REQUIREMENT_CAP, EVIDENCE_CAP, PREVENTION_CAP = 600, 300, 240, 480
TEXT_INSTRUCTION = "이 위험의 판단 근거와 예방수칙을 JSON 한 줄로 답한다."
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


# ----------------------------------------------------------------------------- analysis and boxes

def check_analysis(text):
    """Problems of an analysis line (empty list = usable)."""
    if text is None:
        return []
    problems = []
    if not ANALYSIS_MIN <= len(text) <= ANALYSIS_MAX:
        problems.append(f"length {len(text)} not in {ANALYSIS_MIN}..{ANALYSIS_MAX}")
    if _CONTROL.search(text) or "[" in text or "]" in text:
        problems.append("newline, control character or bracket")
    hits = [w for w in ANALYSIS_BANNED if w in text]
    if hits:
        problems.append(f"banned words {hits}")
    return problems


def format_box(box):
    if len(box) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 1000 for v in box):
        raise ValueError(f"box {box!r} must be four integers 0..1000")
    x1, y1, x2, y2 = box
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"box {box!r} must have x1 < x2 and y1 < y2")
    return f"[{x1},{y1},{x2},{y2}]"


def format_boxes(boxes):
    if len(boxes) > MAX_BOXES:
        raise ValueError(f"at most {MAX_BOXES} boxes")
    return ", ".join(format_box(b) for b in boxes) if boxes else NONE_TEXT


def prefix_lines(analysis, boxes):
    """The two lines before the header, each ending with a newline."""
    problems = check_analysis(analysis)
    if problems:
        raise ValueError(f"analysis: {problems}")
    return f"{ANALYSIS_PREFIX}{analysis if analysis else NONE_TEXT}\n{BOXES_PREFIX}{format_boxes(boxes)}\n"


def build_cls_answer(analysis, boxes, header_text, json_text=""):
    """The LoRA_cls_v2 answer: prefix lines, the v1h header (ends with a newline), then the JSON (may be empty)."""
    if not header_text.endswith("\n"):
        raise ValueError("the header must end with a newline")
    return prefix_lines(analysis, boxes) + header_text + json_text


def close_prefix(generated):
    """The text the runtime forces after PREFIX_TOKEN_CAP tokens when the two prefix lines are not complete
    (generated = the answer text so far). "" when they are complete. Before the region line: "\n영역: 없음\n"
    (or "영역: 없음\n" right after the analysis newline); inside an unclosed region line: "\n" (its boxes are
    then read as none). The header follows directly."""
    if generated.count("\n") >= 2 and generated.endswith("\n"):
        return ""
    lines = generated.split("\n")
    if len(lines) >= 2 and lines[1].startswith(BOXES_PREFIX.rstrip()):
        return "\n"
    if generated.endswith("\n"):
        return f"{BOXES_PREFIX}{NONE_TEXT}\n"
    return f"\n{BOXES_PREFIX}{NONE_TEXT}\n"


def parse_boxes(line):
    """Boxes of a region line ("영역: [..], [..]" or "영역: 없음"); [] for "없음" or anything malformed."""
    body = line[len(BOXES_PREFIX):] if line.startswith(BOXES_PREFIX) else ""
    if body.strip() == NONE_TEXT:
        return []
    found = re.fullmatch(r"\[\d+,\d+,\d+,\d+\](, \[\d+,\d+,\d+,\d+\])*", body.strip())
    if not found:
        return []
    boxes = [[int(v) for v in m.split(",")] for m in re.findall(r"\[([0-9,]+)\]", body)]
    try:
        format_boxes(boxes)
    except ValueError:
        return []
    return boxes


def header_start(tokenizer, prefix):
    """Index (within the answer's tokens) of the header's first token: the token count of the prefix lines.
    ValueError unless the prefix tokenizes the same alone and followed by a header line (the boundary is the
    newline), which is what lets the runtime read Y/N at header_start + kw.rt.header.decision_steps."""
    def ids(text):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return list(getattr(encoded, "ids", encoded))
    alone = ids(prefix)
    probe = ids(prefix + f"{MAJOR_CODES[0]}: N\n")
    if probe[:len(alone)] != alone:
        raise ValueError("the prefix does not end on a token boundary before the header")
    return len(alone)


# ----------------------------------------------------------------------------- soft targets (two teachers)

def soft_target(p1, p2):
    """Target for a label-negative code when both teachers say P > SOFT_P; None otherwise (also when either teacher's
    P could not be read: None, "unknown")."""
    if p1 is None or p2 is None:
        return None
    low = min(float(p1), float(p2))
    if low <= SOFT_P:
        return None
    return round(SOFT_LO + (SOFT_HI - SOFT_LO) * (low - SOFT_P) / (1.0 - SOFT_P), 6)


def build_soft_targets(probs_a, probs_b, positives, source):
    """kw.soft_targets lines: probs_a / probs_b {sample_id: {code: P}} of two teachers that both passed the
    screen; positives {sample_id: set of label codes}. Only label-negative codes with both P > SOFT_P get a line."""
    out = []
    for sid in sorted(set(probs_a) & set(probs_b) & set(positives)):
        targets = {}
        for code in MAJOR_CODES:
            if code in positives[sid]:
                continue
            t = soft_target(probs_a[sid][code], probs_b[sid][code])
            if t is not None:
                targets[code] = t
        if targets:
            out.append({"sample_id": sid, "targets": targets, "source": source})
    return out


# ----------------------------------------------------------------------------- two-look crop

def crop_box(box):
    """hazard_area box (0..1000) grown by CROP_MARGIN per side and to at least CROP_MIN_SIDE, kept inside."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    w2, h2 = max(w * (1 + 2 * CROP_MARGIN), 1000 * CROP_MIN_SIDE), max(h * (1 + 2 * CROP_MARGIN), 1000 * CROP_MIN_SIDE)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1, ny1 = min(max(0.0, cx - w2 / 2), 1000 - min(w2, 1000)), min(max(0.0, cy - h2 / 2), 1000 - min(h2, 1000))
    return [int(round(nx1)), int(round(ny1)), int(round(min(1000, nx1 + w2))), int(round(min(1000, ny1 + h2)))]


def two_look_line(box):
    return f"두 번째 사진은 첫 사진의 {format_box(box)} 부분을 확대한 것이다."


def crop_pixels(box, width, height):
    """(left, top, right, bottom) pixels of a 0..1000 box on the EXIF-oriented photo: x1, y1 = floor(v * W / 1000),
    x2, y2 = ceil, clipped to the photo, at least 1 pixel each way (PIL Image.crop order)."""
    format_box(box)
    x1, y1, x2, y2 = box
    left, top = math.floor(x1 * width / 1000), math.floor(y1 * height / 1000)
    right, bottom = math.ceil(x2 * width / 1000), math.ceil(y2 * height / 1000)
    left, top = min(max(0, left), width - 1), min(max(0, top), height - 1)
    right, bottom = min(width, max(right, left + 1)), min(height, max(bottom, top + 1))
    return left, top, right, bottom


def two_look_crop(region_boxes, width, height):
    """(crop box 0..1000, pixel box) of the two-look row from the region line's FIRST box; None when there is no box
    (no second look). The crop is taken from the decoded photo in memory, not re-encoded, and fed with
    CROP_MAX_PIXELS."""
    if not region_boxes:
        return None
    grown = crop_box(region_boxes[0])
    return grown, crop_pixels(grown, width, height)


def two_look_user_text(crop, user_text):
    """User text of a two-look row: the crop line, then the classification user text. Images: [full photo, crop]."""
    return f"{two_look_line(crop)}\n{user_text}"


def two_look_answer(header_text):
    """The two-look answer is the v1h header alone (no prefix lines, no JSON): evidence and prevention come from the
    first pass and the text pass."""
    if not header_text.endswith("\n"):
        raise ValueError("the header must end with a newline")
    return header_text


# ----------------------------------------------------------------------------- text pass (LoRA_text)

def text_system_prompt():
    return TEXT_SYSTEM_FILE.read_text(encoding="utf-8")


def text_system_sha256():
    return hashlib.sha256(TEXT_SYSTEM_FILE.read_bytes()).hexdigest()


def _cap(text, cap):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= cap else text[:cap] + "…"


def text_pass_user_text(code, citation, law_text, requirement=""):
    if code not in MAJOR_CODES:
        raise ValueError(f"{code} is not a major code")
    lines = [f"위험 코드: {code}", f"관련 조문: {citation} {_cap(law_text, LAW_CAP)}".rstrip()]
    if requirement and str(requirement).strip():
        lines.append(f"조치 요건: {_cap(requirement, REQUIREMENT_CAP)}")
    lines.append(TEXT_INSTRUCTION)
    return "\n".join(lines)


def text_pass_messages(code, citation, law_text, requirement=""):
    """Chat messages of one text-pass call (the photo is the single image placeholder)."""
    return [{"role": "system", "content": text_system_prompt()},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": text_pass_user_text(code, citation, law_text, requirement)}]}]


def text_pass_answer(evidence, prevention):
    """The one-line JSON answer; ValueError when a field is empty, too long or has a newline / control character."""
    for name, value, cap in (("evidence", evidence, EVIDENCE_CAP), ("prevention", prevention, PREVENTION_CAP)):
        if not value or len(value) > cap or _CONTROL.search(value):
            raise ValueError(f"{name}: empty, over {cap} characters, or a control character")
    return json.dumps({"evidence": evidence, "prevention": prevention}, ensure_ascii=False)
