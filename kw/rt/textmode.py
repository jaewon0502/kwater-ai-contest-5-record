"""Text modes for score-decomposition submissions (03_계획/제출_역추정_계획.md) and text tests.

The leaderboard shows one number: Macro F1 x 70 plus the LLM-judge 30. Submitting the same
model twice with only the text changed splits that number, because the hazard codes (and so
the F1 part) stay identical. This module rewrites finished submission lines; it never touches
`status`, the hazard codes or `risk_level`, so classification is unchanged by construction.

    normal     lines unchanged
    min_text   every evidence / prevention / scene_evidence becomes MIN_TEXT, references removed
               -> score is close to F1 x 70 (an upper bound: a judge may still give 1 point)
    no_refs    references removed, texts kept -> difference to normal = citation points (of 6)
    min_scene  scene_evidence of no_visible_hazard photos becomes MIN_TEXT, everything else kept
               -> difference to normal = whether that text is judged at all
    augment    (Q19, 01_리서치/21_문장점수_개선안.md 8절 시험 1 ①+②) only appends fixed sentences:
               ① evidence without an outcome cue (OUTCOME_CUES) gets the outcome sentence of its code
                  (for "other", of the subtype its evidence names: OTHER_SUBTYPES);
               ② prevention without any measure noun of its cited article (MEASURES) gets that
                  article's measure, paraphrased.
               ③ (a sentence on what was checked, for no_visible_hazard photos) is left out on purpose.
               A text that would exceed its limit, or that does not end a sentence, is left as it is
               (model text is never cut). Everything except those two texts stays byte-identical,
               and a line that fails while being augmented is kept unchanged.
    min_evidence  (Q19 reading mode, Q8 ③) every hazard item's evidence becomes MIN_TEXT; prevention,
               references and no_visible_hazard lines unchanged -> difference to normal = evidence points
    min_lowconf   (Q19 reading mode, Q8 ④) for each hazard item r = P(Y) / threshold of its code, P(Y) the
               header probability recorded for that photo and code (the runner passes `probs`, the
               thresholds are kw.rt.header.effective_thresholds). Items with r strictly below the median
               r of every ranked item of the run get evidence and prevention MIN_TEXT; references and
               everything else unchanged -> do sentences of probably-wrong hazards earn points?
               Edge cases: ties with the median are kept (strictly below only, statistics.median, so
               an even count takes the mean of the two middle values); an item whose code has no finite
               recorded P(Y) or no threshold is not ranked, not counted in the median and kept; no
               ranked item -> nothing changes. Without thresholds apply() raises ValueError (the runner
               then writes the normal lines; tools/assemble_submission refuses that setting).
    Both reading modes keep status, codes, risk levels and references byte-identical; a line that
    fails, or that `check` rejects, keeps its normal text.
    caselib    (지금_할_일.md 제출 갈래 2번, 11/29) a casebook of fixed prevention sentences keyed by
               (hazard code, cited article id) (03_계획/사례집_v1.json, shipped verbatim as cfg.caselib_file).
               A hazard item whose first reference is a law article and whose (code, that article id) is in
               the casebook gets that prevention text, and its references become that one reference
               (the first one, unchanged). Any other item is left as it is. evidence, status, codes, risk
               levels, scene_evidence and no_visible_hazard lines stay byte-identical; a line that fails or
               that `check` rejects keeps its normal text. Without a casebook apply() raises ValueError
               (the runner then writes the normal lines; tools/assemble_submission refuses that setting).
    caselib2   (사례집 v2, 문장 갈래 11/29: 03_계획/사례집_v2_규칙.md, reference 02_검증/사례집_v2_도구/select_v2.py)
               cases keyed by id, chosen per hazard item by the words of its evidence: the first case of
               the item's code (casebook order) whose match holds ("any": one word present, "all": one
               word of every group, "not": none present). A chosen case with a text sets the item's
               prevention to it and its references to the case's 1-2 law articles in order (not cut to
               max_refs). A chosen "keep" case, no matching case, or an evidence equal to one of the
               runner's generic sentences (`generic`) leaves the item as it is. evidence, status, codes,
               risk levels, scene_evidence and no_visible_hazard lines stay byte-identical; a line that
               fails or that `check` rejects keeps its normal text. caselib stays as it was so the v1
               casebook build can be made again.
    caselib2_outcome  (outc27, 02_검증/토큰개선_20261130/outc27) caselib2, and then, for an item whose chosen text
               case carries an "outcome" sentence, that sentence is appended to the evidence (one space between)
               when the evidence has no OUTCOME_CUES word, ends a sentence and the joined text fits EVIDENCE_MAX.
               The case is chosen on the evidence as the model wrote it. Prevention and references are exactly those
               of caselib2; status, codes, risk levels, scene_evidence and no_visible_hazard lines stay byte-identical;
               the evidence only grows (the model's text stays in front, never cut). A casebook without "outcome"
               fields gives the caselib2 lines. caselib2 itself never reads "outcome".
               Gate `outcome_min_prob` (kw_config, a number in [0, 1]; 0.0 = no gate): above 0 the sentence is
               appended only when the photo's recorded header P(Y) of that code (`probs`, the numbers the runner
               hands min_lowconf) is a finite number of at least outcome_min_prob; an item with no such number
               gets no sentence. The value is fixed (0.5 in the 27B ZIP, outc27 verify/1_*), not fitted.
    caselib2_refs  (12/06, B200 J adapter, 02_검증/B200_결과분석_20261206/textjudge2) caselib2's case choice, but a chosen
               text case sets only the item's references (the case's 1-2 law articles in order); the prevention the
               model wrote stays. A blind judge proxy (Claude, photo seen, 40 pairs) scored the J adapter's own
               prevention above the casebook's and the casebook's references above the J run's. Keep cases, no
               matching case and generic evidence leave the item as caselib2 does; evidence, prevention, status,
               codes, risk levels, scene_evidence and no_visible_hazard lines stay byte-identical; a line that fails
               or that `check` rejects keeps its normal text. No outcome sentence is appended.

Generative-AI note (규정 231행, for the final report): the sentences and keyword lists of the augment
mode were drafted by a generative AI (Anthropic Claude, research step of 2026-11-28, 21번 문서 8절 and
its prototype) and are used here verbatim; this code was written with a coding agent (Claude Code).
The caselib casebook (45 prevention sentences, 03_계획/사례집_v1.json, 2026-11-29) was written by a generative
AI (Anthropic Claude, planning session) from the provided laws.jsonl articles; it is shipped and used verbatim.
The caselib2 casebook v2 (47 cases with their keyword lists, 03_계획/사례집_v2.json, 2026-11-29) and its reference
rule were written by a generative AI (Anthropic Claude Opus, Claude Code session of the 문장 갈래): the prevention
sentences from the same laws.jsonl, the keyword lists by reading training-label evidence and the evidence sentences
of the earlier 4B model (Qwen3-VL-4B-Instruct with our LoRA adapters: 3-fold validation and bench200 rehearsal
outputs); it is shipped and used verbatim. The caselib2_outcome casebook the 27B ZIP ships (submission_v1t/caselib_v2_outcome_clean.json, 2026-11-30,
big/make_outcome_casebook27.py) is v2 unchanged plus 45 outcome sentences written by a generative AI (Anthropic
Claude Opus, Claude Code) from v2's outcome proposals under a brief that forbade the KOSHA white papers, casebook
v3, the knowledge cards and the web, reading only the v2 file, its rule and check documents, laws.jsonl, the
runtime code and model outputs (cleanroom); EL-OVER is left out, as another review advised. The earlier caselib_v2_outcome.json stays in the repository
for the tests only.
They are fixed output sentences, not training labels. The measures paraphrase the provided laws.jsonl
(산업안전보건기준에 관한 규칙, 시행 2026-03-02); docs/CONTRACTS.md (2026-11-28, text mode augment) has the note.

Inference-safe: standard library and kw.rt.config only. Shipped inside the submission ZIP.
"""

import copy
import json
import math
import re
import statistics

from kw.rt.codes import ALL_CODES
from kw.rt.config import EVIDENCE_MAX, PREVENTION_MAX

AUGMENT = "augment"
MIN_EVIDENCE = "min_evidence"
MIN_LOWCONF = "min_lowconf"
CASELIB = "caselib"
CASELIB2 = "caselib2"
CASELIB2_OUTCOME = "caselib2_outcome"
CASELIB2_REFS = "caselib2_refs"
MODES = ("normal", "min_text", "no_refs", "min_scene", AUGMENT, MIN_EVIDENCE, MIN_LOWCONF, CASELIB, CASELIB2,
         CASELIB2_OUTCOME, CASELIB2_REFS)
CASEBOOK_MODES = (CASELIB, CASELIB2, CASELIB2_OUTCOME, CASELIB2_REFS)     # the modes that read cfg.caselib_file
CASEBOOK2_MODES = (CASELIB2, CASELIB2_OUTCOME, CASELIB2_REFS)             # the modes that read a version-2 casebook
RATIO_FLOOR = 1e-9           # thresholds below this count as this in P(Y) / threshold (= kw.rt.header.RATIO_FLOOR)

# One visible, non-whitespace character: valid under the kit schema's text pattern
# (at least one non-space code point, no control characters) and carries no content.
MIN_TEXT = "."

# --- augment ① : outcome sentence --------------------------------------------------------------
# Outcome cues of 21번 문서 2절 (17 words). Evidence holding any of them already says what can happen.
OUTCOME_CUES = ("수 있", "위험이", "우려", "넘어질", "떨어질", "추락", "끼일", "끼이", "감전", "맞을", "화재", "흡입",
                "깔릴", "말려", "미끄러", "걸려", "부딪")
OUTCOME = {
    "fall_height": "작업자가 이곳을 지나거나 작업하다가 아래로 떨어질 수 있다.",
    "slip_trip": "지나가는 작업자가 발이 걸리거나 미끄러져 넘어질 수 있다.",
    "caught_in_machine": "가동 중에 손이나 옷이 구동부에 끼이거나 말려 들어갈 수 있다.",
    "struck_by_lifting": "물체가 떨어지거나 날아오면 아래나 주변의 작업자가 맞을 수 있다.",
    "electrical_energy": "작업자가 충전부나 손상된 전선에 닿으면 감전될 수 있다.",
    "fire_explosion": "불티나 열이 주변 가연물에 옮겨 붙으면 화재로 번질 수 있다.",
    "chemical_exposure": "작업자가 분진이나 흄을 들이마시거나 피부에 닿을 수 있다.",
}
# "other": the first subtype whose keyword occurs in the evidence, in this order; none -> OTHER_FALLBACK.
OTHER_SUBTYPES = (
    ("equipment", ("굴착기", "장비", "차량", "크레인", "지게차", "버킷", "붐", "작업반경", "반경", "롤러"),
     "장비가 움직이면 작업반경 안의 작업자가 부딪히거나 깔릴 수 있다."),
    ("excavation", ("굴착", "토사", "흙막이", "절토", "사면", "흙"),
     "굴착면이 무너지면 안쪽이나 가장자리의 작업자가 매몰되거나 깔릴 수 있다."),
    ("structure", ("기울", "휘", "꺾", "변형", "무너", "거푸집", "동바리", "벽체", "구조물", "비계", "가설"),
     "구조물이 더 기울거나 무너지면 주변 작업자가 맞거나 깔릴 수 있다."),
    ("rebar", ("철근 끝", "철근", "돌출"),
     "작업자가 넘어지거나 부딪히면 튀어나온 철근 끝에 찔릴 수 있다."),
)
OTHER_FALLBACK = ("fallback", "주변 작업자가 맞거나 부딪혀 다칠 수 있다.")

# --- augment ② : the cited article's measure -----------------------------------------------------
# article id -> (measure nouns of the article, one sentence paraphrasing its duty). A prevention that
# holds any noun of a cited article already names that article's measure.
MEASURES = {
    "OSH-43": (("난간", "울타리", "추락방망", "방망", "덮개", "표시"),
               "개구부와 끝부분에는 안전난간이나 뒤집히지 않는 고정 덮개를 설치하고 개구부임을 표시한다."),
    "OSH-3": (("바닥", "청결", "정리", "정돈", "치우", "치워", "제거", "지탱", "고정", "넘어지지"),
              "작업장 바닥은 걸리거나 미끄러질 것이 없도록 정리해 깨끗하게 유지한다."),
    "OSH-14": (("방지망", "보호망", "방호선반", "출입금지", "출입을 금지", "출입 통제", "출입을 통제", "보호구", "안전모"),
               "물체가 떨어질 수 있는 범위는 출입금지구역으로 정하고 낙하물 방지망이나 방호선반을 설치한다."),
    "OSH-52": (("안전성 평가", "안전성을 평가", "구조검토", "구조 검토", "안전진단", "평가"),
               "기울거나 변형된 구조물은 작업 전에 구조검토 등 안전성 평가를 거쳐 보강하거나 해체한다."),
    "OSH-87": (("덮개", "울", "슬리브", "방호"),
               "회전축·벨트·체인 같은 구동부에는 덮개나 울을 설치한다."),
    "OSH-301": (("외함", "절연", "방호망", "울타리", "덮개", "폐쇄", "충전부"),
                "충전부는 폐쇄형 외함이나 절연덮개로 막아 작업자가 닿지 않게 한다."),
    "OSH-241": (("가연물", "가연성", "소화", "비산방지", "비산 방지", "방화포", "화재감시", "불티"),
                "화기작업 주변의 가연물은 치우거나 방화포로 덮고 소화기를 갖춘다."),
    "OSH-4-2": (("물을 뿌", "살수", "물 뿌", "흩날", "분진"),
                "분진이 날리는 곳에는 물을 뿌려 흩날림을 막는다."),
}
# The 제52조 sentence speaks of a leaning or deformed structure; it does not fit an "other" hazard whose
# evidence is about equipment or an excavation, so ② is skipped there.
STRUCTURE_ARTICLE = "OSH-52"
NO_STRUCTURE_SUBTYPES = ("equipment", "excavation")

# A text ends a sentence: final punctuation, optionally followed by closing quotes or brackets.
_SENTENCE_END = re.compile(r"""[.!?。！？…]["'”’)\]]*$""")
_KEPT_KEYS = ("schema_version", "image_id", "status", "hazards", "scene_evidence")


def apply(lines, mode="normal", check=None, probs=None, thresholds=None, casebook=None, generic=(),
          outcome_min_prob=0.0):
    """Return (new_lines, summary). Raises ValueError for an unknown mode, for min_lowconf
    without thresholds, and for caselib2_outcome with an outcome_min_prob outside [0, 1].

    check (augment, min_evidence, min_lowconf): optional function line -> "" when the line is valid,
    else a reason (kw.rt.postprocess.line_problem). A rewritten line it rejects is replaced by the
    unchanged line.
    probs, thresholds (min_lowconf; probs also caselib2_outcome): {image_id: {code: P(Y)}} recorded per photo
    (None = nothing recorded) and {code: threshold} (kw.rt.header.effective_thresholds).
    casebook (caselib, caselib2, caselib2_outcome, caselib2_refs): load_casebook_for(mode, ...) of the shipped casebook.
    generic (caselib2, caselib2_outcome, caselib2_refs): evidence texts the runner writes without the model (kw.rt.postprocess
    GENERIC_EVIDENCE values); an item with such an evidence is never rewritten.
    outcome_min_prob (caselib2_outcome only): the gate of the outcome sentence (outcome_gate; 0.0 = none).
    """
    if mode not in MODES:
        raise ValueError(f"unknown text mode {mode!r}; expected one of {MODES}")
    summary = {"mode": mode, "texts_replaced": 0, "references_removed": 0}
    if mode == "normal":
        return list(lines), summary
    if mode == AUGMENT:
        return _augment_all(lines, summary, check)
    if mode == MIN_EVIDENCE:
        return _min_evidence_all(lines, summary, check)
    if mode == MIN_LOWCONF:
        return _min_lowconf_all(lines, summary, check, probs, thresholds)
    if mode == CASELIB:
        return _caselib_all(lines, summary, check, casebook)
    if mode == CASELIB2:
        return _caselib2_all(lines, summary, check, casebook, generic)
    if mode == CASELIB2_OUTCOME:
        return _caselib2_all(lines, summary, check, casebook, generic, outcome=True, probs=probs,
                             min_prob=outcome_min_prob)
    if mode == CASELIB2_REFS:
        return _caselib2_all(lines, summary, check, casebook, generic, refs_only=True)
    out = []
    for line in lines:
        new = copy.deepcopy(line)
        hazards = new.get("hazards") or {}
        if mode == "min_text":
            for item in hazards.values():
                item["evidence"] = MIN_TEXT
                item["prevention"] = MIN_TEXT
                summary["texts_replaced"] += 2
                if "references" in item:
                    del item["references"]
                    summary["references_removed"] += 1
            if new.get("status") == "no_visible_hazard" and "scene_evidence" in new:
                new["scene_evidence"] = MIN_TEXT
                summary["texts_replaced"] += 1
        elif mode == "no_refs":
            for item in hazards.values():
                if "references" in item:
                    del item["references"]
                    summary["references_removed"] += 1
        elif mode == "min_scene":
            if new.get("status") == "no_visible_hazard" and "scene_evidence" in new:
                new["scene_evidence"] = MIN_TEXT
                summary["texts_replaced"] += 1
        out.append(new)
    return out, summary


# ----------------------------------------------------------------------------------------------
# augment

def other_subtype(evidence):
    """(subtype, outcome sentence) for an "other" hazard, chosen by the words of its evidence."""
    for name, words, sentence in OTHER_SUBTYPES:
        if any(word in evidence for word in words):
            return name, sentence
    return OTHER_FALLBACK


def has_outcome(evidence):
    return any(cue in evidence for cue in OUTCOME_CUES)


def cited_ids(item):
    """Law ids of an item's references, in order."""
    refs = item.get("references") or []
    return [ref.get("id") for ref in refs if isinstance(ref, dict) and isinstance(ref.get("id"), str)]


def _appended(text, sentence, cap):
    """(new text, reason). new text is text + " " + sentence, or None with the reason it is not."""
    if not _SENTENCE_END.search(text):
        return None, "no_sentence_end"
    joined = text + " " + sentence
    if len(joined) > cap:
        return None, "over_limit"
    return joined, ""


def _new_counts():
    return {
        "evidence_appended": 0,          # ① appended
        "evidence_has_outcome": 0,       # ① not needed: the evidence holds an outcome cue
        "evidence_no_sentence": 0,       # ① no sentence for the code (rare codes)
        "prevention_appended": 0,        # ② appended
        "prevention_has_measure": 0,     # ② not needed: a measure noun of a cited article is there
        "prevention_no_article": 0,      # ② no cited article has a measure sentence
        "prevention_skip_other": 0,      # ② skipped: "other" about equipment / excavation citing 제52조
        "skipped_over_limit": 0,         # ① or ② not appended: the text would exceed its limit
        "skipped_no_sentence_end": 0,    # ① or ② not appended: the text does not end a sentence
        "lines_changed": 0,
        "lines_kept_on_error": 0,        # an exception, a changed field or the check kept the line unchanged
        "other_subtypes": {},            # "other" items by subtype (① and ② both use it)
    }


def _augment_item(code, item, counts):
    """Append ① and ② to one hazard item in place."""
    evidence, prevention = item["evidence"], item["prevention"]
    if not isinstance(evidence, str) or not isinstance(prevention, str):
        raise TypeError("evidence and prevention must be strings")
    subtype = None
    if code == "other":
        subtype, outcome = other_subtype(evidence)
        counts["other_subtypes"][subtype] = counts["other_subtypes"].get(subtype, 0) + 1
    else:
        outcome = OUTCOME.get(code)
    # ①
    if has_outcome(evidence):
        counts["evidence_has_outcome"] += 1
    elif not outcome:
        counts["evidence_no_sentence"] += 1
    else:
        new, why = _appended(evidence, outcome, EVIDENCE_MAX)
        if new is None:
            counts["skipped_" + why] += 1
        else:
            item["evidence"] = new
            counts["evidence_appended"] += 1
    # ②
    cited = [law_id for law_id in cited_ids(item) if law_id in MEASURES]
    if not cited:
        counts["prevention_no_article"] += 1
    elif any(word in prevention for law_id in cited for word in MEASURES[law_id][0]):
        counts["prevention_has_measure"] += 1
    elif code == "other" and cited[0] == STRUCTURE_ARTICLE and subtype in NO_STRUCTURE_SUBTYPES:
        counts["prevention_skip_other"] += 1
    else:
        new, why = _appended(prevention, MEASURES[cited[0]][1], PREVENTION_MAX)
        if new is None:
            counts["skipped_" + why] += 1
        else:
            item["prevention"] = new
            counts["prevention_appended"] += 1


def _only_texts_grew(old, new):
    """True when new equals old except for evidence / prevention texts that start with the old text."""
    if not isinstance(new, dict) or list(new) != list(old):
        return False
    for key in old:
        if key != "hazards" and new[key] != old[key]:
            return False
    if list(new["hazards"]) != list(old["hazards"]):
        return False
    for code, item in old["hazards"].items():
        grown = new["hazards"][code]
        if list(grown) != list(item):
            return False
        for key, value in item.items():
            if key in ("evidence", "prevention"):
                cap = EVIDENCE_MAX if key == "evidence" else PREVENTION_MAX
                if not (isinstance(grown[key], str) and grown[key].startswith(value) and len(grown[key]) <= cap):
                    return False
            elif grown[key] != value:
                return False
    return True


def _augment_all(lines, summary, check):
    counts = _new_counts()
    out = []
    for line in lines:
        try:
            if not isinstance(line, dict) or line.get("status") != "hazard" or not line.get("hazards"):
                out.append(line)                     # no_visible_hazard and anything else: unchanged (no ③)
                continue
            trial = _new_counts()
            new = copy.deepcopy(line)
            for code, item in new["hazards"].items():
                _augment_item(code, item, trial)
            if new != line:
                if not _only_texts_grew(line, new) or (check is not None and check(new)):
                    raise ValueError("augmented line rejected")
            for key, value in trial.items():
                if key == "other_subtypes":
                    for name, n in value.items():
                        counts[key][name] = counts[key].get(name, 0) + n
                else:
                    counts[key] += value
            counts["lines_changed"] += new != line
            out.append(new if new != line else line)
        except Exception:
            counts["lines_kept_on_error"] += 1
            out.append(line)
    summary.update(counts)
    return out, summary


# ----------------------------------------------------------------------------------------------
# reading modes (Q19; Q8 ③ min_evidence, ④ min_lowconf): texts become MIN_TEXT, nothing else changes

def _is_hazard_line(line):
    return isinstance(line, dict) and line.get("status") == "hazard" and isinstance(line.get("hazards"), dict) \
        and bool(line["hazards"])


def _blank_all(lines, summary, check, keys_for):
    """Shared loop of the reading modes. keys_for(line index, code) -> the item keys set to MIN_TEXT
    (() keeps the item). Lines other than hazard lines are passed through; a hazard line whose rewrite
    raises (an item that is not an object, a text that is not a string) or that check rejects is kept
    unchanged. Only those texts are assigned, so every other field stays as it was."""
    counts = {"items": 0, "items_changed": 0, "lines_changed": 0, "lines_kept_on_error": 0}
    out = []
    for index, line in enumerate(lines):
        if not _is_hazard_line(line):
            out.append(line)
            continue
        counts["items"] += len(line["hazards"])
        try:
            new = copy.deepcopy(line)
            replaced = changed = 0
            for code, item in new["hazards"].items():
                keys = tuple(keys_for(index, code))
                for key in keys:
                    if not isinstance(item[key], str):
                        raise TypeError(f"{key} must be a string")
                    item[key] = MIN_TEXT
                replaced += len(keys)
                changed += item != line["hazards"][code]
            if new != line and check is not None and check(new):
                raise ValueError("rewritten line rejected")
        except Exception:
            counts["lines_kept_on_error"] += 1
            out.append(line)
            continue
        summary["texts_replaced"] += replaced
        counts["items_changed"] += changed
        counts["lines_changed"] += new != line
        out.append(new if new != line else line)
    summary.update(counts)
    return out, summary


def _min_evidence_all(lines, summary, check):
    return _blank_all(lines, summary, check, lambda _index, _code: ("evidence",))


def ratio(p, threshold):
    """P(Y) / max(threshold, RATIO_FLOOR) (kw.rt.header.threshold_codes ranks with the same number), or
    None when either is not a finite real number (bool and numeric strings excluded)."""
    try:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (p, threshold)):
            return None
        p, threshold = float(p), float(threshold)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(p) and math.isfinite(threshold)):
        return None
    return p / max(threshold, RATIO_FLOOR)


def item_ratios(lines, probs, thresholds):
    """({(line index, code): r} for every hazard item that can be ranked, number of items that cannot).
    An item cannot be ranked when its photo has no recorded probabilities, its code has no number in
    them, or its code has no threshold."""
    ratios, unranked = {}, 0
    for index, line in enumerate(lines):
        if not _is_hazard_line(line):
            continue
        try:
            photo = probs.get(line.get("image_id")) if isinstance(probs, dict) else None
        except TypeError:                                     # an image_id that cannot be a key
            photo = None
        for code in line["hazards"]:
            value = None
            if isinstance(photo, dict) and code in thresholds:
                value = ratio(photo.get(code), thresholds[code])
            if value is None:
                unranked += 1
            else:
                ratios[(index, code)] = value
    return ratios, unranked


def _min_lowconf_all(lines, summary, check, probs, thresholds):
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError("text mode min_lowconf needs header thresholds (P(Y) / threshold ranks the items)")
    lines = list(lines)
    ratios, unranked = item_ratios(lines, probs, thresholds)
    median = statistics.median(ratios.values()) if ratios else None
    low = {key for key, value in ratios.items() if value < median} if ratios else set()
    out, summary = _blank_all(lines, summary, check,
                              lambda index, code: ("evidence", "prevention") if (index, code) in low else ())
    summary.update(items_ranked=len(ratios), items_unranked=unranked, median_ratio=median, items_below_median=len(low))
    return out, summary


# ----------------------------------------------------------------------------------------------
# caselib

_CASE_CODE = re.compile(r"^[a-z_]{1,40}$")
_CASE_ARTICLE = re.compile(r"^OSH-[1-9][0-9]{0,3}(-[1-9][0-9]{0,2})?$")      # the ids kw.rt.laws writes
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def load_casebook(source):
    """Casebook -> {(code, article id): prevention}. `source` is a path (str or os.PathLike) or the parsed
    JSON object ({"cases": [{"code", "article", "prevention", ...}, ...]}, other keys ignored). Raises
    ValueError for a malformed file: not a JSON object, no case list, a code that is not a hazard code of
    kw.rt.codes, an article id not of the OSH-N / OSH-N-M form, a prevention that is not a trimmed
    single-line text of 1..PREVENTION_MAX characters, or the same (code, article) twice."""
    if isinstance(source, dict):
        data = source
    elif isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
    else:
        raise ValueError(f"casebook: expected a JSON object, got {type(source).__name__}")
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("casebook: no case list")
    book = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"casebook case {index}: not an object")
        code, article, text = case.get("code"), case.get("article"), case.get("prevention")
        if not isinstance(code, str) or not _CASE_CODE.fullmatch(code) or code not in ALL_CODES:
            raise ValueError(f"casebook case {index}: bad code {code!r}")
        if not isinstance(article, str) or not _CASE_ARTICLE.fullmatch(article):
            raise ValueError(f"casebook case {index}: bad article {article!r}")
        if not isinstance(text, str) or not text.strip() or text != text.strip() or _CONTROL.search(text) \
                or len(text) > PREVENTION_MAX:
            raise ValueError(f"casebook case {index}: prevention must be a trimmed single-line text of 1..{PREVENTION_MAX} characters")
        if (code, article) in book:
            raise ValueError(f"casebook case {index}: ({code}, {article}) appears twice")
        book[(code, article)] = text
    return book


def _first_law_id(item):
    """The id of the item's first reference when that reference is a law article, else None."""
    refs = item.get("references")
    if isinstance(refs, list) and refs and isinstance(refs[0], dict) and refs[0].get("kind") == "law" \
            and isinstance(refs[0].get("id"), str):
        return refs[0]["id"]
    return None


def _caselib_all(lines, summary, check, casebook):
    if not casebook:
        raise ValueError("text mode caselib needs a casebook (kw_config caselib_file)")
    counts = {"items": 0, "items_in_casebook": 0, "items_changed": 0, "references_trimmed": 0,
              "lines_changed": 0, "lines_kept_on_error": 0}
    out = []
    for line in lines:
        if not _is_hazard_line(line):
            out.append(line)
            continue
        counts["items"] += len(line["hazards"])
        try:
            new = copy.deepcopy(line)
            found = changed = trimmed = replaced = 0
            for code, item in new["hazards"].items():
                if not isinstance(item, dict):
                    raise TypeError("hazard item must be an object")
                text = casebook.get((code, _first_law_id(item)))
                if text is None:
                    continue
                found += 1
                if not isinstance(item.get("prevention"), str):
                    raise TypeError("prevention must be a string")
                if item["prevention"] != text:
                    item["prevention"] = text
                    replaced += 1
                if len(item["references"]) != 1:
                    trimmed += len(item["references"]) - 1
                    item["references"] = item["references"][:1]
                changed += item != line["hazards"][code]
            if new != line and check is not None and check(new):
                raise ValueError("rewritten line rejected")
        except Exception:
            counts["lines_kept_on_error"] += 1
            out.append(line)
            continue
        summary["texts_replaced"] += replaced
        summary["references_removed"] += trimmed
        counts["items_in_casebook"] += found
        counts["items_changed"] += changed
        counts["references_trimmed"] += trimmed
        counts["lines_changed"] += new != line
        out.append(new if new != line else line)
    summary.update(counts)
    return out, summary


# ----------------------------------------------------------------------------------------------
# caselib2

_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_MATCH_KEYS = ("any", "all", "not")


def _word_list(value):
    return isinstance(value, list) and bool(value) and all(isinstance(w, str) and w and not _CONTROL.search(w) for w in value)


def load_casebook2(source, outcome=False):
    """Casebook v2 -> {"version": 2, "by_code": {code: (case, ...)}, "articles": (article ids, sorted), "n": cases}.
    outcome=True (text mode caselib2_outcome) also keeps each text case's optional "outcome" sentence as
    case["outcome"] (None when absent) and refuses one that is not a trimmed single-line text of 1..EVIDENCE_MAX
    characters ending a sentence, or an "outcome" on a keep case. outcome=False reads exactly what it read before.
    Each case keeps id, code, match ({"any": [...], "all": [[...], ...], "not": [...]}), keep (bool),
    prevention and articles (tuple). `source` is a path or the parsed JSON object ({"cases": [...]}, other keys
    ignored). Raises ValueError for a malformed file: not a JSON object, no case list, a case that is not an
    object, an id that is missing, repeated or not [A-Za-z0-9_-], a code that is not a hazard code of
    kw.rt.codes, a match without any/all or with an empty or non-string word, an unknown key in match, an
    "action" other than "keep", and for a text case a prevention that is not a trimmed single-line text of
    1..PREVENTION_MAX characters or articles that are not 1-2 distinct OSH-N / OSH-N-M ids with
    article == articles[0]."""
    if isinstance(source, dict):
        data = source
    elif isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
    else:
        raise ValueError(f"casebook: expected a JSON object, got {type(source).__name__}")
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("casebook: no case list")
    by_code, seen, articles = {}, set(), set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"casebook case {index}: not an object")
        cid, code, match = case.get("id"), case.get("code"), case.get("match")
        if not isinstance(cid, str) or not _CASE_ID.fullmatch(cid) or cid in seen:
            raise ValueError(f"casebook case {index}: missing, repeated or malformed id {cid!r}")
        seen.add(cid)
        if not isinstance(code, str) or not _CASE_CODE.fullmatch(code) or code not in ALL_CODES:
            raise ValueError(f"casebook case {cid}: bad code {code!r}")
        if not isinstance(match, dict) or set(match) - set(_MATCH_KEYS) or not (match.get("any") or match.get("all")):
            raise ValueError(f"casebook case {cid}: match needs any or all, and only any / all / not")
        for key in ("any", "not"):
            if key in match and not _word_list(match[key]):
                raise ValueError(f"casebook case {cid}: bad {key} list")
        if "all" in match and not (isinstance(match["all"], list) and match["all"] and all(_word_list(g) for g in match["all"])):
            raise ValueError(f"casebook case {cid}: bad all groups")
        action = case.get("action")
        if action not in (None, "keep"):
            raise ValueError(f"casebook case {cid}: action must be absent or \"keep\", got {action!r}")
        entry = {"id": cid, "code": code, "keep": action == "keep",
                 "match": {"any": tuple(match.get("any") or ()), "all": tuple(tuple(g) for g in match.get("all") or ()),
                           "not": tuple(match.get("not") or ())},
                 "prevention": None, "articles": ()}
        if not entry["keep"]:
            text, arts = case.get("prevention"), case.get("articles")
            if not isinstance(text, str) or not text.strip() or text != text.strip() or _CONTROL.search(text) \
                    or len(text) > PREVENTION_MAX:
                raise ValueError(f"casebook case {cid}: prevention must be a trimmed single-line text of 1..{PREVENTION_MAX} characters")
            if not isinstance(arts, list) or not 1 <= len(arts) <= 2 \
                    or not all(isinstance(a, str) and _CASE_ARTICLE.fullmatch(a) for a in arts) \
                    or len(set(arts)) != len(arts) or case.get("article") != arts[0]:
                raise ValueError(f"casebook case {cid}: articles must be 1-2 distinct OSH ids and article = articles[0]")
            entry.update(prevention=text, articles=tuple(arts))
            articles.update(arts)
        if outcome:
            entry["outcome"] = _case_outcome(case, cid, entry["keep"])
        by_code.setdefault(code, []).append(entry)
    return {"version": 2, "by_code": {code: tuple(found) for code, found in by_code.items()},
            "articles": tuple(sorted(articles)), "n": len(cases)}


# The kit schema's forbidden characters (= kw.rt.postprocess.SCHEMA_FORBIDDEN; a test asserts they match) plus lone
# surrogates (not encodable as UTF-8): an outcome sentence holding one would make every line it is appended to fail
# postprocess.line_problem, so the loader refuses it.
_SCHEMA_FORBIDDEN = r"\u0000-\u001F\u007F-\u009F\u2028\u2029"
_OUTCOME_FORBIDDEN = re.compile("[" + _SCHEMA_FORBIDDEN + r"\uD800-\uDFFF]")


def _case_outcome(case, cid, keep):
    """The checked "outcome" sentence of one casebook v2 case, or None when it has none (caselib2_outcome only)."""
    text = case.get("outcome")
    if text is None:
        return None
    if keep:
        raise ValueError(f"casebook case {cid}: a keep case has no outcome sentence")
    if not isinstance(text, str) or not text.strip() or text != text.strip() or _OUTCOME_FORBIDDEN.search(text) \
            or len(text) > EVIDENCE_MAX or not _SENTENCE_END.search(text):
        raise ValueError(f"casebook case {cid}: outcome must be a trimmed single-line sentence of 1..{EVIDENCE_MAX} characters")
    return text


def load_casebook_for(mode, source):
    """The casebook of a casebook text mode, checked against the file's "version": caselib2 reads only a
    version-2 file (load_casebook2), caselib only a file that is not version 2 (load_casebook, unchanged), so a
    v1/v2 mix-up is refused by name instead of by an accident of the other format. Raises ValueError."""
    if mode not in CASEBOOK_MODES:
        raise ValueError(f"text mode {mode!r} reads no casebook")
    if isinstance(source, dict):
        data = source
    elif isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with open(source, encoding="utf-8") as handle:
            data = json.load(handle)
    else:
        raise ValueError(f"casebook: expected a JSON object, got {type(source).__name__}")
    version = data.get("version") if isinstance(data, dict) else None
    if mode in CASEBOOK2_MODES:
        if version != 2:
            raise ValueError(f"text mode {mode} reads a casebook with \"version\": 2, this one has {version!r}")
        return load_casebook2(data, outcome=mode == CASELIB2_OUTCOME)
    if version == 2:
        raise ValueError("text mode caselib reads a v1 casebook, this one is version 2 (text mode caselib2 reads it)")
    return load_casebook(data)


def casebook_articles(book):
    """Every law article id a loaded casebook can write (either format), sorted."""
    if isinstance(book, dict) and book.get("version") == 2:
        return list(book["articles"])
    return sorted({article for _code, article in book})


def casebook_size(book):
    return book["n"] if isinstance(book, dict) and book.get("version") == 2 else len(book)


def casebook_outcomes(book):
    """Number of cases with an outcome sentence in a casebook loaded for caselib2_outcome (0 for any other book)."""
    if not (isinstance(book, dict) and book.get("version") == 2):
        return 0
    return sum(1 for cases in book["by_code"].values() for case in cases if case.get("outcome"))


def _matches(match, text):
    if any(word in text for word in match["not"]):
        return False
    if match["any"] and not any(word in text for word in match["any"]):
        return False
    return all(any(word in text for word in group) for group in match["all"])


def choose_case(book, code, evidence):
    """The first case of `code` (casebook order) whose match holds on `evidence`, a keep case included, or None."""
    if not isinstance(evidence, str):
        return None
    for case in book["by_code"].get(code, ()):
        if _matches(case["match"], evidence):
            return case
    return None


_OUTCOME_COUNTS = ("evidence_appended", "evidence_has_outcome", "evidence_no_outcome_text", "skipped_over_limit",
                   "skipped_no_sentence_end", "skipped_no_prob", "skipped_below_min_prob")


def outcome_gate(value):
    """outcome_min_prob of caselib2_outcome as a float in [0, 1]. Raises ValueError for anything else (bool, a
    numeric string, NaN and the infinities included), so a bad setting never appends unchecked."""
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError
        gate = float(value)
    except (TypeError, OverflowError):
        raise ValueError(f"outcome_min_prob must be a number in [0, 1], got {value!r}") from None
    if not (math.isfinite(gate) and 0.0 <= gate <= 1.0):
        raise ValueError(f"outcome_min_prob must be a number in [0, 1], got {value!r}")
    return gate


def recorded_prob(probs, image_id, code):
    """The P(Y) recorded for one photo and code as a float, or None when there is none: no probabilities, no
    number for the code, a bool or a non-number, NaN or an infinity."""
    try:
        photo = probs.get(image_id) if isinstance(probs, dict) else None
    except TypeError:                                     # an image_id that cannot be a key
        photo = None
    value = photo.get(code) if isinstance(photo, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _append_outcome(item, case, local, prob, min_prob):
    """caselib2_outcome: append the chosen case's outcome sentence to item["evidence"] in place (see MODES).
    prob is recorded_prob of the item (read only when min_prob > 0)."""
    sentence = case.get("outcome")
    evidence = item.get("evidence")
    if not isinstance(evidence, str):
        raise TypeError("evidence must be a string")
    if not sentence:
        local["evidence_no_outcome_text"] += 1
    elif has_outcome(evidence):
        local["evidence_has_outcome"] += 1
    else:
        joined, why = _appended(evidence, sentence, EVIDENCE_MAX)
        if joined is None:
            local["skipped_" + why] += 1
        elif min_prob > 0 and prob is None:
            local["skipped_no_prob"] += 1
        elif min_prob > 0 and prob < min_prob:
            local["skipped_below_min_prob"] += 1
        else:
            item["evidence"] = joined
            local["evidence_appended"] += 1


def _caselib2_all(lines, summary, check, casebook, generic, outcome=False, probs=None, min_prob=0.0, refs_only=False):
    if not (isinstance(casebook, dict) and casebook.get("version") == 2 and casebook.get("by_code")):
        raise ValueError("text mode caselib2 needs a casebook v2 (kw_config caselib_file)")
    generic = frozenset(text for text in (generic or ()) if isinstance(text, str))
    counts = {"items": 0, "items_changed": 0, "items_kept_no_case": 0, "items_kept_keep_rule": 0,
              "items_kept_generic": 0, "lines_changed": 0, "lines_kept_on_error": 0}
    if outcome:
        min_prob = outcome_gate(min_prob)
        summary["outcome_min_prob"] = min_prob
        counts.update((key, 0) for key in _OUTCOME_COUNTS)
    by_case = {}
    out = []
    for line in lines:
        if not _is_hazard_line(line):
            out.append(line)
            continue
        counts["items"] += len(line["hazards"])
        try:
            new = copy.deepcopy(line)
            local = {"items_changed": 0, "items_kept_no_case": 0, "items_kept_keep_rule": 0, "items_kept_generic": 0}
            if outcome:
                local.update((key, 0) for key in _OUTCOME_COUNTS)
            picked = []
            for code, item in new["hazards"].items():
                if not isinstance(item, dict):
                    raise TypeError("hazard item must be an object")
                evidence = item.get("evidence")
                if isinstance(evidence, str) and evidence in generic:
                    local["items_kept_generic"] += 1
                    continue
                case = choose_case(casebook, code, evidence)
                if case is None:
                    local["items_kept_no_case"] += 1
                    continue
                picked.append(case["id"])
                if case["keep"]:
                    local["items_kept_keep_rule"] += 1
                    continue
                if not isinstance(item.get("prevention"), str):
                    raise TypeError("prevention must be a string")
                if not refs_only:
                    item["prevention"] = case["prevention"]
                item["references"] = [{"kind": "law", "id": article} for article in case["articles"]]
                if outcome:
                    prob = recorded_prob(probs, line.get("image_id"), code) if min_prob > 0 else None
                    _append_outcome(item, case, local, prob, min_prob)
                local["items_changed"] += item != line["hazards"][code]
            if outcome and not _evidence_only_grew(line, new):
                raise ValueError("evidence changed other than by appending")
            if refs_only and not _only_references_changed(line, new):
                raise ValueError("a text other than references changed")
            if new != line and check is not None and check(new):
                raise ValueError("rewritten line rejected")
        except Exception:
            counts["lines_kept_on_error"] += 1
            out.append(line)
            continue
        for key, value in local.items():
            counts[key] += value
        for cid in picked:
            by_case[cid] = by_case.get(cid, 0) + 1
        summary["texts_replaced"] += local["items_changed"]
        counts["lines_changed"] += new != line
        out.append(new if new != line else line)
    summary.update(counts)
    summary["by_case"] = dict(sorted(by_case.items()))
    return out, summary


def _evidence_only_grew(old, new):
    """caselib2_outcome guard: same codes in the same order, and every evidence either unchanged or the old text
    followed by more text within EVIDENCE_MAX."""
    if list(new.get("hazards") or {}) != list(old.get("hazards") or {}):
        return False
    for code, item in old["hazards"].items():
        before, after = item.get("evidence"), new["hazards"][code].get("evidence")
        if after != before and not (isinstance(after, str) and isinstance(before, str) and after.startswith(before + " ")
                                    and len(after) <= EVIDENCE_MAX):
            return False
    return True


def _only_references_changed(old, new):
    """caselib2_refs guard: same keys everywhere, and only hazard items' references differ."""
    if set(new) != set(old) or any(new[k] != old[k] for k in old if k != "hazards"):
        return False
    if list(new["hazards"]) != list(old["hazards"]):
        return False
    for code, item in old["hazards"].items():
        after = new["hazards"][code]
        if set(after) - {"references"} != set(item) - {"references"}:
            return False
        if any(after[k] != item[k] for k in item if k != "references"):
            return False
    return True


def describe(summary):
    """One Korean line for the run log."""
    mode = summary.get("mode")
    if mode == CASELIB2_OUTCOME:
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 예방수칙·출처를 사례로 바꾼 항목 {summary['items_changed']}개, "
                f"판단 근거에 결과 구절을 붙인 항목 {summary['evidence_appended']}개 (이미 결과 단서 있음 {summary['evidence_has_outcome']}개, "
                f"글자 수 한도 {summary['skipped_over_limit']}개, 문장 끝 아님 {summary['skipped_no_sentence_end']}개, "
                f"P(Y) 문턱 {summary['outcome_min_prob']:g} 미만 {summary['skipped_below_min_prob']}개, "
                f"확률 기록 없음 {summary['skipped_no_prob']}개, "
                f"맞는 사례 없음 {summary['items_kept_no_case']}개, 유지 규칙 {summary['items_kept_keep_rule']}개, "
                f"대체 근거 {summary['items_kept_generic']}개, 쓰인 사례 {len(summary.get('by_case') or {})}종, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == CASELIB2_REFS:
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 출처를 사례의 조문으로 바꾼 항목 {summary['items_changed']}개, "
                f"예방수칙은 모델 문장 그대로 (맞는 사례 없음 {summary['items_kept_no_case']}개, 유지 규칙 {summary['items_kept_keep_rule']}개, "
                f"대체 근거 {summary['items_kept_generic']}개, 쓰인 사례 {len(summary.get('by_case') or {})}종, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == CASELIB2:
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 예방수칙·출처를 사례로 바꾼 항목 {summary['items_changed']}개 "
                f"(맞는 사례 없음 {summary['items_kept_no_case']}개, 유지 규칙 {summary['items_kept_keep_rule']}개, "
                f"대체 근거 {summary['items_kept_generic']}개, 쓰인 사례 {len(summary.get('by_case') or {})}종, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == CASELIB:
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 사례집에 있는 {summary['items_in_casebook']}개, "
                f"예방수칙을 바꾼 항목 {summary['items_changed']}개 (뺀 출처 {summary['references_trimmed']}개, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == AUGMENT:
        return (f"문장 모드 {mode}: 결과 문장 {summary['evidence_appended']}개 · 조문 조치 문장 "
                f"{summary['prevention_appended']}개 덧붙임 (글자 수 한도로 건너뜀 {summary['skipped_over_limit']}개, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == MIN_EVIDENCE:
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 {summary['items_changed']}개의 판단 근거를 비움 "
                f"(그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    if mode == MIN_LOWCONF:
        median = summary.get("median_ratio")
        return (f"문장 모드 {mode}: 위험 항목 {summary['items']}개 중 P(Y)÷임계값이 가운데값 "
                f"{'없음' if median is None else format(median, '.4g')}보다 낮은 {summary['items_below_median']}개의 "
                f"근거·예방수칙을 비움 (바뀐 항목 {summary['items_changed']}개, 확률 없는 항목 {summary['items_unranked']}개, "
                f"그대로 둔 줄 {summary['lines_kept_on_error']}개)")
    return f"문장 모드 {mode}: 바꾼 문장 {summary['texts_replaced']}개 · 뺀 출처 {summary['references_removed']}개"
