"""The 27B submission folder (branch big-exl3): the mainline folder of tools/assemble_submission.py with the
ExLlamaV3 runner swapped in. Nothing of the mainline is changed; its assembler is called as it is.

    python -m big.assemble27 --out dist/sub27 --model-dir EXL3_DIR --adapter-dir RUN/epoch-3 \
        --wheel-dir WH (big/build_wheelhouse.py --out WH: WH/wheelhouse/, WH/requirements.lock) \
        --triton-cache-tar triton_cache.tar --thresholds THRESHOLDS.json [--yn-head yn_head.safetensors] \
        [--concurrency 16] [--caselib submission_v1t/caselib_v2.json] [--laws laws.jsonl] [--link hard] [--force]

Folder (what goes into the ZIP):
    main.py              big/main.py (the usual main.py, with kw.rt.runner building the ExLlamaV3 generator)
    base_main.py         submission_template/main.py, unchanged
    big/                 __init__.py, exl3gen.py, knobs.py, vision_terms27.py: always shipped, so a
                         knobs.json swapped into the ZIP later finds its code
    kw/, laws.jsonl, system_prompt.txt, caselib.json, README.md, assets.json, kw_config.json
                         as tools/assemble_submission.py writes them (text mode caselib2, header thresholds)
    model/               the EXL3 folder,  adapter/  the PEFT adapter (LoRA applied at run time, safe path)
    exl3_config.json     concurrency, adapter, Triton cache, exact_yn_head, tune file (+ sha256), hgemm_f16acc
    knobs.json           big/knobs.py's slot, always written: knobs.encode(--knobs FILE), {} (off) without it;
                         tools/swap_knobs.py rewrites it inside the built ZIP (big/knobs_zip.py)
    members/, knn/, cls/ optional (--extra DEST=SRC, p10): header-member adapters (each members/<name>/ checked as
                         exl3gen checks a member: PEFT files, the generation adapter's target_modules, no vision
                         tower), the kNN corpus and SigLIP tower, the classifier manifest and weights. Shipped
                         whether or not knobs.json names them; the ZIP size is checked against pack_zip.SIZE_LIMIT
                         before any ZIP is written (report "size_budget"), the knobs' kNN / classifier terms are
                         built as the runtime builds them (check_terms), and with --zip assets.json must name every
                         shipped vision model's checkpoint (from its config: siglip2-so400m-patch16-<size>,
                         dinov2-with-registers-large / -base, convnext-large / -base, an eva02 member's timm
                         model_name with its tag)
    coop_autotune_v1.bin optional (--tune-cache): fixed EXL3 GEMM picks made on an L4 (big/tune_probe.py)
    requirements.lock, wheelhouse/   ExLlamaV3 1.6.7 and its 11 dependencies (replace the template's)
    triton_cache.tar     filled inside the scoring image (big/sandbox_rehearse.sh)
    yn_head.safetensors  optional: the original lm_head rows of " Y" / " N" (exl3gen exact_yn_head)

Checks before returning: the mainline assembler's (assets, config keys, thresholds, casebook articles), every
.py compiles, every requirements.lock line matches a wheel's sha256, exl3_config.json holds only exl3gen keys.
With --zip also: no fill marks left in README.md/assets.json, the tune file is there (unless
--allow-no-tune-cache), every "제출물 <path> sha256:" of assets.json matches the folder's file, and the
triton_cache.tar has every file of the first ZIP's (big/repro27/triton_cache_manifest.json; counts printed).
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import assemble_submission as asm  # noqa: E402

BIG = REPO / "big"
PROMPT = REPO / "prompts" / "system_prompt_v1c_h.txt"
CASELIB = REPO / "submission_v1t" / "caselib_v2.json"
CASELIB_OUTCOME = REPO / "submission_v1t" / "caselib_v2_outcome_clean.json"  # v2 + 45 clean-lineage outcomes (option 라)
OUTCOME_MIN_PROB = 0.5
# never shipped: submission_v1t/caselib_v2_outcome.json (token audit; first written with a white-paper file open)
EXCLUDED_CASEBOOKS = ("2245010248022fee017ea8a2e028afdd0a13efc894d9d417827e366266339059",)                 # header P(Y) of the code >= 0.5 (fixed, outc27 verify/1_*; not fitted)
ASSETS = BIG / "assets27.template.json"
README = BIG / "README27.md"


# Score-decomposition variants (Phase 0-2): the same model, adapter, thresholds and run; only kw_config text_mode
# differs, and kw.rt.textmode never touches status, codes or risk levels. A variant ships no casebook, says so at the
# top of its README, and its assets.json names the casebook as the caselib2 ZIP's file instead of a shipped one
# (check_shipped_hashes would refuse a hash line for a file that is not there).
TEXT_MODES = ("caselib2", "min_text", "normal", "caselib2_outcome", "caselib2_refs")
CASEBOOK_TEXT_MODES = ("caselib2", "caselib2_outcome", "caselib2_refs")        # the modes that ship caselib.json
# caselib2_refs (12/06, the B200 J configuration): the folder runs, but README.md / assets.json still describe the
# caselib2_outcome ZIP. This fill mark keeps --zip from packing it until both are rewritten for that configuration.
REFS_DRAFT_NOTE = ("> <<채울 것: 이 폴더의 문장 모드는 `caselib2_refs`(사례집으로 출처만 바꾸고 예방수칙은 모델 문장)입니다. "
                   "아래 README와 assets.json은 아직 `caselib2_outcome` 판의 설명이라, 제출 전에 J 어댑터·멤버·kNN·외부 데이터에 "
                   "맞게 고쳐야 합니다>>")
VARIANT_NOTE = {
    "min_text": "판단 근거·예방수칙·위험없음 문장을 모두 최소 문장(\".\")으로 바꾸고 출처를 뺍니다(kw/rt/textmode.py min_text)",
    "normal": "예방수칙은 모델이 쓴 문장(없거나 쓸 수 없으면 위험 유형별 기본 문장), 출처는 실행기의 위험 유형별 기본 조문 "
              "그대로 두고 사례집으로 바꾸지 않습니다(kw/rt/textmode.py normal, kw/rt/postprocess.py)",
}
CASELIB_SHIPPED = "제출물 caselib.json"
CASELIB_NOT_SHIPPED = "caselib2 판(kwater_27b_v2_det) 제출물의 caselib.json, 이 판에는 싣지 않음,"


def variant_readme(text_mode, readme=README):
    """README27.md with a note on the variant's text mode at the top (after the title line)."""
    lines = Path(readme).read_text(encoding="utf-8").split("\n")
    note = (f"> **이 판의 문장 모드는 `{text_mode}`입니다.** 모델·어댑터·머리줄 임계값·실행 설정은 문장 모드 `caselib2` 판"
            f"(kwater_27b_v2_det)과 같아, 위험 유형·위험성 수준은 그 판과 같습니다. 이 판은 {VARIANT_NOTE[text_mode]}. "
            "사례집 `caselib.json`은 싣지 않으며, 아래 본문에서 사례집과 문장 모드 `caselib2`를 설명하는 곳은 이 판에 해당하지 "
            "않습니다. 점수에서 문장 몫을 가르기 위한 판입니다.")
    return "\n".join(lines[:1] + ["", note] + lines[1:])


# What the token audit's records say about the outcome sentences (02_검증/토큰개선_20261130/통합/APPLY.txt and
# 결과_요약.md 46행); the ZIP must not claim more than that (independent review of 33500ab, 11/30 21:3x).
OUTCOME_PROVENANCE = (
    "결과 구절은 이 팀이 생성형 AI(Anthropic Claude Opus, Claude Code)로 쓴 고정 문장이며 학습 라벨이 아닙니다. 사례집 v2의 "
    "결과 구절 제안을, 안전보건공단 사고백서·사례집 v3·지식카드 파일과 웹 검색을 쓰지 못하게 한 조건에서 사례집 v2 파일과 그 "
    "규칙·점검 문서, 제공된 laws.jsonl, 실행 코드, 모델 출력만 보고 고친 판(cleanroom)의 문장을 그대로 썼습니다. 다른 검토가 "
    "그대로 내지 말라고 한 1건(EL-OVER)은 넣지 않았습니다.")

OUTCOME_README_NOTE = (
    "> **이 판의 문장 모드는 `caselib2_outcome`입니다.** 모델·어댑터·머리줄 임계값·실행 설정은 문장 모드 `caselib2` 판"
    "(kwater_27b_v2_det)과 같아, 위험 유형·위험성 수준은 그 판과 같습니다. 아래 본문의 `caselib2` 처리(사례를 골라 "
    "예방수칙과 출처를 그 사례의 것으로 바꿈)에 더해, 머리줄에서 그 유형의 Y 확률이 `kw_config.json`의 "
    "`outcome_min_prob`(0.5) 이상이고, 판단 근거에 결과 표현이 없으며 문장으로 끝나고, 덧붙여도 240자를 넘지 않으면 "
    "그 사례의 결과 구절 한 문장을 판단 근거 뒤에 붙입니다. 모델이 쓴 판단 근거는 자르거나 고치지 않습니다. 사례집 "
    "`caselib.json`은 사례집 v2에 결과 구절 45문장을 더한 것입니다(사례·고르는 말·예방수칙·조문은 v2 그대로). " + OUTCOME_PROVENANCE)


OUTCOME_README_EDITS = (     # (text in README27.md, text in the caselib2_outcome ZIP's README); each must occur once
    ("| `caselib.json` | 예방수칙 사례집 v2(사례 47건). 문장 모드 `caselib2`가 씁니다(아래 「동작 방식」 3번) |",
     "| `caselib.json` | 예방수칙 사례집 v2(사례 47건)에 결과 구절 45문장을 더한 것. 문장 모드 `caselib2_outcome`이 씁니다(아래 「동작 방식」 3번) |"),
    ("그다음 문장 모드 `caselib2`가 위험 항목마다",
     "그다음 문장 모드 `caselib2_outcome`이 위험 항목마다"),
    ("| `text_mode`, `caselib_file` | `caselib2`, `caselib.json` | 위 3번의 사례집 문장 모드 |",
     "| `text_mode`, `caselib_file`, `outcome_min_prob` | `caselib2_outcome`, `caselib.json`, 0.5 | 위 3번의 사례집 문장 모드와, 결과 구절을 붙이는 머리줄 P(Y) 문턱(맨 위 안내) |"),
    ("파일은 계획 문서의 사례집 v2와 바이트까지 같게 두려고 고치지 않았습니다.",
     "이 ZIP의 파일은 사례집 v2에 결과 구절(outcome) 칸만 더한 것이고, v2의 사례·고르는 말·예방수칙·조문·author_note 앞부분은 그대로입니다."),
)


def outcome_readme(readme=README):
    """README27.md for caselib2_outcome: the note at the top and the body lines that name the mode and its settings."""
    text = Path(readme).read_text(encoding="utf-8")
    for old, new in OUTCOME_README_EDITS:
        if text.count(old) != 1:
            raise asm.AssembleError(f"README27.md: expected one occurrence of {old[:40]!r}")
        text = text.replace(old, new)
    lines = text.split("\n")
    return "\n".join(lines[:1] + ["", OUTCOME_README_NOTE] + lines[1:])


def outcome_assets(assets_json, caselib):
    """assets.json for caselib2_outcome: the casebook item names the shipped outcome casebook by its sha256 (the
    "제출물 caselib.json sha256:" claim check_shipped_hashes reads) and says what the outcome sentences are."""
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    data = json.loads(Path(assets_json).read_text(encoding="utf-8"))
    touched = 0
    for item in data.get("assets", []):
        if "caselib.json" in str(item.get("name", "")):
            item["name"] = "예방수칙 사례집 v2와 결과 구절 (caselib.json)"
            source = str(item.get("source", ""))
            if source.count("(파일은 바이트 그대로 둠)") != 1:
                raise asm.AssembleError("assets.json: the casebook item no longer says (파일은 바이트 그대로 둠)")
            item["source"] = (source.replace("(파일은 바이트 그대로 둠)", "(v2 파일에 결과 구절 칸만 더함)") + ". "
                              + OUTCOME_PROVENANCE)
            item["revision"] = (f"2026-11-30 작성 (제출물 caselib.json sha256:{digest}, 학습 저장소의 "
                                f"submission_v1t/{Path(caselib).name}과 같은 파일, big/make_outcome_casebook27.py로 만듦. "
                                "사례집 v2(sha256 43e3db95c3115bf86470f0f1e6a617b5b8668ddb974a7fd7f9212bb43c71d1d3)의 사례·"
                                "문장·조문에 결과 구절을 더한 것). 사례들이 출처로 적은 조문은 모두 laws.jsonl에 있음")
            item["use"] = ("위험 항목마다 모델이 쓴 판단 근거의 낱말로 세부 사례를 골라 예방수칙과 출처(조문 1~2개)를 그 사례의 "
                           "것으로 바꾸고, 머리줄에서 그 유형의 Y 확률이 0.5 이상이며 판단 근거에 결과 표현이 없을 때 그 사례의 "
                           "결과 구절 한 문장을 판단 근거 뒤에 붙인다. 학습 라벨이 아니다")
            touched += 1
    if touched != 1:
        raise asm.AssembleError(f"assets.json: expected one casebook item to rewrite, found {touched}")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def check_casebook_declared(assets_json, caselib):
    """assets.json must name the shipped casebook (caselib.json) by its sha256. Raises AssembleError."""
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    if not asm.declares_casebook(json.loads(Path(assets_json).read_text(encoding="utf-8")), "caselib.json", digest):
        raise asm.AssembleError(f"assets.json 의 caselib.json 항목이 넣을 사례집({Path(caselib).name}, sha256 {digest[:12]}…)을 "
                                "가리키지 않습니다")


# ---- casebook v2.3 (11/30 night; 02_검증/사례집_v2_3/넘길묶음/출처_메모.md) ---------------------------------------------
# What the README and assets.json say about a caselib2_outcome casebook is tied to the file's sha256: a casebook with
# no statement here is refused, and every number the v2.3 statement gives is counted from the file against its base
# (the clean casebook) at assembly, which stops when the file is not what the statement describes.
CASELIB_V23 = REPO / "submission_v1t" / "caselib_v2_3.json"
CLEAN_SHA256 = "c06f1d833cddaab4fab43c62e9b253df1818e5c5779dd75f6f4239cbd938924b"      # CASELIB_OUTCOME
V2_SHA256 = "43e3db95c3115bf86470f0f1e6a617b5b8668ddb974a7fd7f9212bb43c71d1d3"         # caselib_v2.json
V23_SHA256 = "cd90b9edc7105eb864d45f6ae9deffb10572de9a5614dc18a0e1855e9a13ad14"        # CASELIB_V23 (written fixed)
V23_SOURCE_SHA256 = "1e99b6b3f0c9dee9ab95baa9d1634a70afccce0a2a4fef1afcdf21a0f67a3716"  # session B's file (big/fix_v23_written27.py)
V23_WRITTEN_FIXED = "이 written 칸은 조립 단계에서 사실에 맞게 고쳤다"
V23_NARROW = {"FH-SCAFEDGE": "FH-EDGE", "FH-RAIL": "FH-EDGE", "ST-CABLE": "ST-FLOOR"}    # narrow case -> broad case
V23_AT_END = ("FH-BOARD", "ST-OPEN", "ST-STEP", "CM-OPEN", "SL-LEAN", "FE-COMB", "OT-SPARK", "OT-WALL", "OT-UNDER")
V23_OUTCOME_REWRITTEN = ("FH-SCAF", "FH-STEEL", "SL-TUNNEL", "SL-SOIL", "EL-OVER", "FE-TUNNEL", "FE-HOT", "CH-DUST",
                         "OT-SLOPE", "OT-STRUCT")
V23_PREVENTION_REWRITTEN = ("EL-OVER",)


def _case_text(case):
    return (case.get("prevention"), tuple(case.get("articles") or ()), case.get("article"))


def casebook_v23_facts(caselib, base=None, laws=None, check_written=True):
    """The counts the v2.3 statement gives, from the file against its base (CASELIB_OUTCOME). Raises AssembleError when
    the file is not "the base's 47 cases in order with their match, keep and (except V23_*) their sentences, plus
    the 12 cases of V23_NARROW / V23_AT_END in their places". laws: a laws.jsonl that must hold every cited article.
    check_written=False only for big/fix_v23_written27.py, which counts session B's file before fixing its written."""
    base = Path(base or CASELIB_OUTCOME)
    if hashlib.sha256(base.read_bytes()).hexdigest() != CLEAN_SHA256:
        raise asm.AssembleError(f"{base.name}: not the clean casebook the v2.3 statement starts from")
    new = json.loads(Path(caselib).read_text(encoding="utf-8"))["cases"]
    old = json.loads(base.read_text(encoding="utf-8"))["cases"]
    ids, old_ids = [c["id"] for c in new], [c["id"] for c in old]
    by_new, by_old = {c["id"]: c for c in new}, {c["id"]: c for c in old}
    bad = []
    if len(set(ids)) != len(ids):
        bad.append("repeated case ids")
    if [i for i in ids if i in by_old] != old_ids:
        bad.append("the base cases are not all there in their order")
    added = [i for i in ids if i not in by_old]
    if sorted(added) != sorted(list(V23_NARROW) + list(V23_AT_END)):
        bad.append(f"added cases {added}")
    for i in old_ids:
        n, o = by_new.get(i, {}), by_old[i]
        if n.get("match") != o.get("match") or n.get("action") != o.get("action") or n.get("code") != o.get("code"):
            bad.append(f"{i}: match, action or code changed")
    outcome_changed = [i for i in old_ids if by_new.get(i, {}).get("outcome") != by_old[i].get("outcome")]
    text_changed = [i for i in old_ids if _case_text(by_new.get(i, {})) != _case_text(by_old[i])]
    if sorted(outcome_changed) != sorted(V23_OUTCOME_REWRITTEN):
        bad.append(f"rewritten outcomes {outcome_changed}")
    if sorted(text_changed) != sorted(V23_PREVENTION_REWRITTEN):
        bad.append(f"rewritten prevention/articles {text_changed}")
    for narrow, broad in V23_NARROW.items():
        if narrow in ids and broad in ids:
            between = ids[ids.index(narrow) + 1:ids.index(broad)]
            if ids.index(narrow) > ids.index(broad) or any(b not in V23_NARROW for b in between):
                bad.append(f"{narrow} is not right before {broad}")
    for i in V23_AT_END:
        if i in by_new:
            code = by_new[i]["code"]
            later = [j for j in ids[ids.index(i) + 1:] if by_new[j]["code"] == code]
            if any(j in by_old for j in later):
                bad.append(f"{i} is not after every base case of {code}")
    meta = json.loads(Path(caselib).read_text(encoding="utf-8"))
    note = str(meta.get("written", ""))
    stated = (V23_WRITTEN_FIXED, f"새 사례 {len(V23_AT_END)}건", f"좁은 사례 {len(V23_NARROW)}건",
              f"결과 문장 {len(outcome_changed)}건 고침(그중 EL-OVER는 바탕에서 비어 있던 칸을 새로 채움)")
    if check_written and not all(part in note for part in stated):
        bad.append("the written field does not state the counted file (big/fix_v23_written27.py)")
    keep = [c for c in new if c.get("action") == "keep"]
    if any(c.get("outcome") or c.get("prevention") for c in keep):
        bad.append("a keep case carries a sentence")
    cited = [a for c in new if c.get("action") != "keep" for a in (c.get("articles") or [])]
    if laws is not None:
        from kw.rt.laws import _read_statutes            # the articles in force, as the runner's index reads them
        known = set(_read_statutes(laws)[0])
        missing = sorted(set(cited) - known)
        if missing:
            bad.append(f"articles not in {Path(laws).name}: {missing}")
    if bad:
        raise asm.AssembleError("caselib (v2.3 statement) does not match the file: " + "; ".join(bad[:8]))
    kept_outcomes = sum(1 for i in old_ids if by_old[i].get("outcome") and i not in outcome_changed)
    filled = [i for i in outcome_changed if not by_old[i].get("outcome")]           # a blank of the base, now written
    return {"cases": len(new), "keep": len(keep), "base_cases": len(old), "added": len(added),
            "narrow": len(V23_NARROW), "at_end": len(V23_AT_END),
            "outcomes": sum(1 for c in new if c.get("outcome")), "base_outcomes": sum(1 for c in old if c.get("outcome")),
            "outcome_rewritten": len(outcome_changed), "outcome_kept": kept_outcomes,
            "outcome_replaced": len(outcome_changed) - len(filled), "outcome_filled": len(filled),
            "filled_ids": ", ".join(filled),
            "prevention": sum(1 for c in new if c.get("prevention")), "prevention_rewritten": len(text_changed),
            "articles_distinct": len(set(cited)), "article_citations": len(cited)}


def v23_provenance(f):
    return (f"사례집 v2.3은 이 팀이 생성형 AI(Anthropic Claude, Claude Code)로 쓴 고정 문장이며 학습 라벨이 아닙니다. 바탕은 사례집 "
            f"v2(사례 {f['base_cases']}건)에 결과 구절 {f['base_outcomes']}문장을 더한 판으로, 그 결과 구절은 안전보건공단 사고백서·"
            "사례집 v3·지식카드 파일과 웹 검색을 쓰지 못하게 한 조건에서 사례집 v2 파일과 그 규칙·점검 문서, 제공된 laws.jsonl, 실행 "
            f"코드, 모델 출력만 보고 고친 판(cleanroom)의 문장입니다. v2.3에서는 Anthropic Claude Opus 5.5(Claude Code의 하위 "
            f"에이전트 하나)가 사례 {f['added']}건(예방수칙, 결과 구절, 고르는 낱말, 조문)을 더하고, 바탕 결과 구절 "
            f"{f['outcome_replaced']}문장을 고쳐 썼으며, 바탕에서 결과 구절이 비어 있던 {f['filled_ids']}에는 결과 구절을 새로 쓰고 "
            f"예방수칙·조문도 고쳤습니다. 이 작성자는 바탕 사례집, 사례집 v2의 규칙·점검 문서, 제공된 laws.jsonl의 조문, 대회 규정의 "
            "출력 한도, 계획 담당의 작성 지시문(학습 라벨의 예방수칙이 어떤 문장 끝으로 끝나는지 같은 집계 숫자가 들어 있음), 그리고 "
            "27B 모델의 3-fold 교차 검증 출력(fold별 어댑터가 쓴 판단 근거 918항목)에 바탕 사례집을 적용한 결과의 낱말·개수 집계만 보고 "
            "썼고, 사고백서와 그 요약·지식카드, 사례집 v3 계열 파일, 학습 데이터의 라벨 문장과 사진, 웹은 열지 않았습니다. 새로 쓰거나 "
            "고친 예방수칙·결과 구절은 학습 데이터 라벨(학습 1,044행과 bench200)의 판단 근거·예방수칙·장면 설명 문장과 같은 것이 "
            "없습니다. 라벨 문장과 20자 이상 이어서 겹치는 구절은 공백을 빼고 세면 없고, 공백을 넣어 세면 1문장(FH-BOARD 예방수칙, "
            "가장 긴 겹침 22자)에 있습니다(스크립트로 셈). 조문 대조는 작성자와 다른 Claude Opus 검토자가 법령 원문과 맞춰 봤습니다.")


def v23_readme_edits(f):
    """(text in README27.md, text in the v2.3 ZIP's README); each must occur once."""
    return (
        ("| `caselib.json` | 예방수칙 사례집 v2(사례 47건). 문장 모드 `caselib2`가 씁니다(아래 「동작 방식」 3번) |",
         f"| `caselib.json` | 예방수칙 사례집 v2.3(사례 {f['cases']}건, 결과 구절 {f['outcomes']}문장). 문장 모드 "
         "`caselib2_outcome`이 씁니다(아래 「동작 방식」 3번) |"),
        OUTCOME_README_EDITS[1],
        OUTCOME_README_EDITS[2],
        ("사례집은 27B 모델을 처음 학습하기 전인 2026-11-29에 만든 그대로이고, 27B 모델의 출력에 맞춰 다시 고르지 않았습니다.",
         f"v2의 {f['base_cases']}건은 27B 모델을 처음 학습하기 전인 2026-11-29에 만든 것이고, 27B 모델의 출력에 맞춰 다시 고르지 "
         f"않았습니다. v2.3에서 더한 사례 {f['added']}건은 27B 모델의 3-fold 교차 검증 출력에서 맞는 사례가 없거나 넓은 사례로 간 "
         "항목의 낱말·개수 집계를 보고 정했습니다(맨 위 안내)."),
        ("예방수칙 46문장 가운데 라벨 문장과 같은 문장은 없고,",
         "v2의 예방수칙 46문장 가운데 라벨 문장과 같은 문장은 없고,"),
        ("공백을 빼고 세면 2개(22자)입니다.",
         f"공백을 빼고 세면 2개(22자)입니다. v2.3의 예방수칙 {f['prevention']}문장 가운데 v2에서 그대로 둔 것은 "
         f"{f['prevention'] - f['added'] - f['prevention_rewritten']}문장이고, 새로 쓰거나 고친 문장은 맨 위 안내대로 라벨 문장과 "
         "겹치지 않습니다."),
        ("이 문서에서 \"학습 저장소\"는 학습 코드가 있는 06_코드 저장소의 big-exl3 가지를 말합니다.",
         "이 문서에서 \"학습 저장소\"는 학습 코드가 있는 06_코드 저장소의 big-outcome 가지(big-exl3에서 갈라진 가지)를 "
         "말합니다."),
        ("판단 근거, 위험 유형, 상태는 바꾸지 않습니다.",
         "위험 유형과 상태는 바꾸지 않습니다. 판단 근거는 자르거나 고치지 않고, 맨 위 안내의 조건을 만족하면 그 사례의 결과 구절 "
         "한 문장을 뒤에 붙입니다. 이 판의 사례집(v2.3)으로 `kwater_27b_v2_det` 리허설 200장의 출력을 다시 그리면 위험 항목 "
         "174개 중 165개가 사례의 예방수칙을 쓰고, 123개에 결과 구절이 붙습니다."),
        ("사진에만 있는 사정은 판단 근거(모델 문장)에만 담깁니다.",
         "사진에만 있는 사정은 판단 근거의 모델 문장 부분에만 담깁니다(뒤에 붙는 결과 구절도 사례마다 정해 둔 고정 문장)."),
        ("- `caselib.json` 안의 `author_note`는 문장과 고르는 낱말을 모두 Claude Opus가 `laws.jsonl`의 조문을 보고 썼다고만 적고, "
         "v1(Claude Fable)과 Opus 세션이 읽은 라벨 표본·집계를 적지 않았습니다. 바로 위 문단이 맞는 설명입니다. 파일은 계획 문서의 "
         "사례집 v2와 바이트까지 같게 두려고 고치지 않았습니다.",
         "- `caselib.json` 안의 `author_note`는 v2.3 작성자의 격리 조건과 연 파일을 적고, 바탕 판에 대해서는 문장과 고르는 낱말을 "
         "생성형 AI(Claude Fable, Claude Opus)가 `laws.jsonl`의 조문을 보고 썼다고만 적습니다. v2의 Opus 세션이 읽은 라벨 표본·"
         "집계와 결과 구절의 cleanroom 판은 적지 않았으므로, 바로 위 문단과 맨 위 안내가 맞는 설명입니다. 실행 코드 "
         "`kw/rt/textmode.py`의 설명 주석은 결과 구절 판(사례집 v2에 cleanroom 결과 구절을 더한 판)을 27B 제출물의 사례집으로 "
         "적고 있으나, 실행 코드를 리허설한 판과 바이트까지 같게 두려고 고치지 않았습니다. 이 판이 싣는 사례집은 v2.3입니다."),
    )


def v23_readme_note(f):
    return ("> **이 판의 문장 모드는 `caselib2_outcome`이고 사례집은 v2.3입니다.** 모델·어댑터·머리줄 임계값·실행 설정은 문장 "
            "모드 `caselib2` 판(kwater_27b_v2_det)과 같아, 위험 유형·위험성 수준은 그 판과 같습니다. 아래 본문의 `caselib2` 처리"
            "(사례를 골라 예방수칙과 출처를 그 사례의 것으로 바꿈)에 더해, 머리줄에서 그 유형의 Y 확률이 `kw_config.json`의 "
            "`outcome_min_prob`(0.5) 이상이고, 판단 근거에 결과 표현이 없으며 문장으로 끝나고, 덧붙여도 240자를 넘지 않으면 그 사례의 "
            "결과 구절 한 문장을 판단 근거 뒤에 붙입니다. 모델이 쓴 판단 근거는 자르거나 고치지 않습니다. 사례집 `caselib.json`(v2.3)은 "
            f"사례 {f['cases']}건(그중 {f['keep']}건은 모델 문장을 두는 규칙), 예방수칙 {f['prevention']}문장, 결과 구절 "
            f"{f['outcomes']}문장입니다. 바탕 v2의 {f['base_cases']}건은 순서와 고르는 말이 그대로이고, 넓은 사례 앞에 좁은 사례 "
            f"{f['narrow']}건, 사례가 맞지 않던 항목을 덮는 사례 {f['at_end']}건을 더했습니다. 결과 구절은 바탕의 {f['base_outcomes']}"
            f"문장 가운데 {f['outcome_kept']}문장을 그대로 두고 {f['outcome_replaced']}문장을 고쳐 썼으며, 바탕에서 비어 있던 "
            f"{f['filled_ids']}에 {f['outcome_filled']}문장, 새 사례에 {f['added']}문장을 썼습니다. " + v23_provenance(f)
            + f" 실린 파일은 작성 쪽이 넘긴 파일(sha256 {V23_SOURCE_SHA256[:12]}…)에서, 파일 안 `written` 칸 하나만 조립 단계에서 "
            "사실에 맞게 고친 것입니다(사례와 다른 칸은 그대로, 학습 저장소의 `big/fix_v23_written27.py`).")


def v23_assets(assets_json, caselib, f):
    """assets.json for the v2.3 casebook: the casebook item names the shipped file by its sha256 and says what v2.3 is."""
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    data = json.loads(Path(assets_json).read_text(encoding="utf-8"))
    edits = (
        ("이 팀이 만든 고정 사례 47건(문장 46건, 모델 문장을 두는 규칙 1건)을 생성형 AI가 씀.",
         f"이 팀이 만든 고정 사례 {f['cases']}건(문장 {f['prevention']}건, 모델 문장을 두는 규칙 {f['keep']}건)을 생성형 AI가 씀. "
         f"아래는 바탕인 v2({f['base_cases']}건)의 내력이고, v2.3의 내력은 이 항목 끝에 적음."),
        ("예방수칙 46문장 가운데", "v2의 예방수칙 46문장 가운데"),
        ("27B 모델의 출력에 맞춰 다시 고르지 않았다.", "v2는 27B 모델의 출력에 맞춰 다시 고르지 않았다."),
        ("파일 안 author_note는 문장과 고르는 낱말을 모두 Claude Opus가 laws.jsonl의 조문을 보고 썼다고만 적고 v1(Claude Fable)과 "
         "Opus 세션이 읽은 라벨 표본·집계를 적지 않았으나 이 항목의 설명이 맞다(파일은 바이트 그대로 둠)",
         "파일 안 author_note는 v2.3 작성자의 격리 조건과 연 파일을 적고 바탕 판은 생성형 AI(Claude Fable, Claude Opus)가 "
         "laws.jsonl의 조문을 보고 썼다고만 적으며, v2의 Opus 세션이 읽은 라벨 표본·집계와 결과 구절의 cleanroom 판은 적지 "
         "않았으나 이 항목의 설명이 맞다. " + v23_provenance(f)),
    )
    touched = 0
    for item in data.get("assets", []):
        if "caselib.json" in str(item.get("name", "")):
            item["name"] = "예방수칙 사례집 v2.3과 결과 구절 (caselib.json)"
            source = str(item.get("source", ""))
            for old, new in edits:
                if source.count(old) != 1:
                    raise asm.AssembleError(f"assets.json: the casebook item no longer says {old[:40]!r}")
                source = source.replace(old, new)
            item["source"] = source
            item["revision"] = (f"2026-11-30 작성 (제출물 caselib.json sha256:{digest}, 학습 저장소의 "
                                f"submission_v1t/{Path(caselib).name}과 같은 파일. 작성 쪽이 넘긴 파일(sha256 "
                                f"{V23_SOURCE_SHA256}, 같은 저장소의 submission_v1t/caselib_v2_3.source.json)에서 written 칸 "
                                "하나만 조립 단계에서 사실에 맞게 고침(big/fix_v23_written27.py, 사례와 다른 칸은 그대로). 바탕은 같은 저장소의 "
                                f"submission_v1t/caselib_v2_outcome_clean.json(sha256 {CLEAN_SHA256}), 그 바탕은 사례집 v2"
                                f"(sha256 {V2_SHA256})). 사례들이 출처로 적은 서로 다른 조문 {f['articles_distinct']}개(사례별 인용 "
                                f"{f['article_citations']}건)가 모두 laws.jsonl에 있음")
            item["use"] = ("위험 항목마다 모델이 쓴 판단 근거의 낱말로 세부 사례를 골라 예방수칙과 출처(조문 1~2개)를 그 사례의 "
                           "것으로 바꾸고, 머리줄에서 그 유형의 Y 확률이 0.5 이상이며 판단 근거에 결과 표현이 없을 때 그 사례의 "
                           "결과 구절 한 문장을 판단 근거 뒤에 붙인다. 학습 라벨이 아니다")
            touched += 1
    if touched != 1:
        raise asm.AssembleError(f"assets.json: expected one casebook item to rewrite, found {touched}")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def v23_readme(f, readme=README):
    text = Path(readme).read_text(encoding="utf-8")
    for old, new in v23_readme_edits(f):
        if text.count(old) != 1:
            raise asm.AssembleError(f"README27.md: expected one occurrence of {old[:40]!r}")
        text = text.replace(old, new)
    lines = text.split("\n")
    return "\n".join(lines[:1] + ["", v23_readme_note(f)] + lines[1:])


# ---- casebook v2.4 (12/01; 02_검증/사례집_v2_4/넘길묶음/출처_메모.md, sha256 2fe188b7...) ------------------------------
# Session B's file with one author_note sentence made true at assembly (big/fix_v24_author_note27.py, planner's option
# 나); its written field was right. Its base is CASELIB_V23.
CASELIB_V24 = REPO / "submission_v1t" / "caselib_v2_4.json"
V24_SHA256 = "718459c50c96bddade8f65b2b3e118308fcbcb5c3899d39cdf7e25b58941b32c"
V24_SOURCE_SHA256 = "88a10f559a700e75a00f4b69130b1af61ba10f55243c962f8da42384f7ba8895"   # session B's file
V24_NOTE_OLD = "조문을 고르고 문장을 쓸 때 근거로 삼은 것은 laws.jsonl의 조문 본문과 일반적인 안전 상식뿐이다."
V24_NOTE_FIXED = "이 문장들은 조립 단계에서 사실에 맞게 고쳤다"
V24_NARROW = {"FH-EXCEDGE": "FH-RAIL", "FH-OPENING": "FH-RAIL", "ST-HOSE": "ST-FLOOR", "ST-DEBRIS": "ST-FLOOR",
              "ST-MATERIAL": "ST-FLOOR", "SL-LOOSE": "SL-FALL", "EL-PANEL": "EL-LIVE"}       # narrow -> broad
V24_ARTICLES_CHANGED = ("FH-ROOF", "FH-SCAF", "FH-SCAFEDGE", "ST-STAIR", "ST-PASS", "ST-CABLE", "SL-CRANE", "EL-LIVE",
                        "OT-SLOPE", "OT-FORM")
V24_ARTICLES_ORDER_ONLY = ("ST-STAIR", "ST-PASS", "ST-CABLE")
# label overlap as counted by session B (넘길묶음/겹침_집계.json, 겹침_집계_스크립트.py): not countable here
V24_OVERLAP = {"changed": 39, "changed_spaced": 4, "changed_unspaced": 1, "all": 196,
               "all_spaced": 9, "all_unspaced": 3}


def casebook_v24_facts(caselib, base=None, laws=None):
    """The counts the v2.4 statement gives, from the file against its base (CASELIB_V23) and the older files. Raises
    AssembleError when the file is not "the base's 59 cases in order with their match, code, name, action and
    outcome, sentences changed only where V24_* says, plus the 7 narrow cases right before their broad cases"."""
    base = Path(base or CASELIB_V23)
    if hashlib.sha256(base.read_bytes()).hexdigest() != V23_SHA256:
        raise asm.AssembleError(f"{base.name}: not casebook v2.3 (cd90b9ed...), the base of the v2.4 statement")
    meta = json.loads(Path(caselib).read_text(encoding="utf-8"))
    new, old = meta["cases"], json.loads(base.read_text(encoding="utf-8"))["cases"]
    v2 = {c["id"]: c for c in json.loads(CASELIB.read_text(encoding="utf-8"))["cases"]}
    clean = {c["id"]: c for c in json.loads(CASELIB_OUTCOME.read_text(encoding="utf-8"))["cases"]}
    ids, old_ids = [c["id"] for c in new], [c["id"] for c in old]
    by_new, by_old = {c["id"]: c for c in new}, {c["id"]: c for c in old}
    bad = []
    if len(set(ids)) != len(ids):
        bad.append("repeated case ids")
    if [i for i in ids if i in by_old] != old_ids:
        bad.append("the base cases are not all there in their order")
    added = [i for i in ids if i not in by_old]
    if sorted(added) != sorted(V24_NARROW):
        bad.append(f"added cases {added}")
    for i in old_ids:
        n, o = by_new.get(i, {}), by_old[i]
        if any(n.get(k) != o.get(k) for k in ("match", "action", "code", "name", "outcome", "outcome_proposal")):
            bad.append(f"{i}: match, action, code, name or outcome changed")
    art_changed = [i for i in old_ids if tuple(by_new.get(i, {}).get("articles") or ()) != tuple(by_old[i].get("articles") or ())]
    order_only = [i for i in art_changed
                  if sorted(by_new.get(i, {}).get("articles") or ()) == sorted(by_old[i].get("articles") or ())]
    for i in added:
        c = by_new[i]
        if c.get("action") == "keep" or not (c.get("prevention") and c.get("outcome") and c.get("articles")):
            bad.append(f"{i}: an added case without prevention, outcome or articles")
    prev_changed = [i for i in old_ids if by_new.get(i, {}).get("prevention") != by_old[i].get("prevention")]
    if sorted(art_changed) != sorted(V24_ARTICLES_CHANGED) or sorted(order_only) != sorted(V24_ARTICLES_ORDER_ONLY):
        bad.append(f"changed articles {art_changed} (order only {order_only})")
    if sorted(prev_changed) != sorted(set(V24_ARTICLES_CHANGED) - set(V24_ARTICLES_ORDER_ONLY)):
        bad.append(f"changed prevention {prev_changed}")
    for narrow, broad in V24_NARROW.items():
        if narrow in ids and broad in ids:
            between = ids[ids.index(narrow) + 1:ids.index(broad)]
            if ids.index(narrow) > ids.index(broad) or any(b not in V24_NARROW for b in between):
                bad.append(f"{narrow} is not right before {broad}")
    keep = [c for c in new if c.get("action") == "keep"]
    if any(c.get("outcome") or c.get("prevention") for c in keep):
        bad.append("a keep case carries a sentence")
    note = str(meta.get("written", ""))
    for part in (f"좁은 사례 {len(added)}건", f"조문을 고친 사례 {len(art_changed)}건", f"사례는 모두 {len(new)}건"):
        if part not in note:
            bad.append(f"the written field does not say {part!r}")
    author = str(meta.get("author_note", ""))
    if V24_NOTE_OLD in author or V24_NOTE_FIXED not in author or "학습 라벨에서 센 근거 조문 번호와 개수" not in author:
        bad.append("the author_note does not state what the writer based the articles on (big/fix_v24_author_note27.py)")
    cited = [a for c in new if c.get("action") != "keep" for a in (c.get("articles") or [])]
    if laws is not None:
        from kw.rt.laws import _read_statutes
        missing = sorted(set(cited) - set(_read_statutes(laws)[0]))
        if missing:
            bad.append(f"articles not in {Path(laws).name}: {missing}")
    if bad:
        raise asm.AssembleError("caselib (v2.4 statement) does not match the file: " + "; ".join(bad[:8]))
    prev = [c for c in new if c.get("prevention")]
    outs = [c for c in new if c.get("outcome")]
    prev_v2 = sum(1 for c in prev if c["id"] in v2 and c["prevention"] == v2[c["id"]].get("prevention"))
    prev_v24 = len(prev_changed) + len(added)
    out_clean_ids = [c["id"] for c in outs if c["id"] in clean and c["outcome"] == clean[c["id"]].get("outcome")]
    out_clean = len(out_clean_ids)
    out_proposal = sum(1 for i in out_clean_ids if by_new[i]["outcome"] == v2.get(i, {}).get("outcome_proposal"))
    return {"cases": len(new), "keep": len(keep), "base_cases": len(old), "added": len(added),
            "prevention": len(prev), "outcomes": len(outs), "prevention_changed": len(prev_changed),
            "articles_changed": len(art_changed), "order_only": len(order_only),
            "prev_v2": prev_v2, "prev_v23": len(prev) - prev_v2 - prev_v24, "prev_v24": prev_v24,
            "out_clean": out_clean, "out_proposal": out_proposal, "out_v23": len(outs) - out_clean - len(added),
            "out_v24": len(added),
            "articles_distinct": len(set(cited)), "article_citations": len(cited)}


def v24_provenance(f):
    o = V24_OVERLAP
    return (f"사례집 v2.4는 이 팀이 생성형 AI(Anthropic Claude, Claude Code)로 쓴 고정 문장이며 학습 라벨이 아닙니다. 예방수칙 "
            f"{f['prevention']}문장 가운데 {f['prev_v2']}문장은 사례집 v2(2026-11-29), {f['prev_v23']}문장은 v2.3, "
            f"{f['prev_v24']}문장은 v2.4에서 썼습니다. 결과 구절 {f['outcomes']}문장 가운데 {f['out_clean']}문장은 사례집 v2의 결과 "
            "구절 제안(outcome_proposal, v2를 쓴 Claude Opus 세션이 씀)을 cleanroom 판(안전보건공단 사고백서·사례집 v3·지식카드 "
            "파일과 웹 검색을 쓰지 못하게 한 조건에서 사례집 v2 파일과 그 규칙·점검 문서, 제공된 laws.jsonl, 실행 코드, 모델 출력만 "
            f"보고 고친 판)이 고치거나 그대로 둔 것이고(제안 그대로가 {f['out_proposal']}문장), {f['out_v23']}문장은 v2.3, "
            f"{f['out_v24']}문장은 v2.4에서 썼습니다. "
            "v2.3과 v2.4는 각각 Anthropic Claude Opus 5.5(Claude Code의 하위 에이전트 하나, 판마다 다른 에이전트)가 썼고, 두 작성자 "
            "모두 사고백서와 그 요약·지식카드, 사례집 v3 계열 파일, 학습 데이터의 라벨 문장과 사진, 웹을 열지 않았습니다. v2.4 "
            f"작성자는 넓은 사례 바로 앞에 장면을 나눈 좁은 사례 {f['added']}건을 더하고 기존 사례 {f['articles_changed']}건의 인용 "
            f"조문을 고쳤으며(그중 {f['order_only']}건은 조문 순서만 바꿈, {f['prevention_changed']}건은 예방수칙도 고침), 바탕 "
            "사례집(v2.3), 사례집 v2의 규칙 문서, 제공된 laws.jsonl의 조문 본문, 대회 규정의 출력 한도, 계획 담당의 작성 지시문과 "
            "숫자 집계를 봤고, 조문 대조 검토자의 지적과 계획 담당의 결정 하나(사례 id·조문·줄 수·이유만)를 전해 받았습니다. 그 "
            "집계에는 27B 모델의 3-fold 교차 검증 출력(fold별 어댑터가 쓴 판단 근거 918항목)에서 센 낱말·개수, 리허설 출력의 길이, "
            "학습 라벨에서 센 숫자(사례·코드마다 라벨 근거 조문 번호 상위 다섯과 그 개수, 일치율, 항목당 근거 조문 수, 라벨 "
            "예방수칙의 길이·문장 수 분포와 라벨 판단 근거·위험없음 문장의 길이 분포) 등이 있고 라벨 문장은 들어 있지 않습니다. 인용 조문은 계획 담당의 지시문이 정한 기준(그 사례로 가는 "
            "항목의 라벨 근거 조문 가운데 일정 비율 이상 나오고 본문이 그 장면을 규율하는 조문)에 따라 이 라벨 조문 집계를 보고 골랐고, "
            "문장은 고른 조문의 본문을 보고 썼습니다. 지시문에도 라벨에서 센 숫자(사례별 라벨 근거 조문 개수, 예방수칙 길이 중앙값 등)가 "
            "들어 있습니다. 학습 사진 1,045장의 라벨(판단 근거·예방수칙·위험없음 문장과 학습 타깃)과 견주면 같은 문장은 없고, 20자 "
            f"이상 이어서 겹치는 구절은 v2.4에서 쓰거나 고친 예방수칙·결과 구절 {f['prev_v24'] + f['out_v24']}개(문장으로 나누면 "
            f"{o['changed']}문장) 가운데 공백을 넣어 세면 {o['changed_spaced']}문장, 빼고 세면 {o['changed_unspaced']}문장, 파일 전체 "
            f"{f['prevention'] + f['outcomes']}개({o['all']}문장) 가운데 각각 {o['all_spaced']}문장과 {o['all_unspaced']}문장입니다"
            "(스크립트로 셈). 조문 대조는 판마다 작성자와 다른 Claude Opus "
            "검토자가 법령 원문과 맞춰 봤습니다.")


def v24_readme_note(f):
    return ("> **이 판의 문장 모드는 `caselib2_outcome`이고 사례집은 v2.4입니다.** 모델·어댑터·머리줄 임계값·실행 설정은 문장 "
            "모드 `caselib2` 판(kwater_27b_v2_det)과 같아, 위험 유형·위험성 수준은 그 판과 같습니다. 아래 본문의 `caselib2` 처리"
            "(사례를 골라 예방수칙과 출처를 그 사례의 것으로 바꿈)에 더해, 머리줄에서 그 유형의 Y 확률이 `kw_config.json`의 "
            "`outcome_min_prob`(0.5) 이상이고, 판단 근거에 결과 표현이 없으며 문장으로 끝나고, 덧붙여도 240자를 넘지 않으면 그 사례의 "
            "결과 구절 한 문장을 판단 근거 뒤에 붙입니다. 모델이 쓴 판단 근거는 자르거나 고치지 않습니다. 사례집 `caselib.json`(v2.4)은 "
            f"사례 {f['cases']}건(그중 {f['keep']}건은 모델 문장을 두는 규칙), 예방수칙 {f['prevention']}문장, 결과 구절 "
            f"{f['outcomes']}문장입니다. 바탕 v2.3의 {f['base_cases']}건은 순서와 고르는 말, 결과 구절이 그대로이고, 넓은 사례 바로 앞에 "
            f"좁은 사례 {f['added']}건을 더했으며, 기존 사례 {f['articles_changed']}건의 인용 조문을 고쳤습니다. " + v24_provenance(f)
            + f" 실린 파일은 작성 쪽이 넘긴 파일(sha256 {V24_SOURCE_SHA256[:12]}…)에서, 파일 안 `author_note`의 근거를 설명한 한 "
            "문장만 조립 단계에서 사실에 맞게 고친 것입니다(사례와 다른 칸은 그대로, 학습 저장소의 `big/fix_v24_author_note27.py`).")


def v24_readme_edits(f):
    """(text in README27.md, text in the v2.4 ZIP's README); each must occur once."""
    return (
        ("이 문서에서 \"학습 저장소\"는 학습 코드가 있는 06_코드 저장소의 big-exl3 가지를 말합니다.",
         "이 문서에서 \"학습 저장소\"는 학습 코드가 있는 06_코드 저장소의 big-outcome 가지(big-exl3에서 갈라진 가지)를 "
         "말합니다."),
        ("| `caselib.json` | 예방수칙 사례집 v2(사례 47건). 문장 모드 `caselib2`가 씁니다(아래 「동작 방식」 3번) |",
         f"| `caselib.json` | 예방수칙 사례집 v2.4(사례 {f['cases']}건, 결과 구절 {f['outcomes']}문장). 문장 모드 "
         "`caselib2_outcome`이 씁니다(아래 「동작 방식」 3번) |"),
        OUTCOME_README_EDITS[1],
        ("판단 근거, 위험 유형, 상태는 바꾸지 않습니다.",
         "위험 유형과 상태는 바꾸지 않습니다. 판단 근거는 자르거나 고치지 않고, 맨 위 안내의 조건을 만족하면 그 사례의 결과 구절 "
         "한 문장을 뒤에 붙입니다. 이 판의 사례집(v2.4)으로 `kwater_27b_v2_det` 리허설 200장의 출력을 다시 그리면 위험 항목 "
         "174개 중 165개가 사례의 예방수칙을 쓰고, 123개에 결과 구절이 붙습니다."),
        OUTCOME_README_EDITS[2],
        ("사진에만 있는 사정은 판단 근거(모델 문장)에만 담깁니다.",
         "사진에만 있는 사정은 판단 근거의 모델 문장 부분에만 담깁니다(뒤에 붙는 결과 구절도 사례마다 정해 둔 고정 문장)."),
        ("사례집은 27B 모델을 처음 학습하기 전인 2026-11-29에 만든 그대로이고, 27B 모델의 출력에 맞춰 다시 고르지 않았습니다.",
         "v2의 47건은 27B 모델을 처음 학습하기 전인 2026-11-29에 만든 것이고, 27B 모델의 출력에 맞춰 다시 고르지 않았습니다. "
         "v2.3에서 더한 사례 12건과 v2.4에서 더한 사례 7건, v2.4에서 고친 조문은 27B 모델의 3-fold 교차 검증 출력의 낱말·개수 "
         "집계를 보고 정했고, v2.4의 인용 조문은 학습 라벨에서 센 근거 조문 번호 집계를 기준으로 골랐습니다(맨 위 안내)."),
        ("예방수칙 46문장 가운데 라벨 문장과 같은 문장은 없고,",
         "v2의 예방수칙 46문장 가운데 라벨 문장과 같은 문장은 없고,"),
        ("공백을 빼고 세면 2개(22자)입니다.",
         f"공백을 빼고 세면 2개(22자)입니다. v2.4의 예방수칙 {f['prevention']}문장 가운데 v2에서 그대로 둔 것은 {f['prev_v2']}"
         "문장이고, v2.3·v2.4에서 쓴 문장을 포함한 파일 전체와 v2.4에서 쓰거나 고친 문장의 라벨 겹침은 맨 위 안내에 적었습니다."),
        ("Anthropic Claude Opus(Claude Code)가 이를 고쳐 지금의 v2(47건)를 만들었습니다.",
         "Anthropic Claude Opus(Claude Code)가 이를 고쳐 v2(47건)를 만들었습니다."),
        ("- `caselib.json` 안의 `author_note`는 문장과 고르는 낱말을 모두 Claude Opus가 `laws.jsonl`의 조문을 보고 썼다고만 적고, "
         "v1(Claude Fable)과 Opus 세션이 읽은 라벨 표본·집계를 적지 않았습니다. 바로 위 문단이 맞는 설명입니다. 파일은 계획 문서의 "
         "사례집 v2와 바이트까지 같게 두려고 고치지 않았습니다.",
         "- `caselib.json` 안의 `author_note`는 v2.4 작성자의 격리 조건과 연 파일, 조문과 장면을 정할 때 참고한 라벨·모델 출력 "
         "집계, 바탕 판(v2.3)의 기록을 적습니다(근거를 설명한 문장은 조립 단계에서 사실에 맞게 고쳤고, 파일에 그렇게 적혀 있습니다). "
         "v2의 Opus 세션이 읽은 라벨 표본·집계와 결과 구절의 cleanroom 판은 적지 않았으므로, 바로 위 문단과 맨 위 안내가 맞는 "
         "설명입니다. 실행 코드 `kw/rt/textmode.py`의 설명 "
         "주석은 결과 구절 판(사례집 v2에 cleanroom 결과 구절을 더한 판)을 27B 제출물의 사례집으로 적고 있으나, 실행 코드를 "
         "리허설한 판과 바이트까지 같게 두려고 고치지 않았습니다. 이 판이 싣는 사례집은 v2.4입니다."),
    )


def v24_readme(f, readme=README):
    text = Path(readme).read_text(encoding="utf-8")
    for old, new in v24_readme_edits(f):
        if text.count(old) != 1:
            raise asm.AssembleError(f"README27.md: expected one occurrence of {old[:40]!r}")
        text = text.replace(old, new)
    lines = text.split("\n")
    return "\n".join(lines[:1] + ["", v24_readme_note(f)] + lines[1:])


def v24_assets(assets_json, caselib, f):
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    data = json.loads(Path(assets_json).read_text(encoding="utf-8"))
    edits = (
        ("이 팀이 만든 고정 사례 47건(문장 46건, 모델 문장을 두는 규칙 1건)을 생성형 AI가 씀.",
         f"이 팀이 만든 고정 사례 {f['cases']}건(문장 {f['prevention']}건, 모델 문장을 두는 규칙 {f['keep']}건)을 생성형 AI가 씀. "
         "아래는 바탕인 v2(47건)의 내력이고, v2.3·v2.4의 내력은 이 항목 끝에 적음."),
        ("예방수칙 46문장 가운데", "v2의 예방수칙 46문장 가운데"),
        ("27B 모델의 출력에 맞춰 다시 고르지 않았다.", "v2는 27B 모델의 출력에 맞춰 다시 고르지 않았다."),
        ("파일 안 author_note는 문장과 고르는 낱말을 모두 Claude Opus가 laws.jsonl의 조문을 보고 썼다고만 적고 v1(Claude Fable)과 "
         "Opus 세션이 읽은 라벨 표본·집계를 적지 않았으나 이 항목의 설명이 맞다(파일은 바이트 그대로 둠)",
         "파일 안 author_note는 v2.4 작성자의 격리 조건과 연 파일, 조문과 장면을 정할 때 참고한 라벨·모델 출력 집계를 적되(근거를 "
         "설명한 문장은 조립 단계에서 사실에 맞게 고침), v2의 Opus 세션이 읽은 라벨 표본·집계와 결과 구절의 cleanroom 판은 적지 "
         "않았으나 이 항목의 설명이 맞다. " + v24_provenance(f)),
    )
    touched = 0
    for item in data.get("assets", []):
        if "caselib.json" in str(item.get("name", "")):
            item["name"] = "예방수칙 사례집 v2.4와 결과 구절 (caselib.json)"
            source = str(item.get("source", ""))
            for old, new in edits:
                if source.count(old) != 1:
                    raise asm.AssembleError(f"assets.json: the casebook item no longer says {old[:40]!r}")
                source = source.replace(old, new)
            item["source"] = source
            item["revision"] = (f"2026-12-01 작성 (제출물 caselib.json sha256:{digest}, 학습 저장소의 "
                                f"submission_v1t/{Path(caselib).name}과 같은 파일. 작성 쪽이 넘긴 파일(sha256 {V24_SOURCE_SHA256}, "
                                "같은 저장소의 submission_v1t/caselib_v2_4.source.json)에서 author_note의 근거 설명 한 문장만 조립 "
                                "단계에서 사실에 맞게 고침(big/fix_v24_author_note27.py, 사례와 다른 칸은 그대로). 바탕은 같은 저장소의 "
                                f"submission_v1t/caselib_v2_3.json(sha256 {V23_SHA256}), 그 바탕은 "
                                f"submission_v1t/caselib_v2_outcome_clean.json(sha256 {CLEAN_SHA256})과 사례집 v2(sha256 "
                                f"{V2_SHA256})). 사례들이 출처로 적은 서로 다른 조문 {f['articles_distinct']}개(사례별 인용 "
                                f"{f['article_citations']}건)가 모두 laws.jsonl에 있음")
            item["use"] = ("위험 항목마다 모델이 쓴 판단 근거의 낱말로 세부 사례를 골라 예방수칙과 출처(조문 1~2개)를 그 사례의 "
                           "것으로 바꾸고, 머리줄에서 그 유형의 Y 확률이 0.5 이상이며 판단 근거에 결과 표현이 없을 때 그 사례의 "
                           "결과 구절 한 문장을 판단 근거 뒤에 붙인다. 학습 라벨이 아니다")
            touched += 1
    if touched != 1:
        raise asm.AssembleError(f"assets.json: expected one casebook item to rewrite, found {touched}")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def outcome_statement(caselib, assets_json, laws=None):
    """(README text, assets.json text) for a caselib2_outcome casebook, chosen by its sha256. Raises AssembleError for a
    casebook nothing true has been written about yet."""
    digest = hashlib.sha256(Path(caselib).read_bytes()).hexdigest()
    if digest == CLEAN_SHA256:
        return outcome_readme(), outcome_assets(assets_json, caselib)
    if digest == V23_SHA256:
        facts = casebook_v23_facts(caselib, laws=laws)
        return v23_readme(facts), v23_assets(assets_json, caselib, facts)
    if digest == V24_SHA256:
        facts = casebook_v24_facts(caselib, laws=laws)
        return v24_readme(facts), v24_assets(assets_json, caselib, facts)
    raise asm.AssembleError(f"{Path(caselib).name} (sha256 {digest[:12]}…): no README/assets statement for this casebook "
                            "(add one to big/assemble27.py before shipping it)")


def variant_assets(text_mode, assets_json):
    """assets.json for a variant: the casebook item's "제출물 caselib.json" claim becomes a reference to the caselib2
    ZIP's file and its use says this ZIP neither ships nor uses it (edited as JSON, every other item unchanged)."""
    text = Path(assets_json).read_text(encoding="utf-8")
    if text_mode in CASEBOOK_TEXT_MODES:
        return text
    data = json.loads(text)
    touched = 0
    for item in data.get("assets", []):
        if "caselib.json" in str(item.get("name", "")):
            item["revision"] = str(item.get("revision", "")).replace(CASELIB_SHIPPED, CASELIB_NOT_SHIPPED)
            item["use"] = (f"이 판(문장 모드 {text_mode})에서는 싣지도 쓰지도 않음. 같은 모델의 caselib2 판"
                           "(kwater_27b_v2_det)이 쓰는 사례집이며, 이 판은 그 판과의 점수 차로 문장 몫을 가르기 위한 것")
            touched += 1
    if touched != 1 or CASELIB_SHIPPED in json.dumps(data, ensure_ascii=False):
        raise asm.AssembleError(f"assets.json: expected one casebook item to rewrite, found {touched}")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


# The J documents (12/06, the B200 J configuration: generation adapter J, header member noext, kNN 0.3, knobs_J.json).
# README27_j.md carries both text modes in <!--refs--> / <!--min_text--> blocks (a block on its own lines, or inline)
# and @@TOKEN@@ values; assets27_j.template.json declares the two adapters, the kNN tower and corpus, AI Hub 71407 and
# the Claude-written J training text. --docs j builds only these two modes; anything else keeps the v2 documents.
README_J = BIG / "README27_j.md"
ASSETS_J = BIG / "assets27_j.template.json"
DOCS = ("v2", "j")
J_TEXT_MODES = {"caselib2_refs": "refs", "min_text": "min_text"}
J_CASEBOOK_NAME = "예방수칙 사례집 v2.4 (caselib.json, 이 판은 조문 번호만 출처로 씀)"
_J_BLOCK = re.compile(r"^<!--(\w+)-->\n(.*?)^<!--/\1-->\n", re.M | re.S)
_J_INLINE = re.compile(r"<!--(\w+)-->(.*?)<!--/\1-->", re.S)
_J_TOKEN = re.compile(r"@@[A-Z0-9_]+@@")


def render_j_readme(text_mode, values=None, readme=README_J):
    """README27_j.md for one text mode: the mode's blocks kept (markers removed), the other mode's dropped, then every
    @@TOKEN@@ filled from `values`. Raises AssembleError for an unknown block name, a token without a value, a value
    nobody asked for, or a marker left over."""
    if text_mode not in J_TEXT_MODES:
        raise asm.AssembleError(f"--docs j: text mode one of {sorted(J_TEXT_MODES)}, not {text_mode!r}")
    keep = J_TEXT_MODES[text_mode]
    text = Path(readme).read_text(encoding="utf-8")
    names = set(m.group(1) for m in _J_BLOCK.finditer(text)) | set(m.group(1) for m in _J_INLINE.finditer(text))
    if names - set(J_TEXT_MODES.values()):
        raise asm.AssembleError(f"{Path(readme).name}: unknown blocks {sorted(names - set(J_TEXT_MODES.values()))}")
    text = _J_BLOCK.sub(lambda m: m.group(2) if m.group(1) == keep else "", text)
    text = _J_INLINE.sub(lambda m: m.group(2) if m.group(1) == keep else "", text)
    if "<!--" in text:
        raise asm.AssembleError(f"{Path(readme).name}: a block marker is left after rendering {text_mode}")
    values = dict(values or {})
    wanted = set(_J_TOKEN.findall(text))
    missing = sorted(t for t in wanted if t.strip("@") not in values)
    if missing:
        raise asm.AssembleError(f"{Path(readme).name}: no value for {missing}")
    unused = sorted(k for k in values if f"@@{k}@@" not in wanted)
    if unused:
        raise asm.AssembleError(f"{Path(readme).name}: values nobody asked for in {text_mode}: {unused}")
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", str(value))
    return text


def j_assets(text_mode, assets_json=ASSETS_J, caselib=None, facts=None):
    """assets.json for the J documents. caselib2_refs: the casebook item as v2.4 (v24_assets), renamed, its use saying
    only the article numbers are used. min_text: the casebook item removed (this ZIP neither ships nor uses it)."""
    if text_mode == "caselib2_refs":
        data = json.loads(v24_assets(assets_json, caselib, facts))
        items = [i for i in data.get("assets", []) if "caselib.json" in str(i.get("name", ""))]
        if len(items) != 1:
            raise asm.AssembleError(f"assets.json: expected one casebook item, found {len(items)}")
        items[0]["name"] = J_CASEBOOK_NAME
        items[0]["use"] = ("위험 항목마다 모델(J)이 쓴 판단 근거의 낱말로 세부 사례를 골라 출처(references)만 그 사례의 조문 "
                           "1~2개로 바꾼다(문장 모드 caselib2_refs). 사례의 예방수칙과 결과 구절은 쓰지 않으며, 판단 근거와 "
                           "예방수칙은 모델 문장 그대로다. 학습 라벨이 아니다")
    elif text_mode == "min_text":
        data = json.loads(Path(assets_json).read_text(encoding="utf-8"))
        before = len(data.get("assets", []))
        data["assets"] = [i for i in data.get("assets", []) if "caselib.json" not in str(i.get("name", ""))]
        if before - len(data["assets"]) != 1:
            raise asm.AssembleError(f"assets.json: expected one casebook item to drop, found {before - len(data['assets'])}")
    else:
        raise asm.AssembleError(f"--docs j: text mode one of {sorted(J_TEXT_MODES)}, not {text_mode!r}")
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if text_mode == "min_text" and "제출물 caselib.json" in text:
        raise asm.AssembleError("assets.json (min_text): still claims a shipped caselib.json")
    return text


def j_statement(text_mode, caselib=None, assets_json=ASSETS_J, laws=None):
    """(README text, assets.json text, casebook to ship or None) of the J documents."""
    if text_mode == "caselib2_refs":
        if caselib is None or hashlib.sha256(Path(caselib).read_bytes()).hexdigest() != V24_SHA256:
            raise asm.AssembleError("--docs j --text-mode caselib2_refs: the casebook must be v2.4 "
                                    f"({CASELIB_V24.name}, {V24_SHA256[:12]}…), the one the J documents describe")
        facts = casebook_v24_facts(caselib, laws=laws)
        values = {"CASES": facts["cases"], "ARTICLES_DISTINCT": facts["articles_distinct"],
                  "ARTICLE_CITATIONS": facts["article_citations"], "V24_PROVENANCE": v24_provenance(facts),
                  "V24_SOURCE_SHA12": V24_SOURCE_SHA256[:12]}
        return render_j_readme(text_mode, values), j_assets(text_mode, assets_json, caselib, facts), caselib
    if text_mode == "min_text":
        return render_j_readme(text_mode), j_assets(text_mode, assets_json), None
    raise asm.AssembleError(f"--docs j: text mode one of {sorted(J_TEXT_MODES)}, not {text_mode!r}")


# The settings bundle (planner 12/02, from the r1b time arms on the v2_det folder, bench200 on the scoring image's L4:
# 618.7 s -> 520.1 s, no code changed, 3 of 200 lines with other text): the hazards-close stop, prefill cooldown 1 and
# every photo of a Public run in one generate() call. settings_bundle=False builds the v2_det configuration.
SETTINGS_BUNDLE = {"exl3": {"hazards_close_stop": True, "prefill_cooldown": 1}, "batch_size": 200}
PLAIN_BATCH_SIZE = 50


def bundle_values(on=True):
    """(kw_config batch_size, exl3_config additions) of the settings bundle, or of the v2_det configuration."""
    return (SETTINGS_BUNDLE["batch_size"], dict(SETTINGS_BUNDLE["exl3"])) if on else (PLAIN_BATCH_SIZE, {})


def build(out, model_dir, adapter_dir, wheel_dir, triton_cache_tar, thresholds, yn_head=None, concurrency=16,
          caselib=CASELIB, laws=None, link="copy", force=False, batch_size=None, max_new_tokens=600, assets_json=ASSETS,
          tune_cache=None, hgemm_f16acc="0", text_mode="caselib2", settings_bundle=True, knobs_data=None,
          extras=(), docs="v2"):
    from big import exl3gen
    if docs not in DOCS:
        raise asm.AssembleError(f"docs: one of {DOCS}, not {docs!r}")
    extras = [parse_extra(e) if isinstance(e, str) else tuple(e) for e in extras]
    tune_sha = check_tune_cache(tune_cache) if tune_cache else ""
    if str(hgemm_f16acc) not in ("", "0", "1"):
        raise asm.AssembleError(f"hgemm_f16acc: \"0\", \"1\" or \"\", not {hgemm_f16acc!r}")
    if text_mode not in TEXT_MODES:
        raise asm.AssembleError(f"text_mode: one of {TEXT_MODES}, not {text_mode!r}")
    bundle_batch, bundle_exl3 = bundle_values(settings_bundle)
    batch_size = bundle_batch if batch_size is None else batch_size
    config = {"model_dir": "model", "adapter_dir": "adapter" if adapter_dir else "", "prompt_file": "system_prompt.txt",
              "laws_file": "laws.jsonl", "batch_size": int(batch_size), "max_new_tokens": int(max_new_tokens),
              "header_thresholds": thresholds, "text_mode": text_mode}
    readme = README
    with tempfile.TemporaryDirectory(prefix="kw_variant_") as tmp:
        if docs == "j":
            if Path(assets_json).resolve() == ASSETS.resolve():      # the default template is the v2 one
                assets_json = ASSETS_J
            if text_mode == "caselib2_refs" and Path(caselib).resolve() == CASELIB.resolve():
                caselib = CASELIB_V24
            readme_text, assets_text, caselib = j_statement(text_mode, caselib, assets_json, laws)
            if caselib is not None:
                config["caselib_file"] = "caselib.json"
            readme = Path(tmp) / "README.md"
            readme.write_text(readme_text, encoding="utf-8")
            variant = Path(tmp) / "assets.json"
            variant.write_text(assets_text, encoding="utf-8")
            assets_json = variant
            if caselib is not None:
                check_casebook_declared(assets_json, caselib)
        elif text_mode == "caselib2":
            config["caselib_file"] = "caselib.json"
        elif text_mode in ("caselib2_outcome", "caselib2_refs"):
            if hashlib.sha256(Path(caselib).read_bytes()).hexdigest() in EXCLUDED_CASEBOOKS:
                raise asm.AssembleError(f"{Path(caselib).name}: this casebook's outcome sentences may not ship "
                                        "(written with a white-paper-derived file open; see big/make_outcome_casebook27.py)")
            config["caselib_file"] = "caselib.json"
            if text_mode == "caselib2_outcome":
                config["outcome_min_prob"] = OUTCOME_MIN_PROB
            if Path(caselib).resolve() == CASELIB.resolve():      # the default casebook has no outcome sentences
                caselib = CASELIB_OUTCOME
            readme_text, assets_text = outcome_statement(caselib, assets_json, laws)
            if text_mode == "caselib2_refs":
                lines = readme_text.split("\n")
                readme_text = "\n".join(lines[:1] + ["", REFS_DRAFT_NOTE] + lines[1:])
            readme = Path(tmp) / "README.md"
            readme.write_text(readme_text, encoding="utf-8")
            variant = Path(tmp) / "assets.json"
            variant.write_text(assets_text, encoding="utf-8")
            assets_json = variant
            check_casebook_declared(assets_json, caselib)
        else:
            caselib = None
            readme = Path(tmp) / "README.md"
            readme.write_text(variant_readme(text_mode), encoding="utf-8")
            variant = Path(tmp) / "assets.json"
            variant.write_text(variant_assets(text_mode, assets_json), encoding="utf-8")
            assets_json = variant
        report = asm.assemble(out, model_dir=model_dir, adapter_dir=adapter_dir, prompt=PROMPT, laws=laws,
                              assets_json=assets_json, config=config, link=link, force=force, with_wheelhouse=False,
                              readme=readme, caselib=caselib)
    out = Path(report["out"])
    shutil.copyfile(asm.TEMPLATE / "main.py", out / "base_main.py")
    shutil.copyfile(BIG / "main.py", out / "main.py")
    (out / "big").mkdir(exist_ok=True)
    for name in BIG_RUNTIME:
        shutil.copyfile(BIG / name, out / "big" / name)
    wheel_dir = Path(wheel_dir)
    shutil.copyfile(wheel_dir / "requirements.lock", out / "requirements.lock")
    if (out / "wheelhouse").exists():
        shutil.rmtree(out / "wheelhouse")
    shutil.copytree(wheel_dir / "wheelhouse", out / "wheelhouse")
    n_locked = asm.check_wheelhouse(out)
    report["notes"] = [n for n in report["notes"] if not n.startswith("wheelhouse/ 를 넣지 않았습니다")]
    shutil.copyfile(triton_cache_tar, out / "triton_cache.tar")
    settings = {"model_dir": "model", "adapter_dir": config["adapter_dir"], "concurrency": int(concurrency),
                "triton_cache_tar": "triton_cache.tar", "lora_safe": True,
                "exact_yn_head": "yn_head.safetensors" if yn_head else "",
                "tune_cache": "coop_autotune_v1.bin" if tune_cache else "", "tune_cache_sha256": tune_sha,
                "hgemm_f16acc": str(hgemm_f16acc), **bundle_exl3}
    unknown = sorted(set(settings) - set(exl3gen.DEFAULTS))
    if unknown:
        raise asm.AssembleError(f"exl3_config.json: unknown keys {unknown}")
    if yn_head:
        shutil.copyfile(yn_head, out / "yn_head.safetensors")
    if tune_cache:
        shutil.copyfile(tune_cache, out / "coop_autotune_v1.bin")
    (out / "exl3_config.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
    placed = put_extras(out, extras, link)
    check_members(out)
    check_terms(out, knobs_data)
    knobs_summary = install_knobs(out, knobs_data)        # last: validated against the files placed above
    for relative in asm._files(out):
        if relative.suffix == ".py":
            compile((out / relative).read_text(encoding="utf-8"), str(relative), "exec")
    files = asm._files(out)
    report.update(n_files=len(files), bytes=sum((out / r).stat().st_size for r in files), n_locked_wheels=n_locked,
                  exl3_config=settings, knobs=knobs_summary, extras=placed, size_budget=size_budget(out))
    if report["size_budget"]["headroom_bytes"] < 0:
        raise asm.AssembleError(f"the ZIP would be about {report['size_budget']['zip_estimate_bytes']:,} B, over the "
                                f"{report['size_budget']['limit_bytes']:,} B limit: {report['size_budget']['parts']}")
    return report


BIG_RUNTIME = ("__init__.py", "exl3gen.py", "knobs.py", "vision_terms27.py")
EXTRA_ROOTS = ("members", "knn", "cls")
ZIP_ENTRY_OVERHEAD = 200       # bytes per entry beyond its name (twice) and data: local header, central entry, zip64
# the backbone a shipped vision model must be declared under in assets.json (README/assets name every model used)
DINOV2_SIZES = {1024: "dinov2-with-registers-large", 768: "dinov2-with-registers-base"}
CONVNEXT_SIZES = {1536: "convnext-large", 1024: "convnext-base"}


def parse_extra(spec):
    """--extra DEST=SRC -> (DEST, Path(SRC))."""
    dest, sep, src = str(spec).partition("=")
    if not sep or not dest or not src:
        raise asm.AssembleError(f"--extra {spec!r}: DEST=SRC (e.g. members/r384=RUN/epoch-3-bf16)")
    return dest, Path(src)


def put_extras(out, extras, link="copy"):
    """Place each (DEST, SRC) under the folder: DEST a relative path inside members/, knn/ or cls/ (the folder itself
    only for a source folder: its contents go there), SRC a file or a non-empty folder, no DEST placed twice or inside
    another. Returns [{dest, files, bytes}]."""
    from pathlib import PurePosixPath
    out, placed, seen = Path(out), [], []
    for dest, src in extras:
        rel = PurePosixPath(dest)
        src = Path(src)
        if (rel.is_absolute() or "\\" in dest or any(part in ("", ".", "..") for part in dest.split("/")) or not rel.parts
                or rel.parts[0] not in EXTRA_ROOTS or (len(rel.parts) < 2 and not src.is_dir())):
            raise asm.AssembleError(f"--extra {dest}: a path inside {'/, '.join(EXTRA_ROOTS)}/ (like members/r384), "
                                    "or one of those folders itself for a source folder (cls=DIR/cls)")
        if any(rel == p or p in rel.parents or rel in p.parents for p in seen):
            raise asm.AssembleError(f"--extra {dest}: overlaps another --extra")
        seen.append(rel)
        target, src = out / rel, Path(src)
        if src.is_dir():
            n = asm._put_tree(src, target, link)
        elif src.is_file():
            asm._put(src, target, link)
            n = 1
        else:
            raise asm.AssembleError(f"--extra {dest}: {src} not found")
        size = sum(f.stat().st_size for f in ([target] if target.is_file() else target.rglob("*")) if f.is_file())
        placed.append({"dest": str(rel), "files": n, "bytes": size})
    return placed


def check_members(out):
    """Every members/<name>/ must load as exl3gen loads a member (big/exl3gen._adapter_problem against the shipped
    generation adapter), and every vision/ part (adapter/ or a member) as exl3gen attaches it (_vision_problem):
    caught here rather than as a single:setup run on the server."""
    from big import exl3gen
    out = Path(out)
    gen = out / "adapter"
    for folder in [gen] + (sorted(p for p in (out / "members").iterdir() if p.is_dir()) if (out / "members").is_dir() else []):
        if exl3gen._vision_dir(folder) is not None:            # a vision/ part (exl3 "vision_lora"; tools/vision_lora27.py)
            problem = exl3gen._vision_problem(folder)
            if problem:
                raise asm.AssembleError(f"{folder.relative_to(out)}: {problem}")
    root = out / "members"
    if not root.is_dir():
        return
    gen_targets = exl3gen._adapter_targets(gen) if (gen / "adapter_config.json").is_file() else None
    if gen_targets is None:
        raise asm.AssembleError("members/ needs the generation adapter (--adapter-dir): the blend runs on top of it")
    for folder in sorted(root.iterdir()):
        problem = "not a folder" if not folder.is_dir() else exl3gen._adapter_problem(folder, gen_targets)
        if problem:
            raise asm.AssembleError(f"members/{folder.name}: {problem}")


def check_terms(out, data):
    """The knobs' kNN / classifier sections built as the runtime builds them (big/vision_terms27 KnnTerm and
    ClassifierTerm: corpus format, tower config and sidecar sha256, manifest contract, weights sha256 and head shapes)
    and the shipped names they need (big/knobs_zip.term_file_problems), on the folder before knobs.json is written:
    a term the runtime would turn off for every photo stops the build instead."""
    if not data:
        return
    from big import knobs, knobs_zip, vision_terms27 as vt
    out = Path(out)
    try:
        norm = knobs_zip.validate_folder(data, out)
    except knobs.KnobError as exc:
        raise asm.AssembleError(f"knobs.json: {exc}") from None
    names = [r.as_posix() for r in asm._files(out)]
    problems = knobs_zip.term_file_problems(norm, names, lambda n: (out / n).read_bytes())
    for section, cls in (("knn", vt.KnnTerm), ("classifier", vt.ClassifierTerm)):
        if section in norm and not problems:
            try:
                cls(norm[section], out)
            except vt.TermOff as exc:
                problems.append(str(exc))
    if problems:
        raise asm.AssembleError("knobs.json names terms the runtime would turn off: " + "; ".join(problems)[:600])


def size_budget(out, limit=None):
    """The stored ZIP's size estimated from the folder (data + names + ZIP_ENTRY_OVERHEAD per entry), by top-level
    part, against pack_zip.SIZE_LIMIT."""
    from tools import pack_zip
    out = Path(out)
    limit = pack_zip.SIZE_LIMIT if limit is None else int(limit)
    parts, total = {}, 0
    for relative in asm._files(out):
        size = (out / relative).stat().st_size
        top = relative.parts[0] if len(relative.parts) > 1 else "(root files)"
        parts[top] = parts.get(top, 0) + size
        total += size + 2 * len(str(relative).encode("utf-8")) + ZIP_ENTRY_OVERHEAD
    total += 22 + 56 + 20               # end of central directory + zip64 end record and locator
    return {"zip_estimate_bytes": total, "limit_bytes": limit, "headroom_bytes": limit - total,
            "parts": dict(sorted(parts.items(), key=lambda kv: -kv[1]))}


def _vision_name(backbone, config, where):
    """The checkpoint name a shipped vision model is declared under, from its own vision_config."""
    config = config if isinstance(config, dict) else {}
    if isinstance(config.get("vision_config"), dict):       # a full Siglip / Siglip2 config, as vt._vision_config takes it
        config = config["vision_config"]
    if backbone == "siglip" and config.get("hidden_size") == 1152 and isinstance(config.get("image_size"), int):
        return f"siglip2-so400m-patch16-{config['image_size']}"
    if backbone == "dinov2_reg" and config.get("hidden_size") in DINOV2_SIZES:
        return DINOV2_SIZES[config["hidden_size"]]
    sizes = config.get("hidden_sizes")
    if backbone == "convnext" and isinstance(sizes, list) and sizes and sizes[-1] in CONVNEXT_SIZES:
        return CONVNEXT_SIZES[sizes[-1]]        # ConvNeXt V1 (V2 weights are CC-BY-NC: not shipped)
    name = config.get("model_name")
    if backbone == "eva02" and isinstance(name, str) and name.startswith("eva02_"):
        return name                             # the timm name with its tag (eva02_large_patch14_448.mim_m38m_ft_in22k_in1k)
    raise asm.AssembleError(f"{where}: backbone {backbone!r} with hidden_size {config.get('hidden_size')!r} is not a "
                            "model this assembly knows how to declare")


def vision_declarations(out):
    """The assets.json names a shipped vision model needs, from the shipped configs: every kNN tower (a config.json
    under knn/) and every member of every kw_cls_v1 manifest under cls/. Returns the names assets.json lacks."""
    out = Path(out)
    need = set()
    for config in sorted((out / "knn").rglob("config.json")) if (out / "knn").is_dir() else []:
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise asm.AssembleError(f"{config.relative_to(out)}: {exc}") from None
        need.add(_vision_name("siglip", data, str(config.relative_to(out))))
    manifests = 0
    for path in sorted((out / "cls").rglob("*.json")) if (out / "cls").is_dir() else []:
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise asm.AssembleError(f"{path.relative_to(out)}: {exc}") from None
        if not isinstance(manifest, dict) or manifest.get("format") not in ("kw_cls_v1", "kw_cls_v2"):
            continue
        manifests += 1
        for i, m in enumerate(manifest.get("members") or []):
            m = m if isinstance(m, dict) else {}
            need.add(_vision_name(m.get("backbone"), m.get("vision_config"), f"{path.relative_to(out)} member {i}"))
    if (out / "cls").is_dir() and not manifests:
        raise asm.AssembleError("cls/ is shipped without a kw_cls_v1 manifest")
    text = (out / "assets.json").read_text(encoding="utf-8") if (out / "assets.json").is_file() else ""
    return sorted(name for name in need if name not in text)


def install_knobs(out, data=None):
    """knobs.json in the folder: big/knobs.py's SLOT bytes of data (None = {} = off), validated against the folder's
    files and the header codes of its kw_config.json, then read back with knobs.load. Raises AssembleError."""
    from big import knobs, knobs_zip
    try:
        return knobs_zip.install(out, data)
    except knobs.KnobError as exc:
        raise asm.AssembleError(f"knobs.json: {exc}") from None


L4_SMS = 58      # the scoring GPU
# Fill marks a ZIP may not keep. Since the v2 docs patch (11/30) only README27.md's two "<<채울 것" lines carry
# one; the other marks are older template forms, kept so an old template cannot slip through.
PLACEHOLDERS = ("ADAPTER_REVISION", "<<채울 것", "<<DET-", "<</DET-")
# assets.json names each hash of a shipped file as "제출물 <folder path> sha256:<hex>" (v2 docs patch)
SHIPPED_HASH = re.compile(r"제출물 (\S+) sha256:([0-9a-f]{64})")
TRITON_MANIFEST = BIG / "repro27" / "triton_cache_manifest.json"     # the first ZIP's tar (744 files)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_shipped_hashes(out):
    """Every "제출물 <path> sha256:<hex>" in the folder's assets.json must name a file of the folder with that
    sha256. Returns the number checked; raises AssembleError listing every missing or different file."""
    out = Path(out)
    text = (out / "assets.json").read_text(encoding="utf-8")
    pairs = sorted(set(SHIPPED_HASH.findall(text)))
    bad = []
    for rel, want in pairs:
        path = out / rel
        if not path.is_file():
            bad.append(f"{rel}: not in the folder")
        elif _sha256_file(path) != want:
            bad.append(f"{rel}: sha256 differs from assets.json ({want[:12]}...)")
    if bad:
        raise asm.AssembleError("assets.json hashes do not match the folder: " + "; ".join(bad))
    return len(pairs)


def triton_tar_report(tar_path, manifest=None):
    """sha256, file counts and a member-by-member comparison (name and sha256) of a triton_cache.tar with the
    first ZIP's manifest. The README's 구성 row is filled from this (F1); missing files mean kernels that would
    have to be compiled in the scoring image, which has no C compiler."""
    counts, members = {}, {}
    with tarfile.open(tar_path) as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name[2:] if m.name.startswith("./") else m.name
            members[name] = hashlib.sha256(tar.extractfile(m).read()).hexdigest()
            ext = name.rsplit(".", 1)[-1] if "." in name.rsplit("/", 1)[-1] else ""
            counts[ext] = counts.get(ext, 0) + 1
    report = {"tar_sha256": _sha256_file(tar_path), "n_files": len(members), "by_extension": dict(sorted(counts.items()))}
    manifest = Path(manifest or TRITON_MANIFEST)
    if manifest.is_file():
        ref = json.loads(manifest.read_text(encoding="utf-8"))["members"]
        report["vs_first_zip"] = {
            "same": sum(1 for n in members if ref.get(n) == members[n]),
            "changed": sorted(n for n in members if n in ref and ref[n] != members[n]),
            "missing": sorted(n for n in ref if n not in members),
            "added": sorted(n for n in members if n not in ref)}
    return report


def unfilled_placeholders(out):
    """[(file, placeholder)] still present in the folder's README.md and assets.json."""
    found = []
    for name in ("README.md", "assets.json"):
        path = Path(out) / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        found += [(name, mark) for mark in PLACEHOLDERS if mark in text]
    return found


def check_tune_cache(path):
    """The tune file must be one the library loads (coop_autotune.cu:129-170: magic, format 1, record size 32) with
    at least one record, and every record must be usable on an L4 (coop_autotune.cu:240-245: a launch grid of 1..58
    SMs, concurrency >= 1; the grid width differs per key, it is what the tuner picked). Returns its sha256
    (written to exl3_config.json, compared again at run time). Whether the keys match the scoring GPU shows only at
    run time (exl3_stats tune_cache new_records = 0)."""
    from big import exl3gen
    path = Path(path)
    if not path.is_file():
        raise asm.AssembleError(f"tune cache not found: {path}")
    data = path.read_bytes()
    if int.from_bytes(data[12:16], "little") != 32:
        raise asm.AssembleError(f"tune cache {path}: record size is not 32")
    records = exl3gen.tune_file_records(data)
    if not records:
        raise asm.AssembleError(f"tune cache {path}: not a coop_autotune_v1.bin the library loads, or no records")
    bad = [r for r in records.values() if not (1 <= r[2] <= L4_SMS and r[3] >= 1 and r[1] > 0)]
    if bad:
        raise asm.AssembleError(f"tune cache {path}: {len(bad)} records not usable on an L4 (grid 1..{L4_SMS}, "
                                f"concurrency >= 1), e.g. {bad[0]}")
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description="27B submission folder (ExLlamaV3)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path)
    p.add_argument("--wheel-dir", type=Path, required=True)
    p.add_argument("--triton-cache-tar", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, required=True, help="JSON {code: threshold} (or a file with header_thresholds)")
    p.add_argument("--yn-head", type=Path)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--caselib", type=Path, default=CASELIB)
    p.add_argument("--laws", type=Path)
    p.add_argument("--link", choices=("copy", "hard"), default="copy")
    p.add_argument("--force", action="store_true")
    p.add_argument("--tune-cache", type=Path, help="coop_autotune_v1.bin made on an L4 by big/tune_probe.py (fixed GEMM picks)")
    p.add_argument("--allow-no-tune-cache", action="store_true",
                   help="with --zip: build the ZIP without coop_autotune_v1.bin (outputs then differ run to run)")
    p.add_argument("--settings-bundle", choices=("on", "off"), default="on",
                   help="on: hazards-close stop + prefill cooldown 1 + batch 200 (12/02); off: the v2_det configuration")
    p.add_argument("--hgemm-f16acc", choices=("", "0", "1"), default="0",
                   help="pin the prefill GEMM's fp16-accumulate choice (EXL3_HGEMM_F16ACC). Default 0 = cuBLAS, what the "
                        "L4 probe chose in 4 of 4 fresh processes (det27, 11/30); \"\" = timed per process")
    p.add_argument("--assets-json", type=Path, default=ASSETS, help="filled assets.json (default: the template)")
    p.add_argument("--text-mode", choices=TEXT_MODES, default="caselib2",
                   help="caselib2 (v2_det), caselib2_outcome (caselib2 + gated outcome sentence, casebook "
                        "caselib_v2_outcome_clean.json) or a score-decomposition variant: min_text, normal (no casebook shipped)")
    p.add_argument("--docs", choices=DOCS, default="v2",
                   help="README/assets set: v2 (README27.md, assets27.template.json) or j (README27_j.md, "
                        "assets27_j.template.json; text modes caselib2_refs with casebook v2.4, or min_text)")
    p.add_argument("--zip", type=Path, help="also write this ZIP (tools/pack_zip.write_zip) and run pack_zip's checks on it")
    p.add_argument("--knobs", type=Path, help="knobs.json content (big/knobs.py); without it the slot holds {} (off)")
    p.add_argument("--extra", action="append", default=[], metavar="DEST=SRC",
                   help="ship SRC (file or folder) at DEST inside members/, knn/ or cls/ (p10: header members, kNN "
                        "corpus and tower, classifier); repeatable")
    args = p.parse_args(argv)
    data = json.loads(args.thresholds.read_text(encoding="utf-8"))
    thresholds = data.get("header_thresholds", data) if isinstance(data, dict) else data
    try:
        knobs_data = json.loads(args.knobs.read_text(encoding="utf-8")) if args.knobs else None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"조립 실패: --knobs {args.knobs}: {exc}")
    try:
        report = build(args.out, args.model_dir, args.adapter_dir, args.wheel_dir, args.triton_cache_tar, thresholds,
                       yn_head=args.yn_head, concurrency=args.concurrency, caselib=args.caselib, laws=args.laws,
                       link=args.link, force=args.force, assets_json=args.assets_json, tune_cache=args.tune_cache,
                       hgemm_f16acc=args.hgemm_f16acc, text_mode=args.text_mode,
                       settings_bundle=args.settings_bundle == "on", knobs_data=knobs_data, extras=args.extra,
                       docs=args.docs)
    except asm.AssembleError as exc:
        raise SystemExit(f"조립 실패: {exc}")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, ensure_ascii=False, indent=1))
    if args.zip:
        left = unfilled_placeholders(report["out"])
        if left:            # rehearsal folders may keep them; a ZIP to submit may not
            raise SystemExit(f"ZIP 을 만들지 않습니다. 채우지 않은 자리표시: {left}")
        cfg = report["exl3_config"]
        if not args.allow_no_tune_cache and not (cfg["tune_cache"] and cfg["tune_cache_sha256"]
                                                 and (Path(report["out"]) / cfg["tune_cache"]).is_file()):
            # README/assets describe fixed GEMM picks (det27, 11/30); without the file every run re-times them
            raise SystemExit("ZIP 을 만들지 않습니다. 커널 선택 파일이 없습니다(--tune-cache, 일부러 빼려면 --allow-no-tune-cache)")
        try:
            n_hashes = check_shipped_hashes(report["out"])
            undeclared = vision_declarations(report["out"])
        except asm.AssembleError as exc:
            raise SystemExit(f"ZIP 을 만들지 않습니다. {exc}")
        if undeclared:
            raise SystemExit(f"ZIP 을 만들지 않습니다. assets.json 에 쓰인 비전 모델이 적혀 있지 않습니다: {undeclared}")
        tcache = triton_tar_report(Path(report["out"]) / "triton_cache.tar")
        vs = tcache.get("vs_first_zip", {})
        print(json.dumps({"assets_hashes_checked": n_hashes, "triton_cache": {
            **{k: tcache[k] for k in ("tar_sha256", "n_files", "by_extension")},
            **({"vs_first_zip": {"same": vs["same"], "changed": len(vs["changed"]), "missing": len(vs["missing"]),
                                 "added": len(vs["added"])}} if vs else {"vs_first_zip": "manifest not found"})}},
                         ensure_ascii=False, indent=1))
        if vs.get("missing"):
            # those kernels would be compiled in the scoring image, which has no C compiler (README 구성, F1)
            raise SystemExit(f"ZIP 을 만들지 않습니다. triton_cache.tar 에 첫 ZIP 의 파일 {len(vs['missing'])}개가 없습니다"
                             f"(예: {vs['missing'][0]})")
        from tools import pack_zip
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        pack_zip.write_zip(report["out"], args.zip)
        checked = pack_zip.check_zip(args.zip)
        # kw/rt/vlm.py imports peft inside the transformers loader, which this submission never calls (main.py
        # swaps in the ExLlamaV3 generator; the 11/29 scoring-image rehearsal ran without peft). Only that line
        # is moved to the warnings; every other import problem still fails the check.
        lazy = [x for x in checked.problems if x.check == "imports" and x.where.startswith("kw/rt/vlm.py")
                and "peft" in (x.where + " " + x.message)]
        for x in lazy:
            checked.problems.remove(x)
            checked.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 제출에서는 부르지 않는 transformers 경로)")
        pack_zip.print_report(checked, f"{args.zip.name} 점검")
        return 0 if not checked.problems else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
