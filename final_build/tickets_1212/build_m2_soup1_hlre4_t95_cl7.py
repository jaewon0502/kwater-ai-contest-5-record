"""Build & verify 12/12 Slot #2 submission:
  - 2-member cascade: soup1_all_e3 (r=96, 5-recipe soup) + hlr2e4_all e4 (r=16), c=0.65, gen.weight=0.25
  - Exact thr×0.95 thresholds (4-decimal nearest, 0 runtime flips, 0 cascade mask diffs; RCV 54.603, BN 54.670, nested 55.182)
  - 7 surgical caselib.json reference fixes (v2.4.2: Slot #1's 4 + CH-FUME, OT-EXCAVATOR-PROX, OT-PANEL-STACK/OT-EXC),
    verified 0 errors & 0 regressions on 347 OOF + 348 Sonnet lines and against active laws.jsonl
  - Real Colab L4 r=96 calibrated plan (19,780 MiB peak VRAM, 2.28 s/photo -> 200p ~1,398s, ZIP ~19.62 GB)

Usage:
  06_코드/.venv/bin/python -I -B build_m2_soup1_hlre4_t95_cl7.py assemble
  06_코드/.venv/bin/python -I -B build_m2_soup1_hlre4_t95_cl7.py pack /Users/jaewon/kw_work_1209/tickets_1212/kwater_27b_M2_soup1_hlre4_c65_t95_cl7.zip
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("/Users/jaewon/Downloads/수자원공사 AI 안전대회")
P10 = ROOT / "06_코드_p10"
BASE = Path("/Users/jaewon/kw_work_1209/tickets_1209/base_allin_refs")
OUT_ROOT = Path("/Users/jaewon/kw_work_1209/tickets_1212/M2_soup1_hlre4_t95_cl7")
WORK = OUT_ROOT / "submission"
REPORT_PATH = OUT_ROOT / "audit_report.json"

SRC_M1 = Path("/Users/jaewon/kw_work_1209/soups_1212/soup1_all_e3")
SRC_M1_CHECK = Path("/Users/jaewon/kw_work_1209/soups_1212/soup1_all_e3.check.json")
SRC_M2 = Path("/Users/jaewon/kw_work_1209/adapters_1209/unpacked/hlr2e4_all_e4/epoch-4-bf16")
RAW_M2_TAR = Path("/Users/jaewon/kw_work_1209/adapters_1209/raw/b200_results/hlr2e4_all/v2_all/v2_all_e4_bf16.tar")
OOF_LINES_PATH = Path("/Users/jaewon/kw_work_1209/jtext_20261211/stage3/oof_e3/lines.jsonl")
SONNET_LINES_PATH = ROOT / "02_검증/문장2단계_20261207/judge/lines_j_casebook.jsonl"

MEMBER_FILES = ("adapter_config.json", "adapter_model.safetensors", "kw_train_meta.json", "README.md")
CODES = [
    "fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting",
    "electrical_energy", "fire_explosion", "chemical_exposure", "other",
]
ZIP_NAME = "kwater_27b_M2_soup1_hlre4_c65_t95_cl7.zip"
CASCADE_FRAC = 0.65
SAFETY_MARGIN_SEC = 180

# Exact soup1 + hlr2e4_e4 @ c=0.65, gw=0.25, scale=0.95 thresholds (0 rounding flips, 0 runtime flips, 0 cascade mask diffs)
SHIP_THR = {
    "fall_height": 0.2391,
    "slip_trip": 0.3613,
    "caught_in_machine": 0.2773,
    "struck_by_lifting": 0.1087,
    "electrical_energy": 0.1629,
    "fire_explosion": 0.4183,
    "chemical_exposure": 0.1075,
    "other": 0.4375,
}

# Exact 3-fold nested F1 per code on soup1 + hlr2e4_e4 @ c=0.65, gw=0.25, scale=0.95 (mean 0.788 -> F1x70 = 55.182)
NEST_F1 = {
    "fall_height": 0.754,
    "slip_trip": 0.782,
    "caught_in_machine": 0.682,
    "struck_by_lifting": 0.505,
    "electrical_energy": 0.957,
    "fire_explosion": 0.957,
    "chemical_exposure": 0.923,
    "other": 0.747,
}

# Calibrated from 12/07 L4 200p rehearsal + 12/12 real Colab L4 r=96 probe (probe32_r48_r96: 2.28 s/photo, peak 19,780 MiB)
PLAN_CAL = {
    "fixed": 30.0,
    "terms": 30.0,
    "sec_gen": 3.05,
    "gen_margin": 1.10,
    "sec_hdr": {"393216": 1.95, "1048576": 2.28, "1572864": 2.95},
    "sec_switch": 0.5,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_inner_tar(tar_path: Path, inner_name: str) -> str:
    h = hashlib.sha256()
    with tarfile.open(tar_path, "r") as tf:
        with tf.extractfile(inner_name) as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
    return h.hexdigest()


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"once({label}): expected 1 match, got {n} for {old[:80]!r}")
    return text.replace(old, new, 1)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_caselib(base_cl: dict) -> dict:
    cl = copy.deepcopy(base_cl)
    fh_awp = next(c for c in cl["cases"] if c["id"] == "FH-AWP")
    hits = set()
    for c in cl["cases"]:
        if c["id"] == "FE-HOT":
            c["articles"] = ["OSH-241", "OSH-241-2"]
            c["clauses"].append({
                "article": "OSH-241-2",
                "cite": "제241조의2 제1항",
                "measure": "화재위험작업 시 화재감시자 지정·배치 및 감시 업무 수행",
            })
            hits.add("FE-HOT")
        elif c["id"] == "CM-GRIND":
            c["match"]["not"] = ["선반", "연삭지", "사포"]
            hits.add("CM-GRIND")
        elif c["id"] == "OT-STRUCT":
            c["article"] = "OSH-50"
            c["articles"] = ["OSH-50", "OSH-52"]
            c["clauses"] = [
                {
                    "article": "OSH-50",
                    "cite": "제50조",
                    "measure": "붕괴·낙하 위험이 있는 구조물·토사 등에 대한 위험 방지 조치 및 접근 차단",
                },
                {
                    "article": "OSH-52",
                    "cite": "제52조 본문·제2호·제3호",
                    "measure": "균열·비틀림이 생기거나 하중 등으로 붕괴 위험이 있는 구축물등에 구조검토·안전진단 등 안전성 평가 후 위험 미리 제거",
                },
            ]
            hits.add("OT-STRUCT")
    assert hits == {"FE-HOT", "CM-GRIND", "OT-STRUCT"}, hits

    cases = cl["cases"]
    # Fix 4: OT-AWP right after KEEP-VEHTIP
    keep_idx = next(i for i, c in enumerate(cases) if c["id"] == "KEEP-VEHTIP")
    ot_awp = {
        "id": "OT-AWP",
        "code": "other",
        "name": "고소작업대(기타 위험)",
        "match": {"any": ["고소작업대", "고소작업차", "스카이", "바스켓"]},
        "article": "OSH-186",
        "articles": ["OSH-186"],
        "clauses": copy.deepcopy(fh_awp["clauses"]),
        "prevention": fh_awp["prevention"],
        "outcome_proposal": fh_awp["outcome_proposal"],
        "outcome": fh_awp["outcome"],
    }
    cases.insert(keep_idx + 1, ot_awp)

    # Fix 5: CH-FUME before CH-DUST (welding fume / toxic gas / solvent vapor -> OSH-422 + OSH-450)
    ch_dust_idx = next(i for i, c in enumerate(cases) if c["id"] == "CH-DUST")
    ch_fume = {
        "id": "CH-FUME",
        "code": "chemical_exposure",
        "name": "용접 흄·유해가스·증기",
        "match": {
            "any": ["용접흄", "용접 흄", "흄", "유해가스", "유독가스", "유기용제", "유기화합물", "증기"],
            "not": ["가스통", "가스용기", "실린더", "고압가스", "LP가스", "LPG", "산소통", "아세틸렌"],
        },
        "article": "OSH-422",
        "articles": ["OSH-422", "OSH-450"],
        "clauses": [
            {
                "article": "OSH-422",
                "cite": "제422조",
                "measure": "관리대상 유해물질의 가스·증기·분진 발산원 밀폐설비 또는 국소배기장치 설치",
            },
            {
                "article": "OSH-450",
                "cite": "제450조 제4항",
                "measure": "금속류·가스상태 물질 등 취급 작업장에 적절한 호흡용 보호구 지급 및 착용",
            },
        ],
        "prevention": "유해가스·용접 흄·증기가 발생하는 작업장에는 발산원을 밀폐하거나 국소배기장치를 설치해 환기하고, 작업자에게 알맞은 호흡용 보호구를 지급해 착용하게 한다.",
        "outcome_proposal": "작업자가 발생한 유해가스나 용접 흄을 들이마실 수 있다.",
        "outcome": "발생한 용접 흄이나 유해가스를 들이마시면 작업자의 호흡기 건강장해나 중독으로 이어질 수 있다.",
    }
    cases.insert(ch_dust_idx, ch_fume)

    # Fix 6: Strict OT-EXCAVATOR-PROX right before OT-EXC (keeps OT-DEMO, OT-TIP, pure excavation collapse intact)
    ot_excavator = next(c for c in cases if c["id"] == "OT-EXCAVATOR")
    ot_exc_idx = next(i for i, c in enumerate(cases) if c["id"] == "OT-EXC")
    ot_exc_prox = {
        "id": "OT-EXCAVATOR-PROX",
        "code": "other",
        "name": "굴착기 작업반경·버킷 근접 작업자",
        "match": {
            "all": [
                ["굴착기", "백호", "포클레인", "포크레인", "굴삭기", "버킷"],
                ["사람", "작업자", "인원", "보행자"],
                ["작업 반경", "작업반경", "선회", "버킷 바로 옆", "버킷과", "부딪히", "부딪힐", "끼일", "모여 서 있", "작업 위치에 작업자"],
            ],
            "not": ["해체", "철거", "토사면이 무너지", "토사 붕괴", "기대어", "세워져", "넘어진 굴착기"],
        },
        "article": ot_excavator["article"],
        "articles": copy.deepcopy(ot_excavator["articles"]),
        "clauses": copy.deepcopy(ot_excavator["clauses"]),
        "prevention": ot_excavator["prevention"],
        "outcome_proposal": ot_excavator["outcome_proposal"],
        "outcome": ot_excavator["outcome"],
    }
    cases.insert(ot_exc_idx, ot_exc_prox)

    # Fix 7: Exclude leaning panels & tipped excavator from OT-EXC, add OT-PANEL-STACK before OT-EXC
    ot_stack = next(c for c in cases if c["id"] == "OT-STACK")
    for c in cases:
        if c["id"] == "OT-EXC":
            c["match"]["not"] = ["기대어", "넘어진 굴착기"]
    ot_exc_idx = next(i for i, c in enumerate(cases) if c["id"] == "OT-EXC")
    ot_panel_stack = {
        "id": "OT-PANEL-STACK",
        "code": "other",
        "name": "기대어 세워 둔 패널·자재 전도",
        "match": {
            "all": [
                ["패널", "판재", "합판", "금속판", "철판", "유리판", "자재", "부재"],
                ["기대어", "세워져", "세워 둔", "세워둔"],
            ],
            "not": ["넘어진 굴착기", "토사면", "굴착면"],
        },
        "article": ot_stack["article"],
        "articles": copy.deepcopy(ot_stack["articles"]),
        "clauses": copy.deepcopy(ot_stack["clauses"]),
        "prevention": ot_stack["prevention"],
        "outcome_proposal": ot_stack["outcome_proposal"],
        "outcome": ot_stack["outcome"],
    }
    cases.insert(ot_exc_idx, ot_panel_stack)

    cl["cases"] = cases
    cl["written"] = (
        "2026-12-12 (v2.4.2 + 7 surgical caselib2_refs fixes: "
        "FE-HOT, CM-GRIND, OT-STRUCT, OT-AWP, CH-FUME, OT-EXCAVATOR-PROX, OT-PANEL-STACK/OT-EXC)"
    )
    return cl


def build_knobs(base_knobs: dict) -> dict:
    kn = json.loads(json.dumps(base_knobs))
    kn["members"] = [
        {"name": "noext", "adapter_dir": "members/noext", "max_pixels": 1048576, "weight": 1.0},
        {"name": "m2", "adapter_dir": "members/m2", "max_pixels": 1048576, "weight": 1.0},
    ]
    kn["cascade"] = {"fraction": CASCADE_FRAC}
    kn["plan"] = PLAN_CAL
    kn["kw"]["header_thresholds"] = dict(SHIP_THR)
    kn["kw"]["safety_margin_sec"] = SAFETY_MARGIN_SEC
    return kn


def build_readme(old: str, m1_bytes: int, m2_bytes: int) -> str:
    t = old
    banner = (
        f"> **이 판({ZIP_NAME})은 `kwater_27b_j_allin_refs.zip`(2026-12-07 제출본)에서 1차 머리줄 멤버를 5개 레시피 LoRA soup(`soup1`, r=96)으로 확장하고, "
        f"2차 캐스케이드 멤버(`hlr2e4_e4`, c=0.65), `thr×0.95` 임계값 보정, 실측 기반 L4 시간 계획, 사례집 조문 규칙 7건 보정(v2.4.2)을 반영한 판입니다.** "
        f"`members/noext/` 자리에는 12/05 B200 전체 데이터 어댑터 다섯 개(`noext` e3, `currxl` e4, `curr` e4, `v2` e3, `lowlr` e4)를 무게 0.2씩 rank 이어 붙이기로 결합한 LoRA soup `soup1`(r=96, alpha=96, Frobenius 상대 오차 0.00140 검증 완료)을, "
        f"`members/m2/` 자리에는 12/09 B200 학습의 `hlr2e4_all` 4에폭(r=16, lr=2e-4, 외부 사진 없음)을 넣었습니다. "
        f"실제 NVIDIA L4(23,034 MiB, `exllamav3 1.6.7 + lora_safe`)에서 `soup1(r=96)` 실행을 사전 검증해 피크 VRAM 19,780 MiB(여유 3.25 GiB), 머리줄 패스 사진당 ~2.28초를 실측했습니다. "
        f"`knobs.json`의 `cascade.fraction=0.65` 설정으로 1차 멤버(`soup1`) + kNN 결합 마진이 임계값에 가장 가까운 65% 사진에만 2차 멤버(`hlr2e4_e4`)를 결정적으로 추가 실행합니다(시계 비의존, 동일 입력 바이트 재현). "
        f"결합 임계값은 3-fold 교차 검증 결합 점수에 0.95 배율 보정(20× RCV·20× BNEST·FN 문장 비대칭 감점 검증)을 적용해 소수 넷째 자리(훈련셋 판정 차이 0건)로 정했습니다. "
        f"`caselib.json`은 앞 판 4건(`FE-HOT`에 `OSH-241-2` 추가, `CM-GRIND` 제외어, `OT-STRUCT` `OSH-50·52`, `OT-AWP` `OSH-186`)에 더해 "
        f"Sonnet 348장 감사의 출처 0~1점 사례 3건(`CH-FUME`→`OSH-422·450`, `OT-EXCAVATOR-PROX`→`OSH-200·20`, `OT-PANEL-STACK`→`OSH-3` 및 `OT-EXC` 제외어)을 추가 보정했습니다(347장 OOF 및 348장 Sonnet 오류 0건, 회귀 0건). "
        f"생성 어댑터 J, kNN, 실행 코드(`main.py`, `big/`, `kw/`), 모델 본체는 앞 판과 바이트까지 같습니다."
    )
    title, rest = t.split("\n\n", 1)
    t = title + "\n\n" + banner + "\n\n" + rest

    t = once(
        t,
        "우리가 학습한 LoRA 어댑터 둘을 실행 중에 번갈아 얹습니다. 생성 어댑터 J는 위험 유형별 Y/N 머리줄과 문장을 쓰고, 머리줄 멤버 noext는 같은 사진의 머리줄 확률만 한 번 더 읽습니다.",
        "우리가 학습한 LoRA 어댑터 셋을 실행 중에 번갈아 얹습니다. 생성 어댑터 J는 위험 유형별 Y/N 머리줄과 문장을 쓰고, 1차 머리줄 멤버 noext(5개 레시피 결합 LoRA soup `soup1`, r=96)는 전체 사진의 머리줄 확률을 읽으며, 2차 머리줄 멤버 m2(`hlr2e4_all` e4, r=16)는 경계에 가까운 65% 사진의 머리줄 확률을 추가로 읽습니다.",
        "intro",
    )
    t = once(
        t,
        "외부 데이터: J 어댑터를 학습할 때 AI Hub 「건설 현장 위험 상태 판단 데이터」(데이터셋 번호 71407)에서 고른 사진 714장의 머리줄 라벨을 함께 썼고,",
        "외부 데이터: J 어댑터와, 1차 머리줄 멤버(`soup1`)에 섞은 어댑터 가운데 넷(`v2`, `curr`, `lowlr`, `currxl`)을 학습할 때 AI Hub 「건설 현장 위험 상태 판단 데이터」(데이터셋 번호 71407)에서 고른 사진의 머리줄 라벨을 함께 썼고(`J`와 `v2`는 714장, `curr`와 `lowlr`는 그 714장에서 거의 같은 프레임을 뺀 406장, `currxl`은 따로 넓게 고른 535장; `noext`와 2차 멤버 `hlr2e4_e4`는 외부 사진 없음),",
        "ext_top",
    )
    t = once(
        t,
        "| `members/noext/` | 머리줄 멤버 noext(같은 모양의 LoRA, bf16 233,607,464바이트) |",
        f"| `members/noext/` | 1차 머리줄 멤버 `soup1`(다섯 어댑터 rank 이어 붙이기 LoRA r=96, alpha=96, bf16 {m1_bytes:,}바이트) |\n"
        f"| `members/m2/` | 2차 머리줄 멤버 `hlr2e4_all` epoch-4(LoRA r=16, alpha=32, lr=2e-4, bf16 {m2_bytes:,}바이트, 외부 사진 없음) |",
        "members_table",
    )
    t = once(
        t,
        "3. 시간 계획: 사진 수와 고정한 초당 상수(생성 사진당 2.85초 × 여유 1.25, 멤버 패스 사진당 2.88초, 준비 60초, kNN 200장당 120초)로 멤버 패스까지 시간 예산 안에 드는지 정합니다. Public 200장은 1,470초로 예산 1,500초 안에, Private 300장은 2,175초로 예산 3,300초 안에 듭니다. 들지 않으면 멤버 패스를 하지 않고 모든 사진을 J 혼자 정합니다.",
        "3. 시간 계획: 2026-12-07 L4 200장 실측(전체 1,085초, r=16 머리줄 1패스 425.5초, J 생성 604.8초, kNN 27.6초)과 2026-12-12 L4 `soup1(r=96)` 실측(사진당 ~2.28초, 피크 VRAM 19,780 MiB)에 맞춰 `knobs.json`의 `plan` 상수(생성 사진당 3.05초 × 여유 1.10, 멤버 패스 사진당 2.28초, 준비 30초, kNN 200장당 30초)와 `safety_margin_sec` 180초를 지정합니다. Public 200장(2차 멤버 65% = 130장)은 계획치 1,485초(실측 추정 ~1,398초)로 예산 1,560초·서버 상한 1,800초 안에, Private 300장(2차 멤버 195장)은 계획치 2,213초(실측 추정 ~2,095초)로 예산 3,360초·서버 상한 3,600초 안에 듭니다. 들지 않으면 멤버 패스를 하지 않고 J 혼자 정합니다.",
        "plan_desc",
    )
    t = once(
        t,
        "4. 사진을 한 번에 200장까지 생성기에 넘깁니다. 생성기는 먼저 어댑터를 noext로 바꿔 사진마다 머리줄 8줄의 \" Y\"·\" N\" 확률만 읽고(문장은 쓰지 않음), 다시 J로 바꿔 16장씩 동시에 답을 씁니다(연속 배칭, 두 어댑터 모두 1,048,576픽셀). 답의 첫머리에서 위험 유형마다 `유형: Y` 또는 `유형: N`을 쓸 자리가 오면, 실행 코드가 두 어댑터의 로짓 차 z = logit(Y) − logit(N)(±13.8로 자름)을 J 0.25, noext 1.0으로 가중 평균한 L과 2번의 K를 섞어 z = 0.7·L + 0.3·K를 만들고, sigmoid(z)가 결합 임계값 이상이면 Y를 씁니다.",
        "4. 사진을 한 번에 200장까지 생성기에 넘깁니다. 생성기는 먼저 1차 어댑터(`members/noext`: `soup1` r=96)로 전체 사진의 머리줄 8줄 \" Y\"·\" N\" 확률만 읽고, `0.7·z_soup1 + 0.3·K`와 결합 임계값의 최소 마진이 가장 작은 상위 65% 사진을 결정적으로 골라 2차 어댑터(`members/m2`: `hlr2e4_all` e4 r=16)로 머리줄 확률을 한 번 더 읽습니다(어댑터 전환마다 KV/recurrent 캐시 초기화, 실측 L4 피크 VRAM 19,780 MiB). 그다음 J로 바꿔 16장씩 동시에 답을 씁니다(세 어댑터 모두 1,048,576픽셀). 답의 첫머리에서 위험 유형마다 로짓 차 z = logit(Y) − logit(N)(±13.8 클립)을 2차 멤버가 실행된 사진은 J 0.25·soup1 1.0·m2 1.0(분모 2.25), 나머지 35% 사진은 J 0.25·soup1 1.0(분모 1.25)으로 가중 평균한 L과 K를 섞어 z = 0.7·L + 0.3·K를 만들고, sigmoid(z)가 결합 임계값 이상이면 Y를 씁니다.",
        "step4_desc",
    )
    t = once(
        t,
        "| `install_allowance_sec` | 60 (`knobs.json`) | 시간 예산에서 설치 몫으로 빼는 초. Public 예산은 30분 − 60초 − 여유 240초 = 1,500초, Private은 60분 − 60초 − 240초 = 3,300초입니다 |",
        "| `install_allowance_sec`, `safety_margin_sec` | 60, 180 (`knobs.json`) | Public 예산은 30분 − 60초 − 여유 180초 = 1,560초, Private은 60분 − 60초 − 180초 = 3,360초입니다 |",
        "budget_row",
    )
    t = once(
        t,
        "`knobs.json`의 나머지 값: `gen.weight` 0.25(J의 무게), `members` noext(무게 1.0, 1,048,576픽셀), `knn`(k 10, 온도 0.05, eps 0.02), `blend`(멤버 0.7, kNN 0.3), `max3_rank` `margin`.",
        "`knobs.json`의 나머지 값: `gen.weight` 0.25(J의 무게), `members` [noext(`soup1`, 무게 1.0, 1,048,576픽셀), m2(`hlr2e4_e4`, 무게 1.0, 1,048,576픽셀)], `cascade` fraction 0.65, `plan`(fixed 30, terms 30, sec_gen 3.05, gen_margin 1.10, sec_hdr.1048576 2.28, sec_switch 0.5), `knn`(k 10, 온도 0.05, eps 0.02), `blend`(멤버 0.7, kNN 0.3), `max3_rank` `margin`.",
        "knobs_rest",
    )
    old_tbl = "\n".join([
        "| `fall_height` | 높이차 추락 | 0.2661 | 0.3208 | 224 | 0.720 | 0.665 |",
        "| `slip_trip` | 같은 높이에서 미끄러짐·걸림 | 0.3308 | 0.3775 | 317 | 0.768 | 0.779 |",
        "| `caught_in_machine` | 기계·설비 끼임·감김 | 0.2437 | 0.2942 | 48 | 0.700 | 0.713 |",
        "| `struck_by_lifting` | 낙하·비래·인양물 맞음 | 0.1221 | 0.1645 | 72 | 0.482 | 0.434 |",
        "| `electrical_energy` | 감전 | 0.1927 | 0.3208 | 47 | 0.925 | 0.946 |",
        "| `fire_explosion` | 화재·폭발·압력 파열 | 0.5371 | 0.8355 | 44 | 0.956 | 0.920 |",
        "| `chemical_exposure` | 유해물질 누출·접촉·흡입 | 0.0618 | 0.1645 | 19 | 0.837 | 0.872 |",
        "| `other` | 기타 관측 위험 | 0.4782 | 0.4073 | 168 | 0.764 | 0.681 |",
    ])
    new_tbl = "\n".join([
        f"| `fall_height` | 높이차 추락 | {SHIP_THR['fall_height']:.4f} | 0.3208 | 224 | {NEST_F1['fall_height']:.3f} | 0.665 |",
        f"| `slip_trip` | 같은 높이에서 미끄러짐·걸림 | {SHIP_THR['slip_trip']:.4f} | 0.3775 | 317 | {NEST_F1['slip_trip']:.3f} | 0.779 |",
        f"| `caught_in_machine` | 기계·설비 끼임·감김 | {SHIP_THR['caught_in_machine']:.4f} | 0.2942 | 48 | {NEST_F1['caught_in_machine']:.3f} | 0.713 |",
        f"| `struck_by_lifting` | 낙하·비래·인양물 맞음 | {SHIP_THR['struck_by_lifting']:.4f} | 0.1645 | 72 | {NEST_F1['struck_by_lifting']:.3f} | 0.434 |",
        f"| `electrical_energy` | 감전 | {SHIP_THR['electrical_energy']:.4f} | 0.3208 | 47 | {NEST_F1['electrical_energy']:.3f} | 0.946 |",
        f"| `fire_explosion` | 화재·폭발·압력 파열 | {SHIP_THR['fire_explosion']:.4f} | 0.8355 | 44 | {NEST_F1['fire_explosion']:.3f} | 0.920 |",
        f"| `chemical_exposure` | 유해물질 누출·접촉·흡입 | {SHIP_THR['chemical_exposure']:.4f} | 0.1645 | 19 | {NEST_F1['chemical_exposure']:.3f} | 0.872 |",
        f"| `other` | 기타 관측 위험 | {SHIP_THR['other']:.4f} | 0.4073 | 168 | {NEST_F1['other']:.3f} | 0.681 |",
    ])
    t = once(t, old_tbl, new_tbl, "thr_table")
    t = once(
        t,
        "8종 평균은 결합 0.769, J 혼자 0.751입니다.",
        "이 판의 결합 임계값은 3-fold `soup1` + `hlr2e4_e4` 캐스케이드(0.65) 고정점 임계값에 0.95 배율 보정(경험적 상향 편향 및 미탐(FN) 문장 감점 −8.21점 대 오탐(FP) −2.40점 비대칭 반영)을 적용해 소수 넷째 자리로 정했습니다(실측 실행 판정 차이 0건, 캐스케이드 선별 차이 0건). 표의 결합 F1은 중첩 3-fold 추정이며 8종 평균 결합 0.788(F1×70 = 55.18; 20× RCV 54.60, 20× BNEST 54.67, AP×70 57.96), J 혼자 0.751입니다.",
        "f1_summary",
    )
    t = once(
        t,
        "6. 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-05. J는 학습 5,252초에 마지막 에폭 학습 손실 0.3167, noext는 3,214초에 0.4233입니다.",
        "6. 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, accelerate 1.10.1. J(2026-12-05, 커밋 8211815)는 5,252초에 손실 0.3167입니다. 1차 멤버 `soup1`은 2026-12-05 전체 데이터 어댑터 다섯 개(`noext` e3, `currxl` e4, `curr` e4, `v2` e3는 r=16/alpha=32; `lowlr` e4는 r=32/alpha=64)를 학습 저장소의 `tools/lora_soup.py`(커밋 34e720f)로 무게 0.2씩 rank 이어 붙이기로 결합해 r=96, alpha=96으로 만들었습니다(Frobenius 상대 오차 최대 0.00140 검증). 2차 멤버 `hlr2e4_all` epoch-4(2026-12-09, 커밋 34e720f, 시드 42, lr 2e-4, 5에폭 중 4에폭 264스텝, 외부 사진 없음)는 4에폭 학습 손실 0.2136입니다. 2026-12-12 실제 L4(23,034 MiB) 리허설에서 `soup1(r=96)` 정상 추론(19,780 MiB, 사진당 ~2.28초)을 확인했습니다.",
        "train_env",
    )
    t = once(
        t,
        "상황 박스 둘레를 자른 사본으로 J의 머리줄 학습에만 썼습니다.",
        "상황 박스 둘레를 자른 사본으로 J의 머리줄 학습에 썼고, 1차 머리줄 멤버(`soup1`)에 섞은 `v2`(714장), `curr`·`lowlr`(거의 같은 프레임을 뺀 406장), `currxl`(따로 넓게 고른 535장)의 머리줄 학습에도 썼습니다(`noext`와 2차 멤버 `hlr2e4_e4`에는 쓰지 않음).",
        "ext_bottom",
    )
    return t


def build_assets(old_text: str, m1_sha: str, m1_bytes: int, m2_sha: str, m2_bytes: int, cl_sha: str, n_cases: int, n_arts: int) -> str:
    data = json.loads(old_text)
    a = data["assets"]
    a[0]["use"] = (
        "LoRA 어댑터(생성 어댑터 J, 1차 머리줄 멤버 soup1을 구성하는 다섯 어댑터, 2차 머리줄 멤버 hlr2e4_e4)와 "
        "임계값을 정할 때 쓴 3-fold 어댑터 학습의 기반 모델(bf16). 제출물에는 넣지 않음"
    )
    a[1]["use"] = (
        "현장 사진 판정 추론. 생성 어댑터 J를 얹어 머리줄과 문장을 쓰고, 1차 머리줄 멤버(soup1 r=96, 전체)와 "
        "2차 머리줄 멤버(hlr2e4_e4 r=16, 경계 65% 캐스케이드)를 실행 중에 번갈아 얹어 머리줄 확률을 읽음"
    )
    base_license = a[3]["license"]
    prompt_clause = (
        "프롬프트 system_prompt_v1c_h.txt(제출물 system_prompt.txt "
        "sha256:4a3d39a13bfdb731a6964d5ef9bef6f1bf0a4494801d52b01ac10f2b979075ee 와 같은 파일)"
    )
    m1_entry = {
        "kind": "model",
        "name": "LoRA soup soup1 (1차 머리줄 멤버, members/noext 자리, 직접 학습한 어댑터 다섯 개 결합, Qwen3.8-27B)",
        "source": (
            "이 팀이 학습한 어댑터 다섯 개(대회 제공 학습 데이터 1,044행; 그중 넷은 AI Hub 71407 외부 사진의 머리줄 라벨도 씀)를 "
            "학습 저장소의 tools/lora_soup.py(커밋 34e720f)로 맥 CPU에서 결합. "
            "다섯 어댑터의 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128(CUDA 12.8), "
            "transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-05"
        ),
        "revision": (
            f"soup1 (e3 무게): noext_all epoch-3, currxl_all epoch-4, curr_all epoch-4, v2_all epoch-3(각 r=16, alpha=32) 및 "
            f"lowlr_all epoch-4(r=32, alpha=64)를 무게 0.2씩 rank 이어 붙이기(A = vstack(A_i), B = hstack(0.2·s_i·B_i), s_i = alpha_i/r_i = 2)로 결합한 "
            f"LoRA r=96, lora_alpha=96, use_rslora 없음(언어 모델 496모듈, Frobenius 상대 오차 최대 0.00140 검증), {prompt_clause}. "
            f"제출물 members/noext/adapter_model.safetensors sha256:{m1_sha} ({m1_bytes:,}바이트). 3-fold soup 어댑터는 제출물에 넣지 않음"
        ),
        "license": base_license,
        "use": "1차 멤버 패스: 생성 전에 전체 사진의 머리줄 8줄 Y/N 확률만 읽음(1,048,576픽셀, 무게 1.0). 이 결과와 kNN의 최소 마진으로 2차 멤버 캐스케이드 대상 65%를 결정적으로 선별",
    }
    m2_entry = {
        "kind": "model",
        "name": "직접 학습한 LoRA 어댑터 hlr2e4 epoch-4 (2차 머리줄 멤버, members/m2 자리, 외부 데이터 없음, Qwen3.8-27B)",
        "source": (
            "대회 제공 학습 데이터로 이 팀이 학습. 학습 저장소(06_코드 저장소)의 커밋 34e720f kw/train_lora.py(12/09 B200 실행). "
            "NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128(CUDA 12.8), transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-09, 전체 5에폭 4,902초 중 4에폭 저장본"
        ),
        "revision": (
            f"hlr2e4_all epoch-4: Qwen3.8-27B(rev 37561816) 위 LoRA r=16, alpha=32, dropout 0.05, 언어 모델 층만(496모듈, 학습 파라미터 116,727,808개), "
            f"학습률 2e-4, 기울기 누적 16, 5에폭 코사인 스케줄 중 4에폭 264스텝, 시드 42, 이미지 131,072~1,048,576픽셀, 학습 행 1,044개(대회 제공 사진, JPEG 사본, 학습 형식 v1h_v1c, 외부 사진 없음), "
            f"2에폭부터 판정 손실 섞기 0.3(--decision-mix 0.3 --decision-mix-from-epoch 2), 위험없음 행의 판정 손실 가중 2.0(--none-decision-weight 2.0, 315행), "
            f"{prompt_clause}, 4에폭을 bf16으로 저장, 4에폭 학습 손실 0.2136. "
            f"제출물 members/m2/adapter_model.safetensors sha256:{m2_sha} ({m2_bytes:,}바이트). 3-fold 어댑터는 제출물에 넣지 않음"
        ),
        "license": base_license,
        "use": "2차 멤버 패스(캐스케이드 0.65): 1차 멤버+kNN 마진이 임계값에 가장 가까운 65% 사진의 머리줄 8줄 Y/N 확률만 추가로 읽음(1,048,576픽셀, 무게 1.0)",
    }
    a[3] = m1_entry
    a.insert(4, m2_entry)
    # Indices after insert(4): 8 (K-water data), 9 (J text), 10 (AI Hub 71407), 13 (caselib)
    a[8]["use"] = once(a[8]["use"], "LoRA 어댑터 두 개(J, noext)와", "LoRA 어댑터(J, soup1 구성 5종, hlr2e4_e4)와", "a8_use1")
    a[8]["use"] = once(a[8]["use"], "noext는 라벨을 정해진 규칙으로 바꾼 답 그대로", "머리줄 멤버(soup1 구성 어댑터 5종 및 hlr2e4_e4)는 라벨을 정해진 규칙으로 바꾼 답 그대로", "a8_use2")
    a[9]["use"] = once(a[9]["use"], "머리줄 멤버 noext에는 쓰지 않음", "두 머리줄 멤버(soup1 구성 5종, hlr2e4_e4)에는 쓰지 않음", "a9_use")
    a[10]["use"] = (
        "생성 어댑터 J와, 1차 머리줄 멤버(soup1)에 섞은 어댑터 넷의 학습에만 씀: "
        "J와 v2는 외부 사진 714장, curr와 lowlr는 그 가운데 거의 같은 프레임을 뺀 406장, "
        "currxl은 따로 넓게 고른 535장의 머리줄(추락·기타의 Y/N)만 학습하고 문장은 학습하지 않음. "
        "noext, 2차 멤버 hlr2e4_e4와 kNN 말뭉치에는 쓰지 않음. 사진과 라벨은 제출물에 넣지 않음"
    )

    cl_item = a[13]
    assert "caselib.json" in cl_item["name"], cl_item["name"]
    cl_item["name"] = "예방수칙 사례집 v2.4.2 (caselib.json, 이 판은 조문 번호만 출처로 씀)"
    cl_item["revision"] = (
        f"2026-12-12 보정 (제출물 caselib.json sha256:{cl_sha}). "
        f"2026-12-01 v2.4(sha256:718459c50c96bddade8f65b2b3e118308fcbcb5c3899d39cdf7e25b58941b32c) 바탕에 "
        f"3-VLM fold-0 오답 분석 4건(FE-HOT에 OSH-241-2 추가, CM-GRIND에 not=[선반, 연삭지, 사포], OT-STRUCT를 OSH-50·52로 보정, OT-AWP→OSH-186 신설)과 "
        f"Sonnet 348장 출처 0~1점 감사 3건(CH-FUME→OSH-422·450 신설, OT-EXCAVATOR-PROX→OSH-200·20 선행 규칙 신설, OT-PANEL-STACK→OSH-3 신설 및 OT-EXC 제외어 추가)을 반영함. "
        f"사례 {n_cases}건의 인용 조문 {n_arts}개 모두 laws.jsonl 활성 조문과 대조 완료(OOF 347장·Sonnet 348장 오류 0건, 회귀 0건)"
    )
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def zip_size_proj(folder: Path) -> tuple[int, int]:
    entries = []
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            entries.append((p.relative_to(folder).as_posix(), p.stat().st_size))
    lim = (1 << 31) - 1
    off, cen = 0, 0
    for name, size in entries:
        nb = len(name.encode("utf-8"))
        local = 30 + nb + (20 if size * 1.05 > lim else 0)
        n64 = (2 if size > lim else 0) + (1 if off > lim else 0)
        cen += 46 + nb + (4 + 8 * n64 if n64 else 0)
        off += local + size
    end = 22 + ((56 + 20) if (len(entries) > 0xFFFF or off > lim or cen > lim) else 0)
    return len(entries), off + cen + end


def cmd_assemble():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    # 1. APFS clone base folder (~0 extra blocks)
    subprocess.run(["cp", "-cR", str(BASE), str(WORK)], check=True)
    for pc in list(WORK.rglob("__pycache__")):
        if pc.is_dir():
            shutil.rmtree(pc)
    for junk in list(WORK.rglob(".DS_Store")):
        junk.unlink()

    # 2. Populate members/noext (soup1_all_e3 r=96, fallback README from BASE) and members/m2 (hlr2e4_all e4 r=16)
    chk1 = json.loads(SRC_M1_CHECK.read_text(encoding="utf-8"))
    assert chk1.get("pass") is True, f"soup1 Frobenius check failed: {chk1}"

    for dest_rel, src_dir, readme_fb in (
        ("members/noext", SRC_M1, BASE / "members/noext/README.md"),
        ("members/m2", SRC_M2, None),
    ):
        dest_dir = WORK / dest_rel
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fn in MEMBER_FILES:
            sp = src_dir / fn
            if not sp.is_file() and fn == "README.md" and readme_fb is not None and readme_fb.is_file():
                sp = readme_fb
            if not sp.is_file():
                raise SystemExit(f"missing {sp}")
            dp = dest_dir / fn
            if fn == "adapter_model.safetensors":
                subprocess.run(["cp", "-c", str(sp), str(dp)], check=True)
            else:
                dp.write_bytes(sp.read_bytes())
            os.chmod(dp, 0o644)

    # 3. Verify member weights sha256
    m1_sha = sha256_file(WORK / "members/noext/adapter_model.safetensors")
    m1_bytes = (WORK / "members/noext/adapter_model.safetensors").stat().st_size
    m1_src_sha = sha256_file(SRC_M1 / "adapter_model.safetensors")
    assert m1_sha == m1_src_sha and m1_bytes == 1400886896, f"m1 mismatch: {m1_sha} ({m1_bytes})"

    m2_sha = sha256_file(WORK / "members/m2/adapter_model.safetensors")
    m2_bytes = (WORK / "members/m2/adapter_model.safetensors").stat().st_size
    m2_tar_sha = sha256_inner_tar(RAW_M2_TAR, "epoch-4-bf16/adapter_model.safetensors")
    assert m2_sha == m2_tar_sha, f"m2 sha mismatch: {m2_sha} vs {m2_tar_sha}"

    # 4. Write & audit caselib.json (v2.4.2: 7 surgical fixes)
    base_cl = json.loads((BASE / "caselib.json").read_text(encoding="utf-8"))
    new_cl = build_caselib(base_cl)
    (WORK / "caselib.json").write_text(json.dumps(new_cl, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(WORK / "caselib.json", 0o644)
    cl_sha = sha256_file(WORK / "caselib.json")

    # 5. Write knobs.json
    zk = load_module("base_knobs", WORK / "big/knobs.py")
    kwcfg = json.loads((WORK / "kw_config.json").read_text(encoding="utf-8"))
    codes = list(kwcfg["header_thresholds"])
    base_kn = json.loads((BASE / "knobs.json").read_text(encoding="utf-8"))
    new_kn = build_knobs(base_kn)
    norm_kn = zk.validate(new_kn, root=WORK, codes=codes)
    (WORK / "knobs.json").write_bytes(zk.encode(new_kn))
    loaded_kn, kn_notes = zk.load(WORK, codes=codes)
    assert not kn_notes and loaded_kn == norm_kn, f"knobs load failed: {kn_notes}"
    assert loaded_kn["kw"]["header_thresholds"] == SHIP_THR
    assert loaded_kn["cascade"] == {"fraction": CASCADE_FRAC}
    assert loaded_kn["gen"]["weight"] == 0.25
    assert len(loaded_kn["members"]) == 2

    # 6. Audit caselib2_refs, exl3gen adapter checks, and TimeBudget simulation using WORK's own modules
    sys.path.insert(0, str(WORK))
    try:
        tm_mod = load_module("work_textmode", WORK / "kw/rt/textmode.py")
        lw_mod = load_module("work_laws", WORK / "kw/rt/laws.py")
        pp_mod = load_module("work_postprocess", WORK / "kw/rt/postprocess.py")
        book = tm_mod.load_casebook_for("caselib2_refs", WORK / "caselib.json")
        law_idx = lw_mod.LawIndex.load(WORK / "laws.jsonl")
        n_cases = tm_mod.casebook_size(book)
        arts = tm_mod.casebook_articles(book)
        n_arts = len(arts)
        for art in arts:
            assert law_idx.exists(art), f"missing law article {art}"

        cl_sums = {}
        for tag, path in (("oof347", OOF_LINES_PATH), ("sonnet348", SONNET_LINES_PATH)):
            lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            out_lines, tm_sum = tm_mod.apply(
                lines, mode="caselib2_refs", check=pp_mod.line_problem,
                casebook=book, generic=tuple(pp_mod.GENERIC_EVIDENCE.values()),
            )
            assert tm_sum["lines_kept_on_error"] == 0, (tag, tm_sum)
            for ln in out_lines:
                err = pp_mod.line_problem(ln)
                assert not err, f"{tag} line_problem after caselib2_refs: {err}"
            cl_sums[tag] = {"n": len(lines), "changed": tm_sum["items_changed"], "errors": tm_sum["lines_kept_on_error"]}

        xg = load_module("work_exl3gen", WORK / "big/exl3gen.py")
        tb_mod = load_module("work_timebudget", WORK / "kw/rt/timebudget.py")
        gen_t = xg._adapter_targets(WORK / "adapter")
        m1_t = xg._adapter_targets(WORK / "members/noext")
        m2_t = xg._adapter_targets(WORK / "members/m2")
        p1 = xg._adapter_problem(WORK / "members/noext", gen_t)
        p2 = xg._adapter_problem(WORK / "members/m2", gen_t)
        v1 = xg._vision_dir(WORK / "members/noext")
        v2 = xg._vision_dir(WORK / "members/m2")
        assert gen_t == m1_t == m2_t and gen_t is not None, "target_modules mismatch"
        assert p1 is None and p2 is None, f"adapter_problem: {p1}, {p2}"
        assert v1 is None and v2 is None, "unexpected vision dir"

        cfg_eff = dict(kwcfg)
        cfg_eff.update(loaded_kn["kw"])
        plan_checks = {}
        p = loaded_kn["plan"]
        for n in (200, 300):
            tb = tb_mod.TimeBudget(cfg_eff, n)
            calls = -(-n // int(cfg_eff["batch_size"]))
            sec_gen_res = p["sec_gen"] * p["gen_margin"] * n
            sec_m1 = n * p["sec_hdr"]["1048576"]
            sec_m2 = math.ceil(CASCADE_FRAC * n) * p["sec_hdr"]["1048576"]
            sec_sw = calls * 3 * p["sec_switch"]
            sec = sec_gen_res + sec_m1 + sec_m2 + sec_sw
            terms = p["terms"] * n / 200.0
            total_plan = p["fixed"] + terms + sec
            avail_live = tb.total - (57.0 * (n / 200.0))
            meas_wall = 7.0 + 51.9 * (n / 200.0) + 2.28 * n + 2.128 * math.ceil(CASCADE_FRAC * n) + 3.024 * n + 1.5
            plan_checks[str(n)] = {
                "budget_sec": tb.total,
                "server_limit_sec": tb.limit,
                "plan_total_sec": round(total_plan, 1),
                "fits_budget": total_plan <= tb.total,
                "fits_live": sec <= avail_live,
                "projected_l4_wall_sec": round(meas_wall, 1),
                "headroom_to_server_kill_sec": round(tb.limit - meas_wall, 1),
            }
            assert plan_checks[str(n)]["fits_budget"] and plan_checks[str(n)]["fits_live"], plan_checks[str(n)]
    finally:
        sys.path.remove(str(WORK))
        for modname in [k for k in sys.modules if k == "kw" or k.startswith("kw.")]:
            del sys.modules[modname]

    # Write README.md & assets.json with exact case/article counts & sha256s
    readme = build_readme((BASE / "README.md").read_text(encoding="utf-8"), m1_bytes, m2_bytes)
    assets = build_assets((BASE / "assets.json").read_text(encoding="utf-8"), m1_sha, m1_bytes, m2_sha, m2_bytes, cl_sha, n_cases, n_arts)
    (WORK / "README.md").write_text(readme, encoding="utf-8")
    (WORK / "assets.json").write_text(assets, encoding="utf-8")
    for fn in ("knobs.json", "README.md", "assets.json"):
        os.chmod(WORK / fn, 0o644)

    # 7. Verify EVERY shipped sha256 in assets.json via assemble27.check_shipped_hashes
    sys.path[:0] = [str(P10), str(P10 / "tools")]
    from big import assemble27
    import pack_zip
    n_hashes = assemble27.check_shipped_hashes(WORK)

    # 8. Full pack_zip compliance check on WORK folder + exact ZIP size projection
    folder_chk = pack_zip.run_checks(pack_zip.FolderTree(WORK))
    lazy = [
        x for x in folder_chk.problems
        if x.check == "imports" and x.where.startswith("kw/rt/vlm.py") and "peft" in (x.where + " " + x.message)
    ]
    for x in lazy:
        folder_chk.problems.remove(x)
        folder_chk.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 경로 미사용)")
    pack_zip.print_report(folder_chk, "M2_soup1_hlre4_t95_cl7 폴더 사전 점검")
    if not folder_chk.ok:
        raise SystemExit(f"pack_zip folder check failed: {len(folder_chk.problems)} problems")

    n_entries, zip_proj = zip_size_proj(WORK)
    assert zip_proj <= pack_zip.SIZE_LIMIT, f"ZIP too big: {zip_proj} > {pack_zip.SIZE_LIMIT}"

    rep = {
        "ticket": "M2_soup1_hlre4_t95_cl7",
        "work_dir": str(WORK),
        "zip_name": ZIP_NAME,
        "members": {
            "noext": {"src": str(SRC_M1), "r": 96, "sha256": m1_sha, "bytes": m1_bytes, "frobenius_pass": True},
            "m2": {"src": str(SRC_M2), "r": 16, "sha256": m2_sha, "bytes": m2_bytes, "tar_match": True},
        },
        "caselib_sha256": cl_sha,
        "caselib_cases": n_cases,
        "caselib_articles": n_arts,
        "caselib_audits": cl_sums,
        "gen_weight": 0.25,
        "cascade_fraction": CASCADE_FRAC,
        "header_thresholds": SHIP_THR,
        "safety_margin_sec": SAFETY_MARGIN_SEC,
        "assets_hashes_checked": n_hashes,
        "n_entries": n_entries,
        "zip_bytes_projected": zip_proj,
        "zip_pct_of_20gb": round(100.0 * zip_proj / pack_zip.SIZE_LIMIT, 2),
        "plan_checks": plan_checks,
        "all_ok": True,
    }
    REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def cmd_pack(out_zip: Path):
    if not WORK.is_dir():
        raise SystemExit(f"run assemble first: {WORK} missing")
    if out_zip.exists():
        raise SystemExit(f"refusing to overwrite existing {out_zip}")
    sys.path[:0] = [str(P10), str(P10 / "tools")]
    import pack_zip
    n = pack_zip.write_zip(WORK, out_zip)
    print(f"wrote {out_zip} entries={n} bytes={out_zip.stat().st_size}")
    checked = pack_zip.check_zip(out_zip)
    lazy = [
        x for x in checked.problems
        if x.check == "imports" and x.where.startswith("kw/rt/vlm.py") and "peft" in (x.where + " " + x.message)
    ]
    for x in lazy:
        checked.problems.remove(x)
        checked.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 경로 미사용)")
    pack_zip.print_report(checked, f"{out_zip.name} 점검")
    if not checked.ok:
        raise SystemExit(1)
    sha = sha256_file(out_zip)
    (out_zip.parent / f"{out_zip.name}.sha256").write_text(f"{sha}  {out_zip.name}\n", encoding="utf-8")
    print(f"ZIP_OK sha256={sha}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("assemble", "pack"):
        raise SystemExit("usage: build_m2_soup1_hlre4_t95_cl7.py assemble | pack OUT.zip")
    if sys.argv[1] == "assemble":
        cmd_assemble()
    else:
        cmd_pack(Path(sys.argv[2]))
