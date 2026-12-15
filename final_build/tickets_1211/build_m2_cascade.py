"""Build & verify 2-member cascade submission (noext6042_all e3 + hlr2e4_all e4, cascade f=0.65).

Usage:
  # Step 1: Assemble APFS-cloned folder + run all 7 audits (~0.5 GB real disk, safe in <17 GB free):
  06_코드/.venv/bin/python -I -B build_m2_cascade.py assemble

  # Step 2: Pack verified submission ZIP (requires >=19 GB free disk):
  06_코드/.venv/bin/python -I -B build_m2_cascade.py pack /Users/jaewon/kw_work_1209/tickets_1211/kwater_27b_M2_n6042_hlre4_c65.zip
"""
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("/Users/jaewon/Downloads/수자원공사 AI 안전대회")
P10 = ROOT / "06_코드_p10"
BASE = Path("/Users/jaewon/kw_work_1209/tickets_1209/base_allin_refs")
OUT_ROOT = Path("/Users/jaewon/kw_work_1209/tickets_1211/M2_n6042_hlre4")
WORK = OUT_ROOT / "submission"
REPORT_PATH = OUT_ROOT / "audit_report.json"

SRC_M1 = Path("/Users/jaewon/kw_work_1209/adapters_1209/unpacked/noext6042_all_e3/epoch-3-bf16")
SRC_M2 = Path("/Users/jaewon/kw_work_1209/adapters_1209/unpacked/hlr2e4_all_e4/epoch-4-bf16")
RAW_M1_TAR = Path("/Users/jaewon/kw_work_1209/adapters_1209/raw/b200_results/noext6042_all/v2_all/v2_all_e3_bf16.tar")
RAW_M2_TAR = Path("/Users/jaewon/kw_work_1209/adapters_1209/raw/b200_results/hlr2e4_all/v2_all/v2_all_e4_bf16.tar")

MEMBER_FILES = ("adapter_config.json", "adapter_model.safetensors", "kw_train_meta.json", "README.md")
CODES = [
    "fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting",
    "electrical_energy", "fire_explosion", "chemical_exposure", "other",
]
ZIP_NAME = "kwater_27b_M2_n6042_hlre4_c65.zip"
CASCADE_FRAC = 0.65
SAFETY_MARGIN_SEC = 180

# Exact 7-seed pooled thresholds at cascade f=0.65 (computed from 12/05 + 12/09 3-fold OOF; 0 rounding flips)
POOLED_THR = {
    "fall_height": 0.2507,
    "slip_trip": 0.2321,
    "caught_in_machine": 0.2839,
    "struck_by_lifting": 0.1135,
    "electrical_energy": 0.1556,
    "fire_explosion": 0.4597,
    "chemical_exposure": 0.1212,
    "other": 0.4676,
}

# Strictly zero-leakage LSO pooled nested F1 on noext6042 + hlr2e4_e4 @ f=0.65 (mean 0.7750 -> F1x70 = 54.250)
LSO_F1 = {
    "fall_height": 0.736,
    "slip_trip": 0.769,
    "caught_in_machine": 0.674,
    "struck_by_lifting": 0.479,
    "electrical_energy": 0.957,
    "fire_explosion": 0.967,
    "chemical_exposure": 0.872,
    "other": 0.747,
}

# Calibrated from 12/07 L4 measured rehearsal (200 photos: fixed+knn 51.9s, hdr 2.128s/photo, gen 3.024s/photo)
PLAN_CAL = {
    "fixed": 30.0,
    "terms": 30.0,
    "sec_gen": 3.05,
    "gen_margin": 1.10,
    "sec_hdr": {"393216": 1.85, "1048576": 2.15, "1572864": 2.80},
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


def build_knobs(base_knobs: dict) -> dict:
    kn = json.loads(json.dumps(base_knobs))
    kn["members"] = [
        {"name": "noext", "adapter_dir": "members/noext", "max_pixels": 1048576, "weight": 1.0},
        {"name": "m2", "adapter_dir": "members/m2", "max_pixels": 1048576, "weight": 1.0},
    ]
    kn["cascade"] = {"fraction": CASCADE_FRAC}
    kn["plan"] = PLAN_CAL
    kn["kw"]["header_thresholds"] = dict(POOLED_THR)
    kn["kw"]["safety_margin_sec"] = SAFETY_MARGIN_SEC
    return kn


def build_readme(old: str, m1_bytes: int, m2_bytes: int) -> str:
    t = old
    banner = (
        f"> **이 판({ZIP_NAME})은 `kwater_27b_j_allin_refs.zip`(2026-12-07 제출본)에서 머리줄 멤버를 2-멤버 캐스케이드 앙상블로 확장하고 결합 임계값·시간 계획을 갱신한 판입니다.** "
        f"`members/noext/` 자리에는 12/09 B200 학습의 `noext6042_all` 3에폭(r=16, 외부 사진 없음)을, 새로 추가한 `members/m2/` 자리에는 같은 12/09 B200 학습의 `hlr2e4_all` 4에폭(r=16, lr=2e-4, 외부 사진 없음)을 넣었습니다. "
        f"`knobs.json`의 `cascade.fraction=0.65` 설정으로 1차 멤버(`noext6042`) + kNN 결합 마진이 임계값에 가장 가까운 65% 사진에만 2차 멤버(`hlr2e4_e4`)를 결정적으로 추가 실행합니다(시계 비의존, 동일 입력 바이트 재현). "
        f"결합 임계값은 7개 `noext` 시드 × `hlr2e4_e4`의 3-fold 교차 검증 결합 점수를 합쳐 정한 풀링 임계값이며, `plan` 상수는 2026-12-07 L4 200장 실측(1,085초, 머리줄 패스 425.5초, 생성 604.8초)에 맞춰 보정했습니다. "
        f"생성 어댑터 J, kNN, 사례집, 실행 코드(`main.py`, `big/`, `kw/`), 모델 본체는 앞 판과 바이트까지 같습니다."
    )
    title, rest = t.split("\n\n", 1)
    t = title + "\n\n" + banner + "\n\n" + rest

    t = once(
        t,
        "우리가 학습한 LoRA 어댑터 둘을 실행 중에 번갈아 얹습니다. 생성 어댑터 J는 위험 유형별 Y/N 머리줄과 문장을 쓰고, 머리줄 멤버 noext는 같은 사진의 머리줄 확률만 한 번 더 읽습니다.",
        "우리가 학습한 LoRA 어댑터 셋을 실행 중에 번갈아 얹습니다. 생성 어댑터 J는 위험 유형별 Y/N 머리줄과 문장을 쓰고, 1차 머리줄 멤버 noext(noext6042_all e3)는 전체 사진의 머리줄 확률을 읽으며, 2차 머리줄 멤버 m2(hlr2e4_all e4)는 경계에 가까운 65% 사진의 머리줄 확률을 추가로 읽습니다.",
        "intro",
    )
    t = once(
        t,
        "| `members/noext/` | 머리줄 멤버 noext(같은 모양의 LoRA, bf16 233,607,464바이트) |",
        f"| `members/noext/` | 1차 머리줄 멤버 noext6042_all epoch-3(같은 모양의 LoRA r=16, alpha=32, bf16 {m1_bytes:,}바이트, 외부 사진 없음) |\n"
        f"| `members/m2/` | 2차 머리줄 멤버 hlr2e4_all epoch-4(같은 모양의 LoRA r=16, alpha=32, lr=2e-4, bf16 {m2_bytes:,}바이트, 외부 사진 없음) |",
        "members_table",
    )
    t = once(
        t,
        "3. 시간 계획: 사진 수와 고정한 초당 상수(생성 사진당 2.85초 × 여유 1.25, 멤버 패스 사진당 2.88초, 준비 60초, kNN 200장당 120초)로 멤버 패스까지 시간 예산 안에 드는지 정합니다. Public 200장은 1,470초로 예산 1,500초 안에, Private 300장은 2,175초로 예산 3,300초 안에 듭니다. 들지 않으면 멤버 패스를 하지 않고 모든 사진을 J 혼자 정합니다.",
        "3. 시간 계획: 2026-12-07 L4 200장 실측(전체 1,085초, 머리줄 1패스 425.5초, J 생성 604.8초, kNN 27.6초)에 맞춰 `knobs.json`의 `plan` 상수(생성 사진당 3.05초 × 여유 1.10, 멤버 패스 사진당 2.15초, 준비 30초, kNN 200장당 30초)와 `safety_margin_sec` 180초를 지정합니다. Public 200장(2차 멤버 65% = 130장)은 계획치 1,442초(실측 추정 ~1,369초)로 예산 1,560초·서버 상한 1,800초 안에, Private 300장(2차 멤버 195장)은 계획치 2,147초로 예산 3,360초·서버 상한 3,600초 안에 듭니다. 들지 않으면 멤버 패스를 하지 않고 J 혼자 정합니다.",
        "plan_desc",
    )
    t = once(
        t,
        "4. 사진을 한 번에 200장까지 생성기에 넘깁니다. 생성기는 먼저 어댑터를 noext로 바꿔 사진마다 머리줄 8줄의 \" Y\"·\" N\" 확률만 읽고(문장은 쓰지 않음), 다시 J로 바꿔 16장씩 동시에 답을 씁니다(연속 배칭, 두 어댑터 모두 1,048,576픽셀). 답의 첫머리에서 위험 유형마다 `유형: Y` 또는 `유형: N`을 쓸 자리가 오면, 실행 코드가 두 어댑터의 로짓 차 z = logit(Y) − logit(N)(±13.8로 자름)을 J 0.25, noext 1.0으로 가중 평균한 L과 2번의 K를 섞어 z = 0.7·L + 0.3·K를 만들고, sigmoid(z)가 결합 임계값 이상이면 Y를 씁니다.",
        "4. 사진을 한 번에 200장까지 생성기에 넘깁니다. 생성기는 먼저 1차 어댑터(noext: noext6042_all e3)로 전체 사진의 머리줄 8줄 \" Y\"·\" N\" 확률만 읽고, `0.7·z_noext + 0.3·K`와 결합 임계값의 최소 마진이 가장 작은 상위 65% 사진을 결정적으로 골라 2차 어댑터(m2: hlr2e4_all e4)로 머리줄 확률을 한 번 더 읽습니다(어댑터 전환마다 KV/recurrent 캐시 초기화, VRAM 피크는 단일 r16과 동일). 그다음 J로 바꿔 16장씩 동시에 답을 씁니다(세 어댑터 모두 1,048,576픽셀). 답의 첫머리에서 위험 유형마다 로짓 차 z = logit(Y) − logit(N)(±13.8 클립)을 2차 멤버가 실행된 사진은 J 0.25·noext 1.0·m2 1.0(분모 2.25), 나머지 35% 사진은 J 0.25·noext 1.0(분모 1.25)으로 가중 평균한 L과 K를 섞어 z = 0.7·L + 0.3·K를 만들고, sigmoid(z)가 결합 임계값 이상이면 Y를 씁니다.",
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
        "`knobs.json`의 나머지 값: `gen.weight` 0.25(J의 무게), `members` [noext(무게 1.0, 1,048,576픽셀), m2(무게 1.0, 1,048,576픽셀)], `cascade` fraction 0.65, `plan`(fixed 30, terms 30, sec_gen 3.05, gen_margin 1.10, sec_hdr.1048576 2.15, sec_switch 0.5), `knn`(k 10, 온도 0.05, eps 0.02), `blend`(멤버 0.7, kNN 0.3), `max3_rank` `margin`.",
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
        f"| `fall_height` | 높이차 추락 | {POOLED_THR['fall_height']:.4f} | 0.3208 | 224 | {LSO_F1['fall_height']:.3f} | 0.665 |",
        f"| `slip_trip` | 같은 높이에서 미끄러짐·걸림 | {POOLED_THR['slip_trip']:.4f} | 0.3775 | 317 | {LSO_F1['slip_trip']:.3f} | 0.779 |",
        f"| `caught_in_machine` | 기계·설비 끼임·감김 | {POOLED_THR['caught_in_machine']:.4f} | 0.2942 | 48 | {LSO_F1['caught_in_machine']:.3f} | 0.713 |",
        f"| `struck_by_lifting` | 낙하·비래·인양물 맞음 | {POOLED_THR['struck_by_lifting']:.4f} | 0.1645 | 72 | {LSO_F1['struck_by_lifting']:.3f} | 0.434 |",
        f"| `electrical_energy` | 감전 | {POOLED_THR['electrical_energy']:.4f} | 0.3208 | 47 | {LSO_F1['electrical_energy']:.3f} | 0.946 |",
        f"| `fire_explosion` | 화재·폭발·압력 파열 | {POOLED_THR['fire_explosion']:.4f} | 0.8355 | 44 | {LSO_F1['fire_explosion']:.3f} | 0.920 |",
        f"| `chemical_exposure` | 유해물질 누출·접촉·흡입 | {POOLED_THR['chemical_exposure']:.4f} | 0.1645 | 19 | {LSO_F1['chemical_exposure']:.3f} | 0.872 |",
        f"| `other` | 기타 관측 위험 | {POOLED_THR['other']:.4f} | 0.4073 | 168 | {LSO_F1['other']:.3f} | 0.681 |",
    ])
    t = once(t, old_tbl, new_tbl, "thr_table")
    t = once(
        t,
        "8종 평균은 결합 0.769, J 혼자 0.751입니다.",
        "이 판의 결합 임계값은 단일 시드 과적합을 줄이기 위해 7개 noext 시드(42, 1042~6042) × hlr2e4_e4의 3-fold 캐스케이드(0.65) 결합 점수(총 7×1,044행)를 합쳐 소수 넷째 자리로 정했습니다(전 자릿수 대비 훈련셋 판정 차이 0건). 표의 결합 F1은 noext6042를 뺀 나머지 6개 시드 2-fold에서 임계값을 정해 남긴 fold의 noext6042+hlr2e4_e4에 적용한 엄격한 중첩(LSO) 추정이며, 8종 평균은 결합 0.775(F1×70 = 54.25, 앞 판 53.83 대비 +0.42), J 혼자 0.751입니다.",
        "f1_summary",
    )
    t = once(
        t,
        "6. 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-05. J는 학습 5,252초에 마지막 에폭 학습 손실 0.3167, noext는 3,214초에 0.4233입니다.",
        "6. 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, accelerate 1.10.1. J(2026-12-05, 커밋 8211815)는 5,252초에 손실 0.3167입니다. 이 판의 1차 멤버 `noext6042_all` epoch-3(2026-12-09, 커밋 34e720f, 시드 6042, lr 1e-4, 3에폭 198스텝, 외부 사진 없음)은 2,881초에 손실 0.4136이고, 2차 멤버 `hlr2e4_all` epoch-4(2026-12-09, 커밋 34e720f, 시드 42, lr 2e-4, 5에폭 스케줄 중 4에폭 264스텝, 외부 사진 없음)는 전체 5에폭 4,902초 중 4에폭 학습 손실 0.2136입니다. 두 멤버를 합친 L4 200장 실측 리허설은 아직 돌리지 않았고, 12/07 단일 멤버 실측치로 시간을 추정했습니다.",
        "train_env",
    )
    return t


def build_assets(old_text: str, m1_sha: str, m1_bytes: int, m2_sha: str, m2_bytes: int) -> str:
    data = json.loads(old_text)
    a = data["assets"]
    a[0]["use"] = (
        "LoRA 어댑터 세 개(생성 어댑터 J, 1차 머리줄 멤버 noext6042, 2차 머리줄 멤버 hlr2e4_e4)와 "
        "임계값을 정할 때 쓴 3-fold 어댑터 학습의 기반 모델(bf16). 제출물에는 넣지 않음"
    )
    a[1]["use"] = (
        "현장 사진 판정 추론. 생성 어댑터 J를 얹어 머리줄과 문장을 쓰고, 1차 머리줄 멤버(noext6042, 전체)와 "
        "2차 머리줄 멤버(hlr2e4_e4, 경계 65% 캐스케이드)를 실행 중에 번갈아 얹어 머리줄 확률을 읽음"
    )
    base_license = a[3]["license"]
    prompt_clause = (
        "프롬프트 system_prompt_v1c_h.txt(제출물 system_prompt.txt "
        "sha256:4a3d39a13bfdb731a6964d5ef9bef6f1bf0a4494801d52b01ac10f2b979075ee 와 같은 파일)"
    )
    m1_entry = {
        "kind": "model",
        "name": "직접 학습한 LoRA 어댑터 noext 시드 6042 (1차 머리줄 멤버, members/noext 자리, 외부 데이터 없음, Qwen3.8-27B)",
        "source": (
            "대회 제공 학습 데이터로 이 팀이 학습. 학습 저장소(06_코드 저장소)의 커밋 34e720f kw/train_lora.py(12/09 B200 실행). "
            "NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128(CUDA 12.8), transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-09, 학습 2,881초"
        ),
        "revision": (
            f"noext6042_all epoch-3: Qwen3.8-27B(rev 37561816) 위 LoRA r=16, alpha=32, dropout 0.05, 언어 모델 층만(496모듈, 학습 파라미터 116,727,808개), "
            f"학습률 1e-4, 기울기 누적 16, 3에폭 198스텝, 시드 6042, 이미지 131,072~1,048,576픽셀, 학습 행 1,044개(대회 제공 사진, JPEG 사본, 학습 형식 v1h_v1c, 외부 사진 없음), "
            f"2에폭부터 판정 손실 섞기 0.3(--decision-mix 0.3 --decision-mix-from-epoch 2), 위험없음 행의 판정 손실 가중 2.0(--none-decision-weight 2.0, 315행), "
            f"{prompt_clause}, 3에폭을 bf16으로 저장, 학습 손실 0.4136. "
            f"제출물 members/noext/adapter_model.safetensors sha256:{m1_sha} ({m1_bytes:,}바이트). 3-fold 어댑터는 제출물에 넣지 않음"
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
    # Indices after insert(4): old 7->8 (K-water data), old 8->9 (J text), old 9->10 (AI Hub)
    a[8]["use"] = once(a[8]["use"], "LoRA 어댑터 두 개(J, noext)와", "LoRA 어댑터 세 개(J, noext6042, hlr2e4_e4)와", "a8_use1")
    a[8]["use"] = once(a[8]["use"], "noext는 라벨을 정해진 규칙으로 바꾼 답 그대로", "두 머리줄 멤버(noext6042, hlr2e4_e4)는 라벨을 정해진 규칙으로 바꾼 답 그대로", "a8_use2")
    a[9]["use"] = once(a[9]["use"], "머리줄 멤버 noext에는 쓰지 않음", "두 머리줄 멤버(noext6042, hlr2e4_e4)에는 쓰지 않음", "a9_use")
    a[10]["use"] = once(a[10]["use"], "머리줄 멤버 noext와 kNN 말뭉치에는 쓰지 않음", "두 머리줄 멤버(noext6042, hlr2e4_e4)와 kNN 말뭉치에는 쓰지 않음", "a10_use")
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
    # 1. APFS clone base folder (~0 extra blocks), and strip any stray __pycache__ inside WORK only
    subprocess.run(["cp", "-cR", str(BASE), str(WORK)], check=True)
    for pc in list(WORK.rglob("__pycache__")):
        if pc.is_dir():
            shutil.rmtree(pc)
    for junk in list(WORK.rglob(".DS_Store")):
        junk.unlink()

    # 2. Populate members/noext (noext6042_all e3) and members/m2 (hlr2e4_all e4)
    for dest_rel, src_dir in (("members/noext", SRC_M1), ("members/m2", SRC_M2)):
        dest_dir = WORK / dest_rel
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fn in MEMBER_FILES:
            sp = src_dir / fn
            if not sp.is_file():
                raise SystemExit(f"missing {sp}")
            dp = dest_dir / fn
            if fn == "adapter_model.safetensors":
                subprocess.run(["cp", "-c", str(sp), str(dp)], check=True)
            else:
                dp.write_bytes(sp.read_bytes())
            os.chmod(dp, 0o644)

    # 3. Verify member weights sha256 against BOTH unpacked source AND raw inner tar
    m1_sha = sha256_file(WORK / "members/noext/adapter_model.safetensors")
    m1_bytes = (WORK / "members/noext/adapter_model.safetensors").stat().st_size
    m1_tar_sha = sha256_inner_tar(RAW_M1_TAR, "epoch-3-bf16/adapter_model.safetensors")
    assert m1_sha == m1_tar_sha, f"m1 sha mismatch: {m1_sha} vs {m1_tar_sha}"

    m2_sha = sha256_file(WORK / "members/m2/adapter_model.safetensors")
    m2_bytes = (WORK / "members/m2/adapter_model.safetensors").stat().st_size
    m2_tar_sha = sha256_inner_tar(RAW_M2_TAR, "epoch-4-bf16/adapter_model.safetensors")
    assert m2_sha == m2_tar_sha, f"m2 sha mismatch: {m2_sha} vs {m2_tar_sha}"

    # 4. Write knobs.json, README.md, assets.json
    zk = load_module("base_knobs", WORK / "big/knobs.py")
    kwcfg = json.loads((WORK / "kw_config.json").read_text(encoding="utf-8"))
    codes = list(kwcfg["header_thresholds"])
    base_kn = json.loads((BASE / "knobs.json").read_text(encoding="utf-8"))
    new_kn = build_knobs(base_kn)
    norm_kn = zk.validate(new_kn, root=WORK, codes=codes)
    (WORK / "knobs.json").write_bytes(zk.encode(new_kn))
    loaded_kn, kn_notes = zk.load(WORK, codes=codes)
    assert not kn_notes and loaded_kn == norm_kn, f"knobs load failed: {kn_notes}"
    assert loaded_kn["kw"]["header_thresholds"] == POOLED_THR
    assert loaded_kn["cascade"] == {"fraction": CASCADE_FRAC}
    assert len(loaded_kn["members"]) == 2

    readme = build_readme((BASE / "README.md").read_text(encoding="utf-8"), m1_bytes, m2_bytes)
    assets = build_assets((BASE / "assets.json").read_text(encoding="utf-8"), m1_sha, m1_bytes, m2_sha, m2_bytes)
    (WORK / "README.md").write_text(readme, encoding="utf-8")
    (WORK / "assets.json").write_text(assets, encoding="utf-8")
    for fn in ("knobs.json", "README.md", "assets.json"):
        os.chmod(WORK / fn, 0o644)

    # 5. Audit exl3gen adapter checks + exact _blend_plan & pass_time simulation using WORK's own modules!
    sys.path.insert(0, str(WORK))
    try:
        xg = load_module("work_exl3gen", WORK / "big/exl3gen.py")
        tb_mod = load_module("work_timebudget", WORK / "kw/rt/timebudget.py")
        cfg_mod = load_module("work_config", WORK / "kw/rt/config.py")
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

        # Simulate TimeBudget + _blend_plan + member pass_time exactly as exl3gen.py does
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
            # Measured L4 projection (12/07: setup+knn 51.9s @ 200, hdr 2.128s, gen 3.024s)
            avail_live = tb.total - (57.0 * (n / 200.0))
            m1_pass_time = avail_live - (sec_gen_res + sec_m2 + 2 * p["sec_switch"])
            m2_pass_time = (avail_live - 2.128 * n) - (sec_gen_res + p["sec_switch"])
            meas_wall = 7.0 + 51.9 * (n / 200.0) + 2.128 * (n + math.ceil(CASCADE_FRAC * n)) + 3.024 * n + 1.5
            plan_checks[str(n)] = {
                "budget_sec": tb.total,
                "server_limit_sec": tb.limit,
                "plan_total_sec": round(total_plan, 1),
                "plan_gen_sec": round(sec, 1),
                "fits_budget": total_plan <= tb.total,
                "fits_live": sec <= avail_live,
                "m1_pass_time_sec": round(m1_pass_time, 1),
                "m1_slowdown_tolerance": round(m1_pass_time / (2.128 * n), 2),
                "m2_pass_time_sec": round(m2_pass_time, 1),
                "m2_slowdown_tolerance": round(m2_pass_time / (2.128 * math.ceil(CASCADE_FRAC * n)), 2),
                "projected_l4_wall_sec": round(meas_wall, 1),
                "headroom_to_server_kill_sec": round(tb.limit - meas_wall, 1),
            }
            assert plan_checks[str(n)]["fits_budget"] and plan_checks[str(n)]["fits_live"], plan_checks[str(n)]
    finally:
        sys.path.remove(str(WORK))
        for modname in [k for k in sys.modules if k == "kw" or k.startswith("kw.")]:
            del sys.modules[modname]

    # 6. Verify EVERY shipped sha256 in assets.json via assemble27.check_shipped_hashes
    sys.path[:0] = [str(P10), str(P10 / "tools")]
    from big import assemble27
    import pack_zip
    n_hashes = assemble27.check_shipped_hashes(WORK)

    # 7. Full pack_zip compliance check on WORK folder + exact ZIP size projection
    folder_chk = pack_zip.run_checks(pack_zip.FolderTree(WORK))
    lazy = [
        x for x in folder_chk.problems
        if x.check == "imports" and x.where.startswith("kw/rt/vlm.py") and "peft" in (x.where + " " + x.message)
    ]
    for x in lazy:
        folder_chk.problems.remove(x)
        folder_chk.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 경로 미사용)")
    pack_zip.print_report(folder_chk, "M2_n6042_hlre4_c65 폴더 사전 점검")
    if not folder_chk.ok:
        raise SystemExit(f"pack_zip folder check failed: {len(folder_chk.problems)} problems")

    n_entries, zip_proj = zip_size_proj(WORK)
    assert zip_proj <= pack_zip.SIZE_LIMIT, f"ZIP too big: {zip_proj} > {pack_zip.SIZE_LIMIT}"

    rep = {
        "ticket": "M2_n6042_hlre4_c65",
        "work_dir": str(WORK),
        "zip_name": ZIP_NAME,
        "members": {
            "noext": {"src": str(SRC_M1), "sha256": m1_sha, "bytes": m1_bytes, "tar_match": True},
            "m2": {"src": str(SRC_M2), "sha256": m2_sha, "bytes": m2_bytes, "tar_match": True},
        },
        "cascade_fraction": CASCADE_FRAC,
        "header_thresholds": POOLED_THR,
        "safety_margin_sec": SAFETY_MARGIN_SEC,
        "knobs_bytes": (WORK / "knobs.json").stat().st_size,
        "knobs_notes": kn_notes,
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
        raise SystemExit("usage: build_m2_cascade.py assemble | pack OUT.zip")
    if sys.argv[1] == "assemble":
        cmd_assemble()
    else:
        cmd_pack(Path(sys.argv[2]))
