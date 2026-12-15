# K-water 현장사진 위험요인·예방조치 추론 제출물 (Qwen3.8-27B)

현장 사진 한 장을 보고 위험 유형, 판단 근거, 예방수칙, 가능성·중대성 점수, 예방수칙의 법령 출처를 대회 형식으로 냅니다. 모델은 Qwen3.8-27B를 EXL3 4.00bpw로 줄인 turboderp 양자화본이고, 대회 학습 데이터로 우리가 학습한 LoRA 어댑터를 실행 중에 얹습니다. 추론 엔진은 ExLlamaV3 1.6.7입니다. 모델, 어댑터, 엔진이 모두 들어 있어 인터넷 없이 실행되고, 운영사 채점 이미지에서 C 컴파일러 없이 돌도록 그 이미지 안에서 채운 Triton 커널 캐시를 함께 넣었습니다(다른 환경은 「알려진 한계」). 쓴 모델·데이터·라이브러리의 출처와 라이선스는 `assets.json`에 있습니다.

이 문서에서 "학습 저장소"는 학습 코드가 있는 06_코드 저장소의 big-exl3 가지를 말합니다. 이 ZIP의 실행 코드(`main.py`, `base_main.py`, `big/`, `kw/`)와 `system_prompt.txt`, `caselib.json`, 이 문서, `assets.json`은 조립할 때 그 저장소에서 복사한 것이고, 이 문서가 「학습 저장소의 …」로 가리키는 그 밖의 파일(학습 코드, 스크립트, 실행 기록)은 이 ZIP에 들어 있지 않습니다.

## 구성

| 경로 | 내용 |
|---|---|
| `main.py` | 대회 진입점. `base_main.py`를 그대로 부르되 모델 로드와 생성만 ExLlamaV3 생성기로 바꿉니다 |
| `base_main.py` | 평소의 진입점(시간 예산, 생성용 자식 프로세스, 실패 시 대체 줄) |
| `big/exl3gen.py` | ExLlamaV3 생성기. 머리줄 Y 확률을 읽어 임계값으로 판정, JSON이 닫히면 멈춤, Triton 캐시 풀기, GEMM 커널 선택 고정, LoRA를 모든 층에 더하는 실행 경로 |
| `kw/rt/` | 실행 코드(전체 흐름, 출력 형식 보정, 법령 조문 확인, 시간 예산, 오프라인 설정, 문장 모드). `kw/rt/vlm.py`의 transformers 모델 로더, `kw/rt/fusion.py`, `kw/rt/fakes.py`(시험용)는 이 제출물에서 쓰지 않습니다 |
| `kw/rt/hazard_defaults.json`, `kw/rt/law_defaults.json` | 학습 라벨을 집계해 만든 코드별 기본 점수와 기본 조문(문장은 들어 있지 않음) |
| `model/` | turboderp/Qwen3.8-27B-exl3 가지 4.00bpw, rev 113cf7ab958054860e43fb7f3063b1af19171095의 파일 17개를 그대로 넣었습니다(본체 4비트, 출력층 6비트). `model/README.md`와 `model/LICENSE`는 그 저장소의 것입니다 |
| `adapter/` | LoRA 어댑터(r=16, alpha=32, 언어 모델 층 496개 모듈, bf16 233,607,464바이트). `adapter/README.md`는 PEFT가 자동으로 만든 빈 양식이고 실행 때 읽지 않습니다 |
| `kw_config.json` | 실행 설정(아래 「설정」) |
| `exl3_config.json` | ExLlamaV3 설정: 모델 폴더(`model_dir`), 동시에 생성하는 사진 수 16, 어댑터 폴더, Triton 캐시 파일, LoRA 안전 경로(`lora_safe`), GEMM 커널 선택(`tune_cache`, `tune_cache_sha256`, `hgemm_f16acc`, 아래 「결정성」). `exact_yn_head`는 머리줄의 " Y"·" N" 두 로짓을 기반 모델의 원본 출력층 가중치로 다시 계산하는 선택 기능인데, 이 ZIP에서는 빈 값이라 쓰지 않습니다 |
| `system_prompt.txt` | 학습과 실행에 같이 쓰는 시스템 프롬프트(학습 기록의 `system_prompt_v1c_h.txt`와 같은 파일) |
| `laws.jsonl` | 운영사가 제공한 「산업안전보건기준에 관한 규칙」 조문(시행 2026-03-02), 수정 없음 |
| `caselib.json` | 예방수칙 사례집 v2(사례 47건). 문장 모드 `caselib2`가 씁니다(아래 「동작 방식」 3번) |
| `triton_cache.tar` | 운영사 채점 이미지(NVIDIA L4, Triton 3.6.0, CUDA 12.8) 안에서 미리 채운 Triton 커널 캐시(컴파일한 커널과 C 런처). 실행 때 `TMPDIR` 아래에 풀어 씁니다. 이 ZIP의 캐시: sha256 e406bcc7c63d5c6c57051ca295bd58898cefb1d893eca924edb5f894c5a54466, 파일 744개(.cubin 90개, .so 18개). 첫 27B ZIP의 tar(파일 744개, big/repro27/triton_cache_manifest.json)와 이름·내용이 모두 같음(더해진 파일 0, 바뀐 파일 0) |
| `coop_autotune_v1.bin` | ExLlamaV3의 EXL3 GEMM 커널 선택 기록. NVIDIA L4에서 학습 저장소의 `big/tune_probe.py`로 만들었고, 실행 때 `TMPDIR` 아래로 복사해 씁니다. 그 sha256은 `exl3_config.json`의 `tune_cache_sha256`에 적혀 있습니다(아래 「결정성」) |
| `requirements.lock`, `wheelhouse/` | 기본 이미지에 없는 패키지 12개(exllamav3 1.6.7과 의존 11종)의 휠과 sha256 고정 목록 |
| `assets.json` | 모델·데이터·라이브러리 출처, 라이선스, 시드 42 |

## 실행 환경과 실행

대회 기본 이미지(Ubuntu 24.04, Python 3.12, CUDA 12.8, PyTorch 2.11)와 24GB급 NVIDIA GPU 한 장을 기준으로 만들었습니다. 채점 서버와 같은 순서로 실행하면 됩니다.

```bash
cd /submission
pip install --no-index --find-links wheelhouse --only-binary=:all: --require-hashes -r requirements.lock
python main.py --input-dir /input --output-dir /output
```

- 입력: `/input/manifest.jsonl`(한 줄에 `{"image_id": "..."}`)과 `/input/images/<image_id>.jpg`
- 출력: `/output/submission.jsonl` 한 파일. manifest의 모든 사진에 한 줄씩 씁니다.
- 진행 상황은 표준 출력에만 씁니다. 캐시와 임시 파일은 `TMPDIR` 아래에만 만듭니다.
- 시드는 환경 변수 `KWATER_SEED`, 없으면 `assets.json`의 `seed`(42)를 씁니다. 생성은 탐욕적 디코딩(ArgmaxSampler)입니다.

## 첫 27B 제출물의 실측 (kwater_27b_v1.zip, 2026-11-29 채점 이미지 리허설)

아래 숫자는 이 ZIP이 아니라 첫 27B 제출물 `kwater_27b_v1.zip`(학습 저장소 커밋 9fe539c로 조립)을 잰 값입니다. 운영사 채점 이미지와 같은 이미지의 NVIDIA L4(23,034MiB)에서 컴파일러를 모두 치우고, uid 10001·읽기 전용 폴더·키트의 seccomp 샌드박스로 같은 폴더를 두 번 돌렸습니다. 사진은 학습 데이터 가운데 200장(bench200)입니다. 전체 데이터 어댑터가 학습한 사진이라 이 실행으로 정확도를 재지는 않았습니다.

| 항목 | 값 (첫 27B 제출물) |
|---|---|
| 오프라인 설치 | 6초 |
| 생성기 준비(모델·어댑터) | 12.8초, 11.9초 |
| 200장 전체 | 582초, 580초 (50장씩 4개 배치, 배치당 132~163초) |
| 시간 예산(Public) | 1,380초 = 30분 − 설치 몫 180초 − 여유 240초 |
| GPU 메모리 최대 | 18,568MiB(nvidia-smi), PyTorch 할당 최대 17.83GiB |
| 실행 중 새로 컴파일한 커널 | 0개 |
| 형식 검사(키트 `check_output.py`) | 200/200 유효 |
| 두 번 돌린 출력 | 200줄 중 15줄이 다름. 그중 1장은 위험 유형 조합이 다름(상태가 바뀐 사진 0장). 머리줄 P(Y)는 1,600칸 중 904칸이 다름(차이의 평균은 전체 칸 기준 0.0004, 다른 칸 기준 0.0008) |

첫 27B 제출물(50장씩)로는 Private 300장이 배치 6개였습니다. 이 ZIP은 한 번에 200장까지 넘기므로 300장을 200장과 100장 두 번으로 넘깁니다. 이 설정으로 300장을 잰 적은 없습니다. 그때 시간 예산은 60분 − 420초 = 3,180초입니다.

## 동작 방식

1. manifest를 읽고 사진마다 파일이 있는지, 열 수 있는지 먼저 확인합니다.
2. 사진을 한 번에 200장까지 생성기에 넘기고(Public 200장은 한 번에), 생성기는 그중 16장씩 동시에 디코딩합니다(연속 배칭). 다른 사진이 답을 쓰는 동안 새 사진의 프롬프트는 두 반복에 한 번씩 들어갑니다(`exl3_config.json`의 `prefill_cooldown` 1). 모델은 답의 첫머리에 위험 유형 8종마다 `유형: Y` 또는 `유형: N` 한 줄을 쓰도록 학습했습니다. 실행 코드가 그 자리에서 " Y"·" N" 두 토큰의 확률로 P(Y)를 구하고, 유형별 임계값 이상이면 Y를 씁니다. Y가 4종 이상이면 P(Y) ÷ 임계값이 큰 3종만 남깁니다. 근거, 예방수칙, 점수는 그 뒤에 모델이 씁니다(최대 600토큰). 위험 유형이 하나라도 Y인 사진은 답의 위험 항목 목록이 닫히는 자리에서 생성을 멈춥니다(`exl3_config.json`의 `hazards_close_stop`). 그 뒤에 오는 장면 설명은 위험 유형이 정해진 사진에는 쓰지 않으므로, 그 사진의 출력 줄은 끝까지 썼을 때와 같습니다.
3. 모델이 낸 글을 대회 형식으로 바꿉니다. 그다음 문장 모드 `caselib2`가 위험 항목마다 판단 근거의 낱말로 사례집의 세부 사례를 고르고, 고르면 예방수칙을 그 사례의 문장으로, 출처를 그 사례의 조문 1~2개로 바꿉니다. 맞는 사례가 없으면 모델 문장과 코드별 기본 조문을 그대로 둡니다. 첫 27B 제출물의 리허설 200장에서는 위험 항목 174개 중 161개가 바뀌었습니다. 판단 근거, 위험 유형, 상태는 바꾸지 않습니다.
4. 위험성 등급은 가능성 × 중대성으로 다시 계산하고 `submission.jsonl`을 씁니다.

실행이 중간에 실패해도 결과 파일이 남습니다. 열리지 않는 사진, 실패한 배치, 시간 예산 초과, 모델 로드 실패는 해당 사진을 "보이는 위험 없음" 줄로 쓰고, 종료 코드는 언제나 0입니다. 실행 중에는 네트워크를 쓰지 않습니다(Hugging Face 라이브러리 오프라인 모드, 소켓 생성과 이름 조회 차단). 읽는 곳은 입력 폴더와 제출 폴더, 쓰는 곳은 출력 폴더와 `TMPDIR`뿐입니다.

## 결정성 (같은 폴더를 다시 돌리면 같은 출력이 나오는가)

첫 27B 제출물에서는 ExLlamaV3가 EXL3 GEMM 커널(타일 모양과 실행 격자)을 프로세스마다 후보를 시간으로 재서 골랐습니다. 고른 기록은 `TMPDIR` 아래에 적히는데, 리허설처럼 실행마다 새 `TMPDIR`로 시작하면 다음 실행은 그 기록 없이 처음부터 다시 고릅니다. 위 표에서 두 번 돌린 출력이 달랐던 원인은 이 GEMM 커널 선택입니다. 2026-11-30 Colab의 NVIDIA L4에서 첫 제출물과 같은 모델·어댑터·임계값으로 조립한 폴더로 bench200을 새 프로세스로 여러 번 돌려 보니, 같은 GEMM 선택으로 돈 두 쌍(같은 선택 기록을 실은 두 실행, 그리고 스스로 골라 기록을 남긴 실행과 그 기록을 실은 실행)은 `submission.jsonl`이 바이트까지 같았고 머리줄 P(Y)와 글도 모든 줄에서 같았습니다. 선택만 다른 두 실행은 200줄 중 11줄이 달랐습니다. 그 시험의 코드는 프리필 GEMM의 fp16 누산 여부를 아직 프로세스마다 재어 정했는데, 따로 띄운 측정 프로세스 네 번에서 모두 같은 값(끔, cuBLAS)이 나왔습니다.

이 ZIP은 두 선택을 다음처럼 고정합니다.

- GEMM 커널: NVIDIA L4에서 학습 저장소의 `big/tune_probe.py`로 시간 측정해 고른 선택 기록을 `coop_autotune_v1.bin`으로 넣었습니다. `big/exl3gen.py`는 ExLlamaV3를 불러오기 전에 이 파일을 `TMPDIR` 아래로 복사하고 `EXLLAMAV3_TUNE_CACHE`가 그 사본을 가리키게 하므로(`exl3_config.json`의 `tune_cache`), 기록에 있는 GEMM은 다시 재지 않습니다. 파일의 sha256은 `exl3_config.json`의 `tune_cache_sha256`에 적혀 있고 실행 때 다시 대조합니다(다르면 실행 기록에 남기고 계속합니다). 기록에 없는 GEMM을 만나면 그 자리에서 재고, 그 수를 실행 통계(`exl3_stats.json`의 `tune_cache.new_records`)에 남기고 표준 출력에 알립니다. 기록을 찾는 열쇠에 GPU의 SM 수와 세대가 들어 있어, L4(SM 58개)와 SM 수나 세대가 다른 GPU에서는 맞는 기록이 없고 그 프로세스에서 다시 재므로 실행마다 출력이 달라질 수 있습니다.
- 프리필 GEMM의 fp16 누산: `exl3_config.json`의 `hgemm_f16acc` 값 `"0"`(cuBLAS, 위 시험에서 L4가 고르던 값)을 ExLlamaV3를 불러오기 전에 `EXL3_HGEMM_F16ACC`로 넣어, 속도 측정 없이 정합니다.
- 고정하지 않은 것: 내장된 flash-linear-attention Triton 커널의 자동 튜닝은 실린 `triton_cache.tar`에 결과가 있을 때만 다시 재지 않습니다. 그 캐시는 채점 이미지의 L4에서 채운 것이고, 다른 GPU나 다른 Triton 판에서는 다시 재므로 출력이 달라질 수 있습니다.

이 ZIP을 채점 이미지에서 두 번 돌린 결과: 2026-11-30 21:03~21:24(한국 시간), 운영사 채점 이미지의 NVIDIA L4(23034MiB, 드라이버 620.70.06, Hugging Face 샌드박스 l4x1). 새 프로세스 두 번(strict1, strict2): submission.jsonl 200줄이 바이트까지 같음(머리줄 P(Y)가 다른 줄 0, 글이 다른 줄 0). 두 실행 모두 커널 선택 기록 94건으로 시작해 새 기록 0건, `EXL3_HGEMM_F16ACC`="0"(상태 0), Triton 런처 빌드 0건. strict1은 폴더와 이미지 라이브러리를 페이지 캐시에서 비운 뒤 잰 첫 읽기로, 설치 5초 + 실행 622초(끝-끝 627초), 최대 GPU 메모리 18,568MiB였습니다

## 설정

`kw_config.json`의 값입니다. 적지 않은 항목은 `kw/rt/config.py`의 기본값을 씁니다.

| 항목 | 값 | 뜻 |
|---|---|---|
| `batch_size` | 200 | 생성기에 한 번에 넘기는 사진 수(동시에 디코딩하는 수는 `exl3_config.json`의 `concurrency` 16) |
| `max_new_tokens` | 600 | 생성 길이 상한. 시간이 모자라면 200까지 줄입니다 |
| `include_rare_codes` | false | 학습 사진이 한 장씩뿐인 3종(밀폐공간, 물에 빠짐·침수, 고온·저온·기상)은 쓰지 않습니다 |
| `max_refs` | 1 | 사례집을 쓰지 않은 항목의 출처 수. 사례집 문장으로 바꾼 항목은 사례의 조문 1~2개를 그대로 씁니다 |
| `text_mode`, `caselib_file` | `caselib2`, `caselib.json` | 위 3번의 사례집 문장 모드 |
| `header_thresholds` | 아래 표 | 위험 유형별 P(Y) 임계값 |

`batch_size` 200, `exl3_config.json`의 `prefill_cooldown` 1과 `hazards_close_stop`은 함께 정한 설정입니다(위 2번). 2026-12-01 운영사 채점 이미지의 NVIDIA L4에서 앞 ZIP(`kwater_27b_v2_det`, 50장씩, 이 세 설정 없음)과 같은 폴더로 bench200을 재 보니, 디스크 첫 읽기를 포함한 실행 시간이 618.7초에서 520.1초로 줄었습니다. 위험 유형 조합이 바뀐 줄은 없었고, 글이 다른 줄은 200줄 중 3줄이었습니다. 사진들을 함께 디코딩하는 묶음이 바뀌면 계산의 마지막 자리가 조금 달라지는데, 그 때문에 위험 항목 문장의 토큰 하나가 바뀐 것입니다.

| 코드 | 위험 유형 | 임계값 | 학습 라벨 항목 수 | 교차 검증 F1 |
|---|---|---|---|---|
| `fall_height` | 높이차 추락 | 0.324876 | 224 | 0.685 |
| `slip_trip` | 같은 높이에서 미끄러짐·걸림 | 0.341585 | 317 | 0.763 |
| `caught_in_machine` | 기계·설비 끼임·감김 | 0.339569 | 48 | 0.697 |
| `struck_by_lifting` | 낙하·비래·인양물 맞음 | 0.270001 | 72 | 0.451 |
| `electrical_energy` | 감전 | 0.477751 | 47 | 0.876 |
| `fire_explosion` | 화재·폭발·압력 파열 | 0.304929 | 44 | 0.944 |
| `chemical_exposure` | 유해물질 누출·접촉·흡입 | 0.399021 | 19 | 0.919 |
| `other` | 기타 관측 위험 | 0.389924 | 168 | 0.630 |

임계값은 이렇게 정했습니다. 학습 데이터를 3 fold로 나눠 fold마다 나머지 두 fold로 어댑터를 따로 학습하고, 이 4.00bpw 모델에 얹어 남긴 fold의 P(Y)를 구했습니다. 유형마다 fold별로 F1이 가장 높은 임계값을 찾아 로짓 평균을 낸 값이 위 표입니다. 표의 F1은 같은 규칙으로 다른 두 fold에서 고른 임계값을 남긴 fold에 적용한 중첩 추정이고, 8종 평균은 0.746입니다. 학습 데이터 안의 추정이라 평가 사진에서는 다를 수 있습니다. 제출물의 어댑터는 이 세 개가 아니라 전체 1,044행으로 다시 학습한 것입니다. 위 임계값은 첫 27B 제출물과 같은 값이고, 그 fold 확률은 GEMM 커널을 프로세스마다 시간 측정으로 고르던 방식에서 구했습니다. 그래서 커널 선택을 고정한 실행(위 「결정성」)에서는 실행 한 번만큼의 잡음이 섞인 근사입니다.

## 학습 (다시 만들기)

학습 코드는 추론에 필요 없어 이 ZIP에 넣지 않았습니다. 학습 저장소에서 다음 순서로 이 어댑터와 임계값을 만들었습니다. 아래는 줄인 목록이고, 단계마다의 입력·출력 sha256, 손으로 한 단계를 대신하는 스크립트, 다시 학습했을 때 기대할 범위는 학습 저장소의 `docs/27B_재현.md`에 있습니다.

1. 사진 묶기와 JPEG 사본: `python -m kw.splits build`가 학습 사진 1,045장을 닮은 것끼리 묶어(`kw/groups.py`, DINOv2-small과 지각 해시, 맥 CPU) 3·5 fold를 시드 42로 나눕니다(`splits/folds_v1_k3_seed42.json`). `python -m kw.evalinput build`는 학습 PNG를 운영사 JPEG과 같은 양자화 표(4:2:0)로 다시 저장한 사본(`data/val`)을 만들고, 학습과 fold 확률은 이 JPEG을 읽습니다(4번의 `--images jpeg`).
2. 학습 형식 만들기: `python -m kw.convert build --format v1h --prompt v1c` → `data/train_fmt/v1h_v1c/train.jsonl` 1,044행. 대회 라벨을 머리줄 8줄 + JSON 답으로 바꾸는 결정적 변환이며, 위험 항목이 희귀 3종뿐인 1행은 뺍니다.
3. 기반 모델: Qwen/Qwen3.8-27B rev 37561816e66b5b9153b1b64c10968c18c1e6f4a0(bf16). `big/sandbox_train27.sh`가 `KW_QWEN35_MODEL=27b`로 `python -m kw.qwen35 download --out <폴더> --assets <assets.json>`을 불러 받고, LFS 파일마다 Hub의 sha256과 대조했습니다.
4. LoRA 학습: `python -m kw.train_lora --model <기반 모델 폴더> --train-file data/train_fmt/v1h_v1c/train.jsonl --images jpeg --holdout none --folds-file splits/folds_v1_k3_seed42.json --out runs/expB_v1h_v1c_all_big27`. Hugging Face 비공개 샌드박스에서는 `big/sandbox_train27.sh`가 이 명령을 부릅니다(학습 코드 커밋 d74e1fa). r=16, alpha=32, dropout 0.05, 학습률 1e-4, 기울기 누적 16, 3에폭 198스텝, 시드 42, 이미지 131,072~393,216픽셀. 마지막 에폭의 어댑터를 bf16으로 저장해 넣었습니다.
5. 학습 환경: NVIDIA A100-SXM4-80GB 1장, 이미지 `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel`, Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0, transformers 5.2.0, peft 0.19.1, fla-core 0.6.0, accelerate 1.10.1(해시로 고정한 목록은 `colab/q35_requirements.lock`). 학습 5,277초(약 88분), GPU 할당 최대 57.3GiB, 마지막 에폭 학습 손실 0.499.
6. 임계값: 같은 명령을 `--holdout 0`, `1`, `2`로 돌려 fold 어댑터 3개를 만들고, L4에서 이 모델로 남긴 fold를 생성한 P(Y)로 위 「설정」의 방법(`kw/expa/probe.py`, foldmean)을 적용했습니다.
7. 제출 폴더 조립: `big/assemble27.py`. 첫 27B 제출물은 같은 폴더를 채점 이미지에서 따로 조립해, 폴더의 파일 65개 가운데 `assets.json`을 뺀 64개의 sha256이 모두 같은 것을 확인했습니다.

다시 학습한 어댑터가 비트까지 같게 나온다는 보장은 없습니다. 학습 코드가 결정적 알고리즘(`torch.use_deterministic_algorithms`)을 켜지 않고 bf16으로 학습하기 때문입니다. 같은 시드로 두 번 학습해 본 적이 없어 차이가 얼마나 되는지는 모르고, 지금 줄 수 있는 기준은 fold 사이의 차이입니다(`docs/27B_재현.md`).

## 알려진 한계

- 학습 사진이 한 장씩뿐인 밀폐공간, 물에 빠짐·침수, 고온·저온·기상 3종은 출력하지 않습니다. 이런 사진은 다른 유형이나 "보이는 위험 없음"으로 나옵니다.
- 사진 한 장에 위험 유형을 최대 3종까지만 씁니다.
- 낙하·비래(교차 검증 F1 0.45)와 기타(0.63)가 가장 약합니다. 현장에서는 이 두 유형의 판정을 사람이 한 번 더 보는 것이 좋습니다.
- 사례집으로 바꾼 예방수칙은 세부 사례마다 정해 둔 고정 문장이라, 사진에만 있는 사정은 판단 근거(모델 문장)에만 담깁니다.
- `triton_cache.tar`는 운영사 채점 이미지(Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0) 안의 NVIDIA L4에서 채운 것입니다. 그 이미지 밖에서는 GPU가 L4이고 Triton이 3.6.0이어도 Triton이 C 런처를 다시 빌드할 수 있고, 그때는 C 컴파일러(gcc)가 필요합니다. 첫 27B 제출물의 캐시를 Colab의 L4(Triton 3.6.0)에서 썼을 때는 C 런처를 18개 새로 빌드했습니다(캐시에 실린 런처도 18개). 컴파일러 없이 빌드가 필요해지면 그 커널을 쓰는 배치는 모두 실패하고(한 장씩 다시 시도해도 같음) 그 사진들은 "보이는 위험 없음" 줄로 나옵니다. 모든 배치가 쓰는 커널이거나 생성기를 준비할 때 빌드가 필요하면 모든 사진이 그렇게 됩니다(2026-11-29 Colab의 L4에서 컴파일러를 치운 시험: 생성기를 준비하다 시작 몇 초 만에 멈춰 200장 모두 기본 줄). GPU 세대나 Triton 판이 다르면 커널도 새로 컴파일하고, 위 「결정성」의 고정도 그대로 성립하지 않습니다.

## 출처와 라이선스

- 기반 모델: Qwen/Qwen3.8-27B (rev 37561816e66b5b9153b1b64c10968c18c1e6f4a0, Apache-2.0). 학습에만 썼고 제출물에는 넣지 않았습니다.
- 양자화본: turboderp/Qwen3.8-27B-exl3 가지 4.00bpw (rev 113cf7ab958054860e43fb7f3063b1af19171095, Apache-2.0). 저장소 주인이 exllamav3 1.4.2로 양자화한 판이며 이 팀이 줄인 것이 아닙니다. 어느 기반 모델 커밋에서 양자화했는지는 그 판의 `quantization_config.json`에 적혀 있지 않습니다. 학습에 쓴 rev 37561816과 견주면 `tokenizer.json`, `vocab.json`, `merges.txt`, `preprocessor_config.json`, `video_preprocessor_config.json`, `LICENSE`는 같고, `config.json`은 양자화 설정(`quantization_config`)이 더해진 것 말고는 같으며, `chat_template.jinja`와 `tokenizer_config.json`이 다릅니다(학습 쪽에만 생성 구간 표시와 `response_template`이 있음). 그래서 이 양자화본은 37561816보다 앞선 커밋에서 만들었을 수 있고, 두 커밋의 가중치가 같은지는 확인하지 않았습니다. 실행기는 대화 틀을 직접 써서(`big/exl3gen.py`) 두 파일의 차이는 출력에 닿지 않습니다. 라이선스 전문은 `model/LICENSE`입니다.
- LoRA 어댑터: 대회 제공 학습 데이터(1,044행)로 우리가 학습했습니다(위 「학습」).
- 학습 데이터: 대회 제공 `kwater-train.zip`(대회 참가 목적 이용). 교차 검증 fold 나누기, 어댑터 학습, 위험 유형별 임계값(위 「설정」), 라벨을 집계한 코드별 기본 점수·기본 조문(`kw/rt/hazard_defaults.json`, `kw/rt/law_defaults.json`), 사례집에 넣을 (위험 유형, 조문) 조합과 사례를 고르는 낱말, 그 규칙이 라벨 조문과 맞는 정도의 측정(아래 「생성형 AI 사용」)에 썼습니다. 제출물에는 사진과 라벨 문장을 넣지 않았습니다.
- fold를 나눌 때 쓴 이미지 모델: facebook/dinov2-small (rev ed25f3a31f01632728cabb09d1542f84ab7b0056, Apache-2.0). 학습 사진끼리 닮은 것을 묶어 교차 검증 fold를 나누는 데만 맥 CPU에서 썼고(학습 저장소의 `kw/groups.py`), 제출물에는 넣지 않았습니다.
- 사례집 낱말을 정할 때 읽은 모델 출력: 이 팀의 앞선 4B 모델, 즉 Qwen/Qwen3-VL-4B-Instruct (rev ebb281ec70b05090aa6165b016eac8ec08e71b17, Apache-2.0)에 이 팀이 학습한 LoRA 어댑터를 붙인 모델의 출력입니다(아래 「생성형 AI 사용」). 이 모델은 제출물에 넣지 않았고 실행에도 쓰지 않습니다.
- 법령 조문: 운영사가 제공한 `laws.jsonl`. 원 출처는 국가법령정보센터의 「산업안전보건기준에 관한 규칙」(법령 버전 273603, 시행 2026-03-02)입니다.
- 예방수칙 사례집 `caselib.json`: 이 팀이 만든 고정 문장입니다. 생성형 AI가 쓴 부분은 아래 「생성형 AI 사용」에 적었습니다.
- 엔진: exllamav3 1.6.7 (MIT, 휠 안 `LICENSE`). 릴리스 휠 파일 이름의 `+cu128.torch2.11.0`이 대회 파일 이름 규칙에 맞지 않아 그 표기를 뺀 이름으로 다시 묶었습니다. 패키지 파일의 내용은 그대로이고, dist-info 폴더 이름, METADATA의 Version 줄, RECORD만 고쳤습니다(학습 저장소의 `big/build_wheelhouse.py`). 그래서 휠의 sha256이 릴리스와 다릅니다. exllamav3 안에 포함된 flash-linear-attention 코드(`exllamav3/vendor/fla`)는 파일 머리말에 MIT라고 적혀 있습니다(휠에 그 라이선스 파일은 따로 들어 있지 않음). 휠에는 ROCm 빌드에서만 컴파일하는 `rocm_wmma_gemm` 코드(`exllamav3/exllamav3_ext/rocm/vendor/rocm_wmma_gemm`, MIT, 같은 폴더의 `LICENSE`)도 들어 있으나 CUDA 실행에서는 쓰지 않습니다. `triton_cache.tar`는 exllamav3의 Triton 커널(페이지 어텐션, 합성곱 갱신, 그리고 포함된 flash-linear-attention의 Gated DeltaNet 커널)을 컴파일한 결과입니다.
- 의존 패키지 11종: annotated-types(MIT), llguidance(MIT), marisa-trie(MIT, 내장 marisa는 BSD-2-Clause 또는 LGPL-2.1+), markdown-it-py(MIT), mdurl(MIT), ninja(Apache-2.0), pydantic(MIT), pydantic-core(MIT), Pygments(BSD-2-Clause), rich(MIT), typing-inspection(MIT).
- 기본 이미지에서 그대로 쓰는 패키지: torch 2.11.0, triton 3.6.0, tokenizers 0.21.4, safetensors 0.8.0, pillow 11.3.0, numpy 2.2.6, pyyaml 6.0.4, typing-extensions 4.16.0, jsonschema 4.26.0(출력 줄 자체 검사).

## 생성형 AI 사용

- 사례집 `caselib.json`은 생성형 AI가 썼습니다. 먼저 Anthropic Claude Fable(Claude Code의 계획 세션)이 학습 라벨의 (위험 유형, 조문) 조합 집계를 바탕으로 사례를 정하고 제공된 `laws.jsonl`의 조문을 보고 사례집 v1(45건)을 썼고, Anthropic Claude Opus(Claude Code)가 이를 고쳐 지금의 v2(47건)를 만들었습니다. Opus 세션은 문장을 쓰기 전에 학습 라벨의 판단 근거·예방수칙 문장 표본과 라벨의 (위험 유형, 첫 조문) 집계를 읽었습니다. 사례를 고르는 낱말은 같은 Opus 세션이 학습 라벨의 판단 근거 문장과, 이 팀의 앞선 4B 모델(Qwen3-VL-4B-Instruct + 이 팀의 LoRA 어댑터)이 쓴 판단 근거 문장(3-fold 교차 검증 출력과 bench200 리허설 출력)을 보고 정했고, 그 규칙으로 고른 조문이 라벨 조문과 맞는 정도를 쟀습니다. 사례집은 27B 모델을 처음 학습하기 전인 2026-11-29에 만든 그대로이고, 27B 모델의 출력에 맞춰 다시 고르지 않았습니다. 예방수칙 46문장 가운데 라벨 문장과 같은 문장은 없고, 라벨의 예방수칙과 20자 이상 겹치는 구절이 있는 문장은 공백을 넣어 세면 6개(가장 긴 겹침 28자), 공백을 빼고 세면 2개(22자)입니다. 조문과 맞는지는 다른 Claude 세션이 따로 검토했습니다. 학습 라벨이 아니라 실행 때 쓰는 고정 문장입니다.
- `caselib.json` 안의 `author_note`는 문장과 고르는 낱말을 모두 Claude Opus가 `laws.jsonl`의 조문을 보고 썼다고만 적고, v1(Claude Fable)과 Opus 세션이 읽은 라벨 표본·집계를 적지 않았습니다. 바로 위 문단이 맞는 설명입니다. 파일은 계획 문서의 사례집 v2와 바이트까지 같게 두려고 고치지 않았습니다.
- 실행 코드, 학습 코드, 학습과 실행에 같이 쓰는 시스템 프롬프트(`system_prompt.txt`), 이 문서와 `assets.json`은 코딩 에이전트(Anthropic Claude Code)로 작성했습니다.
- 학습 행의 답 부분은 대회 라벨을 정해진 규칙으로 바꾼 것이고(학습 저장소의 `kw/convert.py`), 학습 사진과 라벨을 AI로 만들거나 바꾸지 않았습니다.

모든 텍스트 파일은 UTF-8입니다.
