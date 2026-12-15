# D1 베이스라인 실측: Hugging Face 샌드박스(채점 이미지, L4)

주최 측 채점 이미지(`ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d94…`)를 Hugging Face 샌드박스 L4 한 대에 띄우고, 그 안에서 D1 실측(`python -m kw.bench_baseline … --capture`, 절차는 `docs/D1_베이스라인_실측.md`)을 돌린 뒤 결과만 가져오는 명령입니다. Colab 대신 **채점 서버와 같은 이미지·같은 설치 방식**으로 잰다는 점이 다릅니다.

- 명령: `tools/hf_sandbox_d1.sh`
- **지금 상태(2026-11-28): 대회 자료 없이 시험 실행(`--dry-run-fake`)만 실제 샌드박스에서 끝까지 돌렸습니다(6절). 실제 자료로는 한 번도 돌리지 않았습니다.** 실제 실행은 사용자가 3절의 목록을 보고 올려도 된다고 한 뒤에만 합니다.

## 1. 한눈에 보기

```bash
cd "/Users/jaewon/Downloads/수자원공사 AI 안전대회/06_코드"
bash tools/hf_sandbox_d1.sh plan                      # 올라갈 파일 목록과 크기 (복사·전송 없음)
bash tools/hf_sandbox_d1.sh --confirm-upload all      # 묶기 → 샌드박스 → 실측 → 결과 가져오기 → 샌드박스 끄기
```

`all` 은 아래 다섯 단계를 차례로 하고, 중간에 오류가 나거나 Ctrl-C 를 눌러도 마지막에 샌드박스를 끕니다. 단계를 따로 부를 수도 있습니다.

| 명령 | 하는 일 | 걸리는 시간(실제 실행, 추정) |
|---|---|---|
| `stage` | `data/hf_stage/real/d1_stage_real.tar.gz` 를 만든다. 맥 안에서만 | 30초 안쪽 |
| `--confirm-upload run` | 샌드박스 생성 → 묶음 복사 → sha256 확인 → 풀기 → 실측을 분리 프로세스로 시작 | 스케줄링 약 5~6분 + 복사 1~3분 |
| `wait [초]` | 60초마다 로그 끝줄을 보여 주다가 끝나면 멈춘다 (기본 상한 7200초) | 실측 30~45분 |
| `status` | 지금 상태와 로그 끝 12줄 | 수 초 |
| `fetch` | 결과 폴더에 사진이 없는지 샌드박스에서 확인 → 묶어서 가져옴 → 맥에서 한 번 더 확인 → `experiments/d1_hf/<시각>/` | 수 초 |
| `kill` | 샌드박스를 끄고, 꼬리표 `kwater-d1` 이 붙은 채 돌고 있는 작업이 있으면 그것도 끈다. 끝난 상태와 실행 시간·추정 비용을 찍는다 | 수 초 |

옵션: `--dry-run-fake`(대회 자료 없는 시험), `--flavor`(기본 l4x1, 시험은 cpu-basic), `--idle-timeout`(기본 60m, 시험 15m). 환경 변수는 스크립트 머리말에 있습니다.

`--confirm-upload` 없이 실제 `run`·`all` 을 부르면 아무것도 올리지 않고 멈춥니다. 사용자 승인 뒤에만 붙입니다.

## 2. 샌드박스 안에서 일어나는 일

샌드박스 id 는 만들어지는 즉시 `data/hf_stage/sandbox_id` 에 적힙니다. 복사한 묶음은 `/work/d1` 에 풀리고, 그 다음은 전부 분리 프로세스(`hf sandbox spawn`)가 합니다. 맥의 명령이 끊기거나 노트북을 닫아도 실측은 계속되고, 로그는 샌드박스의 `/work/out/runner.log` 에 쌓입니다.

1. 환경: GPU 이름·메모리·드라이버, 파이썬, 미리 깔린 패키지 버전을 로그에 남깁니다.
2. 설치: 채점 서버와 같은 명령입니다(키트 `run_local.sh` 와 같음).
   `python -m venv --system-site-packages --without-pip /work/venv` 뒤
   `python -m pip --python /work/venv/bin/python install --no-index --find-links wheelhouse --only-binary=:all: --require-hashes --no-cache-dir -r requirements.lock`
3. 기반 모델: 공개 저장소 `Qwen/Qwen3-VL-4B-Instruct` 리비전 `ebb281ec…` 를 베이스라인의 `base_model/` 로 내려받고, `model-00001`, `model-00002`, `config.json` 의 sha256 을 제공본 값과 비교합니다. 다르면 멈춥니다(EXIT 13). HF 토큰은 샌드박스에 넘기지 않습니다(공개 모델이라 필요 없음).
4. 실측: 가상환경의 파이썬으로 `python -m kw.bench_baseline --baseline-dir … --input-dir …/bench200 --truth …/truth.jsonl --out-dir /work/out/run --label L4-scoring-image --capture`. 이때 `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` 입니다.
5. 끝: 종료 코드를 `/work/out/EXIT` 에 적습니다.

종료 코드: 0 정상, 1 베이스라인 실패·시간 초과(보고서는 있음), 2 하네스 입력 오류, 10 venv 실패, 11 오프라인 설치 실패, 12 모델 내려받기 실패, 13 모델 sha256 불일치, 14 코드 폴더 없음.

`hf sandbox create` 대신 `huggingface_hub` 의 `Sandbox.create` 를 직접 부릅니다. CLI 는 준비될 때까지 120초만 기다리는데, 지난 L4 시험에서 채점 이미지는 스케줄링에만 331초가 걸렸기 때문입니다(`experiments/hf_probe/probe_6b09aaed.log`). 기다리는 상한은 1800초(`KW_HF_START_TIMEOUT`)입니다. 나머지(`cp`, `exec`, `spawn`, `kill`)는 `hf sandbox` CLI 를 그대로 씁니다.

## 3. 실제 실행에서 맥 밖으로 나가는 것

`bash tools/hf_sandbox_d1.sh plan` 이 찍는 목록입니다(2026-11-28, 코드 커밋 `9c103a1932c3`). 파일별 전체 목록은 `data/hf_stage/real/plan.tsv`, 묶음을 만든 뒤의 크기·sha256 목록은 `data/hf_stage/real/stage_manifest.tsv` 에 남습니다. 압축 전 합계 **336개, 259,678,436 B(247.6 MB)** 입니다. 사진과 어댑터는 거의 압축되지 않아 올라가는 묶음도 비슷한 크기입니다.

| 묶음 | 개수 | 크기 | 내용 |
|---|---|---|---|
| 베이스라인 폴더 (`00_원자료/data/kwater-baseline`, `base_model/` 만 뺌) | 34 | 168,970,559 B | 아래 표 |
| 검증 입력 `data/val/bench200` | 202 | 89,333,492 B | JPG 200장 89,209,336 B, `manifest.jsonl` 9,600 B, `truth.jsonl` 114,556 B |
| 코드 묶음 (`make_code_bundle.sh --allow-dirty`, HEAD 의 추적 파일) | 97 | 1,368,923 B | 아래 표 |
| 실행 스크립트 (이 도구가 만듦) | 3 | 5,462 B | `hf_runner.sh`, `hf_check_no_images.py`, `stage.env` |

베이스라인 폴더 34개:

| 파일 | 크기(B) |
|---|---|
| `adapter/adapter_model.safetensors` (제공 어댑터) | 132,195,448 |
| `adapter/` 의 나머지 11개 (tokenizer.json 11,422,654, vocab.json 2,776,833, merges.txt 1,671,853, chat_template.jinja, tokenizer_config.json, README.md, adapter_config.json, video_preprocessor_config.json, preprocessor_config.json, added_tokens.json, special_tokens_map.json) | 15,882,140 |
| `wheelhouse/` 휠 5개 (transformers 4.57.1, tokenizers 0.22.1, huggingface_hub 0.36.0, peft 0.17.1, accelerate 1.10.1) | 16,687,045 |
| `assets/laws.jsonl` (법령 파일) | 3,326,308 |
| **`assets/train.jsonl` (학습 라벨 일부로 보이는 파일. 베이스라인 `main.py` 가 출력 변환에 씀)** | 808,324 |
| `main.py`, `run.py`, `submission.py`, `risk_schema.py`, `label_schema.py`, `system_prompt.txt`, `README.md`, `assets.json`, `requirements.lock`, `requirements.txt` | 31,094 |
| `scripts/` 5개 (`common.py`, `rag.py`, `train.py`, `prepare_dataset.py`, `infer.py`) | 31,163 |

승인 범위를 정할 때 볼 점:

- 지금까지 말한 범위(제공 어댑터, 베이스라인 코드와 휠, 검증 사진 200장, 베이스라인 assets 의 법령 파일) 말고도 **`assets/train.jsonl`(808 KB)** 이 들어갑니다. 베이스라인이 이 파일을 읽으므로 빼면 실측이 "무수정 베이스라인"이 아니게 됩니다. 검증 입력의 **`truth.jsonl`** 도 정답이라 같이 봐야 합니다.
- **코드 묶음에도 제공 자료에서 온 것이 있습니다.** 실측에 실제로 필요한 것은 `kw/`(31개)와 `kit_local/kit/check_output.py`, `prediction.schema.json` 뿐이고, 나머지는 따라 올라갑니다.

  | 코드 묶음 안의 항목 | 개수 · 크기 | 출처 |
  |---|---|---|
  | `kit_local/` (키트 README, `check_output.py`, `prediction.schema.json`, `check_zip.py`, `zipcheck.py`, `sandbox_exec.py`, `run_local.sh`, `sample-input/manifest.jsonl`) | 8개 · 50,001 B | 주최 측 로컬 키트 사본 |
  | `kw/rt/prediction.schema.json` | 1개 | 키트 스키마 사본 |
  | `kw/rt/law_defaults.json`, `kw/rt/hazard_defaults.json` | 2개 | 학습 라벨·법령 파일에서 만든 요약 |
  | `splits/` (folds 2개, `groups_v1.csv`) | 3개 · 61,550 B | 학습 사진 id 와 묶음 |
  | `experiments/assets_inventory.jsonl`, `experiments/log.jsonl` | 2개 · 3,704 B | 제공 파일의 해시·크기, 실험 기록 |
  | `tests/fixtures/fake_baseline/` | 7개 | 우리 테스트 대역이지만 주최 측 `main.py`·`risk_schema.py`·`submission.py` 의 긴 줄 수십 개를 그대로 담고 있음 |
  | `docs/`, `prompts/`, `notebooks/`, `tests/`, `tests_w2/`, `colab/`, `tools/`, `submission_template/` 등 | 나머지 | 우리 코드·문서 (데이터 통계와 설명이 들어 있음) |

  범위를 줄이려면 코드 묶음을 `kw/` + `kit_local/kit/` 두 파일로 줄이는 방법이 있습니다(시험 실행의 코드 묶음 방식과 같음). 지금 스크립트는 요청대로 전체 묶음을 씁니다.
- 올라가지 않는 것: 기반 모델 8.3 GB(샌드박스가 공개 저장소에서 직접 받음), HF 토큰, `data/val` 의 다른 폴더, `00_원자료` 의 `kwater-train`.
- 가는 곳: Hugging Face Jobs 위의 전용 VM 한 대(본인 계정 `Jaewon0502`, 비공개). 저장소·데이터셋·버킷·Space 는 만들지 않습니다. 샌드박스를 끄면 VM 디스크와 함께 사라집니다. 샌드박스 쪽 네트워크는 막지 않았습니다(모델을 받아야 해서). 채점 서버는 네트워크 없이 돌리므로, 실측 단계는 오프라인 환경 변수로만 맞춥니다.

## 4. 돌아오는 것

`experiments/d1_hf/<시각>/` 에 아래가 옵니다. 가져오기 전에 샌드박스에서, 풀고 나서 맥에서 한 번 더, 확장자와 파일 머리 바이트로 사진(JPG, PNG, GIF, WEBP, TIFF, HEIC)이 없는지 봅니다. 하나라도 있으면 가져오지 않습니다.

```
run/report.md, report.json          D1 보고서 (읽는 법: docs/D1_베이스라인_실측.md 3절)
run/plain/  run/capture/  run/raw/  run/post/
runner.log                          샌드박스 안 전 과정 (버전, 설치 출력, sha256 확인, 진행 줄)
timings.tsv                         install_sec, download_sec, bench_sec, total_sec
experiments_log.jsonl               실험 기록 한 줄 (맥의 experiments/log.jsonl 에 붙일지는 따로 정함)
EXIT, SANDBOX_INFO                  종료 코드, 샌드박스 id·flavor·이미지
```

`experiments/d1_hf/` 는 git 에서 빠져 있지 않습니다. 실제 결과의 `raw/raw.jsonl`(검증 사진에 대한 모델 출력)과 점수는 대회 자료에서 나온 것이니 커밋할지 따로 정합니다.

결과 읽기: 먼저 `EXIT` 가 0 인지, `runner.log` 끝에 `D1_HF_EXIT 0` 이 있는지 봅니다. 그 다음 `run/report.md` 의 1절(200장 전체 시간, 15분 대비, GPU 메모리 최대)과 2절(파싱 실패)을 `docs/D1_베이스라인_실측.md` 4절 기준으로 판단합니다. 이 실행은 설치 시간을 `timings.tsv` 의 `install_sec` 로 따로 남기므로, 서버의 30분 상한(설치 포함)에 대한 비교는 `install_sec + plain 전체 시간` 으로 합니다. Colab 과 달리 `environment.torch_matches_scoring_image` 가 true 여야 정상입니다.

## 5. 비용

HF Jobs 가격(`hf jobs hardware`, 2026-11-28): l4x1 시간당 $0.80, cpu-basic 시간당 $0.01. 실행 중인 시간만 셉니다(스케줄링 시간은 `kill` 이 따로 찍음).

| 경우 | 실행 시간 | 비용 |
|---|---|---|
| 실제 실행, 정상 (복사 2분 + 설치·모델 1~2분 + 1차 15~20분 + 캡처 15~20분 + 가져오기) | 35~45분 | 약 $0.50~0.60 |
| 맥이 중간에 끊긴 최악의 경우: 실측이 상한까지 돌고(설치 15분 + 내려받기 30분 + 하네스 60분 × 2) 그 뒤 할 일 없이 60분 | 약 3시간 45분 | 약 $3.00 |
| 시험 실행 (cpu-basic) | 몇 분 | $0.01 미만 |

샌드박스의 최대 수명은 24시간입니다(huggingface_hub 고정값).

## 6. 시험 실행 (대회 자료 없음)

```bash
bash tools/hf_sandbox_d1.sh --dry-run-fake all
```

올라가는 것은 전부 이 도구가 만들거나 우리 코드입니다. 51개, 613,854 B(gzip 약 240 KB). 목록은 `data/hf_stage/dry/stage_manifest.tsv`.

| 묶음 | 내용 |
|---|---|
| 대역 베이스라인 | 이 도구가 새로 쓴 `main.py`(같은 명령행, 같은 `infer n/N t s`·`valid model outputs a/b` 줄, 같은 실패 문장, `kw.bench_capture` 가 감싸는 네 이름), 지어낸 법령 3줄, 합성 휠 `kwdryrun-0.0.1` 과 해시 고정 `requirements.lock` |
| 합성 입력 | 잡음 JPG 10장(32자리 16진 id), manifest, 손으로 쓴 정답(시험용 문장, 주요 8종 코드) |
| 코드 | HEAD 의 `kw/` 만. 제공 자료에서 만든 `law_defaults.json`, `hazard_defaults.json`, `prediction.schema.json` 은 뺌 |
| 대체 키트 | 이 도구가 쓴 스키마와 `check_output.py`(같은 `유효 결과 N/M` 줄을 찍음). 주최 측 키트 아님 |

`tests/fixtures/fake_baseline` 은 쓰지 않았습니다. 주최 측 `main.py` 등의 줄을 그대로 담고 있어 "베이스라인 코드"에 해당하기 때문입니다. 대신 하네스가 기대하는 모양만 따라 새로 썼습니다. 올리기 전에 시험 묶음의 글 파일을 제공 베이스라인의 글 파일 28개(코드, 프롬프트, 법령, 학습 파일)와 줄 단위로 대조했고, 겹친 것은 import 줄 같은 흔한 한 줄과 규정에 있는 위험성 등급표, 우리 `kw/formatcheck.py` 의 조번호 정규식 두 줄뿐이었습니다. 맥에서 같은 묶음을 풀어 `kw.bench_baseline --capture` 를 돌려 보고(10장, 파싱 실패 2, 형식 10/10) 올렸습니다.

결과 (2026-11-28, 모두 cpu-basic, 채점 이미지):

| 시험 | 샌드박스 | 결과 |
|---|---|---|
| 단계별: `run` → `status` → `wait` → `fetch` → `kill` | `6b09bf4f6c5d61fff1896934` | 준비 46초(스케줄링 45초), 복사 3초, sha256 같음, 풀기, 분리 실행. runner EXIT 0(설치 1초, 실측 4초). 가져온 파일 29개, 사진 없음 → `experiments/d1_hf/20261128_023654_dry/` |
| 사진이 섞였을 때 | 같은 샌드박스 | 결과 폴더에 JPEG 머리 바이트를 가진 `.dat` 파일을 심자 `fetch` 가 샌드박스 쪽 점검에서 거부하고 아무것도 가져오지 않음 |
| `kill` 두 번 | 같은 샌드박스 | 첫 번째에 CANCELED 확인 후 `sandbox_id` 삭제. 이미 끝난 작업에 다시 불러도 정상 |
| `all` 한 번에 | `6b09bfec6c5d61fff1896a02` | 묶기부터 끄기까지 끝, exit 0 |
| `all` (같은 시험 한 번 더) | `6b09c0416c5d61fff1896ade` | exit 0. 끝나고 trap 으로 끔 |
| `all` 을 생성 중에 SIGTERM | `6b09c06b6c5d61fff1896afd` | 스케줄링 중 생성 프로세스와 스크립트를 함께 끊음 → trap 이 기록된 id 로 끔 → 시작 전에 CANCELED, exit 130 |

네 개 모두 CANCELED 이고 실행 중인 작업은 없습니다(`hf jobs ps`). 실행 시간은 합쳐서 약 2분, 비용은 $0.001 미만입니다. 이미 끝난 작업에 `kill` 을 다시 부르면 실행 시간을 "시작 시각부터 지금까지"로 셉니다. 취소된 작업은 API 가 시간을 주지 않기 때문이라 그때의 값은 상한입니다.

시험 실행으로 채점 이미지 안에서 확인한 것: Python 3.12.3, torch 2.11.0+cu128, jsonschema 4.26.0 이 있음(하네스가 import 함), `venv --system-site-packages --without-pip` 와 `pip --require-hashes` 오프라인 설치가 됨, 가상환경 파이썬으로 `kw.bench_baseline` 1차·캡처 실행과 보고서·실험 기록이 됨(.git 없이도), `torch_matches_scoring_image` true, 베이스라인 폴더 변경 없음.

시험 실행으로 확인하지 못한 것(실제 실행에서 처음 봄): L4 에서의 스케줄링 시간(지난 Jobs 시험 331초, 상한 1800초), 250 MB 묶음 복사 속도, 실제 휠 5개의 해시 고정 설치, 샌드박스 안 모델 내려받기와 sha256, `nvidia-smi` 표본, 실제 베이스라인과 모델의 시간·메모리, 40분 넘는 실행 동안의 `wait` 폴링.

터미널에서 Ctrl-C 를 누르면 같은 trap 이 돕니다. 다만 다른 셸에서 `&` 로 띄운 `all` 은 SIGINT 를 무시하므로 끊을 때 `kill -TERM <pid>` 를 씁니다.

## 7. 멈춘 샌드박스 끄기

```bash
bash tools/hf_sandbox_d1.sh kill                 # data/hf_stage/sandbox_id 의 샌드박스 + 꼬리표 kwater-d1 이 붙은 실행 중 작업
.venv-hf/bin/hf jobs ps                          # 실행 중·스케줄링 중인 작업 (비어 있어야 함)
.venv-hf/bin/hf jobs ps -a | head                # 끝난 작업까지. 상태가 CANCELED 면 꺼진 것
.venv-hf/bin/hf jobs cancel <id>                 # 그래도 남아 있으면 직접
```

`kill` 은 끝난 상태를 확인한 뒤에만 `sandbox_id` 파일을 지웁니다. 확인이 안 되면 그렇게 말하고 실패로 끝나니 다시 실행합니다. 맥에서 아무것도 하지 않아도 샌드박스는 실측이 끝나고 `--idle-timeout`(60분)이 지나면 스스로 꺼집니다.

## 8. 파일

| 파일 | 역할 |
|---|---|
| `tools/hf_sandbox_d1.sh` | 이 명령. 샌드박스 안 실행 스크립트(`hf_runner.sh`), 사진 검사기, 시험용 대역·합성 입력·합성 휠, 묶음 도우미를 만들어 씀 |
| `data/hf_stage/` (git 제외) | `real/`·`dry/` 묶음과 목록, `sandbox_id`, `sandbox_info`, `events.log`(생성·복사·끄기 기록), 가져온 결과 묶음 |
| `experiments/d1_hf/<시각>[_dry]/` | 가져온 결과 |
