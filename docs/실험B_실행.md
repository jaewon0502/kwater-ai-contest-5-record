# 실험 B 실행 절차 (Colab L4)

실험 B는 Qwen3-VL-4B에 LoRA를 붙여 대회 코드로 다시 학습하는 실험입니다. 이 문서만 보고 점검, fold 학습, 검증 추론까지 돌릴 수 있게 명령과 기대 출력, 통과 기준을 적었습니다.

- 학습 코드: `kw/train_lora.py` (베이스라인 레시피 그대로 + 이어 달리기)
- 추론 코드: `kw/rt/vlm.py` (제출 ZIP에 들어가는 것과 같은 생성 경로), `kw/infer_val.py`
- Colab 스크립트: `colab/run_preflight.sh`, `colab/run_expB.sh`, `colab/run_infer_val.sh`
- 노트북: `notebooks/02_expB_lora.ipynb` (위 스크립트를 차례로 부르는 껍데기)

**이 문서의 명령은 맥에서 초소형 모델로 끝까지 돌려 봤습니다(11절). 실제 4B 모델과 L4에서는 아직 한 번도 돌리지 않았습니다.** L4에서 처음 확인해야 하는 것은 10절에 모았습니다. 아래 시간과 메모리 숫자 가운데 "추정"이라고 적은 것은 실측이 아닙니다.

## 0. 한눈에 보기

| 단계 | 명령 (Colab, `/content/kw` 에서) | 걸리는 시간 | 통과 기준 |
|---|---|---|---|
| 점검 | `bash colab/run_preflight.sh 0` | 15~25분 (추정) | 마지막 줄 `PREFLIGHT_VERDICT PASS` |
| fold 학습 | `bash colab/run_expB.sh 0` | fold 하나 1.5~2.5시간 (추정) | 로그에 `TRAIN_COMPLETE`, `epoch-1`~`epoch-3` 어댑터 |
| 검증 추론 | `bash colab/run_infer_val.sh 0 3` | 348장에 10~25분 (추정) | `형식 점검 통과 (유효 결과 348/348)` 와 규칙 점수 |
| 끊겼을 때 | 준비 단계를 다시 한 뒤 같은 명령 | — | 로그에 `이어 달리기: step-0000NN 에서 시작` |

세 스크립트 모두 일을 분리 프로세스로 띄우고 바로 돌아옵니다. 뒤에 `status` 를 붙이면 진행 상황을 한 번 찍고, `wait 240` 을 붙이면 끝나거나 240초가 지날 때까지 기다렸다가 찍습니다. 한 번의 호출이 5분을 넘지 않게 하려는 것입니다.

## 1. 맥에서 준비 (코드나 데이터가 바뀔 때마다)

Colab에 올릴 묶음 두 개를 만듭니다. 저장소 루트(`06_코드`)에서 실행합니다.

```bash
cd "/Users/jaewon/Downloads/수자원공사 AI 안전대회/06_코드"

# (1) 코드 묶음 (약 0.3MB). 어느 커밋인지 BUNDLE_COMMIT 에 적어 넣습니다.
git rev-parse --short=12 HEAD > /tmp/BUNDLE_COMMIT
rm -f ../05_업로드/kw_code.zip
zip -r -q ../05_업로드/kw_code.zip kw prompts splits tools colab notebooks docs kit_local/kit pytest.ini \
    -x '*/__pycache__/*' '*.pyc' '*.DS_Store'
zip -j -q ../05_업로드/kw_code.zip /tmp/BUNDLE_COMMIT

# (2) 데이터 묶음 (약 520MB): 변환한 학습 파일과 JPEG 사본. 사진이 들어 있으니 Drive 대회 폴더 밖으로 내보내지 않습니다.
rm -f ../05_업로드/kw_data.zip
(cd data && zip -r -q -0 ../../05_업로드/kw_data.zip train_fmt val -x '*.DS_Store')
```

- `data/train_fmt/<형식>/train.jsonl` 은 `python -m kw.convert build` 가, `data/val/` 은 `python -m kw.evalinput build` 가 만듭니다. 둘 다 있어야 합니다.
- 학습 형식의 기본값은 `v1h_v1c` 입니다(Y/N 머리줄이 붙은 정답 형식 v1h + 압축 프롬프트 `prompts/system_prompt_v1c_h.txt`, `docs/형식_v1h.md`). `data/train_fmt/v1h_v1c/train.jsonl` 은 `make convert` 또는 `python -m kw.convert build --format v1h --prompt v1c` 가 만들고, 없으면 스크립트가 "없습니다"로 멈춥니다. Y/N 줄 없는 1차 형식은 `KW_FMT=v1`, 긴 프롬프트에 Y/N 줄만 붙인 것은 `KW_FMT=v1h_v1` 입니다.
- 묶음을 Drive `MyDrive/kwater/` 에 올립니다. `kwater_upload.zip`(제공 데이터, 노트북 00에서 쓴 것)도 같은 폴더에 있어야 합니다.
- JPEG 사본을 Colab에서 다시 만들 수도 있습니다(`python3 -m kw.evalinput build`). 같은 Pillow 빌드면 같은 바이트가 나온다고 돼 있지만 맥과 Colab 사이에서 확인한 적은 없으니, 맥에서 만든 묶음을 올리는 쪽을 권합니다.

## 2. Colab 준비 (런타임을 새로 잡을 때마다)

런타임 유형은 L4(잡히면 A100), 런타임 버전은 2026.07로 고릅니다. 노트북 `02_expB_lora.ipynb` 의 1~4번 셀이 아래와 같은 일을 합니다.

```bash
# Drive 는 노트북에서 drive.mount("/content/drive") 로 붙입니다(사람 클릭 필요).
D=/content/drive/MyDrive/kwater
[ -f /content/kwater-train/train.jsonl ] || unzip -q -n $D/kwater_upload.zip -d /content      # kwater-train, kwater-baseline, kwater-local-kit
mkdir -p /content/kw /content/kw_data
unzip -q -o $D/kw_code.zip -d /content/kw                                                     # 코드는 늘 새로 풉니다
[ -f /content/kw_data/val/idmap.csv ] || unzip -q -n $D/kw_data.zip -d /content/kw_data
pip install -q --no-deps /content/kwater-baseline/wheelhouse/*.whl                            # transformers 4.57.1, peft 0.17.1 등

# 기반 모델(8.3GB)이 없으면 받습니다. 리비전과 해시는 노트북 00과 같습니다.
M=/content/kwater-baseline/base_model
[ -f $M/model-00002-of-00002.safetensors ] || env -u HF_HUB_OFFLINE hf download Qwen/Qwen3-VL-4B-Instruct \
    --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir $M
sha256sum $M/model-0000*.safetensors $M/config.json
#   30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9  model-00001-of-00002.safetensors
#   046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6  model-00002-of-00002.safetensors
#   edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d  config.json
cd /content/kw
```

스크립트가 쓰는 위치는 환경 변수로 정합니다. 기본값이 위 배치와 맞으니 보통은 건드리지 않습니다.

| 변수 | 기본값 | 뜻 |
|---|---|---|
| `KW_FMT` | `v1h_v1c` | 학습 형식 폴더. `data/train_fmt/$KW_FMT/train.jsonl` |
| `KW_RAW_DIR` | `/content` | `kwater-train`, `kwater-baseline` 이 있는 곳 |
| `KW_DATA_DIR` | `/content/kw_data` | `train_fmt/`, `val/` 이 있는 곳 |
| `KW_RUNS` | `/content/runs` | 실행 폴더. 런타임 로컬 디스크라 세션이 끊기면 사라집니다 |
| `KW_PERSIST` | Drive가 붙어 있으면 `/content/drive/MyDrive/kwater/expB`, 아니면 `/content/persist` | 남겨야 하는 것(체크포인트 tar, 에폭 어댑터, 검증 결과, 실험 기록)을 두는 곳 |
| `KW_UNITS_BEFORE` | 없음 | 시작할 때의 단위 잔액. 실험 기록에 남습니다 |
| `KW_TRAIN_ARGS` | 없음 | `kw.train_lora` 에 덧붙일 인자 |
| `KW_TAG` | 없음 | 실행 이름 뒤에 붙는 꼬리표. 설정을 바꾼 실행에는 꼭 붙입니다 |

Drive를 붙이지 않고 파일을 직접 주고받는 방식이면 `KW_PERSIST` 가 `/content/persist` 가 됩니다. 이 폴더도 런타임과 함께 사라지므로, 체크포인트 tar가 생길 때마다 맥으로 받아 두어야 이어 달릴 수 있습니다.

실행 이름은 `expB_<형식>_f<fold>` (전체 학습은 `expB_<형식>_all`)이고 `KW_TAG` 가 있으면 뒤에 붙습니다. 아래에서는 `expB_v1h_v1c_f0` 을 예로 씁니다.

## 3. 점검: 메모리와 시간

```bash
KW_UNITS_BEFORE=87.4 bash colab/run_preflight.sh 0      # 띄우고 바로 돌아옵니다
bash colab/run_preflight.sh 0 wait 240                  # 끝날 때까지 되풀이
```

세 가지를 차례로 합니다.

1. 환경 확인. GPU 이름, torch·transformers·peft 버전을 찍습니다. transformers가 4.57.1, peft가 0.17.1이 아니면 멈춥니다(wheelhouse 설치를 빠뜨린 경우).
2. 가장 긴 샘플 32장으로 옵티마이저 2스텝. 최악의 경우 메모리를 봅니다. 체크포인트는 남기지 않습니다.
3. 본 학습의 첫 20스텝. 스텝당 시간을 재고 fold 하나와 전체 데이터 학습에 걸릴 시간을 계산합니다. 이 20스텝은 본 학습 폴더에 체크포인트로 남아서, 4절의 학습이 21번째 스텝부터 이어 갑니다.

끝나면 이런 표가 나옵니다(숫자는 맥의 초소형 모델에서 나온 예시입니다).

```
== 판정 ==
| 항목 | 값 |
|---|---|
| 가장 긴 샘플 32장의 최대 메모리 (GiB) | allocated 14.20, reserved 15.10 |
| 본 학습 첫 20스텝 구간의 최대 메모리 (GiB) | allocated 13.10, reserved 14.00 |
| 스텝당 시간 (평균 / 중앙값, 첫 스텝 제외) | 38.0초 / 37.5초 (잰 스텝 20개) |
| 가장 긴 샘플에서의 스텝당 시간 (상한) | 52.0초 |
| 이 fold 학습 예상 | 132스텝, 84분, 약 3.2단위 |
| 전체 데이터 학습 예상 | 198스텝, 125분, 약 4.9단위 |
| 메모리 판정 (최대 15.10 ≤ 21 GiB) | 통과 |
| 시간 판정 (fold 84분 ≤ 180분) | 통과 |
PREFLIGHT_VERDICT PASS
```

통과 기준과 실패했을 때 할 일입니다.

| 기준 | 기본값 | 실패하면 |
|---|---|---|
| 최대 예약 메모리 | 21GiB 이하 (`KW_MEM_LIMIT_GIB`) | `KW_TRAIN_ARGS="--answer-logits-only" KW_TAG=alo` 로 다시 점검합니다(답 위치의 로짓만 계산해 메모리를 줄입니다. 손실은 같습니다). 그래도 넘으면 A100을 잡습니다 |
| fold 하나 예상 시간 | 180분 이하 (`KW_FOLD_LIMIT_MIN`) | 변형 수를 줄입니다(실행계획 4절 D2). A100이 잡히면 A100으로 갑니다 |
| 예상 단위 | 설정 하나(3-fold + 전체 학습)에 25단위 이하 (실행계획 4절) | 표의 fold 단위 × 3 + 전체 학습 단위로 계산해서 넘으면 변형 수를 줄입니다 |

- 단위는 시간당 2.33으로 계산합니다(11/27 L4 고용량 RAM 화면 표시값). 다르면 `KW_UNITS_PER_HOUR` 로 바꿉니다.
- 2번의 스텝당 시간은 가장 긴 샘플만 모은 값이라 평균보다 깁니다. 계획에는 3번의 값을 씁니다.
- fold 하나의 스텝 수는 132입니다(학습 행 695~697개, 16장씩 44스텝 × 3에폭). 전체 학습은 1,044행, 198스텝입니다.
- 메모리 추정은 13~16GiB였습니다(리서치 10, 베이스라인 프롬프트 1,006토큰 기준). 기본 형식 `v1h_v1c` 의 프롬프트는 700토큰이라 그 범위 안이거나 조금 낮을 것으로 봅니다. `KW_FMT=v1` 이나 `v1h_v1` 로 돌리면 프롬프트가 1,464~1,516토큰이라 더 높게 나올 수 있습니다. 어느 쪽이든 실측은 이 점검이 처음입니다.

## 4. fold K 학습

```bash
bash colab/run_expB.sh 0            # fold 0 을 빼고 학습. 점검의 20스텝이 있으면 거기서 이어 갑니다
bash colab/run_expB.sh 0 wait 240   # 4분마다 되풀이해서 봅니다. 노트북에서는 7번 셀이 대신합니다
bash colab/run_expB.sh 0 status     # 한 번만 찍기
```

설정은 베이스라인 레시피 그대로입니다: LoRA r 16, alpha 32, dropout 0.05(언어모델 attention과 MLP), AdamW 학습률 1e-4, weight decay 0.01, cosine 일정에 warmup 3%, 사진 한 장씩 16장을 모아 한 스텝, 기울기 자르기 1.0, 3에폭, 이미지 128~384토큰, 시드 42, 답 토큰에만 손실, gradient checkpointing 켬. 좌우 반전 같은 증강은 없습니다. 다른 점은 학습 사진이 JPEG 사본이라는 것, 답이 대회 코드 이름을 쓴다는 것, 이어 달리기가 된다는 것입니다.

로그(`/content/runs/expB_v1h_v1c_f0/train.log`)는 이렇게 흘러갑니다.

```
학습 행 696개 (분할 folds_v1_k3_seed42:holdout0), 전체 132스텝, 학습 파라미터 33,030,144개, 장치 cuda:0 bf16
이어 달리기: step-000020 에서 시작 (에폭 1, 에폭 안 위치 320, 이어 달린 횟수 1)
train {"epoch": 1, "step": 21, "loss": 0.93, "lr": 9.6e-05, "seconds": 37.9, "grad_norm": 0.81}
...
epoch_complete {"epoch": 1, "train_loss": 0.71, "global_step": 44}
...
TRAIN_COMPLETE {"steps": 132, "adapters": ["epoch-1", "epoch-2", "epoch-3"], "seconds": 5010.3, "resumes": 1}
```

(손실 값과 시간은 지어낸 예시입니다. 파라미터 수 33,030,144는 r 16 LoRA의 계산값이고 제공 어댑터 파일 크기와 맞습니다.)

통과 기준

- 로그 끝에 `TRAIN_COMPLETE` 가 있고 `steps` 가 132(전체 학습은 198)입니다.
- `/content/runs/expB_v1h_v1c_f0/` 에 `epoch-1`, `epoch-2`, `epoch-3` 폴더와 `training_summary.json` 이 있습니다.
- `epoch_complete` 의 `train_loss` 가 에폭마다 내려갑니다. `non-finite` 라는 말이 로그에 없습니다.
- 보관 폴더(`$KW_PERSIST/ckpt/expB_v1h_v1c_f0/`)에 `epoch-1.tar`, `epoch-2.tar`, `epoch-3.tar`, `training_summary.json` 이 있습니다.
- 실험 기록(`$KW_PERSIST/experiments_log.jsonl`)에 `expB_lora` 한 줄이 늘었습니다.

나머지 fold와 전체 학습은 숫자만 바꿉니다. 점검은 처음 한 번이면 됩니다.

```bash
bash colab/run_expB.sh 1
bash colab/run_expB.sh 2
bash colab/run_expB.sh none                                   # 전체 1,044행으로 학습 (제출용)
KW_TRAIN_ARGS="--seed 43" KW_TAG=s43 bash colab/run_expB.sh 0   # 시드 차이를 재는 재학습 (실행 이름 expB_v1h_v1c_f0_s43)
```

한 런타임에서 학습 두 개를 동시에 띄우지 않습니다. L4 한 장에 둘은 들어가지 않습니다.

## 5. 검증 추론과 채점

fold 0을 빼고 학습한 어댑터로 fold 0의 사진 348장을 추론하고 채점합니다. 에폭 2와 3을 둘 다 봅니다.

```bash
bash colab/run_infer_val.sh 0 3            # 에폭 3 어댑터
bash colab/run_infer_val.sh 0 3 wait 240   # 끝날 때까지 되풀이
bash colab/run_infer_val.sh 0 2            # 에폭 3이 끝난 뒤에 에폭 2
```

하는 일: 제출 때와 같은 생성 경로(`kw.rt.vlm`)로 같은 격자끼리 묶어 16장씩 생성 → `raw.jsonl` 저장 → 후처리(`kw.rt.postprocess`)로 `output/submission.jsonl` → 형식 점검(`kw.formatcheck`, 운영진 스크립트 포함) → 채점(`kw.scoring`) → 실험 기록 한 줄. 프롬프트와 이미지 크기 범위는 어댑터 폴더의 `kw_train_meta.json` 에 적힌 학습 때 값을 따릅니다. 다르게 주면 멈춥니다.

JPEG 사본은 5-fold 배치(`data/val/fold0`~`fold4`)로 한 벌만 있습니다. 3-fold의 fold K 사진은 `idmap.csv` 로 찾아 쓰므로 사본을 따로 만들 필요가 없습니다.

끝나면 `status` 가 이렇게 찍습니다(값은 예시).

```
상태: 추론 프로세스 없음
raw.jsonl 348줄
형식 점검 통과 (유효 결과 348/348)
규칙 점수 41.87 / 70 · 주요 8종 47.10 · 무효 0 · 빠짐 0
코드별 F1: fall_height 0.71, slip_trip 0.78, caught_in_machine 0.52, ...
생성 912초 (사진당 2.62초) · 배치 88개 (패딩 0개) · 상한 도달 0장 · 출력 없음 0장 · 헤더 확률 348장 · 파싱 실패 2장
```

통과 기준 (실행이 제대로 됐는지를 보는 기준입니다. 점수의 좋고 나쁨은 여기서 판단하지 않습니다)

| 항목 | 기준 | 어긋나면 |
|---|---|---|
| 형식 점검 | `통과`, 유효 결과가 사진 수와 같음 | 제출 경로의 문제입니다. `formatcheck.json` 의 사유를 봅니다 |
| 출력 없음 | 0장 | `raw.jsonl` 의 `error` 를 봅니다(메모리 부족이면 배치를 반으로 나눠 다시 시도한 흔적이 로그에 남습니다) |
| 상한 도달 | 사진의 1% 이하 | 답이 닫히지 않고 길어진 사진입니다. 많으면 학습이 덜 됐거나 프롬프트가 학습 때와 다른 것입니다 |
| 헤더 확률 | `v1h` 형식이면 사진 수와 같음 | 모자란 사진은 Y/N 줄이 깨진 것입니다. 전부 0이고 로그 앞쪽에 `참고: kw.rt.header …` 줄이 있으면 헤더 모듈을 못 읽은 것입니다. `v1` 형식에서는 0이 정상입니다 |
| 파싱 실패 | 사진의 2% 이하 | 후처리가 살린 수(`summary.json` 의 `n_salvaged`)와 같이 봅니다 |
| 패딩 있는 배치 | 0개 (기본 묶는 방법에서) | 사진 헤더로 계산한 격자와 실제 격자가 달랐다는 뜻입니다(맥에서 bench200 200장으로는 0건이었습니다). 알려 주세요 |

결과는 `/content/runs/expB_v1h_v1c_f0/val_e3/` 에 쓰이고, 끝나면 `$KW_PERSIST/runs/expB_v1h_v1c_f0/val_e3/` 로 복사됩니다(사진은 들어 있지 않습니다).

| 파일 | 내용 |
|---|---|
| `raw.jsonl` | 사진마다 한 줄: 생성 문장 전체(`text`), Y/N 확률(`header_probs`), 새 토큰 수, 상한 도달 여부, 오류, 격자, 그 사진이 든 배치의 번호·크기·걸린 초·패딩 여부 |
| `output/submission.jsonl` | 후처리를 거친 제출 형식 |
| `score.json`, `score.md` | 규칙 점수, 코드별 TP·FP·FN·F1, 틀린 사진 목록 |
| `formatcheck.json` | 형식 점검 결과 |
| `summary.json` | 점수와 시간 요약, 쓴 설정 |
| `input/manifest.jsonl`, `input/truth.jsonl` | 이 실행이 다룬 사진의 id와 정답 |

세 fold의 예측을 합쳐 한 번에 채점하려면 맥에서 `python -m kw.scoring --pred f0/output/submission.jsonl f1/... f2/... --truth data/val/all/truth.jsonl` 을 씁니다. fold 하나의 점수로는 판단하지 않습니다(실행계획 5절).

시간을 재는 실행 (200장, 30분 제한 확인용)

```bash
# 전체 학습 어댑터로 bench200 을 묶는 방법 세 가지로 잽니다. 점수는 의미가 없습니다(학습에 쓴 사진입니다).
bash colab/run_infer_val.sh bench200 3
KW_OUT_TAG=chunk KW_INFER_ARGS="--plan chunk"   bash colab/run_infer_val.sh bench200 3
KW_OUT_TAG=pool3 KW_INFER_ARGS="--pool-below 3" bash colab/run_infer_val.sh bench200 3
```

세 실행의 `생성 N초` 를 비교하면 `docs/격자분포.md` 의 모형이 맞는지 알 수 있습니다. 전체 학습 어댑터가 아직 없으면 `KW_ADAPTER_RUN=expB_v1h_v1c_f0` 으로 fold 어댑터를 써도 시간은 잴 수 있습니다.

### 머리줄 임계값 강제를 fold 하나로 확인하기 (Q3)

`header_thresholds` 를 주면 실행 코드가 Y/N 머리줄을 직접 씁니다. 코드마다 P(Y) 가 임계값 이상이면 Y 입니다(`docs/CONTRACTS.md` C9). 강제한 줄 뒤의 줄은 모델이 다른 문맥을 보므로, 강제하지 않은 `raw.jsonl` 의 확률로 고른 임계값이 그대로 들어맞는 것은 처음 뒤집힌 줄까지입니다. 머리줄만 생성하면 확인할 수 있으니 `--max-new-tokens` 를 머리줄 토큰 수(코드 8종이면 47)로 줍니다.

```bash
# thr.json 예: {"fall_height": 0.35, "other": 0.6}   (적지 않은 코드는 0.5)
# 1) 강제하지 않은 실행(위의 val_e3)으로, 앞 줄이 뒤집혀 결과가 달라질 수 있는 사진을 셉니다
python3 tools/forced_exactness.py --raw /content/runs/expB_v1h_v1c_f0/val_e3/raw.jsonl --thresholds thr.json
# 2) 같은 어댑터, 같은 fold 를 머리줄만 강제해서 돌립니다 (묶는 방법과 배치 크기는 1)과 같게 둡니다)
KW_HEADER_THRESHOLDS="$(cat thr.json)" KW_OUT_TAG=forced47 KW_INFER_ARGS="--max-new-tokens 47" bash colab/run_infer_val.sh 0 3
# 3) 강제한 머리줄을 오프라인 판정(P(Y) ≥ 임계값)과 비교합니다
python3 tools/forced_exactness.py --raw /content/runs/expB_v1h_v1c_f0/val_e3/raw.jsonl --thresholds thr.json \
    --forced /content/runs/expB_v1h_v1c_f0/val_e3_forced47/raw.jsonl
```

- 2)의 로그에 `머리줄 임계값 적용:` 줄이 있어야 합니다. `미적용` 이면 바로 위의 `참고:` 줄이 이유입니다.
- 3)의 `mismatch_exact` 와 `max_diff_exact` 는 0이어야 합니다(종료 코드 1이면 0이 아님). 앞 줄이 뒤집히지 않은 줄은 강제하지 않은 실행과 같은 문맥이라 같은 확률, 같은 판정이 나와야 합니다. 0이 아니면 두 실행의 배치가 달랐거나 강제가 계약대로 동작하지 않은 것입니다.
- `mismatch` 는 앞 줄이 뒤집힌 다음 줄에서만 생깁니다. 1)의 `at_risk` (앞 줄이 뒤집혔고 임계값과의 차이가 0.15 이하)가 그 크기의 짐작입니다.
- 머리줄만 만든 실행은 본문이 없어 모든 항목이 기본 문장입니다. 코드 판정(F1)만 보고 규칙 점수는 판단에 쓰지 않습니다. `summary.json` 의 `config` 에 `header_thresholds`, 적용된 값(`header_thresholds_effective`), `header_forced` 가 남습니다.

### A·B 결합값을 fold 하나로 확인하기 (GPU 미검증)

`fusion_probe` 를 주면 생성 경로가 같은 forward 의 비전 타워 출력에서 실험 A 특징을 읽어 P_A 를 내고, 임계값이 있으면 코드마다 `w·P_A + (1-w)·P(Y) ≥ 임계값` 으로 머리줄을 씁니다(`docs/CONTRACTS.md` C9 "A·B fusion"). `raw.jsonl` 에 `header_probs`(P(Y), 뜻은 그대로), `probe_probs`(P_A), `fused_probs`(판정에 쓴 값)가 남습니다. 프로브 파일(`*.npz`)은 git 이 무시하므로 코드 묶음에 들어가지 않습니다. 맥의 `data/expa/splits4d9c/probe_qwen3vl4b-tower__lastmean_mergermean.npz` 를 Drive 대회 폴더로 옮겨 쓰고(학습 데이터로 만든 것이라 같은 계정 밖으로 보내지 않습니다), 경로는 절대 경로로 줍니다.

주의: 이 프로브는 모든 fold 로 학습했으므로 fold 사진의 P_A 는 학습 데이터 예측입니다. 아래 실행은 강제가 계약대로 되는지(정확성)만 보는 것이고, 점수나 임계값·w 선택에는 쓰지 않습니다. 선택은 실험 A 의 OOF 예측(`data/expa/splits4d9c/oof/`)과 실험 B 의 fold 예측으로 맥에서 합니다.

```bash
PROBE=$KW_PERSIST/probe_qwen3vl4b-tower__lastmean_mergermean.npz     # 예: Drive 에 올려 둔 위치
# 1) 강제하지 않고 P_A 만 기록 (머리줄은 모델이 씀). 생성 문장은 fusion_probe 가 없을 때와 같아야 합니다
KW_FUSION_PROBE="$PROBE" KW_OUT_TAG=fusionrec bash colab/run_infer_val.sh 0 3
# 2) 같은 어댑터·fold 를 결합값으로 머리줄만 강제 (thr.json 은 Q3 와 같은 형식, w 를 바꾸려면 KW_FUSION_WEIGHT_A)
KW_FUSION_PROBE="$PROBE" KW_HEADER_THRESHOLDS="$(cat thr.json)" KW_OUT_TAG=fusion47 KW_INFER_ARGS="--max-new-tokens 47" \
    bash colab/run_infer_val.sh 0 3
# 3) 강제한 머리줄을 오프라인 결합 판정과 비교 (w 는 --weight, 없으면 0.5)
python3 tools/forced_exactness.py --fused --raw /content/runs/expB_v1h_v1c_f0/val_e3_fusionrec/raw.jsonl \
    --thresholds thr.json --forced /content/runs/expB_v1h_v1c_f0/val_e3_fusion47/raw.jsonl
```

- 1)과 2)의 로그에 `A·B 결합 적용:` 줄이 있어야 합니다. `미적용` 이면 바로 위의 `참고:` 줄이 이유입니다(파일을 못 읽음, 특징 차원이 다름 등). 배치 하나라도 결합값을 못 만들면 `주의: … A·B 결합값을 만들지 못해` 가 한 번 찍히고 그 사진은 `probe_probs` 가 비고 P(Y) 만으로 정해집니다.
- 1)의 `summary.json` 에 `n_with_probe_probs` 가 사진 수와 같아야 합니다(`timing` 안). `config` 에 `fusion_probe`, `fusion_probe_sha256`, `fusion_weight_a`, `fusion_applied` 가 남습니다.
- 3)의 `mismatch_exact` 와 `max_diff_exact` 는 0 이어야 합니다(Q3 와 같은 뜻, `max_diff_exact` 는 결합값의 차이). P_A 는 머리줄 문맥과 무관하므로, 앞 줄이 뒤집힌 다음 줄에서 달라질 수 있는 것은 P(Y) 쪽뿐입니다.
- L4(bf16) 특징이 맥(fp32)에서 학습한 프로브와 얼마나 다른지는 아직 모릅니다. `results.json` 의 `exports` 에 키트 10장의 맥 기준 확률이 있으니, 키트 10장으로 1)을 돌려 `probe_probs` 와 비교합니다(`--input-dir` 로 키트 폴더).

제출 ZIP 에 넣을 때 (v1h 어댑터와 `header_thresholds` 가 있어야 `pack_zip` 이 통과시킵니다):

```bash
.venv/bin/python tools/pack_zip.py --name v1_fusion --out dist/v1_fusion.zip --model-dir ... --adapter-dir ... --prompt ... \
    --assets-json ... --readme ... --fusion-probe data/expa/splits4d9c/probe_qwen3vl4b-tower__lastmean_mergermean.npz \
    --config-json '{"max_new_tokens": 465, "header_thresholds": {...}, "fusion_probe": "fusion_probe.npz", "fusion_weight_a": 0.5}'
```

## 6. 끝난 뒤

1. 단위 잔액을 읽어 기록에 덧붙입니다. 끝난 실행에 같은 명령을 `--units-after` 와 함께 한 번 더 주면 `expB_lora_units` 줄이 붙습니다. `KW_TRAIN_ARGS` 를 줬던 실행이면 그 값 뒤에 덧붙여야 합니다(설정이 다르면 거절됩니다).
   ```bash
   KW_DETACH=0 KW_TRAIN_ARGS="--units-after 81.9" bash colab/run_expB.sh 0
   ```
2. `$KW_PERSIST/experiments_log.jsonl` 의 새 줄을 맥의 `experiments/log.jsonl` 뒤에 붙입니다. Colab에는 git이 없어 커밋 칸이 `none` 으로 남으므로, 줄의 `notes` 에 있는 `code=<커밋>` 을 봅니다.
3. 맥으로 가져올 것: `$KW_PERSIST/ckpt/<실행 이름>/epoch-*.tar` (fold별 어댑터), `$KW_PERSIST/runs/<실행 이름>/` (검증 결과 전체). 계획상 둘 다 보관 대상입니다.
4. 학습이 끝난 실행의 `step-*.tar` 는 지워도 됩니다(하나에 약 0.4GB, 추정). `rm $KW_PERSIST/ckpt/<실행 이름>/step-*.tar`
5. 런타임을 삭제합니다. 켜 둔 시간만큼 단위가 나갑니다.

## 7. 세션이 끊겼을 때

1. 새 런타임에서 2절의 준비를 다시 합니다(압축 풀기, 패키지, 기반 모델).
2. **같은 명령**을 다시 실행합니다: `bash colab/run_expB.sh 0`
3. 로그 첫머리에 `이어 달리기: step-0000NN 에서 시작` 이 보이면 된 것입니다. 로컬 체크포인트가 없으면 보관 폴더의 tar에서 풀어 이어 갑니다. 그 전에 끝난 에폭의 어댑터도 보관 폴더에서 되살립니다.

알아 둘 점

- 체크포인트는 옵티마이저 20스텝마다와 에폭 끝에 생깁니다. 끊기면 마지막 체크포인트 뒤의 스텝(최대 19스텝, L4에서 10~13분 추정)만 다시 합니다.
- 체크포인트에는 어댑터, 옵티마이저, 스케줄러, 난수 상태(python, numpy, torch, cuda), 에폭과 에폭 안 위치, 스텝 수, 누적 손실, 설정 해시, 학습 행 해시가 들어 있습니다. 임시 폴더에 쓴 뒤 이름을 바꾸므로 쓰다 만 것은 읽지 않습니다.
- 설정이 다르면 이어 달리지 않고 멈춥니다(`중단: 체크포인트 … 는 다른 설정이나 다른 학습 행으로 만든 것입니다`). 학습률, 시드, 에폭 수, 해상도, 프롬프트, 학습 행, 기반 모델, `--rfs`, `--answer-logits-only` 가 설정에 듭니다. 체크포인트 주기, `--max-steps`, 실행 폴더, gradient checkpointing 여부는 들지 않아서 바꿔도 이어집니다.
- 설정을 바꿔 다시 돌릴 때는 `KW_TAG` 를 줘서 실행 이름을 바꿉니다.
- 맥(CPU)에서는 이어 달린 결과가 끊기지 않은 실행과 비트 단위로 같았습니다. GPU에서는 연산 순서 때문에 마지막 자리까지 같지는 않을 수 있습니다. 실험 기록의 `n_resumes` 에 이어 달린 횟수가 남습니다.
- 보관 폴더에 쓰다가 실패하면(Drive 용량, 연결 끊김) 경고만 찍고 학습은 계속합니다. 그 사이에 런타임이 사라지면 이어 달릴 수 없으니 로그의 `주의: 보관 폴더` 를 가끔 확인합니다.
- 검증 추론도 같은 명령을 다시 주면 끝난 배치를 건너뛰고 이어 갑니다.
- 프로세스만 죽고 런타임은 살아 있으면 2번만 하면 됩니다. 멈추고 싶을 때는 `bash colab/run_expB.sh 0 stop`.

## 8. 무엇이 어디에 놓이나

```
/content/runs/expB_v1h_v1c_f0/               런타임 로컬 (세션이 끊기면 사라짐)
  train.log, train.pid
  steps.jsonl                            스텝마다 한 줄 (손실, 학습률, 초, 기울기 크기)
  ckpt/step-000020/ …                    최근 2개만 둠. adapter_model.safetensors, optimizer.pt, scheduler.pt, rng.pt, state.json, COMPLETE
  epoch-1/, epoch-2/, epoch-3/           에폭별 어댑터 + kw_train_meta.json (프롬프트 해시, 사용자 문장, 이미지 크기 범위)
  timing.json, training_summary.json
  val_e3/ …                              검증 추론 결과 (5절)
/content/runs/preflight_v1h_v1c_f0/          점검 결과 (preflight.json, preflight.log)

$KW_PERSIST/                             남는 곳 (Drive)
  ckpt/expB_v1h_v1c_f0/step-0000NN.tar       체크포인트 (최근 2개)
  ckpt/expB_v1h_v1c_f0/epoch-N.tar           에폭별 어댑터
  ckpt/expB_v1h_v1c_f0/steps.jsonl, training_summary.json
  runs/expB_v1h_v1c_f0/val_e3/               검증 결과 사본
  experiments_log.jsonl                  실험 기록 (맥의 experiments/log.jsonl 에 붙일 것)
```

제출 ZIP에는 `epoch-N/` 폴더를 어댑터로 넣습니다. `kw_train_meta.json` 도 같이 넣어야 실행 코드가 학습 때의 사용자 문장을 그대로 씁니다.

## 9. 설정을 바꿔 돌릴 때

| 하고 싶은 것 | 명령 |
|---|---|
| 해상도 상한 1,024토큰 | `KW_TRAIN_ARGS="--max-pixels 1048576" KW_TAG=px1024 bash colab/run_expB.sh 0` (추론은 어댑터에 적힌 값을 따라갑니다) |
| 시드 43 | `KW_TRAIN_ARGS="--seed 43" KW_TAG=s43 bash colab/run_expB.sh 0` |
| 소수 코드 과표집 | `KW_TRAIN_ARGS="--rfs 0.1" KW_TAG=rfs01 …` (기본은 끔. 판단 문서의 보류 항목) |
| A100에서 gradient checkpointing 끄기 | `KW_TRAIN_ARGS="--grad-checkpointing off"` (설정 해시에 들지 않아 꼬리표가 필요 없습니다. 점검의 최대 메모리가 30GiB 미만일 때만) |
| 답 위치 로짓만 계산 | `KW_TRAIN_ARGS="--answer-logits-only" KW_TAG=alo …` |
| 생성 길이 상한 | `KW_INFER_ARGS="--max-new-tokens 500" KW_OUT_TAG=t500 bash colab/run_infer_val.sh 0 3` |
| 어댑터 병합본 만들기 | `python3 tools/merge_lora.py --model /content/kwater-baseline/base_model --adapter /content/runs/expB_v1h_v1c_all/epoch-3 --out /content/merged_v1h --device cuda` |
| 병합본 채점 | `python3 -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 0 --model /content/merged_v1h --out /content/runs/merged_check` (프롬프트와 이미지 크기는 병합본에 함께 복사된 `kw_train_meta.json` 을 따릅니다. fold 어댑터를 병합한 경우에만 점수가 의미 있습니다) |

스크립트 없이 직접 부를 때의 명령입니다. 스크립트는 이것을 감싼 것입니다.

```bash
python3 -m kw.train_lora --model /content/kwater-baseline/base_model \
    --train-file /content/kw_data/train_fmt/v1h_v1c/train.jsonl --images jpeg \
    --folds-file splits/folds_v1_k3_seed42.json --holdout 0 \
    --out /content/runs/expB_v1h_v1c_f0 --ckpt-mirror /content/drive/MyDrive/kwater/expB/ckpt/expB_v1h_v1c_f0 \
    --log-file /content/drive/MyDrive/kwater/expB/experiments_log.jsonl

python3 -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 0 \
    --model /content/kwater-baseline/base_model --adapter /content/runs/expB_v1h_v1c_f0/epoch-3 \
    --out /content/runs/expB_v1h_v1c_f0/val_e3 --log-file /content/drive/MyDrive/kwater/expB/experiments_log.jsonl
```

`KW_RAW_DIR=/content KW_DATA_DIR=/content/kw_data` 를 먼저 내보내야 합니다(스크립트는 알아서 합니다).

## 10. GPU 미검증

맥에는 CUDA가 없어 아래는 돌려 보지 못했습니다. L4에서 처음 실행할 때 이 순서로 확인합니다. `python3 -m …` 로 직접 부르는 명령은 `cd /content/kw` 와 `export KW_RAW_DIR=/content KW_DATA_DIR=/content/kw_data` 뒤에 실행합니다.

| # | 확인할 것 | 명령 | 통과 기준 |
|---|---|---|---|
| 1 | 4B 모델과 공개 어댑터가 새 생성 경로로 뜨고 답하는지 (bf16, 같은 격자 배치, JSON이 닫히면 멈춤) | `python3 -m kw.infer_val --input-dir /content/kwater-local-kit/sample-input --adapter /content/kwater-baseline/adapter --prompt-file /content/kwater-baseline/system_prompt.txt --out /content/runs/v0_sample10` | `유효 결과 10/10`, 파싱 실패 0, 출력 없음 0, 상한 도달 0. 11/27 실측(생성 46.3초, GPU 최대 13.41GiB)보다 느리지 않을 것 |
| 2 | 학습 메모리와 스텝당 시간 | `bash colab/run_preflight.sh 0` | `PREFLIGHT_VERDICT PASS` (3절) |
| 3 | GPU에서 이어 달리기 (CUDA 난수 복원, bf16 기반 + fp32 LoRA) | 2번 뒤 `bash colab/run_expB.sh 0`, 30스텝쯤에서 `bash colab/run_expB.sh 0 stop`, 다시 `bash colab/run_expB.sh 0` | 로그에 `이어 달리기: step-000020 에서 시작`, 21번째 스텝의 손실이 끊기 전 21번째 스텝과 소수 둘째 자리까지 같음(`train.log` 에 두 번 찍힙니다) |
| 4 | 보관 폴더에서 되살리기 | 3번 상태에서 `rm -rf /content/runs/expB_v1h_v1c_f0` 뒤 `bash colab/run_expB.sh 0` | 같은 `이어 달리기` 줄, 학습이 끝까지 감 |
| 5 | fold 하나 학습 완주 | `bash colab/run_expB.sh 0` | 4절의 통과 기준 |
| 6 | 검증 추론 시간과 형식 | `bash colab/run_infer_val.sh 0 3` | 5절의 통과 기준. 사진당 초를 기록 |
| 7 | 패딩 없는 배치가 실제로 빠른지 | 5절의 bench200 세 실행 | 세 실행의 생성 시간을 기록. `docs/격자분포.md` 의 순서와 다르면 묶는 방법을 다시 정함 |
| 8 | Y/N 확률이 읽히는지 (`v1h` 로 학습한 어댑터) | 6번 결과의 `raw.jsonl` | `header_probs` 가 모든 사진에 있고 키가 코드 8종, 값이 0~1. Y로 적힌 코드의 값이 0.5보다 큼 |
| 9 | 메모리 부족 때 배치를 나눠 다시 시도하는지 | `KW_OUT_TAG=b64 KW_INFER_ARGS="--batch-size 64" bash colab/run_infer_val.sh bench200 3` | 메모리가 모자라면 로그에 `… 장으로 나눠 다시 시도` 가 찍히고 끝까지 감. 모자라지 않으면 그대로 통과 |
| 10 | `--answer-logits-only` 가 GPU에서도 같은 손실을 내는지 | `KW_TRAIN_ARGS="--answer-logits-only --max-steps 3" KW_TAG=alo bash colab/run_expB.sh 0` | 첫 3스텝의 손실이 기본 실행의 첫 3스텝과 소수 둘째 자리까지 같고 최대 메모리가 줄어듦 |
| 11 | 병합본이 어댑터와 같은 답을 내는지 | 9절의 병합 명령 뒤 병합본 채점 | 같은 fold에서 규칙 점수 차이 1점 이내, 코드가 바뀐 사진 수를 기록 |
| 12 | Drive에 0.4GB tar를 20스텝마다 쓰는 것이 학습을 늦추지 않는지 | 5번 로그의 `seconds` | 체크포인트 스텝과 아닌 스텝의 시간 차이를 기록(스텝 시간에는 저장 시간이 들지 않으므로 로그 시각으로 봅니다) |
| 13 | A·B 결합이 L4 에서 계약대로 도는지 (bf16 특징, 훅 시간) | 5절 "A·B 결합값을 fold 하나로 확인하기" 1)~3), 키트 10장으로 1) | `A·B 결합 적용:` 줄, `n_with_probe_probs` = 사진 수, 3)의 `mismatch_exact` 0, 키트 10장의 `probe_probs` 와 `results.json` `exports` 기준 확률의 최대 차이를 기록, 생성 시간이 결합 없는 실행보다 몇 % 느린지 기록 |

그 밖에 실측이 없는 숫자: 0절과 3절의 모든 시간, 체크포인트 크기(약 0.4GB), fold당 단위.

## 11. 맥에서 리허설

같은 스크립트를 초소형 모델(무작위 가중치)로 돌려 볼 수 있습니다. 명령과 파일 흐름만 확인하는 용도이고 점수는 0점이 정상입니다.

```bash
cd "/Users/jaewon/Downloads/수자원공사 AI 안전대회/06_코드"
.venv/bin/python -m kw.tiny_model                      # data/tiny_qwen3vl 을 만든다 (약 40MB)
export PY="$PWD/.venv/bin/python" KW_RAW_DIR="$PWD/../00_원자료/data" KW_DATA_DIR="$PWD/data" KW_FMT=v1 \
       KW_MODEL="$PWD/data/tiny_qwen3vl" KW_RUNS=/tmp/kw_runs KW_PERSIST=/tmp/kw_persist KW_ALLOW_ENV_MISMATCH=1 \
       KW_TRAIN_ARGS="--max-pixels 65536 --min-pixels 16384 --answer-logits-only --grad-accum 2 --epochs 1" KW_PREFLIGHT_STEPS=3
KW_DETACH=0 bash colab/run_preflight.sh 0
bash colab/run_expB.sh 0 && bash colab/run_expB.sh 0 wait 240
KW_INFER_ARGS="--allow-cpu --max-new-tokens 8 --limit 24" bash colab/run_infer_val.sh 0 1 && bash colab/run_infer_val.sh 0 1 wait 240
```

자동 테스트는 `.venv/bin/python -m pytest tests/test_train_resume.py tests/test_vlm_tiny_e2e.py -m "slow or not slow"` 입니다(약 6분).
