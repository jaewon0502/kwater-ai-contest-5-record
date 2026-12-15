# K-water 현장사진 위험요인·예방조치 추론 제출물 (Qwen3.8-27B, 조합 J)

<!--min_text-->
> **이 판의 문장 모드는 `min_text`입니다.** 모델, 두 어댑터, kNN, 임계값, 실행 설정은 문장 모드 `caselib2_refs` 판과 같아서 위험 유형, 상태, 가능성·중대성 점수, 위험성 수준이 그 판과 같습니다. 이 판은 마지막에 판단 근거·예방수칙·위험없음 장면 설명을 모두 최소 문장(".")으로 바꾸고 출처를 뺍니다(`kw/rt/textmode.py`의 `min_text`). 사례집 `caselib.json`은 싣지 않습니다. 점수에서 분류 몫과 문장 몫을 가르려고 낸 판입니다.

<!--/min_text-->
현장 사진 한 장을 보고 위험 유형, 판단 근거, 예방수칙, 가능성·중대성 점수, 예방수칙의 법령 출처를 대회 형식으로 냅니다. 모델은 Qwen3.8-27B를 EXL3 4.00bpw로 줄인 turboderp 양자화본이고, 우리가 학습한 LoRA 어댑터 둘을 실행 중에 번갈아 얹습니다. 생성 어댑터 J는 위험 유형별 Y/N 머리줄과 문장을 쓰고, 머리줄 멤버 noext는 같은 사진의 머리줄 확률만 한 번 더 읽습니다. 여기에 학습 사진 1,045장과의 이미지 유사도로 구한 kNN 항(SigLIP2 시각 탑)을 더해 위험 유형을 정합니다. 추론 엔진은 ExLlamaV3 1.6.7입니다. 필요한 파일이 모두 들어 있어 인터넷 없이 실행되고, 운영사 채점 이미지에서 C 컴파일러 없이 돌도록 그 이미지 안에서 채운 Triton 커널 캐시를 함께 넣었습니다. 쓴 모델·데이터·라이브러리의 출처와 라이선스는 `assets.json`에 있습니다.

외부 데이터: J 어댑터를 학습할 때 AI Hub 「건설 현장 위험 상태 판단 데이터」(데이터셋 번호 71407)에서 고른 사진 714장의 머리줄 라벨을 함께 썼고, 2026-12-06에 대회 외부 데이터로 신고했습니다. 그 사진과 라벨은 이 ZIP에 들어 있지 않습니다(아래 「학습」, 「출처와 라이선스」).

이 문서에서 "학습 저장소"는 06_코드 저장소를 말합니다. 실행 코드와 조립 도구(`big/assemble27.py`)는 그 저장소의 big-p10 가지에, 어댑터 학습 코드(`kw/train_lora.py`)는 next-train 가지(커밋 8211815)에 있습니다. 이 ZIP의 실행 코드(`main.py`, `base_main.py`, `big/`, `kw/`)와 `system_prompt.txt`, 이 문서, `assets.json`은 조립할 때 big-p10 가지에서 복사한 것이고, 이 문서가 「학습 저장소의 …」로 가리키는 그 밖의 파일(학습 코드, 스크립트, 실행 기록)은 이 ZIP에 없습니다.

## 구성

| 경로 | 내용 |
|---|---|
| `main.py` | 대회 진입점. `base_main.py`를 그대로 부르되 모델 로드와 생성을 ExLlamaV3 생성기로 바꾸고, `knobs.json`을 읽어 kNN 항과 머리줄 멤버를 켭니다 |
| `base_main.py` | 평소의 진입점(시간 예산, 생성용 자식 프로세스, 실패 시 대체 줄) |
| `big/exl3gen.py` | ExLlamaV3 생성기. 어댑터 바꿔 얹기, 멤버 패스, 머리줄 결합 판정, JSON이 닫히면 멈춤, Triton 캐시 풀기, GEMM 커널 선택 고정, LoRA를 모든 층에 더하는 실행 경로 |
| `big/knobs.py` | `knobs.json`을 읽고 검사합니다(아래 「설정」) |
| `big/vision_terms27.py` | kNN 항: SigLIP2 시각 탑으로 사진 특징을 구해 `knn/corpus.npz`에서 가까운 학습 사진을 찾습니다 |
| `kw/rt/` | 실행 코드(전체 흐름, 출력 형식 보정, 법령 조문 확인, 시간 예산, 오프라인 설정, 문장 모드). `kw/rt/vlm.py`의 transformers 모델 로더, `kw/rt/fusion.py`, `kw/rt/fakes.py`(시험용)는 이 제출물에서 쓰지 않습니다 |
| `kw/rt/hazard_defaults.json`, `kw/rt/law_defaults.json` | 학습 라벨을 집계해 만든 코드별 기본 점수와 기본 조문(문장은 들어 있지 않음) |
| `model/` | turboderp/Qwen3.8-27B-exl3 가지 4.00bpw, rev 113cf7ab958054860e43fb7f3063b1af19171095(본체 4비트, 출력층 6비트). 17개 파일 가운데 15개는 받은 그대로이고, 가중치 둘째 조각과 그 색인은 실행기가 읽지 않는 MTP(다음 여러 토큰 예측) 머리 텐서 39개(212,640,765바이트)를 빼고 다시 쓴 것입니다. 남은 텐서 1,394개는 원본과 바이트까지 같습니다(학습 저장소의 `tools/strip_mtp27.py`). `model/README.md`와 `model/LICENSE`는 그 저장소의 것입니다 |
| `adapter/` | 생성 어댑터 J(LoRA r=16, alpha=32, 언어 모델 층 496개 모듈, bf16 233,607,464바이트) |
| `members/noext/` | 머리줄 멤버 noext(같은 모양의 LoRA, bf16 233,607,464바이트) |
| `knn/corpus.npz` | 대회 학습 사진 1,045장의 SigLIP2 특징(1,152차원, L2 정규화)과 위험 유형 8종의 있음/없음. 사진과 문장은 들어 있지 않습니다. `knn/corpus.npz.sha256.json`은 실행 때 대조하는 sha256입니다 |
| `knn/siglip2/` | google/siglip2-so400m-patch16-512(rev ceea1cba8130d8271436da4828633198c176a775)의 시각 탑 텐서 448개를 fp16으로 옮긴 것과 그 설정. 학습하지 않은 원래 가중치입니다 |
| `knobs.json` | 멤버·kNN 결합 설정과 결합 임계값(아래 「설정」). 8,192바이트에 맞춰 공백으로 채웠습니다 |
| `kw_config.json` | 실행 설정. 여기 적힌 `header_thresholds`는 J 혼자 정할 때의 임계값입니다 |
| `exl3_config.json` | ExLlamaV3 설정: 동시에 생성하는 사진 수 16, 어댑터 폴더, Triton 캐시 파일, LoRA 안전 경로, GEMM 커널 선택(`tune_cache`, `tune_cache_sha256`, `hgemm_f16acc`), 위험 항목 목록이 닫히면 멈춤(`hazards_close_stop`), 프리필 간격(`prefill_cooldown` 1). `exact_yn_head`는 빈 값이라 쓰지 않습니다 |
| `system_prompt.txt` | 학습과 실행에 같이 쓰는 시스템 프롬프트(학습 기록의 `system_prompt_v1c_h.txt`와 같은 파일) |
| `laws.jsonl` | 운영사가 제공한 「산업안전보건기준에 관한 규칙」 조문(시행 2026-03-02), 수정 없음 |
<!--refs-->
| `caselib.json` | 예방수칙 사례집 v2.4(사례 @@CASES@@건). 이 판의 문장 모드 `caselib2_refs`는 여기서 사례를 골라 그 사례의 조문만 출처로 씁니다(아래 「동작 방식」 5번) |
<!--/refs-->
| `triton_cache.tar` | 운영사 채점 이미지(NVIDIA L4, Triton 3.6.0, CUDA 12.8) 안에서 미리 채운 Triton 커널 캐시(컴파일한 커널과 C 런처). 실행 때 `TMPDIR` 아래에 풀어 씁니다. sha256 e406bcc7c63d5c6c57051ca295bd58898cefb1d893eca924edb5f894c5a54466, 파일 744개(.cubin 90개, .so 18개). 첫 27B ZIP(kwater_27b_v1.zip)의 tar와 이름·내용이 모두 같습니다 |
| `coop_autotune_v1.bin` | ExLlamaV3의 EXL3 GEMM 커널 선택 기록. NVIDIA L4에서 학습 저장소의 `big/tune_probe.py`로 만들었고, 그 sha256은 `exl3_config.json`의 `tune_cache_sha256`에 적혀 있습니다(아래 「결정성」) |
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
- kNN 항은 기본 이미지에 있는 transformers의 `SiglipVisionModel`로 계산합니다. 따로 설치하는 패키지는 없습니다.

## 동작 방식

1. manifest를 읽고 사진마다 파일이 있는지, 열 수 있는지 먼저 확인합니다.
2. kNN 항: 27B 모델을 올리기 전에 SigLIP2 시각 탑만 GPU에 올려 사진마다 특징을 구합니다(사진을 512×512로 늘리고 pooler 출력을 L2 정규화). `knn/corpus.npz`의 학습 사진 가운데 코사인 유사도가 가장 큰 10장을 찾아, 그 10장의 위험 유형 있음/없음을 유사도로 가중 평균합니다(가중치 exp((유사도 − 최대 유사도) / 0.05)). 그 평균 Q를 K = logit(0.02 + 0.96·Q)로 바꿉니다. 끝나면 시각 탑을 GPU에서 내립니다.
3. 시간 계획: 사진 수와 고정한 초당 상수(생성 사진당 2.85초 × 여유 1.25, 멤버 패스 사진당 2.88초, 준비 60초, kNN 200장당 120초)로 멤버 패스까지 시간 예산 안에 드는지 정합니다. Public 200장은 1,470초로 예산 1,500초 안에, Private 300장은 2,175초로 예산 3,300초 안에 듭니다. 들지 않으면 멤버 패스를 하지 않고 모든 사진을 J 혼자 정합니다.
4. 사진을 한 번에 200장까지 생성기에 넘깁니다. 생성기는 먼저 어댑터를 noext로 바꿔 사진마다 머리줄 8줄의 " Y"·" N" 확률만 읽고(문장은 쓰지 않음), 다시 J로 바꿔 16장씩 동시에 답을 씁니다(연속 배칭, 두 어댑터 모두 1,048,576픽셀). 답의 첫머리에서 위험 유형마다 `유형: Y` 또는 `유형: N`을 쓸 자리가 오면, 실행 코드가 두 어댑터의 로짓 차 z = logit(Y) − logit(N)(±13.8로 자름)을 J 0.25, noext 1.0으로 가중 평균한 L과 2번의 K를 섞어 z = 0.7·L + 0.3·K를 만들고, sigmoid(z)가 결합 임계값 이상이면 Y를 씁니다. Y가 4종 이상이면 logit(P) − logit(임계값)이 큰 3종만 남깁니다. 멤버 확률이나 kNN 항이 없는 사진은 J의 확률만으로 J 혼자의 임계값에 견줘 정하고, 그렇게 정한 사진 수를 실행 통계에 남깁니다. 근거, 예방수칙, 점수는 그 뒤에 J가 씁니다(최대 600토큰). 위험 유형이 하나라도 Y인 사진은 위험 항목 목록이 닫히는 자리에서 생성을 멈춥니다.
<!--refs-->
5. 모델이 낸 글을 대회 형식으로 바꿉니다. 그다음 문장 모드 `caselib2_refs`가 위험 항목마다 판단 근거의 낱말로 사례집의 세부 사례를 고르고, 고르면 출처만 그 사례의 조문 1~2개로 바꿉니다. 예방수칙과 판단 근거는 J가 쓴 문장 그대로 둡니다. 맞는 사례가 없거나, 모델 문장을 두는 사례를 고르거나, 판단 근거가 실행기의 기본 문장이면 출처도 실행기의 코드별 기본 조문 그대로 둡니다. 위험 유형, 상태, 점수는 바꾸지 않습니다.
<!--/refs-->
<!--min_text-->
5. 모델이 낸 글을 대회 형식으로 바꾼 뒤, 문장 모드 `min_text`가 위험 항목의 판단 근거와 예방수칙, 위험없음 사진의 장면 설명을 모두 "."로 바꾸고 출처를 뺍니다. 위험 유형, 상태, 점수는 바꾸지 않습니다.
<!--/min_text-->
6. 위험성 등급은 가능성 × 중대성으로 다시 계산하고 `submission.jsonl`을 씁니다.

실행이 중간에 실패해도 결과 파일이 남습니다. 열리지 않는 사진, 실패한 배치, 시간 예산 초과, 모델 로드 실패는 해당 사진을 "보이는 위험 없음" 줄로 쓰고, 종료 코드는 언제나 0입니다. kNN이나 멤버 패스가 실패하면 그 사진은 J 혼자 정합니다. 실행 중에는 네트워크를 쓰지 않습니다(Hugging Face 라이브러리 오프라인 모드, 소켓 생성과 이름 조회 차단). 읽는 곳은 입력 폴더와 제출 폴더, 쓰는 곳은 출력 폴더와 `TMPDIR`뿐입니다.

## 리허설 (고치기 전 폴더)

2026-12-06에 Colab의 NVIDIA L4(23,034 MiB, 드라이버 580.82.07, SM 58개, Python 3.12.15, PyTorch 2.11.0+cu128, Triton 3.6.0)에서 문장 모드 `caselib2_refs` 폴더(파일 79개)를 네트워크 없이 설치하고 돌렸습니다. <!--refs-->이 폴더는 이 ZIP과 `big/exl3gen.py` 하나만 다릅니다(아래 「고친 점」).<!--/refs--><!--min_text-->이 ZIP(`min_text`)과는 문장 모드와 그에 딸린 사례집·설정·문서, 그리고 `big/exl3gen.py`(아래 「고친 점」)가 다릅니다. 모델, 어댑터, kNN, 임계값, 판정 경로는 같습니다.<!--/min_text-->

- 설치: 실린 휠만으로 7초.
- 사진 32장: 254초, GPU 메모리 최대 18,670 MiB. 32장 모두 결합(J + noext + kNN)으로 정했고 JSON 파싱 실패는 0장이었습니다.
- 사진 200장(예산 1,500초): kNN 19.1초, noext 머리줄 200장 425.8초까지는 정상이었습니다. 이어진 J 생성 호출은 200장, 나눠 다시 시도한 100장 모두 ExLlamaV3 안에서 `Inplace update to inference tensor outside InferenceMode` 오류로 실패했습니다. 생성 도중 job을 끊을 때(`Generator.cancel`) 그 job이 페이지 경계에 있으면 recurrent 체크포인트를 재사용 버퍼에 복사하는데, 그 버퍼가 inference mode 안에서 만든 텐서여서 inference mode 밖에서는 복사가 막힌 것입니다. 남은 시간으로 50장은 J 하나로, 50장은 답 길이를 줄여 정했고, 나머지와 실패한 사진을 합친 134장은 모델 출력 없이 기본 줄(위험 없음)로 채웠습니다. 200줄은 모두 형식 검사를 통과했고, 전체 1,464초, GPU 메모리 최대 18,674 MiB였습니다.
- 고친 점: `big/exl3gen.py`가 `iterate` 밖에서 부르는 엔진 호출(enqueue, cancel, clear_queue, 오류 때 큐 비우기, 어댑터를 바꿀 때의 페이지 초기화)을 `torch.inference_mode()` 안에서 부르게 했습니다(학습 저장소 big-p10 브랜치 커밋 3093cc6). 계산 값은 바뀌지 않습니다. 이 수정은 ExLlamaV3 1.6.7의 큐·체크포인트 동작을 옮긴 Mac CPU 대역에서만 확인했습니다. 고치기 전 코드는 같은 오류를 냈고 고친 코드는 통과했습니다. 고친 폴더는 L4에서 다시 돌려 보지 못했습니다.
- Triton: 32장 실행에서 `_causal_conv1d_update_slotted_kernel`의 새 특수화 하나를 컴파일했습니다(ptxas만 쓰고 gcc는 쓰지 않음). 실행 통계에 새 C 런처 빌드는 없었습니다.
- 리허설의 SigLIP2 시각 탑은 이 ZIP의 파일(sha256 2cc6fbcf…, 원본 가중치를 fp16 최근접 짝수로 반올림한 값)이 아니라 Colab에서 따로 변환한 파일(sha256 65606077…)이었습니다. 그래서 리허설의 kNN 값은 이 ZIP으로 낸 값과 조금 다를 수 있습니다.
- 하지 못한 것: 같은 폴더를 두 번 돌려 출력 비교, 사진 300장(Private 예산) 실행.

## 결정성 (같은 폴더를 다시 돌리면 같은 출력이 나오는가)

ExLlamaV3는 EXL3 GEMM 커널을 프로세스마다 후보를 시간으로 재서 고르는데, 이 선택이 다르면 출력이 조금 달라집니다(첫 27B 제출물에서 확인). 이 ZIP은 다음처럼 고정합니다.

- GEMM 커널: NVIDIA L4에서 시간 측정해 고른 선택 기록을 `coop_autotune_v1.bin`으로 넣었습니다. `big/exl3gen.py`는 ExLlamaV3를 불러오기 전에 이 파일을 `TMPDIR` 아래로 복사하고 `EXLLAMAV3_TUNE_CACHE`가 그 사본을 가리키게 하므로, 기록에 있는 GEMM은 다시 재지 않습니다. 파일의 sha256은 실행 때 다시 대조합니다. 기록에 없는 GEMM을 만나면 그 자리에서 재고, 그 수를 실행 통계(`exl3_stats.json`의 `tune_cache.new_records`)에 남깁니다. 기록을 찾는 열쇠에 GPU의 SM 수와 세대가 들어 있어, L4가 아닌 GPU에서는 다시 재므로 실행마다 출력이 달라질 수 있습니다.
- 프리필 GEMM의 fp16 누산: `exl3_config.json`의 `hgemm_f16acc` 값 `"0"`(cuBLAS)을 ExLlamaV3를 불러오기 전에 `EXL3_HGEMM_F16ACC`로 넣어, 속도 측정 없이 정합니다.
- 고정하지 않은 것: 내장된 flash-linear-attention Triton 커널의 자동 튜닝은 실린 `triton_cache.tar`에 결과가 있을 때만 다시 재지 않습니다. SigLIP2 시각 탑(PyTorch fp16)은 cuDNN·cuBLAS의 알고리즘 선택을 따로 고정하지 않았습니다. 같은 폴더를 두 번 돌려 출력을 비교하지는 못했습니다(위 「리허설」).

## 설정

`kw_config.json`의 값 위에 `knobs.json`의 `kw` 항목을 덮어 씁니다. 적지 않은 항목은 `kw/rt/config.py`의 기본값을 씁니다.

| 항목 | 값 | 뜻 |
|---|---|---|
| `batch_size` | 200 | 생성기에 한 번에 넘기는 사진 수(동시에 디코딩하는 수는 `exl3_config.json`의 `concurrency` 16) |
| `max_new_tokens` | 600 | 생성 길이 상한. 시간이 모자라면 200까지 줄입니다 |
| `max_pixels` | 1,048,576 (`knobs.json`) | 생성 패스의 사진 크기 상한. 두 어댑터를 학습한 상한과 같습니다 |
| `install_allowance_sec` | 60 (`knobs.json`) | 시간 예산에서 설치 몫으로 빼는 초. Public 예산은 30분 − 60초 − 여유 240초 = 1,500초, Private은 60분 − 60초 − 240초 = 3,300초입니다 |
| `include_rare_codes` | false | 학습 사진이 한 장씩뿐인 3종(밀폐공간, 물에 빠짐·침수, 고온·저온·기상)은 쓰지 않습니다 |
<!--refs-->
| `max_refs` | 1 | 사례를 고르지 못한 항목의 출처 수. 사례를 고른 항목은 사례의 조문 1~2개를 그대로 씁니다 |
| `text_mode`, `caselib_file` | `caselib2_refs`, `caselib.json` | 위 5번의 문장 모드 |
<!--/refs-->
<!--min_text-->
| `text_mode` | `min_text` | 위 5번의 문장 모드 |
<!--/min_text-->
| `header_thresholds` | 아래 표 | 결합 임계값은 `knobs.json`의 `kw`, J 혼자의 임계값은 `kw_config.json`과 `knobs.json`의 `thresholds_single` |

`knobs.json`의 나머지 값: `gen.weight` 0.25(J의 무게), `members` noext(무게 1.0, 1,048,576픽셀), `knn`(k 10, 온도 0.05, eps 0.02), `blend`(멤버 0.7, kNN 0.3), `max3_rank` `margin`.

| 코드 | 위험 유형 | 결합 임계값 | J 혼자 임계값 | 학습 라벨 사진 수 | 결합 F1 | J 혼자 F1 |
|---|---|---|---|---|---|---|
| `fall_height` | 높이차 추락 | 0.2661 | 0.3208 | 224 | 0.720 | 0.665 |
| `slip_trip` | 같은 높이에서 미끄러짐·걸림 | 0.3308 | 0.3775 | 317 | 0.768 | 0.779 |
| `caught_in_machine` | 기계·설비 끼임·감김 | 0.2437 | 0.2942 | 48 | 0.700 | 0.713 |
| `struck_by_lifting` | 낙하·비래·인양물 맞음 | 0.1221 | 0.1645 | 72 | 0.482 | 0.434 |
| `electrical_energy` | 감전 | 0.1927 | 0.3208 | 47 | 0.925 | 0.946 |
| `fire_explosion` | 화재·폭발·압력 파열 | 0.5371 | 0.8355 | 44 | 0.956 | 0.920 |
| `chemical_exposure` | 유해물질 누출·접촉·흡입 | 0.0618 | 0.1645 | 19 | 0.837 | 0.872 |
| `other` | 기타 관측 위험 | 0.4782 | 0.4073 | 168 | 0.764 | 0.681 |

임계값(소수 넷째 자리까지 적음, 파일에는 전체 자릿수)은 이렇게 정했습니다. 학습 사진을 3 fold로 나눠 fold마다 나머지 두 fold로 J와 noext를 같은 레시피로 따로 학습하고(fold 어댑터 여섯 개), 남긴 fold의 머리줄 P(Y)를 NVIDIA B200에서 bf16 transformers로 구했습니다(학습 저장소의 `kw/infer_cls_v2.py`). kNN 항은 남긴 fold의 사진마다 다른 두 fold의 학습 사진에서만 이웃을 찾았습니다. 이렇게 모은 1,044장의 결합 점수에서 유형마다 F1이 가장 높은 문턱을 고른 값이 결합 임계값이고, J 혼자의 P(Y)에 같은 규칙을 적용한 값이 J 혼자 임계값입니다. 표의 F1은 두 fold에서 고른 문턱을 남은 fold에 적용하고(유형 최대 3종 규칙 포함) 세 fold를 합쳐 잰 중첩 추정입니다. 8종 평균은 결합 0.769, J 혼자 0.751입니다. 학습 데이터 안의 추정이라 평가 사진에서는 다를 수 있고, 제출물의 두 어댑터는 fold 어댑터가 아니라 1,044행 전체로 다시 학습한 것입니다. 또 이 확률은 bf16 모델에서 구했으므로 EXL3 4.00bpw로 실행하면 조금 다릅니다.

## 학습 (다시 만들기)

학습 코드는 추론에 필요 없어 이 ZIP에 넣지 않았습니다. 학습 저장소에서 다음 순서로 두 어댑터와 임계값을 만들었습니다.

1. 사진 묶기와 JPEG 사본: `python -m kw.splits build`가 학습 사진 1,045장을 닮은 것끼리 묶어(`kw/groups.py`, DINOv2-small과 지각 해시, 맥 CPU) 3·5 fold를 시드 42로 나눕니다(`splits/folds_v1_k3_seed42.json`). `python -m kw.evalinput build`는 학습 PNG를 운영사 JPEG과 같은 양자화 표(4:2:0)로 다시 저장한 사본을 만들고, 학습과 fold 확률은 이 JPEG을 읽습니다.
2. noext의 학습 형식: `python -m kw.convert build --format v1h --prompt v1c` → 1,044행. 대회 라벨을 머리줄 8줄 + JSON 답으로 바꾸는 결정적 변환이며, 위험 항목이 희귀 3종뿐인 1행은 뺍니다.
3. J의 학습 형식: 2번의 1,044행에서 머리줄 8줄, 위험 유형, 위험도 점수는 그대로 두고, 판단 근거·예방수칙(위험 사진 729장의 위험 항목 939개)과 장면 설명(위험없음 사진 182장)을 생성형 AI로 쓴 문장으로 바꿨습니다(아래 「생성형 AI 사용」). 위험없음 사진 133장은 쓴 장면 설명에 부정 표현이 있어 대회 문장 그대로 두었습니다. 출처(references)는 학습 목표에서 뺐습니다(실행기가 붙임). 여기에 AI Hub 71407 사진 714장을 머리줄만 더했습니다: 그 사진에서 라벨을 아는 코드(추락 양성 175·음성 233, 기타 양성 162·음성 377)의 Y/N 토큰 손실만, 대회 사진의 머리줄 토큰 하나와 같은 무게로 더합니다. 문장은 학습하지 않습니다.
4. 기반 모델: Qwen/Qwen3.8-27B rev 37561816e66b5b9153b1b64c10968c18c1e6f4a0(bf16).
5. LoRA 학습(두 어댑터 공통): `python -m kw.train_lora --images jpeg --holdout none --decision-mix 0.3 --decision-mix-from-epoch 2 --none-decision-weight 2.0 …`. r=16, alpha=32, dropout 0.05, 언어 모델 층만, 학습률 1e-4, 기울기 누적 16, 3에폭 198스텝, 시드 42, 이미지 131,072~1,048,576픽셀. 2에폭부터는 머리줄 8개 Y/N 토큰의 평균 손실에 0.3, 나머지 토큰의 평균 손실에 0.7을 주고, 위험없음 사진 315장의 머리줄 손실은 2배로 셉니다. 마지막 에폭의 어댑터를 bf16으로 저장해 넣었습니다. 두 어댑터는 학습 행의 답(2번과 3번)과 외부 행만 다릅니다.
6. 학습 환경: NVIDIA B200 1장(178.4GiB), Python 3.12.3, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, accelerate 1.10.1, 2026-12-05. J는 학습 5,252초에 마지막 에폭 학습 손실 0.3167, noext는 3,214초에 0.4233입니다.
7. 임계값: 같은 명령을 `--holdout 0`, `1`, `2`로 돌려 fold 어댑터를 만들고, 위 「설정」의 방법으로 정했습니다.
8. kNN 말뭉치: 학습 저장소의 `tools/build_knn_corpus.py`가 학습 사진 1,045장의 JPEG 사본을 SigLIP2(원본 fp32 체크포인트)로 맥(Apple GPU, float32)에서 읽어 만들었습니다. 라벨은 `train.jsonl`의 위험 유형 8종 있음/없음입니다. 시각 탑은 학습 저장소의 `tools/export_siglip_vision.py`가 원본 체크포인트의 `vision_model.*` 텐서만 fp16으로 옮긴 것입니다.
9. 제출 폴더 조립: `big/assemble27.py`(`--docs j`).

다시 학습한 어댑터가 비트까지 같게 나온다는 보장은 없습니다. 학습 코드가 결정적 알고리즘(`torch.use_deterministic_algorithms`)을 켜지 않고 bf16으로 학습하기 때문입니다.

## 알려진 한계

- 학습 사진이 한 장씩뿐인 밀폐공간, 물에 빠짐·침수, 고온·저온·기상 3종은 출력하지 않습니다. 이런 사진은 다른 유형이나 "보이는 위험 없음"으로 나옵니다.
- 사진 한 장에 위험 유형을 최대 3종까지만 씁니다.
- 낙하·비래(중첩 F1 0.48)가 가장 약합니다. 현장에서는 이 유형의 판정을 사람이 한 번 더 보는 것이 좋습니다.
- 임계값은 bf16 모델의 교차 검증 확률로 정했고, 실행은 EXL3 4.00bpw 모델이라 확률이 조금 다릅니다.
- kNN 항은 대회 학습 사진 1,045장에서만 이웃을 찾습니다. 학습 사진과 많이 다른 현장 사진에서는 이웃의 라벨이 덜 맞을 수 있습니다.
- 시간이 모자라 멤버 패스를 건너뛰면 그 실행의 사진은 모두 J 혼자 정하고, 그 판정의 교차 검증 F1은 위 표의 "J 혼자" 값입니다.
- `triton_cache.tar`는 운영사 채점 이미지(Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0) 안의 NVIDIA L4에서 채운 것입니다. 그 이미지 밖에서는 GPU가 L4이고 Triton이 3.6.0이어도 Triton이 C 런처를 다시 빌드할 수 있고, 그때는 C 컴파일러(gcc)가 필요합니다. 컴파일러 없이 빌드가 필요해지면 그 커널을 쓰는 배치는 실패하고 그 사진들은 "보이는 위험 없음" 줄로 나옵니다.
<!--refs-->
- 출처는 사례집의 사례마다 정해 둔 조문이라, 판단 근거와 예방수칙(모델 문장)이 다룬 장면과 조문의 장면이 어긋날 수 있습니다.
<!--/refs-->
<!--min_text-->
- 이 판은 문장 몫을 재려고 문장을 모두 "."로 바꾼 판이라, 판단 근거와 예방수칙을 사람이 읽을 수 없습니다.
<!--/min_text-->

## 출처와 라이선스

- 기반 모델: Qwen/Qwen3.8-27B (rev 37561816e66b5b9153b1b64c10968c18c1e6f4a0, Apache-2.0). 학습에만 썼고 제출물에는 넣지 않았습니다.
- 양자화본: turboderp/Qwen3.8-27B-exl3 가지 4.00bpw (rev 113cf7ab958054860e43fb7f3063b1af19171095, Apache-2.0). 저장소 주인이 exllamav3 1.4.2로 양자화한 판이며 이 팀이 줄인 것이 아닙니다. 이 팀은 MTP 머리 텐서만 뺐습니다(위 「구성」). 어느 기반 모델 커밋에서 양자화했는지는 그 판의 `quantization_config.json`에 적혀 있지 않고, 학습에 쓴 rev 37561816과 `chat_template.jinja`, `tokenizer_config.json`이 다릅니다. 실행기는 대화 틀을 직접 써서(`big/exl3gen.py`) 두 파일의 차이는 출력에 닿지 않습니다. 라이선스 전문은 `model/LICENSE`입니다.
- LoRA 어댑터 J, noext: 우리가 학습했습니다(위 「학습」). 기반 모델의 Apache-2.0 조건과 학습 데이터 이용 조건을 따릅니다.
- 학습 데이터: 대회 제공 `kwater-train.zip`(대회 참가 목적 이용). 교차 검증 fold 나누기, 두 어댑터 학습, 임계값, kNN 말뭉치, 코드별 기본 점수·기본 조문(`kw/rt/hazard_defaults.json`, `kw/rt/law_defaults.json`)에 썼습니다. 제출물에는 사진과 라벨 문장을 넣지 않았고, `knn/corpus.npz`에는 사진의 특징 벡터와 위험 유형 있음/없음만 들어 있습니다.
- 외부 데이터: 이 데이터는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 「건설 현장 위험 상태 판단 데이터」를 활용하여 제작되었습니다. 데이터는 AI 허브(aihub.or.kr)에서 다운로드받으실 수 있습니다. 2026-11-30 대회 참가 목적으로 이용 신청했고 2026-12-06 대회 외부 데이터로 신고했습니다. 라벨 JSON만 보고 정한 시나리오 표와 사진 품질 규칙으로 714장(현장 18곳, 영상 353개)을 골라 상황 박스 둘레를 자른 사본으로 J의 머리줄 학습에만 썼습니다. 사진과 라벨은 제출물에 넣지 않았습니다.
- kNN 시각 탑: google/siglip2-so400m-patch16-512 (rev ceea1cba8130d8271436da4828633198c176a775, Apache-2.0). 학습하지 않았고 시각 탑 텐서만 fp16으로 옮겨 넣었습니다.
- fold를 나눌 때 쓴 이미지 모델: facebook/dinov2-small (rev ed25f3a31f01632728cabb09d1542f84ab7b0056, Apache-2.0). 맥 CPU에서만 썼고 제출물에는 넣지 않았습니다.
- 법령 조문: 운영사가 제공한 `laws.jsonl`. 원 출처는 국가법령정보센터의 「산업안전보건기준에 관한 규칙」(법령 버전 273603, 시행 2026-03-02)입니다.
<!--refs-->
- 예방수칙 사례집 `caselib.json`(v2.4): 이 팀이 생성형 AI로 만든 고정 사례입니다(아래 「생성형 AI 사용」). 이 판은 그 사례의 조문 번호만 출처로 씁니다.
<!--/refs-->
- 엔진: exllamav3 1.6.7 (MIT, 휠 안 `LICENSE`). 릴리스 휠 파일 이름의 `+cu128.torch2.11.0`이 대회 파일 이름 규칙에 맞지 않아 그 표기를 뺀 이름으로 다시 묶었습니다. 패키지 파일의 내용은 그대로이고, dist-info 폴더 이름, METADATA의 Version 줄, RECORD만 고쳤습니다(학습 저장소의 `big/build_wheelhouse.py`). exllamav3 안에 포함된 flash-linear-attention 코드(`exllamav3/vendor/fla`)는 파일 머리말에 MIT라고 적혀 있습니다. 휠에 든 ROCm 전용 `rocm_wmma_gemm` 코드(MIT)는 CUDA 실행에서 쓰지 않습니다.
- 의존 패키지 11종: annotated-types(MIT), llguidance(MIT), marisa-trie(MIT, 내장 marisa는 BSD-2-Clause 또는 LGPL-2.1+), markdown-it-py(MIT), mdurl(MIT), ninja(Apache-2.0), pydantic(MIT), pydantic-core(MIT), Pygments(BSD-2-Clause), rich(MIT), typing-inspection(MIT).
- 기본 이미지에서 그대로 쓰는 패키지: torch 2.11.0, triton 3.6.0, tokenizers 0.21.4, safetensors 0.8.0, pillow 11.3.0, numpy 2.2.6, pyyaml 6.0.4, typing-extensions 4.16.0, jsonschema 4.26.0(출력 줄 자체 검사), transformers 4.52.4(kNN 시각 탑만).

## 생성형 AI 사용

- J 학습 문장: Anthropic Claude Opus(Claude Code의 하위 에이전트 24개)가 대회 학습 사진을 줄인 사본과 그 사진의 대회 라벨 코드·상태를 보고, 위험 사진에는 위험 항목마다 판단 근거와 예방수칙을, 위험없음 사진에는 장면 설명을 썼습니다(2026-12-01). 다른 하위 에이전트 24개가 사진에서 보이지 않는 구절 214개를 지웠습니다. 이 문장은 J의 학습 목표로만 썼고 제출물에는 들어 있지 않습니다. 머리줄, 위험 유형, 위험도 점수는 대회 라벨 그대로입니다. noext의 학습 행은 대회 라벨을 정해진 규칙으로 바꾼 것 그대로입니다.
- 외부 사진의 라벨: AI Hub 71407에서 고른 프레임 814장을 줄인 사본(393,216픽셀 이하)으로 만들어, Anthropic Claude Opus(Claude Code의 하위 에이전트)가 프레임마다 추락 위험 확률(3회 평균)과 기타 위험 확률(2회 평균)을 매겼습니다(2026-12-02). 추락 시나리오의 프레임은 확률이 0.1 미만이면 추락 칸을 학습에서 가리고(남은 추락 양성 218장은 현장별로 고르게 175장으로 줄임), 정상 짝 프레임은 확률이 0.5 이상이면 버리고(56장), 0.1 미만이면 추락 N으로, 그 사이면 추락 칸을 가렸습니다. 기타 확률로 거르는 규칙(기타 양성 0.1 미만은 가림, 정상 0.75 이상은 버림)도 적용했으나 이 선택에서 바뀐 프레임은 없었습니다. 이 문턱을 정할 때 같은 방식으로 대회 학습 사진(fold 0)에도 확률을 매겨 대회 라벨과 견줬습니다. 그 밖의 라벨은 라벨 JSON의 시나리오로 정했습니다. 이 확률과 라벨은 제출물에 들어 있지 않습니다.
<!--refs-->
- 사례집 `caselib.json`(v2.4, 사례 @@CASES@@건, 인용 조문 @@ARTICLES_DISTINCT@@개·@@ARTICLE_CITATIONS@@건): @@V24_PROVENANCE@@ 실린 파일은 작성 쪽이 넘긴 파일(sha256 @@V24_SOURCE_SHA12@@…)에서 파일 안 `author_note`의 근거를 설명한 한 문장만 조립 단계에서 사실에 맞게 고친 것입니다(학습 저장소의 `big/fix_v24_author_note27.py`). 이 판은 사례집의 예방수칙과 결과 구절을 쓰지 않고 조문 번호만 출처로 씁니다.
- 문장 모드 선택: 예방수칙을 J의 문장으로 두고 출처만 사례집에서 고르기로 한 것은, 학습 사진의 교차 검증 출력 쌍을 Anthropic Claude(사진을 보고 어느 쪽인지 모르게 한 채점자 역할)가 견준 결과를 보고 정했습니다.
<!--/refs-->
- 실행 코드, 학습 코드, 학습과 실행에 같이 쓰는 시스템 프롬프트(`system_prompt.txt`), 이 문서와 `assets.json`은 코딩 에이전트(Anthropic Claude Code)로 작성했습니다.

모든 텍스트 파일은 UTF-8입니다.
