# ZIP 포장과 키트 점검

제출 ZIP을 만들고, 올리기 전에 맥에서 확인할 수 있는 것을 전부 확인하는 절차입니다. 서버는 결과 코드만 돌려주고 실패한 실행도 하루 두 번뿐인 제출을 하나 씁니다. 그래서 포장 도구가 키트가 보지 않는 것까지 먼저 걸러 내고, 그다음에 키트로 실제 채점 이미지 안에서 설치와 실행을 해 봅니다.

- 도구: `tools/pack_zip.py`(포장과 점검), `tools/build_v0.sh`(첫 실제 후보 v0), `tools/assemble_submission.py`(제출 폴더 조립, 포장 도구가 부릅니다), `kit_local/run_local.sh`(운영사 키트 사본)
- 테스트: `tests/test_pack_zip.py` (71개, 30초쯤)
- `make` 목표: `make pack-check`(점검용 ZIP 포장과 재현 확인), `make kit-check`(점검용 ZIP 을 키트로), `make v0`, `make v0-kit`. ZIP 하나를 키트로 돌리고 통과 표시 다섯 줄을 확인하는 일은 `bash tools/kit_check.sh dist/NAME.zip` 이 합니다
- **지금 상태(2026-11-28 새벽)**: 점검용 ZIP과 v0 ZIP 모두 포장 점검을 통과했고, 맥의 키트에서 네 단계를 지나 `유효 결과 10/10`이 나왔습니다. v0의 실제 모델 실행은 GPU가 없어 하지 못했습니다(7절).

## 1. 명령

저장소 루트(`06_코드`)에서 실행합니다.

```bash
# 점검용 ZIP: 가짜 모델로 설치·import·출력 형식만 확인 (20MB, 2초)
.venv/bin/python tools/pack_zip.py --name check_fake --out dist/check_fake.zip \
    --fake-model echo-v1h --allow-fake --config-json '{"fake_import_check": true}'

# 실제 ZIP: 모델·어댑터·프롬프트를 지정
.venv/bin/python tools/pack_zip.py --name NAME --out dist/NAME.zip \
    --model-dir 모델폴더 --adapter-dir 어댑터폴더 --prompt 프롬프트파일 [--config-json '{"batch_size": 12}'] [--link hard]

# 이미 만든 ZIP만 다시 점검 (다른 곳에서 만든 ZIP도 됩니다)
.venv/bin/python tools/pack_zip.py --check dist/NAME.zip [--allow-fake]

# v0 (운영사 공개 어댑터 + 우리 실행 코드): 포장 → 포장 점검 → 키트
bash tools/build_v0.sh --kit

# 키트만 직접 돌리기 (맥은 GPU 없이)
cd kit_local && KWATER_NO_GPU=1 KWATER_TIME_LIMIT=1800 ./run_local.sh ../dist/check_fake.zip
```

- 포장 도구의 종료 코드: 0은 모든 점검 통과, 1은 점검 실패나 포장 불가입니다. 실패하면 ZIP을 남기지 않습니다. 같은 이름으로 전에 만든 ZIP이 있어도 지웁니다. 틀린 ZIP을 실수로 올리는 일을 막으려는 것입니다.
- 점검에 실패하면 제출 폴더 `dist/NAME/`은 남습니다. 무엇이 들어갔는지 열어 볼 수 있습니다. 통과하면 폴더는 지우고 ZIP과 `dist/NAME.zip.report.json`만 남깁니다(`--keep-folder`를 주면 폴더도 남김).
- `report.json`에는 크기, sha256, 설정값, 코드 커밋, 항목별 CRC가 들어 있습니다. 실행 코드(`kw/rt`, `submission_template`)에 커밋 안 된 변경이 있으면 커밋 뒤에 `+dirty`가 붙고 화면에 `주의:` 줄이 나옵니다. 제출할 ZIP은 커밋한 뒤에 포장하세요. 올린 ZIP은 `tools/log_submission.py add`로 기록합니다.
- `--fake-model`은 `--allow-fake`와 함께 줘야 합니다. 가짜 모델이 든 ZIP을 실제 제출로 올리는 사고를 막는 장치라서 일부러 따로 받습니다.

## 2. 포장 도구가 하는 일

1. `tools/assemble_submission.py`로 제출 폴더를 만듭니다. `main.py`, `README.md`, `kw/rt/`, `kw_config.json`, `assets.json`, `laws.jsonl`, `requirements.lock`, `wheelhouse/`(운영사 베이스라인의 wheel 5개), 그리고 지정한 모델·어댑터·프롬프트가 들어갑니다.
2. 폴더를 점검합니다(3절). 9GB를 압축하기 전에 틀린 곳을 먼저 잡습니다.
3. 폴더 **안에서** 파일만 ZIP에 넣습니다. 폴더 이름이 앞에 붙지 않아 `main.py`가 ZIP 맨 위에 옵니다.
4. 만든 ZIP을 다시 열어 같은 점검을 ZIP 항목으로 한 번 더 하고, 모든 항목의 CRC를 읽어 확인한 뒤 sha256을 찍습니다.

같은 입력이면 바이트까지 같은 ZIP이 나옵니다. 항목은 경로 순으로 정렬하고, 압축하지 않고 그대로 담고(stored), 모든 항목의 시각을 2026-01-01 00:00:00, 권한을 0644로 고정합니다. 파일의 수정 시각이나 권한이 달라도 결과는 같습니다. 압축을 하지 않는 이유는 둘입니다. 가중치(bf16 safetensors)는 압축해도 거의 줄지 않고, zlib 버전에 따라 바이트가 달라질 여지를 없앨 수 있습니다. 가중치와 wheel을 뺀 나머지를 압축했을 때 아끼는 양은 v0에서 재 보니 23MB, 전체의 0.25%였습니다.

실측: 점검용 ZIP은 네 번(`b752190e…`), 9GB짜리 v0는 01:22와 01:43에 두 번(`c149097d…`) 만들어 매번 sha256이 같았습니다. 테스트는 서로 다른 폴더에서 두 번 포장해 바이트 전체를 비교합니다.

## 3. 포장 점검 항목

키트가 보는 것은 이 가운데 일부입니다: `main.py`·`assets.json`의 위치, 링크·중복·암호 항목, `assets.json` 규칙, lock의 `-`·주소 줄. 나머지는 키트를 통과하고도 서버에서 실패하거나 규정에 걸릴 수 있는 것들입니다.

| 점검 | 무엇을 보나 | 걸리면 서버에서 벌어질 일 |
|---|---|---|
| 구성 | `main.py`, `assets.json`, `README.md`가 ZIP 맨 위에 있는지. 폴더째 압축했는지, `__pycache__`·`.DS_Store`·`__MACOSX` 같은 흔적이 없는지 | 앞의 둘이 없으면 E01. `README.md`는 대회 규정이 요구 |
| 이름 | ZIP 안의 모든 경로 조각과 ZIP 파일 이름이 `[A-Za-z0-9_.-]`인지 (한글, 공백, 괄호 불가) | 규정: "파일명은 영문·숫자·_·-·. 만 사용". 압축 해제 도구에 따라 이름이 깨져 파일을 못 찾을 수도 있음 |
| 링크 | 일반 파일만 있는지 (심볼릭 링크·특수 파일 불가) | 키트가 E01로 거부 |
| 비밀값·개인 경로 | 글 파일과 safetensors 머리말에 토큰(`hf_`, `sk-`, `ghp_`, `AKIA` 등), 개인 키, 전자우편 주소, `/Users/…`, `/home/이름`, `/content/drive`, `C:\Users\…`가 없는지 | 실행은 되지만 토큰·개인정보가 제출물로 나감 |
| import | 들어간 모든 `.py`의 모든 import가 표준 라이브러리, 채점 이미지 패키지(키트 README 8절), `wheelhouse/`의 wheel, 들어간 모듈 중 하나로 풀리는지. wheel 안의 하위 모듈 경로와 제출물 안의 이름까지 확인 | `ImportError` → 모든 사진이 기본 줄로 나가 제출 한 번을 버림 |
| requirements.lock | 모든 줄이 정확히 `이름==버전 --hash=sha256:<소문자 16진수 64자>`인지. `-`로 시작하는 줄, 주소, 빈 줄, 주석, CRLF, 같은 패키지 두 번은 불가 | `-` 줄과 주소는 E01, 나머지는 설치 실패(E02) 가능 |
| wheelhouse | lock의 줄마다 sha256이 같은 wheel이 있는지, 이름·버전이 맞는지, 태그가 CPython 3.12·manylinux x86_64(glibc 2.39 이하)나 `py3-none-any`인지, lock에 없는 wheel이나 wheel이 아닌 파일이 없는지, 각 wheel이 요구하는 패키지가 기본 이미지나 lock에 그 버전 범위로 있는지 | E02 |
| assets.json | 키트의 명세 검사(`kit_local/kit/zipcheck.py`의 `manifest`)를 그대로 호출. 더해서 lock의 패키지가 `library` 항목에 `이름==버전`으로 적혀 있는지, 가중치가 있는데 `model` 항목이 없지는 않은지 | 앞은 E01, 뒤는 신고 누락(규정) |
| kw_config.json | 아는 항목과 형식만 있는지, `fake_model`이 비어 있는지(`--allow-fake` 없으면), 설정이 가리키는 모델·토크나이저·가중치 조각·어댑터·프롬프트·법령 파일이 ZIP에 있는지 | 모델을 못 올려 모든 사진이 기본 줄 |
| 크기 | ZIP이 20,000,000,000바이트 이하인지 | 규정 위반. 키트는 32GiB까지 통과시킴 |
| ZIP 항목 | 같은 경로 두 번, 암호, 경로 충돌이 없는지, 모든 항목이 CRC까지 맞게 읽히는지 | E01 또는 압축 해제 실패 |

설명이 필요한 것만 적습니다.

- **크기 20GB**: 규정에 단위가 없어 더 작은 쪽(10^9 기준)으로 잡았습니다. v0는 9.056GB로 상한의 45.3%입니다.
- **import 판정 순서**는 서버의 `sys.path`와 같습니다: 제출물 → 표준 라이브러리 → wheelhouse → 기본 이미지. 제출물 맨 위에 `json.py`처럼 표준 라이브러리나 패키지와 이름이 같은 모듈이 있으면 그것도 실패로 봅니다.
- **scikit-learn, pandas, scipy는 기본 이미지에 없습니다.** import하면 이 점검에서 걸립니다.
- **예외 두 줄**: `kw/rt/laws.py`와 `kw/rt/postprocess.py`의 `from kw import paths`는 개발용 명령(`--build-defaults` 등)에서만 타는 함수 안에 있어 허용 목록(`DEV_ONLY_IMPORTS`)에 올려 두었습니다. 같은 줄이 모듈 맨 위로 올라오면 실패합니다.
- **비밀값 점검의 범위**: 첫 8KB에 NUL 바이트가 있는 파일은 글 파일이 아니라고 보고 읽지 않습니다. wheel 속 글(관리자 전자우편 등)은 보지 않습니다. wheel은 sha256이 lock의 값과 같아야 통과하므로 lock에 적은 바로 그 파일(지금은 운영사가 준 5개)임이 보장됩니다. safetensors는 머리말(JSON)만 읽습니다.
- **어댑터의 `adapter_config.json`**: Colab에서 학습하면 `base_model_name_or_path`에 `/content/drive/…`가 남아 이 점검에 걸릴 수 있습니다. 그 값을 `base_model`로 바꾸고 다시 포장하면 됩니다. peft 0.17.1 소스에서 이 값은 `AutoPeftModel`, `get_peft_model`, 저장 경로에서만 읽고, 우리가 쓰는 `PeftModel.from_pretrained(모델, 폴더)`는 읽지 않습니다. 운영사 어댑터의 값은 `/root/sh/base_model`이고 점검 대상 경로가 아닙니다.
- **주의로만 알리는 것**: `time_budget_sec`가 0이 아니거나 `allow_cpu`가 켜져 있으면 실패는 아니고 `주의:` 줄이 나옵니다. 둘 다 시험용 항목입니다.

테스트(`tests/test_pack_zip.py`)는 깨끗한 제출 폴더의 사본에 위반을 하나씩 심고, 해당 점검이 실패하는지와 폴더·ZIP 양쪽에서 같은 판정이 나오는지 봅니다. 심는 위반은 한글 파일 이름, 토큰 5종, 전자우편, 개인 경로 5종, scikit-learn·pandas import, `README.md` 누락, `-`로 시작하는 lock 줄, 해시가 다른 wheel, 다른 플랫폼용 wheel 등 54가지입니다. 웹 주소의 `/home/`이나 `hf_hub_download` 같은 코드 이름은 걸리지 않는 것도 확인합니다.

## 4. 키트로 돌리기

```bash
cd kit_local && KWATER_NO_GPU=1 KWATER_TIME_LIMIT=1800 ./run_local.sh ../dist/NAME.zip
```

반드시 `kit_local/`에서 실행합니다(`00_원자료`의 원본 키트는 건드리지 않습니다). 화면에서 볼 것은 다섯 줄입니다.

| 단계 | 통과 표시 | 뜻 |
|---|---|---|
| `[1/4] ZIP 검사` | `seed=42 lock=1` | ZIP 구조와 `assets.json`이 규칙에 맞고, lock을 인식함 |
| `[2/4] 오프라인 설치` | `Successfully installed accelerate-1.10.1 huggingface-hub-0.36.0 peft-0.17.1 tokenizers-0.22.1 transformers-4.57.1` | 실제 채점 이미지 안에서 `--no-index --require-hashes`로 wheel 5개가 설치됨 |
| `[3/4] 실행` | `종료 코드 0, …` | `main.py`가 uid 10001, 읽기 전용 제출 폴더, 네트워크 없음 조건에서 끝까지 돎 |
| `[4/4] 출력 검사` | `유효 결과 10/10` | 예시 사진 10장 모두 형식이 맞는 줄 |
| 마지막 줄 | `RESULT SKIP …` (맥), `RESULT OK` (x86-64) | 맥에서는 SKIP이 정상 |

**맥에서는 `main.py`가 실패해도 마지막 줄이 `RESULT SKIP`입니다.** 키트의 결과 코드 판정(E03~E05)이 x86-64 분기에만 있기 때문입니다. `종료 코드 0`과 `유효 결과 10/10`을 직접 읽어야 합니다. `tools/build_v0.sh --kit`은 위 다섯 줄을 기록에서 찾아 하나라도 없으면 종료 코드 1로 끝납니다.

실측 (2026-11-28, M2 Pro, Docker Desktop의 amd64 에뮬레이션):

| ZIP | 크기 | 키트 전체 | 설치 | 실행 | 결과 |
|---|---|---|---|---|---|
| `dist/check_fake.zip` (가짜 모델 echo-v1h, import 점검 켬) | 20,244,864바이트 | 20~23초 (2회) | 13초 | 7초 | 네 단계 통과, `유효 결과 10/10`, 위험 6장 + 위험없음 4장 |
| `dist/v0_public_adapter.zip` | 9,055,631,147바이트 | 60~92초 (처음 실행은 약 140초, 3회) | 13~21초 | 4~9초 | 네 단계 통과, `유효 결과 10/10`, 10장 모두 기본 줄 |

- 점검용 ZIP의 실행 기록에는 채점 이미지에서 실제로 import된 버전이 찍힙니다: torch 2.11.0+cu128, transformers 4.57.1, peft 0.17.1, accelerate 1.10.1, tokenizers 0.22.1, huggingface_hub 0.36.0, 그리고 `transformers.Qwen3VLForConditionalGeneration ok`, `peft.PeftModel ok`. wheelhouse가 기본 이미지의 옛 버전(transformers 4.52.4 등)을 제대로 가린다는 뜻입니다.
- 9GB ZIP은 `[1/4]`에서 압축을 푸는 데 1~2분이 걸립니다. 압축 해제는 시간 상한에 들어가지 않습니다(키트는 그 뒤에 시간을 재기 시작합니다).
- 키트 기록: `dist/check_fake.kit.log`, `dist/v0_public_adapter.kit.log`. 결과 파일은 `kit_local/runs/run.XXXXXX/output/submission.jsonl`.
- 키트는 실행 폴더에 ZIP을 풀어 둡니다. v0면 8.4GB입니다. `build_v0.sh`는 끝나면 그 사본(`code/`, `venv/`)을 지우고 `output/`과 `run.log`만 남깁니다. 직접 돌렸다면 `kit_local/runs/`를 치워 주세요.
- **키트 출력을 파이프(`| tee`)로 받지 마세요.** 키트가 시간 상한만큼 자는 감시 프로세스를 남기는데, 이 프로세스가 출력을 붙잡고 있어 `RESULT` 줄이 나온 뒤에도 최대 30분 동안 끝나지 않은 것처럼 보입니다(실제로 겪었습니다). 터미널에서 그냥 실행하거나 파일로 받으면(`> 기록.log 2>&1`) 바로 끝납니다. `build_v0.sh`는 파일로 받습니다. 남은 감시 프로세스(`sleep 1800` 안팎)는 상한이 지나면 스스로 끝납니다.

## 5. 맥 키트가 확인하지 못하는 것

키트 README도 밝히듯 애플 실리콘에서는 ZIP 검사, 오프라인 설치, 출력 형식만 확인됩니다. 구체적으로는 이렇습니다.

| 항목 | 맥에서 | 실제 채점 | 대신 확인할 방법 |
|---|---|---|---|
| 보안 제한 | `sandbox_exec.py`(seccomp) 없이 실행 | UNIX 소켓 외 소켓 생성은 EACCES, io_uring 거부, 위반 감지 시 E07 | 실행 코드가 파이썬 안에서 소켓·이름 조회를 먼저 막습니다(`kw/rt/offline.py`, `tests/test_offline_audit.py`). seccomp 자체는 x86-64 리눅스에서만 |
| 시간 | 에뮬레이션이라 숫자에 의미가 없고, E04 판정도 하지 않음 | 설치 시작부터 저장까지 Public 30분, Private 60분 | L4에서 200장 실측 (7절) |
| GPU | CUDA 없음. 실제 모델은 올리지도 않음 | L4 24GB 1장 | L4에서 실측. GPU 메모리 부족(E05), 로드 시간, 생성 속도, 출력 내용 모두 여기서만 보임 |
| 자원 한도 | `--memory 56g`가 Docker VM 메모리(이 맥은 8GB)보다 커서 걸리지 않음. 출력 용량 검사도 건너뜀 | RAM 56GiB, 임시 공간 32GiB, 출력은 사진당 1MiB | L4 실측 때 함께 봄 |
| 결과 코드 | 항상 `SKIP` (E01, E02, E06만 판정) | OK, E01~E07 | 4절의 다섯 줄을 직접 확인 |
| ZIP 20GB | 키트는 32GiB까지 허용 | 20GB 이하 | 포장 점검의 크기 항목 |

맥 키트로 확실히 증명되는 것은 E01(ZIP 구조, `assets.json`, lock 형식), E02(실제 이미지에서 같은 pip 명령), 그리고 uid 10001·읽기 전용 제출 폴더·`HOME=TMPDIR=/scratch`·64MB `/tmp`·네트워크 없음 조건에서 `main.py`가 결과 파일 하나만 남기고 0으로 끝난다는 것, 출력 형식입니다.

## 6. wheel을 더 넣을 때

지금 ZIP에는 운영사 베이스라인의 wheel 5개만 들어갑니다. 모델을 바꾸면서 패키지가 더 필요해지면 이 순서로 합니다.

1. 채점 이미지용 wheel을 받습니다. **`--platform`을 세 개 다 줍니다.**

    ```bash
    uvx pip download --only-binary=:all: --no-deps \
        --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
        --python-version 3.12 -d wheels_extra 패키지==버전
    ```

    키트 README는 `manylinux_2_28_x86_64` 하나만 적어 두었는데, 그러면 pip이 더 낮은 manylinux 태그를 후보에 넣지 않아 `manylinux_2_17` 태그만 있는 wheel(tokenizers가 그렇습니다)을 찾지 못합니다(리서치 11, pip 26.3으로 확인). `--no-deps`를 빼면 의존 패키지도 함께 받아집니다. 그중 기본 이미지에 이미 있는 것(키트 README 8절)은 지웁니다. 이 저장소의 `.venv`에는 pip이 없어 `uvx pip`으로 적었습니다. pip이 있는 다른 파이썬이면 `python3 -m pip download …`도 같습니다. 이 명령은 이 문서를 쓰면서 다시 실행하지는 않았습니다.
2. 베이스라인 wheel 5개와 새 wheel을 한 폴더에 모읍니다(`--wheelhouse`는 폴더 하나를 통째로 넣습니다).
3. `submission_template/requirements.lock`에 새 wheel의 줄을 더합니다. 줄은 아래 명령으로 만듭니다(키트 README의 명령).

    ```bash
    python3 -c "import hashlib,pathlib;[print(p.name.split('-')[0]+'=='+p.name.split('-')[1],'--hash=sha256:'+hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(pathlib.Path('모은폴더').glob('*.whl'))]"
    ```

4. `submission_template/assets.json`의 `library` 항목 `revision`에 `이름==버전`을 더합니다(빠지면 포장 점검이 알려 줍니다).
5. `tools/pack_zip.py … --wheelhouse 모은폴더`로 포장합니다. wheelhouse 점검이 태그, 해시, 의존성을 봅니다.
6. 키트를 돌려 `[2/4]`의 `Successfully installed …`를 확인합니다. 설치가 실제 이미지에서 되는지는 이 단계만 증명합니다.

서버의 pip은 24.0이고 `--require-hashes`로 설치합니다. 이 모드에서는 어떤 wheel이 요구하는 패키지가 기본 이미지에 없으면 그것도 lock에 해시와 함께 있어야 합니다. 없으면 E02입니다. 포장 점검은 이 경우를 wheel의 `Requires-Dist`와 기본 이미지 버전을 대조해 미리 잡습니다.

## 7. v0 (공개 어댑터 + 우리 실행 코드)

`bash tools/build_v0.sh`가 만듭니다. 운영사의 기반 모델·어댑터·프롬프트를 수정 없이 넣고, 실행은 우리 코드(`kw/rt`)가 합니다. 답 형식은 베이스라인 그대로이고, 후처리가 베이스라인의 내부 코드 이름을 대회 코드로 바꿉니다. 설정은 `submission_template/kw_config.json` 기본값(배치 16, 생성 상한 900토큰, 출처 1개, 희귀 3종 제외)입니다.

| 항목 | 값 |
|---|---|
| 파일 | `dist/v0_public_adapter.zip` (55개 항목) |
| 크기 | 9,055,631,147바이트 (9.056GB, 상한의 45.3%) |
| sha256 | `c149097db8d688d4190700204c6d502571bbf5e7dee538ca7a981cce39b77a51` (2026-11-28 01:43 포장, 코드 `9c103a1932c3+dirty`: 커밋 안 된 `kw/rt` 변경 포함) |
| 포장 시간 | 22~33초 (하드 링크로 모아 디스크를 더 쓰지 않음) |
| 포장 점검 | 11개 항목 모두 통과 |
| 키트 | 네 단계 통과: `seed=42 lock=1`, wheel 5개 설치, 종료 코드 0, `유효 결과 10/10`, `RESULT SKIP` |
| 원본 | 포장 전후로 베이스라인 파일의 크기·수정 시각·권한이 같음(스크립트가 대조) |

`kw/rt`가 바뀌면 sha256도 바뀝니다. 올리기 직전에 `bash tools/build_v0.sh --kit`을 다시 돌려 그때의 값을 기록하세요.

맥 키트에는 CUDA가 없어서 실행 코드가 모델을 올리지 않고 10장 모두 "보이는 위험 없음" 줄로 저장했습니다(`생성기 없음: CUDA 없음`). 이것으로 확인된 것은 실제 ZIP의 구조, 9GB 압축 해제(4.97GB짜리 가중치 조각의 ZIP64 포함), 오프라인 설치, 그리고 모델을 못 쓸 때도 형식이 맞는 결과를 내고 0으로 끝나는 경로입니다.

**GPU 미검증**: 실제 모델이 L4에서 올라가 시간 안에 답을 내는지는 확인하지 못했습니다. Colab L4에서 아래를 돌려 확인합니다(경로는 `colab/` 스크립트의 기본값 기준. 코드 묶음은 `/content/kw`, 제공 데이터는 `/content`, `colab/setup_env.sh` 실행 후).

```bash
cd /content/kw && KW_RAW_DIR=/content KW_DIST=/content/dist PY=python3 bash tools/build_v0.sh
mkdir -p /content/v0 /content/v0_out /content/scratch && cd /content/v0 && unzip -q -o /content/dist/v0_public_adapter.zip
source /content/kw_env.sh
cd /content/v0 && HOME=/content/scratch TMPDIR=/content/scratch KWATER_SEED=42 PYTHONHASHSEED=42 \
    python3 main.py --input-dir /content/kw_data/val/bench200 --output-dir /content/v0_out 2>&1 | tee /content/v0_run.log
cd /content/kw && python3 -m kw.formatcheck --input-dir /content/kw_data/val/bench200 --output-dir /content/v0_out
```

통과 기준:

- 맥과 같은 커밋의 코드 묶음으로 만들었다면 ZIP의 sha256이 맥에서 만든 것과 같다(다르면 다른 바이트를 시험한 것).
- `v0_run.log`에 `생성기 준비: 실제 모델`이 있고, `실행 요약:`이 `ok 200`이며 `no_generator`·`failed`·`skipped_time`이 없다.
- 마지막 줄 `저장: submission.jsonl 200줄 · 전체 N초 / 예산 1380초`에서 N이 1380보다 작다. 서버의 설치 시간(맥 에뮬레이션에서 13~21초)을 더해도 1800초에 여유가 있어야 한다.
- `kw.formatcheck`가 `유효 결과 200/200`으로 끝난다(종료 코드 0).
- `nvidia-smi`로 본 GPU 메모리 최대가 20GiB 이하다.

Colab에서는 키트의 컨테이너·seccomp 조건을 흉내 내지 않습니다(리서치 판단 3절).

## 8. 채점 이미지에서 직접 확인한 값

2026-11-28에 키트 이미지(`ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d94…`) 안에서 `importlib.metadata`로 읽었습니다.

| 항목 | 값 | 쓰는 곳 |
|---|---|---|
| 파이썬 | 3.12.3 | wheel 태그와 `Requires-Python` 판정 |
| glibc | 2.39 (x86_64) | `manylinux_2_39` 이하 wheel만 허용 |
| pip | 24.0 | 6절의 설치 조건 |
| 설치된 배포판 | 61개 = 키트 README 8절의 59개 + pip, wheel | import 점검의 "기본 이미지 패키지" |

배포판 이름과 import 이름이 다른 것은 아래뿐이었고, 나머지는 이름의 `-`를 `_`로 바꾼 것과 같았습니다. 이 표가 `tools/pack_zip.py`의 `IMPORT_NAMES`입니다.

| 배포판 | import 이름 |
|---|---|
| pillow | `PIL` |
| pyyaml | `yaml`, `_yaml` |
| attrs | `attr`, `attrs` |
| protobuf | `google` |
| rpds-py | `rpds` |
| setuptools | `setuptools`, `pkg_resources`, `_distutils_hack` |
| sympy | `sympy`, `isympy` |
| torch | `torch`, `functorch`, `torchgen` |
| cuda-bindings, cuda-pathfinder | `cuda` |
| cuda-toolkit | 없음 |
| nvidia-* (15개) | `nvidia` |

다시 확인하는 명령:

```bash
docker run --rm --platform linux/amd64 --entrypoint "" --network none \
    ghcr.io/jiwoochris/kwater-runtime@sha256:2e924d941c41876e9eb1de79a1af7eaf796aacb1210fb86f6ff3345cc7c58d64 \
    python -I -c "import importlib.metadata as m, platform, sys; print(sys.version, platform.libc_ver()); [print(d.metadata['Name'], d.version) for d in m.distributions()]"
```

## 9. 알아 둘 점

- **하드 링크**: `--link hard`는 모델 파일을 복사하지 않고 링크로 모읍니다. 원본과 같은 파일을 가리키므로 제출 폴더의 파일을 고치면 원본이 바뀝니다. 포장 도구는 폴더를 읽기만 하고, 통과하면 폴더를 지웁니다(링크만 사라지고 원본은 남습니다). `--keep-folder`로 남긴 폴더의 모델 파일은 고치지 마세요. 다른 디스크면 자동으로 복사합니다.
- **산출물 위치**: `dist/`는 git이 추적하지 않습니다. ZIP, `report.json`, 키트 기록이 여기에 쌓입니다.
- **가짜 모델 ZIP은 제출하지 않습니다.** `check_fake.zip`은 설치와 import 확인용입니다. `--check`를 `--allow-fake` 없이 돌리면 실패로 나오는 것이 정상입니다.
- **키트 실행 중 "막은 네트워크 호출 1건"**: 점검용 ZIP의 기록에 한 건이 보입니다. urllib3가 import될 때 IPv6 지원을 알아보려고 소켓을 만드는 것을 실행 코드가 파이썬 안에서 막은 것으로, `kw/rt/offline.py`에 정상이라고 적혀 있습니다. v0 실행에서는 CUDA 확인에서 멈춰 0건이었습니다.
- **이 문서의 숫자**는 2026-11-28 새벽의 작업 트리 기준입니다. `kw/rt`가 바뀌면 항목 수와 sha256이 달라집니다.
