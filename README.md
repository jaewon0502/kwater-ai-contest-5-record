# K-water 대회 코드

실행은 전부 이 폴더에서 한다. 인터페이스는 `docs/CONTRACTS.md`, 범위는 `nano-scope.md`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

제공 데이터(사진·라벨·가중치)는 이 저장소에 넣지 않는다. `data/`, `models/`, `dist/`는 git에서 제외돼 있다.

## 명령 한 줄

다시 만들 수 있는 단계마다 `make` 목표가 하나씩 있다. `make help` 가 목록을 보여 준다.

| 하려는 일 | 명령 | 끝나면 |
|---|---|---|
| 기본 테스트 | `make test` | `tests/` 에서 `slow` 표시가 없는 652개가 통과. 3~4분 |
| 전체 테스트 | `make test-all` | `slow` 표시 11개(초소형 모델 학습과 이어 달리기, 어댑터 병합, 사진 1,045장 재생성)까지 663개. 7분쯤 |
| 분할 다시 만들기 | `make splits` | `splits/groups_v1.csv`, `folds_v1_k5_seed42.json`, `folds_v1_k3_seed42.json`. 커밋된 파일과 한 바이트라도 다르면 멈춘다 |
| 검증 입력 다시 만들기 | `make evalinput` | `data/val/` 에 fold0~4, all, bench200 (사진 1,045장, 약 1분) |
| 학습용 변환 데이터 | `make convert` | `data/train_fmt/v1`(1,044행)과 `v1/all11`(1,045행), 그리고 형식·프롬프트 조합 `c6_v1`, `c6_v1c`, `v1h_v1`, `v1h_v1c`(각 1,044행). 실험 B 는 `v1h_v1c` 를 쓴다 |
| 만들어 둔 데이터 대조 | `make verify-data` | 그룹이 fold 를 넘지 않음, `data/val` 이 원본과 같음, fold별 정답 파일이 키트에서 209/209, 변환 폴더 다섯 개가 지금 코드의 결과와 같은 바이트. 아무것도 고치지 않는다 |
| 채점기 자기 점검 | `make selfscore` | 정답을 정답으로 채점한 네 점수가 모두 70.0000 |
| 모듈 사이 점검 한 번에 | `make crosscheck` | 아래 여섯 줄(`roundtrip`, `e2e-fake`, `infer-tiny`, `audit`, `pack-check`, `expa`)이 차례로 통과. Docker 는 쓰지 않는다. 5분쯤 |
| 변환 → 후처리 왕복 | `make roundtrip` | Y/N 머리줄 형식(v1h) 정답 1,044행을 후처리에 넣으면 라벨과 같은 줄이 나온다. 희귀 코드를 켠 11줄 형식 1,045행도 같이 본다 |
| 가짜 모델로 200장 실행 | `make e2e-fake` | 가짜 모델을 넣은 제출 폴더를 bench200 에 서버처럼 돌려 종료 코드 0, `유효 결과 200/200`, 걸린 시간, 채점 결과가 찍힌다. 가짜 답이라 점수 자체에는 뜻이 없다 |
| 초소형 모델 추론 | `make infer-tiny` | 실제 로더와 생성 경로(`kw.infer_val`)가 키트 예시 10장에서 `유효 결과 10/10`. CPU 로 10초쯤 |
| 오프라인 감사 | `make audit` | 제출물 실행 중 네트워크 0건, 프로세스 실행 0건, 허용 밖 쓰기와 폴더 나열 0건 |
| 점검용 ZIP 포장 | `make pack-check` | `dist/check_fake.zip`(가짜 모델, 20MB)이 포장 점검 11개 항목을 통과하고, 한 번 더 포장한 것과 바이트가 같다 |
| 점검용 ZIP 을 키트로 | `make kit-check` | Docker 키트에서 ZIP 검사, 오프라인 설치, 실행, `유효 결과 10/10`. Docker Desktop 이 켜져 있어야 한다. 30초쯤 |
| v0 ZIP | `make v0` | `dist/v0_public_adapter.zip`(공개 어댑터 + 우리 실행 코드, 약 9GB)이 포장 점검 통과. `make v0-kit` 은 키트까지 돌린다 |
| 실험 A 다시 계산 | `make expa` | 캐시된 임베딩에서 `data/expa/main` 과 표를 다시 만들고, 기준 점수(major8 44.61 / S·stage 32.02)가 `docs/실험A_결과.md` 와 같은지 본다. 약 3분 |
| 임베딩 다시 뽑기 | `make expa-embed ENCODER=이름` | `data/emb/` 에 그 인코더의 1,045장 특징. Qwen 타워는 CPU 로 19분, 나머지는 3~8분 |
| D1 실측 예행연습 | `make bench-dryrun` | 가짜 베이스라인과 시험용 사진 40장으로 하네스가 끝까지 돌고 `D1_BASELINE_EXIT 0` |
| Colab 코드 묶음 | `make code-bundle` | `dist/kwater_code_<커밋>.tar.gz` 와 `dist/kw_code.zip`. 커밋 안 된 변경이 있으면 멈춘다 |

`make` 없이 자주 쓰는 명령:

| 하려는 일 | 명령 |
|---|---|
| 예측 채점 | `.venv/bin/python -m kw.scoring --pred OUT/submission.jsonl --truth data/val/fold0/truth.jsonl --idmap data/val/idmap.csv` |
| 제출 전 형식 점검 | `.venv/bin/python -m kw.formatcheck --input-dir IN --output-dir OUT` (종료 코드 0 일 때만 제출) |
| 모델 원출력 후처리 | `.venv/bin/python -m kw.rt.postprocess --input-dir IN --raw raw.jsonl --output-dir OUT --laws ../00_원자료/data/kwater-baseline/assets/laws.jsonl` |
| 실험 B 학습 파일만 | `.venv/bin/python -m kw.convert build --format v1h --prompt v1c` (`data/train_fmt/v1h_v1c/`) |
| 제출 ZIP 포장 (실제 모델) | `.venv/bin/python tools/pack_zip.py --name NAME --out dist/NAME.zip --model-dir 모델폴더 --adapter-dir 어댑터폴더 --prompt 프롬프트파일` |
| 만든 ZIP 다시 점검 | `.venv/bin/python tools/pack_zip.py --check dist/NAME.zip` |
| ZIP 하나를 키트로 | `bash tools/kit_check.sh dist/NAME.zip` (통과 표시 다섯 줄을 기록에서 확인하고, 하나라도 없으면 종료 코드 1) |
| 제출 폴더만 조립 (가짜 모델) | `.venv/bin/python tools/assemble_submission.py --out DIR --fake-model echo-v1h` |
| 조립한 폴더 실행 | `cd DIR && python main.py --input-dir IN --output-dir OUT` |
| 올린 제출 기록 | `.venv/bin/python tools/log_submission.py add --name S1_v0 --zip dist/NAME.zip --mode normal --variant "설명"` |

- `.venv/bin/python -m pytest` 와 `make test` 는 같은 테스트를 돈다. `pytest.ini` 가 `slow` 표시를 기본으로 빼므로, 그 표시가 붙은 테스트를 파일 하나만 돌릴 때도 `-m "slow or not slow"` 를 줘야 한다. 예: `.venv/bin/python -m pytest tests/test_train_resume.py -m "slow or not slow"`.
- `make splits` 는 `data/work/splits/` 의 특징 캐시를 쓴다. 캐시가 없으면 `models/dinov2-small` 로 다시 뽑느라 오래 걸린다.
- `make expa` 는 `data/emb/` 캐시가 있어야 돈다. 실험 기록(`experiments/log.jsonl`)에는 줄을 남기지 않는다. 기록을 남기는 실행은 `.venv/bin/python -m kw.expa.run` 이다.
- `data/` 를 다른 곳에 둘 때는 `KW_DATA_DIR=/경로 make verify-data` 처럼 환경 변수를 준다(`kw/paths.py` 와 같은 규칙).
- 제출할 ZIP 은 커밋한 뒤에 포장한다. 실행 코드에 커밋 안 된 변경이 있으면 포장 기록(`dist/NAME.zip.report.json`)의 커밋 뒤에 `+dirty` 가 붙는다.

## 문서

| 문서 | 내용 |
|---|---|
| `docs/CONTRACTS.md` | 모듈 사이 인터페이스와 변경 기록 |
| `docs/분할기준.md`, `docs/검증입력_만들기.md` | 그룹·fold 분할, 평가 형식 검증 입력 |
| `docs/형식_v1h.md`, `docs/other_정의_근거.md` | Y/N 머리줄 정답 형식과 프롬프트, `other` 코드 정의의 근거 |
| `docs/D1_베이스라인_실측.md`, `docs/실험B_실행.md`, `docs/격자분포.md` | Colab L4 에서 돌리는 절차와 통과 기준 |
| `docs/실험A_결과.md` | 고정 인코더 임베딩 + 선형 분류기 결과 |
| `docs/ZIP_포장과_키트점검.md` | 제출 ZIP 포장, 포장 점검 항목, 키트 실행, v0 |
