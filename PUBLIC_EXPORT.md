# 공개본 안내 (big-p10)

- 출처: 비공개 개발 저장소의 `big-p10` 갈래, 커밋 `ea2de0f` (2026-12-06). 2026-12-15에 한 커밋짜리 스냅샷으로 옮겼습니다.
- 최종 제출물 `kwater_27b_M2_soup1_hlre4_c65_t95_cl7.zip`의 `main.py`, `big/`, `kw/`는 이 갈래의 `big/main.py`, `big/`, `kw/`와 바이트 단위로 같습니다(2026-12-15 비교). 예외는 아래 표의 `kw/rt/prediction.schema.json` 하나입니다.
- 시작은 `README.md`, `docs/CONTRACTS.md`, `big/README27_j.md`입니다.

## 공개본에서 뺀 것

| 경로 | 뺀 이유 |
|---|---|
| `kit_local/` | 운영사가 준 로컬 점검 키트 사본 |
| `kw/rt/prediction.schema.json` | 점검 키트의 출력 스키마 사본 |
| `submission_template/requirements.lock` | 운영사 베이스라인의 파일 사본 |
| `tests/fixtures/fake_baseline/` | 시험용으로 고친 베이스라인 코드 사본 |
| `docs/other_정의_근거.md` | 학습 라벨 문장을 인용 |
| `docs/실험A_결과.md` | 학습 사진 ID별 정답 코드를 나열 |
| `docs/분할기준.md` | 묶음별 정답 코드 수와 희귀 코드 사진 ID를 적음 |

대회 규정은 제공 데이터(사진·라벨·베이스라인·점검 키트)를 GitHub 등에 올리지 말라고 정합니다. 데이터 폴더(`data/`), 모델(`models/`), 산출물(`dist/`)은 원래 저장소에도 넣지 않았습니다.

## 다시 돌리려면

- 대회 페이지에서 받은 점검 키트를 `kit_local/`에 풀고, `kit/prediction.schema.json`을 `kw/rt/`에 복사합니다.
- 베이스라인의 `requirements.lock`을 `submission_template/`에 복사합니다.
- `tests/fixtures/fake_baseline/`를 쓰는 시험과 점검 키트를 부르는 시험은 위 파일 없이는 실패합니다.
