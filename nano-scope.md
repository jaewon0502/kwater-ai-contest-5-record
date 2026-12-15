# nano-scope: K-water 대회 코드 (06_코드)

- target: 제5회 K-water AI 경진대회 제출물과 그 검증 도구. Colab이 연결되면 실행계획 D1~D3 실험을 추가 설계 없이 돌릴 수 있는 상태.
- smallest-runnable: `.venv/bin/python -m pytest` 가 통과하고, 가짜 모델을 넣은 점검용 ZIP이 `kit_local/run_local.sh` 에서 "유효 결과 10/10"을 낸다.
- verify-command: `.venv/bin/python -m pytest -q`
- out-of-scope:
  - 대회 제출과 최종본 지정 (본인이 한다)
  - D4 이후 작업: 분류 → 문장 생성 2단계 구조, LLM 탐색용 문장 변형
  - 외부 데이터·생성 데이터를 학습에 쓰는 일 (12/6 신고가 필요해 본인 결정)
  - 추론 서버 방식(vLLM 등), 9B를 넘는 모델, 여러 VLM 앙상블
  - 결과보고서 작성
