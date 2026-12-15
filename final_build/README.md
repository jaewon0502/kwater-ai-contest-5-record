# 최종 ZIP 조립 스크립트

12/11~12/13에 제출 ZIP을 만들 때 쓴 스크립트를 그대로 옮겼습니다. 폴더 이름은 조립한 날짜입니다.

| 파일 | 만든 판 |
|---|---|
| `tickets_1212/build_m2_soup1_hlre4_t95_cl7.py` | **최종 제출물** `kwater_27b_M2_soup1_hlre4_c65_t95_cl7.zip` (Public 80.42 / Private 81.93) |
| `tickets_1211/build_m2_cascade.py` | 2-멤버 캐스케이드 첫 판 |
| `tickets_1212/build_m2_n5042_hlre4_cl4.py` | 같은 날 만든 다른 판 |
| `tickets_1213/*.py` | 마지막 날 시도한 3-시드 soup, soup6 등 |

스크립트는 맥의 절대 경로와, 저장소에 없는 학습 산출물(어댑터, soup, OOF 출력)을 읽습니다. 그래서 그대로 돌릴 수는 없고, 어떤 순서와 검사로 ZIP을 만들었는지 보는 기록용입니다. 조립에 쓰는 모듈은 `big-p10` 갈래의 `big/`와 `tools/`에 있습니다.
