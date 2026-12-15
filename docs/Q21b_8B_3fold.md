# Q21b: 8B 3 fold, 융합, 강제 판정 (분류 갈래 1번, 11/29)

후보는 돌리기 전에 정했다: 8B 어댑터(에폭 3) + 코드별 로그오즈 융합(화재·화학·감전은 B만) + fold 밖에서 고른 A 가중치와 임계값(foldmean) + 사진당 최대 3개 + 배치 4·묶기 4(11/29 계획 세션: 배치 8·묶기 8 은 21.18GiB 로 여유가 얇음). 다른 변형은 기록만 한다.

## 런타임 두 번 (계획 세션 규칙: 런타임 하나에 6시간 이하, Colab은 한 번에 하나)

시작 전: Colab 리소스 화면 활성 세션 0개 확인 → expB 노트북 셀 1~4(셀 2의 Drive 계정 팝업은 본인이 누름) → 스크래치 셀:

```python
import os
os.environ.update(AP_JOBS="session:q21b_f1,session:q21b_f2,session:q21c_forced", AP_MAX_HOURS="5.5")   # 1번
# os.environ.update(AP_JOBS="session:q21b_all,session:q21c_bench,rehearse:q21cl2", AP_MAX_HOURS="5")  # 2번
exec(open('/content/kw/colab/autopilot.py').read())
```

| 작업 | 하는 일 | 어림 |
|---|---|---|
| q21b_f1 | Drive 공간(6GB 미만이면 중단), bitsandbytes, 8B 내려받기·확인, 8B 특징(1,045장 float32 + bf16), fold 1 학습, fold 1 머리줄 검증 | 1.9시간 |
| q21b_f2 | fold 2 학습과 검증 | 1.6시간 |
| q21c_forced | Drive `expB/configs/q21c.json`을 최대 90분 기다린 뒤 fold 0·1·2 머리줄 강제(제출 조건: 배치 4·묶기 4) | 0.6시간 |
| q21b_all | 전체 데이터 학습 198스텝 | 2.1시간 |
| q21c_bench | 전체 어댑터 + 최종 임계값으로 bench200 전체 생성, 배치 4·묶기 4 와 배치 8·묶기 8 의 시간·최대 메모리 | 0.4시간 |
| rehearse:q21cl2 | 제출 폴더 조립(8B, 융합, 배치 4·묶기 4, caselib2) 후 main.py: kit10, bench200 두 번(같은 출력인지), 실행별 최대 메모리 | 1.1시간 |

## 맥에서 할 일 (q21b_f2 가 끝나기 전에 특징을, 끝나면 바로 선택을)

1. Drive에서 받아 놓는다: `expB/sessions/q21b_f1/emb/qwen3vl8b-tower@0c351dd0__px393216-fast/val/` → `data/emb/qwen3vl8b-tower@0c351dd0__px393216-fast/val/`, `expB/runs/expB_v1h_v1c_f{1,2}_q21a8b/val_e3_hdr47/` → `data/expb/runs/` 같은 자리.
2. `.venv/bin/python tools/q21b_judge.py select --write-config` → `data/expb/q21b_judge/` (select.json, probe_a8b_f{0,1,2,all}.npz, q21c.json).
3. Drive 올리기 순서: 프로브 넷을 `expB/configs/q21c/`(id 1X0CoUcB3q12p4H7wVXw8eNvjU1eCzi_N)에, 그다음 `q21c.json`을 `expB/configs/`(id 1LP_dKATo9qpR7OAEJhOBmQ_MKsq28JAH)에. 세션은 설정을 본 뒤 20초 기다렸다가 프로브를 sha256으로 확인한다.
4. 강제 실행 기록을 받아 `tools/q21b_judge.py forced` → v1b 강제(44.63), v1c 강제(46.04)와 짝 비교, 코드별 표.
5. 2번 런타임 전에: `tools/q21b_judge.py files --adapter-sha any` → submission_q21/assets.json·README, colab/v1/q21cl2.json. 커밋하고 코드 묶음을 다시 올린다(리허설이 묶음의 q21cl2.json 을 읽는다).
6. ZIP(맥): 8B 가중치 models/Qwen3-VL-8B-Instruct, Drive 의 전체 어댑터 epoch-3.tar(sha256 은 리허설 adapter_sha256.txt 와 같아야 함), probe_a8b_all.npz, caselib_v2.json 으로 tools/pack_zip.py → tools/kit_check.sh.

도구 점검: `tools/q21b_judge.py check4b`가 4B 입력으로 ABc 45.57, B+임계값 43.76, Q16 임계값을 그대로 낸다.
