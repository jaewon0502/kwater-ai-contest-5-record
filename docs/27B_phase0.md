# 27B Phase 0: 안전 기준판, 짝 판, 임베딩 8비트, 어댑터 전환

작성 2026-11-30, 큰 모델 갈래(브랜치 `big-exl3`). 지시문은 `03_계획/세션_프롬프트_20261130/1_큰모델_안전판_런타임.md`, 전제는 `03_계획/지금_할_일.md`의 "11/30 17:56 전면 재조정" 절입니다. 이 문서는 돌리기 전에 판정 기준, 예상 시간, 예상 비용을 적어 둔 것입니다. **GPU 실행은 아직 하나도 하지 않았습니다.** 유료 실행(HF 또는 Colab)은 본인이 큰 모델 세션에서 직접 답한 뒤에만 시작합니다.

공통 관문(본인 지정): L4 200장을 설치부터 끝까지 22분(1,320초) 이내(디스크 첫 읽기 포함), 최대 21.0GiB(21,504MiB) 이하, 두 번 돈 출력이 바이트까지 같음, `new_records=0`.

## 0-1. 안전 기준판 `kwater_27b_v2_det.zip`

**담는 것.** 모델(turboderp 4.00bpw, 113cf7ab), 어댑터(전체 학습 에폭 3), 임계값(`dist/oof27/thresholds.json`), 사례집(caselib2)은 `kwater_27b_v1`과 같습니다. 바뀐 것은 셋입니다.
- 결정성 고정: 커널 선택 파일 `dist/det27/out/tune_P1.bin`(sha256 79d8b851…), `hgemm_f16acc` "0"(3f7b950, a56a9b9, 96446e3)
- 큐 수정: a56a9b9, 4f268b4
- 고친 문서: README27·assets(bfed7bc, 77b23cd, 2f82afe, 994c511)

**리허설에 더한 측정**(이번 커밋, `big/sandbox_final27.sh`와 `big/hf_sandbox_final27.sh`)
- 디스크 첫 읽기: 첫 엄격 실행 직전에 제출 폴더 전체를 페이지 캐시에서 비웁니다(`big/page_cache27.py`: `os.sync()` 뒤 파일마다 `posix_fadvise(DONTNEED)`, 루트 불필요). 비워졌는지는 `mincore`로 확인해 `cache_evicted.json`에 남깁니다(읽지 못한 파일이 하나라도 있으면 비워진 것으로 치지 않음). 이미지의 site-packages(torch, CUDA 라이브러리), `/usr/local/cuda`, 데우기가 읽은 사진도 되는 데까지 비웁니다(`cache_evicted_image.json`). 이어서 venv를 휠 폴더에서 다시 설치하고 바로 strict1을 돌립니다. "설치 + strict1"이 관문의 끝에서 끝까지 시간입니다. 제출 폴더가 실제로 비워졌을 때만 이 값을 첫 읽기로 봅니다(`phase0.json`의 `first_read.measured`). 샌드박스의 `/work`가 메모리 기반(tmpfs)이면 비워지지 않습니다. 그때 DONE 줄은 `warm_e2e`라고 적고, 관문은 잰 것이 아닙니다. 운영사 서버는 이미지 층을 미리 읽어 두었을 수 있어, 이 값이 실제보다 느릴 수도 빠를 수도 있습니다.
- 300장: bench200에 그 밖의 제공 사진 100장(k5 fold 폴더에서 시드 42로 고름)을 더해 엄격 조건으로 한 번 돌립니다(Private 크기, 한도 60분). 맥에서 만드는 과정을 확인했습니다(300장, 중복 없음, 앞 200장이 bench200 순서, 125MB). 사진은 이 비공개 샌드박스에만 가고 `kill`과 함께 지워집니다.
- `phase0.json`이 관문을 한 곳에 모읍니다(첫 읽기 끝에서 끝까지 초와 잰 것인지, 최대 MiB, 결정성, 엄격 실행의 빌드, 300장의 초·빌드·새 조율 기록).

**명령**(본인 승인 뒤)
```bash
KW_FINAL_TAG=v2det KW_FINAL_ADAPTER=dist/big27_all/out/adapter_e3_bf16.tar KW_FINAL_THRESHOLDS=dist/oof27/thresholds.json \
  KW_FINAL_TCACHE=dist/l4_oof/out/tcache_l4.tar big/hf_sandbox_final27.sh up
KW_FINAL_TAG=v2det big/hf_sandbox_final27.sh loop      # DONE이면 받아 오고 샌드박스를 지움
```

**판정 기준(미리 적음)**
- 통과: `phase0.json`의 `pass`가 참일 때입니다. 조건은 다섯입니다. 제출 폴더가 실제로 비워짐(`first_read.measured`), 그 상태의 끝에서 끝까지 1,320초 이하, 두 엄격 실행의 최대 21,504MiB 이하, `determinism.json` pass(바이트 일치, 머리줄·글 차이 0, 두 실행 모두 새 조율 기록 0), 두 엄격 실행의 새 Triton 빌드 0. 비워지지 않았으면 다른 조건이 다 맞아도 통과가 아니고, 첫 읽기는 재지 못한 것으로 알립니다.
- 300장은 관문이 아니라 기록입니다. 두 엄격 실행 뒤라 디스크를 이미 읽은 상태입니다. 그래서 `p300.run_sec`에 첫 읽기 몫(strict1과 strict2의 차이)을 더한 값이 2,400초(한도의 2/3)를 넘으면 위험으로 알립니다. 새 빌드나 새 조율 기록이 있어도 알립니다(처음 보는 사진 100장의 Private 경우).
- 통과하면: README의 두 자리(F1 캐시, F2 두 번 실행)를 `triton_tar_report`와 `determinism.json`으로 채워 커밋합니다. 그다음 리허설의 `triton_cache.tar`로 맥에서 ZIP을 만듭니다(`assemble27 --tune-cache dist/det27/out/tune_P1.bin --triton-cache-tar dist/final27_v2det/out/triton_cache.tar --zip …`). 경로, 크기, sha256을 계획 세션에 알립니다. 제출은 본인이 합니다.

**시간·비용(추정).** 첫 ZIP의 최종 리허설(같은 단계)이 실행 43분이었고(11/29 23:42~00:25), l4x1은 시간당 약 0.80달러입니다. 이번에는 올리기(300장 포함 약 5분), 다시 설치(약 10초), 첫 읽기(+1~2분), 300장(약 15~17분)이 더해집니다. 합계 약 65~70분, **약 0.9~1.0달러**입니다. HF 잔액은 약 3.3달러입니다.

## 0-2. 분해용 `kwater_27b_v2_min_text.zip`과 `normal` 판

- **같은 실행, 다른 후처리.** 문장 모드는 생성이 끝난 줄을 고쳐 쓰는 후처리이고, 상태·코드·위험성 수준은 건드리지 않습니다(`kw/rt/textmode.py`). 세 판은 kw_config의 `text_mode`만 다르고 모델 생성과 시간은 같습니다. 그래서 따로 리허설할 필요가 없습니다.
- **조립.** `big/assemble27.py --text-mode min_text|normal`. 사례집은 싣지 않고, README 맨 위에 그 판의 문장 모드를 밝히는 안내를 넣으며, assets의 사례집 해시 줄은 "caselib2 판 제출물의 caselib.json, 이 판에는 싣지 않음"으로 바꿉니다(그 파일이 없는데 해시 줄이 있으면 `check_shipped_hashes`가 거부합니다). 맥에서 리허설 전 폴더 셋을 조립해 확인했습니다(`dist/v2pre/`). 해시 대조는 caselib2 8개, 변형 7개가 맞았고, `pack_zip` 내용 점검은 이미 알려진 peft 지연 import 하나 외에 문제가 없었습니다. 크기는 17.33GB입니다.
- **맥에서 대조.** `big/render_modes27.py`가 GPU 실행 하나의 raw 기록에서 실행기 함수(`finalize` → 문장 모드 → `write_submission`)로 세 판의 줄을 다시 만듭니다. 첫 ZIP 리허설의 raw로 확인한 결과는 이렇습니다.
  - 다시 만든 caselib2 파일이 실제 리허설 출력과 **바이트까지 같았습니다**.
  - 세 모드의 분류 부분(상태·코드·위험성 수준)은 200줄 모두 같았습니다.
  - caselib2와 normal은 판단 근거·위험없음 문장까지 같았습니다.
  - min_text는 설계대로 글만 다릅니다.

  0-1 리허설 뒤에 같은 명령을 v2_det의 raw로 다시 돌립니다.
  ```bash
  python -m big.render_modes27 --root <v2_det 폴더> --raw dist/final27_v2det/out/raw_strict1.jsonl \
    --ids-from dist/final27_v2det/out/submission_strict1.jsonl --out dist/v2_render \
    --expect caselib2=dist/final27_v2det/out/submission_strict1.jsonl
  ```
- **지시문과 다른 점 하나.** 지시문은 세 판의 "분류 줄(코드, 위험성 수준, 판단 근거, 위험없음 문장)"이 같아야 한다고 적었습니다. 이 넷이 모두 같은 것은 caselib2와 normal 사이뿐입니다. min_text는 판단 근거·예방수칙·위험없음 문장을 모두 "."으로 바꾸고 출처를 빼는 모드라, 코드와 위험성 수준만 같습니다. 그래서 v2_det − v2_min_text의 Public 차이는 판단 근거·예방수칙·출처·위험없음 문장을 합친 문장 점수입니다. 지시문이 바라는 "27B의 실제 문장 점수"가 바로 이것입니다.
- **normal 판의 뜻.** 첫 ZIP 리허설 200장에서 모델은 출처(references)를 한 번도 쓰지 않았습니다. normal 판의 출처는 실행기의 위험 유형별 기본 조문이고, 예방수칙은 모델 문장(없으면 기본 문장)입니다. 그래서 caselib2 대 normal은 "사례집 예방수칙·조문" 대 "모델 예방수칙 + 기본 조문"의 비교입니다. 변형 README와 assets도 이렇게 적었습니다.
- **ZIP.** 0-1이 끝나면 같은 리허설 산출물로 셋을 만듭니다. 낼지, 언제 낼지는 본인이 정합니다(짝 제출).

## 0-3. 임베딩 8비트(`-eb 8`)

**사실 확인(ExLlamaV3 1.6.7 소스, 실행하지 않음)**
- `util/recompile.py`는 1.6.7 소스 트리에 있고 휠에는 없습니다. 휠로 설치한 `exllamav3` 패키지로 돌릴 수 있습니다(스크립트가 저장소 폴더를 `sys.path` 뒤에 붙입니다, 2행).
- 문서는 "기존 EXL3 모델의 임베딩 표를 `util/recompile.py --embed_bits`로 줄일 수 있다"고 적습니다(`doc/convert.md` 26행).
- 동작(`util/recompile.py` 22-76):
  - 모델 폴더를 1.6.7의 Config·Model로 읽습니다. 지금 실행기가 1.4.2 판을 그대로 읽는 것과 같은 클래스입니다.
  - 임베딩 표만 GPU에서 trellis로 줄입니다(`quantize_embedding`, `conversion/ngram.py` 115-145).
  - 언어 모델의 나머지 텐서와 시각 부분은 그대로 옮겨 다시 묶습니다. **MTP 텐서 39개(0.21GB)는 빠집니다.** `compile_model`을 MTP 없이 부르기 때문입니다(`util/recompile.py` 76, `compile.py` 44-49, 82-83, `model/model.py` 913-915). config.json에는 MTP 설정이 남지만, 실행기는 MTP를 읽지 않아 상관없습니다(`big/exl3gen.py` 484-495).
  - 그래서 1.4.2로 만든 지금 판에도 될 것으로 봅니다(추정). GPU가 한 번 필요합니다.
- 걸리는 것 셋:
  - config.json의 `quantization_config`는 원래 것을 바탕으로 합니다(`compile.py` 218-229). version(1.4.2)·보정·out_scales·코드북·mtp_bits는 남고, bits는 recompile이 다시 센 선형층 비트(약 4.02, 일반 fp16인 in_proj_a/b까지 세서)로, head_bits는 6으로 바뀝니다. quantization_config.json은 새로 씁니다. 임베딩 비트는 config에 적히지 않고 텐서 목록(trellis·signs)에만 남습니다. `big/check_exl3_out27.py`는 bits 4.0과 MTP를 기대하므로, 채택하면 그 점검도 손봐야 합니다.
  - 지금 판의 다른 층은 줄이지 않은 표에 맞춰 보정된 상태입니다. 새로 변환할 때 `-eb 8`을 주면 뒤 층이 줄인 표에 맞춰 보정됩니다(`doc/convert.md` 26행).
  - 모든 P(Y)가 조금씩 움직입니다. 채택하면 임계값 3 fold, assets, 리허설을 모두 다시 해야 합니다.
- 실행 때(`modules/embedding.py` 14-20, 98-122): 줄인 표는 시스템 메모리에 두고, 단계마다 필요한 줄만 GPU로 옮겨 풉니다(`ext.ngram_dequant`). GPU 메모리는 거의 늘지 않습니다(signs만 GPU에 올라감). ZIP은 약 1.47GB 줄어듭니다. 표가 2.54GB에서 1.28GB로 줄고(행마다 129단어 × 20묶음 × 2바이트), MTP 0.21GB가 빠지기 때문입니다. ZIP은 압축하지 않고 담으므로 줄어든 바이트가 그대로 ZIP에서 줄어듭니다.
- 대안: 합친 판을 새로 변환할 때 `-eb 8`을 줍니다(`docs/27B_합친판_양자화.md`). 변환 한 번이 A100급 1~2시간이고, 합친 판 전체가 바뀝니다.

**재는 법(미리 적음, 11/30 계획 세션과 정리).** GPU에서는 E8 하나만 잽니다.
- E8: recompile한 판 + fold 0 어댑터를 실행 중에 얹음. fold 0 348장, 머리줄만, 강제 없음, 커널 선택 파일 P1과 `KW_EXL3_HGEMM_F16ACC=0`.
- 기준 A: 11/29의 A raw(`dist/l4_measure/out/val_f0_e3_exl3/raw.jsonl`, HF l4x1, 같은 어댑터, 커널 선택 파일 없음)를 그대로 씁니다. **까닭:** 커널을 프로세스마다 고르는 잡음은 첫 ZIP 리허설 strict1·strict2 사이 평균 |ΔP| 0.00045였습니다(뒤집힌 칸은 v1b 임계값으로 1칸). 임베딩 표를 8비트로 바꾸면 모든 토큰의 입력이 바뀌므로 그보다 훨씬 큰 차이가 날 것으로 봅니다. A를 다시 재면 L4 약 14분이 더 듭니다.
- **경계(돌리기 전에 정함).** 아래 둘 중 하나면 경계로 봅니다. 그때만 A′(지금 판 + 같은 어댑터, P1과 hgemm 0으로 고정)를 같은 조건으로 재고, A′를 기준으로 다시 판정합니다.
  - `pairs.E8-A`의 95% 범위에서 0에 가까운 쪽 끝이 0에서 0.2 이내입니다(범위가 0을 겨우 포함하거나 겨우 벗어남).
  - E8의 뒤집힌 칸이 상한 floor(1.5 × A의 칸)에서 ±6칸 안입니다(A 43칸이면 상한 64, 58~70칸).

```bash
KW_DATA_DIR=<data> python -m big.judge27 loss --ref dist/big27/out/val_e3_hdr/raw.jsonl --run A=<A raw, 경계면 A′ raw> --run E8=<E8 raw> \
  --pair E8-A --bootstrap 1000 --thresholds dist/oof27/thresholds.json --idmap <data>/val/idmap.csv --truth <data>/val/all/truth.jsonl \
  --json-ap <out>/ap.json --out <out>/loss.json
```
- 중립: 같은 `loss.json`에서 두 조건을 모두 채울 때만입니다. 하나는 `pairs.E8-A`의 95% 범위가 0을 포함하는 것입니다. 다른 하나는 B와 견준 E8의 `flips_v1b_thresholds`가 floor(1.5 × 기준의 `flips_v1b_thresholds`) 이하인 것입니다(기준이 11/29의 A면 43칸이라 64칸 이하).
- 그 밖은 중립이 아닙니다. 중립이어도 ZIP 자리가 실제로 필요한 뒷단계가 정해지기 전에는 본선에 넣지 않습니다.
- 같은 실행에서 시간과 최대 메모리도 적습니다. 임베딩을 푸는 경로가 바뀌기 때문입니다.

**시간·비용(추정).** recompile 약 5~10분, E8 측정 13~15분(실측 L4 870·772·803초), 합계 약 20~25분 L4입니다(경계면 A′ 14분 더). HF l4x1이면 약 0.3달러, Colab L4이면 약 1단위입니다.

## 0-4. 한 프로세스에서 어댑터 바꾸기

**위험과 시험.** 라이브러리는 올려진 어댑터를 모두 적용합니다. 그래서 어댑터 X를 `unload()`하고 Y를 올리는 두 패스로 가야 합니다.
- 페이지는 토큰 내용의 해시로 다시 쓰입니다. 모든 사진의 프롬프트 앞 512토큰(256토큰 페이지 둘, 시스템 프롬프트)이 같습니다.
- 이 모델은 순환층(gated delta net)이 섞여 있어서, 캐시한 앞부분을 이어 쓰려면 그 경계에 순환 상태 체크포인트가 있어야 합니다(`generator/pagetable.py` 643-665, 280-314).
- 프롬프트가 768토큰보다 짧은 사진(시각 토큰 약 150개 미만, bench200의 33장, 시험에 쓰는 앞 32장 중 5장)은 프롬프트의 마지막 온전한 페이지인 512에서 체크포인트를 남깁니다. 그 키는 둘째 시스템 프롬프트 페이지의 해시라 모든 사진과 두 어댑터에서 같습니다(`generator/job.py` 1508-1516, 1658-1659). 이미 있는 키는 바뀌지 않습니다(`cache/recurrent.py` 240-248).
- 그래서 X가 남긴 순환 상태에서 Y 작업이 이어질 수 있습니다(추정, 검토 에이전트가 소스로 짚음).
- `reset_page_table()`은 페이지 해시만 새로 주고 체크포인트는 남깁니다. 그래서 체크포인트까지 비우는 셋째 방식(`--reset 2`: 페이지 표 초기화 뒤 `recurrent_cache.prune_stranded()`)을 더했습니다.

`big/adapter_switch27.py`는 실행기의 생성기를 그대로 써서 이것을 잽니다(맥에서는 입력·배치·전환 단계·대조 부분만 시험).

| 실행 | 무엇 |
|---|---|
| fresh1, fresh2 | 새 프로세스에서 Y만, 32장(Y 자체의 결정성) |
| sw0 | 한 프로세스에서 X로 32장 → `unload` → Y로 32장, 페이지 표 그대로 |
| sw1 | 같고, 그 사이 `reset_page_table()` |
| sw2 | 같고, 그 사이 `reset_page_table()` + 순환 체크포인트 비우기 |

X와 Y는 서로 다른 어댑터 아무것이나 됩니다(예: fold 0 어댑터와 전체 학습 어댑터). LoRA_text가 아직 없으니 둘째 패스의 시간은 지금 프롬프트·답 길이로 잰 대리값입니다.

**판정 기준(미리 적음)**
- 어떤 전환 설정을 쓸 수 있는 조건은 셋입니다. 그 설정의 `y.jsonl`이 fresh와 바이트까지 같고, fresh1과 fresh2도 바이트까지 같고, 다섯 실행 모두 새 조율 기록이 0이어야 합니다.
- 예상은 sw0·sw1은 다르고 sw2는 같은 것입니다. sw2까지 다르면 이 구조는 쓰지 않습니다(다른 상태가 더 남는다는 뜻).
- 200장 둘째 패스는 따로 재지 않습니다(11/30 계획 세션과 정리). **까닭:** 이 시험의 둘째 패스는 첫 패스와 같은 프롬프트·답 길이라, 200장 시간은 묶음 1 strict2의 실행 초(첫 ZIP 리허설 580초)와 같습니다. 그래서 200장 둘째 패스 초 = 묶음 1 strict2 실행 초 + 32장 시험에서 잰 전환 초(`run.json`의 `switch_sec`)로 셈합니다. 실제 문장 패스는 프롬프트와 답이 달라 어차피 토큰당 초로 어림해야 합니다. 이렇게 하면 L4 약 20분이 줄어듭니다.
- 시간과 조건의 숫자: 32장 패스의 `y_tokens`(평균 프롬프트 토큰, 새 토큰 수, 초)와 묶음 1 strict2의 `exl3_stats`(호출별 미리 채우기·생성 시간)로 미리 채우기 초/토큰과 생성 초/토큰을 셈합니다. 둘째 패스 초는 대상 항목 수 × (프롬프트 토큰 × 미리 채우기 초/토큰) + 새 토큰 합 × 생성 초/토큰으로 어림합니다. 동시 16 기준이고, 동시 수를 바꾸면 따로 재야 합니다.
- 이 어림을 v2_det의 첫 읽기 끝에서 끝까지 값(0-1)과 더해 1,320초 안에 드는 범위를 표로 적습니다. 예: 문장 패스 프롬프트 1,000/1,500/2,000토큰 × 대상 100/200항목.

**시간·비용(추정).** 약 15~20분 L4입니다. 모델 적재 다섯 번 약 1~3분(준비 실측 11초), 32장 패스 여덟 번 약 10분, 준비·올리기 약 5분입니다. 0-3과 한 세션에서 돌리면 묶음 2 전체가 약 40분입니다. HF l4x1이면 약 0.5달러, Colab L4이면 약 1~1.5단위입니다.

## L4 장부와 Colab으로 옮길 경우 (11/30 계획 세션과 정리)

- HF 잔액은 세션 C의 탐침 뒤 약 2.5~2.7달러, l4x1 약 3.2시간입니다. 묶음 1과 묶음 2는 합치지 않습니다. 묶음 1(실격 방지)을 따로 먼저 끝냅니다.
- 채점 이미지가 꼭 필요한 것은 묶음 1과 묶음 3의 최종 리허설 둘입니다. 묶음 2(어댑터 전환 시험, `-eb 8` 비교)와 묶음 3의 3 fold OOF·커널 선택 파일은 Colab L4로 옮길 수 있습니다. 옮길지는 본인이 정합니다. Colab 단위를 학습에 쓰기로 했기 때문입니다. 답이 오기 전에는 Colab을 쓰지 않습니다.
- **옮길 때의 순서**
  1. Colab L4에서 커널 선택 파일을 만듭니다(`big/tune_probe.py`, 새 프로세스 세 번과 `big/tune_diff.py`). 조율 키는 장치의 compute capability와 SM 수로 정해지고, Colab L4와 채점 이미지의 L4는 둘 다 58 SM입니다(`big/tune_diff.py` 머리말, `assemble27`은 그리드 폭 58 이하만 받음).
  2. Triton 캐시는 HF 채점 이미지 리허설에서만 만듭니다. Colab에는 컴파일러가 있고 Triton 런처가 채점 이미지와 맞지 않습니다. det27의 데우기에서 Colab이 런처 18개를 새로 빌드했습니다(`dist/det27/out/summary.json` runs.warm, 캐시 파일 744 → 762).
  3. "새 조율 기록 0, 두 번 실행 바이트 일치"의 최종 확인은 HF 채점 이미지 리허설에서 합니다(`determinism.json`, `phase0.json`).
- **근거: 지금 판의 커널 선택 파일 P1이 이 순서로 만들어졌습니다.** det27(11/30 03:01~03:52 KST, Colab L4, `colab/session_det27.sh`)에서 `tune_probe.py`로 P1(94키, sha256 79d8b851…)을 만들었습니다. 그 파일을 실은 새 프로세스 두 번(D, E)이 바이트까지 같았습니다(`dist/det27/out/summary.json` pairs.D_vs_E: 줄 차이 0, 머리줄 칸 0, 글 0). 이번 묶음 1은 그 P1을 그대로 실어 채점 이미지에서 확인하는 단계입니다.

## 남은 것

- 0-3과 0-4를 한 L4 세션에서 돌리는 실행 스크립트(Colab이면 `colab/session_det27.sh` 형식, HF면 `big/hf_sandbox_l4.sh` 형식)는 아직 쓰지 않았습니다. 어느 환경으로 갈지 정해지면 씁니다. 도구(`recompile.py` 호출, `judge27`, `adapter_switch27.py`)는 준비되어 있습니다.
- 0-1 리허설과 0-3·0-4의 GPU 실행은 모두 본인 승인 뒤에 합니다. 셋(0-1, 0-3, 0-4)을 다 HF로 하면 약 1.9~2.0달러(추정)이고, 잔액 약 3.3달러 안입니다.
