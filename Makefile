# K-water 대회 코드: 다시 만들 수 있는 단계마다 목표 하나.
#
#   make help            목표 목록
#   make test            기본 테스트 (오래 걸리는 slow 표시는 뺌)
#   make test-all        전체 테스트
#   make crosscheck      모듈 사이 점검 여섯 가지를 실제 데이터로 한 번에
#
# 저장소 루트(06_코드)에서 실행한다. 파이썬은 항상 .venv/bin/python 이다 (시스템 python3 에는 패키지가 없다).
# 파생 데이터의 위치는 kw.paths 와 같다: 기본 data/, 환경 변수 KW_DATA_DIR 가 있으면 그곳.
# 산출물(ZIP, 코드 묶음, 키트 기록)은 dist/ 에 쌓인다. data/ 와 dist/ 는 git 이 추적하지 않는다.
# macOS 기본 make(GNU Make 3.81)에서 돌도록 썼다. 3.81 에는 .SHELLFLAGS 가 없어서, 파이프를 쓰는
# 조리법은 줄 안에서 직접 `set -euo pipefail` 을 건다.

SHELL := /bin/bash
PY := .venv/bin/python
DATA := $(or $(KW_DATA_DIR),data)
VAL := $(DATA)/val
TRAIN_FMT := $(DATA)/train_fmt
FMT := $(TRAIN_FMT)/v1
FOLDS := 0 1 2 3 4
# Quoted one by one: the data folder may contain spaces.
FOLD_TRUTHS := $(foreach k,$(FOLDS),"$(VAL)/fold$(k)/truth.jsonl")
# <answer format>:<prompt> pairs of the second-wave converter; each goes to data/train_fmt/<format>_<prompt>.
# 실험 B trains on v1h:v1c (Y/N header, compressed prompt).
FMT_VARIANTS := c6:v1 c6:v1c v1h:v1 v1h:v1c
CHECK_ZIP := dist/check_fake.zip
PACK_FAKE := tools/pack_zip.py --name check_fake --fake-model echo-v1h --allow-fake --config-json '{"fake_import_check": true}'
# make expa-embed ENCODER=<name> [SOURCE=val] [EMBED_ARGS="--limit 4 --variant smoke --no-log"]
ENCODER := qwen3vl4b-tower
SOURCE := val

.DEFAULT_GOAL := help
.PHONY: help test test-all splits evalinput verify-data convert selfscore roundtrip e2e-fake infer-tiny audit \
        pack-check kit-check v0 v0-kit expa expa-embed crosscheck bench-dryrun code-bundle

help: ## 목표 목록
	@awk -F ':.*## ' '/^[a-z][a-z0-9-]*:.*## / {printf "  make %-13s %s\n", $$1, $$2}' Makefile

# ---------------------------------------------------------------------------------------------- tests

test: ## 기본 테스트. slow 표시(초소형 모델 학습·병합, 전체 사진 재생성)는 뺀다. 3~4분
	$(PY) -m pytest -rs

test-all: ## 전체 테스트: slow 표시까지. 7분쯤
	$(PY) -m pytest -rs -m "slow or not slow"

# ---------------------------------------------------------------------------------------------- data

splits: ## 그룹과 fold 파일(splits/)을 다시 만들고 표를 찍는다. 추적 중인 파일과 같은 바이트여야 한다
	$(PY) -m kw.splits build
	$(PY) -m kw.splits table
	@if git rev-parse --git-dir >/dev/null 2>&1; then \
	  git diff --stat --exit-code -- splits && echo "splits/: 커밋된 파일과 같은 바이트"; \
	fi

evalinput: ## 평가 형식 검증 입력(data/val: fold0~4, all, bench200)을 다시 만든다. 약 1분
	$(PY) -m kw.evalinput build

convert: ## 학습용 변환 데이터를 다시 만든다: data/train_fmt/v1(+all11)과 형식·프롬프트 조합 4개(실험 B 는 v1h_v1c)
	$(PY) -m kw.convert build
	$(PY) -m kw.convert build --include-rare
	@set -euo pipefail; for v in $(FMT_VARIANTS); do \
	  $(PY) -m kw.convert build --format "$${v%%:*}" --prompt "$${v##*:}" | grep -E '^(정답 형식|  max_new_tokens)'; \
	done

# Read-only: nothing under data/ or splits/ is changed. Five checks, each must pass:
#   1. no group spans two folds (kw.splits table raises otherwise) and the per-fold code table is printed
#   2. data/val equals the training photos and labels (kw.evalinput verify)
#   3. every fold's truth.jsonl, copied as submission.jsonl, is accepted N/N by the organiser's check
#   4. data/train_fmt/v1 equals what kw.convert writes now (catches a tree built before the folds existed)
#   5. the same for the four <format>_<prompt> folders
verify-data: ## 분할·검증 입력·정답·변환 데이터를 원본과 지금 코드에 대조한다 (아무것도 고치지 않는다)
	$(PY) -m kw.splits table
	$(PY) -m kw.evalinput verify
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	for k in $(FOLDS); do \
	  mkdir -p "$$tmp/fold$$k"; \
	  cp "$(VAL)/fold$$k/truth.jsonl" "$$tmp/fold$$k/submission.jsonl"; \
	  printf 'fold%s 정답 파일 형식 점검(--codes all): ' "$$k"; \
	  $(PY) -m kw.formatcheck --input-dir "$(VAL)/fold$$k" --output-dir "$$tmp/fold$$k" --codes all | tail -n 1; \
	done; \
	$(PY) -m kw.convert build --out "$$tmp/v1" > /dev/null; \
	$(PY) -m kw.convert build --include-rare --out "$$tmp/v1/all11" > /dev/null; \
	for name in train.jsonl dropped.jsonl modified.jsonl stats.json all11/train.jsonl all11/stats.json; do \
	  cmp "$$tmp/v1/$$name" "$(FMT)/$$name" || { echo "$(FMT)/$$name 이 지금 코드로 만든 결과와 다릅니다: make convert"; exit 1; }; \
	done; \
	echo "$(FMT): 지금 코드로 다시 만든 결과와 같은 바이트 (학습 $$(wc -l < "$(FMT)/train.jsonl" | tr -d ' ')행, 제외 $$(wc -l < "$(FMT)/dropped.jsonl" | tr -d ' ')행)"; \
	for v in $(FMT_VARIANTS); do \
	  dir="$${v%%:*}_$${v##*:}"; \
	  $(PY) -m kw.convert build --format "$${v%%:*}" --prompt "$${v##*:}" --out "$$tmp/$$dir" > /dev/null; \
	  for name in train.jsonl dropped.jsonl modified.jsonl stats.json; do \
	    cmp "$$tmp/$$dir/$$name" "$(TRAIN_FMT)/$$dir/$$name" || { echo "$(TRAIN_FMT)/$$dir/$$name 이 지금 코드로 만든 결과와 다릅니다: make convert"; exit 1; }; \
	  done; \
	  echo "$(TRAIN_FMT)/$$dir: 지금 코드로 다시 만든 결과와 같은 바이트 (학습 $$(wc -l < "$(TRAIN_FMT)/$$dir/train.jsonl" | tr -d ' ')행)"; \
	done

# The scorer on the gold answers themselves: any result other than 70.0000 means the scorer, the
# truth files or the fold layout is broken, so the target fails instead of only printing numbers.
selfscore: ## 정답을 정답으로 채점한다: 전체, 그리고 fold 5개를 이어 붙인 것. 네 점수 모두 70.0000 이어야 한다
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	echo "[1/2] all/truth.jsonl 을 자기 자신으로 채점"; \
	$(PY) -m kw.scoring --pred "$(VAL)/all/truth.jsonl" --truth "$(VAL)/all/truth.jsonl" --json "$$tmp/all.json" | sed -n '1,3p'; \
	echo "[2/2] fold0~4 의 truth.jsonl 을 이어 붙여 all/truth.jsonl 로 채점"; \
	$(PY) -m kw.scoring --pred $(FOLD_TRUTHS) --truth "$(VAL)/all/truth.jsonl" --json "$$tmp/folds.json" | sed -n '1,3p'; \
	$(PY) -c 'import json, sys; scores = [json.load(open(p, encoding="utf-8"))[k] for p in sys.argv[1:] for k in ("rule_score", "major8_score")]; ok = all(abs(s - 70.0) < 1e-9 for s in scores); print("selfscore:", "통과" if ok else "실패", " ".join(f"{s:.4f}" for s in scores)); sys.exit(0 if ok else 1)' "$$tmp/all.json" "$$tmp/folds.json"

# ---------------------------------------------------------------------------------------------- checks across modules

# kw.convert (v1h targets) -> kw.rt.postprocess: every one of the 1,044 targets must come back as its
# label (status, codes, texts, risk levels), decided by the header, and pass the organiser's checker.
roundtrip: ## v1h 정답 전 행(8줄 1,044행, 11줄 1,045행)을 후처리에 넣어 라벨과 같은 줄이 나오는지 본다
	$(PY) -m pytest tests/test_convert_v1h.py -k round_trip -rs

# tools/assemble_submission.py -> main.py (kw.rt.runner, kw.rt.fakes, kw.rt.postprocess) -> kw.formatcheck
# -> kw.scoring, run the way the server runs it: own process, cwd = the folder, HOME = TMPDIR = scratch.
# The fake answers by image_id alone, so the score means nothing; that it is computed is the point.
e2e-fake: ## 가짜 모델(echo-v1h) 제출 폴더를 bench200 200장에 서버처럼 돌리고 형식 점검과 채점까지 한다
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	root="$(CURDIR)"; bench="$$(cd "$(VAL)/bench200" && pwd)"; mkdir -p "$$tmp/scratch"; \
	$(PY) tools/assemble_submission.py --out "$$tmp/sub" --fake-model echo-v1h > /dev/null; \
	rc=0; ( cd "$$tmp/sub" && env -i PATH="$$PATH" HOME="$$tmp/scratch" TMPDIR="$$tmp/scratch" KWATER_SEED=42 PYTHONHASHSEED=42 \
	    PYTHONDONTWRITEBYTECODE=1 "$$root/$(PY)" main.py --input-dir "$$bench" --output-dir "$$tmp/out" ) > "$$tmp/run.log" 2>&1 || rc=$$?; \
	grep -E '^(후처리 요약|실행 요약|저장):' "$$tmp/run.log" || true; \
	echo "main.py 종료 코드 $$rc · 출력 폴더: $$(ls "$$tmp/out" | tr '\n' ' ')"; \
	[ "$$rc" = 0 ] || { tail -n 20 "$$tmp/run.log"; exit 1; }; \
	$(PY) -m kw.formatcheck --input-dir "$$bench" --output-dir "$$tmp/out" | tail -n 1; \
	$(PY) -m kw.scoring --pred "$$tmp/out/submission.jsonl" --truth "$$bench/truth.jsonl" --manifest "$$bench/manifest.jsonl" | sed -n '1,3p'

# kw.rt.vlm (real loader, same-grid batches, generate hooks) -> kw.rt.postprocess -> kw.formatcheck on CPU.
# Random weights: the answers are nonsense and every photo ends as a fallback line; the machinery is what runs.
infer-tiny: ## 초소형 무작위 모델로 kw.infer_val 을 키트 예시 10장에 돌린다 (CPU, 10초쯤. 실험 기록은 남기지 않는다)
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	$(PY) -m kw.tiny_model | sed -n '1p'; \
	$(PY) -m kw.infer_val --input-dir kit_local/sample-input --limit 10 --model "$(DATA)/tiny_qwen3vl" \
	  --prompt-file prompts/system_prompt_v1c_h.txt --allow-cpu --max-new-tokens 64 --max-pixels 65536 --min-pixels 16384 \
	  --out "$$tmp/run" --log-file "$$tmp/log.jsonl" > "$$tmp/infer.log" 2>&1 || { tail -n 30 "$$tmp/infer.log"; exit 1; }; \
	grep -E '^(모델 로드|판정:|생성 )' "$$tmp/infer.log"; \
	echo "infer-tiny: 종료 코드 0 · 출력 폴더: $$(ls "$$tmp/run/output" | tr '\n' ' ')"

audit: ## 제출물 실행을 감사 훅 아래에서 돌려 네트워크·프로세스·허용 밖 쓰기와 폴더 나열을 센다 (모두 0 이어야 통과)
	$(PY) -m pytest tests/test_offline_audit.py -s -rs

pack-check: ## 점검용 ZIP(가짜 모델, dist/check_fake.zip)을 포장 점검까지 하고, 한 번 더 포장해 같은 바이트인지 본다
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	$(PY) -B $(PACK_FAKE) --out $(CHECK_ZIP); \
	$(PY) -B $(PACK_FAKE) --out "$$tmp/check_fake.zip" > /dev/null; \
	cmp $(CHECK_ZIP) "$$tmp/check_fake.zip"; \
	echo "pack-check: 두 번 포장한 ZIP 이 같은 바이트입니다 (sha256 $$($(PY) -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' $(CHECK_ZIP)))"

kit-check: pack-check ## 점검용 ZIP 을 운영사 키트(Docker)로 돌린다: ZIP 검사, 오프라인 설치, 실행, 유효 결과 10/10
	bash tools/kit_check.sh $(CHECK_ZIP)

v0: ## 첫 실제 후보 v0 ZIP(공개 어댑터 + 우리 실행 코드, 약 9GB)을 만들고 포장 점검을 한다. 1~2분
	bash tools/build_v0.sh

v0-kit: ## v0 ZIP 을 만들고 키트(Docker)까지 돌린다. 맥에서는 모델이 올라가지 않아 10장 모두 기본 줄이 정상
	bash tools/build_v0.sh --kit

# ---------------------------------------------------------------------------------------------- 실험 A

# Recomputes everything of 실험 A from data/emb into data/expa/main (the folder the document was written
# from) and then compares the reference score with the sentence in docs/실험A_결과.md, so a code change
# that moves the numbers fails here instead of leaving the document stale. No experiment-log lines:
# for a logged run call  $(PY) -m kw.expa.run  directly.
expa: ## 실험 A 를 캐시된 임베딩(data/emb)에서 다시 계산하고(약 3분) 문서에 적힌 기준 점수와 같은지 본다
	$(PY) -m kw.expa.run --no-log
	$(PY) -m kw.expa.report > /dev/null
	@$(PY) -c 'import json, sys; r = json.load(open(sys.argv[1], encoding="utf-8")); ref = r["selection"]["reference"]; run = next(x for x in r["runs"] if x["name"] == ref and x["split"] == "k3"); text = "%.2f(전체) / %.2f(S·stage)" % (run["nested"]["all"]["major8_score"], run["nested"]["core"]["major8_score"]); ok = text in open(sys.argv[2], encoding="utf-8").read(); print("expa:", ref, "major8", text, "· 문서와 같음" if ok else "· docs/실험A_결과.md 에 이 숫자가 없습니다"); sys.exit(0 if ok else 1)' "$(DATA)/expa/main/results.json" docs/실험A_결과.md

expa-embed: ## 인코더 하나의 임베딩을 다시 뽑는다: make expa-embed ENCODER=qwen3vl4b-tower (Qwen 타워는 CPU 로 19분)
	$(PY) -m kw.expa.embed run --encoder $(ENCODER) --source $(SOURCE) $(EMBED_ARGS)

# ---------------------------------------------------------------------------------------------- everything at once

crosscheck: roundtrip e2e-fake infer-tiny audit pack-check expa ## 모듈 사이 점검 여섯 가지를 차례로 (Docker 는 쓰지 않는다. 5분쯤)
	@echo "crosscheck: 여섯 가지 모두 통과"

# ---------------------------------------------------------------------------------------------- Colab

# GPU-free rehearsal of the D1 measurement: fake baseline, synthetic photos, everything in a
# temporary folder (no experiment-log line, nothing in the repository).
bench-dryrun: ## D1 실측 하네스(colab/run_d1_baseline.sh)를 가짜 베이스라인으로 끝까지 돌려 본다
	@set -euo pipefail; tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	KW_D1_DRY_RUN=1 KW_D1_DRY_DIR="$$tmp" PY="$(CURDIR)/$(PY)" bash colab/run_d1_baseline.sh

code-bundle: ## Colab 으로 보낼 코드 묶음(dist/kwater_code_<커밋>.tar.gz, dist/kw_code.zip). 커밋 안 된 변경이 있으면 멈춘다
	bash tools/make_code_bundle.sh --zip
