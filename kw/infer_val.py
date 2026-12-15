"""Validation inference: the runner's batched generator path, then post-processing, format check and score.

    .venv/bin/python -m kw.infer_val --folds-file splits/folds_v1_k3_seed42.json --fold 0 \
        --adapter runs/expB_f0/epoch-3 --out runs/expB_f0/val_fold0_e3
    .venv/bin/python -m kw.infer_val --input-dir data/val/bench200 --no-score \
        --adapter runs/expB_all/epoch-3 --out runs/expB_all/bench200_e3          # timing only

Input is either an evaluation-shaped folder (contract C2/C3: manifest.jsonl, images/, and truth.jsonl
when it should be scored) or, with --folds-file and --fold, the photos of that fold taken from
data/val through idmap.csv (the JPEG copies exist once, under the 5-fold layout; a 3-fold run needs
no second copy).

Training photos are never scored silently. kw.train_lora records the split next to every adapter
(kw_train_meta.json: "all" or "<folds file stem>:holdout<k>"; the organiser's adapter counts as "all",
its README says it was trained on the distributed data). The run's photos are matched to sample_ids
through data/val/idmap.csv, and when any of them was a training photo of the adapter, or the folds file
no longer reproduces the adapter's training rows (rows_hash), the run stops before the model is loaded.
--no-score runs without scoring (timing, format); --allow-train-overlap scores anyway and tags the split
in summary.json and the log line ("bench200+train140"). The count is written to both (train_overlap).
Score a fold with the --folds-file the adapter was trained with: the data/val/fold* folders follow the
K=5 file, so each holds 124-156 training photos of a K=3 adapter, and bench200 is drawn from every fold.

The model is built by kw.rt.vlm.load_generator and driven exactly as the runner drives it:
plan_batches, then generate per batch, halving a batch that fails. Written to --out:

    input/manifest.jsonl, input/truth.jsonl   the photos of this run (ids only, no pixels)
    raw.jsonl              one line per photo: text, header_probs, n_new_tokens, hit_cap, error, grid,
                           and its batch: number, size, seconds, padded or not, prompt tokens; with
                           cfg.fusion_probe (KW_FUSION_PROBE, relative to the repository) also probe_probs
                           and fused_probs (A·B fusion, contract C9; GPU 미검증; KW_FUSION_MODE and
                           KW_FUSION_CODES pick the Q15 per-code rule)
    output/submission.jsonl                   through kw.rt.postprocess (the only file in output/)
    formatcheck.json, score.json, score.md, summary.json, run.json

A run that is interrupted continues where it stopped when the same command is run again: batches
whose photos are all in raw.jsonl are skipped (the plan is deterministic, so the batches are the
same). One line is appended to experiments/log.jsonl. Exit code 0 only when the format check passes.
Dev-only (not shipped).
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

from kw import explog, formatcheck, paths, scoring
from kw.rt import header, postprocess, vlm
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def folder_input(input_dir, truth=None):
    """(ids, {id: path}, truth lines or None) of an evaluation-shaped folder."""
    input_dir = Path(input_dir)
    ids = [row["image_id"] for row in _read_jsonl(input_dir / "manifest.jsonl")]
    by_stem = {p.stem: p for p in sorted((input_dir / "images").iterdir())}
    missing = [i for i in ids if i not in by_stem]
    if missing:
        raise SystemExit(f"사진 {len(missing)}장이 images/ 에 없습니다 (예: {missing[0]})")
    truth_path = Path(truth) if truth else input_dir / "truth.jsonl"
    truth_lines = _read_jsonl(truth_path) if truth_path.is_file() else None
    return ids, {i: by_stem[i] for i in ids}, truth_lines


def fold_input(folds_file, fold):
    """The same triple for one fold of a folds file, taken from data/val (any fold layout) via idmap.csv."""
    fold_of = json.loads(Path(folds_file).read_text(encoding="utf-8"))["fold_of"]
    idmap = paths.VAL_DIR / "idmap.csv"
    if not idmap.is_file():
        raise SystemExit(f"{idmap} 가 없습니다. 먼저 `python -m kw.evalinput build` 를 실행하세요.")
    path_of = {}
    with idmap.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            if fold_of.get(record["sample_id"]) == fold:
                path_of[record["image_id"]] = paths.VAL_DIR / f"fold{record['fold']}" / "images" / f"{record['image_id']}.jpg"
    if not path_of:
        raise SystemExit(f"fold {fold} 에 해당하는 사진이 없습니다")
    ids = sorted(path_of)
    missing = [i for i in ids if not path_of[i].is_file()]
    if missing:
        raise SystemExit(f"JPEG 사본 {len(missing)}장이 없습니다 (예: {path_of[missing[0]]})")
    truth_by_id = {row["image_id"]: row for row in _read_jsonl(paths.VAL_DIR / "all" / "truth.jsonl")}
    return ids, path_of, [truth_by_id[i] for i in ids]


HEADER_ONLY = "header"       # --max-new-tokens header: the C9 header's token count under the model's tokenizer


def _max_new_tokens(value):
    if str(value).strip().lower() == HEADER_ONLY:
        return HEADER_ONLY
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"정수 또는 {HEADER_ONLY} 여야 합니다: {value!r}") from None


def header_only_tokens(cfg):
    """Token count of the C9 header (kw.rt.header.header_token_count) under the tokenizer of cfg.model_dir,
    for the codes cfg has a header line for. 47 for the 8 major codes with Qwen3-VL-4B and with Qwen3.5-4B
    (measured 11/28); a model whose tokenizer splits the lines differently gets its own number."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_dir), local_files_only=True)
    return int(header.header_token_count(tokenizer, cfg))


def build_parser():
    p = argparse.ArgumentParser(description="검증 추론 → 후처리 → 형식 점검 → 채점")
    p.add_argument("--input-dir", type=Path, help="평가 형식 폴더 (data/val/foldK, data/val/bench200, kit_local/sample-input)")
    p.add_argument("--folds-file", type=Path, help="--fold 와 함께: 이 분할의 fold 를 data/val 에서 모아 쓴다")
    p.add_argument("--fold", type=int)
    p.add_argument("--truth", type=Path, help="정답 파일 (기본: 입력 폴더의 truth.jsonl, 없으면 채점 생략)")
    p.add_argument("--no-score", action="store_true", help="정답이 있어도 채점하지 않는다 (시간·형식만 잴 때)")
    p.add_argument("--allow-train-overlap", action="store_true",
                   help="모델이 학습한 사진이 들어 있어도 채점한다 (기록의 split 에 +train<장수> 가 붙는다)")
    p.add_argument("--limit", type=int, default=0, help="앞에서부터 이만큼만 (0 = 전부)")
    p.add_argument("--model", type=Path, default=paths.BASELINE_DIR / "base_model")
    p.add_argument("--adapter", type=Path, help="어댑터 폴더 (예: RUN/epoch-3). 병합본이나 기반 모델만 쓸 때는 생략")
    p.add_argument("--prompt-file", type=Path, help="시스템 프롬프트 (기본: 어댑터가 학습 때 쓴 파일)")
    p.add_argument("--allow-prompt-mismatch", action="store_true", help="학습 때와 다른 프롬프트·해상도도 허용")
    p.add_argument("--config", type=Path, help="kw_config.json (없으면 기본값)")
    p.add_argument("--out", type=Path, required=True, help="실행 폴더")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-new-tokens", type=_max_new_tokens,
                   help=f"생성 상한 토큰 수. {HEADER_ONLY} = 이 모델 토크나이저로 센 머리줄 길이 (머리줄만 검증; Qwen3-VL·Qwen3.5 모두 47)")
    p.add_argument("--max-time", type=float, help="배치 하나의 생성 시간 상한(초)")
    p.add_argument("--max-pixels", type=int)
    p.add_argument("--min-pixels", type=int)
    p.add_argument("--plan", choices=("grid", "chunk"), default="grid", help="grid = 같은 격자끼리, chunk = 순서대로")
    p.add_argument("--pool-below", type=int, default=0, help="이보다 적게 남은 자투리는 모아서 돌린다 (0 = 끔)")
    p.add_argument("--include-rare-codes", action="store_true")
    p.add_argument("--laws", type=Path, default=paths.LAWS_JSONL)
    p.add_argument("--allow-cpu", action="store_true", help="CUDA 없이 실행 (초소형 테스트 모델 전용)")
    p.add_argument("--overwrite", action="store_true", help="다른 설정의 이전 결과가 있으면 지우고 새로 시작")
    p.add_argument("--units-before", type=float)
    p.add_argument("--units-after", type=float)
    p.add_argument("--experiment", default="expB_infer_val")
    p.add_argument("--notes", default="")
    p.add_argument("--log-file", type=Path, help="실험 기록 파일 (기본: experiments/log.jsonl)")
    return p


def make_config(args, meta):
    """RuntimeConfig for this run: file, then what the adapter was trained with, then the command line."""
    cfg = RuntimeConfig.load(args.config)
    cfg.model_dir = str(Path(args.model).resolve())
    cfg.adapter_dir = str(Path(args.adapter).resolve()) if args.adapter else ""
    prompt = args.prompt_file
    if prompt is None and meta.get("prompt_file"):
        prompt = paths.REPO / "prompts" / meta["prompt_file"]
    if prompt is None:
        prompt = paths.REPO / "prompts" / "system_prompt_v1.txt"
    cfg.prompt_file = str(Path(prompt).resolve())
    for name in ("max_pixels", "min_pixels"):
        given = getattr(args, name)
        if given is not None:
            setattr(cfg, name, given)
        elif meta.get(name):
            setattr(cfg, name, int(meta[name]))
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_new_tokens is not None and args.max_new_tokens != HEADER_ONLY:
        cfg.max_new_tokens = args.max_new_tokens
    cfg.include_rare_codes = bool(args.include_rare_codes or cfg.include_rare_codes)
    cfg.allow_cpu = bool(args.allow_cpu)
    cfg.pool_below = int(args.pool_below)
    if args.max_new_tokens == HEADER_ONLY:            # after include_rare_codes: the count depends on it
        cfg.max_new_tokens = header_only_tokens(cfg)
    return cfg


def training_mismatches(cfg, meta):
    """Ways this run differs from how the adapter was trained (empty when it matches or nothing is recorded)."""
    problems = []
    if meta.get("prompt_sha256"):
        actual = hashlib.sha256(Path(cfg.prompt_file).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        if actual != meta["prompt_sha256"]:
            problems.append(f"시스템 프롬프트가 학습 때({meta.get('prompt_file')})와 다릅니다")
    for name in ("max_pixels", "min_pixels"):
        if meta.get(name) and int(meta[name]) != int(getattr(cfg, name)):
            problems.append(f"{name} 가 학습 때({meta[name]})와 다릅니다({getattr(cfg, name)})")
    return problems


# ----------------------------------------------------------------------------- photos the adapter was trained on

HOLDOUT_SPLIT = re.compile(r"(?P<stem>[^/\\:]+):holdout(?P<fold>\d+)")   # "<folds file stem>:holdout<k>", kw.train_lora


def _sample_ids(image_ids, idmap_path):
    """{image_id: sample_id} for the photos data/val/idmap.csv knows ({} without the file)."""
    idmap_path = Path(idmap_path)
    if not idmap_path.is_file():
        return {}
    wanted = set(image_ids)
    with idmap_path.open(encoding="utf-8", newline="") as handle:
        return {row["image_id"]: row["sample_id"] for row in csv.DictReader(handle) if row["image_id"] in wanted}


def _rows_reproduced(meta, fold_of, holdout, train_fmt_dir):
    """Does this folds file still give the training rows of the adapter?

    kw.train_lora records rows_hash = sha256 of the sample_ids of the rows it trained on, in the order of
    its --train-file. Each converted file of that name under train_fmt_dir is filtered with fold_of the
    way kw.train_lora.select_rows does. True: one reproduces rows_hash. False: files exist but none
    does (the folds file changed after training). None: nothing to check against.
    """
    wanted, name = meta.get("rows_hash"), meta.get("train_file")
    candidates = sorted(Path(train_fmt_dir).glob(f"*/{name}")) if wanted and name else []
    if not candidates:
        return None
    for path in candidates:
        ids = [json.loads(line)["sample_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if all(i in fold_of for i in ids) and _sha256_json([i for i in ids if fold_of[i] != holdout]) == wanted:
            return True
    return False


def _is_organiser_adapter(adapter_dir, adapter_sha):
    """The adapter shipped in kwater-baseline, by content (its README: trained on the distributed training data)."""
    theirs = paths.BASELINE_DIR / "adapter" / "adapter_model.safetensors"
    mine = Path(adapter_dir) / "adapter_model.safetensors"
    if not adapter_sha or not theirs.is_file() or not mine.is_file() or theirs.stat().st_size != mine.stat().st_size:
        return False
    return _sha256_file(theirs) == adapter_sha


def train_overlap(meta, image_ids, adapter_dir="", adapter_sha=None, idmap_path=None, splits_dir=None,
                  train_fmt_dir=None):
    """How many of these photos the model was trained on; summary.json and the log line carry this dict.

    n_train_overlap: the count, or None when it cannot be told (notes say why). folds_check: "rows_hash"
    when the folds file reproduces the adapter's training rows, "changed" when it does not (the folds
    file was rebuilt after training, so no count is given), "" when there was nothing to check against.
    """
    idmap_path = Path(idmap_path) if idmap_path else paths.VAL_DIR / "idmap.csv"
    splits_dir = Path(splits_dir) if splits_dir else paths.SPLITS
    train_fmt_dir = Path(train_fmt_dir) if train_fmt_dir else paths.DATA / "train_fmt"
    split, source = meta.get("split"), "kw_train_meta.json"
    if not split and adapter_dir and _is_organiser_adapter(adapter_dir, adapter_sha):
        split, source = "all", "주최 측 기본 어댑터"
    sample_of = _sample_ids(image_ids, idmap_path)
    out = {"adapter_split": split or None, "source": source if split else "", "n_photos": len(image_ids),
           "n_known": len(sample_of), "n_train_overlap": None, "folds_check": "", "notes": []}
    if not split:
        out["notes"].append(("어댑터에 학습 분할 기록(kw_train_meta.json 의 split)이 없어" if adapter_dir else
                             "학습 기록(kw_train_meta.json)이 없는 모델이라") + " 학습 사진과 겹치는지 확인하지 못했습니다")
        return out
    if not sample_of:
        out["notes"].append(f"사진이 {idmap_path.name} 에 없어 학습 사진인지 알 수 없습니다")
        return out
    if len(sample_of) < len(image_ids):
        out["notes"].append(f"사진 {len(image_ids) - len(sample_of)}장은 {idmap_path.name} 에 없어 세지 못했습니다")
    if split == "all":
        out["n_train_overlap"] = len(sample_of)
        return out
    match = HOLDOUT_SPLIT.fullmatch(split)
    folds_file = splits_dir / f"{match['stem']}.json" if match else None
    if folds_file is None or not folds_file.is_file():
        out["notes"].append(f"학습 분할 {split!r} 의 분할 파일을 찾지 못해 학습 사진과 겹치는지 확인하지 못했습니다")
        return out
    fold_of = {sid: int(fold) for sid, fold in json.loads(folds_file.read_text(encoding="utf-8"))["fold_of"].items()}
    holdout = int(match["fold"])
    reproduced = _rows_reproduced(meta, fold_of, holdout, train_fmt_dir)
    if reproduced is False:
        out["folds_check"] = "changed"
        out["notes"].append(f"지금 분할 파일({folds_file.name})로는 어댑터의 학습 행(rows_hash)이 다시 나오지 않습니다. "
                            "학습한 뒤 분할 파일이 바뀌어서 어느 사진이 학습 사진인지 셀 수 없습니다")
        return out
    if reproduced:
        out["folds_check"] = "rows_hash"
    else:
        missing = ("어댑터에 학습 행 기록(rows_hash)이 없어" if not meta.get("rows_hash") else
                   f"학습 파일({train_fmt_dir.name}/*/{meta.get('train_file')})을 찾지 못해")
        out["notes"].append(f"{missing} 분할 파일({folds_file.name})이 학습 때와 같은지는 확인하지 못했습니다")
    # A photo the folds file does not list counts as a training photo (the safe side).
    out["n_train_overlap"] = sum(1 for sid in sample_of.values() if fold_of.get(sid) != holdout)
    return out


def overlap_problems(overlap):
    """Why these photos must not be scored with this model; empty when nothing is known against it."""
    if overlap["n_train_overlap"]:
        return [f"채점할 사진 {overlap['n_photos']}장 가운데 {overlap['n_train_overlap']}장이 이 모델의 학습 사진입니다 "
                f"(학습 분할 {overlap['adapter_split']}, {overlap['source']})"]
    if overlap["folds_check"] == "changed":
        return list(overlap["notes"])
    return []


class Recorder:
    """raw.jsonl: appended batch by batch so an interrupted run keeps what it has."""

    def __init__(self, path):
        self.path = Path(path)
        self.records = {}
        self.fusion_said = set()             # A·B fusion fallback reasons already printed
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").split("\n"):
                try:
                    record = json.loads(line)
                except ValueError:           # a half-written last line
                    continue
                if isinstance(record, dict) and isinstance(record.get("image_id"), str):
                    self.records[record["image_id"]] = record
            self.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.records.values()),
                                 encoding="utf-8")

    def add(self, records):
        with self.path.open("a", encoding="utf-8") as handle:
            for record in records:
                self.records[record["image_id"]] = record
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def _fusion_on(generator):
    return getattr(generator, "fusion", None) is not None


def _percode_fusion(cfg):
    """fusion_mode / fusion_codes (Q15) for the signature, run.json and summary.json, each only when it is
    not the default ("prob", []), so the runs made before keep their signature."""
    out = {}
    if getattr(cfg, "fusion_mode", "prob") != "prob":
        out["fusion_mode"] = cfg.fusion_mode
    if getattr(cfg, "fusion_codes", None):
        out["fusion_codes"] = cfg.fusion_codes
    return out


def _fusion_fields(generator, out=None):
    """probe_probs and fused_probs for a raw.jsonl line, only when the generator applies A·B fusion
    (a run without it keeps the lines it always had)."""
    if not _fusion_on(generator):
        return {}
    return {"probe_probs": getattr(out, "probe_probs", None), "fused_probs": getattr(out, "fused_probs", None)}


def run_batch(generator, batch, cfg, max_time, label, grid_of, recorder):
    """One generate call; a batch that raises is halved and retried, as the runner does."""
    started = time.perf_counter()
    try:
        outs = generator.generate(list(batch), cfg.max_new_tokens, max_time)
        if len(outs) != len(batch):
            raise RuntimeError(f"generate() returned {len(outs)} outputs for {len(batch)} photos")
    except Exception as exc:
        seconds = time.perf_counter() - started
        note = f"{type(exc).__name__}: {exc}"[:300]
        if len(batch) == 1:
            print(f"  배치 {label}: 사진 1장 실패 ({note})", flush=True)
            recorder.add([{"image_id": batch[0][0], "text": None, "header_probs": None, "n_new_tokens": 0,
                           "hit_cap": False, "error": note, "grid": grid_of.get(batch[0][0]), "batch": label,
                           "batch_size": 1, "batch_seconds": round(seconds, 4), "padded": None, "prompt_tokens": None,
                           **_fusion_fields(generator)}])
            return
        middle = (len(batch) + 1) // 2
        print(f"  배치 {label}: {len(batch)}장 실패 ({note}) → {middle}장 + {len(batch) - middle}장으로 나눠 다시 시도", flush=True)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        run_batch(generator, batch[:middle], cfg, max_time, label + "a", grid_of, recorder)
        run_batch(generator, batch[middle:], cfg, max_time, label + "b", grid_of, recorder)
        return
    seconds = time.perf_counter() - started
    stats = getattr(generator, "last_stats", None) or {}
    recorder.add([{"image_id": image_id, "text": out.text, "header_probs": out.header_probs,
                   "n_new_tokens": out.n_new_tokens, "hit_cap": out.hit_cap, "error": out.error,
                   "grid": grid_of.get(image_id), "batch": label, "batch_size": len(batch),
                   "batch_seconds": round(seconds, 4), "padded": stats.get("padded"),
                   "prompt_tokens": stats.get("prompt_tokens"), **_fusion_fields(generator, out)}
                  for (image_id, _path), out in zip(batch, outs)])
    longest = max((out.n_new_tokens for out in outs), default=0)
    fallback = stats.get("fusion_fallback") if _fusion_on(generator) else ""
    print(f"  배치 {label}: {len(batch)}장 {seconds:.1f}초 · 가장 긴 답 {longest}토큰 · "
          f"상한 도달 {sum(out.hit_cap for out in outs)}장 · {'패딩 있음' if stats.get('padded') else '패딩 없음'}", flush=True)
    if fallback and fallback not in recorder.fusion_said:      # each reason once; the lines show the photos (probe_probs null)
        recorder.fusion_said.add(fallback)
        print(f"  주의: 배치 {label} 에서 A·B 결합값을 만들지 못해 머리줄 확률만으로 정했습니다 ({fallback})", flush=True)


def timing_summary(records, ids, batch_size):
    batches = {}
    for image_id in ids:
        record = records[image_id]
        batches[record["batch"]] = record
    seconds = [b["batch_seconds"] for b in batches.values()]
    tokens = [records[i]["n_new_tokens"] for i in ids]
    return {
        "n_photos": len(ids),
        "n_batches": len(batches),
        "n_padded_batches": sum(1 for b in batches.values() if b.get("padded")),
        "n_full_batches": sum(1 for b in batches.values() if b["batch_size"] == batch_size),
        "generate_seconds": round(sum(seconds), 2),
        "seconds_per_photo": round(sum(seconds) / len(ids), 3),
        "batch_seconds_median": round(statistics.median(seconds), 2),
        "batch_seconds_max": round(max(seconds), 2),
        "new_tokens_mean": round(statistics.fmean(tokens), 1),
        "new_tokens_max": max(tokens),
        "n_hit_cap": sum(1 for i in ids if records[i]["hit_cap"]),
        "n_no_text": sum(1 for i in ids if records[i]["text"] is None),
        "n_with_header_probs": sum(1 for i in ids if records[i]["header_probs"]),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if (args.input_dir is None) == (args.folds_file is None):
        raise SystemExit("--input-dir 또는 (--folds-file 과 --fold) 중 하나를 주세요")
    if args.folds_file is not None and args.fold is None:
        raise SystemExit("--folds-file 에는 --fold 가 필요합니다")

    if args.input_dir is not None:
        ids, path_of, truth_lines = folder_input(args.input_dir, args.truth)
        split = Path(args.input_dir).name
    else:
        ids, path_of, truth_lines = fold_input(args.folds_file, args.fold)
        split = f"{args.folds_file.stem}:fold{args.fold}"
        if args.truth:
            truth_lines = _read_jsonl(args.truth)
    if len(set(ids)) != len(ids):
        raise SystemExit("manifest 에 같은 image_id 가 두 번 이상 있습니다")
    if args.limit:
        ids = ids[:args.limit]
    if args.no_score:
        truth_lines = None
    if truth_lines is not None:
        wanted = set(ids)
        truth_lines = [row for row in truth_lines if row.get("image_id") in wanted]
        if len(truth_lines) != len(ids):
            raise SystemExit("정답 파일에 없는 사진이 있습니다")
    items = [(image_id, path_of[image_id]) for image_id in ids]

    meta = vlm.read_train_meta(args.adapter or args.model)        # a merged model carries a copy of the adapter's
    cfg = make_config(args, meta)
    if args.max_new_tokens == HEADER_ONLY:
        print(f"머리줄만 생성: 상한 {cfg.max_new_tokens}토큰 (이 모델 토크나이저로 센 머리줄 길이)", flush=True)
    problems = training_mismatches(cfg, meta)
    for problem in problems:
        print("주의: " + problem, file=sys.stderr, flush=True)
    if problems and not args.allow_prompt_mismatch:
        raise SystemExit("학습 조건과 다릅니다. 의도한 것이면 --allow-prompt-mismatch 를 붙이세요.")

    adapter_sha = _sha256_file(Path(cfg.adapter_dir) / "adapter_model.safetensors") if cfg.adapter_dir else None
    overlap = train_overlap(meta, ids, cfg.adapter_dir, adapter_sha)
    blockers = overlap_problems(overlap) if truth_lines is not None else []
    for problem in blockers:
        print("주의: " + problem, file=sys.stderr, flush=True)
    if blockers and not args.allow_train_overlap:
        raise SystemExit("학습에 쓴 사진으로 낸 점수는 검증 점수가 아닙니다. 어댑터를 학습할 때 쓴 분할 파일과 fold 로 "
                         "(--folds-file, --fold) 돌리세요. 시간·형식만 잴 때는 --no-score, 알고서 채점할 때는 "
                         "--allow-train-overlap 을 붙이세요.")
    if blockers:
        n = overlap["n_train_overlap"]
        split += f"+train{n}" if n else "+train_unknown"
    if truth_lines is not None:
        for note in overlap["notes"]:
            print("참고: " + note, flush=True)
    elif overlap["n_train_overlap"]:
        print(f"참고: 사진 {overlap['n_train_overlap']}장이 이 모델의 학습 사진입니다. 채점하지 않으므로 계속합니다", flush=True)

    out = args.out
    identity = {
        "ids": ids, "model": cfg.model_dir, "plan": args.plan, "pool_below": cfg.pool_below,
        "adapter": adapter_sha,
        "prompt": _sha256_file(cfg.prompt_file), "max_pixels": cfg.max_pixels, "min_pixels": cfg.min_pixels,
        "batch_size": cfg.batch_size, "max_new_tokens": cfg.max_new_tokens, "max_time": args.max_time,
        "include_rare_codes": cfg.include_rare_codes,
    }
    if getattr(cfg, "header_thresholds", None):     # only when set, so earlier runs keep their signature
        identity["header_thresholds"] = cfg.header_thresholds
    fusion_file = None
    if str(getattr(cfg, "fusion_probe", "") or "").strip():     # A·B fusion: likewise only when set
        fusion_file = vlm._under(paths.REPO, cfg.fusion_probe)
        identity["fusion_probe"] = _sha256_file(fusion_file) if Path(fusion_file).is_file() else None
        identity["fusion_weight_a"] = cfg.fusion_weight_a
    percode = _percode_fusion(cfg) if fusion_file is not None else {}
    identity.update(percode)                         # Q15: only when not the default, like the rest
    signature = _sha256_json(identity)
    run_file = out / "run.json"
    if run_file.is_file() and json.loads(run_file.read_text(encoding="utf-8")).get("signature") != signature:
        if not args.overwrite:
            raise SystemExit(f"{out} 에 다른 설정으로 만든 결과가 있습니다. 새 --out 을 쓰거나 --overwrite 를 붙이세요.")
        shutil.rmtree(out)
    (out / "input").mkdir(parents=True, exist_ok=True)
    run_record = {"signature": signature, "split": split, "n_photos": len(ids), "adapter": cfg.adapter_dir,
                  "prompt_file": cfg.prompt_file}
    if "header_thresholds" in identity:
        run_record["header_thresholds"] = cfg.header_thresholds
    if "fusion_probe" in identity:
        run_record.update(fusion_probe=cfg.fusion_probe, fusion_probe_sha256=identity["fusion_probe"],
                          fusion_weight_a=cfg.fusion_weight_a, **percode)
    run_file.write_text(json.dumps(run_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "input" / "manifest.jsonl").write_text(
        "".join(json.dumps({"image_id": i}) + "\n" for i in ids), encoding="utf-8")
    truth_path = out / "input" / "truth.jsonl"
    if truth_lines is not None:
        truth_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in truth_lines), encoding="utf-8")
    else:
        for stale in (truth_path, out / "score.json", out / "score.md"):    # from an earlier scored run in this folder
            stale.unlink(missing_ok=True)

    # ---- generate ---------------------------------------------------------------------------
    load_started = time.perf_counter()
    generator = vlm.load_generator(cfg, paths.REPO)
    load_seconds = time.perf_counter() - load_started
    print(f"모델 로드 {load_seconds:.1f}초 · 장치 {generator.device} · 사진 {len(ids)}장 · 배치 {cfg.batch_size} · "
          f"묶는 방법 {args.plan}(pool_below {cfg.pool_below}) · 헤더 확률 {'읽음' if generator.header else '없음'}", flush=True)
    for note in getattr(generator, "notes", []):
        print("  참고: " + note, flush=True)
    # Header thresholds (C9): the generator writes the Y/N header from them, and each photo keeps the
    # codes kw.rt.header.threshold_codes picks from its header_probs, as the runner does.
    forced = getattr(generator, "thresholds", None) is not None
    effective = header.effective_thresholds(cfg) if cfg.header_thresholds else None
    if cfg.header_thresholds:
        values = " · ".join(f"{code} {value:g}" for code, value in (effective or {}).items())
        print(("머리줄 임계값 적용: " if forced else "머리줄 임계값 미적용(생성기가 머리줄을 직접 쓰지 못함, 위 참고 줄): ")
              + (values or repr(cfg.header_thresholds)), flush=True)
    fusion_applied = _fusion_on(generator)
    if fusion_file is not None:
        if fusion_applied:
            fused_codes = generator.fusion.codes
            print(f"A·B 결합 적용: {generator.fusion.formula()} · "
                  + (f"결합 코드 {', '.join(fused_codes)} (나머지는 P(Y)만) · " if fused_codes else "")
                  + ("머리줄을 결합값으로 씁니다" if forced else "header_thresholds 가 없어 값만 기록합니다"), flush=True)
        else:
            print("A·B 결합 미적용(위 참고 줄): 머리줄 확률만 씁니다", flush=True)
    grid_of = {image_id: generator.grid_of(path) for image_id, path in items}
    if args.plan == "grid":
        batches = generator.plan_batches(items, cfg.batch_size)
    else:
        batches = [items[start:start + cfg.batch_size] for start in range(0, len(items), cfg.batch_size)]
    if sorted(i for batch in batches for i, _path in batch) != sorted(ids):
        raise SystemExit("배치 계획이 사진을 정확히 한 번씩 담지 않습니다")
    recorder = Recorder(out / "raw.jsonl")
    skipped = 0
    for number, batch in enumerate(batches, 1):
        if all(image_id in recorder.records for image_id, _path in batch):
            skipped += 1
            continue
        run_batch(generator, batch, cfg, args.max_time, f"{number:03d}", grid_of, recorder)
    if skipped:
        print(f"이전 실행에서 끝난 배치 {skipped}개는 건너뛰었습니다", flush=True)
    records = recorder.records
    timing = timing_summary(records, ids, cfg.batch_size)
    timing["load_seconds"] = round(load_seconds, 2)

    # ---- post-process, format check, score --------------------------------------------------------
    laws = LawIndex.load(args.laws if args.laws and Path(args.laws).is_file() else None)
    codes_by_id = None
    if forced and effective:
        limit = postprocess._settings(cfg)[1]          # max_hazards clamped to [1, 3], as the runner and postprocess do
        codes_by_id = {}
        for i in ids:
            probs = records[i].get("header_probs")
            if not (isinstance(probs, dict) and probs):
                continue
            fused = records[i].get("fused_probs") if fusion_applied else None     # A·B fusion, as the runner
            codes_by_id[i] = header.threshold_codes(fused if isinstance(fused, dict) and fused else probs, effective, limit)
    lines, post = postprocess.finalize(ids, {i: records[i]["text"] for i in ids}, cfg, laws, codes_by_id=codes_by_id or None)
    output_dir = out / "output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    submission = postprocess.write_submission(output_dir, lines)
    print(postprocess.format_summary(post), flush=True)
    report = formatcheck.check(out / "input", output_dir, codes="all" if cfg.include_rare_codes else "major",
                               laws_path=args.laws if args.laws and Path(args.laws).is_file() else None)
    (out / "formatcheck.json").write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(formatcheck.render(report), flush=True)

    scores = {"format_ok": bool(report.ok), "kit_valid": report.kit.valid, "kit_total": report.kit.total}
    if truth_lines is not None:
        idmap = paths.VAL_DIR / "idmap.csv"
        known = set()
        if idmap.is_file():
            with idmap.open(encoding="utf-8", newline="") as handle:
                known = {record["image_id"] for record in csv.DictReader(handle)}
        result = scoring.score([submission], truth_path, manifest_ids=ids,
                               idmap_path=idmap if known.issuperset(ids) else None)
        (out / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out / "score.md").write_text(scoring.format_markdown(result), encoding="utf-8")
        print(scoring.format_table(result), flush=True)
        scores.update({
            "headline": round(result["rule_score"], 2), "rule_score": result["rule_score"],
            "major8_score": result["major8_score"], "n_invalid": result["n_invalid"], "n_missing": result["n_missing"],
            "per_code": {code: {k: row[k] for k in ("f1", "tp", "fp", "fn", "support", "predicted")}
                         for code, row in result["per_code"].items()},
            "risk_agreement": result["risk_agreement"],
        })
        for problem in blockers:
            print("주의: 이 점수는 검증 점수가 아닙니다. " + problem, flush=True)
    else:
        print("채점하지 않았습니다 (--no-score)" if args.no_score else "정답 파일이 없어 채점은 건너뜁니다", flush=True)
    scores["n_train_overlap"] = overlap["n_train_overlap"]
    scores["timing"] = timing
    scores["postprocess"] = {k: post[k] for k in ("n_hazard", "n_no_visible", "n_missing_output", "n_parse_failed",
                                                  "n_salvaged", "n_fell_back_to_no_visible", "n_clipped",
                                                  "n_header_used", "n_filled_from_header", "n_header_body_conflict",
                                                  "n_override_used", "n_filled_from_override", "n_items_dropped")
                             if k in post}
    summary = {"split": split, "scores": scores, "train_overlap": overlap, "config": {
        "model": cfg.model_dir, "adapter": cfg.adapter_dir, "prompt_file": cfg.prompt_file,
        "batch_size": cfg.batch_size, "max_new_tokens": cfg.max_new_tokens, "max_time": args.max_time,
        "max_pixels": cfg.max_pixels, "min_pixels": cfg.min_pixels, "plan": args.plan, "pool_below": cfg.pool_below,
        "include_rare_codes": cfg.include_rare_codes, "train_meta": meta, "signature": signature}}
    if cfg.header_thresholds:                       # only when set, like the signature
        summary["config"].update(header_thresholds=cfg.header_thresholds, header_thresholds_effective=effective,
                                 header_forced=forced)
    if fusion_file is not None:                     # only when set, like the signature
        summary["config"].update(fusion_probe=cfg.fusion_probe, fusion_probe_sha256=identity["fusion_probe"],
                                 fusion_weight_a=cfg.fusion_weight_a, **percode, fusion_applied=fusion_applied)
        timing["n_with_probe_probs"] = sum(1 for i in ids if records[i].get("probe_probs"))
        timing["n_with_fused_probs"] = sum(1 for i in ids if records[i].get("fused_probs"))
    if getattr(generator, "notes", None):
        summary["config"]["generator_notes"] = list(generator.notes)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"생성 {timing['generate_seconds']:.1f}초 (사진당 {timing['seconds_per_photo']:.2f}초) · 배치 {timing['n_batches']}개 "
          f"(패딩 있는 배치 {timing['n_padded_batches']}개) · 상한 도달 {timing['n_hit_cap']}장 · "
          f"출력 없음 {timing['n_no_text']}장 · 헤더 확률 {timing['n_with_header_probs']}장", flush=True)

    spent = None
    if args.units_before is not None and args.units_after is not None:
        spent = round(args.units_before - args.units_after, 3)
    explog.append(experiment=args.experiment, config=summary["config"], seed=None, split=split, scores=scores,
                  duration_sec=time.perf_counter() - started, compute_units=spent, notes=args.notes,
                  path=args.log_file, run_dir=str(out), units_before=args.units_before, units_after=args.units_after,
                  train_overlap=overlap)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
