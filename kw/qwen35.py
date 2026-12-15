"""Qwen/Qwen3.5-4B as a second base model (plan Q21 ②): the pinned files, the checks the plan asks for.
With KW_QWEN35_MODEL=27b the same commands act on Qwen/Qwen3.8-27B (large-model branch big-exl3).

Needs transformers >= 5.2 for anything that builds the model (the tokenizer alone also loads with
4.57.1). On the Mac use a separate virtual environment (colab/setup_env_q35.sh lists the pinned set);
on Colab colab/setup_env_q35.sh installs it into /content/kw_site_q35. Dev-only (not shipped).

    python -m kw.qwen35 fetch-meta [--out models/Qwen3.5-4B-meta]
        config / tokenizer / processor / chat-template files of the pinned revision; never the weights.
    python -m kw.qwen35 download --out /content/models/Qwen3.5-4B --assets KEEP/assets.json
        Colab: the whole pinned revision (9.3GB of weights) from the Hub, every file's bytes and sha256
        checked against the Hub's LFS hashes, recorded in assets.json with the licence. Idempotent.
    python -m kw.qwen35 lora-report [--model DIR]
        the LoRA targets of kw.train_lora on the model built from config.json on the meta device (no
        weights): LoRA modules per layer type and the trainable parameter count. Exit 2 when a layer's
        token mixer would get no LoRA (the check kw.train_lora repeats before training).
    python -m kw.qwen35 header-length [--model DIR] [--include-rare-codes]
        the Y/N header's token count under this tokenizer (prints the number only).
    python -m kw.qwen35 prompt [--model DIR] [--prompt-file F]
        the rendered generation prompt (enable_thinking=False) and its token count.
    python -m kw.qwen35 text-report --raw RUN/raw.jsonl --n 25 --out KEEP/korean_25.json
        Korean sentences of the first n photos (sorted image ids) with automatic counts: Hanja (CJK
        ideographs), repetition / looping, thinking traces, answers cut at the token cap.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from kw import paths

# Pinned qwen3_5-class models. KW_QWEN35_MODEL picks one ("4b" by default, so every 4B command and test
# is unchanged); "27b" is the large-model branch (big-exl3, 02_검증/큰모델_실행가능성.md): the bf16 original
# that LoRA is trained on, 55.59GB in 18 shards, the same architecture class with 64 layers (48 Gated
# DeltaNet + 16 full attention).
MODELS = {
    "4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "Qwen3.5-4B"),    # 26번 문서 1순위, 2026-02-27
    "27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "Qwen3.8-27B"),  # 27번 문서 추천 1, 2026-08-05
}
SELECTED = os.environ.get("KW_QWEN35_MODEL", "4b").strip().lower() or "4b"
if SELECTED not in MODELS:
    raise SystemExit(f"KW_QWEN35_MODEL 은 {sorted(MODELS)} 중 하나여야 합니다: {SELECTED!r}")
REPO_ID, REVISION, _SHORT = MODELS[SELECTED]
LICENSE = "Apache-2.0"
MIN_TRANSFORMERS = (5, 2, 0)
META_FILES = (
    "config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "preprocessor_config.json", "video_preprocessor_config.json", "model.safetensors.index.json", "LICENSE",
)
META_DIR = Path(os.environ.get("KW_QWEN35_META") or paths.MODELS / f"{_SHORT}-meta")


def transformers_ok():
    """True when the installed transformers can build Qwen3.5 (>= 5.2.0)."""
    try:
        import transformers
    except ImportError:
        return False
    numbers = []
    for part in transformers.__version__.split(".")[:3]:
        digits = re.match(r"\d+", part)
        numbers.append(int(digits.group()) if digits else 0)
    return tuple(numbers) >= MIN_TRANSFORMERS


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------- files

def fetch_meta(out=META_DIR):
    """Download META_FILES of the pinned revision into out (skips files already there)."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import hf_hub_download
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in META_FILES:
        if not (out / name).is_file():
            hf_hub_download(REPO_ID, name, revision=REVISION, local_dir=str(out))
    return {name: (out / name).stat().st_size for name in META_FILES}


def _folder_bytes(folder):
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def download(out, assets_path, every=60.0):
    """The pinned revision into out, checked against the Hub's metadata, recorded in assets_path.

    Idempotent: when assets_path already records this revision and every file is there with the
    recorded size, nothing is downloaded. Prints a progress line every `every` seconds (the autopilot
    treats a silent log as a hung job)."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import HfApi, snapshot_download
    out, assets_path = Path(out), Path(assets_path)
    if assets_path.is_file():
        try:
            known = json.loads(assets_path.read_text(encoding="utf-8"))
        except ValueError:
            known = {}
        sizes = known.get("file_bytes") or {}
        if known.get("revision") == REVISION and sizes and all(
                (out / name).is_file() and (out / name).stat().st_size == size for name, size in sizes.items()):
            print(f"이미 받은 모델입니다: {out} ({sum(sizes.values()):,}바이트, assets {assets_path})", flush=True)
            return known
    info = HfApi().model_info(REPO_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise SystemExit(f"Hub 가 다른 리비전을 돌려줬습니다: {info.sha}")
    def lfs_sha(sibling):
        lfs = getattr(sibling, "lfs", None)
        if not lfs:
            return None
        return lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)

    expected = {s.rfilename: (s.size, lfs_sha(s)) for s in info.siblings}
    wanted = sorted(name for name in expected if name != ".gitattributes")
    total = sum(expected[name][0] or 0 for name in wanted)
    print(f"{REPO_ID}@{REVISION[:12]} 받기 시작: 파일 {len(wanted)}개, {total / 1e9:.2f}GB", flush=True)
    done = threading.Event()

    def progress():
        started = time.time()
        while not done.wait(every):
            have = _folder_bytes(out)
            print(f"  받는 중 {have / 1e9:.2f}/{total / 1e9:.2f}GB · {time.time() - started:.0f}초", flush=True)

    watcher = threading.Thread(target=progress, daemon=True)
    started = time.time()
    watcher.start()
    try:
        snapshot_download(REPO_ID, revision=REVISION, local_dir=str(out), allow_patterns=wanted)
    finally:
        done.set()
    seconds = time.time() - started
    sha, sizes, problems = {}, {}, []
    for name in wanted:
        path = out / name
        size, lfs = expected[name]
        if not path.is_file():
            problems.append(f"{name}: 없음")
            continue
        sizes[name] = path.stat().st_size
        sha[name] = _sha256(path)
        if size is not None and sizes[name] != size:
            problems.append(f"{name}: {sizes[name]}바이트, Hub {size}")
        if lfs and sha[name] != lfs:
            problems.append(f"{name}: sha256 {sha[name][:12]}, Hub LFS {lfs[:12]}")
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    card_license = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    record = {
        "added_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "kind": "model", "name": REPO_ID, "revision": REVISION, "source": f"https://huggingface.co/{REPO_ID}",
        "license": LICENSE, "gated": bool(getattr(info, "gated", False)),
        "license_evidence": f"HF API cardData.license {card_license!r} at the pinned revision; LICENSE file in the repo"
                            + (f" ({sizes.get('LICENSE')} bytes)" if "LICENSE" in sizes else " (missing)"),
        "local_path": str(out), "files": sorted(sizes), "file_bytes": sizes, "sha256": sha,
        "size_bytes": sum(sizes.values()), "download_seconds": round(seconds, 1),
        "verified_against_hub": not problems, "problems": problems,
        "use": "Q21 ② 기반 모델 맞비교 (fold 0, transformers 5.2.0, 별도 환경)",
    }
    assets_path.parent.mkdir(parents=True, exist_ok=True)
    assets_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"받음: {record['size_bytes']:,}바이트, {seconds:.0f}초, 라이선스 {card_license} → {assets_path}", flush=True)
    if problems:
        raise SystemExit("Hub 메타데이터와 다릅니다: " + "; ".join(problems))
    return record


# ----------------------------------------------------------------------------------------------- checks

def build_on_meta(model_dir):
    """The model class of model_dir/config.json, built on the meta device (no weights are read)."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    with torch.device("meta"):
        return AutoModelForImageTextToText.from_config(config)


def lora_report(model_dir):
    """kw.train_lora's LoRA targets applied to the meta-device model: (coverage dict, problems)."""
    from peft import LoraConfig, get_peft_model

    from kw import train_lora
    from kw.rt import vlm
    model = build_on_meta(model_dir)
    model_type = vlm.model_type_of(model)
    lora = train_lora.lora_settings(model_type)
    base_parameters = sum(p.numel() for p in model.parameters())
    model = get_peft_model(model, LoraConfig(**lora))
    coverage = train_lora.lora_coverage(model)
    coverage.update(model_type=model_type, base_parameters=base_parameters,
                    target_modules=lora["target_modules"], r=lora["r"], lora_alpha=lora["lora_alpha"])
    return coverage, train_lora.coverage_problems(coverage)


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)


def header_length(model_dir, include_rare_codes=False):
    from kw.rt import header
    from kw.rt.config import RuntimeConfig
    return header.header_token_count(load_tokenizer(model_dir), RuntimeConfig(include_rare_codes=include_rare_codes))


def rendered_prompt(model_dir, prompt_file, user_text=None):
    """(prefix text, its token count without the image tokens) as kw.rt.vlm builds it for this model."""
    from kw.rt import vlm
    processor = vlm.load_processor(model_dir)
    system_prompt = Path(prompt_file).read_text(encoding="utf-8")
    prefix = vlm.build_prefix(processor, system_prompt, user_text or vlm.USER_TEXT, vlm.model_type_of(model_dir))
    n_tokens = len(processor.tokenizer(prefix, add_special_tokens=False)["input_ids"])
    return prefix, n_tokens


def kernel_paths(model):
    """Which implementation the Gated DeltaNet layers of a loaded model use (fla kernels or the torch
    fallback of transformers), read from the first such layer."""
    import transformers
    from transformers.utils import import_utils
    layer = next((m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"), None)
    out = {"transformers": transformers.__version__,
           "fla_available": bool(getattr(import_utils, "is_flash_linear_attention_available", lambda: False)()),
           "causal_conv1d_available": bool(getattr(import_utils, "is_causal_conv1d_available", lambda: False)())}
    if layer is not None:
        def where(fn):
            return None if fn is None else f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', type(fn).__name__)}"
        out.update(norm=type(layer.norm).__name__, chunk=where(layer.chunk_gated_delta_rule),
                   recurrent=where(layer.recurrent_gated_delta_rule), conv1d=where(layer.causal_conv1d_fn),
                   conv1d_update=where(layer.causal_conv1d_update))
    return out


def jit_probe(model_dir, prompt_file, photos, max_new_tokens=8, allow_cpu=False):
    """Seconds of single-photo generate calls on photos [A, A, B, B] (two different grids) with whatever
    TRITON_CACHE_DIR is set (the session gives it an empty folder, as the scoring server's fresh /scratch):
    the first call of a grid minus the second is the Triton compile + autotune cost that shape pays."""
    import torch

    from kw.rt import vlm
    from kw.rt.config import RuntimeConfig
    cfg = RuntimeConfig()
    cfg.model_dir, cfg.adapter_dir, cfg.prompt_file = str(model_dir), "", str(prompt_file)
    cfg.allow_cpu = bool(allow_cpu)
    started = time.time()
    generator = vlm.load_generator(cfg, paths.REPO)
    load_seconds = time.time() - started
    cuda = torch.cuda.is_available()
    calls = []
    for path in (photos[0], photos[0], photos[1], photos[1]):
        if cuda:
            torch.cuda.synchronize()
        tick = time.time()
        out = generator.generate([(Path(path).stem, Path(path))], max_new_tokens, None)[0]
        if cuda:
            torch.cuda.synchronize()
        calls.append({"photo": Path(path).name, "grid": generator.grid_of(Path(path)), "seconds": round(time.time() - tick, 3),
                      "n_new_tokens": out.n_new_tokens, "error": out.error})
    cache = os.environ.get("TRITON_CACHE_DIR")
    n_cache_files = sum(len(files) for _r, _d, files in os.walk(cache)) if cache and os.path.isdir(cache) else None
    return {"load_seconds": round(load_seconds, 2), "calls": calls,
            "jit_seconds_first_grid": round(calls[0]["seconds"] - calls[1]["seconds"], 3),
            "jit_seconds_second_grid": round(calls[2]["seconds"] - calls[3]["seconds"], 3),
            "triton_cache_dir": cache, "triton_cache_files": n_cache_files,
            "kernels": kernel_paths(generator.model), "max_new_tokens": max_new_tokens}


def two_grids(model_dir, images_dir):
    """The first photo of images_dir (sorted) and the first one after it with another visual-token grid."""
    from kw.rt import vlm
    ip = vlm.load_processor(model_dir).image_processor
    rule = vlm.resize_rule(ip)
    first, first_grid = None, None
    for path in sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        grid = vlm.grid_for_size(*vlm.image_size(path), ip.patch_size, ip.merge_size,
                                 ip.size["shortest_edge"], ip.size["longest_edge"], rule)
        if first is None:
            first, first_grid = path, grid
        elif grid != first_grid:
            return [first, path]
    raise SystemExit(f"{images_dir} 에 격자가 다른 사진 두 장이 없습니다")


# ----------------------------------------------------------------------------------------------- Korean text

HANJA = re.compile("[㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff]")
HANGUL = re.compile("[가-힣]")
THINK = re.compile(r"</?think>|<think|think>", re.IGNORECASE)
LOOP = re.compile(r"(.{6,200}?)\1{2,}", re.DOTALL)      # a piece of 6..200 characters three times in a row
SENTENCE_END = re.compile(r"(?<=[.!?。])\s+|\n+")


def korean_fields(text):
    """[(field, string)] of the JSON answer's strings that contain Hangul or Hanja (evidence, prevention,
    scene_note, ...); falls back to the whole text after the header when the JSON does not parse."""
    if not isinstance(text, str):
        return []
    start = text.find("{")
    body = text[start:] if start >= 0 else text
    found = []

    def walk(value, key):
        if isinstance(value, str):
            if HANGUL.search(value) or HANJA.search(value):
                found.append((key, value))
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)

    try:
        walk(json.JSONDecoder().raw_decode(body)[0], "")
    except ValueError:
        if body.strip():
            found.append(("raw", body))
    return found


def text_checks(text, hit_cap=False):
    """Counts for one answer: Hanja characters, repeated sentences, looping runs, thinking traces."""
    text = text or ""
    sentences = [s.strip() for s in SENTENCE_END.split(text) if len(s.strip()) >= 8]
    repeated = len(sentences) - len(set(sentences))
    loops = [m.group(1) for m in LOOP.finditer(text) if m.group(1).strip()]
    return {
        "hanja": len(HANJA.findall(text)), "hanja_chars": "".join(sorted(set(HANJA.findall(text)))),
        "hangul": len(HANGUL.findall(text)), "repeated_sentences": repeated, "loop_runs": len(loops),
        "loop_examples": [piece[:40] for piece in loops[:3]], "thinking_marks": len(THINK.findall(text)),
        "hit_cap": bool(hit_cap), "chars": len(text),
    }


def fold_image_ids(folds_file, fold, idmap_path=None):
    """image_ids (data/val/idmap.csv) of the photos whose sample_id is in `fold` of folds_file."""
    import csv
    fold_of = json.loads(Path(folds_file).read_text(encoding="utf-8"))["fold_of"]
    idmap_path = Path(idmap_path) if idmap_path else paths.VAL_DIR / "idmap.csv"
    with idmap_path.open(encoding="utf-8", newline="") as handle:
        return {row["image_id"] for row in csv.DictReader(handle) if fold_of.get(row["sample_id"]) == int(fold)}


def text_report(raw_path, n=25, only_ids=None):
    """Korean sentences of the first n photos (sorted image_id) of a raw.jsonl, with per-photo and total
    counts; the totals over every photo of the file are added for reference. only_ids (a set) keeps the
    chosen n among those photos (e.g. the held-out fold, so the adapter never saw them)."""
    records = {}
    for line in Path(raw_path).read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("image_id"), str):
            records[record["image_id"]] = record
    ids = sorted(records)
    chosen = [i for i in ids if only_ids is None or i in only_ids]
    photos = []
    for image_id in chosen[:n]:
        record = records[image_id]
        text = record.get("text") or ""
        fields = korean_fields(text)
        korean = "\n".join(value for _key, value in fields)
        checks = text_checks(text, record.get("hit_cap"))
        checks["korean_chars"] = len(korean)
        photos.append({"image_id": image_id, "n_new_tokens": record.get("n_new_tokens"), "checks": checks,
                       "sentences": [{"field": key, "text": value} for key, value in fields]})

    def totals(items):
        keys = ("hanja", "repeated_sentences", "loop_runs", "thinking_marks")
        out = {k: sum(c[k] for c in items) for k in keys}
        out.update({f"photos_with_{k}": sum(1 for c in items if c[k]) for k in keys})
        out["photos_hit_cap"] = sum(1 for c in items if c["hit_cap"])
        out["photos"] = len(items)
        return out

    every = [text_checks(records[i].get("text") or "", records[i].get("hit_cap")) for i in ids]
    return {"raw": str(raw_path), "n": len(photos), "n_eligible": len(chosen), "filtered": only_ids is not None,
            "totals": totals([p["checks"] for p in photos]), "totals_all_photos": totals(every), "photos": photos}


# ----------------------------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen3.5-4B (Q21 ②) 파일 받기와 점검")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch-meta", help="설정·토크나이저 파일만 받는다 (가중치 없음)")
    p.add_argument("--out", type=Path, default=META_DIR)
    p = sub.add_parser("download", help="Colab: 고정 리비전 전체를 받고 assets.json 에 기록")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    for name in ("lora-report", "header-length", "prompt"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, default=META_DIR)
        if name == "header-length":
            p.add_argument("--include-rare-codes", action="store_true")
        if name == "lora-report":
            p.add_argument("--json", type=Path, help="결과를 이 파일에도 쓴다")
        if name == "prompt":
            p.add_argument("--prompt-file", type=Path, default=paths.REPO / "prompts" / "system_prompt_v1c_h.txt")
    p = sub.add_parser("text-report", help="한국어 문장과 한자·되풀이·생각 흔적 개수")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folds-file", type=Path, help="--fold 와 함께: 그 fold 사진(어댑터가 학습하지 않은 사진)에서만 고른다")
    p.add_argument("--fold", type=int)
    p = sub.add_parser("jit-probe", help="사진 한 장씩 generate 를 [A, A, B, B] 로 불러 Triton 컴파일 시간을 잰다")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, help="사진 폴더 (격자가 다른 두 장을 고른다)")
    p.add_argument("--prompt-file", type=Path, default=paths.REPO / "prompts" / "system_prompt_v1c_h.txt")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--allow-cpu", action="store_true", help="CUDA 없이 (초소형 모델 점검용)")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "fetch-meta":
        for name, size in fetch_meta(args.out).items():
            print(f"{name} {size:,}")
        return 0
    if args.command == "download":
        download(args.out, args.assets)
        return 0
    if args.command == "lora-report":
        coverage, problems = lora_report(args.model)
        from kw import train_lora
        train_lora.print_lora_coverage(coverage)
        print(f"모델 {coverage['model_type']} · 기반 파라미터 {coverage['base_parameters']:,}개 (meta 장치, 가중치 없음)", flush=True)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(dict(coverage, problems=problems), ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
        for problem in problems:
            print("문제: " + problem, file=sys.stderr, flush=True)
        return 2 if problems else 0
    if args.command == "header-length":
        print(header_length(args.model, args.include_rare_codes))
        return 0
    if args.command == "prompt":
        prefix, n_tokens = rendered_prompt(args.model, args.prompt_file)
        print(prefix, end="")
        print(f"\n--- 위 프롬프트: {n_tokens}토큰 (사진 자리표시 1개 포함, 사진 토큰 제외)", file=sys.stderr)
        return 0
    if args.command == "jit-probe":
        report = jit_probe(args.model, args.prompt_file, two_grids(args.model, args.images), args.max_new_tokens,
                           args.allow_cpu)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0
    if args.command == "text-report":
        only = None
        if args.folds_file is not None:
            if args.fold is None:
                parser.error("--folds-file 에는 --fold 가 필요합니다")
            only = fold_image_ids(args.folds_file, args.fold)
        report = text_report(args.raw, args.n, only)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"n": report["n"], "totals": report["totals"], "totals_all_photos": report["totals_all_photos"]},
                         ensure_ascii=False), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
