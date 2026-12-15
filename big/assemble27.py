"""The 27B submission folder (branch big-exl3): the mainline folder of tools/assemble_submission.py with the
ExLlamaV3 runner swapped in. Nothing of the mainline is changed; its assembler is called as it is.

    python -m big.assemble27 --out dist/sub27 --model-dir EXL3_DIR --adapter-dir RUN/epoch-3 \
        --wheel-dir WH (big/build_wheelhouse.py --out WH: WH/wheelhouse/, WH/requirements.lock) \
        --triton-cache-tar triton_cache.tar --thresholds THRESHOLDS.json [--yn-head yn_head.safetensors] \
        [--concurrency 16] [--caselib submission_v1t/caselib_v2.json] [--laws laws.jsonl] [--link hard] [--force]

Folder (what goes into the ZIP):
    main.py              big/main.py (the usual main.py, with kw.rt.runner building the ExLlamaV3 generator)
    base_main.py         submission_template/main.py, unchanged
    big/                 __init__.py, exl3gen.py
    kw/, laws.jsonl, system_prompt.txt, caselib.json, README.md, assets.json, kw_config.json
                         as tools/assemble_submission.py writes them (text mode caselib2, header thresholds)
    model/               the EXL3 folder,  adapter/  the PEFT adapter (LoRA applied at run time, safe path)
    exl3_config.json     concurrency, adapter, Triton cache, exact_yn_head
    requirements.lock, wheelhouse/   ExLlamaV3 1.6.7 and its 11 dependencies (replace the template's)
    triton_cache.tar     filled inside the scoring image (big/sandbox_rehearse.sh)
    yn_head.safetensors  optional: the original lm_head rows of " Y" / " N" (exl3gen exact_yn_head)

Checks before returning: the mainline assembler's (assets, config keys, thresholds, casebook articles), every
.py compiles, every requirements.lock line matches a wheel's sha256, exl3_config.json holds only exl3gen keys.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import assemble_submission as asm  # noqa: E402

BIG = REPO / "big"
PROMPT = REPO / "prompts" / "system_prompt_v1c_h.txt"
CASELIB = REPO / "submission_v1t" / "caselib_v2.json"
ASSETS = BIG / "assets27.template.json"
README = BIG / "README27.md"


PROMPT_TEXT_TOKENS = 680   # system prompt + chat frame + user text around the photo (619 measured on final27) + margin


def pixel_settings(adapter_dir):
    """(kw_config extra, exl3_config extra) that make the runtime see photos as the adapter was trained (branch
    next-train, candidate C2): the adapter's kw_train_meta.json min/max pixels when they differ from RuntimeConfig's
    defaults, and then a paged-cache estimate large enough for the longest prompt (text + max visual tokens).
    Nothing for an adapter trained at the defaults (B0), so its folder is the one assembled before."""
    from kw.rt.config import RuntimeConfig
    meta_path = Path(adapter_dir) / "kw_train_meta.json" if adapter_dir else None
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path and meta_path.is_file() else {}
    default = RuntimeConfig()
    config, settings = {}, {}
    for name in ("min_pixels", "max_pixels"):
        if meta.get(name) and int(meta[name]) != int(getattr(default, name)):
            config[name] = int(meta[name])
    if "max_pixels" in config:
        from big import exl3gen
        max_tokens = config["max_pixels"] // (32 * 32)
        settings["prompt_tokens_estimate"] = max(int(exl3gen.DEFAULTS["prompt_tokens_estimate"]), PROMPT_TEXT_TOKENS + max_tokens)
    return config, settings


def build(out, model_dir, adapter_dir, wheel_dir, triton_cache_tar, thresholds, yn_head=None, concurrency=16,
          caselib=CASELIB, laws=None, link="copy", force=False, batch_size=50, max_new_tokens=600, assets_json=ASSETS,
          tune_cache=None):
    from big import exl3gen
    config = {"model_dir": "model", "adapter_dir": "adapter" if adapter_dir else "", "prompt_file": "system_prompt.txt",
              "laws_file": "laws.jsonl", "batch_size": int(batch_size), "max_new_tokens": int(max_new_tokens),
              "header_thresholds": thresholds, "text_mode": "caselib2", "caselib_file": "caselib.json"}
    pixel_config, pixel_exl3 = pixel_settings(adapter_dir)
    config.update(pixel_config)
    report = asm.assemble(out, model_dir=model_dir, adapter_dir=adapter_dir, prompt=PROMPT, laws=laws,
                          assets_json=assets_json, config=config, link=link, force=force, with_wheelhouse=False,
                          readme=README, caselib=caselib)
    out = Path(report["out"])
    shutil.copyfile(asm.TEMPLATE / "main.py", out / "base_main.py")
    shutil.copyfile(BIG / "main.py", out / "main.py")
    (out / "big").mkdir(exist_ok=True)
    for name in ("__init__.py", "exl3gen.py"):
        shutil.copyfile(BIG / name, out / "big" / name)
    wheel_dir = Path(wheel_dir)
    shutil.copyfile(wheel_dir / "requirements.lock", out / "requirements.lock")
    if (out / "wheelhouse").exists():
        shutil.rmtree(out / "wheelhouse")
    shutil.copytree(wheel_dir / "wheelhouse", out / "wheelhouse")
    n_locked = asm.check_wheelhouse(out)
    report["notes"] = [n for n in report["notes"] if not n.startswith("wheelhouse/ 를 넣지 않았습니다")]
    shutil.copyfile(triton_cache_tar, out / "triton_cache.tar")
    settings = {"model_dir": "model", "adapter_dir": config["adapter_dir"], "concurrency": int(concurrency),
                "triton_cache_tar": "triton_cache.tar", "lora_safe": True,
                "exact_yn_head": "yn_head.safetensors" if yn_head else "",
                "tune_cache": "coop_autotune_v1.bin" if tune_cache else ""}
    settings.update(pixel_exl3)
    unknown = sorted(set(settings) - set(exl3gen.DEFAULTS))
    if unknown:
        raise asm.AssembleError(f"exl3_config.json: unknown keys {unknown}")
    if yn_head:
        shutil.copyfile(yn_head, out / "yn_head.safetensors")
    if tune_cache:
        shutil.copyfile(tune_cache, out / "coop_autotune_v1.bin")
    (out / "exl3_config.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
    for relative in asm._files(out):
        if relative.suffix == ".py":
            compile((out / relative).read_text(encoding="utf-8"), str(relative), "exec")
    files = asm._files(out)
    report.update(n_files=len(files), bytes=sum((out / r).stat().st_size for r in files), n_locked_wheels=n_locked,
                  exl3_config=settings)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="27B submission folder (ExLlamaV3)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path)
    p.add_argument("--wheel-dir", type=Path, required=True)
    p.add_argument("--triton-cache-tar", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, required=True, help="JSON {code: threshold} (or a file with header_thresholds)")
    p.add_argument("--yn-head", type=Path)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--caselib", type=Path, default=CASELIB)
    p.add_argument("--laws", type=Path)
    p.add_argument("--link", choices=("copy", "hard"), default="copy")
    p.add_argument("--force", action="store_true")
    p.add_argument("--tune-cache", type=Path, help="coop_autotune_v1.bin made on an L4 by big/tune_probe.py (fixed GEMM picks)")
    p.add_argument("--assets-json", type=Path, default=ASSETS, help="filled assets.json (default: the template)")
    p.add_argument("--zip", type=Path, help="also write this ZIP (tools/pack_zip.write_zip) and run pack_zip's checks on it")
    args = p.parse_args(argv)
    data = json.loads(args.thresholds.read_text(encoding="utf-8"))
    thresholds = data.get("header_thresholds", data) if isinstance(data, dict) else data
    try:
        report = build(args.out, args.model_dir, args.adapter_dir, args.wheel_dir, args.triton_cache_tar, thresholds,
                       yn_head=args.yn_head, concurrency=args.concurrency, caselib=args.caselib, laws=args.laws,
                       link=args.link, force=args.force, assets_json=args.assets_json, tune_cache=args.tune_cache)
    except asm.AssembleError as exc:
        raise SystemExit(f"조립 실패: {exc}")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, ensure_ascii=False, indent=1))
    if args.zip:
        from tools import pack_zip
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        pack_zip.write_zip(report["out"], args.zip)
        checked = pack_zip.check_zip(args.zip)
        # kw/rt/vlm.py imports peft inside the transformers loader, which this submission never calls (main.py
        # swaps in the ExLlamaV3 generator; the 11/29 scoring-image rehearsal ran without peft). Only that line
        # is moved to the warnings; every other import problem still fails the check.
        lazy = [x for x in checked.problems if x.check == "imports" and x.where.startswith("kw/rt/vlm.py")
                and "peft" in (x.where + " " + x.message)]
        for x in lazy:
            checked.problems.remove(x)
            checked.warnings.append(f"{x.where}: {x.message} (ExLlamaV3 제출에서는 부르지 않는 transformers 경로)")
        pack_zip.print_report(checked, f"{args.zip.name} 점검")
        return 0 if not checked.problems else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
