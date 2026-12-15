"""Fold validation on the EXL3 model: kw.infer_val with the ExLlamaV3 generator of big.exl3gen (branch big-exl3).

    python -m big.exl3_val --exl3-model /work/sub/model --exl3-adapter RUN/epoch-3 [--concurrency 16] \
        [--exact-yn-head yn_head.safetensors] [--lora-count] -- \
        --folds-file splits/folds_v1_k3_seed42.json --fold 0 --adapter RUN/epoch-3 --model /work/sub/model \
        --out runs/<name>/val_e3_exl3 --max-new-tokens header

Everything after "--" goes to kw.infer_val unchanged, so the raw.jsonl (header_probs per photo), run.json,
summary.json and the scoring are the transformers validation's own; only the generator is swapped. The
generator settings come from the flags above (as KW_EXL3_* variables, read by big.exl3gen.read_settings),
and the statistics (timing, Triton builds, LoRA coverage) go to <out>/exl3_stats.json.

Header-only and without header_thresholds in the config, the header is the model's own (no forcing): the same
measurement as the fold-0 bf16 runs (val_e*_hdr), which is the reference for 03_계획/양자화_로직.md 4절.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        cut = argv.index("--")
        argv, rest = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser(description="kw.infer_val with the ExLlamaV3 generator")
    p.add_argument("--exl3-model", type=Path, required=True, help="EXL3 model folder")
    p.add_argument("--exl3-adapter", type=Path, help="PEFT adapter folder (LoRA applied at run time, safe path)")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--exact-yn-head", type=Path, help="safetensors with the original y/n rows of lm_head (2-1)")
    p.add_argument("--lora-count", action="store_true", help="count LoRA calls per module (decode coverage)")
    p.add_argument("--triton-cache-tar", default="", help="tar to unpack into TRITON_CACHE_DIR first")
    args = p.parse_args(argv)
    if "--out" not in rest:
        raise SystemExit("kw.infer_val needs --out after --")
    out = Path(rest[rest.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)

    env = {"MODEL_DIR": str(args.exl3_model.resolve()), "CONCURRENCY": str(args.concurrency),
           "TRITON_CACHE_TAR": str(args.triton_cache_tar), "STATS_FILE": str((out / "exl3_stats.json").resolve()),
           "ADAPTER_DIR": str(args.exl3_adapter.resolve()) if args.exl3_adapter else "",
           "EXACT_YN_HEAD": str(args.exact_yn_head.resolve()) if args.exact_yn_head else "",
           "LORA_COUNT": "1" if args.lora_count else "0", "LORA_SAFE": "1", "WARM_NO_STOP": "0"}
    for key, value in env.items():
        os.environ["KW_EXL3_" + key] = value

    from big import exl3gen
    from kw.rt import vlm
    vlm.load_generator = exl3gen.load_generator          # kw.infer_val calls vlm.load_generator(cfg, REPO)
    from kw import infer_val
    return infer_val.main(rest)


if __name__ == "__main__":
    sys.exit(main())
