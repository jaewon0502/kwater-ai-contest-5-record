"""Run a kw module with the model spread over every visible GPU (servers without one >= 70 GiB card).

    python -m kw.gpu_split [--headroom-gib 6] -- kw.train_lora --model ... (the usual arguments)
    python -m kw.gpu_split -- kw.infer_val --model ... --adapter ...

kw.rt.vlm.load_model and kw.train_lora put the whole model on GPU 0 (device_map {"": 0}). This wrapper changes only
that argument, for this process: from_pretrained(..., device_map={"": 0}) becomes device_map="auto" with
max_memory = each GPU's free memory minus --headroom-gib (activations, the output layer's logits and the CUDA context
need room on every card). Layers are not cut (the model's _no_split_modules); the GPUs run one after the other, so a
step takes about as long as on one card of the same kind, plus the copies between cards. Arithmetic is the same bf16
per layer; results are not promised bit-identical to one card. Other from_pretrained calls are left alone.

At exit it prints the peak memory of every GPU (kw.train_lora reports GPU 0 only).
kw.train_lora --answer-logits-only and --decision-mix are refused here: they index the logits with a tensor that sits on
GPU 0 while the logits come out of the last GPU (the default loss and --ext-heads are device-safe).
Not tested on a multi-GPU machine: the Mac tests check the argument rewrite only (tests/test_ext27.py).
Dev-only (not shipped); the runtime (kw/rt) is not touched.
"""
import argparse
import atexit
import runpy
import sys

SINGLE = {"": 0}


def max_memory_map(free_bytes, headroom_gib):
    """{gpu index: "<n>GiB"} from free bytes per GPU; ValueError if a card would get less than 1 GiB."""
    out = {}
    for index, free in enumerate(free_bytes):
        gib = int(free / 2 ** 30 - headroom_gib)
        if gib < 1:
            raise ValueError(f"GPU {index}: 여유 {free / 2 ** 30:.1f}GiB 에서 {headroom_gib}GiB 를 빼면 남는 것이 없습니다")
        out[index] = f"{gib}GiB"
    return out


def rewrite(kwargs, max_memory):
    """from_pretrained keyword arguments with the single-GPU placement replaced; anything else is returned as is."""
    if kwargs.get("device_map") != SINGLE:
        return kwargs
    return dict(kwargs, device_map="auto", max_memory=dict(max_memory))


def install(max_memory):
    """Patch transformers' AutoModelForImageTextToText.from_pretrained for this process."""
    from transformers import AutoModelForImageTextToText
    original = AutoModelForImageTextToText.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        return original(cls, *args, **rewrite(kwargs, max_memory))

    AutoModelForImageTextToText.from_pretrained = classmethod(from_pretrained)


def _report_peaks():
    import torch
    if torch.cuda.is_available():
        peaks = [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]
        print(f"gpu_split: GPU별 최대 할당 GiB {peaks}", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("사용법: python -m kw.gpu_split [--headroom-gib N] -- <모듈> <인자...>")
    cut = argv.index("--")
    p = argparse.ArgumentParser(prog="kw.gpu_split")
    p.add_argument("--headroom-gib", type=float, default=6.0)
    p.add_argument("--min-gpus", type=int, default=2)
    args = p.parse_args(argv[:cut])
    module, rest = argv[cut + 1], argv[cut + 2:]
    unsafe = sorted({"--answer-logits-only", "--decision-mix"} & {a.split("=", 1)[0] for a in rest})
    if module == "kw.train_lora" and unsafe:
        raise SystemExit(f"kw.gpu_split 에서는 {unsafe} 를 쓸 수 없습니다 (로짓과 색인이 다른 GPU에 있음)")
    import torch
    n = torch.cuda.device_count()
    if n < args.min_gpus:
        raise SystemExit(f"GPU 가 {n}장입니다. 나눠 올리려면 {args.min_gpus}장 이상이어야 합니다")
    free = [torch.cuda.mem_get_info(i)[0] for i in range(n)]
    max_memory = max_memory_map(free, args.headroom_gib)
    print(f"gpu_split: {n}장, max_memory {max_memory}", flush=True)
    install(max_memory)
    atexit.register(_report_peaks)
    sys.argv = [module] + rest
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
