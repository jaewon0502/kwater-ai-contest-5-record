"""Q21: the QLoRA path of kw.train_lora end to end on the tiny model, before the 8B is loaded (seconds on a GPU).

    python tools/q21_qlora_check.py [--json OUT.json]            CUDA + bitsandbytes: the 4-bit path
    python tools/q21_qlora_check.py --no-quant                   any machine: the same steps on the plain model

Steps, each the call kw.train_lora makes: load_model_4bit (QLORA_4BIT) on the tiny random Qwen3-VL
(kw.tiny_model, built from the base model's config and tokenizer files only), count the bitsandbytes
Linear4bit layers (language-model projections only; the vision tower and lm_head must stay unquantized),
get_peft_model(LORA), enable_input_require_grads, gradient checkpointing (use_reentrant False), one
encode_training_sample on a synthetic image (no competition photo), forward + backward + one AdamW step;
every LoRA weight must get a finite gradient and some must be non-zero. Then save_pretrained, and the saved
adapter is loaded with kw.rt.vlm.load_model on the unquantized base (bf16 on CUDA, the validation path) and
scored on the same sample. Prints one JSON line; exit code 0 only when every check holds. Dev-only (not shipped).
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kw import tiny_model, train_lora  # noqa: E402
from kw.rt import vlm  # noqa: E402

MIN_PIXELS, MAX_PIXELS = 16 * 32 * 32, 64 * 32 * 32
ANSWER = 'fall_height: N\nslip_trip: Y\n{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥에 자재가 있다."}]}'


def _image():
    from PIL import Image
    import random
    rng = random.Random(0)
    image = Image.new("RGB", (320, 240))
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(320 * 240)])
    return image


def check(no_quant=False, work=None):
    import torch
    from peft import LoraConfig, get_peft_model
    started = time.perf_counter()
    report = {"ok": False, "mode": "plain" if no_quant else "4bit", "bitsandbytes": train_lora.bitsandbytes_version(),
              "problems": []}
    work = Path(work or tempfile.mkdtemp(prefix="q21_qlora_"))
    tiny = tiny_model.ensure(work / "tiny")
    if no_quant:
        model, processor = vlm.load_model(tiny, None, MIN_PIXELS, MAX_PIXELS, allow_cpu=True)
    else:
        model, processor = train_lora.load_model_4bit(tiny, MIN_PIXELS, MAX_PIXELS)
    device = next(model.parameters()).device
    quantized = [name for name, module in model.named_modules() if type(module).__name__ == "Linear4bit"]
    report["n_linear4bit"] = len(quantized)
    report["n_linear4bit_outside_language_model"] = sum(1 for n in quantized if ".language_model." not in n)
    if not no_quant and (not quantized or report["n_linear4bit_outside_language_model"]):
        report["problems"].append("Linear4bit layers are missing or found outside the language model")
    model = get_peft_model(model, LoraConfig(**train_lora.LORA))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    report["n_lora_tensors"] = len(trainable)
    report["lora_dtypes"] = sorted({str(p.dtype) for _n, p in trainable})
    if not trainable or not all("lora_" in n and "language_model" in n for n, _p in trainable):
        report["problems"].append("trainable parameters are not exactly the language-model LoRA weights")
    batch = train_lora.encode_training_sample(processor, "현장사진을 평가한다.", vlm.USER_TEXT, ANSWER, _image()).to(device)
    model.train()
    loss = model(**batch, use_cache=False).loss
    loss.backward()
    grads = [p.grad for _n, p in trainable]
    report["loss_train"] = float(loss.detach())
    report["n_lora_with_grad"] = sum(g is not None for g in grads)
    report["n_lora_nonzero_grad"] = sum(g is not None and bool((g != 0).any()) for g in grads)
    if report["n_lora_with_grad"] != len(trainable) or not all(bool(torch.isfinite(g).all()) for g in grads if g is not None):
        report["problems"].append("a LoRA weight has no gradient or a non-finite one")
    if report["n_lora_nonzero_grad"] == 0:
        report["problems"].append("every LoRA gradient is zero")
    optim = torch.optim.AdamW([p for _n, p in trainable], lr=1e-3)
    optim.step()
    adapter = work / "adapter"
    model.save_pretrained(adapter)
    from safetensors.torch import load_file
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    report["n_saved_tensors"] = len(saved)
    if len(saved) != len(trainable) or not all(".lora_A." in k or ".lora_B." in k for k in saved):
        report["problems"].append("the saved adapter is not the LoRA weights alone")
    del model, optim
    if device.type == "cuda":
        report["peak_gib_4bit_step"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        torch.cuda.empty_cache()
    plain, processor = vlm.load_model(tiny, adapter, MIN_PIXELS, MAX_PIXELS, allow_cpu=True)   # bf16 on CUDA
    loaded = sum(1 for n, _p in plain.named_parameters() if "lora_" in n)
    report["n_loaded_on_plain_base"] = loaded
    report["plain_base_dtype"] = str(next(plain.parameters()).dtype)
    if loaded != len(saved):
        report["problems"].append("the adapter did not load completely on the unquantized base")
    with torch.inference_mode():
        report["loss_plain_base"] = float(plain(**train_lora.encode_training_sample(
            processor, "현장사진을 평가한다.", vlm.USER_TEXT, ANSWER, _image()).to(next(plain.parameters()).device),
            use_cache=False).loss)
    if not all(map(lambda v: v == v and abs(v) != float("inf"), (report["loss_train"], report["loss_plain_base"]))):
        report["problems"].append("non-finite loss")
    report["ok"] = not report["problems"]
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["torch"] = torch.__version__
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="QLoRA 경로를 초소형 모델로 끝까지 점검한다 (Q21)")
    p.add_argument("--no-quant", action="store_true", help="양자화 없이 같은 단계 (CUDA·bitsandbytes 가 없는 곳)")
    p.add_argument("--work", type=Path, help="초소형 모델과 어댑터를 둘 폴더 (기본: 임시 폴더)")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    report = check(args.no_quant, args.work)
    line = json.dumps(report, ensure_ascii=False)
    if args.json:
        args.json.write_text(line + "\n", encoding="utf-8")
    print("QLORA_CHECK " + line, flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
