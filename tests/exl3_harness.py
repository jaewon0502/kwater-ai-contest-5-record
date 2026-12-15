"""Harness for tests/test_exl3gen_stub.py: the ExLlamaV3 runner (big/exl3gen.py) on the CPU stub engine
(tests/exl3stub/exllamav3), with synthetic photos and scripted answers. No GPU, no model weights, no provided photo.

Which exl3gen.py is tested: the repository's big/exl3gen.py, or the file named by EXL3GEN_FILE (so a
modified copy can be checked without committing it):

    EXL3GEN_FILE=/path/to/exl3gen.py .venv/bin/python -m pytest -p no:cacheprovider tests/test_exl3gen_stub.py

Every EXL3Generator is built from a fresh module object (load_exl3gen), so its module-level STATS start empty,
as in a new process; stub.new_process(seed) gives the stub engine fresh per-process state (launch cache, disk
cache, f16acc decision) and its own timing noise.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
STUB = Path(__file__).resolve().parent / "exl3stub"

# Shapes of the shipped 27B EXL3 model (dist/zip27/submission/model/quantization_config.json, trellis tensors):
# (rows/16, cols/16, 16*K [+1 for half_k]) -> one entry each; the codebook is mul1.
TRELLIS_SHAPES = {
    "model.language_model.layers.3.self_attn.k_proj": (320, 64, 64),
    "model.language_model.layers.0.linear_attn.in_proj_z": (320, 384, 64),
    "model.language_model.layers.0.linear_attn.in_proj_qkv": (320, 640, 64),
    "model.language_model.layers.3.self_attn.q_proj": (320, 768, 64),
    "model.language_model.layers.0.mlp.up_proj": (320, 1088, 64),
    "lm_head": (320, 15520, 96),
    "model.language_model.layers.0.linear_attn.out_proj": (384, 320, 64),
    "model.language_model.layers.0.mlp.down_proj": (1088, 320, 64),
}
SHIPPED_THRESHOLDS = {"fall_height": 0.324876, "slip_trip": 0.341585, "caught_in_machine": 0.339569,
                      "struck_by_lifting": 0.270001, "electrical_energy": 0.477751, "fire_explosion": 0.304929,
                      "chemical_exposure": 0.399021, "other": 0.389924}
BODY = ('{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"cable on the floor.",'
        '"prevention":"tidy the cable."}],"scene_note":"work area."}')
EMPTY_BODY = '{"scene_state":"no_visible_hazard","hazards":[],"scene_note":"work area."}'
SYSTEM_PROMPT = "You rate a site photo and write one JSON object. " * 4


def exl3gen_file():
    return Path(os.environ.get("EXL3GEN_FILE") or REPO / "big" / "exl3gen.py")


def load_exl3gen(path=None):
    """A fresh module object of exl3gen.py (registered as big.exl3gen so its own imports resolve)."""
    path = Path(path or exl3gen_file())
    spec = importlib.util.spec_from_file_location("big.exl3gen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["big.exl3gen"] = module
    spec.loader.exec_module(module)
    import big
    big.exl3gen = module           # `from big import exl3gen` (assemble27) sees this module too
    return module


_MISSING = object()


class kept_exl3gen:
    """Context manager: put sys.modules["big.exl3gen"] and the big.exl3gen attribute back as they were, so a test
    that loads another exl3gen.py does not leak it into other test modules (tests/test_big_tune.py imports
    big.exl3gen, and big/assemble27.check_tune_cache does `from big import exl3gen` at call time)."""

    def __enter__(self):
        import big
        self.module = sys.modules.get("big.exl3gen", _MISSING)
        self.attr = big.__dict__.get("exl3gen", _MISSING)
        return self

    def __exit__(self, *exc):
        import big
        if self.module is _MISSING:
            sys.modules.pop("big.exl3gen", None)
        else:
            sys.modules["big.exl3gen"] = self.module
        if self.attr is _MISSING:
            big.__dict__.pop("exl3gen", None)
        else:
            big.exl3gen = self.attr
        return False


def stub_engine():
    from exllamav3 import _engine
    return _engine


def device(sms=58, major=8, minor=9):
    """What torch.cuda.get_device_properties(0) returns in the tests (an L4 by default)."""
    return SimpleNamespace(multi_processor_count=sms, major=major, minor=minor,
                           shared_memory_per_block_optin=101376, name="stub L4" if sms == 58 else "stub GPU")


def write_model(folder, extra_texts=(), pattern=None):
    """model/: config.json, quantization_config.json (the 27B shapes), tokenizer.json (word level). extra_texts:
    more text whose pieces the vocabulary must hold (big-exl3: the cls_v2-1 analysis lines)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    storage = {name: {"stored_tensors": {name + ".trellis": {"shape": list(shape)}}}
               for name, shape in TRELLIS_SHAPES.items()}
    (folder / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3", "codebook": "mul1",
                                                                 "tensor_storage": storage}), encoding="utf-8")
    from kw.rt import header as kh
    codes = kh.header_codes(None)
    texts = [kh.build_header(codes), kh.build_header(()), BODY, EMPTY_BODY, SYSTEM_PROMPT,
             "\n<|im_start|>assistant\n<think>\n\n</think>\n\nsystem user", *extra_texts]
    stub_engine().write_tokenizer(folder / "tokenizer.json", texts, pattern=pattern)
    return folder


def write_root(root, exl3=None, kw=None, extra_texts=(), pattern=None):
    """A submission folder the runner and exl3gen can read (no weights, no adapter, no Triton tar)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_model(root / "model", extra_texts, pattern)
    settings = {"model_dir": "model", "adapter_dir": "", "concurrency": 16, "triton_cache_tar": "",
                "lora_safe": True, "exact_yn_head": ""}
    settings.update(exl3 or {})
    (root / "exl3_config.json").write_text(json.dumps(settings), encoding="utf-8")
    config = {"model_dir": "model", "adapter_dir": "", "prompt_file": "system_prompt.txt", "laws_file": "",
              "batch_size": 50, "max_new_tokens": 600, "header_thresholds": SHIPPED_THRESHOLDS}
    config.update(kw or {})
    (root / "kw_config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    return root


def image_id(i):
    """A 32-hex id like the organiser's (the output schema requires the pattern)."""
    return f"{i + 1:032x}"


def write_photos(folder, n, start=0):
    """n synthetic PNG photos; photo i has first pixel (i % 256, i // 256, 0). Returns [(image_id, path)]."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(start, start + n):
        path = folder / f"{image_id(i)}.png"
        image = Image.new("RGB", (64, 48), (i % 256, i // 256, 0))
        image.save(path)
        items.append((image_id(i), path))
    return items


def write_jpeg(path, i, spacing=16):
    """One synthetic JPEG photo (64 x 48, one colour) at `path`, as kw.evalinput writes the val photos (<image_id>.jpg).
    JPEG rounding moves the colour, so the stub's photo number for it (r + 256 g of the first pixel, decoded the way
    the stub reads it) is returned: key the photo's Script by that number."""
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = i * spacing + spacing // 2
    Image.new("RGB", (64, 48), (value % 256, value // 256, 0)).save(path, "JPEG", quality=95)
    with Image.open(path) as image:
        r, g, _ = image.convert("RGB").getpixel((0, 0))
    return r + 256 * g


def write_input(folder, n):
    """An input folder as the server mounts it: manifest.jsonl + images/."""
    folder = Path(folder)
    items = write_photos(folder / "images", n)
    with open(folder / "manifest.jsonl", "w", encoding="utf-8") as handle:
        for image_id, _ in items:
            handle.write(json.dumps({"image_id": image_id}) + "\n")
    return items


def cfg_for(root):
    from kw.rt.config import RuntimeConfig
    return RuntimeConfig.load(Path(root) / "kw_config.json")


def scripts(n, z_of=None, body=BODY, prefix_of=None):
    """Scripts for photos 0..n-1: z_of(i) -> 8 header logits (default: a spread around the thresholds);
    prefix_of(i) -> text the model writes before the header (big-exl3: cls_v2-1 analysis lines; default none)."""
    engine = stub_engine()
    out = {}
    for i in range(n):
        z = z_of(i) if z_of else [((i * 7 + k * 3) % 11 - 5) * 0.4 for k in range(8)]
        out[i] = engine.Script(z, body, prefix=prefix_of(i) if prefix_of else "")
    return out


def outs_digest(outs):
    """What a GenOut list carries into post-processing, as plain data."""
    return [(o.text, None if o.header_probs is None else tuple(sorted(o.header_probs.items())), o.n_new_tokens,
             o.hit_cap, o.error) for o in outs]
