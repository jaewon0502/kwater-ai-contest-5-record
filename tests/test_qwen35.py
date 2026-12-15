"""Q21 ②: Qwen/Qwen3.5-4B as a second base model (kw.qwen35 and the qwen3_5 branches of kw.train_lora,
kw.rt.vlm, kw.infer_val and kw.tiny_model).

Two environments run this file:
    .venv/bin/python -m pytest tests/test_qwen35.py -q
        transformers 4.57.1 (the submission set): the tokenizer-level checks and the unchanged Qwen3-VL
        settings; everything that builds a Qwen3.5 model is skipped.
    <venv with transformers 5.2.0, peft 0.19.1, fla-core 0.6.0>/bin/python -m pytest tests/test_qwen35.py -q -m "slow or not slow"
        also the model-level checks: LoRA targets on the full 4B config built on the meta device (no
        weights), the tiny random Qwen3.5 (kw.tiny_model --family qwen35), the training encoding, the
        header probe and forcing with scripted logits, and kw.infer_val header-only runs in a fresh process.
Needs models/Qwen3.5-4B-meta (`python -m kw.qwen35 fetch-meta`: config, tokenizer, processor and
chat-template files of the pinned revision, no weights). No competition photo is used: the photos
are drawn here.
"""

import functools
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys

import pytest

from kw import infer_val, paths, qwen35, tiny_model, train_lora
from kw.rt import header, vlm
from kw.rt.codes import ALL_CODES, MAJOR_CODES
from kw.rt.config import RuntimeConfig

META = qwen35.META_DIR
QWEN3VL = paths.BASELINE_DIR / "base_model"
PROMPT_FILE = paths.REPO / "prompts" / "system_prompt_v1c_h.txt"
V1B_THRESHOLDS = json.loads((paths.REPO / "colab" / "v1" / "q16q17.json").read_text(encoding="utf-8"))["q17"]["header_thresholds"]
SMALL = ["--max-pixels", str(64 * 32 * 32), "--min-pixels", str(16 * 32 * 32)]
pytestmark = pytest.mark.skipif(not (META / "tokenizer.json").is_file(),
                                reason="models/Qwen3.5-4B-meta 가 없습니다 (python -m kw.qwen35 fetch-meta)")
needs_v5 = pytest.mark.skipif(not qwen35.transformers_ok(), reason="transformers 5.2 이상이 필요합니다 (Qwen3.5)")
RARE = RuntimeConfig(include_rare_codes=True)


def module_names_in_index():
    """Module names of every Linear weight in the 4B checkpoint index (MTP and vision included)."""
    index = json.loads((META / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    return sorted(name[:-len(".weight")] for name in index if name.endswith(".weight"))


# ----------------------------------------------------------------------------- both environments

def test_the_qwen3vl_recipe_and_prompt_arguments_are_untouched():
    assert train_lora.LORA == {
        "r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "task_type": "CAUSAL_LM",
        "target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    }
    for model_type in ("qwen3_vl", None, "anything_else"):
        assert train_lora.lora_settings(model_type) is train_lora.LORA
        assert vlm.chat_template_kwargs(model_type) == {}
    assert vlm.chat_template_kwargs("qwen3_5") == {"enable_thinking": False}
    qwen = train_lora.lora_settings("qwen3_5")
    assert {k: v for k, v in qwen.items() if k != "target_modules"} == {k: v for k, v in train_lora.LORA.items() if k != "target_modules"}
    assert vlm.model_type_of(QWEN3VL) in ("qwen3_vl", None) and vlm.model_type_of(META) == "qwen3_5"


SHIPPED_META = paths.DATA / "expb" / "adapters" / "expB_v1h_v1c_all" / "epoch-3" / vlm.TRAIN_META


@pytest.mark.skipif(not (SHIPPED_META.is_file() and (QWEN3VL / "config.json").is_file()
                         and (paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl").is_file()),
                    reason="v1b 어댑터 기록, 기반 모델 config, v1h_v1c 학습 파일 중 하나가 없습니다")
def test_the_shipped_qwen3vl_adapter_config_hash_is_reproduced():
    """The all-data v1b adapter (trained on Colab before this change) gets the same config_hash from this
    code: the Qwen3-VL training identity, LoRA dict included, is untouched. Reads no weights."""
    meta = json.loads(SHIPPED_META.read_text(encoding="utf-8"))
    args = train_lora.build_parser().parse_args(["--out", "x", "--model", str(QWEN3VL)])
    rows = train_lora.load_rows(paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl")
    prompt = (paths.REPO / "prompts" / meta["prompt_file"]).read_text(encoding="utf-8")
    for lora in (None, train_lora.lora_settings(vlm.model_type_of(QWEN3VL))):
        config_hash, rows_hash, _core = train_lora.run_identity(args, rows, prompt, "bf16", lora)
        assert (config_hash, rows_hash) == (meta["config_hash"], meta["rows_hash"])


@pytest.mark.skipif(not (QWEN3VL / "tokenizer.json").is_file(), reason="기반 모델(Qwen3-VL)의 토크나이저 파일이 없습니다")
def test_qwen3vl_prompt_and_training_encoding_are_the_calls_they_were(tmp_path):
    processor = vlm.load_processor(QWEN3VL, 16 * 32 * 32, 64 * 32 * 32)
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": vlm.USER_TEXT}]}]
    before = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)   # the old body
    assert before.endswith("<|im_start|>assistant\n") and "<think>" not in before
    for model_type in (None, "qwen3_vl"):
        assert vlm.build_prefix(processor, prompt, vlm.USER_TEXT, model_type) == before
    image = vlm.load_image(draw_photo(tmp_path / "a.png", (640, 480), 1))
    target = target_of(["slip_trip"])
    plain = train_lora.encode_training_sample(processor, prompt, vlm.USER_TEXT, target, image)
    typed = train_lora.encode_training_sample(processor, prompt, vlm.USER_TEXT, target, image, "qwen3_vl")
    assert set(plain) == set(typed) and all(bool((plain[k] == typed[k]).all()) for k in plain)


def test_qwen35_targets_cover_every_projection_of_both_layer_types():
    """On the names of the real checkpoint: 24 Gated DeltaNet layers x 5 + 8 attention layers x 4 + 32 MLPs
    x 3 = 248; nothing of the vision tower or of the MTP head. The Qwen3-VL regex misses linear_attn."""
    names = module_names_in_index()
    config = json.loads((META / "config.json").read_text(encoding="utf-8"))["text_config"]
    hit = [n for n in names if re.fullmatch(train_lora.LORA_QWEN35["target_modules"], n)]
    assert len(hit) == 248
    assert not [n for n in hit if "visual" in n or n.startswith("mtp")]
    by_kind = {}
    for name in hit:
        layer, mixer = re.search(r"layers\.(\d+)\.(\w+)\.", name).groups()
        by_kind.setdefault((config["layer_types"][int(layer)], mixer), set()).add(int(layer))
    assert {k: len(v) for k, v in by_kind.items()} == {("linear_attention", "linear_attn"): 24, ("linear_attention", "mlp"): 24,
                                                         ("full_attention", "self_attn"): 8, ("full_attention", "mlp"): 8}
    old = [n for n in names if re.fullmatch(train_lora.LORA["target_modules"], n)]
    assert len(old) == 32 * 3 + 8 * 4 and not [n for n in old if "linear_attn" in n]
    linear = {n.rsplit(".", 1)[1] for n in names if ".linear_attn." in n and "language_model" in n}
    # every weight of the DeltaNet mixer: the five Linear projections (all targeted), the depthwise causal
    # conv1d and the gated RMSNorm (not Linear, not adapted, like the norms of the Qwen3-VL recipe)
    assert linear == {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "conv1d", "norm"}


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(META), local_files_only=True)


def ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def test_header_layout_under_the_qwen35_tokenizer(tokenizer):
    y_id, n_id = header.yn_token_ids(tokenizer)
    assert (y_id, n_id) == (783, 443) and tokenizer.convert_ids_to_tokens([y_id, n_id]) == ["ĠY", "ĠN"]
    assert header.decision_steps(tokenizer) == [3, 9, 15, 23, 29, 35, 41, 45]
    assert header.header_token_count(tokenizer) == 47                  # the same 47 as Qwen3-VL-4B
    assert header.header_token_count(tokenizer, RARE) == 66
    steps = header.decision_steps(tokenizer)
    template = header.header_template_ids(tokenizer)
    for flags in range(256):
        positive = [code for k, code in enumerate(MAJOR_CODES) if flags >> k & 1]
        tokens = ids(tokenizer, header.build_header(positive))
        assert len(tokens) == 47 and [t for k, t in enumerate(tokens) if k not in steps] == [t for k, t in enumerate(template) if k not in steps]
        assert [tokens[s] == y_id for s in steps] == [code in positive for code in MAJOR_CODES]
    rare_steps = header.decision_steps(tokenizer, RARE)
    sample = ids(tokenizer, header.build_header(ALL_CODES[::2], RARE))
    assert [sample[s] == y_id for s in rare_steps] == [code in ALL_CODES[::2] for code in ALL_CODES]


def test_steps_count_from_the_first_token_after_the_empty_thinking_block(tokenizer):
    messages = [{"role": "system", "content": "시스템 프롬프트이다."}, {"role": "user", "content": "이 현장사진을 평가한다."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert prompt.endswith("<|im_start|>assistant\n" + vlm.THINK_OFF_SUFFIX)
    thinking = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert thinking.endswith("<|im_start|>assistant\n<think>\n")        # the default: the model would think first
    prompt_ids = ids(tokenizer, prompt)
    y_id, _n_id = header.yn_token_ids(tokenizer)
    steps = header.decision_steps(tokenizer)
    body = '{"scene_state":"no_visible_hazard","hazards":[],"scene_note":"정리된 통로"}'
    for positive in ((), ("slip_trip",), MAJOR_CODES):
        answer = header.build_header(positive) + body
        full = ids(tokenizer, prompt + answer + "<|im_end|>")
        assert full[:len(prompt_ids)] == prompt_ids
        generated = full[len(prompt_ids):]
        assert generated[:-1] == ids(tokenizer, answer)
        assert [generated[s] == y_id for s in steps] == [code in positive for code in MAJOR_CODES]


def test_header_only_token_count_is_read_from_the_model():
    assert infer_val._max_new_tokens("header") == infer_val.HEADER_ONLY == infer_val._max_new_tokens(" Header ")
    assert infer_val._max_new_tokens("47") == 47
    with pytest.raises(Exception):
        infer_val._max_new_tokens("all")
    for model_dir in (META, QWEN3VL):
        if not (model_dir / "tokenizer.json").is_file():
            continue
        cfg = RuntimeConfig()
        cfg.model_dir = str(model_dir)
        assert infer_val.header_only_tokens(cfg) == 47
        cfg.include_rare_codes = True
        assert infer_val.header_only_tokens(cfg) == 66
    args = infer_val.build_parser().parse_args(["--input-dir", "x", "--out", "y", "--model", str(META), "--max-new-tokens", "header"])
    assert infer_val.make_config(args, {}).max_new_tokens == 47
    args = infer_val.build_parser().parse_args(["--input-dir", "x", "--out", "y", "--max-new-tokens", "47"])
    assert infer_val.make_config(args, {}).max_new_tokens == 47


def test_text_checks_count_hanja_loops_and_thinking():
    clean = 'fall_height: N\n{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"바닥에 케이블이 있다.","prevention":"정리한다."}],"scene_note":"통로이다."}'
    checks = qwen35.text_checks(clean)
    assert (checks["hanja"], checks["loop_runs"], checks["repeated_sentences"], checks["thinking_marks"]) == (0, 0, 0, 0)
    assert [k for k, _v in qwen35.korean_fields(clean)] == ["evidence", "prevention", "scene_note"]
    dirty = ('<think>\n\n</think>\n\n{"scene_note":"첫 문장이다. 작업자가 安全帶 없이 작업한다. 작업자가 安全帶 없이 작업한다. '
             '위험 위험 위험 위험 위험 위험 위험 위험"}')
    checks = qwen35.text_checks(dirty, hit_cap=True)
    assert checks["hanja"] == 6 and checks["hanja_chars"] == "全安帶"
    assert checks["thinking_marks"] == 2 and checks["repeated_sentences"] == 1 and checks["loop_runs"] >= 1 and checks["hit_cap"]


def test_text_report_takes_the_first_photos_in_id_order(tmp_path):
    raw = tmp_path / "raw.jsonl"
    lines = [{"image_id": f"{k:032x}", "text": '{"scene_note":"漢字가 섞인 문장이다."}' if k == 3 else '{"scene_note":"깨끗한 문장이다."}',
              "hit_cap": k == 1} for k in (5, 3, 1, 4)]
    raw.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    report = qwen35.text_report(raw, n=2)
    assert [p["image_id"][-1] for p in report["photos"]] == ["1", "3"]
    assert report["totals"]["hanja"] == 2 and report["totals"]["photos_with_hanja"] == 1 and report["totals"]["photos_hit_cap"] == 1
    assert report["totals_all_photos"]["photos"] == 4


def test_the_colab_session_config_agrees_with_the_code():
    cfg = json.loads((paths.REPO / "colab" / "v1" / "q35b.json").read_text(encoding="utf-8"))
    assert (cfg["model"]["repo"], cfg["model"]["revision"]) == (qwen35.REPO_ID, qwen35.REVISION)
    assert cfg["bench"]["header_thresholds"] == V1B_THRESHOLDS                   # the v1b thresholds, unchanged
    assert cfg["expect"]["lora_modules"] == 248 and cfg["expect"]["trainable_parameters"] == 32_464_896
    assert {r["tag"]: r["args"] for r in cfg["bench"]["runs"]} == {
        "q21b_b8_p0": "--batch-size 8 --pool-below 0", "q21b_b8_p8": "--batch-size 8 --pool-below 8",
        "q21b_b4_p0": "--batch-size 4 --pool-below 0", "q21b_b4_p8": "--batch-size 4 --pool-below 8"}
    assert cfg["korean"]["from"] in {r["tag"] for r in cfg["bench"]["runs"]}
    assert cfg["validate"]["epochs"] == [1, 2, 3] and cfg["train"]["fold"] == cfg["validate"]["fold"] == cfg["korean"]["fold"] == 0
    lock = (paths.REPO / "colab" / "q35_requirements.lock").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([a-z0-9_.-]+)==(\S+) --hash=sha256:[0-9a-f]{64}$", lock, re.M))
    assert (pins["transformers"], pins["peft"], pins["fla-core"]) == (cfg["expect"]["transformers"], cfg["expect"]["peft"],
                                                                       cfg["expect"]["fla_core"])
    assert "torch" not in pins and "triton" not in pins                          # the Colab image's own
    for script in ("session_q35.sh", "setup_env_q35.sh"):
        assert subprocess.run(["bash", "-n", str(paths.REPO / "colab" / script)]).returncode == 0


# ----------------------------------------------------------------------------- transformers >= 5.2

@needs_v5
def test_lora_on_the_full_4b_config_without_weights():
    coverage, problems = qwen35.lora_report(META)
    assert problems == [] and coverage["model_type"] == "qwen3_5"
    assert coverage["modules"] == 248 and coverage["trainable_parameters"] == 32_464_896
    assert coverage["base_parameters"] == 4_539_265_536                 # the HF model has no MTP head
    linear, full = coverage["layer_types"]["linear_attention"], coverage["layer_types"]["full_attention"]
    assert (linear["layers"], linear["layers_with_mixer_lora"], linear["modules"]) == (24, 24, 192)
    assert (full["layers"], full["layers_with_mixer_lora"], full["modules"]) == (8, 8, 56)
    assert set(linear["by_module"].values()) == {24} and len(linear["by_module"]) == 8
    # The Qwen3-VL regex on the same model: only MLPs in the DeltaNet layers, refused before training.
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(qwen35.build_on_meta(META), LoraConfig(**train_lora.LORA))
    old = train_lora.lora_coverage(model)
    assert old["trainable_parameters"] == 21_233_664 and len(old["missing_mixer"]) == 24
    assert {t for _i, t in old["missing_mixer"]} == {"linear_attention"}
    assert train_lora.coverage_problems(old)
    with pytest.raises(SystemExit):
        train_lora.check_lora_coverage(model, "qwen3_5")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    if not qwen35.transformers_ok():
        pytest.skip("transformers 5.2 이상이 필요합니다")
    out = tmp_path_factory.mktemp("tiny_qwen35") / "model"
    tiny_model.build_qwen35(out, META)
    return out


def draw_photo(path, size, seed):
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle([x, y, x + rng.randrange(20, 200), y + rng.randrange(20, 200)], fill=tuple(rng.randrange(256) for _ in range(3)))
    image.save(path)
    return path


SIZES = [(640, 480), (640, 480), (480, 640), (800, 600), (640, 480), (512, 512)]
CODES = [[], ["slip_trip"], ["fall_height", "other"], ["electrical_energy"], [], ["fire_explosion"]]


def target_of(codes):
    body = {"scene_state": "hazard" if codes else "no_visible_hazard",
            "hazards": [{"code": c, "evidence": "그린 사각형이 통로를 막는다.", "prevention": "사각형을 치운다.",
                         "likelihood_score": 2, "severity_score": 1} for c in codes],
            "scene_note": "시험용으로 그린 사진이다."}
    return header.build_header(codes) + json.dumps(body, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Six drawn photos: PNG training copies under a fake KW_RAW_DIR and an evaluation-shaped JPEG folder."""
    root = tmp_path_factory.mktemp("q35_photos")
    (root / "raw" / "kwater-train" / "images").mkdir(parents=True)
    (root / "eval" / "images").mkdir(parents=True)
    rows, image_ids = [], []
    for k, (size, codes) in enumerate(zip(SIZES, CODES)):
        name = f"syn_{k:03d}"
        draw_photo(root / "raw" / "kwater-train" / "images" / f"{name}.png", size, k)
        image_id = hashlib.md5(f"synthetic:{name}".encode()).hexdigest()
        draw_photo(root / "eval" / "images" / f"{image_id}.jpg", size, k)
        rows.append({"sample_id": name, "image": f"images/{name}.png", "user_text": vlm.USER_TEXT,
                     "target": target_of(codes), "codes": codes, "prompt_version": "v1c_h"})
        image_ids.append(image_id)
    (root / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (root / "eval" / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in image_ids), encoding="utf-8")
    return {"root": root, "rows": rows, "ids": image_ids}


def sh(cmd, **env):
    return subprocess.run([str(c) for c in cmd], cwd=paths.REPO, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **env),
                          capture_output=True, text=True, encoding="utf-8")


@pytest.fixture(scope="module")
def trained(tiny, synthetic):
    """kw.train_lora on the tiny Qwen3.5 in a separate process: 6 drawn photos, 2 epochs of 3 steps."""
    root = synthetic["root"]
    done = sh([sys.executable, "-m", "kw.train_lora", "--model", tiny, "--train-file", root / "train.jsonl",
               "--prompt-file", PROMPT_FILE, "--images", "png", "--out", root / "run", "--epochs", "2",
               "--grad-accum", "2", "--log-file", root / "log.jsonl", *SMALL], KW_RAW_DIR=str(root / "raw"))
    assert done.returncode == 0, done.stdout + done.stderr
    return {"model": tiny, "adapter": root / "run" / "epoch-2", "root": root, "stdout": done.stdout}


@needs_v5
def test_tiny_model_keeps_the_layout_and_training_prints_the_coverage(tiny, trained):
    config = json.loads((tiny / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "qwen3_5" and config["text_config"]["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 2
    assert config["vision_config"]["deepstack_visual_indexes"] == [] and config["text_config"]["vocab_size"] == 248320
    assert not (tiny / "generation_config.json").exists()
    out = trained["stdout"]
    assert "LoRA linear_attention: 층 6개 중 토큰 믹서에 LoRA 가 있는 층 6개, LoRA 모듈 48개" in out
    assert "LoRA full_attention: 층 2개 중 토큰 믹서에 LoRA 가 있는 층 2개, LoRA 모듈 14개" in out
    assert "LoRA 모듈 합계 62개 · 학습 파라미터 146,176개" in out and "TRAIN_COMPLETE" in out
    adapter = json.loads((trained["adapter"] / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter["target_modules"] == train_lora.LORA_QWEN35["target_modules"] and adapter["r"] == 16
    summary = json.loads((trained["root"] / "run" / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["core"]["lora"] == train_lora.LORA_QWEN35 and summary["trainable_parameters"] == 146_176


@needs_v5
def test_training_supervises_the_answer_right_after_the_thinking_block(tiny, synthetic):
    processor = vlm.load_processor(tiny, 16 * 32 * 32, 64 * 32 * 32)
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    row = synthetic["rows"][2]
    image = vlm.load_image(synthetic["root"] / "raw" / "kwater-train" / row["image"])
    batch = train_lora.encode_training_sample(processor, prompt, row["user_text"], row["target"], image, "qwen3_5")
    labels = batch["labels"][0]
    start = int((labels != -100).nonzero()[0])
    tok = processor.tokenizer
    assert tok.decode(batch["input_ids"][0, :start]).endswith("<|im_start|>assistant\n" + vlm.THINK_OFF_SUFFIX)
    assert tok.decode(labels[start:]) == row["target"] + "<|im_end|>\n"
    assert bool((labels[start:] != -100).all())
    # the baseline's two-pass way of finding the answer start gives the same position
    prefix = processor(text=[vlm.build_prefix(processor, prompt, row["user_text"], "qwen3_5")], images=[image], return_tensors="pt")
    assert prefix["input_ids"].shape[-1] == start
    # without the switch the prompt ends in "<think>\n" and the labels could not start after the block
    with pytest.raises(RuntimeError):
        train_lora.encode_training_sample(processor, prompt, row["user_text"], row["target"], image)


class scripted:
    """Overwrite the last-position logits of every forward pass so the model emits the given token lists
    (as in tests/test_vlm_tiny_e2e.py); yn[row][step] plants (Y logit, N logit) at a generated index."""

    def __init__(self, generator, scripts, filler, yn=None, yn_ids=None):
        model = generator.model
        self.core = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.scripts, self.filler, self.yn, self.yn_ids = scripts, filler, yn or {}, yn_ids
        self.calls = 0

    def __enter__(self):
        original = self.core.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            out = original(*args, **kwargs)
            step, self.calls = self.calls, self.calls + 1
            out.logits[:, -1, :] = -50.0
            for row, script in enumerate(self.scripts):
                out.logits[row, -1, script[step] if step < len(script) else self.filler] = 50.0
                if step in self.yn.get(row, {}):
                    y, n = self.yn[row][step]
                    out.logits[row, -1, self.yn_ids[0]], out.logits[row, -1, self.yn_ids[1]] = 60.0 + y, 60.0 + n
            return out

        self.core.forward = forward
        return self

    def __exit__(self, *exc):
        del self.core.forward


def make_cfg(trained, **changes):
    cfg = RuntimeConfig()
    cfg.model_dir, cfg.adapter_dir, cfg.prompt_file = str(trained["model"]), str(trained["adapter"]), str(PROMPT_FILE)
    cfg.allow_cpu = True
    cfg.min_pixels, cfg.max_pixels = 16 * 32 * 32, 64 * 32 * 32
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


@needs_v5
def test_generator_probes_and_forces_the_header_on_qwen35(trained, synthetic):
    """The runner's generator on the trained tiny Qwen3.5: prompt ends with the empty thinking block, the
    probe reads P(Y) at the 8 decision steps, the forced header follows the thresholds exactly."""
    gen = vlm.load_generator(make_cfg(trained), paths.REPO)
    assert gen.model_type == "qwen3_5" and gen.prefix.endswith(vlm.THINK_OFF_SUFFIX)
    assert gen.header is not None and gen.header.steps == (3, 9, 15, 23, 29, 35, 41, 45) and len(gen.header.template) == 47
    tok = gen.tokenizer
    y_id, n_id = header.yn_token_ids(tok)
    assert gen.tokenizer.convert_tokens_to_ids("<|im_end|>") in gen.eos_ids
    photos = [(i, synthetic["root"] / "eval" / "images" / f"{i}.jpg") for i in synthetic["ids"][:2]]   # same grid
    positive = {"slip_trip", "other"}
    script = ids(tok, header.build_header(positive) + '{"scene_state":"hazard","hazards":[],"scene_note":"통로"}')
    planted = {step: ((2.0, -1.0) if code in positive else (-0.5, 1.5)) for step, code in zip(gen.header.steps, MAJOR_CODES)}
    with scripted(gen, [script, script], ids(tok, "가")[0], yn={0: planted, 1: planted}, yn_ids=(y_id, n_id)):
        outs = gen.generate(photos, len(script) + 4, None)
    assert [o.error for o in outs] == ["", ""] and outs[0].text.startswith(header.build_header(positive))
    for code in MAJOR_CODES:
        y, n = (2.0, -1.0) if code in positive else (-0.5, 1.5)
        assert outs[0].header_probs[code] == pytest.approx(1 / (1 + math.exp(-(y - n))), abs=1e-5)
    # forced: P(Y) = 0.953 for the planted positives, 0.12 for the rest; thresholds put 3 codes on each side
    thresholds = {code: (0.9 if code in positive else 0.1 if code in ("fall_height",) else 0.5) for code in MAJOR_CODES}
    forced = vlm.load_generator(make_cfg(trained, header_thresholds=thresholds), paths.REPO)
    assert forced.thresholds is not None
    with scripted(forced, [[n_id] * 60, [n_id] * 60], n_id, yn={0: planted, 1: planted}, yn_ids=(y_id, n_id)):
        outs = forced.generate(photos, 47, None)
    expect = {code for code in MAJOR_CODES if code in positive or code == "fall_height"}
    decided, _rest = header.parse_header(outs[0].text)
    assert {c for c, yes in decided.items() if yes} == expect and outs[0].n_new_tokens == 47


@pytest.mark.slow
@needs_v5
def test_infer_val_header_only_runs_unforced_and_forced_in_a_fresh_process(trained, synthetic):
    root = synthetic["root"]
    base = [sys.executable, "-m", "kw.infer_val", "--input-dir", root / "eval", "--no-score", "--model", trained["model"],
            "--adapter", trained["adapter"], "--allow-cpu", "--max-new-tokens", "header", "--batch-size", "4",
            "--log-file", root / "log.jsonl", *SMALL]
    plain = sh(base + ["--out", root / "val_e2_hdr47"])
    assert plain.returncode == 0, plain.stdout + plain.stderr
    assert "머리줄만 생성: 상한 47토큰" in plain.stdout
    summary = json.loads((root / "val_e2_hdr47" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["max_new_tokens"] == 47 and summary["scores"]["format_ok"]
    raw = [json.loads(line) for line in (root / "val_e2_hdr47" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(raw) == 6 and all(r["n_new_tokens"] <= 47 and not r["error"] for r in raw)
    forced = sh(base + ["--out", root / "val_e2_forced47"], KW_HEADER_THRESHOLDS=json.dumps(V1B_THRESHOLDS))
    assert forced.returncode == 0, forced.stdout + forced.stderr
    summary = json.loads((root / "val_e2_forced47" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["header_forced"] is True and summary["scores"]["timing"]["n_with_header_probs"] == 6
    for line in (root / "val_e2_forced47" / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        decided, _rest = header.parse_header(record["text"])
        assert record["n_new_tokens"] == 47
        assert decided == {code: record["header_probs"][code] >= V1B_THRESHOLDS[code] for code in MAJOR_CODES}
