"""big/check_exl3_out27.py: turboderp's 4.00bpw folder passes, and each way a conversion can drift from it
(vision quantized, out_scales auto, another K, extra files, missing merge markers) is reported. CPU only."""
import json
import shutil
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import check_exl3_out27 as ck  # noqa: E402

TURBO = ROOT / "dist" / "zip27" / "submission" / "model"
needs_turbo = pytest.mark.skipif(not (TURBO / "quantization_config.json").exists(), reason="first ZIP model folder absent")


def write_header_only(path, tensors):
    """A safetensors file whose header lists tensors with zero-length data (enough for header reads)."""
    head = {k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in tensors.items()}
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def stand_in(tmp_path):
    """turboderp's JSON and side files copied, shards linked (headers are read, never the data)."""
    d = tmp_path / "m"
    d.mkdir()
    for f in TURBO.iterdir():
        if f.name.endswith(".safetensors"):
            (d / f.name).symlink_to(f)
        elif f.is_file():
            shutil.copy2(f, d / f.name)
    return d


def edit_json(path, fn):
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data))


@needs_turbo
def test_turboderp_folder_passes_and_lacks_merge_markers():
    problems, info = ck.check(TURBO)
    assert problems == [] and info["leaves"] == {"exl3": 401, "plain": 306}
    assert info["visual_tensors"] == 333 and info["mtp_tensors"] == 39 and info["converter_version"] == "1.4.2"
    problems, _ = ck.check(TURBO, expect_merged=True)
    assert problems and "merged folder without" in problems[0]


@needs_turbo
def test_drift_is_reported(tmp_path):
    d = stand_in(tmp_path)
    edit_json(d / "config.json", lambda c: c["quantization_config"].update(out_scales="auto", vision_bits=6))

    def bump(q):
        entry = q["tensor_storage"]["model.language_model.layers.3.self_attn.q_proj"]
        key = next(k for k in entry["stored_tensors"] if k.endswith(".trellis"))
        entry["stored_tensors"][key]["shape"][-1] = 80                  # K 4 -> 5
    edit_json(d / "quantization_config.json", bump)
    (d / "merged_all.merge.json").write_text("{}")
    problems, _ = ck.check(d)
    text = "\n".join(problems)
    assert "out_scales" in text and "vision tower quantized" in text and "(5120, 12288, 5)" in text
    assert "merged_all.merge.json" in text


@needs_turbo
def test_merged_markers_are_checked(tmp_path):
    d = stand_in(tmp_path)
    (d / "kw_train_meta.json").write_text(json.dumps({"split": "all", "prompt_version": "v1c", "epoch": 3}))
    (d / "merge_info.json").write_text(json.dumps({"modules": 496, "scale": 2.0, "dtype": "fp16"}))
    problems, info = ck.check(d, expect_merged=True)
    assert problems == ["kw_train_meta.json prompt_version 'v1c' is not a v1h prompt"] and info["merged"]
    (d / "kw_train_meta.json").write_text(json.dumps({"split": "all", "prompt_version": "v1c_h", "epoch": 3}))
    assert ck.check(d, expect_merged=True)[0] == []
    assert ck.main(["--model", str(d), "--expect-merged", "--sha256-out", str(tmp_path / "s.json")]) == 0
    assert "kw_train_meta.json" in json.loads((tmp_path / "s.json").read_text())


def test_quantized_vision_in_the_shards_is_caught(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    q = {"quant_method": "exl3", "bits": 4.0, "head_bits": 6, "mtp_bits": 4, "codebook": "mul1", "out_scales": "always"}
    (d / "config.json").write_text(json.dumps({"quantization_config": q}))
    (d / "quantization_config.json").write_text(json.dumps({"tensor_storage": {}}))
    write_header_only(d / "model.safetensors", {"model.visual.blocks.0.attn.qkv.trellis": ("I16", [1, 1, 64]),
                                                 "mtp.fc.suh": ("F16", [5120])})
    for n in ck.SIDE_FILES:
        (d / n).write_text("{}")
    problems, info = ck.check(d)
    assert any("vision tower not stored plain" in p for p in problems)
    assert any("leaves" in p for p in problems) and any("shapes differ" in p for p in problems)
    assert info["mtp_tensors"] == 1
