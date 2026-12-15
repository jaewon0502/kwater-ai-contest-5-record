"""tools/strip_mtp27.py (CPU only): the model folder without mtp.* tensors, every other tensor byte-identical.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_strip_mtp27.py
"""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools import strip_mtp27 as sm


def make_model(root):
    root.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    a = {"model.embed_tokens.weight": torch.randn(16, 8, generator=g).bfloat16(),
         "model.layers.0.mlp.trellis": torch.randint(-100, 100, (4, 6), dtype=torch.int16, generator=g)}
    b = {"lm_head.suh": torch.randn(8, generator=g).half(), "mtp.fc.suh": torch.randn(10, generator=g).half(),
         "mtp.layers.0.mlp.trellis": torch.randint(-5, 5, (3, 3), dtype=torch.int16, generator=g),
         "model.norm.weight": torch.randn(8, generator=g).bfloat16(), "mtp.norm.weight": torch.randn(8, generator=g).bfloat16()}
    save_file(a, str(root / "model-00001-of-00002.safetensors"))
    save_file(b, str(root / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in a} | {k: "model-00002-of-00002.safetensors" for k in b}
    total = sum(t.numel() * t.element_size() for t in list(a.values()) + list(b.values()))
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}))
    for name in ("config.json", "tokenizer.json", "vocab.json", "merges.txt", "LICENSE"):
        (root / name).write_text("{}" if name.endswith(".json") else "x")
    return a, b


def test_strip_keeps_every_other_tensor_and_drops_named_files(tmp_path):
    a, b = make_model(tmp_path / "m")
    report = sm.strip(tmp_path / "m", tmp_path / "out", drop=["vocab.json", "merges.txt"], link=True)
    out = tmp_path / "out"
    assert report["removed_keys"] == 3 and list(report["shards"]) == ["model-00002-of-00002.safetensors"]
    assert report["kept_tensors_checked"] == 2 and set(report["dropped_files"]) == {"vocab.json", "merges.txt"}
    assert not (out / "vocab.json").exists() and (out / "tokenizer.json").exists()
    assert (out / "model-00001-of-00002.safetensors").read_bytes() == (tmp_path / "m" / "model-00001-of-00002.safetensors").read_bytes()
    with safe_open(str(out / "model-00002-of-00002.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {"lm_head.suh", "model.norm.weight"}
        for k in f.keys():
            assert torch.equal(f.get_tensor(k), b[k]) and f.get_tensor(k).dtype == b[k].dtype
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert not [k for k in index["weight_map"] if k.startswith("mtp.")]
    mtp_bytes = sum(t.numel() * t.element_size() for k, t in b.items() if k.startswith("mtp."))
    assert report["removed_bytes"] == mtp_bytes
    assert index["metadata"]["total_size"] == json.loads((tmp_path / "m" / "model.safetensors.index.json").read_text())["metadata"]["total_size"] - mtp_bytes
    assert (tmp_path / "out.strip_report.json").is_file()


def test_refusals(tmp_path):
    make_model(tmp_path / "m")
    with pytest.raises(sm.StripError, match="runtime reads"):
        sm.strip(tmp_path / "m", tmp_path / "o1", drop=["tokenizer.json"])
    with pytest.raises(sm.StripError, match="new folder"):
        sm.strip(tmp_path / "m", tmp_path / "m" / "sub")
    sm.strip(tmp_path / "m", tmp_path / "o2")
    with pytest.raises(sm.StripError, match="no shard holds"):
        sm.strip(tmp_path / "o2", tmp_path / "o3")
    assert not (tmp_path / "o3").exists() and not (tmp_path / "o3.partial").exists()


def test_verify_catches_changed_bytes(tmp_path):
    make_model(tmp_path / "m")
    src = tmp_path / "m" / "model-00002-of-00002.safetensors"
    dst = tmp_path / "x.safetensors"
    _, shas = sm.rewrite_shard(src, dst)
    data = bytearray(dst.read_bytes())
    data[-1] ^= 1
    dst.write_bytes(bytes(data))
    with pytest.raises(sm.StripError, match="bytes differ"):
        sm.verify_shard(src, dst, shas)
