"""big/assemble27.py p10 shipping (CPU only): the runtime files of big/, --extra placement, member checks, the ZIP
size estimate and the vision-model declarations.

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_assemble27_extras.py
"""
import ast
import json
import zipfile
from pathlib import Path

import pytest

from big import assemble27 as a

REPO = Path(__file__).resolve().parents[1]


def _big_imports(path):
    """Module names of big/ a file imports (from big import X, from big.X import ..., import big.X)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "big":
                found |= {alias.name for alias in node.names}
            elif node.module.startswith("big."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            found |= {alias.name.split(".")[1] for alias in node.names if alias.name.startswith("big.")}
    return found


def test_every_big_module_the_runtime_imports_is_shipped():
    shipped = {name[:-3] for name in a.BIG_RUNTIME if name.endswith(".py")} - {"__init__"}
    todo, seen = ["exl3gen", "knobs"], set()
    roots = _big_imports(REPO / "big" / "main.py")
    assert "knobs" in roots and "exl3gen" in roots
    todo = sorted(roots)
    while todo:                                   # the closure over the shipped modules' own imports
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        assert name in shipped, f"big/{name}.py is imported at run time but not in BIG_RUNTIME"
        todo += sorted(_big_imports(REPO / "big" / f"{name}.py"))
    for name in a.BIG_RUNTIME:
        assert (REPO / "big" / name).is_file()


def _adapter(folder, targets=("q_proj", "v_proj"), weights=True):
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": list(targets)}),
                                               encoding="utf-8")
    if weights:
        (folder / "adapter_model.safetensors").write_bytes(b"\0" * 64)
    return folder


@pytest.mark.parametrize("spec", ["members/r384", "=x", "members/r384=", "nothing"])
def test_parse_extra_needs_dest_and_src(spec):
    if spec == "members/r384":
        with pytest.raises(a.asm.AssembleError):
            a.parse_extra(spec)
        return
    with pytest.raises(a.asm.AssembleError, match="DEST=SRC"):
        a.parse_extra(spec)


def test_put_extras_places_files_and_folders(tmp_path):
    src = _adapter(tmp_path / "src" / "r384")
    corpus = tmp_path / "src" / "corpus.npz"
    corpus.write_bytes(b"x" * 10)
    out = tmp_path / "out"
    out.mkdir()
    placed = a.put_extras(out, [a.parse_extra(f"members/r384={src}"), ("knn/corpus.npz", corpus)])
    assert [p["dest"] for p in placed] == ["members/r384", "knn/corpus.npz"]
    assert placed[0]["files"] == 2 and placed[1] == {"dest": "knn/corpus.npz", "files": 1, "bytes": 10}
    assert (out / "members" / "r384" / "adapter_config.json").is_file() and (out / "knn" / "corpus.npz").read_bytes() == b"x" * 10


@pytest.mark.parametrize("dest", ["members", "model/x", "/abs/x", "members/../model", "members/./x", "knn\\x", "adapter/x"])
def test_put_extras_refuses_paths_outside_the_extra_roots(tmp_path, dest):
    f = tmp_path / "f"
    f.write_bytes(b"1")
    (tmp_path / "out").mkdir()
    with pytest.raises(a.asm.AssembleError, match="a path inside"):
        a.put_extras(tmp_path / "out", [(dest, f)])


def test_put_extras_refuses_overlaps_and_missing_sources(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"1")
    (tmp_path / "out").mkdir()
    with pytest.raises(a.asm.AssembleError, match="overlaps"):
        a.put_extras(tmp_path / "out", [("knn/a", f), ("knn/a", f)])
    with pytest.raises(a.asm.AssembleError, match="overlaps"):
        a.put_extras(tmp_path / "out2", [("cls/w", tmp_path), ("cls/w/x", f)])
    with pytest.raises(a.asm.AssembleError, match="not found"):
        a.put_extras(tmp_path / "out3", [("cls/x", tmp_path / "missing")])


def test_check_members_uses_the_runtime_member_check(tmp_path):
    out = tmp_path / "out"
    _adapter(out / "adapter")
    a.check_members(out)                                       # no members/: nothing to check
    _adapter(out / "members" / "ok")
    a.check_members(out)
    _adapter(out / "members" / "other", targets=("q_proj",))
    with pytest.raises(a.asm.AssembleError, match="members/other: target_modules differ"):
        a.check_members(out)


def test_check_members_refuses_a_member_without_weights_or_without_the_generation_adapter(tmp_path):
    out = tmp_path / "out"
    _adapter(out / "members" / "noweights", weights=False)
    with pytest.raises(a.asm.AssembleError, match="needs the generation adapter"):
        a.check_members(out)
    _adapter(out / "adapter")
    with pytest.raises(a.asm.AssembleError, match="members/noweights: no adapter_model.safetensors"):
        a.check_members(out)


def test_size_budget_bounds_the_stored_zip(tmp_path):
    out = tmp_path / "out"
    (out / "model").mkdir(parents=True)
    (out / "model" / "w.bin").write_bytes(b"\1" * 5000)
    (out / "knobs.json").write_bytes(b" " * 100)
    (out / "big").mkdir()
    (out / "big" / "x.py").write_text("x = 1\n", encoding="utf-8")
    budget = a.size_budget(out)
    path = tmp_path / "s.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(f, f.relative_to(out).as_posix())
    assert path.stat().st_size <= budget["zip_estimate_bytes"] <= path.stat().st_size + 1000
    assert budget["parts"] == {"model": 5000, "(root files)": 100, "big": 6}
    assert budget["limit_bytes"] == 20_000_000_000
    small = a.size_budget(out, limit=1000)
    assert small["headroom_bytes"] < 0


SIGLIP512 = {"model_type": "siglip_vision_model", "hidden_size": 1152, "image_size": 512, "patch_size": 16}


def test_vision_declarations_come_from_the_shipped_configs(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "assets.json").write_text(json.dumps({"assets": [{"name": "google/siglip2-so400m-patch16-512"}]}), encoding="utf-8")
    assert a.vision_declarations(out) == []
    (out / "knn" / "siglip2").mkdir(parents=True)
    (out / "knn" / "siglip2" / "config.json").write_text(json.dumps(SIGLIP512), encoding="utf-8")
    assert a.vision_declarations(out) == []
    (out / "knn" / "siglip2" / "config.json").write_text(json.dumps(dict(SIGLIP512, image_size=384)), encoding="utf-8")
    assert a.vision_declarations(out) == ["siglip2-so400m-patch16-384"]          # a 384 tower is another checkpoint
    (out / "knn" / "siglip2" / "config.json").write_text(json.dumps(SIGLIP512), encoding="utf-8")
    (out / "cls").mkdir()
    with pytest.raises(a.asm.AssembleError, match="without a kw_cls_v1 manifest"):
        a.vision_declarations(out)
    members = [{"backbone": "siglip", "vision_config": SIGLIP512},
               {"backbone": "dinov2_reg", "vision_config": {"hidden_size": 1024}},
               {"backbone": "dinov2_reg", "vision_config": {"hidden_size": 768}}]
    (out / "cls" / "manifest.json").write_text(json.dumps({"format": "kw_cls_v1", "members": members}), encoding="utf-8")
    assert a.vision_declarations(out) == ["dinov2-with-registers-base", "dinov2-with-registers-large"]
    (out / "cls" / "other.json").write_text(json.dumps({"format": "kw_cls_v1", "members": [
        {"backbone": "dinov2_reg", "vision_config": {"hidden_size": 1536}}]}), encoding="utf-8")
    with pytest.raises(a.asm.AssembleError, match="hidden_size 1536"):
        a.vision_declarations(out)
    (out / "cls" / "other.json").unlink()
    (out / "cls" / "manifest.json").write_text(json.dumps({"format": "kw_cls_v1", "members": [{"backbone": "clip"}]}),
                                               encoding="utf-8")
    with pytest.raises(a.asm.AssembleError, match="backbone 'clip'"):
        a.vision_declarations(out)


def test_check_terms_builds_the_terms_as_the_runtime_does(tmp_path):
    """check_terms (assembly): the knobs' kNN and classifier sections must construct as vision_terms27 constructs
    them, so a wrong weights path, a stale sha256 or a tower path missing its files stops the build."""
    import test_vision_terms27 as T
    from kw.rt.codes import MAJOR_CODES
    root = tmp_path / "out"
    root.mkdir()
    model = T.tiny_siglip()
    T.write_tower(root / "knn" / "tower", model)
    emb, y, ids = T.corpus_arrays()
    T.vt.write_corpus(root / "knn" / "corpus.npz", emb, y, ids, {"image_size": T.TINY_SIGLIP["image_size"], "note": "t"})
    (root / "kw_config.json").write_text(json.dumps({}), encoding="utf-8")
    pre = {"size": 32, "resample": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3, "aspect": "stretched"}
    member, _, _ = T.write_member(root, "s0", T.tiny_siglip(seed=4), "siglip", "pooled", pre, seed=2)
    T.write_manifest(root, [member])
    data = {"kw": {"header_thresholds": {c: 0.3 for c in MAJOR_CODES}}, "knn": {"corpus": "knn/corpus.npz", "tower": "knn/tower"},
            "classifier": {"manifest": "cls/manifest.json"}, "blend": {"members": 0.7, "knn": 0.3, "classifier": 0.2},
            "thresholds_single": {c: 0.3 for c in MAJOR_CODES}}
    a.check_terms(root, data)                                          # as built: fine
    a.check_terms(root, None)                                          # off: nothing to check
    with pytest.raises(a.asm.AssembleError, match="knn.tower"):
        a.check_terms(root, dict(data, knn={"corpus": "knn/corpus.npz", "tower": "knn"}))
    T.write_manifest(root, [dict(member, weights="cls/w/s0.safetensors")])
    with pytest.raises(a.asm.AssembleError, match="not a shipped file"):
        a.check_terms(root, data)
    T.write_manifest(root, [dict(member, sha256="0" * 64)])
    with pytest.raises(a.asm.AssembleError, match="sha256"):
        a.check_terms(root, data)


def test_put_extras_places_a_source_folder_at_an_extra_root(tmp_path):
    src = tmp_path / "built" / "cls"
    src.mkdir(parents=True)
    (src / "manifest.json").write_text("{}", encoding="utf-8")
    (src / "s0.safetensors").write_bytes(b"x")
    (tmp_path / "out").mkdir()
    placed = a.put_extras(tmp_path / "out", [a.parse_extra(f"cls={src}")])
    assert placed == [{"dest": "cls", "files": 2, "bytes": 3}] and (tmp_path / "out" / "cls" / "manifest.json").is_file()
    with pytest.raises(a.asm.AssembleError, match="a path inside"):
        a.put_extras(tmp_path / "out2", [("knn", src / "manifest.json")])          # a file needs a name inside
    with pytest.raises(a.asm.AssembleError, match="overlaps"):
        a.put_extras(tmp_path / "out3", [("cls", src), ("cls/x.json", src / "manifest.json")])


def test_vision_declarations_take_a_full_siglip_config(tmp_path):
    out = tmp_path / "out"
    (out / "knn" / "siglip2").mkdir(parents=True)
    (out / "assets.json").write_text("{}", encoding="utf-8")
    full = {"model_type": "siglip", "text_config": {"hidden_size": 1152}, "vision_config": SIGLIP512}
    (out / "knn" / "siglip2" / "config.json").write_text(json.dumps(full), encoding="utf-8")
    assert a.vision_declarations(out) == ["siglip2-so400m-patch16-512"]


def test_check_members_checks_vision_parts(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    out = tmp_path / "out"
    _adapter(out / "adapter")
    _adapter(out / "members" / "clsvis")
    a.check_members(out)

    def vision(folder, key):
        (folder / "vision").mkdir(parents=True, exist_ok=True)
        save_file({f"{key}.lora_A.weight": np.zeros((2, 4), np.float16), f"{key}.lora_B.weight": np.zeros((4, 2), np.float16)},
                  str(folder / "vision" / "adapter_model.safetensors"))
        (folder / "vision" / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2, "bias": "none"}))
    vision(out / "members" / "clsvis", "base_model.model.model.visual.blocks.0.attn.q_proj")
    a.check_members(out)
    vision(out / "members" / "clsvis", "base_model.model.model.visual.blocks.0.attn.qkv")
    with pytest.raises(a.asm.AssembleError, match="members/clsvis: vision/"):
        a.check_members(out)
    vision(out / "members" / "clsvis", "base_model.model.model.visual.blocks.0.attn.q_proj")
    vision(out / "adapter", "base_model.model.model.visual.patch_embed.proj")
    with pytest.raises(a.asm.AssembleError, match="adapter: vision/"):
        a.check_members(out)


def test_vision_declarations_name_convnext_v1(tmp_path):
    out = tmp_path / "out"
    (out / "cls").mkdir(parents=True)
    (out / "assets.json").write_text(json.dumps({"assets": [{"name": "facebook/convnext-large-224-22k-1k"}]}), encoding="utf-8")
    members = [{"backbone": "convnext", "vision_config": {"hidden_sizes": [192, 384, 768, 1536], "depths": [3, 3, 27, 3]}}]
    (out / "cls" / "manifest.json").write_text(json.dumps({"format": "kw_cls_v2", "members": members}), encoding="utf-8")
    assert a.vision_declarations(out) == []
    (out / "assets.json").write_text("{}", encoding="utf-8")
    assert a.vision_declarations(out) == ["convnext-large"]


def test_vision_declarations_name_convnext_and_eva02_members(tmp_path):
    out = tmp_path / "out"
    (out / "cls").mkdir(parents=True)
    (out / "assets.json").write_text(json.dumps({"assets": [{"name": "facebook/convnext-large-384-22k-1k"}]}), encoding="utf-8")
    eva = {"framework": "timm", "timm_version": "1.0.15", "model_name": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
           "create_kwargs": {"num_classes": 0}, "feature_dim": 1024}
    members = [{"backbone": "convnext", "vision_config": {"hidden_sizes": [192, 384, 768, 1536], "depths": [3, 3, 27, 3]}},
               {"backbone": "eva02", "vision_config": eva}]
    (out / "cls" / "manifest.json").write_text(json.dumps({"format": "kw_cls_v2", "members": members}), encoding="utf-8")
    assert a.vision_declarations(out) == ["eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"]
    (out / "assets.json").write_text(json.dumps({"assets": [{"name": "facebook/convnext-large-384-22k-1k"},
                                                            {"name": "timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"}]}),
                                     encoding="utf-8")
    assert a.vision_declarations(out) == []
    members[1]["vision_config"] = dict(eva, model_name="vit_large_patch14_clip_224")
    (out / "cls" / "manifest.json").write_text(json.dumps({"format": "kw_cls_v2", "members": members}), encoding="utf-8")
    with pytest.raises(a.asm.AssembleError, match="backbone 'eva02'"):
        a.vision_declarations(out)
