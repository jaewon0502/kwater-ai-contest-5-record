"""big/vision_terms27.py on the CPU with tiny random towers written to temp folders (no download, no real photo).

The kNN vote is checked against an independent numpy copy of e1.py's knnq + lg; preprocessing against transformers'
slow SiglipImageProcessor / BitImageProcessor; the end-to-end terms against direct model calls on processor output.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import knobs as kb  # noqa: E402
from big import vision_terms27 as vt  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

TINY_SIGLIP = {"model_type": "siglip_vision_model", "hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2,
               "num_attention_heads": 4, "image_size": 32, "patch_size": 16, "num_channels": 3,
               "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6, "attention_dropout": 0.0}
TINY_DINO = {"model_type": "dinov2_with_registers", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
             "mlp_ratio": 2, "image_size": 28, "patch_size": 14, "num_channels": 3, "num_register_tokens": 2}
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
N_CORPUS = 12


# ----------------------------------------------------------------------------- fixtures

def tiny_siglip(seed=0):
    torch.manual_seed(seed)
    model = transformers.SiglipVisionModel(transformers.SiglipVisionConfig(**TINY_SIGLIP))
    with torch.no_grad():                                   # fp16-exact weights: the shipped file is fp16
        for p in model.parameters():
            p.copy_(p.half().float())
    return model.eval()


def tiny_dino(seed=1):
    torch.manual_seed(seed)
    model = transformers.Dinov2WithRegistersModel(transformers.Dinov2WithRegistersConfig(**TINY_DINO))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
    return model.eval()


def write_tower(folder, model, sidecar=True):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().half().contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(TINY_SIGLIP), encoding="utf-8")
    if sidecar:
        vt.write_sidecar(folder / "model.safetensors")


def make_photos(folder):
    """{name: path}: jpg, png, an EXIF-rotated jpg, a grayscale png, a corrupt jpg and a missing path."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    paths = {}
    for name, (w, h), mode in (("a", (40, 30), "RGB"), ("b", (50, 70), "RGB"), ("g", (33, 47), "L")):
        arr = rng.integers(0, 256, size=(h, w, 3) if mode == "RGB" else (h, w), dtype=np.uint8)
        path = folder / (f"{name}.png" if name != "a" else f"{name}.jpg")
        Image.fromarray(arr).save(path)                               # 2-D uint8 -> L
        paths[name] = path
    im = Image.fromarray(rng.integers(0, 256, size=(20, 60, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6
    im.save(folder / "r.jpg", exif=exif.tobytes())
    paths["r"] = folder / "r.jpg"
    (folder / "bad.jpg").write_bytes(b"not a photo at all")
    paths["bad"] = folder / "bad.jpg"
    paths["missing"] = folder / "missing.jpg"
    return paths


def corpus_arrays(seed=3, n=N_CORPUS, dim=32):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n, dim))
    y = (rng.random((n, len(MAJOR_CODES))) < 0.35).astype(np.uint8)
    return emb, y, [f"c{i:02d}" for i in range(n)]


@pytest.fixture
def knn_root(tmp_path):
    """A submission folder with knn/corpus.npz (+ sidecar) and knn/tower (+ sidecar); returns (root, model)."""
    model = tiny_siglip()
    write_tower(tmp_path / "knn" / "tower", model)
    emb, y, ids = corpus_arrays()
    vt.write_corpus(tmp_path / "knn" / "corpus.npz", emb, y, ids,
                    {"image_size": TINY_SIGLIP["image_size"], "note": "random test corpus"})
    return tmp_path, model


def knn_conf(**extra):
    return dict({"corpus": "knn/corpus.npz", "tower": "knn/tower"}, **extra)


def full_knobs(root, knn=None, classifier=None):
    """The validated knobs of big/knobs.py (the real contract), with the given term sections."""
    data = {"kw": {"header_thresholds": {c: 0.3 for c in MAJOR_CODES}}, "blend": {"members": 0.7},
            "thresholds_single": {c: 0.3 for c in MAJOR_CODES}}
    if knn is not None:
        data["knn"], data["blend"]["knn"] = knn, 0.3
    if classifier is not None:
        data["classifier"], data["blend"]["classifier"] = classifier, 0.2
    return kb.validate(data, root=root, codes=MAJOR_CODES)


def ref_vote(e, C, Y, k, temp, eps, exclude=()):
    """e1.py knnq + lg, written out again: other rows at -9, argsort, softmax weights over the top k."""
    s = C.astype(np.float64) @ np.asarray(e, np.float64)
    s = np.where(np.isin(np.arange(len(C)), list(exclude)), -9.0, s)
    nb = np.argsort(-s, kind="stable")[:min(k, len(C) - len(set(exclude)))]
    w = np.exp((s[nb] - s[nb].max()) / temp)
    q = (w[:, None] * Y[nb]).sum(0) / w.sum()
    p = np.clip(eps + (1 - 2 * eps) * q, 1e-6, 1 - 1e-6)
    return q, np.log(p / (1 - p))


def siglip_processor(size):
    return transformers.SiglipImageProcessor(size={"height": size, "width": size}, resample=2, do_rescale=True,
                                             rescale_factor=1 / 255, do_normalize=True, image_mean=[0.5] * 3,
                                             image_std=[0.5] * 3)


def bit_processor(size):
    return transformers.BitImageProcessor(size={"height": size, "width": size}, resample=3, do_center_crop=False,
                                          do_rescale=True, rescale_factor=1 / 255, do_normalize=True,
                                          image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD, do_convert_rgb=True)


def ref_features(model, processor, path, feature="pooled", n_skip=0):
    pixels = processor(images=[vt.load_rgb(path)], return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        out = model(pixel_values=pixels.float())
    pooled = out.pooler_output[0].double().numpy()
    if feature == "pooled":
        return pooled
    return np.concatenate([pooled, out.last_hidden_state[0, n_skip:].double().mean(0).numpy()])


def synthetic_image(w=97, h=61, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]          # a gradient next to the noise
    return Image.fromarray(base)


# ----------------------------------------------------------------------------- preprocessing

@pytest.mark.parametrize("size,w,h", [(512, 97, 61), (32, 97, 61), (512, 2100, 1400), (32, 400, 300)])
def test_preprocess_equals_the_slow_siglip_processor(size, w, h):
    im = synthetic_image(w, h)                     # up- and downscaling, past PIL's reducing_gap of 2 too
    want = siglip_processor(size)(images=[im], return_tensors="np")["pixel_values"][0]
    got = vt.preprocess(im, size, "bilinear", vt.SIGLIP_MEAN, vt.SIGLIP_STD)
    assert got.dtype == np.float32 and got.shape == (3, size, size)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("size,w,h", [(42, 71, 103), (448, 1900, 1300)])
def test_preprocess_equals_the_slow_bit_processor_bicubic(size, w, h):
    im = synthetic_image(w, h, seed=9)
    want = bit_processor(size)(images=[im], return_tensors="np")["pixel_values"][0]
    got = vt.preprocess(im, size, "bicubic", IMAGENET_MEAN, IMAGENET_STD)
    assert np.array_equal(got, want)


def test_load_rgb_turns_exif_and_converts(tmp_path):
    photos = make_photos(tmp_path)
    turned = vt.load_rgb(photos["r"])
    assert turned.mode == "RGB" and turned.size == (20, 60)          # orientation 6: 60x20 stored, 20x60 shown
    with Image.open(photos["r"]) as im:
        im.load()
        assert np.array_equal(np.asarray(vt._orient(im).convert("RGB")), np.asarray(turned))
    assert vt.load_rgb(photos["g"]).mode == "RGB"


# ----------------------------------------------------------------------------- corpus and vote

def test_corpus_round_trip_and_checks(tmp_path):
    emb, y, ids = corpus_arrays()
    side = vt.write_corpus(tmp_path / "c.npz", emb, y, ids, {"x": 1})
    got = vt.read_corpus(tmp_path / "c.npz")
    assert got["image_ids"] == ids and got["emb"].dtype == np.float32 and got["meta"]["format"] == vt.CORPUS_FORMAT
    assert np.allclose(np.linalg.norm(got["emb"].astype(np.float64), axis=1), 1, atol=1e-6)
    assert np.array_equal(got["y"], y) and got["meta"]["codes"] == list(MAJOR_CODES)
    assert vt.verify_sidecar(tmp_path / "c.npz") == side["sha256"]
    with open(tmp_path / "raw.npz", "wb") as handle:                  # rows not normalised -> refused
        np.savez(handle, emb=emb.astype(np.float32), y=y, image_ids=np.array(ids), codes=np.array(MAJOR_CODES),
                 meta=np.array(json.dumps({"format": vt.CORPUS_FORMAT})))
    with pytest.raises(vt.TermOff, match="normalised"):
        vt.read_corpus(tmp_path / "raw.npz")


@pytest.mark.parametrize("k,temp,eps", [(10, 0.05, 0.02), (3, 0.02, 0.02), (5, 0.5, 0.1), (1, 0.05, 0.0)])
def test_vote_matches_the_numpy_reference(knn_root, k, temp, eps):
    root, _ = knn_root
    term = vt.KnnTerm(knn_conf(k=k, temp=temp, eps=eps), root)
    rng = np.random.default_rng(11)
    queries = {f"q{i}": v / np.linalg.norm(v) for i, v in enumerate(rng.normal(size=(6, 32)))}
    found = term.search(queries)
    for qid, e in queries.items():
        q, K = ref_vote(e, term.emb, term.y, k, temp, eps)
        assert np.array_equal(found[qid]["Q"], q) or np.allclose(found[qid]["Q"], q, rtol=0, atol=1e-14)
        assert np.allclose(found[qid]["K"], K, rtol=0, atol=1e-12)
        if eps > 0:                                                    # the plain logit when the clip is inactive
            assert np.allclose(found[qid]["K"], np.log((eps + (1 - 2 * eps) * q) / (1 - eps - (1 - 2 * eps) * q)))
        assert np.all(np.abs(found[qid]["K"]) <= np.log((1 - 1e-6) / 1e-6) + 1e-9)


def test_k_beyond_the_corpus_uses_every_row(knn_root):
    root, _ = knn_root
    term = vt.KnnTerm(knn_conf(k=100), root)
    e = np.random.default_rng(2).normal(size=32)
    e /= np.linalg.norm(e)
    q, K = ref_vote(e, term.emb, term.y, N_CORPUS, 0.05, 0.02)
    hit = term.search({"q": e})["q"]
    assert np.allclose(hit["K"], K, rtol=0, atol=1e-12)


def test_exclusion_self_map_and_everything(knn_root):
    root, _ = knn_root
    term = vt.KnnTerm(knn_conf(k=4), root)
    queries = {cid: term.emb[i].astype(np.float64) / np.linalg.norm(term.emb[i]) for i, cid in enumerate(term.ids[:3])}
    plain = term.search(queries)
    assert all(plain[cid]["top1"][1] == cid for cid in queries)          # a corpus row is its own top-1
    own = term.search(queries, exclude_ids="self")
    for i, cid in enumerate(queries):
        assert own[cid]["top1"][1] != cid
        assert np.allclose(own[cid]["K"], ref_vote(queries[cid], term.emb, term.y, 4, 0.05, 0.02, [i])[1], atol=1e-12)
    drop = {"c00": ["c00", "c05", "c07", "zzz"]}                        # unknown ids are ignored
    got = term.search({"c00": queries["c00"]}, exclude_ids=drop)["c00"]
    assert np.allclose(got["K"], ref_vote(queries["c00"], term.emb, term.y, 4, 0.05, 0.02, [0, 5, 7])[1], atol=1e-12)
    assert term.search({"c00": queries["c00"]}, exclude_ids={"c00": term.ids}) == {}


# ----------------------------------------------------------------------------- end to end

def test_compute_terms_knn_equals_direct_model_calls(knn_root):
    root, model = knn_root
    photos = make_photos(root / "photos")
    items = [(name, str(path)) for name, path in photos.items()]
    knobs = full_knobs(root, knn=knn_conf())
    terms, stats = vt.compute_terms(items, knobs, root, batch_size=2)
    good = ["a", "b", "g", "r"]
    assert sorted(terms) == good and all(set(entry) == {"knn"} for entry in terms.values())
    assert set(stats["knn"]["failures"]) == {"bad", "missing"} and stats["knn"]["n_ok"] == 4
    assert stats["device"] == "cpu" and stats["dtype"] == "float32" and stats["knn"]["on"]
    assert stats["knn"]["fp32_retry"] == 0 and stats["knn"]["batch_errors"] == 0
    assert {"files", "import", "decode", "knn_load", "knn_embed", "knn_search", "total"} <= set(stats["seconds"])
    term = vt.KnnTerm(knobs["knn"], root)
    proc = siglip_processor(TINY_SIGLIP["image_size"])
    for name in good:
        e = ref_features(model, proc, photos[name])
        e /= np.linalg.norm(e)
        _, K = ref_vote(e, term.emb, term.y, 10, 0.05, 0.02)
        assert len(terms[name]["knn"]) == 8
        assert np.allclose(terms[name]["knn"], K, rtol=0, atol=1e-5), name


def test_off_knobs_read_and_import_nothing(tmp_path):
    code = ("import sys; sys.path.insert(0, %r)\n"
            "from big import vision_terms27 as vt\n"
            "for knobs in ({}, None, {'kw': {}}):\n"
            "    terms, stats = vt.compute_terms([('a', '/nonexistent.jpg')], knobs, %r)\n"
            "    assert terms == {} and stats['notes'] == [], stats\n"
            "bad = [m for m in ('torch', 'transformers', 'PIL', 'safetensors') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n") % (str(ROOT), str(tmp_path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


def test_files_that_fail_turn_the_term_off_without_raising(knn_root):
    root, _ = knn_root
    items = [("a", str(make_photos(root / "photos")["a"]))]

    def run(conf):
        terms, stats = vt.compute_terms(items, {"knn": conf}, root)
        assert terms == {} and stats["knn"] == {"on": False}, stats
        return " ".join(stats["notes"])

    assert "not in the submission folder" in run(knn_conf(corpus="knn/nope.npz"))
    assert "relative path" in run(knn_conf(corpus="/etc/passwd"))
    assert "relative path" in run(knn_conf(tower="../knn/tower"))
    assert "k >= 1" in run(knn_conf(k=0))
    assert "an object" in run("knn/corpus.npz")
    side = vt.sidecar_path(root / "knn" / "corpus.npz")
    saved = side.read_text()
    side.write_text(saved.replace(json.loads(saved)["sha256"], "0" * 64))
    assert "differs from its sidecar" in run(knn_conf())
    side.write_text(saved)
    tower_side = vt.sidecar_path(root / "knn" / "tower" / "model.safetensors")
    saved_tower = tower_side.read_text()
    tower_side.write_text(saved_tower.replace(json.loads(saved_tower)["sha256"], "f" * 64))
    assert "differs from its sidecar" in run(knn_conf())
    tower_side.write_text("{not json")
    assert "unreadable" in run(knn_conf())
    tower_side.write_text(saved_tower)
    cfg = root / "knn" / "tower" / "config.json"
    cfg.write_text(json.dumps(dict(TINY_SIGLIP, hidden_size=64)))
    assert "hidden_size" in run(knn_conf())
    cfg.write_text(json.dumps(TINY_SIGLIP))
    (root / "knn" / "tower" / "model.safetensors").rename(root / "knn" / "tower" / "gone.safetensors")
    assert "model.safetensors missing" in run(knn_conf())


def test_weights_that_do_not_fit_and_odd_inputs_never_raise(knn_root):
    root, _ = knn_root
    photos = make_photos(root / "photos")
    tower = root / "knn" / "tower"
    torch.manual_seed(5)
    other = transformers.SiglipVisionModel(transformers.SiglipVisionConfig(**dict(TINY_SIGLIP, num_hidden_layers=1)))
    save_file({k: v.half().contiguous() for k, v in other.state_dict().items()}, str(tower / "model.safetensors"))
    vt.write_sidecar(tower / "model.safetensors")                      # a valid file, but missing layer 1
    terms, stats = vt.compute_terms([("a", str(photos["a"]))], {"knn": knn_conf()}, root)
    assert terms == {} and stats["knn"] == {"on": False} and "Missing key" in " ".join(stats["notes"])
    for items in (None, [], [None, ("x",), (1, "p"), ("id", 3)], "abc"):
        terms, stats = vt.compute_terms(items, {"knn": knn_conf()}, root)
        assert terms == {}
    terms, stats = vt.compute_terms([("a", str(photos["a"]))], {"knn": knn_conf()}, root, dtype="no-such-dtype")
    assert terms == {} and "knn off" in " ".join(stats["notes"])


def test_deadline_leaves_photos_without_terms(knn_root):
    root, _ = knn_root
    photos = make_photos(root / "photos")
    items = [(n, str(photos[n])) for n in ("a", "b")]
    terms, stats = vt.compute_terms(items, {"knn": knn_conf()}, root, deadline=time.monotonic() - 1)
    assert terms == {} and set(stats["knn"]["failures"]) == {"a", "b"}
    assert "deadline" in stats["knn"]["failures"]["a"]


def test_half_rows_that_overflow_are_recomputed_in_float32():
    class Out:
        def __init__(self, pooled):
            self.pooler_output = pooled
            self.last_hidden_state = pooled[:, None, :]

    class Fake:
        def __init__(self):
            self.dtype = torch.float16
            self.calls = []

        def float(self):
            self.dtype = torch.float32
            return self

        def __call__(self, pixel_values):
            self.calls.append((pixel_values.shape[0], pixel_values.dtype))
            pooled = pixel_values.float().mean(dim=(2, 3))
            if self.dtype == torch.float16:                         # the half model overflows on the brightest photo
                pooled[pixel_values.float().mean(dim=(1, 2, 3)) > 0.5] = float("inf")
            return Out(pooled)

    decoded = {"dark": {(4, "bilinear"): np.zeros((4, 4, 3), np.uint8)},
               "bright": {(4, "bilinear"): np.full((4, 4, 3), 255, np.uint8)}}
    model, info = Fake(), {}
    feats, failures = vt.embed_rows(model, ["dark", "bright", "absent"], decoded, (4, "bilinear"), vt.SIGLIP_MEAN,
                                    vt.SIGLIP_STD, "pooled", 0, "cpu", torch.float16, info=info)
    assert set(feats) == {"dark", "bright"} and failures == {} and np.isfinite(feats["bright"]).all()
    assert model.calls == [(2, torch.float16), (1, torch.float32)] and info == {"fp32_retry": 1, "batch_errors": 0}


def test_a_batch_that_raises_is_retried_photo_by_photo():
    class Out:
        def __init__(self, pooled):
            self.pooler_output = pooled

    def model(pixel_values):
        if pixel_values.shape[0] > 1:
            raise RuntimeError("CUDA out of memory (simulated)")
        if pixel_values.float().mean() > 0.5:
            raise RuntimeError("this photo breaks the model")
        return Out(pixel_values.float().mean(dim=(2, 3)))

    decoded = {n: {(4, "bilinear"): np.full((4, 4, 3), v, np.uint8)} for n, v in (("a", 0), ("b", 255), ("c", 10))}
    info = {}
    feats, failures = vt.embed_rows(model, ["a", "b", "c"], decoded, (4, "bilinear"), vt.SIGLIP_MEAN, vt.SIGLIP_STD,
                                    "pooled", 0, "cpu", torch.float32, batch_size=3, info=info)
    assert set(feats) == {"a", "c"} and set(failures) == {"b"} and "breaks" in failures["b"]
    assert info == {"fp32_retry": 0, "batch_errors": 1}


# ----------------------------------------------------------------------------- classifier

def write_member(root, name, model, backbone, feature, preproc, dtype=torch.float16, seed=0, prefix=""):
    hidden = model.config.hidden_size
    dim = hidden * (1 if feature == "pooled" else 2)
    gen = torch.Generator().manual_seed(seed)
    head_w = (torch.randn(8, dim, generator=gen) * 0.3).to(dtype)
    head_b = (torch.randn(8, generator=gen)).to(dtype)
    state = {prefix + k: v.detach().to(dtype).contiguous() for k, v in model.state_dict().items()}
    state.update({"head.weight": head_w, "head.bias": head_b})
    path = root / "cls" / f"{name}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path))
    config = TINY_SIGLIP if backbone == "siglip" else TINY_DINO
    entry = {"name": name, "backbone": backbone, "vision_config": dict(config), "preproc": preproc,
             "feature": feature, "weights": f"cls/{name}.safetensors", "sha256": vt.sha256_file(path),
             "hf_name": "test", "dtype": str(dtype)}
    return entry, head_w.double().numpy(), head_b.double().numpy()


def write_manifest(root, members, **override):
    manifest = dict({"format": "kw_cls_v1", "codes": list(MAJOR_CODES), "combine": "mean_logit", "members": members},
                    **override)
    (root / "cls").mkdir(parents=True, exist_ok=True)
    (root / "cls" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def cls_root(tmp_path):
    dino, sig = tiny_dino(), tiny_siglip(seed=4)
    pre_d = {"size": 42, "resample": "bicubic", "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "aspect": "stretched"}
    pre_s = {"size": 32, "resample": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3, "aspect": "stretched"}
    m_d, wd, bd = write_member(tmp_path, "d0", dino, "dinov2_reg", "cls_mean", pre_d, seed=1, prefix="backbone.")
    m_s, ws, bs = write_member(tmp_path, "s0", sig, "siglip", "pooled", pre_s, dtype=torch.bfloat16, seed=2)
    with torch.no_grad():                                           # bf16 file: the reference sees the same numbers
        for p in sig.parameters():
            p.copy_(p.bfloat16().float())
    write_manifest(tmp_path, [m_d, m_s])
    refs = {"d0": (dino, bit_processor(42), "cls_mean", 1 + TINY_DINO["num_register_tokens"], wd, bd),
            "s0": (sig, siglip_processor(32), "pooled", 0, ws, bs)}
    return tmp_path, refs, [m_d, m_s]


def test_classifier_mean_logit_equals_direct_model_calls(cls_root):
    root, refs, _ = cls_root
    photos = make_photos(root / "photos")
    items = [(name, str(path)) for name, path in photos.items()]
    knobs = full_knobs(root, classifier={"manifest": "cls/manifest.json"})
    terms, stats = vt.compute_terms(items, knobs, root, batch_size=3)
    assert sorted(terms) == ["a", "b", "g", "r"] and all(set(e) == {"classifier"} for e in terms.values())
    assert stats["classifier"]["on"] and [m["name"] for m in stats["classifier"]["members"]] == ["d0", "s0"]
    assert set(stats["classifier"]["failures"]) == {"bad", "missing"}
    for name in terms:
        logits = []
        for model, proc, feature, n_skip, w, b in refs.values():
            logits.append(ref_features(model, proc, photos[name], feature, n_skip) @ w.T + b)
        assert np.allclose(terms[name]["classifier"], np.mean(logits, axis=0), rtol=0, atol=1e-4), name


def test_classifier_contract_failures_turn_it_off(cls_root):
    root, _, members = cls_root
    items = [("a", str(make_photos(root / "photos")["a"]))]
    conf = {"classifier": {"manifest": "cls/manifest.json"}}

    def off(**override):
        write_manifest(root, override.pop("members", members), **override)
        terms, stats = vt.compute_terms(items, conf, root)
        assert terms == {} and stats["classifier"] == {"on": False}, stats
        return " ".join(stats["notes"])

    assert "differs from the manifest" in off(members=[members[0], dict(members[1], sha256="a" * 64)])
    assert "format" in off(format="kw_cls_v0")
    assert "codes" in off(codes=list(reversed(MAJOR_CODES)))
    assert "mean_logit" in off(combine="mean_prob")
    assert "non-empty" in off(members=[])
    assert "not in the submission folder" in off(members=[dict(members[0], weights="cls/nope.safetensors")])
    assert "head shapes" in off(members=[dict(members[0], feature="pooled")])
    assert "preproc.size" in off(members=[dict(members[1], preproc=dict(members[1]["preproc"], size=48))])
    assert "backbone" in off(members=[dict(members[0], backbone="clip")])
    assert "repeat" in off(members=[members[0], dict(members[1], name="d0")])
    (root / "cls" / "manifest.json").write_text("{oops")
    terms, stats = vt.compute_terms(items, conf, root)
    assert terms == {} and "unreadable" in " ".join(stats["notes"])


def test_both_terms_together_and_one_failing_leaves_the_other(knn_root):
    root, model = knn_root
    dino = tiny_dino()
    pre = {"size": 28, "resample": "bicubic", "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "aspect": "stretched"}
    member, _, _ = write_member(root, "d0", dino, "dinov2_reg", "pooled", pre)
    write_manifest(root, [member])
    photos = make_photos(root / "photos")
    items = [(n, str(photos[n])) for n in ("a", "r", "bad")]
    knobs = full_knobs(root, knn=knn_conf(), classifier={"manifest": "cls/manifest.json"})
    terms, stats = vt.compute_terms(items, knobs, root, dtype="float32")
    assert sorted(terms) == ["a", "r"] and all(set(e) == {"knn", "classifier"} for e in terms.values())
    assert stats["knn"]["n_ok"] == 2 and stats["classifier"]["n_ok"] == 2
    write_manifest(root, [dict(member, sha256="0" * 64)])
    terms, stats = vt.compute_terms(items, knobs, root)
    assert sorted(terms) == ["a", "r"] and all(set(e) == {"knn"} for e in terms.values())
    assert stats["classifier"] == {"on": False} and stats["knn"]["on"]


# ----------------------------------------------------------------------------------------------
# Review fixes (12/02): manifest keys outside kw_cls_v1, no model load after the deadline

def test_manifest_keys_outside_the_contract_turn_the_classifier_off(cls_root):
    root, _refs, members = cls_root
    photos = make_photos(root / "photos")
    items = [("a", str(photos["a"]))]
    conf = {"classifier": {"manifest": "cls/manifest.json"}}
    base, stats = vt.compute_terms(items, conf, root)
    assert stats["classifier"]["on"]                                   # hf_name / dtype: provenance keys, allowed
    for change, top in ((lambda m: dict(m, temperature=[4.0] * 8), {}),
                        (lambda m: dict(m, tta="hflip"), {}),
                        (lambda m: dict(m, preproc=dict(m["preproc"], crop="center")), {}),
                        (lambda m: m, {"calibration": {"platt": [[2.0, -1.0]] * 8}})):
        write_manifest(root, [change(m) for m in members], **top)
        got, stats = vt.compute_terms(items, conf, root)
        assert got == {} and not stats["classifier"]["on"]
        assert any("keys outside kw_cls_v1" in note for note in stats["notes"])
    write_manifest(root, members)


def test_no_model_is_built_once_the_deadline_has_passed(knn_root, cls_root, monkeypatch):
    root, _ = knn_root
    photos = make_photos(root / "photos")
    items = [(n, str(photos[n])) for n in ("a", "b")]
    original = vt.decode_items
    monkeypatch.setattr(vt, "decode_items", lambda q, k, w=None, d=None: original(q, k, w, None))   # decode in time
    built = []
    real_build = vt.build_model
    monkeypatch.setattr(vt, "build_model", lambda *a, **kw: built.append(a[0]) or real_build(*a, **kw))
    terms, stats = vt.compute_terms(items, {"knn": knn_conf()}, root, deadline=time.monotonic() - 1)
    assert built == [] and terms == {}
    assert set(stats["knn"]["failures"].values()) == {"deadline"}
    croot, _refs, _members = cls_root
    photos = make_photos(croot / "photos")
    items = [(n, str(photos[n])) for n in ("a", "b")]
    terms, stats = vt.compute_terms(items, {"classifier": {"manifest": "cls/manifest.json"}}, croot,
                                    deadline=time.monotonic() - 1)
    assert built == [] and terms == {}
