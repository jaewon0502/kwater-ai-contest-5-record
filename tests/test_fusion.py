"""A·B fusion (cfg.fusion_probe, contract C9 paragraph "A·B fusion"): the 실험 A probe on the vision
features of the generation forward (pA), averaged with the header P(Y) (pB). GPU 미검증: everything here
runs on CPU, on the tiny random Qwen3-VL (kw.tiny_model) for the model parts.

What is proven:
  * kw.rt.fusion is kw.expa.probe.apply_probe bit for bit, and refuses every malformed probe;
  * probe_probs equal an independent vision forward on the same pixels (embed.py's _Qwen recipe, the
    base model without the adapter), so the tower inside the PEFT model is the base tower;
  * with thresholds the forced header is exactly fused_probs >= threshold, and the offline fused
    decision of tools/forced_exactness.py --fused matches the forced run;
  * capture or probe failures fall back to pB per row, without raising;
  * fusion off: submission.jsonl and raw.jsonl are byte-identical to the runtime before fusion existed
    (taken from git), with and without header thresholds;
  * assemble copies a good probe, pack_zip accepts it and refuses each bad case;
  * Q15 per-code fusion (fusion_mode "logit", fusion_codes): the recorded fused_probs, ForceHook's values
    and tools/forced_exactness.py all come from kw.rt.fusion.fused_value and equal kw.expb_judge.percode_logit
    to the last bit; a forced run decides a B-only code by pB and a fused code by the logit rule; the
    defaults ("prob", []) are byte-identical to the runtime before Q15 (taken from git) with fusion on;
    assemble and pack_zip refuse each bad setting.

    .venv/bin/python -m pytest tests/test_fusion.py -q
"""

import dataclasses
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from kw import infer_val, paths, tiny_model
from kw.expa import embed
from kw.expa import probe as expa_probe
from kw.rt import fusion, header as header_rule, postprocess, runner, vlm
from kw.rt.codes import MAJOR_CODES
from kw.rt.config import RuntimeConfig
from test_header_force import p_of, run_planted
from test_runner_e2e import TINY_CONFIG, Case, lock, unlock
from test_runner_e2e import codes as line_codes
from test_vlm_tiny_e2e import header, kit_items, make_cfg, same_photo, scripted, trained  # noqa: F401
from test_vlm_tiny_e2e import pytestmark as E2E_MARKS

TOOLS = paths.REPO / "tools"
sys.path.insert(0, str(TOOLS))
import assemble_submission  # noqa: E402
import forced_exactness  # noqa: E402
import pack_zip  # noqa: E402

CODES = tuple(MAJOR_CODES)
REAL_PROBE = paths.DATA / "expa" / "splits4d9c" / "probe_qwen3vl4b-tower__lastmean_mergermean.npz"


def needs_e2e(test):
    """The skip conditions of tests/test_vlm_tiny_e2e.py (training file, base tokenizer, kit photos), put on
    the tests that use its fixtures only: the numpy-only tests of this module run without any data."""
    for mark in E2E_MARKS:
        test = mark(test)
    return test


# ----------------------------------------------------------------------------- probe files

def probe_dict(dim, seed=0, mean=None, std=None, bias=None, scale=1.5, **info):
    rng = np.random.default_rng(seed)
    model = {"W": rng.normal(size=(len(CODES), dim)) / math.sqrt(dim) * scale,
             "b": np.zeros(len(CODES)) if bias is None else np.asarray(bias, dtype=np.float64),
             "mean": np.zeros(dim) if mean is None else np.asarray(mean, dtype=np.float64),
             "std": np.ones(dim) if std is None else np.asarray(std, dtype=np.float64),
             "thresholds": np.full(len(CODES), 0.5), "codes": CODES,
             "feature": fusion.FEATURE, "encoder": fusion.ENCODER}
    model.update(info)
    return model


def save_probe(path, model):
    expa_probe.save_model(path, model)
    return path


def raw_npz(path, **arrays):
    """An .npz with exactly these arrays (for the malformed cases)."""
    np.savez(path, **arrays)
    return path


def good_arrays(dim=6):
    model = probe_dict(dim)
    return {"W": model["W"], "b": model["b"], "mean": model["mean"], "std": model["std"],
            "thresholds": model["thresholds"], "codes": np.array(CODES),
            "info": np.array(json.dumps({"feature": fusion.FEATURE, "encoder": fusion.ENCODER}))}


# ----------------------------------------------------------------------------- numpy only

def test_config_fields_file_and_environment(tmp_path, monkeypatch):
    cfg = RuntimeConfig()
    assert (cfg.fusion_probe, cfg.fusion_weight_a) == ("", 0.5)
    (tmp_path / "kw_config.json").write_text('{"fusion_probe": "p.npz", "fusion_weight_a": 0.3}', encoding="utf-8")
    assert (RuntimeConfig.load(tmp_path / "kw_config.json").fusion_probe,
            RuntimeConfig.load(tmp_path / "kw_config.json").fusion_weight_a) == ("p.npz", 0.3)
    monkeypatch.setenv("KW_FUSION_PROBE", "data/x.npz")
    monkeypatch.setenv("KW_FUSION_WEIGHT_A", "0.25")
    loaded = RuntimeConfig.load(tmp_path / "kw_config.json")
    assert (loaded.fusion_probe, loaded.fusion_weight_a) == ("data/x.npz", 0.25)
    monkeypatch.setenv("KW_FUSION_WEIGHT_A", "half")
    with pytest.raises(ValueError, match="KW_FUSION_WEIGHT_A"):
        RuntimeConfig.load(tmp_path / "kw_config.json")


def test_probe_probs_are_apply_probe_bit_for_bit(tmp_path):
    rng = np.random.default_rng(1)
    model = probe_dict(40, seed=3, mean=rng.normal(size=40), std=rng.uniform(0.5, 3.0, size=40), bias=rng.normal(size=8) * 4)
    path = save_probe(tmp_path / "p.npz", model)
    features = (rng.normal(size=(50, 40)) * 5).astype(np.float32)
    ours = fusion.probe_probs(fusion.load_probe(path), features)
    theirs = expa_probe.apply_probe(features, expa_probe.load_model(path))
    assert ours.dtype == np.float64 and np.array_equal(ours, theirs)
    if REAL_PROBE.is_file():                    # the probe that would ship, on random features of its width
        real = fusion.load_probe(REAL_PROBE, known_codes=CODES)
        assert real.codes == CODES and real.dim == 3584 and fusion.probe_pixels(real) == (131072, 393216)
        x = (rng.normal(size=(20, 3584)) * 3).astype(np.float32)
        assert np.array_equal(fusion.probe_probs(real, x), expa_probe.apply_probe(x, expa_probe.load_model(REAL_PROBE)))


def test_probe_rows_mark_non_finite_rows():
    probe = fusion.load_probe(io.BytesIO(_npz_bytes(good_arrays())))
    x = np.ones((4, 6), dtype=np.float32)
    x[1, 2] = np.nan
    x[2, 0] = np.inf                       # every W[c, 0] != 0: logits +-inf, pA exactly 0.0 / 1.0 (finite)
    assert np.all(probe.W[:, 0] != 0) and np.isfinite(fusion.probe_probs(probe, x)[2]).all()
    rows, reason = fusion.probe_rows(probe, x)
    assert rows[1] is None and rows[2] is None and "[1, 2]" in reason       # the infinite feature row falls back too
    assert rows[0] is not None and list(rows[0]) == list(CODES) and rows[3] == rows[0]
    assert fusion.probe_rows(probe, x[[0, 3]]) == ([rows[0], rows[0]], "")
    with pytest.raises(fusion.ProbeError):
        fusion.probe_rows(probe, np.ones((3, 5)))


def _npz_bytes(arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _bad_cases():
    good = good_arrays()
    nan_w = good["W"].copy()
    nan_w[0, 0] = np.nan
    zero_std = good["std"].copy()
    zero_std[2] = 0.0
    return {
        "missing W": {k: v for k, v in good.items() if k != "W"},
        "missing info": {k: v for k, v in good.items() if k != "info"},
        "W one-dimensional": dict(good, W=good["W"][0]),
        "b wrong length": dict(good, b=good["b"][:5]),
        "mean wrong length": dict(good, mean=good["mean"][:3]),
        "std wrong length": dict(good, std=np.ones(7)),
        "thresholds wrong length": dict(good, thresholds=np.ones(3)),
        "codes wrong count": dict(good, codes=np.array(CODES[:7])),
        "codes repeat": dict(good, codes=np.array(CODES[:7] + CODES[:1])),
        "codes not strings": dict(good, codes=np.arange(8)),
        "NaN in W": dict(good, W=nan_w),
        "infinite b": dict(good, b=np.full(8, np.inf)),
        "std zero": dict(good, std=zero_std),
        "std negative": dict(good, std=-good["std"]),
        "info not JSON": dict(good, info=np.array("not json")),
        "info a list": dict(good, info=np.array("[1, 2]")),
        "other feature": dict(good, info=np.array(json.dumps({"feature": "lastmean+deep5mean"}))),
        "no feature": dict(good, info=np.array(json.dumps({"encoder": fusion.ENCODER}))),
        "other encoder": dict(good, info=np.array(json.dumps({"feature": fusion.FEATURE, "encoder": "siglip2-so400m-384"}))),
        "W as strings": dict(good, W=np.array([["a"] * 6] * 8)),
        "pickled object": dict(good, W=np.array([None] * 8, dtype=object)),
    }


@pytest.mark.parametrize("case", sorted(_bad_cases()))
def test_load_probe_refuses_each_malformed_file(tmp_path, case):
    path = tmp_path / "bad.npz"
    path.write_bytes(_npz_bytes(_bad_cases()[case]))
    with pytest.raises(fusion.ProbeError):
        fusion.load_probe(path)


def test_load_probe_other_refusals(tmp_path):
    with pytest.raises(fusion.ProbeError):
        fusion.load_probe(tmp_path / "missing.npz")
    (tmp_path / "text.npz").write_text("hello", encoding="utf-8")
    with pytest.raises(fusion.ProbeError):
        fusion.load_probe(tmp_path / "text.npz")
    np.save(tmp_path / "plain.npy", np.ones(3))
    with pytest.raises(fusion.ProbeError):
        fusion.load_probe(tmp_path / "plain.npy")
    good = io.BytesIO(_npz_bytes(good_arrays()))
    with pytest.raises(fusion.ProbeError, match="without a header line"):
        fusion.load_probe(good, known_codes=CODES[:7])
    assert fusion.load_probe(io.BytesIO(_npz_bytes(good_arrays())), known_codes=CODES).dim == 6
    deep = dict(good_arrays(), info=np.array("[" * 200000 + "]" * 200000))     # json.loads: RecursionError
    with pytest.raises(fusion.ProbeError, match="JSON object"):
        fusion.load_probe(io.BytesIO(_npz_bytes(deep)))


def test_probe_pixels_reads_two_positive_integers_or_nothing(tmp_path):
    def pixels(preproc):
        path = save_probe(tmp_path / "p.npz", probe_dict(6, encoders={fusion.ENCODER: {"preproc": preproc}}))
        return fusion.probe_pixels(fusion.load_probe(path))
    assert pixels({"min_pixels": 131072, "max_pixels": 393216}) == (131072, 393216)
    for bad in ({"min_pixels": float("inf"), "max_pixels": 393216},          # JSON Infinity: int() would overflow
                {"min_pixels": 131072.5, "max_pixels": 393216}, {"min_pixels": True, "max_pixels": 393216},
                {"min_pixels": "131072", "max_pixels": 393216}, {"min_pixels": 0, "max_pixels": 393216},
                {"max_pixels": 393216}, [131072, 393216], None):
        assert pixels(bad) is None, bad
    assert fusion.probe_pixels(fusion.load_probe(save_probe(tmp_path / "q.npz", probe_dict(6)))) is None
    assert fusion.probe_pixels(fusion.load_probe(save_probe(tmp_path / "r.npz", probe_dict(6, encoders=[1])))) is None


def test_8b_tower_probe_is_accepted_and_its_own_pixels_are_read(tmp_path):
    """Q21: a probe fitted on the 8B base model's tower loads; its pixel range is read from its own encoder entry
    (an entry under the 4B name alone does not count). Any other encoder name is still refused."""
    px = {"preproc": {"min_pixels": 131072, "max_pixels": 393216}}
    own = save_probe(tmp_path / "a.npz", probe_dict(6, encoder="qwen3vl8b-tower", encoders={"qwen3vl8b-tower": px}))
    assert fusion.probe_pixels(fusion.load_probe(own)) == (131072, 393216)
    other = save_probe(tmp_path / "b.npz", probe_dict(6, encoder="qwen3vl8b-tower", encoders={fusion.ENCODER: px}))
    assert fusion.probe_pixels(fusion.load_probe(other)) is None
    four = save_probe(tmp_path / "c.npz", probe_dict(6, encoders={fusion.ENCODER: px}))
    assert fusion.probe_pixels(fusion.load_probe(four)) == (131072, 393216)
    with pytest.raises(fusion.ProbeError):
        fusion.load_probe(save_probe(tmp_path / "d.npz", probe_dict(6, encoder="qwen3vl2b-tower")))


def test_setup_fusion_never_raises(tmp_path, monkeypatch):
    """Whatever the probe or a check does, setup_fusion turns fusion off with a note: load_generator (and
    with it every photo of the run) never fails over fusion_probe."""
    plan = type("Plan", (), {"codes": list(CODES)})()
    raw_npz(tmp_path / "deep.npz", **dict(good_arrays(), info=np.array("[" * 200000 + "]" * 200000)))
    save_probe(tmp_path / "ok.npz", probe_dict(6))
    cases = [("deep.npz", "probe info must be a JSON object"),
             ("ok.npz", "the vision tower cannot be hooked")]            # model None: no tower
    for name, words in cases:
        notes = []
        assert vlm.setup_fusion(None, RuntimeConfig(fusion_probe=name), tmp_path, plan, notes) is None
        assert any(words in note and note.endswith("A·B fusion is off") for note in notes), (name, notes)

    def planted(*_args, **_kwargs):
        raise OverflowError("planted")
    for target in ("load_probe", "probe_pixels"):
        monkeypatch.setattr(fusion, target, planted)
        notes = []
        model = None if target == "load_probe" else object()
        if target == "probe_pixels":       # reach probe_pixels: a tower of the probe's width
            monkeypatch.setattr(vlm, "find_vision_tower", lambda _model: object())
            monkeypatch.setattr(vlm, "vision_dims", lambda _visual: (2, 4, 2))
        assert vlm.setup_fusion(model, RuntimeConfig(fusion_probe="ok.npz"), tmp_path, plan, notes) is None
        assert notes == ["fusion_probe: setup failed (OverflowError: planted); A·B fusion is off"], notes
        monkeypatch.undo()


def test_fuse_weight_and_fused_probs():
    assert fusion.fuse(0.8, 0.2, 0.5) == 0.5 and fusion.fuse(0.8, 0.2, 1.0) == 0.8 and fusion.fuse(0.8, 0.2, 0.0) == 0.2
    assert fusion.fuse(0.3, 0.3, 0.5) == 0.3                   # equal inputs give the input exactly
    for value, want in ((0.5, 0.5), (0, 0.0), (1, 1.0), (True, None), (1.5, None), (-0.1, None), (float("nan"), None),
                        ("0.5", None), (None, None)):
        assert fusion.weight_value(value) == want
    probs = {"fall_height": 0.2, "other": 0.6, "confined_space": 0.9}         # a rare code outside the probe
    fused = fusion.fused_probs(probs, {"fall_height": 0.8, "other": 0.0}, 0.25)
    assert list(fused) == list(probs) and fused["confined_space"] == 0.9
    assert fused["fall_height"] == 0.25 * 0.8 + 0.75 * 0.2 and fused["other"] == 0.75 * 0.6
    assert fusion.fused_probs(None, {"other": 1.0}, 0.5) is None and fusion.fused_probs(probs, None, 0.5) is None
    assert fusion.decide(0.5, 0.5) and not fusion.decide(math.nextafter(0.5, 0.0), 0.5)


def test_kw_rt_fusion_imports_numpy_only():
    source = (paths.REPO / "kw" / "rt" / "fusion.py").read_text(encoding="utf-8")
    imported = {line.split()[1].split(".")[0] for line in source.splitlines() if line.startswith(("import ", "from "))}
    assert imported <= {"json", "math", "dataclasses", "numpy"}, imported


# ----------------------------------------------------------------------------- tools/forced_exactness.py --fused

def test_forced_exactness_fused_mode(tmp_path):
    codes = list(CODES)

    def record(image_id, pb, pa, yes, fused=None):
        out = {"image_id": image_id, "text": "".join(f"{c}: {'Y' if yes[c] else 'N'}\n" for c in codes) + "{}",
               "header_probs": dict.fromkeys(codes, pb), "probe_probs": dict.fromkeys(codes, pa)}
        if fused is not None:
            out["fused_probs"] = dict.fromkeys(codes, fused)
        return out

    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    all_yes = dict.fromkeys(codes, True)
    # a: pB 0.6, pA 0.2 -> fused 0.4 < 0.5: every line flips under fusion (pB alone would not flip)
    # b: pB 0.9, pA 0.9 -> fused 0.9: nothing flips; c: no probe_probs (fusion fell back): skipped
    unforced = write("raw.jsonl", [record("a", 0.6, 0.2, all_yes), record("b", 0.9, 0.9, all_yes),
                                   {"image_id": "c", "text": "".join(f"{x}: Y\n" for x in codes), "header_probs": dict.fromkeys(codes, 0.9),
                                    "probe_probs": None}])
    thresholds = write("kw_config.json", [])
    thresholds.write_text(json.dumps({"header_thresholds": dict.fromkeys(codes, 0.5), "fusion_weight_a": 0.5}), encoding="utf-8")
    report = tmp_path / "report.json"
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--fused", "--json", str(report)]) == 0
    result = json.loads(report.read_text(encoding="utf-8"))
    assert (result["photos"], result["skipped"], result["weight"]) == (2, 1, 0.5)
    assert result["codes"][codes[0]] == {"photos": 2, "flipped": 1, "earlier_flip": 0, "near": 1, "at_risk": 0}
    assert result["codes"][codes[1]] == {"photos": 2, "flipped": 1, "earlier_flip": 1, "near": 1, "at_risk": 1}
    # Without --fused the same file decides with pB alone: nothing flips, and photo c counts.
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--json", str(report)]) == 0
    plain = json.loads(report.read_text(encoding="utf-8"))
    assert plain["photos"] == 3 and all(row["flipped"] == 0 for row in plain["codes"].values()) and "weight" not in plain
    # --weight overrides the file: with w = 0 the fused value is pB again.
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--fused", "--weight", "0",
                                  "--json", str(report)]) == 0
    assert all(row["flipped"] == 0 for row in json.loads(report.read_text(encoding="utf-8"))["codes"].values())

    # A forced run that wrote the fused header: exact. One that wrote pB's header for photo a: not exact.
    no = dict.fromkeys(codes, False)
    good = write("forced.jsonl", [record("a", 0.6, 0.2, no, fused=0.4), record("b", 0.9, 0.9, all_yes)])
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--fused",
                                  "--forced", str(good), "--json", str(report)]) == 0
    rows = json.loads(report.read_text(encoding="utf-8"))["codes"]
    assert rows[codes[0]]["mismatch"] == 0 and all(row["max_diff_exact"] == 0 for row in rows.values())
    bad = write("bad.jsonl", [record("a", 0.6, 0.2, all_yes, fused=0.4)])
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--fused", "--forced", str(bad)]) == 1
    with pytest.raises(SystemExit):
        forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--fused", "--weight", "2"])
    with pytest.raises(SystemExit):
        forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--weight", "0.5"])


# ----------------------------------------------------------------------------- runner bookkeeping

def test_runner_ranks_by_fused_probs_and_reports_fusion(tmp_path):
    run = runner._Run(tmp_path, tmp_path / "out", tmp_path, 0.0)
    assert run.report()["fusion_applied"] is False and run.counters()["fusion_applied"] is False
    runner._apply_message(run, {"records": [], "counters": {"fusion_applied": True, "header_forced": True}}, set())
    assert run.fusion_applied is True and run.report()["fusion_applied"] is True
    run.cfg = RuntimeConfig(header_thresholds=dict.fromkeys(CODES, 0.5))
    pb = dict.fromkeys(CODES, 0.1)
    run.records = {"a": {"header_probs": pb, "fused_probs": dict(pb, other=0.9, slip_trip=0.7)},
                   "b": {"header_probs": dict(pb, fall_height=0.8), "fused_probs": None}}       # b fell back
    chosen = runner._threshold_codes(run, {"a": "x", "b": "y"})
    assert chosen == {"a": ["other", "slip_trip"], "b": ["fall_height"]}
    # Both fields survive the runner's reading of a generator output, an object or a dict.
    from kw.rt.generator import GenOut
    got = runner._as_out(GenOut("t", {"a": 0.1}, 3, False, "", probe_probs={"a": 0.2}, fused_probs={"a": 0.15}))
    assert (got.header_probs, got.probe_probs, got.fused_probs) == ({"a": 0.1}, {"a": 0.2}, {"a": 0.15})
    got = runner._as_out({"text": "t", "probe_probs": {"a": 0.2}, "fused_probs": [1]})
    assert got.probe_probs == {"a": 0.2} and got.fused_probs is None
    assert runner._as_out(GenOut("t")).probe_probs is None
    # A record that cannot travel loses the probability fields, all three, and only those it had.
    cycle = {}
    cycle["self"] = cycle                                  # json.dumps refuses a circular structure
    record = {"image_id": "a", "text": "t", "header_probs": cycle, "probe_probs": {"x": 0.5}, "fused_probs": None}
    sent = json.loads(runner._portable(record))
    assert sent["header_probs"] is None and sent["probe_probs"] is None and sent["fused_probs"] is None and sent["text"] == "t"
    assert "probe_probs" not in json.loads(runner._portable({"image_id": "a", "text": "t", "header_probs": cycle}))


# ----------------------------------------------------------------------------- the generator (tiny model, CPU)

def independent_features(model_dir, image_paths, min_pixels, max_pixels):
    """kw.expa.embed._Qwen.__call__ on the base model's vision tower (no adapter): a separate forward."""
    import torch
    from transformers import AutoImageProcessor, Qwen3VLForConditionalGeneration
    base = Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True).eval()
    visual = base.model.visual
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True, use_fast=True,
                                                   min_pixels=min_pixels, max_pixels=max_pixels)
    processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
    batch = processor(images=[embed.load_image(path) for path in image_paths], return_tensors="pt")
    grid = batch["image_grid_thw"]
    n_tok = grid.prod(-1).tolist()
    captured = {}
    hook = visual.blocks[-1].register_forward_hook(lambda m, i, o: captured.__setitem__("last", o))
    try:
        with torch.inference_mode():
            merged, _deepstack = visual(batch["pixel_values"], grid_thw=grid)
    finally:
        hook.remove()
    unit = visual.config.spatial_merge_size ** 2
    last = torch.stack([t.float().mean(0) for t in torch.split(captured["last"], n_tok)]).numpy()
    mean = torch.stack([t.float().mean(0) for t in torch.split(merged, [n // unit for n in n_tok])]).numpy()
    return np.concatenate([last, mean], axis=1), batch


@pytest.fixture(scope="module")
def tiny_probe(trained, tmp_path_factory):
    """A probe of the tiny tower's width, standardised on the kit photos so pA is spread over (0, 1)."""
    cfg = RuntimeConfig()
    features, _batch = independent_features(trained["model"], [path for _, path in kit_items()], cfg.min_pixels, cfg.max_pixels)
    model = probe_dict(features.shape[1], seed=7, mean=features.mean(0), std=features.std(0) + 1e-3, scale=2.0)
    return save_probe(tmp_path_factory.mktemp("probe") / "tiny_probe.npz", model)


def fused_generator(trained, probe_path, **changes):
    return vlm.load_generator(make_cfg(trained, fusion_probe=str(probe_path), **changes), paths.REPO)


@needs_e2e
def test_generation_processor_equals_the_expa_processor(trained):
    """The pixel_values the generation path builds (kw.rt.vlm.load_processor, AutoProcessor) equal those
    of kw.expa.embed's Qwen2VLImageProcessorFast at the same pixel range, photo by photo and batched."""
    import torch
    from transformers import AutoImageProcessor
    cfg = RuntimeConfig()
    generation = vlm.load_processor(trained["model"], cfg.min_pixels, cfg.max_pixels)
    expa = AutoImageProcessor.from_pretrained(str(trained["model"]), local_files_only=True, use_fast=True,
                                              min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
    expa.size = {"shortest_edge": cfg.min_pixels, "longest_edge": cfg.max_pixels}
    assert type(generation.image_processor).__name__ == type(expa).__name__ == "Qwen2VLImageProcessorFast"
    prefix = vlm.build_prefix(generation, "x")
    photos = [path for _, path in kit_items()]
    for path in photos:
        ours = generation(text=[prefix], images=[vlm.load_image(path)], return_tensors="pt")
        theirs = expa(images=[embed.load_image(path)], return_tensors="pt")
        assert torch.equal(ours["pixel_values"], theirs["pixel_values"]) and torch.equal(ours["image_grid_thw"], theirs["image_grid_thw"])
    images = [vlm.load_image(path) for path in photos[:4]]
    ours = generation(text=[prefix] * 4, images=images, padding=True, return_tensors="pt")
    assert torch.equal(ours["pixel_values"], expa(images=images, return_tensors="pt")["pixel_values"])


@needs_e2e
def test_probe_probs_equal_an_independent_vision_forward(trained, header, tiny_probe):
    """The adapter's generator records pA from the prefill; a separate forward of the BASE model's tower
    on the same photos, applied with kw.expa.probe, gives the same numbers."""
    gen = fused_generator(trained, tiny_probe)
    assert gen.fusion is not None and gen.fusion.probe.codes == CODES, gen.notes
    items = kit_items()[:4]
    outs = gen.generate(items, 4, None)
    cfg = RuntimeConfig()
    features, _batch = independent_features(trained["model"], [path for _, path in items], cfg.min_pixels, cfg.max_pixels)
    want = expa_probe.apply_probe(features, expa_probe.load_model(tiny_probe))
    for out, row in zip(outs, want):
        assert out.probe_probs is not None and list(out.probe_probs) == list(CODES)
        got = np.array([out.probe_probs[c] for c in CODES])
        assert np.abs(got - row).max() <= 1e-9, (got, row)
    assert gen.last_stats.get("fusion_fallback") == ""


@needs_e2e
def test_fusion_without_thresholds_records_only(trained, header, tiny_probe):
    """fusion_probe without header_thresholds: the model writes its own answer, unchanged; pA is recorded."""
    plain = vlm.load_generator(make_cfg(trained), paths.REPO)
    gen = fused_generator(trained, tiny_probe)
    assert plain.fusion is None and gen.thresholds is None
    items = kit_items()[:3]
    a, b = plain.generate(items, 40, None), gen.generate(items, 40, None)
    assert [o.text for o in a] == [o.text for o in b] and [o.header_probs for o in a] == [o.header_probs for o in b]
    assert all(o.probe_probs is None and o.fused_probs is None for o in a)
    assert all(o.probe_probs is not None for o in b)
    assert all(o.fused_probs is None for o in b if o.header_probs is None)      # no header: nothing to fuse


def planted_case(trained, header, tiny_probe):
    """(planted logits per code, pA of the photo, pB per code) with the scripted all-Y header."""
    codes = list(CODES)
    planted = {code: [(1.5, 0.0), (-1.0, 0.0), (0.3, 0.0), (-0.2, 0.0)][k % 4] for k, code in enumerate(codes)}
    recorder = fused_generator(trained, tiny_probe)
    out, = run_planted(recorder, header, planted)
    assert out.probe_probs is not None and out.header_probs is not None
    for code in codes:
        assert out.header_probs[code] == pytest.approx(p_of(*planted[code]), abs=1e-5)
        assert out.fused_probs[code] == fusion.fuse(out.probe_probs[code], out.header_probs[code], 0.5)
    return planted, out


@needs_e2e
def test_forced_header_is_the_fused_decision_exactly(trained, header, tiny_probe):
    codes = list(CODES)
    planted, unforced = planted_case(trained, header, tiny_probe)
    pa, pb = unforced.probe_probs, unforced.header_probs
    fused = {c: fusion.fuse(pa[c], pb[c], 0.5) for c in codes}
    # Midway between pB and the fused value: the pB-only rule and the fused rule disagree on every such code.
    thresholds = {c: (pb[c] + fused[c]) / 2 for c in codes}
    thresholds[codes[0]] = fused[codes[0]]                                    # boundary: >= gives Y
    thresholds[codes[1]] = math.nextafter(fused[codes[1]], 1.0)               # one float above: N
    gen = fused_generator(trained, tiny_probe, header_thresholds=thresholds)
    assert gen.thresholds == [thresholds[c] for c in codes] and gen.fusion is not None
    outs = run_planted(gen, header, planted)          # one row, as the record-only run: the same vision forward
    for out in outs:
        decided, _rest = postprocess.split_header(out.text, codes)
        assert out.probe_probs == pa and out.header_probs == pb                 # same photo, same planted logits
        assert out.fused_probs == fused
        assert decided == {c: out.fused_probs[c] >= thresholds[c] for c in codes}, out.text[:400]
        assert decided[codes[0]] and not decided[codes[1]]
        pb_only = {c: out.header_probs[c] >= thresholds[c] for c in codes}
        assert sum(decided[c] != pb_only[c] for c in codes) >= 4              # fusion changed these decisions

    # The offline check on the same photos: unforced raw (record-only run) vs this forced run.
    raw = {"p": {"image_id": "p", "text": unforced.text, "header_probs": pb, "probe_probs": pa}}
    forced = {"p": {"image_id": "p", "text": outs[0].text, "header_probs": outs[0].header_probs,
                    "probe_probs": outs[0].probe_probs, "fused_probs": outs[0].fused_probs}}
    effective = header_rule.effective_thresholds(RuntimeConfig(header_thresholds=thresholds))
    result = forced_exactness.analyse(raw, effective, forced=forced, weight=0.5)
    assert sum(row["flipped"] for row in result["codes"].values()) > 0
    for code, row in result["codes"].items():
        if row["earlier_flip"] == 0:
            assert row["mismatch_exact"] == 0 and row["max_diff_exact"] == 0, (code, row)
    assert all(row["mismatch"] == 0 for row in result["codes"].values())       # planted logits ignore the context


@needs_e2e
def test_free_generation_with_fusion_obeys_the_rule(trained, header, tiny_probe):
    """No scripting: the tiny model's own logits, real photos; each forced line is fused >= threshold."""
    codes = list(CODES)
    gen = fused_generator(trained, tiny_probe, header_thresholds=dict.fromkeys(codes, 0.5))
    outs = gen.generate(kit_items()[:3], 60, None)
    for out in outs:
        decided, _rest = postprocess.split_header(out.text, codes)
        assert out.fused_probs is not None and list(out.fused_probs) == codes
        assert decided == {c: out.fused_probs[c] >= 0.5 for c in codes}
        assert all(out.fused_probs[c] == fusion.fuse(out.probe_probs[c], out.header_probs[c], 0.5) for c in codes)


@needs_e2e
def test_rare_codes_use_header_probabilities_alone(trained, header, tiny_probe):
    """include_rare_codes: 11 header lines, the probe knows 8; the three rare codes are decided by pB."""
    gen = fused_generator(trained, tiny_probe, include_rare_codes=True, header_thresholds={"confined_space": 0.0})
    assert gen.fusion is not None and len(gen.header.codes) == 11
    out, = gen.generate(kit_items()[:1], 80, None)
    rare = [c for c in gen.header.codes if c not in CODES]
    assert out.fused_probs is not None and len(out.fused_probs) == 11
    for code in rare:
        assert out.fused_probs[code] == out.header_probs[code] and code not in out.probe_probs
    decided, _rest = postprocess.split_header(out.text, gen.header.codes)
    assert decided["confined_space"] is True


@needs_e2e
def test_capture_or_probe_failure_falls_back_per_row(trained, header, tiny_probe, monkeypatch):
    codes = list(CODES)
    planted, unforced = planted_case(trained, header, tiny_probe)
    pa, pb = unforced.probe_probs, unforced.header_probs
    thresholds = {c: (pb[c] + fusion.fuse(pa[c], pb[c], 0.5)) / 2 for c in codes}
    pb_rule = {c: pb[c] >= thresholds[c] for c in codes}
    gen = fused_generator(trained, tiny_probe, header_thresholds=thresholds)

    # 1) the hook output cannot be read: every row falls back, the run goes on, the reason is noted once
    def broken(_output, _sizes):
        raise ValueError("planted hook failure")
    monkeypatch.setattr(vlm.VisionCapture, "means", staticmethod(broken))
    for _ in range(2):
        outs = run_planted(gen, header, planted, rows=2)
        for out in outs:
            decided, _rest = postprocess.split_header(out.text, codes)
            assert decided == pb_rule and out.probe_probs is None and out.fused_probs is None
            assert out.header_probs == pb
        assert "planted hook failure" in gen.last_stats["fusion_fallback"]
    assert sum("planted hook failure" in note for note in gen.notes) == 1
    monkeypatch.undo()

    # 2) NaN features for row 1 only: row 0 is fused, row 1 falls back
    original = vlm.VisionCapture.means

    def nan_row(output, sizes):
        values = original(output, sizes)
        values[1] = np.nan
        return values
    monkeypatch.setattr(vlm.VisionCapture, "means", staticmethod(nan_row))
    first, second = run_planted(gen, header, planted, rows=2)
    assert first.fused_probs is not None and second.probe_probs is None and second.fused_probs is None
    assert postprocess.split_header(second.text, codes)[0] == pb_rule
    assert postprocess.split_header(first.text, codes)[0] == {c: first.fused_probs[c] >= thresholds[c] for c in codes}
    assert "[1]" in gen.last_stats["fusion_fallback"]
    monkeypatch.undo()

    # 3) the hooks never fire (removed): every row falls back
    gen.fusion.capture.remove()
    out, = run_planted(gen, header, planted)
    assert out.probe_probs is None and postprocess.split_header(out.text, codes)[0] == pb_rule
    assert "no forward pass" in gen.last_stats["fusion_fallback"]


@needs_e2e
def test_setup_turns_fusion_off_with_a_note(trained, header, tmp_path):
    cases = {
        "missing": (tmp_path / "missing.npz", {}, "cannot be read"),
        "weight": (None, {"fusion_weight_a": 1.5}, "fusion_weight_a"),
        "weight bool": (None, {"fusion_weight_a": True}, "fusion_weight_a"),
        "width": (save_probe(tmp_path / "wide.npz", probe_dict(3584)), {}, "3584 feature columns"),
        "codes": (raw_npz(tmp_path / "codes.npz", **dict(good_arrays(96), codes=np.array(CODES[:7] + ("confined_space",)))),
                  {}, "without a header line"),
        "deep info": (raw_npz(tmp_path / "deep.npz", **dict(good_arrays(96), info=np.array("[" * 200000 + "]" * 200000))),
                      {}, "must be a JSON object"),
    }
    ok = save_probe(tmp_path / "ok.npz", probe_dict(96))
    for name, (path, changes, words) in cases.items():
        gen = fused_generator(trained, path or ok, **changes)
        assert gen.fusion is None, name
        assert any(words in note and "A·B fusion is off" in note for note in gen.notes), (name, gen.notes)
    noted = fused_generator(trained, save_probe(tmp_path / "px.npz", probe_dict(
        96, encoders={fusion.ENCODER: {"preproc": {"min_pixels": 1, "max_pixels": 2}}})))
    assert noted.fusion is not None and any("pA may be off scale" in note for note in noted.notes)
    # A pixel range the info cannot give as integers (JSON Infinity made load_generator raise OverflowError
    # before), or none at all: fusion stays on, the range is not checked, and the note says so.
    for name, encoders in (("inf", {fusion.ENCODER: {"preproc": {"min_pixels": float("inf"), "max_pixels": 2}}}), ("none", None)):
        model = probe_dict(96, **({"encoders": encoders} if encoders else {}))
        unrecorded = fused_generator(trained, save_probe(tmp_path / f"{name}.npz", model))
        assert unrecorded.fusion is not None, unrecorded.notes
        assert any("does not record the min/max pixels" in note for note in unrecorded.notes), unrecorded.notes
    assert vlm.load_generator(make_cfg(trained), paths.REPO).fusion is None            # off: no note either
    assert not any("fusion" in note for note in vlm.load_generator(make_cfg(trained), paths.REPO).notes)


# ----------------------------------------------------------------------------- kw.infer_val

@needs_e2e
def test_infer_val_records_fusion_and_decides_with_it(trained, header, tiny_probe, tmp_path, monkeypatch, capsys):
    codes = list(CODES)
    thresholds = dict.fromkeys(codes, 0.5)
    common = ["--input-dir", str(paths.KIT_SAMPLE_INPUT), "--limit", "3", "--no-score", "--model", str(trained["model"]),
              "--adapter", str(trained["adapter"]), "--prompt-file", str(trained["prompt"]), "--allow-cpu",
              "--log-file", str(tmp_path / "log.jsonl")]
    monkeypatch.setenv("KW_FUSION_PROBE", str(tiny_probe))
    monkeypatch.setenv("KW_HEADER_THRESHOLDS", json.dumps(thresholds))
    out = tmp_path / "forced47"
    assert infer_val.main(common + ["--max-new-tokens", "47", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "A·B 결합 적용: 0.5·P_A + 0.5·P(Y) · 머리줄을 결합값으로 씁니다" in printed
    config = json.loads((out / "summary.json").read_text(encoding="utf-8"))["config"]
    assert config["fusion_probe"] == str(tiny_probe) and config["fusion_weight_a"] == 0.5 and config["fusion_applied"] is True
    assert "fusion_mode" not in config and "fusion_codes" not in config         # the Q15 defaults keep the old keys
    assert len(config["fusion_probe_sha256"]) == 64
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["fusion_probe"] == str(tiny_probe)
    lines = {row["image_id"]: row for row in map(json.loads, (out / "output" / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    for row in map(json.loads, (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
        decided, _rest = postprocess.split_header(row["text"], codes)
        assert decided == {c: row["fused_probs"][c] >= 0.5 for c in codes}
        assert set(line_codes(lines[row["image_id"]])) == set(header_rule.threshold_codes(row["fused_probs"], thresholds, 3))

    # Record only (no thresholds): the texts are the ones of a run without fusion.
    monkeypatch.delenv("KW_HEADER_THRESHOLDS")
    recorded = tmp_path / "recorded"
    assert infer_val.main(common + ["--max-new-tokens", "12", "--out", str(recorded)]) == 0
    monkeypatch.delenv("KW_FUSION_PROBE")
    plain = tmp_path / "plain"
    assert infer_val.main(common + ["--max-new-tokens", "12", "--out", str(plain)]) == 0
    with_fusion = [json.loads(row) for row in (recorded / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    without = [json.loads(row) for row in (plain / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in with_fusion] == [r["text"] for r in without]
    assert all(r["probe_probs"] for r in with_fusion) and not any("probe_probs" in r or "fused_probs" in r for r in without)
    assert "fusion_probe" not in json.loads((plain / "summary.json").read_text(encoding="utf-8"))["config"]
    assert "fusion_probe" not in json.loads((plain / "run.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- runner end to end (main.py)

def _assemble(root, name, config, fusion_probe=None, old_code=None):
    prompt = root / "prompt.txt"
    prompt.write_text("현장사진의 위험요인을 지정된 JSON 하나로 답한다.", encoding="utf-8")
    out = root / name
    assemble_submission.assemble(out, model_dir=tiny_model.ensure(), prompt=prompt, config=config,
                                 fusion_probe=fusion_probe, with_wheelhouse=False)
    if old_code is not None:
        shutil.rmtree(out / "kw")
        shutil.copytree(old_code / "kw", out / "kw")
    return out


def pre_fusion_runtime(dest):
    """kw/__init__.py and kw/rt of the commit before kw/rt/fusion.py was added (HEAD while it is uncommitted)."""
    added = subprocess.run(["git", "-C", str(paths.REPO), "log", "--diff-filter=A", "--format=%H", "--", "kw/rt/fusion.py"],
                           capture_output=True, text=True, check=True).stdout.split()
    commit = added[-1] + "^" if added else "HEAD"
    tar = subprocess.run(["git", "-C", str(paths.REPO), "archive", "--format=tar", commit, "kw/__init__.py", "kw/rt"],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(dest, filter="data")
    assert (dest / "kw" / "rt" / "vlm.py").is_file() and not (dest / "kw" / "rt" / "fusion.py").exists()
    return dest


def _raw_without_clock(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for name in ("seconds", "batch_seconds"):
            row.pop(name, None)
        rows.append(row)
    return rows


@pytest.mark.skipif(not (paths.DATA / "tiny_qwen3vl" / "model.safetensors").is_file(),
                    reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
@pytest.mark.parametrize("forced", [False, True], ids=["model-header", "header-thresholds"])
def test_fusion_off_is_byte_identical_to_the_runtime_before_fusion(tmp_path, forced):
    config = dict(TINY_CONFIG, max_new_tokens=64)
    if forced:
        config["header_thresholds"] = {code: (1e-6 if k >= 5 else 0.3) for k, code in enumerate(CODES)}
    old = pre_fusion_runtime(tmp_path / "old_code")
    results = {}
    for label, code in (("new", None), ("old", old)):
        folder = _assemble(tmp_path, f"sub_{label}", config, old_code=code)
        lock(folder)
        run = Case(tmp_path / f"case_{label}")
        run.run(folder, env={"KW_DEBUG_DIR": str(tmp_path / f"case_{label}" / "debug")}).lines()
        results[label] = ((run.output / "submission.jsonl").read_bytes(),
                          _raw_without_clock(tmp_path / f"case_{label}" / "debug" / "raw.jsonl"), run.stdout)
        unlock(tmp_path)
    assert results["new"][0] == results["old"][0]
    assert results["new"][1] == results["old"][1]
    assert "A·B 결합" not in results["new"][2]
    assert ("머리줄 임계값 적용:" in results["new"][2]) is forced


@pytest.mark.skipif(not (paths.DATA / "tiny_qwen3vl" / "model.safetensors").is_file(),
                    reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_runner_applies_fusion_and_survives_a_broken_probe(tmp_path):
    """main.py -> runner -> kw.rt.vlm with a probe whose pA is ~1 for slip_trip and other and ~0 for the
    rest: with every threshold 0.5 the fused rule keeps exactly those two codes on every photo."""
    width = 32 + 64                                   # the tiny tower: hidden_size + out_hidden_size
    bias = [30.0 if code in ("slip_trip", "other") else -30.0 for code in CODES]
    model = probe_dict(width, bias=bias)
    model["W"] = np.zeros_like(model["W"])
    probe_path = save_probe(tmp_path / "probe.npz", model)
    config = dict(TINY_CONFIG, max_new_tokens=64, header_thresholds=dict.fromkeys(CODES, 0.5), fusion_probe="fusion_probe.npz")
    folder = _assemble(tmp_path, "sub", config, fusion_probe=probe_path)
    assert (folder / "fusion_probe.npz").read_bytes() == probe_path.read_bytes()
    lock(folder)
    run = Case(tmp_path / "case")
    lines = run.run(folder, env={"KW_DEBUG_DIR": str(tmp_path / "case" / "debug")}).lines()
    applied = [row for row in run.stdout.splitlines() if row.startswith("A·B 결합 적용:")]
    assert len(applied) == 1 and "이 값으로 Y/N 머리줄을 씁니다" in applied[0], run.stdout
    records = [json.loads(row) for row in (tmp_path / "case" / "debug" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 10
    pb_only_same = 0
    for record in records:
        fused = record["fused_probs"]
        assert record["probe_probs"] and fused and list(fused) == list(CODES)
        decided, _rest = postprocess.split_header(record["text"], CODES)
        assert decided == {c: fused[c] >= 0.5 for c in CODES}
        assert set(line_codes(lines[record["image_id"]])) == {"slip_trip", "other"}
        pb_only_same += set(header_rule.threshold_codes(record["header_probs"], dict.fromkeys(CODES, 0.5), 3)) == {"slip_trip", "other"}
    assert pb_only_same < len(records)               # the header probabilities alone would not give this
    unlock(tmp_path)

    # The probe file broken after packing: fusion is off with a note, the header is forced from pB, lines stay valid.
    broken = _assemble(tmp_path, "sub_broken", config, fusion_probe=probe_path)
    (broken / "fusion_probe.npz").write_bytes(b"not an npz")
    lock(broken)
    run = Case(tmp_path / "case_broken")
    lines = run.run(broken, env={"KW_DEBUG_DIR": str(tmp_path / "case_broken" / "debug")}).lines()
    assert "A·B 결합 미적용: 위의 생성기 참고 줄이 이유입니다" in run.stdout
    assert any("fusion_probe fusion_probe.npz: probe file cannot be read" in row for row in run.stdout.splitlines()), run.stdout
    records = [json.loads(row) for row in (tmp_path / "case_broken" / "debug" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("probe_probs" not in record for record in records)
    for record in records:
        decided, _rest = postprocess.split_header(record["text"], CODES)
        assert decided == {c: record["header_probs"][c] >= 0.5 for c in CODES}
    unlock(tmp_path)


# ----------------------------------------------------------------------------- assemble_submission and pack_zip

from test_pack_zip import check, clean, edit_json, messages, stand_in_assets, stand_in_model  # noqa: E402,F401

needs_wheels = pytest.mark.skipif(not (paths.BASELINE_DIR / "wheelhouse").is_dir(), reason="운영사 베이스라인의 wheelhouse 가 없습니다")
FUSION_CONFIG = {"header_thresholds": {"other": 0.4, "fall_height": 0.3}, "fusion_probe": "fusion_probe.npz",
                 "fusion_weight_a": 0.5}
QWEN_VISION = {"hidden_size": 1024, "out_hidden_size": 2560}


def shipped_probe(path, **changes):
    """A probe of the 4B tower's width whose info records the default pixel range (what would ship)."""
    model = probe_dict(3584, encoders={fusion.ENCODER: {"preproc": {"min_pixels": 131072, "max_pixels": 393216}}})
    model.update(changes)
    return save_probe(path, model)


def fusion_folder(clean, root, config=FUSION_CONFIG, probe=None, vision=QWEN_VISION, prompt_version="v1c_h"):
    model, adapter = stand_in_model(root / "model", "trained")
    (model / "config.json").write_text(json.dumps({"vision_config": vision} if vision else {}), encoding="utf-8")
    edit_json(adapter / "kw_train_meta.json", lambda data: data.update(prompt_version=prompt_version))
    declared = stand_in_assets(root / "assets.json")
    edit_json(declared, lambda data: data["assets"][1].update(use=data["assets"][1]["use"] + " (이 저장소에서 학습)"))
    edit_json(declared, lambda data: data["assets"][2].update(use=data["assets"][2]["use"] + ". LoRA 어댑터 학습에 사용"))
    (root / "README.md").write_text("# 직접 학습한 어댑터와 A·B 결합\n", encoding="utf-8")
    (root / "prompt.txt").write_text("시스템 프롬프트", encoding="utf-8")
    assemble_submission.assemble(
        root / "sub", model_dir=model, adapter_dir=adapter, prompt=root / "prompt.txt", laws=clean.parent / "laws_head.jsonl",
        assets_json=declared, readme=root / "README.md", config=config, fusion_probe=probe or shipped_probe(root / "probe.npz"))
    return root / "sub"


@needs_wheels
def test_pack_accepts_a_good_probe(clean, tmp_path):
    folder = fusion_folder(clean, tmp_path)
    assert (folder / "fusion_probe.npz").read_bytes() == (tmp_path / "probe.npz").read_bytes()
    report = check(folder, allow_fake=False)
    assert report.ok, [f"{p.check} {p.where} {p.message}" for p in report.problems]
    assert "A·B 결합 fusion_probe.npz (w=0.5, 차원 3584)" in report.notes["config"]
    assert "numpy" not in report.notes["imports"]                  # kw/rt/fusion.py's numpy is the image's, checked by name
    assert "npz 1개" in report.notes["secrets"]


LEAKY_INFO = {"trained_on": "/Users/someone/Downloads/kwater/data/val", "note": "/content/drive/MyDrive/kwater hf_" + "a1B2" * 8}


def test_secrets_scan_reads_the_text_inside_an_npz(tmp_path):
    """numpy keeps the probe's info as UTF-32 inside the .npz: the binary scan (credentials only, on the raw
    bytes) saw nothing of it. Now its member names and string arrays are scanned like a text file."""
    root = tmp_path / "sub"
    root.mkdir()
    save_probe(root / "fusion_probe.npz", probe_dict(6, **LEAKY_INFO))
    assert pack_zip._scan_file(pack_zip.FolderTree(root), "fusion_probe.npz")[0] == set()     # what the binary scan sees
    report = pack_zip.Report("t")
    pack_zip.check_secrets(pack_zip.FolderTree(root), report)
    assert {problem.message.split(":")[0] for problem in report.problems} == {"맥 사용자 폴더 경로", "Colab Drive 경로", "Hugging Face 토큰"}
    assert all(problem.check == "secrets" and problem.where == "fusion_probe.npz" for problem in report.problems)
    assert report.notes["secrets"].endswith("npz 1개(배열 이름과 글 배열 전부)")
    # A clean probe gives nothing; an .npz that does not load keeps the binary scan.
    save_probe(root / "fusion_probe.npz", probe_dict(6))
    (root / "broken.npz").write_bytes(b"\x00\x01 not a zip hf_" + b"x" * 24)
    report = pack_zip.Report("t")
    pack_zip.check_secrets(pack_zip.FolderTree(root), report)
    assert [(p.where, p.message.split(":")[0]) for p in report.problems] == [("broken.npz", "Hugging Face 토큰")]
    assert "이진 파일 1개(인증정보만)" in report.notes["secrets"] and "npz 1개" in report.notes["secrets"]


def test_vision_width_of_a_folder_without_model_config(tmp_path):
    assert pack_zip._vision_width(pack_zip.FolderTree(tmp_path), "model") is None
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps({"vision_config": QWEN_VISION}), encoding="utf-8")
    assert pack_zip._vision_width(pack_zip.FolderTree(tmp_path), "model") == 3584


@needs_wheels
def test_pack_refuses_a_probe_whose_info_names_a_personal_path(clean, tmp_path):
    folder = fusion_folder(clean, tmp_path, probe=shipped_probe(tmp_path / "leaky.npz", **LEAKY_INFO))
    report = check(folder, allow_fake=False)
    assert report.failed() == ["secrets"], [f"{p.check} {p.message}" for p in report.problems]
    assert "맥 사용자 폴더 경로" in messages(report, "secrets") and "Hugging Face 토큰" in messages(report, "secrets")


def _rewrite_probe(folder, **arrays):
    current = dict(np.load(folder / "fusion_probe.npz", allow_pickle=False))
    current.update(arrays)
    (folder / "fusion_probe.npz").unlink()
    np.savez(folder / "fusion_probe.npz", **current)


@needs_wheels
@pytest.mark.parametrize("case", ["missing", "pickle", "order", "rare code", "nan", "std zero", "width from config",
                                  "width without config", "no thresholds", "pixels", "pixels unrecorded", "deep info",
                                  "no model config", "not v1h", "weight", "weight int", "absolute path"])
def test_pack_refuses_each_bad_fusion_setting(clean, tmp_path, case):
    vision = {"width from config": {"hidden_size": 1024, "out_hidden_size": 2048}, "width without config": None}.get(case, QWEN_VISION)
    folder = fusion_folder(clean, tmp_path, vision=vision, prompt_version="v1c" if case == "not v1h" else "v1c_h")
    expect = {"missing": "A·B 결합 프로브 파일이 ZIP 에 없습니다", "pickle": "실행 코드처럼 읽을 수 없습니다",
              "order": "공식 순서와 다릅니다", "rare code": "without a header line", "nan": "not finite",
              "std zero": "std must be > 0", "width from config": "model/config.json", "width without config": "Qwen3-VL-4B",
              "no thresholds": "header_thresholds 가 비어", "pixels": "min/max_pixels", "not v1h": "prompt_version",
              "pixels unrecorded": "min/max_pixels 가 없습니다", "deep info": "must be a JSON object",
              "no model config": "모델 설정 파일이 ZIP 에 없습니다",
              "weight": "fusion_weight_a", "weight int": "float", "absolute path": "상대 경로"}[case]
    if case == "pixels unrecorded":          # pack_zip could not compare the range, so it refuses
        _rewrite_probe(folder, info=np.array(json.dumps({"feature": fusion.FEATURE, "encoder": fusion.ENCODER})))
    elif case == "deep info":                # json.loads raised RecursionError through load_probe before
        _rewrite_probe(folder, info=np.array("[" * 200000 + "]" * 200000))
    elif case == "no model config":          # _vision_width raised FileNotFoundError on a folder before
        model_dir = json.loads((folder / "kw_config.json").read_text(encoding="utf-8"))["model_dir"]
        (folder / model_dir / "config.json").unlink()
    if case == "missing":
        (folder / "fusion_probe.npz").unlink()
    elif case == "pickle":
        _rewrite_probe(folder, W=np.array([None] * 8, dtype=object))
    elif case == "order":
        _rewrite_probe(folder, codes=np.array(CODES[1:] + CODES[:1]))
    elif case == "rare code":
        _rewrite_probe(folder, codes=np.array(CODES[:7] + ("confined_space",)))
    elif case == "nan":
        W = np.load(folder / "fusion_probe.npz")["W"].copy()
        W[3, 3] = np.nan
        _rewrite_probe(folder, W=W)
    elif case == "std zero":
        _rewrite_probe(folder, std=np.zeros(3584))
    elif case == "width without config":
        pass                                                         # 3584 is right for the 4B tower: shrink the probe
    elif case == "no thresholds":
        edit_json(folder / "kw_config.json", lambda data: data.pop("header_thresholds"))
    elif case == "pixels":
        edit_json(folder / "kw_config.json", lambda data: data.update(min_pixels=64 * 32 * 32))
    elif case == "weight":
        edit_json(folder / "kw_config.json", lambda data: data.update(fusion_weight_a=1.5))
    elif case == "weight int":
        edit_json(folder / "kw_config.json", lambda data: data.update(fusion_weight_a=1))
    elif case == "absolute path":
        edit_json(folder / "kw_config.json", lambda data: data.update(fusion_probe="/fusion_probe.npz"))
    if case == "width without config":
        small = probe_dict(96)
        _rewrite_probe(folder, W=small["W"], mean=small["mean"], std=small["std"])
    report = check(folder, allow_fake=False)
    assert report.failed() == ["config"], [f"{p.check} {p.message}" for p in report.problems]
    assert expect in messages(report, "config"), messages(report, "config")


@needs_wheels
def test_assemble_refuses_a_fusion_setting_it_cannot_ship(clean, tmp_path):
    def attempt(name, config, probe, words):
        with pytest.raises(assemble_submission.AssembleError, match=words):
            fusion_folder(clean, tmp_path / name, config=config, probe=probe)

    good = shipped_probe(tmp_path / "good.npz")
    without_name = {k: v for k, v in FUSION_CONFIG.items() if k != "fusion_probe"}
    attempt("a", without_name, good, "fusion_probe 가 비어")
    with pytest.raises(assemble_submission.AssembleError, match="--fusion-probe 로 넣을 파일을 주지 않았습니다"):
        assemble_submission.assemble(tmp_path / "b", fake_model="echo-v1h", config={"fusion_probe": "p.npz"},
                                     with_wheelhouse=False)
    bad = raw_npz(tmp_path / "bad.npz", **dict(good_arrays(3584), std=np.zeros(3584)))
    attempt("c", FUSION_CONFIG, bad, "프로브 파일을 쓸 수 없습니다")
    attempt("d", dict(FUSION_CONFIG, fusion_weight_a=-0.5), good, "fusion_weight_a")
    attempt("e", dict(FUSION_CONFIG, fusion_probe="../p.npz"), good, "상대 경로")
    attempt("f", FUSION_CONFIG, tmp_path / "nowhere.npz", "프로브 파일이 없습니다")


# ----------------------------------------------------------------------------- Q15 per-code fusion (numpy only)

Q15_CODES = ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "other")   # the shipped fusion_codes
B_ONLY = tuple(code for code in CODES if code not in Q15_CODES)       # electrical_energy, fire_explosion, chemical_exposure


def copied_percode_logit(prob_a, prob_b, b_only=B_ONLY):
    """kw.expb_judge.percode_logit with its _logit, copied from the main checkout (commit 1de955f, read only):
    the Q15 rule the shipped thresholds were chosen with. Columns in MAJOR_CODES order."""
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p))
    fused = 1.0 / (1.0 + np.exp(-(_logit(prob_a) + _logit(prob_b)) / 2))
    keep_b = np.array([c in b_only for c in MAJOR_CODES])
    return np.where(keep_b, np.asarray(prob_b, dtype=np.float64), fused)


def judge_module():
    """kw.expb_judge with percode_logit, imported by path: this checkout's when it has the function, else the
    main checkout's next to this worktree (read only). None when neither is there or imports."""
    for path in (paths.REPO / "kw" / "expb_judge.py", paths.REPO.parent / "06_코드" / "kw" / "expb_judge.py"):
        if not path.is_file() or "def percode_logit" not in path.read_text(encoding="utf-8"):
            continue
        spec = importlib.util.spec_from_file_location("q15_expb_judge", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            continue
        return module
    return None


def random_pairs(n, seed):
    """(pA, pB) of n photos x 8 codes: uniform pA, pB spread into both tails, and the edges (0, 1, the clip
    bounds, beyond them, a subnormal) in some rows of each."""
    rng = np.random.default_rng(seed)
    pa = rng.uniform(0.0, 1.0, (n, len(CODES)))
    pb = 1.0 / (1.0 + np.exp(-rng.normal(0.0, 8.0, (n, len(CODES)))))
    edges = np.array([0.0, 1.0, 1e-12, 1 - 1e-12, 1e-9, 1 - 1e-9, 0.5, 5e-324])
    pa[:64] = rng.choice(edges, (64, len(CODES)))
    pb[32:96] = rng.choice(edges, (64, len(CODES)))
    return pa, pb


def bits(values):
    return np.asarray(values, dtype=np.float64).view(np.uint64)


def runtime_matrices(pa, pb, weight=0.5, mode="logit", codes=Q15_CODES):
    """The fused matrix the three ways the code computes it: the recorded fused_probs (vlm.Fusion.fused_probs),
    ForceHook's values (vlm._FusionBatch.values, one code over the rows of a batch) and
    tools/forced_exactness.py --fused (decision_values)."""
    rows = [dict(zip(CODES, a.tolist())) for a in pa]
    heads = [dict(zip(CODES, b.tolist())) for b in pb]
    owner = vlm.Fusion(SimpleNamespace(codes=CODES), weight, None, mode, codes)
    owner.compute = lambda n_rows: (rows, "")
    recorded = np.array([list(owner.fused_probs(head, row).values()) for head, row in zip(heads, rows)])
    batch = vlm._FusionBatch(owner, len(rows))
    forced = np.array([batch.values(code, pb[:, j].tolist()) for j, code in enumerate(CODES)]).T
    offline = np.array([list(forced_exactness.decision_values({"header_probs": head, "probe_probs": row}, CODES,
                                                               weight, mode, codes).values())
                        for head, row in zip(heads, rows)])
    return {"recorded": recorded, "forcehook": forced, "forced_exactness": offline}


def test_q15_config_fields_file_and_environment(tmp_path, monkeypatch):
    names = [f.name for f in dataclasses.fields(RuntimeConfig)]
    assert names[names.index("fusion_weight_a") + 1:][:2] == ["fusion_mode", "fusion_codes"]     # appended after it
    cfg = RuntimeConfig()
    assert (cfg.fusion_mode, cfg.fusion_codes) == ("prob", [])
    cfg.fusion_codes.append("other")
    assert RuntimeConfig().fusion_codes == []                   # a fresh list per config
    path = tmp_path / "kw_config.json"
    path.write_text(json.dumps({"fusion_mode": "logit", "fusion_codes": list(Q15_CODES)}), encoding="utf-8")
    loaded = RuntimeConfig.load(path)
    assert (loaded.fusion_mode, loaded.fusion_codes) == ("logit", list(Q15_CODES))
    monkeypatch.setenv("KW_FUSION_MODE", "prob")
    monkeypatch.setenv("KW_FUSION_CODES", '["other", "fall_height"]')
    loaded = RuntimeConfig.load(path)
    assert (loaded.fusion_mode, loaded.fusion_codes) == ("prob", ["other", "fall_height"])
    monkeypatch.setenv("KW_FUSION_CODES", "[]")
    assert RuntimeConfig.load(path).fusion_codes == []
    for raw, words in (("other", "is not valid JSON"), ('{"other": 1}', "must be a JSON list"), ('"other"', "must be a JSON list")):
        monkeypatch.setenv("KW_FUSION_CODES", raw)
        with pytest.raises(ValueError, match=f"KW_FUSION_CODES {words}"):
            RuntimeConfig.load(path)


def test_q15_values_modes_and_formula():
    for value, want in (("prob", "prob"), ("logit", "logit"), ("Logit", None), ("", None), (None, None), (1, None),
                        (["logit"], None)):
        assert fusion.mode_value(value) == want, value
    for value, want in (([], ()), (list(Q15_CODES), Q15_CODES), (("other",), ("other",)), (["other", "other"], None),
                        ([1], None), (["other", None], None), ("other", None), (None, None), ({"other": 1}, None)):
        assert fusion.codes_value(value) == want, value
    assert fusion.formula(0.5) == "0.5·P_A + 0.5·P(Y)" and fusion.formula(0.25, "prob") == "0.25·P_A + 0.75·P(Y)"
    assert fusion.formula(0.5, "logit") == "σ(0.5·logit P_A + 0.5·logit P(Y))"
    # logit: symmetric at w = 0.5, finite at 0 and 1 (clipped), and the log-odds mean, not the mean
    assert fusion.fuse(0.9, 0.3, 0.5, "logit") == fusion.fuse(0.3, 0.9, 0.5, "logit")
    assert fusion.fuse(0.9, 0.3, 0.5, "logit") == pytest.approx(1 / (1 + math.sqrt((0.1 / 0.9) * (0.7 / 0.3))), abs=1e-15)
    assert fusion.fuse(0.9, 0.3, 0.5, "logit") != fusion.fuse(0.9, 0.3, 0.5)
    assert fusion.fuse(0.0, 0.0, 0.5, "logit") == pytest.approx(1e-9, rel=1e-12)
    assert fusion.fuse(1.0, 1.0, 0.5, "logit") == pytest.approx(1 - 1e-9, abs=1e-15)
    assert fusion.fuse(1.0, 0.0, 0.5, "logit") == pytest.approx(0.5, abs=1e-7)     # 1 - (1 - 1e-9) is not 1e-9 exactly
    assert fusion.fuse(0.8, 0.2, 1.0, "logit") == pytest.approx(0.8, abs=1e-15)
    assert fusion.fuse(0.8, 0.2, 0.0, "logit") == pytest.approx(0.2, abs=1e-15)
    with pytest.raises(ValueError, match="unknown fusion mode"):
        fusion.fuse(0.5, 0.5, 0.5, "mean")
    # fused_value: pB exactly for a code the rule does not fuse, or without pA
    assert fusion.fused_value("other", 0.9, 0.3, 0.5, "logit", Q15_CODES) == fusion.fuse(0.9, 0.3, 0.5, "logit")
    assert fusion.fused_value("fire_explosion", 0.9, 0.3, 0.5, "logit", Q15_CODES) == 0.3
    assert fusion.fused_value("fire_explosion", 0.9, 0.3, 0.5, "logit", ()) == fusion.fuse(0.9, 0.3, 0.5, "logit")
    assert fusion.fused_value("other", None, 0.3, 0.5, "logit", ()) == 0.3


def test_q15_logit_fusion_is_the_judges_formula_to_the_last_bit(tmp_path):
    """Random pA/pB: the recorded fused_probs, ForceHook's values and forced_exactness's values equal
    percode_logit (copied) bit for bit, and the codes the runner keeps (threshold_codes of fused_probs,
    through runner._threshold_codes) are the ones kw.expa.probe.decide keeps on that matrix."""
    pa, pb = random_pairs(4000, 15)
    want = copied_percode_logit(pa, pb)
    for name, got in runtime_matrices(pa, pb).items():
        assert np.array_equal(bits(got), bits(want)), name
    assert np.array_equal(bits(want[:, [CODES.index(c) for c in B_ONLY]]), bits(pb[:, [CODES.index(c) for c in B_ONLY]]))

    rng = np.random.default_rng(16)
    thresholds = {code: float(t) for code, t in zip(CODES, rng.uniform(0.05, 0.6, len(CODES)))}
    decided = expa_probe.decide(want, np.array(list(thresholds.values())), 3)
    run = runner._Run(tmp_path, tmp_path / "out", tmp_path, 0.0)
    run.cfg = RuntimeConfig(header_thresholds=thresholds)
    run.header_forced = run.fusion_applied = True
    recorded = runtime_matrices(pa, pb)["recorded"]
    run.records = {str(i): {"header_probs": dict(zip(CODES, pb[i].tolist())), "fused_probs": dict(zip(CODES, recorded[i].tolist()))}
                   for i in range(len(pa))}
    chosen = runner._threshold_codes(run, dict.fromkeys(run.records, "x"))
    for i in range(len(pa)):
        assert set(chosen[str(i)]) == {c for c, keep in zip(CODES, decided[i]) if keep}, i


def test_q15_runtime_equals_kw_expb_judge_imported_by_path():
    judge = judge_module()
    if judge is None:
        pytest.skip("kw/expb_judge.py with percode_logit is in neither this checkout nor ../06_코드")
    assert set(judge.B_ONLY_CODES) == set(B_ONLY) and tuple(judge.MAJOR_CODES) == CODES
    pa, pb = random_pairs(4000, 25)
    want = judge.percode_logit(pa, pb)
    assert np.array_equal(bits(copied_percode_logit(pa, pb)), bits(want))        # the copy above is the judge
    for name, got in runtime_matrices(pa, pb).items():
        assert np.array_equal(bits(got), bits(want)), name


def test_q15_defaults_are_the_weighted_mean_unchanged():
    """("prob", []) and ("prob", every probe code) give w * pA + (1 - w) * pB in Python float64, as before;
    with codes the others are pB exactly."""
    pa, pb = random_pairs(600, 4)
    for weight in (0.5, 0.3):
        old = np.array([[weight * a + (1.0 - weight) * b for a, b in zip(ra.tolist(), rb.tolist())] for ra, rb in zip(pa, pb)])
        for codes in ((), CODES):
            for name, got in runtime_matrices(pa, pb, weight, "prob", codes).items():
                assert np.array_equal(bits(got), bits(old)), (weight, codes, name)
        for name, got in runtime_matrices(pa, pb, weight, "prob", Q15_CODES).items():
            fused = [CODES.index(c) for c in Q15_CODES]
            other = [CODES.index(c) for c in B_ONLY]
            assert np.array_equal(bits(got[:, fused]), bits(old[:, fused])) and np.array_equal(bits(got[:, other]), bits(pb[:, other])), name
    probs = {"fall_height": 0.2, "other": 0.6, "confined_space": 0.9}
    row = {"fall_height": 0.8, "other": 0.0}
    assert fusion.fused_probs(probs, row, 0.25) == fusion.fused_probs(probs, row, 0.25, "prob", ())
    assert fusion.fused_probs(probs, row, 0.5, "logit", ("other",))["fall_height"] == 0.2


def test_q15_setup_fusion_checks_mode_and_codes(tmp_path, monkeypatch):
    plan = type("Plan", (), {"codes": list(CODES)})()
    save_probe(tmp_path / "ok.npz", probe_dict(6))
    cases = [({"fusion_mode": "mean"}, "fusion_mode = 'mean' is not one of prob, logit"),
             ({"fusion_mode": None}, "fusion_mode = None is not one of"),
             ({"fusion_codes": "other"}, "fusion_codes = 'other' is not a list of distinct code names"),
             ({"fusion_codes": ["other", "other"]}, "is not a list of distinct code names"),
             ({"fusion_codes": [1]}, "is not a list of distinct code names"),
             ({"fusion_codes": ["other", "confined_space"]}, "fusion_codes outside the probe's codes: ['confined_space']")]
    for changes, words in cases:
        notes = []
        assert vlm.setup_fusion(None, RuntimeConfig(fusion_probe="ok.npz", **changes), tmp_path, plan, notes) is None
        assert len(notes) == 1 and words in notes[0] and notes[0].endswith("A·B fusion is off"), (changes, notes)
    # A good rule gets past those checks to the tower, and the Fusion carries it.
    monkeypatch.setattr(vlm, "find_vision_tower", lambda _model: object())
    monkeypatch.setattr(vlm, "vision_dims", lambda _visual: (2, 4, 2))
    monkeypatch.setattr(vlm, "VisionCapture", lambda _visual, _merge: "capture")
    notes = []
    cfg = RuntimeConfig(fusion_probe="ok.npz", fusion_mode="logit", fusion_codes=list(Q15_CODES))
    rule = vlm.setup_fusion(object(), cfg, tmp_path, plan, notes)
    assert (rule.mode, rule.codes, rule.weight, rule.capture) == ("logit", Q15_CODES, 0.5, "capture"), notes
    assert rule.formula() == "σ(0.5·logit P_A + 0.5·logit P(Y))"
    rule = vlm.setup_fusion(object(), RuntimeConfig(fusion_probe="ok.npz"), tmp_path, plan, [])
    assert (rule.mode, rule.codes, rule.formula()) == ("prob", (), "0.5·P_A + 0.5·P(Y)")


def test_q15_runner_reports_the_rule(tmp_path, capsys):
    run = runner._Run(tmp_path, tmp_path / "out", tmp_path, 0.0)
    run.cfg = RuntimeConfig(fusion_probe="p.npz")
    run.header_forced = True
    probe = SimpleNamespace(codes=CODES)
    listed = ", ".join(CODES)
    runner._report_fusion(run, SimpleNamespace(fusion=vlm.Fusion(probe, 0.5, None), notes=[]))
    assert capsys.readouterr().out == f"A·B 결합 적용: 코드별 0.5·P_A + 0.5·P(Y), 이 값으로 Y/N 머리줄을 씁니다 · 프로브 코드 8종 ({listed})\n"
    runner._report_fusion(run, SimpleNamespace(fusion=vlm.Fusion(probe, 0.5, None, "logit", Q15_CODES), notes=[]))
    assert capsys.readouterr().out == (f"A·B 결합 적용: 코드별 σ(0.5·logit P_A + 0.5·logit P(Y)), 이 값으로 Y/N 머리줄을 씁니다 · "
                                       f"프로브 코드 8종 ({listed}) · 결합 코드 5종 ({', '.join(Q15_CODES)}), 나머지는 P(Y)만\n")
    assert run.fusion_applied is True


def test_forced_exactness_q15_rule(tmp_path):
    """pA 0.99, pB 0.2 on every code, threshold 0.7, the model wrote N everywhere: the mean (0.595) flips
    nothing; the log-odds mean (0.83) flips the fused codes; the B-only codes keep pB (0.2) and do not flip."""
    codes = list(CODES)
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"image_id": "a", "text": "".join(f"{c}: N\n" for c in codes) + "{}",
                               "header_probs": dict.fromkeys(codes, 0.2), "probe_probs": dict.fromkeys(codes, 0.99)}) + "\n",
                   encoding="utf-8")
    config = tmp_path / "kw_config.json"
    config.write_text(json.dumps({"header_thresholds": dict.fromkeys(codes, 0.7), "fusion_weight_a": 0.5,
                                  "fusion_mode": "logit", "fusion_codes": list(Q15_CODES)}), encoding="utf-8")
    report = tmp_path / "report.json"

    def flipped(*extra):
        assert forced_exactness.main(["--raw", str(raw), "--thresholds", str(config), "--json", str(report), *extra]) == 0
        result = json.loads(report.read_text(encoding="utf-8"))
        return result, [code for code in codes if result["codes"][code]["flipped"]]

    result, lines = flipped("--fused")                                   # the rule of the kw_config.json
    assert (result["fusion_mode"], result["fusion_codes"], result["weight"]) == ("logit", list(Q15_CODES), 0.5)
    assert lines == list(Q15_CODES)                                      # B-only lines keep pB 0.2: N, as written
    assert result["codes"]["electrical_energy"]["earlier_flip"] == 1
    result, lines = flipped("--fused", "--mode", "prob")                 # the mean: 0.595 < 0.7, nothing flips
    assert lines == [] and (result["fusion_mode"], result["fusion_codes"]) == ("prob", list(Q15_CODES))
    result, lines = flipped("--fused", "--codes", "[]")                  # every code by the log-odds mean
    assert lines == codes and (result["fusion_mode"], result["fusion_codes"]) == ("logit", [])
    result, lines = flipped("--fused", "--mode", "prob", "--codes", "[]")   # the default rule: the keys stay out
    assert lines == [] and "fusion_mode" not in result and "fusion_codes" not in result
    # the rendered line names the rule
    out = forced_exactness.render(dict(result, weight=0.5, fusion_mode="logit", fusion_codes=list(Q15_CODES)),
                                  dict.fromkeys(codes, 0.7), 0.15)
    assert "σ(0.5·logit P_A + 0.5·logit P(Y)) ≥ 임계값 (결합 코드 fall_height, " in out
    for extra in (["--mode", "logit"], ["--codes", "[]"]):                # only with --fused
        with pytest.raises(SystemExit):
            forced_exactness.main(["--raw", str(raw), "--thresholds", str(config), *extra])
    for bad in ('["bogus"]', '["other", "other"]', "other", '"other"', '["confined_space"]'):
        with pytest.raises(SystemExit):
            forced_exactness.main(["--raw", str(raw), "--thresholds", str(config), "--fused", "--codes", bad])
    with pytest.raises(SystemExit):
        forced_exactness.main(["--raw", str(raw), "--thresholds", str(config), "--fused", "--mode", "mean"])
    config.write_text(json.dumps({"header_thresholds": dict.fromkeys(codes, 0.7), "fusion_mode": "mean"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        forced_exactness.main(["--raw", str(raw), "--thresholds", str(config), "--fused"])


def test_q15_check_config_refuses_each_bad_setting(tmp_path):
    """tools/assemble_submission.check_config (pack_zip calls it on the shipped kw_config.json) and
    check_fusion_probe (fusion_codes against the probe's codes)."""
    base = dict(FUSION_CONFIG, fusion_mode="logit", fusion_codes=list(Q15_CODES))
    cfg = assemble_submission.check_config(base)
    assert (cfg.fusion_mode, cfg.fusion_codes) == ("logit", list(Q15_CODES))
    assert assemble_submission.check_config(dict(FUSION_CONFIG, fusion_mode="prob", fusion_codes=[])).fusion_codes == []
    assert assemble_submission.check_config({"fusion_mode": "prob", "fusion_codes": []}).fusion_probe == ""   # defaults: no probe needed
    without_probe = {k: v for k, v in base.items() if k != "fusion_probe"}
    cases = {
        "unknown mode": (dict(base, fusion_mode="mean"), "fusion_mode 는 'prob' 또는 'logit'"),
        "mode not a string": (dict(base, fusion_mode=1), "fusion_mode 는 str 형식"),
        "codes not a list": (dict(base, fusion_codes="other"), "fusion_codes 는 list 형식"),
        "codes not strings": (dict(base, fusion_codes=["other", 3]), "코드 이름(문자열)의 목록"),
        "duplicate": (dict(base, fusion_codes=["other", "slip_trip", "other"]), "두 번 이상 있습니다: other"),
        "not a header code": (dict(base, fusion_codes=["other", "bogus"]), "'bogus' 는 머리줄 코드가 아닙니다"),
        "rare code": (dict(base, fusion_codes=["confined_space"]), "희귀 코드에는 머리줄이 없습니다"),
        "mode without probe": ({k: v for k, v in without_probe.items() if k != "fusion_codes"}, "fusion_probe 와 함께만"),
        "codes without probe": (dict(without_probe, fusion_mode="prob"), "fusion_probe 와 함께만"),
    }
    for name, (values, words) in cases.items():
        with pytest.raises(assemble_submission.AssembleError, match=re.escape(words)):
            assemble_submission.check_config(values)
    # A header code that is not a probe code: rare codes have header lines with include_rare_codes, not probe columns.
    rare = assemble_submission.check_config(dict(base, include_rare_codes=True, fusion_codes=["other", "confined_space"]))
    probe = shipped_probe(tmp_path / "p.npz")
    with pytest.raises(assemble_submission.AssembleError, match="confined_space 는 프로브의 코드가 아닙니다"):
        assemble_submission.check_fusion_probe(probe, rare)
    assert assemble_submission.check_fusion_probe(probe, cfg).codes == CODES


# ----------------------------------------------------------------------------- Q15 on the tiny model

@needs_e2e
def test_q15_forced_run_fuses_the_listed_codes_by_log_odds(trained, header, tiny_probe):
    """A B-only code's header line is pB >= threshold, a fused code's is the logit rule (and neither is the
    rule the other side would give); fused_probs is percode_logit to the last bit; forced_exactness agrees."""
    codes = list(CODES)
    planted, unforced = planted_case(trained, header, tiny_probe)
    pa, pb = unforced.probe_probs, unforced.header_probs
    logit = {c: fusion.fuse(pa[c], pb[c], 0.5, "logit") for c in codes}
    mean = {c: fusion.fuse(pa[c], pb[c], 0.5) for c in codes}
    thresholds = {}
    for c in codes:
        other = mean[c] if c in Q15_CODES else pb[c]       # fused codes: logit vs mean; B-only codes: pB vs logit
        assert logit[c] != other, c
        thresholds[c] = (logit[c] + other) / 2
    gen = fused_generator(trained, tiny_probe, header_thresholds=thresholds, fusion_mode="logit", fusion_codes=list(Q15_CODES))
    assert gen.fusion is not None and (gen.fusion.mode, gen.fusion.codes) == ("logit", Q15_CODES), gen.notes
    out, = run_planted(gen, header, planted)
    decided, _rest = postprocess.split_header(out.text, codes)
    assert out.probe_probs == pa and out.header_probs == pb
    want = copied_percode_logit(np.array([[pa[c] for c in codes]]), np.array([[pb[c] for c in codes]]))[0]
    assert np.array_equal(bits([out.fused_probs[c] for c in codes]), bits(want))
    for c in B_ONLY:
        assert out.fused_probs[c] == pb[c]
        assert decided[c] == (pb[c] >= thresholds[c]) and decided[c] != (logit[c] >= thresholds[c]), c
    for c in Q15_CODES:
        assert out.fused_probs[c] == logit[c]
        assert decided[c] == (logit[c] >= thresholds[c]) and decided[c] != (mean[c] >= thresholds[c]), c
    assert decided == {c: out.fused_probs[c] >= thresholds[c] for c in codes}

    raw = {"p": {"image_id": "p", "text": unforced.text, "header_probs": pb, "probe_probs": pa}}
    forced = {"p": {"image_id": "p", "text": out.text, "header_probs": out.header_probs, "probe_probs": out.probe_probs,
                    "fused_probs": out.fused_probs}}
    effective = header_rule.effective_thresholds(RuntimeConfig(header_thresholds=thresholds))
    result = forced_exactness.analyse(raw, effective, forced=forced, weight=0.5, mode="logit", fused_codes=Q15_CODES)
    for code, row in result["codes"].items():
        if row["earlier_flip"] == 0:
            assert row["mismatch_exact"] == 0 and row["max_diff_exact"] == 0, (code, row)
    assert all(row["mismatch"] == 0 for row in result["codes"].values())
    # the same check under the default rule finds the forced run inexact (it was not forced with the mean)
    plain = forced_exactness.analyse(raw, effective, forced=forced, weight=0.5)
    assert sum(row["mismatch"] for row in plain["codes"].values()) > 0


@needs_e2e
def test_q15_infer_val_takes_the_rule_from_the_environment(trained, header, tiny_probe, tmp_path, monkeypatch, capsys):
    codes = list(CODES)
    thresholds = dict.fromkeys(codes, 0.5)
    monkeypatch.setenv("KW_FUSION_PROBE", str(tiny_probe))
    monkeypatch.setenv("KW_HEADER_THRESHOLDS", json.dumps(thresholds))
    monkeypatch.setenv("KW_FUSION_MODE", "logit")
    monkeypatch.setenv("KW_FUSION_CODES", json.dumps(list(Q15_CODES)))
    out = tmp_path / "q15"
    assert infer_val.main(["--input-dir", str(paths.KIT_SAMPLE_INPUT), "--limit", "3", "--no-score", "--model", str(trained["model"]),
                           "--adapter", str(trained["adapter"]), "--prompt-file", str(trained["prompt"]), "--allow-cpu",
                           "--log-file", str(tmp_path / "log.jsonl"), "--max-new-tokens", "47", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert (f"A·B 결합 적용: σ(0.5·logit P_A + 0.5·logit P(Y)) · 결합 코드 {', '.join(Q15_CODES)} (나머지는 P(Y)만) · "
            "머리줄을 결합값으로 씁니다") in printed, printed
    config = json.loads((out / "summary.json").read_text(encoding="utf-8"))["config"]
    assert (config["fusion_mode"], config["fusion_codes"], config["fusion_applied"]) == ("logit", list(Q15_CODES), True)
    run_record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert (run_record["fusion_mode"], run_record["fusion_codes"]) == ("logit", list(Q15_CODES))
    lines = {row["image_id"]: row for row in map(json.loads, (out / "output" / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    for row in map(json.loads, (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
        pa, pb, fused = row["probe_probs"], row["header_probs"], row["fused_probs"]
        want = copied_percode_logit(np.array([[pa[c] for c in codes]]), np.array([[pb[c] for c in codes]]))[0]
        assert np.array_equal(bits([fused[c] for c in codes]), bits(want))
        decided, _rest = postprocess.split_header(row["text"], codes)
        assert decided == {c: fused[c] >= 0.5 for c in codes}
        assert set(line_codes(lines[row["image_id"]])) == set(header_rule.threshold_codes(fused, thresholds, 3))


# ----------------------------------------------------------------------------- Q15 end to end (main.py)

def runtime_before_q15(dest):
    """kw/__init__.py and kw/rt of the commit before fusion_codes was added to kw/rt/config.py (HEAD while
    it is uncommitted)."""
    added = subprocess.run(["git", "-C", str(paths.REPO), "log", "--format=%H", "-S", "fusion_codes", "--", "kw/rt/config.py"],
                           capture_output=True, text=True, check=True).stdout.split()
    commit = added[-1] + "^" if added else "HEAD"
    tar = subprocess.run(["git", "-C", str(paths.REPO), "archive", "--format=tar", commit, "kw/__init__.py", "kw/rt"],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(dest, filter="data")
    config = (dest / "kw" / "rt" / "config.py").read_text(encoding="utf-8")
    assert "fusion_weight_a" in config and "fusion_codes" not in config
    return dest


def tiny_tower_probe(path, bias):
    """A probe of the tiny tower's width (hidden_size 32 + out_hidden_size 64) with small random weights."""
    model = probe_dict(32 + 64, seed=11, scale=0.5, bias=bias)
    return save_probe(path, model)


TINY_SKIP = pytest.mark.skipif(not (paths.DATA / "tiny_qwen3vl" / "model.safetensors").is_file(),
                               reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")


@TINY_SKIP
def test_q15_defaults_with_fusion_on_are_byte_identical_to_the_runtime_before_q15(tmp_path):
    probe_path = tiny_tower_probe(tmp_path / "probe.npz", np.linspace(-2.0, 2.0, len(CODES)))
    base = dict(TINY_CONFIG, max_new_tokens=64, fusion_probe="fusion_probe.npz",
                header_thresholds={code: (0.05 if k % 2 else 0.45) for k, code in enumerate(CODES)})
    old = runtime_before_q15(tmp_path / "old_code")
    results = {}
    for label, code, config in (("new", None, dict(base, fusion_mode="prob", fusion_codes=[])), ("old", old, base)):
        folder = _assemble(tmp_path, f"sub_{label}", config, fusion_probe=probe_path, old_code=code)
        lock(folder)
        run = Case(tmp_path / f"case_{label}")
        run.run(folder, env={"KW_DEBUG_DIR": str(tmp_path / f"case_{label}" / "debug")}).lines()
        applied = [row for row in run.stdout.splitlines() if row.startswith("A·B 결합 적용:")]
        results[label] = ((run.output / "submission.jsonl").read_bytes(),
                          _raw_without_clock(tmp_path / f"case_{label}" / "debug" / "raw.jsonl"), applied)
        unlock(tmp_path)
    assert results["new"][0] == results["old"][0]
    assert results["new"][1] == results["old"][1]
    assert results["new"][2] == results["old"][2] and len(results["new"][2]) == 1
    assert all(record["fused_probs"] for record in results["new"][1])          # fusion was on in both


@TINY_SKIP
def test_q15_runner_decides_and_ranks_with_the_logit_rule(tmp_path):
    """main.py -> runner -> kw.rt.vlm with fusion_mode logit and the Q15 fusion_codes: every header line and the
    codes kept (threshold_codes of fused_probs) follow percode_logit; fire_explosion, B-only with pA ~1, follows pB."""
    bias = [30.0 if code in ("slip_trip", "other", "fire_explosion") else -30.0 for code in CODES]
    model = probe_dict(32 + 64, bias=bias)
    model["W"] = np.zeros_like(model["W"])
    probe_path = save_probe(tmp_path / "probe.npz", model)
    thresholds = dict.fromkeys(CODES, 0.5)
    config = dict(TINY_CONFIG, max_new_tokens=64, header_thresholds=thresholds, fusion_probe="fusion_probe.npz",
                  fusion_mode="logit", fusion_codes=list(Q15_CODES))
    folder = _assemble(tmp_path, "sub", config, fusion_probe=probe_path)
    lock(folder)
    run = Case(tmp_path / "case")
    lines = run.run(folder, env={"KW_DEBUG_DIR": str(tmp_path / "case" / "debug")}).lines()
    applied = [row for row in run.stdout.splitlines() if row.startswith("A·B 결합 적용:")]
    assert len(applied) == 1 and "σ(0.5·logit P_A + 0.5·logit P(Y))" in applied[0] and "결합 코드 5종" in applied[0], run.stdout
    records = [json.loads(row) for row in (tmp_path / "case" / "debug" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 10
    differs = 0
    for record in records:
        pa, pb, fused = record["probe_probs"], record["header_probs"], record["fused_probs"]
        want = copied_percode_logit(np.array([[pa[c] for c in CODES]]), np.array([[pb[c] for c in CODES]]))[0]
        assert np.array_equal(bits([fused[c] for c in CODES]), bits(want))
        decided, _rest = postprocess.split_header(record["text"], CODES)
        assert decided == {c: fused[c] >= 0.5 for c in CODES}
        assert decided["fire_explosion"] == (pb["fire_explosion"] >= 0.5)
        kept = header_rule.threshold_codes(fused, thresholds, 3)
        assert set(line_codes(lines[record["image_id"]])) == set(kept)
        differs += set(kept) != set(header_rule.threshold_codes(pb, thresholds, 3))
    assert differs > 0                                    # pB alone would keep other codes
    unlock(tmp_path)


# ----------------------------------------------------------------------------- Q15 in pack_zip

@needs_wheels
def test_pack_accepts_the_q15_setting(clean, tmp_path):
    folder = fusion_folder(clean, tmp_path, config=dict(FUSION_CONFIG, fusion_mode="logit", fusion_codes=list(Q15_CODES)))
    report = check(folder, allow_fake=False)
    assert report.ok, [f"{p.check} {p.where} {p.message}" for p in report.problems]
    assert "A·B 결합 fusion_probe.npz (w=0.5, 차원 3584, logit, 결합 코드 5종)" in report.notes["config"]
    shipped = json.loads((folder / "kw_config.json").read_text(encoding="utf-8"))
    assert (shipped["fusion_mode"], shipped["fusion_codes"]) == ("logit", list(Q15_CODES))


@needs_wheels
@pytest.mark.parametrize("case", ["unknown mode", "not a header code", "duplicate", "not a probe code", "without probe"])
def test_pack_refuses_each_bad_q15_setting(clean, tmp_path, case):
    folder = fusion_folder(clean, tmp_path, config=dict(FUSION_CONFIG, fusion_mode="logit", fusion_codes=list(Q15_CODES)))
    change, expect = {
        "unknown mode": (lambda data: data.update(fusion_mode="mean"), "fusion_mode 는 'prob' 또는 'logit'"),
        "not a header code": (lambda data: data.update(fusion_codes=["other", "bogus"]), "머리줄 코드가 아닙니다"),
        "duplicate": (lambda data: data.update(fusion_codes=["other", "other"]), "두 번 이상"),
        "not a probe code": (lambda data: data.update(include_rare_codes=True, fusion_codes=["other", "confined_space"]),
                             "confined_space 는 프로브의 코드가 아닙니다"),
        "without probe": (lambda data: data.pop("fusion_probe"), "fusion_probe 와 함께만"),
    }[case]
    edit_json(folder / "kw_config.json", change)
    report = check(folder, allow_fake=False)
    assert "config" in report.failed() and expect in messages(report, "config"), messages(report, "config")
    assert set(report.failed()) <= {"config", "files"}, [f"{p.check} {p.message}" for p in report.problems]
