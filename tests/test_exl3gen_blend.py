"""The p10 blend of big/exl3gen.py (knobs.json members / kNN / classifier; big/knobs.py) on the CPU stub of exllamav3:
off is the generator of before; on, the header is forced from z = a * mean_logit(members) + b * K + c * C against the
blend's thresholds, member passes run on their own adapter (sw2) and pixel budget, a photo missing a term is decided by
the generation adapter alone against thresholds_single, and the plan is made once from the photo count.

Each stub adapter folder holds stub_lora.json {"z_shift": [...]}: while it is loaded the stub adds that shift to every
scripted header logit, so member logits are known exactly (z_script + shift + the stub's batch noise).

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_exl3gen_blend.py
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

import exl3_harness as H
from test_exl3gen_stub import answer, build, kit_ok, proc, run_runner, stub  # noqa: F401 (fixtures)

from big import knobs as kb
from kw.rt import header as kh

CODES = kh.header_codes(None)
SHIFT_G = [0.4, -0.3, 0.2, -0.1, 0.3, -0.2, 0.1, -0.4]
SHIFT_M = [-0.9, 0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2]
SHIFT_N = [0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5]
BLEND_T = {c: 0.42 for c in CODES}          # the blend's thresholds (fitted on blended OOF in reality)
SINGLE_T = dict(H.SHIPPED_THRESHOLDS)
EPS = 4 / 128                                # the stub's batch noise is a multiple of 1/128, at most 2/128 a step


def z_of(i):
    return [((i * 5 + k * 3) % 9 - 4) * 0.35 for k in range(8)]


def write_adapter(folder, shift, weights=True, fail_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": "same"}))
    if weights:
        (folder / "adapter_model.safetensors").write_bytes(b"stub")
    spec = {"z_shift": shift}
    if fail_after is not None:
        spec["fail_after"] = fail_after
    (folder / "stub_lora.json").write_text(json.dumps(spec))
    return folder


def blend_root(tmp_path, name="root", knobs=None, members=1, m_weights=True, m_fail=None):
    root = H.write_root(tmp_path / name, exl3={"adapter_dir": "adapter"})
    write_adapter(root / "adapter", SHIFT_G)
    write_adapter(root / "adapter_m", SHIFT_M, weights=m_weights, fail_after=m_fail)
    write_adapter(root / "adapter_n", SHIFT_N)
    if knobs is None:
        mem = [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216, "weight": 1.0},
               {"name": "n", "adapter_dir": "adapter_n", "max_pixels": 1572864, "weight": 1.0}][:members]
        knobs = {"kw": {"header_thresholds": BLEND_T}, "members": mem, "blend": {"members": 1.0},
                 "thresholds_single": SINGLE_T}
    if knobs != "absent":
        (root / "knobs.json").write_bytes(kb.encode(knobs))
    return root


def gen_with_knobs(module, root):
    """main.py's path: knobs.load, the kw overlay on the config, load_generator(cfg, root, knobs)."""
    import dataclasses
    knobs, notes = kb.load(root)
    cfg = H.cfg_for(root)
    if knobs.get("kw"):
        cfg = dataclasses.replace(cfg, **knobs["kw"])
    return module.load_generator(cfg, root, knobs=knobs), knobs, notes


def logit(p):
    return math.log(p) - math.log1p(-p)


# ----------------------------------------------------------------------------------------------
# Off


def test_off_is_the_generator_of_before(stub, proc, tmp_path):
    """No knobs, {} knobs (the padded slot) and the code of 0cac5df give the same outputs."""
    stub.WORLD.scripts = H.scripts(6, z_of)
    root = blend_root(tmp_path, knobs={})
    photos = H.write_photos(tmp_path / "p", 6)
    digests = []
    old = tmp_path / "old_exl3gen.py"
    old.write_text(subprocess.run(["git", "show", "0cac5df:big/exl3gen.py"], capture_output=True, text=True,
                                  cwd=H.REPO, check=True).stdout)
    for path, use_knobs in ((old, False), (None, False), (None, True)):
        module = proc.start(1, path=path)
        gen = gen_with_knobs(module, root)[0] if use_knobs else build(module, root)
        assert gen.blend is None if hasattr(gen, "blend") else True
        digests.append(H.outs_digest(answer(gen, photos)))
    assert digests[0] == digests[1] == digests[2]
    assert kb.load(root) == ({}, [])


def test_threshold_only_knobs_move_the_decisions_and_nothing_else(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(6, z_of)
    probe = dict(SINGLE_T, fall_height=0.9)
    root = blend_root(tmp_path, knobs={"kw": {"header_thresholds": probe}})
    module = proc.start(1)
    gen, knobs, notes = gen_with_knobs(module, root)
    assert gen.blend is None and notes == [] and gen.thresholds[CODES.index("fall_height")] == 0.9
    outs = answer(gen, H.write_photos(tmp_path / "p", 6))
    for out in outs:
        assert out.header_probs["fall_height"] < 0.9 or "fall_height: Y" in out.text


# ----------------------------------------------------------------------------------------------
# On


def test_header_is_forced_from_the_blend_and_recorded_as_its_sigmoid(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(8, z_of)
    root = blend_root(tmp_path)
    module = proc.start(1)
    gen, knobs, _ = gen_with_knobs(module, root)
    assert gen.blend["on"] and gen.prepare_run([("x", "y")] * 8, 1500.0).startswith("여러 어댑터 합산: gen+m")
    outs = answer(gen, H.write_photos(tmp_path / "p", 8))
    for i, out in enumerate(outs):
        assert out.decision_mode == "blend" and out.error == ""
        zg, zm = out.ensemble_probs["gen"], out.ensemble_probs["m"]
        for k, code in enumerate(CODES):
            assert abs(zg[code] - (z_of(i)[k] + SHIFT_G[k])) <= EPS          # live generation logit
            assert abs(zm[code] - (z_of(i)[k] + SHIFT_M[k])) <= EPS          # the member's own pass
            z = kb.blend_logit(zg[code], {"m": zm[code]}, None, None, knobs)
            assert out.header_probs[code] == kb.sigmoid(z)                  # the same float as the forced decision
            yes = f"{code}: Y" in out.text
            assert yes == (kb.sigmoid(z) >= BLEND_T[code]), (i, code)


def test_switches_are_sw2_and_each_member_reads_at_its_own_pixels(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    root = blend_root(tmp_path, members=2)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    stub.WORLD.events.clear()
    answer(gen, H.write_photos(tmp_path / "p", 4))
    kinds = [e[0] for e in stub.WORLD.events if e[0] in ("lora_load", "lora_unload", "reset_page_table", "prune_stranded")]
    assert kinds == ["lora_unload", "reset_page_table", "prune_stranded", "lora_load"] * 3      # gen->m->n->gen
    loads = [e[1] for e in stub.WORLD.events if e[0] == "lora_load"]
    assert loads == ["adapter_m", "adapter_n", "adapter"]
    pixels = [e[2] for e in stub.WORLD.events if e[0] == "vision"]
    assert pixels == [393216] * 4 + [1572864] * 4 + [H.cfg_for(root).max_pixels] * 4
    assert not [e for e in stub.WORLD.events if e[0] == "stale_prefill"]


def test_member_logits_equal_a_fresh_process_of_that_member(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(6, z_of)
    photos = H.write_photos(tmp_path / "p", 6)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path))
    gen.prepare_run([("x", "y")] * 6, 1500.0)
    blended = answer(gen, photos)
    fresh_root = H.write_root(tmp_path / "fresh", exl3={"adapter_dir": "adapter"})
    write_adapter(fresh_root / "adapter", SHIFT_M)
    module = proc.start(1)
    fresh = module.load_generator(H.cfg_for(fresh_root), fresh_root)
    alone = answer(fresh, photos, max_new_tokens=60)
    for b, a in zip(blended, alone):
        for code in CODES:
            assert abs(b.ensemble_probs["m"][code] - logit(a.header_probs[code])) <= EPS


def fake_terms(monkeypatch, terms):
    import types
    mod = types.ModuleType("big.vision_terms27")
    def compute_terms(items, knobs, root, device=None, dtype=None, deadline=None):
        assert deadline is not None and deadline > time.monotonic() + 59      # the cap: max(60, 3 x plan terms)
        assert dtype == knobs.get("knn", {}).get("dtype")                       # the knobs dtype, None by default
        return {i: terms[i] for i, _ in items if i in terms}, {"fake": True}
    mod.compute_terms = compute_terms
    monkeypatch.setitem(sys.modules, "big.vision_terms27", mod)
    import big
    monkeypatch.setattr(big, "vision_terms27", mod, raising=False)


@pytest.mark.parametrize("term_order", ["header", "reversed"])
def test_knn_and_classifier_terms_enter_z_and_a_missing_term_decides_alone(stub, proc, tmp_path, monkeypatch, term_order):
    order = list(CODES) if term_order == "header" else list(reversed(CODES))
    if term_order == "reversed":                                 # term vectors in MAJOR_CODES order, mapped by code name
        import kw.rt.codes
        monkeypatch.setattr(kw.rt.codes, "MAJOR_CODES", tuple(order))
    stub.WORLD.scripts = H.scripts(5, z_of)
    photos = H.write_photos(tmp_path / "p", 5)
    knn = {photos[i][0]: {"knn": [0.5 * (k - 3) for k in range(8)], "classifier": [-0.2 * k for k in range(8)]}
           for i in range(4)}                                    # photo 4 has no terms
    fake_terms(monkeypatch, knn)
    (tmp_path / "root").mkdir()
    root = blend_root(tmp_path, knobs="absent")
    (root / "knn").mkdir()
    (root / "cls").mkdir()
    (root / "cls" / "manifest.json").write_text("{}")
    knobs = {"kw": {"header_thresholds": BLEND_T}, "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216}],
             "knn": {"corpus": "knn", "tower": "knn"}, "classifier": {"manifest": "cls/manifest.json"},
             "blend": {"members": 0.7, "knn": 0.3, "classifier": 0.2}, "thresholds_single": SINGLE_T, "max3_rank": "margin"}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    module = proc.start(1)
    gen, k2, notes = gen_with_knobs(module, root)
    assert notes == [] and gen.blend["on"]
    gen.prepare_run(photos, 1500.0)
    outs = answer(gen, photos)
    for i, out in enumerate(outs[:4]):
        assert out.decision_mode == "blend" and out.decision_rank == "margin"
        for k, code in enumerate(CODES):
            t = knn[photos[i][0]]
            j = order.index(code)
            z = kb.blend_logit(out.ensemble_probs["gen"][code], {"m": out.ensemble_probs["m"][code]},
                               t["knn"][j], t["classifier"][j], k2)
            assert out.header_probs[code] == kb.sigmoid(z)
            assert out.ensemble_probs["knn"][code] == t["knn"][j]
    last = outs[4]
    assert last.decision_mode == "single:no_knn" and last.decision_thresholds == SINGLE_T
    for k, code in enumerate(CODES):                             # the generation adapter alone, single thresholds
        assert (f"{code}: Y" in last.text) == (last.header_probs[code] >= SINGLE_T[code])


def test_cascade_runs_the_last_member_on_the_closest_photos_only(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(8, z_of)
    root = blend_root(tmp_path, knobs="absent")
    knobs = {"kw": {"header_thresholds": BLEND_T},
             "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216},
                         {"name": "n", "adapter_dir": "adapter_n", "max_pixels": 393216}],
             "cascade": {"fraction": 0.5}, "blend": {"members": 1.0}, "thresholds_single": SINGLE_T}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    gen.prepare_run([("x", "y")] * 8, 1500.0)
    photos = H.write_photos(tmp_path / "p", 8)
    outs = answer(gen, photos)
    with_n = [i for i, o in enumerate(outs) if "n" in o.ensemble_probs]
    assert len(with_n) == 4 and all(o.decision_mode == "blend" for o in outs)
    margins = [gen._partial_margin(photos[i][0], {"m": [o.ensemble_probs["m"][c] for c in CODES]}) for i, o in enumerate(outs)]
    assert max(margins[i] for i in with_n) <= min(margins[i] for i in range(8) if i not in with_n)


# ----------------------------------------------------------------------------------------------
# Plan and faults


def test_a_run_too_long_for_the_budget_decides_every_photo_alone(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path, members=2))
    line = gen.prepare_run([("x", "y")] * 200, 1500.0)          # 200 photos: gen + 2 members do not fit 1380 s
    assert "하지 않음" in line and module.STATS["blend"]["plan"]["fits_budget"] is False
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    assert all(o.decision_mode == "single:run_plan" and o.decision_thresholds == SINGLE_T for o in outs)
    assert all(o.ensemble_stop["why"] == "run_plan" for o in outs)
    assert not [e for e in stub.WORLD.events if e[0] == "lora_load" and e[1] == "adapter_m"]


def test_the_budget_knob_lets_two_members_fit_at_200_photos(stub, proc, tmp_path):
    root = blend_root(tmp_path, knobs="absent")
    knobs = {"kw": {"header_thresholds": BLEND_T, "install_allowance_sec": 60, "batch_size": 200},
             "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216}],
             "blend": {"members": 1.0}, "thresholds_single": SINGLE_T}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    gen.prepare_run([("x", "y")] * 200, 1440.0)
    plan = module.STATS["blend"]["plan"]
    assert plan["budget_sec"] == 1500 and plan["members"] == ["m"]
    assert plan["generation_estimate_sec"] == pytest.approx(200 * 2.85 * 1.25 + 200 * 2.37 + 1 * 2 * 0.5)   # gen_margin


def test_a_member_that_cannot_load_stops_the_blend_one_way(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path, m_fail=1))
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    photos = H.write_photos(tmp_path / "p", 4)
    outs = answer(gen, photos) + answer(gen, photos)
    assert all(o.decision_mode == "single:member_failed" for o in outs) and all(o.error == "" for o in outs)
    assert module.STATS["blend"]["stopped"]["why"] == "member_failed"
    for out in outs:                                              # the generation adapter is back and alone
        for k, code in enumerate(CODES):
            assert (f"{code}: Y" in out.text) == (out.header_probs[code] >= SINGLE_T[code])


def test_setup_problems_decide_alone_and_never_with_the_blend_thresholds(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(3, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path, m_weights=False))
    assert not gen.blend["on"] and "member m: no adapter_model.safetensors" in gen.blend["stop"]["error"]
    outs = answer(gen, H.write_photos(tmp_path / "p", 3))
    assert all(o.decision_mode == "single:setup" and o.decision_thresholds == SINGLE_T for o in outs)


def test_behind_schedule_drops_the_members_for_the_rest_of_the_run(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path))
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    photos = H.write_photos(tmp_path / "p", 4)
    low = answer(gen, photos, max_new_tokens=300)                 # the Pacer lowered the cap (cfg 600)
    again = answer(gen, photos)
    assert all(o.decision_mode == "single:behind_schedule" for o in low + again)


def test_invalid_knobs_are_off_with_one_note(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    (root / "knobs.json").write_text('{"members": [{"name": "m"}]}')
    knobs, notes = kb.load(root)
    assert knobs == {} and len(notes) == 1 and notes[0].startswith("knobs.json off")
    (root / "knobs.json").write_bytes(kb.encode({}))
    assert kb.load(root) == ({}, [])


# ----------------------------------------------------------------------------------------------
# Through the runner


def test_runner_records_and_codes_with_the_blend(stub, proc, tmp_path, monkeypatch):
    stub.WORLD.scripts = H.scripts(10, z_of)
    root = blend_root(tmp_path)
    H.write_input(tmp_path / "in", 10)
    import dataclasses
    from kw.rt import runner
    knobs, _ = kb.load(root)
    load = runner.load_config
    monkeypatch.setattr(runner, "load_config", lambda r: dataclasses.replace(load(r), **knobs["kw"]))
    calls = []

    def build_exl3(cfg, folder):
        module = H.load_exl3gen()
        gen = module.load_generator(cfg, folder, knobs=knobs)
        real = gen.prepare_run
        gen.prepare_run = lambda items, available: calls.append(len(items)) or real(items, available)
        return gen, "ExLlamaV3 (stub)"

    monkeypatch.setattr(runner, "build_generator", build_exl3)
    debug = tmp_path / "debug"
    proc.start(1)
    monkeypatch.setenv("KW_DEBUG_DIR", str(debug))
    report = runner.run(str(tmp_path / "in"), str(tmp_path / "out"), str(root), hard_stop=False)
    assert calls == [10] and report["status"] == {"ok": 10} and kit_ok(tmp_path / "in", tmp_path / "out")[0]
    raw = [json.loads(x) for x in (debug / "raw.jsonl").read_text().splitlines()]
    assert all(r["decision_mode"] == "blend" and set(r["ensemble_probs"]) == {"gen", "m"} for r in raw)
    lines = {json.loads(x)["image_id"]: json.loads(x) for x in (tmp_path / "out" / "submission.jsonl").read_text().splitlines()}
    for r in raw:
        codes = kh.threshold_codes(r["header_probs"], BLEND_T, 3)
        assert sorted(lines[r["image_id"]]["hazards"]) == sorted(codes)


def test_header_pass_seconds_for_an_unmeasured_pixel_count():
    from big.exl3gen import _sec_hdr
    plan = {"sec_hdr": {"393216": 2.37, "1048576": 2.88}}
    assert _sec_hdr(plan, 393216) == 2.37 and _sec_hdr(plan, 1048576) == 2.88
    mid = _sec_hdr(plan, 720896)                                   # halfway in pixels
    assert math.isclose(mid, (2.37 + 2.88) / 2)
    above = _sec_hdr(plan, 1572864)                                # past the largest measured point: extrapolated, larger
    assert above > 2.88 and math.isclose(above, 2.88 + (2.88 - 2.37) * (1572864 - 1048576) / (1048576 - 393216))
    assert _sec_hdr(plan, 131072) == 2.37                          # never below the smallest measured value
    assert _sec_hdr(kb.PLAN_DEFAULTS, 1572864) == 3.4              # the shipped table value wins


@pytest.mark.parametrize("rare, on", [(False, True), (True, False)])
def test_main_checks_knobs_against_the_header_codes_of_kw_config(tmp_path, rare, on):
    """big/main.py: knobs on are validated again with kw_config.json's header codes (8, or 11 with rare codes), as
    the assembly and swap_knobs validate them; thresholds for 8 codes are then off when the header has 11."""
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "sub"
    root.mkdir()
    (root / "main.py").write_text((repo / "big" / "main.py").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "base_main.py").write_text(
        "import json, sys\n"
        "def say(m): print('SAY', m)\n"
        "def kind(e): return type(e).__name__\n"
        "def main(argv): print('KNOBS', json.dumps(sys.modules['__main__'].KNOBS, sort_keys=True))\n", encoding="utf-8")
    (root / "kw_config.json").write_text(json.dumps({"include_rare_codes": rare}), encoding="utf-8")
    knobs = {"kw": {"header_thresholds": {c: 0.5 for c in CODES}}}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    done = subprocess.run([sys.executable, str(root / "main.py")], capture_output=True, text=True, cwd=str(root),
                          env={"PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("KNOBS "))
    got = json.loads(line[len("KNOBS "):])
    if on:
        assert got["kw"]["header_thresholds"] == knobs["kw"]["header_thresholds"] and "SAY" not in done.stdout
    else:
        assert got == {} and "knobs.json off" in done.stdout


# ----------------------------------------------------------------------------------------------
# Review fixes (12/02)

def _knn_root(tmp_path, members=1, cascade=None):
    root = blend_root(tmp_path, knobs="absent")
    (root / "knn").mkdir()
    mem = [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216},
           {"name": "n", "adapter_dir": "adapter_n", "max_pixels": 393216}][:members]
    knobs = {"kw": {"header_thresholds": BLEND_T}, "members": mem, "knn": {"corpus": "knn", "tower": "knn"},
             "blend": {"members": 0.7, "knn": 0.3}, "thresholds_single": SINGLE_T}
    if cascade:
        knobs["cascade"] = {"fraction": cascade}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    return root


def test_a_member_header_that_does_not_parse_gives_no_z(stub, proc, tmp_path):
    """Steps are aligned with the codes only when the member's own header parsed (kvlm.header_probs)."""
    stub.WORLD.scripts = H.scripts(4, z_of, prefix_of=lambda i: "note: x\n" if i % 2 == 0 else "")
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path))
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    assert [o.decision_mode for o in outs] == ["single:no_member", "blend", "single:no_member", "blend"]
    assert module.STATS["blend"]["member_dropped"] == {"m": 2}


def test_a_nan_step_is_no_answer_and_a_nan_generation_logit_counts_as_n(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, lambda i: [-3.0] * 8)           # every code clearly N
    root = blend_root(tmp_path)
    write_adapter(root / "adapter_m", [float("nan")] + [0.0] * 7)     # the member's fall_height logits are NaN
    module = proc.start(1)
    gen, knobs, _ = gen_with_knobs(module, root)
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    assert all(o.decision_mode == "single:no_member" and "fall_height: Y" not in o.text for o in outs)
    assert kb._clip(float("nan")) == -kb.LOGIT_CLIP and kb._clip(float("inf")) == kb.LOGIT_CLIP
    assert kb.blend_logit(float("nan"), {}, None, None, knobs) == kb.blend_logit(-1e9, {}, None, None, knobs)


def test_no_member_pass_when_no_photo_has_its_terms(stub, proc, tmp_path, monkeypatch):
    fake_terms(monkeypatch, {})                                        # the vision terms failed for every photo
    stub.WORLD.scripts = H.scripts(4, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, _knn_root(tmp_path))
    photos = H.write_photos(tmp_path / "p", 4)
    line = gen.prepare_run(photos, 1500.0)
    assert "하지 않음" in line and "no_terms" in line
    stub.WORLD.events.clear()
    outs = answer(gen, photos)
    assert all(o.decision_mode == "single:no_terms" for o in outs)
    assert not [e for e in stub.WORLD.events if e[0] == "lora_load"]


def test_photos_without_their_terms_skip_the_member_passes(stub, proc, tmp_path, monkeypatch):
    stub.WORLD.scripts = H.scripts(4, z_of)
    photos = H.write_photos(tmp_path / "p", 4)
    fake_terms(monkeypatch, {photos[i][0]: {"knn": [0.1] * 8} for i in (1, 3)})
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, _knn_root(tmp_path))
    gen.prepare_run(photos, 1500.0)
    outs = answer(gen, photos)
    assert [o.decision_mode for o in outs] == ["single:no_knn", "blend", "single:no_knn", "blend"]
    assert module.STATS["blend"]["member_photos"] == {"m": 2}


def test_cascade_needs_something_to_rank_by_and_ranks_photos_missing_a_member_last(stub, proc, tmp_path, monkeypatch):
    one = {"kw": {"header_thresholds": BLEND_T}, "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216}],
           "cascade": {"fraction": 0.5}, "blend": {"members": 1.0}, "thresholds_single": SINGLE_T}
    with pytest.raises(kb.KnobError, match="cascade: needs"):
        kb.validate(one)
    # two members, the first one's header unparsed on photos 0 and 1: those go after every other photo
    stub.WORLD.scripts = H.scripts(4, z_of, prefix_of=lambda i: "note: x\n" if i < 2 else "")
    root = blend_root(tmp_path, members=2, knobs={"kw": {"header_thresholds": BLEND_T},
                      "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216},
                                  {"name": "n", "adapter_dir": "adapter_n", "max_pixels": 393216}],
                      "cascade": {"fraction": 0.5}, "blend": {"members": 1.0}, "thresholds_single": SINGLE_T})
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, root)
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    stub.WORLD.events.clear()
    photos = H.write_photos(tmp_path / "p", 4)
    answer(gen, photos)
    assert module.STATS["blend"]["member_photos"]["n"] == 2
    seen = [e[1] for e in stub.WORLD.events if e[0] == "vision"]
    assert sorted(seen[:4]) == [0, 1, 2, 3] and sorted(seen[4:6]) == [2, 3]     # n: only photos m answered


def test_a_first_failed_reload_of_the_generation_adapter_stops_the_blend(stub, proc, tmp_path):
    stub.WORLD.scripts = H.scripts(4, z_of)
    module = proc.start(1)
    gen, _, _ = gen_with_knobs(module, blend_root(tmp_path))
    gen.prepare_run([("x", "y")] * 4, 1500.0)
    real = gen._use_adapter
    fails = {"left": 1}

    def use(name):
        if name == "gen" and fails["left"]:
            fails["left"] -= 1
            raise RuntimeError("reload failed")
        return real(name)
    gen._use_adapter = use
    photos = H.write_photos(tmp_path / "p", 4)
    with pytest.raises(RuntimeError):
        gen._blend_generate(photos, 600)
    assert not gen.blend["on"] and gen.blend["why"] == "gen_reload_failed"
    stub.WORLD.events.clear()
    outs = gen._blend_generate(photos, 600)                         # the runner's retry: straight to the reload
    assert [e[1] for e in stub.WORLD.events if e[0] == "lora_load"] == ["adapter"]
    assert all(o.decision_mode == "single:gen_reload_failed" and o.error == "" for o in outs)


def test_plan_sec_hdr_keys_are_pixel_counts():
    base = {"kw": {"header_thresholds": BLEND_T}}
    for bad in ({"1048576.0": 2.9}, {"x": 2.9}, {"-5": 2.9}, {"0": 1.0}):
        with pytest.raises(kb.KnobError, match="plan.sec_hdr"):
            kb.validate(dict(base, plan={"sec_hdr": bad}))
    got = kb.validate(dict(base, plan={"sec_hdr": {"01048576": 3.0}}))["plan"]["sec_hdr"]
    assert got["1048576"] == 3.0 and "01048576" not in got


@pytest.mark.parametrize("slow_member, slow_gen, member_done, gen_done", [
    (1.0, 1.0, 200, 200),          # the planned speeds: nothing is cut
    (1.0, 1.2, 200, 200),          # generation 20% slower than sec_gen: inside gen_margin 1.25, no photo loses its text
    (1.5, 1.0, None, 200),         # a member pass 50% slow: it loses its own photos, the generation pass keeps its time
])
def test_member_passes_give_way_to_the_generation_pass(stub, proc, tmp_path, slow_member, slow_gen, member_done, gen_done):
    """Fake clock: one call of 200 photos (batch 200, the settings bundle), one 1024 member, B 1500. The plan reserves
    the generation pass at sec_gen x gen_margin, so a slow member is cut before any generation is."""
    import types
    from kw.rt.generator import GenOut
    from kw.rt import timebudget
    knobs = {"kw": {"header_thresholds": BLEND_T, "install_allowance_sec": 60, "batch_size": 200},
             "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 1048576}],
             "blend": {"members": 1.0}, "thresholds_single": SINGLE_T}
    root = blend_root(tmp_path, knobs=knobs)
    module = proc.start(1)
    gen, _, notes = gen_with_knobs(module, root)
    assert notes == [] and gen.blend["on"]
    clock = {"t": 1000.0}
    module.time = types.SimpleNamespace(time=lambda: clock["t"], monotonic=lambda: clock["t"])
    plan = kb.PLAN_DEFAULTS
    real_use = gen._use_adapter

    def use(name):
        before = gen.blend["active"]
        real_use(name)
        if gen.blend["active"] != before:
            clock["t"] += plan["sec_switch"]
    gen._use_adapter = use
    done = []

    def fake_generate(items, max_new_tokens, max_time=None, header_only=False, blend_inputs=None):
        rate = (module._sec_hdr(plan, gen.config.vision_pp.max_pixels) * slow_member if header_only
                else plan["sec_gen"] * slow_gen)
        outs, spent = [], 0.0
        for _ in items:
            if max_time is not None and spent + rate > max_time + 1e-6:
                outs.append(GenOut(text=None, header_probs=None, hit_cap=True))
                continue
            spent += rate
            o = GenOut(text="x", header_probs=None)
            if header_only:
                o.kw_z = [0.0] * 8
            outs.append(o)
        clock["t"] += spent
        done.append((header_only, len(items), sum(o.text is not None for o in outs)))
        return outs
    gen._generate = fake_generate
    items = [(f"img{i:04d}", "unused") for i in range(200)]
    available = 1500.0 - 60.0 - 5.0                  # the plan's own start allowance (fixed 60), pacer reserve
    line = gen.prepare_run(items, available)
    assert "하지 않음" not in line
    assert module.STATS["blend"]["plan"]["generation_estimate_sec"] == round(2.85 * 1.25 * 200 + 2.88 * 200 + 2 * 0.5, 1)
    budget = timebudget.TimeBudget({"time_budget_sec": available + 5.0}, 200, started_at=clock["t"], clock=lambda: clock["t"])
    pacer = timebudget.Pacer(budget, 600, 200, 5.0)
    d = pacer.decide(200, [])
    assert d.run
    gen._blend_generate(items, d.max_new_tokens, d.max_time)
    (m_only, m_n, m_ok), (g_only, g_n, g_ok) = done
    assert m_only and not g_only and m_n == g_n == 200 and g_ok == gen_done
    if member_done is not None:
        assert m_ok == member_done and "member_dropped" not in module.STATS["blend"]
    else:
        assert m_ok < 200 and module.STATS["blend"]["member_dropped"] == {"m": 200 - m_ok}


def test_gen_margin_is_at_least_one():
    with pytest.raises(kb.KnobError, match="plan.gen_margin"):
        kb.validate({"kw": {"header_thresholds": BLEND_T}, "plan": {"gen_margin": 0.9}})
    assert kb.validate({"kw": {"header_thresholds": BLEND_T}, "plan": {"gen_margin": 1.5}})["plan"]["gen_margin"] == 1.5


# ----------------------------------------------------------------------------------------------
# Terms before the 27B load (12/03)

def test_early_terms_run_once_before_the_model_and_prepare_run_reuses_them(stub, proc, tmp_path, monkeypatch):
    import torch
    stub.WORLD.scripts = H.scripts(4, z_of)
    photos = H.write_photos(tmp_path / "p", 4)
    terms = {photos[i][0]: {"knn": [0.1 * k for k in range(8)]} for i in range(4)}
    calls = []
    fake_terms(monkeypatch, terms)
    import big
    real = big.vision_terms27.compute_terms
    big.vision_terms27.compute_terms = lambda *a, **kw: calls.append(1) or real(*a, **kw)
    root = blend_root(tmp_path, knobs="absent")
    (root / "knn").mkdir()
    knobs = {"kw": {"header_thresholds": BLEND_T}, "members": [{"name": "m", "adapter_dir": "adapter_m", "max_pixels": 393216}],
             "knn": {"corpus": "knn", "tower": "knn"}, "blend": {"members": 0.7, "knn": 0.3}, "thresholds_single": SINGLE_T}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    module = proc.start(1)
    k2, _ = kb.load(root)
    assert module.early_terms(root, {}, photos) is None and module.EARLY_TERMS is None          # knobs off
    assert module.early_terms(root, k2, photos) is None and module.EARLY_TERMS is None          # no CUDA (this Mac)
    order = []
    with monkeypatch.context() as m:                       # only these patches end with the block
        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(torch.cuda, "empty_cache", lambda: None)
        m.setattr(module, "prepare_triton", lambda *a, **kw: order.append("triton"))
        line = module.early_terms(root, k2, photos, seed=lambda: order.append("seed"))
    assert line.startswith("분류기·kNN(27B 적재 전): 사진 4/4장") and order == ["triton", "seed"] and len(calls) == 1
    assert module.EARLY_TERMS[1]["early"] is True and module.EARLY_TERMS[1]["cap_sec"] == 60.0
    assert isinstance(module.EARLY_TERMS[1]["wall_sec"], float) and "seconds" not in module.EARLY_TERMS[1]   # kept as given
    gen, _, _ = gen_with_knobs(module, root)
    gen.prepare_run(photos, 1500.0)
    assert len(calls) == 1                                 # not computed again
    assert module.STATS["blend"]["terms"]["photos"] == 4 and module.STATS["blend"]["terms"]["early"] is True
    outs = answer(gen, photos)
    assert all(o.decision_mode == "blend" for o in outs)


def test_prepare_triton_runs_once_per_process(stub, proc, tmp_path):
    import tarfile
    module = proc.start(1)
    root = tmp_path / "r"
    root.mkdir()
    with tarfile.open(root / "t.tar", "w") as tar:
        (tmp_path / "k.cubin").write_bytes(b"x")
        tar.add(tmp_path / "k.cubin", arcname="ab/k.cubin")
    settings = dict(module.DEFAULTS, triton_cache_tar="t.tar")
    first, second = [], []
    target = module.prepare_triton(root, settings, first)
    shipped = module.STATS["triton_cache_files_shipped"]
    (root / "t.tar").unlink()                              # a second unpack would now note a missing tar
    assert module.prepare_triton(root, settings, second) == target and second == first
    assert module.STATS["triton_cache_files_shipped"] == shipped == 1


@pytest.mark.parametrize("knobs, wrapped", [
    ({}, False),
    ({"kw": {"header_thresholds": {c: 0.45 for c in CODES}}}, False),
    ({"kw": {"header_thresholds": {c: 0.45 for c in CODES}}, "knn": {"corpus": "knn", "tower": "knn"},
      "blend": {"members": 0.7, "knn": 0.3}, "thresholds_single": {c: 0.5 for c in CODES}}, True),
])
def test_main_wraps_the_model_step_only_when_terms_are_on(tmp_path, knobs, wrapped):
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "sub"
    root.mkdir()
    (root / "knn").mkdir()
    (root / "main.py").write_text((repo / "big" / "main.py").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "base_main.py").write_text(
        "def say(m): print('SAY', m)\n"
        "def kind(e): return type(e).__name__\n"
        "def main(argv):\n"
        "    from kw.rt import runner\n"
        "    print('MODEL', runner._model.__name__)\n", encoding="utf-8")
    (root / "kw_config.json").write_text(json.dumps({}), encoding="utf-8")
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    done = subprocess.run([sys.executable, str(root / "main.py")], capture_output=True, text=True, cwd=str(root),
                          env={"PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("MODEL "))
    assert (line == "MODEL _model_with_early_terms") == wrapped, done.stdout


def test_main_skips_early_terms_without_photos(tmp_path):
    """_model_isolated calls _model in the parent when no photo is usable: the wrapper must not start CUDA there."""
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "sub"
    root.mkdir()
    (root / "knn").mkdir()
    (root / "main.py").write_text((repo / "big" / "main.py").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "base_main.py").write_text(
        "def say(m): print('SAY', m)\n"
        "def kind(e): return type(e).__name__\n"
        "def main(argv):\n"
        "    from kw.rt import runner\n"
        "    import big.exl3gen as e\n"
        "    e.early_terms = lambda *a, **k: print('EARLY', len(a[2]))\n"
        "    class R:\n"
        "        root = '.'\n"
        "    runner._model(R(), [])\n"
        "    print('DONE', runner._model.__name__)\n", encoding="utf-8")
    (root / "kw_config.json").write_text(json.dumps({}), encoding="utf-8")
    knobs = {"kw": {"header_thresholds": {c: 0.45 for c in CODES}}, "knn": {"corpus": "knn", "tower": "knn"},
             "blend": {"members": 0.7, "knn": 0.3}, "thresholds_single": {c: 0.5 for c in CODES}}
    (root / "knobs.json").write_bytes(kb.encode(knobs))
    done = subprocess.run([sys.executable, str(root / "main.py")], capture_output=True, text=True, cwd=str(root),
                          env={"PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert "DONE _model_with_early_terms" in done.stdout and "EARLY" not in done.stdout, done.stdout
