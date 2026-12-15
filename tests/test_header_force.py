"""Header thresholds (Q3 of 03_계획/모델개선_운영계획.md): kw.rt.vlm writes the Y/N header itself.

With cfg.header_thresholds set, the runner chooses " Y" at a code's decision step when
p_yes(logit Y, logit N) >= that code's threshold (the logits the probe captured at that step, in
float64), forces the rest of the header to the fixed template, and lets the model write the JSON body
after it. header_probs keeps the model's own probabilities, and the codes a photo keeps are
kw.rt.header.threshold_codes of them (the offline rule of kw.expa.probe.decide). With the setting
empty nothing changes.

Runs on the tiny random model on CPU, like tests/test_vlm_tiny_e2e.py (whose fixtures it reuses);
the runner test drives main.py the way tests/test_runner_e2e.py does.
"""

import json
import math
import random

import pytest

from kw import infer_val, paths, tiny_model
from kw.rt import header as header_rule
from kw.rt import postprocess, runner, vlm
from kw.rt.config import RuntimeConfig
from test_runner_e2e import TINY_CONFIG, build, case, workshop  # noqa: F401
from test_runner_e2e import codes as line_codes
from test_vlm_tiny_e2e import header, make_cfg, pytestmark, same_photo, kit_items, scripted, trained  # noqa: F401

ASSEMBLE_DIR = paths.REPO / "tools"


@pytest.fixture(scope="module")
def plain(trained, header):
    return vlm.load_generator(make_cfg(trained), paths.REPO)


def forced(trained, thresholds):
    return vlm.load_generator(make_cfg(trained, header_thresholds=thresholds), paths.REPO)


def p_of(y, n):
    return 1 / (1 + math.exp(-(y - n)))


def header_text(decisions, codes):
    return "".join(f"{c}: {'Y' if decisions[c] else 'N'}\n" for c in codes)


def run_planted(gen, header, planted, rows=1):
    """Generate with planted (Y, N) logits at every decision step; the script writes the all-Y header,
    so where the output says N only forcing can have put it there."""
    codes = list(gen.header.codes)
    tok = gen.tokenizer
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    steps, (y_id, n_id) = header.decision_steps(tok, gen.cfg), header.yn_token_ids(tok)
    body = '{"scene_state":"hazard","hazards":[],"scene_note":"x"}'
    script = ids("".join(f"{c}: Y\n" for c in codes) + body)
    yn = {step: planted[code] for step, code in zip(steps, codes)}
    with scripted(gen, [script] * rows, ids("가")[0], yn={row: yn for row in range(rows)}, yn_ids=(y_id, n_id)):
        return gen.generate(same_photo(rows), len(script) + 4, None)


# ----------------------------------------------------------------------------- settings

def test_config_reads_thresholds_from_file_and_environment(tmp_path, monkeypatch):
    assert RuntimeConfig().header_thresholds == {}
    (tmp_path / "kw_config.json").write_text('{"header_thresholds": {"fall_height": 0.3}}', encoding="utf-8")
    assert RuntimeConfig.load(tmp_path / "kw_config.json").header_thresholds == {"fall_height": 0.3}
    monkeypatch.setenv("KW_HEADER_THRESHOLDS", '{"other": 0.2}')
    assert RuntimeConfig.load(tmp_path / "kw_config.json").header_thresholds == {"other": 0.2}
    assert RuntimeConfig().header_thresholds is not RuntimeConfig().header_thresholds   # no shared default


@pytest.mark.parametrize("raw", ['{"other": 0.2', "0.3", '["other"]', "other=0.2"])
def test_malformed_environment_value_names_the_variable(tmp_path, monkeypatch, raw):
    monkeypatch.setenv("KW_HEADER_THRESHOLDS", raw)
    with pytest.raises(ValueError, match="KW_HEADER_THRESHOLDS"):
        RuntimeConfig.load(tmp_path / "missing.json")


def test_effective_thresholds_validate_like_the_runtime():
    cfg = RuntimeConfig(header_thresholds={"fall_height": 0, "other": 1, "slip_trip": 0.35, "bogus": 0.1,
                                           "struck_by_lifting": True, "electrical_energy": "0.3",
                                           "fire_explosion": 10 ** 400, "chemical_exposure": float("nan")})
    notes = []
    got = header_rule.effective_thresholds(cfg, notes)
    assert list(got) == list(header_rule.header_codes(cfg))                     # every header code, header order
    assert got == {"fall_height": 0.0, "slip_trip": 0.35, "caught_in_machine": 0.5, "struck_by_lifting": 0.5,
                   "electrical_energy": 0.5, "fire_explosion": 0.5, "chemical_exposure": 0.5, "other": 1.0}
    text = " ".join(notes)
    for word in ("struck_by_lifting", "electrical_energy", "fire_explosion", "chemical_exposure", "bogus"):
        assert word in text
    assert header_rule.effective_thresholds(RuntimeConfig(), notes) is None     # empty: the model decides
    notes = []
    assert header_rule.effective_thresholds(RuntimeConfig(header_thresholds=["other"]), notes) is None
    assert "must be an object" in notes[0]
    rare = RuntimeConfig(include_rare_codes=True, header_thresholds={"confined_space": 0.2})
    assert header_rule.effective_thresholds(rare)["confined_space"] == 0.2


def test_check_config_refuses_bad_header_thresholds():
    import sys
    sys.path.insert(0, str(ASSEMBLE_DIR))
    try:
        import assemble_submission
    finally:
        sys.path.remove(str(ASSEMBLE_DIR))
    ok = assemble_submission.check_config({"header_thresholds": {"fall_height": 0, "other": 1, "slip_trip": 0.35}})
    assert ok.header_thresholds["slip_trip"] == 0.35
    assert assemble_submission.check_config({"include_rare_codes": True, "header_thresholds": {"confined_space": 0.4}})
    bad = [({"fall_hieght": 0.3}, "머리줄 코드가 아닙니다"), ({"confined_space": 0.3}, "include_rare_codes"),
           ({"other": True}, "0 이상 1 이하의 숫자"), ({"other": "0.3"}, "0 이상 1 이하의 숫자"),
           ({"other": 1.5}, "0 이상 1 이하의 숫자"), ({"other": -0.01}, "0 이상 1 이하의 숫자"),
           ({"other": float("nan")}, "0 이상 1 이하의 숫자"), ({"other": None}, "0 이상 1 이하의 숫자"),
           ({"other": 10 ** 400}, "0 이상 1 이하의 숫자")]
    for value, words in bad:
        with pytest.raises(assemble_submission.AssembleError, match=words):
            assemble_submission.check_config({"header_thresholds": value})
    with pytest.raises(assemble_submission.AssembleError, match="dict"):
        assemble_submission.check_config({"header_thresholds": [["other", 0.3]]})


# ----------------------------------------------------------------------------- the top-k rule

def test_threshold_codes_equal_the_offline_decide_rule():
    np = pytest.importorskip("numpy")
    from kw.expa import probe
    codes = header_rule.header_codes(RuntimeConfig())
    assert tuple(probe.CODES) == tuple(codes)                       # the probe's columns are the header order
    floor = header_rule.RATIO_FLOOR
    rng = random.Random(20261128)
    grid = [0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 0.8]                    # coarse values make equal ratios (ties) common
    tiny = [0.0, 1e-12, 1e-10, floor, 2e-9]                         # at, below and just above the ratio floor

    def threshold():
        kind = rng.randrange(4)
        return (rng.choice(grid), max(rng.random(), 1e-3), rng.choice(tiny), rng.choice([0.0, 1.0]))[kind]

    with np.errstate(all="raise"):                                  # a 0/0 or x/0 ratio would raise here
        for trial in range(6000):
            pick = ((lambda: rng.choice(grid)), rng.random, (lambda: rng.choice(tiny + grid)))[trial % 3]
            probs = {code: pick() for code in codes}
            thresholds = {code: threshold() for code in codes}
            if trial % 7 == 0:
                thresholds = {code: rng.choice(tiny) for code in codes}  # every code passes on a tiny threshold
            limit = rng.choice([1, 2, 3, 3, 3])
            got = header_rule.threshold_codes(probs, thresholds, limit)
            matrix = probe.decide(np.array([[probs[c] for c in codes]]), np.array([thresholds[c] for c in codes]), limit)
            assert set(got) == {c for c, keep in zip(codes, matrix[0]) if keep}, (probs, thresholds, limit)
            assert len(got) == len(set(got)) <= limit
            ratios = [probs[c] / max(thresholds[c], floor) for c in got]
            assert ratios == sorted(ratios, reverse=True)            # ranked, largest first


def test_a_zero_threshold_ranks_by_probability_in_both_rules():
    """Threshold 0 (or below 1e-9) is P(Y) / 1e-9 in both rules: not an infinite ratio that wins in header order."""
    np = pytest.importorskip("numpy")
    from kw.expa import probe
    codes = header_rule.header_codes(RuntimeConfig())

    def both(probs, thresholds):
        online = header_rule.threshold_codes(probs, thresholds, 3)
        row = probe.decide(np.array([[probs[c] for c in codes]]), np.array([thresholds[c] for c in codes]))[0]
        return online, [c for c, keep in zip(codes, row) if keep]

    # every threshold 0, P(Y) rising along the header: the three last codes have the largest ratios
    probs = {code: 0.1 * (k + 1) for k, code in enumerate(codes)}
    online, offline = both(probs, {code: 0.0 for code in codes})
    assert online == list(reversed(codes[-3:])) and set(offline) == set(online)

    # one code at t = 0 with P(Y) = 1e-12: ratio 1e-3, below the three codes sitting at p = t (ratio 1)
    probs = {code: 0.5 for code in codes}
    thresholds = {code: 0.5 for code in codes}
    probs[codes[0]], thresholds[codes[0]] = 1e-12, 0.0
    online, offline = both(probs, thresholds)
    assert online == list(codes[1:4]) and set(offline) == set(online)

    # below the floor counts as the floor: 1e-12 and 0 are the same threshold, ties stay in header order
    probs = {code: 0.3 for code in codes}
    online, offline = both(probs, {code: (1e-12 if k % 2 else 0.0) for k, code in enumerate(codes)})
    assert online == list(codes[:3]) and set(offline) == set(online)


def test_threshold_codes_details():
    thresholds = {"fall_height": 0.5, "slip_trip": 0.25, "caught_in_machine": 0.0, "other": 0.5}
    probs = {"fall_height": 0.5, "slip_trip": 0.25, "caught_in_machine": 0.0, "other": 0.9}
    # ratios 1, 1, 0/1e-9 = 0, 1.8: other first, then the tie in header order, and p = t passes
    assert header_rule.threshold_codes(probs, thresholds, 3) == ["other", "fall_height", "slip_trip"]
    assert header_rule.threshold_codes(probs, thresholds, 5) == ["other", "fall_height", "slip_trip", "caught_in_machine"]
    assert header_rule.threshold_codes({"other": "0.9", "fall_height": None}, thresholds, 3) == []   # not numbers: never pass
    assert header_rule.threshold_codes(probs, thresholds, 0) == []


# ----------------------------------------------------------------------------- the generator

def test_empty_setting_leaves_the_header_to_the_model(plain):
    assert plain.thresholds is None
    assert plain.header is not None and plain.header.template            # forcing is possible, just not asked for


def test_bad_values_fall_back_to_half_with_notes(trained):
    gen = forced(trained, {"fall_height": 2, "other": "x", "slip_trip": float("nan"), "bogus_code": 0.3,
                           "caught_in_machine": 0.25, "struck_by_lifting": True, "electrical_energy": "0.3"})
    codes = gen.header.codes
    expect = [0.25 if c == "caught_in_machine" else 0.5 for c in codes]
    assert gen.thresholds == expect
    notes = " ".join(gen.notes)
    for word in ("fall_height", "other", "slip_trip", "bogus_code", "struck_by_lifting", "electrical_energy"):
        assert word in notes
    gen2 = forced(trained, ["not", "a", "dict"])
    assert gen2.thresholds is None and any("must be an object" in n for n in gen2.notes)


def test_thresholds_decide_each_code_and_the_probe_keeps_the_model_probabilities(trained, header):
    """Planted logits make P(Y) known for every code; the thresholds flip some of the model's choices."""
    codes = list(header.header_codes(RuntimeConfig()))
    planted = {}
    for k, code in enumerate(codes):
        planted[code] = [(3.0, 0.0), (-2.0, 0.0), (0.5, 0.0), (-0.5, 0.0)][k % 4]      # P(Y) 0.95, 0.12, 0.62, 0.38
    thresholds = {code: [0.99, 0.10, 0.50, 0.30][k % 4] for k, code in enumerate(codes)}
    want_yes = {code: p_of(*planted[code]) >= thresholds[code] for code in codes}
    assert any(want_yes.values()) and not all(want_yes.values())
    # the model's own choice would differ for the first two kinds
    assert any((p_of(*planted[c]) >= 0.5) != want_yes[c] for c in codes)

    gen = forced(trained, thresholds)
    tok = gen.tokenizer
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    steps, (y_id, n_id) = header.decision_steps(tok, gen.cfg), header.yn_token_ids(tok)
    # the script itself writes the opposite header everywhere, so only the forcing can produce the right one
    wrong = "".join(f"{c}: {'N' if want_yes[c] else 'Y'}\n" for c in codes)
    body = '{"scene_state":"hazard","hazards":[],"scene_note":"x"}'
    script = ids(wrong + body)
    yn = {step: planted[code] for step, code in zip(steps, codes)}
    with scripted(gen, [script, script], ids("가")[0], yn={0: yn, 1: yn}, yn_ids=(y_id, n_id)):
        outs = gen.generate(same_photo(2), len(script) + 4, None)
    right = header_text(want_yes, codes)
    for out in outs:
        assert out.text.startswith(right), out.text[:400]
        assert out.text[len(right):].startswith(body)           # the body follows the forced header
        assert list(out.header_probs) == codes
        for code in codes:
            assert out.header_probs[code] == pytest.approx(p_of(*planted[code]), abs=1e-5)
        decided, _rest = postprocess.split_header(out.text, codes)
        assert decided == want_yes


def test_decisions_are_exact_at_the_boundary_and_on_a_tie(trained, header):
    """A threshold equal to the recorded P(Y) gives Y, the next float above it N; an exact logit tie is
    P(Y) = 0.5, so 0.5 gives Y (free greedy decoding would write N there). The planted logits
    60 + y are exact in float32, so P(Y) is known to the last bit."""
    codes = list(header.header_codes(RuntimeConfig()))
    planted = dict(zip(codes, [(0.5, 0.0), (0.5, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.25, 0.0), (-1.25, 0.0),
                               (2.0, 0.0), (0.0, 0.0)]))
    p = {code: vlm.p_yes(60.0 + y, 60.0 + n) for code, (y, n) in planted.items()}
    up = lambda value: math.nextafter(value, 1.0)
    thresholds = dict(zip(codes, [p[codes[0]], up(p[codes[1]]), 0.5, up(0.5), p[codes[4]], up(p[codes[5]]),
                                  p[codes[6]], math.nextafter(0.5, 0.0)]))
    want = dict(zip(codes, [True, False, True, False, True, False, True, True]))
    assert p[codes[2]] == 0.5 and p[codes[0]] == p[codes[1]]
    gen = forced(trained, thresholds)
    assert gen.thresholds == [thresholds[c] for c in codes]
    out, = run_planted(gen, header, planted)
    decided, _rest = postprocess.split_header(out.text, codes)
    assert decided == want, out.text[:300]
    for code in codes:
        assert out.header_probs[code] == p[code]                                     # exactly the recorded number
        assert decided[code] == (out.header_probs[code] >= thresholds[code])


def test_extreme_thresholds_follow_the_float64_probability(trained, header):
    """P(Y) for a logit gap of 20 is 1 - 2e-9: below 1.0, so threshold 1.0 gives N (float32 sigmoid says
    1.0 and gave Y). A gap of -20 is P(Y) = 2e-9 >= 0, so threshold 0.0 gives Y."""
    codes = list(header.header_codes(RuntimeConfig()))
    planted = {code: ((20.0, 0.0) if k % 2 == 0 else (-20.0, 0.0)) for k, code in enumerate(codes)}
    thresholds = {code: (1.0 if k % 2 == 0 else 0.0) for k, code in enumerate(codes)}
    out, = run_planted(forced(trained, thresholds), header, planted)
    decided, _rest = postprocess.split_header(out.text, codes)
    assert decided == {code: k % 2 == 1 for k, code in enumerate(codes)}, out.text[:300]
    assert all(0.0 < out.header_probs[code] < 1.0 for code in codes)


def test_rows_of_one_batch_are_decided_separately(trained, header):
    codes = list(header.header_codes(RuntimeConfig()))
    gen = forced(trained, {code: 0.5 for code in codes})
    tok = gen.tokenizer
    ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    steps, (y_id, n_id) = header.decision_steps(tok, gen.cfg), header.yn_token_ids(tok)
    script = ids("".join(f"{c}: N\n" for c in codes) + "{}")
    up = {step: (2.0, 0.0) for step in steps}       # row 0: every P(Y) = 0.88
    down = {step: (-2.0, 0.0) for step in steps}    # row 1: every P(Y) = 0.12
    with scripted(gen, [script, script], ids("가")[0], yn={0: up, 1: down}, yn_ids=(y_id, n_id)):
        a, b = gen.generate(same_photo(2), len(script) + 2, None)
    assert a.text.startswith("".join(f"{c}: Y\n" for c in codes))
    assert b.text.startswith("".join(f"{c}: N\n" for c in codes))


def test_free_generation_on_real_photos_obeys_the_rule(trained, header):
    """No scripting: the tiny model's own logits. Threshold 0 makes every code Y; for 0.5 each decision
    is exactly (recorded P(Y) >= 0.5), with no tolerance at the boundary."""
    codes = list(header.header_codes(RuntimeConfig()))
    items = kit_items()[:3]
    gen = forced(trained, {code: 0.0 for code in codes})
    outs = gen.generate(items, 80, None)
    for out in outs:
        assert out.text.startswith("".join(f"{c}: Y\n" for c in codes)), out.text[:300]
        assert out.header_probs is not None and list(out.header_probs) == codes
    gen = forced(trained, {code: 0.5 for code in codes})
    outs = gen.generate(items, 80, None)
    for out in outs:
        decided, _rest = postprocess.split_header(out.text, codes)
        assert decided == {code: out.header_probs[code] >= 0.5 for code in codes}


# ----------------------------------------------------------------------------- tools/forced_exactness.py

def test_forced_exactness_counts_the_lines_after_a_flip(tmp_path):
    import sys
    sys.path.insert(0, str(ASSEMBLE_DIR))
    try:
        import forced_exactness
    finally:
        sys.path.remove(str(ASSEMBLE_DIR))
    codes = list(header_rule.header_codes(RuntimeConfig()))
    first, second = codes[0], codes[1]

    def record(image_id, probs, yes):
        return {"image_id": image_id, "text": header_text(yes, codes) + "{}", "header_probs": probs}

    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    all_yes = dict.fromkeys(codes, True)
    unforced = write("raw.jsonl", [
        record("a", dict.fromkeys(codes, 0.6), all_yes),            # 0.6 < 0.7: the first line is flipped to N
        record("b", dict.fromkeys(codes, 0.9), all_yes),            # nothing flipped, nothing near
        {"image_id": "c", "text": None, "header_probs": None},     # no header: not counted
    ])
    thresholds = tmp_path / "thr.json"
    thresholds.write_text(json.dumps({"header_thresholds": {first: 0.7}}), encoding="utf-8")   # a kw_config.json works too
    report = tmp_path / "report.json"
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--json", str(report)]) == 0
    result = json.loads(report.read_text(encoding="utf-8"))
    assert (result["photos"], result["skipped"]) == (2, 1)
    assert result["codes"][first] == {"photos": 2, "flipped": 1, "earlier_flip": 0, "near": 1, "at_risk": 0}
    for code in codes[1:]:
        assert result["codes"][code] == {"photos": 2, "flipped": 0, "earlier_flip": 1, "near": 1, "at_risk": 1}

    # A forced run: photo a moved after its flipped first line (allowed), photo b did not move.
    moved = dict(dict.fromkeys(codes, 0.6), **{second: 0.4})
    forced_ok = write("forced.jsonl", [record("a", moved, dict(all_yes, **{first: False, second: False})),
                                       record("b", dict.fromkeys(codes, 0.9), all_yes)])
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--forced", str(forced_ok),
                                  "--json", str(report)]) == 0
    result = json.loads(report.read_text(encoding="utf-8"))["codes"]
    assert result[second]["mismatch"] == 1 and result[second]["mismatch_exact"] == 0
    assert all(row["max_diff_exact"] == 0 and row["compared"] == 2 for row in result.values())
    # Photo b written differently although nothing before it was flipped: forcing is not exact.
    forced_bad = write("bad.jsonl", [record("b", dict.fromkeys(codes, 0.9), dict(all_yes, **{second: False}))])
    assert forced_exactness.main(["--raw", str(unforced), "--thresholds", str(thresholds), "--forced", str(forced_bad)]) == 1


# ----------------------------------------------------------------------------- runner and kw.infer_val

def test_runner_reports_header_forced_through_the_pipe(tmp_path):
    run = runner._Run(tmp_path, tmp_path / "out", tmp_path, 0.0)
    assert run.report()["header_forced"] is False and run.counters()["header_forced"] is False
    runner._apply_message(run, {"records": [], "counters": {"header_forced": True}}, set())
    assert run.header_forced is True and run.report()["header_forced"] is True
    runner._apply_message(run, {"records": [], "counters": {"header_forced": "yes"}}, set())   # not a bool: kept
    assert run.header_forced is True


@pytest.mark.skipif(not (paths.DATA / "tiny_qwen3vl" / "model.safetensors").is_file(),
                    reason="작은 시험용 모델(data/tiny_qwen3vl)이 없습니다")
def test_runner_forces_the_header_and_keeps_the_threshold_codes(build, case, header):
    """main.py -> runner -> kw.rt.vlm with thresholds so small that every line is forced to Y; the
    three codes kept are threshold_codes' (largest P(Y)/threshold: the last three header codes here),
    not the first three in header order that the header path would keep."""
    codes = list(header.header_codes(RuntimeConfig()))
    thresholds = {code: (1e-6 if k >= 5 else 1e-3) for k, code in enumerate(codes)}
    config = dict(TINY_CONFIG, max_new_tokens=64, header_thresholds=thresholds)
    debug = case.base / "debug"
    lines = case.run(build(model=tiny_model.ensure(), **config), env={"KW_DEBUG_DIR": str(debug)}).lines()
    applied = [row for row in case.stdout.splitlines() if row.startswith("머리줄 임계값 적용:")]
    assert len(applied) == 1 and "fall_height 0.001" in applied[0] and "other 1e-06" in applied[0], case.stdout
    assert "ok 10" in case.stdout
    effective = header_rule.effective_thresholds(RuntimeConfig(header_thresholds=thresholds))
    records = [json.loads(row) for row in (debug / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 10
    differs = 0
    for record in records:
        probs = record["header_probs"]
        assert probs and list(probs) == codes, record
        decided, _rest = postprocess.split_header(record["text"], codes)
        assert decided == {code: probs[code] >= effective[code] for code in codes}
        assert sum(decided.values()) > 3
        kept = header_rule.threshold_codes(probs, effective, 3)
        assert set(line_codes(lines[record["image_id"]])) == set(kept) and len(kept) == 3
        differs += set(kept) != set(codes[:3])
    assert differs == len(records)


def test_runner_without_a_forcing_generator_keeps_the_header_path(build, case, tmp_path):
    """A fake generator cannot write the header: the setting is reported as not applied, and the lines
    are byte for byte the ones of a run without it, although the fake gives header_probs."""
    from test_runner_e2e import Case, unlock
    made = case.run(build("echo-v1h", header_thresholds={"fall_height": 0.01, "other": 0.99}))
    made.lines()
    assert "머리줄 임계값 미적용: 이 생성기는 머리줄을 직접 쓰지 못합니다" in made.stdout
    other = Case(tmp_path / "plain")
    other.run(build("echo-v1h")).lines()
    assert "머리줄 임계값 미적용: header_thresholds 설정 없음" in other.stdout
    assert (made.output / "submission.jsonl").read_bytes() == (other.output / "submission.jsonl").read_bytes()
    unlock(tmp_path / "plain")


def test_infer_val_header_only_forced_run_records_the_thresholds(trained, header, tmp_path, monkeypatch, capsys):
    """The recipe of docs/실험B_실행.md section 5: a header-only forced run (max_new_tokens = header length)."""
    codes = list(header.header_codes(RuntimeConfig()))
    thresholds = {"fall_height": 0.0, "other": 1.0, "slip_trip": 0.5}
    monkeypatch.setenv("KW_HEADER_THRESHOLDS", json.dumps(thresholds))
    out = tmp_path / "forced47"
    n_header = header.header_token_count(vlm.load_processor(trained["model"]).tokenizer)
    assert n_header == 47
    code = infer_val.main(["--input-dir", str(paths.KIT_SAMPLE_INPUT), "--limit", "3", "--no-score",
                           "--model", str(trained["model"]), "--adapter", str(trained["adapter"]),
                           "--prompt-file", str(trained["prompt"]), "--max-new-tokens", str(n_header), "--allow-cpu",
                           "--out", str(out), "--log-file", str(tmp_path / "log.jsonl")])
    assert code == 0
    printed = capsys.readouterr().out
    assert "머리줄 임계값 적용: fall_height 0 · slip_trip 0.5" in printed
    effective = header_rule.effective_thresholds(RuntimeConfig(header_thresholds=thresholds))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    config = summary["config"]
    assert config["header_thresholds"] == thresholds and config["header_thresholds_effective"] == effective
    assert config["header_forced"] is True and "generator_notes" not in config
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["header_thresholds"] == thresholds
    post = summary["scores"]["postprocess"]
    assert post["n_override_used"] == 3 and {"n_header_used", "n_filled_from_header", "n_header_body_conflict",
                                            "n_items_dropped"} <= set(post)
    logged, = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert logged["config"]["header_thresholds"] == thresholds
    lines = {row["image_id"]: row for row in map(json.loads, (out / "output" / "submission.jsonl").read_text(encoding="utf-8").splitlines())}
    for row in map(json.loads, (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
        decided, rest = postprocess.split_header(row["text"], codes)
        assert rest == "" and row["n_new_tokens"] == n_header                    # the header and nothing else
        assert decided == {c: row["header_probs"][c] >= effective[c] for c in codes}
        assert decided["fall_height"] and not decided["other"]
        assert set(line_codes(lines[row["image_id"]])) == set(header_rule.threshold_codes(row["header_probs"], effective, 3))


def test_infer_val_without_thresholds_records_nothing_new(trained, header, tmp_path, monkeypatch):
    monkeypatch.delenv("KW_HEADER_THRESHOLDS", raising=False)
    out = tmp_path / "plain"
    assert infer_val.main(["--input-dir", str(paths.KIT_SAMPLE_INPUT), "--limit", "2", "--no-score",
                           "--model", str(trained["model"]), "--adapter", str(trained["adapter"]),
                           "--prompt-file", str(trained["prompt"]), "--max-new-tokens", "8", "--allow-cpu",
                           "--out", str(out), "--log-file", str(tmp_path / "log.jsonl")]) == 0
    config = json.loads((out / "summary.json").read_text(encoding="utf-8"))["config"]
    assert not {"header_thresholds", "header_thresholds_effective", "header_forced"} & set(config)
    assert "header_thresholds" not in json.loads((out / "run.json").read_text(encoding="utf-8"))
