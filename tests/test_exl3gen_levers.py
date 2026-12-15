"""The time levers of big/exl3gen.py (big-tiles, 12/01) on the CPU stub of exllamav3 1.6.7: scheduler arguments,
the hazards-close stop, and the system-prompt primer (prefix_prime). Off, nothing changes. On, the stopped photos'
lines are the same by construction; other photos' logits can move with the decode batches (the stub's noise depends
on the batch size, as the L4's kernel choice does), so the runner-level checks here use header logits far from every
threshold, and the GPU time arms (big/time_arms27.py) count what actually moves.

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_exl3gen_levers.py
"""
import json
import os

import pytest

import exl3_harness as H
from test_exl3gen_stub import answer, build, kit_ok, proc, robust_z, run_runner, stub  # noqa: F401 (fixtures)

LONG_PROMPT = "You rate a site photo and write one JSON object. " * 50          # about 600 pieces: two full pages
LONG_USER = " ".join(["photo"] * 200)                                             # the photo prompt runs past 768


def stop_text(pieces):
    """The text the stop keeps for a stream (as _generate builds it), or None when it never stops. The tracker is the
    file under test's (EXL3GEN_FILE, as every exl3gen test here)."""
    with H.kept_exl3gen():
        tracker = H.load_exl3gen().HazardsCloseTracker
    t, text = tracker(), ""
    for piece in pieces:
        close_at = t.feed(piece)
        if close_at is not None:
            return (text + piece)[:close_at] + "}"
        text += piece
    return None


BODY2 = '{"scene_state":"hazard","hazards":[{"code":"slip_trip","evidence":"a ] in [ text","x":[1,[2]]}],"scene_note":"n"}'


# ----------------------------------------------------------------------------------------------
# HazardsCloseTracker


@pytest.mark.parametrize("size", [1, 2, 3, 7, len(BODY2)])
def test_tracker_stops_right_after_the_hazards_array_in_any_piece_split(size):
    pieces = [BODY2[i:i + size] for i in range(0, len(BODY2), size)]
    expected = BODY2[:BODY2.index('],"scene_note"') + 1] + "}"
    assert stop_text(pieces) == expected
    assert json.loads(expected)["hazards"][0]["x"] == [1, [2]]


def test_tracker_skips_the_header_strings_escapes_and_other_keys():
    header = "fall_height: Y\nslip_trip: N\n"
    body = '{"scene_state":"\\"hazards\\":[","notes":[1,2],"hazards" : [ ] ,"scene_note":"x"}'
    assert stop_text([header, body]) == header + body[:body.index("[ ]") + 3] + "}"
    assert stop_text(['{"hazards":[]}']) == '{"hazards":[]}'                         # "]" then "}": stop
    assert stop_text(['{"scene_state":"hazard","scene_note":"x"}', '{"hazards":[]}']) is None   # closed first
    assert stop_text(['{"hazards":"none","scene_note":"x"}']) is None
    assert stop_text(['{"a":{"hazards":[1]},"b":2}']) is None                         # not at the top level
    assert stop_text(["]", '{"hazards":[]}']) == ']{"hazards":[]}'                   # before "{": skipped


def test_tracker_never_stops_where_post_processing_would_recover_more_items():
    item = '{"code":"slip_trip","evidence":"e"}'
    assert stop_text(['{"hazards":[' + item + '], ' + item + '],"scene_note":"n"}']) is None   # stray "]" between items
    assert stop_text(['{"hazards":[' + item + '],' + item + ']}']) is None
    assert stop_text(['{"hazards":[' + item + ']]}']) is None                                  # "]" then "]"
    assert stop_text(['{"hazards":[{"code":"x"]}']) is None                                    # closer does not match
    assert stop_text(['{"hazards":[' + item + "]", " ", ",", " ", '"scene_note":"n"}']) == '{"hazards":[' + item + "]}"


# ----------------------------------------------------------------------------------------------
# Scheduler arguments


def test_off_builds_the_generator_exactly_as_before(stub, tmp_path):
    root = H.write_root(tmp_path / "root")
    stub.WORLD.scripts = H.scripts(4, robust_z)
    module = H.load_exl3gen()
    gen = build(module, root)
    g = gen.generator
    assert (g.prefill_cooldown, g.shared_chunk_size, g.recurrent_checkpoint_interval) == (4, 1024, 2048)
    assert module.STATS["scheduler"]["set"] == {} and gen.prime_ids is None and not gen.hazards_stop
    outs = answer(gen, H.write_photos(tmp_path / "p", 4))
    assert all(o.error == "" for o in outs)
    call = module.STATS["calls"][-1]
    assert call["cached_pages_sum"] == 0 and call["jobs_with_cached_pages"] == 0
    assert "prefix_prime" not in module.STATS and module.STATS["hazards_close_stop"] == {"on": False, "stops": 0}


def test_levers_reach_the_engine_from_the_file_and_the_environment(stub, tmp_path):
    root = H.write_root(tmp_path / "root", exl3={"prefill_cooldown": 1, "shared_chunk_size": 2048})
    os.environ["KW_EXL3_PREFILL_COOLDOWN"] = "0"
    os.environ["KW_EXL3_RECURRENT_CHECKPOINT_INTERVAL"] = "512"
    module = H.load_exl3gen()
    g = build(module, root).generator
    assert (g.prefill_cooldown, g.shared_chunk_size, g.recurrent_checkpoint_interval) == (0, 2048, 512)
    assert module.STATS["scheduler"]["set"] == {"prefill_cooldown": 0, "shared_chunk_size": 2048,
                                               "recurrent_checkpoint_interval": 512}


def test_values_the_engine_would_refuse_are_dropped_with_a_note(stub, tmp_path):
    for shared in (1000, 4096):
        root = H.write_root(tmp_path / f"root{shared}", exl3={"shared_chunk_size": shared,
                                                             "recurrent_checkpoint_interval": 300, "prefill_cooldown": "x"})
        module = H.load_exl3gen()
        gen = build(module, root)
        g = gen.generator
        assert (g.prefill_cooldown, g.shared_chunk_size, g.recurrent_checkpoint_interval) == (4, 1024, 2048)
        notes = " ".join(module.STATS["notes"])
        assert f"shared_chunk_size {shared}" in notes and "recurrent_checkpoint_interval 300" in notes
        assert "prefill_cooldown" in notes


# ----------------------------------------------------------------------------------------------
# Hazards-close stop


def hazard_z(i):
    """Photos 0, 3, 6, ...: no code; the others: slip_trip (index 1) far above its threshold, the rest far below."""
    return [-3.0] * 8 if i % 3 == 0 else [-3.0, 2.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0]


def test_hazard_photos_stop_at_the_hazards_close_and_others_run_to_the_end(stub, tmp_path):
    stub.WORLD.scripts = {i: stub.Script(hazard_z(i), H.EMPTY_BODY if i % 3 == 0 else H.BODY) for i in range(9)}
    root = H.write_root(tmp_path / "root", exl3={"hazards_close_stop": True})
    module = H.load_exl3gen()
    gen = build(module, root)
    outs = answer(gen, H.write_photos(tmp_path / "p", 9))
    for i, out in enumerate(outs):
        assert out.error == "" and not out.hit_cap
        if i % 3 == 0:
            assert out.text.endswith(H.EMPTY_BODY)
        else:
            assert out.text.endswith(H.BODY[:H.BODY.index(',"scene_note"')] + "}"), out.text
            json.loads(out.text[out.text.index("{"):])
    assert module.STATS["hazards_close_stop"] == {"on": True, "stops": 6}
    assert module.STATS["calls"][-1]["stop_reasons"].get("hazards") == 6
    assert gen.generator.calls["cancel"] == 9                 # 6 hazards stops + 3 JSON closes: the engine jobs end
    stopped = module.STATS["calls"][-1]["iterations"]
    module = H.load_exl3gen()
    gen = build(module, H.write_root(tmp_path / "off"))
    answer(gen, H.write_photos(tmp_path / "p", 9))
    assert module.STATS["calls"][-1]["iterations"] > stopped


@pytest.mark.parametrize("body", [H.BODY, '{"scene_state":"hazard","hazards":[],"scene_note":"work area."}'])
def test_hazards_stop_with_pieces_that_run_past_the_bracket(stub, tmp_path, body):
    """The 27B tokenizer merges closing punctuation (`}],`, `],"`): the stop cuts inside a piece or keeps one back."""
    stub.WORLD.scripts = {i: stub.Script(hazard_z(1), body) for i in range(4)}
    root = H.write_root(tmp_path / "root", exl3={"hazards_close_stop": True}, extra_texts=[body],
                        pattern=stub.PATTERN_MERGED)
    module = H.load_exl3gen()
    outs = answer(build(module, root), H.write_photos(tmp_path / "p", 4))
    cut = body[:body.index(',"scene_note"')] + "}"
    for out in outs:
        assert out.text.endswith(cut), out.text
        json.loads(out.text[out.text.index("{"):])
    assert module.STATS["hazards_close_stop"]["stops"] == 4


def test_warm_up_still_runs_every_job_to_the_cap(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(3, robust_z)
    module = H.load_exl3gen()
    gen = build(module, H.write_root(tmp_path / "root", exl3={"warm_no_stop": True}))
    outs = answer(gen, H.write_photos(tmp_path / "p", 3), max_new_tokens=120)
    assert [o.n_new_tokens for o in outs] == [120, 120, 120]
    assert module.STATS["calls"][-1]["stop_reasons"] == {"max_new_tokens": 3}


def test_hazards_stop_is_off_without_forced_decisions_and_in_warm_up(stub, tmp_path):
    root = H.write_root(tmp_path / "root", exl3={"hazards_close_stop": True, "warm_no_stop": True})
    module = H.load_exl3gen()
    assert not build(module, root).hazards_stop
    root2 = H.write_root(tmp_path / "root2", exl3={"hazards_close_stop": True}, kw={"header_thresholds": {}})
    module = H.load_exl3gen()
    assert not build(module, root2).hazards_stop


def test_runner_lines_are_the_same_with_the_hazards_stop(stub, proc, tmp_path, monkeypatch):
    stub.WORLD.scripts = {i: stub.Script(hazard_z(i), H.EMPTY_BODY if i % 3 == 0 else H.BODY) for i in range(30)}
    H.write_input(tmp_path / "in", 30)
    proc.start(1)
    _, off = run_runner(None, H.write_root(tmp_path / "r0"), tmp_path / "in", tmp_path / "out0", monkeypatch)
    proc.start(1)
    _, on = run_runner(None, H.write_root(tmp_path / "r1", exl3={"hazards_close_stop": True}), tmp_path / "in",
                       tmp_path / "out1", monkeypatch)
    assert kit_ok(tmp_path / "in", tmp_path / "out1")[0]
    assert on == off


# ----------------------------------------------------------------------------------------------
# System-prompt primer


def primed_root(path, **exl3):
    root = H.write_root(path, exl3=exl3, kw={"user_text": LONG_USER}, extra_texts=[LONG_PROMPT, LONG_USER])
    (root / "system_prompt.txt").write_text(LONG_PROMPT, encoding="utf-8")
    return root


@pytest.mark.parametrize("interval", [None, 512, 768])
def test_primer_stashes_the_head_and_every_photo_takes_it(stub, tmp_path, interval):
    """At any checkpoint interval: the split's stash at the head's page boundary is unconditional (job.py:1658-1659)."""
    stub.WORLD.scripts = H.scripts(6, robust_z)
    extra = {} if interval is None else {"recurrent_checkpoint_interval": interval}
    root = primed_root(tmp_path / "root", prefix_prime=True, **extra)
    module = H.load_exl3gen()
    gen = build(module, root)
    info = module.STATS["prefix_prime"]
    assert info["on"] and info["boundary"] == 512 and info["head_tokens"] > 512
    photos = H.write_photos(tmp_path / "p", 6)
    outs = answer(gen, photos[:3])
    outs += answer(gen, photos[3:])
    assert all(o.error == "" and o.header_probs is not None for o in outs)
    assert info["primes"] == 2 and info["failed"] == 0 and info["head_mismatch"] == 0
    assert info["primer_cached_pages"] == [0, 2]            # the second call's primer finds its own stash
    for call in module.STATS["calls"]:
        assert call["jobs_with_cached_pages"] == 3 and call["cached_pages_sum"] == 3 * 2
        assert call["cached_tokens_sum"] == 0               # partial-page matches only: never on a recurrent model
    assert module.STATS["page_metrics"]["alloc_cached_pages"] == 2 * 6 + 2


def test_without_the_primer_no_photo_shares_the_head(stub, tmp_path):
    stub.WORLD.scripts = H.scripts(4, robust_z)
    module = H.load_exl3gen()
    gen = build(module, primed_root(tmp_path / "root"))
    answer(gen, H.write_photos(tmp_path / "p", 4))
    assert module.STATS["calls"][-1]["cached_pages_sum"] == 0      # each job stashes at 768, past its photo


def test_primer_is_off_without_a_full_page_and_counts_a_head_that_differs(stub, tmp_path):
    module = H.load_exl3gen()
    gen = build(module, H.write_root(tmp_path / "short", exl3={"prefix_prime": True}))
    assert gen.prime_ids is None and "no full page" in " ".join(module.STATS["notes"])
    stub.WORLD.scripts = H.scripts(3, robust_z)
    module = H.load_exl3gen()
    gen = build(module, primed_root(tmp_path / "root", prefix_prime=True))
    gen.prompt_head = "<|im_start|>system\nphoto" + gen.prompt_head[len("<|im_start|>system\n"):]   # photos differ
    answer(gen, H.write_photos(tmp_path / "p", 3))
    assert module.STATS["prefix_prime"]["head_mismatch"] == 3
    assert module.STATS["calls"][-1]["jobs_with_cached_pages"] == 0


def test_a_failing_primer_costs_only_its_time(stub, tmp_path, monkeypatch):
    stub.WORLD.scripts = H.scripts(3, robust_z)
    module = H.load_exl3gen()
    gen = build(module, primed_root(tmp_path / "root", prefix_prime=True))
    real = gen.generator.enqueue

    def enqueue(job):
        if getattr(job, "identifier", None) == "kw_prefix_prime":
            raise RuntimeError("primer refused")
        return real(job)

    monkeypatch.setattr(gen.generator, "enqueue", enqueue)
    outs = answer(gen, H.write_photos(tmp_path / "p", 3))
    assert all(o.error == "" for o in outs)
    assert module.STATS["prefix_prime"]["failed"] == 1 and module.STATS["calls"][-1]["cached_pages_sum"] == 0


def test_runner_lines_are_the_same_with_every_lever_and_one_batch(stub, proc, tmp_path, monkeypatch):
    """Arm (d) of the time study against arm (a): cooldown 0, shared 2048, primer, hazards stop, batch 60."""
    stub.WORLD.scripts = {i: stub.Script(hazard_z(i), H.EMPTY_BODY if i % 3 == 0 else H.BODY) for i in range(60)}
    H.write_input(tmp_path / "in", 60)
    proc.start(1)
    _, base = run_runner(None, primed_root(tmp_path / "ra"), tmp_path / "in", tmp_path / "oa", monkeypatch)
    proc.start(1)
    root = primed_root(tmp_path / "rd", prefill_cooldown=0, shared_chunk_size=2048, prefix_prime=True,
                       hazards_close_stop=True)
    cfg = json.loads((root / "kw_config.json").read_text())
    cfg["batch_size"] = 60
    (root / "kw_config.json").write_text(json.dumps(cfg))
    report, levers = run_runner(None, root, tmp_path / "in", tmp_path / "od", monkeypatch)
    assert report["n_calls"] == 1 and kit_ok(tmp_path / "in", tmp_path / "od")[0]
    assert levers == base


# ----------------------------------------------------------------------------------------------
# The settings bundle as big/assemble27.py ships it (12/02)


def test_assembled_settings_bundle_writes_the_same_lines(stub, proc, tmp_path, monkeypatch):
    from big import assemble27
    batch, exl3 = assemble27.bundle_values(True)
    assert (batch, exl3) == (200, {"hazards_close_stop": True, "prefill_cooldown": 1})
    assert assemble27.bundle_values(False) == (50, {})
    with H.kept_exl3gen():
        defaults = H.load_exl3gen().DEFAULTS
    assert all(k in defaults and type(v) is type(defaults[k]) for k, v in exl3.items())
    stub.WORLD.scripts = {i: stub.Script(hazard_z(i), H.EMPTY_BODY if i % 3 == 0 else H.BODY) for i in range(60)}
    H.write_input(tmp_path / "in", 60)
    proc.start(1)
    report0, plain = run_runner(None, H.write_root(tmp_path / "r0"), tmp_path / "in", tmp_path / "o0", monkeypatch)
    proc.start(1)
    report1, bundled = run_runner(None, H.write_root(tmp_path / "r1", exl3=exl3, kw={"batch_size": batch}),
                                  tmp_path / "in", tmp_path / "o1", monkeypatch)
    assert report0["n_calls"] == 2 and report1["n_calls"] == 1 and bundled == plain
