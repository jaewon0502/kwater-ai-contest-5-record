"""big/exl3gen.py analysis_tokens (A-4 나, format cls_v2-2) on the CPU stub: off is exactly as before, on reads the
header after the prefix lines and keeps them out of the output. No GPU, no weights, no provided photo."""
import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest

import exl3_harness as H
from kw.rt import header as kh
from test_exl3gen_stub import answer, build, expected_text, proc, robust_z, stub  # noqa: F401  (fixtures)

REPO = Path(__file__).resolve().parents[1]
FORMAT_FILE = REPO / "kw" / "cls_v2_format.py"
FORMAT_SHA256 = "1dc435b6414af896"        # next-train 56b46d7 kw/cls_v2_format.py, cls_v2-2 (first 16 hex)
BEFORE_A4 = "9b52ab3"                     # the runner before analysis_tokens existed
LINE_A = "분석: 작업자 두 명이 비계 위에 서 있고 바닥에 자재가 놓여 있다\n"
PREFIX_BOXES = LINE_A + "영역: [100,200,300,400], [500,500,600,700]\n"
PREFIX_NONE = LINE_A + "영역: 없음\n"
LONG_REGION = "분석: 짧음\n영역: " + ", ".join(f"[{i},{i},{i + 1},{i + 1}]" for i in range(60)) + "\n"
SHORT_FIRST = "분석: 짧음\n"
LONG_OTHER = SHORT_FIRST + "다른 " * 60 + "줄\n"
BRACES = "분석: " + "가 " * 60 + "{가} 끝\n영역: 없음\n"
EXTRA = (PREFIX_BOXES, PREFIX_NONE, "\n영역: 없음\n", "foo\nbar\n", LONG_REGION, LONG_OTHER, BRACES,
         SHORT_FIRST + "영역: [1,2,3,4]\n")


def fmt():
    assert hashlib.sha256(FORMAT_FILE.read_bytes()).hexdigest().startswith(FORMAT_SHA256)
    spec = importlib.util.spec_from_file_location("cls_v2_format", FORMAT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(proc, tmp_path, seed, prefix_of, analysis, n=8, path=None, name="root", max_new=600):
    module = proc.start(seed, path=path)
    proc.engine.WORLD.scripts = H.scripts(n, robust_z, prefix_of=prefix_of)
    exl3 = {"analysis_tokens": analysis} if analysis else {}
    root = H.write_root(tmp_path / f"{name}{seed}", exl3=exl3, extra_texts=EXTRA)
    gen = build(module, root)
    items = H.write_photos(tmp_path / f"photos{name}{seed}", n)
    return gen, items, answer(gen, items, max_new_tokens=max_new), module


def token_count(proc, tmp_path, text):
    """Tokens of `text` in the stub vocabulary (a throwaway process)."""
    module = proc.start(99)
    gen = build(module, H.write_root(tmp_path / "measure", exl3={"analysis_tokens": 64}, extra_texts=EXTRA))
    return len(gen._encode_text(text))


def test_off_is_byte_identical_to_the_runner_before_a4(proc, tmp_path):
    """analysis_tokens 0 (the default): every output the same as big/exl3gen.py before A-4, same process seed."""
    old = tmp_path / "exl3gen_before.py"
    old.write_text(subprocess.run(["git", "show", f"{BEFORE_A4}:big/exl3gen.py"], cwd=REPO, capture_output=True,
                                  text=True, check=True).stdout, encoding="utf-8")
    old_gen, _, before, old_mod = run(proc, tmp_path, 5, None, 0, n=20, path=old, name="old")
    old_cache = old_mod.STATS["cache_tokens"]
    new_gen, _, after, mod = run(proc, tmp_path, 5, None, 0, n=20, name="new")
    assert H.outs_digest(before) == H.outs_digest(after)
    assert old_gen.last_stats["max_new_tokens"] == new_gen.last_stats["max_new_tokens"] == 600
    assert mod.STATS["cache_tokens"] == old_cache                  # the stub ignores the cache size: compare it here
    assert "analysis" not in mod.STATS and new_gen.analysis_tail_max == 0 and new_gen.prefix_by_id == {}


def test_on_reads_the_header_after_the_two_lines_and_strips_them(proc, tmp_path):
    _, _, plain, _ = run(proc, tmp_path, 7, None, 0, name="plain")
    gen, items, outs, mod = run(proc, tmp_path, 7, lambda i: PREFIX_BOXES if i % 2 else PREFIX_NONE, 64, name="ana")
    for out, ref in zip(outs, plain):
        assert out.error == "" and out.header_probs is not None
        assert out.text == expected_text(out)                          # the two lines never reach the runner
        assert out.header_probs == pytest.approx(ref.header_probs, abs=0.02)   # same scripted logits, shifted by t0
    for i, (image_id, _) in enumerate(items):
        info = gen.prefix_by_id[image_id]
        assert info["state"] == "ok" and info["analysis"] == LINE_A[len("분석: "):-1]
        assert info["boxes"] == ([[100, 200, 300, 400], [500, 500, 600, 700]] if i % 2 else [])
    a = mod.STATS["analysis"]
    assert a["photos"] == 8 and a["ok"] == 8 and a["with_boxes"] == 4 and a["cap_tokens"] == 64
    assert gen.last_stats["max_new_tokens"] == 600 + 64 + a["tail_tokens_max"] and a["tail_tokens_max"] > 0
    assert gen.last_stats["stop_reasons"] == {"json": 8}


def test_overflow_before_the_region_line_forces_it_and_still_reads_the_header(proc, tmp_path):
    """No newline within the cap: close_prefix gives "\\n영역: 없음\\n", then the header."""
    gen, items, outs, mod = run(proc, tmp_path, 3, lambda i: LINE_A, 6, n=4, name="over")
    for out, (image_id, _) in zip(outs, items):
        assert out.header_probs is not None
        decided, _ = kh.parse_header(out.text)
        assert decided is not None and out.text.startswith(kh.header_codes(None)[0])
        info = gen.prefix_by_id[image_id]
        assert info["state"] == "overflow" and info["boxes"] == [] and LINE_A[4:].startswith(info["analysis"])
        assert info["tokens"] >= 6
    assert mod.STATS["analysis"]["overflow"] == 4


def test_overflow_inside_the_region_line_closes_it_and_reads_no_box(proc, tmp_path):
    """Cut inside "영역: [..], [.." (complete boxes already written): close_prefix gives "\\n" and the boxes are none."""
    gen, items, outs, mod = run(proc, tmp_path, 8, lambda i: LONG_REGION, 24, n=3, name="region")
    for out, (image_id, _) in zip(outs, items):
        assert out.header_probs is not None and out.text.startswith(kh.header_codes(None)[0])
        info = gen.prefix_by_id[image_id]
        assert (info["state"], info["boxes"], info["analysis"]) == ("overflow", [], "짧음")
    assert mod.STATS["analysis"]["overflow"] == 3


def test_two_lines_that_are_not_the_format_are_malformed_but_the_header_is_read(proc, tmp_path):
    gen, items, outs, mod = run(proc, tmp_path, 4, lambda i: "foo\nbar\n", 64, n=4, name="bad")
    for out, (image_id, _) in zip(outs, items):
        assert out.text == expected_text(out)
        info = gen.prefix_by_id[image_id]
        assert (info["analysis"], info["boxes"], info["state"]) == (None, [], "malformed")
    assert mod.STATS["analysis"]["malformed"] == 4


def test_an_end_of_turn_token_in_the_prefix_is_dropped_and_the_lines_closed(proc, tmp_path):
    """As kw/infer_cls_v2.py: the lines end before <|im_end|>, close_prefix's text is forced, then the header."""
    gen, items, outs, mod = run(proc, tmp_path, 6, lambda i: "분석: 작업자<|im_end|>\n영역: 없음\n", 64, n=2, name="stop")
    for out, (image_id, _) in zip(outs, items):
        assert out.error == "" and out.header_probs is not None and out.text.startswith(kh.header_codes(None)[0])
        assert "<|im_end|>" not in out.text
        info = gen.prefix_by_id[image_id]
        assert (info["state"], info["boxes"], info["analysis"]) == ("stopped", [], "작업자")
    assert mod.STATS["analysis"]["stopped"] == 2


def test_special_tokens_in_the_prefix_are_kept_as_text_like_the_validator(proc, tmp_path):
    """kw/infer_cls_v2.py decodes the prefix with special tokens as text; the stored analysis does the same."""
    gen, items, outs, _ = run(proc, tmp_path, 14, lambda i: "분석: <|im_start|>작업자\n영역: 없음\n", 64, n=2, name="special")
    for out, (image_id, _) in zip(outs, items):
        assert out.text == expected_text(out)
        assert gen.prefix_by_id[image_id]["analysis"] == "<|im_start|>작업자"


def test_overflow_right_after_the_analysis_line_forces_the_region_line(proc, tmp_path):
    """Cap at the analysis newline: close_prefix gives "영역: 없음\n"."""
    cap = token_count(proc, tmp_path, SHORT_FIRST)
    gen, items, outs, _ = run(proc, tmp_path, 10, lambda i: SHORT_FIRST + "영역: [1,2,3,4]\n", cap, n=3, name="after")
    for out, (image_id, _) in zip(outs, items):
        assert out.header_probs is not None and out.text.startswith(kh.header_codes(None)[0])
        assert (gen.prefix_by_id[image_id]["state"], gen.prefix_by_id[image_id]["boxes"]) == ("overflow", [])


def test_overflow_in_a_second_line_that_is_not_the_region_line(proc, tmp_path):
    """close_prefix gives "\n영역: 없음\n": three lines before the header, all of them cut from the text."""
    gen, items, outs, _ = run(proc, tmp_path, 11, lambda i: LONG_OTHER, 20, n=3, name="other")
    for out, (image_id, _) in zip(outs, items):
        assert out.header_probs is not None and out.text.startswith(kh.header_codes(None)[0])
        info = gen.prefix_by_id[image_id]
        assert (info["state"], info["boxes"], info["analysis"]) == ("overflow", [], "짧음")


def test_braces_in_the_analysis_do_not_close_the_answer(proc, tmp_path):
    """The JSON-close watch starts after the header, not at token 47 of the answer."""
    gen, items, outs, _ = run(proc, tmp_path, 12, lambda i: BRACES, 192, n=3, name="braces")
    for out in outs:
        assert out.text == expected_text(out)
    assert gen.last_stats["stop_reasons"] == {"json": 3}


def test_a_lower_call_cap_counts_from_the_header_as_without_a_prefix(proc, tmp_path):
    _, _, plain, _ = run(proc, tmp_path, 13, None, 0, n=4, name="capoff", max_new=60)
    gen, _, outs, _ = run(proc, tmp_path, 13, lambda i: PREFIX_BOXES, 64, n=4, name="capon", max_new=60)
    assert all(o.hit_cap and o.n_new_tokens == 60 for o in plain)
    assert [(o.text, o.n_new_tokens, o.hit_cap) for o in outs] == [(o.text, o.n_new_tokens, o.hit_cap) for o in plain]
    assert gen.last_stats["stop_reasons"] == {"max_new_tokens": 4}            # the engine's own end, as without a prefix


def test_a_call_that_times_out_in_the_prefix_gives_no_header_and_a_note(stub, tmp_path, monkeypatch):
    engine = stub
    engine.WORLD.scripts = H.scripts(6, robust_z, prefix_of=lambda i: LONG_REGION)
    engine.WORLD.clock, engine.WORLD.dt = engine.FakeClock(), 1.0
    root = H.write_root(tmp_path / "root", exl3={"analysis_tokens": 192}, extra_texts=EXTRA)
    items = H.write_photos(tmp_path / "photos", 6)
    module = H.load_exl3gen()
    gen = build(module, root)
    monkeypatch.setattr(module, "time", engine.WORLD.clock)
    outs = answer(gen, items, max_time=20.0)
    assert gen.last_stats["timed_out"]
    for out, (image_id, _) in zip(outs, items):
        assert out.hit_cap and out.text == "" and out.n_new_tokens == 0 and out.header_probs is None
        assert gen.prefix_by_id[image_id]["state"] == "no_header"
    assert any("is the adapter cls_v2?" in n for n in gen.notes)


CORPUS = ["", "분석: 없음", "분석: 없음\n", "분석: 없음\n영", "분석: 없음\n영역:", "분석: 없음\n영역: ", "분석: a\n영역: [1,2",
          "분석: a\n영역: [1,2,3,4]", "분석: a\n영역: [1,2,3,4]\n", "분석: a\nfoo", "a\nb\nc", "a\n\n", "\n\n", "\n",
          "분석: a\n영역: 없음\n분", "분석: a\r\n영역: 없음\r\n"]
LINES = ["영역: 없음", "영역: 없음 ", "영역:  없음", "영역: [1,2,3,4]", "영역: [1,2,3,4], [5,6,7,8]", "영역: [1,2,3,4],[5,6,7,8]",
         "영역: [1,2,3,4], [5,6,7,8], [0,0,1000,1000]", "영역: [1,2,3,4], [1,2,3,5], [1,2,3,6], [1,2,3,7]",
         "영역: [3,2,1,4]", "영역: [1,2,3,1001]", "영역: [0,0,1000,1000] ", "영역: [01,2,3,4]", "영역: [1, 2, 3, 4]",
         "영역: [١,2,3,4]", "영역: [1,2,3,4]\r", "영역:[1,2,3,4]", "boxes: none", "영역: [1,2,3,4], 없음", "영역: "]


def test_the_mirrored_functions_answer_as_the_format_file():
    f = fmt()
    with H.kept_exl3gen():
        m = H.load_exl3gen()
    assert (m.ANALYSIS_PREFIX, m.BOXES_PREFIX, m.NONE_TEXT, m.MAX_BOXES, m.PREFIX_TOKEN_CAP) == \
        (f.ANALYSIS_PREFIX, f.BOXES_PREFIX, f.NONE_TEXT, f.MAX_BOXES, f.PREFIX_TOKEN_CAP)
    for text in CORPUS:
        assert m.close_prefix(text) == f.close_prefix(text), repr(text)
        assert m.prefix_complete(text) == (f.close_prefix(text) == ""), repr(text)
    for line in LINES:
        assert m.parse_boxes(line) == f.parse_boxes(line), repr(line)
    for boxes in ([], [[1, 2, 3, 4]], [[0, 0, 1000, 1000], [10, 20, 30, 40], [5, 5, 6, 6]]):
        prefix = f.prefix_lines("작업자가 사다리 옆에 서 있고 주변에 공구가 있다", boxes)
        assert m.read_prefix(prefix, False) == {"analysis": "작업자가 사다리 옆에 서 있고 주변에 공구가 있다",
                                                "boxes": boxes, "state": "ok"}
    assert m.read_prefix(f.prefix_lines(None, []), False) == {"analysis": "", "boxes": [], "state": "ok"}
    assert m.read_prefix("분석: a\n영역: [1,2,3,4]\n", "overflow") == {"analysis": "a", "boxes": [], "state": "overflow"}
    assert m.read_prefix("분석: 작업\ufffd\n영역: 없음\n", "stopped")["analysis"] == "작업"
    assert m.read_prefix("분석: a\n영역: 없음\n분석\n", False)["state"] == "malformed"
