"""kw.cls_v2_format (03_계획/다음학습_설계/학습입력_형식.md): shared strings and rules, plus the header boundary on the
Qwen3.8-27B tokenizer (file only).

    .venv/bin/python -m pytest tests/test_cls_v2_format.py -q
"""
import json
import os
from pathlib import Path

import pytest

from kw import cls_v2_format as f
from kw import paths
from kw.rt import header

TOK27 = Path(os.environ.get("KW_TOK27") or paths.REPO.parent / "06_코드_big" / "models" / "Qwen3.8-27B-meta" / "tokenizer.json")
GOOD = "사진 가운데에 철골 구조물 위에서 작업자 두 명이 서 있고, 가장자리에는 난간이 없으며 아래에 자재가 쌓여 있다."


def test_analysis_check():
    assert f.check_analysis(GOOD) == [] and f.check_analysis(None) == []
    assert f.check_analysis("짧다")
    assert f.check_analysis(GOOD + "\n")
    assert f.check_analysis(GOOD.replace("철골", "[철골]"))
    assert any("banned" in p for p in f.check_analysis(GOOD + " 추락 가능성이 보인다."))
    assert any("banned" in p for p in f.check_analysis("fall_height " + GOOD))


def test_boxes_and_prefix():
    assert f.format_boxes([]) == "없음"
    assert f.format_boxes([[1, 2, 3, 4], [10, 20, 300, 400]]) == "[1,2,3,4], [10,20,300,400]"
    for bad in ([0, 0, 0, 10], [0, 0, 10, 1001], [0.5, 0, 10, 10], [True, 0, 10, 10]):
        with pytest.raises(ValueError):
            f.format_box(bad)
    with pytest.raises(ValueError):
        f.format_boxes([[0, 0, 1, 1]] * 4)
    assert f.prefix_lines(GOOD, [[1, 2, 3, 4]]) == f"분석: {GOOD}\n영역: [1,2,3,4]\n"
    assert f.prefix_lines(None, []) == "분석: 없음\n영역: 없음\n"
    head = header.build_header(["other"])
    answer = f.build_cls_answer(GOOD, [], head, '{"scene_state":"hazard"}')
    assert answer.startswith("분석: ") and head in answer and answer.endswith('{"scene_state":"hazard"}')
    with pytest.raises(ValueError):
        f.build_cls_answer(GOOD, [], head.rstrip("\n"))


def test_soft_target_rule():
    assert f.soft_target(0.85, 0.99) is None and f.soft_target(0.90, 0.80) is None
    assert f.soft_target(0.86, 0.99) == pytest.approx(0.75 + 0.10 * 0.01 / 0.15)
    assert f.soft_target(1.0, 1.0) == pytest.approx(0.85)
    a = {"s1": {c: 0.0 for c in f.MAJOR_CODES} | {"other": 0.95, "slip_trip": 0.99}}
    b = {"s1": {c: 0.0 for c in f.MAJOR_CODES} | {"other": 0.90, "slip_trip": 0.99}}
    lines = f.build_soft_targets(a, b, {"s1": {"slip_trip"}}, "two teachers")
    assert lines == [{"sample_id": "s1", "targets": {"other": pytest.approx(0.75 + 0.10 * 0.05 / 0.15)}, "source": "two teachers"}]


def test_crop_and_two_look_line():
    c = f.crop_box([400, 400, 450, 450])
    assert c[2] - c[0] >= 250 and c[3] - c[1] >= 250 and 0 <= c[0] < c[2] <= 1000
    c = f.crop_box([950, 0, 1000, 40])
    assert c[2] <= 1000 and c[0] >= 0 and c[1] == 0
    assert f.two_look_line([1, 2, 3, 4]) == "두 번째 사진은 첫 사진의 [1,2,3,4] 부분을 확대한 것이다."


def test_text_pass_strings():
    assert f.text_system_sha256() == f.TEXT_SYSTEM_SHA256
    text = f.text_pass_user_text("fall_height", "제13조", "가" * 700, "")
    lines = text.split("\n")
    assert lines[0] == "위험 코드: fall_height" and lines[1].endswith("…") and len(lines[1]) <= len("관련 조문: 제13조 ") + 601
    assert lines[-1] == f.TEXT_INSTRUCTION and len(lines) == 3
    assert len(f.text_pass_user_text("other", "제1조", "본문", "요건").split("\n")) == 4
    with pytest.raises(ValueError):
        f.text_pass_user_text("confined_space", "제1조", "본문")
    ans = f.text_pass_answer("사진 왼쪽에 개구부가 있다.", "개구부에 덮개를 설치한다.")
    assert list(json.loads(ans)) == ["evidence", "prevention"] and "\n" not in ans
    for ev, pr in (("", "x"), ("가" * 241, "x"), ("x", "가" * 481), ("a\nb", "x")):
        with pytest.raises(ValueError):
            f.text_pass_answer(ev, pr)
    msgs = f.text_pass_messages("other", "제1조", "본문")
    assert msgs[0]["content"] == f.text_system_prompt() and msgs[1]["content"][0] == {"type": "image"}


@pytest.mark.skipif(not TOK27.is_file(), reason="Qwen3.8-27B 토크나이저 파일이 없습니다")
def test_header_starts_on_a_token_boundary_on_the_27b_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK27))
    steps, (y, n) = header.decision_steps(tok), header.yn_token_ids(tok)
    for analysis, boxes in ((GOOD, [[412, 230, 655, 610]]), (None, []), ("작업자가 사다리 위에 서 있고 주변에 공구가 놓여 있다.", [[1, 2, 3, 4], [5, 6, 700, 800]])):
        prefix = f.prefix_lines(analysis, boxes)
        for codes in ([], ["fall_height", "other"], list(f.MAJOR_CODES)):
            head = header.build_header(codes)
            ids = tok.encode(prefix + head + '{"scene_state"', add_special_tokens=False).ids
            start = f.header_start(tok, prefix)
            assert ids[start:start + len(tok.encode(head, add_special_tokens=False).ids)] == tok.encode(head, add_special_tokens=False).ids
            got = [ids[start + s] for s in steps]
            assert got == [y if c in codes else n for c in header.header_codes()]


def test_v2_close_prefix_cases():
    assert f.FORMAT_VERSION == "cls_v2-2" and f.PREFIX_TOKEN_CAP == 192
    assert f.close_prefix("분석: 관찰\n영역: 없음\n") == ""
    assert f.close_prefix("분석: 끝나지 않은 관찰") == "\n영역: 없음\n"
    assert f.close_prefix("분석: 관찰\n") == "영역: 없음\n"
    assert f.close_prefix("분석: 관찰\n영역: [1,2,") == "\n"
    for text in ("분석: 끝나지 않은 관찰", "분석: 관찰\n", "분석: 관찰\n영역: [1,2,"):
        closed = text + f.close_prefix(text)
        assert closed.count("\n") == 2 and closed.endswith("\n")


def test_v2_parse_boxes():
    assert f.parse_boxes("영역: 없음") == []
    assert f.parse_boxes("영역: [1,2,3,4], [10,20,300,400]") == [[1, 2, 3, 4], [10, 20, 300, 400]]
    for bad in ("영역: [1,2,", "영역: [5,5,1,1]", "영역: [1,2,3,4],[5,6,7,8]", "분석: x", "영역: [0,0,10,2000]"):
        assert f.parse_boxes(bad) == []


def test_v2_crop_pixels_and_two_look():
    assert f.crop_pixels([0, 0, 1000, 1000], 640, 480) == (0, 0, 640, 480)
    assert f.crop_pixels([333, 333, 334, 334], 100, 100) == (33, 33, 34, 34)
    assert f.crop_pixels([999, 999, 1000, 1000], 10, 10) == (9, 9, 10, 10)          # at least one pixel, inside
    assert f.two_look_crop([], 640, 480) is None
    grown, px = f.two_look_crop([[400, 400, 450, 450], [0, 0, 10, 10]], 640, 480)
    assert grown == f.crop_box([400, 400, 450, 450]) and px == f.crop_pixels(grown, 640, 480)
    text = f.two_look_user_text(grown, "사진을 보고 답한다.")
    assert text.split("\n") == [f.two_look_line(grown), "사진을 보고 답한다."]
    head = header.build_header(["other"])
    assert f.two_look_answer(head) == head and f.CROP_MAX_PIXELS == 393216
    with pytest.raises(ValueError):
        f.two_look_answer(head.rstrip("\n"))


@pytest.mark.skipif(not TOK27.is_file(), reason="Qwen3.8-27B 토크나이저 파일이 없습니다")
def test_v2_forced_close_keeps_the_header_boundary_on_the_27b_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK27))
    steps, (y, n) = header.decision_steps(tok), header.yn_token_ids(tok)
    for partial in ("분석: 사진 가운데에 철골 구조물이 있고", "분석: 작업자가 서 있다.\n", "분석: 작업자가 서 있다.\n영역: [1,2,"):
        prefix = partial + f.close_prefix(partial)
        head = header.build_header(["fall_height"])
        ids = tok.encode(prefix + head, add_special_tokens=False).ids
        start = f.header_start(tok, prefix)
        assert [ids[start + s] for s in steps] == [y if c == "fall_height" else n for c in header.header_codes()]
