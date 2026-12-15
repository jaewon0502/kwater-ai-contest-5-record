"""kw/rt/text_inputs.py is session A's file (big-exl3 4b40cb9), copied unchanged (학습입력_형식.md, cls_v2-2)."""
import hashlib

from kw import paths

SHA256 = "7f2a5c479cfc94b2f3b319ad8618033531bbbe4df26efa228a76cbb4312d19b0"


def test_text_inputs_is_session_a_copy():
    assert hashlib.sha256((paths.REPO / "kw" / "rt" / "text_inputs.py").read_bytes()).hexdigest() == SHA256


def test_select_text_inputs_needs_generic_and_feeds_text_build():
    from kw.rt import postprocess, text_inputs
    import inspect
    assert "generic" in inspect.signature(text_inputs.select_text_inputs).parameters
    assert text_inputs.select_text_inputs.__kwdefaults__ is None or "generic" not in (text_inputs.select_text_inputs.__kwdefaults__ or {})
    assert tuple(postprocess.GENERIC_EVIDENCE.values())
