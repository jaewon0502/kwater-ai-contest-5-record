"""big/adapter_switch27.py: the CPU parts (input list, batching, comparison); the run itself needs an L4."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import adapter_switch27 as sw  # noqa: E402


def test_items_follow_the_manifest(tmp_path):
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps({"image_id": f"{i:02d}"}) + "\n" for i in range(5)))
    items = sw.items_from(tmp_path, 3)
    assert [i for i, _ in items] == ["00", "01", "02"] and items[0][1] == tmp_path / "images" / "00.jpg"


def test_run_pass_batches_like_the_runner():
    calls = []

    class Gen:
        def plan_batches(self, items, size):
            return [items[i:i + size] for i in range(0, len(items), size)]

        def generate(self, batch, max_new, max_time):
            calls.append(len(batch))
            return [SimpleNamespace(text=f"t{i}", header_probs={"a": 0.5}, error=None) for i, _ in batch]
    items = [(f"{i}", None) for i in range(120)]
    outs = sw.run_pass(Gen(), items, 600, 50)
    assert calls == [50, 50, 20] and len(outs) == 120


def test_compare_counts_differences(tmp_path):
    rows = [{"image_id": "a", "text": "x", "header_probs": {"c": 0.1}, "error": None},
            {"image_id": "b", "text": "y", "header_probs": {"c": 0.2}, "error": None}]
    for name, rr in (("f1", rows), ("f2", rows), ("sw0", [rows[0], {**rows[1], "text": "z"}])):
        (tmp_path / name).mkdir()
        sw.write_rows(tmp_path / name / "y.jsonl", rr)
    res = sw.compare([str(tmp_path / n / "y.jsonl") for n in ("f1", "f2", "sw0")])
    assert res["f1~f2"] == {"bytes_identical": True, "same_photos": True, "text_differs": 0, "header_probs_differ": 0}
    assert res["f1~sw0"]["bytes_identical"] is False and res["f1~sw0"]["text_differs"] == 1


def test_switch_reset_levels(monkeypatch):
    import types
    calls = []
    fake_lora_mod = types.ModuleType("exllamav3.model.lora")

    class LoRA:
        @staticmethod
        def from_directory(model, path, lora_scaling=1.0):
            calls.append(("load", path))
            return SimpleNamespace(unload=lambda: calls.append("unload"))
    fake_lora_mod.LoRA = LoRA
    monkeypatch.setitem(sys.modules, "exllamav3", types.ModuleType("exllamav3"))
    monkeypatch.setitem(sys.modules, "exllamav3.model", types.ModuleType("exllamav3.model"))
    monkeypatch.setitem(sys.modules, "exllamav3.model.lora", fake_lora_mod)

    class RC(dict):
        def prune_stranded(self):
            n = len(self)
            self.clear()
            return n
    for reset, expect_after in ((0, 2), (1, 2), (2, 0)):
        calls.clear()
        gen = SimpleNamespace(lora=SimpleNamespace(unload=lambda: calls.append("unload")), model=None,
                              settings={"lora_scaling": 1.0},
                              generator=SimpleNamespace(pagetable=SimpleNamespace(reset_page_table=lambda: calls.append("reset")),
                                                        recurrent_cache=RC(a=1, b=2)))
        _, info = sw.switch_adapter(gen, "Y", reset)
        assert info["recurrent_before"] == 2 and info["recurrent_after"] == expect_after
        assert ("reset" in calls) == (reset >= 1) and calls[0] == "unload" and calls[-1] == ("load", "Y")


def test_token_counts():
    calls = [{"n": 50, "prompt_tokens_mean": 900.0, "new_tokens": 2350, "seconds": 116.5},
             {"n": 10, "prompt_tokens_mean": 960.0, "new_tokens": 470, "seconds": 30.0}]
    got = sw.token_counts(calls)
    assert got["photos"] == 60 and got["prompt_tokens_mean"] == 910.0 and got["new_tokens"] == 2820 and got["seconds"] == 146.5
