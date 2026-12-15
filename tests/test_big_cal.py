"""big/make_cal27.py on synthetic rows (CPU): the -cd file layout ExLlamaV3 1.6.7 reads, fold exclusion, the runtime
prompt text, and a manifest without label text."""
import argparse
import json
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from safetensors.numpy import load_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from big import make_cal27 as mc  # noqa: E402

REAL_TOKENIZER = ROOT / "dist" / "zip27" / "submission" / "model" / "tokenizer.json"
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<think>", "</think>"]


class FakeTok:
    """Specials are one id each (1..6), every other character is 100 + its code point mod 900."""

    kind = "fake"
    limit = 1000

    def encode(self, text):
        out, i = [], 0
        while i < len(text):
            for n, s in enumerate(SPECIAL, 1):
                if text.startswith(s, i):
                    out.append(n)
                    i += len(s)
                    break
            else:
                out.append(100 + ord(text[i]) % 900)
                i += 1
        return out

    def general_rows(self, rows, cols):
        return [[7] * cols for _ in range(rows)]


def make_data(tmp_path, n=12):
    rows = [{"sample_id": f"s{i}", "user_text": mc.USER_TEXT, "target": f"SECRET-ANSWER-{i} " + "x" * (5 * i)}
            for i in range(n)]
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"n_folds": 3, "seed": 42, "version": 1, "fold_of": {r["sample_id"]: i % 3 for i, r in enumerate(rows)}}))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("  시스템 프롬프트\n", encoding="utf-8")
    return train, folds, prompt


def args_for(tmp_path, train, folds, prompt, **kw):
    a = dict(model_dir=tmp_path, tokenizer="hf", tokenizer_json=None, train_file=train, folds_file=folds, holdout="0",
             prompt_file=prompt, user_text=None, rows_ours=4, rows_general=3, cols=256, seed=42, no_vision_marks=False,
             out=tmp_path / "cal.safetensors", manifest=tmp_path / "cal.json")
    a.update(kw)
    return argparse.Namespace(**a)


def test_rows_are_the_runtime_prompt_plus_answer_and_leave_the_fold_out(tmp_path):
    train, folds, prompt = make_data(tmp_path)
    tok = FakeTok()
    ids, lengths, man = mc.build(args_for(tmp_path, train, folds, prompt), tok)
    assert ids.shape == (7, 256) and ids.dtype == np.int64 and lengths.shape == (7,)
    assert man["rows_ours"] == 4 and man["rows_general"] == 3 and man["training_side_rows"] == 8
    prefix = tok.encode(mc.runtime_prefix("시스템 프롬프트", mc.USER_TEXT))
    ours = [ids[i, :lengths[i]].tolist() for i in range(7) if ids[i, 0] != 7]
    assert len(ours) == 4 and all(r[:len(prefix)] == prefix for r in ours)
    assert all(r[-2:] == tok.encode("<|im_end|>\n") for r in ours)
    assert all((ids[i, lengths[i]:] == 0).all() for i in range(7))
    texts = {"".join(chr(t - 100) if t >= 100 else "" for t in r[len(prefix):]) for r in ours}
    held = {f"SECRET-ANSWER-{i}" for i in range(0, 12, 3)}                 # fold 0 = s0, s3, s6, s9
    assert not any(h + " " in t for t in texts for h in held)


def test_runtime_prefix_matches_exl3gen_source():
    src = (ROOT / "big" / "exl3gen.py").read_text(encoding="utf-8")
    assert 'self.prompt_head = f"<|im_start|>system\\n{system_prompt}<|im_end|>\\n<|im_start|>user\\n"' in src
    assert 'self.prompt_tail = f"{user_text}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"' in src
    assert re.search(r"system_prompt = _under\(root, cfg\.prompt_file\)\.read_text\(encoding=\"utf-8\"\)\.strip\(\)", src)
    assert mc.runtime_prefix(" P \n", "U") == ("<|im_start|>system\nP<|im_end|>\n<|im_start|>user\n"
                                              "<|vision_start|><|vision_end|>U<|im_end|>\n<|im_start|>assistant\n"
                                              "<think>\n\n</think>\n\n")
    assert "<|vision_start|>" not in mc.runtime_prefix("P", "U", vision_marks=False)


def test_main_writes_the_cd_file_and_a_manifest_without_label_text(tmp_path, monkeypatch):
    train, folds, prompt = make_data(tmp_path)
    monkeypatch.setattr(mc, "HFTokenizer", lambda path: FakeTok())
    out, man = tmp_path / "c.safetensors", tmp_path / "c.json"
    assert mc.main(["--model-dir", str(tmp_path), "--tokenizer", "hf", "--train-file", str(train), "--folds-file",
                    str(folds), "--holdout", "1", "--prompt-file", str(prompt), "--rows-ours", "5", "--rows-general",
                    "2", "--cols", "128", "--out", str(out), "--manifest", str(man)]) == 0
    data = load_file(str(out))
    assert set(data) == {"input_ids", "lengths"} and data["input_ids"].shape == (7, 128)
    assert (data["lengths"] >= 1).all() and (data["lengths"] <= 128).all()
    text = man.read_text(encoding="utf-8")
    assert "SECRET" not in text and "시스템" not in text and '"s1"' not in text
    m = json.loads(text)
    assert m["out_sha256"] == mc.sha256_file(out) and m["holdout"] == "1" and m["ours_cut_to_cols"] >= 1
    mix = m["token_mix"]
    assert mix["prefix_repeated"] == m["prefix_tokens"] * 5 and mix["general"] == 2 * 128
    assert mix["prefix_repeated"] + mix["answers"] == m["ours_tokens"]["sum"] and 0 < mix["share_ours"] < 1


def test_refusals(tmp_path):
    train, folds, prompt = make_data(tmp_path)
    tok = FakeTok()
    with pytest.raises(mc.CalError, match="training-side rows"):
        mc.build(args_for(tmp_path, train, folds, prompt, rows_ours=9), tok)
    with pytest.raises(mc.CalError, match="needs --folds-file"):
        mc.build(args_for(tmp_path, train, None, prompt), tok)
    with pytest.raises(mc.CalError, match="token id"):
        mc.pack([[1, 2, 5000]], 8, 1000)
    with pytest.raises(mc.CalError, match="length"):
        mc.pack([[]], 8, 1000)
    with pytest.raises(mc.CalError, match="exllamav3"):
        mc.HFTokenizer.general_rows(None, 1, 8)
    all_rows = mc.build(args_for(tmp_path, train, folds, prompt, holdout="none", rows_ours=12, rows_general=0), tok)[2]
    assert all_rows["training_side_rows"] == 12 and all_rows["rows"] == 12


@pytest.mark.skipif(not REAL_TOKENIZER.exists(), reason="the first ZIP's model folder is not here")
def test_real_tokenizer_ids_and_vocab_bound():
    pytest.importorskip("tokenizers")
    tok = mc.HFTokenizer(REAL_TOKENIZER)
    assert tok.limit == 248077                      # exllamav3 actual_vocab_size: added tokens end at 248076
    assert tok.encode(mc.VISION_MARKS) == [248053, 248054]
    assert tok.encode("<|im_start|>") == [248045] and tok.encode("<|im_end|>") == [248046]
    assert 248056 not in tok.encode(mc.runtime_prefix("P", mc.USER_TEXT))      # no <|image_pad|>


def test_the_adapter_meta_guards_prompt_rows_split_and_general_count(tmp_path):
    import hashlib
    train, folds, prompt = make_data(tmp_path)
    tok = FakeTok()
    rows = [json.loads(x) for x in train.read_text(encoding="utf-8").splitlines()]
    side = [r["sample_id"] for i, r in enumerate(rows) if i % 3 != 0]
    meta = {"split": "folds:holdout0", "user_text": mc.USER_TEXT,
            "prompt_sha256": hashlib.sha256(prompt.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
            "rows_hash": hashlib.sha256(json.dumps(side, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()}
    model = tmp_path / "merged"
    model.mkdir()
    (model / "kw_train_meta.json").write_text(json.dumps(meta))
    ok = mc.build(args_for(tmp_path, train, folds, prompt, model_dir=model), tok)[2]
    assert ok["train_meta"] == {"checked": True, "split": "folds:holdout0", "rows_hash": meta["rows_hash"]}
    with pytest.raises(mc.CalError, match="split"):
        mc.build(args_for(tmp_path, train, folds, prompt, model_dir=model, holdout="1"), tok)
    other = tmp_path / "other.txt"
    other.write_text("다른 프롬프트", encoding="utf-8")
    with pytest.raises(mc.CalError, match="training prompt"):
        mc.build(args_for(tmp_path, train, folds, other, model_dir=model), tok)
    (model / "kw_train_meta.json").write_text(json.dumps({**meta, "rows_hash": "0" * 64}))
    with pytest.raises(mc.CalError, match="training rows"):
        mc.build(args_for(tmp_path, train, folds, prompt, model_dir=model), tok)

    class SevenRows(FakeTok):
        def general_rows(self, rows, cols):
            return [[7] * cols for _ in range(max(rows, 7))]
    with pytest.raises(mc.CalError, match="rows-general"):
        mc.build(args_for(tmp_path, train, folds, prompt, rows_general=3), SevenRows())
