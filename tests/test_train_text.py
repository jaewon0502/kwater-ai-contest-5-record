"""tools/text_build.py and kw.train_text (LoRA_text, 03_계획/다음학습_설계/학습입력_형식.md section 4).

    KW_DATA_DIR=<data with train_fmt/v1h_v1c, tiny_qwen3vl> KW_RAW_DIR=<raw> \
        .venv/bin/python -m pytest tests/test_train_text.py -q -m "slow or not slow"

Builder rules on small synthetic inputs (thresholds with exact fractions, gate off -> no DPO and the teacher SFT
fallback, holdout exclusion, the OOF-code filter, cap violations dropped, inconsistent inputs refused). Trainer on
the CPU with the tiny random Qwen3-VL and photos of the first rows of the v1h training file: only the answer and
end-of-turn tokens are supervised, the DPO loss is the formula, holdout rows and dpo without a reference stop before
the model loads, an SFT run then a DPO run from it, a hard stop and resume give the same adapter bit for bit, a
checkpoint of another configuration is refused, and the preflight writes preflight.json. The candidate sentences
are made up here; no label sentence is read.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kw import cls_v2_format as fmt
from kw import paths, tiny_model, train_lora, train_text
from kw.rt import vlm
from tools import text_build as tb

TRAIN = paths.DATA / "train_fmt" / "v1h_v1c" / "train.jsonl"
BASE_TOKENIZER = paths.BASELINE_DIR / "base_model" / "tokenizer.json"
FOLDS = paths.SPLITS / "folds_v1_k3_seed42.json"
needs_data = [
    pytest.mark.skipif(not TRAIN.is_file(), reason="v1h 학습 파일이 없습니다"),
    pytest.mark.skipif(not BASE_TOKENIZER.is_file(), reason="기반 모델의 토크나이저 파일이 없습니다"),
    pytest.mark.skipif(not paths.TRAIN_JSONL.is_file(), reason="제공 train.jsonl 이 없습니다"),
]
MIN_PIXELS, MAX_PIXELS = 16 * 32 * 32, 64 * 32 * 32
SMALL = ["--grad-accum", "2", "--max-pixels", str(MAX_PIXELS), "--min-pixels", str(MIN_PIXELS)]
CODES = ("fall_height", "slip_trip")


# ----------------------------------------------------------------------------- builder (pure, fast)

def cand(cid, sid, code, source, evidence="작업 발판 가장자리에 난간이 보이지 않는다.",
         prevention="작업 전에 난간과 발끝막이판을 설치하고 안전대를 걸고 작업한다."):
    return {"cand_id": cid, "sample_id": sid, "image_id": "x", "code": code, "source": source,
            "evidence": evidence, "prevention": prevention, "seed": 0, "prompt_sha256": "p"}


def score(cid, judge, e, p, swap=False):
    return {"cand_id": cid, "judge": judge, "swap": swap, "scores": {"evidence": e, "prevention": p}}


def ref(sid, code, requirement="개구부에는 덮개를 둔다."):
    return {"sample_id": sid, "code": code, "citation": "산업안전보건기준에 관한 규칙 제13조",
            "law_text": "사업주는 근로자의 추락 위험이 있는 장소에 안전난간을 설치하여야 한다.", "requirement": requirement}


FOLD_OF = {"A": 1, "B": 2, "H": 0}


def build(cands, scores, gate=True, oof=None, refs=None):
    oof = {"A": ["fall_height"], "B": ["slip_trip"], "H": ["fall_height"]} if oof is None else oof
    refs = [ref("A", "fall_height"), ref("B", "slip_trip"), ref("H", "fall_height")] if refs is None else refs
    return tb.build(cands, scores, {"swap_consistency": 0.9, "planted_wrong_lower_rate": 0.95, "pass": gate},
                    oof, refs, FOLD_OF, 0)


def rule_set():
    """Key (A, fall_height): two judges; t1 3.0, t2 2.85 exactly (2.9 and 2.8), t3 2.8, t4 2.0, planted 1.0,
    b0_short unscored; t5 is 3.0 too but has a newline (dropped)."""
    cands = [cand("t1", "A", "fall_height", "teacher:a"), cand("t2", "A", "fall_height", "teacher:b"),
             cand("t3", "A", "fall_height", "teacher:a"), cand("t4", "A", "fall_height", "teacher:b"),
             cand("p1", "A", "fall_height", "bad_planted"), cand("s1", "A", "fall_height", "b0_short"),
             cand("t5", "A", "fall_height", "teacher:a", prevention="첫 줄\n둘째 줄")]
    scores = [score("t1", "j1", 3, 3), score("t1", "j2", 3, 3),
              score("t2", "j1", 2.9, 2.8), score("t2", "j2", 2.9, 2.8),
              score("t3", "j1", 3, 3), score("t3", "j2", 2.6, 2.6),
              score("t4", "j1", 2, 2), score("t4", "j2", 2, 2),
              score("p1", "j1", 1, 1), score("p1", "j2", 1, 1),
              score("t5", "j1", 3, 3), score("t5", "j2", 3, 3)]
    return cands, scores


def test_builder_thresholds_pairs_and_caps():
    cands, scores = rule_set()
    means, judges = tb.candidate_means(cands, scores)
    assert judges == ["j1", "j2"] and str(means["t2"]) == "57/20" and means["t3"] == tb.Fraction(14, 5)
    sft, dpo, summary = build(cands, scores)
    assert [(r["sample_id"], r["code"], r["cand_id"]) for r in sft] == [("A", "fall_height", "t1")]
    assert set(sft[0]) == {"sample_id", "code", "citation", "law_text", "requirement", "evidence", "prevention", "cand_id"}
    # chosen: t1 (3.0), t2 (2.85 exactly); t3 (2.8) is neither. rejected: b0_short first, then planted 1.0 before t4 2.0
    assert [(r["chosen"]["cand_id"], r["rejected"]["cand_id"]) for r in dpo] == [("t1", "s1"), ("t2", "p1")]
    assert set(dpo[0]["chosen"]) == {"evidence", "prevention", "cand_id"}
    c = summary["counts"]
    assert c["dropped_caps"] == {"prevention": 1} and c["candidates_unscored"] == 1
    assert c["dpo_rejected_sources"] == {"b0_short": 1, "bad_planted": 1} and summary["dpo_built"] is True
    # a 2.0 mean is still rejected, 2.05 is not; a tie on the mean goes to the smaller cand_id
    tie = [cand("u2", "A", "fall_height", "teacher:a"), cand("u1", "A", "fall_height", "teacher:b"),
           cand("r1", "A", "fall_height", "teacher:a"), cand("r2", "A", "fall_height", "teacher:a")]
    tie_scores = [score("u2", "j1", 3, 3), score("u1", "j1", 3, 3), score("r1", "j1", 2.5, 1.6), score("r2", "j1", 2, 2)]
    sft, dpo, _ = build(tie, tie_scores)
    assert sft[0]["cand_id"] == "u1"
    assert [(r["chosen"]["cand_id"], r["rejected"]["cand_id"]) for r in dpo] == [("u1", "r2")]


def test_builder_gate_off_means_no_dpo_and_the_best_teacher_as_sft_target():
    cands = [cand("t1", "A", "fall_height", "teacher:a"), cand("t2", "A", "fall_height", "teacher:b"),
             cand("s1", "A", "fall_height", "b0_short")]
    scores = [score("t1", "j1", 1, 2), score("t2", "j1", 2, 2), score("s1", "j1", 3, 3)]
    sft, dpo, summary = build(cands, scores, gate=False)
    assert dpo == [] and summary["dpo_built"] is False
    assert [r["cand_id"] for r in sft] == ["t2"]          # below 2.85, and the higher b0_short is never a target
    sft_on, _dpo, _ = build(cands, scores, gate=True)
    assert sft_on == []                                    # with the gate on, nothing reaches 2.85


def test_builder_holdout_and_oof_filter():
    cands = [cand("a1", "A", "fall_height", "teacher:a"), cand("a2", "A", "slip_trip", "teacher:a"),
             cand("b1", "B", "slip_trip", "teacher:a"), cand("h1", "H", "fall_height", "teacher:a"),
             cand("h2", "H", "fall_height", "b0_short")]
    scores = [score(c["cand_id"], "j1", 3, 3) for c in cands]
    sft, dpo, summary = build(cands, scores)
    assert [(r["sample_id"], r["code"]) for r in sft] == [("A", "fall_height"), ("B", "slip_trip")]
    assert all(r["sample_id"] != "H" for r in sft + dpo)
    assert summary["holdout"] == {"fold": 0, "photos_in_fold": 1, "photos_excluded": 1, "candidates_excluded": 2}
    assert summary["counts"]["candidates_outside_oof_codes"] == 1        # a2: slip_trip is not an OOF code of A
    sft, _dpo, summary = build(cands, scores, oof={"A": [], "B": ["slip_trip"]})
    assert [r["sample_id"] for r in sft] == ["B"] and summary["counts"]["candidates_outside_oof_codes"] == 2


def test_builder_refuses_inconsistent_inputs():
    good = [cand("t1", "A", "fall_height", "teacher:a")]
    with pytest.raises(tb.BuildError, match="cand_id"):
        build(good, [score("zz", "j1", 3, 3)])
    with pytest.raises(tb.BuildError, match="0..3"):
        build(good, [score("t1", "j1", 4, 3)])
    with pytest.raises(tb.BuildError, match="refs"):
        build(good, [score("t1", "j1", 3, 3)], refs=[ref("B", "slip_trip")])
    with pytest.raises(tb.BuildError, match="fold"):
        build([cand("t1", "Z", "fall_height", "teacher:a")], [])
    with pytest.raises(tb.BuildError, match="source"):
        build([cand("t1", "A", "fall_height", "human")], [])
    with pytest.raises(tb.BuildError, match="pass"):
        tb.build(good, [], {"swap_consistency": 1.0}, {"A": ["fall_height"]}, [ref("A", "fall_height")], FOLD_OF, 0)


def test_dpo_loss_is_the_formula():
    import torch
    lp_c, lp_r, ref_c, ref_r, beta = torch.tensor(-10.0), torch.tensor(-12.0), -11.0, -11.5, 0.1
    loss, stats = train_text.dpo_loss(lp_c, lp_r, ref_c, ref_r, beta)
    z = beta * ((-10.0 - ref_c) - (-12.0 - ref_r))
    assert float(loss) == pytest.approx(-math.log(1 / (1 + math.exp(-z))), rel=1e-6)
    assert stats["reward_margin"] == pytest.approx(z) and stats["accuracy"] == 1.0
    assert stats["reward_chosen"] == pytest.approx(0.1) and stats["reward_rejected"] == pytest.approx(-0.05)
    worse, stats = train_text.dpo_loss(lp_r, lp_c, ref_c, ref_r, beta)
    assert float(worse) > float(loss) and stats["accuracy"] == 0.0
    g = torch.tensor(-10.0, requires_grad=True)          # d loss / d lp_c = -beta * sigmoid(-z)
    train_text.dpo_loss(g, lp_r, ref_c, ref_r, beta)[0].backward()
    assert float(g.grad) == pytest.approx(-beta / (1 + math.exp(z)), rel=1e-6)


# ----------------------------------------------------------------------------- real photos, tiny model

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    for mark in needs_data:
        if mark.args[0]:
            pytest.skip(mark.kwargs["reason"])
    root = tmp_path_factory.mktemp("train_text")
    fold_of = json.loads(FOLDS.read_text(encoding="utf-8"))["fold_of"]
    ids = [json.loads(line)["sample_id"] for line in TRAIN.read_text(encoding="utf-8").splitlines()[:40]]
    train_ids = [sid for sid in ids if fold_of[sid] != 0][:3]
    held_id = next(sid for sid in ids if fold_of[sid] == 0)
    cands, scores, oof, refs = [], [], {}, []
    for n, sid in enumerate(train_ids + [held_id]):
        oof[sid] = list(CODES)
        for code in CODES:
            refs.append(ref(sid, code, "" if n == 1 else "작업 발판 끝에는 높이 90센티미터 이상의 난간을 둔다."))
            key = f"{sid}:{code}"
            for k, (source, mean) in enumerate((("teacher:a", 3), ("teacher:b", 3), ("b0_short", None),
                                                ("bad_planted", 1))):
                cid = f"{key}:{k}"
                cands.append(cand(cid, sid, code, source,
                                  evidence=f"{n}번째 사진의 {code} 위치에서 보호 설비가 보이지 않는다 ({k}).",
                                  prevention=f"{k}안: 작업 전 보호 설비를 설치하고 관리감독자가 확인한 뒤 작업한다 ({n})."))
                if mean is not None:
                    scores.append(score(cid, "j1", mean, mean))
    bundle = root / "bundle"
    bundle.mkdir()
    (bundle / tb.CANDIDATES).write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands), encoding="utf-8")
    (bundle / tb.SCORES).write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    (bundle / tb.GATE).write_text(json.dumps({"swap_consistency": 0.9, "planted_wrong_lower_rate": 0.95, "pass": True}),
                                  encoding="utf-8")
    (root / "oof.json").write_text(json.dumps(oof), encoding="utf-8")
    (root / "refs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
    summary = tb.run(bundle, root / "oof.json", root / "refs.jsonl", root / "built", FOLDS, 0)
    return {"root": root, "model": tiny_model.ensure(), "built": root / "built", "summary": summary,
            "train_ids": train_ids, "held_id": held_id}


def command(work, mode, rows, out, extra=()):
    return [sys.executable, "-m", "kw.train_text", "--mode", mode, "--model", str(work["model"]), "--rows", str(rows),
            "--images", "png", "--out", str(out), *SMALL, *extra]


def run(cmd, env_extra=None, expect=0):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", KW_DATA_DIR=str(paths.DATA), KW_RAW_DIR=str(paths.RAW))
    env.pop(train_lora.DIE_ENV, None)
    env.update(env_extra or {})
    done = subprocess.run(cmd, cwd=paths.REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == expect, done.stdout[-3000:] + done.stderr[-3000:]
    return done


def steps_of(out):
    return [json.loads(line) for line in (Path(out) / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def tensors(folder):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / "adapter_model.safetensors"))


def bit_equal(a, b):
    import torch
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_build_files_from_a_bundle(work):
    s = work["summary"]
    sft = [json.loads(x) for x in (work["built"] / tb.SFT_FILE).read_text(encoding="utf-8").splitlines()]
    dpo = [json.loads(x) for x in (work["built"] / tb.DPO_FILE).read_text(encoding="utf-8").splitlines()]
    assert len(sft) == 6 and len(dpo) == 12 and s["counts"]["sft_rows"] == 6 and s["counts"]["dpo_rows"] == 12
    assert {r["sample_id"] for r in sft + dpo} == set(work["train_ids"])
    assert s["holdout"]["photos_excluded"] == 1 and s["holdout"]["candidates_excluded"] == 8
    assert s["holdout"]["photos_in_fold"] == sum(1 for f in json.loads(FOLDS.read_text())["fold_of"].values() if f == 0)
    assert s["outputs"][tb.SFT_FILE]["lines"] == 6 and set(s["inputs"]) >= {"candidates", "scores", "gate", "refs"}


def test_only_the_answer_and_end_of_turn_are_supervised(work):
    import torch
    items, _raw = train_text.load_text_rows(work["built"] / tb.SFT_FILE, "sft")
    processor = vlm.load_processor(work["model"], MIN_PIXELS, MAX_PIXELS)
    item = items[0]
    image_path = train_text.image_paths_of([item], "png")[0]
    batch = train_text.encode_text_sample(processor, item["messages"], item["answers"][0], vlm.load_image(image_path))
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    supervised = labels != -100
    first = int(supervised.nonzero()[0, 0])
    assert bool(supervised[first:].all()) and not bool(supervised[:first].any())      # one block at the end
    assert torch.equal(labels[supervised], ids[supervised])
    answer_text = processor.tokenizer.decode(ids[supervised])
    assert answer_text == item["answers"][0] + "<|im_end|>\n"
    assert list(json.loads(item["answers"][0])) == ["evidence", "prevention"]
    system, user_text = train_text.split_messages(item["messages"])
    assert system == fmt.text_system_prompt()
    prompt_text = processor.tokenizer.decode(ids[~supervised])
    assert system.strip() in prompt_text and user_text in prompt_text
    assert fmt.TEXT_INSTRUCTION not in answer_text and "관련 조문" not in answer_text and system[:30] not in answer_text
    # the requirement line is there exactly when the row has a requirement
    for it, raw in zip(items, _raw):
        assert ("\n조치 요건: " in train_text.split_messages(it["messages"])[1]) == bool(raw["requirement"])
    assert any(not raw["requirement"] for raw in _raw) and any(raw["requirement"] for raw in _raw)


def test_holdout_rows_and_dpo_without_reference_stop_before_the_model(work, tmp_path, monkeypatch):
    def no_model(*_a, **_k):
        raise AssertionError("the model must not be loaded")
    monkeypatch.setattr(vlm, "load_model", no_model)
    row = json.loads((work["built"] / tb.SFT_FILE).read_text(encoding="utf-8").splitlines()[0])
    bad = tmp_path / "held.jsonl"
    bad.write_text(json.dumps(dict(row, sample_id=work["held_id"]), ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="홀드아웃"):
        train_text.main(command(work, "sft", bad, tmp_path / "a")[3:])
    with pytest.raises(SystemExit, match="--ref-adapter"):
        train_text.main(command(work, "dpo", work["built"] / tb.DPO_FILE, tmp_path / "b")[3:])
    long = tmp_path / "long.jsonl"
    long.write_text(json.dumps(dict(row, evidence="가" * 241), ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="형식"):
        train_text.main(command(work, "sft", long, tmp_path / "c")[3:])


# ----------------------------------------------------------------------------- runs (slow)

@pytest.fixture(scope="module")
def sft_run(work):
    out = work["root"] / "sft"
    run(command(work, "sft", work["built"] / tb.SFT_FILE, out, ["--epochs", "1"]))
    return out


@pytest.fixture(scope="module")
def dpo_run(work, sft_run):
    out = work["root"] / "dpo"
    run(command(work, "dpo", work["built"] / tb.DPO_FILE, out,
                ["--ref-adapter", str(sft_run / "epoch-1"), "--lr", "1e-3", "--ckpt-every", "1"]))
    return out


@pytest.mark.slow
def test_sft_then_dpo(work, sft_run, dpo_run):
    sft_steps, dpo_steps = steps_of(sft_run), steps_of(dpo_run)
    assert len(sft_steps) == 3 and all(math.isfinite(s["loss"]) for s in sft_steps)
    assert len(dpo_steps) == 6
    for s in dpo_steps:
        assert {"loss", "reward_margin", "reward_chosen", "reward_rejected", "accuracy", "lr", "grad_norm"} <= set(s)
        assert 0.0 <= s["accuracy"] <= 1.0
        assert s["reward_margin"] == pytest.approx(s["reward_chosen"] - s["reward_rejected"], abs=1e-6)   # float32
    # the policy starts at the reference: the first step's margins are only LoRA-dropout noise
    assert abs(dpo_steps[0]["reward_margin"]) < 0.05 and dpo_steps[0]["loss"] == pytest.approx(math.log(2), abs=0.03)
    ref_lines = (dpo_run / train_text.REF_FILE).read_text(encoding="utf-8").splitlines()
    assert len(ref_lines) == 1 + 12 and all(r["ref_chosen"] < 0 for r in map(json.loads, ref_lines[1:]))
    for run_dir, mode in ((sft_run, "sft"), (dpo_run, "dpo")):
        meta = json.loads((run_dir / "epoch-1" / vlm.TRAIN_META).read_text(encoding="utf-8"))
        assert meta["mode"] == mode and meta["prompt_sha256"] == fmt.TEXT_SYSTEM_SHA256
        assert meta["format_version"] == fmt.FORMAT_VERSION and meta["rows_hash"]
        assert meta["beta"] == (0.1 if mode == "dpo" else None)
    dpo_meta = json.loads((dpo_run / "epoch-1" / vlm.TRAIN_META).read_text(encoding="utf-8"))
    assert dpo_meta["ref_adapter"] == dpo_meta["init_adapter"]
    assert not bit_equal(tensors(sft_run / "epoch-1"), tensors(dpo_run / "epoch-1"))
    summary = json.loads((dpo_run / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["core"]["beta"] == 0.1 and summary["core"]["ref_adapter"] == dpo_meta["ref_adapter"]


@pytest.mark.slow
def test_dpo_hard_stop_and_resume_is_bit_identical(work, sft_run, dpo_run, tmp_path):
    out = tmp_path / "resumed"
    cmd = command(work, "dpo", work["built"] / tb.DPO_FILE, out,
                  ["--ref-adapter", str(sft_run / "epoch-1"), "--lr", "1e-3", "--ckpt-every", "1"])
    run(cmd, {train_lora.DIE_ENV: "2"}, expect=train_lora.DIE_EXIT_CODE)
    assert len(steps_of(out)) == 2 and not (out / "epoch-1").exists()
    other = [a if a != "1e-3" else "2e-3" for a in cmd]                  # another configuration: refused
    done = run(other, expect=2)
    assert "다른 설정" in done.stderr
    done = run(cmd)
    assert "이어 달리기" in done.stdout and "기준 로그확률: " not in done.stdout     # reference read back from the file
    assert bit_equal(tensors(out / "epoch-1"), tensors(dpo_run / "epoch-1"))
    strip = lambda recs: [{k: v for k, v in r.items() if k != "seconds"} for r in recs]   # noqa: E731
    assert strip(steps_of(out)) == strip(steps_of(dpo_run))


@pytest.mark.slow
def test_dpo_preflight_writes_its_report(work, sft_run, tmp_path):
    out = tmp_path / "preflight"
    run(command(work, "dpo", work["built"] / tb.DPO_FILE, out,
                ["--ref-adapter", str(sft_run / "epoch-1"), "--preflight", "--preflight-steps", "2"]))
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert report["train_mode"] == "dpo" and len(report["steps"]) == 2 and report["sec_per_step"] > 0
    assert report["peak_memory_gib"] and report["reference_seconds"] > 0 and report["rows_used"] == 4
    assert not (out / "ckpt").exists() and not (out / "steps.jsonl").exists()
