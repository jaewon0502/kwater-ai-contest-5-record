"""colab/session_q35.sh rehearsed on the Mac (CPU) with the tiny random Qwen3.5 and drawn photos.

    <venv with transformers 5.2.0>/bin/python -m pytest tests/test_session_q35.py -q -m "slow or not slow"

KW_Q35_REHEARSAL=1 skips the install and the Hub download and adds --allow-cpu; KW_Q35_CFG points the
session at a copy of colab/v1/q35b.json whose model is the tiny one (expected LoRA counts 62 / 146,176)
and whose bench runs stop at 80 tokens. Everything else is the real script: the real colab/run_expB.sh
and colab/run_infer_val.sh, the training, the three header-only validations, the four bench200 runs
with the v1b thresholds, the Korean text report and the summary; then a second run that must skip
every finished step. No competition photo is used. Skipped without transformers >= 5.2.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys

import pytest

from kw import paths, qwen35, tiny_model, train_lora
from kw.rt import postprocess
from kw.rt.config import RuntimeConfig
from kw.rt.laws import LawIndex

from test_qwen35 import draw_photo, target_of   # noqa: E402  (same drawn photos and targets)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not qwen35.transformers_ok(), reason="transformers 5.2 이상이 필요합니다 (Qwen3.5)"),
    pytest.mark.skipif(not (qwen35.META_DIR / "tokenizer.json").is_file(), reason="models/Qwen3.5-4B-meta 가 없습니다"),
    pytest.mark.skipif(not paths.LAWS_JSONL.is_file(), reason="법령 색인(kwater-baseline/assets/laws.jsonl)이 없습니다"),
]
SIZES = [(640, 480), (480, 640), (800, 600), (512, 512)]
CODES = [[], ["slip_trip"], ["fall_height", "other"], ["electrical_energy"], [], ["fire_explosion"]]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("q21b")
    model = root / "model"
    tiny_model.build_qwen35(model, qwen35.META_DIR)
    data = root / "data"
    rows, idmap, texts, fold_of = [], [], {}, {}
    for k in range(12):
        sample_id, fold = f"SYN{k:03d}", k % 3
        image_id = hashlib.md5((train_lora.ID_PREFIX + sample_id).encode("utf-8")).hexdigest()
        for folder in (data / "val" / f"fold{fold}" / "images", data / "val" / "bench200" / "images"):
            folder.mkdir(parents=True, exist_ok=True)
            draw_photo(folder / f"{image_id}.jpg", SIZES[k % len(SIZES)], k)
        codes = CODES[k % len(CODES)]
        rows.append({"sample_id": sample_id, "image": f"images/{k:06d}.png", "user_text": "이 현장사진을 평가하고 지정된 JSON 하나만 출력한다.",
                     "target": target_of(codes), "codes": codes, "prompt_version": "v1c_h", "format": "v1h"})
        idmap.append({"image_id": image_id, "sample_id": sample_id, "fold": fold, "group_id": sample_id,
                      "source_image": f"images/{k:06d}.png", "width": SIZES[k % len(SIZES)][0], "height": SIZES[k % len(SIZES)][1]})
        texts[image_id] = target_of(codes)
        fold_of[sample_id] = fold
    (data / "train_fmt" / "v1h_v1c").mkdir(parents=True)
    (data / "train_fmt" / "v1h_v1c" / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with (data / "val" / "idmap.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(idmap[0]))
        writer.writeheader()
        writer.writerows(idmap)
    ids = [row["image_id"] for row in idmap]
    lines, _post = postprocess.finalize(ids, texts, RuntimeConfig(), LawIndex.load(paths.LAWS_JSONL))
    truth = "".join(postprocess.dump_line(line) + "\n" for line in lines)
    (data / "val" / "all").mkdir(parents=True)
    (data / "val" / "all" / "truth.jsonl").write_text(truth, encoding="utf-8")
    (data / "val" / "bench200" / "truth.jsonl").write_text(truth, encoding="utf-8")
    (data / "val" / "bench200" / "manifest.jsonl").write_text("".join(json.dumps({"image_id": i}) + "\n" for i in ids),
                                                              encoding="utf-8")
    folds = root / "folds_syn_k3.json"           # not a name of splits/, so the overlap check only notes it
    folds.write_text(json.dumps({"n_folds": 3, "fold_of": fold_of}), encoding="utf-8")
    cfg = json.loads((paths.REPO / "colab" / "v1" / "q35b.json").read_text(encoding="utf-8"))
    cfg["model"]["dir"] = str(model)
    cfg["expect"].update(lora_modules=62, trainable_parameters=146_176)
    for run in cfg["bench"]["runs"]:
        run["args"] += " --max-new-tokens 80"
    cfg["korean"]["folds_file"] = str(folds)
    (root / "q35b.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KW_", "AP_"))}
    env.update(KW_RAW_DIR=str(paths.RAW), KW_DATA_DIR=str(data), KW_RUNS=str(root / "runs"), KW_PERSIST=str(root / "persist"),
               KW_SCRATCH=str(root / "scratch"), KW_FOLDS=str(folds), KW_Q35_CFG=str(root / "q35b.json"),
               KW_Q35_REHEARSAL="1", KW_DETACH="0", PY=sys.executable, PYTHONDONTWRITEBYTECODE="1")
    return {"root": root, "env": env, "cfg": cfg, "ids": ids, "fold0": [i["image_id"] for i in idmap if i["fold"] == 0]}


def run_session(world):
    done = subprocess.run(["bash", "colab/session_q35.sh"], cwd=paths.REPO, env=world["env"], capture_output=True,
                          text=True, encoding="utf-8", timeout=1800)
    keep = world["root"] / "persist" / "sessions" / "q35b"
    steps = [json.loads(line) for line in (keep / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    return done, keep, steps


@pytest.fixture(scope="module")
def first(world):
    return run_session(world)


def test_the_whole_session_runs_and_records_every_step(world, first):
    done, keep, steps = first
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert (keep / "DONE").read_text().startswith("ok ")
    names = [s["step"] for s in steps]
    tags = [run["tag"] for run in world["cfg"]["bench"]["runs"]]
    assert names == ["lora_report", "header_length", "jit_probe", "train", "val_e1", "val_e2", "val_e3", *tags, "korean"]
    assert all(s["rc"] == 0 for s in steps), steps
    summary = json.loads((keep / "summary.json").read_text(encoding="utf-8"))
    assert summary["lora"]["modules"] == 62 and summary["lora"]["trainable_parameters"] == 146_176
    assert summary["lora"]["by_layer_type"]["linear_attention"] == {"layers": 6, "layers_with_mixer_lora": 6, "modules": 48}
    assert summary["header_length"] == 47 and (keep / "header_length.txt").read_text().strip() == "47"
    assert (keep / "prompt_rendered.txt").read_text(encoding="utf-8").endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert summary["train"]["optimizer_steps"] == 3 and summary["train"]["trainable_parameters"] == 146_176
    for e in ("e1", "e2", "e3"):
        row = summary["validate"][e]
        assert row["max_new_tokens"] == 47 and row["format_ok"] and row["n_photos"] == len(world["fold0"])
        assert row["rule_score"] is not None                         # fold 0 was scored
    for tag in tags:
        row = summary["bench"][tag]
        assert row["n_photos"] == 12 and row["n_with_header_probs"] == 12 and row["format_ok"], (tag, row)
        assert row["max_new_tokens"] == 80
    assert summary["bench"]["q21b_b8_p0"]["n_padded_batches"] == 0 and summary["bench"]["q21b_b4_p8"]["n_padded_batches"] > 0
    probe = summary["jit_probe"]
    assert len(probe["calls"]) == 4 and probe["calls"][0]["grid"] != probe["calls"][2]["grid"]
    assert summary["korean_25"]["n"] == len(set(world["fold0"]))        # only held-out photos, all 4 of them
    report = json.loads((keep / "korean_25.json").read_text(encoding="utf-8"))
    assert {p["image_id"] for p in report["photos"]} == set(world["fold0"])


def test_running_it_again_skips_every_finished_step(world, first):
    done, keep, steps = run_session(world)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    second = [s["step"] for s in steps if s["session"] != steps[0]["session"]]
    assert second == ["lora_report", "header_length", "korean"]
    assert "학습은 이미 끝났습니다" in done.stdout and "bench q21b_b4_p8 는 이미 있습니다" in done.stdout
