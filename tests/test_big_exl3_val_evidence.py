"""colab/session_ev27.sh step 4 (as colab/session_b2ev27.sh runs it) on the CPU stub: big.exl3_val with the session's
own argument shape and environment, fold by fold, then big/oof_evidence27.py on the raws, so the exact Python path of
the Colab L4 run is exercised before a GPU is used.

    PYTHONDONTWRITEBYTECODE=1 ../06_코드/.venv/bin/python -m pytest -p no:cacheprovider tests/test_big_exl3_val_evidence.py

What is the GPU run's own here: the arguments of big.exl3_val and kw.infer_val (--concurrency, --triton-cache-tar,
--folds-file splits/folds_v1_k3_seed42.json from the repository root, --fold k --max-new-tokens 600 --batch-size 50
--config ev_config.json as the session writes it, --adapter, --model, --out), KW_RAW_DIR / KW_DATA_DIR read by kw.paths
as a process started with them reads them, the tracked 3-fold file (fold_input, the training-photo check, oof --folds)
and the 5-fold folder layout of `kw.evalinput build` (idmap fold column from splits/folds_v1_k5_seed42.json), the
kw_train_meta.json fields kw.train_lora writes (the values of dist/l4_inputs/f0_e3_bf16.tar, fold per adapter), a
Triton tar that exl3gen unpacks, a statute file at KW_RAW_DIR/kwater-baseline/assets/laws.jsonl, and scoring
against a truth file. Everything is synthetic: JPEG photos of one colour, made-up truth lines, a fake adapter.

Not the GPU's (none of it changes what runs there): exllamav3 is tests/exl3stub (scripted logits, LoRA reaches no
module); kw.explog.EXPERIMENT_LOG points into tmp_path (the run appends to experiments/log.jsonl of the checkout);
--concurrency 2 instead of 16 (4 photos per fold, so the queue holds more jobs than slots); the statute file holds the
articles of kw/rt/law_defaults.json; KW_DATA_DIR has no train_fmt/ (as on Colab: infer_val notes that rows_hash is
not checked and counts training photos from the folds file).
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import exl3_harness as H
from big import exl3_val
from big import oof_evidence27
from kw import explog, formatcheck, infer_val, scoring  # noqa: F401  (imported before kw.paths is pointed elsewhere)
from kw.rt import header as kh
from kw.rt import vlm as kvlm
from kw.rt.config import RuntimeConfig
from kw.rt.postprocess import GENERIC_EVIDENCE
from kw.rt.risk import build_risk_level
from test_exl3gen_stub import proc, stub  # noqa: F401  (fixtures)

REPO = H.REPO
FOLDS = "splits/folds_v1_k3_seed42.json"                  # as the session passes it, relative to the repository
FOLD_OF = {sid: int(k) for sid, k in json.loads((REPO / FOLDS).read_text(encoding="utf-8"))["fold_of"].items()}
BUILD_FOLD_OF = {sid: int(k) for sid, k in       # the layout `kw.evalinput build` writes (splits default K = 5)
                 json.loads((REPO / "splits" / "folds_v1_k5_seed42.json").read_text(encoding="utf-8"))["fold_of"].items()}
PROMPT = REPO / "prompts" / "system_prompt_v1c_h.txt"
CODES = list(kh.header_codes(None))
TH = dict(H.SHIPPED_THRESHOLDS)                         # = dist/oof27/thresholds.json, the session's thresholds.json
OOF_SOURCE = Path(oof_evidence27.__file__).read_text(encoding="utf-8")
TUNE_P1 = REPO / "tests" / "fixtures" / "tune27" / "l4_P1.bin"   # GEMM picks a real L4 wrote (det27 P1), tracked

# Header logits per photo kind (code -> z, the rest -3). P(Y) = sigmoid(z + stub kernel noise, at most 3/128).
KINDS = {
    "one": ({"slip_trip": 2.0}, H.BODY),
    # slip_trip at z -0.3: the stub's own text says N (z <= 0) but P(Y) 0.43 >= 0.34, so the forced header says Y
    "forced": ({"fall_height": 1.5, "slip_trip": -0.3}, H.BODY),
    "none": ({}, H.EMPTY_BODY),
    # five codes pass: the runner keeps the three with the largest P(Y)/threshold (struck, fire, electrical)
    "many": ({"struck_by_lifting": 4.0, "fire_explosion": 4.0, "electrical_energy": 4.0, "slip_trip": 0.2,
              "fall_height": 0.2}, H.BODY),
}
TRUTH = {"one": ["slip_trip"], "forced": ["fall_height"], "none": [], "many": ["struck_by_lifting", "fire_explosion"]}


def z_of(kind):
    wanted = KINDS[kind][0]
    return [wanted.get(code, -3.0) for code in CODES]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def truth_line(image_id, codes):
    if not codes:
        return {"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
                "scene_evidence": "위험 요인이 보이지 않는다."}
    return {"schema_version": "1.0", "image_id": image_id, "status": "hazard",
            "hazards": {code: {"evidence": "근거 문장이다.", "risk_level": build_risk_level(3, 2),
                               "prevention": "예방 문장이다."} for code in codes}}


def statute_lines():
    """laws.jsonl records (the organiser's field names) for every article named in kw/rt/law_defaults.json."""
    defaults = json.loads((REPO / "kw" / "rt" / "law_defaults.json").read_text(encoding="utf-8"))["codes"]
    seen, lines = set(), []
    for rows in defaults.values():
        for row in rows:
            law_id = row["id"]
            if law_id in seen:
                continue
            seen.add(law_id)
            parts = law_id.split("-")[1:]
            article = f"제{parts[0]}조" + (f"의{parts[1]}" if len(parts) > 1 else "")
            lines.append({"id": f"osh:article:{'-'.join(parts)}", "record_type": "article", "article": article,
                          "status": "active", "title": row.get("title", ""), "law_name": "산업안전보건기준에 관한 규칙"})
    return lines


def point_paths_at(monkeypatch, env):
    """kw.paths as a process started with `env` reads it: a fresh copy of kw/paths.py is executed with env set, and
    every constant that differs is set (restored at teardown) on kw.paths and on each kw/big module that bound it at
    import (`from kw.paths import LAWS_JSONL` in kw.formatcheck, ...)."""
    os.environ.update({k: str(v) for k, v in env.items()})     # the stub fixture restores os.environ afterwards
    spec = importlib.util.spec_from_file_location("_kw_paths_fresh", REPO / "kw" / "paths.py")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    from kw import paths
    changed = {name: (getattr(paths, name), value) for name, value in vars(fresh).items()
               if name.isupper() and isinstance(value, Path) and getattr(paths, name, None) != value}
    holders = [m for n, m in list(sys.modules.items()) if m is not None and (n == "kw" or n.startswith(("kw.", "big.")))]
    for module in holders:
        for name, (old, new) in changed.items():
            if isinstance(getattr(module, name, None), Path) and getattr(module, name) == old:
                monkeypatch.setattr(module, name, new)
    return changed


def make_world(stub, tmp_path, monkeypatch, per_fold=4):
    """KW_RAW_DIR, KW_DATA_DIR (val/ as kw.evalinput build lays it out), the EXL3 model folder, an adapter per fold,
    ev_config.json, the Triton tar, and the stub's scripts. Photo i of fold k is a real sample_id of fold k."""
    w = SimpleNamespace(root=tmp_path, raw=tmp_path / "content", data=tmp_path / "kw_data", photos=[])
    val = w.data / "val"
    kinds = list(KINDS)
    n = 0
    for k in range(3):
        for sid in sorted(s for s, f in FOLD_OF.items() if f == k)[:per_fold]:
            kind = kinds[len([p for p in w.photos if p.fold == k]) % len(kinds)]
            image_id = H.image_id(n)
            build_fold = BUILD_FOLD_OF[sid]
            photo = H.write_jpeg(val / f"fold{build_fold}" / "images" / f"{image_id}.jpg", n)
            w.photos.append(SimpleNamespace(image_id=image_id, sample_id=sid, fold=k, build_fold=build_fold,
                                            kind=kind, photo=photo, z=z_of(kind), body=KINDS[kind][1]))
            n += 1
    assert len({p.photo for p in w.photos}) == len(w.photos)          # every photo has its own script
    stub.WORLD.scripts = {p.photo: stub.Script(p.z, p.body) for p in w.photos}
    with open(val / "idmap.csv", "w", encoding="utf-8", newline="") as handle:
        handle.write("image_id,sample_id,fold,group_id,source_image,width,height\n")
        for p in sorted(w.photos, key=lambda p: p.image_id):
            handle.write(f"{p.image_id},{p.sample_id},{p.build_fold},G{p.sample_id},images/{p.sample_id}.jpg,64,48\n")
    for build_fold in sorted({p.build_fold for p in w.photos}):
        mine = sorted((p for p in w.photos if p.build_fold == build_fold), key=lambda p: p.image_id)
        (val / f"fold{build_fold}" / "manifest.jsonl").write_text(
            "".join(json.dumps({"image_id": p.image_id}) + "\n" for p in mine), encoding="utf-8")
    (val / "all").mkdir(parents=True)
    (val / "all" / "truth.jsonl").write_text("".join(
        json.dumps(truth_line(p.image_id, TRUTH[p.kind]), ensure_ascii=False) + "\n"
        for p in sorted(w.photos, key=lambda p: p.image_id)), encoding="utf-8")
    laws = w.raw / "kwater-baseline" / "assets" / "laws.jsonl"
    laws.parent.mkdir(parents=True)
    laws.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in statute_lines()), encoding="utf-8")

    w.model = H.write_model(tmp_path / "model", extra_texts=(PROMPT.read_text(encoding="utf-8"), kvlm.USER_TEXT))
    w.adapters = {k: write_adapter(tmp_path / f"adapter_f{k}", k) for k in range(3)}
    w.ev_config = tmp_path / "ev_config.json"
    w.ev_config.write_text(json.dumps({"header_thresholds": TH, "batch_size": 50, "max_new_tokens": 600}, indent=1),
                           encoding="utf-8")
    w.tar = tmp_path / "in" / "triton_cache.tar"
    shipped = tmp_path / "tar_src" / "abc123" / "launcher.so"
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"\0" * 16)
    w.tar.parent.mkdir(parents=True)
    with tarfile.open(w.tar, "w") as archive:
        archive.add(shipped.parent, arcname="abc123")
    w.log = tmp_path / "experiments_log.jsonl"
    monkeypatch.setattr(explog, "EXPERIMENT_LOG", w.log)
    monkeypatch.setattr(kvlm, "load_generator", kvlm.load_generator)   # exl3_val replaces it; put it back afterwards
    monkeypatch.chdir(REPO)                                              # the session runs from the repository root
    w.env = {"KW_RAW_DIR": w.raw, "KW_DATA_DIR": w.data}
    point_paths_at(monkeypatch, w.env)
    return w


def write_adapter(folder, holdout):
    """A kw.train_lora epoch folder (epoch-3-bf16/ inside the tar): adapter files plus kw_train_meta.json."""
    adapter = folder / "epoch-3-bf16"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}),
                                                 encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"stub adapter %d" % holdout)
    (adapter / "README.md").write_text("stub\n", encoding="utf-8")
    meta = {"format": 1, "user_text": kvlm.USER_TEXT, "prompt_file": PROMPT.name,
            "prompt_sha256": hashlib.sha256(PROMPT.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
            "max_pixels": 393216, "min_pixels": 131072, "split": f"folds_v1_k3_seed42:holdout{holdout}",
            "n_rows": 697, "train_file": "train.jsonl", "rows_hash": "0" * 64, "epoch": 3}
    (adapter / "kw_train_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return adapter


def run_fold(w, proc, k, adapter, seed):
    """One fold of step 4 as its own process: fresh exl3gen module, fresh stub process, the session's environment
    (colab/session_b2ev27.sh val_run: fresh HOME/TMPDIR, a fresh copy of the L4 tune file P1 as EXLLAMAV3_TUNE_CACHE,
    KW_EXL3_HGEMM_F16ACC=0, TRITON_CACHE_DIR under HOME)."""
    proc.start(seed)
    home = Path(os.environ["HOME"])
    tune = home / "tune" / "coop_autotune_v1.bin"
    tune.parent.mkdir(parents=True)
    tune.write_bytes(TUNE_P1.read_bytes())
    os.environ.update({key: str(value) for key, value in w.env.items()})
    os.environ.update(TRITON_CACHE_DIR=str(home / "triton"), PYTHONHASHSEED="42", KWATER_SEED="42",
                      EXLLAMAV3_TUNE_CACHE=str(tune), KW_EXL3_HGEMM_F16ACC="0")
    out = w.root / "ev" / f"ev_f{k}"
    argv = ["--exl3-model", str(w.model), "--exl3-adapter", str(adapter), "--concurrency", "2",
            "--triton-cache-tar", str(w.tar), "--",
            "--folds-file", FOLDS, "--fold", str(k), "--max-new-tokens", "600", "--batch-size", "50",
            "--config", str(w.ev_config), "--adapter", str(adapter), "--model", str(w.model), "--out", str(out)]
    return exl3_val.main(argv), out


def runner_codes(probs):
    cfg = RuntimeConfig.load(None)
    cfg.header_thresholds = TH
    return kh.threshold_codes(probs, kh.effective_thresholds(cfg), 3)


def lines_of(out):
    return {row["image_id"]: row for row in read_jsonl(out / "output" / "submission.jsonl")}


# ----------------------------------------------------------------------------------------------


def test_step4_three_folds_then_oof_evidence(stub, proc, tmp_path, monkeypatch, capsys):
    w = make_world(stub, tmp_path, monkeypatch)
    repo_log = REPO / "experiments" / "log.jsonl"
    repo_log_size = repo_log.stat().st_size if repo_log.is_file() else None
    outs, lines = {}, {}
    for k in range(3):
        rc, outs[k] = run_fold(w, proc, k, w.adapters[k], seed=10 + k)
        printed = capsys.readouterr().out
        assert rc == 0, printed
        assert "머리줄 임계값 적용: " in printed                    # the generator writes the header (forced)
        assert "no tune cache" not in printed
        out = outs[k]
        mine = sorted((p for p in w.photos if p.fold == k), key=lambda p: p.image_id)
        raws = read_jsonl(out / "raw.jsonl")
        assert [r["image_id"] for r in raws] == [p.image_id for p in mine]   # one row per photo of fold k, nothing else
        lines[k] = lines_of(out)
        for p, raw in zip(mine, raws):
            probs = raw["header_probs"]
            assert raw["error"] == "" and not raw["hit_cap"] and set(probs) == set(CODES), (p.kind, raw)
            for code, z in zip(CODES, p.z):
                assert probs[code] == pytest.approx(sigmoid(z), abs=0.01), (p.kind, code)
            yes = [code for code in CODES if probs[code] >= TH[code]]
            assert yes == [code for code, z in zip(CODES, p.z) if sigmoid(z) >= TH[code]]
            assert raw["text"] == kh.build_header(yes) + p.body, (p.kind, raw["text"])       # forced header + body
            assert set(lines[k][p.image_id]["hazards"]) == set(runner_codes(probs))           # the runner's codes
        many = next(p for p in mine if p.kind == "many")
        assert set(lines[k][many.image_id]["hazards"]) == {"struck_by_lifting", "fire_explosion", "electrical_energy"}
        assert "slip_trip" in lines[k][next(p for p in mine if p.kind == "forced").image_id]["hazards"]

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["split"] == f"folds_v1_k3_seed42:fold{k}"
        assert summary["config"]["header_forced"] is True and summary["config"]["header_thresholds_effective"] == TH
        assert summary["config"]["max_new_tokens"] == 600 and summary["config"]["batch_size"] == 50
        assert summary["config"]["max_pixels"] == 393216 and summary["config"]["prompt_file"] == str(PROMPT)
        overlap = summary["train_overlap"]
        assert overlap["n_train_overlap"] == 0 and overlap["n_known"] == len(mine) and overlap["folds_check"] == ""
        assert overlap["adapter_split"] == f"folds_v1_k3_seed42:holdout{k}"
        scores = summary["scores"]
        assert scores["format_ok"] and scores["kit_valid"] == len(mine) and "rule_score" in scores
        assert scores["timing"]["n_with_header_probs"] == len(mine) and scores["n_invalid"] == 0
        assert (out / "score.json").is_file()
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        assert run["header_thresholds"] == TH and run["adapter"] == str(w.adapters[k].resolve())
        stats = json.loads((out / "exl3_stats.json").read_text(encoding="utf-8"))
        assert stats["lora_safe"] is True and stats["concurrency"] == 2 and stats["header"]["forced"] is True
        assert stats["triton_cache_files_shipped"] == 1 and stats["calls"]
        assert stats["hgemm_f16acc"] == {"env": "0", "status": 0}
        assert stats["tune_cache"]["path"] == os.environ["EXLLAMAV3_TUNE_CACHE"] and stats["tune_cache"]["records_at_start"]
    assert stub.WORLD.enqueued and max(stub.WORLD.enqueued.values()) == 1        # last fold: each photo once
    logged = read_jsonl(w.log)
    assert [r["split"] for r in logged] == [f"folds_v1_k3_seed42:fold{k}" for k in range(3)]
    assert (repo_log.stat().st_size if repo_log.is_file() else None) == repo_log_size

    # ---- on the Mac: big/oof_evidence27.py on the three raws (--config: a kw_config with the shipped thresholds)
    ev = tmp_path / "ev27"
    argv = [a for k in range(3) for a in ("--raw", f"{k}={outs[k] / 'raw.jsonl'}")]
    argv += ["--idmap", str(w.data / "val" / "idmap.csv"), "--folds", FOLDS, "--config", str(w.ev_config),
             "--out", str(ev)]
    assert oof_evidence27.main(argv) == 0
    counts = json.loads((ev / "oof_evidence.json").read_text(encoding="utf-8"))
    assert counts["photos"] == len(w.photos) and counts["by_fold"] == {str(k): 4 for k in range(3)}
    assert counts["errors"] == 0 and counts["no_text"] == 0
    codes = json.loads((ev / "oof_codes.json").read_text(encoding="utf-8"))
    rows = read_jsonl(ev / "oof_evidence.jsonl")
    assert set(codes) == {p.sample_id for p in w.photos}
    for p in w.photos:
        line = lines[p.fold][p.image_id]
        mine = {r["code"]: r for r in rows if r["sample_id"] == p.sample_id}
        assert all(r["image_id"] == p.image_id and r["fold"] == p.fold for r in mine.values())
        if p.kind == "many":
            continue                    # more Y codes than max_hazards: test_oof_codes_match_the_runner_... below
        assert set(codes[p.sample_id]) == set(mine) == set(line["hazards"]), p.kind
        for code, row in mine.items():
            assert row["evidence"] == line["hazards"][code]["evidence"]          # what the runner would hand on
            assert row["generic"] == (code != "slip_trip") == (row["evidence"] == GENERIC_EVIDENCE[code])
    assert codes[next(p for p in w.photos if p.kind == "none").sample_id] == []

    # a raw handed in under another fold's number stops the tool before anything is written
    wrong = tmp_path / "ev27_wrong"
    assert oof_evidence27.main(["--raw", f"1={outs[0] / 'raw.jsonl'}", "--idmap", str(w.data / "val" / "idmap.csv"),
                                "--folds", FOLDS, "--config", str(w.ev_config), "--out", str(wrong)]) == 2
    assert not wrong.exists() and "not out of fold" in capsys.readouterr().err


def test_an_adapter_of_another_fold_is_refused_before_the_model_loads(stub, proc, tmp_path, monkeypatch, capsys):
    """Fold 1 with the fold-0 adapter (trained on folds 1 and 2): kw.infer_val's training-photo check stops the run."""
    w = make_world(stub, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        run_fold(w, proc, 1, w.adapters[0], seed=21)
    assert "--allow-train-overlap" in str(stop.value)
    err = capsys.readouterr().err
    assert "채점할 사진 4장 가운데 4장이 이 모델의 학습 사진입니다 (학습 분할 folds_v1_k3_seed42:holdout0" in err
    out = tmp_path / "ev" / "ev_f1"
    assert not (out / "raw.jsonl").exists() and not (out / "run.json").exists()
    assert not (out / "exl3_stats.json").exists() and stub.WORLD.enqueued == {}   # the generator was never built
    assert not w.log.exists()


@pytest.mark.xfail("threshold_codes" not in OOF_SOURCE, strict=True,
                   reason="big/oof_evidence27.build takes the codes from the header text (to_line without "
                          "codes_override), the runner and kw.infer_val from kw.rt.header.threshold_codes(header_probs): "
                          "with more Y codes than max_hazards they keep different codes. Fix: pass codes_override="
                          "threshold_codes(header_probs, effective_thresholds(cfg), max_hazards) per photo")
def test_oof_codes_match_the_runner_when_more_codes_pass_than_max_hazards(stub, proc, tmp_path, monkeypatch):
    w = make_world(stub, tmp_path, monkeypatch)
    rc, out = run_fold(w, proc, 0, w.adapters[0], seed=30)
    assert rc == 0
    idmap = oof_evidence27.read_idmap(w.data / "val" / "idmap.csv")
    _rows, codes, _counts = oof_evidence27.build({0: read_jsonl(out / "raw.jsonl")}, idmap, FOLD_OF,
                                                 RuntimeConfig.load(w.ev_config))
    many = next(p for p in w.photos if p.fold == 0 and p.kind == "many")
    assert set(codes[many.sample_id]) == set(lines_of(out)[many.image_id]["hazards"])
