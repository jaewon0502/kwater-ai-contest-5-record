# Interface contracts (06_코드)

Owner of this file and of the shared modules: the main session. Subagents code against it and
must not edit shared files; request a change in your final report instead.

## Layout

```
06_코드/                      repo root (git; a remote `origin` exists since 2026-11-28, agents never push). Run everything from here.
  .venv/                      Python 3.12 venv (ignored). Always call it as  .venv/bin/python -m ...
  kw/                         Python package
    rt/                       RUNTIME subpackage: the only part shipped in the submission ZIP.
                              May import: stdlib, torch, torchvision, numpy, PIL, safetensors, transformers,
                              peft, accelerate, tokenizers, huggingface_hub, timm, einops, regex, yaml, tqdm,
                              psutil, jsonschema, sentencepiece. Nothing else (no scikit-learn, no pandas).
      codes.py  risk.py  config.py          shared (main session)
      postprocess.py  laws.py               W1e (postprocess.py: header and code-override logic added in wave 2)
      hazard_defaults.json  law_defaults.json  prediction.schema.json   W1e data files (shipped)
      header.py                             wave 2 (C9): the Y/N header of answer format v1h
      timebudget.py  offline.py  runner.py  vlm.py   wave 2
      generator.py  fakes.py                wave 2 (C10)
      textmode.py                           main session: rewrites finished lines for the score-decomposition
                                            submissions and text tests (RuntimeConfig.text_mode; the runner
                                            applies it after finalize, see "text mode augment" and "reading
                                            text modes" in 변경 기록)
    paths.py  kitcheck.py  explog.py        shared (main session), dev-only
    scoring.py                              W1a
    groups.py  splits.py                    W1b
    evalinput.py                            W1c
    formatcheck.py                          W1d
    convert.py                              W1g (training-data conversion; formats c6 and v1h, prompts v1 and v1c)
    bench_baseline.py  bench_capture.py     W1f
    train_lora.py  infer_val.py  tiny_model.py  gridstats.py   wave 2, dev-only
    expa/                                   wave 2, dev-only (실험 A, C12): embed.py, probe.py, run.py, report.py.
                                            scikit-learn is used here only (fitting); applying a probe is numpy
  submission_template/        main.py, assets.json, README.md, requirements.lock, kw_config.json (wave 2)
  tools/                      assemble_submission.py (submission folder), pack_zip.py (folder -> checked ZIP),
                              kit_check.sh (one ZIP through the organiser kit, Docker), build_v0.sh (the v0 ZIP),
                              merge_lora.py, make_code_bundle.sh (Colab code bundle), fetch_leaderboard.py,
                              log_submission.py (experiments/submissions.csv), hf_l4_probe.py + hf_jobs_probe.sh
                              (scoring image on an HF L4 job, no competition data), forced_exactness.py
                              (header thresholds: forced vs offline decisions, C9)
  tests/                      pytest, every test of the repository:  tests/test_<module>.py  plus the end-to-end
                              files (test_runner_e2e, test_offline_audit, test_train_resume, test_vlm_tiny_e2e,
                              test_pack_zip, test_expa, ...). fixtures/ holds test doubles, audit_preload.py is
                              the audit-hook helper of test_offline_audit.py
  notebooks/  colab/          thin wrappers that call  python -m kw.<module> ; colab/notebooks/ holds the Colab copies
  splits/                     tracked: group and fold assignments (ids only), K=5 and K=3
  prompts/                    tracked: system_prompt_{v1,v1_all11,v1c}.txt and the generated header variants
                              system_prompt_{v1_h,v1c_h}.txt (rebuild:  python -m kw.convert prompts --write)
  docs/                       tracked: CONTRACTS.md, 분할기준.md, 형식_v1h.md, 실험A_결과.md, ZIP_포장과_키트점검.md, ...
  experiments/                tracked: log.jsonl (one line per run), assets_inventory.jsonl, submissions.csv
                              (one row per upload), hf_probe/ (logs of the HF L4 probe)
  kit_local/                  our copy of the organiser kit (scripts tracked, photos and runs ignored)
  monitor/                    ignored: leaderboard snapshots and the site copy written by tools/fetch_leaderboard.py
  data/                       ignored: derived data. val/ and tiny_qwen3vl/ (photos, tiny test model),
                              train_fmt/ (C6), emb/ and expa/ (C12), work/ (caches)
  models/                     ignored: downloaded public weights
  dist/                       ignored: submission ZIPs with their report.json and kit logs, Colab code bundles
  Makefile                    one target per reproducible step (README.md, "명령 한 줄")
```

Paths come from `kw.paths` (overridable with KW_RAW_DIR / KW_DATA_DIR / KW_MODELS_DIR for Colab).
Never write under `00_원자료`. Never hard-code `/Users/...`.

## Hard rules for every module

1. Photos: handle them by script only. Never open an image with the Read tool and never print
   image bytes. Label text may be read and printed locally but never sent to the web.
2. Determinism: fixed seeds, sorted iteration, no wall-clock in outputs that are compared.
   Re-running a builder must produce byte-identical files.
3. One command: every deliverable has `python -m kw.<module> ...` (or a tools/ script) that
   reproduces it. State the command in the module docstring.
4. Tests: `.venv/bin/python -m pytest tests/test_<module>.py` must pass. Tests may read the
   provided data through `kw.paths`; skip (not fail) only when a path is genuinely absent.
   Every test lives in `tests/`. A test that takes minutes (tiny-model training runs, the full
   rebuild of data/val, anything with Docker or a download) carries `@pytest.mark.slow`; `pytest.ini`
   leaves those out by default (`-m "not slow"`). Plain `.venv/bin/python -m pytest` (= `make test`)
   is the default run, `make test-all` (= `-m "slow or not slow"`) runs everything. A slow test run
   by file name needs the same `-m` option.
5. No git commits, no network access except public package or model downloads explicitly
   assigned to you, no global installs. New dependencies: ask in your report, do not install.
6. Experiment runs append one line with `kw.explog.append(...)`.
7. Heavy jobs: this Mac has 16GB RAM. Do not load models larger than about 1B parameters and do
   not start Docker unless your brief says so. The only Docker steps are `make kit-check` and
   `make v0-kit` (`tools/kit_check.sh`, `tools/build_v0.sh --kit`); no test starts Docker.

## Data contracts

### C1. submission.jsonl (competition format)
One JSON object per line, exactly as in `kit_local/kit/prediction.schema.json`.
Validity is decided by `kw.kitcheck` (a port of the kit's check_output.py):
`kitcheck.validate_file(ids, path) -> Validation(ids, valid: {id: obj}, invalid: {id: reason}, stray, file_error)`
(properties `n_valid`, `total`, `ok`; also `validate_bytes(ids, raw)` and `validate_output_dir(input_dir, output_dir)`)
and `kitcheck.run_kit_script(input_dir, output_dir, python=None) -> KitRun(exit_code, valid, total, stdout)` with the
property `all_valid`, which runs the organiser script unchanged. Pass/fail is `all_valid` ("유효 결과 N/N"),
never the exit code.

The pre-submission gate (W1d) adds what the kit does not look at (unknown statute ids, codes outside the allowed set):
```
python -m kw.formatcheck --input-dir IN --output-dir OUT [--codes major|all] [--laws PATH] [--json REPORT.json]
kw.formatcheck.check(input_dir, output_dir, codes="major", laws_path=None) -> report (report.ok)
```
Exit code 0 = "유효 결과 N/N" with N = manifest size and no extra error, 1 = do not submit, 2 = the check could not run.
With `--codes major` a rare code is an extra error (`code_not_allowed`), so gold files that hold rare codes pass only
with `--codes all`.

### C2. Evaluation-shaped input (what the scoring server gives main.py)
```
<dir>/manifest.jsonl          one line per photo: {"image_id": "<32 lowercase hex>"}
<dir>/images/<image_id>.jpg   JPEG, same pixel size as the source photo
```

### C3. Validation data built from the training set (W1c)
```
data/val/fold{k}/manifest.jsonl, images/<id>.jpg     C2 shape, the photos of fold k
data/val/fold{k}/truth.jsonl                         gold answers in C1 format, same image_ids
data/val/all/truth.jsonl                             all 1,045 gold lines
data/val/bench200/{manifest.jsonl,images/,truth.jsonl}   fixed 200-photo set for timing (Public size)
data/val/idmap.csv            image_id,sample_id,fold,group_id,source_image,width,height
data/val/build_info.json      encoder, folds file and its sha256, digest over every file above
```
`image_id = md5(("kwater-val-v1:" + sample_id).encode("utf-8")).hexdigest()` (32 lowercase hex).
A truth line is the training `target` with `image_id` replaced, so `truth.jsonl` is itself a valid
C1 file and scoring it against itself gives 70.00.
The tree follows the K=5 fold file; a K=3 run takes its photos from the same tree through `idmap.csv`
(`kw.infer_val --folds-file ... --fold k`). `python -m kw.evalinput build | verify [--rebuild]`.

### C4. Groups and folds (W1b)
```
splits/groups_v1.csv                  sample_id,group_id,family,rule
splits/folds_v1_k5_seed42.json        {"version": "v1", "seed": 42, "n_folds": 5, "fold_of": {sample_id: fold}}
splits/folds_v1_k3_seed42.json        same shape, n_folds 3 (the split 실험 B trains on)
docs/분할기준.md                       the grouping rule, the evidence for it, the per-fold code table
data/work/splits/                     ignored: feature and pair-score caches, links_v1.csv
```
`kw.splits.load_folds(path=None) -> dict[sample_id, int]` (default: the K=5 file),
`kw.splits.load_groups(path=None) -> dict[sample_id, group_id]`. No group may span two folds.
`group_id` is the sample_id of the group's first photo; `rule` is `neardup` or `single`.
`python -m kw.splits build | table`: `table` raises when a group spans two folds and marks a
(fold, major code) cell without a positive with `(!)`.

### C5. Scorer (W1a)
```
python -m kw.scoring --pred P.jsonl [P2.jsonl ...] --truth T.jsonl [--manifest M.jsonl] [--idmap data/val/idmap.csv] [--json out.json] [--md out.md]
kw.scoring.score(pred_paths, truth_path, manifest_ids=None, idmap_path=None) -> dict
```
Predictions from several folds are concatenated and scored ONCE. Lines that `kw.kitcheck` calls
invalid, and manifest ids with no line, count as "no prediction" (an assumption about the server;
the report must say so). Report keys: `rule_score` (Macro F1 x 70 over codes that appear in truth
or prediction, all 11 codes eligible), `major8_score` (same formula restricted to the 8 major
codes), `per_code` {code: tp, fp, fn, f1, support, predicted}, `fp_ids` / `fn_ids` per code,
`n_images`, `n_invalid`, `n_missing`, `risk_agreement` {likelihood_exact, likelihood_within1,
severity_exact, severity_within1, n} over true-positive hazards.
Also in the report: `rule_macro_f1`, `rule_codes`, `major8_macro_f1`, `major8_codes`, `n_valid`, `n_stray`,
`exact_match`, `n_exact_match`, `status_confusion`, `invalid`, `missing_ids`, `stray`, `file_error`,
`assumptions`, `inputs`, and with `--idmap` `fp_sample_ids` / `fn_sample_ids`.
`per_code[code]["f1"]` is None for a code that occurs in neither truth nor prediction. Exit code 2 on an input error.

### C6. Raw model output accepted by post-processing (v1, W1e and W1g must agree)
The model is trained to emit ONE JSON object, identical to the baseline's format except that
`code` uses the official competition names:
```
{"scene_state": "hazard" | "no_visible_hazard",
 "hazards": [{"code": "<official code>", "evidence": "...", "prevention": "...",
              "likelihood_score": 1..5, "severity_score": 1..4}],
 "scene_note": "..."}
```
Post-processing must also accept the baseline adapter's internal code names (`kw.rt.codes.canonical`)
and common aliases (`status`, `likelihood`, `severity`, `scene_evidence`, hazards given as an
object keyed by code), because the same code will read raw baseline outputs on D1.

Training samples (W1g, extended in wave 2),
`python -m kw.convert build [--format c6|v1h] [--prompt v1|v1c] [--margin N] [--include-rare] [--out DIR]`:
```
data/train_fmt/v1/train.jsonl      one line per kept photo: sample_id, image, user_text, target, codes, fold, prompt_version
data/train_fmt/v1/dropped.jsonl    rows left out (every hazard of the row is a rare code); modified.jsonl: rows that lost a rare item
data/train_fmt/v1/stats.json       counts, target lengths in characters and tokens, sha256 of the sources
data/train_fmt/v1/all11/           the same four files with --include-rare (prompt_version v1_all11)
data/train_fmt/<format>_<prompt>/  with --format and/or --prompt: c6_v1, c6_v1c, v1h_v1, v1h_v1c (the same four files)
```
`target` is the exact answer string: the C6 object with compact separators, and for format `v1h` the
C9 header in front of it. `fold` is the K=5 fold of `splits/folds_v1_k5_seed42.json` and is
informational: `kw.train_lora` takes the held-out fold from `--folds-file` by sample_id.
The `<format>_<prompt>` rows also carry `format`, `fold_k3` and `fold_k5`, and their `stats.json` adds
the header token layout and the recommended `max_new_tokens` (longest target + 1 + `--margin`, 32 by
default: 418 for c6, 465 for v1h). Without `--format` and `--prompt` the first-wave folder
`data/train_fmt/v1` is written unchanged. `--include-rare` needs the prompt file
`system_prompt_<prompt_version>_all11.txt`; only `v1_all11` exists, so the build is refused (exit code 2)
for the header formats and for prompt `v1c` until an 11-code prompt is written.
The system prompt is `prompts/system_prompt_<prompt_version>.txt`; `prompt_version` is `v1`, `v1c`,
`v1_h`, `v1c_h` or `v1_all11`. 실험 B trains on `v1h_v1c` (format v1h, prompt `v1c_h`, 700 tokens), which is
the default `KW_FMT` of `colab/run_expB.sh`, `run_preflight.sh` and `run_infer_val.sh`.
Other commands: `python -m kw.convert prompts [--write]` (token counts; `--write` regenerates the two
`*_h` prompts from their base prompts), `facts` (Y/N token ids and decision steps), `analyze`.

### C7. Post-processing (W1e)
```
kw.rt.postprocess.to_line(image_id, raw, cfg=None, laws=None, codes_override=None) -> (line: dict, info: dict)
kw.rt.postprocess.finalize(manifest_ids, raw_by_id, cfg=None, laws=None, codes_by_id=None) -> (lines: list[dict], summary: dict)
kw.rt.postprocess.split_header(text, codes) -> (dict[code, bool] | None, rest: str)      # C9; kw.rt.header.parse_header calls it
kw.rt.postprocess.write_submission(output_dir, lines) -> Path      # writes ONLY submission.jsonl
python -m kw.rt.postprocess --input-dir DIR --raw raw.jsonl --output-dir OUT [--laws laws.jsonl] [--config kw_config.json]
```
`raw` is the model's text (or an already-parsed dict, or None when there is no output).
`cfg=None` means the RuntimeConfig defaults; `laws=None` means the statute ids packaged in `law_defaults.json`.
For every manifest id exactly one valid C1 line comes back, whatever the input.
`summary` counts: n_total, n_hazard, n_no_visible, n_parse_failed, n_salvaged, n_fell_back_to_no_visible
(photos turned into no_visible_hazard because NO hazard item could be saved), n_items_dropped by reason,
n_clipped, n_refs_dropped, rare_codes_dropped; also n_missing_output, n_state_conflict, n_items_kept,
n_text_replaced, n_refs_default, n_scene_fallback, n_selfcheck_failed and n_internal_errors (both must be 0),
n_bad_image_ids, n_duplicate_manifest_ids, n_unused_raw, parse {level: count}, codes {code: photos},
fell_back_ids, selfcheck_failed_ids, laws_source, schema_check; and for C9: n_header_used, n_filled_from_header,
n_header_body_conflict, n_override_used, n_filled_from_override, n_override_ignored (must be 0), with `header_only`
as one more level of `parse`. `info` says per photo who decided the codes (`code_source`: header, override or body).
`format_summary(summary)` prints them in Korean.
`kw.rt.laws.LawIndex.load(path=None, defaults_path=None)` gives `.exists(law_id)` and `.default_refs(code, k)`
(a file that cannot be read leaves the packaged ids and sets `.error`).

### C8. Experiment log
`kw.explog.append(experiment=..., config=..., seed=..., split=..., scores=..., duration_sec=..., compute_units=..., notes="", path=None, **extra)`
`kw.explog.add_asset(kind, name, source, revision, license, use, path=None, **extra)` for every downloaded model or library.
`path` redirects the line to another file: the Colab scripts log to `$KW_PERSIST/experiments_log.jsonl`
(`--log-file`), and those lines are appended to `experiments/log.jsonl` on the Mac by hand.

## Wave 2 contracts (added 2026-11-27 night; basis: 03_계획/리서치_판단_20261127.md)

### C9. Answer format v1h (실험 B target): Y/N header + C6 JSON
Implemented (wave 2). Details, token facts and the measured numbers: `docs/형식_v1h.md`.

The assistant answer starts with one line per active code, in `kw.rt.codes.active_codes()` order
(8 lines by default, 11 with include_rare_codes), each exactly `<code>: Y` or `<code>: N` followed
by "\n", then the C6 JSON object. The space before Y/N is mandatory (without it the tokenizer
merges ":N" into one token). Example:
```
fall_height: N
slip_trip: Y
caught_in_machine: N
struck_by_lifting: N
electrical_energy: N
fire_explosion: N
chemical_exposure: N
other: N
{"scene_state":"hazard","hazards":[{"code":"slip_trip",...}],"scene_note":"..."}
```
With the base model's tokenizer " Y" is token 809 and " N" is token 451; the 8-line header is 47 tokens
with the Y/N tokens at generated-token steps 3, 9, 15, 23, 29, 35, 41, 45 (11 lines: 66 tokens).

`kw.rt.header` (standard library only; the tokenizer is an object handed in by the caller):
- `header_codes(cfg=None) -> tuple[str, ...]`
- `build_header(codes, cfg=None) -> str`             the 8 (or 11) lines, trailing "\n" included; ValueError for a
                                                    code that has no header line under `cfg`
- `parse_header(text, cfg=None) -> (dict[code, bool] | None, rest: str)`   None when the header is absent or incomplete
- `yn_token_ids(tokenizer) -> (y_id, n_id)`          ValueError unless " Y" and " N" are two different single tokens
- `decision_steps(tokenizer, cfg=None) -> list[int]` index, within the generated tokens, of each code's Y/N token.
                                                    ValueError when a header line does not have a fixed token layout
- `header_token_count(tokenizer, cfg=None) -> int`   length of the whole header (the JSON object starts there)
- `header_template_ids(tokenizer, cfg=None) -> list[int]`   token ids of the all-N header (the forcing template)
- `threshold_value(value) -> float | None`           a threshold in [0, 1], or None (bool, not a real number, NaN, out of range)
- `effective_thresholds(cfg, notes=None) -> dict[code, float] | None`   `cfg.header_thresholds` validated for the
                                                    header codes of cfg (missing codes 0.5); None when the setting is empty
- `threshold_codes(probs, thresholds, max_hazards) -> list[str]`   codes kept under thresholds (rule below)

Post-processing with a complete header: the header decides the code set. Body items supply the text
for header-Y codes; a header-Y code missing from the body gets fallback sentences, default scores and
default statutes (the code is kept, counted in `n_filled_from_header`); body items for header-N codes
are dropped (reason `header_n`). All N gives `no_visible_hazard` whatever the body holds. With four or
more Y, codes that have a body item come first, then header order, and three are kept.
The header is read forgivingly, before the first "{" and within the first 4,000 characters: any line
order, y/n in either case, yes/no, other text between the lines; the first answer of a repeated code
wins. Without a complete header (one line missing is enough) the body-only logic of C6 applies.
`to_line(..., codes_override=None)` and `finalize(..., codes_by_id=None)` accept an externally decided
code set (thresholds, D4; 실험 A scores its predictions this way). It takes precedence over the header
and fills and drops the same way. Accepted: list, tuple, set, or `{code: bool}`; unknown names and (with
the rare switch off) rare codes are left out, more than three are cut in the given order; a value that
is not a decision, such as `{code: probability}`, is ignored and counted in `n_override_ignored`.
`include_rare_codes` must match the number of header lines the adapter was trained with: an 8-line
model read with the switch on has no complete header, so the body decides and no probabilities come out.

`kw.rt.vlm` reads `header_probs` (`{code: P(Y)}` from the two logits at each decision step) only when the
generated text really starts with a complete header; otherwise the field is None. Whether a trained
model writes the header reliably, and whether these probabilities are calibrated, is not verified
(GPU, `docs/실험B_실행.md` section 10).

Header thresholds (Q3 of `03_계획/모델개선_운영계획.md`). `RuntimeConfig.header_thresholds` is `{code: threshold}`
in `kw_config.json`; `KW_HEADER_THRESHOLDS` (a JSON object) overrides it for local runs, and a malformed value
raises ValueError naming the variable. Empty, the default, changes nothing: the model writes its own header
and the outputs are byte-identical to a run without the setting. Non-empty, `kw.rt.vlm` writes the header
itself: every header token is the template's (`header_template_ids`); at each decision step the ProbeHook
first copies the logits y, n of " Y" and " N", then the ForceHook writes " Y" iff
`kw.rt.vlm.p_yes(y, n) >= threshold`, per row in Python float64 with the very function that gives
`header_probs`, so the decision is exactly `header_probs[code] >= threshold`. The JSON body is generated
after the fixed header. A code left out gets 0.5, which is the larger logit except on an exact tie: P(Y) is
then 0.5 and forcing writes Y where free greedy decoding (argmax; " N" has the lower id) writes N. At run
time a value that is not a number in [0, 1] (bool, string, NaN, too large) falls back to 0.5 and a code
without a header line is ignored, each with a generator note (`effective_thresholds`);
`tools/assemble_submission.py` and `tools/pack_zip.py` refuse both, and `pack_zip` also requires the shipped
adapter's (or merged model's) `kw_train_meta.json` to name a v1h `prompt_version` (ending in `_h`, `_h_all11`
with include_rare_codes). When the generator did write the header (`header_forced`), the runner and
`kw.infer_val` pass, for every photo with `header_probs`,
`codes_by_id = threshold_codes(header_probs, thresholds, max_hazards)`: P(Y) >= t, ranked by
P(Y) / max(t, 1e-9) from the largest, ties in header order, at most max_hazards; this is
`kw.expa.probe.decide` on the same numbers, threshold 0 included (both floor it with
`kw.rt.header.RATIO_FLOOR`). So with four or more forced Y the kept codes are the offline
rule's, not the body-first order above (`code_source` is `override`, counted in `n_override_used`); photos
without `header_probs` keep the header path. The runner prints the generator notes once and one line
`머리줄 임계값 적용: …` (with the effective value per code) or `머리줄 임계값 미적용: …` (and why); its report
and counters carry `header_forced`. Caveat: the P(Y) of a later line under forcing equals the unforced
value only up to and including the first line whose decision a threshold flipped; after it the context
differs. Thresholds chosen on unforced `header_probs` are exact up to that line only.
`tools/forced_exactness.py` counts, per code, the photos with an earlier flipped line and the decisions
within 0.15 of their threshold, and compares a forced run with the offline decisions
(`docs/실험B_실행.md` section 5).

A·B fusion (GPU 미검증). `RuntimeConfig.fusion_probe` names a 실험 A probe `.npz` relative to the submission
root ("" = off, the default; `KW_FUSION_PROBE`), `fusion_weight_a` its weight w (0.5; `KW_FUSION_WEIGHT_A`).
Off, nothing changes: `submission.jsonl` and the debug `raw.jsonl` are byte-identical to the runtime before
fusion (tests/test_fusion.py runs both from git). On, `kw.rt.vlm` hooks the generation model's own vision
tower (the one `Qwen3VLVisionModel` module, found by class name through the PEFT wrapper; the LoRA targets
language_model layers only, so it is the base tower) and reads, in the prefill of the same `generate()` call,
the last block output and the merger output; per photo (split by `image_grid_thw`: t*h*w tokens, merged
/ spatial_merge_size**2) it takes float32 means exactly as `kw.expa.embed._Qwen` does ("lastmean+mergermean",
1024 + 2560 = 3584 columns). `kw.rt.fusion` (numpy only) is `kw.expa.probe.apply_probe` bit for bit and gives
pA per probe code. With `header_thresholds`, ForceHook decides each probe code with
`fuse(pA, pB, w) = w * pA + (1 - w) * pB >= threshold` (pB = `p_yes(y, n)`, Python float64); codes outside the
probe (the rare codes with include_rare_codes) use pB alone. Per photo `GenOut` carries `header_probs` (pB,
unchanged meaning), `probe_probs` ({code: pA}) and `fused_probs` ({header code: the value its Y/N is decided
with}), so the forced header is exactly `fused_probs[code] >= threshold`, and the runner and `kw.infer_val`
rank the kept codes with `threshold_codes(fused_probs, thresholds, max_hazards)`. Without `header_thresholds`
the values are recorded only (offline checks); the model writes its own header. Failures never stop the
run: a probe that does not load (`kw.rt.fusion.load_probe`: no pickle, consistent shapes, finite values,
std > 0, codes that are header codes, info feature `lastmean+mergermean`), a weight outside [0, 1], a feature
width other than the tower's hidden_size + out_hidden_size, no tower to hook, or any other exception while
fusion is set up turns fusion off with a generator note (a probe whose info does not record its pixel range
as two positive integers keeps fusion on, with a note that the range is not checked); a batch whose capture
fails (hook output of the wrong shape, no forward seen) or a row whose features or pA are not finite falls
back to pB for those rows (`probe_probs` / `fused_probs` None), noted once. The runner prints `A·B 결합 적용: …` or `A·B 결합 미적용: …` when `fusion_probe` is set and carries
`fusion_applied` in its counters and report. `tools/forced_exactness.py --fused` compares a forced run with
the offline fused decision of an unforced, fusion-recording run. `tools/assemble_submission.py --fusion-probe P`
copies the file to the configured name; `tools/pack_zip.py` additionally requires the 8 major codes in
order, as many columns as the shipped model's vision dims (3584 when config.json does not say), the probe's
pixel range recorded in its info and equal to the config's, `header_thresholds` (hence a v1h adapter, the Q3
guard) and 0 <= w <= 1; its secrets check reads the member names and string arrays of every `.npz` (the
probe's `info` is UTF-32 inside it) for tokens, e-mail addresses and personal paths.
Not verified: bf16 features on the L4 against the Mac fp32 features the probe was fitted on
(`results.json` "exports" holds the kit10 reference), and the time the hooks add.

Q15 per-code fusion (GPU 미검증). `RuntimeConfig.fusion_mode` ("prob", the default, is the mean above;
`KW_FUSION_MODE`) and `fusion_codes` ([] = every probe code, the default; `KW_FUSION_CODES`, a JSON list) are
appended after `fusion_weight_a`. "logit" decides with `sigmoid(w * logit(pA) + (1 - w) * logit(pB))`, p clipped
to [1e-9, 1 - 1e-9] first (`kw.expb_judge.percode_logit`; with w = 0.5 bit for bit). With codes, only those
are fused and every other header code is decided by pB alone. `kw.rt.fusion.fused_value` is the one function
behind ForceHook, the recorded `fused_probs` (hence the runner's and `kw.infer_val`'s ranking) and
`tools/forced_exactness.py --fused` (`--mode`, `--codes`, else the kw_config.json's values); it uses
`math.log` / `math.exp` per number, which equal numpy's on the Mac where tests/test_fusion.py checks them
against the judge. The defaults keep the outputs byte-identical with fusion on (tests/test_fusion.py runs the
runtime before Q15 from git). An unknown mode, codes that are not a list of distinct names, or codes outside
the probe turn fusion off with a note; `assemble_submission` and `pack_zip` refuse those, codes that are not
header codes, and either setting away from its default without `fusion_probe`. Shipped for Q15: "logit",
w 0.5, `["fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "other"]`.

### C10. Generator protocol (runner <-> model)
```
@dataclass
class GenOut:
    text: str | None                 # raw model text; None when generation failed for this photo
    header_probs: dict | None = None # {code: P(Y)} read from the logits when the format has a header
    n_new_tokens: int = 0
    hit_cap: bool = False            # stopped by max_new_tokens or max_time, not by end-of-turn
    error: str = ""
    probe_probs: dict | None = None  # A·B fusion (C9): {code: pA}; None when off or fallen back
    fused_probs: dict | None = None  # A·B fusion (C9): {header code: value its Y/N is decided with}

class Generator(Protocol):
    def plan_batches(self, items: list[tuple[str, Path]], batch_size: int) -> list[list[tuple[str, Path]]]: ...
    def generate(self, batch: list[tuple[str, Path]], max_new_tokens: int, max_time: float | None) -> list[GenOut]: ...
```
`items` are (image_id, image_path). `plan_batches` groups photos whose visual-token grid is identical
so a batch needs no padding, largest batches first; a fake may simply chunk.
`generate` may raise (the runner halves the batch and retries). A generator may set `last_batch_info`
(e.g. `{"padding_free": True, "grid": [1, 24, 32]}`), which the runner prints in its progress line.
`kw.rt.vlm.load_generator(cfg, root) -> Generator` (real model; owner: VLM agent).
`kw.rt.fakes.make(name, cfg) -> Generator` (tests and the check ZIP only; owner: runner agent). Names:
`echo-c6`, `echo-v1h`, `garbage`, `slow`, `raise-some`, `oom-first`, `no-output`, `bad-shape`, `exit`, `hang`;
`fakes.expected_codes(image_id, cfg)` gives the codes an echo fake answers with.
`kw.rt.generator` holds the dataclass, the Protocol and `chunk(items, size)` (owner: runner agent).

### C11. Runner and entry point
`kw.rt.runner.run(input_dir, output_dir, root, started_at=None, hard_stop=False) -> dict` never raises and
always leaves exactly one file, `submission.jsonl`, with one valid line per manifest id.
`submission_template/main.py` calls it and always exits 0 (`hard_stop=True` there: `hard_stop_grace_sec` after
the time budget the run is cut off and what exists is written). Only the runner agent edits `kw/rt/config.py`
(append fields; do not rename).
Raw texts and header probabilities are kept in memory only; with `KW_DEBUG_DIR` set (local runs,
never on the server) the runner also writes `raw.jsonl` there.
`tools/assemble_submission.py --out DIR [--fake-model NAME] [--model-dir P] [--adapter-dir P] [--prompt P] ...`
builds the folder that goes into the ZIP (main.py, README.md, kw/rt, kw_config.json, assets.json, laws.jsonl,
requirements.lock, wheelhouse/).
`tools/pack_zip.py --name NAME --out dist/NAME.zip [the same options] [--allow-fake] [--link copy|hard] [--keep-folder]`
assembles that folder, checks it, writes the ZIP from inside the folder (main.py at the top; entries sorted,
stored without compression, one fixed time and mode, so equal inputs give equal bytes), reads the ZIP back and
checks it again, and writes `NAME.zip.report.json` (size, sha256, configuration, code commit with `+dirty` when
kw/rt or submission_template has uncommitted changes, CRC of every entry). `--check ZIP` checks an existing ZIP.
Exit code 0 = every check passed, 1 = a check failed or packing was impossible (no ZIP is left behind).
A fake model needs `--allow-fake`; such a ZIP is for the kit only and is never uploaded.
The eleven checks (layout, names, links, secrets, imports, lock, wheels, assets, config, size, archive) and what
each prevents: `docs/ZIP_포장과_키트점검.md`.
`tools/kit_check.sh ZIP [--keep-run]` runs one ZIP through `kit_local/run_local.sh` (Docker) and exits 0 only when
the log holds `seed=<n> lock=1`, `Successfully installed`, `종료 코드 0`, `유효 결과 N/N` and `RESULT OK|SKIP`
(on this Mac the kit's last line is `RESULT SKIP` even when main.py fails, so the lines are checked one by one).
`tools/build_v0.sh [--kit | --kit-only] [--keep-run]` builds `dist/v0_public_adapter.zip`: the organiser's base
model, adapter and prompt, unmodified, run by kw/rt with the template's default `kw_config.json`.

### C12. 실험 A: embeddings, probe and its export (wave 2, dev-only)
```
python -m kw.expa.embed run --encoder NAME --source val|png|kit10|bench200 [--device D] [--dtype T] [--variant V] [--limit N] [--no-log]
python -m kw.expa.embed compare --encoder NAME --source S --variant V [--probe PROBE.npz]
python -m kw.expa.run [--name main] [--only VARIANT ...] [--jobs 8] [--boot 2000] [--no-log]
python -m kw.expa.report [--name main]
```
```
data/emb/<encoder>@<revision[:8]>__<preprocessing tag>/<source>[@variant]/   ids.json, meta.json, <feature>.npy (float32)
data/expa/<name>/results.json, tables.md, timings.json
data/expa/<name>/oof/<variant>__<split>.npz     prob (n, 8), fold, pred_nested, image_ids, sample_ids, codes
data/expa/<name>/pred/*.jsonl                   the scored submission lines (C1)
data/expa/<name>/probe_<encoder>__<features>.npz   W (8, d), b, mean, std, thresholds, codes, info
```
Rows follow `data/val/idmap.csv` and are keyed by image_id. Encoders: `qwen3vl4b-tower` (the base model's own
vision tower, CPU only on this Mac), `siglip2-so400m-384`, `siglip2-so400m-naflex576`, `siglip2-so400m-naflex1024`,
`dinov2-reg-large-448`. A probe is a per-code L2 logistic regression on standardised features, fitted with
scikit-learn; `kw.expa.probe.apply_probe(features, model)` and `load_model(path)` need numpy only, which is what
the scoring image has. Scores are computed by `kw.scoring` on lines made with `to_line(codes_override=...)`,
with nested thresholds (chosen without the scored fold). Reference numbers and what they mean: `docs/실험A_결과.md`.
Inside the scoring run the probe is applied by `kw.rt.fusion` on features read from the generation forward
(C9 paragraph "A·B fusion"; GPU 미검증).

## 변경 기록

### 2026-11-28, D1 foundation integration

Where the implemented interface differed from the contract text. The text above now describes the tree;
OPEN marks a difference that is still there.

| Where | Contract text said | The tree has |
|---|---|---|
| Layout, repo root | local git, no remote | a remote `origin` was added and commit d498bfa pushed on 2026-11-28 (outside this integration) |
| Layout, `tools/` | `pack_zip.py` | `assemble_submission.py` (builds the folder), `merge_lora.py`, `make_code_bundle.sh`. OPEN: `pack_zip.py` is an uncommitted working file of its own agent, so the committed tree cannot zip the submission folder yet |
| Layout | the modules of the first plan | also `kw/rt/generator.py`, `kw/rt/fakes.py`, the three JSON files of `kw/rt`, `kw/bench_capture.py`, `kw/train_lora.py`, `kw/infer_val.py`, `kw/tiny_model.py`, `kw/gridstats.py`, `tests/fixtures/`, `tests_w2/`, `monitor/`, `Makefile` |
| Rule 4, tests | one folder, `tests/` | wave-2 tests are in `tests_w2/`, which `pytest.ini` did not list, so plain `pytest -q` skipped the runner end-to-end tests. `testpaths` is now `tests tests_w2` |
| C1 | `Validation(valid, invalid, stray, file_error)`, `KitRun(valid, total, all_valid)` | `Validation` also has `ids` and the properties `n_valid`, `total`, `ok`; `KitRun` has `exit_code`, `valid`, `total`, `stdout` and `all_valid` is a property; `run_kit_script(..., python=None)`. `kw.formatcheck` (CLI, exit codes 0/1/2, `--codes major|all`) had no contract text |
| C3 | no `build_info.json`; nothing about K=3 | `data/val/build_info.json`. Only the K=5 tree exists; K=3 runs read it through `idmap.csv` |
| C4 | one fold file | also `folds_v1_k3_seed42.json`, `load_groups()`, caches under `data/work/splits/` |
| C5 | `score(pred_paths, truth_path, manifest_ids=None)`, no `--idmap` | `idmap_path=None` / `--idmap`; more report keys (listed in C5); `per_code[code]["f1"]` can be None |
| C6 | no layout for the training file | `data/train_fmt/v1/` and `v1/all11/` (listed in C6). The row field `fold` is informational |
| C7 | `to_line(image_id, raw, cfg, laws=None)`, `finalize(manifest_ids, raw_by_id, cfg, laws=None)`, `LawIndex.load(path)` | `cfg=None` in both; `LawIndex.load(path=None, defaults_path=None)`; more summary counters (listed in C7); a CLI |
| C8 | seven keyword arguments | `append(..., notes="", path=None, **extra)`, `add_asset(..., path=None, **extra)` |
| C9 | `kw.rt.header`, `to_line(..., codes_override)`, `finalize(..., codes_by_id)`, header decides the code set | OPEN: none of it is committed. Header lines are ignored and the body decides; `header_probs` is None with the real model. `colab/*.sh` default to `KW_FMT=v1h`, for which no training file exists at this commit |
| C10 | `header_probs: dict \| None` without default | default `None`; optional `last_batch_info`; `generator.chunk`; ten fake names |
| C11 | `run(input_dir, output_dir, root)` | `run(input_dir, output_dir, root, started_at=None, hard_stop=False)` |

Found while integrating (not interface changes):
- `data/train_fmt/v1` had been built before the fold files existed: every row had `fold: null` and `stats.json`
  named no fold file. Rebuilt with `python -m kw.convert build` (and `--include-rare`); only `fold` and the
  statistics changed, no target string. `make verify-data` now compares the folder with a fresh build.
- `tests_w2/test_runner_e2e.py` compared `requirements.lock` with a hard-coded `REPO.parent / "00_원자료"` path
  and skipped the comparison silently elsewhere (Colab). It now goes through `kw.paths.BASELINE_DIR`.
- Two procedures make the Colab code bundle: `tools/make_code_bundle.sh` (tracked files of HEAD; `make code-bundle`)
  and the `zip -r` commands in `docs/실험B_실행.md` section 1 (working tree). Both unpack to the same layout.

### 2026-11-28, wave 2 integration

Differences between the contract text of the D1 integration commit (9c103a1) and what the wave-2 modules
implement. The text above now describes the tree. The three OPEN entries of the table above are closed:
`tools/pack_zip.py` is in the tree, C9 is implemented, and the default `KW_FMT` names a folder that exists.

| Where | Contract text said | The tree has |
|---|---|---|
| Layout, tests | `tests/` and `tests_w2/`, both in `testpaths` | one folder, `tests/` (the eleven files of `tests_w2/` moved, `audit_preload.py` next to its test). `testpaths = tests` |
| Rule 4 | plain `pytest -q` runs everything | 11 tests carry `@pytest.mark.slow` and are left out by default (`addopts = -q -m "not slow"`): 652 of 663 run. `make test-all` runs all. `tests/test_evalinput.py::test_full_rebuild_is_byte_identical` used to wait for `KW_FULL_REBUILD=1`; it is a slow test now |
| Layout, `kw/rt/` | no `header.py`, no `textmode.py` | both exist. `textmode.py` (text modes for the score-decomposition submissions) had no contract text and is not called by the runner; no `kw_config.json` key selects a mode yet |
| Layout, `kw/` | no 실험 A code | `kw/expa/` (embed, probe, run, report), dev-only; contract C12 is new |
| Layout, `tools/` | `pack_zip.py` "in progress" | `pack_zip.py`, `build_v0.sh`, `kit_check.sh` (written during this integration for `make kit-check`), `log_submission.py`, `hf_l4_probe.py`, `hf_jobs_probe.sh` |
| Layout, `prompts/`, `experiments/` | two prompts; two log files | five prompts (`v1`, `v1_all11`, `v1c`, `v1_h`, `v1c_h`); also `submissions.csv` and `hf_probe/` |
| C6, training files | `build [--include-rare] [--out DIR]`, one folder `data/train_fmt/v1` | `--format c6\|v1h`, `--prompt v1\|v1c`, `--margin N`; folders `data/train_fmt/<format>_<prompt>` with the extra row fields `format`, `fold_k3`, `fold_k5`; subcommands `prompts`, `facts`, `analyze` |
| C9, training folder | "`data/train_fmt/<v1h folder>`", Colab default `KW_FMT=v1h` | the folder is `v1h_v1c` (format v1h + compressed prompt `v1c_h`); a folder named `v1h` is never written. The default `KW_FMT` of the three `colab/run_*.sh` scripts and of `notebooks/02_expB_lora.ipynb` was changed to `v1h_v1c`, and run names became `expB_v1h_v1c_f<fold>` |
| C9, `kw.rt.header` | `header_codes(cfg)`, `build_header(codes)`, `parse_header(text, cfg)`, `decision_steps(tokenizer, cfg)` | `cfg=None` everywhere; `build_header(codes, cfg=None)` raises ValueError for a code without a header line; `header_token_count(tokenizer, cfg=None)` is new; parsing itself lives in `kw.rt.postprocess.split_header(text, codes)` because `header.py` imports `postprocess`, not the other way round |
| C9, post-processing | header-Y fills, header-N drops | also: all N wins over body items; at most three codes when four or more are Y (body-backed codes first); forgiving reading (order, case, yes/no, text around the lines, first 4,000 characters, before the first "{"); six new summary counters and the parse level `header_only` (listed in C7) |
| C9, `codes_override` | "an externally decided code set" | accepted shapes are list, tuple, set and `{code: bool}`; anything else is ignored and counted (`n_override_ignored`); it takes precedence over the header |
| C9, `header_probs` | "`kw.rt.vlm` returns `header_probs=None`" (status note) | read from the logits at the decision steps when the text starts with a complete header, else None |
| C11, packing | "`tools/pack_zip.py`, which is still being written" | CLI, the eleven checks, reproducible bytes, `report.json`, exit codes (listed in C11); `kit_check.sh` and `build_v0.sh` |
| C8 | every experiment run appends a line | `make expa` and the other `make` checks pass `--no-log` or a temporary `--log-file`: a rerun of a logged experiment adds no line. `python -m kw.expa.run` without `--no-log` appends one line per variant and split (30 lines for a full run) |

Found while integrating (not interface changes):
- The converter writes `data/train_fmt/v1h_v1c/` while the Colab scripts looked for `data/train_fmt/v1h/`: the first
  `bash colab/run_expB.sh 0` would have stopped with "없습니다". Fixed by the new default (row "C9, training folder").
  Rehearsed on this Mac with the tiny model and no `KW_FMT`: `run_preflight.sh` (PREFLIGHT_VERDICT PASS),
  `run_expB.sh` (348 steps, resumed from the preflight's step 3, epoch-1 saved) and `run_infer_val.sh`
  (INFER_VAL_EXIT 0, 유효 결과 24/24).
- `docs/실험B_실행.md` named `prompts/system_prompt_v1h.txt`, a file that was never written; it now names
  `system_prompt_v1c_h.txt` and the `v1h_v1c` folder.
- `make convert` and `make verify-data` knew only `data/train_fmt/v1`; both now cover the four
  `<format>_<prompt>` folders as well (all five equal a fresh build at this commit).
- `tests/test_vlm_tiny_e2e.py` still carries a stand-in for `kw.rt.header` from the time the module did not
  exist. It is dead code now (the fixture takes the real module) and was left in place.
- `submission_template/kw_config.json` keeps `max_new_tokens: 900`, the right value for v0 (the baseline's
  answer format). A ZIP with a v1h adapter should set 465 through `--config-json` (`docs/형식_v1h.md` section 4);
  nothing enforces this.

### 2026-11-28, header thresholds (Q3)

| Where | Contract text said | The tree has |
|---|---|---|
| C9, header thresholds | the model always writes its own header; thresholds only through `codes_override` | `RuntimeConfig.header_thresholds` (empty = unchanged): `kw.rt.vlm` writes the header from `p_yes(y, n) >= threshold` with the probe's logits of the same step; `kw.rt.header` gains `header_template_ids`, `threshold_value`, `effective_thresholds`, `threshold_codes`; the runner and `kw.infer_val` pass `threshold_codes` as `codes_by_id` for photos with `header_probs`; `kw.expa.probe.decide` now ranks by p / max(t, 1e-9) like `threshold_codes` (a threshold of 0 used to give an infinite or NaN ratio; only rows with a threshold below 1e-9 and more than three passing codes can change, and the probe models stored under `data/expa` have thresholds of 0.17 and up); the runner reports `header_forced`; `check_config` and `pack_zip` refuse bad settings and non-v1h models; `tools/forced_exactness.py` measures the conditioning caveat (paragraph "Header thresholds (Q3)" in C9) |

### 2026-11-28, A·B fusion in the runtime (GPU 미검증)

| Where | Contract text said | The tree has |
|---|---|---|
| C9, A·B fusion | the probe is applied offline only (C12 "Not built yet") | `RuntimeConfig.fusion_probe` / `fusion_weight_a` (appended; "" = off, byte-identical outputs): `kw.rt.vlm` hooks the generation model's vision tower (last block, merger) in the prefill, `kw.rt.fusion` (numpy only, = `apply_probe`) gives pA, ForceHook decides `w * pA + (1 - w) * pB >= threshold`; `GenOut.probe_probs` / `fused_probs` appended (C10); runner and `kw.infer_val` rank with `fused_probs`; failures fall back to pB per row; `tools/forced_exactness.py --fused`; `assemble_submission --fusion-probe`; `pack_zip` checks the shipped probe (paragraph "A·B fusion" in C9). Not run on a GPU |
| C9, A·B fusion (review fixes) | a row whose features are not finite falls back; an unloadable probe turns fusion off | `kw.rt.fusion.probe_rows` also tests the features (an infinite one gave a finite pA of 0 or 1); `load_probe` raises only ProbeError (a too-deep `info` raised RecursionError); `probe_pixels` never raises (JSON Infinity raised OverflowError through `load_generator`) and needs two positive ints; `setup_fusion` turns any exception into fusion off with a note; `pack_zip` refuses a probe without a recorded pixel range, reports a model folder without config.json instead of raising, and scans the text arrays of an `.npz`. Not run on a GPU |
| C9, Q15 per-code fusion | every probe code is decided by `w * pA + (1 - w) * pB` | `RuntimeConfig.fusion_mode` ("prob" \| "logit") and `fusion_codes` (appended after `fusion_weight_a`; defaults byte-identical): log-odds fusion as `kw.expb_judge.percode_logit` and B-only codes, through `kw.rt.fusion.fused_value` for the runtime and `tools/forced_exactness.py`; `KW_FUSION_MODE` / `KW_FUSION_CODES`; `assemble_submission` and `pack_zip` refuse bad settings (paragraph "Q15 per-code fusion" in C9). Not run on a GPU |

### 2026-11-28, text mode augment (Q19)

| Where | Contract text said | The tree has |
|---|---|---|
| Layout, `textmode.py` | "Not called by the runner yet" | `kw.rt.runner._apply_text_mode` applies `RuntimeConfig.text_mode` to the finalized lines before `write_submission`; any exception writes the normal lines |
| `kw.rt.textmode` | modes `normal`, `min_text`, `no_refs`, `min_scene` | also `augment` (Q19; 01_리서치/21_문장점수_개선안.md 8절 시험 1 ①+②, ③ left out per its 검증 메모): ① evidence without any of the 17 outcome cues gets the outcome sentence of its code (`other`: subtype equipment / excavation / structure / rebar / fallback by evidence words); ② prevention without any measure noun of a cited article gets that article's paraphrased measure (8 articles: 제3·4조의2·14·43·52·87·241·301조; skipped for `other` about equipment or excavation citing 제52조). Only appends `" " + sentence`, only after a text that ends a sentence and only when the result stays within 240 / 480 code points; everything else in the line stays byte-identical. A line whose augmentation raises, changes another field or fails `check` (the runner passes `postprocess.line_problem`) is kept unchanged. `apply(lines, mode, check=None)`; `describe(summary)` is the log line; the summary adds `evidence_appended`, `prevention_appended` and the skip counters |
| `tools/assemble_submission.check_config` | text_mode unchecked | `check_text_mode`: a value outside `textmode.MODES` is refused before packing ("" counts as normal) |

Checked on B's out-of-fold outputs (1,045 photos, 562 items): ① 526, ② 103 (27 `other` items skipped), every line equal to
the original once the two texts are blanked, `kw.formatcheck` 1045/1045; v1b rehearsal bench200 (211 items): ① 197, ② 58.
Tests: `tests/test_textmode_augment.py`, the `augment` case of `tests/test_text_mode_runner.py` and `tests/test_textmode.py`.

Generative-AI note for the final report (규정 231행 「생성형 AI·코딩 도구로 코드 작성」: 사용 범위 기재). The 20 fixed sentences
of `augment` (7 outcome sentences, 5 for the `other` subtypes, 8 article measures) and its keyword lists were drafted by a
generative AI (Anthropic Claude, research step of 2026-11-28 for 21번 문서, its prototype `variant_proto.py`) and are used
verbatim; the measures paraphrase the provided laws.jsonl. The mode's code and tests were written with Claude Code. No
photo or label is used to build the sentences at run time. They are fixed output sentences, not training labels, so
규정 235행 (labels or explanations for training made with an external LLM) should not apply; whether to mention them
there as well is the owner's call.

### 2026-11-28, reading text modes min_evidence and min_lowconf (Q19, Q8 ③ ④)

| Where | Contract text said | The tree has |
|---|---|---|
| `kw.rt.textmode` | modes up to `augment` | also `min_evidence` (every hazard item's evidence becomes `MIN_TEXT` "."; prevention, references and no_visible_hazard lines unchanged) and `min_lowconf` (r = P(Y) / max(threshold, 1e-9) per hazard item, the number `header.threshold_codes` ranks with; items with r strictly below the median r of all ranked items of the run get evidence and prevention `MIN_TEXT`). Status, codes, order, risk levels and references stay byte-identical in both; a line that raises or that `check` rejects keeps its normal text. `apply(lines, mode, check=None, probs=None, thresholds=None)`: `probs` is {image_id: {code: P(Y)}}, `thresholds` is `header.effective_thresholds(cfg)`; min_lowconf without thresholds raises ValueError. Edge cases: ties with the median are kept (strictly below only; `statistics.median`, so an even count takes the mean of the two middle values and blanks exactly half when all r differ); an item whose photo has no recorded probabilities, whose code has no finite number in them (bool, string, NaN, inf excluded) or whose code has no threshold is not ranked, not counted in the median and kept (`items_unranked`); no ranked item (zero items included) changes nothing (`median_ratio` None). The summary adds `items`, `items_changed`, `lines_changed`, `lines_kept_on_error`, and for min_lowconf `items_ranked`, `items_unranked`, `median_ratio`, `items_below_median` |
| `kw.rt.runner` | `_apply_text_mode(cfg, lines, check)` | `_write` also passes `probs=_text_mode_probs(run, raw_by_id)` (None unless text_mode is min_lowconf): per photo the numbers `_threshold_codes` ranks (fused_probs when A·B fusion is applied and recorded, else header_probs), taken whether or not the header was forced. Text modes already run at every write (the fallback file, the final write, the hard stop), so the median covers every photo answered by then; the final write covers the whole run. Normal mode: unchanged code path, byte-identical output |
| `tools/assemble_submission.check_text_mode` | refuses an unknown text_mode | also refuses `min_lowconf` without `header_thresholds` (pack_zip uses the same check) |
| `tools/make_v1_config.py` | builds a tag from a judge result | `--from-tag T --text-mode M` copies `colab/v1/T.json` and changes only the tag and the normal submission's text_mode (checked by `check_config`); `colab/v1/v1b_mev.json`, `v1b_mlc.json`, `v1b_aug.json` are v1b with `min_evidence`, `min_lowconf`, `augment` |

Checked offline (no GPU) with v1b's shipped thresholds: v1b L4 rehearsal bench200 `out_bench_normal_a` with the P(Y) of
`dbg_bench_normal_a/raw.jsonl` (211 items; the output codes are `threshold_codes` of those P(Y)): min_evidence changes 211/211
items, min_lowconf 102/211 (48.3%, median r 2.138, 4 items tie with it). B's unforced out-of-fold outputs (1,045 photos,
562 items) with the P(Y) of the same runs: min_evidence 562/562, min_lowconf 277/562 (49.3%, median 2.590, 16 ties). In all four
the lines are byte-identical once evidence and prevention are blanked, no_visible_hazard lines are unchanged and
`kw.formatcheck` passes (200/200, 1045/1045). Tests: `tests/test_textmode_readmodes.py`, the `min_evidence` case and
`test_min_lowconf_end_to_end` of `tests/test_text_mode_runner.py`, `tests/test_textmode.py`.

### 2026-11-28, gate B: out of memory as a plain RuntimeError

No interface change. `runner.is_memory_error` already reads the message ("CUDA out of memory", "out of memory",
`CUBLAS_STATUS_ALLOC_FAILED`, `cudaErrorMemoryAllocation`) as well as the class name, and `_generate` halves any batch that
raises; a memory shortage also lowers `size_limit` for later batches. `kw.rt.vlm.generate` re-raises a batch failure of
several photos as `RuntimeError("generate: <type>: <message> (at …)")`, so a plain `RuntimeError("CUDA out of memory. …")`
reaches the runner as a memory shortage; a single photo cannot be split and gets its error in `GenOut.error` (a fallback
line, as with torch's `OutOfMemoryError`, which is raised and marked failed). Tests:
`test_plain_runtime_error_saying_cuda_out_of_memory_halves_the_batch` (`tests/test_runner_e2e.py`, through main.py and the
forked child, output byte-identical to a run without the error) and
`test_plain_runtime_error_saying_out_of_memory_reaches_the_runner_as_memory` (`tests/test_vlm_tiny_e2e.py`).

### 2026-11-29, text mode caselib (지금_할_일.md 제출 갈래 2번)

| Where | Before | After |
|---|---|---|
| `kw.rt.textmode` | modes up to `min_lowconf` | also `caselib`: a hazard item whose first reference is a law article and whose (code, that article id) is in the casebook gets the casebook's prevention, and its references become that first reference alone. Every other item, evidence, status, codes and their order, risk levels, scene_evidence and no_visible_hazard lines stay byte-identical; a line that raises or that `check` rejects keeps its normal text. `load_casebook(path or object)` -> {(code, article): prevention}; it refuses a missing case list, a code not matching `[a-z_]+`, an article not of the `OSH-N` / `OSH-N-M` form kw.rt.laws writes, a prevention that is not a trimmed single-line text of 1..480 characters, and a repeated (code, article). `apply(..., casebook=None)`; caselib without a casebook raises ValueError. The summary adds `items`, `items_in_casebook`, `items_changed`, `references_trimmed`, `lines_changed`, `lines_kept_on_error` |
| `kw.rt.config.RuntimeConfig` | — | appended `caselib_file: str = ""` (casebook JSON relative to the submission root, read only when text_mode is caselib) |
| `kw.rt.runner` | `_apply_text_mode(cfg, lines, check, probs)` | `_load_casebook(run)` after the statute index (caselib only; a missing or malformed file leaves `run.casebook` None and the text mode then writes the normal lines with a warning); `_write` passes `casebook=run.casebook`. Other modes: unchanged code path |
| `tools/assemble_submission.py`, `tools/pack_zip.py` | `--fusion-probe` | also `--caselib P`: copied byte for byte to the config's `caselib_file`, validated with `load_casebook`; `check_text_mode` refuses caselib without `caselib_file` and `caselib_file` with another mode; `caselib_file` must be a relative path inside the submission; pack_zip re-reads it from the ZIP |
| `tools/make_v1_config.py` | `--from-tag T --text-mode M` | for `caselib` also sets `config.normal.caselib_file = "caselib.json"` and `caselib_src = "submission_v1t/caselib_v1.json"`; `colab/v1/v1b_cl.json` is v1b with caselib |

The casebook `submission_v1t/caselib_v1.json` is a byte copy of `03_계획/사례집_v1.json` (sha256 e7e48126…, 45 cases).
Generative-AI note (규정 231행): its 45 prevention sentences were written by a generative AI (Anthropic Claude, planning
session, 2026-11-29) from the provided laws.jsonl articles and are used verbatim; this code was written with Claude Code.
Checked offline (no GPU): the v1b rehearsal bench200 output (211 items) and B's out-of-fold outputs (1,045 photos, 562
items) change 100% of hazard items, because the runtime cites one fixed article per code there, so only 8 of the 45 cases
are used (slip_trip 제3조, fall_height 제43조, other 제52조, struck_by_lifting 제14조, fire 제241조, caught 제87조,
electrical 제301조, chemical 제4조의2); evidence, codes, risk levels, status and no_visible_hazard lines are byte-identical,
`postprocess.line_problem` passes every line, the longest prevention is 154 characters. Tests: `tests/test_textmode_caselib.py`.

### 2026-11-29, Q21 8B probe and text mode caselib2 (분류 갈래: 8B 판, 사례집 v2)

| Where | Before | After |
|---|---|---|
| `kw.rt.fusion` | `load_probe` refused any `encoder` other than `qwen3vl4b-tower` | also accepts `qwen3vl8b-tower` (`ENCODERS`); `probe_pixels` reads `info.encoders[<the probe's encoder>].preproc`. The probe width is still checked against the hooked tower (`hidden_size + out_hidden_size`: 4B 1024+2560, 8B 1152+4096), so a 4B/8B mix-up turns fusion off with a note. 4B probes and configs behave as before (independent review of 190a4e6) |
| `kw.rt.textmode` | modes up to `caselib` | also `caselib2` (`CASELIB2`, `CASEBOOK_MODES`): per hazard item the first case of its code (casebook order) whose `match` holds on the item's evidence (`any`: one word present, `all`: one word of every group, `not`: none present); a text case sets `prevention` to the case text and `references` to the case's 1-2 law articles in order (not cut to `max_refs`); a `keep` case, no match, or an evidence equal to one of `generic` leaves the item. Evidence, codes and order, risk levels, status, scene_evidence and no_visible_hazard lines stay byte-identical; a line that raises or that `check` rejects keeps its normal text. `apply(..., generic=())`; `load_casebook2(path or object)` -> `{"version": 2, "by_code", "articles", "n"}` (refuses: no case list, a repeated or malformed id, a code not in `ALL_CODES`, a match without any/all or with an empty or non-string word or an unknown key, an action other than "keep", a text case whose prevention is not a trimmed single line of 1..480 characters or whose articles are not 1-2 distinct OSH ids with `article == articles[0]`); `load_casebook_for(mode, source)` reads `caselib` only from a file that is not `"version": 2` and `caselib2` only from one that is; `casebook_articles`, `casebook_size`, `choose_case`. `caselib` and `load_casebook` are unchanged (v1b_cl can be rebuilt) |
| `kw.rt.runner` | `_load_casebook` for caselib | for caselib and caselib2 through `load_casebook_for`; `_apply_text_mode` passes `generic = postprocess.GENERIC_EVIDENCE` values for caselib2. A missing, malformed or wrong-version casebook leaves `run.casebook` None and the normal lines are written (checked through main.py: deleted, truncated, v1 and `[]` casebooks give rc 0 and bytes equal to the normal run) |
| `tools/assemble_submission.py`, `tools/pack_zip.py` | caselib only | `caselib_file` with either casebook mode; the casebook is loaded by `load_casebook_for` (mode/version mismatch refused); every casebook article must be in the shipped statute file (assemble, and now also `pack_zip --check` on an existing tree) |
| `tools/make_v1_config.py` | caselib | `caselib2` sets `caselib_file = "caselib.json"` and `caselib_src = "submission_v1t/caselib_v2.json"` |

The casebook `submission_v1t/caselib_v2.json` is a byte copy of `03_계획/사례집_v2.json` (sha256 43e3db95…, 47 cases, one
keep rule). Generative-AI note (규정 231행): its sentences and keyword lists were written by a generative AI (Anthropic
Claude Opus, Claude Code session of the 문장 갈래, 2026-11-29) from the provided laws.jsonl; this code was written with Claude
Code. Checked offline (no GPU): on B's 3-fold outputs (1,045 photos) the mode equals the 문장 갈래 reference
`02_검증/사례집_v2_도구/select_v2.py` line for line: 562 items, 537 rewritten, 21 without a case, 4 under the keep rule; the
independent review found the same on 6,327 local lines (2,551 items rewritten, 1,491 with two references), every changed
line passes `postprocess.line_problem` and the kit schema, and the old modes give identical outputs. Tests:
`tests/test_textmode_caselib2.py`.

### 2026-11-30, text mode caselib2_outcome (outc27, gated by the header P(Y))

| Where | Before | After |
|---|---|---|
| `kw.rt.textmode` | modes up to `caselib2` | also `caselib2_outcome` (`CASELIB2_OUTCOME`, in `CASEBOOK_MODES` and `CASEBOOK2_MODES`): caselib2, and for an item whose chosen text case has an `outcome` sentence, that sentence is appended to the evidence (one space) when the evidence has no `OUTCOME_CUES` word, ends a sentence, the joined text fits 240 characters, and, with `outcome_min_prob` > 0, the photo's recorded P(Y) of that code (`recorded_prob`: a finite real number) is at least `outcome_min_prob`. No usable P(Y) under a gate: no sentence. `outcome_gate` refuses a gate outside [0, 1] (bool, NaN, infinities, strings) with ValueError. Prevention, references and everything else are exactly caselib2's; the model's evidence stays in front, never cut. `load_casebook2(source, outcome=False)`: `outcome=True` also keeps and checks the `outcome` field (trimmed single line ending a sentence, at most 240 characters, never on a keep case); caselib2 still reads exactly what it read. `casebook_outcomes(book)`. Summary adds `outcome_min_prob`, `evidence_appended`, `evidence_has_outcome`, `evidence_no_outcome_text`, `skipped_over_limit`, `skipped_no_sentence_end`, `skipped_no_prob`, `skipped_below_min_prob` (the gate is checked last, so its counts are items the text rule would have appended) |
| `kw.rt.config.RuntimeConfig` | — | appended `outcome_min_prob: float = 0.0` (0.0 = no gate) |
| `kw.rt.runner` | probabilities for min_lowconf only | `_text_mode_probs` also for caselib2_outcome (the numbers `_threshold_codes` ranks); `_load_casebook` reads its casebook; `_apply_text_mode` passes `probs` and `cfg.outcome_min_prob`. A bad gate makes the mode fail and the normal lines are written |
| `tools/assemble_submission.py`, `tools/pack_zip.py` | casebook modes caselib, caselib2 | `check_text_mode`: `outcome_min_prob` in [0, 1] and non-zero only with caselib2_outcome; a caselib2_outcome casebook must hold at least one outcome sentence (assemble, and `pack_zip` on the tree), and `pack_zip.check_config` also needs exactly one assets.json data entry naming the shipped casebook file with its sha256 in the revision (`assemble_submission.declares_casebook`; covers `pack_zip --check`, `check_zip` and `colab/rehearse_v1.sh`); the version and statute-article checks cover the new mode through `load_casebook_for`, whose outcome check refuses the kit schema's forbidden characters (U+0000-U+001F, U+007F-U+009F, U+2028, U+2029) and lone surrogates |
| `tools/make_v1_config.py` | caselib, caselib2 | `caselib2_outcome` sets `caselib_file`, `outcome_min_prob = 0.5` and `caselib_src = "submission_v1t/caselib_v2_outcome.json"` |
| `big/assemble27.py` | text mode caselib2, `caselib_v2.json` | `caselib2_outcome`, `outcome_min_prob` 0.5, `caselib_v2_outcome.json` (`kw_config`); refuses an assets.json whose caselib.json entry does not name the shipped casebook's sha256. `README27.md`, `assets27.template.json` describe it. The first 27B ZIP (caselib2) is rebuilt from 9fe539c with the untracked inputs listed in `02_검증/토큰개선_20261130/repro_train/` (3f7b950 changed `big/exl3gen.py` and `exl3_config.json`) |

The casebook `submission_v1t/caselib_v2_outcome.json` (sha256 22450102…) is `03_계획/사례집_v2.json` with the unused
`outcome_proposal` fields dropped and one `outcome` sentence per text case (46), from
`02_검증/토큰개선_20261130/outc27/casebook_v2_outcome.json` with its `author_note` corrected (the match words were chosen by
reading training-label evidence and model outputs, not from the statute), the gate added to `rule`, and the outcome of 10
cases reworded after review (ST-FLOOR, ST-PASS, CM-ROTATE, CM-SAW, FE-HOT, FH-ROOF, OT-DEMO, OT-TIP, SL-FORK, CH-DUST: no
floor object, mechanism or object the evidence may lack; same match words, so the same items get a sentence). Generative-AI
note (규정 231행): the outcome sentences were written by a generative AI (Anthropic Claude Opus, Claude Code outc27 work,
2026-11-30) from the cited laws.jsonl articles and plain causality, the 10 rewordings by an independent Claude Opus review
that read the 27B outputs they join; nothing comes from the KOSHA accident white papers. The
gate value 0.5 is fixed, not fitted (outc27 verify/1_reproduce, 1_risk: out-of-fold precision of appended items 81.2%
against 73.3% ungated). Checked offline (no GPU, 02_검증/토큰개선_20261130/통합): every older mode gives the same bytes
before and after on 27B bench200 strict1/strict2 and the 4B 3-fold outputs, caselib2 still rebuilds the shipped
`submission_strict{1,2}.jsonl` byte for byte; at 0.5 the 27B strict1 run appends 120 of 174 items (23 held by the gate),
0.0 appends 143; every line passes `kw.formatcheck`. Tests: `tests/test_textmode_caselib2_outcome.py`.
