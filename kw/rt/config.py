"""Runtime configuration shared by post-processing and the submission entry point.

Inference-safe: standard library only. Shipped inside the submission ZIP.
The scoring server gives no way to pass environment variables, so every switch lives in
`kw_config.json` next to main.py. Environment variables named KW_* override the file and
exist for local tests only.
"""

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

EVIDENCE_MAX = 240       # hazards.<code>.evidence and scene_evidence (rules: 필드 정의)
PREVENTION_MAX = 480     # hazards.<code>.prevention
MAX_HAZARDS = 3          # 4 or more -> that photo is scored 0
MAX_REFERENCES = 3


@dataclass
class RuntimeConfig:
    # --- label space -------------------------------------------------------------
    # False (default): confined_space / drowning_inundation / thermal_weather are never written.
    # Flip to True to restore all 11 codes (plan section 6 revisits this on D7).
    include_rare_codes: bool = False
    # --- post-processing ---------------------------------------------------------
    max_hazards: int = MAX_HAZARDS
    max_refs: int = 1                     # references per hazard (baseline behaviour is 1; D6 decides)
    # --- generation --------------------------------------------------------------
    model_dir: str = "base_model"         # relative to the submission root
    adapter_dir: str = "adapter"          # "" = no adapter
    prompt_file: str = "system_prompt.txt"
    batch_size: int = 16
    max_new_tokens: int = 900
    max_pixels: int = 384 * 32 * 32
    min_pixels: int = 128 * 32 * 32
    # --- time budget (rules: 패키지 설치부터 결과 저장까지 Public 30분 · Private 60분) ---
    public_limit_sec: int = 1800
    private_limit_sec: int = 3600
    public_max_images: int = 200          # more photos than this -> assume the private limit
    install_allowance_sec: int = 180      # install time is invisible to main.py; reserve it
    safety_margin_sec: int = 240
    time_budget_sec: int = 0              # > 0 overrides the automatic budget (tests)
    # --- test hooks --------------------------------------------------------------
    fake_model: str = ""                  # "" = real model; otherwise a fake-model name (tests only)
    # --- runner (wave 2; appended, existing names never change) --------------------
    allow_cpu: bool = False               # real model without CUDA: False = every photo gets a fallback line
    laws_file: str = "laws.jsonl"         # statute file, relative to the submission root
    max_new_tokens_floor: int = 200       # max_new_tokens is lowered down to this when time runs short
    finish_reserve_sec: int = 5           # held back for post-processing and the final write (at most 5% of the budget)
    image_pixel_limit: int = 150_000_000  # photos with more pixels are not decoded (largest training photo: 34M)
    use_measured_install: bool = False    # True: use the venv's age instead of install_allowance_sec when it can be read
    fake_import_check: bool = False       # fake path also imports torch, transformers, peft and prints their versions
    fake_sleep_ms: int = 1000             # "slow" fake: sleep per generate() call
    hard_stop_grace_sec: int = 120        # main.py only: this long after the budget the run is cut off with what it has (0 = off)
    # --- read by kw.rt.vlm (appended for it; the defaults are the ones it falls back to) ---
    user_text: str = ""                   # "" = the user sentence recorded with the adapter, else the baseline's
    pool_below: int = 0                   # > 0: same-grid leftovers smaller than this are pooled into padded batches
    # --- runner, wave 2 fixes (appended) ------------------------------------------------
    isolate_generation: bool = True       # main.py only: model and generate() run in a forked child, so a crash or a hang costs that child only
    # --- header thresholds (Q3 of 03_계획/모델개선_운영계획.md; appended) -----------------------
    # {code: threshold}. Empty = the model writes its own Y/N header (unchanged behaviour). Non-empty =
    # kw.rt.vlm writes the header itself: " Y" when P(Y) >= threshold (P(Y) over the two tokens " Y"/" N",
    # the number recorded as header_probs), and the JSON body is then generated after that fixed header.
    # Codes left out get 0.5. Values must be numbers in [0, 1]; others fall back to 0.5 with a note
    # (kw.rt.header.effective_thresholds), and tools/assemble_submission.py refuses them before packing.
    header_thresholds: dict = field(default_factory=dict)
    # --- score-decomposition submissions (03_계획/제출_역추정_계획.md; kw.rt.textmode) ---
    text_mode: str = "normal"             # normal | min_text | no_refs | min_scene | augment | min_evidence | min_lowconf
                                          # | caselib | caselib2 | caselib2_outcome | caselib2_refs (min_lowconf needs header_thresholds,
                                          # the caselib modes need caselib_file); codes and risk levels never change
    # --- A·B fusion (appended; GPU 미검증) ----------------------------------------------------
    # Path of a 실험 A probe (.npz, relative to the submission root). "" = off (unchanged behaviour).
    # Set: kw.rt.vlm applies the probe to the vision-tower features of the generation forward (pA) and
    # decides each probe code with fusion_weight_a * pA + (1 - fusion_weight_a) * P(Y) >= header threshold
    # (kw.rt.fusion). Without header_thresholds the values are only recorded (offline checks).
    fusion_probe: str = ""
    fusion_weight_a: float = 0.5
    # --- Q15 per-code fusion (appended; GPU 미검증; kw.rt.fusion.fused_value) -----------------------------
    # "prob" = the weighted mean above (unchanged); "logit" = sigmoid(w * logit(pA) + (1 - w) * logit(P(Y)))
    # with p clipped to [1e-9, 1 - 1e-9]. fusion_codes: [] = every probe code is fused (unchanged); else only
    # the listed codes are, and every other header code is decided by P(Y) alone. Both need fusion_probe.
    fusion_mode: str = "prob"
    fusion_codes: list = field(default_factory=list)
    # --- text mode caselib (appended; kw.rt.textmode.load_casebook) -------------------------------------------
    # Casebook file (JSON, relative to the submission root) of fixed prevention sentences keyed by (code, article).
    # "" = none (unchanged behaviour). Read only when text_mode is "caselib", "caselib2", "caselib2_outcome" or "caselib2_refs".
    caselib_file: str = ""
    # --- text mode caselib2_outcome (appended; kw.rt.textmode, 02_검증/토큰개선_20261130/outc27) -------------------------
    # Gate of the appended outcome sentence: 0.0 = none (every item the rule allows). Above 0 = only items whose
    # recorded header P(Y) for that photo and code is at least this; an item without a finite P(Y) gets none.
    # A number in [0, 1], set only with text_mode "caselib2_outcome" (tools/assemble_submission refuses others;
    # at run time a bad value makes the text mode fail and the normal lines are written). The 27B ZIP sets 0.5.
    outcome_min_prob: float = 0.0

    @classmethod
    def load(cls, path=None):
        """Read kw_config.json if present, then apply KW_<FIELD> environment overrides."""
        values = {}
        if path is not None and Path(path).is_file():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("kw_config.json must contain a JSON object")
            known = {f.name for f in fields(cls)}
            unknown = sorted(set(data) - known)
            if unknown:
                raise ValueError(f"unknown config keys: {unknown}")
            values.update(data)
        for f in fields(cls):
            raw = os.environ.get("KW_" + f.name.upper())
            if raw is None:
                continue
            if f.type in (bool, "bool"):
                values[f.name] = raw.strip().lower() in ("1", "true", "yes", "on")
            elif f.type in (int, "int"):
                values[f.name] = int(raw)
            elif f.type in (float, "float"):
                try:
                    values[f.name] = float(raw)
                except ValueError:
                    raise ValueError(f"KW_{f.name.upper()} is not a number ({raw!r})") from None
            elif f.type in (dict, "dict"):
                try:
                    values[f.name] = json.loads(raw)
                except ValueError as exc:
                    raise ValueError(f"KW_{f.name.upper()} is not valid JSON ({exc})") from None
                if not isinstance(values[f.name], dict):
                    raise ValueError(f"KW_{f.name.upper()} must be a JSON object, got {type(values[f.name]).__name__}")
            elif f.type in (list, "list"):
                try:
                    values[f.name] = json.loads(raw)
                except ValueError as exc:
                    raise ValueError(f"KW_{f.name.upper()} is not valid JSON ({exc})") from None
                if not isinstance(values[f.name], list):
                    raise ValueError(f"KW_{f.name.upper()} must be a JSON list, got {type(values[f.name]).__name__}")
            else:
                values[f.name] = raw
        return cls(**values)
