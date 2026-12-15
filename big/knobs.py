"""knobs.json: every p10 switch of the 27B runtime in one file next to main.py (big-p10, 12/02).

The planner's redesign (02_검증/다음개선_조사_20261201/p10_design.md section 3) ships one ZIP and changes only this
file between submissions (tools/swap_knobs.py rewrites it in place). Absent, empty, whitespace or {} means off: main.py
then runs exactly the code of today (no new import, no new file read), so the output is byte-identical.

Contract (version 1). Every key is optional; anything not listed makes the whole file off (one note, nothing applied:
a partial set is a configuration nobody measured).

    {"kw":   {RuntimeConfig field: value},          overlay on kw_config.json (KW_KEYS)
     "exl3": {exl3gen setting: value},              overlay on exl3_config.json (EXL3_KEYS)
     "gen":  {"weight": 1.0},                       the generation member (the folder's adapter_dir, cfg.max_pixels)
     "members": [                                   header-only members, at most 2, run before the generation pass
         {"name": "b0", "adapter_dir": "adapter_b0", "max_pixels": 393216, "weight": 1.0}],
     "cascade": {"fraction": 0.5},                  the LAST member only on that fraction of photos: the ones whose
                                                    blended margin without it is smallest (data-only, per call)
     "knn": {"corpus": "knn/corpus.npz", "tower": "knn/siglip2", "k": 10, "temp": 0.05, "eps": 0.02,
             "dtype": "float16" | "float32"},       dtype optional (absent = float16 on CUDA); with the classifier's, equal
     "classifier": {"manifest": "cls/manifest.json", "dtype": ...},
     "blend": {"members": 0.7, "knn": 0.3, "classifier": 0.0},
     "thresholds_single": {code: p},                decision thresholds of a photo that misses a term (generation
                                                    member alone, the shipped single-member values)
     "max3_rank": "ratio" | "margin",               how more than 3 passing codes are cut (header.threshold_codes)
     "plan": {"sec_gen": 2.85, "sec_hdr": {"393216": 2.37, "1048576": 2.88}, "sec_switch": 0.5,
              "fixed": 60.0, "terms": 120.0, "gen_margin": 1.25}}

Decision for code c (exl3gen, at the header's decision step, float64):
    L_c = sum_i w_i * z_ic / sum_i w_i      z_ic = clip(logit_Y - logit_N, +-LOGIT_CLIP) of member i (generation member
                                            included, live; header members from their pass)
    K_c = logit(eps + (1 - 2 eps) * Q_c)    Q = the k-nearest-neighbour label mean (big/vision_terms27.py)
    C_c = the classifier's log-odds (mean over its members)
    z_c = blend.members * L_c + blend.knn * K_c + blend.classifier * C_c
    Y iff sigmoid(z_c) >= header_thresholds[c]  (kw overlay; the thresholds fitted on the blended 3-fold OOF)
The record's header_probs is sigmoid(z); a photo missing any term is decided by its generation member alone against
thresholds_single (decision_mode "single:<why>", decision_thresholds recorded).

encode() is the one serialisation the assembly and the in-place swap share: canonical JSON padded with spaces to
SLOT bytes, so a swapped ZIP equals a fresh pack with the same knobs.
"""
import json
import math
from pathlib import Path

SLOT = 8192
NAME = "knobs.json"
LOGIT_CLIP = 13.815510557964274           # log((1 - 1e-6) / 1e-6): the clip of the evidence scripts (e1.py lg)
MAX_MEMBERS = 2
KW_KEYS = {"header_thresholds": dict, "install_allowance_sec": int, "safety_margin_sec": int, "hard_stop_grace_sec": int,
           "max_hazards": int, "batch_size": int, "max_pixels": int, "max_new_tokens": int, "text_mode": str,
           "outcome_min_prob": float}
EXL3_KEYS = {"prefill_cooldown": int, "shared_chunk_size": int, "recurrent_checkpoint_interval": int,
             "prefix_prime": bool, "hazards_close_stop": bool, "prompt_tokens_estimate": int, "cache_tokens": int,
             "vision_lora": bool}
TOP_KEYS = {"version", "kw", "exl3", "gen", "members", "cascade", "knn", "classifier", "blend", "thresholds_single",
            "max3_rank", "plan"}
KNN_DEFAULTS = {"k": 10, "temp": 0.05, "eps": 0.02}
PLAN_DEFAULTS = {"sec_gen": 2.85, "sec_hdr": {"393216": 2.37, "1048576": 2.88, "1572864": 3.4}, "sec_switch": 0.5,
                 "fixed": 60.0, "terms": 120.0, "gen_margin": 1.25}
# gen_margin: the generation pass is planned and reserved at sec_gen x gen_margin, so a member pass that runs slow
# loses its own photos (single:no_member) before a call's max_time can cut a generation (a fallback line)


class KnobError(ValueError):
    pass


def _num(value, kind):
    if kind is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return isinstance(value, kind) and not (kind is int and isinstance(value, bool))


def _rel(root, value, what):
    parts = value.split("/") if isinstance(value, str) else []
    if (not isinstance(value, str) or not value or value.startswith("/") or "\\" in value
            or any(part in ("", ".", "..") for part in parts)):
        raise KnobError(f"{what}: a relative path inside the submission folder, not {value!r}")
    if root is not None and not _exists_exact(Path(root), parts):
        raise KnobError(f"{what}: {value} is not in the submission folder (names compared case for case)")
    return value


def _exists_exact(root, parts):
    """Each component is a name its parent lists, compared exactly: a case-insensitive file system (APFS, where the
    assembly and the swap check run) must not accept what the organiser's Linux extraction would not find."""
    import os
    here = root
    for part in parts:
        try:
            names = os.listdir(here)
        except OSError:
            return False
        if part not in names:
            return False
        here = here / part
    return True


VISION_DTYPES = ("float16", "float32")      # big/vision_terms27.compute_terms dtype on CUDA (default float16)


def _vision_dtype(value, what):
    if value not in VISION_DTYPES:
        raise KnobError(f"{what}: one of {list(VISION_DTYPES)}")
    return value


def _probs(table, what, codes=None):
    if not isinstance(table, dict) or not table:
        raise KnobError(f"{what}: a non-empty {{code: probability}} object")
    for code, p in table.items():
        if not _num(p, float) or not 0.0 < float(p) < 1.0:
            raise KnobError(f"{what}.{code}: a number in (0, 1)")
    if codes is not None and set(table) != set(codes):
        raise KnobError(f"{what}: must hold exactly the header codes {list(codes)}")
    return {k: float(v) for k, v in table.items()}


def validate(data, root=None, codes=None):
    """The normalised knobs ({} = off). Raises KnobError on anything outside the contract."""
    if not isinstance(data, dict):
        raise KnobError("knobs.json must hold a JSON object")
    unknown = sorted(set(data) - TOP_KEYS)
    if unknown:
        raise KnobError(f"unknown keys {unknown}")
    if data.get("version", 1) != 1:
        raise KnobError("version must be 1")
    out = {}
    for section, keys in (("kw", KW_KEYS), ("exl3", EXL3_KEYS)):
        if section in data:
            sec = data[section]
            if not isinstance(sec, dict):
                raise KnobError(f"{section}: an object")
            bad = sorted(set(sec) - set(keys))
            if bad:
                raise KnobError(f"{section}: keys outside the whitelist {bad}")
            for key, value in sec.items():
                kind = keys[key]
                if kind is dict:
                    value = _probs(value, f"{section}.{key}", codes)
                elif not _num(value, kind):
                    raise KnobError(f"{section}.{key}: {kind.__name__}")
                elif kind is float:
                    value = float(value)          # 1 -> 1.0: the runtime overlay and the pack check see one type
                sec = dict(sec, **{key: value})
            if sec:
                out[section] = sec
    members = data.get("members", [])
    if not isinstance(members, list) or len(members) > MAX_MEMBERS:
        raise KnobError(f"members: a list of at most {MAX_MEMBERS}")
    names = set()
    norm_members = []
    for i, m in enumerate(members):
        if not isinstance(m, dict) or set(m) - {"name", "adapter_dir", "max_pixels", "weight"}:
            raise KnobError(f"members[{i}]: an object with name, adapter_dir, max_pixels, weight")
        name = m.get("name")
        if not isinstance(name, str) or not name or name in names or name == "gen":
            raise KnobError(f"members[{i}].name: a distinct non-empty name other than 'gen'")
        names.add(name)
        if not _num(m.get("max_pixels"), int) or m["max_pixels"] < 65536:
            raise KnobError(f"members[{i}].max_pixels: an int >= 65536")
        weight = m.get("weight", 1.0)
        if not _num(weight, float) or weight <= 0:
            raise KnobError(f"members[{i}].weight: a positive number")
        norm_members.append({"name": name, "adapter_dir": _rel(root, m.get("adapter_dir"), f"members[{i}].adapter_dir"),
                             "max_pixels": int(m["max_pixels"]), "weight": float(weight)})
    if norm_members:
        out["members"] = norm_members
    gen = data.get("gen", {})
    if not isinstance(gen, dict) or set(gen) - {"weight"}:
        raise KnobError("gen: an object with weight")
    if "weight" in gen:
        if not _num(gen["weight"], float) or gen["weight"] <= 0:
            raise KnobError("gen.weight: a positive number")
        out["gen"] = {"weight": float(gen["weight"])}
    if "cascade" in data:
        c = data["cascade"]
        if not norm_members or not isinstance(c, dict) or set(c) != {"fraction"}:
            raise KnobError("cascade: {\"fraction\": f} with at least one member")
        if len(norm_members) < 2 and "knn" not in data and "classifier" not in data:
            raise KnobError("cascade: needs an earlier member or a knn / classifier term to rank photos by")
        if not _num(c["fraction"], float) or not 0.0 < c["fraction"] <= 1.0:
            raise KnobError("cascade.fraction: in (0, 1]")
        out["cascade"] = {"fraction": float(c["fraction"])}
    if "knn" in data:
        k = data["knn"]
        if not isinstance(k, dict) or set(k) - {"corpus", "tower", "k", "temp", "eps", "dtype"} or not {"corpus", "tower"} <= set(k):
            raise KnobError("knn: corpus, tower and optionally k, temp, eps, dtype")
        knn = dict(KNN_DEFAULTS, corpus=_rel(root, k["corpus"], "knn.corpus"), tower=_rel(root, k["tower"], "knn.tower"))
        for key in ("k", "temp", "eps"):
            if key in k:
                knn[key] = k[key]
        if not _num(knn["k"], int) or knn["k"] < 1 or not _num(knn["temp"], float) or knn["temp"] <= 0 \
                or not _num(knn["eps"], float) or not 0.0 <= knn["eps"] < 0.5:
            raise KnobError("knn: k >= 1, temp > 0, eps in [0, 0.5)")
        knn["temp"], knn["eps"] = float(knn["temp"]), float(knn["eps"])
        if "dtype" in k:
            knn["dtype"] = _vision_dtype(k["dtype"], "knn.dtype")
        out["knn"] = knn
    if "classifier" in data:
        c = data["classifier"]
        if not isinstance(c, dict) or "manifest" not in c or set(c) - {"manifest", "dtype"}:
            raise KnobError("classifier: {\"manifest\": path} and optionally dtype")
        out["classifier"] = {"manifest": _rel(root, c["manifest"], "classifier.manifest")}
        if "dtype" in c:
            out["classifier"]["dtype"] = _vision_dtype(c["dtype"], "classifier.dtype")
    if len({sec["dtype"] for sec in (out.get("knn"), out.get("classifier")) if sec and "dtype" in sec}) > 1:
        raise KnobError("knn.dtype and classifier.dtype differ: the vision terms run in one dtype")
    blended = bool(norm_members or "knn" in out or "classifier" in out)
    if "blend" in data or blended:
        b = data.get("blend")
        if not isinstance(b, dict) or set(b) - {"members", "knn", "classifier"} or "members" not in b:
            raise KnobError("blend: {\"members\": a, \"knn\": b, \"classifier\": c} is required with members, knn or a classifier")
        blend = {"members": b["members"], "knn": b.get("knn", 0.0), "classifier": b.get("classifier", 0.0)}
        for key, value in blend.items():
            if not _num(value, float) or value < 0:
                raise KnobError(f"blend.{key}: a number >= 0")
        if blend["members"] <= 0 or (blend["knn"] > 0) != ("knn" in out) or (blend["classifier"] > 0) != ("classifier" in out):
            raise KnobError("blend: members > 0, and knn / classifier > 0 exactly when that section is given")
        out["blend"] = {k: float(v) for k, v in blend.items()}
        if "header_thresholds" not in out.get("kw", {}):
            raise KnobError("kw.header_thresholds: the thresholds of the blend are required when anything is blended")
        out["thresholds_single"] = _probs(data.get("thresholds_single"), "thresholds_single", codes)
    elif "thresholds_single" in data:
        raise KnobError("thresholds_single only goes with a blend")
    if "max3_rank" in data:
        if data["max3_rank"] not in ("ratio", "margin"):
            raise KnobError("max3_rank: \"ratio\" or \"margin\"")
        out["max3_rank"] = data["max3_rank"]
    if "plan" in data:
        p = data["plan"]
        if not isinstance(p, dict) or set(p) - set(PLAN_DEFAULTS):
            raise KnobError(f"plan: keys of {sorted(PLAN_DEFAULTS)}")
        plan = json.loads(json.dumps(PLAN_DEFAULTS))
        for key, value in p.items():
            if key == "sec_hdr":
                if not isinstance(value, dict) or not all(_num(v, float) and v > 0 for v in value.values()) \
                        or not all(isinstance(k, str) and k.isascii() and k.isdigit() and int(k) >= 1 for k in value):
                    raise KnobError("plan.sec_hdr: {max_pixels (digits): seconds per photo > 0}")
                plan[key].update({str(int(k)): float(v) for k, v in value.items()})     # "01048576" -> "1048576"
            elif not _num(value, float) or value < (1.0 if key == "gen_margin" else 0):
                raise KnobError(f"plan.{key}: a number >= {1 if key == 'gen_margin' else 0}")
            else:
                plan[key] = float(value)
        out["plan"] = plan
    return out


def load(root, codes=None):
    """(knobs, notes). Never raises: a missing, empty or default file is {} with no note; anything invalid is {} with
    one note (the whole file off)."""
    path = Path(root) / NAME
    try:
        if not path.is_file():
            return {}, []
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return {}, []
        return validate(json.loads(text), root=root, codes=codes), []
    except (KnobError, ValueError, OSError, UnicodeDecodeError) as exc:
        return {}, [f"knobs.json off ({type(exc).__name__}: {exc})"[:300]]


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def encode(data):
    """SLOT bytes: canonical JSON, spaces, a final newline. Refuses what does not fit."""
    body = canonical(data).encode("ascii")
    if len(body) > SLOT - 1:
        raise KnobError(f"knobs.json would be {len(body)} bytes; the slot holds {SLOT - 1}")
    return body + b" " * (SLOT - 1 - len(body)) + b"\n"


def _clip(v):
    """+-LOGIT_CLIP; NaN is -LOGIT_CLIP (N), as the single path's p_yes(nan) >= t is False (min(C, nan) would be C)."""
    v = float(v)
    if math.isnan(v):
        return -LOGIT_CLIP
    return max(-LOGIT_CLIP, min(LOGIT_CLIP, v))


def blend_logit(gen_z, member_z, knn_k, cls_c, knobs):
    """z of one code (float64): the formula of the module docstring. gen_z / member_z are y - n logit differences
    (member_z: {name: z} of the header members that answered; the caller leaves out only the cascade member of a photo
    it did not select, any other gap is a fallback the caller decides), knn_k / cls_c the per-code terms."""
    clip = _clip
    gw = knobs.get("gen", {}).get("weight", 1.0)
    num, den = gw * clip(gen_z), gw
    for m in knobs.get("members", []):
        if m["name"] in member_z:
            num += m["weight"] * clip(member_z[m["name"]])
            den += m["weight"]
    b = knobs["blend"]
    z = b["members"] * (num / den)
    if b["knn"] > 0:
        z += b["knn"] * float(knn_k)
    if b["classifier"] > 0:
        z += b["classifier"] * float(cls_c)
    return z


def sigmoid(z):
    """float64 logistic that cannot overflow (kw.rt.vlm.p_yes's form)."""
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
