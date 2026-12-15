"""Session C's image classifiers (tools/train_img_clf.py --fold all: MODEL/backbone.safetensors, MODEL/head.safetensors,
MODEL/config.json) -> the runtime's classifier folder: ROOT/cls/<name>.safetensors per member (the backbone's keys plus
head.weight / head.bias) and ROOT/cls/manifest.json (kw_cls_v2, big/vision_terms27.py: SigLIP, DINOv2-reg,
ConvNeXt V1 or EVA-02 (timm); tta id or id + hflip; a 9th "none" head when config codes end with "none"; --int8 storage). Mac only;
not shipped.

    .venv/bin/python tools/build_cls_manifest.py --root DIR --member s0=RUN_SIGLIP/model --member d0=RUN_DINO/model \
        [--images ../06_코드/data/val/fold0/images --reference s0=REF_S0.jsonl --reference d0=REF_D0.jsonl --n 8]

Then: big/assemble27.py ... --extra cls=DIR/cls, and knobs "classifier": {"manifest": "cls/manifest.json"}.

What a member's config.json must say (refused otherwise, nothing written):
    codes            the 8 MAJOR_CODES in order (the head's rows)
    backbone         model_class SiglipVisionModel (-> "siglip"), Dinov2WithRegistersModel (-> "dinov2_reg") or
                     ConvNextModel (-> "convnext"), output "pooler_output" (-> feature "pooled", F = hidden_size, or
                     hidden_sizes[-1] for ConvNeXt), config a vision config dict with hidden_size and image_size
                     (ConvNeXt: hidden_sizes and depths); or framework "timm" (-> "eva02"): timm_version,
                     timm_model_name (eva02_...), timm_create_kwargs with num_classes 0, feature_dim (= F), output
                     "forward_head(forward_features(x), pre_logits=True)" (vt._timm_config checks the recipe)
    preprocess       size [S, S] (square), aspect "stretched", crop "none", rescale_factor 1/255, resample 2 or 3
                     (PIL bilinear / bicubic), mean and std of 3; SigLIP: S == config image_size
    head             weight (8, hidden_size), bias (8) in head.safetensors (nn.Linear keys "weight", "bias")
backbone.safetensors keys must not start with "head." (the merged file holds both). Provenance (repo, revision,
weights dtype, the train block) goes into the manifest's provenance keys, which the runtime does not read.

--reference NAME=FILE.jsonl: rows {"image_id", "logits": [8]} or {"image_id", "probs": [8 in MAJOR_CODES order] or
{code: p}} that session C's own inference gave for photos in --images (image_id = file stem). The member is run through
big/vision_terms27.compute_terms (cpu, float32) on the first --n of those photos by sorted id, and its logits are compared
with the reference logits (logit(probs) when only probabilities are given), both clipped to +-COMPARE_CLIP: a float32
sigmoid rounds to 1.0 from about z = 16.6 and loses logit resolution well before, and no decision threshold is near
there. The largest |difference| must be <= --max-dlogit (default 0.05) and the z >= 0 decisions must agree, else exit 1.
This is the check that the runtime's preprocessing (PIL resize stretched, reducing_gap None, rescale, normalise) and
feature equal what training used.

The build and the comparison run in ROOT/.cls_stage; ROOT/cls appears only when everything passed.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from big import vision_terms27 as vt  # noqa: E402
from kw.rt.codes import MAJOR_CODES  # noqa: E402

MODEL_CLASSES = {"SiglipVisionModel": "siglip", "Dinov2WithRegistersModel": "dinov2_reg", "ConvNextModel": "convnext"}
TIMM_KIND = "eva02"              # framework "timm" (train_img_clf.py --model eva02): the runtime's timm backbone
TIMM_OUTPUT = "forward_head(forward_features(x), pre_logits=True)"
INT8_MIN_NUMEL = 4096            # --int8: float weight matrices / kernels at least this large (not norms, embeddings)
RESAMPLE_NAMES = {2: "bilinear", 3: "bicubic"}
NAME = re.compile(r"[a-z0-9_]{1,32}")
COMPARE_CLIP = 12.0


class BuildError(ValueError):
    pass


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"{path}: {type(exc).__name__}: {exc}") from None
    if not isinstance(data, dict):
        raise BuildError(f"{path}: a JSON object")
    return data


def member_entry(name, model_dir):
    """(manifest entry without weights / sha256, merged state dict, head rows: 8, or 9 with the none head).
    Raises BuildError."""
    import torch
    from safetensors.torch import load_file
    model_dir = Path(model_dir)
    if not NAME.fullmatch(name):
        raise BuildError(f"member name {name!r}: lowercase letters, digits, _ (at most 32)")
    cfg = _read_json(model_dir / "config.json")
    if cfg.get("codes") != list(MAJOR_CODES):
        raise BuildError(f"{name}: config codes must be the 8 MAJOR_CODES in order")
    bb = cfg.get("backbone") if isinstance(cfg.get("backbone"), dict) else {}
    framework = bb.get("framework", "transformers")
    if framework == "timm":
        kind, want_output = TIMM_KIND, TIMM_OUTPUT
    elif framework == "transformers":
        kind, want_output = MODEL_CLASSES.get(bb.get("model_class")), "pooler_output"
        if kind is None:
            raise BuildError(f"{name}: backbone.model_class {bb.get('model_class')!r} not one of {sorted(MODEL_CLASSES)}")
    else:
        raise BuildError(f"{name}: backbone.framework {framework!r}: transformers or timm")
    if bb.get("output") != want_output:
        raise BuildError(f"{name}: backbone.output {bb.get('output')!r}; the runtime feature 'pooled' is {want_output}")
    try:
        if kind == TIMM_KIND:
            vision_config = vt._timm_config({"framework": "timm", "timm_version": bb.get("timm_version"),
                                             "model_name": bb.get("timm_model_name"),
                                             "create_kwargs": bb.get("timm_create_kwargs"),
                                             "feature_dim": bb.get("feature_dim")}, f"{name} backbone", kind)
        else:
            raw_config = bb.get("config") if isinstance(bb.get("config"), dict) else {}
            vision_config = (vt._convnext_config(raw_config, f"{name} config") if kind == "convnext"
                             else vt._vision_config(raw_config, f"{name} config"))
    except vt.TermOff as exc:
        raise BuildError(str(exc)) from None
    pre = cfg.get("preprocess") if isinstance(cfg.get("preprocess"), dict) else {}
    size = pre.get("size")
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and v > 0 for v in size) and size[0] == size[1]):
        raise BuildError(f"{name}: preprocess.size {size!r} must be [S, S]")
    if pre.get("aspect") != "stretched" or pre.get("crop") != "none":
        raise BuildError(f"{name}: preprocess aspect stretched and crop none required, not {pre.get('aspect')!r} / {pre.get('crop')!r}")
    rescale = pre.get("rescale_factor")
    if not isinstance(rescale, (int, float)) or abs(float(rescale) - 1 / 255) > 1e-9:
        raise BuildError(f"{name}: preprocess.rescale_factor {rescale!r}; the runtime rescales by 1/255")
    if pre.get("resample") not in RESAMPLE_NAMES:
        raise BuildError(f"{name}: preprocess.resample {pre.get('resample')!r}: 2 (bilinear) or 3 (bicubic)")
    try:
        mean = [float(v) for v in pre["mean"]]
        std = [float(v) for v in pre["std"]]
    except (KeyError, TypeError, ValueError):
        raise BuildError(f"{name}: preprocess mean / std lists") from None
    if len(mean) != 3 or len(std) != 3 or not all(v > 0 for v in std):
        raise BuildError(f"{name}: preprocess mean / std of 3 (std > 0)")
    if kind == "siglip" and size[0] != vision_config["image_size"]:
        raise BuildError(f"{name}: SigLIP preprocess size {size[0]} != config image_size {vision_config['image_size']}")
    backbone = load_file(str(model_dir / "backbone.safetensors"))
    head = load_file(str(model_dir / "head.safetensors"))
    none_cfg = (cfg.get("head") or {}).get("none") if isinstance(cfg.get("head"), dict) else None
    if set(head) == {"weight", "bias", "none.weight", "none.bias"} and none_cfg:
        # the trainer's 9th head (train_img_clf.py save_model): a second Linear on the same pooled feature; as one
        # 9-row head its last row is the "no hazard" logit (vision_terms27 classifier_none)
        head = {"weight": torch.cat([head["weight"], head["none.weight"]]), "bias": torch.cat([head["bias"], head["none.bias"]])}
    elif set(head) != {"weight", "bias"} or none_cfg:
        raise BuildError(f"{name}: head.safetensors keys {sorted(head)} with config head.none {bool(none_cfg)}: want "
                         "weight, bias (+ none.weight, none.bias when head.none is set)")
    n_out = len(MAJOR_CODES) + (1 if none_cfg else 0)
    if kind == TIMM_KIND:
        hidden = vision_config["feature_dim"]
    else:
        hidden = vision_config["hidden_sizes"][-1] if kind == "convnext" else vision_config["hidden_size"]
    if tuple(head["weight"].shape) != (n_out, hidden) or tuple(head["bias"].shape) != (n_out,):
        raise BuildError(f"{name}: head shapes {tuple(head['weight'].shape)} / {tuple(head['bias'].shape)}, "
                         f"want ({n_out}, {hidden}) / ({n_out},)")
    if any(k.startswith("head.") for k in backbone):
        raise BuildError(f"{name}: backbone keys start with 'head.'")
    state = dict(backbone)
    state["head.weight"], state["head.bias"] = head["weight"].contiguous(), head["bias"].contiguous()
    entry = {"name": name, "backbone": kind, "vision_config": vision_config,
             "preproc": {"size": size[0], "resample": RESAMPLE_NAMES[pre["resample"]], "mean": mean, "std": std,
                         "aspect": "stretched"},
             "feature": "pooled",
             "hf_name": str(bb.get("repo", "")), "revision": str(bb.get("revision", "")),
             "dtype": str(bb.get("weights_dtype", "")),
             "source": json.dumps({"format": cfg.get("format"), "revision_verified": bb.get("revision_verified"),
                                   "train": cfg.get("train"), "head_dtype": (cfg.get("head") or {}).get("dtype")},
                                  ensure_ascii=False, sort_keys=True)}
    return entry, state, n_out


def quantize_int8(state):
    """int8 weight-only storage (kw_cls_v2 "quant": "int8"): every float backbone tensor of at least INT8_MIN_NUMEL
    values and 2 or more dimensions, except norms and embeddings, becomes round(w / s) in int8 with s = max|row| / 127
    per output row (float32, key + vt.INT8_SCALE); big/vision_terms27._load_state restores int8 x s in float16. The
    head stays as it is. Returns (state, {"tensors", "bytes_before", "bytes_after", "max_rel_err"})."""
    import torch
    out, n, before, after, worst = {}, 0, 0, 0, 0.0
    for key, t in state.items():
        before += t.numel() * t.element_size()
        lower = key.lower()
        if (key.startswith("head.") or not t.is_floating_point() or t.dim() < 2 or t.numel() < INT8_MIN_NUMEL
                or "norm" in lower or "embed" in lower or "position" in lower):
            out[key] = t
            after += t.numel() * t.element_size()
            continue
        w = t.float()
        amax = w.abs().reshape(w.shape[0], -1).amax(dim=1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q = torch.round(w / scale.reshape(-1, *([1] * (w.dim() - 1)))).clamp(-127, 127).to(torch.int8)
        back = q.float() * scale.reshape(-1, *([1] * (w.dim() - 1)))
        worst = max(worst, float((back - w).norm() / w.norm().clamp_min(1e-30)))
        out[key], out[key + vt.INT8_SCALE] = q.contiguous(), scale.float().contiguous()
        after += q.numel() + scale.numel() * 4
        n += 1
    return out, {"tensors": n, "bytes_before": before, "bytes_after": after, "max_rel_err": worst}


def build(root, members, tta=("id",), int8=False):
    """Write ROOT/cls/<name>.safetensors and ROOT/cls/manifest.json; check them with the runtime's ClassifierTerm.
    members = [(name, model_dir)]. Returns the manifest. Raises BuildError (a partial folder is removed)."""
    from safetensors.torch import save_file
    root = Path(root)
    cls = root / "cls"
    if cls.exists() and any(cls.iterdir()):
        raise BuildError(f"{cls} is not empty")
    names = [n for n, _ in members]
    if not members or len(set(names)) != len(names):
        raise BuildError("one --member per name, at least one")
    if list(tta)[:1] != ["id"] or not set(tta) <= set(vt.TTA_VIEWS) or len(set(tta)) != len(list(tta)):
        raise BuildError(f"tta: 'id' first, from {list(vt.TTA_VIEWS)}")
    entries, heads, quant_reports = [], set(), {}
    cls.mkdir(parents=True, exist_ok=True)
    try:
        for name, model_dir in members:
            entry, state, n_out = member_entry(name, model_dir)
            heads.add(n_out)
            if len(heads) > 1:
                raise BuildError("every member needs the same head (8 codes, or 8 + none)")
            if int8:
                state, quant_reports[name] = quantize_int8(state)
            entry["quant"] = "int8" if int8 else "fp16"
            path = cls / f"{name}.safetensors"
            save_file(state, str(path), metadata={"format": "pt"})
            path.chmod(0o644)
            entry.update(weights=f"cls/{name}.safetensors", sha256=vt.sha256_file(path))
            entries.append(entry)
        manifest = {"format": "kw_cls_v2", "codes": list(MAJOR_CODES), "combine": "mean_logit",
                    "none_head": heads == {len(MAJOR_CODES) + 1}, "tta": list(tta), "members": entries}
        (cls / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        try:
            vt.ClassifierTerm({"manifest": "cls/manifest.json"}, root)
        except vt.TermOff as exc:
            raise BuildError(f"the runtime refuses the result: {exc}") from None
    except BaseException:
        for f in cls.iterdir():
            f.unlink()
        cls.rmdir()
        raise
    if quant_reports:
        manifest = dict(manifest)
        BUILD_NOTES["int8"] = quant_reports
    return manifest


BUILD_NOTES = {}      # the last build's int8 report (printed by main), not part of the manifest


def _clip(z):
    return max(-COMPARE_CLIP, min(COMPARE_CLIP, z))


def _ref_logits(row, logit_key, prob_key, where):
    """8 clipped reference logits from row[logit_key] (list or {code: z}), else logit(row[prob_key]); None if neither."""
    def as_list(v):
        return [v.get(c) for c in MAJOR_CODES] if isinstance(v, dict) else v
    logits = as_list(row.get(logit_key))
    if logits is not None:
        if not (isinstance(logits, list) and len(logits) == len(MAJOR_CODES)
                and all(isinstance(z, (int, float)) and math.isfinite(z) for z in logits)):
            raise BuildError(f"{where}: {logit_key}, 8 finite numbers")
        return [_clip(float(z)) for z in logits]
    probs = as_list(row.get(prob_key))
    if probs is None and prob_key == "probs" and all(c in row for c in MAJOR_CODES):
        probs = [row[c] for c in MAJOR_CODES]
    if probs is None:
        return None
    if not (isinstance(probs, list) and len(probs) == len(MAJOR_CODES)
            and all(isinstance(q, (int, float)) and 0.0 <= float(q) <= 1.0 for q in probs)):
        raise BuildError(f"{where}: {prob_key}, 8 probabilities in [0, 1]")
    return [_p_logit(q) for q in probs]


def _p_logit(q):
    bound = 1.0 / (1.0 + math.exp(COMPARE_CLIP))
    q = min(max(float(q), bound), 1.0 - bound)
    return _clip(math.log(q) - math.log1p(-q))


def read_reference(path):
    """{image_id: {"id": [8] | None, "hflip": [8] | None, "none_id": z | None, "none_hflip": z | None}}, clipped
    reference logits per view: id from "logits" / "probs", hflip from "logits_tta" / "probs_tta" (the trainer's
    reference_probs.jsonl), the no-hazard logit from "p_none" / "p_none_tta". 0 and 1 are allowed (a saturated float32
    sigmoid, compared clipped)."""
    out = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BuildError(f"{path}: {type(exc).__name__}: {exc}") from None
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise BuildError(f"{where}: {exc}") from None
        if not isinstance(row, dict) or not isinstance(row.get("image_id"), str):
            raise BuildError(f"{where}: an object with image_id")
        entry = {"id": _ref_logits(row, "logits", "probs", where), "hflip": _ref_logits(row, "logits_tta", "probs_tta", where)}
        if entry["id"] is None:
            raise BuildError(f"{where}: no logits or probs (the plain view)")
        for view, key in (("none_id", "p_none"), ("none_hflip", "p_none_tta")):
            q = row.get(key)
            if q is not None and not (isinstance(q, (int, float)) and 0.0 <= float(q) <= 1.0):
                raise BuildError(f"{where}: {key} a probability")
            entry[view] = None if q is None else _p_logit(q)
        out[row["image_id"]] = entry
    return out


def compare(root, manifest, name, reference, images, n, max_dlogit, view="id"):
    """Run one member through compute_terms (cpu float32) with the views of `view` ("id": the plain photo; "hflip":
    the photo and its mirror, logits averaged) and compare its 8 code logits, and the no-hazard logit when both sides
    have one, with the reference's for that view. Returns a report."""
    member = next(m for m in manifest["members"] if m["name"] == name)
    paths = {p.stem: p for p in sorted(Path(images).iterdir()) if p.is_file()}
    ids = sorted(i for i in reference if i in paths and reference[i].get(view) is not None)[:n]
    if not ids:
        raise BuildError(f"{name}: no reference image_id with a {view} view is a photo in {images}")
    with tempfile.TemporaryDirectory(prefix="kw_cls_cmp_") as tmp:
        sub = Path(tmp)
        (sub / "cls").mkdir()
        (sub / "cls" / Path(member["weights"]).name).symlink_to((Path(root) / member["weights"]).resolve())
        one = dict(manifest, members=[member], tta=["id", "hflip"] if view == "hflip" else ["id"])
        (sub / "cls" / "manifest.json").write_text(json.dumps(one), encoding="utf-8")
        terms, stats = vt.compute_terms([(i, str(paths[i])) for i in ids], {"classifier": {"manifest": "cls/manifest.json"}},
                                        sub, device="cpu", dtype="float32")
    if len(terms) != len(ids):
        raise BuildError(f"{name}: compute_terms answered {len(terms)} of {len(ids)} photos ({stats.get('notes')})")
    worst, flips, none_checked = 0.0, 0, 0
    for i in ids:
        pairs = list(zip(terms[i]["classifier"], reference[i][view]))
        ref_none = reference[i].get(f"none_{view}")
        if ref_none is not None and "classifier_none" in terms[i]:
            pairs.append((terms[i]["classifier_none"], ref_none))
            none_checked += 1
        for got, want in pairs:
            got = _clip(got)
            worst = max(worst, abs(got - want))
            flips += (got >= 0.0) != (want >= 0.0)
    return {"member": name, "view": view, "photos": len(ids), "none_checked": none_checked,
            "max_dlogit": round(worst, 6), "decision_flips": flips, "ok": worst <= max_dlogit and flips == 0,
            "seconds": stats.get("seconds", {}).get("total")}


def _pairs(values, what):
    out = []
    for v in values:
        name, sep, path = v.partition("=")
        if not sep or not name or not path:
            raise BuildError(f"{what} {v!r}: NAME=PATH")
        out.append((name, Path(path)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="session C classifier outputs -> cls/ folder and kw_cls_v1 manifest")
    p.add_argument("--root", type=Path, required=True, help="writes ROOT/cls/ (must be absent or empty)")
    p.add_argument("--member", action="append", default=[], metavar="NAME=MODEL_DIR")
    p.add_argument("--images", type=Path, help="photos for --reference (image_id = file stem)")
    p.add_argument("--reference", action="append", default=[], metavar="NAME=FILE.jsonl")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max-dlogit", type=float, default=0.05)
    p.add_argument("--tta", choices=("id", "hflip"), default="id",
                   help="the runtime's views: id, or hflip = id + mirrored (logits averaged); the comparison uses --compare-tta")
    p.add_argument("--compare-tta", choices=("auto", "id", "hflip"), default="auto",
                   help="views to compare: auto = id, plus hflip when the reference has it and --tta hflip is on")
    p.add_argument("--int8", action="store_true",
                   help="int8 weight-only storage (one float32 scale per row; about half the bytes); compare with a "
                        "looser --max-dlogit and check the OOF again")
    args = p.parse_args(argv)
    stage = args.root / ".cls_stage"
    try:
        if (args.root / "cls").exists() and any((args.root / "cls").iterdir()):
            raise BuildError(f"{args.root / 'cls'} is not empty")
        if stage.exists():
            shutil.rmtree(stage)
        references = [(name, read_reference(path)) for name, path in _pairs(args.reference, "--reference")]
        if references and args.images is None:
            raise BuildError("--reference needs --images")
        views = ("id", "hflip") if args.tta == "hflip" else ("id",)
        manifest = build(stage, _pairs(args.member, "--member"), tta=views, int8=args.int8)
        reports = []
        for name, ref in references:
            has_flip = all(entry.get("hflip") is not None for entry in ref.values())
            views = {"id": ["id"], "hflip": ["hflip"],
                     "auto": ["id"] + (["hflip"] if has_flip and args.tta == "hflip" else [])}[args.compare_tta]
            if "hflip" in views and not has_flip:
                raise BuildError(f"{name}: --compare-tta hflip, but the reference has no logits_tta / probs_tta")
            reports += [compare(stage, manifest, name, ref, args.images, args.n, args.max_dlogit, v) for v in views]
        if not all(r["ok"] for r in reports):
            print(json.dumps({"compare": reports}, ensure_ascii=False, indent=1))
            raise BuildError("the reference comparison failed; nothing written")
        (args.root / "cls").mkdir(parents=True, exist_ok=True)
        (args.root / "cls").rmdir()
        os.replace(stage / "cls", args.root / "cls")
    except BuildError as exc:
        print(f"만들지 못했습니다: {exc}")
        return 1
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    sizes = {m["name"]: (args.root / m["weights"]).stat().st_size for m in manifest["members"]}
    print(json.dumps({"manifest": str(args.root / "cls" / "manifest.json"), "members": [
        {"name": m["name"], "backbone": m["backbone"], "size": m["preproc"]["size"], "bytes": sizes[m["name"]],
         "sha256": m["sha256"], "quant": m["quant"]} for m in manifest["members"]], "compare": reports,
        "int8": BUILD_NOTES.get("int8")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
