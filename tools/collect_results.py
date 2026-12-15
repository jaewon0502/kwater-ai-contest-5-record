"""B200 bundle result collector (server/b200/run_all.sh): per job, the small records, the validation records and the
epoch adapters cast to bf16; checkpoints only as resume tars of runs that did not finish (full collect only).

    python tools/collect_results.py --jobs /work/jobs --out /work/b200_results --only <job>   # right after one job
    python tools/collect_results.py --jobs /work/jobs --out /work/b200_results --logs /work/b200_logs [--keep-fp32]

--only writes out/<job>/ and out/<job>/job.json and nothing shared, so several GPUs can call it at once. Without it,
every job is collected (finished ones again, quickly: a bf16 tar already there is kept), then out/summary.json,
out/_logs/ and out/SHA256SUMS over every file.

Per job <name> (jobs/<name>/private/{out,runs}): out/{DONE,steps.log,steps.jsonl,commands.log,versions.txt,val.log,
recipe}, out/*.json (gates, envcheck), out/val/ (validation records up to 50 MB a file), out/train_*.log and run.log
(last 400 lines), runs/<run>/{training_summary.json,steps.jsonl,kw_train_meta.json,projection.json} and
<run>/<run>_eN_bf16.tar for every saved epoch N >= 2 that is not an external-only curriculum epoch (one folder
epoch-N-bf16/ with every *.safetensors cast to bf16 and the other files copied, the precision the L4/EXL3 path reads).
Classifier runs (clf_*): every .json/.jsonl/.npy under the run (OOF, rows dumps, fold_model_info.json,
fold_model/config.json) and model/; the fold_model/ weights stay in the jobs (run_all.sh packs them into the optional
third file).

Resume checkpoints (planning 12/03, full collect only, never with --only): a VLM run (not clf_*, not in bench_/probe_
jobs) of a job whose DONE is not OK and that has no training_summary.json gets its newest complete checkpoint
(runs/<run>/ckpt/step-N/ with COMPLETE) as out/<job>/resume_ckpt/<run>/step-N.tar (train_lora's mirror layout:
KW_CKPT_MIRROR=out/<job>/resume_ckpt resumes it with --resume auto) and step-N.state.json; _all runs first, then the
most trained; at most KW_RESUME_MAX_GB (16) GiB in all and only with that size + 10 GiB free. job.json says
resume_ckpt {step, epoch, pos, tar} or resume_skipped / ckpt_error. A finished run removes an older resume tar.
"""
import os
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

SMALL = ("DONE", "steps.log", "steps.jsonl", "commands.log", "versions.txt", "projection.json", "val.log", "recipe")
RUN_FILES = ("training_summary.json", "steps.jsonl", "kw_train_meta.json", "projection.json")
MAX_VAL_BYTES = 50 * 2 ** 20
CKPT_COMPLETE = "COMPLETE"                      # kw/train_lora.py COMPLETE (not imported: no torch needed here)
RESUME_MIN_FREE = 10 * 2 ** 30


def resume_max_bytes():
    return int(float(os.environ.get("KW_RESUME_MAX_GB") or 16) * 2 ** 30)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cast_bf16(src_dir, dst_tar, arcname="epoch-3-bf16"):
    """epoch-N/ -> tar of <arcname>/ (safetensors cast to bf16, other files copied)."""
    import torch
    from safetensors.torch import load_file, save_file
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / arcname
        dst.mkdir()
        for f in sorted(Path(src_dir).iterdir()):
            if f.suffix == ".safetensors":
                t = load_file(str(f))
                save_file({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in t.items()},
                          str(dst / f.name), metadata={"format": "pt"})
            elif f.is_file():
                shutil.copy2(f, dst / f.name)
        part = Path(str(dst_tar) + ".part")
        with tarfile.open(part, "w") as tar:
            tar.add(dst, arcname=arcname)
        part.rename(dst_tar)


def _complete_ckpts(ckpt_dir):
    """[(step, folder)] of finished checkpoints, oldest first (train_lora.complete_checkpoints' rule: .tmp-* and
    half-written folders have no COMPLETE)."""
    found = []
    for folder in Path(ckpt_dir).glob("step-*") if Path(ckpt_dir).is_dir() else []:
        if folder.is_dir() and folder.name[5:].isdigit() and (folder / CKPT_COMPLETE).is_file():
            found.append((int(folder.name[5:]), folder))
    return sorted(found)


def _tar_ckpt(folder, tar):
    """One uncompressed tar <step-N>/<file> (train_lora._tar_folder's layout), written as .part, then renamed."""
    part = Path(str(tar) + ".part")
    try:
        with tarfile.open(part, "w") as archive:
            for p in sorted(Path(folder).iterdir()):
                archive.add(p, arcname=f"{Path(folder).name}/{p.name}")
        part.rename(tar)
    finally:
        part.unlink(missing_ok=True)


def _resume_candidate(run, info):
    """info['resume_candidate'] for the newest complete checkpoint of an unfinished run (or info['ckpt_error'])."""
    try:
        found = _complete_ckpts(run / "ckpt")
        if not found:
            return
        step, folder = found[-1]
        state = json.loads((folder / "state.json").read_text())
        info["resume_candidate"] = {"step": step, "folder": str(folder),
                                    "bytes": sum(f.stat().st_size for f in folder.iterdir() if f.is_file()),
                                    "state": {k: state.get(k) for k in ("epoch", "pos", "global_step")}}
    except Exception as exc:
        info["ckpt_error"] = repr(exc)[:300]


def ship_resume(out, summary):
    """Write the resume tars of the candidates found by collect_job, within the size cap and the disk guard. Never
    raises; every outcome is in the run's job.json entry."""
    try:
        cands = [(job, run, info) for job, rec in summary.items() for run, info in rec["runs"].items()
                 if "resume_candidate" in info]
        cands.sort(key=lambda c: (not c[1].endswith("_all"),
                                  -(c[2]["resume_candidate"]["state"].get("global_step") or c[2]["resume_candidate"]["step"])))
        limit, total, touched = resume_max_bytes(), 0, set()
        for job, run, info in cands:
            touched.add(job)
            try:
                cand = info["resume_candidate"]
                d = out / job / "resume_ckpt" / run
                name = f"step-{cand['step']:06d}"
                tar = d / f"{name}.tar"
                if total + cand["bytes"] > limit:
                    info["resume_skipped"] = f"{cand['bytes']} bytes would pass the {limit / 2 ** 30:g} GiB cap"
                    continue
                if not tar.is_file() and shutil.disk_usage(out).free < cand["bytes"] + RESUME_MIN_FREE:
                    info["resume_skipped"] = f"disk: under {cand['bytes'] / 2 ** 30:.1f} + 10 GiB free"
                    continue
                d.mkdir(parents=True, exist_ok=True)
                for old in d.glob("step-*"):
                    if old.name not in (tar.name, f"{name}.state.json"):
                        old.unlink(missing_ok=True)
                if not tar.is_file():
                    _tar_ckpt(Path(cand["folder"]), tar)
                shutil.copy2(Path(cand["folder"]) / "state.json", d / f"{name}.state.json")
                total += cand["bytes"]
                st = cand["state"]
                info["resume_ckpt"] = {"step": cand["step"], "epoch": st.get("epoch"), "pos": st.get("pos"),
                                       "tar": str(tar.relative_to(out)), "bytes": tar.stat().st_size}
            except Exception as exc:              # keep going: the other candidates and jobs are unaffected
                info["ckpt_error"] = repr(exc)[:300]
        for job in touched:
            try:
                (out / job / "job.json").write_text(json.dumps(summary[job], ensure_ascii=False, indent=1) + "\n")
            except Exception:
                pass
    except Exception:
        pass


def collect_job(job, out, keep_fp32=False, resume=False):
    """jobs/<name> -> out/<name>/ and out/<name>/job.json; returns the job record. resume (full collect only): note the
    resume candidate of every unfinished VLM run (ship_resume writes the tars) and drop a finished run's old tar."""
    dst = out / job.name
    dst.mkdir(parents=True, exist_ok=True)
    o, runs = job / "private" / "out", job / "private" / "runs"
    rec = {"done": (o / "DONE").read_text().strip() if (o / "DONE").is_file() else "no DONE", "runs": {}, "val": []}
    for n in SMALL:
        if (o / n).is_file():
            shutil.copy2(o / n, dst / n)
    for f in sorted(o.glob("*.json")) if o.is_dir() else []:
        shutil.copy2(f, dst / f.name)
    for sub in ("val", "gen"):                    # validation records; gen = B200 fold sentences (kw.infer_val runs)
        if (o / sub).is_dir():
            for f in sorted((o / sub).rglob("*")):
                if f.is_file() and f.stat().st_size <= MAX_VAL_BYTES:
                    target = dst / sub / f.relative_to(o / sub)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
    rec["val"] = sorted(p.name for p in (o / "val").iterdir() if p.is_dir()) if (o / "val").is_dir() else []
    rec["gen"] = sorted(p.name for p in (o / "gen").iterdir() if p.is_dir()) if (o / "gen").is_dir() else []
    for log in sorted(o.glob("train_*.log")) + ([job / "run.log"] if (job / "run.log").is_file() else []):
        lines = log.read_text(errors="replace").splitlines()[-400:]
        (dst / log.name).write_text("\n".join(lines) + "\n")
    for run in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []:
        rd = dst / run.name
        rd.mkdir(exist_ok=True)
        for n in RUN_FILES:
            if (run / n).is_file():
                shutil.copy2(run / n, rd / n)
        epochs = sorted(int(e.name.split("-")[1]) for e in run.glob("epoch-*") if e.is_dir() and e.name.split("-")[1].isdigit()
                        and int(e.name.split("-")[1]) >= 2)   # epoch 1 is never scored (Gemini plan: e2, e3, e4)
        external = [n for n in epochs if (run / f"epoch-{n}" / "kw_train_meta.json").is_file()
                    and json.loads((run / f"epoch-{n}" / "kw_train_meta.json").read_text()).get("stage") == "external"]
        epochs = [n for n in epochs if n not in external]   # curriculum: external-only epochs are header-only adapters
        info = {"epoch3": 3 in epochs, "epochs": epochs, "external_only_epochs_skipped": external}
        for n in epochs:                          # every saved epoch (a run cut at the time limit keeps its earlier ones)
            tar = rd / f"{run.name}_e{n}_bf16.tar"
            if not tar.is_file():
                try:
                    cast_bf16(run / f"epoch-{n}", tar, arcname=f"epoch-{n}-bf16")
                except Exception as exc:           # keep going: the other jobs still get collected
                    info.setdefault("cast_error", {})[n] = repr(exc)[:300]
        if info["epoch3"]:
            if keep_fp32 and not (rd / f"{run.name}_e3.tar").is_file():
                with tarfile.open(rd / f"{run.name}_e3.tar", "w") as t:
                    t.add(run / "epoch-3", arcname="epoch-3")
        if run.name.startswith("clf_"):           # B200 T8 classifier: OOF (+ oof_fK_emb.npy embeddings), summary, log
            for f in sorted(run.rglob("*")):      # and (all) the model folder
                if f.is_file() and (f.suffix in (".jsonl", ".json", ".npy") or f.parent.name == "model"):
                    target = rd / f.relative_to(run)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.is_file() or target.stat().st_size != f.stat().st_size:
                        shutil.copy2(f, target)
            info["classifier"] = (run / "summary.json").is_file()
        if resume and not run.name.startswith("clf_") and not job.name.startswith(("bench_", "probe_")):
            if rec["done"].startswith("OK") or (run / "training_summary.json").is_file():
                old = dst / "resume_ckpt" / run.name   # finished since an earlier package: its resume tar is stale
                for f in old.glob("step-*") if old.is_dir() else []:
                    f.unlink(missing_ok=True)
            else:
                _resume_candidate(run, info)
        rec["runs"][run.name] = info
    (dst / "job.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    return rec


def collect(jobs, out, logs=None, keep_fp32=False, only=None):
    out.mkdir(parents=True, exist_ok=True)
    if only:
        return {only: collect_job(Path(jobs) / only, out, keep_fp32)}
    summary = {job.name: collect_job(job, out, keep_fp32, resume=True)
               for job in sorted(p for p in Path(jobs).iterdir() if p.is_dir())} if Path(jobs).is_dir() else {}
    ship_resume(out, summary)
    if logs and Path(logs).is_dir():
        shutil.copytree(logs, out / "_logs", dirs_exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    lines = [f"{sha256(p)}  {p.relative_to(out)}" for p in sorted(out.rglob("*"))
             if p.is_file() and p.name != "SHA256SUMS" and not p.name.endswith(".part")]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="B200 bundle result collector")
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--only", help="collect this one job right after it ends (no summary.json / SHA256SUMS)")
    args = ap.parse_args(argv)
    summary = collect(args.jobs, args.out, args.logs, args.keep_fp32, args.only)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
