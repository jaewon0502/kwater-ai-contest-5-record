"""Check the downloaded Qwen3-VL-8B weights against the pinned values of a q21 config (Q21, Colab).

    python3 tools/q21_verify_weights.py <config.json> <model dir> <out assets.json>

The same check colab/session_q21a.sh runs inline (moved here so q21b/q21c share it): per-file sha256 of
the safetensors shards, their total size, the index total_size, the README licence and a few config
fields, written to <out>. Exit 0 when nothing differs, 1 otherwise. Dev-only (not shipped).
"""
import hashlib, json, sys, time
from pathlib import Path
cfg, model_dir, out = json.load(open(sys.argv[1]))["model"], Path(sys.argv[2]), Path(sys.argv[3])
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()
problems, files = [], {}
for name, want in sorted(cfg["safetensors_sha256"].items()):
    path = model_dir / name
    if not path.is_file():
        problems.append(f"missing {name}")
        continue
    files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if files[name]["sha256"] != want:
        problems.append(f"sha256 {name}")
extra = sorted(p.name for p in model_dir.glob("*.safetensors") if p.name not in cfg["safetensors_sha256"])
if extra:
    problems.append(f"unexpected weight files {extra}")
total = sum(f["bytes"] for f in files.values())
if total != cfg["safetensors_bytes"]:
    problems.append(f"safetensors bytes {total} != {cfg['safetensors_bytes']}")
index_total = None
try:
    index_total = json.loads((model_dir / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
except (OSError, ValueError, KeyError) as exc:
    problems.append(f"index: {exc}")
if index_total != cfg["index_total_size"]:
    problems.append(f"index total_size {index_total} != {cfg['index_total_size']}")
license_value = None
try:
    lines = (model_dir / "README.md").read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            if line.split(":", 1)[0].strip() == "license":
                license_value = line.split(":", 1)[1].strip()
except OSError as exc:
    problems.append(f"README: {exc}")
if license_value != cfg["license"]:
    problems.append(f"license {license_value!r} != {cfg['license']!r}")
config = {}
try:
    config = json.loads((model_dir / "config.json").read_text())
except (OSError, ValueError) as exc:
    problems.append(f"config: {exc}")
text_cfg = config.get("text_config", {})
others = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(model_dir.iterdir())
          if p.is_file() and p.suffix in (".json", ".txt", ".md", ".jinja")}
record = {"ok": not problems, "problems": problems, "repo": cfg["repo"], "revision": cfg["revision"],
          "local_dir": str(model_dir), "license": license_value, "license_source": "README.md front matter",
          "index_total_size": index_total, "safetensors_bytes": total, "safetensors": files, "other_files": others,
          "model_type": config.get("model_type"), "architectures": config.get("architectures"),
          "num_hidden_layers": text_cfg.get("num_hidden_layers"), "hidden_size": text_cfg.get("hidden_size"),
          "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(("가중치 확인: 이상 없음" if not problems else "가중치 확인 실패: " + "; ".join(problems)) +
      f" · {total:,} 바이트 · 인덱스 {index_total} · 라이선스 {license_value}")
sys.exit(0 if not problems else 1)
