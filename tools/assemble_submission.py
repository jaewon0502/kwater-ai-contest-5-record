"""Build a runnable submission folder: exactly what goes into the ZIP, not yet compressed.

    .venv/bin/python tools/assemble_submission.py --out DIR [--fake-model NAME]
        [--model-dir P] [--adapter-dir P] [--prompt P] [--laws P] [--wheelhouse P | --no-wheelhouse]
        [--assets-json P] [--readme P] [--config-json JSON] [--fusion-probe P] [--link copy|hard] [--force]

Dev-only (not shipped). Written to DIR:
    main.py, README.md, requirements.lock          from submission_template/ (README.md: --readme when given)
    assets.json                                    the template (without its model entries when a fake
                                                   model is used) or --assets-json
    kw_config.json                                 the template + --fake-model + --config-json
    kw/__init__.py, kw/rt/**                       the runtime package (no caches)
    laws.jsonl                                     --laws, default: the organiser's statute file
    system_prompt.txt                              --prompt (name taken from prompt_file in the config)
    base_model/, adapter/                          --model-dir, --adapter-dir (copied or hard-linked)
    <fusion_probe>                                 --fusion-probe (A·B fusion; the name is fusion_probe in
                                                   the config, which --config-json must set; GPU 미검증)
    wheelhouse/                                    --wheelhouse, default: the baseline's wheels; every
                                                   line of requirements.lock must match a wheel's sha256

--link hard saves disk space for the model folders, but a hard link shares the file with its source:
changing the permissions or the content of one changes the other. Do not use it on sources under
00_원자료 if the assembled folder will be made read-only or edited.

The folder is checked before the function returns: every .py compiles, assets.json follows the
organiser's rules (kit zipcheck), kw_config.json holds only known keys of the right type (and a
header_thresholds of header codes with numbers in [0, 1]; fusion_mode / fusion_codes as
check_fusion_setting and check_fusion_probe say). A shipped
source that git does not track (a git-ignored *.npz in kw/rt, say) is named in the notes, because the
commit alone would not rebuild that submission.
"""

import argparse
import dataclasses
import hashlib
import json
import re
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import paths  # noqa: E402
from kw.rt.config import RuntimeConfig  # noqa: E402

TEMPLATE = REPO / "submission_template"
TEMPLATE_FILES = ("main.py", "README.md", "requirements.lock")
SKIP_NAMES = {"__pycache__", ".DS_Store", ".git", ".cache", ".ipynb_checkpoints", ".pytest_cache"}
ASSET_FIELDS = ("kind", "name", "source", "revision", "license", "use")
SEED_MAX = 4294967295


class AssembleError(Exception):
    """The folder cannot be built as asked; the message says what to fix."""


def _files(source):
    """Regular files below `source`, as sorted relative paths, without caches and hidden tool folders."""
    source = Path(source)
    found = []
    for folder, names, files in os.walk(source):
        names[:] = sorted(name for name in names if name not in SKIP_NAMES)
        for name in sorted(files):
            if name in SKIP_NAMES or name.endswith((".pyc", ".pyo")):
                continue
            path = Path(folder) / name
            if path.is_file():
                found.append(path.relative_to(source))
    return found


def _put(source, target, link="copy"):
    target.parent.mkdir(parents=True, exist_ok=True)
    if link == "hard":
        try:
            os.link(source, target)
            return
        except OSError:
            pass                               # another volume: copy instead
    shutil.copyfile(source, target)
    os.chmod(target, 0o644)


def _put_tree(source, target, link="copy"):
    source = Path(source)
    if not source.is_dir():
        raise AssembleError(f"폴더가 없습니다: {source}")
    files = _files(source)
    if not files:
        raise AssembleError(f"폴더가 비어 있습니다: {source}")
    for relative in files:
        _put(source / relative, target / relative, link)
    return len(files)


def _remove_tree(path):
    def retry(function, failed, _info):
        os.chmod(os.path.dirname(failed), stat.S_IRWXU)
        os.chmod(failed, stat.S_IRWXU)
        function(failed)
    shutil.rmtree(path, onerror=retry)


def _prepare_out(out, force):
    out = Path(out).resolve()
    raw = paths.RAW.resolve()
    if out == REPO or out in REPO.parents or raw == out or raw in out.parents or out in raw.parents:
        raise AssembleError(f"이 위치에는 만들 수 없습니다: {out}")
    if out.exists():
        if not out.is_dir():
            raise AssembleError(f"폴더가 아닙니다: {out}")
        entries = sorted(entry.name for entry in out.iterdir())
        if entries:
            if not force:
                raise AssembleError(f"폴더가 비어 있지 않습니다(--force 로 다시 만들 수 있음): {out}")
            if "main.py" not in entries or "kw" not in entries:
                raise AssembleError(f"이전에 만든 제출 폴더가 아니라서 지우지 않습니다: {out}")
            os.chmod(out, stat.S_IRWXU)
            _remove_tree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def check_assets(data):
    """The organiser's assets.json rules (kit/zipcheck.py manifest). Raises AssembleError."""
    if not isinstance(data, dict) or data.get("schema_version") != "1.0":
        raise AssembleError("assets.json: schema_version 은 \"1.0\" 이어야 합니다")
    seed = data.get("seed")
    if type(seed) is not int or not 0 <= seed <= SEED_MAX:
        raise AssembleError("assets.json: seed 는 0~4294967295 정수여야 합니다")
    if not isinstance(data.get("assets"), list):
        raise AssembleError("assets.json: assets 배열이 없습니다")
    for index, item in enumerate(data["assets"]):
        ok = (isinstance(item, dict) and set(ASSET_FIELDS) <= item.keys() and item["kind"] in ("model", "data", "library")
              and all(isinstance(item[name], str) and item[name].strip() for name in ASSET_FIELDS))
        if not ok:
            raise AssembleError(f"assets.json: assets[{index}] 의 여섯 칸(kind, name, source, revision, license, use)을 확인하세요")


def declares_casebook(assets, caselib_name, digest):
    """True when the parsed assets.json has exactly one data entry whose name holds `caselib_name` (the casebook's
    file name in the submission) and whose revision holds `digest` (the sha256 of the casebook shipped there).
    Used for text mode caselib2_outcome by big/assemble27.py and tools/pack_zip.py check_config."""
    items = assets.get("assets") if isinstance(assets, dict) else None
    named = [item for item in items or [] if isinstance(item, dict) and item.get("kind") == "data"
             and caselib_name in str(item.get("name", ""))]
    return len(named) == 1 and digest in str(named[0].get("revision", ""))


def check_config(values):
    """Known keys with the declared type only. Returns the RuntimeConfig. Raises AssembleError."""
    if not isinstance(values, dict):
        raise AssembleError("kw_config.json: JSON 객체여야 합니다")
    types = {field.name: field.type for field in dataclasses.fields(RuntimeConfig)}
    for key, value in values.items():
        if key not in types:
            raise AssembleError(f"kw_config.json: 모르는 항목 {key!r}")
        if type(value) is not types[key]:
            raise AssembleError(f"kw_config.json: {key} 는 {types[key].__name__} 형식이어야 합니다 (지금 {value!r})")
    cfg = RuntimeConfig(**values)
    check_header_thresholds(cfg)
    check_fusion_setting(cfg)
    check_text_mode(cfg)
    return cfg


def check_text_mode(cfg):
    """text_mode is one of kw.rt.textmode.MODES ("" counts as normal, as in the runner), and min_lowconf comes
    with header_thresholds. The runtime would write normal lines otherwise, so a text-test ZIP would silently
    equal its pair. outcome_min_prob is a number in [0, 1], and not 0 only with caselib2_outcome.
    Raises AssembleError."""
    from kw.rt import textmode
    mode = getattr(cfg, "text_mode", "normal") or "normal"         # a kw/rt without the setting has none
    if mode not in textmode.MODES:
        raise AssembleError(f"kw_config.json: text_mode 는 {', '.join(map(repr, textmode.MODES))} 중 하나여야 합니다 (지금 {mode!r})")
    # min_lowconf ranks items by P(Y) / header threshold; without thresholds the runtime would write normal lines.
    if mode == getattr(textmode, "MIN_LOWCONF", None) and not (getattr(cfg, "header_thresholds", None) or {}):
        raise AssembleError(f"kw_config.json: text_mode {mode!r} 는 header_thresholds 와 함께만 씁니다 "
                            "(머리줄 P(Y) ÷ 임계값으로 확신이 낮은 항목을 고릅니다)")
    # caselib / caselib2 read their casebook from caselib_file; without it the runtime would write normal lines.
    caselib_file = getattr(cfg, "caselib_file", "") or ""
    casebook_modes = getattr(textmode, "CASEBOOK_MODES", (getattr(textmode, "CASELIB", None),))
    if mode in casebook_modes and not caselib_file:
        raise AssembleError(f"kw_config.json: text_mode {mode!r} 는 caselib_file(사례집 파일 이름)과 함께만 씁니다")
    if caselib_file and mode not in casebook_modes:
        raise AssembleError(f"kw_config.json: caselib_file 은 text_mode {', '.join(map(repr, casebook_modes))} 에서만 씁니다 (지금 {mode!r})")
    # caselib2_outcome's gate: a number in [0, 1]; the runtime would write normal lines otherwise. Any other
    # mode never reads it, so a value there would be a setting that silently does nothing.
    gate = getattr(cfg, "outcome_min_prob", 0.0)                   # a kw/rt without caselib2_outcome has none
    outcome_mode = getattr(textmode, "CASELIB2_OUTCOME", None)
    if mode == outcome_mode or gate != 0.0:
        try:
            gate = textmode.outcome_gate(gate)
        except ValueError:
            raise AssembleError(f"kw_config.json: outcome_min_prob 는 0~1 사이의 수여야 합니다 (지금 {gate!r})") from None
        if gate and mode != outcome_mode:
            raise AssembleError(f"kw_config.json: outcome_min_prob 은 text_mode {outcome_mode!r} 에서만 씁니다 (지금 {mode!r})")
    if caselib_file:
        # a plain .json file at the submission root that no other shipped file uses
        taken = {"kw_config.json", "assets.json", "README.md", "main.py", "requirements.txt",
                 getattr(cfg, "laws_file", ""), getattr(cfg, "prompt_file", ""), getattr(cfg, "fusion_probe", "")}
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", caselib_file) \
                or caselib_file.lower() in {name.lower() for name in taken if name}:   # case-insensitive file systems
            raise AssembleError(f"kw_config.json: caselib_file 은 제출 폴더 맨 위의 다른 파일과 겹치지 않는 .json 이름이어야 합니다 "
                                f"(지금 {caselib_file!r})")


def check_fusion_setting(cfg):
    """fusion_mode is "prob" or "logit"; fusion_codes are distinct header codes; either one away from its
    default ("prob", []) needs fusion_probe; with fusion_probe, fusion_weight_a is a number in [0, 1]. The
    runtime would switch fusion off over any of these. The probe file itself (and that fusion_codes are
    its codes) is checked by check_fusion_probe (assemble) and tools/pack_zip.py. Raises AssembleError."""
    from kw.rt import fusion
    mode = getattr(cfg, "fusion_mode", fusion.DEFAULT_MODE)          # a kw/rt without Q15 has neither
    codes = getattr(cfg, "fusion_codes", [])
    if fusion.mode_value(mode) is None:
        raise AssembleError(f"kw_config.json: fusion_mode 는 {' 또는 '.join(map(repr, fusion.MODES))} 여야 합니다 (지금 {mode!r})")
    if not isinstance(codes, list) or not all(type(code) is str for code in codes):
        raise AssembleError(f"kw_config.json: fusion_codes 는 코드 이름(문자열)의 목록이어야 합니다 (지금 {codes!r})")
    repeated = sorted({code for code in codes if codes.count(code) > 1})
    if repeated:
        raise AssembleError(f"kw_config.json: fusion_codes 에 같은 코드가 두 번 이상 있습니다: {', '.join(repeated)}")
    if codes:
        from kw.rt import header
        from kw.rt.codes import RARE_CODES
        known = header.header_codes(cfg)
        for code in codes:
            if code not in known:
                why = (" (include_rare_codes 가 false 라 희귀 코드에는 머리줄이 없습니다)" if code in RARE_CODES
                       else f" (가능: {', '.join(known)})")
                raise AssembleError(f"kw_config.json: fusion_codes 의 {code!r} 는 머리줄 코드가 아닙니다{why}")
    if not str(getattr(cfg, "fusion_probe", "") or "").strip():
        if mode != fusion.DEFAULT_MODE or codes:
            raise AssembleError("kw_config.json: fusion_mode·fusion_codes 는 fusion_probe 와 함께만 씁니다 "
                                f"(fusion_probe 가 비어 있는데 fusion_mode {mode!r}, fusion_codes {codes!r})")
        return
    if fusion.weight_value(getattr(cfg, "fusion_weight_a", None)) is None:
        raise AssembleError(f"kw_config.json: fusion_weight_a 는 0 이상 1 이하의 숫자여야 합니다 (지금 {cfg.fusion_weight_a!r})")


def fusion_codes_outside(probe, cfg):
    """fusion_codes of cfg that are not codes of the probe (the runtime turns fusion off over them)."""
    return [code for code in (getattr(cfg, "fusion_codes", None) or []) if code not in probe.codes]


def check_fusion_probe(path, cfg):
    """The probe file loads as the runtime loads it (kw.rt.fusion.load_probe, no pickle) with codes that
    are header codes of cfg, and fusion_codes are codes of the probe. Returns the Probe. Raises AssembleError."""
    from kw.rt import fusion, header
    try:
        probe = fusion.load_probe(path, known_codes=header.header_codes(cfg))
    except (fusion.ProbeError, OSError) as exc:
        raise AssembleError(f"A·B 결합 프로브 파일을 쓸 수 없습니다: {exc}") from exc
    outside = fusion_codes_outside(probe, cfg)
    if outside:
        raise AssembleError(f"kw_config.json: fusion_codes 의 {', '.join(outside)} 는 프로브의 코드가 아닙니다 "
                            f"(프로브 코드: {', '.join(probe.codes)})")
    return probe


def check_header_thresholds(cfg):
    """header_thresholds holds only header codes of this configuration, each with a number in [0, 1].
    The runtime would ignore anything else with a note (kw.rt.header.effective_thresholds); a ZIP
    must not ship a setting that does not mean what it says. Raises AssembleError."""
    thresholds = getattr(cfg, "header_thresholds", None) or {}       # a kw/rt without the setting has none
    if not thresholds:
        return
    from kw.rt import header
    from kw.rt.codes import RARE_CODES
    codes = header.header_codes(cfg)
    for key, value in thresholds.items():
        if key not in codes:
            why = (" (include_rare_codes 가 false 라 희귀 코드에는 머리줄이 없습니다)" if key in RARE_CODES
                   else f" (가능: {', '.join(codes)})")
            raise AssembleError(f"kw_config.json: header_thresholds 의 {key!r} 는 머리줄 코드가 아닙니다{why}")
        if header.threshold_value(value) is None:
            raise AssembleError(f"kw_config.json: header_thresholds[{key!r}] 는 0 이상 1 이하의 숫자여야 합니다 (지금 {value!r})")


def lock_lines(text):
    """[(name, version, sha256)] from requirements.lock; raises AssembleError on a line the server rejects."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if line.lstrip().startswith("-") or "://" in line or len(parts) != 2 or "==" not in parts[0] \
                or not parts[1].startswith("--hash=sha256:"):
            raise AssembleError(f"requirements.lock {number}행: '이름==버전 --hash=sha256:값' 형식이 아닙니다")
        name, version = parts[0].split("==", 1)
        rows.append((name, version, parts[1].split(":", 1)[1]))
    return rows


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_wheelhouse(out):
    """Every locked package has a wheel with that sha256, and no wheel is left unlocked."""
    rows = lock_lines((out / "requirements.lock").read_text(encoding="utf-8"))
    wheels = {path.name: _sha256(path) for path in sorted((out / "wheelhouse").glob("*.whl"))}
    hashes = set(wheels.values())
    missing = [f"{name}=={version}" for name, version, digest in rows if digest not in hashes]
    if missing:
        raise AssembleError(f"wheelhouse 에 requirements.lock 의 해시와 맞는 wheel 이 없습니다: {', '.join(missing)}")
    locked = {digest for _, _, digest in rows}
    extra = [name for name, digest in wheels.items() if digest not in locked]
    if extra:
        raise AssembleError(f"requirements.lock 에 없는 wheel 이 wheelhouse 에 있습니다: {', '.join(extra)}")
    return len(rows)


def shipped_sources():
    """Repository files that assemble() copies or reads to build the code part of a submission, as
    sorted POSIX paths relative to the repository: kw/__init__.py, kw/rt/** and the template files."""
    found = ["kw/__init__.py"] + [f"kw/rt/{path.as_posix()}" for path in _files(REPO / "kw" / "rt")]
    found += [f"submission_template/{name}" for name in TEMPLATE_FILES + ("kw_config.json", "assets.json")]
    return sorted(found)


def untracked_sources():
    """The shipped_sources() that git does not track, git-ignored files included (.gitignore ignores
    *.npz, *.pt, *.bin ... in every folder); None when git cannot tell (no repository, no git)."""
    try:
        listed = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", "kw/__init__.py", "kw/rt", "submission_template"],
                                capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    tracked = set(os.fsdecode(listed).split("\0"))
    return [name for name in shipped_sources() if name not in tracked]


def assemble(out, fake_model="", model_dir=None, adapter_dir=None, prompt=None, laws=None, wheelhouse=None,
             assets_json=None, config=None, link="copy", force=False, with_wheelhouse=True, readme=None,
             fusion_probe=None, caselib=None):
    """Build the folder and return a report dict. Raises AssembleError when it cannot be built.
    fusion_probe is the source .npz of A·B fusion, copied to the config's fusion_probe name.
    caselib is the source casebook JSON of text mode caselib, copied byte for byte to the config's caselib_file."""
    if link not in ("copy", "hard"):
        raise AssembleError("link 는 copy 또는 hard 여야 합니다")
    template_config = json.loads((TEMPLATE / "kw_config.json").read_text(encoding="utf-8"))
    values = dict(template_config)
    if fake_model:
        from kw.rt import fakes
        if fake_model not in fakes.FAKES:
            raise AssembleError(f"모르는 가짜 모델 {fake_model!r} (가능: {', '.join(fakes.FAKES)})")
        values["fake_model"] = fake_model
    if model_dir and not adapter_dir and "adapter_dir" not in (config or {}):
        values["adapter_dir"] = ""                 # a merged model: nothing to put on top
    values.update(config or {})
    cfg = check_config(values)
    for name in ("model_dir", "adapter_dir", "prompt_file", "laws_file", "fusion_probe", "caselib_file"):
        relative = getattr(cfg, name, "")            # a kw/rt without fusion_probe / caselib_file has none
        if relative and (Path(relative).is_absolute() or ".." in Path(relative).parts):
            raise AssembleError(f"kw_config.json: {name} 는 제출 폴더 안의 상대 경로여야 합니다 (지금 {relative!r})")
    wanted_probe = getattr(cfg, "fusion_probe", "")
    if fusion_probe and not wanted_probe:
        raise AssembleError("--fusion-probe 를 주었는데 kw_config.json 의 fusion_probe 가 비어 있습니다 (--config-json 으로 이름을 주세요)")
    if wanted_probe and not fusion_probe:
        raise AssembleError(f"kw_config.json 의 fusion_probe 가 {wanted_probe!r} 인데 --fusion-probe 로 넣을 파일을 주지 않았습니다")
    if fusion_probe:
        if not Path(fusion_probe).is_file():
            raise AssembleError(f"A·B 결합 프로브 파일이 없습니다: {fusion_probe}")
        check_fusion_probe(fusion_probe, cfg)
    wanted_caselib = str(getattr(cfg, "caselib_file", "") or "").strip()
    if caselib and not wanted_caselib:
        raise AssembleError("--caselib 를 주었는데 kw_config.json 의 caselib_file 이 비어 있습니다 (--config-json 으로 이름을 주세요)")
    if wanted_caselib and not caselib:
        raise AssembleError(f"kw_config.json 의 caselib_file 이 {wanted_caselib!r} 인데 --caselib 로 넣을 파일을 주지 않았습니다")
    if caselib:
        if not Path(caselib).is_file():
            raise AssembleError(f"사례집 파일이 없습니다: {caselib}")
        from kw.rt import textmode
        from kw.rt.laws import LawIndex
        try:
            book = textmode.load_casebook_for(getattr(cfg, "text_mode", "") or "", caselib)
        except (ValueError, OSError) as exc:
            raise AssembleError(f"사례집 파일을 쓸 수 없습니다: {exc}") from None
        # the statute index the runtime will use: the shipped laws_file, or the packaged defaults without one
        if cfg.laws_file:
            laws_for_check = Path(laws) if laws else paths.LAWS_JSONL
            if not laws_for_check.is_file():
                raise AssembleError(f"법령 파일이 없습니다: {laws_for_check}")
            index = LawIndex.load(laws_for_check)
        else:
            index = LawIndex.load(None)
        unknown = sorted({article for article in textmode.casebook_articles(book) if not index.exists(article)})
        if unknown:
            why = ("그 사례는 절대 쓰이지 않습니다" if getattr(cfg, "text_mode", "") == getattr(textmode, "CASELIB", None)
                   else "caselib2 는 그 조문을 출처로 그대로 적습니다")
            raise AssembleError(f"사례집의 조문이 법령 파일에 없습니다 ({why}): {', '.join(unknown)}")
        # caselib2_outcome with a casebook that has no outcome sentence writes the caselib2 lines
        if getattr(cfg, "text_mode", "") == getattr(textmode, "CASELIB2_OUTCOME", None) and not textmode.casebook_outcomes(book):
            raise AssembleError("사례집에 결과 구절(outcome)이 하나도 없습니다. text_mode caselib2_outcome 은 이 사례집으로 caselib2 와 같은 줄을 씁니다")

    assets = json.loads(Path(assets_json or TEMPLATE / "assets.json").read_text(encoding="utf-8"))
    if fake_model and not assets_json:
        assets["assets"] = [item for item in assets["assets"] if item.get("kind") != "model"]
    check_assets(assets)

    if readme and not Path(readme).is_file():
        raise AssembleError(f"README 파일이 없습니다: {readme}")
    out = _prepare_out(out, force)
    for name in TEMPLATE_FILES:
        _put(Path(readme) if name == "README.md" and readme else TEMPLATE / name, out / name)
    (out / "assets.json").write_text(json.dumps(assets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "kw_config.json").write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _put(REPO / "kw" / "__init__.py", out / "kw" / "__init__.py")
    n_runtime = _put_tree(REPO / "kw" / "rt", out / "kw" / "rt")

    notes = []
    untracked = untracked_sources()
    if untracked:
        notes.append("git 이 추적하지 않는 파일(무시 목록에 든 파일 포함)을 실행 코드로 넣었습니다. "
                     "커밋만으로는 이 제출물을 다시 만들 수 없습니다: " + ", ".join(untracked))
    laws_source = Path(laws) if laws else paths.LAWS_JSONL
    if cfg.laws_file:
        if not laws_source.is_file():
            raise AssembleError(f"법령 파일이 없습니다: {laws_source}")
        _put(laws_source, out / cfg.laws_file)
    if caselib:
        if (out / wanted_caselib).exists():
            raise AssembleError(f"caselib_file {wanted_caselib!r} 이 제출 폴더의 다른 파일과 겹칩니다")
        _put(Path(caselib), out / wanted_caselib)        # verbatim: the casebook is used as written
        outcomes = textmode.casebook_outcomes(book)
        notes.append(f"사례집 {wanted_caselib}: {textmode.casebook_size(book)}건 (원본 {caselib})"
                     + (f", 결과 구절 {outcomes}건 · P(Y) 문턱 {cfg.outcome_min_prob:g}" if outcomes else ""))
    if prompt:
        if not Path(prompt).is_file():
            raise AssembleError(f"프롬프트 파일이 없습니다: {prompt}")
        _put(Path(prompt), out / cfg.prompt_file)
    elif not fake_model:
        notes.append(f"--prompt 가 없어 {cfg.prompt_file} 을 넣지 않았습니다")
    n_model = n_adapter = 0
    if model_dir:
        n_model = _put_tree(model_dir, out / cfg.model_dir, link)
    elif not fake_model:
        notes.append(f"--model-dir 가 없어 {cfg.model_dir}/ 를 넣지 않았습니다 (이대로 실행하면 모든 사진이 기본 줄)")
    if adapter_dir:
        if not cfg.adapter_dir:
            raise AssembleError("--adapter-dir 를 주었는데 kw_config.json 의 adapter_dir 가 비어 있습니다")
        n_adapter = _put_tree(adapter_dir, out / cfg.adapter_dir, link)
    if fusion_probe:
        target = out / cfg.fusion_probe
        if target.exists():
            raise AssembleError(f"fusion_probe {cfg.fusion_probe!r} 가 이미 넣은 파일과 겹칩니다")
        _put(Path(fusion_probe), target)

    n_locked = 0
    if with_wheelhouse:
        n_wheels = _put_tree(wheelhouse or paths.BASELINE_DIR / "wheelhouse", out / "wheelhouse")
        n_locked = check_wheelhouse(out)
        if n_wheels != n_locked:
            notes.append(f"wheelhouse 파일 {n_wheels}개 중 wheel 은 {n_locked}개입니다")
    else:
        notes.append("wheelhouse/ 를 넣지 않았습니다. requirements.lock 이 있으므로 ZIP 으로 묶기 전에 넣어야 합니다(E01)")

    files = _files(out)
    for relative in files:
        if relative.suffix == ".py":
            try:
                compile((out / relative).read_text(encoding="utf-8"), str(relative), "exec")
            except SyntaxError as exc:
                raise AssembleError(f"문법 오류: {relative} {exc.lineno}행") from exc
    return {
        "out": str(out), "n_files": len(files), "bytes": sum((out / relative).stat().st_size for relative in files),
        "n_runtime_files": n_runtime, "n_model_files": n_model, "n_adapter_files": n_adapter, "n_locked_wheels": n_locked,
        "config": values, "n_assets": len(assets["assets"]), "seed": assets["seed"], "notes": notes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="제출 폴더(압축 전)를 만든다")
    parser.add_argument("--out", type=Path, required=True, help="만들 폴더")
    parser.add_argument("--fake-model", default="", help="가짜 모델 이름 (점검용; kw.rt.fakes 참고)")
    parser.add_argument("--model-dir", type=Path, help="기반 모델(또는 병합 모델) 폴더")
    parser.add_argument("--adapter-dir", type=Path, help="LoRA 어댑터 폴더")
    parser.add_argument("--prompt", type=Path, help="시스템 프롬프트 파일")
    parser.add_argument("--laws", type=Path, help="법령 조문 파일 (기본: 운영사 laws.jsonl)")
    parser.add_argument("--wheelhouse", type=Path, help="wheel 폴더 (기본: 운영사 베이스라인의 wheelhouse)")
    parser.add_argument("--no-wheelhouse", action="store_true", help="wheelhouse/ 를 넣지 않는다")
    parser.add_argument("--assets-json", type=Path, help="assets.json 을 이 파일로 바꾼다")
    parser.add_argument("--readme", type=Path, help="README.md 를 이 파일로 바꾼다")
    parser.add_argument("--config-json", default="", help="kw_config.json 에 덮어쓸 항목 (JSON 객체)")
    parser.add_argument("--fusion-probe", type=Path, help="A·B 결합 프로브 .npz (config 의 fusion_probe 이름으로 넣는다)")
    parser.add_argument("--caselib", type=Path, help="문장 모드 caselib·caselib2 의 사례집 JSON (config 의 caselib_file 이름으로 그대로 넣는다)")
    parser.add_argument("--link", choices=("copy", "hard"), default="copy", help="모델 폴더를 넣는 방식")
    parser.add_argument("--force", action="store_true", help="이전에 만든 폴더를 지우고 다시 만든다")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config_json) if args.config_json else {}
        report = assemble(args.out, args.fake_model, args.model_dir, args.adapter_dir, args.prompt, args.laws,
                          args.wheelhouse, args.assets_json, config, args.link, args.force, not args.no_wheelhouse,
                          readme=args.readme, fusion_probe=args.fusion_probe, caselib=args.caselib)
    except (AssembleError, ValueError, OSError) as exc:
        print(f"만들지 못했습니다: {exc}")
        return 1
    print(f"제출 폴더: {report['out']}")
    print(f"  파일 {report['n_files']}개 · {report['bytes'] / 1024 ** 2:.1f}MiB"
          f" (kw/rt {report['n_runtime_files']}개 · 모델 {report['n_model_files']}개 · 어댑터 {report['n_adapter_files']}개"
          f" · wheel {report['n_locked_wheels']}개)")
    print(f"  assets.json: 항목 {report['n_assets']}개 · seed {report['seed']}")
    print("  kw_config.json: " + json.dumps(report["config"], ensure_ascii=False))
    for note in report["notes"]:
        print(f"  주의: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
