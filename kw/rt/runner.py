"""The scoring run: manifest -> photos -> generator -> post-processing -> submission.jsonl (contract C11).

Runtime module, shipped in the submission ZIP: standard library plus PIL here; torch and the model
are imported only when the real generator is built.

run() never raises and leaves one file in the output folder, submission.jsonl, with one valid line
per manifest id:
  * the manifest may hold blank lines, broken lines and repeated ids;
  * a missing or undecodable photo gets a fallback line (no_visible_hazard) and the rest continue;
  * a batch that raises, GPU memory shortage included, is split in halves down to single photos, and
    a photo that still fails gets a fallback line; an exception that cannot even be printed costs
    that batch only;
  * when the model cannot be built (or CUDA is absent and cfg.allow_cpu is False) every photo gets a
    fallback line;
  * when the time budget runs short the token cap is lowered first, then generation stops and the
    remaining photos get fallback lines (kw.rt.timebudget);
  * with cfg.header_thresholds set and a generator that writes the Y/N header from it (kw.rt.vlm),
    a photo with header_probs keeps the codes kw.rt.header.threshold_codes picks (contract C9);
    with cfg.fusion_probe too (A·B fusion), a photo with fused_probs is decided by those instead;
  * cfg.text_mode (kw.rt.textmode) rewrites texts of the finished lines at every write, so it always
    sees the whole run so far; min_lowconf gets the recorded P(Y) of every photo (_text_mode_probs);
  * with hard_stop=True (main.py) the model is loaded and run in a child process (fork). The child
    sends each finished batch through a pipe; this process keeps the output folder and the clock.
    cfg.hard_stop_grace_sec after the budget the child is killed, so a generate() call that hangs,
    even inside C code that holds the GIL, is cut off. A child that crashes (abort, segfault, an
    out-of-memory kill) costs only the photos it had not answered yet, and main.py still ends with
    exit code 0. When fork is not available (or cfg.isolate_generation is False) generation runs in
    this process and a timer thread does the cut-off, which a GIL-holding call can defeat.
The output folder: a submission.jsonl that cannot be overwritten (read-only, a folder, a link) is
replaced, empty folders are removed, and what this run created there (the cache folder when TMPDIR
is inside the output folder) is removed at the end. A file someone else left there is reported, not
deleted. A fallback file is written as soon as the manifest is read and replaced by the real one at
the end. Progress goes to stdout only. With KW_DEBUG_DIR set (local runs only) raw.jsonl is written there.

Run it the way the server does:
    .venv/bin/python submission_template/main.py --input-dir IN --output-dir OUT
"""

import collections
import dataclasses
import gc
import json
import os
import random
import re
import select
import shutil
import signal
import stat
import sys
import threading
import time
import warnings
from pathlib import Path

from kw.rt import offline, timebudget
from kw.rt.config import MAX_HAZARDS, RuntimeConfig
from kw.rt.generator import GenOut, chunk

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG", ".webp", ".bmp")
# Readers check_image may use (a multi-picture JPEG (MPO) opens as JPEG; GIF and TIFF give their first
# frame, as kw.rt.vlm.load_image does). JPEG, PNG and BMP are loaded by Image.preinit(); the other
# three are imported in check_image.
IMAGE_FORMATS = ("JPEG", "PNG", "BMP", "WEBP", "GIF", "TIFF")
FALLBACK_SCENE = "사진에서 확인되는 범위에서는 뚜렷한 위험요인이 보이지 않는다."
SEED_MAX = 4294967295
RESULT_NAME = "submission.jsonl"
FINISH_GRACE_SEC = 60        # after the generation child is gone, the final write gets this long before the timer fires
DRAIN_SEC = 2.0              # reading what a killed child had already sent

# The kit reports E05 when the run log holds one of these, so a shortage that was handled here is
# logged in other words.
_MEMORY_WORDS = re.compile(
    r"CUDA out of memory|out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation", re.IGNORECASE)


def say(message):
    """Progress line on stdout. A closed or ASCII-only stdout must not stop the run."""
    try:
        print(message, flush=True)
    except Exception:
        pass


def _text(value):
    """str(value), or something printable when str() itself raises."""
    try:
        return str(value)
    except BaseException:
        pass
    try:
        return repr(value)
    except BaseException:
        return "<표시할 수 없는 값>"


def _type_name(value):
    try:
        name = type(value).__name__
        return name if isinstance(name, str) else "?"
    except BaseException:
        return "?"


def _clean(value, limit=200):
    try:
        return _MEMORY_WORDS.sub("GPU-메모리-부족", " ".join(_text(value).split()))[:limit]
    except BaseException:
        return "?"


def is_memory_error(exc):
    try:
        return isinstance(exc, MemoryError) or _MEMORY_WORDS.search(_type_name(exc) + " " + _text(exc)) is not None
    except BaseException:
        return False


def _describe(exc):
    """One short line about an exception. Never raises, whatever the exception's __str__ does."""
    try:
        if is_memory_error(exc):
            return "GPU 메모리 부족"
        return f"{_clean(_type_name(exc), 60)}: {_clean(exc)}"
    except BaseException:
        return "알 수 없는 오류"


def _int(value, default, low, high):
    if isinstance(value, bool):
        return default
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


# ----------------------------------------------------------------------------------------------
# Inputs.

def load_config(root):
    """RuntimeConfig from <root>/kw_config.json. A file with unknown keys still applies the known ones."""
    path = Path(root) / "kw_config.json"
    try:
        return RuntimeConfig.load(path)
    except Exception as exc:
        say(f"주의: kw_config.json 을 그대로 읽지 못했습니다 ({_describe(exc)}). 아는 항목만 적용합니다.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {field.name for field in dataclasses.fields(RuntimeConfig)}
        return RuntimeConfig(**{key: value for key, value in data.items() if key in known})
    except Exception:
        return RuntimeConfig()


def read_manifest(input_dir):
    """(ids, stats): image ids in manifest order without repeats. Never raises.

    Blank lines, lines that are not a JSON object with an image_id, and repeated ids are skipped and
    counted. Lines are split the way the organiser's checker splits them (str.splitlines).
    """
    stats = {"lines": 0, "blank": 0, "bad": 0, "duplicates": 0, "error": ""}
    ids, seen = [], set()
    try:
        with open(os.path.join(input_dir, "manifest.jsonl"), "rb") as handle:
            text = handle.read().decode("utf-8-sig", errors="replace")
    except OSError as exc:
        stats["error"] = type(exc).__name__
        return ids, stats
    for row in text.splitlines():
        stats["lines"] += 1
        if not row.strip():
            stats["blank"] += 1
            continue
        try:
            record = json.loads(row)
            image_id = record["image_id"] if isinstance(record, dict) else None
        except (ValueError, KeyError, RecursionError):
            image_id = None
        if isinstance(image_id, bool) or not isinstance(image_id, (str, int)):
            stats["bad"] += 1
            continue
        if image_id in seen:
            stats["duplicates"] += 1
            continue
        seen.add(image_id)
        ids.append(image_id)
    return ids, stats


def _file_stem(image_id):
    """The id as a file name stem, or None when it could point outside the images folder."""
    name = str(image_id)
    if not name or len(name) > 200 or name.startswith(".") or any(ch in name for ch in "/\\\x00"):
        return None
    return name


def locate_images(input_dir, ids):
    """{image_id: path} for the photos that exist under <input_dir>/images. Never raises."""
    images_dir = os.path.join(input_dir, "images")
    found = {}
    for image_id in ids:
        stem = _file_stem(image_id)
        if stem is None:
            continue
        for extension in IMAGE_EXTENSIONS:
            candidate = os.path.join(images_dir, stem + extension)
            if os.path.isfile(candidate):
                found[image_id] = Path(candidate)
                break
    if len(found) < len(ids):
        # Some other extension or letter case: one listing of the images folder settles it.
        try:
            by_stem = {}
            for entry in sorted(os.scandir(images_dir), key=lambda item: item.name):
                if entry.is_file():
                    by_stem.setdefault(os.path.splitext(entry.name)[0].lower(), entry.path)
            for image_id in ids:
                stem = _file_stem(image_id)
                if image_id not in found and stem is not None and stem.lower() in by_stem:
                    found[image_id] = Path(by_stem[stem.lower()])
        except OSError:
            pass
    return found


def ids_from_images(input_dir):
    """File name stems of <input_dir>/images, sorted: the last resort when the manifest gives no id."""
    try:
        names = sorted(entry.name for entry in os.scandir(os.path.join(input_dir, "images")) if entry.is_file())
    except OSError:
        return []
    return list(dict.fromkeys(os.path.splitext(name)[0] for name in names if not name.startswith(".")))


def check_image(path, pixel_limit):
    """(ok, reason, (width, height) or None): can this photo be decoded into RGB?

    Only the IMAGE_FORMATS readers are used (GIF and TIFF: the first frame). A photo above
    pixel_limit pixels is refused before any decoding (decompression bomb). JPEGs are decoded at
    reduced size, which still reads the whole stream, so a truncated file is caught without the cost
    of a full decode. The EXIF block is not looked at: kw.rt.vlm.load_image reads the orientation
    in a way that cannot fail (kw.rt.vlm.orient), so a photo passed here reaches the model.
    """
    try:
        from PIL import Image
    except Exception:
        return True, "", None                 # nothing to check with; the generator will find out
    try:
        from PIL import GifImagePlugin, TiffImagePlugin, WebPImagePlugin  # noqa: F401  (registers the readers)
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Image.preinit()
            with Image.open(path, formats=[name for name in IMAGE_FORMATS if name in Image.OPEN]) as image:
                width, height = image.size
                if width < 1 or height < 1:
                    return False, "크기가 0", None
                if width * height > pixel_limit:
                    return False, f"픽셀 수 초과({width}x{height})", (width, height)
                if image.format in ("JPEG", "MPO"):
                    image.draft("RGB", (320, 320))
                image.load()
                image.convert("RGB")          # CMYK, palette, 16-bit and alpha modes must convert
    except Exception as exc:
        return False, _clean(type(exc).__name__, 60), None
    return True, "", (width, height)


def resolve_seed(root):
    """(seed, source): KWATER_SEED, else the seed declared in assets.json, else 42."""
    try:
        seed = int(os.environ.get("KWATER_SEED", ""))
        if 0 <= seed <= SEED_MAX:
            return seed, "KWATER_SEED"
    except ValueError:
        pass
    try:
        seed = json.loads((Path(root) / "assets.json").read_text(encoding="utf-8"))["seed"]
        if type(seed) is int and 0 <= seed <= SEED_MAX:
            return seed, "assets.json"
    except Exception:
        pass
    return 42, "기본값"


def seed_everything(seed):
    """Seed random, and numpy / torch when they are already imported (called again after the model loads).

    The torch backend switches are the ones the organiser baseline sets in its seed_all().
    """
    random.seed(seed)
    try:
        numpy = sys.modules.get("numpy")
        if numpy is not None:
            numpy.random.seed(seed)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    except Exception as exc:
        say(f"주의: 시드 고정 중 오류 ({_describe(exc)})")


# ----------------------------------------------------------------------------------------------
# Generator.

def build_generator(cfg, root):
    """(generator, label). Raises when the generator cannot be built; None when CUDA is required and absent."""
    name = str(cfg.fake_model or "").strip()
    if name:
        from kw.rt import fakes
        if cfg.fake_import_check is True:
            fakes.import_check(say)
        return fakes.make(name, cfg), f"가짜 모델 {name}"
    import torch
    if not torch.cuda.is_available() and cfg.allow_cpu is not True:
        return None, "CUDA 없음"
    from kw.rt import vlm                      # heavy; only the real path needs it
    return vlm.load_generator(cfg, root), "실제 모델"


def _free_memory():
    gc.collect()
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _as_out(value):
    """Whatever generate() returned for one photo, as a GenOut."""
    if isinstance(value, dict) and "text" in value:
        get = value.get
    elif hasattr(value, "text"):
        get = lambda name, default=None: getattr(value, name, default)
    else:
        get = {"text": value}.get
    text = get("text")
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    elif text is not None and not isinstance(text, (str, dict, list)):
        text = str(text)
    probs = get("header_probs")
    try:
        hit_cap = bool(get("hit_cap", False))
    except Exception:
        hit_cap = False
    out = GenOut(text, probs if isinstance(probs, dict) else None,
                 _int(get("n_new_tokens", 0), 0, 0, 10 ** 9), hit_cap, _clean(get("error", "") or ""))
    for name in ("probe_probs", "fused_probs", "ensemble_probs", "decision_thresholds", "ensemble_stop"):
        try:
            found = get(name)                            # not `value`: get() reads that name
        except Exception:
            found = None
        setattr(out, name, found if isinstance(found, dict) else None)
    for name in ("decision_mode", "decision_rank"):      # p10 blend: how this photo's header was decided
        try:
            found = get(name)
        except Exception:
            found = None
        setattr(out, name, _clean(found, 40) if isinstance(found, str) and found else None)
    return out


def _checked_outs(outs, expected):
    if outs is None or isinstance(outs, (str, bytes, dict)):
        raise TypeError("generate() did not return a list")
    outs = list(outs)
    if len(outs) != expected:
        raise ValueError(f"generate() returned {len(outs)} outputs for {expected} photos")
    return [_as_out(value) for value in outs]


def plan_batches(generator, items, batch_size):
    """The generator's plan when it covers every photo exactly once, else plain chunks."""
    path_of = dict(items)
    try:
        batches = [[(entry[0], path_of[entry[0]]) for entry in batch] for batch in generator.plan_batches(list(items), batch_size)]
        batches = [batch for batch in batches if batch]
        planned = collections.Counter(image_id for batch in batches for image_id, _ in batch)
        if planned != collections.Counter(list(path_of)):
            raise ValueError("the plan does not hold every photo exactly once")
    except Exception as exc:
        say(f"주의: 배치 계획을 쓸 수 없어 순서대로 묶습니다 ({_describe(exc)})")
        return chunk(items, batch_size)
    return [piece for batch in batches for piece in chunk(batch, batch_size)]


class _Run:
    """State of one run. Everything the final write needs survives an exception in any phase."""

    def __init__(self, input_dir, output_dir, root, started_at):
        self.input_dir, self.output_dir, self.root = os.fspath(input_dir), os.fspath(output_dir), os.fspath(root)
        self.started_at = started_at
        self.cfg = RuntimeConfig()
        self.ids = []
        self.laws = None
        self.casebook = None           # text_mode caselib / caselib2: kw.rt.textmode.load_casebook_for
        self.postprocess = None
        self.budget = None
        self.pacer = None
        self.generator_label = ""
        self.raw_by_id = {}            # image_id -> text
        self.records = {}              # image_id -> debug record
        self.sizes = {}                # image_id -> (width, height)
        self.status = {}               # image_id -> ok | no_text | missing | unreadable | failed | skipped_time | no_generator
        self.size_limit = None         # largest batch still tried after a memory shortage
        self.stopped = ""
        self.n_calls = self.n_failed_calls = self.n_memory = 0
        self.summary = None
        self.path = None
        self.emergency = False
        self.lock = threading.Lock()   # the final write and the hard stop exclude each other
        self.finished = False
        self.timer = None
        self.sink = None               # in the generation child: sends finished records to the parent
        self.isolated = False          # generation ran in a child process
        self.child_exit = ""           # how that child ended
        self.child_blocked = 0         # network calls refused inside the child
        self.blocked_base = 0          # refused calls inherited by the child at fork time (not counted twice)
        self.own_paths = []            # created by this run inside the output folder; removed at the end
        self.found_at_start = None     # names in the output folder when the run started
        self.header_forced = False     # the generator wrote the Y/N header from cfg.header_thresholds
        self.fusion_applied = False    # the generator applies cfg.fusion_probe (A·B fusion)
        self.fusion_said = False       # a fusion fallback was printed once

    def elapsed(self):
        return time.monotonic() - self.started_at

    def mark(self, batch, status, error=""):
        for image_id, _ in batch:
            self.status[image_id] = status
            self.records[image_id] = {"image_id": image_id, "text": None, "header_probs": None, "n_new_tokens": 0,
                                      "hit_cap": False, "seconds": 0.0, "status": status, "error": error}
        self.emit([image_id for image_id, _ in batch])

    def emit(self, image_ids):
        if self.sink is not None:
            self.sink.send(image_ids)

    def counters(self):
        return {"n_calls": self.n_calls, "n_failed_calls": self.n_failed_calls, "n_memory": self.n_memory,
                "stopped": self.stopped, "generator_label": self.generator_label,
                "blocked": len(offline.blocked_calls()) - self.blocked_base, "header_forced": self.header_forced,
                "fusion_applied": self.fusion_applied}

    def report(self):
        counts = collections.Counter(self.status.get(image_id, "not_reached") for image_id in self.ids)
        return {
            "n_ids": len(self.ids), "status": dict(sorted(counts.items())), "generator": self.generator_label,
            "n_calls": self.n_calls, "n_failed_calls": self.n_failed_calls, "n_memory_shortages": self.n_memory,
            "stopped": self.stopped, "seconds": round(self.elapsed(), 3),
            "budget_sec": None if self.budget is None else self.budget.total,
            "summary": self.summary, "path": None if self.path is None else str(self.path), "emergency": self.emergency,
            "isolated": self.isolated, "child_exit": self.child_exit, "header_forced": self.header_forced,
            "fusion_applied": self.fusion_applied,
        }


def _padding_note(generator, batch, run):
    try:
        info = getattr(generator, "last_batch_info", None)
        if isinstance(info, dict) and isinstance(info.get("padding_free"), bool):
            return "패딩 없음" if info["padding_free"] else "패딩 있음"
    except Exception:
        pass                           # a generator whose attribute raises is reported like one without it
    sizes = {run.sizes.get(image_id) for image_id, _ in batch}
    return "패딩 없음(같은 크기)" if len(sizes) == 1 and None not in sizes else "패딩 미확인"


def _generate(run, generator, batch, later_sizes, label):
    """One generate() call under the time budget; on failure the batch is halved and retried."""
    if run.stopped:
        run.mark(batch, "skipped_time")
        return
    decision = run.pacer.decide(len(batch), later_sizes)
    if not decision.run:
        run.stopped = decision.reason
        say(f"{label} 생성 중단: {decision.reason}. 남은 사진은 기본 줄(위험 없음)로 채웁니다.")
        run.mark(batch, "skipped_time")
        return
    run.n_calls += 1
    started = time.monotonic()
    try:
        outs = _checked_outs(generator.generate(list(batch), decision.max_new_tokens, decision.max_time), len(batch))
    except Exception as exc:
        run.n_failed_calls += 1
        memory = is_memory_error(exc)
        if memory:
            run.n_memory += 1
            _free_memory()
        seconds = time.monotonic() - started
        if len(batch) == 1:
            say(f"{label} 사진 1장 실패({_describe(exc)}, {seconds:.1f}초) → 기본 줄")
            run.mark(batch, "failed", _describe(exc))
            return
        middle = (len(batch) + 1) // 2
        if memory:
            run.size_limit = middle if run.size_limit is None else min(run.size_limit, middle)
        say(f"{label} {len(batch)}장 실패({_describe(exc)}, {seconds:.1f}초) → {middle}장 + {len(batch) - middle}장으로 나눠 다시 시도")
        _generate(run, generator, batch[:middle], [len(batch) - middle] + list(later_sizes), label + "·앞")
        _generate(run, generator, batch[middle:], later_sizes, label + "·뒤")
        return
    seconds = time.monotonic() - started
    longest = max((out.n_new_tokens for out in outs), default=0)
    run.pacer.record(len(batch), seconds, longest, any(out.hit_cap for out in outs), decision.max_time)
    for (image_id, _), out in zip(batch, outs):
        run.raw_by_id[image_id] = out.text
        run.status[image_id] = "ok" if out.text is not None else "no_text"
        run.records[image_id] = {"image_id": image_id, "text": out.text, "header_probs": out.header_probs,
                                 "n_new_tokens": out.n_new_tokens, "hit_cap": out.hit_cap,
                                 "seconds": round(seconds / len(batch), 4), "status": run.status[image_id],
                                 "error": out.error, "batch": label, "batch_size": len(batch),
                                 "batch_seconds": round(seconds, 4), "max_new_tokens": decision.max_new_tokens}
        for name in ("ensemble_probs", "decision_thresholds", "ensemble_stop"):    # p10 blend: only when given
            value = getattr(out, name, None)
            if isinstance(value, dict):
                run.records[image_id][name] = value
        for name in ("decision_mode", "decision_rank"):
            value = getattr(out, name, None)
            if isinstance(value, str):
                run.records[image_id][name] = value
        if run.fusion_applied:         # only then: a run without fusion keeps the records it always had
            run.records[image_id].update(probe_probs=out.probe_probs, fused_probs=out.fused_probs)
    run.emit([image_id for image_id, _ in batch])
    if run.fusion_applied and not run.fusion_said:
        try:
            reason = (getattr(generator, "last_stats", None) or {}).get("fusion_fallback")
        except Exception:
            reason = None
        if reason:
            run.fusion_said = True
            say(f"{label} 주의: A·B 결합값을 만들지 못한 사진은 머리줄 확률만으로 정합니다 ({_clean(reason, 200)}). "
                "이 알림은 한 번만 냅니다")
    no_text = sum(out.text is None for out in outs)
    say(f"{label} {len(batch)}장 {seconds:.1f}초 · 새 토큰 {sum(out.n_new_tokens for out in outs)}개(가장 긴 답 {longest})"
        f" · 상한 도달 {sum(out.hit_cap for out in outs)}장 · {_padding_note(generator, batch, run)}"
        f" · 상한 {decision.max_new_tokens}토큰{'(낮춤)' if decision.lowered else ''}"
        + (f" · 출력 없음 {no_text}장" if no_text else "")
        + f" · 누적 {run.elapsed():.1f}초 · 남은 예산 {run.budget.remaining():.0f}초")


def _prepare_generator(run, generator, items):
    """A generator that prepares once per run (p10 blend: the photos' kNN / classifier terms, and how many members run,
    decided from the photo count) gets every photo and the generation time left (Pacer.available()) here, before the
    first call, and returns a line to print, or None. Generators without prepare_run are untouched. Never raises."""
    prepare = getattr(generator, "prepare_run", None)
    if not callable(prepare) or run.pacer is None:
        return
    try:
        line = prepare(list(items), float(run.pacer.available()))
    except Exception as exc:
        say(f"주의: 생성기의 실행 준비를 하지 못했습니다 ({_describe(exc)}). 생성기 기본값대로 합니다")
        return
    if isinstance(line, str) and line:
        say(_clean(line, 300))


def _generate_all(run, generator, items):
    batch_size = _int(run.cfg.batch_size, 16, 1, 512)
    batches = plan_batches(generator, items, batch_size)
    say(f"배치 계획: 사진 {len(items)}장 → {len(batches)}개 배치 (크기 {[len(batch) for batch in batches][:40]}{' …' if len(batches) > 40 else ''})")
    _prepare_generator(run, generator, items)
    for index, batch in enumerate(batches):
        later = [len(other) for other in batches[index + 1:]]
        limit = run.size_limit
        pieces = chunk(batch, limit) if limit and len(batch) > limit else [batch]
        for position, piece in enumerate(pieces):
            label = f"[배치 {index + 1}/{len(batches)}" + (f" 조각 {position + 1}/{len(pieces)}]" if len(pieces) > 1 else "]")
            try:
                _generate(run, generator, piece, [len(other) for other in pieces[position + 1:]] + later, label)
            except Exception as exc:          # outside generate() itself (reporting, bookkeeping): this piece only
                left = [item for item in piece if item[0] not in run.status]
                say(f"{label} 처리 중 오류({_describe(exc)}) → 남은 {len(left)}장은 기본 줄")
                run.mark(left, "failed", _describe(exc))


# ----------------------------------------------------------------------------------------------
# Output.

def _plain_lines(ids):
    """Valid no_visible_hazard lines built with the standard library alone."""
    return [{"schema_version": "1.0", "image_id": image_id, "status": "no_visible_hazard", "hazards": {},
             "scene_evidence": FALLBACK_SCENE} for image_id in ids]


def _clear_result(path):
    """Make room for a fresh submission.jsonl: the result must be a regular file with a single link.

    A link, a hard-linked or read-only file, a FIFO and a folder of that name are removed (the old
    content is stale by definition); a writable regular file is simply overwritten. Never raises.
    """
    try:
        info = os.lstat(path)
    except OSError:
        return
    try:
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(path)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not os.access(path, os.W_OK):
            os.unlink(path)
    except OSError:
        pass


def _write_plain(output_dir, lines):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, RESULT_NAME)
    payload = b""
    for line in lines:
        try:
            payload += json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        except UnicodeError:           # an id that is not valid text: write it escaped
            payload += json.dumps(line, separators=(",", ":")).encode("ascii") + b"\n"
    _clear_result(path)
    with open(path, "wb") as handle:
        handle.write(payload)
    return path


def _threshold_codes(run, raw_by_id):
    """{image_id: codes} for finalize's codes_by_id when the generator wrote the header from
    cfg.header_thresholds: per photo with header_probs, the codes kw.rt.header.threshold_codes keeps
    (the offline rule, so with four or more forced Y the three with the largest P(Y)/threshold stay).
    With A·B fusion, a photo with fused_probs is ranked by those (the numbers its header was forced
    with); a photo whose fusion fell back keeps header_probs, as its header did.
    None otherwise; photos without header_probs are decided by their answer as before."""
    if not run.header_forced:
        return None
    try:
        from kw.rt import header
        thresholds = header.effective_thresholds(run.cfg)
        if not thresholds:
            return None
        limit = _int(run.cfg.max_hazards, MAX_HAZARDS, 1, MAX_HAZARDS)
        chosen = {}
        for image_id in raw_by_id:
            record = run.records.get(image_id) or {}
            probs = record.get("header_probs")
            fused = record.get("fused_probs") if run.fusion_applied else None
            if isinstance(probs, dict) and probs and isinstance(fused, dict) and fused:
                probs = fused
            if isinstance(probs, dict) and probs:
                own = record.get("decision_thresholds")   # p10 blend: a photo decided by the generation member alone
                rank = record.get("decision_rank")
                chosen[image_id] = header.threshold_codes(probs, own if isinstance(own, dict) and own else thresholds,
                                                          limit, rank="margin" if rank == "margin" else "ratio")
        return chosen or None
    except Exception as exc:
        say(f"주의: 머리줄 임계값으로 코드를 고르지 못했습니다 ({_describe(exc)}). 머리줄대로 정합니다.")
        return None


def _text_mode_probs(run, raw_by_id):
    """{image_id: {code: P(Y)}} for text_mode min_lowconf and caselib2_outcome (its outcome_min_prob gate), None
    for every other mode. Per photo the numbers _threshold_codes ranks: fused_probs when A·B fusion is applied
    and recorded, else header_probs. Taken whether or not the header was forced (a generator that cannot force
    it still records P(Y)); a photo without them is left out. Called at every write, so the ranking always
    covers every photo answered so far. Never raises."""
    if (getattr(run.cfg, "text_mode", "normal") or "normal") == "normal":
        return None
    try:
        from kw.rt import textmode
        if run.cfg.text_mode not in (textmode.MIN_LOWCONF, getattr(textmode, "CASELIB2_OUTCOME", None)):
            return None
        found = {}
        for image_id in raw_by_id:
            record = run.records.get(image_id) or {}
            probs = record.get("header_probs")
            fused = record.get("fused_probs") if run.fusion_applied else None
            if isinstance(probs, dict) and probs and isinstance(fused, dict) and fused:
                probs = fused
            if isinstance(probs, dict) and probs:
                found[image_id] = probs
        return found
    except Exception as exc:
        say(f"주의: 문장 모드용 머리줄 확률을 모으지 못했습니다 ({_describe(exc)}).")
        return None


def _load_casebook(run):
    """text_mode caselib / caselib2 / caselib2_outcome / caselib2_refs: read cfg.caselib_file (relative to the submission root)
    into run.casebook (kw.rt.textmode.load_casebook_for). Any other mode reads nothing. A missing or malformed
    file leaves run.casebook None, and the text mode then writes the normal lines (_apply_text_mode). Never raises."""
    mode = getattr(run.cfg, "text_mode", "normal") or "normal"
    if mode not in ("caselib", "caselib2", "caselib2_outcome", "caselib2_refs"):
        return
    try:
        from kw.rt import textmode
        name = str(getattr(run.cfg, "caselib_file", "") or "").strip()
        if not name:
            raise ValueError("caselib_file is empty")
        run.casebook = textmode.load_casebook_for(mode, Path(run.root) / name)
        say(f"사례집: {name} {textmode.casebook_size(run.casebook)}건 ({mode})")
    except Exception as exc:
        run.casebook = None
        say(f"주의: 사례집을 읽지 못했습니다 ({_describe(exc)}). 보통 문장으로 저장합니다.")


def _apply_text_mode(cfg, lines, check=None, probs=None, casebook=None):
    """Rewrite texts for a score-decomposition submission or a text test; any failure keeps the normal lines.
    check (kw.rt.postprocess.line_problem): a rewritten line it rejects stays as it was.
    probs (min_lowconf, caselib2_outcome; _text_mode_probs): the recorded P(Y) per photo; the thresholds are cfg's.
    casebook (caselib, caselib2, caselib2_outcome; _load_casebook): the loaded casebook. caselib2 and
    caselib2_outcome also get the generic evidence sentences of kw.rt.postprocess, so an item the model wrote
    nothing for is never given a fixed text; caselib2_outcome also gets cfg.outcome_min_prob, its gate."""
    mode = getattr(cfg, "text_mode", "normal") or "normal"
    if mode == "normal":
        return lines
    try:
        from kw.rt import textmode
        options = {}
        if mode == textmode.MIN_LOWCONF:
            from kw.rt import header
            options = {"probs": probs, "thresholds": header.effective_thresholds(cfg)}
        elif mode == getattr(textmode, "CASELIB", None):
            options = {"casebook": casebook}
        elif mode in (getattr(textmode, "CASELIB2", None), getattr(textmode, "CASELIB2_OUTCOME", None),
                      getattr(textmode, "CASELIB2_REFS", None)):
            from kw.rt import postprocess
            options = {"casebook": casebook, "generic": tuple(postprocess.GENERIC_EVIDENCE.values())}
            if mode == getattr(textmode, "CASELIB2_OUTCOME", None):
                options.update(probs=probs, outcome_min_prob=getattr(cfg, "outcome_min_prob", 0.0))
        new, info = textmode.apply(lines, mode, check=check, **options)
        say(textmode.describe(info))
        return new
    except Exception as exc:
        say(f"주의: 문장 모드 {mode} 적용 실패 ({_describe(exc)}). 보통 문장으로 저장합니다.")
        return lines


def _write(run, raw_by_id):
    """finalize + write through kw.rt.postprocess; plain lines when that module is unusable."""
    if run.postprocess is not None:
        try:
            lines, summary = run.postprocess.finalize(run.ids, raw_by_id, run.cfg, run.laws,
                                                      codes_by_id=_threshold_codes(run, raw_by_id))
            _clear_result(os.path.join(run.output_dir, RESULT_NAME))
            lines = _apply_text_mode(run.cfg, lines, check=getattr(run.postprocess, "line_problem", None),
                                     probs=_text_mode_probs(run, raw_by_id), casebook=getattr(run, "casebook", None))
            run.path = run.postprocess.write_submission(run.output_dir, lines)
            return summary
        except Exception as exc:
            say(f"주의: 후처리 실패 ({_describe(exc)}). 기본 줄로 저장합니다.")
    run.emergency = True
    run.path = _write_plain(run.output_dir, _plain_lines(run.ids))
    return None


def _inside(path, folder):
    """True when path is folder itself or lies below it (both resolved)."""
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _prepare_output(run, cache_root):
    """Create the output folder and clear what stands in the way of a single result file.

    What this run creates inside the output folder is removed by _tidy_output at the end: the cache
    folder when TMPDIR is the output folder or below it, and anything else that appears during the
    run. Of what was there before, the result file is replaced and empty folders are removed; any
    other entry may be someone's data, so it is reported and left (the server and the organiser's
    kit hand over an empty output folder).
    """
    out = run.output_dir
    os.makedirs(out, exist_ok=True)
    run.own_paths = [cache_root] if cache_root and _inside(cache_root, out) and not _inside(out, cache_root) else []
    names = sorted(os.listdir(out))
    run.found_at_start = set(names)
    _clear_result(os.path.join(out, RESULT_NAME))
    foreign = []
    for name in names:
        path = os.path.join(out, name)
        if name == RESULT_NAME or any(_inside(own, path) for own in run.own_paths):
            continue                   # the cache folder, or the TMPDIR that holds it: dealt with at the end
        if os.path.isdir(path) and not os.path.islink(path):
            try:
                os.rmdir(path)         # only an empty folder can go: nothing is lost
                continue
            except OSError:
                pass
        foreign.append(name)
    if run.own_paths:
        say("주의: TMPDIR 이 출력 폴더 안이라 캐시 폴더를 끝에 지웁니다.")
    if foreign:
        say(f"주의: 출력 폴더에 submission.jsonl 말고 다른 항목 {len(foreign)}개가 있습니다 ({', '.join(_clean(name, 40) for name in foreign[:5])}"
            f"{' …' if len(foreign) > 5 else ''}). 남의 파일일 수 있어 지우지 않습니다. 채점 서버에서는 이런 항목이 있으면 E06 입니다.")


def _remove(path):
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)
    except OSError:
        pass


def _tidy_output(run):
    """At the end: remove from the output folder what this run put there, and folders left empty. Never raises."""
    try:
        for path in run.own_paths:
            _remove(path)
        if run.found_at_start is None:
            return
        for name in sorted(os.listdir(run.output_dir)):
            path = os.path.join(run.output_dir, name)
            if name == RESULT_NAME:
                continue
            if name not in run.found_at_start:
                _remove(path)          # appeared during this run, so it is ours
            elif os.path.isdir(path) and not os.path.islink(path):
                try:
                    os.rmdir(path)     # e.g. a TMPDIR inside the output folder, empty once the cache is gone
                except OSError:
                    pass
    except Exception:
        pass


def _write_debug(run):
    """raw.jsonl in KW_DEBUG_DIR (local runs only; never inside the output folder)."""
    target = os.environ.get("KW_DEBUG_DIR")
    if not target:
        return
    try:
        target = os.path.realpath(target)
        output = os.path.realpath(run.output_dir)
        if target == output or target.startswith(output + os.sep):
            say("주의: KW_DEBUG_DIR 이 출력 폴더 안이라 raw.jsonl 을 쓰지 않습니다.")
            return
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "raw.jsonl"), "w", encoding="utf-8", errors="backslashreplace") as handle:
            for image_id in run.ids:
                record = run.records.get(image_id) or {"image_id": image_id, "text": None, "header_probs": None,
                                                       "n_new_tokens": 0, "hit_cap": False, "seconds": 0.0,
                                                       "status": run.status.get(image_id, "not_reached"), "error": ""}
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        say(f"디버그: raw.jsonl {len(run.ids)}줄 저장")
    except Exception as exc:
        say(f"주의: raw.jsonl 을 쓰지 못했습니다 ({_describe(exc)})")


# ----------------------------------------------------------------------------------------------
# Phases.

def _prepare(run):
    info = offline.apply()
    try:
        _prepare_output(run, info.get("cache_root"))
    except Exception as exc:
        say(f"주의: 출력 폴더를 준비하지 못했습니다 ({_describe(exc)})")
    run.cfg = load_config(run.root)
    run.ids, stats = read_manifest(run.input_dir)
    say(f"manifest: id {len(run.ids)}개 (줄 {stats['lines']} · 빈 줄 {stats['blank']} · 읽지 못한 줄 {stats['bad']}"
        f" · 중복 id {stats['duplicates']}{' · 파일 오류 ' + stats['error'] if stats['error'] else ''})")
    if not run.ids:
        run.ids = ids_from_images(run.input_dir)
        say(f"주의: manifest 에서 id 를 얻지 못해 images 폴더의 파일 이름 {len(run.ids)}개를 씁니다.")
    try:
        from kw.rt import postprocess
        from kw.rt.laws import LawIndex
        run.postprocess = postprocess
        laws_file = str(run.cfg.laws_file or "").strip()
        run.laws = LawIndex.load(Path(run.root) / laws_file if laws_file else None)
        say(f"법령 색인: {run.laws.source} {len(run.laws)}개 조문" + (f" (파일 미사용: {_clean(run.laws.error)})" if run.laws.error else ""))
    except Exception as exc:
        say(f"주의: 후처리 모듈을 불러오지 못했습니다 ({_describe(exc)})")
    _load_casebook(run)
    try:
        _write(run, {})              # a complete fallback file exists from here on
        say(f"기본 파일 저장: {len(run.ids)}줄 (임시 폴더 {info['tmp_root']})")
    except Exception as exc:
        say(f"주의: 기본 파일을 쓰지 못했습니다 ({_describe(exc)}). 끝에서 다시 씁니다.")

    measured = timebudget.measured_install_sec()
    install_sec = None if measured is None else max(0.0, measured - run.elapsed())
    run.budget = timebudget.TimeBudget(run.cfg, len(run.ids), run.started_at, install_sec=install_sec)
    reserve = min(max(0, _int(run.cfg.finish_reserve_sec, 5, 0, 600)), 0.05 * run.budget.total)
    full = _int(run.cfg.max_new_tokens, 900, 1, 100_000)
    run.pacer = timebudget.Pacer(run.budget, full, _int(run.cfg.max_new_tokens_floor, 200, 1, full), reserve)
    say(run.budget.describe() + (f" · 가상환경 나이로 본 설치 시간 {install_sec:.0f}초" if install_sec is not None else ""))


def _photos(run):
    """(image_id, path) of the photos that exist and decode, in manifest order."""
    started = time.monotonic()
    found = locate_images(run.input_dir, run.ids)
    pixel_limit = _int(run.cfg.image_pixel_limit, 150_000_000, 1, 10 ** 12)
    items = []
    for image_id in run.ids:
        path = found.get(image_id)
        if path is None:
            run.mark([(image_id, None)], "missing", "사진 파일 없음")
            say(f"사진 없음: {_clean(image_id, 40)} → 기본 줄")
            continue
        ok, reason, size = check_image(path, pixel_limit)
        if not ok:
            run.mark([(image_id, path)], "unreadable", reason)
            say(f"읽을 수 없는 사진: {_clean(image_id, 40)} ({reason}) → 기본 줄")
            continue
        run.sizes[image_id] = size
        items.append((image_id, path))
    say(f"사진 점검: {len(items)}/{len(run.ids)}장 사용 가능 ({time.monotonic() - started:.1f}초)")
    return items


def _model(run, items):
    seed, source = resolve_seed(run.root)
    seed_everything(seed)
    say(f"시드 {seed} ({source})")
    if not items:
        return
    started = time.monotonic()
    try:
        generator, run.generator_label = build_generator(run.cfg, run.root)
    except Exception as exc:
        generator, run.generator_label = None, f"모델을 불러오지 못함({_describe(exc)})"
    if generator is None:
        say(f"생성기 없음: {run.generator_label}. 모든 사진을 기본 줄(위험 없음)로 저장합니다.")
        run.mark(items, "no_generator", run.generator_label)
        return
    seed_everything(seed)             # torch and numpy are imported now
    say(f"생성기 준비: {run.generator_label} ({time.monotonic() - started:.1f}초, 누적 {run.elapsed():.1f}초)")
    _report_generator(run, generator)
    _generate_all(run, generator, items)


def _report_generator(run, generator):
    """The generator's notes (why something optional is off), once, and whether it writes the Y/N
    header from cfg.header_thresholds (run.header_forced). Never raises."""
    try:
        notes = getattr(generator, "notes", None)
        for note in (notes if isinstance(notes, (list, tuple)) else [])[:20]:
            say(f"  생성기 참고: {_clean(note, 300)}")
        thresholds = getattr(generator, "thresholds", None)
        codes = getattr(getattr(generator, "header", None), "codes", None)
        run.header_forced = isinstance(thresholds, list) and isinstance(codes, tuple) and len(thresholds) == len(codes) > 0
        if run.header_forced:
            say("머리줄 임계값 적용: Y/N 머리줄을 모델 대신 씁니다 (P(Y) ≥ 임계값이면 Y) · "
                + " · ".join(f"{_clean(code, 40)} {float(value):g}" for code, value in zip(codes, thresholds)))
        elif not run.cfg.header_thresholds:
            say("머리줄 임계값 미적용: header_thresholds 설정 없음 (모델이 머리줄을 씁니다)")
        else:                          # a fake, or kw.rt.vlm said why in its notes (no template, a setting that is not a mapping)
            say("머리줄 임계값 미적용: " + ("위의 생성기 참고 줄이 이유입니다" if notes else "이 생성기는 머리줄을 직접 쓰지 못합니다")
                + ". 모델이 머리줄을 씁니다")
    except Exception as exc:
        run.header_forced = False
        say(f"주의: 생성기 설정을 확인하지 못했습니다 ({_describe(exc)})")
    _report_fusion(run, generator)


def _report_fusion(run, generator):
    """One line on A·B fusion when cfg.fusion_probe is set (nothing otherwise), and run.fusion_applied.
    Never raises."""
    try:
        if not str(run.cfg.fusion_probe or "").strip():
            run.fusion_applied = False
            return
        fusion = getattr(generator, "fusion", None)
        probe = getattr(fusion, "probe", None)
        codes = getattr(probe, "codes", None)
        run.fusion_applied = isinstance(codes, tuple) and len(codes) > 0
        if run.fusion_applied:
            weight = float(fusion.weight)
            rule = fusion.formula() if callable(getattr(fusion, "formula", None)) else f"{weight:g}·P_A + {1 - weight:g}·P(Y)"
            use = ("이 값으로 Y/N 머리줄을 씁니다" if run.header_forced
                   else "header_thresholds 가 없어 값만 기록하고 머리줄은 모델이 씁니다")
            fused = tuple(getattr(fusion, "codes", ()) or ())        # () = every probe code (Q15 fusion_codes)
            only = (f" · 결합 코드 {len(fused)}종 ({', '.join(_clean(code, 40) for code in fused)}), 나머지는 P(Y)만"
                    if fused else "")
            say(f"A·B 결합 적용: 코드별 {rule}, {use} · 프로브 코드 {len(codes)}종 "
                f"({', '.join(_clean(code, 40) for code in codes)})" + only)
        else:
            notes = getattr(generator, "notes", None)
            say("A·B 결합 미적용: " + ("위의 생성기 참고 줄이 이유입니다" if notes else "이 생성기는 결합을 지원하지 않습니다")
                + ". 머리줄 확률만으로 정합니다")
    except Exception as exc:
        run.fusion_applied = False
        say(f"주의: A·B 결합 설정을 확인하지 못했습니다 ({_describe(exc)})")


# ----------------------------------------------------------------------------------------------
# Generation in a child process (hard_stop=True). The child runs _model() unchanged and sends one
# JSON line per finished batch through a pipe; the parent merges the records and owns the output.

def _jsonable(value):
    return _text(value)


def _portable(record):
    """The record as one JSON text. Model output that cannot travel as JSON (cycles, very deep
    nesting, objects whose str() raises) is replaced by "no text", which ends as a fallback line."""
    probs = {name: None for name in ("header_probs", "probe_probs", "fused_probs") if name == "header_probs" or name in record}
    for attempt in (record, dict(record, **probs),
                    dict(record, **probs, text=None, error=_clean(f"{record.get('error', '')} 전달할 수 없는 출력"))):
        try:
            return json.dumps(attempt, ensure_ascii=True, separators=(",", ":"), skipkeys=True, default=_jsonable)
        except BaseException:
            continue
    return json.dumps({"image_id": record.get("image_id"), "status": "failed", "text": None, "error": "전달할 수 없는 출력"},
                      ensure_ascii=True, default=_jsonable)


class _PipeSink:
    """Child side of the pipe. Never raises: a parent that is gone must not change what the child does."""

    def __init__(self, run, fd):
        self.run, self.fd = run, fd

    def _write(self, text):
        data = text.encode("ascii") + b"\n"
        while data:
            data = data[os.write(self.fd, data):]

    def send(self, image_ids):
        try:
            records = [_portable(self.run.records[image_id]) for image_id in image_ids if image_id in self.run.records]
            self._write('{"records":[' + ",".join(records) + '],"counters":'
                        + json.dumps(self.run.counters(), ensure_ascii=True, default=_jsonable) + "}")
        except BaseException:
            pass

    def finish(self, stopped_by=""):
        try:
            self._write(json.dumps({"done": True, "stopped_by": stopped_by, "counters": self.run.counters()},
                                   ensure_ascii=True, default=_jsonable))
        except BaseException:
            pass


def _flush_stdio():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except BaseException:
            pass


def _child(run, items, write_fd):
    """Body of the generation child. Ends the child process; never returns."""
    try:
        run.sink = _PipeSink(run, write_fd)
        stopped_by = ""
        try:
            _model(run, items)
        except BaseException as exc:          # SystemExit and KeyboardInterrupt included: what was sent stays
            stopped_by = _describe(exc)
            say(f"주의: 실행 중 예외로 생성을 멈춥니다 ({stopped_by}). 지금까지의 결과를 저장합니다.")
        run.sink.finish(stopped_by)
    except BaseException:
        pass
    finally:
        _flush_stdio()
        os._exit(0)


def _apply_message(run, message, wanted):
    """Merge one message of the child into the parent's state."""
    if not isinstance(message, dict):
        return False
    for record in message.get("records") or []:
        if not isinstance(record, dict):
            continue
        image_id = record.get("image_id")
        if isinstance(image_id, bool) or not isinstance(image_id, (str, int)) or image_id not in wanted:
            continue
        status = record.get("status") if isinstance(record.get("status"), str) else "failed"
        run.records[image_id] = record
        run.status[image_id] = status
        if status in ("ok", "no_text"):
            run.raw_by_id[image_id] = record.get("text")
        else:
            run.raw_by_id.pop(image_id, None)
    counters = message.get("counters")
    if isinstance(counters, dict):
        for name in ("n_calls", "n_failed_calls", "n_memory"):
            setattr(run, name, _int(counters.get(name), getattr(run, name), 0, 10 ** 9))
        for name in ("stopped", "generator_label"):
            if isinstance(counters.get(name), str):
                setattr(run, name, counters[name])
        run.child_blocked = _int(counters.get("blocked"), run.child_blocked, 0, 10 ** 9)
        if isinstance(counters.get("header_forced"), bool):
            run.header_forced = counters["header_forced"]
        if isinstance(counters.get("fusion_applied"), bool):
            run.fusion_applied = counters["fusion_applied"]
    return message.get("done") is True


def _read_lines(run, fd, buffer, wanted, state):
    """Read what is available on fd and apply every complete line. Returns (buffer, eof)."""
    chunk_bytes = os.read(fd, 1 << 20)
    if not chunk_bytes:
        return buffer, True
    lines = (buffer + chunk_bytes).split(b"\n")
    for line in lines[:-1]:
        try:
            state["done"] = _apply_message(run, json.loads(line), wanted) or state["done"]
        except Exception:
            pass                       # a line cut by a kill, or anything else that is not one message
    return lines[-1], False


def _kill(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _status_text(status):
    if os.WIFSIGNALED(status):
        return f"신호 {os.WTERMSIG(status)}"
    return f"종료 코드 {os.WEXITSTATUS(status) if os.WIFEXITED(status) else '?'}"


def _exited(pid):
    """Exit status of the child as text once it has ended (it is reaped then), None while it runs."""
    try:
        done, status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return "종료 상태 모름"           # already reaped elsewhere (SIGCHLD ignored): it is gone
    except OSError:
        return None
    return _status_text(status) if done else None


def _reap(pid, patience):
    """Exit status of the child as text; the child is killed when it lingers. Never blocks for long."""
    end = time.monotonic() + patience
    killed = False
    while True:
        try:
            done, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return "종료 상태 모름"
        except OSError as exc:
            return f"종료 상태 모름({_describe(exc)})"
        if done:
            return _status_text(status)
        if time.monotonic() >= end:
            if killed:
                return "끝나지 않음"
            _kill(pid)
            killed, end = True, time.monotonic() + 2.0
        time.sleep(0.02)


def _collect(run, pid, fd, items):
    """Parent side: merge the child's messages until it is done, has ended, or the hard stop is due.

    End of file on the pipe is not waited for once the child has sent its last message or has
    exited: a process the child forked (multiprocessing's default start method on Linux) can hold
    the write end open long after.
    """
    wanted = {image_id for image_id, _ in items}
    deadline = _hard_stop_at(run)
    buffer, state, killed, eof, exit_text = b"", {"done": False}, False, False, None
    while True:
        wait = 1.0
        if deadline is not None:
            wait = deadline - time.monotonic()
            if wait <= 0:
                say("주의: 시간 예산을 넘겨도 생성이 끝나지 않아 생성 프로세스를 강제 종료하고 지금까지의 결과로 저장합니다.")
                _kill(pid)
                killed = True
                break
            wait = min(wait, 1.0)
        if select.select([fd], [], [], wait)[0]:
            buffer, eof = _read_lines(run, fd, buffer, wanted, state)
            if eof:
                break
        if state["done"]:              # the last message: everything the child sent before it has been read
            break
        exit_text = _exited(pid)
        if exit_text is not None:
            break
    # What an ended or killed child had sent is still in the pipe. After a kill the child may need
    # a moment to die, so the drain waits; otherwise only what is already there is read.
    end = time.monotonic() + DRAIN_SEC
    while not eof and time.monotonic() < end:
        if not select.select([fd], [], [], max(0.0, end - time.monotonic()) if killed else 0.0)[0]:
            break
        buffer, eof = _read_lines(run, fd, buffer, wanted, state)
    run.child_exit = exit_text or _reap(pid, 2.0 if killed else 10.0)
    if killed:
        run.stopped = run.stopped or "강제 종료"
    if not state["done"]:
        answered = sum(run.status.get(image_id) is not None for image_id in wanted)
        say(f"주의: 생성 프로세스가 끝까지 가지 못했습니다({run.child_exit}). 받은 결과 {answered}/{len(wanted)}장으로 저장합니다.")


def _model_isolated(run, items):
    """_model() in a forked child; this process only collects, so it can always write and exit 0."""
    if not items:
        _model(run, items)             # nothing to generate: no model and no child
        return
    _disarm_hard_stop(run)             # no other thread may exist while forking
    try:
        read_fd, write_fd = os.pipe()
    except OSError as exc:
        say(f"주의: 생성 프로세스용 파이프를 만들지 못해 이 프로세스에서 생성합니다 ({_describe(exc)})")
        _arm_hard_stop(run, quiet=True)
        _model(run, items)
        return
    _flush_stdio()
    run.blocked_base = len(offline.blocked_calls())
    try:
        pid = os.fork()
    except OSError as exc:
        os.close(read_fd)
        os.close(write_fd)
        say(f"주의: 생성 프로세스를 만들지 못해 이 프로세스에서 생성합니다 ({_describe(exc)})")
        _arm_hard_stop(run, quiet=True)
        _model(run, items)
        return
    if pid == 0:
        try:
            os.close(read_fd)
            _child(run, items, write_fd)
        finally:
            os._exit(0)
    os.close(write_fd)
    run.isolated = True
    try:
        _collect(run, pid, read_fd, items)
    finally:
        os.close(read_fd)
        if not run.child_exit:         # _collect did not get that far: the child must not outlive the run
            _kill(pid)
            run.child_exit = _reap(pid, 2.0)
        _arm_hard_stop(run, extra=FINISH_GRACE_SEC, quiet=True)


# ----------------------------------------------------------------------------------------------
# Hard stop and the end of the run.

def _hard_stop(run):
    """Timer thread: the budget is long past and the main thread is still busy. Write and leave."""
    with run.lock:
        if run.finished:
            return
        say("주의: 시간 예산을 넘겨도 생성이 끝나지 않아 지금까지의 결과로 저장하고 종료합니다.")
        try:
            _write(run, dict(run.raw_by_id))
        except BaseException:
            try:
                _write_plain(run.output_dir, _plain_lines(run.ids))
            except BaseException:
                pass
        _tidy_output(run)
        say(f"저장: submission.jsonl {len(run.ids)}줄 · 전체 {run.elapsed():.1f}초 (강제 종료)")
        _flush_stdio()
        os._exit(0)


def _hard_stop_at(run):
    """time.monotonic() at which the run is cut off, or None when the hard stop is off."""
    if run.budget is None:
        return None
    grace = min(_int(run.cfg.hard_stop_grace_sec, 120, 0, 3600), 0.5 * run.budget.total)
    return None if grace <= 0 else run.started_at + run.budget.total + grace


def _arm_hard_stop(run, extra=0.0, quiet=False):
    at = _hard_stop_at(run)
    if at is None:
        return
    run.timer = threading.Timer(max(0.0, at + extra - time.monotonic()), _hard_stop, args=(run,))
    run.timer.daemon = True
    run.timer.start()
    if not quiet:
        say(f"강제 종료 시점: 시작 후 {at - run.started_at:.0f}초 (그때까지 끝나지 않으면 있는 결과로 저장)")


def _disarm_hard_stop(run):
    timer, run.timer = run.timer, None
    if timer is not None:
        timer.cancel()
        timer.join(2.0)


def _finish(run):
    with run.lock:
        run.summary = _write(run, run.raw_by_id)
        run.finished = True
    if run.timer is not None:
        run.timer.cancel()
    _tidy_output(run)
    _write_debug(run)
    if run.summary is not None:
        say(run.postprocess.format_summary(run.summary))
    report = run.report()
    say("실행 요약: " + " · ".join(f"{name} {count}" for name, count in report["status"].items())
        + f" · generate 호출 {run.n_calls}회(실패 {run.n_failed_calls}회, 메모리 부족 {run.n_memory}회)"
        + f" · 막은 네트워크 호출 {len(offline.blocked_calls()) + run.child_blocked}건"
        + (f" · 생성 프로세스 {run.child_exit}" if run.isolated else "")
        + (f" · 시간 때문에 중단({run.stopped})" if run.stopped else ""))
    say(f"저장: submission.jsonl {len(run.ids)}줄 · 전체 {run.elapsed():.1f}초"
        + (f" / 예산 {run.budget.total:.0f}초" if run.budget is not None else ""))


def run(input_dir, output_dir, root, started_at=None, hard_stop=False):
    """Run the whole pipeline. Never raises; returns a report dict (see _Run.report).

    started_at  time.monotonic() at process start, so the time budget counts from there.
    hard_stop   True only in the entry point: generation runs in a child process that is killed
                cfg.hard_stop_grace_sec after the budget, and a timer ends this process with
                os._exit(0) should anything else hang.
    """
    state = _Run(input_dir, output_dir, root, timebudget.IMPORTED_AT if started_at is None else float(started_at))
    try:
        _prepare(state)
        if hard_stop:
            _arm_hard_stop(state)
        items = _photos(state)
        if hard_stop and state.cfg.isolate_generation is True and hasattr(os, "fork"):
            _model_isolated(state, items)
        else:
            _model(state, items)
    except BaseException as exc:          # SystemExit and KeyboardInterrupt included: what exists is still written
        say(f"주의: 실행 중 예외로 생성을 멈춥니다 ({_describe(exc)}). 지금까지의 결과를 저장합니다.")
    try:
        _finish(state)
    except BaseException as exc:
        say(f"주의: 마무리 중 예외 ({_describe(exc)}). 기본 줄로 저장합니다.")
        try:
            with state.lock:
                state.emergency = True
                state.path = _write_plain(state.output_dir, _plain_lines(state.ids))
                state.finished = True
        except BaseException:
            pass
        _tidy_output(state)
    if state.timer is not None:
        state.timer.cancel()
    try:
        return state.report()
    except BaseException:
        return {"n_ids": len(state.ids), "status": {}, "emergency": True}
