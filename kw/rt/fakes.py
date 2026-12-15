"""Fake generators (contract C10) for tests and for the check ZIP. Never used in a scored run.

Runtime module, shipped in the submission ZIP: standard library only (import_check() imports the
heavy libraries on purpose, and only when it is called).

A fake is selected with "fake_model" in kw_config.json (or KW_FAKE_MODEL for a local run):
    echo-c6      a valid C6 answer per photo, decided by the image_id alone
    echo-v1h     the same answer behind the C9 Y/N header, with header_probs
    garbage      broken answers of 27 kinds, decided by the image_id alone
    slow         echo-c6, but every generate() call sleeps cfg.fake_sleep_ms and ignores max_time
    raise-some   echo-c6, but a batch that holds a "poisoned" photo raises (every third id in sorted order)
    oom-first    echo-c6, but the first call raises an out-of-memory error, and so does every later
                 call with a batch as large as that one
    no-output    text None for every photo
    bad-shape    breaks the protocol: None, then a list that is one short, then plain strings
    exit         the first generate() call raises SystemExit(3)
    hang         echo-c6 for the first generate() call; every later call sleeps for an hour

List them:
    .venv/bin/python -m kw.rt.fakes
"""

import hashlib
import importlib
import json
import sys
import time

from kw.rt.codes import KOREAN_NAME, active_codes
from kw.rt.generator import GenOut, chunk

CHARS_PER_TOKEN = 2          # a fake "token" is two characters


def _rank(image_id, salt=""):
    return int(hashlib.sha256((salt + str(image_id)).encode("utf-8", "replace")).hexdigest()[:12], 16)


def _include_rare(cfg):
    value = cfg.get("include_rare_codes", False) if isinstance(cfg, dict) else getattr(cfg, "include_rare_codes", False)
    return value is True


def expected_codes(image_id, cfg=None):
    """Hazard codes the echo fakes write for this photo ([] = no_visible_hazard)."""
    codes = active_codes(_include_rare(cfg))
    rank = _rank(image_id)
    if rank % 5 == 0:
        return []
    first = (rank // 10) % len(codes)
    return [codes[(first + 3 * k) % len(codes)] for k in range(1 + (rank // 5) % 2)]


def answer(image_id, cfg=None):
    """The C6 object the echo fakes write for this photo."""
    picked = expected_codes(image_id, cfg)
    rank = _rank(image_id)
    if not picked:
        return {"scene_state": "no_visible_hazard", "hazards": [],
                "scene_note": "통로와 작업 구역이 정리되어 있고 뚜렷한 위험요인이 보이지 않는다(가짜 모델 출력)."}
    hazards = [{"code": code,
                "evidence": f"{KOREAN_NAME[code]} 위험으로 이어질 수 있는 상태가 보인다(가짜 모델 출력).",
                "prevention": "작업 전에 위험요인을 제거하고 방호 조치와 보호구 착용을 확인한다(가짜 모델 출력).",
                "likelihood_score": 1 + (rank >> (8 + 4 * k)) % 5,
                "severity_score": 1 + (rank >> (10 + 4 * k)) % 4}
               for k, code in enumerate(picked)]
    return {"scene_state": "hazard", "hazards": hazards, "scene_note": "작업 중인 현장이다(가짜 모델 출력)."}


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def header_for(picked, cfg=None):
    """C9 header: one "<code>: Y|N" line per active code (same shape as kw.rt.header.build_header)."""
    return "".join(f"{code}: {'Y' if code in picked else 'N'}\n" for code in active_codes(_include_rare(cfg)))


def _capped(text, max_new_tokens, header_probs=None):
    tokens = -(-len(text) // CHARS_PER_TOKEN)
    if max_new_tokens is not None and tokens > max_new_tokens:
        return GenOut(text[:max(0, int(max_new_tokens)) * CHARS_PER_TOKEN], header_probs, int(max_new_tokens), True)
    return GenOut(text, header_probs, tokens, False)


class EchoC6:
    def __init__(self, cfg):
        self.cfg = cfg

    def plan_batches(self, items, batch_size):
        return chunk(items, batch_size)

    def one(self, image_id, max_new_tokens):
        return _capped(_dump(answer(image_id, self.cfg)), max_new_tokens)

    def generate(self, batch, max_new_tokens, max_time):
        return [self.one(image_id, max_new_tokens) for image_id, _ in batch]


class EchoV1H(EchoC6):
    def one(self, image_id, max_new_tokens):
        picked = expected_codes(image_id, self.cfg)
        probs = {code: 0.9 if code in picked else 0.1 for code in active_codes(_include_rare(self.cfg))}
        return _capped(header_for(picked, self.cfg) + _dump(answer(image_id, self.cfg)), max_new_tokens, probs)


def _garbage_kinds():
    good = {"scene_state": "hazard", "scene_note": "현장",
            "hazards": [{"code": "slip_trip", "evidence": "바닥에 케이블이 늘어져 있다.", "prevention": "케이블을 정리한다.",
                         "likelihood_score": 2, "severity_score": 2}]}

    def with_item(**changes):
        obj = json.loads(_dump(good))
        obj["hazards"][0].update(changes)
        return _dump(obj)

    five = dict(good, hazards=[dict(good["hazards"][0], code=code) for code in
                               ("fall_height", "slip_trip", "caught_in_machine", "struck_by_lifting", "other")])
    text = _dump(good)
    return [
        lambda: None,
        lambda: "",
        lambda: " \n\t ",
        lambda: "사진에는 작업자가 사다리 위에서 작업하고 있습니다. 추락 위험이 있어 보입니다.",
        lambda: text[:int(len(text) * 0.6)],
        lambda: with_item(code="alien_invasion"),
        lambda: _dump(five),
        lambda: with_item(likelihood_score="high", severity_score=99),
        lambda: "다음은 평가 결과입니다.\n```json\n" + text + "\n```\n감사합니다.",
        lambda: header_for(["fall_height"]),
        lambda: header_for(["fall_height", "other"]) + "{",
        lambda: "null",
        lambda: "[]",
        lambda: "42",
        lambda: _dump(dict(good, hazards="none")),
        lambda: with_item(evidence="줄\n바꿈\x00과 제어\x07문자\x1f가 있다."),
        lambda: with_item(evidence="깨진 문자 \ud800 가 섞였다."),
        lambda: "아" * 300_000,
        lambda: "[" * 5000,
        lambda: text + text,
        lambda: with_item(code="confined_space"),
        lambda: _dump(dict(good, hazards=[dict(good["hazards"][0], code="struck_crushed"),
                                          dict(good["hazards"][0], code="fire_thermal")])),
        lambda: with_item(evidence="근거 " * 800, prevention="예방 " * 800),
        lambda: _dump(dict(good, hazards=good["hazards"] * 2)),
        lambda: text.replace('"likelihood_score":2', '"likelihood_score":NaN').replace('"severity_score":2', '"severity_score":Infinity'),
        lambda: "<think>\n위험을 찾아보자. 케이블이 보인다.\n</think>\n" + text,
        lambda: {"already": "parsed", "hazards": [{"code": "other"}]},      # not text at all
    ]


class Garbage:
    """Seeded broken outputs: the kind depends on the image_id only, so reruns are identical."""

    def __init__(self, cfg):
        self.kinds = _garbage_kinds()

    def plan_batches(self, items, batch_size):
        return chunk(items, batch_size)

    def kind_of(self, image_id):
        return _rank(image_id, "garbage:") % len(self.kinds)

    def generate(self, batch, max_new_tokens, max_time):
        outs = []
        for image_id, _ in batch:
            text = self.kinds[self.kind_of(image_id)]()
            rank = _rank(image_id, "garbage-meta:")
            outs.append(GenOut(text, None, rank % 1000, rank % 3 == 0, "" if text is not None else "garbage: no text"))
        return outs


class Slow(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        cfg = self.cfg
        pause = cfg.get("fake_sleep_ms", 1000) if isinstance(cfg, dict) else getattr(cfg, "fake_sleep_ms", 1000)
        time.sleep(max(0, int(pause)) / 1000)          # max_time is ignored on purpose
        return super().generate(batch, max_new_tokens, max_time)


class RaiseSome(EchoC6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.poisoned = None

    def plan_batches(self, items, batch_size):
        self.poisoned = set(sorted(image_id for image_id, _ in items)[1::3])
        return chunk(items, batch_size)

    def generate(self, batch, max_new_tokens, max_time):
        if self.poisoned is None:
            bad = [image_id for image_id, _ in batch if _rank(image_id, "poison:") % 3 == 0]
        else:
            bad = [image_id for image_id, _ in batch if image_id in self.poisoned]
        if bad:
            raise RuntimeError(f"fake failure: {len(bad)} poisoned photo(s) in a batch of {len(batch)}")
        return super().generate(batch, max_new_tokens, max_time)


class OutOfMemoryError(RuntimeError):
    """Same class name as torch.OutOfMemoryError, so the runner's detection is exercised without torch."""


class OomFirst(EchoC6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0
        self.too_big = 0

    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 1:
            self.too_big = len(batch)
        if self.calls == 1 or (self.too_big > 1 and len(batch) >= self.too_big):
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (fake)")
        return super().generate(batch, max_new_tokens, max_time)


class NoOutput(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        return [GenOut(None, None, 0, False, "fake: no output") for _ in batch]


class BadShape(EchoC6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls == 1:
            return None
        if self.calls == 2:
            return super().generate(batch, max_new_tokens, max_time)[:-1]
        return [_dump(answer(image_id, self.cfg)) for image_id, _ in batch]


class Exit(EchoC6):
    def generate(self, batch, max_new_tokens, max_time):
        raise SystemExit(3)


class Hang(EchoC6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def generate(self, batch, max_new_tokens, max_time):
        self.calls += 1
        if self.calls > 1:
            time.sleep(3600)
        return super().generate(batch, max_new_tokens, max_time)


FAKES = {
    "echo-c6": EchoC6,
    "echo-v1h": EchoV1H,
    "garbage": Garbage,
    "slow": Slow,
    "raise-some": RaiseSome,
    "oom-first": OomFirst,
    "no-output": NoOutput,
    "bad-shape": BadShape,
    "exit": Exit,
    "hang": Hang,
}


def make(name, cfg):
    """A fake Generator by name. Raises ValueError for an unknown name."""
    try:
        return FAKES[name](cfg)
    except KeyError:
        raise ValueError(f"unknown fake model {name!r}; known: {', '.join(FAKES)}") from None


LIBRARIES = ("torch", "torchvision", "numpy", "PIL", "safetensors", "jsonschema",
             "transformers", "peft", "accelerate", "tokenizers", "huggingface_hub")
CLASSES = (("transformers", "AutoProcessor"), ("transformers", "Qwen3VLForConditionalGeneration"), ("peft", "PeftModel"))


def import_check(emit=print):
    """Import what the real model needs and report the versions (proves the offline install works).

    Returns {name: version or None}. Never raises: a failed import is reported and the run goes on.
    """
    found = {}
    for name in LIBRARIES:
        try:
            module = importlib.import_module(name)
            found[name] = str(getattr(module, "__version__", "?"))
            emit(f"import check: {name} {found[name]}")
        except BaseException as exc:
            found[name] = None
            emit(f"import check: {name} FAILED ({type(exc).__name__})")
    for name, attribute in CLASSES:
        try:
            getattr(importlib.import_module(name), attribute)
            emit(f"import check: {name}.{attribute} ok")
        except BaseException as exc:
            found[f"{name}.{attribute}"] = None
            emit(f"import check: {name}.{attribute} FAILED ({type(exc).__name__})")
    try:
        torch = sys.modules["torch"]
        cuda = bool(torch.cuda.is_available())
        emit(f"import check: cuda {'available: ' + torch.cuda.get_device_name(0) if cuda else 'not available'}")
    except BaseException as exc:
        emit(f"import check: cuda status unknown ({type(exc).__name__})")
    return found


def main():
    for name, factory in FAKES.items():
        print(f"{name:11s} {factory.__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
