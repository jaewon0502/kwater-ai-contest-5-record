"""Run main.py with a hostile generator registered as a fake (verifier helper, not shipped, not a test).

    cd SUBMISSION && python opus_hostile_entry.py KIND --input-dir IN --output-dir OUT

The generator class is put into kw.rt.fakes.FAKES under the name "hostile" before main.py runs, and
KW_FAKE_MODEL selects it, so the real entry point, runner and post-processing handle it unchanged.
"""

import os
import re
import runpy
import signal
import sys

KIND = sys.argv.pop(1)
SUB = os.getcwd()
sys.path.insert(0, SUB)
from kw.rt import fakes  # noqa: E402  (the module object main.py will import)
from kw.rt.generator import GenOut  # noqa: E402


class BadStr(Exception):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class BadStrBase(BaseException):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class Hostile(fakes.EchoC6):
    calls = 0

    def generate(self, batch, max_new_tokens, max_time):
        type(self).calls += 1
        n = type(self).calls
        good = lambda: fakes.EchoC6.generate(self, batch, max_new_tokens, max_time)  # noqa: E731
        if KIND == "str_raises_first" and n == 1:
            raise BadStr()
        if KIND == "base_str_raises_third" and n == 3:
            raise BadStrBase()
        if KIND == "abort":
            os.abort()
        if KIND == "sigkill_self":
            os.kill(os.getpid(), signal.SIGKILL)
        if KIND == "gil_holding" and n > 1:
            re.match(r"(a+)+$", "a" * 40 + "b")          # backtracking inside C with the GIL held
        if KIND == "text_property_raises":
            class Out:
                @property
                def text(self):
                    raise RuntimeError("text boom")
            return [Out() for _ in batch]
        if KIND == "memoryerror_always":
            raise MemoryError()
        if KIND == "plan_and_shape":
            return [{"text": GenOut("{}").text}] + [12345] * (len(batch) - 1)
        if KIND == "keyboardinterrupt_third" and n == 3:
            raise KeyboardInterrupt()
        return good()

    def plan_batches(self, items, batch_size):
        if KIND == "plan_and_shape":
            return [items[:1], items[:1]]                      # breaks the plan rule: the runner must chunk
        return super().plan_batches(items, batch_size)


fakes.FAKES["hostile"] = Hostile
os.environ["KW_FAKE_MODEL"] = "hostile"
sys.argv = [os.path.join(SUB, "main.py")] + sys.argv[1:]
runpy.run_path(os.path.join(SUB, "main.py"), run_name="__main__")
