"""Run main.py with one hostile generator registered as a fake (test double, never shipped).

    cd SUBMISSION && python tests/fixtures/hostile_entry.py KIND --input-dir IN --output-dir OUT

KIND is registered in kw.rt.fakes.FAKES before main.py runs and KW_FAKE_MODEL selects it, so the
real entry point, runner and post-processing handle it unchanged (the forked generation child
inherits the registration). Every kind answers like echo-c6 except where it says otherwise:
    abort-second         the second generate() call ends the process with os.abort()
    kill-second          the second generate() call ends the process with SIGKILL
    gil-second           the second generate() call never returns and holds the GIL (one long C call)
    unprintable-first    the first generate() call raises an Exception whose str() raises
    unprintable-base-third  the third call raises a BaseException whose str() raises
    info-raises          last_batch_info is a property that raises
"""

import os
import re
import runpy
import signal
import sys

sys.dont_write_bytecode = True
KIND = sys.argv.pop(1)
SUBMISSION = os.getcwd()
sys.path.insert(0, SUBMISSION)
from kw.rt import fakes  # noqa: E402  (the module object main.py will import)


class Unprintable(Exception):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class UnprintableBase(BaseException):
    def __str__(self):
        raise RuntimeError("str() of this exception raises")


class Hostile(fakes.EchoC6):
    calls = 0

    @property
    def last_batch_info(self):
        if KIND == "info-raises":
            raise RuntimeError("last_batch_info raises")
        return None

    def generate(self, batch, max_new_tokens, max_time):
        type(self).calls += 1
        call = type(self).calls
        if call == 2 and KIND == "abort-second":
            os.abort()
        if call == 2 and KIND == "kill-second":
            os.kill(os.getpid(), signal.SIGKILL)
        if call == 2 and KIND == "gil-second":
            re.match(r"(a+)+$", "a" * 60 + "b")          # catastrophic backtracking inside C, GIL held throughout
        if call == 1 and KIND == "unprintable-first":
            raise Unprintable()
        if call == 3 and KIND == "unprintable-base-third":
            raise UnprintableBase()
        return super().generate(batch, max_new_tokens, max_time)


fakes.FAKES["hostile"] = Hostile
os.environ["KW_FAKE_MODEL"] = "hostile"
sys.argv = [os.path.join(SUBMISSION, "main.py")] + sys.argv[1:]
runpy.run_path(os.path.join(SUBMISSION, "main.py"), run_name="__main__")
