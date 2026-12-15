"""Time budget of one scoring run, and the pacing of generation inside it.

Runtime module, shipped in the submission ZIP: standard library only.

The server's limit covers package install to file save: 1800 s for the public set (at most
cfg.public_max_images photos), 3600 s for the private set. A run that passes the limit is killed
and scores nothing (E04), so the runner must stop generating in time and write what it has.

    budget = limit - cfg.install_allowance_sec - cfg.safety_margin_sec        (cfg.time_budget_sec > 0 overrides)

The clock starts at process start (main.py passes the instant it was entered).

TimeBudget   how many seconds the whole run may take, and how many are left.
Pacer        before each generate() call: the token cap and max_time to use, or "stop". It estimates
             the cost of a batch from the batches already finished. When the rest no longer fits it
             first lowers max_new_tokens (down to cfg.max_new_tokens_floor), and when the time left
             cannot cover the next batch it stops; the remaining photos get fallback lines.

Print the budget for a photo count:
    .venv/bin/python -m kw.rt.timebudget 200
"""

import os
import sys
import time
from dataclasses import dataclass

IMPORTED_AT = time.monotonic()      # used only when the entry point did not record its own start

HISTORY = 6                          # batches the estimate looks back on
FIRST_BATCH_SHARE = 3.0              # max_time of the first batch: this many fair shares (nothing measured yet)
MIN_BUDGET_FRACTION = 0.25           # a budget below this share of the limit is a configuration mistake
USEFUL_TOKENS = 64                   # a batch is worth starting when it can get this many tokens out


def _number(cfg, name, default):
    value = cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default)
    if isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def measured_install_sec(wall=time.time):
    """Age of the virtual environment in seconds, or None when it says nothing about this run.

    The kit creates /venv as the first step of the timed window, so its age at process start is the
    time already spent on the install. A base interpreter, or an environment older than an hour,
    was not made for this run.
    """
    if sys.prefix == sys.base_prefix:
        return None
    try:
        age = wall() - os.stat(os.path.join(sys.prefix, "pyvenv.cfg")).st_mtime
    except OSError:
        return None
    return age if 0 <= age <= 3600 else None


class TimeBudget:
    """Seconds the run may use, counted from process start."""

    def __init__(self, cfg, n_images, started_at=None, clock=time.monotonic, install_sec=None):
        """install_sec: seconds the install had taken when the process started (None = unknown);
        used instead of cfg.install_allowance_sec only when cfg.use_measured_install is True."""
        self.clock = clock
        self.started_at = IMPORTED_AT if started_at is None else float(started_at)
        self.n_images = int(n_images)
        public = self.n_images <= _number(cfg, "public_max_images", 200)
        self.kind = "public" if public else "private"
        self.limit = _number(cfg, "public_limit_sec" if public else "private_limit_sec", 1800 if public else 3600)
        self.install = max(0.0, _number(cfg, "install_allowance_sec", 180))
        self.install_source = "allowance"
        self.margin = max(0.0, _number(cfg, "safety_margin_sec", 240))
        override = _number(cfg, "time_budget_sec", 0)
        if override > 0:
            self.total, self.source = override, "override"
            return
        wanted = cfg.get("use_measured_install") if isinstance(cfg, dict) else getattr(cfg, "use_measured_install", False)
        if wanted is True and install_sec is not None:
            self.install, self.install_source = max(0.0, float(install_sec)), "measured"
        self.total, self.source = self.limit - self.install - self.margin, "limit"
        if self.total < MIN_BUDGET_FRACTION * self.limit:
            # Allowances larger than the limit would turn every photo into a fallback line.
            self.total, self.source = 0.5 * self.limit, "guard"

    def elapsed(self):
        return self.clock() - self.started_at

    def remaining(self):
        return self.total - self.elapsed()

    def describe(self):
        if self.source == "override":
            return f"시간 예산 {self.total:.0f}초 (time_budget_sec 로 지정)"
        text = (f"시간 예산 {self.total:.0f}초 = 상한 {self.limit:.0f}초({self.kind}, 사진 {self.n_images}장)"
                f" - 설치 몫 {self.install:.0f}초({self.install_source}) - 여유 {self.margin:.0f}초")
        if self.source == "guard":
            text += " → 설정값이 상한에 비해 너무 커서 상한의 절반으로 잡음"
        return text


@dataclass
class Decision:
    run: bool
    max_new_tokens: int = 0
    max_time: float | None = None
    estimate: float | None = None      # predicted seconds for this batch at the chosen cap; None before any measurement
    lowered: bool = False              # the cap is below cfg.max_new_tokens
    reason: str = ""                   # why the run stops (only when run is False)


class Pacer:
    """Decides, call by call, how much generation still fits in the budget.

    Before any batch is measured the first one runs at the full cap. After that:
      1. the cap is the largest value between the floor and the full cap whose projected time for all
         remaining batches fits in what is left (the floor when nothing fits);
      2. the batch may use the slack left by faster batches, but not the expected time of the batches
         still to come; when the run is behind schedule it gets its fair share by photo count, and at
         least the time USEFUL_TOKENS tokens take (about the length of the C9 header, which carries
         the hazard codes);
      3. generation stops when what is left cannot cover even that minimum for the next batch.
    A generator that took more than twice the max_time it was given is no longer trusted to stop in
    time: from then on a batch runs only when its whole estimate fits.
    """

    def __init__(self, budget, max_new_tokens, floor, reserve_sec=0.0):
        self.budget = budget
        self.full = max(1, int(max_new_tokens))
        self.floor = max(1, min(int(floor), self.full))
        self.reserve = max(0.0, float(reserve_sec))
        self.honours_max_time = True
        self._history = []             # (n_photos, seconds, steps, capped) of finished generate() calls

    def available(self):
        """Seconds generation may still use (the reserve is kept for post-processing and the write)."""
        return self.budget.remaining() - self.reserve

    def record(self, n_photos, seconds, steps, capped=False, max_time=None):
        """One finished generate() call.

        steps     the longest answer in the batch, in new tokens (0 = unknown)
        capped    an answer was cut by the token cap or by max_time, so it would have run longer
        max_time  what the call was granted
        """
        if n_photos <= 0 or seconds < 0:
            return
        self._history.append((int(n_photos), float(seconds), max(0, int(steps)), bool(capped)))
        del self._history[:-HISTORY]
        if max_time is not None and max_time > 0 and seconds > 2 * max_time:
            self.honours_max_time = False

    def estimate(self, n_photos, cap):
        """Expected seconds of a batch of n_photos at token cap `cap`; None before any measurement.

        Each remembered batch is rescaled. By the cap: in proportion when the cap is below its longest
        answer, or above it while that answer had been cut; otherwise unchanged. By the batch size:
        in proportion for a larger batch, with the square root for a smaller one (a decoding step
        does not get proportionally cheaper).
        """
        if not self._history or n_photos <= 0:
            return None
        total = 0.0
        for size, seconds, steps, capped in self._history:
            by_cap = cap / steps if steps > 0 and (cap <= steps or capped) else 1.0
            ratio = n_photos / size
            total += seconds * by_cap * (ratio if ratio >= 1 else ratio ** 0.5)
        return total / len(self._history)

    def _projection(self, sizes, cap):
        return sum(self.estimate(size, cap) for size in sizes)

    def decide(self, n_photos, later_sizes=()):
        """What to do with the next batch of n_photos, given the sizes of the batches after it."""
        avail = self.available()
        if avail <= 0:
            return Decision(False, reason="시간 예산 소진")
        sizes = [n_photos] + [size for size in later_sizes if size > 0]
        share = avail * n_photos / sum(sizes)
        if not self._history:
            return Decision(True, self.full, min(avail, share * FIRST_BATCH_SHARE))
        cap = self.full
        if self._projection(sizes, cap) > avail:
            cap = self.floor
            if self._projection(sizes, cap) <= avail:
                low, high = self.floor, self.full          # largest cap whose projection still fits
                while high - low > 1:
                    middle = (low + high) // 2
                    if self._projection(sizes, middle) <= avail:
                        low = middle
                    else:
                        high = middle
                cap = low
        estimate = self.estimate(n_photos, cap)
        needed = self.estimate(n_photos, min(cap, USEFUL_TOKENS)) if self.honours_max_time else estimate
        if avail < needed:
            return Decision(False, cap, None, estimate, cap < self.full,
                            reason=f"다음 배치에 필요한 최소 {needed:.1f}초 > 남은 {avail:.1f}초")
        rest = self._projection(sizes[1:], cap)
        return Decision(True, cap, min(avail, max(avail - rest, share, needed)), estimate, cap < self.full)


def main(argv=None):
    from kw.rt.config import RuntimeConfig
    argv = sys.argv[1:] if argv is None else argv
    for count in ([int(arg) for arg in argv] or [200, 300]):
        print(TimeBudget(RuntimeConfig.load(), count).describe())
    return 0


if __name__ == "__main__":
    sys.exit(main())
