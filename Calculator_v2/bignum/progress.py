"""A one-line progress bar with time remaining (no extra packages)."""
import sys
import time


def fmt_time(s):
    s = int(max(0, s))
    h, m, s = s // 3600, (s // 60) % 60, s % 60
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m:02d}m {s:02d}s"


class Progress:
    """Tracks `total` units of work; draw() rewrites the current line at most
    every `every` seconds. The time left comes from the average speed so far."""

    def __init__(self, total, every=0.5, width=30):
        self.total, self.every, self.width = total, every, width
        self.done, self.t0, self.last = 0, time.time(), 0.0

    def eta(self):
        el = time.time() - self.t0
        return el / self.done * (self.total - self.done) if self.done else float("nan")

    def draw(self, done, label="", extra="", force=False):
        self.done = done
        now = time.time()
        if not force and now - self.last < self.every:
            return
        self.last = now
        f = min(1.0, done / self.total)
        bar = "#" * int(f * self.width) + "-" * (self.width - int(f * self.width))
        left = fmt_time(self.eta()) if done else "estimating..."
        sys.stdout.write(f"\r{label} [{bar}] {f:6.1%} | elapsed {fmt_time(now - self.t0)} | "
                         f"remaining {left}{extra}   ")
        sys.stdout.flush()

    def clear(self):
        sys.stdout.write("\r" + " " * 140 + "\r")
        sys.stdout.flush()
