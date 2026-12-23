"""Light-weight timing for the live camera (camera_worker --profile). A disabled Profiler costs ~nothing.

    prof = Profiler(enabled=True, t0=process_start_time())
    prof.mark("camera open")                    # startup timeline: seconds since t0 (process start)
    with prof.timer("frame", "capture"): ...    # samples -> n / mean / p95 / max (ms)
    prof.add("keyframe", "fastsam", 412.0)
    prof.dump(path)                             # JSON, written atomically
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def process_start_time() -> float:
    """Wall time the process started: BRICKLOOP_T0 (set by whoever pressed Start) or the OS create time."""
    value = os.environ.get("BRICKLOOP_T0")
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    try:
        import psutil

        return float(psutil.Process().create_time())
    except Exception:  # noqa: BLE001
        return time.time()


class Profiler:
    def __init__(self, enabled: bool = False, t0: float | None = None, maxlen: int = 5000):
        self.enabled = enabled
        self.t0 = t0 if t0 is not None else time.time()
        self.marks: list[tuple[str, float]] = []
        self.samples: dict[str, dict[str, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=maxlen)))
        self.counters: dict[str, float] = defaultdict(float)
        self.info: dict = {}

    def mark(self, name: str, once: bool = False) -> None:
        if not self.enabled or (once and any(n == name for n, _ in self.marks)):
            return
        self.marks.append((name, time.time() - self.t0))

    def has_mark(self, name: str) -> bool:
        return any(n == name for n, _ in self.marks)

    def add(self, group: str, name: str, ms: float) -> None:
        if self.enabled:
            self.samples[group][name].append(float(ms))

    def count(self, name: str, n: float = 1) -> None:
        if self.enabled:
            self.counters[name] += n

    @contextmanager
    def timer(self, group: str, name: str):
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples[group][name].append(1000 * (time.perf_counter() - start))

    @staticmethod
    def stats(values) -> dict:
        a = np.asarray(list(values), dtype=float)
        if not a.size:
            return {"n": 0}
        return {"n": int(a.size), "mean": round(float(a.mean()), 1), "p95": round(float(np.percentile(a, 95)), 1),
                "max": round(float(a.max()), 1)}

    def summary(self) -> dict:
        return {"t0": self.t0, "startup": [{"event": n, "t_s": round(t, 3)} for n, t in self.marks],
                "groups": {g: {n: self.stats(v) for n, v in items.items()} for g, items in self.samples.items()},
                "counters": dict(self.counters), "info": self.info}

    def dump(self, path: Path) -> None:
        if not self.enabled:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.summary(), indent=1))
        os.replace(tmp, path)

    def report(self) -> str:
        s = self.summary()
        lines = ["startup (s since process start):"]
        lines += [f"  {m['t_s']:7.2f}  {m['event']}" for m in s["startup"]]
        for group, items in s["groups"].items():
            lines.append(f"{group} (ms): " + "".join(
                f"\n  {name:34s} n {st['n']:5d}  mean {st.get('mean', 0):8.1f}  p95 {st.get('p95', 0):8.1f}  max {st.get('max', 0):8.1f}"
                for name, st in items.items()))
        if s["counters"]:
            lines.append("counters: " + ", ".join(f"{k} {v:g}" for k, v in s["counters"].items()))
        return "\n".join(lines)


NULL = Profiler(enabled=False)
