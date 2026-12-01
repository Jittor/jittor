"""Lightweight torch.utils.benchmark implementation backed by Jittor device sync."""
from __future__ import annotations

import dataclasses
import math
import statistics
import time
import timeit
from typing import Any, Callable, Iterable, Optional, Sequence

import jittor as jt


def _sync_device():
    if getattr(jt.flags, "use_cuda", 0):
        jt.sync_all(True)


def _select_unit(seconds: float) -> tuple[str, float]:
    if seconds < 1e-6:
        return "ns", 1e-9
    if seconds < 1e-3:
        return "us", 1e-6
    if seconds < 1.0:
        return "ms", 1e-3
    return "s", 1.0


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """Description metadata attached to a benchmark Measurement."""

    stmt: str
    setup: str = "pass"
    global_setup: str = ""
    label: Optional[str] = None
    sub_label: Optional[str] = None
    description: Optional[str] = None
    env: Optional[str] = None
    num_threads: int = 1

    @property
    def title(self) -> str:
        if self.label is not None:
            return self.label
        return self.stmt.strip().splitlines()[0] if self.stmt.strip() else "<stmt>"


class Measurement:
    """Timing statistics returned by Timer.timeit / blocked_autorange / adaptive_autorange."""

    def __init__(
        self,
        number_per_run: int,
        raw_times: Sequence[float],
        task_spec: TaskSpec,
        metadata: Optional[dict[Any, Any]] = None,
    ):
        self.number_per_run = int(number_per_run)
        self.raw_times = [float(t) for t in raw_times]
        self.task_spec = task_spec
        self.metadata = metadata

    @property
    def times(self) -> list[float]:
        denom = max(self.number_per_run, 1)
        return [t / denom for t in self.raw_times]

    @property
    def mean(self) -> float:
        vals = self.times
        return (sum(vals) / len(vals)) if vals else 0.0

    @property
    def median(self) -> float:
        vals = self.times
        return statistics.median(vals) if vals else 0.0

    @property
    def iqr(self) -> float:
        vals = sorted(self.times)
        n = len(vals)
        if n < 2:
            return 0.0
        q1 = vals[n // 4]
        q3 = vals[(3 * n) // 4]
        return float(q3 - q1)

    @property
    def has_warnings(self) -> bool:
        return self.median > 0.0 and (self.iqr / self.median) > 0.25

    @property
    def significant_figures(self) -> int:
        if self.median <= 0.0 or self.iqr <= 0.0:
            return 3
        ratio = self.iqr / self.median
        return max(1, min(4, int(math.ceil(-math.log10(max(ratio, 1e-4))))))

    def meets_confidence(self, threshold: float = 0.1) -> bool:
        if len(self.raw_times) < 3 or self.median <= 0.0:
            return False
        return (self.iqr / self.median) <= float(threshold)

    def __repr__(self) -> str:
        unit, scale = _select_unit(self.median)
        val = self.median / scale
        lines = [
            f"<torch.utils.benchmark.utils.common.Measurement object at {hex(id(self))}>",
            self.task_spec.title,
        ]
        if self.task_spec.sub_label:
            lines.append(f"  {self.task_spec.sub_label}")
        if self.task_spec.description:
            lines.append(f"  {self.task_spec.description}")
        lines.append(
            f"  Median: {val:.2f} {unit}  (1 measurement, {self.number_per_run} runs)"
            if len(self.raw_times) == 1
            else f"  Median: {val:.2f} {unit}  ({len(self.raw_times)} measurements, {self.number_per_run} runs/measurement)"
        )
        lines.append(f"  {self.task_spec.num_threads} thread")
        return "\n".join(lines)


class Timer:
    """PyTorch-compatible Timer synchronizing Jittor CUDA execution around timed blocks."""

    def __init__(
        self,
        stmt: str = "pass",
        setup: str = "pass",
        global_setup: str = "",
        timer: Callable[[], float] = time.perf_counter,
        globals: Optional[dict[str, Any]] = None,
        label: Optional[str] = None,
        sub_label: Optional[str] = None,
        description: Optional[str] = None,
        env: Optional[str] = None,
        num_threads: int = 1,
        language: Any = None,
    ):
        self._stmt = stmt
        self._setup = setup
        self._global_setup = global_setup
        self._timer = timer
        self._globals = dict(globals) if globals is not None else {}
        self._task_spec = TaskSpec(
            stmt=stmt,
            setup=setup,
            global_setup=global_setup,
            label=label,
            sub_label=sub_label,
            description=description,
            env=env,
            num_threads=int(num_threads),
        )
        combined_setup = "\n".join(part for part in (global_setup, setup) if part) or "pass"
        self._timeit = timeit.Timer(
            stmt=stmt,
            setup=combined_setup,
            timer=self._synchronized_timer,
            globals=self._globals,
        )

    def _synchronized_timer(self) -> float:
        _sync_device()
        return float(self._timer())

    def timeit(self, number: int = 1000000) -> Measurement:
        count = max(1, int(number))
        elapsed = self._timeit.timeit(number=count)
        return Measurement(number_per_run=count, raw_times=[elapsed], task_spec=self._task_spec)

    def blocked_autorange(
        self,
        callback: Optional[Callable[[int, float], None]] = None,
        min_run_time: float = 0.2,
    ) -> Measurement:
        min_rt = max(1e-4, float(min_run_time))
        number = 1
        while True:
            t = self._timeit.timeit(number=number)
            if callback is not None:
                callback(number, t)
            if t >= min(0.01, min_rt * 0.1) or number >= 10_000_000:
                break
            number *= 10
        raw_times: list[float] = []
        total = 0.0
        while total < min_rt or len(raw_times) < 3:
            t = self._timeit.timeit(number=number)
            if callback is not None:
                callback(number, t)
            raw_times.append(t)
            total += t
            if len(raw_times) >= 1000:
                break
        return Measurement(number_per_run=number, raw_times=raw_times, task_spec=self._task_spec)

    def adaptive_autorange(
        self,
        threshold: float = 0.1,
        *,
        min_run_time: float = 0.01,
        max_run_time: float = 10.0,
        callback: Optional[Callable[[int, float], None]] = None,
    ) -> Measurement:
        number = 1
        while True:
            t = self._timeit.timeit(number=number)
            if t >= min(0.005, min_run_time * 0.25) or number >= 10_000_000:
                break
            number *= 10
        raw_times: list[float] = []
        total = 0.0
        while total < max_run_time:
            t = self._timeit.timeit(number=number)
            if callback is not None:
                callback(number, t)
            raw_times.append(t)
            total += t
            m = Measurement(number_per_run=number, raw_times=raw_times, task_spec=self._task_spec)
            if total >= min_run_time and m.meets_confidence(threshold):
                return m
            if len(raw_times) >= 1000:
                break
        return Measurement(number_per_run=number, raw_times=raw_times, task_spec=self._task_spec)


class Compare:
    """Format a collection of benchmark Measurement objects as a readable table."""

    def __init__(self, results: Iterable[Measurement]):
        self._results = list(results)
        self._trim_sigfigs = False
        self._colorize_mode: Optional[str] = None
        self._highlight = False

    def trim_significant_figures(self) -> "Compare":
        self._trim_sigfigs = True
        return self

    def colorize(self, rowwise: bool = False) -> "Compare":
        self._colorize_mode = "rowwise" if rowwise else "columnwise"
        return self

    def highlight_warnings(self) -> "Compare":
        self._highlight = True
        return self

    def __str__(self) -> str:
        if not self._results:
            return ""
        lines = []
        for m in self._results:
            unit, scale = _select_unit(m.median)
            val = m.median / scale
            desc = m.task_spec.description or m.task_spec.title
            sub = f" [{m.task_spec.sub_label}]" if m.task_spec.sub_label else ""
            lines.append(f"{desc}{sub}: {val:.2f} {unit}")
        return "\n".join(lines)

    def print(self) -> None:
        print(str(self))


__all__ = ["Compare", "Measurement", "TaskSpec", "Timer"]
