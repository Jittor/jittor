"""PyTorch-compatible ``torch.utils.benchmark`` backed by Jittor device sync."""
from __future__ import annotations

import collections
import dataclasses
import enum
import math
import textwrap
import time
import timeit
from typing import Any, Callable, Iterable, Optional, Sequence

import jittor as jt

_MIN_CONFIDENCE_INTERVAL = 25e-9
_MAX_SIGNIFICANT_FIGURES = 4
_IQR_WARN_THRESHOLD = 0.1
_IQR_GROSS_WARN_THRESHOLD = 0.25
_TASKSPEC_FIELDS = (
    "stmt",
    "setup",
    "global_setup",
    "label",
    "sub_label",
    "description",
    "env",
    "num_threads",
)


class Language(enum.Enum):
    PYTHON = 0
    CPP = 1


class Colorize(enum.Enum):
    NONE = 0
    COLUMNWISE = 1
    ROWWISE = 2


def _sync_device() -> None:
    if getattr(jt.flags, "use_cuda", 0):
        jt.sync_all(True)


def select_unit(seconds: float) -> tuple[str, float]:
    abs_s = abs(seconds)
    if abs_s < 1e-6:
        return "ns", 1e-9
    if abs_s < 1e-3:
        return "us", 1e-6
    if abs_s < 1.0:
        return "ms", 1e-3
    return "s", 1.0


_select_unit = select_unit


def ordered_unique(elements: Iterable[Any]) -> list[Any]:
    return list(collections.OrderedDict.fromkeys(elements).keys())


def trim_sigfig(x: float, n: int) -> float:
    assert n >= 1
    magnitude = int(math.ceil(math.log10(abs(x)))) if x != 0.0 else 0
    scale = 10 ** (magnitude - n)
    return float(round(x / scale) * scale) if scale != 0 else x


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    idx = q * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


@dataclasses.dataclass(init=True, repr=False, eq=True, frozen=True)
class TaskSpec:
    """Container for information used to define a Timer (except globals)."""

    stmt: str
    setup: str
    global_setup: str = ""
    label: Optional[str] = None
    sub_label: Optional[str] = None
    description: Optional[str] = None
    env: Optional[str] = None
    num_threads: int = 1

    @property
    def title(self) -> str:
        if self.label is not None:
            return self.label + (f": {self.sub_label}" if self.sub_label else "")
        if "\n" not in self.stmt:
            return self.stmt + (f": {self.sub_label}" if self.sub_label else "")
        return (
            f"stmt:{f' ({self.sub_label})' if self.sub_label else ''}\n"
            f"{textwrap.indent(self.stmt, '  ')}"
        )

    def setup_str(self) -> str:
        if self.setup == "pass" or not self.setup:
            return ""
        if "\n" in self.setup:
            return f"setup:\n{textwrap.indent(self.setup, '  ')}"
        return f"setup: {self.setup}"

    def summarize(self) -> str:
        sections = [self.title, self.description or "", self.setup_str()]
        return "\n".join([f"{i}\n" if "\n" in i else i for i in sections if i])


class Measurement:
    """Timing statistics returned by Timer.timeit / blocked_autorange / adaptive_autorange."""

    def __init__(
        self,
        number_per_run: int,
        raw_times: Sequence[float],
        task_spec: TaskSpec,
        metadata: Optional[dict[Any, Any]] = None,
    ):
        self.number_per_run = number_per_run
        self.raw_times = [float(t) for t in raw_times]
        self.task_spec = task_spec
        self.metadata = metadata
        self._sorted_times: tuple[float, ...] = ()
        self._warnings: tuple[str, ...] = ()
        self._median: float = -1.0
        self._mean: float = -1.0
        self._p25: float = -1.0
        self._p75: float = -1.0

    def __getattr__(self, name: str) -> Any:
        if name in _TASKSPEC_FIELDS:
            return getattr(self.task_spec, name)
        return super().__getattribute__(name)

    @property
    def times(self) -> list[float]:
        return [t / self.number_per_run for t in self.raw_times]

    def _lazy_init(self) -> None:
        if self.raw_times and not self._sorted_times:
            self._sorted_times = tuple(sorted(self.times))
            self._median = _quantile(self._sorted_times, 0.5)
            self._mean = sum(self._sorted_times) / len(self._sorted_times)
            self._p25 = _quantile(self._sorted_times, 0.25)
            self._p75 = _quantile(self._sorted_times, 0.75)

            def add_warning(msg: str) -> None:
                rel_iqr = self.iqr / self.median * 100
                self._warnings += (
                    f"  WARNING: Interquartile range is {rel_iqr:.1f}% "
                    f"of the median measurement.\n           {msg}",
                )

            if not self.meets_confidence(_IQR_GROSS_WARN_THRESHOLD):
                add_warning("This suggests significant environmental influence.")
            elif not self.meets_confidence(_IQR_WARN_THRESHOLD):
                add_warning("This could indicate system fluctuation.")

    @property
    def mean(self) -> float:
        if not self.raw_times:
            return 0.0
        self._lazy_init()
        return self._mean

    @property
    def median(self) -> float:
        if not self.raw_times:
            return 0.0
        self._lazy_init()
        return self._median

    @property
    def iqr(self) -> float:
        if not self.raw_times:
            return 0.0
        self._lazy_init()
        return self._p75 - self._p25

    @property
    def warnings(self) -> tuple[str, ...]:
        self._lazy_init()
        return self._warnings

    @property
    def has_warnings(self) -> bool:
        self._lazy_init()
        return bool(self._warnings)

    @property
    def significant_figures(self) -> int:
        if not self.raw_times:
            return 1
        self._lazy_init()
        n_total = len(self._sorted_times)
        lower_bound = int(n_total // 4)
        upper_bound = int(math.ceil(3 * n_total / 4))
        iq_pts = self._sorted_times[lower_bound:upper_bound]
        n_iq = len(iq_pts)
        mean_iq = sum(iq_pts) / n_iq
        var_iq = sum((x - mean_iq) ** 2 for x in iq_pts) / n_iq
        std = math.sqrt(var_iq)
        sqrt_n = math.sqrt(n_iq)
        confidence_interval = max(1.645 * std / sqrt_n, _MIN_CONFIDENCE_INTERVAL)
        if self._median <= 0.0:
            return 1
        relative_ci = math.log10(self._median / confidence_interval)
        num_sig = int(math.floor(relative_ci))
        return min(max(num_sig, 1), _MAX_SIGNIFICANT_FIGURES)

    def meets_confidence(self, threshold: float = _IQR_WARN_THRESHOLD) -> bool:
        if not self.raw_times:
            return False
        if self.median == 0.0:
            return self.iqr == 0.0
        return (self.iqr / self.median) < threshold

    @property
    def title(self) -> str:
        return self.task_spec.title

    @property
    def env(self) -> str:
        return "Unspecified env" if self.task_spec.env is None else self.task_spec.env

    @property
    def as_row_name(self) -> str:
        return self.sub_label or self.stmt or "[Unknown]"

    @staticmethod
    def merge(measurements: Iterable["Measurement"]) -> list["Measurement"]:
        grouped: dict[TaskSpec, list[Measurement]] = collections.defaultdict(list)
        for m in measurements:
            grouped[m.task_spec].append(m)
        merged: list[Measurement] = []
        for task_spec, group in grouped.items():
            times: list[float] = []
            for m in group:
                times.extend(m.times)
            merged.append(
                Measurement(
                    number_per_run=1,
                    raw_times=times,
                    task_spec=task_spec,
                    metadata=None,
                )
            )
        return merged

    def __repr__(self) -> str:
        self._lazy_init()
        n = len(self._sorted_times)
        unit, scale = select_unit(self.median)
        val = self.median / scale if scale else 0.0
        lines = [
            f"<torch.utils.benchmark.utils.common.Measurement object at {hex(id(self))}>",
            self.task_spec.summarize(),
            (
                f"  {val:.2f} {unit}"
                if n == 1
                else f"  Median: {val:.2f} {unit}"
            ),
        ]
        if n >= 4:
            lines.append(
                f"  IQR:    {self.iqr / scale:.2f} {unit} "
                f"({self._p25 / scale:.2f} to {self._p75 / scale:.2f})"
            )
        lines.append(
            f"  {n} measurement{'s' if n > 1 else ''}, "
            f"{self.number_per_run} runs {'per measurement,' if n > 1 else ','} "
            f"{self.task_spec.num_threads} thread{'s' if self.task_spec.num_threads > 1 else ''}"
        )
        lines.extend(self._warnings)
        return "\n".join(line for line in lines if line)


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
        language: Language | str = Language.PYTHON,
    ):
        if not isinstance(stmt, str):
            raise ValueError("Currently only a `str` stmt is supported.")

        self._globals = dict(globals or {})
        if language in (Language.PYTHON, "py", "python"):
            from .context import get_install_context
            torch_ns = get_install_context(jt).target_namespace
            self._globals.setdefault("torch", torch_ns)
            self._language = Language.PYTHON
            if global_setup:
                raise ValueError(
                    f"global_setup is C++ only, got `{global_setup}`. Most "
                    "likely this code can simply be moved to `setup`."
                )
        elif language in (Language.CPP, "cpp", "c++"):
            raise NotImplementedError(
                "torch.utils.benchmark.Timer C++ language mode is not implemented in Jittor shim."
            )
        else:
            raise ValueError(f"Invalid language `{language}`.")

        stmt = textwrap.dedent(stmt)
        stmt = (stmt[1:] if stmt and stmt[0] == "\n" else stmt).rstrip()
        setup = textwrap.dedent(setup)
        setup = (setup[1:] if setup and setup[0] == "\n" else setup).rstrip()

        self._stmt = stmt
        self._setup = setup
        self._global_setup = global_setup
        self._timer_fn = timer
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
        self._timeit = timeit.Timer(
            stmt=stmt or "pass",
            setup=setup or "pass",
            timer=self._synchronized_timer,
            globals=self._globals,
        )

    def _synchronized_timer(self) -> float:
        _sync_device()
        return float(self._timer_fn())

    def _timeit_run(self, number: int) -> float:
        return max(float(self._timeit.timeit(number=number)), 1e-9)

    def timeit(self, number: int = 1000000) -> Measurement:
        warmup = max(int(number // 100), 2)
        self._timeit_run(number=warmup)
        elapsed = self._timeit_run(number=number)
        return Measurement(
            number_per_run=number,
            raw_times=[elapsed],
            task_spec=self._task_spec,
        )

    def blocked_autorange(
        self,
        callback: Optional[Callable[[int, float], None]] = None,
        min_run_time: float = 0.2,
    ) -> Measurement:
        min_rt = max(1e-4, float(min_run_time))
        number = 1
        while True:
            t = self._timeit_run(number=number)
            if callback is not None:
                callback(number, t)
            if t >= min(0.01, min_rt * 0.1) or number >= 10_000_000:
                break
            number *= 10
        raw_times: list[float] = []
        total = 0.0
        while total < min_rt or len(raw_times) < 3:
            t = self._timeit_run(number=number)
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
            t = self._timeit_run(number=number)
            if t >= min(0.005, min_run_time * 0.25) or number >= 10_000_000:
                break
            number *= 10
        raw_times: list[float] = []
        total = 0.0
        while total < max_run_time:
            t = self._timeit_run(number=number)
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
        self._results: list[Measurement] = []
        self.extend_results(results)
        self._trim_sigfigs = False
        self._colorize_mode: Colorize = Colorize.NONE
        self._highlight = False

    def extend_results(self, results: Iterable[Measurement]) -> None:
        items = list(results)
        for r in items:
            if not isinstance(r, Measurement):
                raise ValueError(
                    f"Expected an instance of `Measurement`, got {type(r)} instead."
                )
        self._results.extend(items)

    def trim_significant_figures(self) -> None:
        self._trim_sigfigs = True

    def colorize(self, rowwise: bool = False) -> None:
        self._colorize_mode = Colorize.ROWWISE if rowwise else Colorize.COLUMNWISE

    def highlight_warnings(self) -> None:
        self._highlight = True

    def __str__(self) -> str:
        if not self._results:
            return ""
        lines = []
        for m in self._results:
            val_sec = trim_sigfig(m.median, m.significant_figures) if self._trim_sigfigs else m.median
            unit, scale = select_unit(val_sec)
            val = val_sec / scale if scale else 0.0
            desc = m.task_spec.description or m.task_spec.title
            sub = f" [{m.task_spec.sub_label}]" if m.task_spec.sub_label else ""
            lines.append(f"{desc}{sub}: {val:.2f} {unit}")
        return "\n".join(lines)

    def print(self) -> None:
        print(str(self))


__all__ = ["Colorize", "Compare", "Language", "Measurement", "TaskSpec", "Timer"]
