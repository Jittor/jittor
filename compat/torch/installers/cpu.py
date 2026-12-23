"""Public CPU stream, event and instruction-set APIs for the Torch frontend."""
from contextlib import AbstractContextManager
import os
from threading import local
from types import ModuleType

from ..fidelity import Fidelity, register_fidelity


class Stream:
    """CPU stream handle matching torch.cpu.Stream."""

    __module__ = "torch.cpu"

    def __init__(self, priority: int = -1) -> None:
        pass

    def wait_stream(self, stream) -> None:
        pass

    def record_event(self) -> None:
        pass

    def wait_event(self, event) -> None:
        pass


class Event:
    __module__ = "torch.cpu"

    def query(self) -> bool:
        return True

    def record(self, stream=None) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def wait(self, stream=None) -> None:
        pass


_default_cpu_stream = Stream()
_streams = local()


class StreamContext(AbstractContextManager):
    """Select a logical CPU stream in this thread until scope exit."""

    __module__ = "torch.cpu"

    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        if self.stream is not None:
            if not hasattr(_streams, "stack"):
                _streams.stack = []
            _streams.stack.append(self.stream)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stream is not None:
            _streams.stack.pop()


def _cpu_is_available():
    return True


def _cpu_is_initialized():
    return True


def _cpu_synchronize(device=None):
    # CPU kernels are synchronous.
    return None


def _cpu_current_device():
    return "cpu"


def _cpu_current_stream(device=None):
    stack = getattr(_streams, "stack", ())
    return stack[-1] if stack else _default_cpu_stream


def _cpu_stream(stream):
    return StreamContext(stream)


def _cpu_set_device(device):
    return None


def _cpu_device_count():
    return 1


def _cpu_flag_intersection(cpuinfo, allowed):
    """Only expose instructions available on every CPU in the affinity set."""
    features = {}
    for block in cpuinfo.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            name, separator, value = line.partition(":")
            if separator:
                fields[name.strip()] = value.strip()
        index = fields.get("processor")
        if index and index.isdecimal():
            features[int(index)] = set(fields.get("flags", "").split())
    selected = features.keys() if allowed is None else allowed
    if not selected or not all(index in features for index in selected):
        return set()
    return set.intersection(*(features[index] for index in selected))


def _cpu_has_feature(name):
    try:
        affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
            return name in _cpu_flag_intersection(stream.read(), affinity)
    except OSError:
        return False


def _cpu_avx2():
    return _cpu_has_feature("avx2")


def _cpu_avx512():
    return _cpu_has_feature("avx512f")


def _cpu_avx512_bf16():
    return _cpu_has_feature("avx512_bf16")


def _cpu_amx_tile():
    return _cpu_has_feature("amx_tile")


def install(ctx):
    """Publish CPU stream/device APIs on compat namespace, never native Torch."""
    registry = ctx.registry
    cpu = registry._published.get("torch.cpu")
    if cpu is None:
        cpu = ModuleType("torch.cpu")
    cpu.__package__ = "torch.cpu"
    if not hasattr(cpu, "__path__"):
        cpu.__path__ = []
    cpu.__all__ = (
        "is_available", "is_initialized", "synchronize", "current_device",
        "current_stream", "stream", "set_device", "device_count", "Stream",
        "StreamContext", "Event",
    )
    cpu.is_available = _cpu_is_available
    cpu.is_initialized = _cpu_is_initialized
    cpu.synchronize = _cpu_synchronize
    cpu.current_device = _cpu_current_device
    cpu.current_stream = _cpu_current_stream
    cpu.stream = _cpu_stream
    cpu.set_device = _cpu_set_device
    cpu.device_count = _cpu_device_count
    for query, func in (
        ("_is_avx2_supported", _cpu_avx2),
        ("_is_avx512_supported", _cpu_avx512),
        ("_is_avx512_bf16_supported", _cpu_avx512_bf16),
        ("_is_amx_tile_supported", _cpu_amx_tile),
    ):
        setattr(cpu, query, func)
        register_fidelity(
            "torch.cpu." + query,
            func,
            Fidelity.APPROXIMATE,
            "Linux CPU flags intersected over process affinity. "
            "Unavailable or incomplete flag data reports unsupported.",
        )
    cpu.Stream = Stream
    cpu.StreamContext = StreamContext
    cpu.Event = Event
    # Keep the published compat amp child attached when replacing an ambient
    # torch.cpu module. Do not copy attributes from a physical Torch module.
    amp = registry._published.get("torch.cpu.amp")
    if amp is not None:
        cpu.amp = amp
    registry.publish("torch.cpu", cpu, replace=True)
    detail = (
        "CPU operations are synchronous. StreamContext selects a thread-local "
        "logical stream. Events, waits and synchronization do not schedule work."
    )
    for name in cpu.__all__:
        register_fidelity(
            "torch.cpu." + name,
            getattr(cpu, name),
            Fidelity.APPROXIMATE,
            detail,
        )
