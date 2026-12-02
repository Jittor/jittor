"""CANN profiling and range annotations for the Jittor ACL facade."""

import ctypes
from functools import lru_cache, wraps
import inspect
import os
from pathlib import Path
import subprocess
import threading


_ACL_API = 0x0001
_TASK_TIME = 0x0002
_MSPROFTX = 0x0080
_RUNTIME_API = 0x0100
_AICORE_NONE = 0xFF
_capture_lock = threading.Lock()


def _toolkit():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("CANN profiling requires ASCEND_HOME_PATH")
    return Path(home)


@lru_cache(maxsize=None)
def _library(toolkit):
    return ctypes.CDLL(str(toolkit / "lib64/libmsprofiler.so"), mode=ctypes.RTLD_LOCAL)


def _symbol(name, argtypes, restype=ctypes.c_int):
    fn = getattr(_library(_toolkit()), name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def _checked(fn, *args):
    result = fn(*args)
    if result:
        raise RuntimeError(f"{fn.__name__} returned CANN error {result}")


def range_start(message=None):
    """Start a real CANN trace annotation and return its range identifier."""
    if message is not None and not isinstance(message, str):
        raise TypeError("CANN range message must be a string or None")
    encoded = (message or "").encode("utf-8")
    create = _symbol("aclprofCreateStamp", [], ctypes.c_void_p)
    destroy = _symbol("aclprofDestroyStamp", [ctypes.c_void_p], None)
    set_message = _symbol("aclprofSetStampTraceMessage",
                          [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32])
    start = _symbol("aclprofRangeStart", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
    stamp = create()
    if not stamp:
        raise RuntimeError("aclprofCreateStamp returned no stamp")
    try:
        _checked(set_message, stamp, encoded, len(encoded))
        identifier = ctypes.c_uint32()
        _checked(start, stamp, ctypes.byref(identifier))
        return identifier.value
    finally:
        destroy(stamp)


def range_end(range_id):
    if not isinstance(range_id, int) or isinstance(range_id, bool) or not 0 <= range_id < 2**32:
        raise ValueError("CANN range ID must be an unsigned 32-bit integer")
    _checked(_symbol("aclprofRangeStop", [ctypes.c_uint32]), range_id)


def mstx_range(message):
    def decorator(fn):
        if inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def annotate_async(*args, **kwargs):
                identifier = range_start(message)
                try:
                    return await fn(*args, **kwargs)
                finally:
                    range_end(identifier)
            return annotate_async

        @wraps(fn)
        def annotate(*args, **kwargs):
            identifier = range_start(message)
            try:
                return fn(*args, **kwargs)
            finally:
                range_end(identifier)
        return annotate
    return decorator


class _Capture:
    def __init__(self, path, *, device, synchronize, analysis):
        self.path = Path(path).resolve()
        self.device = device
        self.synchronize = synchronize
        self.analysis = analysis
        self.export_timeout = 120
        if analysis:
            setting = "JITTOR_NPU_PROFILER_EXPORT_TIMEOUT"
            try:
                self.export_timeout = int(os.environ.get(setting, "120"))
            except ValueError as exc:
                raise ValueError(f"{setting} must be a positive integer in seconds") from exc
            if self.export_timeout <= 0:
                raise ValueError(f"{setting} must be a positive integer in seconds")
        self.handle = None
        self.captures_before = set()

    def start(self):
        if not _capture_lock.acquire(blocking=False):
            raise RuntimeError("A CANN profiler capture is already active in this process")
        initialized = False
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            self.captures_before = set(self.path.glob("PROF_*"))
            self.synchronize()
            init = _symbol("aclprofInit", [ctypes.c_char_p, ctypes.c_size_t])
            create = _symbol(
                "aclprofCreateConfig",
                [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int,
                 ctypes.c_void_p, ctypes.c_uint64],
                ctypes.c_void_p)
            start = _symbol("aclprofStart", [ctypes.c_void_p])
            path = os.fsencode(self.path)
            _checked(init, path, len(path))
            initialized = True
            devices = (ctypes.c_uint32 * 1)(self.device)
            self.handle = create(devices, 1, _AICORE_NONE, None,
                                 _ACL_API | _TASK_TIME | _MSPROFTX | _RUNTIME_API)
            if not self.handle:
                raise RuntimeError("aclprofCreateConfig returned no configuration")
            _checked(start, self.handle)
        except BaseException:
            try:
                if initialized:
                    self._finalize()
            finally:
                _capture_lock.release()
            raise

    def step(self):
        if self.handle is None:
            raise RuntimeError("CANN profiler is not active")

    def _finalize(self):
        try:
            if self.handle is not None:
                _checked(_symbol("aclprofDestroyConfig", [ctypes.c_void_p]), self.handle)
        finally:
            self.handle = None
            _checked(_symbol("aclprofFinalize", []))

    def stop(self):
        if self.handle is None:
            raise RuntimeError("CANN profiler is not active")
        try:
            try:
                self.synchronize()
            finally:
                _checked(_symbol("aclprofStop", [ctypes.c_void_p]), self.handle)
        finally:
            try:
                self._finalize()
            finally:
                _capture_lock.release()
        captures = set(self.path.glob("PROF_*")) - self.captures_before
        if not captures:
            raise RuntimeError("CANN profiling produced no capture directories")
        if self.analysis:
            msprof = _toolkit() / "tools/profiler/bin/msprof"
            for capture in sorted(captures):
                subprocess.run([str(msprof), "--export=on", "--output=" + str(capture)],
                               check=True, timeout=self.export_timeout)


def capture(path, *, device, synchronize, analysis=True):
    """Create an explicit start/step/stop CANN Level0 capture."""
    return _Capture(path, device=device, synchronize=synchronize, analysis=analysis)
