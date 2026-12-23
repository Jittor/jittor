"""Public NPU stream objects over native Core ACL resource owners.

Phase one requires async_execution=0 and the sharing SFRL allocator. Core
enforces those conditions without changing flags. No CUDA logical stream is
used, and a native pointer is an observation rather than an input capability.
"""
import os
import weakref
from operator import index

import jittor as jt

from ..types import device as TorchDevice
from .npu import _index

_streams = weakref.WeakValueDictionary()
_import_pid = os.getpid()


def _admission():
    # Refuse before _index performs native device discovery. Core repeats the
    # authoritative checks, including allocator and owner-thread conditions.
    if os.getpid() != _import_pid:
        raise RuntimeError("NPU stream state cannot be inherited across fork")
    if jt.flags.async_execution != 0:
        raise RuntimeError("Public NPU streams currently require async_execution=0")


def _release(function, pid, token):
    # A fork cannot inherit ownership of a parent's ACL resource. In the
    # originating process the actual Core owner handles every release/error.
    if os.getpid() == pid:
        function(token)


def _retain(owner, retain, release):
    """Pair one token exposure with one PID-bound finalizer, including rollback."""
    retain(owner._token)
    try:
        return weakref.finalize(owner, _release, release, owner._pid, owner._token)
    except BaseException:
        release(owner._token)
        raise


def _stream(value):
    if not isinstance(value, Stream):
        raise TypeError("Expected a torch.npu.Stream")
    value._check_process()
    return value


class Stream:
    """Owned native ACL stream; priority zero is the admitted first subset."""

    def __init__(self, device=None, priority=0):
        if isinstance(priority, bool) or index(priority) != 0:
            raise NotImplementedError("NPU streams currently support priority=0 only")
        _admission()
        self._bind(int(jt.core._public_stream_create(_index(device))))

    def _bind(self, token):
        device, handle, owned = jt.core._public_stream_info(token)
        self._pid = os.getpid()
        self._token, self._device, self._handle = token, int(device), int(handle)
        self._owned = bool(owned)
        self._finalizer = _retain(self, jt.core._public_stream_retain, jt.core._public_stream_release)
        try:
            _streams[(self._pid, token)] = self
        except BaseException:
            self._finalizer()
            raise

    @classmethod
    def _from_token(cls, token):
        key = (os.getpid(), int(token))
        previous = _streams.get(key)
        if previous is not None:
            return previous
        result = object.__new__(cls)
        result._bind(int(token))
        return result

    def _check_process(self):
        if self._pid != os.getpid():
            raise RuntimeError("NPU stream handles cannot be inherited across fork")

    @property
    def device(self):
        self._check_process()
        return TorchDevice("npu", self._device)

    @property
    def npu_stream(self):
        self._check_process()
        return self._handle

    @property
    def priority(self):
        # Genuine Native15460 reports RuntimeError for this getter. A zero
        # constructor priority does not justify fabricating a readable value.
        raise RuntimeError("NPU stream priority getter is unsupported")

    def query(self):
        self._check_process()
        return bool(jt.core._public_stream_query(self._token))

    def synchronize(self):
        self._check_process()
        jt.core._public_stream_synchronize(self._token)

    def wait_event(self, event):
        if not isinstance(event, Event):
            raise TypeError("wait_event expects a torch.npu.Event")
        event.wait(self)

    def wait_stream(self, stream):
        self.wait_event(_stream(stream).record_event())

    def record_event(self, event=None):
        if event is None:
            event = Event()
        if not isinstance(event, Event):
            raise TypeError("record_event expects a torch.npu.Event")
        event.record(self)
        return event

    def __eq__(self, other):
        if not isinstance(other, Stream):
            return NotImplemented
        return (self._pid, self._device, self._handle) == (other._pid, other._device, other._handle)

    def __hash__(self):
        return hash((self._pid, self._device, self._handle))

    def __repr__(self):
        return "<NPU Stream device=npu:{} native=0x{:x}>".format(self._device, self._handle)


class Event:
    """Device-lazy owned ACL event, with actual native query and timing."""

    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        if blocking or interprocess:
            raise NotImplementedError("NPU events currently require blocking=False and interprocess=False")
        _admission()
        self._pid = os.getpid()
        self._token = int(jt.core._public_event_create(bool(enable_timing)))
        self._finalizer = _retain(self, jt.core._public_event_retain, jt.core._public_event_release)

    def _check_process(self):
        if self._pid != os.getpid():
            raise RuntimeError("NPU event handles cannot be inherited across fork")

    @property
    def device(self):
        self._check_process()
        device, _ = jt.core._public_event_info(self._token)
        return None if device < 0 else TorchDevice("npu", int(device))

    @property
    def npu_event(self):
        self._check_process()
        _, handle = jt.core._public_event_info(self._token)
        return int(handle)

    def record(self, stream=None):
        self._check_process()
        stream = current_stream() if stream is None else _stream(stream)
        jt.core._public_event_record(self._token, stream._token)

    def wait(self, stream=None):
        self._check_process()
        stream = current_stream() if stream is None else _stream(stream)
        jt.core._public_event_wait(self._token, stream._token)

    def query(self):
        self._check_process()
        return bool(jt.core._public_event_query(self._token))

    def synchronize(self):
        self._check_process()
        jt.core._public_event_synchronize(self._token)

    def elapsed_time(self, end_event):
        self._check_process()
        if not isinstance(end_event, Event):
            raise TypeError("elapsed_time expects a torch.npu.Event")
        end_event._check_process()
        return float(jt.core._public_event_elapsed(self._token, end_event._token))

    def ipc_handle(self):
        raise NotImplementedError("Interprocess NPU events are not supported")


def current_stream(device=None):
    _admission()
    return Stream._from_token(jt.core._public_stream_current(_index(device)))


def default_stream(device=None):
    _admission()
    return Stream._from_token(jt.core._public_stream_default(_index(device)))


def set_stream(stream):
    if stream is not None:
        jt.core._public_stream_select(_stream(stream)._token)


class StreamContext:
    """Restore both devices' real selections on normal and exceptional exit."""

    def __init__(self, stream):
        self.stream = None if stream is None else _stream(stream)
        self._stack = []

    def __enter__(self):
        if self.stream is None:
            return
        source = current_stream()
        destination = current_stream(self.stream._device)
        self._stack.append((source, destination))
        try:
            set_stream(self.stream)
        except BaseException:
            self._stack.pop()
            try:
                if source._device != destination._device:
                    set_stream(destination)
            finally:
                set_stream(source)
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stream is None:
            return False
        source, destination = self._stack.pop()
        try:
            if source._device != destination._device:
                set_stream(destination)
        finally:
            set_stream(source)
        return False


def stream(stream):
    return StreamContext(stream)


PUBLIC = ("Stream", "Event", "StreamContext", "current_stream", "default_stream", "set_stream", "stream")
