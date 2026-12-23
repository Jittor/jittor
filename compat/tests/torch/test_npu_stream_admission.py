"""Preflight and Python ownership only. No accelerator claim."""

import os
from types import SimpleNamespace

import pytest

from jittor.compat.torch.installers import npu_streams as streams


def _unexpected(*args):
    pytest.fail("Native device discovery or allocation preceded stream admission")


@pytest.mark.parametrize("reason", ["async", "fork"])
@pytest.mark.parametrize("operation", ["create", "event", "current", "default", "context"])
def test_preflight_precedes_native_calls(monkeypatch, operation, reason):
    pid = os.getpid()
    stream = object.__new__(streams.Stream)
    stream._pid, stream._device = pid, 0
    context = streams.StreamContext(stream)
    core = SimpleNamespace(_public_event_create=_unexpected, _public_stream_create=_unexpected,
                           _public_stream_current=_unexpected, _public_stream_default=_unexpected)
    flags = SimpleNamespace(async_execution=int(reason == "async"))
    monkeypatch.setattr(streams, "jt", SimpleNamespace(flags=flags, core=core))
    monkeypatch.setattr(streams, "_index", _unexpected)
    monkeypatch.setattr(streams, "current_device", _unexpected, raising=False)
    if reason == "fork":
        monkeypatch.setattr(streams, "_import_pid", pid + 1)
    call = {"create": streams.Stream, "event": streams.Event, "current": streams.current_stream,
            "default": streams.default_stream, "context": context.__enter__}[operation]
    with pytest.raises(RuntimeError, match="fork" if reason == "fork" else "async_execution=0"):
        call()
    assert context._stack == []


@pytest.mark.parametrize("resource", ["event", "stream"])
def test_failed_finalizer_registration_releases_the_retained_token(monkeypatch, resource):
    log = []

    def fail(*args):
        raise MemoryError("controlled failure")

    core = SimpleNamespace(_public_event_create=lambda timing: 17,
                           _public_stream_info=lambda token: (0, 1, 1))
    setattr(core, "_public_" + resource + "_retain", lambda t: log.append(("retain", t)))
    setattr(core, "_public_" + resource + "_release", lambda t: log.append(("release", t)))
    monkeypatch.setattr(streams, "jt", SimpleNamespace(core=core, flags=SimpleNamespace(async_execution=0)))
    monkeypatch.setattr(streams, "weakref", SimpleNamespace(finalize=fail))
    with pytest.raises(MemoryError, match="controlled failure"):
        if resource == "event":
            streams.Event()
        else:
            streams.Stream._from_token(17)
    assert log == [("retain", 17), ("release", 17)]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fork_rejects_new_resources_without_driver_calls():
    import signal

    child = os.fork()
    if child == 0:
        signal.alarm(5)
        try:
            for constructor in (streams.Stream, streams.Event, streams.default_stream, streams.current_stream):
                try:
                    constructor()
                except RuntimeError as error:
                    if "fork" not in str(error):
                        os._exit(2)
                else:
                    os._exit(3)
        except BaseException:
            os._exit(4)
        os._exit(0)
    _, status = os.waitpid(child, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
