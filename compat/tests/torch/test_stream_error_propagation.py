"""Stream and event operations must report execution failures to their caller."""

from unittest.mock import patch

import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator
from jittor.compat.torch.installers.cuda import api


@pytest.fixture
def cuda_stream():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1):
        stream = torch.cuda.Stream()
        assert stream.cuda_stream
        yield stream


@pytest.fixture
def host_stream(monkeypatch):
    # Exercise the host fallback even when the build also supports CUDA.
    monkeypatch.setattr(api, "_has_native_cuda_device", lambda index: False)
    with jt.flag_scope(use_cuda=0):
        yield torch.cuda.Stream()


def test_lazy_flush_checks_for_pending_work():
    with patch.object(jt, "sync_all", side_effect=RuntimeError("lazy execution")) as sync:
        with patch.object(api, "_HAS_PENDING_GRAPH", return_value=False):
            api._flush_lazy_ops_async()
            sync.assert_not_called()
        with patch.object(api, "_HAS_PENDING_GRAPH", return_value=True):
            with pytest.raises(RuntimeError, match="lazy execution"):
                api._flush_lazy_ops_async()
        sync.assert_called_once_with(False)


@pytest.mark.parametrize("operation", ["synchronize", "query", "wait_stream", "wait_event"])
def test_stream_propagates_lazy_failure(cuda_stream, operation):
    other = torch.cuda.Stream()
    event = other.record_event()
    args = {"wait_stream": (other,), "wait_event": (event,)}.get(operation, ())
    with patch.object(api, "_HAS_PENDING_GRAPH", return_value=True), \
            patch.object(jt, "sync_all", side_effect=RuntimeError("lazy execution")) as sync:
        with pytest.raises(RuntimeError, match="lazy execution"):
            getattr(cuda_stream, operation)(*args)
        sync.assert_called_once_with(False)


def test_stream_context_restores_previous_stream_on_flush_failure(cuda_stream):
    previous = torch.cuda.current_stream()
    index = torch.cuda.current_device()
    before = jt.core._cuda_user_stream_get_current(index)
    with patch.object(api, "_HAS_PENDING_GRAPH", return_value=False) as pending, \
            patch.object(jt, "sync_all", side_effect=RuntimeError("exit flush")):
        with pytest.raises(RuntimeError, match="exit flush"):
            with torch.cuda.stream(cuda_stream):
                pending.return_value = True
    assert torch.cuda.current_stream() is previous
    assert jt.core._cuda_user_stream_get_current(index) == before


def _check_failed_record(stream):
    event = torch.cuda.Event(enable_timing=True)
    with pytest.raises(RuntimeError, match="record failed"):
        event.record(stream)
    assert not event._recorded
    assert event._time is None
    with pytest.raises(RuntimeError, match="both events to have been recorded"):
        event.elapsed_time(event)


def test_native_record_propagates_lazy_failure(cuda_stream):
    with patch.object(api, "_HAS_PENDING_GRAPH", return_value=True), \
            patch.object(jt, "sync_all", side_effect=RuntimeError("record failed")) as sync:
        _check_failed_record(cuda_stream)
        sync.assert_called_once_with(False)


def test_native_record_propagates_driver_failure(cuda_stream):
    with patch.object(jt.core, "_cuda_user_event_record", side_effect=RuntimeError("record failed")):
        _check_failed_record(cuda_stream)


def test_host_record_propagates_failure(host_stream):
    with patch.object(jt, "sync_all", side_effect=RuntimeError("record failed")) as sync:
        _check_failed_record(host_stream)
        sync.assert_called_once_with(True)


def test_failed_host_rerecord_preserves_timestamp(host_stream):
    event = host_stream.record_event(torch.cuda.Event(enable_timing=True))
    timestamp = event._time
    with patch.object(jt, "sync_all", side_effect=RuntimeError("record failed")):
        with pytest.raises(RuntimeError, match="record failed"):
            event.record(host_stream)
    assert event._recorded and event._time == timestamp


def test_host_event_synchronize_propagates_failure(host_stream):
    event = host_stream.record_event()
    with patch.object(jt, "sync_all", side_effect=RuntimeError("host sync")) as sync:
        with pytest.raises(RuntimeError, match="host sync"):
            event.synchronize()
        sync.assert_called_once_with(True)


def test_native_event_synchronize_propagates_failure(cuda_stream):
    event = cuda_stream.record_event()
    with patch.object(jt.core, "_cuda_user_event_synchronize", side_effect=RuntimeError("native sync")):
        with pytest.raises(RuntimeError, match="native sync"):
            event.synchronize()


@pytest.mark.parametrize("backend", ["host_stream", "cuda_stream"])
def test_stream_event_lifecycle(request, backend):
    stream = request.getfixturevalue(backend)
    start = stream.record_event(torch.cuda.Event(enable_timing=True))
    end = stream.record_event(torch.cuda.Event(enable_timing=True))
    assert bool(end.cuda_event) == (backend == "cuda_stream")
    end.synchronize()
    stream.synchronize()
    assert stream.query() and start.query() and end.query()
    assert start.elapsed_time(end) >= 0
    start.__del__()
    end.__del__()
    stream.__del__()
    assert start.cuda_event == end.cuda_event == stream.cuda_stream == 0


def test_finalizers_absorb_destroy_failures(host_stream):
    event = host_stream.record_event()
    # Give the host objects synthetic handles only while destruction is mocked.
    with patch.object(jt.core, "_cuda_user_event_destroy", create=True,
                      side_effect=RuntimeError("event cleanup")) as destroy_event, \
            patch.object(jt.core, "_cuda_user_stream_destroy", create=True,
                         side_effect=RuntimeError("stream cleanup")) as destroy_stream:
        event._handle = 1
        host_stream.cuda_stream = 2
        host_stream._owned = True
        event.__del__()
        host_stream.__del__()
        assert event.cuda_event == host_stream.cuda_stream == 0
        destroy_event.assert_called_once()
        destroy_stream.assert_called_once()
