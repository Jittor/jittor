"""Real NPU regression contracts; host collection/source checks grant no device credit."""
import gc
import os

import pytest
import torch
import jittor as jt

pytestmark = pytest.mark.skipif(
    os.environ.get("JITTOR_TEST_DEVICES") != "npu", reason="requires an actual ACL allocation")


@pytest.fixture
def stream_profile():
    assert jt.compiler.has_acl and jt.flags.use_cuda
    before = (jt.flags.async_execution, jt.flags.use_sfrl_allocator, jt.flags.use_nfef_allocator)
    with jt.flag_scope(async_execution=0, use_sfrl_allocator=1, use_nfef_allocator=0):
        yield
        torch.npu.synchronize()
    assert before == (jt.flags.async_execution, jt.flags.use_sfrl_allocator, jt.flags.use_nfef_allocator)


def test_owned_default_identity_and_actual_parameter_refusals(stream_profile):
    assert torch.npu.Stream is torch.npu.streams.Stream
    assert torch.npu.Event is torch.npu.streams.Event
    default = torch.npu.default_stream()
    assert default is torch.npu.default_stream() and default == torch.npu.current_stream()
    a, b = torch.npu.Stream(), torch.npu.Stream()
    assert len({a.npu_stream, b.npu_stream, default.npu_stream}) == 3
    assert len({a, b, default}) == 3
    with pytest.raises(RuntimeError, match="priority"):
        _ = a.priority
    for priority in (-1, 1, 42):
        with pytest.raises(NotImplementedError, match="priority"):
            torch.npu.Stream(priority=priority)
    for options in ({"blocking": True}, {"interprocess": True}):
        with pytest.raises(NotImplementedError):
            torch.npu.Event(**options)
    assert torch.npu.current_stream() == default
    assert torch.npu.set_stream(None) is None
    with torch.npu.stream(None):
        assert torch.npu.current_stream() == default


def test_lazy_submission_nested_exception_and_cross_device_restore(stream_profile):
    source = torch.npu.current_device()
    prior = torch.npu.current_stream(source)
    a, b = torch.npu.Stream(source), torch.npu.Stream(source)
    with torch.npu.stream(a):
        assert torch.npu.current_stream(source) == a
        with pytest.raises(LookupError, match="restore"):
            with torch.npu.stream(b):
                assert torch.npu.current_stream(source) == b
                raise LookupError("restore")
        assert torch.npu.current_stream(source) == a
    assert torch.npu.current_stream(source) == prior
    if torch.npu.device_count() < 2:
        pytest.skip("cross-device restoration requires two actually allocated visible NPUs")
    other = (source+1) % torch.npu.device_count()
    destination_prior = torch.npu.current_stream(other)
    foreign = torch.npu.Stream(other)
    with torch.npu.stream(foreign):
        assert torch.npu.current_device() == other and torch.npu.current_stream(other) == foreign
    assert torch.npu.current_device() == source
    assert torch.npu.current_stream(source) == prior
    assert torch.npu.current_stream(other) == destination_prior


def test_real_event_wait_producer_consumer_and_timing(stream_profile):
    a, b = torch.npu.Stream(), torch.npu.Stream()
    ready = torch.npu.Event()
    assert ready.device is None and ready.npu_event == 0
    assert ready.query() is True and ready.wait(b) is None
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    with torch.npu.stream(a):
        assert start.record() is None
        x = torch.tensor([[1., 2.], [3., 4.]], device="npu")
        y = x @ x
        assert ready.record() is None
        assert end.record() is None
    assert ready.device == a.device and ready.npu_event != 0
    with torch.npu.stream(b):
        assert b.wait_event(ready) is None
        result = y*3+1
        done = b.record_event()
        assert isinstance(done, torch.npu.Event)
        assert a.wait_stream(b) is None
    done.synchronize()
    assert result.cpu().tolist() == [[22., 31.], [46., 67.]]
    assert a.query() and b.query() and ready.query() and done.query()
    assert start.elapsed_time(end) >= 0


def test_record_stream_fences_at_final_view_owner_after_later_work(stream_profile):
    a, b = torch.npu.Stream(), torch.npu.Stream()
    with torch.npu.stream(a):
        storage = torch.arange(65536, device="npu", dtype=torch.float32)
        view = storage[1024:2048]
        ready = a.record_event()
    with torch.npu.stream(b):
        b.wait_event(ready)
        assert view.record_stream(b) is None
        # Deliberately AFTER registration, so a call-time completion event is
        # insufficient. The actual allocation must fence at last release.
        kept = view*2+3
    del storage, view
    gc.collect()
    with torch.npu.stream(a):
        pressure = [torch.zeros(65536, device="npu") for _ in range(8)]
    b.synchronize()
    assert kept.cpu().tolist() == [float(i*2+3) for i in range(1024, 2048)]
    del pressure, kept


def test_actual_per_device_pool_counters_and_driver_properties(stream_profile):
    original = torch.npu.current_device()
    for selected in range(min(torch.npu.device_count(), 2)):
        props = torch.npu.get_device_properties(selected)
        assert props.name and props.total_memory == torch.npu.mem_get_info(selected)[1] > 0
        assert torch.npu.current_device() == original
        values = {name: getattr(torch.npu, name)(selected) for name in (
            "memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved")}
        assert 0 <= values["memory_allocated"] <= values["memory_reserved"]
        assert values["max_memory_allocated"] >= values["memory_allocated"]
        assert values["max_memory_reserved"] >= values["memory_reserved"]
        stats = torch.npu.memory_stats(selected)
        assert all(isinstance(value, int) and value >= 0 for value in stats.values())
        assert "num_sync_all_streams" not in stats
        torch.npu.reset_peak_memory_stats(selected)


def test_async_one_is_rejected_without_changing_flag(stream_profile):
    with jt.flag_scope(async_execution=1):
        with pytest.raises(RuntimeError, match="async_execution=0"):
            torch.npu.Stream()
        assert jt.flags.async_execution == 1


def test_rerecord_after_wait_and_released_tokens(stream_profile):
    a, b = torch.npu.Stream(), torch.npu.Stream()
    ready = torch.npu.Event()
    for scale in (2., 3.):
        with torch.npu.stream(a):
            tensor = torch.arange(8, dtype=torch.float32, device="npu") * scale
            ready.record(a)
        with torch.npu.stream(b):
            b.wait_event(ready)
            result = tensor + 1
        b.synchronize()
        assert ready.query() and result.cpu().tolist() == [i * scale + 1 for i in range(8)]
    token = ready._token
    ready._finalizer()
    with pytest.raises(RuntimeError, match="released"):
        jt.core._public_event_info(token)

    transient = torch.npu.Stream()
    token = transient._token
    transient._finalizer()
    with pytest.raises(RuntimeError, match="released"):
        jt.core._public_stream_info(token)
    assert torch.npu.Stream()._token != token


def test_stream_owner_thread_rejection_keeps_parent_usable(stream_profile):
    from concurrent.futures import ThreadPoolExecutor

    stream = torch.npu.Stream()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="one calling thread"):
            pool.submit(jt.core._public_stream_info, stream._token).result(timeout=5)
    assert stream.query()


def test_worker_finalization_is_retired_by_owner(stream_profile):
    from concurrent.futures import ThreadPoolExecutor

    refs = [torch.npu.Stream()]
    refs.append(refs[0].record_event())
    stream_id, event_id = (value._token for value in refs)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(refs.clear).result(timeout=5)
        pool.submit(gc.collect).result(timeout=5)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="released"):
        jt.core._public_event_info(event_id)
    with pytest.raises(RuntimeError, match="released"):
        jt.core._public_stream_info(stream_id)
