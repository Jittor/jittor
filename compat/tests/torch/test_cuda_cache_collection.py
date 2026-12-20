"""Native cache collection on real CUDA pools, including fetch staging."""

import numpy as np
import pytest

import jittor as jt
import torch

from _helpers.capability import require_accelerator
from _helpers.child_process import run_python_child


ELEMENTS = 8 * 1024 * 1024
NBYTES = ELEMENTS * 4


@pytest.fixture
def cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        yield


def _reserved(device):
    return jt.core.device_memory_reserved(device)


def _used(device):
    return jt.core.device_memory_used(device)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["all", "devices", "owner"])
def test_fetch_staging_collection(cuda, mode):
    # Fetch stages on the copy stream of device 0, even for a remote source.
    owner = 0
    source = 1 if torch.cuda.device_count() > 1 else owner
    with torch.cuda.device(source):
        live = torch.ones(ELEMENTS, dtype=torch.float32, device=f"cuda:{source}")
        live.sync()
        jt.sync_all(True)
        jt.gc()
        pools = (-1, owner)
        baseline = [_reserved(d) for d in pools]
        used = [_used(d) for d in pools]

        # The source is already materialized. Only fetch needs another pair
        # of full-size segments. Copy out before the callback loses its lease.
        results = []
        jt.fetch(live, lambda array: results.append(array.copy()))
        jt.sync_all(True)
        assert len(results) == 1
        staged = [_reserved(d) for d in pools]
        assert [_used(d) for d in pools] == used
        for before, after in zip(baseline, staged):
            assert after - before >= NBYTES

        if mode == "all":
            jt.gc()
        elif mode == "devices":
            jt.core._empty_device_cache()
        else:
            if source != owner:
                jt.core.gc_device_cache(source)
                assert [_reserved(d) for d in pools] == staged
            jt.core.gc_device_cache(owner)

        assert _reserved(owner) == baseline[1]
        assert _reserved(-1) == (baseline[0] if mode == "all" else staged[0])
        assert [_used(d) for d in pools] == used
        assert live.location() == "device" and live.device_id == source
        np.testing.assert_array_equal(results[0], 1.)
        np.testing.assert_array_equal(live.detach().numpy(), results[0])


@pytest.mark.cuda
@pytest.mark.parametrize("target", [0, 1])
def test_collection_uses_physical_device(cuda, target):
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    other = 1 - target
    live = [torch.tensor([d + 1., d + 3.], device=f"cuda:{d}") for d in (0, 1)]
    for tensor in live:
        tensor.sync()
    jt.sync_all(True)
    jt.gc()
    for d in (0, 1):
        block = torch.ones(ELEMENTS, dtype=torch.float32, device=f"cuda:{d}")
        block.sync()
        del block
    jt.sync_all(True)
    with torch.cuda.device(other):
        before = [_reserved(d) for d in (0, 1)]
        for d in (0, 1):
            assert before[d] - _used(d) >= NBYTES
        assert jt.current_device() == other
        jt.core.gc_device_cache(target)
        assert jt.current_device() == other
        assert before[target] - _reserved(target) >= NBYTES
        assert _reserved(other) == before[other]
    for d, tensor in enumerate(live):
        assert tensor.location() == "device" and tensor.device_id == d
        np.testing.assert_array_equal(tensor.detach().numpy(), [d + 1., d + 3.])


@pytest.mark.cuda
def test_invalid_devices_leave_cuda_context_uninitialized(cuda):
    result = run_python_child(["-c", """
import ctypes
import jittor as jt
driver = ctypes.CDLL("libcuda.so.1")
ctx = ctypes.c_void_p()
count = jt.get_device_count()
assert count > 0
for device in (-1, count):
    try:
        jt.core.gc_device_cache(device)
    except jt.JittorError as error:
        assert "Invalid accelerator device" in str(error), error
    else:
        raise AssertionError(device)
    assert driver.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and not ctx.value
"""])
    assert result.returncode == 0, result.stderr


def test_no_accelerator_rejects_device_collection():
    if torch.cuda.device_count():
        pytest.skip("requires a CPU-only build or no visible CUDA devices")
    with pytest.raises(jt.JittorError, match="No accelerator device"):
        jt.core.gc_device_cache(0)


@pytest.mark.cuda
def test_graph_replay_survives_collection(cuda):
    x = torch.tensor([2., 3.], device="cuda")
    x.sync()
    output = x.square() + 1
    handle = 0
    try:
        with jt.flag_scope(keep_graph=1):
            jt.sync([output], True, False)
            assert jt.core.graph_capture_begin()
            try:
                jt.sync([output], False, False)
            finally:
                handle = jt.core.graph_capture_end()
        assert handle
        address = output._mem_ptr_now
        for values in ([3., 5.], [-4., 7.]):
            x._write_inplace(np.array(values, dtype=np.float32))
            jt.core.graph_launch(handle)
            jt.core.graph_wait()
            assert output._mem_ptr_now == address
            # Read the recorded bytes without re-running the kept producer.
            actual = torch.empty_like(output)
            actual.sync(True, False)
            actual._copy_into(output, False)
            np.testing.assert_array_equal(actual.numpy(), np.square(values) + 1)
            jt.core.gc_device_cache(x.device_id)
            jt.core._empty_device_cache()
            jt.gc()
    finally:
        if handle:
            jt.core.graph_release(handle)
        output._release_kept()
