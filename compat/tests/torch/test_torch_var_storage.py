"""Torch frontend contracts for physical storage and independent mutation versions."""
import jittor as jt
import numpy as np
import pytest
import torch
from torch.utils.dlpack import from_dlpack, to_dlpack


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error",
                       eager_storage_views=1, transpose_storage_view=1, auto_graph_replay=0,
                       async_execution=0, reuse_dying_inputs=0):
        yield request.param


def _stats():
    return tuple(jt.core._var_storage_stats())


def _drain_storage():
    jt.sync_all(True)
    jt.clean()
    jt.sync_all(True)


def _root(device):
    # Use an operator output so allocator flag tests exercise the selected pool.
    x = torch.tensor(np.arange(512, dtype=np.float32), device=device)
    result = (x + 1).sync()
    assert result.device.type == device
    assert result.location() == ("device" if device == "cuda" else "cpu")
    return result


def _window(x, offset):
    kind = offset % 5
    if kind == 0:
        return x.narrow(0, offset, 16)
    if kind == 1:
        return x[offset:offset + 16]
    if kind == 2:
        return x[offset:offset + 16].view(4, 4)
    if kind == 3:
        return x.narrow(0, offset, 16).view(4, 4).transpose(0, 1)
    return x.as_strided((4, 4), (4, 1), offset)


@pytest.mark.parametrize("count", [64, 128])
def test_fanout_one_promotion_and_no_live_leak(device, count):
    _drain_storage()
    live = _stats()[1]
    x = _root(device)
    pointer = x.data_ptr()
    promotions, active, releases = _stats()
    views = [_window(x, i).sync() for i in range(count)]
    for i, view in enumerate(views):
        assert view.storage().data_ptr() == pointer
        assert view.storage_offset() == i
        assert view.data_ptr() == pointer + i * 4
        assert view.storage().nbytes() == 512 * 4
    assert _stats() == (promotions + 1, active + 1, releases)
    with torch.no_grad():
        views[0].add_(100)
    expected = np.arange(512, dtype=np.float32) + 1
    expected[:16] += 100
    del x
    for i, view in enumerate(views):
        window = expected[i:i + 16]
        if i % 5 in (2, 3, 4):
            window = window.reshape(4, 4)
        if i % 5 == 3:
            window = window.T
        np.testing.assert_array_equal(view.cpu().numpy(), window)
    del view, views
    _drain_storage()
    assert _stats()[1] == live


def _check_versions(x):
    view = x.narrow(0, 4, 8).sync()
    detached, data = view.detach().sync(), view.data.sync()
    assert view.data_ptr() == detached.data_ptr() == data.data_ptr()
    version, independent = x._version, data._version
    assert detached._version == view._version == version
    detached.add_(2)
    assert x._version == detached._version == view._version == version + 1
    assert data._version == independent
    data.add_(3)
    assert data._version == independent + 1
    assert x._version == detached._version == view._version == version + 1
    return view, detached, data


def test_detach_data_versions_across_device_copies(device):
    x = _root(device)
    aliases = _check_versions(x)
    expected = np.arange(512, dtype=np.float32) + 1
    expected[4:12] += 5
    if torch.cuda.is_available():
        copied = (x.cpu() if device == "cuda" else x.cuda()).sync()
        assert copied.device.type != device
        original_version = x._version
        _check_versions(copied)
        assert x._version == original_version
        roundtrip = copied.cuda() if device == "cuda" else copied.cpu()
        assert roundtrip.device.type == device
        changed = expected.copy()
        changed[4:12] += 5
        np.testing.assert_array_equal(roundtrip.cpu().numpy(), changed)
    for alias in aliases:
        np.testing.assert_array_equal(alias.cpu().numpy(), expected[4:12])
    np.testing.assert_array_equal(x.cpu().numpy(), expected)


def test_as_strided_cannot_extend_materialized_storage(device):
    x = _root(device)
    original = x.storage()
    assert (original.size(), original.nbytes()) == (512, 2048)
    middle = x.narrow(0, 32, 8).sync()
    # The last four elements are reachable through the full backing allocation.
    tail = middle.as_strided((4,), (1,), 508).sync()
    assert tail.storage().data_ptr() == original.data_ptr()
    assert tail.storage_offset() == 508
    for source in (x, middle):
        with pytest.raises((ValueError, RuntimeError), match="too large|bounds|storage"):
            source.as_strided((4,), (1,), 509).sync()
        assert (x.storage().size(), x.storage().nbytes()) == (512, 2048)
        assert source.storage().nbytes() == original.nbytes()
    np.testing.assert_array_equal(tail.cpu().numpy(), np.arange(509, 513))


@pytest.mark.parametrize("sfrl", [1, 0])
def test_dlpack_window_survives_device_copy_and_owner_release(device, sfrl):
    with jt.flag_scope(use_sfrl_allocator=sfrl):
        x = _root(device)
        window = x.narrow(0, 8, 256).sync()
        pointer = window.data_ptr()
        capsule = to_dlpack(window)
        if torch.cuda.is_available():
            other = (x.cpu() if device == "cuda" else x.cuda()).sync()
            assert other.device.type != device
            other.add_(1000).sync()
            del other
        del x, window
        _drain_storage()
        pressure = [(_root(device) * -1).sync() for _ in range(3)]
        result = from_dlpack(capsule)
        assert result.device.type == device and result.data_ptr() == pointer
        np.testing.assert_array_equal(result.cpu().numpy(), np.arange(9, 265))
        del pressure
