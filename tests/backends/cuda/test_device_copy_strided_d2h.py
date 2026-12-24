"""Blocking CUDA readback of strided views into independent dense CPU storage."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def cuda_readback():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_convert_64_to_32=0):
        yield


def _check_copy(view, expected):
    view.sync()
    if expected.size:
        assert view.location() == "device"
        assert not view._storage_is_contiguous()
        strides = tuple(view._storage_strides())
        for n, actual, reference in zip(expected.shape, strides, expected.strides):
            if n > 1:
                assert actual * expected.itemsize == reference
    host = view.cpu().sync()
    assert tuple(host.shape) == expected.shape
    assert host.dtype == view.dtype
    assert host._storage_is_contiguous()
    if expected.size:
        assert host.location() == "cpu"
    # Compare float bit patterns directly, including signed zero and NaN payloads.
    if str(host.dtype) != expected.dtype.name:
        host = jt.reinterpret_view(host, expected.shape, expected.dtype.name)
    np.testing.assert_array_equal(host.numpy(), expected)


@pytest.mark.parametrize("dtype,storage", [
    ("float32", "int32"), ("float16", "int16"), ("bfloat16", "int16"),
    ("int64", "int64"), ("int32", "int32"), ("uint8", "uint8"), ("bool", "bool"),
])
def test_wide_rows_preserve_bits(dtype, storage):
    # Four 64 KiB rows separated by 448 KiB gaps, including the threshold.
    item = np.dtype(storage).itemsize
    k = 65536 // item
    shape = (4, 8 * k)
    bits = np.frombuffer(np.random.RandomState(19).bytes(4 * 8 * 65536), np.uint8).copy()
    if dtype == "bool":
        bits &= 1
    raw = bits.view(storage).reshape(shape)
    if dtype.startswith(("float", "bfloat")):
        # Explicitly exercise both signs of zero and a noncanonical NaN.
        raw[:, :3] = (0, np.iinfo(storage).min, np.iinfo(storage).max)
    x = jt.array(raw, dtype=storage)
    if dtype != storage:
        x = jt.reinterpret_view(x, shape, dtype)
    x.sync()
    assert str(x.dtype) == dtype
    for start in (0, 137):
        view = x[:, start:start + k]
        _check_copy(view, raw[:, start:start + k])
        assert view._storage_offset() == start


# The last two active axes in the middle-slice cases must collapse together
# to reach the block threshold. Use distinct row contents to expose reordering.
@pytest.mark.parametrize("shape,key,order", [
    pytest.param((2, 3, 131072), np.s_[:, :, :16384], None, id="3d"),
    pytest.param((3, 128, 1024), np.s_[:, 5:21, :], None, id="middle"),
    pytest.param((2, 3, 128, 1024), np.s_[:, :, 7:23, :], None, id="4d"),
    pytest.param((3, 128, 1, 1024), np.s_[:, 7:23, :, :], None, id="singleton"),
    pytest.param((7, 131072), np.s_[::2, :16384], None, id="step-two"),
    pytest.param((9, 131072), np.s_[1::3, 128:16512], None, id="step-offset"),
    pytest.param((2, 3, 131072), np.s_[:, :, :16384], (1, 0, 2), id="outer-transpose"),
    pytest.param((128, 256), np.s_[:, :], (1, 0), id="inner-transpose"),
    pytest.param((4, 131072), np.s_[:, :64], None, id="small-row"),
    pytest.param((4, 131072), np.s_[:, :-1], None, id="tight-gap"),
    pytest.param((4, 40960), np.s_[:, :16384], None, id="insufficient-savings"),
    pytest.param((4, 128), np.s_[:0, :], None, id="empty-rows"),
    pytest.param((4, 128), np.s_[:, :0], None, id="empty-cols"),
])
def test_strided_layouts(shape, key, order):
    data = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    x = jt.array(data).sync()
    if order is not None:
        x = x._storage_permute(order)
        data = data.transpose(order)
    _check_copy(x[key], data[key])


def test_broadcast_rows():
    data = np.arange(16384, dtype=np.int32).reshape(1, -1)
    x = jt.array(data).sync()
    _check_copy(x.expand(4, 16384), np.broadcast_to(data, (4, 16384)))


def test_broadcast_with_large_gaps():
    # Even though skipping the gaps would meet both byte thresholds, a
    # repeated outer coordinate must stay on the span-and-pack path.
    data = np.arange(3 * 524288, dtype=np.int32).reshape(3, 1, -1)
    x = jt.array(data).sync()
    view = x[:, :, :16384].expand(3, 2, 16384)
    _check_copy(view, np.broadcast_to(data[:, :, :16384], (3, 2, 16384)))


def test_nondefault_stream_producer():
    device = jt.current_device()
    previous = jt.core._cuda_user_stream_get_current(device)
    stream = jt.core._cuda_user_stream_create(device)
    try:
        jt.core._cuda_user_stream_set_current(device, stream)
        data = np.arange(4 * 131072, dtype=np.float32).reshape(4, -1)
        producer = jt.array(data) * 3 + 1
        # No producer sync or device-wide wait before inspecting the host copy.
        view = producer[:, 17:16401]
        host = view.cpu().sync(False, False)
        assert view.location() == "device" and not view._storage_is_contiguous()
        assert host.location() == "cpu"
        assert jt.core._cuda_user_stream_query(device, stream)
        np.testing.assert_array_equal(host.numpy(), data[:, 17:16401] * 3 + 1)
    finally:
        jt.core._cuda_user_stream_set_current(device, previous)
        jt.core._cuda_user_stream_destroy(device, stream)


def test_gradient_returns_to_source():
    data = np.arange(4 * 131072, dtype=np.float32).reshape(4, -1)
    x = jt.array(data).start_grad()
    key = np.s_[:, 128:16512]
    host = x[key].cpu()
    grad = jt.grad((host * host).sum(), x).sync()
    assert grad.location() == "device"
    assert grad.device_id == x.device_id
    expected = np.zeros_like(data)
    expected[key] = 2 * data[key]
    np.testing.assert_array_equal(grad.numpy(), expected)


def test_host_storage_survives_device_write():
    data = np.arange(4 * 131072, dtype=np.float32).reshape(4, -1)
    x = jt.array(data).sync()
    view = x[:, :16384].sync()
    host = view.cpu().sync()
    assert host.location() == "cpu"
    assert host._storage_address != view._storage_address
    x._write_inplace(np.zeros_like(data))
    np.testing.assert_array_equal(x.numpy(), np.zeros_like(data))
    np.testing.assert_array_equal(host.numpy(), data[:, :16384])
