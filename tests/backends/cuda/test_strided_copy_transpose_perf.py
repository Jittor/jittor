"""Native CUDA dense-to-strided writes must preserve every storage bit."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def cuda_scope():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_graph_replay=0), jt.no_grad():
        yield


def _typed_view(storage, shape, dtype):
    if dtype in ("complex64", "complex128"):
        component = "float32" if dtype == "complex64" else "float64"
        storage = jt.reinterpret_view(storage, (*shape, 2), component)
    return jt.reinterpret_view(storage, shape, dtype).sync()


def _check_copy(shape, strides, dtype, offset=0, unaligned=False):
    width = 2 if dtype == "bfloat16" else np.dtype(dtype).itemsize
    bits = np.random.default_rng(42).integers(256, size=(*shape, width), dtype=np.uint8)
    # Include signed zero, subnormals, infinities and NaNs with payloads
    # in both half formats and in single/double (also complex components).
    special = np.array([
        0x8000, 1, 0x7c00, 0xfc00, 0x7e45, 0x7f80, 0xff80, 0x7fc5,
        0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc12345,
        0x8000000000000000, 1, 0x7ff0000000000000, 0xfff0000000000000,
        0x7ff8123456789abc,
    ], dtype=np.uint64).view(np.uint8)
    if bits.size >= special.size:
        bits.flat[:special.size] = special
    if dtype == "bool":
        bits &= 1
    src = _typed_view(jt.array(bits.ravel()).cuda(), shape, dtype)
    count = offset + 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    expected = np.full(count * width + int(unaligned), 0xa5, dtype=np.uint8)
    storage = jt.array(expected.copy()).cuda().sync()
    base = storage
    if unaligned:
        # Import an external byte span with a fresh storage origin. A
        # regular view's offset is measured in whole elements.
        base = jt.from_dlpack(storage._strided_view((count * width,), (1,), 1).dlpack())
        assert base.device_ptr_ready % width == 1
    typed = _typed_view(base, (count,), dtype)
    dst = typed._strided_view(shape, strides, offset).sync()
    assert src.location() == dst.location() == "device"
    dst._copy_into(src, False)
    view = np.ndarray((*shape, width), np.uint8, buffer=expected,
                      offset=offset * width + int(unaligned),
                      strides=(*(s * width for s in strides), 1))
    view[...] = bits
    np.testing.assert_array_equal(storage.numpy(), expected)


@pytest.mark.parametrize("dtype", [
    "bool", "uint8", "float16", "bfloat16", "int16", "float32", "int32",
    "float64", "int64", "complex64", "complex128",
])
def test_transpose_bits_and_padding(dtype):
    _check_copy((257, 769), (1, 264), dtype, offset=3)


@pytest.mark.parametrize("shape", [
    (1, 1), (1, 100), (100, 1), (31, 33), (33, 31), (257, 769),
    (8191, 8193), (4096, 11008), (4, 257, 769), (64, 128, 256),
    (65535 * 32 + 1, 8),  # grid.y would overflow
    (65536, 8, 9),  # two iterations for the first grid.z block
])
def test_transpose_edges(shape):
    rows, cols = shape[-2:]
    strides = (1, rows) if len(shape) == 2 else (rows * cols, 1, rows)
    _check_copy(shape, strides, "float16")


def test_coalesced_batch_axes():
    _check_copy((2, 3, 37, 65), (3 * 37 * 65, 37 * 65, 1, 37), "int64")


def test_interleaved_batches():
    _check_copy((4, 37, 65), (40, 1, 160), "float32", offset=1)


def test_unaligned_external_storage():
    _check_copy((37, 65), (1, 37), "float32", unaligned=True)


@pytest.mark.parametrize("strides", [(131, 2), (71, 1)])
def test_non_transpose(strides):
    _check_copy((37, 65), strides, "float32", offset=1)


def test_transpose_user_stream():
    rows, cols = 1025, 2049
    data = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    source = jt.array(data).cuda()
    staging = jt.zeros_like(source)
    base = jt.empty((cols, rows), dtype="int32")
    dst = base._strided_view((rows, cols), (1, rows), 0)
    result = jt.empty((cols, rows), dtype="int32")
    jt.sync([source, staging, base, dst, result], True)
    device = jt.current_device()
    previous = jt.core._cuda_user_stream_get_current(device)
    stream = jt.core._cuda_user_stream_create(device)
    try:
        jt.core._cuda_user_stream_set_current(device, stream)
        staging._copy_into(source, False)
        dst._copy_into(staging, False)
        result._copy_into(base, False)
        jt.core._cuda_user_stream_synchronize(device, stream)
    finally:
        jt.core._cuda_user_stream_set_current(device, previous)
        jt.core._cuda_user_stream_destroy(device, stream)
    np.testing.assert_array_equal(result.numpy(), data.T)
