import math

import numpy as np
import pytest

from _helpers.capability import require_accelerator
import jittor as jt


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def cuda_views():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, backend_fallback="error"), jt.no_grad():
        yield


@pytest.mark.parametrize("dtype, raw_dtype", [
    ("float16", np.uint16), ("bfloat16", np.uint16), ("float32", np.uint32),
])
@pytest.mark.parametrize("shape, offset", [
    ((4, 1, 4096, 32), 0),
    ((4, 2, 4096, 32), 0),
    ((8, 2, 4096, 32), 0),
    ((4, 2, 4096, 64), 0),
    ((4, 4, 4096, 32), 0),
    # Cross 32 packed vectors per group at 4 (FP32) or 8 (FP16/BF16) rows.
    ((2, 3, 257, 32), 0),
    ((2, 5, 257, 32), 0),
    ((2, 7, 257, 32), 0),
    ((2, 8, 257, 32), 0),
    ((2, 9, 257, 32), 0),
    ((8, 4, 4096, 64), 0),
    ((8, 16, 2048, 128), 0),
    ((2, 3, 257, 32), 1),
])
def test_middle_swap_bits(dtype, raw_dtype, shape, offset):
    # Preserve arbitrary payloads (including NaNs) through both 16-bit formats.
    bits = np.random.default_rng(42).integers(
        0, 1 << (8 * np.dtype(raw_dtype).itemsize), math.prod(shape) + offset, dtype=raw_dtype)
    base = jt.reinterpret_view(jt.array(bits, dtype=bits.dtype.name), bits.shape, dtype)
    x = base[offset:].reshape(shape)
    assert x._storage_offset() == offset
    view = x.transpose(0, 2, 1, 3)
    if shape[1] > 1:
        assert not view._storage_is_contiguous()
    result = view.contiguous().sync()
    assert result.location() == "device" and result._storage_is_contiguous()
    assert result.dtype == dtype
    actual = jt.reinterpret_view(result, result.shape, bits.dtype.name).numpy()
    np.testing.assert_array_equal(actual, bits[offset:].reshape(shape).swapaxes(1, 2))


def check_write_back(sizes):
    rng = np.random.default_rng(27)
    expected = [rng.integers(0, 256, size, dtype=np.uint8) for size in sizes]
    src = [jt.array(a) for a in expected]
    dst = [jt.zeros(size, dtype="uint8") for size in sizes]
    jt.sync(dst + src)
    outputs = jt.ops.write_back(dst, src)
    jt.sync(outputs)
    assert len(outputs) == len(sizes)
    for result, target, data in zip(outputs, dst, expected):
        assert result.location() == "device"
        assert result._storage_address == target._storage_address
        np.testing.assert_array_equal(target.numpy(), data)


@pytest.mark.parametrize("count", [1, 32, 64, 120])
@pytest.mark.parametrize("size", [17, 1023, 1024, 4096, 8192, 32768])
def test_write_back_uniform(count, size):
    check_write_back([size] * count)


@pytest.mark.parametrize("sizes", [
    [17, 1023, 1024, 4096, 31] * 30,
    [17, 4096, 4097, 8192, 32768] * 24,
    [17, 5 * 1024 * 1024, 1023],
], ids=["multiple-flushes", "mixed", "grid-stride"])
def test_write_back_variable(sizes):
    check_write_back(sizes)


def test_write_back_unaligned_and_skipped_entries():
    data = np.arange(1029, dtype=np.uint8)
    src = jt.array(data).sync()
    dst = jt.zeros(1031, dtype="uint8").sync()
    empty = jt.empty(0, dtype="uint8")
    same = jt.array(data).sync()
    targets = [dst[3:1026], empty, same, dst[1027:]]
    values = [src[1:1024], empty, same, src[-4:]]
    assert targets[0]._storage_offset() == 3 and values[0]._storage_offset() == 1
    jt.sync(jt.ops.write_back(targets, values))
    expected = np.zeros(1031, dtype=np.uint8)
    expected[3:1026] = data[1:1024]
    expected[1027:] = data[-4:]
    np.testing.assert_array_equal(dst.numpy(), expected)
    np.testing.assert_array_equal(same.numpy(), data)


@pytest.mark.parametrize("start, source", [(3, 0), (0, 3)])
def test_write_back_overlapping_views(start, source):
    data = np.arange(4100, dtype=np.uint8)
    base = jt.array(data).sync()
    dst = base[start:start + 4097]
    src = base[source:source + 4097]
    expected = data.copy()
    expected[start:start + 4097] = data[source:source + 4097]
    jt.ops.write_back([dst], [src])[0].sync()
    np.testing.assert_array_equal(base.numpy(), expected)
