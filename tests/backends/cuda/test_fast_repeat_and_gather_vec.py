# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Bit copies, row boundaries and device faults in contiguous CUDA indexing."""
import textwrap

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script


DTYPES = ("bool", "int8", "float16", "bfloat16", "float32", "float64")


@pytest.fixture(autouse=True)
def cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, auto_flush_ops=0):
        yield


def _input(shape, dtype, offset):
    # Keep values exactly representable even in BF16.
    a = (np.arange(np.prod(shape) + offset) % 127 - 63).astype(np.float32)
    if dtype == "bool":
        a = a > 0
    base = jt.array(a).cast(dtype).sync()
    x = base[offset:].reshape(shape) if offset else base.reshape(shape)
    if offset:
        assert x.device_raw_ptr == base.device_raw_ptr + offset * (base.nbytes // a.size)
    return x, a[offset:].reshape(shape)


def _check(y, expected, dtype):
    assert str(y.dtype) == dtype
    assert tuple(y.shape) == expected.shape
    y.sync()
    if expected.size:
        assert y.location() == "device"
        np.testing.assert_array_equal(y.float32().numpy(), expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_repeat(dtype):
    for shape, reps, offset in [
        ((32,), (3,), 0),
        ((7, 12), (2, 3), 0),
        ((3, 5, 16), (2, 1, 1), 0),
        ((3, 5, 16), (1, 3, 1), 0),
        ((3, 5, 16), (1, 1, 3), 0),
        ((3, 5, 16), (1, 1, 1), 0),
        ((3, 5, 16), (2, 2, 2), 1),
        ((2, 3, 7, 5), (2, 1, 2, 3), 1),
        ((2, 3, 4, 3, 4), (1, 2, 1, 1, 1), 0),
        ((2, 1, 2, 3, 2, 16), (2, 2, 2, 2, 2, 2), 0),
        ((2, 0, 5), (2, 1, 3), 0),
        ((2, 3, 5), (1, 0, 1), 0),
    ]:
        x, a = _input(shape, dtype, offset)
        # The public identity shortcut clones. Exercise the CUDA op itself.
        y = jt.core.ops.fast_repeat(x, reps)
        _check(y, np.tile(a, reps), dtype)


def test_repeat_grid_stride():
    a = (np.arange(2049 * 1024) % 127).astype(np.int8).reshape(2049, 1024)
    y = jt.array(a).repeat(3, 3)
    np.testing.assert_array_equal(y.numpy(), np.tile(a, (3, 3)))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("mode", [0, 1], ids=["gather", "index_select"])
def test_rows(dtype, index_dtype, mode):
    for shape, dim, offset, length in [
        ((7, 16), 0, 0, 5),
        ((3, 7, 4), 1, 0, 9),
        ((3, 7, 8), 1, 0, 5),
        ((3, 7, 2), 1, 0, 5),
        ((3, 7, 5), 1, 1, 5),
        ((3, 7, 16), 1, 1, 5),
        ((3, 7, 16), 1, 2, 5),
        ((3, 7), 1, 0, 16),
        ((3, 7), 1, 1, 5),
        ((7,), 0, 0, 8),
        ((3, 7, 8), 1, 0, 0),
    ]:
        x, a = _input(shape, dtype, offset)
        ishape = (length,) if mode else shape[:dim] + (length,) + shape[dim + 1:]
        # Different indices even within each packed store, including -size.
        data = np.resize(np.array([-7, 6, -1, 2, 0, 4], dtype=index_dtype), ishape)
        idx = jt.array(np.pad(data.ravel(), (offset, 0)))
        if offset:
            idx = idx[offset:]
        idx = idx.reshape(ishape)
        assert str(idx.dtype) == index_dtype
        y = jt.core.ops.fast_gather(x, idx, dim, mode)
        ref = np.take if mode else np.take_along_axis
        _check(y, ref(a, data, axis=dim), dtype)


@pytest.mark.parametrize("mode", [0, 1, 2], ids=["gather", "index_select", "repeat"])
def test_backward(mode):
    shape = (3, 7, 8)
    x = jt.ones(shape).start_grad()
    positions = np.arange(np.prod(shape)).reshape(shape)
    idx = np.array([2, -7, -1, 2], dtype=np.int64)
    if mode == 0:
        idx = np.resize(idx, (3, 5, 8))
        y = jt.gather(x, 1, jt.array(idx))
        mapping = np.take_along_axis(positions, idx, 1)
    elif mode == 1:
        y = jt.index_select(x, 1, jt.array(idx))
        mapping = np.take(positions, idx, axis=1)
    else:
        y = x.repeat(2, 3, 2)
        mapping = np.tile(positions, (2, 3, 2))
    weights = (np.arange(mapping.size) % 13).astype(np.float32).reshape(mapping.shape)
    expected = np.zeros(positions.size, np.float32)
    np.add.at(expected, mapping, weights)
    grad = jt.grad((y * jt.array(weights)).sum(), x)
    np.testing.assert_array_equal(grad.numpy(), expected.reshape(shape))


@pytest.mark.parametrize("mode", [0, 1], ids=["gather", "index_select"])
@pytest.mark.parametrize("dtype,bad", [("int32", -8), ("int64", 2**32 + 1)])
def test_fault(mode, dtype, bad):
    # A device trap invalidates its CUDA context. Test the last lane separately.
    source = textwrap.dedent(f"""
        import jittor as jt
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            x = jt.ones((1, 7, 8))
            idx = jt.array([0] * 7 + [{bad}], dtype="{dtype}")
            if {mode} == 0:
                idx = idx.reshape(1, 1, 8)
            try:
                jt.core.ops.fast_gather(x, idx, 1, {mode}).numpy()
            except RuntimeError as error:
                assert "index {bad} is out of bounds for dimension 1 with size 7" in str(error), error
                assert "Restart the process" in str(error), error
                print("fault recorded", flush=True)
    """)
    result = run_child_script(source, text=True, timeout=180, crash_isolated=True,
                              name="packed_index_fault")
    assert result.returncode == 0 and "fault recorded" in result.stdout, result.stdout + result.stderr
