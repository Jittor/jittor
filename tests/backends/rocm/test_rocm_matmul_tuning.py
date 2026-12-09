"""Strict FP32 values, gradients and live HIP graph inputs for large GEMMs."""

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops


pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason="ROCm required")


def _device_equal(value, expected):
    value.sync()
    assert tuple(jt.core.dispatch_context([value])) == ("rocm", jt.current_device())
    assert str(value.dtype) == "float32"
    np.testing.assert_array_equal(value.numpy(), expected)


def _values(rng, shape):
    return rng.integers(-4, 5, shape).astype(np.float32) / 16


@pytest.mark.parametrize("batch,rows,cols,inner,trans_a,trans_b", [
    ((), 512, 4096, 128, False, True),
    ((), 520, 1024, 521, True, True),
    ((2, 3), 512, 128, 352, True, False),
])
def test_fp32_matmul_repeated_forward_and_vjp(batch, rows, cols, inner, trans_a, trans_b):
    rng = np.random.default_rng(792)
    ops = get_library_ops("hipblas")
    gemm = ops.hipblas_batched_matmul if batch else ops.hipblas_matmul
    a = _values(rng, (*batch, rows, inner))
    b = _values(rng, (*batch, inner, cols))
    seed = _values(rng, (*batch, rows, cols))
    # The low bits in this offset survive FP32 but not rounding operands to
    # XF32. Products and all partial sums are exactly representable in FP32.
    b += np.float32(2**-13)
    with jt.enable_grad(), jt.flag_scope(float32_matmul_precision="highest", auto_graph_replay=0):
        for i in range(3):
            x = a + i / 32
            raw_x = x.swapaxes(-2, -1).copy() if trans_a else x
            raw_b = b.swapaxes(-2, -1).copy() if trans_b else b
            aj, bj = jt.array(raw_x).start_grad(), jt.array(raw_b).start_grad()
            out = gemm(aj, bj, trans_a, trans_b)
            da, db = jt.grad((out * jt.array(seed)).sum(), [aj, bj])
            ga = seed @ b.swapaxes(-1, -2)
            gb = x.swapaxes(-1, -2) @ seed
            _device_equal(out, x @ b)
            _device_equal(da, ga.swapaxes(-1, -2) if trans_a else ga)
            _device_equal(db, gb.swapaxes(-1, -2) if trans_b else gb)


@pytest.mark.parametrize("batch,rows,cols,inner,trans_b", [
    ((), 512, 4608, 128, True),  # large rectangular output, eligible for column groups
    ((12,), 512, 64, 512, False),
])
@pytest.mark.parametrize("primed", [False, True])
def test_fp32_matmul_graph_replay(batch, rows, cols, inner, trans_b, primed):
    rng = np.random.default_rng(192)
    ops = get_library_ops("hipblas")
    gemm = ops.hipblas_batched_matmul if batch else ops.hipblas_matmul
    a = _values(rng, (*batch, rows, inner))
    b = _values(rng, (*batch, inner, cols))
    b += np.float32(2**-13)

    # Use a different, still eligible key for the untuned capture. Prime the
    # vendor library without settling this plan, then record the second call
    # directly (capture_step's own warmup could otherwise tune it first).
    if not primed:
        a = np.ascontiguousarray(a[..., :-16, :])

    def weight(raw):
        return jt.array(np.ascontiguousarray(raw.swapaxes(-1, -2)) if trans_b else raw)

    with jt.no_grad(), jt.flag_scope(float32_matmul_precision="highest", auto_graph_replay=0):
        x, w = jt.array(a), weight(b)
        for _ in range(3 if primed else 1):
            _device_equal(gemm(x, w, False, trans_b), a @ b)
        jt.sync_all(True)
        assert jt.core.graph_capture_begin()
        try:
            out = gemm(x, w, False, trans_b)
            jt.sync([out], False, False)
        finally:
            graph = jt.core.graph_capture_end()
        assert graph, jt.core.graph_capture_refusal()
        try:
            for i in range(1, 4):
                lhs, rhs = a + i / 32, b * (-1 if i % 2 else 1)
                x._copy_into(jt.array(lhs))
                w._copy_into(weight(rhs))
                jt.core.graph_launch(graph)
                # Keep the recorded output allocation at the same address.
                _device_equal(out.clone(), lhs @ rhs)
        finally:
            jt.core.graph_release(graph)
