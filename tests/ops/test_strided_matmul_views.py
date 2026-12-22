# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Native regression tests for Phase 3 strided / transposed GEMM & BMM consumption."""

import numpy as np
import pytest
import jittor as jt

from _helpers import capability
from jittor._runtime.backend_libraries import get_library_ops


def _blas_ops():
    return get_library_ops("blas", load=True)


def _cublas_ops():
    return get_library_ops("cublas")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if (
        request.param == "cuda"
        and not capability.check_accelerator("cuda", backend=jt).enabled
    ):
        pytest.skip("CUDA is unavailable in this build")
    with jt.flag_scope(use_cuda=int(request.param == "cuda")):
        yield request.param


def _cuda_required():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA is unavailable in this build")


def _rand_np(rng, shape, dtype):
    if dtype == "complex64":
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    if dtype == "complex128":
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)
    if dtype == "bfloat16":
        return rng.standard_normal(shape).astype(np.float32)
    return rng.standard_normal(shape).astype(dtype)


def _to_jt(arr, dtype):
    if dtype == "bfloat16":
        return jt.array(arr).cast("bfloat16").sync()
    return jt.array(arr, dtype=dtype).sync()


def _to_np_ref(x, dtype):
    if dtype == "bfloat16":
        return x.cast("float32").numpy()
    return x.numpy()


def _nan_fill(dtype):
    if dtype == "complex64":
        return np.complex64(complex(np.nan, np.nan))
    if dtype == "complex128":
        return np.complex128(complex(np.nan, np.nan))
    if dtype == "bfloat16":
        return np.float32(np.nan)
    return np.dtype(dtype).type(np.nan)


def _make_2d_view(arr_np, dtype, layout):
    """Build a 2D Jittor Var with exact logical values `arr_np` in `layout`,
    surrounding unused storage with NaN sentinels to expose accidental dense reads."""
    R, C = arr_np.shape
    nan = _nan_fill(dtype)
    if layout == "dense":
        v = _to_jt(arr_np, dtype)
        return v, _to_np_ref(v, dtype)
    if layout == "pitched_row":
        ld = C + 3
        buf = np.full((R, ld), nan, dtype=arr_np.dtype)
        buf[:, :C] = arr_np
        base = _to_jt(buf, dtype)
        v = base._strided_view((R, C), (ld, 1), 0).sync()
        return v, _to_np_ref(v, dtype)
    if layout == "tight_col":
        buf = np.ascontiguousarray(arr_np.T)
        base = _to_jt(buf, dtype)
        with jt.flag_scope(transpose_storage_view=1):
            v = base.transpose(1, 0).detach().sync()
        assert not v._storage_is_contiguous() or R <= 1 or C <= 1
        return v, _to_np_ref(v, dtype)
    if layout == "pitched_col":
        ld = R + 5
        buf = np.full((C, ld), nan, dtype=arr_np.dtype)
        buf[:, :R] = arr_np.T
        base = _to_jt(buf, dtype)
        v = base._strided_view((R, C), (1, ld), 0).sync()
        return v, _to_np_ref(v, dtype)
    raise ValueError(layout)


def _gemm_op(device, a, b, ta, tb):
    if device == "cuda":
        return _cublas_ops().cublas_matmul(a, b, ta, tb)
    return _blas_ops().blas_matmul(a, b, ta, tb)


def _bmm_op(device, a, b, ta, tb):
    if device == "cuda":
        return _cublas_ops().cublas_batched_matmul(a, b, ta, tb)
    return _blas_ops().blas_batched_matmul(a, b, ta, tb)


def _tol(dtype):
    return {
        "float16": (1.5e-2, 1.5e-2),
        "bfloat16": (3e-2, 3e-2),
        "float32": (1e-4, 1e-4),
        "float64": (1e-10, 1e-10),
        "complex64": (1e-4, 1e-4),
        "complex128": (1e-10, 1e-10),
    }[dtype]


@pytest.mark.parametrize("layout_a", ["dense", "pitched_row", "tight_col", "pitched_col"])
@pytest.mark.parametrize("layout_b", ["dense", "pitched_row", "tight_col", "pitched_col"])
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (False, True), (True, False), (True, True)])
def test_rectangular_2d_all_layouts_and_transposes_nan_guarded(device, layout_a, layout_b, trans_a, trans_b):
    # Rectangular 3x5 @ 5x7 catches any confusion between logical and physical
    # transpose flags; NaN padding catches accidental dense reads.
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(101)
    M, K, N = 3, 5, 7
    a_shape = (K, M) if trans_a else (M, K)
    b_shape = (N, K) if trans_b else (K, N)
    a_np = _rand_np(rng, a_shape, "float32")
    b_np = _rand_np(rng, b_shape, "float32")
    with jt.no_grad():
        a, a_ref = _make_2d_view(a_np, "float32", layout_a)
        b, b_ref = _make_2d_view(b_np, "float32", layout_b)
        out = _gemm_op(device, a, b, trans_a, trans_b).sync()
    expected = (a_ref.T if trans_a else a_ref) @ (b_ref.T if trans_b else b_ref)
    assert np.isfinite(out.numpy()).all()
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
def test_2d_strided_dtypes_and_offsets(device, dtype):
    if device == "cpu" and dtype in ("float16", "bfloat16"):
        pytest.skip("backend: CPU CBLAS supports float32/float64/complex64/complex128")
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(202)
    M, K, N = 13, 19, 11
    a_np = _rand_np(rng, (M, K), dtype)
    b_np = _rand_np(rng, (K, N), dtype)
    nan = _nan_fill(dtype)
    # Place both operands at non-zero offsets (1-element unaligned & 16-byte aligned)
    for offset in (1, 8):
        buf_a = np.full((offset + M * (K + 2),), nan, dtype=a_np.dtype)
        for r in range(M):
            buf_a[offset + r * (K + 2) : offset + r * (K + 2) + K] = a_np[r]
        buf_b = np.full((offset + N * (K + 3),), nan, dtype=b_np.dtype)
        for c in range(N):
            buf_b[offset + c * (K + 3) : offset + c * (K + 3) + K] = b_np[:, c]
        with jt.no_grad():
            va = _to_jt(buf_a, dtype)._strided_view((M, K), (K + 2, 1), offset).sync()
            vb = _to_jt(buf_b, dtype)._strided_view((K, N), (1, K + 3), offset).sync()
            a_ref, b_ref = _to_np_ref(va, dtype), _to_np_ref(vb, dtype)
            out = _gemm_op(device, va, vb, False, False).sync()
            out_hi = jt.matmul(va, vb).sync()
        expected = a_ref @ b_ref
        rtol, atol = _tol(dtype)
        got = _to_np_ref(out, dtype)
        got_hi = _to_np_ref(out_hi, dtype)
        assert np.isfinite(got).all() and np.isfinite(got_hi).all()
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
        np.testing.assert_allclose(got_hi, expected, rtol=rtol, atol=atol)


def test_2d_degenerate_and_unsupported_layouts_fallback(device):
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(303)
    with jt.no_grad():
        # Degenerate 1-row / 1-col strided views from Astra's boundary table
        raw = jt.array(rng.standard_normal(32).astype(np.float32)).sync()
        cases = [
            (raw._strided_view((1, 5), (0, 1), 2), raw._strided_view((5, 3), (1, 5), 4)),
            (raw._strided_view((5, 1), (1, 0), 1), raw._strided_view((1, 5), (0, 3), 3)),
            (raw._strided_view((5, 1), (3, 0), 0), raw._strided_view((1, 4), (0, 1), 6)),
            # Unsupported layouts: repeated rows/cols, overlapping rows, non-unit both strides
            (raw._strided_view((3, 5), (0, 1), 0), raw._strided_view((5, 4), (4, 1), 0)),
            (raw._strided_view((3, 5), (4, 1), 0), raw._strided_view((5, 4), (1, 0), 0)),
            (raw._strided_view((3, 5), (2, 3), 0), raw._strided_view((5, 4), (1, 5), 0)),
        ]
        for va, vb in cases:
            va.sync(); vb.sync()
            expected = va.numpy() @ vb.numpy()
            out = _gemm_op(device, va, vb, False, False).sync()
            np.testing.assert_allclose(out.numpy(), expected, rtol=1e-4, atol=1e-4)

        # Empty contractions (M=0, K=0, N=0) on strided views
        base_a = jt.array(rng.standard_normal((5, 7)).astype(np.float32)).sync()
        base_b = jt.array(rng.standard_normal((7, 5)).astype(np.float32)).sync()
        a_k0 = base_a[:, :0].sync()
        b_k0 = base_b[:0, :].sync()
        out_k0 = _gemm_op(device, a_k0, b_k0, False, False).sync()
        assert list(out_k0.shape) == [5, 5]
        np.testing.assert_array_equal(out_k0.numpy(), np.zeros((5, 5), dtype=np.float32))
        # M=0 (empty rows) and N=0 (empty columns) on strided views
        a_m0 = base_a._strided_view((0, 7), (7, 1), 0).sync()
        b_col = base_b._strided_view((7, 5), (1, 7), 0).sync()
        out_m0 = _gemm_op(device, a_m0, b_col, False, False).sync()
        assert list(out_m0.shape) == [0, 5]
        b_n0 = base_b._strided_view((7, 0), (1, 7), 0).sync()
        out_n0 = _gemm_op(device, base_a[:, :7].sync(), b_n0, False, False).sync()
        assert list(out_n0.shape) == [5, 0]
        if device == "cuda":
            bias = jt.array(np.arange(5, dtype=np.float32)).sync()
            out_bias = _cublas_ops().cublas_matmul(
                a_k0, base_b._strided_view((5, 0), (1, 1), 0).sync(), False, True, False, bias
            ).sync()
            np.testing.assert_array_equal(out_bias.numpy(), np.broadcast_to(np.arange(5, dtype=np.float32), (5, 5)))


def test_cuda_rank_gt_2_pitched_flatten_and_invalid_gap():
    _cuda_required()
    rng = np.random.default_rng(404)
    nan = np.float32(np.nan)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        # Valid pitched flatten: shape [2, 3, 5], strides [24, 8, 1] -> ld=8
        raw_valid = np.full((2, 3, 8), nan, dtype=np.float32)
        vals = rng.standard_normal((2, 3, 5)).astype(np.float32)
        raw_valid[:, :, :5] = vals
        a_valid = jt.array(raw_valid)._strided_view((2, 3, 5), (24, 8, 1), 0).sync()
        # With unit axis: [2, 1, 3, 5], strides [24, 999, 8, 1]
        a_unit = jt.array(raw_valid)._strided_view((2, 1, 3, 5), (24, 999, 8, 1), 0).sync()
        # Invalid inter-batch gap: [2, 3, 5], strides [32, 8, 1] (must materialize cleanly)
        raw_gap = np.full((2, 4, 8), nan, dtype=np.float32)
        raw_gap[:, :3, :5] = vals
        a_gap = jt.array(raw_gap)._strided_view((2, 3, 5), (32, 8, 1), 0).sync()

        b_np = rng.standard_normal((5, 7)).astype(np.float32)
        b_col, _ = _make_2d_view(b_np, "float32", "pitched_col")

        expected = vals @ b_np
        out_valid = jt.compile_extern.cublas_ops.cublas_matmul(a_valid, b_col, False, False).sync()
        out_unit = jt.compile_extern.cublas_ops.cublas_matmul(a_unit, b_col, False, False).sync()
        out_gap = jt.compile_extern.cublas_ops.cublas_matmul(a_gap, b_col, False, False).sync()
        np.testing.assert_allclose(out_valid.numpy(), expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out_unit.numpy(), expected[:, None, :, :], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out_gap.numpy(), expected, rtol=1e-4, atol=1e-4)

        # Also test trans_a=True on valid pitched flatten: [2, 3, 5] flattened to [6, 5], transposed -> [5, 6]
        b2_np = rng.standard_normal((6, 4)).astype(np.float32)
        b2_col, _ = _make_2d_view(b2_np, "float32", "tight_col")
        out_ta = jt.compile_extern.cublas_ops.cublas_matmul(a_valid, b2_col, True, False).sync()
        np.testing.assert_allclose(out_ta.numpy(), vals.reshape(6, 5).T @ b2_np, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
def test_batched_uniform_pitched_col_and_broadcast_batches(device, dtype):
    if device == "cpu" and dtype in ("float16", "bfloat16"):
        pytest.skip("backend: CPU CBLAS supports float32/float64/complex64/complex128")
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(505)
    nan = _nan_fill(dtype)
    rtol, atol = _tol(dtype)
    with jt.no_grad():
        # 1. 3D uniform padded batch + pitched col-major B (with NaN padding)
        B, M, K, N = 4, 3, 5, 7
        a_np = _rand_np(rng, (B, M, K), dtype)
        b_np = _rand_np(rng, (B, K, N), dtype)
        a_buf = np.full((B, M + 2, K + 3), nan, dtype=a_np.dtype)
        a_buf[:, :M, :K] = a_np
        b_buf = np.full((B, N + 1, K + 4), nan, dtype=b_np.dtype)
        b_buf[:, :N, :K] = np.swapaxes(b_np, -1, -2)
        va = _to_jt(a_buf, dtype)._strided_view((B, M, K), ((M + 2) * (K + 3), K + 3, 1), 0).sync()
        vb = _to_jt(b_buf, dtype)._strided_view((B, K, N), ((N + 1) * (K + 4), 1, K + 4), 0).sync()
        a_ref, b_ref = _to_np_ref(va, dtype), _to_np_ref(vb, dtype)
        out = _bmm_op(device, va, vb, False, False).sync()
        got = _to_np_ref(out, dtype)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, a_ref @ b_ref, rtol=rtol, atol=atol)

        # 2. Uniform zero-stride broadcast batch (3D & 4D)
        b_single_np = _rand_np(rng, (1, K, N), dtype)
        b_single_buf = np.ascontiguousarray(np.swapaxes(b_single_np, -1, -2))
        vb_bcast = _to_jt(b_single_buf, dtype)._strided_view((B, K, N), (0, 1, K), 0).sync()
        out_bcast = _bmm_op(device, va, vb_bcast, False, False).sync()
        got_bcast = _to_np_ref(out_bcast, dtype)
        assert np.isfinite(got_bcast).all()
        np.testing.assert_allclose(got_bcast, a_ref @ _to_np_ref(vb_bcast, dtype), rtol=rtol, atol=atol)

        # 3. 4D partial broadcast (TwoAxis on CUDA, fallback/uniform on CPU):
        # A: [2, 3, 4, 5], B: [2, 3, 5, 6] with B axis-1 stride=0 and col-major matrix
        a4_np = _rand_np(rng, (2, 3, 4, 5), dtype)
        b4_src_np = _rand_np(rng, (2, 6, 5), dtype)
        va4 = _to_jt(a4_np, dtype)
        vb4 = _to_jt(b4_src_np, dtype)._strided_view((2, 3, 5, 6), (30, 0, 1, 5), 0).sync()
        out4 = _bmm_op(device, va4, vb4, False, False).sync()
        got4 = _to_np_ref(out4, dtype)
        assert np.isfinite(got4).all()
        np.testing.assert_allclose(
            got4, _to_np_ref(va4, dtype) @ _to_np_ref(vb4, dtype), rtol=rtol, atol=atol
        )


def test_batched_packed_kernel_guards_against_batch_padding_and_broadcast():
    """Astra Trap 2: individually tight matrices with inter-batch gaps or
    zero batch stride must NOT hit packed-only row_product / tiny_bmm kernels."""
    _cuda_required()
    rng = np.random.default_rng(606)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        # Case 1: row_product shape (n=1, trans_a=N, trans_b=T) with padded batch stride
        B, inner, cols = 8, 64, 128
        a_buf = np.full((B, 2, inner), np.nan, dtype=np.float32)
        a_vals = rng.standard_normal((B, 1, inner)).astype(np.float32)
        a_buf[:, 0:1, :] = a_vals
        va = jt.array(a_buf)._strided_view((B, 1, inner), (2 * inner, inner, 1), 0).sync()
        b_vals = rng.standard_normal((B, cols, inner)).astype(np.float32)
        vb = jt.array(b_vals).sync()
        out = jt.compile_extern.cublas_ops.cublas_batched_matmul(va, vb, False, True).sync()
        assert np.isfinite(out.numpy()).all()
        np.testing.assert_allclose(out.numpy(), a_vals @ np.swapaxes(b_vals, -1, -2), rtol=1e-4, atol=1e-4)

        # Case 2: row_product shape with zero-stride broadcast on A
        a_one = rng.standard_normal((1, 1, inner)).astype(np.float32)
        va_zero = jt.array(a_one)._strided_view((B, 1, inner), (0, inner, 1), 0).sync()
        out_zero = jt.compile_extern.cublas_ops.cublas_batched_matmul(va_zero, vb, False, True).sync()
        assert np.isfinite(out_zero.numpy()).all()
        np.testing.assert_allclose(
            out_zero.numpy(), np.broadcast_to(a_one, (B, 1, inner)) @ np.swapaxes(b_vals, -1, -2),
            rtol=1e-4, atol=1e-4,
        )

        # Case 3: tiny_bmm shape (B=64, 3x3 @ 3x3) with padded batch stride & NaN padding
        B3 = 64
        t_buf = np.full((B3, 16), np.nan, dtype=np.float32)
        t_a = rng.standard_normal((B3, 3, 3)).astype(np.float32)
        t_b = rng.standard_normal((B3, 3, 3)).astype(np.float32)
        t_buf[:, :9] = t_a.reshape(B3, 9)
        va3 = jt.array(t_buf)._strided_view((B3, 3, 3), (16, 3, 1), 0).sync()
        vb3 = jt.array(np.ascontiguousarray(np.swapaxes(t_b, -1, -2)))._strided_view((B3, 3, 3), (9, 1, 3), 0).sync()
        out3 = jt.compile_extern.cublas_ops.cublas_batched_matmul(va3, vb3, False, False).sync()
        assert np.isfinite(out3.numpy()).all()
        np.testing.assert_allclose(out3.numpy(), t_a @ t_b, rtol=1e-4, atol=1e-4)


def test_cuda_gemv_and_lt_tuning_guards_for_tight_vs_pitched_col_major():
    """Verify tight col-major B hits fast GEMV / cuBLASLt cleanly while pitched
    col-major B declines dense-only fast kernels and never reads NaN padding."""
    _cuda_required()
    rng = np.random.default_rng(707)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        # Small-batch GEMV shape (n=1, 2, m=64, k=64) across fp32/fp16/bf16
        for dtype in ("float32", "float16", "bfloat16"):
            rtol, atol = _tol(dtype)
            for rows in (1, 2):
                a_np = _rand_np(rng, (rows, 64), dtype)
                b_np = _rand_np(rng, (64, 64), dtype)
                va = _to_jt(a_np, dtype)
                a_ref = _to_np_ref(va, dtype)
                for layout in ("tight_col", "pitched_col"):
                    vb, b_ref = _make_2d_view(b_np, dtype, layout)
                    out = jt.compile_extern.cublas_ops.cublas_matmul(va, vb, False, False).sync()
                    got = _to_np_ref(out, dtype)
                    assert np.isfinite(got).all()
                    np.testing.assert_allclose(got, a_ref @ b_ref, rtol=rtol, atol=atol)

        # cuBLASLt tuned BF16 shape (rows=16, inner=512, cols=1024) tight vs pitched col-major
        a_np = _rand_np(rng, (16, 512), "bfloat16") * np.float32(0.1)
        b_np = _rand_np(rng, (512, 1024), "bfloat16") * np.float32(0.1)
        va = _to_jt(a_np, "bfloat16")
        vb_dense = _to_jt(b_np, "bfloat16")
        a_ref = _to_np_ref(va, "bfloat16")
        ref_dense = _to_np_ref(
            _cublas_ops().cublas_matmul(va, vb_dense, False, False).sync(), "bfloat16"
        )
        for layout in ("tight_col", "pitched_col"):
            vb, b_ref = _make_2d_view(b_np, "bfloat16", layout)
            out = _cublas_ops().cublas_matmul(va, vb, False, False).sync()
            got = _to_np_ref(out, "bfloat16")
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, ref_dense, rtol=2e-2, atol=2e-2)
            np.testing.assert_allclose(got, a_ref @ b_ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("tier", ["highest", "high", "medium"])
def test_cuda_fp32_precision_tiers_with_unaligned_strided_views(tier):
    _cuda_required()
    rng = np.random.default_rng(808)
    with jt.flag_scope(use_cuda=1, float32_matmul_precision=tier), jt.no_grad():
        # Unaligned offset=1 (4 bytes, not 16-byte aligned) and m % 8 == 0
        raw_a = np.full((1 + 4 * 17 * 16,), np.nan, dtype=np.float32)
        raw_b = np.full((1 + 4 * 17 * 16,), np.nan, dtype=np.float32)
        a_vals = rng.standard_normal((4, 8, 16)).astype(np.float32)
        b_vals = rng.standard_normal((4, 16, 8)).astype(np.float32)
        for bi in range(4):
            for r in range(8):
                base = 1 + bi * (17 * 16) + r * 16
                raw_a[base : base + 16] = a_vals[bi, r]
            for c in range(8):
                base = 1 + bi * (17 * 16) + c * 17
                raw_b[base : base + 16] = b_vals[bi, :, c]
        va = jt.array(raw_a)._strided_view((4, 8, 16), (17 * 16, 16, 1), 1).sync()
        vb = jt.array(raw_b)._strided_view((4, 16, 8), (17 * 16, 1, 17), 1).sync()
        out = jt.compile_extern.cublas_ops.cublas_batched_matmul(va, vb, False, False).sync()
        assert np.isfinite(out.numpy()).all()
        tol = 1e-4 if tier == "highest" else 2e-2
        np.testing.assert_allclose(out.numpy(), a_vals @ b_vals, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_large_rectangular_cblas_and_parallel_panels(device, dtype):
    """Exercise dimensions well past CPU BLAS direct-loop (m<=16, n*m*k<=4096)
    and serial (32768) thresholds in both panel-splitting orientations (n>k and k>n)."""
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(858)
    rtol, atol = _tol(dtype)
    with jt.no_grad():
        for M, K, N in ((67, 37, 53), (53, 37, 67)):
            a_np = _rand_np(rng, (M, K), dtype)
            b_np = _rand_np(rng, (K, N), dtype)
            for layout_a, layout_b in (
                ("pitched_row", "tight_col"),
                ("tight_col", "pitched_col"),
                ("pitched_col", "pitched_row"),
            ):
                va, a_ref = _make_2d_view(a_np, dtype, layout_a)
                vb, b_ref = _make_2d_view(b_np, dtype, layout_b)
                out = _gemm_op(device, va, vb, False, False).sync()
                got = _to_np_ref(out, dtype)
                assert np.isfinite(got).all()
                np.testing.assert_allclose(got, a_ref @ b_ref, rtol=rtol, atol=atol)

        # Large 3D broadcast batched (past CBLAS & OpenMP thresholds)
        B, M, K, N = 3, 35, 37, 41
        nan = _nan_fill(dtype)
        a_np = _rand_np(rng, (B, M, K), dtype)
        b_np = _rand_np(rng, (1, K, N), dtype)
        a_buf = np.full((B, M + 2, K + 5), nan, dtype=a_np.dtype)
        a_buf[:, :M, :K] = a_np
        b_buf = np.full((N + 3, K + 2), nan, dtype=b_np.dtype)
        b_buf[:N, :K] = b_np[0].T
        va = _to_jt(a_buf, dtype)._strided_view((B, M, K), ((M + 2) * (K + 5), K + 5, 1), 0).sync()
        vb = _to_jt(b_buf, dtype)._strided_view((B, K, N), (0, 1, K + 2), 0).sync()
        out_b = _bmm_op(device, va, vb, False, False).sync()
        got_b = _to_np_ref(out_b, dtype)
        assert np.isfinite(got_b).all()
        np.testing.assert_allclose(got_b, a_np @ b_np, rtol=rtol, atol=atol)


def test_cuda_batched_pointer_array_alignment_safety():
    """P0-1 regression: misaligned FP16/BF16 and FAST complex64/FP32 inputs on
    the cuBLAS pointer-array & 2D paths must never fault with misaligned address."""
    _cuda_required()
    rng = np.random.default_rng(868)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        for dt in ("float16", "bfloat16"):
            rtol, atol = _tol(dt)
            # 1) offset=1 (2-byte aligned) broadcast batched K=16
            ra = _to_jt(_rand_np(rng, (1 + 4 * 8 * 16,), dt), dt)
            rb = _to_jt(_rand_np(rng, (1 + 16 * 8,), dt), dt)
            va = ra._strided_view((4, 8, 16), (8 * 16, 16, 1), 1).sync()
            vb = rb._strided_view((4, 16, 8), (0, 1, 16), 1).sync()
            out = _cublas_ops().cublas_batched_matmul(va, vb, False, False).sync()
            got = _to_np_ref(out, dt)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(
                got, _to_np_ref(va, dt) @ _to_np_ref(vb, dt), rtol=rtol, atol=atol
            )

            # 2) offset=0 with odd A batch stride (129 -> 2-byte aligned batch 1) + broadcast B
            ra2 = _to_jt(_rand_np(rng, (4 * 129,), dt), dt)
            rb2 = _to_jt(_rand_np(rng, (16 * 8,), dt), dt)
            va2 = ra2._strided_view((4, 8, 16), (129, 16, 1), 0).sync()
            vb2 = rb2._strided_view((4, 16, 8), (0, 1, 16), 0).sync()
            out2 = _cublas_ops().cublas_batched_matmul(va2, vb2, False, False).sync()
            got2 = _to_np_ref(out2, dt)
            assert np.isfinite(got2).all()
            np.testing.assert_allclose(
                got2, _to_np_ref(va2, dt) @ _to_np_ref(vb2, dt), rtol=rtol, atol=atol
            )

            # 3) aligned A/B with unaligned output C batch stride (n=3, k=9 -> 54 bytes)
            ra3 = _to_jt(_rand_np(rng, (4, 3, 16), dt), dt)
            rb3 = _to_jt(_rand_np(rng, (16 * 9,), dt), dt)
            vb3 = rb3._strided_view((4, 16, 9), (0, 1, 16), 0).sync()
            out3 = _cublas_ops().cublas_batched_matmul(ra3, vb3, False, False).sync()
            got3 = _to_np_ref(out3, dt)
            assert np.isfinite(got3).all()
            np.testing.assert_allclose(
                got3, _to_np_ref(ra3, dt) @ _to_np_ref(vb3, dt), rtol=rtol, atol=atol
            )

        # 4) complex64 and float32 under FAST tiers with offset=1 & odd output pitch
        for tier in ("highest", "high", "medium"):
            tol = 1e-4 if tier == "highest" else 2e-2
            with jt.flag_scope(float32_matmul_precision=tier):
                for dt in ("float32", "complex64"):
                    ra = _to_jt(_rand_np(rng, (1 + 4 * 8 * 16,), dt), dt)
                    rb = _to_jt(_rand_np(rng, (1 + 16 * 9,), dt), dt)
                    va = ra._strided_view((4, 8, 16), (8 * 16, 16, 1), 1).sync()
                    vb = rb._strided_view((4, 16, 9), (0, 1, 16), 1).sync()
                    out = _cublas_ops().cublas_batched_matmul(va, vb, False, False).sync()
                    got = _to_np_ref(out, dt)
                    assert np.isfinite(got).all()
                    np.testing.assert_allclose(
                        got, _to_np_ref(va, dt) @ _to_np_ref(vb, dt), rtol=tol, atol=tol
                    )
                    # 2D offset=1 with K=16, N=9 (unaligned ldc)
                    va2d = ra._strided_view((8, 16), (16, 1), 1).sync()
                    vb2d = rb._strided_view((16, 9), (1, 16), 1).sync()
                    out2d = _cublas_ops().cublas_matmul(va2d, vb2d, False, False).sync()
                    got2d = _to_np_ref(out2d, dt)
                    assert np.isfinite(got2d).all()
                    np.testing.assert_allclose(
                        got2d, _to_np_ref(va2d, dt) @ _to_np_ref(vb2d, dt), rtol=tol, atol=tol
                    )


def test_zero_stride_broadcast_output_overflow_rejected(device):
    """P0-2 regression: physically valid 2D matrices broadcast via zero batch
    stride (bypassing constructor materialization) whose output byte count
    overflows int64 must be rejected during shape inference before allocation."""
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    with jt.no_grad():
        buf = jt.ones((1 << 20,), dtype="float32").sync()
        a_huge = buf._strided_view((1 << 22, 1 << 20, 1), (0, 1, 1), 0).sync()
        b_huge = buf._strided_view((1 << 22, 1, 1 << 20), (0, 1 << 20, 1), 0).sync()
        with pytest.raises(RuntimeError, match="output size overflows int64"):
            _bmm_op(device, a_huge, b_huge, False, False)


@pytest.fixture(scope="module")
def _dynamic_matmul_probe():
    import jittor_utils
    return jittor_utils.compile_module(r'''
#include "core/var_holder.h"
#include "ops/op_register.h"
namespace jittor {
DECLARE_FLAG(int, exec_called);
// @pyjt(construct_dynamic_matmul)
VarHolder* construct_dynamic_matmul(VarHolder* x, VarHolder* mask, VarHolder* b, bool use_cuda) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    int before = exec_called;
    auto indices = make_where(mask->var, ns_int32);
    CHECK(indices.at(0)->num < 0) << "where output must remain unresolved before getitem";
    VarSlices vs(2);
    vs.slices[0].set_var(indices.at(0).ptr);
    vs.slices[1].slice = Slice{0, 0, 1, 7};
    auto a_dyn = make_getitem(x->var, move(vs));
    CHECK(a_dyn->shape.size() == 2 && a_dyn->shape[0] < 0 && a_dyn->shape[1] == x->var->shape[1]);
    VarPtr out;
    if (use_cuda) {
        auto make_cublas = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
        out = make_cublas(a_dyn.ptr, b->var, false, false, false);
    } else {
        auto make_blas = op_constructor<VarPtr, Var*, Var*, bool, bool>("blas_matmul");
        out = make_blas(a_dyn.ptr, b->var, false, false);
    }
    CHECK(exec_called == before) << "matmul construction must not eagerly execute where";
    CHECK(out->shape.size() == 2 && out->shape[0] < 0 && out->shape[1] == b->var->shape[1]);
    return new VarHolder(out.ptr);
}
}
''', jt.compiler.cc_flags)


def test_dynamic_shape_dense_and_strided_matmul(device, _dynamic_matmul_probe):
    """P1-5 regression: data-dependent negative dynamic extents (unresolved WhereOp
    output constructed in C++ before submission) must not fail layout classification
    during shape inference."""
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    if device == "cuda":
        _cublas_ops()
    else:
        _blas_ops()
    rng = np.random.default_rng(878)
    a_np = rng.standard_normal((17, 13)).astype(np.float32)
    mask_np = rng.random(17) > 0.35
    mask_np[0] = True
    b_np = rng.standard_normal((13, 19)).astype(np.float32)
    with jt.no_grad():
        a = jt.array(a_np).sync()
        mask = jt.array(mask_np).sync()
        for layout in ("dense", "tight_col", "pitched_col"):
            vb, b_ref = _make_2d_view(b_np, "float32", layout)
            out = _dynamic_matmul_probe.construct_dynamic_matmul(
                a, mask, vb, device == "cuda"
            ).sync()
            np.testing.assert_allclose(
                out.numpy(), a_np[mask_np] @ b_ref, rtol=1e-4, atol=1e-4
            )


class _InjectStridedGrad(jt.Function):
    """Inject a pre-built non-contiguous storage view directly as `dout` into
    the upstream op's `grad()` without an intervening BinaryOp."""

    def execute(self, x, g_view):
        self.g_view = g_view
        return x.real.sum() if "complex" in str(x.dtype) else x.sum()

    def grad(self, _):
        return self.g_view, None


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("batched", [False, True])
def test_autograd_and_second_derivative_through_strided_views_and_strided_dout(device, dtype, batched):
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(909)
    shape_a = (2, 3, 5) if batched else (3, 5)
    shape_b = (2, 5, 4) if batched else (5, 4)
    shape_c = (2, 3, 4) if batched else (3, 4)
    a_np = _rand_np(rng, shape_a, dtype)
    b_np = _rand_np(rng, shape_b, dtype)
    g_np = _rand_np(rng, shape_c, dtype)
    expected_op = (
        ("cublas_batched_matmul" if batched else "cublas_matmul")
        if device == "cuda"
        else ("blas_batched_matmul" if batched else "blas_matmul")
    )

    # Construct col-major B (from transposed base) and directly injected col-major dout!
    with jt.flag_scope(transpose_storage_view=1, auto_flush_ops=0):
        a = _to_jt(a_np, dtype)
        b_base = _to_jt(np.ascontiguousarray(np.swapaxes(b_np, -1, -2)), dtype)
        axes = (0, 2, 1) if batched else (1, 0)
        b_view = b_base.transpose(axes).sync()
        assert not b_view._storage_is_contiguous()
        g_base = _to_jt(np.ascontiguousarray(np.swapaxes(g_np, -1, -2)), dtype).stop_grad()
        g_view = g_base.transpose(axes).sync()
        assert not g_view._storage_is_contiguous()

        y = _bmm_op(device, a, b_view, False, False) if batched else _gemm_op(device, a, b_view, False, False)
        loss = _InjectStridedGrad().apply(y, g_view)
        with jt.flag_scope(missing_grad_error=1):
            da, db_view, db_base = jt.grad(loss, [a, b_view, b_base])
        ops = [
            n.split(",", 1)[1].split("->", 1)[0].strip()
            for n in jt.dump_all_graphs().nodes_info
            if n.startswith("Op(")
        ]
        assert expected_op in ops, ops
        assert "contiguous" not in ops, ops

    exp_y = a_np @ b_np
    exp_da = g_np @ np.swapaxes(np.conj(b_np), -1, -2)
    exp_db = np.swapaxes(np.conj(a_np), -1, -2) @ g_np
    exp_db_base = np.swapaxes(exp_db, -1, -2)
    rtol, atol = _tol(dtype)
    np.testing.assert_allclose(y.numpy(), exp_y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(da.numpy(), exp_da, rtol=rtol, atol=atol)
    np.testing.assert_allclose(db_view.numpy(), exp_db, rtol=rtol, atol=atol)
    np.testing.assert_allclose(db_base.numpy(), exp_db_base, rtol=rtol, atol=atol)

    # Independent closed-form second derivative for BOTH 2D GEMM and 3D BMM:
    # inner = Re<da, v> = Re<g @ B^H, v> -> d(inner)/dB = V^H @ G.
    if dtype in ("float64", "complex128"):
        v_np = _rand_np(rng, shape_a, dtype)
        v = _to_jt(v_np, dtype).stop_grad()
        inner = (da * v.conj()).real.sum() if "complex" in dtype else (da * v).sum()
        with jt.flag_scope(missing_grad_error=1):
            hb_view, hb_base = jt.grad(inner, [b_view, b_base])
        exp_hb = np.swapaxes(np.conj(v_np), -1, -2) @ g_np
        exp_hb_base = np.swapaxes(exp_hb, -1, -2)
        np.testing.assert_allclose(hb_view.numpy(), exp_hb, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(hb_base.numpy(), exp_hb_base, rtol=1e-10, atol=1e-10)


def test_backward_through_materialized_fallback_and_broadcast_batch(device):
    """Verify gradients through unsupported strided views (materialized via
    `contiguous`) and zero-stride broadcast batches (`expand`)."""
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    rng = np.random.default_rng(919)
    # 1) Materialized fallback: non-unit stride on both axes (strides (2, 3))
    raw_np = rng.standard_normal(32).astype(np.float64)
    b_np = rng.standard_normal((5, 4)).astype(np.float64)
    g_np = rng.standard_normal((3, 4)).astype(np.float64)
    raw = _to_jt(raw_np, "float64")
    a_bad = raw._strided_view((3, 5), (2, 3), 0).sync()
    b = _to_jt(b_np, "float64")
    g = _to_jt(g_np, "float64").stop_grad()
    y = _gemm_op(device, a_bad, b, False, False)
    with jt.flag_scope(missing_grad_error=1):
        d_raw, d_b = jt.grad((y * g).sum(), [raw, b])
    a_np = a_bad.numpy()
    exp_da = g_np @ b_np.T
    exp_draw = np.zeros_like(raw_np)
    for r in range(3):
        for c in range(5):
            exp_draw[r * 2 + c * 3] += exp_da[r, c]
    np.testing.assert_allclose(d_raw.numpy(), exp_draw, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(d_b.numpy(), a_np.T @ g_np, rtol=1e-10, atol=1e-10)

    # 2) Zero-stride broadcast batch backward (gradients reduce over broadcast axis)
    a3_np = rng.standard_normal((4, 3, 5)).astype(np.float64)
    b1_np = rng.standard_normal((1, 5, 6)).astype(np.float64)
    g3_np = rng.standard_normal((4, 3, 6)).astype(np.float64)
    a3 = _to_jt(a3_np, "float64")
    b1 = _to_jt(b1_np, "float64")
    b_exp = b1.expand(4, 5, 6).sync()
    assert not b_exp._storage_is_contiguous()
    g3 = _to_jt(g3_np, "float64").stop_grad()
    y3 = _bmm_op(device, a3, b_exp, False, False)
    with jt.flag_scope(missing_grad_error=1):
        da3, db1 = jt.grad((y3 * g3).sum(), [a3, b1])
    np.testing.assert_allclose(da3.numpy(), g3_np @ np.swapaxes(b1_np, -1, -2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        db1.numpy(), (np.swapaxes(a3_np, -1, -2) @ g3_np).sum(axis=0, keepdims=True),
        rtol=1e-10, atol=1e-10,
    )


def test_broadcast_batch_dims_zero_vs_one():
    """Verify matrix._broadcast_batch_dims produces extent 0 for 0 vs 1."""
    a = jt.zeros((0, 3, 5), dtype="float32")
    b = jt.ones((1, 5, 4), dtype="float32")
    out = jt.matmul(a, b).sync()
    assert list(out.shape) == [0, 3, 4]


def test_zero_copy_no_strided_copy_kernel_on_detached_col_major(device):
    """Prove Phase 3 consumes detached col-major, pitched, and zero-stride
    broadcast views directly with ZERO contiguous/copy/transpose/mkl ops on
    both CUDA (cuBLAS) and CPU (CBLAS)."""
    if device == "cpu" and _blas_ops() is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")
    expected_2d = "cublas_matmul" if device == "cuda" else "blas_matmul"
    expected_3d = "cublas_batched_matmul" if device == "cuda" else "blas_batched_matmul"
    forbidden = {
        "contiguous", "copy", "transpose", "strided_view",
        "mkl_matmul", "mkl_batched_matmul",
    }

    def _op_names():
        return [
            n.split(",", 1)[1].split("->", 1)[0].strip()
            for n in jt.dump_all_graphs().nodes_info
            if n.startswith("Op(")
        ]

    with jt.flag_scope(transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        jt.clean()
        jt.sync_all()
        # 2D detached col-major
        a = jt.randn((64, 48), dtype="float32").sync()
        w = jt.randn((80, 48), dtype="float32").sync()
        wt = w.transpose(1, 0).detach().sync()
        assert not wt._storage_is_contiguous()
        assert wt._storage_strides() == [1, 48]
        y = jt.matmul(a, wt)
        ops = _op_names()
        assert expected_2d in ops, ops
        assert not (set(ops) & forbidden), ops
        y.sync()
        np.testing.assert_allclose(y.numpy(), a.numpy() @ w.numpy().T, rtol=1e-3, atol=1e-3)

        # 2D pitched row-major A & pitched col-major B
        a_pad = jt.randn((64, 56), dtype="float32").sync()
        a_pitched = a_pad._strided_view((64, 48), (56, 1), 0).sync()
        w_pad = jt.randn((80, 56), dtype="float32").sync()
        w_pitched_col = w_pad._strided_view((48, 80), (1, 56), 0).sync()
        assert not a_pitched._storage_is_contiguous() and not w_pitched_col._storage_is_contiguous()
        yp = jt.matmul(a_pitched, w_pitched_col)
        ops_p = _op_names()
        assert expected_2d in ops_p, ops_p
        assert not (set(ops_p) & forbidden), ops_p
        yp.sync()
        np.testing.assert_allclose(yp.numpy(), a_pitched.numpy() @ w_pitched_col.numpy(), rtol=1e-3, atol=1e-3)

        # 3D Batched detached col-major
        q = jt.randn((4, 32, 48), dtype="float32").sync()
        k = jt.randn((4, 64, 48), dtype="float32").sync()
        kt = k.transpose(0, 2, 1).detach().sync()
        assert not kt._storage_is_contiguous()
        yb = jt.matmul(q, kt)
        ops_b = _op_names()
        assert expected_3d in ops_b, ops_b
        assert not (set(ops_b) & forbidden), ops_b
        yb.sync()
        np.testing.assert_allclose(
            yb.numpy(), q.numpy() @ np.swapaxes(k.numpy(), -1, -2), rtol=1e-3, atol=1e-3
        )

        # 3D Batched zero-stride broadcast B
        k1 = jt.randn((1, 48, 64), dtype="float32").sync()
        k_bcast = k1.expand(4, 48, 64).sync()
        assert not k_bcast._storage_is_contiguous()
        yz = jt.matmul(q, k_bcast)
        ops_z = _op_names()
        assert expected_3d in ops_z, ops_z
        assert not (set(ops_z) & forbidden), ops_z
        yz.sync()
        np.testing.assert_allclose(yz.numpy(), q.numpy() @ k1.numpy(), rtol=1e-3, atol=1e-3)

        # CUDA JIT kernel key verification (float64 routes through jit_run)
        if device == "cuda":
            a64 = jt.randn((32, 24), dtype="float64").sync()
            w64 = jt.randn((40, 24), dtype="float64").sync()
            wt64 = w64.transpose(1, 0).detach().sync()
            jt.matmul(a64, wt64).sync()
            with jt.profile_scope(warmup=0, rerun=0) as rep:
                y64 = jt.matmul(a64, wt64).sync()
            names = [str(r[0]) for r in rep[1:]]
            assert any("cublas_matmul" in n and "PhysTransB:T" in n for n in names), names
            assert not any(tok in n for n in names for tok in ("contiguous", "copy", "transpose", "strided_view", "mkl_")), names
            np.testing.assert_allclose(y64.numpy(), a64.numpy() @ w64.numpy().T, rtol=1e-10, atol=1e-10)
