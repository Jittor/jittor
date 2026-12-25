# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""ROCm hipBLAS strided matmul regression suite (deferred on non-ROCm hosts)."""

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.backend_libraries import get_library_ops

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason="ROCm required")


def _rocm_hipblas_op():
    ops = get_library_ops("hipblas")
    assert ops is not None and hasattr(ops, "hipblas_matmul")
    return ops.hipblas_matmul


def _rocm_graph_op_names():
    names = []
    for node in jt.dump_all_graphs().nodes_info:
        if node.startswith("Op("):
            names.append(node.split(",", 1)[1].split("->", 1)[0].strip())
    return names


def _rocm_cast(arr, dtype):
    return jt.array(arr.astype(np.float32)).cast(dtype).sync()


def _rocm_tol(dtype):
    if dtype == "float32":
        return 2e-4
    if dtype == "float16":
        return 1e-2
    return 3e-2


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_hipblas_padded_row_major_ld_zero_copy(dtype):
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10101)
    tol = _rocm_tol(dtype)
    m, k, n = 19, 35, 23
    a_np = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
    b_np = (rng.standard_normal((k, n)) * 0.25).astype(np.float32)
    a_pad = np.full((m, k + 9), np.nan, dtype=np.float32)
    b_pad = np.full((k, n + 7), np.nan, dtype=np.float32)
    a_pad[:, :k] = a_np
    b_pad[:, :n] = b_np

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        a_v = _rocm_cast(a_pad, dtype)[:, :k].sync()
        b_v = _rocm_cast(b_pad, dtype)[:, :n].sync()
        jt.clean()
        out = hipblas_mm(a_v, b_v, False, False)
        ops = _rocm_graph_op_names()
        assert "hipblas_matmul" in ops and "contiguous" not in ops, ops
        out.sync()
        assert out.location() == "device"
        np.testing.assert_allclose(out.cast("float32").numpy(), a_np @ b_np, rtol=tol, atol=tol)


@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_hipblas_col_major_and_transpose_flags(trans_a, trans_b, dtype):
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10202 + int(trans_a) * 2 + int(trans_b))
    tol = _rocm_tol(dtype)
    m, k, n = 17, 29, 21
    a_log = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
    b_log = (rng.standard_normal((k, n)) * 0.25).astype(np.float32)
    a_in_np = a_log.T if trans_a else a_log
    b_in_np = b_log.T if trans_b else b_log

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # Construct column-major strided views via transpose of dense transposed storage
        a_col = _rocm_cast(a_in_np.T.copy(), dtype).transpose(1, 0).sync()
        b_col = _rocm_cast(b_in_np.T.copy(), dtype).transpose(1, 0).sync()
        jt.clean()
        out = hipblas_mm(a_col, b_col, trans_a, trans_b)
        ops = _rocm_graph_op_names()
        assert "hipblas_matmul" in ops and "contiguous" not in ops, ops
        out.sync()
        assert out.location() == "device"
        np.testing.assert_allclose(out.cast("float32").numpy(), a_log @ b_log, rtol=tol, atol=tol)


@pytest.mark.parametrize("flattenable", [True, False])
def test_hipblas_rank3_flattenable_and_non_flattenable(flattenable):
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10303 + int(flattenable))
    b_sz, m, k, n = 3, 8, 24, 15
    w_np = (rng.standard_normal((k, n)) * 0.25).astype(np.float32)

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        w = _rocm_cast(w_np, "float32")
        if flattenable:
            raw = np.full((b_sz, m, k + 5), np.nan, dtype=np.float32)
            logical = (rng.standard_normal((b_sz, m, k)) * 0.25).astype(np.float32)
            raw[:, :, :k] = logical
            x = _rocm_cast(raw, "float32")[:, :, :k].sync()
        else:
            raw = (rng.standard_normal((b_sz, m + 1, k)) * 0.25).astype(np.float32)
            logical = raw[:, :m, :]
            x = _rocm_cast(raw, "float32")[:, :m, :].sync()

        jt.clean()
        out = hipblas_mm(x, w, False, False)
        ops = _rocm_graph_op_names()
        assert "hipblas_matmul" in ops, ops
        if flattenable:
            assert "contiguous" not in ops, ops
        else:
            assert "contiguous" in ops, ops
        out.sync()
        assert out.location() == "device"
        np.testing.assert_allclose(out.numpy(), logical @ w_np, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("offset_elems", [0, 1, 3, 8])
def test_hipblas_aligned_and_unaligned_half_offsets(dtype, offset_elems):
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10404 + offset_elems)
    tol = _rocm_tol(dtype)
    m, k, n = 16, 32, 24
    a_np = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b_np = (rng.standard_normal((k, n)) * 0.2).astype(np.float32)
    expected = a_np @ b_np

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # 1) Dense subviews at element offsets 0, 1, 3, 8
        a_buf = np.full((offset_elems + m * k + 7,), np.nan, dtype=np.float32)
        b_buf = np.full((offset_elems + k * n + 7,), np.nan, dtype=np.float32)
        a_buf[offset_elems:offset_elems + m * k] = a_np.reshape(-1)
        b_buf[offset_elems:offset_elems + k * n] = b_np.reshape(-1)
        a_v = _rocm_cast(a_buf, dtype)[offset_elems:offset_elems + m * k].view((m, k)).sync()
        b_v = _rocm_cast(b_buf, dtype)[offset_elems:offset_elems + k * n].view((k, n)).sync()
        out = hipblas_mm(a_v, b_v, False, False).sync()
        assert out.location() == "device"
        np.testing.assert_allclose(out.cast("float32").numpy(), expected, rtol=tol, atol=tol)

        # 2) Pitched (non-contiguous) matrix at the same offsets:
        #    offsets 0, 8 stay 16B-aligned -> direct consumption (no contiguous);
        #    offsets 1, 3 violate 16B alignment -> materialize via contiguous.
        ld_a = k + 8
        ap_buf = np.full((offset_elems + m * ld_a + 7,), np.nan, dtype=np.float32)
        ap_2d = np.full((m, ld_a), np.nan, dtype=np.float32)
        ap_2d[:, :k] = a_np
        ap_buf[offset_elems:offset_elems + m * ld_a] = ap_2d.reshape(-1)
        a_pitched = _rocm_cast(ap_buf, dtype)._strided_view((m, k), (ld_a, 1), offset_elems).sync()
        b_dense = _rocm_cast(b_np, dtype)
        jt.clean()
        out_p = hipblas_mm(a_pitched, b_dense, False, False)
        ops_p = _rocm_graph_op_names()
        assert "hipblas_matmul" in ops_p, ops_p
        if (offset_elems * 2) % 16 == 0:
            assert "contiguous" not in ops_p, (offset_elems, ops_p)
        else:
            assert "contiguous" in ops_p, (offset_elems, ops_p)
        out_p.sync()
        assert out_p.location() == "device"
        np.testing.assert_allclose(out_p.cast("float32").numpy(), expected, rtol=tol, atol=tol)


def test_hipblas_broadcast_overlapping_and_empty_contractions():
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10505)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # Zero-stride broadcast & overlapping window views must materialize safely
        row = _rocm_cast(rng.standard_normal((1, 16)) * 0.25, "float32")
        a_bcast = row._strided_view((6, 16), (0, 1), 0).sync()
        w = _rocm_cast(rng.standard_normal((16, 12)) * 0.25, "float32")
        out_bc = hipblas_mm(a_bcast, w, False, False).sync()
        np.testing.assert_allclose(out_bc.numpy(), a_bcast.numpy() @ w.numpy(), rtol=2e-4, atol=2e-4)

        vec = _rocm_cast(rng.standard_normal((32,)) * 0.25, "float32")
        a_ov = vec._strided_view((6, 16), (1, 1), 0).sync()
        out_ov = hipblas_mm(a_ov, w, False, False).sync()
        np.testing.assert_allclose(out_ov.numpy(), a_ov.numpy() @ w.numpy(), rtol=2e-4, atol=2e-4)

        # Empty output (M=0, N=0) and empty contraction (K=0 -> zero-filled)
        for shape_a, shape_b in (((0, 8), (8, 5)), ((4, 8), (8, 0)), ((4, 0), (0, 5))):
            ae = jt.zeros(shape_a, dtype="float32").sync()
            be = jt.zeros(shape_b, dtype="float32").sync()
            ye = hipblas_mm(ae, be, False, False).sync()
            assert list(ye.shape) == [shape_a[0], shape_b[1]]
            if shape_a[0] > 0 and shape_b[1] > 0:
                np.testing.assert_array_equal(ye.numpy(), np.zeros((shape_a[0], shape_b[1]), dtype=np.float32))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_hipblas_half_fp32_accumulation_parity(dtype):
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10606)
    m, k, n = 8, 512, 8
    # Choose magnitude where FP16 accumulation would lose precision/overflow while FP32 acc stays accurate
    a_np = (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
    b_np = (rng.standard_normal((k, n)) * 0.5).astype(np.float32)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        a_v = _rocm_cast(a_np.T.copy(), dtype).transpose(1, 0).sync()
        b_v = _rocm_cast(b_np, dtype)
        out = hipblas_mm(a_v, b_v, False, False).sync()
        expected = a_v.cast("float32").numpy() @ b_v.cast("float32").numpy()
        np.testing.assert_allclose(out.cast("float32").numpy(), expected, rtol=3e-2, atol=5e-2)

        out_f32 = hipblas_mm(a_v, b_v, False, False, True).sync()
        assert out_f32.dtype == "float32"
        np.testing.assert_allclose(out_f32.numpy(), expected, rtol=3e-2, atol=5e-2)


def test_hipblas_first_and_second_derivatives_with_strided_cotangents():
    hipblas_mm = _rocm_hipblas_op()
    rng = np.random.default_rng(10707)
    m, k, n = 10, 14, 12
    a_np = (rng.standard_normal((m, k + 4)) * 0.25).astype(np.float32)
    b_np = (rng.standard_normal((n, k)) * 0.25).astype(np.float32)
    cot_np = (rng.standard_normal((n, m)) * 0.25).astype(np.float32)
    u_np = (rng.standard_normal((m, k + 4)) * 0.25).astype(np.float32)

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        a = jt.array(a_np).start_grad()
        b = jt.array(b_np).start_grad()
        cot = jt.array(cot_np).stop_grad().transpose(1, 0)  # strided [m, n]
        u = jt.array(u_np).stop_grad()
        y = hipblas_mm(a[:, :k], b, False, True)
        ga, gb = jt.grad((y * cot).sum(), [a, b])
        # Second derivative through transposed/strided cotangent path
        g2_b = jt.grad((ga * u).sum(), b).sync()
        ga.sync(); gb.sync()

        ar = jt.array(a_np).start_grad()
        br = jt.array(b_np).start_grad()
        yr = jt.matmul(ar[:, :k].contiguous(), br.transpose(1, 0).contiguous())
        gar, gbr = jt.grad((yr * cot.contiguous()).sum(), [ar, br])
        g2_br = jt.grad((gar * u).sum(), br).sync()
        gar.sync(); gbr.sync()

        np.testing.assert_allclose(ga.numpy(), gar.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(gb.numpy(), gbr.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(g2_b.numpy(), g2_br.numpy(), rtol=2e-4, atol=2e-4)
