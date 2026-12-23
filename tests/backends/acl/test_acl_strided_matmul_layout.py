"""Regression tests for native strided matmul / bmm / addmm / linear on Ascend ACL."""

import numpy as np
import pytest
import jittor as jt
from jittor import nn


def _require_acl():
    if not getattr(jt.compiler, "has_acl", False):
        pytest.skip("Ascend ACL backend not available")


def _max_abs_diff(a, b):
    return float(np.max(np.abs(a.float32().numpy() - b.float32().numpy())))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_acl_4d_attention_strided_views_fwd_and_bwd(dtype):
    """Rank-4 sequence-major Q @ K^T and P @ V run directly and match dense reference in fwd+bwd."""
    _require_acl()
    atol = 1e-5 if dtype == "float32" else 2e-2
    rtol = 1e-4 if dtype == "float32" else 2e-2

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(11)
        q_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)
        k_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)
        v_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)
        g_np = rng.standard_normal((2, 4, 32, 16)).astype(np.float32)

        q_raw = jt.array(q_np).cast(dtype)
        k_raw = jt.array(k_np).cast(dtype)
        v_raw = jt.array(v_np).cast(dtype)
        q_ref = jt.array(q_np).cast(dtype)
        k_ref = jt.array(k_np).cast(dtype)
        v_ref = jt.array(v_np).cast(dtype)
        g = jt.array(g_np).cast(dtype)
        jt.sync_all(True)

        B, S, H, D = 2, 32, 4, 16
        q_v = q_raw._strided_view([B, H, S, D], [S * H * D, D, H * D, 1], 0)
        k_v = k_raw._strided_view([B, H, D, S], [S * H * D, D, 1, H * D], 0)
        v_v = v_raw._strided_view([B, H, S, D], [S * H * D, D, H * D, 1], 0)
        assert not q_v._storage_is_contiguous()
        assert not k_v._storage_is_contiguous()
        assert not v_v._storage_is_contiguous()

        scores = jt.matmul(q_v, k_v)
        out = jt.matmul(scores, v_v)
        loss = (out.float32() * g.float32()).sum()
        dq, dk, dv = jt.grad(loss, [q_v, k_v, v_v])

        q_c = q_ref.transpose(0, 2, 1, 3).contiguous()
        k_c = k_ref.transpose(0, 2, 3, 1).contiguous()
        v_c = v_ref.transpose(0, 2, 1, 3).contiguous()
        scores_ref = jt.matmul(q_c, k_c)
        out_ref = jt.matmul(scores_ref, v_c)
        loss_ref = (out_ref.float32() * g.float32()).sum()
        dq_ref, dk_ref, dv_ref = jt.grad(loss_ref, [q_c, k_c, v_c])
        jt.sync_all(True)

        for got, exp in ((out, out_ref), (dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
            exp_scale = float(np.max(np.abs(exp.float32().numpy())))
            assert _max_abs_diff(got, exp) <= atol + rtol * exp_scale


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_acl_2d_and_3d_sliced_offset_matmul_linear_addmm(dtype):
    """Sliced views with zero and non-zero storage offsets match dense reference bit-exactly."""
    _require_acl()

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(23)
        big = jt.array(rng.standard_normal((64, 192)).astype(np.float32)).cast(dtype)
        rhs = jt.array(rng.standard_normal((64, 48)).astype(np.float32)).cast(dtype)
        w_big = jt.array(rng.standard_normal((48, 128)).astype(np.float32)).cast(dtype)
        b_big = jt.array(rng.standard_normal((96,)).astype(np.float32)).cast(dtype)
        jt.sync_all(True)

        a0 = big._strided_view([64, 64], [192, 1], 0)
        a1 = big._strided_view([64, 64], [192, 1], 32)
        w_s = w_big._strided_view([48, 64], [128, 1], 16)
        b_s = b_big._strided_view([48], [2], 0)
        assert not a0._storage_is_contiguous()
        assert not a1._storage_is_contiguous()
        assert a1._storage_offset() == 32
        assert not w_s._storage_is_contiguous()
        assert not b_s._storage_is_contiguous()

        for a_view in (a0, a1):
            y_mm = jt.matmul(a_view, rhs)
            y_mm_ref = jt.matmul(a_view.contiguous(), rhs)
            y_lin = nn.linear(a_view, w_s, b_s)
            y_lin_ref = nn.linear(a_view.contiguous(), w_s.contiguous(), b_s.contiguous())
            y_addmm = jt.core.ops.mapped_matmul(a_view, rhs, False, False, False, [b_s])
            y_addmm_ref = jt.core.ops.mapped_matmul(
                a_view.contiguous(), rhs, False, False, False, [b_s.contiguous()]
            )
            jt.sync_all(True)

            assert _max_abs_diff(y_mm, y_mm_ref) == 0.0
            assert _max_abs_diff(y_lin, y_lin_ref) == 0.0
            assert _max_abs_diff(y_addmm, y_addmm_ref) == 0.0

        b3_big = jt.array(rng.standard_normal((4, 32, 128)).astype(np.float32)).cast(dtype)
        b3_rhs = jt.array(rng.standard_normal((4, 64, 48)).astype(np.float32)).cast(dtype)
        jt.sync_all(True)
        b3_s = b3_big._strided_view([4, 32, 64], [32 * 128, 128, 1], 16)
        assert not b3_s._storage_is_contiguous()

        y3_bmm = nn.bmm(b3_s, b3_rhs)
        y3_bmm_ref = nn.bmm(b3_s.contiguous(), b3_rhs)
        y3_lin = nn.linear(b3_s, w_s, b_s)
        y3_lin_ref = nn.linear(b3_s.contiguous(), w_s.contiguous(), b_s.contiguous())
        jt.sync_all(True)

        assert _max_abs_diff(y3_bmm, y3_bmm_ref) == 0.0
        assert _max_abs_diff(y3_lin, y3_lin_ref) == 0.0


def test_acl_strided_matmul_broadcast_and_unsupported_fallbacks():
    """Broadcast stride-0 views, non-unit strides on both axes, and rank-5 views all stay exact."""
    _require_acl()

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(37)
        a3 = jt.array(rng.standard_normal((1, 16, 32)).astype(np.float32))
        b3 = jt.array(rng.standard_normal((4, 32, 24)).astype(np.float32))
        y3 = jt.matmul(a3, b3)
        y3_ref = jt.matmul(a3.broadcast((4, 16, 32)).contiguous(), b3)

        a4 = jt.array(rng.standard_normal((1, 4, 16, 32)).astype(np.float32))
        b4 = jt.array(rng.standard_normal((2, 1, 32, 24)).astype(np.float32))
        y4 = jt.matmul(a4, b4)
        y4_ref = jt.matmul(
            a4.broadcast((2, 4, 16, 32)).contiguous(),
            b4.broadcast((2, 4, 32, 24)).contiguous(),
        )

        x_big = jt.array(rng.standard_normal((48, 64)).astype(np.float32))
        wf = jt.array(rng.standard_normal((32, 16)).astype(np.float32))
        jt.sync_all(True)
        xs = x_big._strided_view([24, 32], [128, 2], 0)
        ys = jt.matmul(xs, wf)
        ys_ref = jt.matmul(xs.contiguous(), wf)

        a5_raw = jt.array(rng.standard_normal((2, 3, 2, 8, 16)).astype(np.float32))
        b5 = jt.array(rng.standard_normal((2, 2, 3, 16, 12)).astype(np.float32))
        jt.sync_all(True)
        a5 = a5_raw._strided_view([2, 2, 3, 8, 16], [3 * 2 * 8 * 16, 8 * 16, 2 * 8 * 16, 16, 1], 0)
        y5 = jt.matmul(a5, b5)
        y5_ref = jt.matmul(a5.contiguous(), b5)

        jt.sync_all(True)
        for got, exp in ((y3, y3_ref), (y4, y4_ref), (ys, ys_ref), (y5, y5_ref)):
            assert _max_abs_diff(got, exp) <= 1e-5


def test_acl_strided_mapped_matmul_avoids_contiguous_copy():
    """Verify strided 2D/4D views enter MappedMatmulOp directly without ContiguousOp materialization."""
    _require_acl()

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        B, S, H, D = 2, 32, 4, 16
        q_raw = jt.randn((B, S, H, D), dtype="bfloat16")
        k_raw = jt.randn((B, S, H, D), dtype="bfloat16")
        big = jt.randn((64, 128), dtype="bfloat16")
        w = jt.randn((64, 64), dtype="bfloat16")
        bias = jt.randn((64,), dtype="bfloat16")
        jt.sync_all(True)

        qv = q_raw._strided_view([B, H, S, D], [S * H * D, D, H * D, 1], 0)
        kv = k_raw._strided_view([B, H, D, S], [S * H * D, D, 1, H * D], 0)
        av = big._strided_view([64, 64], [128, 1], 16)

        y4 = jt.matmul(qv, kv)
        y2 = nn.linear(av, w, bias)
        assert y4._producer_op() == "mapped_matmul"
        assert y2._producer_op() == "mapped_matmul"
        y4_ref = jt.matmul(qv.contiguous(), kv.contiguous())
        y2_ref = nn.linear(av.contiguous(), w, bias)
        jt.sync_all(True)
        assert _max_abs_diff(y4, y4_ref) == 0.0
        assert _max_abs_diff(y2, y2_ref) == 0.0
