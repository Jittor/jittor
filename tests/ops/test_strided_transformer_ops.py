# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""CUDA regression tests for native strided consumption in hot Transformer ops."""

import numpy as np
import pytest
import jittor as jt
import jittor.nn as nn

from _helpers import capability


def _require_cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA is unavailable in this build")


def _dump_op_list():
    return [
        entry.split(",", 1)[1].split("->", 1)[0].strip()
        for entry in jt.dump_all_graphs().nodes_info
        if entry.startswith("Op(")
    ]


def _cast_var(arr_f32, dtype):
    v = jt.array(arr_f32.astype(np.float32))
    if dtype == "float16":
        return v.float16().sync()
    if dtype == "bfloat16":
        return v.bfloat16().sync()
    return v.sync()


def _as_f32(var):
    return var.cast("float32").numpy()


def _norm_tol(dtype):
    if dtype == "float32":
        return (1e-4, 1e-4)
    if dtype == "float16":
        return (5e-3, 5e-3)
    return (2e-2, 2e-2)


def _make_nan_pitched_3d(rng, b, s, h, pad_cols, offset_elems, dtype):
    """Create a 3D view [b, s, h] inside a NaN-padded buffer with an element offset."""
    stride_s = h + pad_cols
    stride_b = (s + 1) * stride_s
    total = offset_elems + b * stride_b + 7
    buf = np.full((total,), np.nan, dtype=np.float32)
    logical = (rng.standard_normal((b, s, h)) * 0.5).astype(np.float32)
    for bi in range(b):
        for si in range(s):
            start = offset_elems + bi * stride_b + si * stride_s
            buf[start:start + h] = logical[bi, si]
    base = _cast_var(buf, dtype)
    view = base._strided_view((b, s, h), (stride_b, stride_s, 1), offset_elems).sync()
    return base, view, _cast_var(logical, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("hidden,pad_cols,offset", [
    (64, 8, 0),
    (128, 16, 16),
    (256, 8, 8),
    (512, 16, 0),
    (1024, 8, 8),
    (2560, 16, 0),
    (77, 5, 3),
    (1, 3, 2),
])
def test_fast_rms_norm_strided_views_and_zero_copy(dtype, hidden, pad_cols, offset):
    _require_cuda()
    rng = np.random.default_rng(1000 + hidden + offset)
    rtol, atol = _norm_tol(dtype)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        _, x_view, x_dense = _make_nan_pitched_3d(rng, 3, 5, hidden, pad_cols, offset, dtype)
        w_np = (rng.standard_normal((hidden,)) * 0.3 + 1.0).astype(np.float32)
        w_dense = _cast_var(w_np, dtype)

        for rbw in (True, False):
            jt.clean()
            y_view = jt.ops.fast_rms_norm(x_view, w_dense, 1e-6, rbw)
            ops = _dump_op_list()
            assert "fast_rms_norm" in ops, ops
            assert "contiguous" not in ops, ops
            y_view.sync()

            y_ref = jt.ops.fast_rms_norm(x_dense, w_dense, 1e-6, rbw).sync()
            got = _as_f32(y_view)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, _as_f32(y_ref), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_fast_rms_norm_qkv_transposed_broadcast_nonunit_and_fallback(dtype):
    _require_cuda()
    rng = np.random.default_rng(2026)
    rtol, atol = _norm_tol(dtype)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # 1) QKV packed slice + transpose (0, 2, 1, 3)
        qkv_np = (rng.standard_normal((2, 17, 3, 4, 128)) * 0.4).astype(np.float32)
        qkv = _cast_var(qkv_np, dtype)
        w_np = (rng.standard_normal((128,)) * 0.2 + 1.0).astype(np.float32)
        w = _cast_var(w_np, dtype)
        q_view = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3).sync()
        q_dense = q_view.contiguous().sync()

        jt.clean()
        y_q = jt.ops.fast_rms_norm(q_view, w, 1e-6)
        ops = _dump_op_list()
        assert "fast_rms_norm" in ops and "contiguous" not in ops, ops
        y_q.sync()
        y_q_ref = jt.ops.fast_rms_norm(q_dense, w, 1e-6).sync()
        np.testing.assert_allclose(_as_f32(y_q), _as_f32(y_q_ref), rtol=rtol, atol=atol)

        # 2) Zero-stride broadcast outer dims + strided 1D weight (w[::2] & zero-stride weight)
        row_np = (rng.standard_normal((1, 1, 64)) * 0.5).astype(np.float32)
        row_v = _cast_var(row_np, dtype)
        x_bcast = row_v._strided_view((4, 6, 64), (0, 0, 1), 0).sync()
        w_buf = np.full((129,), np.nan, dtype=np.float32)
        w64_np = (rng.standard_normal((64,)) * 0.2 + 1.0).astype(np.float32)
        w_buf[1::2] = w64_np
        w_strided = _cast_var(w_buf, dtype)._strided_view((64,), (2,), 1).sync()
        w_bcast = _cast_var(np.array([1.25], dtype=np.float32), dtype)._strided_view((64,), (0,), 0).sync()

        for wt in (w_strided, w_bcast):
            jt.clean()
            yb = jt.ops.fast_rms_norm(x_bcast, wt, 1e-6)
            ops = _dump_op_list()
            assert "fast_rms_norm" in ops and "contiguous" not in ops, ops
            yb.sync()
            yb_ref = jt.ops.fast_rms_norm(x_bcast.contiguous(), wt.contiguous(), 1e-6).sync()
            np.testing.assert_allclose(_as_f32(yb), _as_f32(yb_ref), rtol=rtol, atol=atol)

        # 3) Non-unit positive inner stride (transposed last two dims)
        mat_np = (rng.standard_normal((3, 40, 19)) * 0.5).astype(np.float32)
        mat = _cast_var(mat_np, dtype)
        mat_t = mat.transpose(0, 2, 1).sync()
        w40 = _cast_var((rng.standard_normal((40,)) * 0.2 + 1.0).astype(np.float32), dtype)
        jt.clean()
        yt = jt.ops.fast_rms_norm(mat_t, w40, 1e-6)
        ops = _dump_op_list()
        assert "fast_rms_norm" in ops and "contiguous" not in ops, ops
        yt.sync()
        yt_ref = jt.ops.fast_rms_norm(mat_t.contiguous(), w40, 1e-6).sync()
        np.testing.assert_allclose(_as_f32(yt), _as_f32(yt_ref), rtol=rtol, atol=atol)

        # 4) Empty strided tensor & negative-stride safe fallback
        empty_v = q_view[:0].sync()
        y_empty = jt.ops.fast_rms_norm(empty_v, w, 1e-6).sync()
        assert list(y_empty.shape) == [0, 4, 17, 128]

        neg_v = q_view[:, :, ::-1, :].sync()
        y_neg = jt.ops.fast_rms_norm(neg_v, w, 1e-6).sync()
        y_neg_ref = jt.ops.fast_rms_norm(neg_v.contiguous(), w, 1e-6).sync()
        np.testing.assert_allclose(_as_f32(y_neg), _as_f32(y_neg_ref), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("hidden,pad_cols,offset", [
    (64, 8, 0),
    (128, 16, 8),
    (256, 8, 0),
    (512, 16, 16),
    (1024, 8, 0),
    (2560, 16, 0),
    (77, 5, 3),
    (1, 3, 1),
])
def test_fast_layer_norm_strided_views_and_zero_copy(dtype, hidden, pad_cols, offset):
    _require_cuda()
    rng = np.random.default_rng(3000 + hidden + offset)
    rtol, atol = _norm_tol(dtype)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        _, x_view, x_dense = _make_nan_pitched_3d(rng, 3, 5, hidden, pad_cols, offset, dtype)
        w_dense = _cast_var((rng.standard_normal((hidden,)) * 0.3 + 1.0).astype(np.float32), dtype)
        b_dense = _cast_var((rng.standard_normal((hidden,)) * 0.1).astype(np.float32), dtype)

        for args_v, args_d in (
            ((x_view, 1e-5), (x_dense, 1e-5)),
            ((x_view, w_dense, 1e-5), (x_dense, w_dense, 1e-5)),
            ((x_view, w_dense, b_dense, 1e-5), (x_dense, w_dense, b_dense, 1e-5)),
        ):
            jt.clean()
            yv = jt.ops.fast_layer_norm(*args_v)
            ops = _dump_op_list()
            assert "fast_layer_norm" in ops and "contiguous" not in ops, ops
            yv.sync()
            yd = jt.ops.fast_layer_norm(*args_d).sync()
            got = _as_f32(yv)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, _as_f32(yd), rtol=rtol, atol=atol)


def test_fast_layer_norm_strided_fp64_overflow_empty_and_strided_params():
    _require_cuda()
    rng = np.random.default_rng(4040)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # FP64 overflow fallback on large values (1e20^2 = 1e40 > FLT_MAX) across
        # subwarp (H=128), block-vec4 (H=1024), and unaligned warp/block (H=77).
        for hidden, pad in ((128, 16), (1024, 16), (77, 5)):
            vals = (rng.standard_normal((2, 4, hidden)) * 1e20).astype(np.float32)
            buf = np.full((2, 4, hidden + pad), np.nan, dtype=np.float32)
            buf[:, :, :hidden] = vals
            xv = jt.array(buf)._strided_view((2, 4, hidden), (4 * (hidden + pad), hidden + pad, 1), 0).sync()
            xd = jt.array(vals).sync()
            wv = jt.ones((hidden,), dtype="float32").sync()
            bv = jt.zeros((hidden,), dtype="float32").sync()
            yv = jt.ops.fast_layer_norm(xv, wv, bv, 1e-5).sync()
            yd = jt.ops.fast_layer_norm(xd, wv, bv, 1e-5).sync()
            got = yv.numpy()
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, yd.numpy(), rtol=1e-4, atol=1e-4)

        # Strided weight & bias + non-unit inner stride + zero-stride outer broadcast
        base_np = (rng.standard_normal((3, 32, 12)) * 0.5).astype(np.float32)
        xt = jt.array(base_np).transpose(0, 2, 1).sync()
        wb_buf = np.full((64,), np.nan, dtype=np.float32)
        wb_buf[::2] = rng.standard_normal((32,)).astype(np.float32) + 1.0
        wb_buf[1::2] = rng.standard_normal((32,)).astype(np.float32) * 0.1
        wb = jt.array(wb_buf).sync()
        w_s = wb._strided_view((32,), (2,), 0).sync()
        b_s = wb._strided_view((32,), (2,), 1).sync()
        jt.clean()
        ys = jt.ops.fast_layer_norm(xt, w_s, b_s, 1e-5)
        ops = _dump_op_list()
        assert "fast_layer_norm" in ops and "contiguous" not in ops, ops
        ys.sync()
        ys_ref = jt.ops.fast_layer_norm(xt.contiguous(), w_s.contiguous(), b_s.contiguous(), 1e-5).sync()
        np.testing.assert_allclose(ys.numpy(), ys_ref.numpy(), rtol=1e-4, atol=1e-4)

        # Empty hidden == 0 & empty batch == 0 on strided views
        e0 = jt.array(base_np)[:, :, :0].sync()
        ye0 = jt.ops.fast_layer_norm(e0, 1e-5).sync()
        assert list(ye0.shape) == [3, 32, 0]
        eb0 = jt.array(base_np)[:0, :, :].transpose(0, 2, 1).sync()
        yeb0 = jt.ops.fast_layer_norm(eb0, 1e-5).sync()
        assert list(yeb0.shape) == [0, 12, 32]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("is_log", [False, True])
def test_fast_softmax_and_bwd_strided_autograd_and_second_deriv(dtype, is_log):
    _require_cuda()
    rng = np.random.default_rng(5050 + int(is_log))
    rtol, atol = _norm_tol(dtype)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        # 1) NaN-padded pitched outer view + strided transposed dout
        _, x_view, x_dense = _make_nan_pitched_3d(rng, 2, 9, 64, 12, 4, dtype)
        x_base_t = _cast_var(rng.standard_normal((2, 9, 76)).astype(np.float32) * 0.5, dtype).start_grad()
        xv = x_base_t[:, :, :64]
        g_raw = _cast_var(rng.standard_normal((2, 64, 9)).astype(np.float32) * 0.2, dtype).stop_grad()
        g_strided = g_raw.transpose(0, 2, 1)  # non-contiguous dout

        jt.clean()
        y = jt.ops.fast_softmax(xv, -1, is_log)
        ops_fwd = _dump_op_list()
        assert "fast_softmax" in ops_fwd and "contiguous" not in ops_fwd, ops_fwd
        y.sync()

        # Backward with strided dout (non-unit inner stride)
        jt.clean()
        y2 = jt.ops.fast_softmax(xv, -1, is_log)
        dx = jt.ops.fast_softmax_bwd(y2, g_strided, -1, is_log)
        ops_bwd = _dump_op_list()
        assert "fast_softmax_bwd" in ops_bwd and "contiguous" not in ops_bwd, ops_bwd
        dx.sync()

        y_ref = jt.ops.fast_softmax(xv.contiguous(), -1, is_log).sync()
        dx_ref = jt.ops.fast_softmax_bwd(y_ref, g_strided.contiguous(), -1, is_log).sync()
        np.testing.assert_allclose(_as_f32(y), _as_f32(y_ref), rtol=rtol, atol=atol)
        np.testing.assert_allclose(_as_f32(dx), _as_f32(dx_ref), rtol=rtol, atol=atol)

        # 2) Transposed input (non-unit inner stride) fwd + autograd
        x_src = _cast_var(rng.standard_normal((2, 32, 17)).astype(np.float32) * 0.5, dtype).start_grad()
        xt = x_src.transpose(0, 2, 1)
        yt = jt.ops.fast_softmax(xt, -1, is_log)
        gt = _cast_var(rng.standard_normal((2, 17, 32)).astype(np.float32) * 0.2, dtype).stop_grad()
        gx = jt.grad((yt * gt).sum(), x_src).sync()

        x_src_d = x_src.detach().clone().start_grad()
        yt_d = jt.ops.fast_softmax(x_src_d.transpose(0, 2, 1).contiguous(), -1, is_log)
        gx_ref = jt.grad((yt_d * gt).sum(), x_src_d).sync()
        np.testing.assert_allclose(_as_f32(gx), _as_f32(gx_ref), rtol=rtol, atol=atol)

        # 3) Second-order derivative on strided input (float32)
        if dtype == "float32":
            x2 = jt.array(rng.standard_normal((2, 16, 8)).astype(np.float32) * 0.3).start_grad()
            v2 = jt.array(rng.standard_normal((2, 8, 16)).astype(np.float32) * 0.3).stop_grad()
            w2 = jt.array(rng.standard_normal((2, 16, 8)).astype(np.float32) * 0.3).stop_grad()
            y_s = jt.ops.fast_softmax(x2.transpose(0, 2, 1), -1, is_log)
            g1 = jt.grad((y_s * v2).sum(), x2)
            g2 = jt.grad((g1 * w2).sum(), x2).sync()

            x2d = x2.detach().clone().start_grad()
            y_d = jt.ops.fast_softmax(x2d.transpose(0, 2, 1).contiguous(), -1, is_log)
            g1d = jt.grad((y_d * v2).sum(), x2d)
            g2d = jt.grad((g1d * w2).sum(), x2d).sync()
            np.testing.assert_allclose(g2.numpy(), g2d.numpy(), rtol=1e-4, atol=1e-4)

        # 4) Check NaN-padded view doesn't touch padding
        y_nan = jt.ops.fast_softmax(x_view, -1, is_log).sync()
        y_nan_ref = jt.ops.fast_softmax(x_dense, -1, is_log).sync()
        assert np.isfinite(_as_f32(y_nan)).all()
        np.testing.assert_allclose(_as_f32(y_nan), _as_f32(y_nan_ref), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_sdpa_decode_strided_kv_cache_edge_cases_and_zero_copy(dtype):
    _require_cuda()
    rng = np.random.default_rng(6060)
    rtol, atol = _norm_tol(dtype)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        # 1) Transposed KV cache [B, S, Hkv, D] -> [B, Hkv, S, D] with GQA & NaN-padded S capacity
        B, Hq, Hkv, S_cap, S_used, D = 2, 8, 2, 64, 37, 128
        q = _cast_var(rng.standard_normal((B, Hq, 1, D)).astype(np.float32) * 0.2, dtype)
        k_buf = np.full((B, S_cap, Hkv, D), np.nan, dtype=np.float32)
        v_buf = np.full((B, S_cap, Hkv, D), np.nan, dtype=np.float32)
        k_buf[:, :S_used] = rng.standard_normal((B, S_used, Hkv, D)).astype(np.float32) * 0.2
        v_buf[:, :S_used] = rng.standard_normal((B, S_used, Hkv, D)).astype(np.float32) * 0.2
        k_cache = _cast_var(k_buf, dtype)
        v_cache = _cast_var(v_buf, dtype)
        k_view = k_cache[:, :S_used, :, :].transpose(0, 2, 1, 3).sync()
        v_view = v_cache[:, :S_used, :, :].transpose(0, 2, 1, 3).sync()

        # Strided bool mask
        mask_raw = jt.array(rng.random((B, S_cap, 1, 1)) > 0.2).sync()
        mask_raw[:, 0, :, :] = True
        mask_view = mask_raw[:, :S_used, :, :].transpose(0, 2, 3, 1).sync()  # [B, 1, 1, S_used]

        jt.clean()
        out_view = jt.ops.sdpa_decode(q, k_view, v_view, mask_view, 0.0)
        ops = _dump_op_list()
        assert "sdpa_decode" in ops and "contiguous" not in ops, ops
        out_view.sync()

        out_ref = jt.ops.sdpa_decode(q, k_view.contiguous(), v_view.contiguous(), mask_view.contiguous(), 0.0).sync()
        got = _as_f32(out_view)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, _as_f32(out_ref), rtol=rtol, atol=atol)

        # 2) B=1 with unaligned outer stride on size-1 dim (verifies size-1 stride zeroing) & D=1 strided view
        q1_raw = _cast_var(rng.standard_normal((1, 4, 1, 128)).astype(np.float32) * 0.2, dtype)
        q1 = q1_raw._strided_view((1, 4, 1, 128), (777, 128, 333, 1), 0).sync()
        k1 = k_view[:1].sync()
        v1 = v_view[:1].sync()
        jt.clean()
        o1 = jt.ops.sdpa_decode(q1, k1, v1, 0.0)
        ops1 = _dump_op_list()
        assert "sdpa_decode" in ops1 and "contiguous" not in ops1, ops1
        o1.sync()
        o1_ref = jt.ops.sdpa_decode(q1.contiguous(), k1.contiguous(), v1.contiguous(), 0.0).sync()
        np.testing.assert_allclose(_as_f32(o1), _as_f32(o1_ref), rtol=rtol, atol=atol)

        # 3) D=1 non-unit last stride must still be zero-copy and exact
        q_d1 = _cast_var(rng.standard_normal((2, 4, 1, 5)).astype(np.float32), dtype)[:, :, :, :1].sync()
        k_d1 = _cast_var(rng.standard_normal((2, 4, 11, 5)).astype(np.float32), dtype)[:, :, :, :1].sync()
        v_d1 = _cast_var(rng.standard_normal((2, 4, 11, 5)).astype(np.float32), dtype)[:, :, :, :1].sync()
        jt.clean()
        od1 = jt.ops.sdpa_decode(q_d1, k_d1, v_d1, 0.0)
        ops_d1 = _dump_op_list()
        assert "sdpa_decode" in ops_d1 and "contiguous" not in ops_d1, ops_d1
        od1.sync()
        od1_ref = jt.ops.sdpa_decode(q_d1.contiguous(), k_d1.contiguous(), v_d1.contiguous(), 0.0).sync()
        np.testing.assert_allclose(_as_f32(od1), _as_f32(od1_ref), rtol=rtol, atol=atol)

        # 4) Repeated KV heads unwrap on strided transposed KV cache via public SDPA
        # Form A (GQA Hkv=2): reshape inserts pending contiguous(finished_5D_expanded); unwrap drops it.
        jt.clean()
        o_rep = nn.scaled_dot_product_attention(
            q,
            k_view[:, :, None, :, :].expand(B, Hkv, Hq // Hkv, S_used, D).reshape(B, Hq, S_used, D),
            v_view[:, :, None, :, :].expand(B, Hkv, Hq // Hkv, S_used, D).reshape(B, Hq, S_used, D),
        )
        jt.gc()
        ops_rep = _dump_op_list()
        assert "sdpa_decode" in ops_rep and "contiguous" not in ops_rep, ops_rep
        o_rep.sync()
        o_rep_ref = jt.ops.sdpa_decode(q, k_view.contiguous(), v_view.contiguous(), 0.0).sync()
        np.testing.assert_allclose(_as_f32(o_rep), _as_f32(o_rep_ref), rtol=rtol, atol=atol)

        # Form B (MQA Hkv=1): direct reshape(finished_5D_expanded) with NO intervening contiguous (P2-1).
        k_mqa = k_view[:, :1, :, :].sync()
        v_mqa = v_view[:, :1, :, :].sync()
        k_exp_fin = k_mqa[:, :, None, :, :].expand(B, 1, Hq, S_used, D).sync()
        v_exp_fin = v_mqa[:, :, None, :, :].expand(B, 1, Hq, S_used, D).sync()
        jt.clean()
        o_mqa = nn.scaled_dot_product_attention(
            q,
            jt.ops.reshape(k_exp_fin, (B, Hq, S_used, D)),
            jt.ops.reshape(v_exp_fin, (B, Hq, S_used, D)),
        )
        jt.gc()
        ops_mqa = _dump_op_list()
        assert "sdpa_decode" in ops_mqa and "contiguous" not in ops_mqa, ops_mqa
        o_mqa.sync()
        o_mqa_ref = jt.ops.sdpa_decode(q, k_mqa.contiguous(), v_mqa.contiguous(), 0.0).sync()
        np.testing.assert_allclose(_as_f32(o_mqa), _as_f32(o_mqa_ref), rtol=rtol, atol=atol)


def test_sdpa_decode_large_batch_exceeds_grid_y_limit():
    _require_cuda()
    rng = np.random.default_rng(6161)
    B, Hq, Hkv, S, D = 65536, 1, 1, 8, 8
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        q0 = jt.array((rng.standard_normal((1, Hq, 1, D)) * 0.25).astype(np.float32)).sync()
        k0 = jt.array((rng.standard_normal((1, Hkv, S, D)) * 0.25).astype(np.float32)).sync()
        v0 = jt.array((rng.standard_normal((1, Hkv, S, D)) * 0.25).astype(np.float32)).sync()
        q = q0.expand(B, Hq, 1, D)
        k = k0.expand(B, Hkv, S, D)
        v = v0.expand(B, Hkv, S, D)

        jt.clean()
        out = nn.scaled_dot_product_attention(q, k, v)
        ops = _dump_op_list()
        assert "sdpa_decode" in ops and "contiguous" not in ops, ops
        out.sync()
        jt.sync_all(True)

        # NumPy FP32 exact reference for the broadcasted batch element
        qn, kn, vn = q0.numpy()[0, 0], k0.numpy()[0, 0], v0.numpy()[0, 0]
        scores = (qn @ kn.T) / np.sqrt(D)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        expected = probs @ vn
        got = out.numpy()
        assert got.shape == (B, Hq, 1, D)
        assert np.isfinite(got).all()
        for idx in (0, 1, 65534, 65535):
            np.testing.assert_allclose(got[idx, 0], expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("hidden,pitch,offset", [
    (128, 136, 1),
    (128, 129, 0),
    (128, 129, 1),
    (512, 520, 8),
    (1024, 1032, 3),
    (4096, 4097, 0),
])
def test_norm_and_softmax_vectorizable_width_alignment_regressions(dtype, hidden, pitch, offset):
    _require_cuda()
    rng = np.random.default_rng(6500 + hidden + pitch + offset)
    rtol, atol = _norm_tol(dtype)
    rows = 4
    pad_cols = pitch - hidden
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        _, x_view, x_dense = _make_nan_pitched_3d(rng, 2, rows, hidden, pad_cols, offset, dtype)
        w = _cast_var((rng.standard_normal((hidden,)) * 0.2 + 1.0).astype(np.float32), dtype)
        b = _cast_var((rng.standard_normal((hidden,)) * 0.1).astype(np.float32), dtype)

        with jt.no_grad():
            jt.clean()
            y_rms = jt.ops.fast_rms_norm(x_view, w, 1e-6)
            ops_rms = _dump_op_list()
            assert "fast_rms_norm" in ops_rms and "contiguous" not in ops_rms, ops_rms
            y_rms.sync()
            y_rms_ref = jt.ops.fast_rms_norm(x_dense, w, 1e-6).sync()
            assert np.isfinite(_as_f32(y_rms)).all()
            np.testing.assert_allclose(_as_f32(y_rms), _as_f32(y_rms_ref), rtol=rtol, atol=atol)

            jt.clean()
            y_ln = jt.ops.fast_layer_norm(x_view, w, b, 1e-5)
            ops_ln = _dump_op_list()
            assert "fast_layer_norm" in ops_ln and "contiguous" not in ops_ln, ops_ln
            y_ln.sync()
            y_ln_ref = jt.ops.fast_layer_norm(x_dense, w, b, 1e-5).sync()
            assert np.isfinite(_as_f32(y_ln)).all()
            np.testing.assert_allclose(_as_f32(y_ln), _as_f32(y_ln_ref), rtol=rtol, atol=atol)

        # Softmax forward + backward on NaN-padded offset view + misaligned NaN-padded dout
        _, g_view, g_dense = _make_nan_pitched_3d(rng, 2, rows, hidden, pad_cols, offset, dtype)
        jt.clean()
        y_sm = jt.ops.fast_softmax(x_view, -1, False)
        ops_sm = _dump_op_list()
        assert "fast_softmax" in ops_sm and "contiguous" not in ops_sm, ops_sm
        y_sm.sync()
        y_sm_ref = jt.ops.fast_softmax(x_dense, -1, False).sync()
        assert np.isfinite(_as_f32(y_sm)).all()
        np.testing.assert_allclose(_as_f32(y_sm), _as_f32(y_sm_ref), rtol=rtol, atol=atol)

        jt.clean()
        dx_sm = jt.ops.fast_softmax_bwd(y_sm, g_view, -1, False)
        ops_smb = _dump_op_list()
        assert "fast_softmax_bwd" in ops_smb and "contiguous" not in ops_smb, ops_smb
        dx_sm.sync()
        dx_sm_ref = jt.ops.fast_softmax_bwd(y_sm_ref, g_dense, -1, False).sync()
        assert np.isfinite(_as_f32(dx_sm)).all()
        np.testing.assert_allclose(_as_f32(dx_sm), _as_f32(dx_sm_ref), rtol=rtol, atol=atol)
        jt.sync_all(True)


@pytest.mark.parametrize("dtype,offsets", [
    ("float32", (1, 2, 3)),
    ("float16", (1, 3, 7)),
    ("bfloat16", (1, 3, 7)),
])
def test_norm_and_softmax_misaligned_param_and_dout_buffers(dtype, offsets):
    _require_cuda()
    rng = np.random.default_rng(6600 + len(dtype))
    rtol, atol = _norm_tol(dtype)
    hidden = 128
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        x_dense = _cast_var((rng.standard_normal((2, 5, hidden)) * 0.4).astype(np.float32), dtype)
        w_vals = (rng.standard_normal((hidden,)) * 0.2 + 1.0).astype(np.float32)
        b_vals = (rng.standard_normal((hidden,)) * 0.1).astype(np.float32)
        g_vals = (rng.standard_normal((2, 5, hidden)) * 0.2).astype(np.float32)
        w_dense = _cast_var(w_vals, dtype)
        b_dense = _cast_var(b_vals, dtype)
        g_dense = _cast_var(g_vals, dtype)

        for off in offsets:
            wb_buf = np.full((off + hidden + 9,), np.nan, dtype=np.float32)
            wb_buf[off:off + hidden] = w_vals
            w_mis = _cast_var(wb_buf, dtype)._strided_view((hidden,), (1,), off).sync()

            bb_buf = np.full((off + hidden + 9,), np.nan, dtype=np.float32)
            bb_buf[off:off + hidden] = b_vals
            b_mis = _cast_var(bb_buf, dtype)._strided_view((hidden,), (1,), off).sync()

            g_buf = np.full((off + 2 * 5 * hidden + 11,), np.nan, dtype=np.float32)
            g_buf[off:off + 2 * 5 * hidden] = g_vals.reshape(-1)
            g_mis = _cast_var(g_buf, dtype)._strided_view((2, 5, hidden), (5 * hidden, hidden, 1), off).sync()

            with jt.no_grad():
                yr = jt.ops.fast_rms_norm(x_dense, w_mis, 1e-6).sync()
                yr_ref = jt.ops.fast_rms_norm(x_dense, w_dense, 1e-6).sync()
                np.testing.assert_allclose(_as_f32(yr), _as_f32(yr_ref), rtol=rtol, atol=atol)

                yl_ref = jt.ops.fast_layer_norm(x_dense, w_dense, b_dense, 1e-5).sync()
                for w_case, b_case in ((w_mis, b_dense), (w_dense, b_mis), (w_mis, b_mis)):
                    yl = jt.ops.fast_layer_norm(x_dense, w_case, b_case, 1e-5).sync()
                    np.testing.assert_allclose(_as_f32(yl), _as_f32(yl_ref), rtol=rtol, atol=atol)

            y_sm = jt.ops.fast_softmax(x_dense, -1, False).sync()
            dx_mis = jt.ops.fast_softmax_bwd(y_sm, g_mis, -1, False).sync()
            dx_ref = jt.ops.fast_softmax_bwd(y_sm, g_dense, -1, False).sync()
            np.testing.assert_allclose(_as_f32(dx_mis), _as_f32(dx_ref), rtol=rtol, atol=atol)
        jt.sync_all(True)


@pytest.mark.parametrize("head_dim,is_causal", [(64, True), (64, False), (128, True), (48, False)])
def test_cuda_fp32_sdpa_strided_qkv_and_dout_fwdbwd_zero_copy(head_dim, is_causal, monkeypatch):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as f32_mod

    rng = np.random.default_rng(7070 + head_dim + int(is_causal))
    B, S, H, D = 2, 72, 4, head_dim
    C = H * D
    vjp_calls = []
    real_native_fwd = f32_mod._native_forward
    real_native_progs = f32_mod._native_vjp_programs

    def _traced_native_fwd(query, key, value, call):
        vjp_calls.append((tuple(query.shape), tuple(call.seq)))
        return real_native_fwd(query, key, value, call)

    prog_sources = []

    def _traced_native_progs(*args, **kwargs):
        res = real_native_progs(*args, **kwargs)
        prog_sources.append(res)
        return res

    monkeypatch.setattr(f32_mod, "_native_forward", _traced_native_fwd)
    monkeypatch.setattr(f32_mod, "_native_vjp_programs", _traced_native_progs)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        # Strided Q/K/V via QKV chunking + transpose + extra NaN padding columns
        qkv_buf = np.full((B, S, 3 * C + 12), np.nan, dtype=np.float32)
        qkv_data = (rng.standard_normal((B, S, 3 * C)) * 0.25).astype(np.float32)
        qkv_buf[:, :, :3 * C] = qkv_data
        qkv_var = jt.array(qkv_buf).start_grad()
        g_out_base = jt.array((rng.standard_normal((B, S, H, D)) * 0.2).astype(np.float32)).stop_grad()

        # Strided Q, K, V sharing backing storage AND strided dout via transpose(0, 2, 1, 3)
        qkv_var.sync()
        g_out_base.sync()
        q = qkv_var[:, :, :C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        k = qkv_var[:, :, C:2 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        v = qkv_var[:, :, 2 * C:3 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)

        jt.clean()
        vjp_calls.clear()
        prog_sources.clear()
        out = nn.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        ops_fwd = _dump_op_list()
        assert len(vjp_calls) == 1, "expected native FusedAttentionF32VjpOp dispatch"
        assert len(prog_sources) == 1
        assert "mea::row_delta" in prog_sources[0][1] and "mea_bwd::backward" in prog_sources[0][2]
        assert out._producer_name() == "code"
        assert ops_fwd.count("code") == 1 and "contiguous" not in ops_fwd, ops_fwd
        out.sync()
        out_np = out.numpy().copy()
        assert np.isfinite(out_np).all()
        del out, q, k, v, qkv_var
        jt.gc()

        # Backward with transposed dout: o.transpose(0, 2, 1, 3) creates a (0, 2, 1, 3)
        # strided dout entering FusedAttentionF32VjpOp::grads!
        # First verify zero-copy graph directly on [q2, k2, v2] (no ReshapeOp::grad flatten).
        qkv_var2 = jt.array(qkv_buf).start_grad()
        qkv_var2.sync()
        q2 = qkv_var2[:, :, :C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        k2 = qkv_var2[:, :, C:2 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        v2 = qkv_var2[:, :, 2 * C:3 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        jt.clean()
        vjp_calls.clear()
        o2 = nn.scaled_dot_product_attention(q2, k2, v2, is_causal=is_causal)
        loss2 = (o2.transpose(0, 2, 1, 3) * g_out_base).sum()
        dq2, dk2, dv2 = jt.grad(loss2, [q2, k2, v2])
        code_nodes = [n for n in jt.dump_all_graphs().nodes_info if n.startswith("Op(") and ",code->" in n]
        ops_bwd = _dump_op_list()
        grad_prods = (dq2._producer_name(), dk2._producer_name(), dv2._producer_name())
        dq2.sync(); dk2.sync(); dv2.sync()
        assert len(vjp_calls) == 1
        assert grad_prods == ("code", "code", "code"), grad_prods
        # 3 CodeOps: native FusedAttentionF32VjpOp (i3:o2) + row_delta (i6:o1) + backward (i6:o3)
        assert any(":i3:o2:" in n for n in code_nodes), code_nodes
        assert any(":i6:o1:" in n for n in code_nodes), code_nodes
        assert any(":i6:o3:" in n for n in code_nodes), code_nodes
        assert "contiguous" not in ops_bwd, ops_bwd

        # Also verify full end-to-end dqkv gradient parity back through view+slice into NaN-padded buffer.
        qkv_var3 = jt.array(qkv_buf).start_grad()
        qkv_var3.sync()
        q3 = qkv_var3[:, :, :C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        k3 = qkv_var3[:, :, C:2 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        v3 = qkv_var3[:, :, 2 * C:3 * C].view((B, S, H, D)).transpose(0, 2, 1, 3)
        o3 = nn.scaled_dot_product_attention(q3, k3, v3, is_causal=is_causal)
        dqkv = jt.grad((o3.transpose(0, 2, 1, 3) * g_out_base).sum(), qkv_var3).sync()

        # Dense contiguous reference
        qkv_ref = jt.array(qkv_data).start_grad()
        qr = qkv_ref[:, :, :C].view((B, S, H, D)).transpose(0, 2, 1, 3).contiguous()
        kr = qkv_ref[:, :, C:2 * C].view((B, S, H, D)).transpose(0, 2, 1, 3).contiguous()
        vr = qkv_ref[:, :, 2 * C:3 * C].view((B, S, H, D)).transpose(0, 2, 1, 3).contiguous()
        or_ = nn.scaled_dot_product_attention(qr, kr, vr, is_causal=is_causal)
        loss_ref = (or_.transpose(0, 2, 1, 3).contiguous() * g_out_base).sum()
        dqr, dkr, dvr, dqkv_ref = jt.grad(loss_ref, [qr, kr, vr, qkv_ref])
        dqr.sync(); dkr.sync(); dvr.sync(); dqkv_ref.sync()

        np.testing.assert_allclose(out_np, or_.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(dq2.numpy(), dqr.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(dk2.numpy(), dkr.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(dv2.numpy(), dvr.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(dqkv.numpy()[:, :, :3 * C], dqkv_ref.numpy(), rtol=2e-4, atol=2e-4)
        np.testing.assert_array_equal(dqkv.numpy()[:, :, 3 * C:], np.zeros((B, S, 12), dtype=np.float32))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_cuda_half_sdpa_strided_qkv_and_transposed_dout_fwdbwd(dtype, head_dim):
    _require_cuda()
    rng = np.random.default_rng(8080 + head_dim)
    rtol, atol = _norm_tol(dtype)
    B, S, H, D = 2, 64, 4, head_dim
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        qkv_np = (rng.standard_normal((B, S, 3, H, D)) * 0.25).astype(np.float32)
        g_np = (rng.standard_normal((B, S, H, D)) * 0.2).astype(np.float32)

        qkv = _cast_var(qkv_np, dtype).start_grad()
        g = _cast_var(g_np, dtype).stop_grad()
        q = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2, :, :].transpose(0, 2, 1, 3)
        o = nn.scaled_dot_product_attention(q, k, v, is_causal=True)
        dqkv = jt.grad((o.transpose(0, 2, 1, 3) * g).sum(), qkv).sync()

        qkv_ref = _cast_var(qkv_np, dtype).start_grad()
        qr = qkv_ref[:, :, 0, :, :].transpose(0, 2, 1, 3).contiguous()
        kr = qkv_ref[:, :, 1, :, :].transpose(0, 2, 1, 3).contiguous()
        vr = qkv_ref[:, :, 2, :, :].transpose(0, 2, 1, 3).contiguous()
        o_ref = nn.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
        dqkv_ref = jt.grad((o_ref.transpose(0, 2, 1, 3).contiguous() * g).sum(), qkv_ref).sync()

        np.testing.assert_allclose(_as_f32(o), _as_f32(o_ref), rtol=rtol, atol=atol)
        np.testing.assert_allclose(_as_f32(dqkv), _as_f32(dqkv_ref), rtol=rtol, atol=atol)


def test_end_to_end_strided_transformer_block_parity():
    _require_cuda()
    rng = np.random.default_rng(9090)
    B, S, H, D = 2, 64, 4, 128
    C = H * D
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        x = _cast_var(rng.standard_normal((B, S, C)) * 0.2, "bfloat16")
        ln1_w = _cast_var(rng.standard_normal((C,)) * 0.1 + 1.0, "bfloat16")
        ln1_b = _cast_var(rng.standard_normal((C,)) * 0.05, "bfloat16")
        wqkv = _cast_var(rng.standard_normal((3 * C, C)) * 0.05, "bfloat16")
        qk_w = _cast_var(rng.standard_normal((D,)) * 0.1 + 1.0, "bfloat16")
        wo = _cast_var(rng.standard_normal((C, C)) * 0.05, "bfloat16")

        def run_block(force_contig):
            h = jt.ops.fast_layer_norm(x, ln1_w, ln1_b, 1e-5)
            qkv = jt.matmul(h, wqkv.transpose(1, 0)).reshape((B, S, 3, H, D))
            q_in = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
            k_in = qkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
            v_in = qkv[:, :, 2, :, :].transpose(0, 2, 1, 3)
            if force_contig:
                q_in, k_in, v_in = q_in.contiguous(), k_in.contiguous(), v_in.contiguous()
            q = jt.ops.fast_rms_norm(q_in, qk_w, 1e-6)
            k = jt.ops.fast_rms_norm(k_in, qk_w, 1e-6)
            o = nn.scaled_dot_product_attention(q, k, v_in, is_causal=True)
            o_flat = (o.transpose(0, 2, 1, 3).contiguous() if force_contig else o.transpose(0, 2, 1, 3)).reshape((B, S, C))
            out = jt.matmul(o_flat, wo.transpose(1, 0)) + x
            return jt.ops.fast_softmax(out, -1, False)

        y_strided = run_block(False).sync()
        y_dense = run_block(True).sync()
        assert np.isfinite(_as_f32(y_strided)).all()
        np.testing.assert_allclose(_as_f32(y_strided), _as_f32(y_dense), rtol=2e-2, atol=2e-2)


def _fa2_ref_fwd_bwd_f32(q_bhsd, k_bhsd, v_bhsd, do_bhsd, scale, causal):
    """Exact FP32 NumPy reference for SDPA forward (out + natural-log LSE) and backward."""
    b, hq, sq, d = q_bhsd.shape
    hkv = k_bhsd.shape[1]
    skv = k_bhsd.shape[2]
    rep = hq // hkv
    k_rep = np.repeat(k_bhsd, rep, axis=1)
    v_rep = np.repeat(v_bhsd, rep, axis=1)
    scores = np.matmul(q_bhsd, np.swapaxes(k_rep, -1, -2)) * scale
    if causal:
        shift = skv - sq
        mask = np.triu(np.ones((sq, skv), dtype=bool), k=1 + shift)
        scores = np.where(mask[None, None, :, :], -np.inf, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - m)
    s = np.sum(ex, axis=-1, keepdims=True)
    lse = (np.log(s) + m).astype(np.float32)
    p = ex / s
    out = np.matmul(p, v_rep).astype(np.float32)
    dv_rep = np.matmul(np.swapaxes(p, -1, -2), do_bhsd)
    dp = np.matmul(do_bhsd, np.swapaxes(v_rep, -1, -2))
    delta = np.sum(out * do_bhsd, axis=-1, keepdims=True)
    ds = p * (dp - delta) * scale
    dq = np.matmul(ds, k_rep).astype(np.float32)
    dk_rep = np.matmul(np.swapaxes(ds, -1, -2), q_bhsd)
    if rep > 1:
        dk = dk_rep.reshape(b, hkv, rep, skv, d).sum(axis=2).astype(np.float32)
        dv = dv_rep.reshape(b, hkv, rep, skv, d).sum(axis=2).astype(np.float32)
    else:
        dk = dk_rep.astype(np.float32)
        dv = dv_rep.astype(np.float32)
    return out, lse, dq, dk, dv


def _offset_contig_var(arr_f32, offset_elems, dtype):
    flat = arr_f32.reshape(-1)
    buf = np.full((offset_elems + flat.size + 13,), np.nan, dtype=np.float32)
    buf[offset_elems:offset_elems + flat.size] = flat
    base = _cast_var(buf, dtype)
    view = base[offset_elems:offset_elems + flat.size].view(arr_f32.shape).sync()
    assert view._storage_is_contiguous()
    assert int(view._storage_offset()) == offset_elems
    return base, view


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("causal", [False, True])
def test_fa2_d64_packed_backward_alignment_and_zero_copy(dtype, causal, monkeypatch):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca

    if not ca._fa2_sm80_available():
        pytest.skip("CUDA SM80+ required for custom FA2 backward")

    rng = np.random.default_rng(8100 + int(causal) + (1 if dtype == "bfloat16" else 0))
    B, S, H, D = 2, 64, 4, 64
    scale = D ** -0.5
    tol = 5e-2 if dtype == "bfloat16" else 1.5e-2

    qkv_np = (rng.standard_normal((B, S, 3, H, D)) * 0.2).astype(np.float32)
    do_bshd_np = (rng.standard_normal((B, S, H, D)) * 0.2).astype(np.float32)
    q_bhsd = qkv_np[:, :, 0].transpose(0, 2, 1, 3)
    k_bhsd = qkv_np[:, :, 1].transpose(0, 2, 1, 3)
    v_bhsd = qkv_np[:, :, 2].transpose(0, 2, 1, 3)
    out_bhsd, lse_np, dq_ref, dk_ref, dv_ref = _fa2_ref_fwd_bwd_f32(
        q_bhsd, k_bhsd, v_bhsd, do_bshd_np.transpose(0, 2, 1, 3), scale, causal)
    dqkv_ref = np.stack([
        dq_ref.transpose(0, 2, 1, 3),
        dk_ref.transpose(0, 2, 1, 3),
        dv_ref.transpose(0, 2, 1, 3),
    ], axis=2)

    recorded = []
    orig_src = ca._fa2_packed_bwd_source

    def _spy_src(sc, cs, hd, do_seq=True):
        recorded.append((hd, bool(cs), bool(do_seq)))
        return orig_src(sc, cs, hd, do_seq=do_seq)

    monkeypatch.setattr(ca, "_fa2_packed_bwd_source", _spy_src)

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        qkv_aligned = _cast_var(qkv_np, dtype)
        assert ca._fa2_packed_bwd_supported(qkv_aligned, None)
        out_bshd = _cast_var(out_bhsd.transpose(0, 2, 1, 3), dtype)
        stats = jt.array(lse_np).sync()

        # 1) Contiguous grad_out at element offsets 0, 1, 3, 7, 8
        for off in (0, 1, 3, 7, 8):
            _, do_v = _offset_contig_var(do_bshd_np, off, dtype)
            recorded.clear()
            jt.clean()
            dqkv = ca._fa2_packed_backward(qkv_aligned, out_bshd, do_v, stats, scale, causal)
            ops = _dump_op_list()
            assert recorded == [(64, causal, True)], recorded
            assert "code" in ops, ops
            if (off * 2) % 16 == 0:
                assert "copy" not in ops and "contiguous" not in ops, (off, ops)
            dqkv.sync()
            jt.sync_all(True)
            got = _as_f32(dqkv)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, dqkv_ref, rtol=tol, atol=tol)

        # 2) Transposed grad_out ((0,2,1,3) view of dense [B, H, S, 64]) at offsets 0, 1, 3, 7, 8
        do_bhsd_np = do_bshd_np.transpose(0, 2, 1, 3)
        for off in (0, 1, 3, 7, 8):
            _, do_base = _offset_contig_var(do_bhsd_np, off, dtype)
            do_t = do_base.transpose(0, 2, 1, 3).sync()
            assert not do_t._storage_is_contiguous()
            recorded.clear()
            jt.clean()
            dqkv = ca._fa2_packed_backward(qkv_aligned, out_bshd, do_t, stats, scale, causal)
            ops = _dump_op_list()
            expected_do_seq = ((off * 2) % 16) != 0
            assert recorded == [(64, causal, expected_do_seq)], (off, recorded)
            assert "code" in ops, ops
            if not expected_do_seq:
                assert "copy" not in ops and "contiguous" not in ops, (off, ops)
            dqkv.sync()
            jt.sync_all(True)
            got = _as_f32(dqkv)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, dqkv_ref, rtol=tol, atol=tol)

        # 3) Misaligned contiguous packed QKV at odd element offsets 1, 3
        for off in (1, 3):
            _, qkv_mis = _offset_contig_var(qkv_np, off, dtype)
            _, do_ok = _offset_contig_var(do_bshd_np, 0, dtype)
            recorded.clear()
            dqkv = ca._fa2_packed_backward(qkv_mis, out_bshd, do_ok, stats, scale, causal)
            assert recorded == [(64, causal, True)], recorded
            dqkv.sync()
            jt.sync_all(True)
            got = _as_f32(dqkv)
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, dqkv_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("q_seq", [False, True])
def test_fa2_d64_unpacked_backward_alignment_and_independent_do_seq(dtype, q_seq, monkeypatch):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca

    if not ca._fa2_sm80_available():
        pytest.skip("CUDA SM80+ required for custom FA2 backward")

    rng = np.random.default_rng(8200 + int(q_seq) + (10 if dtype == "bfloat16" else 0))
    B, Sq, Skv, Hq, Hkv, D = 2, 64, 64, 4, 2, 64
    scale = D ** -0.5
    tol = 5e-2 if dtype == "bfloat16" else 1.5e-2
    layout = (ca._Q if q_seq else 0) | ca._K

    q_bhsd = (rng.standard_normal((B, Hq, Sq, D)) * 0.2).astype(np.float32)
    k_bhsd = (rng.standard_normal((B, Hkv, Skv, D)) * 0.2).astype(np.float32)
    v_bhsd = (rng.standard_normal((B, Hkv, Skv, D)) * 0.2).astype(np.float32)
    do_bhsd = (rng.standard_normal((B, Hq, Sq, D)) * 0.2).astype(np.float32)
    out_bhsd, lse_np, dq_ref, dk_ref, dv_ref = _fa2_ref_fwd_bwd_f32(
        q_bhsd, k_bhsd, v_bhsd, do_bhsd, scale, True)

    q_phys_np = q_bhsd.transpose(0, 2, 1, 3) if q_seq else q_bhsd
    k_phys_np = k_bhsd.transpose(0, 2, 1, 3)
    v_phys_np = v_bhsd
    out_phys_np = out_bhsd.transpose(0, 2, 1, 3) if q_seq else out_bhsd
    do_phys_np = do_bhsd.transpose(0, 2, 1, 3) if q_seq else do_bhsd
    do_other_np = do_bhsd if q_seq else do_bhsd.transpose(0, 2, 1, 3)
    dq_phys_ref = dq_ref.transpose(0, 2, 1, 3) if q_seq else dq_ref
    dk_phys_ref = dk_ref.transpose(0, 2, 1, 3)

    recorded = []
    orig_src = ca._fa2_unpacked_bwd_source

    def _spy_src(sc, cs, lay, hd, do_seq=None):
        recorded.append((int(lay), int(hd), bool(do_seq)))
        return orig_src(sc, cs, lay, hd, do_seq=do_seq)

    monkeypatch.setattr(ca, "_fa2_unpacked_bwd_source", _spy_src)

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
        q_v = _cast_var(q_phys_np, dtype)
        k_v = _cast_var(k_phys_np, dtype)
        v_v = _cast_var(v_phys_np, dtype)
        out_v = _cast_var(out_phys_np, dtype)
        stats_v = jt.array(lse_np).sync()
        assert ca._fa2_unpacked_bwd_supported(q_v, k_v, v_v, None, layout)

        # 1) Independent do_seq != q_seq via transposed grad_out at offsets 0, 1, 3, 7, 8
        for off in (0, 1, 3, 7, 8):
            _, do_base = _offset_contig_var(do_other_np, off, dtype)
            do_t = do_base.transpose(0, 2, 1, 3).sync()
            assert not do_t._storage_is_contiguous()
            recorded.clear()
            jt.clean()
            dq, dk, dv = ca._fa2_unpacked_backward(q_v, k_v, v_v, out_v, do_t, stats_v, scale, True, layout)
            ops = _dump_op_list()
            aligned = ((off * 2) % 16) == 0
            expected_do_seq = (not q_seq) if aligned else q_seq
            assert recorded == [(int(layout), 64, expected_do_seq)], (off, recorded)
            assert "code" in ops, ops
            if aligned:
                assert "copy" not in ops and "contiguous" not in ops, (off, ops)
            dq.sync(); dk.sync(); dv.sync()
            jt.sync_all(True)
            np.testing.assert_allclose(_as_f32(dq), dq_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dk), dk_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dv), dv_ref, rtol=tol, atol=tol)

        # 2) Contiguous grad_out at odd offsets 1, 3, 7 and aligned offset 8
        for off in (1, 3, 7, 8):
            _, do_c = _offset_contig_var(do_phys_np, off, dtype)
            recorded.clear()
            jt.clean()
            dq, dk, dv = ca._fa2_unpacked_backward(q_v, k_v, v_v, out_v, do_c, stats_v, scale, True, layout)
            ops = _dump_op_list()
            assert recorded == [(int(layout), 64, q_seq)], (off, recorded)
            if (off * 2) % 16 == 0:
                assert "copy" not in ops and "contiguous" not in ops, (off, ops)
            dq.sync(); dk.sync(); dv.sync()
            jt.sync_all(True)
            np.testing.assert_allclose(_as_f32(dq), dq_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dk), dk_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dv), dv_ref, rtol=tol, atol=tol)

        # 3) Misaligned contiguous Q, K, V at odd element offsets 1 and 3
        for off in (1, 3):
            _, q_mis = _offset_contig_var(q_phys_np, off, dtype)
            _, k_mis = _offset_contig_var(k_phys_np, off, dtype)
            _, v_mis = _offset_contig_var(v_phys_np, off, dtype)
            _, do_ok = _offset_contig_var(do_phys_np, 0, dtype)
            dq, dk, dv = ca._fa2_unpacked_backward(q_mis, k_mis, v_mis, out_v, do_ok, stats_v, scale, True, layout)
            dq.sync(); dk.sync(); dv.sync()
            jt.sync_all(True)
            np.testing.assert_allclose(_as_f32(dq), dq_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dk), dk_phys_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(_as_f32(dv), dv_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("norm_kind", ["rms", "layer"])
def test_public_norm_training_mutation_and_capture_routing(norm_kind):
    _require_cuda()
    from jittor._runtime.graph_replay import GraphReplay

    rng = np.random.default_rng(9300 + (0 if norm_kind == "rms" else 1))
    B, S, H = 2, 7, 128
    qkv_np = (rng.standard_normal((B, S, 3, H)) * 0.4).astype(np.float32)
    w_np = (rng.standard_normal((H,)) * 0.2 + 1.0).astype(np.float32)
    b_np = (rng.standard_normal((H,)) * 0.1).astype(np.float32)
    g_raw_np = (rng.standard_normal((B, H, S)) * 0.25).astype(np.float32)
    fast_op_name = "fast_rms_norm" if norm_kind == "rms" else "fast_layer_norm"

    def _call_norm(x_in, w_in, b_in):
        if norm_kind == "rms":
            return nn.rms_norm(x_in, w_in, 1e-6)
        return nn.layer_norm(x_in, (H,), w_in, b_in, 1e-5)

    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0):
        # 1) Trainable input + frozen params
        # 2) Frozen input + trainable weight (and bias)
        # 3) Simultaneously trainable input + weight (+ bias) with strided transposed dout
        for train_x, train_p in ((True, False), (False, True), (True, True)):
            qkv = jt.array(qkv_np)
            w = jt.array(w_np)
            b = jt.array(b_np)
            g = jt.array(g_raw_np).stop_grad()
            qkv.requires_grad = train_x
            w.requires_grad = train_p
            b.requires_grad = train_p
            qkv.sync(); w.sync(); b.sync(); g.sync()

            x_view = qkv[:, :, 0, :]
            g_strided = g.transpose(0, 2, 1)
            jt.clean()
            y = _call_norm(x_view, w, b)
            ops = _dump_op_list()
            assert fast_op_name not in ops, (train_x, train_p, ops)
            targets = []
            if train_x:
                targets.append(qkv)
            if train_p:
                targets.append(w)
                if norm_kind == "layer":
                    targets.append(b)
            grads = jt.grad((y * g_strided).sum(), targets)
            for t in (y, *grads):
                t.sync()

            # Dense reference
            xr = jt.array(qkv_np[:, :, 0, :].copy())
            wr = jt.array(w_np)
            br = jt.array(b_np)
            xr.requires_grad = train_x
            wr.requires_grad = train_p
            br.requires_grad = train_p
            yr = _call_norm(xr, wr, br)
            r_targets = []
            if train_x:
                r_targets.append(xr)
            if train_p:
                r_targets.append(wr)
                if norm_kind == "layer":
                    r_targets.append(br)
            r_grads = jt.grad((yr * g_strided.contiguous()).sum(), r_targets)
            for t in (yr, *r_grads):
                t.sync()

            np.testing.assert_allclose(y.numpy(), yr.numpy(), rtol=1e-4, atol=1e-4)
            idx = 0
            if train_x:
                dqkv = grads[idx].numpy()
                np.testing.assert_allclose(dqkv[:, :, 0, :], r_grads[idx].numpy(), rtol=1e-4, atol=1e-4)
                np.testing.assert_array_equal(dqkv[:, :, 1:, :], np.zeros((B, S, 2, H), dtype=np.float32))
                idx += 1
            while idx < len(grads):
                np.testing.assert_allclose(grads[idx].numpy(), r_grads[idx].numpy(), rtol=1e-4, atol=1e-4)
                idx += 1

        # 4) Shared QKV storage + in-place mutation of sibling slice after forward
        qkv_mut = jt.array(qkv_np).sync()
        w_f = jt.array(w_np).stop_grad().sync()
        b_f = jt.array(b_np).stop_grad().sync()
        with jt.no_grad():
            y_before = _call_norm(qkv_mut[:, :, 0, :], w_f, b_f).sync().numpy().copy()
            qkv_mut[:, :, 1, :] = jt.full((B, S, H), 999.0, dtype="float32")
            qkv_mut.sync()
            y_after = _call_norm(qkv_mut[:, :, 0, :], w_f, b_f).sync().numpy()
            np.testing.assert_allclose(y_after, y_before, rtol=1e-5, atol=1e-5)
            # Mutate the viewed slice itself and verify new output reflects the mutation
            qkv_mut[:, :, 0, :] = jt.array((qkv_np[:, :, 0, :] * 2.0 + 0.5).astype(np.float32))
            qkv_mut.sync()
            y_mut = _call_norm(qkv_mut[:, :, 0, :], w_f, b_f).sync().numpy()
            y_mut_ref = _call_norm(qkv_mut[:, :, 0, :].contiguous(), w_f, b_f).sync().numpy()
            np.testing.assert_allclose(y_mut, y_mut_ref, rtol=1e-4, atol=1e-4)

        # 5) Step capture / GraphReplay with changing strided input values
        class _StridedNormModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = jt.array(w_np).stop_grad()
                self.b = jt.array(b_np).stop_grad()

            def execute(self, packed):
                return _call_norm(packed[:, :, 0, :], self.w, self.b)

        with jt.no_grad():
            mod = _StridedNormModule()
            replay = GraphReplay(mod)
            for step in range(4):
                step_np = (rng.standard_normal((B, S, 3, H)) * (0.3 + 0.2 * step)).astype(np.float32)
                step_v = jt.array(step_np).sync()
                got = replay(step_v).sync().numpy()
                want = _call_norm(jt.array(step_np[:, :, 0, :].copy()), mod.w, mod.b).sync().numpy()
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
            assert replay.stats["replayed"] >= 1, replay.stats

    # 6) Single-round vs round_before_weight RMSNorm via public nn.rms_norm on BF16/FP16 strided views
    if norm_kind == "rms":
        with jt.flag_scope(use_cuda=1, transpose_storage_view=1, auto_flush_ops=0), jt.no_grad():
            for dt in ("float16", "bfloat16"):
                rtol, atol = _norm_tol(dt)
                qkv_h = _cast_var(qkv_np, dt)
                w_h = _cast_var(w_np, dt)
                xv = qkv_h[:, :, 0, :]
                xd = xv.contiguous().sync()
                for rbw in (True, False):
                    yv = nn.rms_norm(xv, w_h, 1e-6, round_before_weight=rbw).sync()
                    yd = nn.rms_norm(xd, w_h, 1e-6, round_before_weight=rbw).sync()
                    np.testing.assert_allclose(_as_f32(yv), _as_f32(yd), rtol=rtol, atol=atol)
