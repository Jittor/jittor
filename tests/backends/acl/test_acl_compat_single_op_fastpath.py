"""Regression and autograd tests for PR-2 ACL single-op & compat fastpaths."""

import math
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not getattr(jt.compiler, "has_acl", False),
    reason="ACL backend required",
)


def _np_cross_entropy_ref(x, t, w=None, ignore_index=-100, reduction="mean"):
    x64 = x.astype(np.float64)
    m = x64.max(axis=1, keepdims=True)
    log_p = x64 - m - np.log(np.exp(x64 - m).sum(axis=1, keepdims=True))
    p = np.exp(log_p)
    n, c = x.shape
    mask = t != ignore_index
    t_safe = np.where(mask, t, 0)
    w_arr = np.ones(c, dtype=np.float64) if w is None else w.astype(np.float64)
    wt = np.where(mask, w_arr[t_safe], 0.0)
    per = -wt * log_p[np.arange(n), t_safe]
    if reduction == "none":
        dx = np.zeros_like(x64)
        for i in range(n):
            if mask[i]:
                dx[i] = wt[i] * p[i]
                dx[i, t[i]] -= wt[i]
        return per.astype(np.float32), dx.astype(np.float32)
    denom = 1.0 if reduction == "sum" else float(wt.sum())
    loss = per.sum() if reduction == "sum" else (per.sum() / denom if denom > 0 else np.nan)
    dx = np.zeros_like(x64)
    for i in range(n):
        if mask[i] and denom > 0:
            dx[i] = (wt[i] / denom) * p[i]
            dx[i, t[i]] -= wt[i] / denom
    return np.array(loss, dtype=np.float32), dx.astype(np.float32)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cross_entropy_nll_fwd_bwd_ignore_index(reduction, weighted):
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(101)
        np_x = rng.standard_normal((16, 13)).astype(np.float32)
        np_t = rng.integers(0, 13, size=(16,), dtype=np.int64)
        np_t[1] = -100
        np_t[9] = -100
        np_w = rng.uniform(0.5, 2.0, size=(13,)).astype(np.float32)
        ref_l, ref_g = _np_cross_entropy_ref(np_x, np_t, np_w if weighted else None, -100, reduction)

        with forbid_backend_fallbacks():
            x = torch.tensor(np_x, device="cuda", requires_grad=True)
            t = torch.tensor(np_t, device="cuda")
            w = torch.tensor(np_w, device="cuda") if weighted else None
            loss = F.cross_entropy(x, t, weight=w, ignore_index=-100, reduction=reduction)
            (loss.sum() if reduction == "none" else loss).backward()
            jt.sync_all(True)
            np.testing.assert_allclose(loss.numpy(force=True), ref_l, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(x.grad.numpy(force=True), ref_g, atol=1e-5, rtol=1e-5)

            # Inference path (stop_grad outside no_grad and inside no_grad)
            x_inf = torch.tensor(np_x, device="cuda")
            l_inf = F.cross_entropy(x_inf, t, weight=w, ignore_index=-100, reduction=reduction)
            jt.sync_all(True)
            np.testing.assert_allclose(l_inf.numpy(force=True), ref_l, atol=1e-5, rtol=1e-5)


def test_cross_entropy_nll_all_ignored_and_bf16():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(102)
        np_x = rng.standard_normal((8, 17)).astype(np.float32)
        t_all = torch.full((8,), -100, dtype=torch.int64, device="cuda")
        with forbid_backend_fallbacks():
            x_sum = torch.tensor(np_x, device="cuda", requires_grad=True)
            l_sum = F.cross_entropy(x_sum, t_all, ignore_index=-100, reduction="sum")
            l_sum.backward()
            jt.sync_all(True)
            assert float(l_sum.numpy(force=True)) == 0.0
            assert float(np.max(np.abs(x_sum.grad.numpy(force=True)))) == 0.0

            x_mean = torch.tensor(np_x, device="cuda", requires_grad=True)
            l_mean = F.cross_entropy(x_mean, t_all, ignore_index=-100, reduction="mean")
            l_mean.backward()
            jt.sync_all(True)
            assert math.isnan(float(l_mean.numpy(force=True)))
            assert np.isfinite(x_mean.grad.numpy(force=True)).all()
            assert float(np.max(np.abs(x_mean.grad.numpy(force=True)))) == 0.0

            x_bf = torch.tensor(np_x, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            t_v = torch.tensor(np.array([0, 3, -100, 5, 7, 1, 16, 2], dtype=np.int64), device="cuda")
            l_bf = F.cross_entropy(x_bf, t_v, ignore_index=-100, reduction="mean")
            l_bf.backward()
            jt.sync_all(True)
            assert np.isfinite(float(l_bf.float().numpy(force=True)))
            assert np.isfinite(x_bf.grad.float().numpy(force=True)).all()


def test_nll_loss_without_weight_fwd_bwd():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(103)
        np_x = rng.standard_normal((12, 9)).astype(np.float32)
        np_t = rng.integers(0, 9, size=(12,), dtype=np.int64)
        np_t[4] = -100
        ref_l, ref_g = _np_cross_entropy_ref(np_x, np_t, None, -100, "mean")
        with forbid_backend_fallbacks():
            x = torch.tensor(np_x, device="cuda", requires_grad=True)
            t = torch.tensor(np_t, device="cuda")
            loss = F.nll_loss(F.log_softmax(x, dim=-1), t, ignore_index=-100, reduction="mean")
            loss.backward()
            jt.sync_all(True)
            np.testing.assert_allclose(loss.numpy(), ref_l, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(x.grad.numpy(), ref_g, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("np_dt", [np.bool_, np.float32, np.float16, np.int32, np.int64])
def test_truth_reduce_direct_dtypes(np_dt):
    with jt.flag_scope(use_cuda=1):
        arr = np.zeros((5, 7), dtype=np_dt)
        arr[2, 4] = 1
        with forbid_backend_fallbacks():
            v = torch.tensor(arr, device="cuda")
            assert bool(torch.any(v).numpy()) is True
            assert bool(torch.all(v).numpy()) is False
            np.testing.assert_array_equal(torch.any(v, dim=1).numpy(), arr.any(axis=1))
            np.testing.assert_array_equal(torch.all(v, dim=1).numpy(), arr.all(axis=1))
            np.testing.assert_array_equal(
                torch.any(v, dim=0, keepdim=True).numpy(), arr.any(axis=0, keepdims=True)
            )


def test_truth_reduce_bfloat16():
    with jt.flag_scope(use_cuda=1):
        arr = np.zeros((4, 6), dtype=np.float32)
        arr[1, 5] = 2.0
        with forbid_backend_fallbacks():
            v = torch.tensor(arr, dtype=torch.bfloat16, device="cuda")
            assert bool(torch.any(v).numpy()) is True
            assert bool(torch.all(v).numpy()) is False
            np.testing.assert_array_equal(torch.any(v, dim=1).numpy(), arr.any(axis=1))


def test_leading_fancy_index_and_take_zero_fallback():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(104)
        a_np = rng.standard_normal((12, 9, 5)).astype(np.float32)
        i1_np = np.array([-1, 0, -12, 5, -3], dtype=np.int64)
        i2_np = np.array([-9, 2, -1, 8, -4], dtype=np.int64)
        t_idx = np.array([0, 17, 100, a_np.size - 1], dtype=np.int64)
        with forbid_backend_fallbacks():
            a = torch.tensor(a_np, device="cuda")
            i1 = torch.tensor(i1_np, device="cuda")
            i2 = torch.tensor(i2_np, device="cuda")
            ti = torch.tensor(t_idx, device="cuda")
            # Both outside no_grad (stop_grad) and inside no_grad
            for ctx in (torch.enable_grad, torch.no_grad):
                with ctx():
                    np.testing.assert_allclose(a[i1].numpy(), a_np[i1_np], atol=0, rtol=0)
                    np.testing.assert_allclose(a[i1, i2].numpy(), a_np[i1_np, i2_np], atol=0, rtol=0)
                    np.testing.assert_allclose(torch.take(a, ti).numpy(), np.take(a_np, t_idx), atol=0, rtol=0)


def test_single_op_fastpaths_where_triu_tril_diag_embedding_stack_exp_topk():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(105)
        m_np = rng.standard_normal((8, 12)).astype(np.float32)
        y_np = rng.standard_normal((8, 12)).astype(np.float32)
        c_np = rng.random((8, 12)) > 0.5
        w_np = rng.standard_normal((16, 8)).astype(np.float32)
        idx_np = np.array([0, 3, 15, 2], dtype=np.int64)

        with forbid_backend_fallbacks():
            m = torch.tensor(m_np, device="cuda")
            y = torch.tensor(y_np, device="cuda")
            c = torch.tensor(c_np, device="cuda")
            w = torch.tensor(w_np, device="cuda")
            idx = torch.tensor(idx_np, device="cuda")

            np.testing.assert_allclose(torch.where(c, m, y).numpy(), np.where(c_np, m_np, y_np), atol=0, rtol=0)
            np.testing.assert_allclose(torch.triu(m, diagonal=1).numpy(), np.triu(m_np, k=1), atol=0, rtol=0)
            np.testing.assert_allclose(torch.tril(m, diagonal=-1).numpy(), np.tril(m_np, k=-1), atol=0, rtol=0)
            for off in (-3, 0, 2):
                np.testing.assert_allclose(torch.diagonal(m, offset=off).numpy(), np.diagonal(m_np, offset=off), atol=0, rtol=0)
            np.testing.assert_allclose(F.embedding(idx, w).numpy(), w_np[idx_np], atol=0, rtol=0)
            xs = [torch.tensor(m_np + k, device="cuda") for k in range(4)]
            np.testing.assert_allclose(
                torch.stack(xs, dim=1).numpy(),
                np.stack([m_np + k for k in range(4)], axis=1),
                atol=0, rtol=0,
            )
            m_bf = torch.tensor(np.clip(m_np, -3, 3), dtype=torch.bfloat16, device="cuda")
            e_bf = torch.exp(m_bf)
            assert str(e_bf.dtype) in ("torch.bfloat16", "bfloat16")
            np.testing.assert_allclose(e_bf.float().numpy(), np.exp(m_bf.float().numpy()), rtol=2e-2, atol=2e-2)

            vals, inds = torch.topk(m, k=4, dim=-1)
            ref_order = np.argsort(-m_np, axis=-1)[:, :4]
            ref_vals = np.take_along_axis(m_np, ref_order, axis=-1)
            np.testing.assert_allclose(vals.numpy(), ref_vals, atol=0, rtol=0)
            np.testing.assert_array_equal(inds.numpy(), ref_order)

            # Verify autograd still works when requires_grad=True
            m_g = torch.tensor(m_np, device="cuda", requires_grad=True)
            w_g = torch.tensor(w_np, device="cuda", requires_grad=True)
            (torch.triu(m_g, diagonal=1).sum() + torch.tril(m_g, diagonal=-1).sum()).backward()
            F.embedding(idx, w_g).sum().backward()
            jt.sync_all(True)
            assert float(np.max(np.abs(m_g.grad.numpy()))) > 0.0
            assert float(np.max(np.abs(w_g.grad.numpy()))) > 0.0


def test_where_acl_python_scalar_under_grad():
    """Regression: where_acl must not call .is_stop_grad() on Python scalars when no_grad=0."""
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(106)
        c_np = rng.random((6, 8)) > 0.4
        x_np = rng.standard_normal((6, 8)).astype(np.float32)
        y_np = rng.standard_normal((6, 8)).astype(np.float32)
        seed_np = rng.standard_normal((6, 8)).astype(np.float32)

        with jt.enable_grad(), forbid_backend_fallbacks():
            cond = jt.array(c_np)
            seed = jt.array(seed_np)

            # Scalar x (1.5) with differentiable y
            y_v = jt.array(y_np).start_grad()
            out1 = jt.where(cond, 1.5, y_v)
            gy = jt.grad((out1 * seed).sum(), y_v)

            # Differentiable x with scalar y (0.0)
            x_v = jt.array(x_np).start_grad()
            out2 = jt.where(cond, x_v, 0.0)
            gx = jt.grad((out2 * seed).sum(), x_v)

            # Both scalars under grad enabled (takes fast emit cleanly)
            out3 = jt.where(cond, 1.5, -2.5)
            jt.sync_all(True)

            assert out1.location() == "device"
            assert out2.location() == "device"
            assert out3.location() == "device"
            np.testing.assert_allclose(out1.numpy(), np.where(c_np, 1.5, y_np), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(gy.numpy(), np.where(c_np, 0.0, seed_np), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(out2.numpy(), np.where(c_np, x_np, 0.0), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(gx.numpy(), np.where(c_np, seed_np, 0.0), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(out3.numpy(), np.where(c_np, 1.5, -2.5), atol=1e-6, rtol=1e-6)


def test_where_acl_broadcast_backward_reduces_operand_shapes():
    """Regression (P1): WhereACL.grad must reduce broadcasted gradients back to
    each operand's original shape."""
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(107)
        c_np = rng.random((6, 8)) > 0.45
        x_np = rng.standard_normal((1, 8)).astype(np.float32)
        y_np = rng.standard_normal((6, 1)).astype(np.float32)
        seed_np = rng.standard_normal((6, 8)).astype(np.float32)

        with jt.enable_grad(), forbid_backend_fallbacks():
            cond = jt.array(c_np)
            x_v = jt.array(x_np).start_grad()
            y_v = jt.array(y_np).start_grad()
            seed = jt.array(seed_np)

            out = jt.where(cond, x_v, y_v)
            gx, gy = jt.grad((out * seed).sum(), [x_v, y_v])

            # Also test lower-rank 1-D x (8,) and 0-D scalar Var y ()
            x1_np = rng.standard_normal((8,)).astype(np.float32)
            y0_np = np.array(0.75, dtype=np.float32)
            x1_v = jt.array(x1_np).start_grad()
            y0_v = jt.array(y0_np).start_grad()
            out2 = jt.where(cond, x1_v, y0_v)
            gx1, gy0 = jt.grad((out2 * seed).sum(), [x1_v, y0_v])
            jt.sync_all(True)

            assert tuple(gx.shape) == (1, 8)
            assert tuple(gy.shape) == (6, 1)
            assert tuple(gx1.shape) == (8,)
            assert tuple(gy0.shape) == ()
            np.testing.assert_allclose(out.numpy(), np.where(c_np, x_np, y_np), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(
                gx.numpy(), np.where(c_np, seed_np, 0.0).sum(axis=0, keepdims=True), atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                gy.numpy(), np.where(c_np, 0.0, seed_np).sum(axis=1, keepdims=True), atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                gx1.numpy(), np.where(c_np, seed_np, 0.0).sum(axis=0), atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                gy0.numpy(), np.where(c_np, 0.0, seed_np).sum(), atol=1e-5, rtol=1e-5
            )


def _np_group_norm_ref(x, num_groups, weight=None, bias=None, eps=1e-5):
    x64 = x.astype(np.float64)
    n, c = x64.shape[:2]
    g = int(num_groups)
    spatial = x64.shape[2:]
    xg = x64.reshape(n, g, c // g, -1)
    mean = xg.mean(axis=(2, 3), keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=(2, 3), keepdims=True)
    yn = ((xg - mean) / np.sqrt(var + eps)).reshape(n, c, *spatial)
    if weight is not None:
        w_shape = (1, c) + (1,) * len(spatial)
        yn = yn * weight.astype(np.float64).reshape(w_shape)
    if bias is not None:
        b_shape = (1, c) + (1,) * len(spatial)
        yn = yn + bias.astype(np.float64).reshape(b_shape)
    return yn.astype(x.dtype)


def _np_sdpa_ref(q, k, v, is_causal=False, scale=None):
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    _, hq, sq, d = q64.shape
    hkv = k64.shape[1]
    if hkv != hq:
        k64 = np.repeat(k64, hq // hkv, axis=1)
        v64 = np.repeat(v64, hq // hkv, axis=1)
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * sc
    if is_causal:
        mask = np.triu(np.ones((sq, k64.shape[2]), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    return np.matmul(probs, v64).astype(np.float32)


def test_acl_eager_like_and_binary_fastpath():
    """Verify ACL eager zeros_like/empty_like and plain binary ops (+, -, *) + fallback."""
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(201)
        a_np = rng.standard_normal((16, 32)).astype(np.float32)
        b_np = rng.standard_normal((16, 32)).astype(np.float32)
        with torch.no_grad():
            a = torch.tensor(a_np, device="cuda", dtype=torch.float32)
            b = torch.tensor(b_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            z = torch.zeros_like(a)
            e = torch.empty_like(a)
            z_f16 = torch.zeros_like(a, dtype=torch.float16)
            assert z.is_finished and e.is_finished and z_f16.is_finished
            np.testing.assert_array_equal(z.numpy(), np.zeros_like(a_np))
            assert tuple(e.shape) == a_np.shape
            assert z_f16.dtype == torch.float16

            out_add = a + b
            out_sub = a - b
            out_mul = a * b
            assert out_add.is_finished and out_sub.is_finished and out_mul.is_finished
            np.testing.assert_allclose(out_add.numpy(), a_np + b_np, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(out_sub.numpy(), a_np - b_np, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(out_mul.numpy(), a_np * b_np, atol=1e-5, rtol=1e-5)

            # 0-D scalar binary chains (used by op_cat_stack / op_sort_topk / op_reduce)
            m1 = a.mean()
            m2 = b.mean()
            s_add = m1 + m2
            s_sub = m1 - m2
            s_mul = m1 * m2
            assert m1.is_finished and m2.is_finished
            assert s_add.is_finished and s_sub.is_finished and s_mul.is_finished
            np.testing.assert_allclose(s_add.item(), float(a_np.mean() + b_np.mean()), atol=1e-5)
            np.testing.assert_allclose(s_sub.item(), float(a_np.mean() - b_np.mean()), atol=1e-5)
            np.testing.assert_allclose(s_mul.item(), float(a_np.mean() * b_np.mean()), atol=1e-5)

        # Autograd must bypass eager binary and compute exact gradients.
        with torch.enable_grad():
            ag = torch.tensor(a_np, device="cuda", dtype=torch.float32, requires_grad=True)
            bg = torch.tensor(b_np, device="cuda", dtype=torch.float32, requires_grad=True)
            loss = ((ag * bg) + (ag - bg)).sum()
            loss.backward()
            np.testing.assert_allclose(ag.grad.numpy(), b_np + 1.0, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(bg.grad.numpy(), a_np - 1.0, atol=1e-5, rtol=1e-5)


def test_acl_eager_reduce_and_arg_reduce_fastpath():
    """Verify ACL eager sum/mean (contiguous + strided views) and argmax/argmin."""
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(202)
        x_np = rng.permutation(6 * 10 * 14).reshape(6, 10, 14).astype(np.float32) * 0.01
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            r_sum_all = x.sum()
            r_mean_d1 = x.mean(dim=1, keepdim=True)
            r_sum_dm1 = x.sum(dim=-1)
            xt = x.transpose(1, 2)
            r_trans = xt.mean(dim=-1)
            xs = x[1:5, 2::2, 1::3]
            r_slice = xs.sum(dim=1)
            r_slice_all = xs.mean()
            for t in (r_sum_all, r_mean_d1, r_sum_dm1, r_trans, r_slice, r_slice_all):
                assert t.is_finished

            np.testing.assert_allclose(r_sum_all.item(), float(x_np.sum()), rtol=1e-5)
            np.testing.assert_allclose(r_mean_d1.numpy(), x_np.mean(axis=1, keepdims=True), atol=1e-5)
            np.testing.assert_allclose(r_sum_dm1.numpy(), x_np.sum(axis=-1), atol=1e-4)
            np.testing.assert_allclose(r_trans.numpy(), x_np.transpose(0, 2, 1).mean(axis=-1), atol=1e-5)
            xs_np = x_np[1:5, 2::2, 1::3]
            np.testing.assert_allclose(r_slice.numpy(), xs_np.sum(axis=1), atol=1e-4)
            np.testing.assert_allclose(r_slice_all.item(), float(xs_np.mean()), atol=1e-5)

            am = torch.argmax(x, dim=-1)
            an = torch.argmin(x, dim=1, keepdim=True)
            assert am.is_finished and an.is_finished
            assert am.dtype == torch.int64 and an.dtype == torch.int64
            np.testing.assert_array_equal(am.numpy(), x_np.argmax(axis=-1))
            np.testing.assert_array_equal(an.numpy(), x_np.argmin(axis=1, keepdims=True))


def test_acl_eager_topk_and_sort_fastpath():
    """Verify ACL eager topk/sort, stable tie-breaking, and kernel override respect."""
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(203)
        x_np = rng.permutation(8 * 48).reshape(8, 48).astype(np.float32) * 0.1
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            tv, ti = torch.topk(x, 8, dim=-1, largest=True, sorted=True)
            tv_lo, ti_lo = torch.topk(x, 5, dim=0, largest=False, sorted=True)
            sv, si = torch.sort(x, dim=-1, descending=True, stable=False)
            assert tv.is_finished and ti.is_finished
            assert tv_lo.is_finished and ti_lo.is_finished
            assert sv.is_finished and si.is_finished

            exp_sort_idx = np.argsort(-x_np, axis=-1)
            exp_sort_val = np.take_along_axis(x_np, exp_sort_idx, axis=-1)
            np.testing.assert_allclose(sv.numpy(force=True), exp_sort_val, atol=1e-6)
            np.testing.assert_array_equal(si.numpy(force=True), exp_sort_idx)
            np.testing.assert_allclose(tv.numpy(force=True), exp_sort_val[:, :8], atol=1e-6)
            np.testing.assert_array_equal(ti.numpy(force=True), exp_sort_idx[:, :8])
            exp_lo_idx = np.argsort(x_np, axis=0)[:5]
            exp_lo_val = np.take_along_axis(x_np, exp_lo_idx, axis=0)
            np.testing.assert_allclose(tv_lo.numpy(force=True), exp_lo_val, atol=1e-6)
            np.testing.assert_array_equal(ti_lo.numpy(force=True), exp_lo_idx)

            # Stable sort tie-breaking must preserve input order for equal keys.
            tie = torch.tensor([[2.0, 1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 0.0]], device="cuda")
            jt.sync_all(True)
            tsv, tsi = torch.sort(tie, dim=-1, descending=False, stable=True)
            assert tsv.is_finished and tsi.is_finished
            np.testing.assert_array_equal(tsi.numpy(force=True), np.array([[5, 7, 1, 3, 6, 0, 2, 4]], dtype=np.int64))


def test_acl_eager_gather_and_scatter_inplace_fastpath():
    """Verify ACL eager gather, scatter_, scatter_add_, and inference-mode/grad guards."""
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(204)
        x_np = rng.standard_normal((16, 32)).astype(np.float32)
        gidx_np = rng.integers(0, 32, size=(16, 12), dtype=np.int64)
        sidx_np = np.stack([rng.choice(32, size=12, replace=False) for _ in range(16)]).astype(np.int64)
        src_np = rng.standard_normal((16, 12)).astype(np.float32)
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            gidx = torch.tensor(gidx_np, device="cuda", dtype=torch.int64)
            gidx32 = torch.tensor(gidx_np.astype(np.int32), device="cuda", dtype=torch.int32)
            sidx = torch.tensor(sidx_np, device="cuda", dtype=torch.int64)
            src = torch.tensor(src_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            g = torch.gather(x, 1, gidx)
            assert g.is_finished
            np.testing.assert_allclose(g.numpy(force=True), np.take_along_axis(x_np, gidx_np, axis=1), atol=1e-6)

            z = torch.zeros_like(x)
            z.scatter_add_(1, gidx, src)
            assert z.is_finished
            ref_add = np.zeros_like(x_np)
            for r in range(16):
                np.add.at(ref_add[r], gidx_np[r], src_np[r])
            np.testing.assert_allclose(z.numpy(force=True), ref_add, atol=1e-5, rtol=1e-5)

            z32 = torch.zeros_like(x)
            z32.scatter_add_(1, gidx32, src)
            assert z32.is_finished
            np.testing.assert_allclose(z32.numpy(force=True), ref_add, atol=1e-5, rtol=1e-5)

            d = x.clone()
            jt.sync_all(True)
            d.scatter_(1, sidx, src)
            assert d.is_finished
            ref_sc = x_np.copy()
            for r in range(16):
                ref_sc[r, sidx_np[r]] = src_np[r]
            np.testing.assert_allclose(d.numpy(force=True), ref_sc, atol=1e-6)

        # Mutating an inference_mode tensor outside inference_mode must raise (decline eager).
        with torch.inference_mode():
            inf_dst = torch.zeros_like(x)
            inf_idx = gidx.clone()
            inf_src = src.clone()
            jt.sync_all(True)
        with pytest.raises(RuntimeError):
            inf_dst.scatter_add_(1, inf_idx, inf_src)


def test_acl_eager_group_norm_and_sdpa_fastpath():
    """Verify ACL eager group_norm & SDPA (causal, non-causal, GQA, spatial cliff & autocast)."""
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(205)
        gn_np = rng.standard_normal((4, 32, 8, 8)).astype(np.float16)
        w_np = rng.standard_normal((32,)).astype(np.float16)
        b_np = rng.standard_normal((32,)).astype(np.float16)
        gn_sp4_np = rng.standard_normal((2, 16, 2, 2)).astype(np.float16)

        with torch.no_grad():
            gx = torch.tensor(gn_np, device="cuda", dtype=torch.float16)
            gw = torch.tensor(w_np, device="cuda", dtype=torch.float16)
            gb = torch.tensor(b_np, device="cuda", dtype=torch.float16)
            gxs = torch.tensor(gn_sp4_np, device="cuda", dtype=torch.float16)
            jt.sync_all(True)

            out_gn = F.group_norm(gx, 8, gw, gb, 1e-5)
            out_gn_none = F.group_norm(gx, 8, None, None, 1e-5)
            assert out_gn.is_finished and out_gn_none.is_finished
            np.testing.assert_allclose(
                out_gn.numpy(), _np_group_norm_ref(gn_np, 8, w_np, b_np, 1e-5), atol=2e-2, rtol=2e-2
            )
            np.testing.assert_allclose(
                out_gn_none.numpy(), _np_group_norm_ref(gn_np, 8, None, None, 1e-5), atol=2e-2, rtol=2e-2
            )
            # Spatial in [2..7] must cleanly decline aclnnGroupNorm and stay accurate.
            out_sp4 = F.group_norm(gxs, 4, None, None, 1e-5)
            np.testing.assert_allclose(
                out_sp4.numpy(), _np_group_norm_ref(gn_sp4_np, 4, None, None, 1e-5), atol=2e-2, rtol=2e-2
            )

            # Autocast must bypass ACL eager group_norm and promote appropriately.
            with torch.autocast("cuda", dtype=torch.float16):
                gx32 = torch.tensor(gn_np.astype(np.float32), device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                out_ac = F.group_norm(gx32, 8)
                assert out_ac.dtype == torch.float32

            # SDPA (FP16 causal, non-causal, GQA enable_gqa=True, mismatch error when enable_gqa=False)
            q_np = (rng.standard_normal((2, 8, 64, 64)) * 0.2).astype(np.float16)
            k_np = (rng.standard_normal((2, 8, 64, 64)) * 0.2).astype(np.float16)
            v_np = (rng.standard_normal((2, 8, 64, 64)) * 0.2).astype(np.float16)
            kg_np = (rng.standard_normal((2, 2, 64, 64)) * 0.2).astype(np.float16)
            vg_np = (rng.standard_normal((2, 2, 64, 64)) * 0.2).astype(np.float16)
            q = torch.tensor(q_np, device="cuda", dtype=torch.float16)
            k = torch.tensor(k_np, device="cuda", dtype=torch.float16)
            v = torch.tensor(v_np, device="cuda", dtype=torch.float16)
            kg = torch.tensor(kg_np, device="cuda", dtype=torch.float16)
            vg = torch.tensor(vg_np, device="cuda", dtype=torch.float16)
            jt.sync_all(True)

            o_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o_full = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            o_gqa = F.scaled_dot_product_attention(q, kg, vg, is_causal=True, enable_gqa=True)
            assert o_causal.is_finished and o_full.is_finished and o_gqa.is_finished
            np.testing.assert_allclose(o_causal.float().numpy(), _np_sdpa_ref(q_np, k_np, v_np, True), atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(o_full.float().numpy(), _np_sdpa_ref(q_np, k_np, v_np, False), atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(o_gqa.float().numpy(), _np_sdpa_ref(q_np, kg_np, vg_np, True), atol=2e-2, rtol=2e-2)

            with pytest.raises(RuntimeError):
                F.scaled_dot_product_attention(q, kg, vg, is_causal=True, enable_gqa=False)



def test_acl_eager_registry_and_dispatch_context_overrides():
    """Verify stock ACL eager admission + registry overrides + custom dispatch_context."""
    from jittor._runtime import dispatch as _dispatch
    from jittor._runtime.dispatch import override_kernel

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(206)
        x_np = rng.permutation(8 * 16).reshape(8, 16).astype(np.float32) * 0.1
        idx_np = np.stack([rng.choice(16, size=4, replace=False) for _ in range(8)]).astype(np.int64)
        src_np = rng.standard_normal((8, 4)).astype(np.float32)

        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            idx = torch.tensor(idx_np, device="cuda", dtype=torch.int64)
            src = torch.tensor(src_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # 1. tensor.topk: direct bridge succeeds under stock registration, declines under override
            acl_topk_fn = jt.core._acl_eager_topk
            direct_stock = acl_topk_fn(x, 4, -1, True, True)
            assert direct_stock is not None and direct_stock[0].is_finished

            topk_calls = []
            def _custom_topk(inp, k, dim=-1, largest=True, sorted=True):
                topk_calls.append((k, dim))
                vals = jt.full((inp.shape[0], k), 7.0, dtype=inp.dtype)
                idxs = jt.zeros((inp.shape[0], k), dtype="int64")
                return vals, idxs

            with override_kernel("tensor.topk", "acl", _custom_topk):
                assert acl_topk_fn(x, 4, -1, True, True) is None
                ov, oi = torch.topk(x, 4, dim=-1)
                assert len(topk_calls) == 1
                np.testing.assert_allclose(ov.numpy(), np.full((8, 4), 7.0, dtype=np.float32))
            rv, ri = torch.topk(x, 4, dim=-1)
            assert rv.is_finished and ri.is_finished

            # 2. tensor.scatter: override must bypass ACL eager for both scatter_ and scatter_add_
            scatter_calls = []
            def _custom_scatter(inp, dim, index, s, reduce=None):
                scatter_calls.append((dim, reduce))
                return inp + 3.0

            dst_ov = torch.zeros_like(x)
            with override_kernel("tensor.scatter", "acl", _custom_scatter):
                dst_ov.scatter_(1, idx, src)
                assert len(scatter_calls) == 1
                np.testing.assert_allclose(dst_ov.numpy(), np.full_like(x_np, 3.0))
            dst_ov2 = torch.zeros_like(x)
            with override_kernel("tensor.scatter", "acl", _custom_scatter):
                dst_ov2.scatter_add_(1, idx, src)
                assert len(scatter_calls) == 2
                np.testing.assert_allclose(dst_ov2.numpy(), np.full_like(x_np, 3.0))
            dst_restored = torch.zeros_like(x)
            dst_restored.scatter_add_(1, idx, src)
            assert dst_restored.is_finished

            # 3. nn.group_norm: override AND custom dispatch_context must bypass ACL eager
            gn_x = torch.randn(2, 8, 8, 8, device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            gn_calls = []
            def _custom_gn(inp, groups, w, b, eps):
                gn_calls.append(groups)
                return inp * 0.0 + 2.0

            with override_kernel("nn.group_norm", "acl", _custom_gn):
                gno = F.group_norm(gn_x, 4)
                assert len(gn_calls) == 1
                np.testing.assert_allclose(gno.numpy(), np.full((2, 8, 8, 8), 2.0, dtype=np.float16))

            ctx_calls = []
            orig_ctx = _dispatch.dispatch_context
            def _wrapped_ctx(*args, **kwargs):
                ctx_calls.append(1)
                return orig_ctx(*args, **kwargs)
            _wrapped_ctx._backend_of = orig_ctx._backend_of
            _dispatch.dispatch_context = _wrapped_ctx
            try:
                gn_ctx = F.group_norm(gn_x, 4)
                assert len(ctx_calls) >= 1
                assert not gn_ctx.is_finished
            finally:
                _dispatch.dispatch_context = orig_ctx

            # 4. tensor.arg_reduce: override signature (input, op, dim, keepdims) -> (indices, values)
            ar_calls = []
            def _custom_ar(inp, op, dim, keepdims=False):
                ar_calls.append((op, dim))
                sh = list(inp.shape)
                d = dim if dim >= 0 else dim + len(sh)
                if keepdims:
                    sh[d] = 1
                else:
                    sh.pop(d)
                idxs = jt.zeros(tuple(sh), dtype="int64")
                vals = jt.zeros(tuple(sh), dtype=inp.dtype)
                return idxs, vals

            with override_kernel("tensor.arg_reduce", "acl", _custom_ar):
                amo = torch.argmax(x, dim=-1)
                assert len(ar_calls) == 1 and ar_calls[0][0] == "max"
                np.testing.assert_array_equal(amo.numpy(), np.zeros((8,), dtype=np.int64))


def test_acl_eager_pending_zero_scatter_and_edges():
    """Verify pending-zero scatter decline leaves destination untouched, plus
    zero-stride expand reductions, reflected sub, out= identity, and Tensor subclasses."""
    from jittor._runtime.dispatch import override_kernel

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(207)
        x_np = rng.permutation(8 * 16).reshape(8, 16).astype(np.float32) * 0.1
        idx_np = np.stack([rng.choice(16, size=4, replace=False) for _ in range(8)]).astype(np.int64)
        src_np = rng.standard_normal((8, 4)).astype(np.float32)

        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            idx = torch.tensor(idx_np, device="cuda", dtype=torch.int64)
            src = torch.tensor(src_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # Pending-zero scatter decline must NOT mutate or materialize dst
            with jt.flag_scope(keep_graph=1):
                pending_z = torch.zeros((8, 16), device="cuda", dtype=torch.float32)
            assert not pending_z.is_finished
            with override_kernel("tensor.scatter", "acl", lambda inp, d, i, s, r=None: inp):
                declined = jt.core._cuda_eager_scatter_inplace(pending_z, 1, idx, src, True)
                assert declined is None
                assert not pending_z.is_finished
                np.testing.assert_array_equal(pending_z.numpy(force=True), np.zeros((8, 16), dtype=np.float32))
            # And under stock registry, pending-zero scatter_add_ takes eager zero_first path cleanly
            with jt.flag_scope(keep_graph=1):
                pending_z2 = torch.zeros((8, 16), device="cuda", dtype=torch.float32)
            assert not pending_z2.is_finished
            pending_z2.scatter_add_(1, idx, src)
            assert pending_z2.is_finished
            ref_pz = np.zeros((8, 16), dtype=np.float32)
            for r in range(8):
                np.add.at(ref_pz[r], idx_np[r], src_np[r])
            np.testing.assert_allclose(pending_z2.numpy(force=True), ref_pz, atol=1e-5)

            # Expanded zero-stride reduction
            row = torch.tensor(x_np[:1, :], device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            exp_x = row.expand(8, 16)
            np.testing.assert_allclose(exp_x.mean(dim=0).numpy(force=True), x_np[0], atol=1e-5)
            np.testing.assert_allclose(exp_x.sum(dim=0).numpy(force=True), x_np[0] * 8.0, atol=1e-4)

            # Reflected subtraction (__rsub__)
            m1 = x.mean()
            m2 = (x * 2.0).mean()
            np.testing.assert_allclose((m2 - m1).item(), float(x_np.mean()), atol=1e-5)
            np.testing.assert_allclose(m1.__rsub__(m2).item(), float(x_np.mean()), atol=1e-5)

            # Ordering out= preserves destination tensor identity
            out_v = torch.empty_like(x)
            out_i = torch.empty(x.shape, device="cuda", dtype=torch.int64)
            sv_out, si_out = torch.sort(x, dim=-1, out=(out_v, out_i))
            assert sv_out is out_v and si_out is out_i

            # Tensor subclass must cleanly decline ACL eager binary/reduce/like
            class _TrackSub(torch.Tensor):
                pass
            sub = x.as_subclass(_TrackSub)
            sub_z = torch.zeros_like(sub)
            assert isinstance(sub_z, torch.Tensor)
            np.testing.assert_allclose((sub + x).numpy(force=True), x_np * 2.0, atol=1e-5)


def test_acl_eager_sdpa_diagnostics_and_toggles():
    """Verify SDPA D=0 decline, flash-hit counter + v1 backend tag, and backend toggle decline."""
    from jittor.compat.torch.installers.nn import attention as _attn_mod

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        with torch.no_grad():
            # D=0 must cleanly decline without raising ZeroDivisionError
            q0 = torch.empty((1, 2, 4, 0), device="cuda", dtype=torch.float16)
            k0 = torch.empty((1, 2, 4, 0), device="cuda", dtype=torch.float16)
            v0 = torch.empty((1, 2, 4, 0), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            o0 = F.scaled_dot_product_attention(q0, k0, v0, is_causal=False)
            assert tuple(o0.shape) == (1, 2, 4, 0)

            q = torch.randn((2, 4, 32, 64), device="cuda", dtype=torch.float16) * 0.2
            k = torch.randn((2, 4, 32, 64), device="cuda", dtype=torch.float16) * 0.2
            v = torch.randn((2, 4, 32, 64), device="cuda", dtype=torch.float16) * 0.2
            jt.sync_all(True)

            before_hits = _attn_mod._sdpa_flash_stats()["hits"]
            o_hit = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            assert o_hit.is_finished
            from jittor.backends.acl.kernels import neural as _acl_neural
            stats = _attn_mod._sdpa_flash_stats()
            assert stats["hits"] == before_hits + 1
            if not _acl_neural.soc_name().startswith("Ascend310P"):
                assert stats["backend"] == "acl_flash_attention_score_v1"

            # Disabling flash SDP must decline the ACL eager shortcut (observable via is_finished=False)
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
                o_tog = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                assert not o_tog.is_finished
                np.testing.assert_allclose(o_tog.float().numpy(), o_hit.float().numpy(), atol=2e-2, rtol=2e-2)


def test_acl_eager_implicit_placement_respects_runtime_and_scope():
    """Verify P1-5 / R2 P1-3: implicit FollowRuntime ACL tensor respects use_cuda=0
    and declines explicit frontend placement scopes (including mismatched device index)."""
    with jt.flag_scope(use_cuda=1):
        imp = jt.array(np.arange(16, dtype=np.float32).reshape(4, 4)) + 1.0
        imp.sync()
    assert imp.placement_backend == -1

    # Under use_cuda=0, implicit ACL tensor must decline eager ACL launch and execute on CPU.
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        assert jt.core._acl_eager_topk(imp, 2, -1, True, True) is None
        r_cpu = imp.mean()
        r_cpu.sync()
        assert r_cpu.location() == "cpu"
        assert abs(float(r_cpu.item()) - 8.5) < 1e-5

    # Under use_cuda=1 with an explicit frontend placement scope, implicit tensor declines eager.
    with jt.flag_scope(use_cuda=1), torch.no_grad(), torch.device("cpu"):
        assert jt.core._acl_eager_topk(imp, 2, -1, True, True) is None


def test_acl_eager_rope_fastpath_and_guards():
    """Verify Wave 2 PR 3 ACL eager RoPE (BNSD, BSND, broadcast tables, rotate_half C++ cat/mul)
    and safety guards (mutation, override_kernel, autograd, autocast, implicit placement, subclass)."""
    from jittor._runtime.dispatch import override_kernel
    from jittor.backends.acl.kernels import _soc as _acl_soc

    def rotate_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def ref_rope(q_np, c_np, s_np):
        h = q_np.shape[-1] // 2
        rh = np.concatenate((-q_np[..., h:], q_np[..., :h]), axis=-1)
        return q_np * c_np + rh * s_np

    dtypes = [torch.float16, torch.float32]
    if _acl_soc.supports_bfloat16():
        dtypes.append(torch.bfloat16)

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(301)
        for dt in dtypes:
            tol = 5e-2 if dt == torch.bfloat16 else (1e-2 if dt == torch.float16 else 1e-4)
            # BNSD with [1, 1, S, D] broadcast cos/sin
            q_np = rng.standard_normal((2, 4, 32, 64)).astype(np.float32) * 0.5
            c_np = rng.standard_normal((1, 1, 32, 64)).astype(np.float32) * 0.5
            s_np = rng.standard_normal((1, 1, 32, 64)).astype(np.float32) * 0.5
            with torch.no_grad():
                q = torch.tensor(q_np, device="cuda", dtype=dt)
                cos = torch.tensor(c_np, device="cuda", dtype=dt)
                sin = torch.tensor(s_np, device="cuda", dtype=dt)
                jt.sync_all(True)
                is_310p = _acl_soc.soc_name().startswith("Ascend310P")
                out = (q * cos) + (rotate_half(q) * sin)
                if not is_310p:
                    assert out.is_finished, f"expected eager ACL RoPE for {dt}"
                np.testing.assert_allclose(out.float().numpy(), ref_rope(q_np, c_np, s_np), atol=tol, rtol=tol)

                # Commuted operand order: (rotate_half(q) * sin) + (q * cos)
                out_comm = (rotate_half(q) * sin) + (q * cos)
                if not is_310p:
                    assert out_comm.is_finished
                np.testing.assert_allclose(out_comm.float().numpy(), out.float().numpy(), atol=1e-5)

                # Standalone rotate_half materialization must match exact numpy slice
                rh_only = rotate_half(q)
                q_f = q.float().numpy()
                h = q_f.shape[-1] // 2
                np.testing.assert_array_equal(rh_only.float().numpy(), np.concatenate((-q_f[..., h:], q_f[..., :h]), axis=-1))

                # BSND with [2, 32, 1, 64] cos/sin
                q_bsnd = torch.tensor(q_np.transpose(0, 2, 1, 3).copy(), device="cuda", dtype=dt)
                c_bsnd = torch.tensor(c_np.transpose(0, 2, 1, 3).copy(), device="cuda", dtype=dt)
                s_bsnd = torch.tensor(s_np.transpose(0, 2, 1, 3).copy(), device="cuda", dtype=dt)
                jt.sync_all(True)
                out_bsnd = (q_bsnd * c_bsnd) + (rotate_half(q_bsnd) * s_bsnd)
                if not is_310p:
                    assert out_bsnd.is_finished
                np.testing.assert_allclose(
                    out_bsnd.float().numpy(),
                    ref_rope(q_np.transpose(0, 2, 1, 3), c_np.transpose(0, 2, 1, 3), s_np.transpose(0, 2, 1, 3)),
                    atol=tol, rtol=tol,
                )

                # 2D broadcast cos/sin [S, D]
                c2 = cos.reshape(32, 64)
                s2 = sin.reshape(32, 64)
                jt.sync_all(True)
                out_2d = (q * c2) + (rotate_half(q) * s2)
                if not is_310p:
                    assert out_2d.is_finished
                np.testing.assert_allclose(out_2d.float().numpy(), out.float().numpy(), atol=1e-5)

        # Guards (FP32)
        q_np = rng.standard_normal((2, 4, 16, 64)).astype(np.float32) * 0.5
        c_np = rng.standard_normal((1, 1, 16, 64)).astype(np.float32) * 0.5
        s_np = rng.standard_normal((1, 1, 16, 64)).astype(np.float32) * 0.5
        with torch.no_grad():
            q = torch.tensor(q_np, device="cuda", dtype=torch.float32)
            cos = torch.tensor(c_np, device="cuda", dtype=torch.float32)
            sin = torch.tensor(s_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # In-place mutation of q before final + must NOT use stale/mutated q
            q_mut = q.clone()
            jt.sync_all(True)
            qc_m = q_mut * cos
            qrs_m = rotate_half(q_mut) * sin
            q_mut.add_(5.0)
            res_mut = qc_m + qrs_m
            np.testing.assert_allclose(res_mut.numpy(), ref_rope(q_np, c_np, s_np), atol=1e-4)

            # override_kernel("nn.neox_rope.inference", "acl", ...) must be honored
            called = {"rope": 0, "cat": 0}
            def _custom_rope(x, c, s):
                called["rope"] += 1
                return x * 0.0 + 3.25
            with override_kernel("nn.neox_rope.inference", "acl", _custom_rope):
                r_ov = (q * cos) + (rotate_half(q) * sin)
                assert called["rope"] == 1
                np.testing.assert_allclose(r_ov.numpy(), np.full(q_np.shape, 3.25, dtype=np.float32), atol=1e-5)

            # override_kernel("tensor.concat", "acl", ...) must be honored
            def _custom_cat(xs, dim=0):
                called["cat"] += 1
                return jt.core.ops.mapped_concat(xs, dim)
            with override_kernel("tensor.concat", "acl", _custom_cat):
                _ = rotate_half(q)
                assert called["cat"] == 1

            # inference_mode works identically
            with torch.inference_mode():
                out_im = (q * cos) + (rotate_half(q) * sin)
                if not _acl_soc.soc_name().startswith("Ascend310P"):
                    assert out_im.is_finished
                np.testing.assert_allclose(out_im.numpy(), ref_rope(q_np, c_np, s_np), atol=1e-4)

            # autocast declines ACL eager RoPE
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_ac = (q * cos) + (rotate_half(q) * sin)
                assert not out_ac.is_finished
                np.testing.assert_allclose(out_ac.float().numpy(), ref_rope(q_np, c_np, s_np), atol=2e-2)

            # Tensor subclass declines ACL eager RoPE cleanly
            class _RopeSub(torch.Tensor):
                pass
            qs = q.as_subclass(_RopeSub)
            out_sub = (qs * cos) + (rotate_half(qs) * sin)
            np.testing.assert_allclose(out_sub.numpy(), ref_rope(q_np, c_np, s_np), atol=1e-4)

        # Autograd computes exact gradient wrt q
        qg = torch.tensor(q_np, device="cuda", dtype=torch.float32, requires_grad=True)
        cg = torch.tensor(c_np, device="cuda", dtype=torch.float32)
        sg = torch.tensor(s_np, device="cuda", dtype=torch.float32)
        jt.sync_all(True)
        yg = (qg * cg) + (rotate_half(qg) * sg)
        assert not yg.is_finished
        yg.sum().backward()
        # d/dq sum(q*c + rh(q)*s): first half gets c + s_second, second half gets c - s_first
        c_full = np.broadcast_to(c_np, q_np.shape)
        s_full = np.broadcast_to(s_np, q_np.shape)
        ref_grad = np.concatenate([c_full[..., :32] + s_full[..., 32:], c_full[..., 32:] - s_full[..., :32]], axis=-1)
        np.testing.assert_allclose(qg.grad.numpy(), ref_grad, atol=1e-4)

    # Implicit placement FollowRuntime: respects use_cuda=0 after creation under use_cuda=1
    with jt.flag_scope(use_cuda=1):
        qi = jt.array(q_np) + 0.0
        ci = jt.array(c_np) + 0.0
        si = jt.array(s_np) + 0.0
        jt.sync_all(True)
        assert qi.placement_backend == -1
        with torch.no_grad():
            oi_npu = (qi * ci) + (rotate_half(qi) * si)
            assert oi_npu.placement_backend == -1
            np.testing.assert_allclose(oi_npu.numpy(), ref_rope(q_np, c_np, s_np), atol=1e-4)
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        oi_cpu = (qi * ci) + (rotate_half(qi) * si)
        oi_cpu.sync()
        assert oi_cpu.location() == "cpu"
        np.testing.assert_allclose(oi_cpu.numpy(), ref_rope(q_np, c_np, s_np), atol=1e-4)


def test_acl_eager_contiguous_permute_and_strided_views():
    """Verify Wave 2 PR 3 ACL eager contiguous (aclnnPermute + aclnnInplaceCopy)
    and dtype/offset/autograd/keep_graph/implicit-placement guards."""
    from jittor.backends.acl.kernels import _soc as _acl_soc

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(302)
        x_np = rng.standard_normal((2, 16, 32, 64)).astype(np.float32)
        with torch.no_grad():
            for dt in ([torch.float16, torch.float32] + ([torch.bfloat16] if _acl_soc.supports_bfloat16() else [])):
                x = torch.tensor(x_np, device="cuda", dtype=dt)
                jt.sync_all(True)
                # 4D pure permute -> aclnnPermute
                v_perm = x.permute(0, 2, 1, 3)
                assert not v_perm.is_contiguous()
                c_perm = v_perm.contiguous()
                assert c_perm.is_finished and c_perm.is_contiguous()
                np.testing.assert_array_equal(c_perm.float().numpy(), x.float().numpy().transpose(0, 2, 1, 3))

                # Singleton-dim pure permute
                xs = x[:, :1, :, :]
                jt.sync_all(True)
                c_sing = xs.permute(2, 0, 3, 1).contiguous()
                assert c_sing.is_finished and c_sing.is_contiguous()
                np.testing.assert_array_equal(c_sing.float().numpy(), xs.float().numpy().transpose(2, 0, 3, 1))

                # Non-permute strided slice with non-zero storage offset -> aclnnInplaceCopy
                v_slice = x[:, 3:11:2, 5:25:3, 4:60:4].transpose(1, 2)
                c_slice = v_slice.contiguous()
                assert c_slice.is_finished and c_slice.is_contiguous()
                np.testing.assert_array_equal(
                    c_slice.float().numpy(),
                    x.float().numpy()[:, 3:11:2, 5:25:3, 4:60:4].transpose(0, 2, 1, 3),
                )

                # Zero-stride expand -> aclnnInplaceCopy
                row = x[:1, :1, :, :]
                jt.sync_all(True)
                v_exp = row.expand(2, 8, 32, 64)
                c_exp = v_exp.contiguous()
                assert c_exp.is_finished and c_exp.is_contiguous()
                np.testing.assert_array_equal(
                    c_exp.float().numpy(),
                    np.broadcast_to(row.float().numpy(), (2, 8, 32, 64)),
                )

            # Non-float integer dtype (int64) supported
            xi = torch.tensor(np.arange(24, dtype=np.int64).reshape(2, 3, 4), device="cuda")
            jt.sync_all(True)
            ci = xi.permute(2, 0, 1).contiguous()
            assert ci.is_finished and ci.is_contiguous()
            np.testing.assert_array_equal(ci.numpy(), np.arange(24, dtype=np.int64).reshape(2, 3, 4).transpose(2, 0, 1))

            # Note: float64 is verified below outside forbid_backend_fallbacks() since ACL falls back to CPU for f64.

            # keep_graph=1 must decline eager contiguous
            xf = torch.tensor(x_np[:1, :4, :8, :16], device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            with jt.flag_scope(keep_graph=1):
                ck = xf.transpose(1, 2).contiguous()
                assert not ck.is_finished
                np.testing.assert_array_equal(ck.numpy(), x_np[:1, :4, :8, :16].transpose(0, 2, 1, 3))

            # Tensor subclass declines cleanly
            class _ContigSub(torch.Tensor):
                pass
            xsub = xf.as_subclass(_ContigSub)
            csub = xsub.transpose(1, 2).contiguous()
            np.testing.assert_array_equal(csub.numpy(), x_np[:1, :4, :8, :16].transpose(0, 2, 1, 3))

        # Autograd preserves gradient flow
        xg = torch.tensor(x_np[:1, :4, :8, :16], device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        cg = xg.transpose(1, 2).contiguous()
        assert not cg.is_finished
        (cg * 2.0).sum().backward()
        np.testing.assert_allclose(xg.grad.numpy(), np.full((1, 4, 8, 16), 2.0, dtype=np.float32), atol=1e-5)

    # Unsupported dtype for ACL get_dtype (float64) must decline eager cleanly without LOGf crash
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x64 = torch.tensor(np.arange(12, dtype=np.float64).reshape(3, 4), device="cuda")
        jt.sync_all(True)
        c64 = x64.transpose(0, 1).contiguous()
        assert not c64.is_finished
        assert tuple(c64.shape) == (4, 3) and c64.dtype == torch.float64
        del c64, x64

    # Implicit placement FollowRuntime: preserves implicit on NPU and respects use_cuda=0
    with jt.flag_scope(use_cuda=1):
        ximp = jt.array(x_np[:1, :4, :8, :16]) + 0.0
        jt.sync_all(True)
        assert ximp.placement_backend == -1
        with torch.no_grad():
            cimp = jt.core._fast_contiguous(ximp.transpose(1, 2), torch.Tensor)
            assert cimp is not None and cimp.is_finished and cimp.placement_backend == -1
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        cimp_cpu = ximp.transpose(1, 2).contiguous()
        cimp_cpu.sync()
        assert cimp_cpu.location() == "cpu"
        np.testing.assert_array_equal(cimp_cpu.numpy(), x_np[:1, :4, :8, :16].transpose(0, 2, 1, 3))


def test_acl_eager_linear_matmul_nd_and_swiglu_chain():
    """Verify Wave 2 PR 3 ACL eager linear (2D/3D/4D, bias/no-bias), NDx2D matmul,
    full eager SwiGLU chain, and override/autograd/autocast/implicit-placement guards."""
    from jittor._runtime.dispatch import override_kernel
    from jittor.backends.acl.kernels import _soc as _acl_soc

    dtypes = [torch.float16]
    if _acl_soc.supports_fp32_cube():
        dtypes.append(torch.float32)
    if _acl_soc.supports_bfloat16():
        dtypes.append(torch.bfloat16)

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(303)
        for dt in dtypes:
            tol = 5e-2 if dt == torch.bfloat16 else (2e-2 if dt == torch.float16 else 2e-4)
            w_np = rng.standard_normal((48, 32)).astype(np.float32) * 0.2
            b_np = rng.standard_normal((48,)).astype(np.float32) * 0.1
            with torch.no_grad():
                w = torch.tensor(w_np, device="cuda", dtype=dt)
                b = torch.tensor(b_np, device="cuda", dtype=dt)
                for shape in ((8, 32), (2, 8, 32), (2, 3, 4, 32)):
                    x_np = rng.standard_normal(shape).astype(np.float32) * 0.3
                    x = torch.tensor(x_np, device="cuda", dtype=dt)
                    jt.sync_all(True)

                    cube_ok = (dt != torch.float32) or _acl_soc.supports_fp32_cube()
                    y_nb = F.linear(x, w)
                    if cube_ok:
                        assert y_nb.is_finished, f"expected eager linear no-bias for {shape} {dt}"
                    np.testing.assert_allclose(y_nb.float().numpy(), x_np @ w_np.T, atol=tol, rtol=tol)

                    y_b = F.linear(x, w, b)
                    if cube_ok:
                        assert y_b.is_finished, f"expected eager linear with bias for {shape} {dt}"
                    np.testing.assert_allclose(y_b.float().numpy(), x_np @ w_np.T + b_np, atol=tol, rtol=tol)

                # ND x 2D torch.matmul eager path
                cube_ok = (dt != torch.float32) or _acl_soc.supports_fp32_cube()
                x3_np = rng.standard_normal((2, 8, 32)).astype(np.float32) * 0.3
                m2_np = rng.standard_normal((32, 48)).astype(np.float32) * 0.2
                x3 = torch.tensor(x3_np, device="cuda", dtype=dt)
                m2 = torch.tensor(m2_np, device="cuda", dtype=dt)
                jt.sync_all(True)
                mm = torch.matmul(x3, m2)
                if cube_ok:
                    assert mm.is_finished, f"expected eager 3Dx2D matmul for {dt}"
                np.testing.assert_allclose(mm.float().numpy(), x3_np @ m2_np, atol=tol, rtol=tol)

                # Full SwiGLU chain: every intermediate + final output is eager (is_finished=True) when cube supported
                wg_np = rng.standard_normal((64, 32)).astype(np.float32) * 0.2
                wu_np = rng.standard_normal((64, 32)).astype(np.float32) * 0.2
                wd_np = rng.standard_normal((32, 64)).astype(np.float32) * 0.2
                wg = torch.tensor(wg_np, device="cuda", dtype=dt)
                wu = torch.tensor(wu_np, device="cuda", dtype=dt)
                wd = torch.tensor(wd_np, device="cuda", dtype=dt)
                jt.sync_all(True)
                g = F.linear(x3, wg)
                s = F.silu(g)
                u = F.linear(x3, wu)
                m = s * u
                d = F.linear(m, wd)
                if cube_ok:
                    assert g.is_finished and s.is_finished and u.is_finished and m.is_finished and d.is_finished
                g_ref = x3_np @ wg_np.T
                s_ref = g_ref / (1.0 + np.exp(-g_ref))
                d_ref = (s_ref * (x3_np @ wu_np.T)) @ wd_np.T
                np.testing.assert_allclose(d.float().numpy(), d_ref, atol=tol, rtol=tol)

        # Guards: override_kernel on matmul, linear_bias_accumulator, and nn.silu (310P-portable dtype)
        guard_dt = torch.float32 if _acl_soc.supports_fp32_cube() else torch.float16
        guard_tol = 1e-4 if guard_dt == torch.float32 else 2e-2
        x_np = rng.standard_normal((2, 8, 32)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((48, 32)).astype(np.float32) * 0.2
        b_np = rng.standard_normal((48,)).astype(np.float32) * 0.1
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=guard_dt)
            w = torch.tensor(w_np, device="cuda", dtype=guard_dt)
            b = torch.tensor(b_np, device="cuda", dtype=guard_dt)
            jt.sync_all(True)

            hits = {"matmul": 0, "lba": 0, "silu": 0}
            with override_kernel("matmul", "acl", lambda a, rhs, ta=False, tb=False: (hits.__setitem__("matmul", hits["matmul"] + 1) or jt.zeros(tuple(a.shape[:-1]) + (rhs.shape[0] if tb else rhs.shape[1],), dtype=a.dtype) + 2.5)):
                r_mm = F.linear(x, w)
                assert hits["matmul"] >= 1
                np.testing.assert_allclose(r_mm.float().numpy(), np.full((2, 8, 48), 2.5, dtype=np.float32), atol=guard_tol)

            with override_kernel("linear_bias_accumulator", "acl", lambda a, wt, bi: (hits.__setitem__("lba", hits["lba"] + 1) or jt.zeros(a.shape[:-1] + (wt.shape[0],), dtype=a.dtype) + 4.5)):
                r_lba = F.linear(x, w, b)
                assert hits["lba"] >= 1
                np.testing.assert_allclose(r_lba.float().numpy(), np.full((2, 8, 48), 4.5, dtype=np.float32), atol=guard_tol)

            with override_kernel("nn.silu", "acl", lambda t, inplace=False: (hits.__setitem__("silu", hits["silu"] + 1) or t * 0.0 + 7.5)):
                r_si = F.silu(x)
                assert hits["silu"] == 1
                np.testing.assert_allclose(r_si.float().numpy(), np.full(x_np.shape, 7.5, dtype=np.float32), atol=guard_tol)

            # autocast declines eager linear
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_ac = F.linear(x, w, b)
                assert not y_ac.is_finished
                np.testing.assert_allclose(y_ac.float().numpy(), x_np @ w_np.T + b_np, atol=2e-2, rtol=2e-2)

        # Autograd gradients wrt x, w, b
        xg = torch.tensor(x_np, device="cuda", dtype=guard_dt, requires_grad=True)
        wg = torch.tensor(w_np, device="cuda", dtype=guard_dt, requires_grad=True)
        bg = torch.tensor(b_np, device="cuda", dtype=guard_dt, requires_grad=True)
        jt.sync_all(True)
        yg = F.linear(xg, wg, bg)
        yg.sum().backward()
        np.testing.assert_allclose(bg.grad.float().numpy(), np.full((48,), 16.0, dtype=np.float32), atol=guard_tol)
        np.testing.assert_allclose(xg.grad.float().numpy(), np.broadcast_to(w_np.sum(axis=0), x_np.shape), atol=guard_tol)

    # Implicit placement FollowRuntime (FP16 for Ascend310P & 910B portability)
    with jt.flag_scope(use_cuda=1):
        xi = jt.array(x_np.astype(np.float16)) + jt.float16(0.0)
        wi = jt.array(w_np.astype(np.float16)) + jt.float16(0.0)
        bi = jt.array(b_np.astype(np.float16)) + jt.float16(0.0)
        jt.sync_all(True)
        with torch.no_grad():
            yi = F.linear(xi, wi, bi)
            assert yi.is_finished and yi.placement_backend == -1
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        yi_cpu = F.linear(xi, wi, bi)
        yi_cpu.sync()
        assert yi_cpu.location() == "cpu"
        np.testing.assert_allclose(yi_cpu.float32().numpy(), x_np @ w_np.T + b_np, atol=2e-2, rtol=2e-2)


def test_acl_eager_conv_transpose2d_fastpath_and_guards():
    """Verify Wave 2 PR 3 ACL eager conv_transpose2d (F.conv_transpose2d & nn.ConvTranspose2d,
    groups, bias/no-bias, output_padding, dilation) and override/monkeypatch/autograd/autocast/implicit guards."""
    from jittor._runtime.dispatch import override_kernel
    from jittor.backends.acl.kernels import _soc as _acl_soc

    dtypes = [torch.float16]
    if _acl_soc.supports_fp32_cube():
        dtypes.append(torch.float32)
    if _acl_soc.supports_bfloat16():
        dtypes.append(torch.bfloat16)

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(304)
        configs = [
            dict(C=8, OC=12, H=8, W=8, k=4, stride=2, padding=1, output_padding=0, dilation=1, groups=1, bias=True),
            dict(C=8, OC=12, H=6, W=7, k=3, stride=2, padding=1, output_padding=1, dilation=1, groups=1, bias=False),
            dict(C=8, OC=16, H=6, W=6, k=3, stride=1, padding=1, output_padding=0, dilation=2, groups=2, bias=True),
        ]
        for dt in dtypes:
            tol = 5e-2 if dt == torch.bfloat16 else (2e-2 if dt == torch.float16 else 2e-4)
            with torch.no_grad():
                for cfg in configs:
                    x_np = rng.standard_normal((2, cfg["C"], cfg["H"], cfg["W"])).astype(np.float32) * 0.2
                    w_np = rng.standard_normal((cfg["C"], cfg["OC"] // cfg["groups"], cfg["k"], cfg["k"])).astype(np.float32) * 0.2
                    b_np = rng.standard_normal((cfg["OC"],)).astype(np.float32) * 0.1 if cfg["bias"] else None
                    x = torch.tensor(x_np, device="cuda", dtype=dt)
                    w = torch.tensor(w_np, device="cuda", dtype=dt)
                    b = torch.tensor(b_np, device="cuda", dtype=dt) if b_np is not None else None
                    jt.sync_all(True)

                    y_eager = F.conv_transpose2d(
                        x, w, b,
                        stride=cfg["stride"], padding=cfg["padding"],
                        output_padding=cfg["output_padding"], groups=cfg["groups"], dilation=cfg["dilation"],
                    )
                    if dt != torch.float32 or _acl_soc.supports_fp32_cube():
                        assert y_eager.is_finished, f"expected eager conv_transpose2d for {cfg} {dt}"

                    with jt.flag_scope(keep_graph=1):
                        y_ref = F.conv_transpose2d(
                            x, w, b,
                            stride=cfg["stride"], padding=cfg["padding"],
                            output_padding=cfg["output_padding"], groups=cfg["groups"], dilation=cfg["dilation"],
                        )
                        assert not y_ref.is_finished
                    np.testing.assert_allclose(y_eager.float().numpy(), y_ref.float().numpy(), atol=tol, rtol=tol)

        # nn.ConvTranspose2d module path hits eager shortcut too
        mod = torch.nn.ConvTranspose2d(8, 12, kernel_size=4, stride=2, padding=1, bias=True).cuda().half()
        x_m = torch.randn((2, 8, 8, 8), device="cuda", dtype=torch.float16) * 0.2
        jt.sync_all(True)
        with torch.no_grad():
            ym = mod(x_m)
            assert ym.is_finished
            with jt.flag_scope(keep_graph=1):
                ym_ref = mod(x_m)
                assert not ym_ref.is_finished
            np.testing.assert_allclose(ym.float().numpy(), ym_ref.float().numpy(), atol=1e-2, rtol=1e-2)

        # Guards: override_kernel("conv_transpose2d", "acl", ...), monkeypatched jt.nn.conv_transpose2d, autocast, subclass (310P-portable dtype)
        guard_dt = torch.float32 if _acl_soc.supports_fp32_cube() else torch.float16
        guard_tol = 1e-4 if guard_dt == torch.float32 else 2e-2
        x_np = rng.standard_normal((2, 4, 6, 6)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((4, 6, 3, 3)).astype(np.float32) * 0.2
        b_np = rng.standard_normal((6,)).astype(np.float32) * 0.1
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda", dtype=guard_dt)
            w = torch.tensor(w_np, device="cuda", dtype=guard_dt)
            b = torch.tensor(b_np, device="cuda", dtype=guard_dt)
            jt.sync_all(True)

            ov_hits = {"ct": 0, "mp": 0}
            def _custom_ct(inp, wt, bi, stride, padding, output_padding, dilation, groups):
                ov_hits["ct"] += 1
                oh = (inp.shape[2] - 1) * stride[0] - 2 * padding[0] + dilation[0] * (wt.shape[2] - 1) + output_padding[0] + 1
                ow = (inp.shape[3] - 1) * stride[1] - 2 * padding[1] + dilation[1] * (wt.shape[3] - 1) + output_padding[1] + 1
                return jt.zeros((inp.shape[0], wt.shape[1] * groups, oh, ow), dtype=inp.dtype) + 6.25
            with override_kernel("conv_transpose2d", "acl", _custom_ct):
                r_ov = F.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)
                assert ov_hits["ct"] == 1
                np.testing.assert_allclose(r_ov.float().numpy(), np.full((2, 6, 12, 12), 6.25, dtype=np.float32), atol=guard_tol)

            # Monkeypatching jt.nn.conv_transpose2d must bypass eager shortcut
            orig_ct = jt.nn.conv_transpose2d
            try:
                def _mp_ct(*args, **kwargs):
                    ov_hits["mp"] += 1
                    return orig_ct(*args, **kwargs)
                jt.nn.conv_transpose2d = _mp_ct
                _ = F.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)
                assert ov_hits["mp"] == 1
            finally:
                jt.nn.conv_transpose2d = orig_ct

            # autocast declines eager conv_transpose2d
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_ac = F.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)
                assert not y_ac.is_finished

            # Tensor subclass declines cleanly
            class _CtSub(torch.Tensor):
                pass
            r_sub = F.conv_transpose2d(x.as_subclass(_CtSub), w, b, stride=2, padding=1, output_padding=1)
            assert tuple(r_sub.shape) == (2, 6, 12, 12)

        # Autograd gradients wrt x, w, b
        xg = torch.tensor(x_np, device="cuda", dtype=guard_dt, requires_grad=True)
        wg = torch.tensor(w_np, device="cuda", dtype=guard_dt, requires_grad=True)
        bg = torch.tensor(b_np, device="cuda", dtype=guard_dt, requires_grad=True)
        jt.sync_all(True)
        yg = F.conv_transpose2d(xg, wg, bg, stride=2, padding=1, output_padding=1)
        assert not yg.is_finished
        yg.sum().backward()
        np.testing.assert_allclose(bg.grad.float().numpy(), np.full((6,), 2 * 12 * 12, dtype=np.float32), atol=1e-1 if guard_dt == torch.float16 else 1e-3)
        assert xg.grad is not None and wg.grad is not None

    # Implicit placement FollowRuntime (FP16 for Ascend310P & 910B portability)
    with jt.flag_scope(use_cuda=1):
        xi = jt.array(x_np.astype(np.float16)) + jt.float16(0.0)
        wi = jt.array(w_np.astype(np.float16)) + jt.float16(0.0)
        bi = jt.array(b_np.astype(np.float16)) + jt.float16(0.0)
        jt.sync_all(True)
        with torch.no_grad():
            yi = F.conv_transpose2d(xi, wi, bi, stride=2, padding=1, output_padding=1)
            assert yi.is_finished and yi.placement_backend == -1
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        yi_cpu = F.conv_transpose2d(xi, wi, bi, stride=2, padding=1, output_padding=1)
        yi_cpu.sync()
        assert yi_cpu.location() == "cpu"


def test_acl_pr3_review_regressions():
    """Verify all Astra review regressions:
    P0-1 (_fast_contiguous incompatible type), P0-2/P1-2 (mismatched-shape concat & autograd ring isolation),
    P0-3 (seq==1 decode RoPE), P1-1 (custom tensor.concat modification not discarded by RoPE),
    P1-3 (torch.matmul(x3, w2) and @ override_kernel + legacy jt.acl_allow_hf32),
    P1-4 (nn.ConvTranspose2d __torch_function__ hook), P1-5 (conv_transpose2d non-int/bool/3-tuple coercion),
    and P2-2 (dispatch_context / select_kernel / try_dispatch sentinel monkeypatches)."""
    from jittor._runtime import dispatch as _dispatch
    from jittor._runtime.dispatch import override_kernel
    from jittor.backends.acl.kernels import _soc as _acl_soc

    def rotate_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.default_rng(404)

        # P0-1: _fast_contiguous rejects non-VarHolder types safely without memory corruption
        with torch.no_grad():
            t = torch.randn((4, 8), device="cuda", dtype=torch.float32).transpose(0, 1)
            jt.sync_all(True)
            assert jt.core._fast_contiguous(t, object) is None
            assert jt.core._fast_contiguous(t, dict) is None
            class _PlainPy:
                pass
            assert jt.core._fast_contiguous(t, _PlainPy) is None

        # P0-2 / P1-2: mismatched-shape concat must raise shape error (never recover full source from ring)
        with torch.no_grad():
            xm = torch.randn((2, 4, 16, 64), device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            assert jt.core._rotate_half_source(-xm[..., 32:], xm[:1, ..., :32], 3) is None
            with pytest.raises((RuntimeError, ValueError)):
                torch.cat((-xm[..., 32:], xm[:1, ..., :32]), dim=-1)

        # P1-2 autograd: detached alias sharing storage ring must NOT leak into autograd rotate_half
        x_leaf = torch.randn((2, 4, 8, 64), device="cuda", dtype=torch.float32, requires_grad=True)
        _det_alias = x_leaf.detach()
        jt.sync_all(True)
        rh_ag = rotate_half(x_leaf)
        assert not rh_ag.is_finished
        rh_ag.sum().backward()
        assert x_leaf.grad is not None
        expected_g = np.concatenate([np.ones((2, 4, 8, 32), dtype=np.float32), -np.ones((2, 4, 8, 32), dtype=np.float32)], axis=-1)
        np.testing.assert_allclose(x_leaf.grad.numpy(), expected_g, atol=1e-4)

        # P0-3: Autoregressive decode shape [1, 32, 1, 128] FP16 (seq==1) produces finite accurate output
        with torch.no_grad():
            qd_np = rng.standard_normal((1, 32, 1, 128)).astype(np.float32) * 0.5
            cd_np = rng.standard_normal((1, 1, 1, 128)).astype(np.float32) * 0.5
            sd_np = rng.standard_normal((1, 1, 1, 128)).astype(np.float32) * 0.5
            qd = torch.tensor(qd_np, device="cuda", dtype=torch.float16)
            cd = torch.tensor(cd_np, device="cuda", dtype=torch.float16)
            sd = torch.tensor(sd_np, device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            yd = (qd * cd) + (rotate_half(qd) * sd)
            if _acl_soc.soc_name().startswith("Ascend310P"):
                assert not yd.is_finished
            yd_np = yd.float().numpy()
            assert np.all(np.isfinite(yd_np))
            ref_d = qd_np * cd_np + np.concatenate((-qd_np[..., 64:], qd_np[..., :64]), axis=-1) * sd_np
            np.testing.assert_allclose(yd_np, ref_d, atol=2e-2, rtol=2e-2)

        # P1-1: custom tensor.concat returning modified pending expr (+ 1.0) MUST NOT be discarded by RoPE fusion
        with torch.no_grad():
            q_np = rng.standard_normal((2, 4, 16, 64)).astype(np.float32) * 0.3
            c_np = rng.standard_normal((1, 1, 16, 64)).astype(np.float32) * 0.3
            s_np = rng.standard_normal((1, 1, 16, 64)).astype(np.float32) * 0.3
            q = torch.tensor(q_np, device="cuda", dtype=torch.float32)
            c = torch.tensor(c_np, device="cuda", dtype=torch.float32)
            s = torch.tensor(s_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            with override_kernel("tensor.concat", "acl", lambda xs, dim=0: jt.core.ops.mapped_concat(xs, dim) + 1.0):
                y_mod = (q * c) + (rotate_half(q) * s)
                ref_rh = np.concatenate((-q_np[..., 32:], q_np[..., :32]), axis=-1)
                ref_mod = q_np * c_np + (ref_rh + 1.0) * s_np
                np.testing.assert_allclose(y_mod.numpy(), ref_mod, atol=1e-4, rtol=1e-4)

        # P1-3: ND x 2D torch.matmul(x3, w2) and x3 @ w2 MUST honor override_kernel("matmul", "acl", ...) (310P-portable)
        cube_dt = torch.float32 if _acl_soc.supports_fp32_cube() else torch.float16
        cube_tol = 1e-4 if cube_dt == torch.float32 else 2e-2
        with torch.no_grad():
            x3 = torch.randn((2, 8, 32), device="cuda", dtype=cube_dt)
            w2 = torch.randn((32, 48), device="cuda", dtype=cube_dt)
            jt.sync_all(True)
            mm_hits = [0]
            def _ov_mm(a, b, ta=False, tb=False):
                mm_hits[0] += 1
                out_n = b.shape[0] if tb else b.shape[1]
                return jt.zeros(tuple(a.shape[:-1]) + (out_n,), dtype=a.dtype) + 5.25
            with override_kernel("matmul", "acl", _ov_mm):
                r1 = torch.matmul(x3, w2)
                r2 = x3 @ w2
                assert mm_hits[0] >= 2
                np.testing.assert_allclose(r1.float().numpy(), np.full((2, 8, 48), 5.25, dtype=np.float32), atol=cube_tol)
                np.testing.assert_allclose(r2.float().numpy(), np.full((2, 8, 48), 5.25, dtype=np.float32), atol=cube_tol)

        # P1-4: nn.ConvTranspose2d module call honors __torch_function__ hook
        with torch.no_grad():
            tf_hits = [0]
            class _HookTensor(torch.Tensor):
                @classmethod
                def __torch_function__(cls, func, types, args=(), kwargs=None):
                    tf_hits[0] += 1
                    kwargs = {} if kwargs is None else kwargs
                    return super().__torch_function__(func, types, args, kwargs)
            mod_ct = torch.nn.ConvTranspose2d(4, 6, kernel_size=3, stride=2, padding=1).cuda().half()
            xh_raw = torch.randn((1, 4, 6, 6), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            xh = xh_raw.as_subclass(_HookTensor)
            _ = mod_ct(xh)
            assert tf_hits[0] >= 1

        # P1-5: _try_acl_eager_conv_transpose2d declines non-int/bool/wrong-len spatial params without coercion
        from jittor.nn.functional.convolution_transpose import _try_acl_eager_conv_transpose2d
        with torch.no_grad():
            xc = torch.randn((1, 4, 6, 6), device="cuda", dtype=torch.float16)
            wc = torch.randn((4, 6, 3, 3), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            assert _try_acl_eager_conv_transpose2d(xc, wc, None, (1.75, 2), (0, 0), (0, 0), (1, 1), 1) is None
            assert _try_acl_eager_conv_transpose2d(xc, wc, None, (True, 1), (0, 0), (0, 0), (1, 1), 1) is None
            assert _try_acl_eager_conv_transpose2d(xc, wc, None, (1, 1, 1), (0, 0), (0, 0), (1, 1), 1) is None
            assert _try_acl_eager_conv_transpose2d(xc, wc, None, (1, 1), (0, 0), (0, 0), (1, 1), True) is None
            assert _try_acl_eager_conv_transpose2d(xc, wc, None, (1, 1), (0, 0), (0, 0), (1, 1), 1.5) is None

        # P2-2: sentinel monkeypatch of dispatch.dispatch_context (registry unchanged) declines ACL eager shortcuts
        with torch.no_grad():
            orig_dc = _dispatch.dispatch_context
            dc_hits = [0]
            def _wrapped_dc(*args, **kwargs):
                dc_hits[0] += 1
                return orig_dc(*args, **kwargs)
            _wrapped_dc._backend_of = orig_dc._backend_of
            b_lin = torch.randn((48,), device="cuda", dtype=cube_dt)
            w2t = w2.t().contiguous()
            jt.sync_all(True)
            try:
                _dispatch.dispatch_context = _wrapped_dc
                prev = dc_hits[0]
                y_si = F.silu(x3)
                assert not y_si.is_finished and dc_hits[0] > prev

                prev = dc_hits[0]
                y_mm = torch.matmul(x3, w2)
                assert not y_mm.is_finished and dc_hits[0] > prev

                # Without bias, _acl_fast_linear declines -> select_kernel("matmul") invokes
                # _wrapped_dc -> matmul_acl executes after dispatch_context was observed.
                prev = dc_hits[0]
                _ = F.linear(x3, w2t)
                assert dc_hits[0] > prev

                # With bias, _acl_fast_linear declines -> select_kernel("linear_bias_accumulator")
                # invokes _wrapped_dc -> lazy mapped_matmul.
                prev = dc_hits[0]
                y_lin_b = F.linear(x3, w2t, b_lin)
                assert not y_lin_b.is_finished and dc_hits[0] > prev

                prev = dc_hits[0]
                y_rp = (q * c) + (rotate_half(q) * s)
                assert not y_rp.is_finished and dc_hits[0] > prev

                prev = dc_hits[0]
                y_ct = F.conv_transpose2d(xc, wc, stride=2, padding=1)
                assert not y_ct.is_finished and dc_hits[0] > prev
            finally:
                _dispatch.dispatch_context = orig_dc

        # R2 P0-1: is_exact_canonical_frontend_var safely rejects non-VarHolder Python objects
        with torch.no_grad():
            assert jt.core._acl_eager_conv_transpose2d(object(), wc, None, 2, 2, 1, 1, 0, 0, 1, 1, 1, False) is None
            assert jt.core._acl_eager_conv_transpose2d(123, "bad", None, 2, 2, 1, 1, 0, 0, 1, 1, 1, False) is None
            assert jt.core._acl_eager_conv_transpose2d(xc, wc, object(), 2, 2, 1, 1, 0, 0, 1, 1, 1, False) is None

        # R2 P1-1: custom tensor.concat returning modified jt.ternary must NOT be tagged or fused into RoPE
        with torch.no_grad():
            def _custom_ternary_concat(xs, dim=0):
                base = jt.core.ops.mapped_concat(list(xs), dim)
                cond = jt.ones(base.shape, dtype="bool")
                return jt.ternary(cond, base + 2.0, base)
            with override_kernel("tensor.concat", "acl", _custom_ternary_concat):
                rh_tern = rotate_half(q)
                assert not hasattr(rh_tern, "_jt_rotate_half_src")
                qrs_tern = rh_tern * s
                y_tern = (q * c) + qrs_tern
                assert not y_tern.is_finished
                ref_q = q.float().numpy()
                ref_c = c.float().numpy()
                ref_s = s.float().numpy()
                h = ref_q.shape[-1] // 2
                ref_rh = np.concatenate((-ref_q[..., h:], ref_q[..., :h]), axis=-1) + 2.0
                np.testing.assert_allclose(y_tern.float().numpy(), ref_q * ref_c + ref_rh * ref_s, atol=3e-2, rtol=3e-2)

        # R3 P1-1: decorated @functools.wraps(acl_tensor.concat) & wildcard ("tensor.concat", "*") overrides
        with torch.no_grad():
            import functools as _ft
            from jittor.backends.acl.kernels import tensor as _acl_tensor
            @_ft.wraps(_acl_tensor.concat)
            def _wrapped_ternary_concat(xs, dim=0):
                base = jt.core.ops.mapped_concat(list(xs), dim)
                cond = jt.ones(base.shape, dtype="bool")
                return jt.ternary(cond, base + 3.0, base)
            with override_kernel("tensor.concat", "acl", _wrapped_ternary_concat):
                rh_w = rotate_half(q)
                assert not hasattr(rh_w, "_jt_rotate_half_src")
                y_w = (q * c) + (rh_w * s)
                assert not y_w.is_finished
                ref_q, ref_c, ref_s = q.float().numpy(), c.float().numpy(), s.float().numpy()
                h = ref_q.shape[-1] // 2
                ref_rh_w = np.concatenate((-ref_q[..., h:], ref_q[..., :h]), axis=-1) + 3.0
                np.testing.assert_allclose(y_w.float().numpy(), ref_q * ref_c + ref_rh_w * ref_s, atol=3e-2, rtol=3e-2)
            with override_kernel("tensor.concat", "*", _wrapped_ternary_concat):
                rh_wc = rotate_half(q)
                assert not hasattr(rh_wc, "_jt_rotate_half_src")
                y_wc = (q * c) + (rh_wc * s)
                assert not y_wc.is_finished

        # R2/R3 P1-2 & P2-1: reject binary.add, wrong-stride same-ptr sin alias (pending rh_ok), and stale rot_in version (index 7)
        with torch.no_grad():
            from jittor.compat.torch.installers.tensor import method_api as _ma
            s_full = torch.randn(tuple(q.shape), device="cuda", dtype=q.dtype)
            jt.sync_all(True)
            rh_ok = rotate_half(q)
            assert not rh_ok.is_finished
            bad_add = rh_ok + s
            assert _ma._try_fused_neox_rope_add(q * c, q, s, sin_term=bad_add) is None
            b0, b1, seq_l, hd = tuple(q.shape)
            s_wrong_stride = s_full.as_strided((b0, b1, seq_l, hd), (b1 * seq_l * hd, seq_l * hd, 1, seq_l))
            bad_mul = rh_ok * s_wrong_stride
            assert not bad_mul.is_finished
            assert _ma._try_fused_neox_rope_add(q * c, q, s_full, sin_term=bad_mul) is None
            # Rotation-version invalidation (stamp index 7 mismatch while sin_term stays pending):
            rh_v = rotate_half(q)
            qrs_v = rh_v * s
            qc_v = q * c
            assert hasattr(qrs_v, "_jt_rope_sin_stamp") and len(qrs_v._jt_rope_sin_stamp) == 8
            st = qrs_v._jt_rope_sin_stamp
            qrs_v._jt_rope_sin_stamp = st[:7] + (st[7] + 1,)
            assert _ma._try_fused_neox_rope_add(qc_v, q, s, sin_term=qrs_v) is None
            y_stale_rot = qc_v + qrs_v
            assert not y_stale_rot.is_finished

        # R2 P1-3: equal-rank batched torch.matmul / @ / torch.bmm honor override_kernel("batched_matmul", "acl", ...)
        with torch.no_grad():
            a3 = torch.randn((2, 8, 32), device="cuda", dtype=torch.float16)
            b3 = torch.randn((2, 32, 16), device="cuda", dtype=torch.float16)
            a4 = torch.randn((2, 3, 8, 32), device="cuda", dtype=torch.float16)
            b4 = torch.randn((2, 3, 32, 16), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            bmm_hits = [0]
            def _custom_bmm(lhs, rhs, ta=False, tb=False, alpha=1.0):
                bmm_hits[0] += 1
                m = lhs.shape[-1] if ta else lhs.shape[-2]
                n = rhs.shape[-2] if tb else rhs.shape[-1]
                return jt.zeros(tuple(lhs.shape[:-2]) + (m, n), dtype=lhs.dtype) + jt.float16(3.5)
            with override_kernel("batched_matmul", "acl", _custom_bmm):
                r3_mm = torch.matmul(a3, b3)
                assert bmm_hits[0] == 1 and not r3_mm.is_finished
                np.testing.assert_allclose(r3_mm.float().numpy(), np.full((2, 8, 16), 3.5, dtype=np.float32), atol=1e-2)
                r3_at = a3 @ b3
                assert bmm_hits[0] == 2 and not r3_at.is_finished
                r3_bmm = torch.bmm(a3, b3)
                assert bmm_hits[0] == 3 and not r3_bmm.is_finished
                r4_mm = torch.matmul(a4, b4)
                assert bmm_hits[0] == 4 and not r4_mm.is_finished
                r4_at = a4 @ b4
                assert bmm_hits[0] == 5 and not r4_at.is_finished

        # R2 P1-4: conv_transpose2d overflow-safe geometry rejects 2*ph int32 overflow and huge numel cleanly
        with torch.no_grad():
            x_tiny = torch.randn((1, 4, 3, 3), device="cuda", dtype=torch.float16)
            w_tiny = torch.randn((4, 4, 1, 1), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            assert jt.core._acl_eager_conv_transpose2d(
                x_tiny, w_tiny, None, 1073741824, 1073741824, 0, 0, 0, 0, 1, 1, 1, False
            ) is None
            assert jt.core._acl_eager_conv_transpose2d(
                x_tiny, w_tiny, None, 1, 1, 1073741824, 1073741824, 0, 0, 1, 1, 1, False
            ) is None

        # R2 P2-2: sentinel monkeypatches of select_kernel, try_dispatch, and truthy _NATIVE_SELECT
        with torch.no_grad():
            orig_sk = _dispatch.select_kernel
            sk_hits = [0]
            def _wrapped_sk(*args, **kwargs):
                sk_hits[0] += 1
                return orig_sk(*args, **kwargs)
            try:
                _dispatch.select_kernel = _wrapped_sk
                y_si_sk = F.silu(x3)
                assert not y_si_sk.is_finished and sk_hits[0] >= 1
                # matrix.py & convolution_transpose.py bind select_kernel by value, so
                # monkeypatching _dispatch.select_kernel declines our C++ eager paths cleanly.
                y_mm_sk = torch.matmul(x3, w2)
                assert not y_mm_sk.is_finished
                y_ct_sk = F.conv_transpose2d(xc, wc, stride=2, padding=1)
                assert not y_ct_sk.is_finished
            finally:
                _dispatch.select_kernel = orig_sk

            orig_td = _dispatch.try_dispatch
            td_hits = [0]
            def _wrapped_td(*args, **kwargs):
                td_hits[0] += 1
                return orig_td(*args, **kwargs)
            rh_pre = rotate_half(q)
            qrs_pre = rh_pre * s
            qc_pre = q * c
            try:
                _dispatch.try_dispatch = _wrapped_td
                # activation.py binds try_dispatch by value; C++ eager SiLU still declines.
                y_si_td = F.silu(x3)
                assert not y_si_td.is_finished
                # New rotate_half under monkeypatched try_dispatch must NOT be tagged or fused.
                rh_td = rotate_half(q)
                assert not hasattr(rh_td, "_jt_rotate_half_src")
                y_rp_untagged = (q * c) + (rh_td * s)
                assert not y_rp_untagged.is_finished
                # Pre-tagged RoPE terms decline C++ eager RoPE and invoke dynamic _dispatch.try_dispatch.
                prev = td_hits[0]
                y_rp_td = qc_pre + qrs_pre
                assert not y_rp_td.is_finished and td_hits[0] > prev
            finally:
                _dispatch.try_dispatch = orig_td

            orig_ns = _dispatch._NATIVE_SELECT
            ns_hits = [0]
            def _wrapped_ns(op, args, kwargs):
                ns_hits[0] += 1
                return orig_ns(op, args, kwargs) if callable(orig_ns) else None
            try:
                _dispatch._NATIVE_SELECT = _wrapped_ns
                y_si_ns = F.silu(x3)
                assert not y_si_ns.is_finished and ns_hits[0] >= 1
                prev = ns_hits[0]
                y_mm_ns = torch.matmul(x3, w2)
                assert not y_mm_ns.is_finished and ns_hits[0] > prev
                prev = ns_hits[0]
                y_ct_ns = F.conv_transpose2d(xc, wc, stride=2, padding=1)
                assert not y_ct_ns.is_finished and ns_hits[0] > prev
            finally:
                _dispatch._NATIVE_SELECT = orig_ns
