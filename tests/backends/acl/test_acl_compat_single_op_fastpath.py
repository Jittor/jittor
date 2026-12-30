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
            np.testing.assert_allclose(loss.numpy(), ref_l, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(x.grad.numpy(), ref_g, atol=1e-5, rtol=1e-5)

            # Inference path (stop_grad outside no_grad and inside no_grad)
            x_inf = torch.tensor(np_x, device="cuda")
            l_inf = F.cross_entropy(x_inf, t, weight=w, ignore_index=-100, reduction=reduction)
            jt.sync_all(True)
            np.testing.assert_allclose(l_inf.numpy(), ref_l, atol=1e-5, rtol=1e-5)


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
            assert float(l_sum.numpy()) == 0.0
            assert float(np.max(np.abs(x_sum.grad.numpy()))) == 0.0

            x_mean = torch.tensor(np_x, device="cuda", requires_grad=True)
            l_mean = F.cross_entropy(x_mean, t_all, ignore_index=-100, reduction="mean")
            l_mean.backward()
            jt.sync_all(True)
            assert math.isnan(float(l_mean.numpy()))
            assert np.isfinite(x_mean.grad.numpy()).all()
            assert float(np.max(np.abs(x_mean.grad.numpy()))) == 0.0

            x_bf = torch.tensor(np_x, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            t_v = torch.tensor(np.array([0, 3, -100, 5, 7, 1, 16, 2], dtype=np.int64), device="cuda")
            l_bf = F.cross_entropy(x_bf, t_v, ignore_index=-100, reduction="mean")
            l_bf.backward()
            jt.sync_all(True)
            assert np.isfinite(float(l_bf.numpy()))
            assert np.isfinite(x_bf.grad.numpy()).all()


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
            np.testing.assert_allclose(sv.numpy(), exp_sort_val, atol=1e-6)
            np.testing.assert_array_equal(si.numpy(), exp_sort_idx)
            np.testing.assert_allclose(tv.numpy(), exp_sort_val[:, :8], atol=1e-6)
            np.testing.assert_array_equal(ti.numpy(), exp_sort_idx[:, :8])
            exp_lo_idx = np.argsort(x_np, axis=0)[:5]
            exp_lo_val = np.take_along_axis(x_np, exp_lo_idx, axis=0)
            np.testing.assert_allclose(tv_lo.numpy(), exp_lo_val, atol=1e-6)
            np.testing.assert_array_equal(ti_lo.numpy(), exp_lo_idx)

            # Stable sort tie-breaking must preserve input order for equal keys.
            tie = torch.tensor([[2.0, 1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 0.0]], device="cuda")
            jt.sync_all(True)
            tsv, tsi = torch.sort(tie, dim=-1, descending=False, stable=True)
            assert tsv.is_finished and tsi.is_finished
            np.testing.assert_array_equal(tsi.numpy(), np.array([[5, 7, 1, 3, 6, 0, 2, 4]], dtype=np.int64))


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
            np.testing.assert_allclose(g.numpy(), np.take_along_axis(x_np, gidx_np, axis=1), atol=1e-6)

            z = torch.zeros_like(x)
            z.scatter_add_(1, gidx, src)
            assert z.is_finished
            ref_add = np.zeros_like(x_np)
            for r in range(16):
                np.add.at(ref_add[r], gidx_np[r], src_np[r])
            np.testing.assert_allclose(z.numpy(), ref_add, atol=1e-5, rtol=1e-5)

            z32 = torch.zeros_like(x)
            z32.scatter_add_(1, gidx32, src)
            assert z32.is_finished
            np.testing.assert_allclose(z32.numpy(), ref_add, atol=1e-5, rtol=1e-5)

            d = x.clone()
            jt.sync_all(True)
            d.scatter_(1, sidx, src)
            assert d.is_finished
            ref_sc = x_np.copy()
            for r in range(16):
                ref_sc[r, sidx_np[r]] = src_np[r]
            np.testing.assert_allclose(d.numpy(), ref_sc, atol=1e-6)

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
                np.testing.assert_array_equal(pending_z.numpy(), np.zeros((8, 16), dtype=np.float32))
            # And under stock registry, pending-zero scatter_add_ takes eager zero_first path cleanly
            with jt.flag_scope(keep_graph=1):
                pending_z2 = torch.zeros((8, 16), device="cuda", dtype=torch.float32)
            assert not pending_z2.is_finished
            pending_z2.scatter_add_(1, idx, src)
            assert pending_z2.is_finished
            ref_pz = np.zeros((8, 16), dtype=np.float32)
            for r in range(8):
                np.add.at(ref_pz[r], idx_np[r], src_np[r])
            np.testing.assert_allclose(pending_z2.numpy(), ref_pz, atol=1e-5)

            # Expanded zero-stride reduction
            row = torch.tensor(x_np[:1, :], device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            exp_x = row.expand(8, 16)
            np.testing.assert_allclose(exp_x.mean(dim=0).numpy(), x_np[0], atol=1e-5)
            np.testing.assert_allclose(exp_x.sum(dim=0).numpy(), x_np[0] * 8.0, atol=1e-4)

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
            np.testing.assert_allclose((sub + x).numpy(), x_np * 2.0, atol=1e-5)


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
            stats = _attn_mod._sdpa_flash_stats()
            assert stats["hits"] == before_hits + 1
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
