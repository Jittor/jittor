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
    jt.flags.use_cuda = 1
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
    jt.flags.use_cuda = 1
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
    jt.flags.use_cuda = 1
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
    jt.flags.use_cuda = 1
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
    jt.flags.use_cuda = 1
    arr = np.zeros((4, 6), dtype=np.float32)
    arr[1, 5] = 2.0
    with forbid_backend_fallbacks():
        v = torch.tensor(arr, dtype=torch.bfloat16, device="cuda")
        assert bool(torch.any(v).numpy()) is True
        assert bool(torch.all(v).numpy()) is False
        np.testing.assert_array_equal(torch.any(v, dim=1).numpy(), arr.any(axis=1))


def test_leading_fancy_index_and_take_zero_fallback():
    jt.flags.use_cuda = 1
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
    jt.flags.use_cuda = 1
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
