"""Regression tests for Wave 49E CUDA graphics kernels and StepCapture FP32 NN epilogues."""

import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator


def _ref_bmm(a, b, trans_a=False, trans_b=False, alpha=1.0):
    aa = a.swapaxes(-1, -2) if trans_a else a
    bb = b.swapaxes(-1, -2) if trans_b else b
    return (aa.astype(np.float64) @ bb.astype(np.float64)) * float(alpha)


@pytest.mark.cuda
@pytest.mark.parametrize("shape_a,shape_b,ta,tb", [
    ((512, 3, 3), (512, 3, 3), False, False),
    ((512, 3, 3), (512, 3, 3), False, True),
    ((512, 3, 3), (512, 3, 3), True, False),
    ((512, 3, 3), (512, 3, 3), True, True),
    ((512, 2, 3), (512, 3, 2), False, False),
    ((512, 2, 3), (512, 2, 3), False, True),
    ((512, 2, 3), (1, 3, 3), False, False),
    ((1, 3, 2), (512, 2, 4), False, False),
    ((4, 16, 4, 4), (4, 16, 4, 4), False, True),
])
def test_tiny_batched_matmul_fwd_and_bwd(shape_a, shape_b, ta, tb):
    require_accelerator("cuda")
    rng = np.random.default_rng(491)
    a_np = rng.standard_normal(shape_a).astype(np.float32)
    b_np = rng.standard_normal(shape_b).astype(np.float32)

    a = torch.tensor(a_np, device="cuda", requires_grad=True)
    b = torch.tensor(b_np, device="cuda", requires_grad=True)
    aa = a.transpose(-1, -2) if ta else a
    bb = b.transpose(-1, -2) if tb else b
    out = torch.matmul(aa, bb)
    expected = _ref_bmm(a_np, b_np, ta, tb)
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=1e-5, atol=1e-5)

    g_np = rng.standard_normal(expected.shape).astype(np.float32)
    g = torch.tensor(g_np, device="cuda")
    (out * g).sum().backward()

    # Reference gradients in float64
    aa64 = a_np.astype(np.float64).swapaxes(-1, -2) if ta else a_np.astype(np.float64)
    bb64 = b_np.astype(np.float64).swapaxes(-1, -2) if tb else b_np.astype(np.float64)
    g64 = g_np.astype(np.float64)
    daa = g64 @ bb64.swapaxes(-1, -2)
    dbb = aa64.swapaxes(-1, -2) @ g64
    da_ref = daa.swapaxes(-1, -2) if ta else daa
    db_ref = dbb.swapaxes(-1, -2) if tb else dbb
    for axis in range(len(shape_a) - 2):
        if shape_a[axis] == 1 and da_ref.shape[axis] != 1:
            da_ref = da_ref.sum(axis=axis, keepdims=True)
        if shape_b[axis] == 1 and db_ref.shape[axis] != 1:
            db_ref = db_ref.sum(axis=axis, keepdims=True)
    np.testing.assert_allclose(a.grad.cpu().numpy(), da_ref, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(b.grad.cpu().numpy(), db_ref, rtol=2e-4, atol=2e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("cols,inner", [(3, 64), (1, 64), (4, 48)])
def test_small_col_trans_a_batched_matmul_fwd_and_bwd(cols, inner):
    require_accelerator("cuda")
    rng = np.random.default_rng(492 + cols)
    a_np = rng.standard_normal((16, inner, 256)).astype(np.float32)
    b_np = rng.standard_normal((16, inner, cols)).astype(np.float32)

    a = torch.tensor(a_np, device="cuda", requires_grad=True)
    b = torch.tensor(b_np, device="cuda", requires_grad=True)
    out = torch.bmm(a.transpose(1, 2), b)
    expected = a_np.swapaxes(1, 2).astype(np.float64) @ b_np.astype(np.float64)
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=2e-5, atol=2e-5)

    g_np = rng.standard_normal(expected.shape).astype(np.float32)
    (out * torch.tensor(g_np, device="cuda")).sum().backward()

    g64 = g_np.astype(np.float64)
    da_ref = (g64 @ b_np.astype(np.float64).swapaxes(1, 2)).swapaxes(1, 2)
    db_ref = a_np.astype(np.float64) @ g64
    np.testing.assert_allclose(a.grad.cpu().numpy(), da_ref, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(b.grad.cpu().numpy(), db_ref, rtol=2e-4, atol=2e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("a_shape,trans_b", [
    ((4096, 3), False),
    ((4096, 3), True),
    ((64, 64, 4), True),
])
def test_tiny_2d_matmul_fwd_and_bwd(a_shape, trans_b):
    require_accelerator("cuda")
    rng = np.random.default_rng(493)
    k = a_shape[-1]
    n = 3
    a_np = rng.standard_normal(a_shape).astype(np.float32)
    b_np = rng.standard_normal((n, k) if trans_b else (k, n)).astype(np.float32)

    a = torch.tensor(a_np, device="cuda", requires_grad=True)
    b = torch.tensor(b_np, device="cuda", requires_grad=True)
    rhs = b.transpose(0, 1) if trans_b else b
    out = a @ rhs
    b_eff = b_np.T if trans_b else b_np
    expected = a_np.astype(np.float64) @ b_eff.astype(np.float64)
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=1e-5, atol=1e-5)

    g_np = rng.standard_normal(expected.shape).astype(np.float32)
    (out * torch.tensor(g_np, device="cuda")).sum().backward()
    da_ref = g_np.astype(np.float64) @ b_eff.astype(np.float64).T
    db_raw = a_np.reshape(-1, k).astype(np.float64).T @ g_np.reshape(-1, n).astype(np.float64)
    db_ref = db_raw.T if trans_b else db_raw
    np.testing.assert_allclose(a.grad.cpu().numpy(), da_ref, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(b.grad.cpu().numpy(), db_ref, rtol=5e-4, atol=5e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("mode,keepdim", [
    ("dense", False),
    ("dense", True),
    ("add", False),
    ("gather", False),
    ("gather_add", False),
    ("gather_add", True),
])
def test_fused_strided_softmax_weighted_sum(mode, keepdim):
    require_accelerator("cuda")
    rng = np.random.default_rng(494)
    B, N, K, C = 2, 64, 16, 128
    logits_np = rng.standard_normal((B, N, K, C)).astype(np.float32)
    delta_np = rng.standard_normal((B, N, K, C)).astype(np.float32)
    v2_np = rng.standard_normal((B, N, K, C)).astype(np.float32)
    table_np = rng.standard_normal((B * N, C)).astype(np.float32)
    idx_np = rng.integers(-B * N, B * N, size=(B * N * K,), dtype=np.int64)
    scale = 0.0883883476

    with torch.no_grad():
        logits = torch.tensor(logits_np, device="cuda")
        delta = torch.tensor(delta_np, device="cuda")
        v2 = torch.tensor(v2_np, device="cuda")
        table = torch.tensor(table_np, device="cuda")
        idx = torch.tensor(idx_np, device="cuda")
        jt.sync([logits, delta, v2, table, idx], device_sync=True)

        w = torch.softmax(logits * scale, dim=2)
        if mode == "dense":
            out = (w * delta).sum(dim=2, keepdim=keepdim)
            val_np = delta_np
        elif mode == "add":
            out = (w * (delta + v2)).sum(dim=2, keepdim=keepdim)
            val_np = delta_np + v2_np
        elif mode == "gather":
            v = table.index_select(0, idx).reshape(B, N, K, C)
            out = (w * v).sum(dim=2, keepdim=keepdim)
            val_np = table_np[idx_np].reshape(B, N, K, C)
        else:
            v = table.index_select(0, idx).reshape(B, N, K, C)
            out = (w * (v + delta)).sum(dim=2, keepdim=keepdim)
            val_np = table_np[idx_np].reshape(B, N, K, C) + delta_np

        assert out._producer_op() == "code"
        scaled = logits_np.astype(np.float64) * scale
        shifted = scaled - scaled.max(axis=2, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=2, keepdims=True)
        ref = (probs * val_np.astype(np.float64)).sum(axis=2, keepdims=keepdim)
        np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("cols,k,largest", [
    (128, 16, True),
    (128, 16, False),
    (513, 12, False),
    (1024, 16, False),
    (1024, 32, True),
    (2048, 32, False),
])
def test_warp_select_topk_exact_and_ties(cols, k, largest):
    require_accelerator("cuda")
    rng = np.random.default_rng(495 + cols + k)
    rows = 128
    x_np = rng.standard_normal((rows, cols)).astype(np.float32)
    # Inject exact ties and +/-0.0 in row 0, and NaNs in row 1
    x_np[0, :20] = 0.5
    x_np[0, 20:25] = -0.0
    x_np[0, 25:30] = 0.0
    x_np[1, 7] = np.nan
    x_np[1, 13] = np.nan

    with torch.no_grad():
        x = torch.tensor(x_np, device="cuda")
        vals, ids = torch.topk(x, k=k, dim=-1, largest=largest, sorted=True)
        vals_np = vals.cpu().numpy()
        ids_np = ids.cpu().numpy()

    # Check non-NaN rows against stable numpy reference
    for r in range(2, rows):
        order = np.argsort(-x_np[r] if largest else x_np[r], kind="mergesort")[:k]
        np.testing.assert_array_equal(ids_np[r], order)
        np.testing.assert_array_equal(vals_np[r], x_np[r][order])

    # Check tie-breaking on row 0 (smaller index wins)
    order0 = np.argsort(-x_np[0] if largest else x_np[0], kind="mergesort")[:k]
    np.testing.assert_array_equal(ids_np[0], order0)
    np.testing.assert_array_equal(vals_np[0], x_np[0][order0])

    # Check NaN ordering on row 1 (largest=True puts NaNs first; largest=False puts NaNs last)
    if largest:
        assert np.isnan(vals_np[1, 0]) and np.isnan(vals_np[1, 1])
        assert list(ids_np[1, :2]) == [7, 13]
    else:
        assert not np.any(np.isnan(vals_np[1]))


@pytest.mark.cuda
def test_step_capture_fp32_nn_linear_relu_and_bcast_sub_gather_add():
    require_accelerator("cuda")
    rng = np.random.default_rng(496)
    B, N, K, C = 2, 128, 16, 128
    lin1 = torch.nn.Linear(C, C).cuda().eval()
    lin2 = torch.nn.Linear(C, C).cuda().eval()
    q_np = rng.standard_normal((B, N, 1, C)).astype(np.float32)
    kt_np = rng.standard_normal((B * N, C)).astype(np.float32)
    idx_np = rng.integers(0, B * N, size=(B * N * K,), dtype=np.int64)
    delta_np = rng.standard_normal((B, N, K, C)).astype(np.float32)

    def block(q, kt, idx, delta):
        k = kt.index_select(0, idx).reshape(B, N, K, C)
        h = torch.relu(lin1(q - k + delta))
        return lin2(h)

    with torch.no_grad(), jt.flag_scope(backend_fallback="error", auto_graph_replay=0):
        q = torch.tensor(q_np, device="cuda")
        kt = torch.tensor(kt_np, device="cuda")
        idx = torch.tensor(idx_np, device="cuda")
        delta = torch.tensor(delta_np, device="cuda")
        jt.sync([q, kt, idx, delta], device_sync=True)

        ref = block(q, kt, idx, delta).cpu().numpy()
        compiled = torch.compile(block, mode="reduce-overhead", dynamic=False)
        for _ in range(6):
            out = compiled(q, kt, idx, delta)
            out.sync()
        assert compiled.stats["graph"] > 0
        np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-4, atol=1e-4)
