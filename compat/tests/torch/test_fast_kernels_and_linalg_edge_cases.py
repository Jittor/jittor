"""Regression tests for CUDA fast kernels, linalg NaN/error paths, and loss/pooling edge cases."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_avgpool2d_and_maxpool2d_2x2s2_odd_offset_views(dtype):
    base_cpu = torch.arange(1, 18, dtype=torch.float32).to(dtype)
    x_cpu = base_cpu[1:].view(1, 1, 4, 4)
    x_cuda = base_cpu.cuda()[1:].view(1, 1, 4, 4)
    torch.cuda.synchronize()

    avg_cpu = F.avg_pool2d(x_cpu, kernel_size=2, stride=2)
    avg_cuda = F.avg_pool2d(x_cuda, kernel_size=2, stride=2)
    max_cpu = F.max_pool2d(x_cpu, kernel_size=2, stride=2)
    max_cuda = F.max_pool2d(x_cuda, kernel_size=2, stride=2)
    torch.cuda.synchronize()

    np.testing.assert_allclose(avg_cuda.float().cpu().numpy(), avg_cpu.float().numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(max_cuda.float().cpu().numpy(), max_cpu.float().numpy(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(36, 36), (8, 12)])
def test_linalg_svd_nan_raises_linalg_error_on_cuda(shape):
    a = torch.eye(max(shape), dtype=torch.float32, device="cuda")[:shape[0], :shape[1]].contiguous()
    a[0, 0] = float("nan")
    a.sync()
    with pytest.raises(np.linalg.LinAlgError):
        u, s, vh = torch.linalg.svd(a, full_matrices=False)
        _ = s.cpu().numpy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [2, 32, 68])
def test_linalg_det_slogdet_inv_solve_nan_parity(n):
    nan_sub = np.eye(n, dtype=np.float32)
    nan_sub[0, 0] = 0.0
    nan_sub[0, 1] = 1.0
    nan_sub[1, 0] = np.nan
    nan_diag = np.eye(n, dtype=np.float32)
    nan_diag[0, 0] = np.nan

    for arr in (nan_sub, nan_diag):
        for dev in ("cpu", "cuda"):
            t = torch.tensor(arr, dtype=torch.float32, device=dev)
            d = torch.linalg.det(t)
            sign, logabs = torch.linalg.slogdet(t)
            assert np.isnan(float(d.cpu().item())), f"det not NaN on {dev} N={n}"
            assert np.isnan(float(sign.cpu().item())), f"slogdet.sign not NaN on {dev} N={n}"
            assert np.isnan(float(logabs.cpu().item())), f"slogdet.logabsdet not NaN on {dev} N={n}"

    # nan_diag: inv and solve should propagate NaN without raising Singular matrix.
    for dev in ("cpu", "cuda"):
        t = torch.tensor(nan_diag, dtype=torch.float32, device=dev)
        b = torch.ones((n, 2), dtype=torch.float32, device=dev)
        inv_res = torch.linalg.inv(t).cpu().numpy()
        solve_res = torch.linalg.solve(t, b).cpu().numpy()
        assert np.isnan(inv_res[0, 0]), f"inv did not propagate NaN on {dev} N={n}"
        assert np.isnan(solve_res[0, 0]), f"solve did not propagate NaN on {dev} N={n}"

    # Genuinely singular zero-pivot matrix must still raise LinAlgError.
    sing = np.eye(n, dtype=np.float32)
    sing[0, 0] = 0.0
    t_sing = torch.tensor(sing, dtype=torch.float32, device="cuda")
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.inv(t_sing)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_empty_loss_and_trace_return_defined_values_on_cuda():
    # Pre-dirty the CUDA allocator pool with nonzero sentinel values.
    dirty = [torch.full((64,), 1234.5, dtype=torch.float32, device="cuda") for _ in range(16)]
    torch.cuda.synchronize()
    del dirty
    jt.gc()

    x = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    t = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    for fn in (F.mse_loss, F.l1_loss, F.smooth_l1_loss, F.binary_cross_entropy_with_logits):
        out_sum = float(fn(x, t, reduction="sum").cpu().item())
        out_mean = float(fn(x, t, reduction="mean").cpu().item())
        assert out_sum == 0.0, f"{fn.__name__} sum on empty returned {out_sum}"
        assert np.isnan(out_mean), f"{fn.__name__} mean on empty returned {out_mean}"

    tr = float(torch.trace(x).cpu().item())
    assert tr == 0.0, f"trace on empty (0, 4) returned {tr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_index_add_inplace_self_overlap_offset_view_and_pending_reader_on_cuda():
    rng = np.random.RandomState(41)
    rows = 4096
    x_np = rng.randn(rows, 4).astype(np.float32)
    idx_np = ((np.arange(rows) * 131 + 7) % rows).astype(np.int64)

    with torch.no_grad():
        # (a) Self-aliasing x.index_add_(0, idx, x) must match CPU deterministically.
        xc = torch.tensor(x_np)
        xg = torch.tensor(x_np, device="cuda")
        ic = torch.tensor(idx_np)
        ig = torch.tensor(idx_np, device="cuda")
        torch.cuda.synchronize()
        xc.index_add_(0, ic, xc)
        xg.index_add_(0, ig, xg)
        np.testing.assert_allclose(xg.cpu().numpy(), xc.numpy(), rtol=1e-4, atol=1e-4)

        # (b) Non-zero byte-offset slice view must update base[1:], not base[0:].
        base_np = np.zeros((5, 4), dtype=np.float32)
        src_np = np.ones((2, 4), dtype=np.float32) * 3.0
        base_g = torch.tensor(base_np, device="cuda")
        view_g = base_g[1:]
        torch.cuda.synchronize()
        view_g.index_add_(0, torch.tensor([0, 2], device="cuda", dtype=torch.int64),
                          torch.tensor(src_np, device="cuda"))
        expected = np.zeros((5, 4), dtype=np.float32)
        expected[1] = 3.0
        expected[3] = 3.0
        np.testing.assert_allclose(base_g.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)

        # (c) Pending lazy reader must observe pre-write bytes.
        dst = torch.full((4, 4), 2.0, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        lazy_z = jt.ops.add(dst, 10.0)
        dst.index_add_(0, torch.tensor([0, 1], device="cuda", dtype=torch.int64),
                       torch.full((2, 4), 5.0, dtype=torch.float32, device="cuda"))
        np.testing.assert_allclose(lazy_z.cpu().numpy(), np.full((4, 4), 12.0), rtol=1e-6)

        # (d) Empty index with CPU/CUDA device mismatch must not silently succeed.
        empty_idx_cpu = torch.empty((0,), dtype=torch.int64, device="cpu")
        empty_src_cuda = torch.empty((0, 4), dtype=torch.float32, device="cuda")
        with pytest.raises((RuntimeError, ValueError)):
            dst.index_add_(0, empty_idx_cpu, empty_src_cuda)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_entropy_and_nll_zero_weight_neg_inf_label_smoothing_fp16_and_all_ignored_double_backward():
    # (a) Zero class weight with -inf target logit must return 0.0, not NaN.
    for c in (8, 128, 2048):
        logits = torch.zeros((4, c), dtype=torch.float32, device="cuda")
        logits[0, 0] = float("-inf")
        target = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
        weight = torch.ones((c,), dtype=torch.float32, device="cuda")
        weight[0] = 0.0
        ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
        nll = F.nll_loss(logits, target, weight=weight, reduction="none")
        assert float(ce[0].cpu().item()) == 0.0, f"CE zero-weight -inf returned {ce[0].item()} for C={c}"
        assert float(nll[0].cpu().item()) == 0.0, f"NLL zero-weight -inf returned {nll[0].item()} for C={c}"

    # (b) label_smoothing in float16 with large vocab C=8192 and ignored -inf row.
    x_fp16 = torch.randn((4, 8192), dtype=torch.float16, device="cuda")
    x_fp16[3, :] = float("-inf")
    x_fp16.requires_grad_(True)
    t_ls = torch.tensor([0, 1, 2, -100], dtype=torch.int64, device="cuda")
    loss_ls = F.cross_entropy(x_fp16, t_ls, ignore_index=-100, label_smoothing=0.1)
    assert loss_ls.dtype == torch.float16
    assert np.isfinite(float(loss_ls.float().cpu().item())), f"FP16 label_smoothing loss non-finite: {loss_ls.item()}"
    loss_ls.backward()
    assert np.isfinite(x_fp16.grad.float().cpu().numpy()).all(), "FP16 label_smoothing grad has NaN/Inf"

    # (c) 2nd-order gradient when all targets equal ignore_index must be finite zero.
    x2 = torch.randn((4, 8), dtype=torch.float32, device="cuda", requires_grad=True)
    t2 = torch.zeros((4,), dtype=torch.int64, device="cuda")
    loss2 = F.cross_entropy(x2, t2, ignore_index=0, reduction="mean")
    (g1,) = torch.autograd.grad(loss2, (x2,), create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), (x2,))
    np.testing.assert_allclose(g2.cpu().numpy(), np.zeros((4, 8), dtype=np.float32), atol=1e-6)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_avg_pool2d_and_3d_divisor_override_boundary_windows(dev):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # 2D: padding=1, count_include_pad=False, divisor_override=2
    x2 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
    out2 = torch._C._nn.avg_pool2d(x2, (2, 2), (2, 2), (1, 1), False, False, 2)
    # Windows over padded 5x5 grid with stride 2: top-left has 1 element, top-right has 2,
    # bottom-left has 2, bottom-right has 4 -> sums [[1, 2], [2, 4]], divided by 2.
    expected2 = np.array([[[[0.5, 1.0], [1.0, 2.0]]]], dtype=np.float32)
    np.testing.assert_allclose(out2.cpu().numpy(), expected2, rtol=1e-6, atol=1e-6)

    # 2D: ceil_mode=True, divisor_override=3
    out2_ceil = F.avg_pool2d(x2, kernel_size=2, stride=2, ceil_mode=True, divisor_override=3)
    expected2_ceil = np.array([[[[4.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0]]]], dtype=np.float32)
    np.testing.assert_allclose(out2_ceil.cpu().numpy(), expected2_ceil, rtol=1e-6, atol=1e-6)

    # 3D: padding=1, count_include_pad=False, divisor_override=4
    x3 = torch.ones((1, 1, 2, 2, 2), dtype=torch.float32, device=dev)
    out3 = torch._C._nn.avg_pool3d(x3, (2, 2, 2), (2, 2, 2), (1, 1, 1), False, False, 4)
    # Every corner window of 2x2x2 padded by 1 contains exactly 1 input element -> sum=1, /4 = 0.25.
    expected3 = np.full((1, 1, 2, 2, 2), 0.25, dtype=np.float32)
    np.testing.assert_allclose(out3.cpu().numpy(), expected3, rtol=1e-6, atol=1e-6)

    with pytest.raises(RuntimeError):
        F.avg_pool2d(x2, kernel_size=2, divisor_override=0)
