"""Fused CUDA RoI Align training forward and backward parity tests."""

import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.compat.torch import vision


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("aligned, ratio", [(False, -1), (True, 0), (True, 2), (False, 3)])
def test_cuda_roi_align_training_forward_and_backward_parity(dtype, aligned, ratio, monkeypatch):
    require_accelerator("cuda")

    def fail_composite(*args, **kwargs):
        pytest.fail("expected fused CUDA RoI Align training kernel")

    rng = np.random.default_rng(73)
    x_np = rng.standard_normal((2, 8, 9, 11)).astype(np.float32)
    rois_np = np.array(
        [
            [0.0, -2.0, -1.5, 9.5, 8.5],
            [0.0, 1.25, 0.75, 7.25, 6.5],
            [1.0, 0.5, 1.0, 10.0, 8.0],
            [1.0, 3.0, 3.0, 3.0, 3.0],
            [1.0, 20.0, 20.0, 25.0, 25.0],
        ],
        dtype=np.float32,
    )
    dy_np = rng.standard_normal((5, 8, 3, 4)).astype(np.float32)
    torch_dtype = getattr(torch, dtype)

    ref_dtype = torch.float64 if dtype == "float64" else torch.float32

    with jt.flag_scope(backend_fallback="error"):
        # Reference: CPU composite in fp32 (or fp64 for float64) on the exact cast inputs
        x_q = torch.tensor(x_np, dtype=torch_dtype, device="cpu")
        r_q = torch.tensor(rois_np, dtype=torch_dtype, device="cpu")
        dy_q = torch.tensor(dy_np, dtype=torch_dtype, device="cpu")
        x_cpu = x_q.to(ref_dtype).detach().requires_grad_(True)
        r_cpu = r_q.to(ref_dtype)
        dy_cpu = dy_q.to(ref_dtype)
        y_cpu = vision.roi_align(x_cpu, r_cpu, (3, 4), spatial_scale=0.75, sampling_ratio=ratio, aligned=aligned)
        (y_cpu * dy_cpu).sum().backward()

        # Fused CUDA training path (non-contiguous transposed view too)
        monkeypatch.setattr(vision, "_roi_align_composite", fail_composite)
        x_cuda_base = torch.tensor(x_np.transpose(0, 1, 3, 2), dtype=torch_dtype, device="cuda")
        x_cuda = x_cuda_base.transpose(-1, -2).detach().requires_grad_(True)
        r_cuda = torch.tensor(rois_np, dtype=torch_dtype, device="cuda")
        dy_cuda = torch.tensor(dy_np, dtype=torch_dtype, device="cuda")
        y_cuda = vision.roi_align(x_cuda, r_cuda, (3, 4), spatial_scale=0.75, sampling_ratio=ratio, aligned=aligned)
        (y_cuda * dy_cuda).sum().backward()
        y_cuda.sync()
        x_cuda.grad.sync()

    assert y_cuda.location() == "device"
    assert x_cuda.grad.location() == "device"
    tol = {"float64": 1e-11, "float32": 2e-5, "float16": 5e-3, "bfloat16": 2e-2}[dtype]
    np.testing.assert_allclose(
        y_cuda.detach().to(ref_dtype).cpu().numpy(),
        y_cpu.detach().cpu().numpy(),
        atol=tol,
        rtol=tol,
    )
    np.testing.assert_allclose(
        x_cuda.grad.to(ref_dtype).cpu().numpy(),
        x_cpu.grad.cpu().numpy(),
        atol=tol,
        rtol=tol,
    )


@pytest.mark.cuda
def test_cuda_roi_align_training_large_channel_tiles_and_higher_order():
    require_accelerator("cuda")
    rng = np.random.default_rng(91)
    # Large channel + area shape exercises V=4 channel tiling on forward and backward
    x_np = rng.standard_normal((2, 16, 16, 16)).astype(np.float32)
    rois_np = np.array(
        [[0.0, 1.0, 1.0, 14.0, 14.0], [1.0, 2.0, 0.5, 13.5, 15.0]] * 16,
        dtype=np.float32,
    )
    dy_np = rng.standard_normal((32, 16, 12, 12)).astype(np.float32)

    with jt.flag_scope(backend_fallback="error"):
        x_cpu = torch.tensor(x_np, dtype=torch.float32, device="cpu", requires_grad=True)
        r_cpu = torch.tensor(rois_np, dtype=torch.float32, device="cpu")
        dy_cpu = torch.tensor(dy_np, dtype=torch.float32, device="cpu")
        y_cpu = vision.roi_align(x_cpu, r_cpu, (12, 12), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        (y_cpu * dy_cpu).sum().backward()

        x_cuda = torch.tensor(x_np, dtype=torch.float32, device="cuda", requires_grad=True)
        r_cuda = torch.tensor(rois_np, dtype=torch.float32, device="cuda")
        dy_cuda = torch.tensor(dy_np, dtype=torch.float32, device="cuda")
        y_cuda = vision.roi_align(x_cuda, r_cuda, (12, 12), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        (y_cuda * dy_cuda).sum().backward()
        np.testing.assert_allclose(y_cuda.detach().cpu().numpy(), y_cpu.detach().cpu().numpy(), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(x_cuda.grad.cpu().numpy(), x_cpu.grad.cpu().numpy(), atol=5e-5, rtol=5e-5)

        # Higher-order autograd (create_graph=True): derivative of grad_x w.r.t. grad_y
        x_ho = torch.tensor(x_np[:1, :4, :8, :8], dtype=torch.float32, device="cuda", requires_grad=True)
        r_ho = torch.tensor([[0.0, 0.5, 0.5, 6.5, 6.5]], dtype=torch.float32, device="cuda")
        dy_ho = torch.tensor(dy_np[:1, :4, :2, :2], dtype=torch.float32, device="cuda", requires_grad=True)
        y_ho = vision.roi_align(x_ho, r_ho, (2, 2), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        (gx,) = torch.autograd.grad((y_ho * dy_ho).sum(), (x_ho,), create_graph=True)
        (gdy,) = torch.autograd.grad(gx.sum(), (dy_ho,))
        # Because roi_align is linear, d/d(dy) [sum(A^T dy)] == A(ones)
        expected_gdy = vision.roi_align(torch.ones_like(x_ho), r_ho, (2, 2), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        np.testing.assert_allclose(gdy.detach().cpu().numpy(), expected_gdy.detach().cpu().numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype, upstream_dtype",
    [
        ("float16", "float32"),
        ("bfloat16", "float32"),
        ("float32", "float64"),
    ],
)
def test_cuda_roi_align_mixed_dtype_upstream_gradients(dtype, upstream_dtype, monkeypatch):
    require_accelerator("cuda")

    def fail_composite(*args, **kwargs):
        pytest.fail("expected fused CUDA RoI Align training kernel")

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((2, 8, 9, 11)).astype(np.float32)
    rois_np = np.array(
        [
            [0.0, -1.5, -1.0, 8.5, 7.5],
            [0.0, 1.25, 0.75, 7.25, 6.5],
            [1.0, 0.5, 1.0, 10.0, 8.0],
            [1.0, 20.0, 20.0, 25.0, 25.0],
        ],
        dtype=np.float32,
    )
    bias_np = rng.standard_normal((4, 8, 3, 4)).astype(np.float32)
    torch_dtype = getattr(torch, dtype)
    up_torch_dtype = getattr(torch, upstream_dtype)
    ref_dtype = torch.float64 if dtype == "float64" else torch.float32
    tol = {"float32": 2e-5, "float16": 5e-3, "bfloat16": 3e-2}[dtype]

    with jt.flag_scope(backend_fallback="error"):
        # CPU reference for (y + bias_up)^2.sum() and y.sum(dtype=up)
        x_q = torch.tensor(x_np, dtype=torch_dtype, device="cpu")
        r_q = torch.tensor(rois_np, dtype=torch_dtype, device="cpu")
        b_up_cpu = torch.tensor(bias_np, dtype=up_torch_dtype, device="cpu")

        x_ref_add = x_q.to(ref_dtype).detach().requires_grad_(True)
        y_ref_add = vision.roi_align(x_ref_add, r_q.to(ref_dtype), (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        z_ref_add = y_ref_add.to(up_torch_dtype) + b_up_cpu
        (z_ref_add * z_ref_add).sum().backward()

        x_ref_sum = x_q.to(ref_dtype).detach().requires_grad_(True)
        y_ref_sum = vision.roi_align(x_ref_sum, r_q.to(ref_dtype), (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        y_ref_sum.sum(dtype=up_torch_dtype).backward()

        monkeypatch.setattr(vision, "_roi_align_composite", fail_composite)

        # 1. Torch frontend: (y + bias_up)^2.sum().backward()
        x_add = torch.tensor(x_np, dtype=torch_dtype, device="cuda", requires_grad=True)
        r_cuda = torch.tensor(rois_np, dtype=torch_dtype, device="cuda")
        b_up_cuda = torch.tensor(bias_np, dtype=up_torch_dtype, device="cuda")
        y_add = vision.roi_align(x_add, r_cuda, (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        z_add = y_add + b_up_cuda
        (z_add * z_add).sum().backward()
        x_add.grad.sync()
        assert x_add.grad.dtype == torch_dtype
        assert x_add.grad.location() == "device"
        np.testing.assert_allclose(
            x_add.grad.to(ref_dtype).cpu().numpy(),
            x_ref_add.grad.cpu().numpy(),
            atol=tol,
            rtol=tol,
        )

        # 2. Torch frontend: y.sum(dtype=upstream_dtype).backward()
        x_sum = torch.tensor(x_np, dtype=torch_dtype, device="cuda", requires_grad=True)
        y_sum = vision.roi_align(x_sum, r_cuda, (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        y_sum.sum(dtype=up_torch_dtype).backward()
        x_sum.grad.sync()
        assert x_sum.grad.dtype == torch_dtype
        assert x_sum.grad.location() == "device"
        np.testing.assert_allclose(
            x_sum.grad.to(ref_dtype).cpu().numpy(),
            x_ref_sum.grad.cpu().numpy(),
            atol=tol,
            rtol=tol,
        )

        # 3. Native Jittor autograd: BinaryOp::grad delivers upstream_dtype dout
        #    directly to RoIAlignCUDA.grad without downcasting.
        x_jt = jt.array(x_np).cast(dtype)
        r_jt = jt.array(rois_np).cast(dtype)
        b_jt = jt.array(bias_np).cast(upstream_dtype)
        y_jt = vision.roi_align(x_jt, r_jt, (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        z_jt = y_jt + b_jt
        gx_jt = jt.grad((z_jt * z_jt).sum(), x_jt)
        gx_jt.sync()
        assert str(gx_jt.dtype) == dtype
        assert gx_jt.location() == "device"
        np.testing.assert_allclose(
            gx_jt.cast("float32").numpy(),
            x_ref_add.grad.cpu().numpy(),
            atol=tol,
            rtol=tol,
        )

        # 4. Torch Tensor forward paired with raw Jittor grad (verifies canonical
        #    dtype normalization when saved dtype comes from torch.Tensor and
        #    upstream dout arrives as a raw jt.Var of wider dtype).
        x_mix = torch.tensor(x_np, dtype=torch_dtype, device="cuda", requires_grad=True)
        y_mix = vision.roi_align(x_mix, r_cuda, (3, 4), spatial_scale=0.75, sampling_ratio=2, aligned=True)
        gx_mix = jt.grad((y_mix + b_jt).sum(), x_mix)
        gx_mix.sync()
        assert gx_mix.dtype == torch_dtype
        assert gx_mix.location() == "device"
        np.testing.assert_allclose(
            gx_mix.detach().to(ref_dtype).cpu().numpy(),
            x_ref_sum.grad.cpu().numpy(),
            atol=tol,
            rtol=tol,
        )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype, upstream_dtype",
    [
        ("float16", "float32"),
        ("bfloat16", "float32"),
        ("float32", "float64"),
    ],
)
def test_cuda_roi_align_mixed_dtype_higher_order_gradients(dtype, upstream_dtype, monkeypatch):
    require_accelerator("cuda")

    def fail_composite(*args, **kwargs):
        pytest.fail("expected fused CUDA RoI Align training kernel")

    rng = np.random.default_rng(149)
    x_np = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    rois_np = np.array(
        [[0.0, 0.5, 0.5, 6.5, 6.5], [0.0, 1.5, 1.0, 7.0, 6.0]],
        dtype=np.float32,
    )
    dy_np = rng.standard_normal((2, 4, 2, 2)).astype(np.float32)
    w_np = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    torch_dtype = getattr(torch, dtype)
    up_torch_dtype = getattr(torch, upstream_dtype)
    ref_dtype = torch.float64 if dtype == "float64" else torch.float32
    tol = {"float32": 2e-5, "float16": 5e-3, "bfloat16": 2e-2}[dtype]

    with jt.flag_scope(backend_fallback="error"):
        monkeypatch.setattr(vision, "_roi_align_composite", fail_composite)

        # 1. Torch autograd create_graph=True with mixed-dtype 2nd-order upstream
        x = torch.tensor(x_np, dtype=torch_dtype, device="cuda", requires_grad=True)
        r = torch.tensor(rois_np, dtype=torch_dtype, device="cuda")
        dy = torch.tensor(dy_np, dtype=torch_dtype, device="cuda", requires_grad=True)
        w_up = torch.tensor(w_np, dtype=up_torch_dtype, device="cuda")
        y = vision.roi_align(x, r, (2, 2), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        (gx,) = torch.autograd.grad((y * dy).sum(), (x,), create_graph=True)
        (gdy,) = torch.autograd.grad((gx * w_up).sum(), (dy,))
        gdy.sync()
        expected = vision.roi_align(
            w_up.to(torch_dtype), r, (2, 2), spatial_scale=1.0, sampling_ratio=2, aligned=True
        )
        assert gdy.dtype == torch_dtype
        assert gdy.location() == "device"
        np.testing.assert_allclose(
            gdy.detach().to(ref_dtype).cpu().numpy(),
            expected.detach().to(ref_dtype).cpu().numpy(),
            atol=tol,
            rtol=tol,
        )

        # 2. Native Jittor 2nd-order grad: delivers upstream_dtype grad_grad_x
        #    directly to RoIAlignBwdCUDA.grad without downcasting.
        x_jt = jt.array(x_np).cast(dtype)
        r_jt = jt.array(rois_np).cast(dtype)
        dy_jt = jt.array(dy_np).cast(dtype)
        w_jt_up = jt.array(w_np).cast(upstream_dtype)
        y_jt = vision.roi_align(x_jt, r_jt, (2, 2), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        gx_jt = jt.grad((y_jt * dy_jt).sum(), x_jt, retain_graph=True)
        gdy_jt = jt.grad((gx_jt * w_jt_up).sum(), dy_jt)
        gdy_jt.sync()
        assert str(gdy_jt.dtype) == dtype
        assert gdy_jt.location() == "device"
        np.testing.assert_allclose(
            gdy_jt.cast("float32").numpy(),
            expected.detach().to(ref_dtype).cpu().numpy(),
            atol=tol,
            rtol=tol,
        )
