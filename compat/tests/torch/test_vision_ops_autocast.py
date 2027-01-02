"""Regression tests for mixed-dtype and autocast handling in vision ops."""

import numpy as np
import pytest
import torch
import torchvision.ops as tv_ops

import jittor as jt
from _helpers.capability import require_accelerator


_DEVICES = ["cpu"] + ([pytest.param("cuda", marks=pytest.mark.cuda)] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "box_dtype,score_dtype",
    [
        (torch.float32, torch.float16),
        (torch.float16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float64, torch.float32),
    ],
)
def test_nms_and_batched_nms_accept_mixed_float_dtypes(device, box_dtype, score_dtype):
    if device == "cuda":
        require_accelerator("cuda")
    boxes_f32 = torch.tensor(
        [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]],
        dtype=torch.float32,
        device=device,
    )
    scores_f32 = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32, device=device)
    idxs = torch.tensor([0, 0, 1], dtype=torch.int64, device=device)

    boxes = boxes_f32.to(box_dtype)
    scores = scores_f32.to(score_dtype)
    ac_dtype = torch.float16 if device == "cuda" else torch.bfloat16

    with jt.flag_scope(backend_fallback="error"):
        keep_nms = tv_ops.nms(boxes, scores, 0.5)
        keep_bnms = tv_ops.batched_nms(boxes, scores, idxs, 0.5)
        assert keep_nms.dtype == torch.int64 and keep_nms.device.type == device
        assert keep_bnms.dtype == torch.int64 and keep_bnms.device.type == device
        np.testing.assert_array_equal(keep_nms.cpu().numpy(), [0, 2])
        np.testing.assert_array_equal(keep_bnms.cpu().numpy(), [0, 2])

        with torch.autocast(device_type=device, dtype=ac_dtype):
            keep_ac = tv_ops.batched_nms(boxes, scores, idxs, 0.5)
        assert keep_ac.dtype == torch.int64 and keep_ac.device.type == device
        np.testing.assert_array_equal(keep_ac.cpu().numpy(), [0, 2])


@pytest.mark.parametrize("device", _DEVICES)
def test_nms_rejects_non_float_inputs(device):
    if device == "cuda":
        require_accelerator("cuda")
    boxes_i = torch.tensor([[0, 0, 10, 10]], dtype=torch.int32, device=device)
    scores_f = torch.tensor([0.9], dtype=torch.float32, device=device)
    with pytest.raises(TypeError, match="floating-point"):
        tv_ops.nms(boxes_i, scores_f, 0.5)


@pytest.mark.parametrize(
    "device,ac_dtype",
    [("cpu", torch.bfloat16)]
    + (
        [
            pytest.param("cuda", torch.float16, marks=pytest.mark.cuda),
            pytest.param("cuda", torch.bfloat16, marks=pytest.mark.cuda),
        ]
        if torch.cuda.is_available()
        else []
    ),
)
def test_roi_align_mixed_float_under_autocast(device, ac_dtype):
    if device == "cuda":
        require_accelerator("cuda")
    rng = np.random.RandomState(42)
    x_np = rng.randn(2, 4, 8, 8).astype(np.float32)
    rois_np = np.array([[0.0, 0.0, 0.0, 4.0, 4.0], [1.0, 2.0, 2.0, 6.0, 6.0]], dtype=np.float32)

    x_ref = torch.tensor(x_np, dtype=torch.float32, device=device)
    rois_ref = torch.tensor(rois_np, dtype=torch.float32, device=device)
    y_ref = tv_ops.roi_align(x_ref, rois_ref, (2, 2), aligned=True).detach().cpu().numpy()

    atol = 3e-2 if ac_dtype == torch.bfloat16 else 1e-2

    # Half features + FP32 rois (tensor and list[Tensor] form) -> output preserves input dtype.
    x_half = torch.tensor(x_np, dtype=ac_dtype, device=device, requires_grad=True)
    with jt.flag_scope(backend_fallback="error"), torch.autocast(device_type=device, dtype=ac_dtype):
        y1 = tv_ops.roi_align(x_half, rois_ref, (2, 2), aligned=True)
        y1_list = tv_ops.roi_align(
            x_half,
            [rois_ref[0:1, 1:], rois_ref[1:2, 1:]],
            (2, 2),
            aligned=True,
        )
    assert y1.dtype == ac_dtype and y1.device.type == device
    assert y1_list.dtype == ac_dtype and y1_list.device.type == device
    np.testing.assert_allclose(y1.detach().float().cpu().numpy(), y_ref, atol=atol, rtol=atol)
    np.testing.assert_allclose(y1_list.detach().float().cpu().numpy(), y_ref, atol=atol, rtol=atol)
    y1.float().sum().backward()
    assert x_half.grad is not None and x_half.grad.dtype == ac_dtype

    # FP32 features + half rois -> output stays FP32 (input dtype).
    rois_half = rois_ref.to(ac_dtype)
    with jt.flag_scope(backend_fallback="error"), torch.autocast(device_type=device, dtype=ac_dtype):
        y2 = tv_ops.roi_align(x_ref, rois_half, (2, 2), aligned=True)
    assert y2.dtype == torch.float32 and y2.device.type == device
    np.testing.assert_allclose(y2.detach().cpu().numpy(), y_ref, atol=atol, rtol=atol)

    # Empty rois under autocast preserves input dtype.
    empty_rois = torch.empty((0, 5), dtype=torch.float32, device=device)
    with jt.flag_scope(backend_fallback="error"), torch.autocast(device_type=device, dtype=ac_dtype):
        y_empty = tv_ops.roi_align(x_half.detach(), empty_rois, (2, 2), aligned=True)
    assert y_empty.dtype == ac_dtype and tuple(y_empty.shape) == (0, 4, 2, 2)

    # Reject mixed dtypes outside autocast, under enabled=False, cross-device, or with float64.
    with pytest.raises(TypeError, match="same dtype"):
        tv_ops.roi_align(x_half.detach(), rois_ref, (2, 2), aligned=True)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        with torch.autocast(device_type=device, enabled=False):
            with pytest.raises(TypeError, match="same dtype"):
                tv_ops.roi_align(x_half.detach(), rois_ref, (2, 2), aligned=True)
    other_dev = "cpu" if device == "cuda" else "cuda"
    if other_dev == "cpu" or torch.cuda.is_available():
        with torch.autocast(device_type=other_dev):
            with pytest.raises(TypeError, match="same dtype"):
                tv_ops.roi_align(x_half.detach(), rois_ref, (2, 2), aligned=True)
    x64 = torch.tensor(x_np, dtype=torch.float64, device=device)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        with pytest.raises(TypeError, match="same dtype"):
            tv_ops.roi_align(x64, rois_ref, (2, 2), aligned=True)


@pytest.mark.parametrize(
    "device,ac_dtype",
    [("cpu", torch.bfloat16)]
    + (
        [
            pytest.param("cuda", torch.float16, marks=pytest.mark.cuda),
            pytest.param("cuda", torch.bfloat16, marks=pytest.mark.cuda),
        ]
        if torch.cuda.is_available()
        else []
    ),
)
def test_deform_conv2d_mixed_float_under_autocast(device, ac_dtype):
    if device == "cuda":
        require_accelerator("cuda")
    rng = np.random.RandomState(7)
    x_np = rng.randn(1, 2, 6, 6).astype(np.float32) * 0.25
    off_np = rng.randn(1, 2 * 3 * 3, 4, 4).astype(np.float32) * 0.1
    w_np = rng.randn(3, 2, 3, 3).astype(np.float32) * 0.25
    b_np = rng.randn(3).astype(np.float32) * 0.1
    m_np = np.ones((1, 3 * 3, 4, 4), dtype=np.float32)

    x_ref = torch.tensor(x_np, dtype=torch.float32, device=device)
    off_ref = torch.tensor(off_np, dtype=torch.float32, device=device)
    w_ref = torch.tensor(w_np, dtype=torch.float32, device=device)
    b_ref = torch.tensor(b_np, dtype=torch.float32, device=device)
    m_ref = torch.tensor(m_np, dtype=torch.float32, device=device)
    y_ref = tv_ops.deform_conv2d(x_ref, off_ref, w_ref, b_ref, mask=m_ref).detach().cpu().numpy()

    atol = 3e-2 if ac_dtype == torch.bfloat16 else 1e-2

    x_half = torch.tensor(x_np, dtype=ac_dtype, device=device, requires_grad=True)
    w_fp32 = torch.tensor(w_np, dtype=torch.float32, device=device, requires_grad=True)
    with jt.flag_scope(backend_fallback="error"), torch.autocast(device_type=device, dtype=ac_dtype):
        y1 = tv_ops.deform_conv2d(x_half, off_ref, w_fp32, b_ref, mask=m_ref)
    assert y1.dtype == ac_dtype and y1.device.type == device
    np.testing.assert_allclose(y1.detach().float().cpu().numpy(), y_ref, atol=atol, rtol=atol)
    y1.float().sum().backward()
    assert x_half.grad is not None and x_half.grad.dtype == ac_dtype
    assert w_fp32.grad is not None and w_fp32.grad.dtype == torch.float32

    # FP32 input with half weight/offset -> output stays FP32 (input dtype).
    with jt.flag_scope(backend_fallback="error"), torch.autocast(device_type=device, dtype=ac_dtype):
        y2 = tv_ops.deform_conv2d(x_ref, off_ref.to(ac_dtype), w_ref.to(ac_dtype), b_ref, mask=m_ref)
    assert y2.dtype == torch.float32 and y2.device.type == device
    np.testing.assert_allclose(y2.detach().cpu().numpy(), y_ref, atol=atol, rtol=atol)

    # Reject mixed dtypes outside autocast or with float64.
    with pytest.raises(TypeError, match="common floating-point dtype"):
        tv_ops.deform_conv2d(x_half.detach(), off_ref, w_ref, b_ref, mask=m_ref)
    x64 = torch.tensor(x_np, dtype=torch.float64, device=device)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        with pytest.raises(TypeError, match="common floating-point dtype"):
            tv_ops.deform_conv2d(x64, off_ref, w_ref, b_ref, mask=m_ref)
