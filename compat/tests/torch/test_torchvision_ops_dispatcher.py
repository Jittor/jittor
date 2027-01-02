"""Tests for torch.ops.torchvision dispatcher ops and pure-Python torchvision.ops patches."""

from types import ModuleType
import numpy as np
import pytest
import torch

import jittor as jt
from jittor.compat.torch import vision as jt_vision
from _helpers.capability import require_accelerator


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_torchvision_ops_dispatcher_roi_align_and_backward(device):
    if device == "cuda":
        require_accelerator("cuda")
    assert torch.library.has_registered_op("torchvision::roi_align")
    assert torch.library.has_registered_op("torchvision::qroi_align")
    with jt.flag_scope(backend_fallback="error"):
        rng = np.random.default_rng(11)
        x_np = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)
        rois_np = np.array(
            [[0.0, 1.0, 1.0, 5.0, 5.0], [1.0, 0.5, 2.0, 6.5, 7.0]],
            dtype=np.float32,
        )
        x_op = torch.tensor(x_np, device=device, requires_grad=True)
        rois_op = torch.tensor(rois_np, device=device)
        out_op = torch.ops.torchvision.roi_align(x_op, rois_op, 1.0, 3, 4, 2, True)
        assert out_op.device.type == device
        assert tuple(out_op.shape) == (2, 4, 3, 4)
        out_op.sum().backward()

        x_ref = torch.tensor(x_np, device=device, requires_grad=True)
        rois_ref = torch.tensor(rois_np, device=device)
        out_ref = jt_vision.roi_align(x_ref, rois_ref, (3, 4), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        out_ref.sum().backward()

        np.testing.assert_allclose(out_op.detach().cpu().numpy(), out_ref.detach().cpu().numpy(), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(x_op.grad.cpu().numpy(), x_ref.grad.cpu().numpy(), atol=1e-6, rtol=1e-6)

    with pytest.raises(NotImplementedError, match="qroi_align"):
        torch.ops.torchvision.qroi_align(x_op, rois_op, 1.0, 3, 4, 2, True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("use_mask", [False, True])
def test_torchvision_ops_dispatcher_deform_conv2d(device, use_mask):
    if device == "cuda":
        require_accelerator("cuda")
    assert torch.library.has_registered_op("torchvision::deform_conv2d")
    with jt.flag_scope(backend_fallback="error"):
        rng = np.random.default_rng(23)
        x_np = rng.standard_normal((1, 4, 6, 6)).astype(np.float32)
        w_np = rng.standard_normal((6, 2, 3, 3)).astype(np.float32)  # groups = 2
        off_np = rng.standard_normal((1, 2 * 3 * 3, 4, 4)).astype(np.float32) * 0.25
        mask_np = rng.uniform(0.5, 1.5, size=(1, 3 * 3, 4, 4)).astype(np.float32)
        bias_np = rng.standard_normal((6,)).astype(np.float32)

        x_op = torch.tensor(x_np, device=device, requires_grad=True)
        w_op = torch.tensor(w_np, device=device, requires_grad=True)
        off_op = torch.tensor(off_np, device=device, requires_grad=True)
        mask_op = torch.tensor(mask_np if use_mask else np.zeros((1, 1), dtype=np.float32), device=device)
        bias_op = torch.tensor(bias_np, device=device, requires_grad=True)
        out_op = torch.ops.torchvision.deform_conv2d(
            x_op, w_op, off_op, mask_op, bias_op, 1, 1, 0, 0, 1, 1, 2, 1, use_mask
        )
        out_op.sum().backward()

        x_ref = torch.tensor(x_np, device=device, requires_grad=True)
        w_ref = torch.tensor(w_np, device=device, requires_grad=True)
        off_ref = torch.tensor(off_np, device=device, requires_grad=True)
        mask_ref = torch.tensor(mask_np, device=device) if use_mask else None
        bias_ref = torch.tensor(bias_np, device=device, requires_grad=True)
        out_ref = jt_vision.deform_conv2d(
            x_ref, off_ref, w_ref, bias=bias_ref, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=mask_ref
        )
        out_ref.sum().backward()

        np.testing.assert_allclose(out_op.detach().cpu().numpy(), out_ref.detach().cpu().numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(x_op.grad.cpu().numpy(), x_ref.grad.cpu().numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(w_op.grad.cpu().numpy(), w_ref.grad.cpu().numpy(), atol=1e-5, rtol=1e-5)

        with pytest.raises(ValueError, match="weight groups"):
            torch.ops.torchvision.deform_conv2d(
                x_op.detach(), w_op.detach(), off_op.detach(), mask_op, bias_op.detach(),
                1, 1, 0, 0, 1, 1, 1, 1, use_mask
            )
        with pytest.raises(ValueError, match="offset groups"):
            torch.ops.torchvision.deform_conv2d(
                x_op.detach(), w_op.detach(), off_op.detach(), mask_op, bias_op.detach(),
                1, 1, 0, 0, 1, 1, 2, 2, use_mask
            )


def test_torchvision_module_patches_respect_has_ops_and_route_cpu_cuda():
    from jittor.compat import module_patcher

    patches = module_patcher.registered_module_patches()
    for target in (
        "torchvision.ops.boxes",
        "torchvision.ops.roi_align",
        "torchvision.ops.deform_conv",
        "torchvision.ops",
    ):
        assert target in patches and patches[target]

    # When torchvision.extension is absent (stub) or native C++ ops report available,
    # patches must be no-ops.
    fake_boxes = ModuleType("torchvision.ops.boxes")
    sentinel_nms = object()
    fake_boxes.nms = sentinel_nms
    fake_boxes.batched_nms = sentinel_nms
    orig_needs = jt_vision._needs_torchvision_op_patch
    try:
        jt_vision._needs_torchvision_op_patch = lambda: False
        assert not jt_vision._patch_torchvision_boxes(fake_boxes)
        assert fake_boxes.nms is sentinel_nms

        jt_vision._needs_torchvision_op_patch = lambda: True
        assert jt_vision._patch_torchvision_boxes(fake_boxes)
        assert fake_boxes.nms is jt_vision._tv_nms
        assert fake_boxes.batched_nms is jt_vision._tv_batched_nms

        # Verify empty boxes and uint8 category indices on patched batched_nms
        with jt.flag_scope(backend_fallback="error"):
            empty_b = torch.zeros((0, 4), dtype=torch.float32)
            empty_s = torch.zeros((0,), dtype=torch.float32)
            empty_i = torch.zeros((0,), dtype=torch.uint8)
            assert tuple(fake_boxes.batched_nms(empty_b, empty_s, empty_i, 0.5).shape) == (0,)

            b = torch.tensor([[0.0, 0.0, 3.0, 3.0], [0.0, 0.0, 3.0, 3.0]])
            s = torch.tensor([0.8, 0.9])
            i_u8 = torch.tensor([1, 2], dtype=torch.uint8)
            keep = fake_boxes.batched_nms(b, s, i_u8, 0.3)
            np.testing.assert_array_equal(keep.cpu().numpy(), [1, 0])
    finally:
        jt_vision._needs_torchvision_op_patch = orig_needs
