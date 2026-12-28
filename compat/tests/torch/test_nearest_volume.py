"""Nearest interpolation on NCDHW tensors, including repeated gradient indices."""
import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from _device_assertions import require_residency
from _helpers.capability import require_accelerator


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("kwargs,target", [
    ({"size": (5, 8, 10)}, (5, 8, 10)),
    ({"size": 2}, (2, 2, 2)),
    ({"size": (3, 4, 5)}, (3, 4, 5)),
    ({"scale_factor": 2}, (6, 8, 10)),
    ({"scale_factor": (1.6, 0.75, 2)}, (4, 3, 10)),
    ({"scale_factor": (1.6, 0.75, 2), "recompute_scale_factor": True}, (4, 3, 10)),
])
def test_nearest_volume_forward_and_backward(device, kwargs, target):
    if device == "cuda":
        require_accelerator("cuda")
    data = np.arange(120, dtype=np.float32).reshape(1, 2, 3, 4, 5)
    with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
        x = torch.tensor(data, device=device, requires_grad=True)
        if kwargs.get("size") == (5, 8, 10):
            kwargs = {"size": torch.empty((1, 2, *target), device=device).shape[-3:]}
        y = F.interpolate(x, mode="nearest", **kwargs)
        ref = data
        scales = kwargs.get("scale_factor")
        for axis, length in enumerate(target, 2):
            if scales is None or kwargs.get("recompute_scale_factor"):
                src = np.arange(length) * data.shape[axis] // length
            else:
                scale = scales[axis - 2] if isinstance(scales, tuple) else scales
                src = np.floor(np.arange(length) / scale).astype(int)
            ref = np.take(ref, src, axis=axis)
        seed = np.arange(ref.size, dtype=np.float32).reshape(ref.shape) % 7 - 3
        (y * torch.tensor(seed, device=device)).sum().backward()
        dx = np.bincount(ref.astype(int).ravel(), weights=seed.ravel(), minlength=data.size)
        require_residency(y, device)
        require_residency(x.grad, device)
        np.testing.assert_array_equal(y.detach().cpu().numpy(), ref)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), dx.reshape(data.shape))


@pytest.mark.parametrize("kwargs", [
    {}, {"size": (3, 4)}, {"size": 4, "scale_factor": 2},
    {"size": (2, 0, 4)}, {"scale_factor": -1}, {"scale_factor": (1, 2)},
    {"size": 3, "align_corners": False}, {"size": 3, "recompute_scale_factor": True},
])
def test_nearest_volume_invalid_options(kwargs):
    with pytest.raises((ValueError, RuntimeError)):
        F.interpolate(torch.zeros((1, 1, 2, 3, 4), device="cpu"), mode="nearest", **kwargs)
