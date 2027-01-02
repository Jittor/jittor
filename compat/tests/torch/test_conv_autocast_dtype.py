"""Regression tests for mixed-dtype convolutions under torch.autocast."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


_CONV_CASES = [
    ("conv1d", F.conv1d, (2, 4, 8), (6, 4, 3), (6,)),
    ("conv2d", F.conv2d, (2, 4, 8, 8), (6, 4, 3, 3), (6,)),
    ("conv3d", F.conv3d, (2, 4, 4, 6, 6), (6, 4, 3, 3, 3), (6,)),
    ("conv_transpose1d", F.conv_transpose1d, (2, 4, 6), (4, 6, 3), (6,)),
    ("conv_transpose2d", F.conv_transpose2d, (2, 4, 6, 6), (4, 6, 3, 3), (6,)),
    ("conv_transpose3d", F.conv_transpose3d, (2, 4, 4, 5, 5), (4, 6, 3, 3, 3), (6,)),
]


@pytest.mark.parametrize(
    "device,ac_dtype",
    [("cpu", torch.bfloat16)]
    + ([("cuda", torch.float16), ("cuda", torch.bfloat16), ("cuda", torch.float32)] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("name,fn,x_shape,w_shape,b_shape", _CONV_CASES)
def test_conv_mixed_float_inputs_allowed_under_autocast(device, ac_dtype, name, fn, x_shape, w_shape, b_shape):
    rng = np.random.RandomState(17 + len(x_shape))
    x_np = rng.randn(*x_shape).astype(np.float32) * 0.25
    w_np = rng.randn(*w_shape).astype(np.float32) * 0.25
    b_np = rng.randn(*b_shape).astype(np.float32) * 0.1

    # FP32 reference without autocast
    x_ref = torch.tensor(x_np, dtype=torch.float32, device=device)
    w_ref = torch.tensor(w_np, dtype=torch.float32, device=device)
    b_ref = torch.tensor(b_np, dtype=torch.float32, device=device)
    y_ref = fn(x_ref, w_ref, b_ref).detach().cpu().numpy()

    in_dtype = torch.float16 if ac_dtype == torch.float32 else ac_dtype
    atol = 3e-2 if ac_dtype == torch.bfloat16 else 1e-2

    # Case 1: half activation (e.g. from upstream autocast op) with FP32 weight & bias
    x_half = torch.tensor(x_np, dtype=in_dtype, device=device, requires_grad=True)
    w_fp32 = torch.tensor(w_np, dtype=torch.float32, device=device, requires_grad=True)
    b_fp32 = torch.tensor(b_np, dtype=torch.float32, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        y1 = fn(x_half, w_fp32, b_fp32)
    assert y1.dtype == ac_dtype
    assert y1.device.type == device
    np.testing.assert_allclose(y1.detach().float().cpu().numpy(), y_ref, atol=atol, rtol=atol)
    y1.float().sum().backward()
    assert x_half.grad is not None and x_half.grad.dtype == in_dtype
    assert w_fp32.grad is not None and w_fp32.grad.dtype == torch.float32
    assert b_fp32.grad is not None and b_fp32.grad.dtype == torch.float32

    # Case 2: FP32 activation with half weight & FP32 bias
    x_fp32 = torch.tensor(x_np, dtype=torch.float32, device=device)
    w_half = torch.tensor(w_np, dtype=in_dtype, device=device)
    b_fp32_2 = torch.tensor(b_np, dtype=torch.float32, device=device)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        y2 = fn(x_fp32, w_half, b_fp32_2)
    assert y2.dtype == ac_dtype
    assert y2.device.type == device
    np.testing.assert_allclose(y2.detach().float().cpu().numpy(), y_ref, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_conv_mixed_dtypes_still_rejected_without_autocast_or_ineligible(device):
    x16 = torch.randn(1, 3, 6, 6, dtype=torch.float16, device=device)
    w32 = torch.randn(4, 3, 3, 3, dtype=torch.float32, device=device)
    b32 = torch.randn(4, dtype=torch.float32, device=device)

    with pytest.raises(RuntimeError, match="expected scalar type Float16 but found Float32"):
        F.conv2d(x16, w32, b32)

    # Matching input/weight with mismatched bias reports bias's dtype.
    x32 = torch.randn(1, 3, 6, 6, dtype=torch.float32, device=device)
    b16 = torch.randn(4, dtype=torch.float16, device=device)
    with pytest.raises(RuntimeError, match="expected scalar type Float32 but found Float16"):
        F.conv2d(x32, w32, b16)

    ac_dtype = torch.float16 if device == "cuda" else torch.bfloat16

    # Nested enabled=False disables autocast and must reject mixed dtypes.
    with torch.autocast(device_type=device, dtype=ac_dtype):
        with torch.autocast(device_type=device, enabled=False):
            with pytest.raises(RuntimeError, match="expected scalar type Float16 but found Float32"):
                F.conv2d(x16, w32, b32)

    # Cross-device autocast must not authorize mixed dtypes on the other device.
    other_dev = "cpu" if device == "cuda" else "cuda"
    if other_dev == "cpu" or torch.cuda.is_available():
        other_dtype = torch.bfloat16 if other_dev == "cpu" else torch.float16
        with torch.autocast(device_type=other_dev, dtype=other_dtype):
            with pytest.raises(RuntimeError, match="expected scalar type Float16 but found Float32"):
                F.conv2d(x16, w32, b32)

    # Float64 and integer tensors are never autocast-eligible.
    x64 = torch.randn(1, 3, 6, 6, dtype=torch.float64, device=device)
    xi32 = torch.ones(1, 3, 6, 6, dtype=torch.int32, device=device)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        with pytest.raises(RuntimeError, match="expected scalar type Float64 but found Float32"):
            F.conv2d(x64, w32, b32)
        with pytest.raises(RuntimeError, match="expected scalar type Int32 but found Float32"):
            F.conv2d(xi32, w32, b32)

    # nn.Conv2d and nn.ConvTranspose2d end-to-end with half input and FP32 parameters.
    conv = nn.Conv2d(3, 4, 3, padding=1).to(device)
    deconv = nn.ConvTranspose2d(4, 3, 3, padding=1).to(device)
    with torch.autocast(device_type=device, dtype=ac_dtype):
        out = conv(x32.to(ac_dtype))
        out_t = deconv(out)
    assert out.dtype == ac_dtype and tuple(out.shape) == (1, 4, 6, 6)
    assert out_t.dtype == ac_dtype and tuple(out_t.shape) == (1, 3, 6, 6)

    # Cross-half mixed dtypes (e.g. bfloat16 + float32 under float16 autocast) cast to ac_dtype.
    if device == "cuda":
        x_bf16 = torch.randn(1, 3, 6, 6, dtype=torch.bfloat16, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y_cross = F.conv2d(x_bf16, w32, b32)
        assert y_cross.dtype == torch.float16

        # Empty-batch CUDA conv under autocast returns empty tensor in ac_dtype.
        x_empty = torch.empty(0, 3, 6, 6, dtype=torch.float16, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y_empty = F.conv2d(x_empty, w32, b32)
        assert y_empty.dtype == torch.float16 and tuple(y_empty.shape) == (0, 4, 4, 4)


def test_conv_mixed_meta_tensors_under_autocast():
    x_meta = torch.empty(1, 3, 6, 6, dtype=torch.float16, device="meta")
    w_meta = torch.empty(4, 3, 3, 3, dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError, match="expected scalar type Float16 but found Float32"):
        F.conv2d(x_meta, w_meta)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_meta = F.conv2d(x_meta, w_meta)
    assert y_meta.device.type == "meta"
    assert y_meta.dtype == torch.bfloat16
    assert tuple(y_meta.shape) == (1, 4, 4, 4)
