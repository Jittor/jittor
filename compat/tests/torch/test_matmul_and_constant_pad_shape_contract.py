"""Regression tests for immutable torch.Size handling in matmul and ConstantPadNd.

Covers high-rank x 2D matmul (torch.matmul / Tensor.matmul / @, contiguous and
non-contiguous, empty dims, and autograd) and nn.ConstantPad1d/2d/3d forward
and backward on CPU and CUDA while keeping strict torch.Size + list rejection.
"""

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from _helpers.common import device_flags_for, get_all_device_types
from torch import nn


@pytest.fixture(params=get_all_device_types())
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), backend_fallback="error"):
        yield request.param


def _assert_tensor_allclose(got, expected, device, atol=1e-5, rtol=1e-5):
    assert got.device.type == device
    assert tuple(got.shape) == expected.shape
    np.testing.assert_allclose(got.detach().cpu().numpy(), expected, atol=atol, rtol=rtol)


def test_torch_size_rejects_list_concatenation():
    size = torch.arange(6.0).reshape(2, 3).shape
    assert isinstance(size, torch.Size)
    with pytest.raises(TypeError):
        _ = size + [4]
    with pytest.raises(TypeError):
        _ = size[:-1] + [4]


def test_matmul_high_rank_by_2d_all_entries(device):
    a3_np = np.arange(1.0, 13.0, dtype=np.float32).reshape(2, 2, 3)
    a4_np = np.arange(1.0, 25.0, dtype=np.float32).reshape(2, 2, 2, 3)
    b2_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(3, 2)

    a3 = torch.tensor(a3_np, device=device)
    a4 = torch.tensor(a4_np, device=device)
    b2 = torch.tensor(b2_np, device=device)

    expected_3d = a3_np @ b2_np
    expected_4d = a4_np @ b2_np

    _assert_tensor_allclose(torch.matmul(a3, b2), expected_3d, device)
    _assert_tensor_allclose(a3.matmul(b2), expected_3d, device)
    _assert_tensor_allclose(a3 @ b2, expected_3d, device)
    _assert_tensor_allclose(torch.matmul(a4, b2), expected_4d, device)
    _assert_tensor_allclose(a4.matmul(b2), expected_4d, device)
    _assert_tensor_allclose(a4 @ b2, expected_4d, device)

    # Non-contiguous high-rank LHS bypasses the contiguous 2D GEMM fast path
    # and exercises the reshape fallback on CUDA as well as CPU.
    a3_t = a3.transpose(0, 1)
    assert not a3_t.is_contiguous()
    _assert_tensor_allclose(torch.matmul(a3_t, b2), a3_np.swapaxes(0, 1) @ b2_np, device)
    _assert_tensor_allclose(a3_t @ b2, a3_np.swapaxes(0, 1) @ b2_np, device)

    a4_t = a4.transpose(1, 2)
    assert not a4_t.is_contiguous()
    _assert_tensor_allclose(a4_t @ b2, a4_np.swapaxes(1, 2) @ b2_np, device)


def test_matmul_high_rank_by_2d_empty_and_autograd(device):
    a_empty_batch = torch.ones((2, 0, 3), dtype=torch.float32, device=device)
    b2 = torch.ones((3, 2), dtype=torch.float32, device=device)
    _assert_tensor_allclose(torch.matmul(a_empty_batch, b2), np.zeros((2, 0, 2), dtype=np.float32), device)

    a_empty_k = torch.ones((2, 2, 0), dtype=torch.float32, device=device)
    b_empty_k = torch.ones((0, 2), dtype=torch.float32, device=device)
    _assert_tensor_allclose(torch.matmul(a_empty_k, b_empty_k), np.zeros((2, 2, 2), dtype=np.float32), device)

    a_np = np.arange(1.0, 13.0, dtype=np.float32).reshape(2, 2, 3)
    b_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(3, 2)
    a = torch.tensor(a_np, device=device, requires_grad=True)
    b = torch.tensor(b_np, device=device, requires_grad=True)
    out = a @ b
    out.sum().backward()

    grad_out = np.ones((2, 2, 2), dtype=np.float32)
    _assert_tensor_allclose(a.grad, grad_out @ b_np.T, device)
    _assert_tensor_allclose(b.grad, a_np.reshape(-1, 3).T @ grad_out.reshape(-1, 2), device)


def test_matmul_controls_unchanged(device):
    a2_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)
    b2_np = np.arange(1.0, 7.0, dtype=np.float32).reshape(3, 2)
    a3_np = np.arange(1.0, 13.0, dtype=np.float32).reshape(2, 2, 3)
    b3_np = np.arange(1.0, 13.0, dtype=np.float32).reshape(2, 3, 2)
    a4_np = np.arange(1.0, 25.0, dtype=np.float32).reshape(2, 2, 2, 3)

    a2 = torch.tensor(a2_np, device=device)
    b2 = torch.tensor(b2_np, device=device)
    a3 = torch.tensor(a3_np, device=device)
    b3 = torch.tensor(b3_np, device=device)
    a4 = torch.tensor(a4_np, device=device)

    _assert_tensor_allclose(torch.mm(a2, b2), a2_np @ b2_np, device)
    _assert_tensor_allclose(torch.matmul(a2, b3), a2_np @ b3_np, device)
    _assert_tensor_allclose(torch.matmul(a4, b3), a4_np @ b3_np, device)
    _assert_tensor_allclose(torch.bmm(a3, b3), a3_np @ b3_np, device)


def test_constant_pad_1d_2d_3d_forward_and_backward(device):
    x1_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    x2_np = np.arange(8.0, dtype=np.float32).reshape(1, 2, 2, 2)
    x3_np = np.arange(16.0, dtype=np.float32).reshape(1, 2, 2, 2, 2)

    x1 = torch.tensor(x1_np, device=device, requires_grad=True)
    y1 = nn.ConstantPad1d((1, 2), 0.5)(x1)
    expected_y1 = np.pad(x1_np, [(0, 0), (1, 2)], mode="constant", constant_values=0.5)
    _assert_tensor_allclose(y1, expected_y1, device)
    y1.sum().backward()
    _assert_tensor_allclose(x1.grad, np.ones_like(x1_np), device)

    x2 = torch.tensor(x2_np, device=device, requires_grad=True)
    y2 = nn.ConstantPad2d((1, 0, 1, 0), 0.5)(x2)
    expected_y2 = np.pad(x2_np, [(0, 0), (0, 0), (1, 0), (1, 0)], mode="constant", constant_values=0.5)
    _assert_tensor_allclose(y2, expected_y2, device)
    y2.sum().backward()
    _assert_tensor_allclose(x2.grad, np.ones_like(x2_np), device)

    x3 = torch.tensor(x3_np, device=device, requires_grad=True)
    y3 = nn.ConstantPad3d((1, 0, 1, 0, 0, 1), 0.5)(x3)
    expected_y3 = np.pad(
        x3_np, [(0, 0), (0, 0), (0, 1), (1, 0), (1, 0)], mode="constant", constant_values=0.5
    )
    _assert_tensor_allclose(y3, expected_y3, device)
    y3.sum().backward()
    _assert_tensor_allclose(x3.grad, np.ones_like(x3_np), device)

    # Also verify int padding and negative (cropping) padding on shim tensors.
    _assert_tensor_allclose(
        nn.ConstantPad1d(1, -1.0)(torch.tensor(x1_np, device=device)),
        np.pad(x1_np, [(0, 0), (1, 1)], mode="constant", constant_values=-1.0),
        device,
    )
    _assert_tensor_allclose(
        nn.ConstantPad2d((-1, 0, 0, 1), 2.0)(torch.tensor(x2_np, device=device)),
        F.pad(torch.tensor(x2_np, device=device), (-1, 0, 0, 1), mode="constant", value=2.0)
        .detach()
        .cpu()
        .numpy(),
        device,
    )

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        nn.ConstantPad2d((1, 1, 1, 1), 0.0)(torch.ones((4,), device=device))
