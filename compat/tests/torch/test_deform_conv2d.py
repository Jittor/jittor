"""Deformable sampling, grouping and gradients on the actual input device."""

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def test_deform_conv_exports_and_grouped_convolution(device):
    from torchvision.ops.deform_conv2d import DeformConv2d, deform_conv2d
    from torchvision.ops import DeformConv2d as Layer, deform_conv2d as function
    import torchvision.ops as ops

    assert function is ops.deform_conv2d is deform_conv2d
    assert Layer is ops.DeformConv2d is DeformConv2d
    layer = Layer(6, 4, (2, 3), stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2).to(device)
    assert isinstance(layer, torch.nn.Module)
    assert set(layer.state_dict()) == {"weight", "bias"}
    x = torch.tensor(np.arange(420).reshape(2, 6, 5, 7) / 100, dtype=torch.float32, device=device)
    with torch.no_grad():
        layer.weight.fill_(0.125)
        layer.bias.fill_(-1)
        offset = torch.zeros((2, 36, 3, 3), device=device)
        actual = layer(x, offset)
        expected = torch.nn.functional.conv2d(x, layer.weight, layer.bias, (2, 1), (1, 0), (1, 2), 2)
        assert actual.device == x.device
        np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=2e-5, atol=2e-5)
        with pytest.raises(ValueError, match="offset groups"):
            function(x, offset[:, :24 + 1], layer.weight)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_offset_groups_and_zero_extension(device, dtype):
    import torchvision.ops as ops

    def make(data):
        return torch.tensor(data, dtype=getattr(torch, dtype), device=device)

    x = make([[[[1, 3], [5, 7]], [[2, 4], [6, 8]]]])
    # Group zero moves down half a pixel, group one left half a pixel.
    offset = make(np.broadcast_to(np.array([.5, 0, 0, -.5])[None, :, None, None], (1, 4, 2, 2)).copy())
    mask = make([[[[1, 1], [1, 1]], [[.5, .5], [.5, .5]]]])
    result = ops.deform_conv2d(x, offset, make([[[[1]], [[2]]]]), mask=mask)
    assert result.dtype == x.dtype and result.device == x.device
    result.sync()
    assert result.location() == ("device" if device == "cuda" else "cpu")
    np.testing.assert_allclose(result.float().cpu().numpy(), [[[[4, 8], [5.5, 10.5]]]])


def test_fractional_sampling_gradients(device):
    from torchvision.ops import deform_conv2d

    # Only the top-left sample contributes. At (1/4, 1/2) its value is 3,
    # with directional derivatives 4 and 2 and bilinear weights 3/8, 1/8.
    def leaf(data):
        return torch.tensor(data, dtype=torch.float64, device=device, requires_grad=True)

    x = leaf([[[[1, 3], [5, 7]]]])
    offset = leaf([[[[.25, .25], [.25, .25]], [[.5, .5], [.5, .5]]]])
    weight, bias = leaf([[[[2]]]]), leaf([1])
    mask = leaf([[[[.25, .25], [.25, .25]]]])
    out = deform_conv2d(x, offset, weight, bias, mask=mask)
    grads = jt.grad(out[0, 0, 0, 0], [x, offset, weight, bias, mask])
    expected = ([[[[.1875, .1875], [.0625, .0625]]]],
                [[[[2, 0], [0, 0]], [[1, 0], [0, 0]]]], [[[[.75]]]], [1], [[[[6, 0], [0, 0]]]])
    for grad, ref in zip(grads, expected):
        np.testing.assert_allclose(grad.detach().cpu().numpy(), ref, atol=1e-10)


def test_fp64_integer_boundary_gradients(device):
    from torchvision.ops import deform_conv2d

    x = torch.tensor([[[[0., 1., 0.]]]] * 2, dtype=torch.float64, device=device)
    offsets = np.zeros((2, 2, 1, 3), dtype=np.float64)
    offsets[:, 1, 0, 0] = [1 - 1e-8, 1 + 1e-8]
    offset = torch.tensor(offsets, dtype=x.dtype, device=device, requires_grad=True)
    weight = torch.ones((1, 1, 1, 1), dtype=x.dtype, device=device)
    y = deform_conv2d(x, offset, weight)
    grad = jt.grad(y[:, 0, 0, 0].sum(), offset)
    np.testing.assert_array_equal(grad.detach().cpu().numpy()[:, 1, 0, 0], [1., -1.])


def test_empty_batch_gradients(device):
    from torchvision.ops import deform_conv2d

    inputs = [torch.ones(shape, device=device, requires_grad=True) for shape in
              ((0, 4, 3, 3), (0, 8, 2, 2), (6, 2, 2, 2), (6,), (0, 4, 2, 2))]
    y = deform_conv2d(*inputs[:4], mask=inputs[4])
    assert tuple(y.shape) == (0, 6, 2, 2)
    assert y.device == inputs[0].device
    for grad, src in zip(jt.grad(y.sum(), inputs), inputs):
        assert grad.shape == src.shape and grad.device == src.device
        np.testing.assert_array_equal(grad.detach().cpu().numpy(), np.zeros(src.shape))


def test_cuda_grouped_batch_uses_gemm():
    from torchvision.ops import deform_conv2d

    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", profiler_hide_relay=0):
        opts = dict(dtype=torch.float64, device="cuda")
        data = np.arange(24).reshape(2, 2, 2, 3)
        x = torch.tensor(data, **opts)
        weight = torch.tensor([[[[2.]]], [[[3.]]]], requires_grad=True, **opts)
        offset = torch.zeros((2, 2, 2, 3), **opts)
        with jt.profile_scope() as report:
            y = deform_conv2d(x, offset, weight)
            y.sync()
        assert any("cublas_batched_matmul" in row[0] for row in report[1:])
        np.testing.assert_array_equal(y.detach().cpu().numpy(), data * np.array([2, 3])[None, :, None, None])
        dw = jt.grad(y.sum(), weight)
        np.testing.assert_array_equal(dw.detach().cpu().numpy().reshape(-1), data.sum(axis=(0, 2, 3)))
