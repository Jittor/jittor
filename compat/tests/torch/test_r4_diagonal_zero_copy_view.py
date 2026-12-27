"""Shared native and Torch diagonal storage, indexing and gradient semantics."""
import numpy as np
import pytest
import torch

import jittor as jt
from jittor.ops.shape_ops import diagonal


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error",
                       transpose_storage_view=1, eager_storage_views=1):
        yield request.param


def test_shared_diagonal_owner():
    assert torch.diagonal is torch.Tensor.diagonal is diagonal


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int32])
@pytest.mark.parametrize("shape,offset,dim1,dim2", [
    ((3, 5), 0, 0, 1),
    ((3, 5), 2, 0, 1),
    ((3, 5), -2, 1, 0),
    ((4, 64, 64), 0, 0, 1),
    ((4, 64, 64), 0, -2, -1),
    ((2, 3, 5), -1, 2, 0),
    ((2, 3, 4, 5), 1, -3, 3),
    ((2, 3, 4, 5), -1, -1, -4),
    ((2, 3, 4), 4, 1, 2),
    ((2, 3, 4), -3, 1, 2),
])
def test_layout_and_values(device, dtype, shape, offset, dim1, dim2):
    data = (np.arange(np.prod(shape), dtype=np.int32) % 127).reshape(shape)
    x = torch.tensor(data, device=device, dtype=dtype)
    expected = np.diagonal(data, offset, dim1, dim2)
    axes = {dim1 % x.ndim, dim2 % x.ndim}
    strides = tuple(st for i, st in enumerate(x.stride()) if i not in axes)
    strides += (x.stride(dim1) + x.stride(dim2),)
    start = x.storage_offset()
    if expected.shape[-1]:
        start += abs(offset) * x.stride(dim1 if offset < 0 else dim2)
    for d in (torch.diagonal(input=x, offset=offset, dim1=dim1, dim2=dim2),
              x.diagonal(offset, dim1, dim2)):
        assert d.device == x.device and d.device.type == device
        assert d.dtype == dtype and d._is_view()
        assert tuple(d.shape) == expected.shape
        assert d.stride() == strides
        assert d.storage_offset() == start
        if d.numel():
            assert d.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            np.testing.assert_array_equal(d.float().cpu().numpy(), expected)


@pytest.mark.parametrize("shape,axes,offset,size,steps,start", [
    ((3, 0), (0, 1), 0, (0,), (2,), 0),
    ((0, 3, 4), (1, 2), -1, (0, 2), (12, 5), 4),
    ((3, 0, 4), (0, 2), 1, (0, 3), (4, 5), 1),
    ((3, 4, 0), (0, 1), 99, (0, 0), (1, 5), 0),
])
def test_empty_storage_layout(device, shape, axes, offset, size, steps, start):
    x = torch.empty(shape, device=device)
    d = x.diagonal(offset, *axes)
    assert d.device == x.device and d._is_view()
    assert tuple(d.shape) == size
    assert d.stride() == steps
    assert d.storage_offset() == start


@pytest.mark.parametrize("offset", [-1, 0, 1, -99, 99])
def test_sliced_transpose_write_through(device, offset):
    data = np.arange(30, dtype=np.float32).reshape(5, 6)
    base = torch.tensor(data.copy(), device=device)
    x = base[1:, 1:].transpose(0, 1)
    d = x.diagonal(offset)
    assert d.stride() == (7,)
    assert x.storage_offset() == 7
    if not d.numel():
        assert d.storage_offset() == x.storage_offset()
        return
    assert d.storage_offset() == 7 + max(0, offset) * 6 + max(0, -offset)
    assert d.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    version = base._version
    d.mul_(2)
    assert base._version > version
    expected = np.diagonal(data[1:, 1:].T, offset)
    expected.setflags(write=True)
    expected *= 2
    np.testing.assert_array_equal(base.cpu().numpy(), data)


@pytest.mark.parametrize("offset", [-1, 1, 9])
def test_diagonal_backward(device, offset):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    base = torch.tensor(data, device=device, requires_grad=True)
    d = torch.diagonal(base.transpose(1, 2), offset, -2, -1)
    assert d.requires_grad
    d.sum().backward()
    expected = np.zeros_like(data)
    grad = np.diagonal(expected.transpose(0, 2, 1), offset, -2, -1)
    grad.setflags(write=True)
    grad.fill(1)
    np.testing.assert_array_equal(base.grad.cpu().numpy(), expected)
