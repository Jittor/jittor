"""The constant-like factories allocate fresh dense storage in Torch order."""
import os

import numpy as np
import pytest
import torch


def _fresh_value(factory, reference, fill, **options):
    output = factory(reference, **options)
    assert type(output) is torch.Tensor
    assert tuple(output.shape) == tuple(reference.shape)
    assert output.dtype == (options.get('dtype') or reference.dtype)
    assert str(output.device) == str(options.get('device') or reference.device)
    assert output.is_leaf and output.grad_fn is None and output._base is None
    assert output.requires_grad is bool(options.get('requires_grad', False))
    if output.numel() and not output.is_meta:
        assert output.data_ptr() != reference.data_ptr()
    if not output.is_meta:
        np.testing.assert_array_equal(output.detach().cpu().numpy(),
                                      np.full(tuple(output.shape), fill))
    return output


@pytest.mark.parametrize('name,fill', [('zeros_like', 0), ('ones_like', 1)])
@pytest.mark.parametrize('with_grad', [False, True])
def test_preserve_format_uses_physical_axis_order(name, fill, with_grad):
    device = os.environ.get('JITTOR_TEST_DEVICE', 'cpu')
    factory = getattr(torch, name)
    base = torch.full((5, 4), 3., device=device, requires_grad=True)
    for reference in (base.T, base.T[:, ::2]):
        result = _fresh_value(factory, reference, fill, dtype=torch.float64,
                              requires_grad=with_grad, memory_format=torch.preserve_format)
        assert result.stride() == (1, 4)
        if with_grad:
            (result * 2).sum().backward()
            np.testing.assert_array_equal(result.grad.cpu().numpy(), np.full(tuple(result.shape), 2))
            assert base.grad is None
        with torch.no_grad():
            result.fill_(7.)
        np.testing.assert_array_equal(reference.detach().cpu().numpy(), np.full(tuple(reference.shape), 3))
        inherited = _fresh_value(factory, reference, fill)
        assert inherited.stride() == (1, 4)
        contiguous = _fresh_value(factory, reference, fill, memory_format=torch.contiguous_format)
        assert contiguous.stride() == (reference.shape[1], 1)


@pytest.mark.parametrize('name,fill', [('zeros_like', 0), ('ones_like', 1)])
@pytest.mark.parametrize('rank', [4, 5])
def test_channels_last_input_and_option(name, fill, rank):
    device = os.environ.get('JITTOR_TEST_DEVICE', 'cpu')
    factory = getattr(torch, name)
    shape, format_, physical_stride = ((2, 3, 4, 5), torch.channels_last, (60, 1, 15, 3)) if rank == 4 else (
        (2, 3, 4, 5, 6), torch.channels_last_3d, (360, 1, 90, 18, 3))
    reference = torch.ones(shape, device=device)
    output = _fresh_value(factory, reference, fill, memory_format=format_)
    assert output.stride() == physical_stride
    inherited = _fresh_value(factory, output, fill)
    assert inherited.stride() == physical_stride


@pytest.mark.parametrize('name,fill', [('zeros_like', 0), ('ones_like', 1)])
def test_empty_and_broadcast_views(name, fill):
    device = os.environ.get('JITTOR_TEST_DEVICE', 'cpu')
    factory = getattr(torch, name)
    empty = torch.empty((2, 0, 3), device=device)
    output = _fresh_value(factory, empty, fill)
    assert output.numel() == 0
    expanded = torch.empty((1, 4), device=device).expand(3, 4)
    output = _fresh_value(factory, expanded, fill)
    assert output.stride() == (4, 1)
