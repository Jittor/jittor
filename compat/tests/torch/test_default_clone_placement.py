"""Placement, autograd and snapshot behavior of the default Torch clone."""
import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


def require_device(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('accelerator required')


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('layout', ('dense', 'transpose', 'sliced'))
@pytest.mark.parametrize('dtype', ('float32', 'float16', 'bfloat16'))
def test_default_clone_copies_placed_tensor_with_gradient(device, layout, dtype):
    require_device(device)
    values = np.arange(21, dtype=np.float32).reshape(3, 7)
    with forbid_backend_fallbacks():
        root = torch.tensor(values, device=device, dtype=getattr(torch, dtype), requires_grad=True)
        source = root if layout == 'dense' else root.T if layout == 'transpose' else root[:, ::2]
        expected = values if layout == 'dense' else values.T if layout == 'transpose' else values[:, ::2]
        copy = source.clone()
        assert type(copy) is torch.Tensor and copy.device == source.device
        assert copy.dtype == source.dtype and copy.requires_grad and not copy.is_leaf
        assert copy.sync().location() == ('device' if device == 'cuda' else 'cpu')
        assert copy.data_ptr() != source.data_ptr()
        if layout != 'sliced':
            assert copy.stride() == source.stride()
        gradient, = torch.autograd.grad(copy.float().sum(), (root,))
        expected_gradient = np.ones_like(values)
        if layout == 'sliced':
            expected_gradient[:, 1::2] = 0
        np.testing.assert_array_equal(gradient.float().cpu().numpy(), expected_gradient)
        version = copy._version
        with torch.no_grad():
            root.add_(5)
        assert copy._version == version
        np.testing.assert_array_equal(copy.detach().float().cpu().numpy(), expected)


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_default_clone_keeps_result_type_and_source_device_in_nested_scopes(device):
    require_device(device)

    class AlternateTensor(torch.Tensor):
        pass

    core = jt.core
    values = np.array([np.nan, -np.inf, np.inf, -0.0, 0.0], np.float32)
    source = torch.tensor(values, device=device)
    with forbid_backend_fallbacks(), torch.no_grad():
        token = core._set_tensor_frontend_type(AlternateTensor)
        try:
            copied = source.clone()
            alternate = jt.ops.copy(source)
            assert type(alternate) is AlternateTensor
        finally:
            core._reset_tensor_frontend_type(token)
        assert type(copied) is torch.Tensor and copied.device == source.device
        target_placement = (0, 0) if device == 'cuda' else (source.placement_backend, 0)
        placement = core._set_tensor_placement(*target_placement)
        try:
            nested_copy = source.clone()
            assert core._current_tensor_placement() == target_placement
        finally:
            core._reset_tensor_placement(placement)
        assert type(nested_copy) is torch.Tensor and nested_copy.device == source.device
        for result in (copied, nested_copy):
            assert result.data_ptr() != source.data_ptr() and not result.requires_grad
            actual = result.cpu().numpy()
            np.testing.assert_array_equal(actual, values)
            np.testing.assert_array_equal(np.signbit(actual[3:]), np.signbit(values[3:]))


@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@torch.no_grad()
def test_default_clone_replays_with_independent_storage(device):
    require_device(device)
    with forbid_backend_fallbacks():
        step = jt.capture_step(lambda x: x.clone())
        try:
            for i in range(8):
                source = torch.full((3, 7), float(i), device=device)
                result = step(source)
                assert result.device == source.device and result.data_ptr() != source.data_ptr()
                np.testing.assert_array_equal(result.cpu().numpy(), np.full((3, 7), i))
            assert step.refused is None and step.stats['replayed'] > 0
        finally:
            step.invalidate()
