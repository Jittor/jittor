"""Legal in-place backward retains the old values its derivative needs."""
import os

import numpy as np
import pytest
import torch


@pytest.fixture
def device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


@pytest.mark.parametrize("name", [
    "erf", "log", "exp", "sqrt", "abs", "sigmoid", "tanh",
    "reciprocal", "rsqrt", "clamp",
])
def test_inplace_saved_old_input(device, name):
    values = [-.5, 0., 3.] if name == "abs" else [.5, 2., 3.]
    source = torch.tensor(values, device=device, requires_grad=True)
    reference = source.detach().clone().requires_grad_(True)
    args = (1., 2.5) if name == "clamp" else ()
    actual = source * 1
    assert getattr(actual, name + "_")(*args) is actual
    expected = getattr(reference, name)(*args)
    actual_gradient, = torch.autograd.grad(actual.sum(), source)
    expected_gradient, = torch.autograd.grad(expected.sum(), reference)
    assert actual.device.type == actual_gradient.device.type == device
    np.testing.assert_allclose(actual.detach().cpu().numpy(),
                               expected.detach().cpu().numpy(), rtol=1e-5)
    np.testing.assert_allclose(actual_gradient.detach().cpu().numpy(),
                               expected_gradient.detach().cpu().numpy(), rtol=1e-5)


def test_multiply_alias_saves_the_old_destination(device):
    source = torch.tensor([.2, .3], device=device, requires_grad=True)
    result = source * 1
    assert result.multiply_(source) is result
    gradient, = torch.autograd.grad(result.sum(), source)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), [.4, .6], rtol=1e-6)


def test_clamp_min_inplace_keeps_aliases_and_rejects_unsafe_cast(device):
    base = torch.tensor([-2.0, 0.0, 1.0, 3.0], device=device)
    view = base[::2]
    version = base._version
    threshold = torch.tensor([0.5, 2.0], device=device)
    assert view.clamp_min_(min=threshold) is view
    assert base._version == view._version == version + 1
    np.testing.assert_array_equal(base.detach().cpu().numpy(), [0.5, 0.0, 2.0, 3.0])

    integral = torch.tensor([-2, 3], device=device)
    version = integral._version
    with pytest.raises(RuntimeError, match="cast"):
        integral.clamp_min_(0.5)
    assert integral._version == version
    np.testing.assert_array_equal(integral.cpu().numpy(), [-2, 3])
    with pytest.raises(TypeError):
        integral.clamp_min_(None)


def test_clamp_min_inplace_preserves_the_original_backward(device):
    source = torch.tensor([-2.0, 0.0, 1.0, 3.0], device=device, requires_grad=True)
    result = source * 1.0
    assert result.clamp_min_(0.5) is result
    grad, = torch.autograd.grad(result.sum(), source)
    np.testing.assert_array_equal(result.detach().cpu().numpy(), [0.5, 0.5, 1.0, 3.0])
    np.testing.assert_array_equal(grad.detach().cpu().numpy(), [0.0, 0.0, 1.0, 1.0])
