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


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_leaf_rejection_keeps_values(device, name):
    value = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    with pytest.raises(RuntimeError, match="leaf"):
        getattr(value, name + "_")(*args)
    assert value.data_ptr() == pointer
    np.testing.assert_array_equal(value.detach().cpu().numpy(), [.5, 2., 3.])


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_no_grad_keeps_alias_without_clone(device, name, monkeypatch):
    value = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    alias = value.detach()
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    expected = np.clip([.5, 2., 3.], 1., 2.5) if name == "clamp" else 1 / np.sqrt([.5, 2., 3.])
    def unexpected_clone(*args, **kwargs):
        raise AssertionError("no_grad inplace unary must not clone its old input")
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", unexpected_clone)
        with torch.no_grad():
            assert getattr(value, name + "_")(*args) is value
    assert value.requires_grad and value.is_leaf
    assert value.data_ptr() == alias.data_ptr() == pointer
    assert value.device.type == alias.device.type == device
    np.testing.assert_allclose(value.detach().cpu().numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(alias.cpu().numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_alias_write_still_invalidates_old_reader(device, name):
    source = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    loss = (source * source).sum()
    alias = source.detach()
    args = (1., 2.5) if name == "clamp" else ()
    with torch.no_grad():
        assert getattr(alias, name + "_")(*args) is alias
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(loss, source)
