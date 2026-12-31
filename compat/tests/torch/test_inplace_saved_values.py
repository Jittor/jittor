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


@pytest.mark.parametrize("name", ["clamp_min_", "clamp_max_"])
def test_accelerator_clamp_saves_values_and_rejects_leaf_views(device, name):
    source = torch.tensor([-2., 1., 3.], device=device, requires_grad=True)
    result = source * 1.
    bound = torch.tensor([0., 0., 4.], device=device, requires_grad=True)
    assert getattr(result, name)(bound) is result
    dx, db = torch.autograd.grad(result.sum(), (source, bound))
    mask = [0., 1., 0.] if name == "clamp_min_" else [1., 0., 1.]
    assert result.device.type == dx.device.type == db.device.type == device
    np.testing.assert_array_equal(dx.cpu().numpy(), mask)
    np.testing.assert_array_equal(db.cpu().numpy(), 1. - np.array(mask))
    version = source._version
    with pytest.raises(RuntimeError, match="leaf"):
        getattr(source[:], name)(0.)
    assert source._version == version


@pytest.mark.parametrize("name, bound", [
    ("clamp_min_", "min"), ("clamp_max_", "max"),
    ("clamp_", "max"), ("clip_", "min"),
])
@pytest.mark.parametrize("functional", [False, True])
def test_inplace_clamp_validates_before_writing(device, name, bound, functional):
    x = torch.tensor([-2, 3], device=device, dtype=torch.int32)
    version = x._version

    def write(value):
        kwargs = {bound: value}
        if functional:
            return getattr(torch, name)(input=x, **kwargs)
        return getattr(x, name)(**kwargs)

    with pytest.raises(RuntimeError, match="cast"):
        write(0.5)
    with pytest.raises(RuntimeError, match="shape"):
        write(torch.tensor([[1], [2]], dtype=x.dtype, device=device))
    with pytest.raises(TypeError if name.startswith("clamp_m") else RuntimeError):
        write(None)
    assert x._version == version
    np.testing.assert_array_equal(x.cpu().numpy(), [-2, 3])
    assert write(1) is x
    assert x._version == version + 1
    np.testing.assert_array_equal(x.cpu().numpy(), [1, 3] if bound == "min" else [-2, 1])


@pytest.mark.parametrize("bound", ["min", "max"])
def test_clamp_single_bound_method_matches_function_at_boundary(device, bound):
    x = torch.tensor([-2., 1., 3.], device=device, requires_grad=True)
    name = "clamp_" + bound
    for y in (getattr(torch, name)(input=x, **{bound: 1}),
              getattr(x, name)(**{bound: 1})):
        grad, = torch.autograd.grad(y.sum(), x)
        assert y.device.type == grad.device.type == device
        np.testing.assert_array_equal(grad.cpu().numpy(),
                                      [0, 1, 1] if bound == "min" else [1, 1, 0])
