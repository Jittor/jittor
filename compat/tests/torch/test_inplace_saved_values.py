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



def _saved_unary_reference(name, values):
    values = np.asarray(values, dtype=np.float64)
    if name == "rsqrt":
        return 1 / np.sqrt(values), -.5 * values ** -1.5
    return np.clip(values, 1., 2.5), ((values > 1.) & (values < 2.5)).astype(np.float64)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_grad_keeps_detached_alias_bytes_and_gradient(device, name):
    values = [.5, 2., 3.]
    source = torch.tensor(values, device=device, requires_grad=True)
    value = source * 1
    alias = value.detach()
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    expected, expected_gradient = _saved_unary_reference(name, values)
    assert getattr(value, name + "_")(*args) is value
    assert value.data_ptr() == alias.data_ptr() == pointer
    assert value.device.type == alias.device.type == device
    np.testing.assert_allclose(value.detach().cpu().numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(alias.cpu().numpy(), expected, rtol=1e-5)
    gradient, = torch.autograd.grad(value.sum(), source)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_nonleaf_alias_keeps_second_derivative(device, name):
    values = np.array([.5, 2., 3.])
    source = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    value = source * 1
    alias = value.detach()
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    getattr(value, name + "_")(*args)
    gradient, = torch.autograd.grad((value * value).sum(), source, create_graph=True)
    second, = torch.autograd.grad(gradient.sum(), source)
    if name == "rsqrt":
        expected_gradient, expected_second = -values ** -2, 2 * values ** -3
    else:
        mask = ((values > 1.) & (values < 2.5)).astype(np.float64)
        expected_gradient, expected_second = 2 * values * mask, 2 * mask
    assert value.data_ptr() == alias.data_ptr() == pointer
    np.testing.assert_allclose(alias.cpu().numpy(), _saved_unary_reference(name, values)[0],
                               rtol=1e-5)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient,
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(second.detach().cpu().numpy(), expected_second,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_nonleaf_view_keeps_root_alias_and_gradient(device, name):
    values = np.array([.5, 2., 3., 4.])
    source = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    root = source * 1
    view, sibling = root[1:3], root.detach()
    pointers = root.data_ptr(), view.data_ptr(), sibling.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    assert getattr(view, name + "_")(*args) is view
    assert (root.data_ptr(), view.data_ptr(), sibling.data_ptr()) == pointers
    expected = values.copy()
    expected[1:3], derivative = _saved_unary_reference(name, values[1:3])
    np.testing.assert_allclose(root.detach().cpu().numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(sibling.cpu().numpy(), expected, rtol=1e-5)
    expected_gradient = np.ones(4)
    expected_gradient[1:3] = derivative
    gradient, = torch.autograd.grad(root.sum(), source)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_view_leaf_rejection_recovers_grad_mode(device, name):
    source = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    view = source[1:]
    pointers = source.data_ptr(), view.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    with pytest.raises(RuntimeError, match="leaf"):
        getattr(view, name + "_")(*args)
    assert torch.is_grad_enabled()
    assert (source.data_ptr(), view.data_ptr()) == pointers
    np.testing.assert_array_equal(source.detach().cpu().numpy(), [.5, 2., 3.])
    legal = source * 1
    getattr(legal, name + "_")(*args)
    gradient, = torch.autograd.grad(legal.sum(), source)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(),
                               _saved_unary_reference(name, [.5, 2., 3.])[1],
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_old_grad_reader_still_detects_mutation(device, name):
    source = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    value = source * 1
    earlier = (value * value).sum()
    args = (1., 2.5) if name == "clamp" else ()
    getattr(value, name + "_")(*args)
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(earlier, source)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_clone_exception_keeps_bytes_and_recovers(device, name, monkeypatch):
    source = torch.tensor([.5, 2., 3.], device=device, requires_grad=True)
    value = source * 1
    alias = value.detach()
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    def fail_saved_copy(*args, **kwargs):
        raise RuntimeError("injected saved-input copy failure")
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", fail_saved_copy)
        with pytest.raises(RuntimeError, match="injected saved-input copy failure"):
            getattr(value, name + "_")(*args)
    assert torch.is_grad_enabled()
    assert value.data_ptr() == alias.data_ptr() == pointer
    np.testing.assert_array_equal(alias.cpu().numpy(), [.5, 2., 3.])
    getattr(value, name + "_")(*args)
    gradient, = torch.autograd.grad(value.sum(), source)
    expected, expected_gradient = _saved_unary_reference(name, [.5, 2., 3.])
    np.testing.assert_allclose(alias.cpu().numpy(), expected, rtol=1e-5)
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
def test_saved_input_unary_no_grad_capture_preserves_alias_writes(device, name):
    import jittor as jt
    values = np.array([.5, 2., 3.])
    target = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    alias = target.detach()
    pointer = target.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    def write(delta):
        getattr(target, name + "_")(*args)
        return target + delta
    step = jt.capture_step(write, record=device == "cuda")
    try:
        with torch.no_grad():
            for _ in range(5):
                values = _saved_unary_reference(name, values)[0]
                output = step(torch.zeros(3, device=device))
                assert target.data_ptr() == alias.data_ptr() == pointer
                np.testing.assert_allclose(output.detach().cpu().numpy(), values, rtol=1e-5)
                np.testing.assert_allclose(alias.cpu().numpy(), values, rtol=1e-5)
        assert step.refused is None
        assert step.stats["replayed"] > 0
        if device == "cuda":
            assert step.stats["graph"] > 0
    finally:
        step.invalidate()


@pytest.mark.parametrize("name", ["rsqrt", "clamp"])
@pytest.mark.parametrize("dtype_name", ["float32", "float64", "float16", "bfloat16"])
def test_saved_input_unary_dtype_alias_bits_and_gradient(device, name, dtype_name):
    dtype = getattr(torch, dtype_name)
    values = [.25, 1., 4.] if name == "rsqrt" else [.5, 2., 3.]
    source = torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
    reference = torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
    value = source * torch.ones_like(source)
    alias = value.detach()
    pointer = value.data_ptr()
    args = (1., 2.5) if name == "clamp" else ()
    expected = getattr(reference, name)(*args)
    assert getattr(value, name + "_")(*args) is value
    assert value.data_ptr() == alias.data_ptr() == pointer
    assert value.dtype == alias.dtype == expected.dtype == dtype
    assert value.device.type == alias.device.type == expected.device.type == device

    def bits(tensor):
        return tensor.detach().cpu().contiguous().view(torch.uint8).numpy()

    # Compare storage bytes directly, including BF16 without a NumPy cast.
    np.testing.assert_array_equal(bits(value), bits(expected))
    np.testing.assert_array_equal(bits(alias), bits(expected))
    gradient, = torch.autograd.grad(value.sum(), source)
    expected_gradient, = torch.autograd.grad(expected.sum(), reference)
    assert gradient.dtype == expected_gradient.dtype == dtype
    assert gradient.device.type == expected_gradient.device.type == device
    np.testing.assert_array_equal(bits(gradient), bits(expected_gradient))
