"""Wrapped scalars follow the Torch promotion rule before arithmetic."""
import operator

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda", "npu"])
def device(request):
    name = request.param
    if name != "cpu":
        backend = getattr(torch, name, None)
        if backend is None or not backend.is_available():
            pytest.skip(f"requires {name}")
        accelerator = getattr(torch, "accelerator", None)
        if accelerator is not None and accelerator.current_accelerator().type != name:
            pytest.skip(f"requires active {name}")
    return name


@pytest.fixture(params=[torch.float32, torch.float64])
def precision(request, device):
    if request.param == torch.float64 and device == "npu":
        pytest.skip("ACL has no FP64 arithmetic")
    original = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield request.param
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("name", ["add", "sub", "mul"])
def test_integer_and_wrapped_float_promote_before_computing(device, precision, name):
    values = np.array([0, 14, 2**24 + 1, 2**24 + 3, -(2**24 + 1)], np.int64)
    scalar = 1.5
    x = torch.tensor(values, dtype=torch.int64, device=device)
    op = getattr(operator, name)
    dtype = np.float32 if precision == torch.float32 else np.float64
    want = op(values.astype(dtype), dtype(scalar))
    reverse = op(dtype(scalar), values.astype(dtype))
    for result, expected in (
        (op(x, scalar), want),
        (op(scalar, x), reverse),
        (getattr(x, name)(scalar), want),
        (getattr(torch, name)(x, scalar), want),
    ):
        assert result.dtype == precision and result.device == x.device
        assert not result.requires_grad
        np.testing.assert_array_equal(result.detach().cpu().numpy(), expected)
    np.testing.assert_array_equal(x.cpu().numpy(), values)


def test_reflected_power_preserves_the_gradient_and_device(device):
    exponent = torch.tensor([0., 0.5, 1.], dtype=torch.float32, device=device, requires_grad=True)
    result = 4.0 ** exponent
    assert result.device == exponent.device
    result.sum().backward()
    np.testing.assert_allclose(exponent.grad.detach().cpu().numpy(),
                               np.log(4.0) * np.array([1., 2., 4.]), rtol=2e-5)


def test_wrapped_float_does_not_widen_floating_tensors(device, precision):
    x = torch.tensor([1., 2.], dtype=torch.float32, device=device)
    assert (x + 0.5).dtype == torch.float32
    assert (0.5 * x).dtype == torch.float32
    result = torch.add(x, 1.5, alpha=2)
    assert result.dtype == x.dtype and result.device == x.device
    np.testing.assert_array_equal(result.cpu().numpy(), [4., 5.])


@pytest.mark.parametrize("left,right,dtype,expected", [
    (2, 3, torch.int64, 8),
    (True, False, torch.bool, True),
    (1.25, 2, torch.float32, 5.25),
])
def test_add_two_numbers_returns_a_scalar_tensor(left, right, dtype, expected):
    value = torch.add(left, right, alpha=2)
    assert isinstance(value, torch.Tensor)
    assert value.shape == () and value.dtype == dtype
    assert value.item() == expected
    assert not value.requires_grad


@pytest.mark.parametrize("left,right", [("a", "b"), ([1], [2])])
def test_add_rejects_sequence_concatenation(left, right):
    with pytest.raises(TypeError):
        torch.add(left, right)


@pytest.mark.parametrize("alpha", [True, 0.5, 1j])
def test_add_integral_numbers_reject_incompatible_alpha(alpha):
    with pytest.raises(RuntimeError):
        torch.add(2, 3, alpha=alpha)


def test_add_numpy_numbers_use_scalar_promotion():
    total = torch.add(np.int32(2), np.int64(3), alpha=np.int64(2))
    assert total.shape == () and total.dtype == torch.int64 and total.item() == 8
    value = torch.add(np.float32(1.25), 2, alpha=2)
    assert value.shape == () and value.dtype == torch.get_default_dtype()
    assert value.item() == 5.25


def test_add_validates_alpha_before_shortcuts():
    for invalid in ("x", [1]):
        with pytest.raises(TypeError):
            torch.add(False, True, alpha=invalid)
    with pytest.raises(OverflowError):
        torch.add(False, True, alpha=1 << 64)
    with pytest.raises(RuntimeError):
        torch.add(2, 3, alpha=np.float32(1.0))

    x = torch.tensor([2], dtype=torch.int64)
    out = torch.tensor([9], dtype=torch.int64)
    for alpha in (True, 1.0, np.float32(0.5), 1j):
        with pytest.raises(RuntimeError):
            torch.add(x, 3, alpha=alpha, out=out)
        with pytest.raises(RuntimeError):
            x.add(x, alpha=alpha)
        assert out.item() == 9 and x.item() == 2


def test_add_boolean_alpha_keeps_broadcast_shape():
    x = torch.tensor([[False], [True]])
    y = torch.tensor([False, True])
    for alpha in (0, 2):
        actual = torch.add(x, y, alpha=alpha)
        assert actual.dtype == torch.bool and actual.shape == (2, 2)
        assert actual.tolist() == [[False, bool(alpha)], [True, True]]


def test_add_accepts_a_detached_scalar_alpha_only():
    x = torch.tensor([1.5])
    scale = torch.tensor(2.0)
    assert torch.add(x, 3, alpha=scale).tolist() == [7.5]
    with pytest.raises(TypeError):
        torch.add(x, 3, alpha=scale.requires_grad_())
    with pytest.raises(TypeError):
        x.add(3, alpha=torch.tensor([2]))


@pytest.mark.parametrize("left,right", [(1j, 1), (2, 3j), (2j, 1j)])
@pytest.mark.parametrize("real,complex_type", [
    (torch.float32, torch.complex64), (torch.float64, torch.complex128),
])
def test_add_two_complex_numbers_uses_default_precision(left, right, real, complex_type):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(real)
    try:
        result = torch.add(left, right)
        assert result.dtype == complex_type and result.shape == ()
        assert result.item() == left + right
    finally:
        torch.set_default_dtype(previous)
