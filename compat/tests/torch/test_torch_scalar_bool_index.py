"""A scalar boolean index adds a leading selection dimension."""
import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("shape", [(), (1, 1, 1), (2,), (2, 2)])
def test_scalar_boolean_index_values_shape_and_gradient(device, mask, shape):
    data = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape)
    x = torch.tensor(data, device=device, requires_grad=True)
    selected = x[torch.tensor(mask, device=device)]
    expected = np.expand_dims(data, 0) if mask else np.empty((0, *shape), dtype=np.float32)
    assert selected.device.type == device
    assert tuple(selected.shape) == expected.shape
    np.testing.assert_array_equal(selected.detach().cpu().numpy(), expected)
    selected.sum().backward()
    np.testing.assert_array_equal(x.grad.detach().cpu().numpy(), np.ones_like(data) if mask else np.zeros_like(data))


@pytest.mark.parametrize("denominator, expected", [(0., 0.), (4., 0.5)])
def test_scalar_boolean_fill_then_divide(device, denominator, expected):
    gain = torch.tensor(2., device=device)
    normalizer = torch.tensor(denominator, device=device)
    mask = normalizer == 0
    gain[mask] = 0
    assert not gain.requires_grad
    gain[~mask] /= normalizer[~mask]
    assert gain.device.type == device
    assert tuple(gain.shape) == ()
    assert not gain.requires_grad
    assert gain.item() == expected


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("shape", [(), (1, 1, 1)])
def test_scalar_boolean_assignment_broadcast_and_empty_selection(device, selected, shape):
    x = torch.full(shape, 2., device=device)
    mask = torch.tensor(selected, device=device)
    x[mask] = torch.full((1, 1, 1, 1), 5., device=device)
    assert x.item() == (5. if selected else 2.)
    region = (int(selected), *shape)
    assert tuple(x[mask].shape) == region
    x[mask] += torch.full(region, 3., device=device)
    assert x.device.type == device
    assert tuple(x.shape) == shape
    assert x.item() == (8. if selected else 2.)


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("shape, rhs", [((), (2,)), ((1, 1, 1), (0,)), ((2,), (2, 2))])
def test_scalar_boolean_assignment_rejects_incompatible_shape(device, selected, shape, rhs):
    x = torch.full(shape, 2., device=device)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        x[torch.tensor(selected, device=device)] = torch.ones(rhs, device=device)
    assert tuple(x.shape) == shape
    np.testing.assert_array_equal(x.cpu().numpy(), np.full(shape, 2.))


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_scalar_boolean_assignment_gradients(device, selected, dtype):
    base = torch.tensor(3., device=device, requires_grad=True)
    source = torch.tensor([4.], device=device, requires_grad=True)
    x = base * 2
    x[torch.tensor(selected, dtype=dtype, device=device)] = source
    assert x.item() == (4. if selected else 6.)
    x.backward()
    assert base.grad.item() == (0. if selected else 2.)
    assert source.grad.item() == (1. if selected else 0.)


@pytest.mark.parametrize("mask", [False, True, 0, 1, 2])
def test_scalar_mask_assignment_broadcast_gradients(device, mask):
    base = torch.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
    source = torch.tensor([5., 6.], device=device, requires_grad=True)
    x = base * 2
    dtype = torch.bool if isinstance(mask, bool) else torch.uint8
    x[torch.tensor(mask, dtype=dtype, device=device)] = source
    assert x.device.type == device
    expected = [[5., 6.], [5., 6.]] if mask else [[2., 4.], [6., 8.]]
    np.testing.assert_array_equal(x.detach().cpu().numpy(), expected)
    x.sum().backward()
    np.testing.assert_array_equal(base.grad.cpu().numpy(), np.full((2, 2), 0. if mask else 2.))
    np.testing.assert_array_equal(source.grad.cpu().numpy(), [2., 2.] if mask else [0., 0.])


def test_scalar_boolean_empty_source_gradient(device):
    base = torch.tensor([1., 2.], device=device, requires_grad=True)
    source = torch.empty((0, 2), device=device, requires_grad=True)
    x = base * 2
    x[torch.tensor(False, device=device)] = source
    np.testing.assert_array_equal(x.detach().cpu().numpy(), [2., 4.])
    x.sum().backward()
    np.testing.assert_array_equal(base.grad.cpu().numpy(), [2., 2.])
    assert tuple(source.grad.shape) == (0, 2)


def test_scalar_boolean_empty_inplace_div_rejects_rank_expansion(device):
    x = torch.tensor(2., device=device)
    with pytest.raises(RuntimeError):
        x[torch.tensor(False, device=device)] /= torch.ones((1, 1), device=device)
    assert x.item() == 2.


@pytest.mark.parametrize("selected", [False, True])
def test_scalar_boolean_assignment_one_sided_gradients(device, selected):
    mask = torch.tensor(selected, device=device)
    source = torch.tensor(3., device=device, requires_grad=True)
    x = torch.zeros(2, device=device)
    x[mask] = source
    assert x.requires_grad and not x.is_leaf
    x.sum().backward()
    assert source.grad.item() == (2. if selected else 0.)

    base = torch.ones(2, device=device, requires_grad=True)
    y = base * 2
    y[mask] = 4.
    y.sum().backward()
    np.testing.assert_array_equal(base.grad.cpu().numpy(), np.full(2, 0. if selected else 2.))


def test_scalar_boolean_assignment_no_grad_keeps_flags(device):
    source = torch.tensor(3., device=device, requires_grad=True)
    frozen = torch.zeros(2, device=device)
    with torch.no_grad():
        mask = torch.tensor(True, device=device)
        frozen[mask] = source
        source[mask] = 4.
    assert not frozen.requires_grad
    assert source.requires_grad and source.is_leaf
    np.testing.assert_array_equal(frozen.cpu().numpy(), [3., 3.])
    assert source.item() == 4.
