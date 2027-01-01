"""Issue batch 40 regressions for higher-order autograd and implicit softmax dims."""

import warnings

import pytest
import torch
import torch.nn.functional as F


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _tensor(value, device):
    return torch.tensor(value, dtype=torch.float32, device=device)


def _hvp(loss_fn, x, direction):
    x = x.detach().clone().requires_grad_(True)
    grad = torch.autograd.grad(loss_fn(x), x, create_graph=True)[0]
    hvp = torch.autograd.grad((grad * direction.to(x.device)).sum(), x)[0]
    return grad, hvp


@pytest.mark.parametrize("device", _DEVICES)
def test_zero_second_order_ops_return_zero_tensors(device):
    x = _tensor([0.5, -0.8, 1.2], device)
    q = _tensor([0.3, -0.7, 1.1], device)
    target = _tensor([0.1, 0.3, 0.4], device)
    ones = torch.ones_like(x)
    cases = {
        "relu": lambda z: (F.relu(z) * q).sum(),
        "abs": lambda z: (torch.abs(z) * q).sum(),
        "l1_loss": lambda z: F.l1_loss(z, target),
    }
    x4 = _tensor([[[[0.5, -0.8, 1.2, -0.3], [0.1, 0.6, -0.4, 0.9],
                    [-0.2, 0.3, 0.7, -0.5], [0.8, -0.1, 0.4, 0.2]]]], device)
    q4 = _tensor([[[[0.3, -0.7], [1.1, 0.2]]]], device)
    cases.update({
        "avg_pool2d": lambda z: (F.avg_pool2d(z, 2) * q4).sum(),
        "max_pool2d": lambda z: (F.max_pool2d(z, 2) * q4).sum(),
    })
    for name, fn in cases.items():
        value = x4 if "pool" in name else x
        direction = torch.ones_like(value)
        _, h = _hvp(fn, value, direction)
        assert h is not None, name
        assert torch.count_nonzero(h).item() == 0, name


@pytest.mark.parametrize("device", _DEVICES)
def test_piecewise_constant_grad_requires_grad_contract(device):
    x = _tensor([0.5, -0.8, 1.2], device)
    q = _tensor([0.3, -0.7, 1.1], device)
    x4 = _tensor([[[[0.5, -0.8], [0.2, 0.3]]]], device)
    q4 = _tensor([[[[0.3]]]], device)
    cases = [
        lambda z: (torch.clamp(z, -0.5, 0.5) * q).sum(),
        lambda z: (torch.where(z > 0, z, -z) * q).sum(),
        lambda z: (F.adaptive_avg_pool2d(z, 1) * q4).sum(),
    ]
    for fn, value in zip(cases, (x, x, x4)):
        value = value.detach().clone().requires_grad_(True)
        grad = torch.autograd.grad(fn(value), value, create_graph=True)[0]
        assert not grad.requires_grad
        with pytest.raises(RuntimeError, match="does not require grad"):
            torch.autograd.grad((grad * torch.ones_like(grad)).sum(), value)


@pytest.mark.parametrize("device", _DEVICES)
def test_softmax_implicit_dimension_and_warning(device):
    for shape, dim in [((2, 2, 3), 0), ((1, 2, 3, 4), 1), ((1, 2, 2, 2, 3), 1)]:
        x = torch.arange(float(torch.tensor(shape).prod()), device=device).reshape(shape)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual = F.softmax(x)
        expected = F.softmax(x, dim=dim)
        assert torch.allclose(actual, expected)
        assert any("Implicit dimension choice" in str(item.message) for item in caught)
    with pytest.raises(TypeError):
        torch.softmax(torch.ones((2, 3), device=device))
    with pytest.raises(TypeError):
        torch.log_softmax(torch.ones((2, 3), device=device))


@pytest.mark.parametrize("device", _DEVICES)
def test_batch_norm_training_hessian(device):
    x = _tensor([[0.0], [0.5]], device).requires_grad_(True)
    running_mean = torch.zeros(1, device=device)
    running_var = torch.ones(1, device=device)
    weight = torch.ones(1, device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    loss = F.batch_norm(x, running_mean, running_var, weight, bias,
                        training=True, eps=1e-5)[0, 0]
    grad = torch.autograd.grad(loss, x, create_graph=True)[0]
    hessian_row = torch.autograd.grad(grad[0, 0], x)[0]
    expected = _tensor([[0.00191927], [-0.00191927]], device)
    assert torch.allclose(hessian_row, expected, atol=3e-6, rtol=3e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_cuda_fused_norm_second_order_matches_oracle(device):
    x = _tensor([[0.5, -0.2, 1.0, 0.3], [0.1, 0.4, -0.7, 0.9]], device)
    weight = _tensor([1.0, 0.5, -0.25, 1.5], device)
    bias = _tensor([0.1, -0.2, 0.3, -0.4], device)
    values = _tensor([[1.0, -0.5, 0.25, 0.3], [0.7, -1.0, -0.2, 1.0]], device)
    direction = torch.arange(1.0, 9.0, device=device).reshape(2, 4) * 0.1
    _, rms_hvp = _hvp(lambda z: (F.rms_norm(z, (4,), weight, eps=1e-5) * values).sum(), x, direction)
    _, ln_hvp = _hvp(lambda z: (F.layer_norm(z, (4,), weight, bias, eps=1e-5) * values).sum(), x, direction)
    rms_expected = _tensor([[-0.3786475, -0.1124190, 0.2600047, -0.4087203],
                           [-1.0763841, -0.5184082, -0.9383791, -1.9667651]], device)
    ln_expected = _tensor([[0.0408587, -0.0995598, 0.1826151, -0.1239140],
                          [0.1486638, 0.1282373, -0.0012204, -0.2756806]], device)
    assert torch.allclose(rms_hvp, rms_expected, atol=4e-5, rtol=4e-4)
    assert torch.allclose(ln_hvp, ln_expected, atol=4e-5, rtol=4e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_non_last_softmax_second_order_matches_oracle(device):
    x = _tensor([[[0.5, -0.2, 1.0, 0.3], [0.1, 0.4, -0.7, 0.9],
                  [-0.3, 0.8, 0.2, -0.5]],
                 [[0.2, 0.6, -0.4, 0.8], [0.9, -0.1, 0.3, 0.7],
                  [-0.6, 0.2, 0.5, -0.3]]], device)
    values = _tensor([[[1.0, -0.5, 0.25, 2.0], [0.3, 0.7, -1.0, 0.5],
                       [-0.2, 1.0, 0.4, -0.6]],
                      [[0.6, 0.4, -0.8, 0.2], [-0.3, 0.9, 0.1, -0.7],
                       [0.5, -0.2, 0.8, 0.4]]], device)
    direction = torch.zeros_like(x)
    direction.reshape(-1)[0] = 1
    _, softmax_hvp = _hvp(lambda z: (torch.softmax(z, dim=1) * values).sum(), x, direction)
    _, log_hvp = _hvp(lambda z: (torch.log_softmax(z, dim=1) * values).sum(), x, direction)
    assert torch.allclose(softmax_hvp.reshape(-1)[[0, 4, 8]],
                          _tensor([0.01266946, -0.03752195, 0.02485249], device),
                          atol=4e-5, rtol=4e-4)
    assert torch.allclose(log_hvp.reshape(-1)[[0, 4, 8]],
                          _tensor([-0.27412373, 0.16411451, 0.11000924], device),
                          atol=4e-5, rtol=4e-4)


def test_cuda_higher_order_detector_uses_canonical_contextvar():
    from backends.cuda.kernels.nn.higher_order import requested_by_torch_autograd
    from jittor.compat.torch.autograd import _create_graph_scope
    assert not requested_by_torch_autograd()
    with _create_graph_scope(False):
        assert not requested_by_torch_autograd()
    with _create_graph_scope(True):
        assert requested_by_torch_autograd()

@pytest.mark.parametrize("device", _DEVICES)
def test_mixed_max_pool_seed_and_repeated_backward(device):
    x = _tensor([[[[0.1, 0.2], [0.3, 0.9]]]], device).requires_grad_(True)
    q = _tensor([[[[0.7, 0.8], [0.9, 1.0]]]], device).requires_grad_(True)
    loss = (q * F.max_pool2d(x, 1)).sum()
    g = torch.autograd.grad(loss, x, create_graph=True, retain_graph=True)[0]
    mixed = torch.autograd.grad(g.sum(), q, retain_graph=True)[0]
    assert torch.equal(mixed, torch.ones_like(q))
    g2 = torch.autograd.grad(loss, x, create_graph=True, retain_graph=True)[0]
    assert torch.equal(g, g2)


@pytest.mark.parametrize("device", _DEVICES)
def test_frozen_batch_norm_and_fused_norm_double_backward(device):
    x = _tensor([[0.0], [0.5]], device).requires_grad_(True)
    weight = _tensor([1.0], device)
    bias = _tensor([0.0], device)
    running_mean = torch.zeros(1, device=device)
    running_var = torch.ones(1, device=device)
    y = F.batch_norm(x, running_mean, running_var, weight, bias, training=True, eps=1e-5)
    g = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    torch.autograd.grad(g.sum(), x)

    a = _tensor([[0.5, -0.2, 1.0, 0.3]], device).requires_grad_(True)
    b = _tensor([[0.1, 0.4, -0.7, 0.9]], device).requires_grad_(True)
    w = _tensor([1.0, 0.5, -0.25, 1.5], device)
    beta = _tensor([0.1, -0.2, 0.3, -0.4], device)
    ln = F.layer_norm(a + b, (4,), w, beta, eps=1e-5)
    lg = torch.autograd.grad(ln.sum(), a, create_graph=True)[0]
    torch.autograd.grad(lg.sum(), b)
    rms = F.rms_norm(a + b, (4,), w, eps=1e-5)
    rg = torch.autograd.grad(rms.sum(), a, create_graph=True)[0]
    torch.autograd.grad(rg.sum(), b)


def test_native_jt_grad_keeps_higher_order_gate_off():
    import jittor as jt
    assert jt.core._set_current_grad_create_graph(False) is False
    x = jt.array([0.5, -0.2]).start_grad()
    jt.grad((x * x).sum(), [x])
    assert jt.core._set_current_grad_create_graph(False) is False
    from jittor.compat.torch.autograd import _create_graph_scope
    with _create_graph_scope(True):
        assert jt.core._set_current_grad_create_graph(False) is True
        jt.core._set_current_grad_create_graph(True)
    assert jt.core._set_current_grad_create_graph(False) is False


@pytest.mark.parametrize("device", _DEVICES)
def test_noncontiguous_alias_trainable_leaf_double_backward(device):
    base = _tensor([[0.5, -0.2, 1.0, 0.3]], device).requires_grad_(True)
    view = base[:, ::2]
    q = _tensor([[0.7, -0.4]], device).requires_grad_(True)
    g = torch.autograd.grad((view * q).sum(), base, create_graph=True)[0]
    torch.autograd.grad(g.sum(), q)
