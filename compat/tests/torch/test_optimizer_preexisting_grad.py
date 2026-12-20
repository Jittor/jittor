"""Tensor gradients survive creation of an optimizer that consumes them."""
import numpy as np
import pytest
import torch

from _optimizer_contract_support import require_optimizer_backend as require_optimizer_backend


DEVICE_CASES = [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='requires CUDA',
    )),
]


def numbers(tensor, device):
    assert tensor.device.type == device
    if hasattr(torch, '_torch_compat_install_context'):
        tensor.sync()
        assert tensor.location() == ('cpu' if device == 'cpu' else 'device')
    return tensor.detach().float().cpu().numpy().copy()


def make_optimizer(name, parameters):
    options = {'lr': .125}
    if name != 'RMSprop':
        options['weight_decay'] = 0
    return getattr(torch.optim, name)(parameters, **options)


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop'])
@pytest.mark.parametrize('source', ['manual', 'backward'])
@pytest.mark.parametrize('device', DEVICE_CASES)
def test_constructor_keeps_gradients_and_update_state(name, source, device):
    trajectories = []
    for before_constructor in (False, True):
        parameter = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
        gradient = torch.tensor([.5, -.25], device=device)

        def prepare():
            if source == 'manual':
                parameter.grad = gradient.clone()
            else:
                (parameter * gradient).sum().backward()

        if before_constructor:
            prepare()
        published = parameter.grad
        optimizer = make_optimizer(name, [parameter])
        if before_constructor:
            assert parameter.grad is published
        else:
            prepare()
            published = parameter.grad
        snapshots = []
        for _ in range(2):
            optimizer.step()
            assert parameter.grad is published
            np.testing.assert_array_equal(numbers(parameter.grad, device), [.5, -.25])
            snapshots.append(numbers(parameter, device))
        assert not np.array_equal(snapshots[0], [1., -2.])
        if name in ('Adam', 'AdamW'):
            assert float(optimizer.state[parameter]['step']) == 2
        trajectories.append(snapshots)
    np.testing.assert_array_equal(trajectories[0], trajectories[1])


@pytest.mark.parametrize('device', DEVICE_CASES)
def test_constructor_keeps_shared_gradient_storage_and_clear(device):
    parameter = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
    published = torch.tensor([1., -.5], device=device)
    parameter.grad = published
    first = torch.optim.SGD([parameter], lr=.125)
    second = torch.optim.SGD([parameter], lr=.125)
    with torch.no_grad():
        published.mul_(.5)
    assert parameter.grad is published
    first.step()
    second.step()
    np.testing.assert_array_equal(numbers(parameter, device), [.875, -1.9375])
    first.zero_grad(set_to_none=True)
    assert parameter.grad is None
    before = numbers(parameter, device)
    first.step()
    second.step()
    np.testing.assert_array_equal(numbers(parameter, device), before)


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop'])
@pytest.mark.parametrize('device', DEVICE_CASES)
def test_constructor_preserves_missing_gradients_in_other_groups(name, device):
    used = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
    unused = torch.nn.Parameter(torch.tensor([3., 4.], device=device))
    used.grad = torch.tensor([.5, -.25], device=device)
    optimizer = make_optimizer(name, [{'params': [used]}, {'params': [unused]}])
    optimizer.step()
    assert unused.grad is None
    np.testing.assert_array_equal(numbers(unused, device), [3., 4.])
    assert not np.array_equal(numbers(used, device), [1., -2.])


@pytest.mark.parametrize('name', ['SGD', 'AdamW'])
@pytest.mark.parametrize('device', DEVICE_CASES)
def test_existing_zero_gradient_applies_weight_decay(name, device):
    parameter = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
    parameter.grad = torch.zeros_like(parameter)
    optimizer = getattr(torch.optim, name)([parameter], lr=.125, weight_decay=.5)
    optimizer.step()
    np.testing.assert_array_equal(numbers(parameter, device), [.9375, -1.875])


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop'])
@pytest.mark.parametrize('device', DEVICE_CASES)
def test_no_existing_gradient_leaves_parameter_unchanged(name, device):
    parameter = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
    optimizer = make_optimizer(name, [parameter])
    optimizer.step()
    assert parameter.grad is None
    np.testing.assert_array_equal(numbers(parameter, device), [1., -2.])


@pytest.mark.parametrize('name', ['SGD', 'Adam', 'AdamW', 'RMSprop', 'Adagrad'])
@pytest.mark.parametrize('form', ['tensor', 'iterator'])
@pytest.mark.parametrize('device', DEVICE_CASES)
def test_added_group_keeps_parameter_and_existing_gradient(name, form, device):
    original = torch.nn.Parameter(torch.tensor([2., 3.], device=device))
    added = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
    reference = torch.nn.Parameter(added.detach().clone())
    gradient = torch.tensor([.5, -.25], device=device)
    optimizer = make_optimizer(name, [original])
    baseline = make_optimizer(name, [reference])
    added.grad = gradient
    reference.grad = gradient.clone()
    group = {'params': added if form == 'tensor' else iter([added])}
    optimizer.add_param_group(group)
    assert optimizer.param_groups[-1] is group
    stored = group['params']
    assert len(stored) == 1 and stored[0] is added
    optimizer.step()
    baseline.step()
    assert original.grad is None
    np.testing.assert_array_equal(numbers(original, device), [2., 3.])
    assert added.grad is gradient
    expected = numbers(reference, device)
    assert not np.array_equal(expected, [1., -2.])
    np.testing.assert_allclose(numbers(added, device), expected, rtol=1e-6)
    optimizer.zero_grad(set_to_none=False)
    assert added.grad is gradient
    np.testing.assert_array_equal(numbers(gradient, device), [0., 0.])
    optimizer.zero_grad()
    assert added.grad is None
