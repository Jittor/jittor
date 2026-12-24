"""Module.zero_grad clears only its parameters, including optimizer slots."""
import os
import weakref

import numpy as np
import pytest
import torch


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    return request.param


def _model(device):
    model = torch.nn.Linear(2, 1, bias=False, device=device)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., 2.]], device=device))
    return model


def _array(value):
    return value.detach().cpu().numpy().copy()


def test_clear_does_not_touch_unrelated_optimizer(device):
    first, second = _model(device), _model(device)
    optimizer = torch.optim.AdamW(second.parameters(), lr=.01)
    first.weight.grad = torch.ones_like(first.weight)
    second.weight.grad = torch.full_like(second.weight, 3.)
    retained = second.weight.grad
    first.zero_grad()
    assert first.weight.grad is None
    assert second.weight.grad is retained
    np.testing.assert_array_equal(_array(retained), [[3., 3.]])
    optimizer.step()
    assert not np.array_equal(_array(second.weight), [[1., 2.]])


def test_zero_keeps_gradient_object_and_accumulation_with_optimizer(device):
    model = _model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    x = torch.tensor([[2., 3.]], device=device)
    model(x).sum().backward()
    retained = model.weight.grad
    alias = retained.detach()
    pointer = retained.data_ptr()
    model.zero_grad(set_to_none=False)
    assert model.weight.grad is retained
    assert retained.data_ptr() == pointer == alias.data_ptr()
    np.testing.assert_array_equal(_array(alias), [[0., 0.]])
    model(x).sum().backward()
    assert model.weight.grad is retained
    np.testing.assert_array_equal(_array(model.weight.grad), [[2., 3.]])
    optimizer.step()
    assert int(optimizer.state[model.weight]["step"].item()) == 1


def test_submodule_clear_keeps_other_optimizer_group_gradients(device):
    first, second = _model(device), _model(device)
    optimizer = torch.optim.AdamW([first.weight, second.weight], lr=.01)
    first.weight.grad = torch.ones_like(first.weight)
    second.weight.grad = torch.full_like(second.weight, 2.)
    optimizer.step()
    before_first, before_second = _array(first.weight), _array(second.weight)
    retained = second.weight.grad
    first.zero_grad()
    assert first.weight.grad is None and second.weight.grad is retained
    optimizer.step()
    np.testing.assert_array_equal(_array(first.weight), before_first)
    assert not np.array_equal(_array(second.weight), before_second)
    assert int(optimizer.state[first.weight]["step"].item()) == 1
    assert int(optimizer.state[second.weight]["step"].item()) == 2


def test_clear_reaches_both_optimizers_sharing_a_parameter(device):
    model = _model(device)
    first = torch.optim.SGD(model.parameters(), lr=.1)
    second = torch.optim.AdamW(model.parameters(), lr=.01)
    model(torch.tensor([[2., 3.]], device=device)).sum().backward()
    before = _array(model.weight)
    model.zero_grad()
    first.step()
    second.step()
    assert model.weight.grad is None
    np.testing.assert_array_equal(_array(model.weight), before)
    assert model.weight not in second.state


@pytest.mark.parametrize("set_to_none", [True, False])
def test_multiple_updates_after_module_clear(device, set_to_none):
    model = _model(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.125, momentum=.5)
    expected = np.array([[1., 2.]], dtype="float32")
    velocity = np.zeros_like(expected)
    for scale in (1., 2., .5, 3.):
        model.zero_grad(set_to_none=set_to_none)
        x = torch.tensor([[2. * scale, 3. * scale]], device=device)
        model(x).sum().backward()
        gradient = np.array([[2. * scale, 3. * scale]], dtype="float32")
        np.testing.assert_array_equal(_array(model.weight.grad), gradient)
        velocity = .5 * velocity + gradient
        expected -= .125 * velocity
        optimizer.step()
        np.testing.assert_array_equal(_array(model.weight), expected)


def test_clear_honors_custom_parameter_selection(device):
    class Selected(torch.nn.Module):
        def parameters(self, recurse=True):
            return iter((self.selected,))

    model = Selected()
    model.selected = torch.nn.Parameter(torch.ones(2, device=device))
    model.excluded = torch.nn.Parameter(torch.ones(2, device=device))
    model.selected.grad = torch.ones_like(model.selected)
    model.excluded.grad = torch.full_like(model.excluded, 3.)
    excluded_grad = model.excluded.grad
    model.zero_grad()
    assert model.selected.grad is None
    assert model.excluded.grad is excluded_grad
    np.testing.assert_array_equal(_array(excluded_grad), [3., 3.])


def test_clear_keeps_live_child_replacement_during_gradient_release(device):
    model = torch.nn.Module()
    model.first = torch.nn.Parameter(torch.ones(2, device=device))
    model.second = torch.nn.Parameter(torch.ones(2, device=device))
    previous = _model(device)
    replacement = _model(device)
    model.child = previous
    for parameter in (model.first, model.second, previous.weight, replacement.weight):
        parameter.grad = torch.ones_like(parameter)
    previous_grad = previous.weight.grad
    owner = weakref.ref(model)
    def replace_child():
        owner().child = replacement
    released = weakref.finalize(model.first.grad, replace_child)
    model.zero_grad()
    assert not released.alive
    assert model.first.grad is None and model.second.grad is None
    assert model.child is replacement and replacement.weight.grad is None
    assert previous.weight.grad is previous_grad


@pytest.mark.parametrize("use_optimizer", [False, True])
def test_last_local_gradient_can_replace_child_before_recursion(device, use_optimizer):
    model = torch.nn.Module()
    model.local = torch.nn.Parameter(torch.ones(2, device=device))
    previous, replacement = _model(device), _model(device)
    model.child = previous
    params = [model.local, previous.weight, replacement.weight]
    if use_optimizer:
        optimizer = torch.optim.SGD(params, lr=.25)
    for parameter in params:
        parameter.grad = torch.ones_like(parameter)
    retained = previous.weight.grad
    owner = weakref.ref(model)
    released = weakref.finalize(model.local.grad, lambda: setattr(owner(), "child", replacement))

    model.zero_grad()

    assert not released.alive and model.local.grad is None
    assert model.child is replacement and replacement.weight.grad is None
    assert previous.weight.grad is retained
    if use_optimizer:
        optimizer.step()
        np.testing.assert_array_equal(_array(previous.weight), [[.75, 1.75]])
        np.testing.assert_array_equal(_array(replacement.weight), [[1., 2.]])


def test_clear_preserves_per_parameter_truthiness(device):
    model = torch.nn.Linear(2, 1, device=device)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    class Truthy:
        calls = 0
        def __bool__(self):
            self.calls += 1
            return True
    set_to_none = Truthy()
    model.zero_grad(set_to_none=set_to_none)
    assert set_to_none.calls == 2
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("populated", [False, True])
@pytest.mark.parametrize("sibling", [False, True])
def test_clear_releases_gradient_before_visiting_child(device, populated, sibling):
    model = torch.nn.Module()
    model.first = _model(device) if sibling else torch.nn.Parameter(torch.ones(2, device=device))
    first = model.first.weight if sibling else model.first
    previous = _model(device)
    model.child = previous if populated else torch.nn.Identity()
    replacement = _model(device)
    params = [first, previous.weight, replacement.weight]
    optimizer = torch.optim.SGD(params, lr=.1)
    for parameter in params:
        parameter.grad = torch.ones_like(parameter)
    old_grad = previous.weight.grad
    released = weakref.finalize(first.grad, setattr, model, "child", replacement)
    model.zero_grad()
    assert not released.alive
    assert model.child is replacement
    assert replacement.weight.grad is None
    assert previous.weight.grad is old_grad
    optimizer.step()
    np.testing.assert_allclose(_array(previous.weight), [[.9, 1.9]])
    np.testing.assert_array_equal(_array(replacement.weight), [[1., 2.]])


def test_clear_chooses_per_populated_gradient(device):
    model = torch.nn.Module()
    model.first = torch.nn.Parameter(torch.ones(1, device=device))
    model.unused = torch.nn.Parameter(torch.ones(1, device=device))
    model.last = torch.nn.Parameter(torch.ones(1, device=device))
    model.first.grad = torch.ones_like(model.first)
    model.last.grad = torch.ones_like(model.last)
    retained = model.last.grad

    class FirstOnly:
        calls = 0

        def __bool__(self):
            self.calls += 1
            return self.calls == 1

    decision = FirstOnly()
    model.zero_grad(set_to_none=decision)
    assert decision.calls == 2
    assert model.first.grad is None and model.unused.grad is None
    assert model.last.grad is retained
    np.testing.assert_array_equal(_array(retained), [0.])


def test_clear_propagates_parameter_decision_errors(device):
    model = _model(device)
    retained = model.weight.grad = torch.ones_like(model.weight)

    class Invalid:
        def __bool__(self):
            raise ValueError("invalid clear decision")

    with pytest.raises(ValueError, match="invalid clear decision"):
        model.zero_grad(set_to_none=Invalid())
    assert model.weight.grad is retained
