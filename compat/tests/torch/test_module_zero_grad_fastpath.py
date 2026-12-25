"""Live parameter selection and in-place gradient reset on both backends."""

from collections import UserDict
import weakref

import numpy as np
import pytest
import torch
from torch import nn

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.compat.torch.installers.nn import module_methods as methods
from jittor.compat.torch.tensor_state import get_tensor_state


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


@pytest.fixture
def walks(monkeypatch):
    calls = []
    live = methods._zero_grad_live_params

    def record(root):
        calls.append(id(root))
        return live(root)

    monkeypatch.setattr(methods, "_zero_grad_live_params", record)
    return calls


def _param(device, value=3., cls=nn.Parameter):
    p = cls(torch.ones(2, device=device))
    p.grad = torch.full_like(p, value)
    assert p.grad.device.type == device
    return p


def _array(tensor):
    return tensor.detach().cpu().numpy().copy()


def test_identity_readers_and_replacement(device, walks):
    model = nn.Module()
    model.weight = _param(device)
    model.child = nn.Sequential(nn.Module())
    model.child[0].tied = model.weight
    model.frozen = _param(device, 5.)
    model.frozen.requires_grad_(False)
    model.missing = nn.Parameter(torch.ones(2, device=device))
    model.empty = _param(device)
    model.empty.grad = None
    model.register_buffer("buf", torch.ones(2, device=device))
    model.buf.grad = torch.full_like(model.buf, 8.)
    before = model.weight.grad
    frozen = model.frozen.grad
    saved = before + 1
    assert model.zero_grad(set_to_none=False) is None
    assert model.child[0].tied.grad is model.weight.grad is before
    assert model.frozen.grad is frozen
    assert model.missing.grad is model.empty.grad is None
    np.testing.assert_array_equal(_array(before), [0., 0.])
    np.testing.assert_array_equal(_array(frozen), [0., 0.])
    np.testing.assert_array_equal(_array(saved), [4., 4.])
    np.testing.assert_array_equal(_array(model.buf.grad), [8., 8.])

    old = model.weight
    old.grad = torch.ones_like(old)
    model.child[0] = nn.Module()
    model.weight = _param(device)
    model.zero_grad(False)
    np.testing.assert_array_equal(_array(old.grad), [1., 1.])
    np.testing.assert_array_equal(_array(model.weight.grad), [0., 0.])
    assert not walks


def test_registers_before_first_backward(device, walks):
    model = nn.Module()
    model.p = nn.Parameter(torch.ones(2, device=device))
    model.frozen = nn.Parameter(torch.ones(2, device=device), requires_grad=False)
    leaves = get_tensor_state(jt).leaf_params
    # Isolate registration by zero_grad from any registration at construction.
    leaves.pop(id(model.p), None)
    model.zero_grad(False)
    assert not walks
    assert leaves[id(model.p)] is model.p
    assert id(model.frozen) not in leaves
    (model.p * 3).sum().backward()
    np.testing.assert_array_equal(_array(model.p.grad), [3., 3.])


@pytest.mark.parametrize("instance", [False, True])
def test_parameters_selects_subset(device, instance):
    def selected(self):
        return iter((self.b,))

    if instance:
        root = nn.Module()
        owner = weakref.ref(root)
        root.parameters = lambda: selected(owner())
    else:
        class Selected(nn.Module):
            parameters = selected

        root = Selected()
    root.a, root.b = _param(device), _param(device)
    root.zero_grad(False)
    np.testing.assert_array_equal(_array(root.a.grad), [3., 3.])
    np.testing.assert_array_equal(_array(root.b.grad), [0., 0.])


@pytest.mark.parametrize("name", ["_var_roles", "_var_attrs", "_collect_param_vars_fast", "dfs"])
@pytest.mark.parametrize("instance", [False, True])
def test_nested_traversal_override(device, walks, name, instance):
    def empty(*args):
        return []

    def forbidden(*args):
        pytest.fail("live traversal must not invoke a custom collector")

    override = forbidden if name == "_collect_param_vars_fast" else empty
    child = nn.Module() if instance else type("Custom", (nn.Module,), {name: override})()
    child.p = _param(device)
    if instance:
        vars(child)[name] = override
    root = nn.Module()
    root.child = child
    root.zero_grad(False)
    assert walks == [id(root)]
    # The live walk selects dfs by class, so an instance dfs alone is inert.
    visited = name == "_collect_param_vars_fast" or (instance and name == "dfs")
    np.testing.assert_array_equal(_array(child.p.grad), [0., 0.] if visited else [3., 3.])


def test_live_child_view_and_parameter_mapping(device, walks):
    class Selected(nn.Module):
        @property
        def _modules(self):
            return {"a": vars(self).get("a")}

    root = Selected()
    root.a, root.b = nn.Module(), nn.Module()
    root.a.p, root.b.p = _param(device), _param(device)
    root.zero_grad(False)
    np.testing.assert_array_equal(_array(root.a.p.grad), [0., 0.])
    np.testing.assert_array_equal(_array(root.b.p.grad), [3., 3.])

    other = _param(device)
    owner = nn.Module()
    owner.p = _param(device)
    vars(owner)["_torch_parameter_mapping_override"] = {"selected": other}
    owner.zero_grad(False)
    np.testing.assert_array_equal(_array(owner.p.grad), [3., 3.])
    np.testing.assert_array_equal(_array(other.grad), [0., 0.])
    assert walks == [id(root), id(owner)]


def test_custom_attribute_lookup_and_metaclass(device, walks):
    class Hidden(nn.Module):
        def __getattribute__(self, key):
            if key == "_var_roles":
                return lambda: []
            return super().__getattribute__(key)

    class Meta(type):
        __hash__ = None

    class Custom(nn.Module, metaclass=Meta):
        pass

    root = nn.Module()
    root.child = Hidden()
    root.child.p = _param(device)
    root.zero_grad(False)
    np.testing.assert_array_equal(_array(root.child.p.grad), [3., 3.])
    root.child = Custom()
    root.child.p = _param(device)
    root.zero_grad(False)
    np.testing.assert_array_equal(_array(root.child.p.grad), [0., 0.])
    assert walks == [id(root), id(root)]


def test_custom_sequential_storage(device, walks):
    child = nn.Module()
    child.p = _param(device)
    root = nn.Sequential()
    root.layers = UserDict({"chosen": child})
    root.zero_grad(False)
    np.testing.assert_array_equal(_array(child.p.grad), [0., 0.])
    assert walks == [id(root)]


def test_parameter_subclass_can_replace_later_child(device, walks):
    root = nn.Module()
    previous, replacement = nn.Module(), nn.Module()
    previous.p, replacement.p = _param(device), _param(device)
    owner = weakref.ref(root)
    slot = nn.Parameter._torch_grad

    class Changing(nn.Parameter):
        @property
        def _torch_grad(self):
            owner().child = replacement
            return slot.fget(self)

        @_torch_grad.setter
        def _torch_grad(self, value):
            slot.fset(self, value)

    root.p = _param(device, cls=Changing)
    root.child = previous
    root.zero_grad(False)
    assert walks == [id(root)]
    np.testing.assert_array_equal(_array(previous.p.grad), [3., 3.])
    np.testing.assert_array_equal(_array(replacement.p.grad), [0., 0.])


@pytest.mark.parametrize("override", ["state", "lookup"])
def test_grad_read_can_replace_child(device, walks, monkeypatch, override):
    from jittor.compat.torch.tensor_object_state import TensorObjectState

    root = nn.Module()
    previous, replacement = nn.Module(), nn.Module()
    previous.p, replacement.p = _param(device), _param(device)
    root.p = _param(device)
    root.child = previous
    owner = weakref.ref(root)

    if override == "state":
        class CustomState(TensorObjectState):
            def __getattribute__(self, name):
                if name == "grad":
                    owner().child = replacement
                return super().__getattribute__(name)

        state = CustomState()
        state.grad = root.p.grad
        vars(root.p)["_torch_object_state"] = state
    else:
        def lookup(self, name):
            if name == "_torch_grad" and self is owner().p:
                owner().child = replacement
            return object.__getattribute__(self, name)

        monkeypatch.setattr(nn.Parameter, "__getattribute__", lookup)
    root.zero_grad(False)
    assert walks == [id(root)]
    np.testing.assert_array_equal(_array(previous.p.grad), [3., 3.])
    np.testing.assert_array_equal(_array(replacement.p.grad), [0., 0.])


def test_descriptor_probe_does_not_invoke_user_code(device, walks, monkeypatch):
    class Descriptor:
        def __get__(self, instance, owner):
            pytest.fail("the live zeroing loop reads _torch_grad, not grad")

    root = nn.Module()
    root.p = _param(device)
    before = root.p.grad
    monkeypatch.setattr(nn.Parameter, "grad", Descriptor())
    root.zero_grad(False)
    assert walks == [id(root)]
    np.testing.assert_array_equal(_array(before), [0., 0.])


@pytest.mark.parametrize("attribute", ["grad", "_torch_grad"])
def test_patched_gradient_descriptor(device, walks, monkeypatch, attribute):
    root = nn.Module()
    root.p = _param(device)
    before = root.p.grad
    original = getattr(nn.Parameter, attribute)

    def setter(self, value):
        pytest.fail("in-place zero must not reassign a gradient")

    monkeypatch.setattr(nn.Parameter, attribute, property(original.fget, setter))
    root.zero_grad(False)
    assert walks == [id(root)] and root.p.grad is before
    np.testing.assert_array_equal(_array(before), [0., 0.])


@pytest.mark.parametrize("truth", [True, False])
def test_non_bool_tests_each_populated_gradient(device, walks, truth):
    root = nn.Module()
    root.a, root.b = _param(device), _param(device)
    root.missing = nn.Parameter(torch.ones(2, device=device))
    before = root.b.grad
    observations = []

    class Decision:
        def __bool__(self):
            observations.append(None if root.a.grad is None else root.a.grad.sum().item())
            return truth

    root.zero_grad(Decision())
    assert walks == [id(root)]
    assert observations == [6., None if truth else 0.]
    if truth:
        assert root.b.grad is None
    else:
        assert root.b.grad is before
        np.testing.assert_array_equal(_array(before), [0., 0.])


def test_training_matches_live_walk(device, walks):
    def run(force_live):
        model = nn.Sequential(nn.Linear(2, 2, device=device), nn.ReLU(),
                              nn.Linear(2, 1, device=device))
        params = list(model.parameters())
        with torch.no_grad():
            for index, p in enumerate(params):
                p.fill_((index + 1) / 16.)
        if force_live:
            vars(model)["_var_roles"] = lambda: []
        optimizer = torch.optim.SGD(params, lr=0.125)
        inputs = torch.tensor([[1., 2.], [3., 4.]], device=device)
        results = []
        for _ in range(3):
            model.zero_grad(False)
            logits = model(inputs)
            loss = (logits ** 2).mean()
            loss.backward()
            results.extend(_array(x) for x in (logits, loss, *(p.grad for p in params)))
            optimizer.step()
            results.extend(_array(p) for p in params)
        return results

    fast = run(False)
    assert not walks
    live = run(True)
    assert len(walks) == 3
    for actual, expected in zip(fast, live):
        np.testing.assert_array_equal(actual, expected)
