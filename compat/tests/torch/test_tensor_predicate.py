"""Public Tensor membership follows the live installation, even on cache hits."""

import pickle
import types
from unittest import mock

import pytest
import jittor as jt
import torch

from jittor.compat.torch.context import InstallContext, get_install_context
from jittor.compat.torch.fidelity import fidelity_of
from jittor.compat.torch.installers import core
from jittor.compat.torch.namespace import TorchNamespace
from jittor.compat.torch.tensor_state import bind_tensor_state
from jittor.compat.transaction import InstallTransaction


def test_public_tensor_predicate_identity_and_subclasses():
    class Sub(torch.Tensor):
        pass

    class Proxy:
        __class__ = torch.Tensor

    class DynamicProxy:
        def __getattribute__(self, name):
            if name == "__class__":
                return torch.Tensor
            return super().__getattribute__(name)

    check = torch.is_tensor
    assert check(Proxy()) and check(DynamicProxy())
    assert check is core.is_tensor is fidelity_of("torch.is_tensor").implementation
    assert pickle.loads(pickle.dumps(check)) is check
    dense = torch.tensor([1.])
    sub = torch.Tensor._make_subclass(Sub, dense, False)
    for value in (dense, torch.nn.Parameter(dense), sub, jt.array([1.]), object()):
        assert check(value) is isinstance(value, torch.Tensor)
        assert check(value=value) is check(value)
    with pytest.raises(TypeError):
        check()


def test_predicate_uses_live_context_and_respects_virtual_instances(monkeypatch):
    class Meta(type):
        def __instancecheck__(cls, value):
            if value is None:
                raise ValueError("instance hook")
            return value is sentinel

    class Virtual(metaclass=Meta):
        pass

    class RealSubclass(Virtual):
        pass

    sentinel = object()
    context = get_install_context(jt)
    target = context.target_namespace
    check = torch.is_tensor
    assert not check(sentinel)
    with monkeypatch.context() as patch:
        replacement = InstallContext(target, context.registry, state={"Var": Virtual})
        patch.setattr(target, InstallContext.CONTEXT_ATTR, replacement)
        assert check(sentinel)
        with mock.patch.object(core, "_python_is_tensor", side_effect=AssertionError("cache miss")):
            assert check(sentinel)
            assert not check(RealSubclass())
            with pytest.raises(ValueError, match="instance hook"):
                check(None)
            replacement.state = {"Var": int}
            assert check(1) and not check(sentinel)
            replacement.state["Var"] = str
            assert check("") and not check(1)
        del replacement.state["Var"]
        with pytest.raises(KeyError, match="Var"):
            check("")
        patch.delattr(target, InstallContext.CONTEXT_ATTR)
        assert get_install_context(jt, required=False) is None
        with pytest.raises(RuntimeError, match="activated installation"):
            check("")
    assert not check(sentinel)
    assert get_install_context(jt) is context


def test_nested_tensor_predicate_follows_live_context(monkeypatch):
    nested = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
    check = torch.is_tensor
    context = get_install_context(jt)
    target = context.target_namespace
    assert check(nested) and check(value=nested)

    with monkeypatch.context() as patch:
        replacement = InstallContext(target, context.registry, state={"Var": int})
        patch.setattr(target, InstallContext.CONTEXT_ATTR, replacement)
        assert get_install_context(jt) is replacement  # Warm the native predicate's cache.
        assert not check(nested)
        assert not check(value=nested)

        patch.delattr(target, InstallContext.CONTEXT_ATTR)
        with pytest.raises(RuntimeError, match="activated installation"):
            check(nested)
        with pytest.raises(RuntimeError, match="activated installation"):
            check(value=nested)
    assert check(nested) and check(value=nested)


def test_predicate_follows_owner_rollback(monkeypatch):
    from jittor._runtime.state import RuntimeContext, RuntimeState

    backend = types.ModuleType("predicate_backend")
    backend.runtime = RuntimeState(RuntimeContext(types.SimpleNamespace()))
    monkeypatch.setattr(core, "jt", backend)
    first, second = TorchNamespace(backend), TorchNamespace(backend)
    for target, cls in ((first, int), (second, str)):
        transaction = InstallTransaction("predicate-owner")
        try:
            bind_tensor_state(backend, target, transaction)
            InstallContext.for_module(target).state["Var"] = cls
            assert torch.is_tensor(1) is (cls is int)
            assert torch.is_tensor("") is (cls is str)
        finally:
            transaction.rollback()
        with pytest.raises(RuntimeError, match="activated installation"):
            torch.is_tensor(cls())
