"""Native copy descriptors retain the delegate of their defining Tensor type."""
import gc
import inspect
import pickle
import weakref

import pytest
import jittor as jt
import torch

from jittor.compat.torch.amp import _autocast_state
from jittor.compat.torch.installers.tensor.method_api import _BINARY_APIS, _FAST_BINARY_OPERATORS


def _generic(*args, **kwargs):
    return NotImplemented


def _bind(tensor_type):
    return jt.core._compat_eager_arithmetic(tensor_type, (_generic,) * 6, [], _generic, "torch")


@pytest.fixture(autouse=True)
def _restore_public_arithmetic():
    if not inspect.ismethoddescriptor(torch.Tensor.copy_):
        pytest.skip("native eager binding requires Python 3.9+")
    yield
    jt.core._compat_eager_arithmetic(
        torch.Tensor, tuple(_BINARY_APIS[name] for name in _FAST_BINARY_OPERATORS[:6]),
        _autocast_state.order, torch.cat, torch.__name__)


def test_copy_fallback_belongs_to_each_defining_type():
    calls = []

    class First(jt.Var):
        def copy_(self, value, non_blocking=False):
            calls.append(("first", self, value, non_blocking))
            return "first"

    class Second(jt.Var):
        def copy_(self, value, non_blocking=False):
            calls.append(("second", self, value, non_blocking))
            return "second"

    one, two = First([1.0]), Second([2.0])
    marker = object()
    _bind(First)
    assert one.copy_(marker, non_blocking=False) == "first"
    _bind(Second)
    assert two.copy_(marker, non_blocking=True) == "second"
    assert one.copy_(marker) == "first"
    assert [entry[0] for entry in calls] == ["first", "second", "first"]
    assert calls[1][1:] == (two, marker, True)
    for cls in (First, Second):
        assert inspect.ismethoddescriptor(cls.copy_)
        assert cls.copy_.__objclass__ is cls
        assert cls.copy_.__name__ == "copy_"
        assert cls.copy_ is vars(cls)["copy_"]
    with pytest.raises(TypeError):
        First.copy_(two, marker)


def test_copy_inheritance_mro_and_repeated_binding():
    class Base(jt.Var):
        def copy_(self, value):
            return ("base", value)

    _bind(Base)
    original = Base.copy_

    class Child(Base):
        pass

    class Other(jt.Var):
        def copy_(self, value):
            return ("other", value)

    class Override(Base):
        def copy_(self, value):
            return ("override", super().copy_(value))

    class Diamond(Child, Other):
        pass

    _bind(Other)
    _bind(Override)
    _bind(Child)
    _bind(Diamond)
    _bind(Base)
    assert Base.copy_ is original
    assert Child.copy_ is Diamond.copy_ is original
    marker = object()
    assert Child([1.0]).copy_(marker) == ("base", marker)
    assert Diamond([1.0]).copy_(marker) == ("base", marker)
    assert Override([1.0]).copy_(marker) == ("override", ("base", marker))


def test_copy_replacement_and_reentrant_gc_keep_the_active_delegate():
    calls = []

    def replacement(self, value, non_blocking=False):
        calls.append("replacement")
        return value

    class Tensor(jt.Var):
        def copy_(self, value, non_blocking=False):
            calls.append("original")
            Tensor.copy_ = replacement
            _bind(Tensor)
            gc.collect()
            assert self.copy_(value, non_blocking=non_blocking) is value
            calls.append("original returned")
            return value

    _bind(Tensor)
    previous = Tensor.copy_
    value = object()
    tensor = Tensor([1.0])
    assert tensor.copy_(value, non_blocking=True) is value
    assert calls == ["original", "replacement", "original returned"]
    assert tensor.copy_(value) is value
    assert calls[-1] == "replacement"
    # A saved descriptor still resolves its defining type's current binding.
    assert previous(tensor, value) is value
    assert calls[-1] == "replacement"


def test_copy_state_cannot_be_replaced_through_python_module_attributes():
    class Tensor(jt.Var):
        def copy_(self, value):
            return value

    _bind(Tensor)
    state = Tensor._jittor_eager_copy_owner
    state.__dict__.clear()
    state.fallback = lambda *args: "injected"
    state._state = (lambda *args: "injected",)
    value = object()
    assert Tensor([1.0]).copy_(value) is value

    class Other(jt.Var):
        def copy_(self, value):
            return "other delegate"

    _bind(Other)
    Tensor._jittor_eager_copy_owner = Other._jittor_eager_copy_owner
    assert Tensor([1.0]).copy_(value) is value
    del state
    gc.collect()
    # Removing an owner's lifetime anchor fails explicitly; a foreign module
    # installed at that attribute cannot supply the wrong fallback.
    with pytest.raises(RuntimeError, match="binding state was cleared"):
        Tensor([1.0]).copy_(value)


def test_copy_owner_and_fallback_cycles_are_collectible():
    def make_cycle():
        class Tensor(jt.Var):
            def copy_(self, value):
                return Tensor, value
        fallback = Tensor.copy_
        _bind(Tensor)
        return weakref.ref(Tensor), weakref.ref(fallback), weakref.ref(Tensor._jittor_eager_copy_owner)

    references = make_cycle()
    # Other eager operators retain their latest type; move that unrelated
    # reference back to the public Tensor before checking copy ownership.
    jt.core._compat_eager_arithmetic(
        torch.Tensor, tuple(_BINARY_APIS[name] for name in _FAST_BINARY_OPERATORS[:6]),
        _autocast_state.order, torch.cat, torch.__name__)
    gc.collect()
    assert all(reference() is None for reference in references)


def test_public_copy_descriptor_roundtrips_and_copies_values():
    descriptor = torch.Tensor.copy_
    assert descriptor.__objclass__ is torch.Tensor
    assert pickle.loads(pickle.dumps(descriptor)) is descriptor
    source = torch.tensor([3.0, 4.0])
    target = torch.zeros(2)
    assert target.copy_(source, non_blocking=False) is target
    assert torch.equal(target, source)
    source.fill_(7)
    assert target.tolist() == [3.0, 4.0]


@pytest.mark.parametrize("failing_name", ["copy_", "_jittor_eager_copy_owner"])
def test_copy_failed_publication_restores_its_previous_binding(failing_name):
    rejected_owners = []

    class Meta(type(jt.Var)):
        reject = False

        def __setattr__(cls, name, value):
            if cls.reject and name == failing_name:
                owner = value if name == "_jittor_eager_copy_owner" else cls._jittor_eager_copy_owner
                rejected_owners.append(weakref.ref(owner))
                raise RuntimeError("injected copy publication failure")
            super().__setattr__(name, value)

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "first"

    initial = Tensor.copy_
    Tensor.reject = True
    with pytest.raises(RuntimeError, match="injected copy publication failure"):
        _bind(Tensor)
    assert Tensor.copy_ is initial
    assert "_jittor_eager_copy_owner" not in vars(Tensor)
    Tensor.reject = False
    _bind(Tensor)
    previous = Tensor.copy_
    previous_owner = Tensor._jittor_eager_copy_owner

    def replacement(self, value):
        return "replacement"

    Tensor.copy_ = replacement
    Tensor.reject = True
    with pytest.raises(RuntimeError, match="injected copy publication failure"):
        _bind(Tensor)
    assert Tensor.copy_ is replacement
    assert Tensor._jittor_eager_copy_owner is previous_owner
    assert previous(Tensor([1.0]), object()) == "first"
    gc.collect()
    assert all(reference() is None for reference in rejected_owners)
    Tensor.reject = False
    _bind(Tensor)
    assert Tensor([1.0]).copy_(object()) == "replacement"
