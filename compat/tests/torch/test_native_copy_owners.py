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


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("reinstall", [False, True])
def test_copy_owner_publication_can_reenter_installation(phase, reinstall):
    class Meta(type(jt.Var)):
        armed = False

        def __setattr__(cls, name, value):
            reenter = name == "_jittor_eager_copy_owner" and cls.armed
            if reenter:
                cls.armed = False
                if phase == "before":
                    _bind(cls)
            super().__setattr__(name, value)
            if reenter and phase == "after":
                _bind(cls)

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "first", value

    previous = None
    expected = "first"
    if reinstall:
        _bind(Tensor)
        previous = Tensor.copy_

        def replacement(self, value):
            return "replacement", value

        Tensor.copy_ = replacement
        expected = "replacement"
    Tensor.armed = True
    _bind(Tensor)
    owner_ref = weakref.ref(Tensor._jittor_eager_copy_owner)
    gc.collect()
    value = object()
    tensor = Tensor([1.0])
    assert owner_ref() is not None
    assert Tensor.copy_.__objclass__ is Tensor
    assert tensor.copy_(value) == (expected, value)
    if previous is not None:
        assert previous(tensor, value) == (expected, value)
    _bind(Tensor)
    assert tensor.copy_(value) == (expected, value)


def test_copy_selected_delegate_survives_import_attribute_callback(monkeypatch):
    import types
    import jittor._runtime.graph_replay as replay

    class Fallback:
        def __call__(self, tensor, value):
            return "selected", value

    class Tensor(jt.Var):
        copy_ = Fallback()

    selected_ref = weakref.ref(vars(Tensor)["copy_"])
    observed = []

    def replacement(self, value):
        return "replacement", value

    class ModuleCallback(types.ModuleType):
        armed = True

        def __getattribute__(self, name):
            if name == "_capture_state" and type(self).armed:
                type(self).armed = False
                Tensor.copy_ = replacement
                gc.collect()
                observed.append(selected_ref() is not None)
            return super().__getattribute__(name)

    monkeypatch.setattr(replay, "__class__", ModuleCallback)
    _bind(Tensor)
    assert observed == [True]
    assert selected_ref() is not None
    value = object()
    assert Tensor([1.0]).copy_(value) == ("selected", value)


def test_copy_failed_publication_restores_state_after_import_callback(monkeypatch):
    import types
    import jittor._runtime.graph_replay as replay

    class Meta(type(jt.Var)):
        def __setattr__(cls, name, value):
            if name == "_jittor_eager_copy_owner":
                raise RuntimeError("publication rejected after callback")
            super().__setattr__(name, value)

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "initial", value

    def replacement(self, value):
        return "callback", value

    class ModuleCallback(types.ModuleType):
        armed = True

        def __getattribute__(self, name):
            if name == "_capture_state" and type(self).armed:
                type(self).armed = False
                Tensor.copy_ = replacement
            return super().__getattribute__(name)

    monkeypatch.setattr(replay, "__class__", ModuleCallback)
    with pytest.raises(RuntimeError, match="publication rejected after callback"):
        _bind(Tensor)
    assert vars(Tensor)["copy_"] is replacement
    assert "_jittor_eager_copy_owner" not in vars(Tensor)
    value = object()
    assert Tensor([1.0]).copy_(value) == ("callback", value)


@pytest.mark.parametrize("publication", ["ignored", "foreign"])
def test_copy_owner_publication_must_retain_a_valid_binding(publication):
    class Meta(type(jt.Var)):
        def __setattr__(cls, name, value):
            if name == "_jittor_eager_copy_owner":
                if publication == "foreign":
                    super().__setattr__(name, object())
                return
            super().__setattr__(name, value)

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return value

    initial = Tensor.copy_
    with pytest.raises(RuntimeError, match="owner publication was not retained"):
        _bind(Tensor)
    assert Tensor.copy_ is initial
    assert "_jittor_eager_copy_owner" not in vars(Tensor)
    value = object()
    assert Tensor([1.0]).copy_(value) is value


@pytest.mark.parametrize("publication", ["drop", "foreign", "ignored", "foreign_descriptor"])
@pytest.mark.parametrize("reinstall", [False, True])
def test_copy_descriptor_publication_requires_a_retained_binding(publication, reinstall):
    rejected_owners = []

    class Other(jt.Var):
        def copy_(self, value):
            return "other", value

    _bind(Other)

    class Meta(type(jt.Var)):
        armed = False

        def __setattr__(cls, name, value):
            if name == "copy_" and cls.armed:
                cls.armed = False
                rejected_owners.append(weakref.ref(cls._jittor_eager_copy_owner))
                if publication == "ignored":
                    return
                super().__setattr__(name, value)
                if publication == "drop":
                    super().__delattr__("_jittor_eager_copy_owner")
                elif publication == "foreign":
                    super().__setattr__("_jittor_eager_copy_owner", Other._jittor_eager_copy_owner)
                else:
                    super().__setattr__("copy_", Other.copy_)
                gc.collect()
                return
            super().__setattr__(name, value)

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "first", value

    old_descriptor = None
    if reinstall:
        _bind(Tensor)
        old_descriptor = Tensor.copy_

        def replacement(self, value):
            return "replacement", value

        Tensor.copy_ = replacement
    previous_copy = vars(Tensor)["copy_"]
    previous_owner = vars(Tensor).get("_jittor_eager_copy_owner")
    Tensor.armed = True
    with pytest.raises(RuntimeError, match="copy publication was not retained"):
        _bind(Tensor)
    assert vars(Tensor)["copy_"] is previous_copy
    if reinstall:
        assert vars(Tensor)["_jittor_eager_copy_owner"] is previous_owner
    else:
        assert "_jittor_eager_copy_owner" not in vars(Tensor)
    marker = object()
    tensor = Tensor([1.0])
    assert tensor.copy_(marker) == ("replacement" if reinstall else "first", marker)
    if old_descriptor is not None:
        assert old_descriptor(tensor, marker) == ("first", marker)
    assert Other([1.0]).copy_(marker) == ("other", marker)
    gc.collect()
    assert all(reference() is None for reference in rejected_owners)
    _bind(Tensor)
    assert tensor.copy_(marker) == ("replacement" if reinstall else "first", marker)


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("reinstall", [False, True])
def test_copy_descriptor_publication_preserves_complete_nested_binding(phase, reinstall):
    outer_owners = []

    def nested(self, value):
        return "nested", value

    class Meta(type(jt.Var)):
        armed = False

        def __setattr__(cls, name, value):
            reenter = name == "copy_" and cls.armed
            if reenter:
                cls.armed = False
                outer_owners.append(weakref.ref(cls._jittor_eager_copy_owner))
                if phase == "before":
                    super().__setattr__("copy_", nested)
                    _bind(cls)
            super().__setattr__(name, value)
            if reenter and phase == "after":
                super().__setattr__("copy_", nested)
                _bind(cls)
            if reenter:
                gc.collect()

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "initial", value

    old_descriptor = None
    if reinstall:
        _bind(Tensor)
        old_descriptor = Tensor.copy_

        def replacement(self, value):
            return "replacement", value

        Tensor.copy_ = replacement
    Tensor.armed = True
    _bind(Tensor)
    owner = Tensor._jittor_eager_copy_owner
    marker = object()
    tensor = Tensor([1.0])
    assert inspect.ismethoddescriptor(Tensor.copy_)
    assert Tensor.copy_.__objclass__ is Tensor
    assert tensor.copy_(marker) == ("nested", marker)
    if old_descriptor is not None:
        assert old_descriptor(tensor, marker) == ("nested", marker)
    gc.collect()
    assert all(reference() is None for reference in outer_owners)
    assert Tensor._jittor_eager_copy_owner is owner
    assert tensor.copy_(marker) == ("nested", marker)
    _bind(Tensor)
    assert Tensor._jittor_eager_copy_owner is owner
    assert tensor.copy_(marker) == ("nested", marker)


@pytest.mark.parametrize("reinstall", [False, True])
def test_copy_descriptor_failure_after_nested_publication_restores_exact_snapshot(reinstall):
    rejected_owners = []
    failure = RuntimeError("copy setter failed after nested installation")

    def nested(self, value):
        return "nested", value

    class Meta(type(jt.Var)):
        armed = False
        record_owners = False

        def __setattr__(cls, name, value):
            if name == "_jittor_eager_copy_owner" and cls.record_owners:
                rejected_owners.append(weakref.ref(value))
            super().__setattr__(name, value)
            if name == "copy_" and cls.armed:
                cls.armed = False
                super().__setattr__("copy_", nested)
                _bind(cls)
                super().__delattr__("_jittor_eager_copy_owner")
                gc.collect()
                raise failure

    class Tensor(jt.Var, metaclass=Meta):
        def copy_(self, value):
            return "initial", value

    old_descriptor = None
    if reinstall:
        _bind(Tensor)
        old_descriptor = Tensor.copy_

        def replacement(self, value):
            return "replacement", value

        Tensor.copy_ = replacement
    previous_copy = vars(Tensor)["copy_"]
    previous_owner = vars(Tensor).get("_jittor_eager_copy_owner")
    Tensor.record_owners = True
    Tensor.armed = True
    with pytest.raises(RuntimeError) as raised:
        _bind(Tensor)
    assert raised.value is failure
    assert vars(Tensor)["copy_"] is previous_copy
    if reinstall:
        assert vars(Tensor)["_jittor_eager_copy_owner"] is previous_owner
    else:
        assert "_jittor_eager_copy_owner" not in vars(Tensor)
    marker = object()
    tensor = Tensor([1.0])
    assert tensor.copy_(marker) == ("replacement" if reinstall else "initial", marker)
    if old_descriptor is not None:
        assert old_descriptor(tensor, marker) == ("initial", marker)
    # The exception traceback retains the metaclass frame, but not the owners.
    gc.collect()
    assert len(rejected_owners) == 2
    assert all(reference() is None for reference in rejected_owners)
