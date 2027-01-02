"""Regression tests for torch.Tensor.* public method_descriptor metadata and __torch_function__ identity."""

import inspect
import pytest
import torch


REPRESENTATIVE_METHODS = (
    ("sigmoid", True),
    ("tanh", True),
    ("relu", False),
    ("exp", True),
    ("neg", True),
    ("abs", True),
    ("sum", True),
    ("numel", True),
    ("is_floating_point", True),
)

EXTRA_METHODS = (
    "cos", "sin", "sqrt", "floor", "ceil", "reshape", "transpose", "view", "clone",
)


def _assert_method_descriptor_meta(obj, name, expect_doc=None):
    assert type(obj).__name__ == "method_descriptor", f"{name}: type={type(obj).__name__}"
    assert inspect.ismethoddescriptor(obj), f"{name}: not a method descriptor"
    assert inspect.isroutine(obj), f"{name}: not a routine"
    assert not inspect.isfunction(obj), f"{name}: should not be a Python function"
    assert getattr(obj, "__module__", "<absent>") == "<absent>", f"{name}: __module__={getattr(obj, '__module__', None)!r}"
    assert not hasattr(obj, "__module__"), f"{name}: __module__ should be absent"
    assert obj.__name__ == name
    assert obj.__qualname__ == f"TensorBase.{name}"
    assert obj.__objclass__ is torch._C.TensorBase
    assert repr(obj.__objclass__) == "<class 'torch._C.TensorBase'>"
    assert not hasattr(obj, "__wrapped__"), f"{name}: should not expose __wrapped__"
    assert inspect.unwrap(obj) is obj
    assert repr(obj) == f"<method '{name}' of 'torch._C.TensorBase' objects>"
    if expect_doc is not None:
        assert bool(getattr(obj, "__doc__", None)) is expect_doc, f"{name}: doc={getattr(obj, '__doc__', None)!r}"


@pytest.mark.parametrize("name,expect_doc", REPRESENTATIVE_METHODS)
def test_tensor_public_method_descriptor_metadata(name, expect_doc):
    desc = getattr(torch.Tensor, name)
    _assert_method_descriptor_meta(desc, name, expect_doc=expect_doc)
    assert issubclass(torch.Tensor, torch._C.TensorBase)
    assert isinstance(torch.zeros((2, 3)), torch._C.TensorBase)


@pytest.mark.parametrize("name", EXTRA_METHODS)
def test_tensor_additional_methods_are_clean_method_descriptors(name):
    desc = getattr(torch.Tensor, name)
    _assert_method_descriptor_meta(desc, name)


@pytest.mark.parametrize("name,expect_doc", REPRESENTATIVE_METHODS)
def test_tensor_method_descriptor_bound_and_unbound_torch_function_dispatch(name, expect_doc):
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    desc = getattr(torch.Tensor, name)
    plain = torch.zeros((2, 3), dtype=torch.float32)

    # Plain tensor unbound call and descriptor __get__ binding
    plain_ref = getattr(plain, name)()
    plain_unbound = desc(plain)
    plain_bound = desc.__get__(plain, torch.Tensor)()
    if isinstance(plain_ref, torch.Tensor):
        torch.testing.assert_close(plain_unbound, plain_ref)
        torch.testing.assert_close(plain_bound, plain_ref)
    else:
        assert plain_unbound == plain_ref
        assert plain_bound == plain_ref

    # Subclass instance method call: sub.<name>()
    sub = plain.as_subclass(Rec)
    events.clear()
    out_meth = getattr(sub, name)()
    ev_meth = list(events)
    assert len(ev_meth) == 1
    assert ev_meth[0][0] is desc
    assert ev_meth[0][1] == (Rec,)
    _assert_method_descriptor_meta(ev_meth[0][0], name, expect_doc=expect_doc)
    if isinstance(plain_ref, torch.Tensor):
        assert type(out_meth) is Rec
    else:
        assert out_meth == plain_ref

    # Subclass unbound class descriptor call: torch.Tensor.<name>(sub)
    events.clear()
    out_unbound = desc(sub)
    ev_unbound = list(events)
    assert len(ev_unbound) == 1
    assert ev_unbound[0][0] is desc
    assert ev_unbound[0][1] == (Rec,)
    _assert_method_descriptor_meta(ev_unbound[0][0], name, expect_doc=expect_doc)
    if isinstance(plain_ref, torch.Tensor):
        assert type(out_unbound) is Rec
    else:
        assert out_unbound == plain_ref

    # Descriptor __get__(None, cls) returns descriptor itself
    assert desc.__get__(None, torch.Tensor) is desc


def test_method_descriptor_type_module_is_builtins():
    desc = torch.Tensor.sigmoid
    assert type(desc).__module__ == "builtins"
    assert getattr(desc, "__module__", type(desc).__module__) == "builtins"


def test_tensor_python_methods_preserve_signature_and_function_kind():
    for name in ("backward", "register_hook", "share_memory_", "norm", "split"):
        fn = getattr(torch.Tensor, name)
        assert inspect.isfunction(fn), f"{name}: expected Python function, got {type(fn).__name__}"

    sig = inspect.signature(torch.Tensor.backward)
    assert sig.parameters["retain_graph"].default is None
    assert sig.parameters["create_graph"].default is False

    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    sub = torch.tensor([3.0, 4.0]).as_subclass(Rec)
    events.clear()
    out_m = sub.norm()
    assert len(events) == 1
    assert events[0][0] is torch.Tensor.norm
    assert events[0][1] == (Rec,)
    assert type(out_m) is Rec

    events.clear()
    out_u = torch.Tensor.norm(sub)
    assert len(events) == 1
    assert events[0][0] is torch.Tensor.norm
    assert events[0][1] == (Rec,)
    assert type(out_u) is Rec


def test_tensor_base_direct_subclass_checks():
    try:
        class DirectSub(torch._C.TensorBase):
            pass
    except RuntimeError as exc:
        if "Cannot subclass _TensorBase directly" in str(exc):
            pytest.skip("Native PyTorch forbids direct _TensorBase subclassing")
        raise

    assert issubclass(DirectSub, torch._C.TensorBase)
    assert isinstance(DirectSub(), torch._C.TensorBase)
    assert not issubclass(int, torch._C.TensorBase)
    assert not isinstance(123, torch._C.TensorBase)
