"""Public identity, serialization and lifetime of fast Torch callables."""
import importlib
import inspect
import pickle

import jittor as jt
from jittor.compat.torch.tensor_state import compatibility_owner


def test_published_fast_functions_round_trip_through_public_modules():
    torch = compatibility_owner(jt)
    for namespace, names in (
        (torch, "cat stack add clamp where no_grad enable_grad inference_mode unbind empty zeros zeros_like"),
        (torch.nn.functional,
         "linear dropout relu silu gelu softmax log_softmax rms_norm layer_norm conv1d conv2d embedding"),
    ):
        for name in names.split():
            fn = getattr(namespace, name)
            assert inspect.isbuiltin(fn), (namespace, name)
            assert fn.__name__ == fn.__qualname__ == name
            assert importlib.import_module(fn.__module__) is namespace
            for protocol in (2, pickle.HIGHEST_PROTOCOL):
                assert pickle.loads(pickle.dumps(fn, protocol)) is fn
    assert torch.cat is torch.concat is torch.concatenate
    assert torch.clamp is torch.clip
    assert torch.autograd.no_grad is torch.no_grad


def test_fast_fidelity_records_follow_the_final_binding():
    from jittor.compat.torch.fidelity import fidelity_of

    torch = compatibility_owner(jt)
    for name in ("no_grad", "enable_grad", "inference_mode", "where", "cat", "stack", "unbind"):
        record = fidelity_of("torch." + name)
        assert record.implementation is getattr(torch, name)
        assert record.detail


def test_private_callable_state_does_not_retain_a_fallback_cycle():
    import gc
    import weakref

    torch = compatibility_owner(jt)

    def build():
        def fallback(*args, **kwargs):
            return fast
        fast = jt.core._make_fast_unbind(fallback, torch.Tensor, None)
        assert fast is not torch.unbind
        return weakref.ref(fast), weakref.ref(fallback)

    refs = build()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_fast_tensor_descriptors_and_python_fallbacks():
    torch = compatibility_owner(jt)
    methods = importlib.import_module("jittor.compat.torch.installers.tensor.method_api")
    tensor = importlib.import_module("jittor.compat.torch.installers.tensor")
    functional = importlib.import_module("jittor.compat.torch.installers.nn.functional")
    for name in ("__add__", "copy_"):
        descriptor = getattr(torch.Var, name)
        assert inspect.ismethoddescriptor(descriptor)
        assert descriptor.__objclass__ is torch.Var
        assert descriptor.__name__ == name
        assert pickle.loads(pickle.dumps(descriptor)) is descriptor

    for fallback in (methods._tensor_add, methods._copy_, tensor.cat, tensor.stack,
                     tensor.no_grad, tensor.enable_grad, tensor.inference_mode,
                     functional._softmax):
        owner = importlib.import_module(fallback.__module__)
        assert getattr(owner, fallback.__name__) is fallback
        assert pickle.loads(pickle.dumps(fallback)) is fallback


def test_reinstall_keeps_public_where_and_subclass_dispatch():
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.fidelity import fidelity_of
    from jittor.compat.torch.installers import core

    torch = compatibility_owner(jt)
    published = {name: getattr(torch, name) for name in core._MISC_BINDINGS}
    assert core._MISC_BINDINGS["where"] is published["where"]
    assert pickle.loads(pickle.dumps(core.where)) is core.where
    assert core.where.__module__ == core.__name__
    assert published["where"].__module__ == "torch"
    dtype, random = torch.get_default_dtype(), torch.random
    try:
        torch.set_default_dtype(torch.float64)
        core.install_misc(get_install_context(jt))
        assert torch.random is random
        assert torch.get_default_dtype() is torch.float64
    finally:
        torch.set_default_dtype(dtype)
    for name, implementation in published.items():
        assert getattr(torch, name) is implementation
        assert fidelity_of("torch." + name).implementation is implementation

    calls = []

    class Tracking(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            return "intercepted"

    x = torch.ones(2)
    assert torch.where(x > 0, x.as_subclass(Tracking), x) == "intercepted"
    assert torch.where(x > 0, input=x.as_subclass(Tracking), other=x) == "intercepted"
    assert calls == [published["where"], published["where"]]


def test_fast_tensor_fidelity_uses_public_unbound_methods():
    from jittor.compat.torch.fidelity import fidelity_of

    torch = compatibility_owner(jt)
    for name in ("copy_", "view", "add_", "contiguous"):
        raw = vars(torch.Tensor)[name]
        public = getattr(torch.Tensor, name)
        assert inspect.ismethoddescriptor(raw)
        assert fidelity_of("torch.Tensor." + name).implementation is public
        if name == "copy_":
            assert public is raw
        else:
            assert public.__wrapped__ is raw


def test_fast_copy_dispatches_once_with_the_public_descriptor():
    torch = compatibility_owner(jt)
    calls = []
    intercepted = object()

    class Tracking(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((func, types, args, kwargs))
            if func is torch.Tensor.copy_ and type(args[0]) is not cls:
                return intercepted
            return super().__torch_function__(func, types, args, kwargs)

    src = torch.ones(2)
    dst = torch.zeros(2).as_subclass(Tracking)
    copy = torch.Tensor.copy_
    assert copy(dst, src, non_blocking=False) is dst
    assert dst.copy_(src) is dst
    assert copy(src, dst, True) is intercepted
    assert src.copy_(dst) is intercepted
    assert calls == [
        (copy, (Tracking,), (dst, src), {"non_blocking": False}),
        (copy, (Tracking,), (dst, src), {}),
        (copy, (Tracking,), (src, dst, True), {}),
        (copy, (Tracking,), (src, dst), {}),
    ]
    assert dst.tolist() == [1.0, 1.0]


def test_fast_copy_cannot_mutate_an_inference_tensor_outside_inference_mode():
    import pytest

    torch = compatibility_owner(jt)
    with torch.inference_mode():
        dst = torch.zeros(2)
    with torch.no_grad(), pytest.raises(RuntimeError, match="Inplace update to inference tensor"):
        torch.Tensor.copy_(dst, torch.ones(2))
    assert dst.tolist() == [0.0, 0.0]
