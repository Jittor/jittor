"""Installer-owned state stays local while definitions have importable owners."""

import inspect
import pickle
from types import SimpleNamespace

import pytest
import jittor as jt
import torch

from jittor.compat.torch.context import InstallContext
from jittor.compat.torch.installers import compiler, core
from jittor.compat.torch.installers.nn import extra_api
from jittor.compat.torch.namespace import TorchNamespace
from jittor.compat.torch.nn_frontend import NNFrontendOwner


def _misc_context():
    var = type("LocalVar", (), {})
    owner = SimpleNamespace(float32=torch.float32, Tensor=var)
    return SimpleNamespace(jittor_module=owner, state={"Var": var},
                           registry=SimpleNamespace(module_map={}))


def test_print_options_are_local_and_rebinding_preserves_them():
    first, second = _misc_context(), _misc_context()
    core.install_misc(first)
    core.install_misc(second)
    a, b = first.jittor_module._tensor_str, second.jittor_module._tensor_str
    assert a is not b
    assert type(a.PRINT_OPTS) is type(b.PRINT_OPTS) is core._PrintOptions
    assert a.PRINT_OPTS is not b.PRINT_OPTS
    a.PRINT_OPTS.precision = 9
    original = a.PRINT_OPTS
    core.install_misc(first)
    assert first.jittor_module._tensor_str is a
    assert a.PRINT_OPTS is original
    assert a.PRINT_OPTS.precision == 9
    assert b.PRINT_OPTS.precision == 4
    assert a._tensor_str is b._tensor_str is core._tensor_str
    assert pickle.loads(pickle.dumps(a._tensor_str)) is core._tensor_str
    assert a._tensor_str([1, 2], indent=7) == str([1, 2])


def _upsample_namespace(interpolate):
    target = TorchNamespace(jt)
    context = InstallContext.for_module(target)
    owner = NNFrontendOwner(jt, torch.Tensor)
    context.state["nn_class_adapter"] = owner.adapt_class
    namespace = SimpleNamespace(Module=owner.Module,
                                functional=SimpleNamespace(interpolate=interpolate))
    extra_api._bind_upsample(namespace, context.registry)
    return namespace, context


def test_upsample_retains_each_installations_live_functional_namespace():
    calls = []

    def first(value, **kwargs):
        calls.append(("first", value, kwargs))
        return "first result"

    def second(value, **kwargs):
        calls.append(("second", value, kwargs))
        return "second result"

    a, a_context = _upsample_namespace(first)
    b, _ = _upsample_namespace(second)
    one = a.Upsample(size=(3, 4), mode="bilinear", align_corners=False,
                     recompute_scale_factor=True)
    two = b.Upsample(scale_factor=2)
    assert isinstance(one, a.Module)
    assert isinstance(two, b.Module)
    assert a.Upsample is not b.Upsample
    assert inspect.signature(a.Upsample.__init__) == inspect.signature(extra_api.Upsample.__init__)
    assert one.forward("x") == "first result"
    assert two.forward("y") == "second result"
    assert calls[0] == ("first", "x", dict(size=(3, 4), scale_factor=None,
                                           mode="bilinear", align_corners=False,
                                           recompute_scale_factor=True))
    a.functional.interpolate = second
    assert one.forward("z") == "second result"
    bound = a.Upsample
    extra_api._bind_upsample(a, a_context.registry)
    assert a.Upsample is bound
    assert b.Upsample._torch_upsample_functional is b.functional
    for kwargs in ({"dtype": torch.float64}, {"padding_mode": "zeros"}):
        with pytest.raises(TypeError):
            a.Upsample(**kwargs)


def test_installed_upsample_uses_live_functional_and_keeps_public_owner(monkeypatch):
    value = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)
    module = torch.nn.Upsample(scale_factor=2, mode="nearest")
    expected = torch.nn.functional.interpolate(value, scale_factor=2, mode="nearest")
    assert torch.equal(module(value), expected)
    assert pickle.loads(pickle.dumps(torch.nn.Upsample)) is torch.nn.Upsample
    original = torch.nn.functional.interpolate
    calls = []

    def observed(input, **kwargs):
        calls.append(kwargs)
        return original(input, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "interpolate", observed)
    assert torch.equal(module(value), expected)
    assert len(calls) == 1
    assert calls[0]["scale_factor"] == 2


@pytest.mark.parametrize("name,base", [("TracerWarning", UserWarning),
                                      ("TracingCheckError", Exception)])
def test_jit_exception_definitions_are_importable_and_preserve_behavior(name, base):
    definition = getattr(compiler, name)
    assert getattr(torch.jit, name) is definition
    assert issubclass(definition, base)
    assert "<locals>" not in definition.__qualname__
    assert pickle.loads(pickle.dumps(definition)) is definition
    error = definition("detail", 3)
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is definition
    assert restored.args == ("detail", 3)


def test_conv_transpose_wrapper_retains_each_class_delegate():
    from jittor.compat.torch.installers.nn import extras
    calls = []

    class First:
        def execute(self, value):
            calls.append(("first", self, value))
            return "first result"

    class Second:
        def execute(self, value):
            calls.append(("second", self, value))
            return "second result"

    one, two = SimpleNamespace(ConvTranspose2d=First), SimpleNamespace(ConvTranspose2d=Second)
    original_first, original_second = First.execute, Second.execute
    extras._bind_conv_transpose2d(one)
    extras._bind_conv_transpose2d(two)
    extras._bind_conv_transpose2d(one)
    assert First._torch_native_ct2d_execute is original_first
    assert Second._torch_native_ct2d_execute is original_second
    assert First.execute is Second.execute is extras._conv_transpose2d_execute
    assert pickle.loads(pickle.dumps(First.execute)) is First.execute
    first, second, value = First(), Second(), object()
    class Child(First):
        pass
    child = Child()
    with jt.flag_scope(no_grad=0):
        assert first.execute(value) == "first result"
        assert second.execute(value) == "second result"
        assert child.execute(value) == "first result"
    assert calls == [("first", first, value), ("second", second, value),
                     ("first", child, value)]


def test_layer_norm_initializer_retains_delegate_signature_and_rebinding(monkeypatch):
    from jittor.compat.torch.installers.nn import extras
    from jittor._runtime import graph_replay
    released, calls = [], []
    monkeypatch.setattr(graph_replay, "release_auto_replay", released.append)

    class First:
        def __init__(self, width=4, *, elementwise_affine=True):
            calls.append(("first", width))
            self.elementwise_affine = elementwise_affine
            self.weight = object() if elementwise_affine else None
            self.bias = object() if elementwise_affine else None

    class Second:
        def __init__(self, width=8, *, elementwise_affine=True):
            calls.append(("second", width))
            self.elementwise_affine = elementwise_affine
            self.weight = object() if elementwise_affine else None
            self.bias = object() if elementwise_affine else None

    first_init, second_init = First.__init__, Second.__init__
    one, two = SimpleNamespace(LayerNorm=First), SimpleNamespace(LayerNorm=Second)
    extras._bind_plain_layer_norm(one)
    bound = First.__init__
    extras._bind_plain_layer_norm(two)
    extras._bind_plain_layer_norm(one)
    assert First.__init__ is bound
    assert First.__init__.original is first_init
    assert Second.__init__.original is second_init
    assert inspect.signature(First.__init__) == inspect.signature(first_init)
    assert inspect.signature(Second.__init__) == inspect.signature(second_init)
    assert pickle.loads(pickle.dumps(extras._LayerNormInitializer)) is extras._LayerNormInitializer
    first = First(3, elementwise_affine=False)
    second = Second(5)
    class Child(First):
        pass
    child = Child(7, elementwise_affine=False)
    assert first.execute.__func__ is extras._plain_layer_norm_execute
    assert child.execute.__func__ is extras._plain_layer_norm_execute
    assert not hasattr(second, "execute")
    assert released == [first, child]
    assert calls == [("first", 3), ("second", 5), ("first", 7)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("affine", [False, True])
def test_layer_norm_owner_refactor_preserves_real_host_modules(dtype, affine):
    import copy
    import numpy as np
    module = torch.nn.LayerNorm(4, elementwise_affine=affine, dtype=dtype)
    value = torch.tensor([[1., 3., 5., 7.]], dtype=dtype)
    expected = torch.nn.functional.layer_norm(value, (4,), eps=module.eps)
    np.testing.assert_allclose(module(value).numpy(), expected.numpy())
    assert len(list(module.parameters())) == (2 if affine else 0)
    assert all(parameter.dtype is dtype for parameter in module.parameters())
    restored, cloned = pickle.loads(pickle.dumps(module)), copy.deepcopy(module)
    np.testing.assert_allclose(restored(value).numpy(), expected.numpy())
    np.testing.assert_allclose(cloned(value).numpy(), expected.numpy())
    for current in (module, restored, cloned):
        for parameter in current.parameters():
            parameter.requires_grad_(False)
    from jittor.compat.torch.nested import _torch_prune_leaf_registry
    _torch_prune_leaf_registry()
