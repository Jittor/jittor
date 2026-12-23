"""Independent namespace publication and native mathematical delegation."""
import importlib
import pickle

import numpy as np
import pytest
import jittor as jt

from _helpers.common import get_all_device_types
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.compat.torch.context import get_install_context
from jittor.compat.torch.tensor_state import compatibility_owner


@pytest.fixture
def frontend():
    target = compatibility_owner(jt)
    if target is jt:
        pytest.skip("independent frontend contract")
    return target


def test_completed_namespace_does_not_inherit_backend_attributes(frontend, monkeypatch):
    assert frontend._sealed
    for name in ("flags", "core", "runtime", "config", "clean_graph", "op_compiler"):
        assert not hasattr(frontend, name)
        assert name not in dir(frontend)
    marker = object()
    monkeypatch.setattr(jt, "native_only_new_attribute", marker, raising=False)
    assert not hasattr(frontend, "native_only_new_attribute")
    monkeypatch.setattr(frontend, "native_only_new_attribute", "local", raising=False)
    assert jt.native_only_new_attribute is marker


def test_native_operations_have_stable_objects_and_frontend_results(frontend):
    owner = importlib.import_module("jittor.compat.torch.native_api")
    from jittor.compat.torch.fidelity import fidelity_of
    for name in ("sin", "cos", "matmul"):
        function = getattr(frontend, name)
        assert function is getattr(owner, name)
        assert pickle.loads(pickle.dumps(function)) is function
        assert fidelity_of("torch." + name).implementation is function
    value = frontend.tensor([0., 1.], requires_grad=True)
    result = frontend.sin(value)
    assert type(result) is frontend.Tensor
    result.sum().backward()
    np.testing.assert_allclose(value.grad.numpy(), np.cos([0., 1.]), rtol=1e-6)
    assert type(jt.array([1.])) is jt.Var


def test_exp_keeps_its_explicit_dtype_adapter_when_native_apis_are_installed(frontend):
    from jittor.compat.torch import native_api
    from jittor.compat.torch.fidelity import fidelity_of
    from jittor.compat.torch.installers.numerical.elementwise import exp

    # exp has a dedicated half/BF16 result-dtype adapter. Native delegates
    # fill missing APIs and must preserve that existing implementation.
    assert frontend.exp is exp
    native_api.install(get_install_context(jt))
    assert frontend.exp is exp
    assert fidelity_of('torch.exp').implementation is exp
    assert pickle.loads(pickle.dumps(exp)) is exp


def test_rebinding_keeps_fast_paths_and_their_python_fallbacks(frontend, monkeypatch):
    from jittor.compat.torch.native_api import install

    tensor = frontend.Tensor
    functional = frontend.nn.functional
    owners = (
        (tensor, ("view", "reshape", "transpose", "permute", "unsqueeze",
                  "squeeze", "contiguous", "__matmul__")),
        (frontend, ("where", "stack", "clamp", "no_grad")),
        (frontend.nn.Module, ("__call__",)),
        (functional, ("linear", "softmax", "silu")),
    )
    before = [(owner, name, getattr(owner, name)) for owner, names in owners for name in names]
    context = get_install_context(jt)
    for _ in range(2):
        install(context)
        # A scalar fill takes the where fallback. Wrapping the fast path
        # around its own descriptor here would recurse until stack overflow.
        assert frontend.fill(frontend.tensor(3.), 4.).item() == 4.
        assert all(getattr(owner, name) is fn for owner, name, fn in before)

    def override(*args, **kwargs):
        return 42

    monkeypatch.setattr(functional, "linear", override)
    install(context)
    assert functional.linear is override


def test_native_module_facades_do_not_publish_imported_modules(frontend, monkeypatch):
    assert frontend.fft is not jt.fft
    assert frontend.linalg is not jt.linalg
    assert not hasattr(frontend.fft, "jt")
    for name in ("decompositions", "solving", "norms"):
        assert not hasattr(frontend.linalg, name)
    marker = object()
    monkeypatch.setattr(frontend.fft, "local_setting", marker, raising=False)
    assert not hasattr(jt.fft, "local_setting")
    assert type(frontend.fft.fftfreq(4)) is frontend.Tensor
    assert frontend.jit.ScriptModule is frontend.nn.Module
    assert frontend.jit.ScriptModule is not jt.Module


def test_native_rebinding_preserves_delegates_and_explicit_overrides(frontend, monkeypatch):
    from jittor.compat.torch.native_api import install
    context = get_install_context(jt)
    before = dict(context.state["native_torch_operations"])
    original = frontend.sin
    def sentinel(value):
        return value
    monkeypatch.setattr(frontend.linalg, "svd", sentinel)
    install(context)
    assert frontend.sin is original
    assert frontend.linalg.svd is sentinel
    assert all(context.state["native_torch_operations"][name] is value
               for name, value in before.items())
    np.testing.assert_allclose(frontend.sin(frontend.tensor([0.])).numpy(), [0.])


@pytest.mark.parametrize("device", get_all_device_types())
def test_native_rebinding_preserves_tensor_view_fallbacks(frontend, device):
    from jittor.compat.torch.native_api import install

    context = get_install_context(jt)
    methods = ("view", "reshape", "transpose", "permute", "unsqueeze", "squeeze", "contiguous")
    original = {name: getattr(frontend.Tensor, name) for name in methods}
    install(context)
    with forbid_backend_fallbacks():
        x = frontend.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
        # Flattening a transpose needs the non-contiguous reshape fallback.
        y = x.transpose(0, 1).reshape(4)
        (y * y).sum().backward()
        np.testing.assert_array_equal(y.numpy(), [1., 3., 2., 4.])
        np.testing.assert_array_equal(x.grad.numpy(), [[2., 4.], [6., 8.]])
        assert y.location() == ("cpu" if device == "cpu" else "device")
    for name, method in original.items():
        assert getattr(frontend.Tensor, name) is method


def test_vmap_owner_is_stable_and_uses_context_local_scope(frontend):
    owner = importlib.import_module("jittor.compat.torch.installers.numerical.batching")
    assert frontend.vmap is owner.vmap
    value = frontend.tensor([[1., 2.], [3., 4.]])
    result = frontend.vmap(lambda item: item * 2)(value)
    np.testing.assert_array_equal(result.numpy(), [[2., 4.], [6., 8.]])


def test_vmap_preserves_real_singleton_dimensions_and_scalar_rank(frontend):
    values = np.arange(6, dtype=np.float32).reshape(3, 2, 1)
    tensor = frontend.tensor(values)
    result = frontend.vmap(lambda item: item)(tensor)
    assert tuple(result.shape) == values.shape
    np.testing.assert_array_equal(result.numpy(), values)
    scalars = frontend.vmap(lambda item: item.sum())(tensor)
    assert tuple(scalars.shape) == (3,)
    np.testing.assert_array_equal(scalars.numpy(), values.sum(axis=(1, 2)))


def test_manifest_describes_final_bindings_without_changing_native_functions(frontend):
    from jittor.compat.torch.api_manifest import API_PATHS, UNIMPLEMENTED_PATHS, resolve
    from jittor.compat.torch.fidelity import fidelity_of, register_fidelity, Fidelity
    for namespace, names in [*API_PATHS.items(), *UNIMPLEMENTED_PATHS.items()]:
        owner = resolve(frontend, namespace)
        assert owner is not None, namespace
        for name in names:
            assert hasattr(owner, name), namespace + "." + name
            implementation = getattr(owner, name, None)
            if isinstance(implementation, property):
                implementation = implementation.fget
            if callable(implementation):
                assert fidelity_of(namespace + "." + name).implementation is implementation
    source = jt.nn.functional.linear
    before = vars(source).copy()
    from jittor.compat.transaction import runtime_hook, release_runtime_hooks
    with runtime_hook("test-native-fidelity"):
        register_fidelity("torch.test_native_metadata", source, Fidelity.APPROXIMATE, "test")
        assert vars(source) == before
    release_runtime_hooks("test-native-fidelity")
