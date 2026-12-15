"""Family implementations are importable objects rather than install closures."""
import ast
import gc
import importlib
import inspect
import pickle
import textwrap
import types
import weakref

import numpy as np
import pytest

import jittor as jt
from jittor.compat.torch.tensor_state import compatibility_owner


def test_family_installers_only_bind_objects():
    entries = {
        "data": ("install", "_install_torchdata_stateful_dataloader"),
        "tensor": ("install", "install_methods"),
        "tensor.methods": ("_install_tensor_methods",),
        "nn.extras": ("_install_nn_extras",),
        "nn.functional": ("_install_functional",),
        "nn.attention": ("install_attention",),
        "nn_init": ("_install_init_aliases",),
        # The cuda family was folded into one package entry point; the two
        # private halves it used to expose are gone.
        "cuda": ("install",),
        "utilities": ("install", "install_parity", "install_runtime_knobs"),
        "compiler": ("install", "install_parity"),
        "numerical": ("install", "install_parity", "install_signal"),
    }
    for family, names in entries.items():
        module = importlib.import_module("jittor.compat.torch.installers." + family)
        for name in names:
            node = ast.parse(textwrap.dedent(inspect.getsource(getattr(module, name)))).body[0]
            nested = [child for child in ast.walk(node) if child is not node and
                      isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda))]
            assert not nested, (family, name, [getattr(child, "name", "lambda") for child in nested])


def _assert_importable_and_pickleable(actual):
    assert "<locals>" not in actual.__qualname__
    assert getattr(importlib.import_module(actual.__module__), actual.__name__) is actual
    assert pickle.loads(pickle.dumps(actual)) is actual


def test_public_family_objects_have_real_importable_owners():
    torch = compatibility_owner(jt)
    tensor = importlib.import_module("jittor.compat.torch.installers.tensor")
    methods = importlib.import_module("jittor.compat.torch.installers.tensor.method_api")
    autograd = importlib.import_module("jittor.compat.torch.installers.tensor.autograd_api")
    data = importlib.import_module("jittor.compat.torch.installers.data")
    functional = importlib.import_module("jittor.compat.torch.installers.nn.functional")
    attention = importlib.import_module("jittor.compat.torch.installers.nn.attention")
    pairs = [(getattr(torch, name), getattr(tensor, name))
             for name in ("tensor", "as_tensor", "from_numpy", "frombuffer",
                          "stack", "no_grad", "enable_grad", "inference_mode", "FloatTensor")]
    pairs += [(torch.Var.backward, autograd._backward),
              (torch.utils.data.DataLoader, data._DataLoader),
              (torch.utils.data.default_collate, data._default_collate),
              (torch.nn.functional.softmax, functional._softmax),
              (torch.nn.functional.scaled_dot_product_attention, attention.scaled_dot_product_attention)]
    cuda = importlib.import_module("jittor.compat.torch.installers.cuda.api")
    utilities = importlib.import_module("jittor.compat.torch.installers.utilities")
    compiler = importlib.import_module("jittor.compat.torch.installers.compiler")
    batching = importlib.import_module("jittor.compat.torch.installers.numerical.batching")
    pairs += [(torch.cuda.Stream, cuda._Stream),
              (torch.cuda.current_stream, cuda._current_stream),
              (torch.utils._pytree.tree_map, utilities._tree_map),
              (torch.hub.load_state_dict_from_url, utilities._load_state_dict_from_url),
              (torch.func.functional_call, compiler._functional_call),
              (torch.func.grad, compiler._func_grad),
              (torch.vmap, batching.vmap)]
    for actual, expected in pairs:
        assert actual is expected
        _assert_importable_and_pickleable(actual)
    # Native eager entry points own their real public binding; their Python
    # implementations remain importable fallbacks, not forced replacements.
    _assert_importable_and_pickleable(tensor.cat)
    _assert_importable_and_pickleable(methods._tensor_add)
    _assert_importable_and_pickleable(torch.cat)
    if torch.cat is not tensor.cat:
        assert inspect.isbuiltin(torch.cat)
        assert torch.cat.__module__ == torch.__name__
        assert torch.cat.__self__ is not torch
    _assert_importable_and_pickleable(methods._copy_)
    copy_method = torch.Var.copy_
    if inspect.ismethoddescriptor(copy_method):
        assert copy_method.__objclass__ is torch.Var
        assert copy_method.__name__ == "copy_"
        assert vars(torch.Var)["copy_"] is copy_method
        assert pickle.loads(pickle.dumps(copy_method)) is copy_method
    else:
        assert copy_method is methods._copy_
        _assert_importable_and_pickleable(copy_method)
    addition = torch.Var.__add__
    if inspect.ismethoddescriptor(addition):
        assert addition.__objclass__ is torch.Var
        assert addition.__name__ == "__add__"
        assert pickle.loads(pickle.dumps(addition)) is addition
    else:
        assert addition is methods._tensor_add


def test_imported_apis_preserve_training_shapes_and_data_values():
    torch = compatibility_owner(jt)
    tensor = importlib.import_module("jittor.compat.torch.installers.tensor")
    data = importlib.import_module("jittor.compat.torch.installers.data")
    init = importlib.import_module("jittor.compat.torch.installers.nn_init")
    value = tensor.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    loss = (value * value).sum(dim=(0, 1))
    loss.backward()
    np.testing.assert_allclose(value.grad.numpy(), [[2., 4.], [6., 8.]])
    np.testing.assert_array_equal(value.transpose(0, 1).reshape(4).numpy(), [1., 3., 2., 4.])
    assert value.new_zeros((1, 2)).dtype == value.dtype
    init.uniform_(value, low=1., high=1.)
    assert value.requires_grad
    np.testing.assert_array_equal(value.numpy(), np.ones((2, 2)))
    loaded = next(iter(data._DataLoader([2**40, 2**40 + 1], batch_size=2)))
    assert loaded.dtype is torch.int64
    np.testing.assert_array_equal(loaded.numpy(), [2**40, 2**40 + 1])
    model = torch.nn.Linear(2, 1)
    result = model(tensor.tensor([[1., 2.]]))
    result.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    value.requires_grad_(False)
    from jittor.compat.torch.nested import _torch_prune_leaf_registry
    _torch_prune_leaf_registry()
    assert not ({"_torch_leaf_params", "_torch_retained", "_torch_tensor_state",
                 "_current_optimizer", "_active_optimizers",
                 "_transform_getitem_to_index_depth", "_torch_shim_runtime_state"}
                & vars(jt).keys())


def test_fidelity_table_reports_the_actual_final_binding():
    from jittor.compat.torch.fidelity import fidelity_of, fidelity_table
    torch = compatibility_owner(jt)
    for name, implementation in (("torch.tensor", torch.tensor),
                                 ("torch.Tensor.backward", torch.Var.backward),
                                 ("torch.nn.init.uniform_", torch.nn.init.uniform_),
                                 ("torch.utils.data.DataLoader", torch.utils.data.DataLoader)):
        record = fidelity_of(name)
        assert record.implementation is implementation
        assert record.detail
    table = fidelity_table("torch.Tensor.")
    assert "| torch.Tensor.backward |" in table
    assert "autograd_api._backward" in table
    assert "| torch.tensor |" not in table


def test_module_templates_keep_frontend_parameters_and_functional_values(monkeypatch):
    monkeypatch.setenv("JT_BUILD_USE_MKL", "0")
    torch = compatibility_owner(jt)
    layer = torch.nn.TransformerEncoderLayer(4, 2, dim_feedforward=8, dropout=0.0)
    assert isinstance(layer, torch.nn.Module)
    value = torch.tensor(np.arange(24, dtype=np.float32).reshape(3, 2, 4) / 24)
    result = layer(value)
    assert tuple(result.shape) == (3, 2, 4)
    assert np.isfinite(result.numpy()).all()
    assert list(layer.parameters())
    criterion = torch.nn.HuberLoss()
    loss = criterion(torch.tensor([1., 2.]), torch.tensor([0., 0.]))
    np.testing.assert_allclose(loss.numpy(), 1.0)
    wrapped = torch.nn.DataParallel(torch.nn.Identity())
    np.testing.assert_array_equal(wrapped(value).numpy(), value.numpy())
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    from jittor.compat.torch.nested import _torch_prune_leaf_registry
    _torch_prune_leaf_registry()



def _native_cat_binding(fallback):
    from jittor.compat.torch.amp import _autocast_state
    from jittor.compat.torch.installers.tensor.method_api import _BINARY_APIS, _FAST_BINARY_OPERATORS
    torch = compatibility_owner(jt)
    return jt.core._compat_eager_arithmetic(
        torch.Var, tuple(_BINARY_APIS[name] for name in _FAST_BINARY_OPERATORS[:6]),
        _autocast_state.order, fallback, torch.__name__)


def test_native_cat_aliases_roundtrip_through_the_public_namespace():
    torch = compatibility_owner(jt)
    assert torch.cat is torch.concat is torch.concatenate
    for value in (torch.cat, torch.concat, torch.concatenate):
        assert pickle.loads(pickle.dumps(value)) is torch.cat
    first = torch.tensor([[1., 2.]])
    second = torch.tensor([[3., 4.]])
    np.testing.assert_array_equal(torch.cat((first, second), dim=0).numpy(), [[1., 2.], [3., 4.]])


def test_native_cat_keeps_old_bindings_and_unpublished_functions_isolated():
    if not inspect.isbuiltin(compatibility_owner(jt).cat):
        pytest.skip("native eager binding requires Python 3.9+")
    calls = []

    def first(value):
        calls.append(("first", value))
        return "first result"

    def second(value):
        calls.append(("second", value))
        return "second result"

    one = _native_cat_binding(first)
    two = _native_cat_binding(second)
    assert one.__self__ is not two.__self__
    assert isinstance(one.__self__, types.ModuleType)
    # Python attributes cannot replace the private C-owned immutable state.
    one.__self__._state = None
    two.__self__._state = "unrelated Python attribute"
    marker = object()
    assert two(marker) == "second result"
    assert one(marker) == "first result"
    assert calls == [("second", marker), ("first", marker)]
    # These two private bindings have never replaced published torch.cat.
    # Do not silently restore a different installation/function when pickled.
    for value in (one, two):
        with pytest.raises(pickle.PicklingError):
            pickle.dumps(value)
    owner = weakref.ref(one.__self__)
    del one
    gc.collect()
    assert owner() is None


def test_native_cat_retains_state_across_reentrant_callback_and_gc():
    if not inspect.isbuiltin(compatibility_owner(jt).cat):
        pytest.skip("native eager binding requires Python 3.9+")
    owners = []

    def callback(value):
        owners[0].__dict__.clear()
        gc.collect()
        return value

    function = _native_cat_binding(callback)
    owners.append(function.__self__)
    marker = object()
    assert function(marker) is marker
    assert function(marker) is marker
    owner = weakref.ref(function.__self__)
    del function
    owners.clear()
    gc.collect()
    assert owner() is None


def test_native_cat_invalid_binding_is_rejected_before_mutating_public_state():
    torch = compatibility_owner(jt)
    if not inspect.isbuiltin(torch.cat):
        pytest.skip("native eager binding requires Python 3.9+")
    from jittor.compat.torch.amp import _autocast_state
    from jittor.compat.torch.installers.tensor.method_api import _BINARY_APIS, _FAST_BINARY_OPERATORS
    operators = tuple(_BINARY_APIS[name] for name in _FAST_BINARY_OPERATORS[:6])
    arguments = (torch.Var, operators, _autocast_state.order, torch.cat, torch.__name__)
    invalid = [(0, object), (1, ()), (1, (None,) + operators[1:]),
               (2, None), (3, None), (4, None), (4, "")]
    published = torch.cat
    addition = torch.Var.__add__
    for index, value in invalid:
        current = list(arguments)
        current[index] = value
        with pytest.raises(RuntimeError, match="invalid eager arithmetic binding"):
            jt.core._compat_eager_arithmetic(*current)
        assert torch.cat is published
        assert torch.Var.__add__ is addition
    assert pickle.loads(pickle.dumps(published)) is published



def test_native_cat_gc_collects_its_private_state_cycle():
    if not inspect.isbuiltin(compatibility_owner(jt).cat):
        pytest.skip("native eager binding requires Python 3.9+")

    def make_cycle():
        owners = []

        def callback(value):
            return owners[0], value

        function = _native_cat_binding(callback)
        owners.append(function.__self__)
        return weakref.ref(function.__self__)

    owner = make_cycle()
    gc.collect()
    assert owner() is None



def test_native_cat_rebinding_does_not_serialize_an_obsolete_public_function(monkeypatch):
    torch = compatibility_owner(jt)
    if not inspect.isbuiltin(torch.cat):
        pytest.skip("native eager binding requires Python 3.9+")
    from jittor.compat.torch.installers.tensor import cat
    previous = torch.cat
    replacement = _native_cat_binding(cat)
    with monkeypatch.context() as scope:
        scope.setattr(torch, "cat", replacement)
        assert pickle.loads(pickle.dumps(replacement)) is replacement
        with pytest.raises(pickle.PicklingError):
            pickle.dumps(previous)
        one = torch.tensor([1., 2.])
        two = torch.tensor([3., 4.])
        np.testing.assert_array_equal(previous((one, two)).numpy(), [1., 2., 3., 4.])
    assert torch.cat is previous
    assert pickle.loads(pickle.dumps(previous)) is previous
