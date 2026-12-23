"""Family implementations are importable objects rather than install closures."""
import ast
import importlib
import inspect
import pickle
import textwrap

import numpy as np

import jittor as jt
from _helpers.child_process import run_python_child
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
    violations = {}
    for family, names in entries.items():
        module = importlib.import_module("jittor.compat.torch.installers." + family)
        for name in names:
            node = ast.parse(textwrap.dedent(inspect.getsource(getattr(module, name)))).body[0]
            nested = [child for child in ast.walk(node) if child is not node and
                      isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))]
            if nested:
                violations[family + "." + name] = [getattr(child, "name", "lambda") for child in nested]
    assert not violations, violations


def test_public_family_objects_have_real_importable_owners():
    torch = compatibility_owner(jt)
    tensor = importlib.import_module("jittor.compat.torch.installers.tensor")
    methods = importlib.import_module("jittor.compat.torch.installers.tensor.method_api")
    autograd = importlib.import_module("jittor.compat.torch.installers.tensor.autograd_api")
    data = importlib.import_module("jittor.compat.torch.installers.data")
    functional = importlib.import_module("jittor.compat.torch.installers.nn.functional")
    attention = importlib.import_module("jittor.compat.torch.installers.nn.attention")
    pairs = [(getattr(torch, name), getattr(tensor, name))
             for name in ("tensor", "as_tensor", "from_numpy", "frombuffer", "cat",
                          "stack", "no_grad", "enable_grad", "inference_mode", "FloatTensor")]
    pairs += [(torch.Var.backward, autograd._backward),
              (torch.Var.__add__, methods._tensor_add),
              (torch.Var.copy_, methods._copy_),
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
    from jittor.compat.torch.fidelity import fidelity_of
    dispatch = {getattr(tensor, name): "torch." + name
                for name in ("cat", "stack", "no_grad", "enable_grad", "inference_mode")}
    dispatch.update({
        methods._tensor_add: "torch.Tensor.__add__",
        methods._copy_: "torch.Tensor.copy_",
        functional._softmax: "torch.nn.functional.softmax",
    })
    errors = []
    for actual, expected in pairs:
        try:
            if expected in dispatch:
                api = dispatch[expected]
                record = fidelity_of(api)
                assert record.implementation is actual
                if actual is not expected:
                    assert record.python_fallback is expected
                    assert actual.__name__ == api.rsplit(".", 1)[1]
                    if api.startswith("torch.Tensor."):
                        assert inspect.ismethoddescriptor(actual)
                        assert actual.__objclass__ is torch.Tensor
                    else:
                        assert inspect.isbuiltin(actual)
                        assert actual.__module__ == api.rsplit(".", 1)[0]
            else:
                assert actual is expected
            assert "<locals>" not in actual.__qualname__
            if inspect.ismethoddescriptor(actual):
                owner = getattr(importlib.import_module("torch"), "Tensor")
            else:
                owner = importlib.import_module(actual.__module__)
            assert getattr(owner, actual.__name__) is actual
            assert pickle.loads(pickle.dumps(actual)) is actual
        except Exception as exc:
            errors.append((expected, exc))
    assert not errors, errors


def test_dispatchers_pickle_by_public_name_in_a_new_process():
    torch = compatibility_owner(jt)
    bindings = {}
    for owner, names in (
        (torch, "add cat clamp clip concat concatenate empty enable_grad inference_mode "
                "no_grad stack where zeros"),
        (torch.nn.functional, "batch_norm conv1d conv2d dropout gelu layer_norm linear "
                              "log_softmax relu rms_norm silu softmax"),
        (torch.Tensor, "__add__ __sub__ contiguous copy_ view"),
    ):
        for name in names.split():
            bindings[(owner.__name__, name)] = getattr(owner, name)
    script = """
import pickle, sys, torch
from jittor.compat.torch.fidelity import fidelity_of
owners = {o.__name__: o for o in (torch, torch.nn.functional, torch.Tensor)}
for (module, name), actual in pickle.load(sys.stdin.buffer).items():
    assert actual is getattr(owners[module], name), (module, name)
    prefix = 'torch.Tensor' if module == 'Tensor' else module
    assert fidelity_of(prefix + '.' + name).implementation is actual, (module, name)
"""
    child = run_python_child(["-c", script], input=pickle.dumps(bindings),
                             text=False, merge_stderr=True, timeout=120)
    assert child.returncode == 0, child.stdout.decode(errors="replace")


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
