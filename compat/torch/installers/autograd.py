"""Publish stable autograd owners; mutable delegates belong to the context."""
from .. import autograd as api
from ..context import get_install_context
from ..fidelity import Fidelity, register_api_bindings
from ...diagnostics import EXPECTED, swallowed
from .tensor.autograd_api import _get_grad_fn_or_grad_acc


def _is_checkpoint_valid():
    return True


def _install_autograd(g, registry=None):
    ctx = get_install_context(g)
    registry = registry or ctx.registry
    autograd = registry.ensure("torch.autograd")
    autograd.Function = g.Function
    autograd._is_checkpoint_valid = _is_checkpoint_valid
    autograd.Variable = g.Tensor
    g.Tensor._execution_engine = api._Engine()
    for name in ("grad", "backward", "gradcheck", "gradgradcheck", "GradcheckError",
                 "set_detect_anomaly", "detect_anomaly"):
        setattr(autograd, name, getattr(api, name))
    for name in ("is_anomaly_enabled", "is_anomaly_check_nan_enabled", "set_anomaly_enabled"):
        setattr(g, name, getattr(api, name))
    g.autograd = autograd
    autograd.__path__ = getattr(autograd, "__path__", [])
    from .core import set_grad_enabled
    grad_mode = registry.ensure("torch.autograd.grad_mode")
    grad_mode.__all__ = ["no_grad", "enable_grad", "set_grad_enabled", "inference_mode"]
    for cls in (g.no_grad, g.enable_grad, set_grad_enabled, g.inference_mode):
        setattr(grad_mode, cls.__name__, cls)
        setattr(autograd, cls.__name__, cls)
    autograd.grad_mode = grad_mode
    from .. import _autograd_functional as torch_functional
    functional = registry.ensure("torch.autograd.functional")
    functional.__all__ = list(torch_functional.__all__)
    for name in torch_functional.__all__:
        setattr(functional, name, getattr(torch_functional, name))
    functional.torch = g
    registry.module_map["torch.autograd.functional"] = functional
    autograd.functional = functional
    profiler = registry.ensure("torch.autograd.profiler")
    for name in ("EventList", "profile", "record_function", "emit_nvtx",
                 "kineto_available", "_is_profiler_enabled"):
        setattr(profiler, name, getattr(api, name))
    autograd.profiler = profiler
    register_api_bindings(autograd, "torch.autograd", ("grad", "backward", "Function"),
                          Fidelity.APPROXIMATE,
                          "Native Var/Op graph; backward uses existing leaf accumulation and "
                          "grad uses native optional gradients. Batched gradients and advanced "
                          "engine options retain the existing compatibility limitations.")
    register_api_bindings(autograd, "torch.autograd",
                          ("gradcheck", "gradgradcheck", "GradcheckError"),
                          Fidelity.APPROXIMATE,
                          "Real floating-point and complex inputs with central finite differences "
                          "and Wirtinger analytic Jacobians from torch.autograd.grad; dense masked "
                          "checks; GradcheckError mismatches. Forward-mode AD and batched gradients "
                          "raise NotImplementedError.")
    register_api_bindings(autograd, "torch.autograd", ("set_detect_anomaly", "detect_anomaly"),
                          Fidelity.APPROXIMATE,
                          "Context manager and toggle tracking anomaly detection state and "
                          "raising RuntimeError when backward nodes or custom Functions produce NaN.")
    register_api_bindings(g, "torch",
                          ("is_anomaly_enabled", "is_anomaly_check_nan_enabled", "set_anomaly_enabled"),
                          Fidelity.APPROXIMATE,
                          "Query and update autograd anomaly detection enabled and check_nan state.")
    register_api_bindings(profiler, "torch.autograd.profiler",
                          ("EventList", "profile", "record_function",
                           "kineto_available", "_is_profiler_enabled"),
                          Fidelity.APPROXIMATE,
                          "Backed by jittor.profiling: one event per launched jittor operator with "
                          "executor host time and CUPTI device time; no kineto.")
    register_api_bindings(profiler, "torch.autograd.profiler", ("emit_nvtx",),
                          Fidelity.UNIMPLEMENTED, "Placeholder scope; no NVTX ranges are emitted.")


def install(ctx):
    g = ctx.jittor_module
    ctx.state.setdefault("autograd_api", {
        "native_function_call": ctx.native_backend.Function.__call__,
    })
    g.Function = api.Function
    _install_autograd(g, ctx.registry)


def _install_tensordict_compat():
    try:
        from tensordict.base import TensorDictBase
        from tensordict._lazy import LazyStackedTensorDict
    except EXPECTED as exc:
        swallowed("torch/installers/autograd.py tensordict import", exc)
        return
    if getattr(TensorDictBase, "_jittor_index_compat", False):
        return
    state = api._state()
    state["tensordict_getitem"] = TensorDictBase.__getitem__
    state["lazy_tensordict_getitem"] = LazyStackedTensorDict.__getitem__
    TensorDictBase.__getitem__ = api._tensordict_getitem
    TensorDictBase.__getitems__ = api._tensordict_getitem
    LazyStackedTensorDict.__getitem__ = api._lazy_tensordict_getitem
    TensorDictBase._jittor_index_compat = True


def install_tensordict(ctx):
    _install_tensordict_compat()


def install_parity(ctx):
    autograd = ctx.jittor_module.autograd
    function = ctx.registry.ensure("torch.autograd.function")
    function.Function = autograd.Function
    function.FunctionCtx = api.FunctionCtx
    function.once_differentiable = api.once_differentiable
    autograd.function = function
    autograd.once_differentiable = api.once_differentiable
    graph = ctx.registry.ensure("torch.autograd.graph")
    for name in ("saved_tensors_hooks", "save_on_cpu", "disable_saved_tensors_hooks", "Node"):
        setattr(graph, name, getattr(api, name))
    graph._get_grad_fn_or_grad_acc = _get_grad_fn_or_grad_acc
    autograd.graph = graph
    variable = ctx.registry.ensure("torch.autograd.variable")
    variable.Variable = ctx.jittor_module.Tensor
    autograd.variable = variable
    register_api_bindings(function, "torch.autograd.function", ("FunctionCtx",),
                          Fidelity.APPROXIMATE, "Saved tensor metadata shares native Function context semantics.")
    register_api_bindings(function, "torch.autograd.function", ("once_differentiable",),
                          Fidelity.UNIMPLEMENTED, "Annotation-only decorator; does not prohibit higher derivatives.")
    register_api_bindings(graph, "torch.autograd.graph",
                          ("saved_tensors_hooks", "save_on_cpu", "disable_saved_tensors_hooks", "Node"),
                          Fidelity.APPROXIMATE,
                          "Thread-local saved-tensor pack/unpack hooks and CPU offload over native "
                          "Op and custom Function backward edges, plus Node DAG and hook surface.")
    register_api_bindings(graph, "torch.autograd.graph", ("_get_grad_fn_or_grad_acc",),
                          Fidelity.APPROXIMATE,
                          "Leaf tensors answer a cached AccumulateGrad; non-leaves answer the native "
                          "producer identity .grad_fn reports. No worker graph nodes or engine state.")
    register_api_bindings(variable, "torch.autograd.variable", ("Variable",),
                          Fidelity.APPROXIMATE,
                          "Tensor alias with graph-task final callbacks after native gradients "
                          "are accumulated; no PyTorch worker-engine internals.")
