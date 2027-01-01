"""Stable compiler/transform facades and explicit installation bindings."""

import collections as _collections
import contextlib as _contextlib
import contextvars as _contextvars
import functools as _functools
import sys as _sys
import threading as _threading
import types as _types2
import warnings as _warnings
import weakref as _weakref

import jittor as jt

from ...diagnostics import swallowed
from ...permissive import install_permissive_package
from ...transaction import active_transaction
from ..fidelity import Fidelity, register_api_bindings, register_fidelity
from ..jit_overloads import _get_overloaded_methods, _overload_method as _api_jit_overload_method
from ..library import _CustomOpDef
from ..library import infer_schema as _api_library_infer_schema
from ..library import install_torch_library
from ..quantization_fusion import bind_activation_fusion
from ..quantization_decomposed import install_quantized_decomposed
from ..quantization import (
    MinMaxObserver,
    PerChannelMinMaxObserver,
    QSCHEMES,
    bind_quantization_protocols,
    qscheme,
)
from .._compile_replay import CompiledStep, compiled_call, compiling, disabled_scope, python_state
from ..context import get_install_context
from ..context import TransformGetItemToIndex as _TransformGetItemToIndex
from ..fx import (
    Argument, Attribute, CodeGen, Graph, GraphAppendingTracer, GraphModule, Node,
    ParameterProxy, Proxy, PythonCode, _COPY_META_FIELDS, _Namespace,
    Interpreter, Target, Transformer, Tracer, TraceError, _get_qualified_name, _legal_ops,
    _side_effectful_functions, has_side_effect, is_fx_tracing, map_aggregate,
    map_arg, set_public_graph_module_class, symbolic_trace, wrap,
)
from .factories import _install_empty_like


_COMPILE_DEFAULT_BACKENDS = (None, "", "inductor", "eager", "aot_eager")

_compiled_steps = _weakref.WeakSet()


def _release_training_steps(module):
    """Drop stateful CUDA graphs whose training guard just became stale."""
    if not _compiled_steps or jt.core.graph_capture_active():
        return
    for step in list(_compiled_steps):
        if not step._cuda_graph or step._owner_thread != _threading.get_ident():
            continue
        cap = step._capture
        if cap is None or not cap.state_lists[1]:
            continue
        if any(training and ref() is module for ref, training in cap.fast_module_modes):
            step.invalidate()


#: `torch.compile` modes that ask for CUDA graphs. PyTorch's answer to host
#: overhead is to stop paying it per call -- record the step once, replay it
#: -- and these are the modes that opt into that. Jittor's equivalent is a
#: graph replay (`jittor._runtime.graph_replay`), so they map onto it. Every
#: other mode is a compiler setting Jittor's own JIT already covers.
_COMPILE_REPLAY_MODES = ("reduce-overhead", "max-autotune")


_COMPILE_MODES = ("default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs",
                  "max-autotune")
# The shim has no Inductor config registry. Accept the switches for the
# supported presets and the tuning options exposed by its config facade.
_COMPILE_OPTIONS = {
    "triton.cudagraphs": bool, "triton.cudagraph_trees": bool,
    "max_autotune": bool, "max_autotune_gemm": bool, "max_autotune_pointwise": bool,
    "coordinate_descent_tuning": bool, "max_autotune_gemm_search_space": str,
    "shape_padding": bool, "epilogue_fusion": bool, "graph_partition": bool,
    "fallback_random": bool, "freezing": bool, "combo_kernels": bool,
    "cpp_wrapper": bool, "force_disable_caches": bool,
    "trace.enabled": bool, "trace.graph_diagram": bool,
}


def _wants_replay(mode, options):
    if mode is not None:
        if options is not None:
            raise RuntimeError("Either mode or options can be specified, but both can't be "
                               "specified at the same time.")
        if mode not in _COMPILE_MODES:
            raise RuntimeError(f"Unrecognized mode={mode}, should be one of: "
                               + ", ".join(_COMPILE_MODES))
        return mode in _COMPILE_REPLAY_MODES
    if not options:
        return False
    for key, value in options.items():
        expected = _COMPILE_OPTIONS.get(key.replace("-", "_"))
        if expected is None:
            raise RuntimeError(f"Unexpected optimization option {key}, known options are "
                               f"{list(_COMPILE_OPTIONS)}")
        if not isinstance(value, expected):
            raise RuntimeError(f"Unexpected type of attr {key}, got {type(value).__name__} "
                               f"should be {expected.__name__}")
    return options.get("triton.cudagraphs", False)


def compile(model=None, *, fullgraph=False, dynamic=None, backend="inductor",
            mode=None, options=None, disable=False):
    """`torch.compile`: graph replay for the CUDA-graph modes, else identity.

    ``mode="reduce-overhead"`` (or ``"max-autotune"``, or
    ``options={"triton.cudagraphs": True}``) wraps a module in an
    `OptimizedModule` that replays its captured graph under ``no_grad``
    instead of rebuilding it every call, and a function in a
    `jittor._runtime.step_capture.StepCapture`, which replays the whole call
    -- a training step's forward, backward and optimizer update included.
    Training-mode no-grad modules replay their state transitions as steps;
    eval modules use inference graph replay. Calls needing an external backward
    keep the original CUDA autograd graph;
    function replay requires no_grad inference or a complete backward inside
    the call, with no differentiable caller inputs. Any other mode runs as written.
    """
    from ...stub_policy import unimplemented
    if model is None:
        decorate = _functools.partial(compile, fullgraph=fullgraph, dynamic=dynamic,
                                      backend=backend, mode=mode, options=options, disable=disable)
        if not fullgraph or disable or backend not in _COMPILE_DEFAULT_BACKENDS:
            return decorate

        # Permit importing unused decorated kernels. Enforce fullgraph when called.
        def deferred(fn):
            if not isinstance(fn, _types2.FunctionType):
                return decorate(fn)

            @_functools.wraps(fn)
            def checked(*args, **kwargs):
                return decorate(fn)(*args, **kwargs)

            return checked

        return deferred
    if not callable(model):
        raise AssertionError(f"A callable function is expected, but {type(model)} is provided.")
    if dynamic is not None and not isinstance(dynamic, bool):
        raise AssertionError
    replay = _wants_replay(mode, options)
    if disable:
        # Returning the original object also has to opt it out of Jittor's
        # automatic inference replay, which would otherwise skip Python.
        owner = model if isinstance(model, jt.Module) else getattr(model, "__self__", None)
        if isinstance(owner, jt.Module):
            from jittor._runtime.graph_replay import release_auto_replay
            release_auto_replay(owner)
        return model
    if fullgraph:
        unimplemented(
            "torch.compile(fullgraph=True)",
            "accept an unchecked single-graph assertion",
            "Drop fullgraph=True because Jittor runs each op through its own JIT.",
        )
    if backend not in _COMPILE_DEFAULT_BACKENDS:
        name = getattr(backend, "__name__", None) or repr(backend)
        unimplemented(
            "torch.compile(backend=%s)" % name,
            "silently discard a custom compiler backend",
            "Jittor has no pluggable torch.compile backend.",
        )
    if not replay:
        return model
    from jittor._runtime.graph_replay import release_auto_replay
    if isinstance(model, jt.nn.Module):
        if isinstance(model, OptimizedModule):
            return model
        release_auto_replay(model)
        cls = _compiler_context().state.get("nn_class_adapter", _identity)(OptimizedModule)
        return cls(model)
    from jittor._runtime.step_capture import StepCapture
    if isinstance(model, StepCapture):
        return model
    owner = getattr(model, "__self__", None)
    if isinstance(owner, jt.nn.Module):
        # A method of a module -- Transformers compiles `model.__call__`.
        release_auto_replay(owner)
    # A function -- typically a whole training step, forward, backward and
    # optimizer update -- is captured and replayed as one graph.
    step = CompiledStep(model, _guard_external_backward=True, _module_regions=True)
    _compiled_steps.add(step)
    return step


# The shim executes Python instead of producing a TorchScript artifact. Scope
# the mode to every invocation, including indirect calls and nested modules.
_jit_mode = _contextvars.ContextVar("jit_mode", default=None)


def _jit_call(mode, fn, args, kwargs):
    token = _jit_mode.set(mode)
    try:
        return fn(*args, **kwargs)
    finally:
        _jit_mode.reset(token)


def _jit_function(fn, mode):
    # Keep the existing identity guarantee for simple tensor arithmetic with
    # no references to globals, attributes or closures.
    code = getattr(fn, "__code__", None)
    if (code is not None and not code.co_names and not code.co_freevars
            and not fn.__defaults__ and not fn.__kwdefaults__
            and not any(isinstance(c, _types2.CodeType) for c in code.co_consts)):
        return fn

    @_functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return _jit_call(mode, fn, args, kwargs)

    return wrapped


class _JitModule:
    """Delegate to the original module without changing its eager methods."""

    def __init__(self, mod, mode, methods):
        self._module = mod
        self._mode = mode
        for name in methods:
            setattr(self, name, _jit_function(getattr(mod, name), mode))

    def __call__(self, *args, **kwargs):
        return _jit_call(self._mode, self._module, args, kwargs)

    def __getattr__(self, name):
        return getattr(self._module, name)


def script(obj, optimize=None, _frames_up=0, _rcb=None, example_inputs=None):
    if isinstance(obj, jt.nn.Module):
        return _JitModule(obj, "script", ("forward",))
    if isinstance(obj, (list, dict, type)):
        return obj
    if not callable(obj):
        if type(obj).__module__ == "builtins":
            raise TypeError(f"{type(obj)} is a built-in class")
        return obj
    return _jit_function(obj, "script")


def script_method(fn):
    """Keep decorated methods bound to their Python class in eager mode."""
    if not callable(fn):
        raise TypeError("torch.jit.script_method expects a callable")
    return fn


def _trace_policy(check_trace):
    from ...stub_policy import degraded, unimplemented
    if check_trace:
        unimplemented(
            "torch.jit.trace(check_trace=True)",
            "report an unchecked traced graph comparison",
            "Pass check_trace=False, or verify outputs yourself.",
        )
    degraded(
        "torch.jit.trace",
        "return an eager callable instead of a TorchScript artifact",
        "Tracing branches run in Python on each call.",
    )


def _check_trace_value(value, *, output=False, strict=False):
    if isinstance(value, jt.Var):
        return
    if isinstance(value, dict):
        if output and strict:
            raise RuntimeError("Encountering a dict at the output of the tracer might "
                               "cause the trace to be incorrect. Pass strict=False.")
        items = value.values()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise RuntimeError(f"Type {type(value).__name__!r} cannot be traced. "
                           "Expected a tensor or a nested container of tensors.")
    for item in items:
        _check_trace_value(item, output=output, strict=strict)


def _trace_example(fn, inputs, kwargs, strict):
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            raise TypeError("example_kwarg_inputs must be a dictionary")
        args = ()
        _check_trace_value(kwargs)
    else:
        args = (inputs,) if isinstance(inputs, (jt.Var, dict)) else tuple(inputs)
        kwargs = {}
        _check_trace_value(args)
    result = _jit_call("trace", fn, args, kwargs)
    _check_trace_value(result, output=True, strict=strict)


# An omitted check_trace retains the shim's eager, unchecked default.
def trace(func, example_inputs=None, optimize=None, check_trace=False,
          check_inputs=None, check_tolerance=1e-5, strict=True,
          _force_outplace=False, _module_class=None, _compilation_unit=None,
          example_kwarg_inputs=None, _store_inputs=True):
    if not callable(func):
        raise RuntimeError("Could not get name of python class object")
    owner = getattr(func, "__self__", None)
    if isinstance(owner, jt.nn.Module):
        if func.__name__ != "forward":
            raise AttributeError("Use trace_module to trace individual module methods")
        func = owner
    is_module = isinstance(func, jt.nn.Module)
    if is_module and example_inputs is None and not isinstance(example_kwarg_inputs, dict):
        raise RuntimeError("example_kwarg_inputs should be a dict")
    _trace_policy(check_trace)
    _trace_example(func, example_inputs, example_kwarg_inputs, strict)
    if is_module:
        return _JitModule(func, "trace", ("forward",))
    return _jit_function(func, "trace")


def trace_module(mod, inputs, optimize=None, check_trace=False,
                 check_inputs=None, check_tolerance=1e-5, strict=True,
                 _force_outplace=False, _module_class=None, _compilation_unit=None,
                 example_inputs_is_kwarg=False, _store_inputs=True):
    if not isinstance(mod, jt.nn.Module):
        raise AttributeError("expected torch.nn.Module as the first argument")
    if not isinstance(inputs, dict):
        raise AttributeError("expected a dictionary of (method_name, input) pairs")
    methods = {name: getattr(mod, name) for name in inputs}
    _trace_policy(check_trace)
    for name, method in methods.items():
        fn = mod if name == "forward" else method
        example = inputs[name]
        if example_inputs_is_kwarg and isinstance(example, dict):
            _trace_example(fn, None, example, strict)
        else:
            _trace_example(fn, example, None, strict)
    return _JitModule(mod, "trace", methods)


import abc as _abc
import typing


def _compiler_context():
    return get_install_context(jt)


def _bind_missing(target, name, implementation):
    if not hasattr(target, name):
        setattr(target, name, implementation)


def _identity(value):
    return value


class OptimizedModule(jt.nn.Module):
    """What `torch.compile` returns for a module in a CUDA-graph mode.

    The module is kept as ``_orig_mod``, as PyTorch keeps it, so state-dict
    keys and ``named_modules`` read the same, and every attribute this wrapper
    does not have is read from it. A call under ``no_grad`` goes through a
    `GraphReplay` of an eval module, or a `StepCapture` of a training module
    whose running buffers can change. Changes to shapes, mode or parameters
    invalidate the respective replay. A call that records gradients runs the
    module as written -- a replay carries none.
    """

    def __init__(self, mod):
        super().__init__()
        self._orig_mod = mod
        from jittor._runtime.graph_replay import GraphReplay, _AutoState
        # Written through __dict__: Module.__setattr__ classifies assignments
        # into parameters and buffers, and neither of these is one.
        self.__dict__["_replay"] = GraphReplay(mod, _python_state=python_state)
        from jittor._runtime.step_capture import StepCapture
        # Training without autograd still mutates buffers such as BatchNorm
        # moments. Replay the complete state transition, as a step function.
        self.__dict__["_training_replay"] = StepCapture(mod, _guard_external_backward=True)
        # The wrapper is itself an outermost module call, and the automatic
        # policy would otherwise capture it around the explicit replay.
        auto = _AutoState()
        auto.give_up = True
        self.__dict__["_auto_graph_replay"] = auto

    def execute(self, *args, **kwargs):
        if jt.flags.no_grad:
            if self._orig_mod.training:
                replay = self.__dict__["_training_replay"]
                return compiled_call(self._orig_mod, replay, args, kwargs)
            replay = self.__dict__["_replay"]
            result = compiled_call(self._orig_mod, replay, args, kwargs)
            refused = getattr(replay, "refused", None)
            if refused and not self.__dict__.get("_promoted_eval_step"):
                inplace_refused = "in-place storage update" in refused
                if (inplace_refused
                        or "requires step capture" in refused
                        or "read a value back to the host" in refused):
                    from jittor._runtime.graph_replay import GraphReplay
                    if isinstance(replay, GraphReplay):
                        from jittor._runtime.step_capture import StepCapture
                        replay.invalidate()
                        self.__dict__["_promoted_eval_step"] = True
                        self.__dict__["_replay"] = StepCapture(
                            self._orig_mod, exact_random=inplace_refused,
                            _guard_external_backward=True, _module_regions=True)
            return result
        return compiled_call(self._orig_mod, None, args, kwargs)

    def forward(self, *args, **kwargs):
        return self.execute(*args, **kwargs)

    _WRAPPER_OWNED_ATTRS = frozenset({
        "_orig_mod", "_replay", "_training_replay", "_auto_graph_replay",
        "_promoted_eval_step", "is_train", "training",
        "_modules", "_parameters", "_buffers",
        "_forward_hooks", "_forward_pre_hooks", "_backward_hooks",
        "_full_backward_hooks", "_state_dict_hooks",
        "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
    })

    def __getattr__(self, name):
        orig = self.__dict__.get("_orig_mod")
        if orig is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(orig, name)

    def __setattr__(self, name, value):
        orig = self.__dict__.get("_orig_mod")
        if (orig is not None and not name.startswith("__")
                and name not in self._WRAPPER_OWNED_ATTRS):
            setattr(orig, name, value)
            for key in ("_replay", "_training_replay"):
                replay = self.__dict__.get(key)
                invalidate = getattr(replay, "invalidate", None)
                if callable(invalidate):
                    invalidate()
            return
        super().__setattr__(name, value)


class QuantStub(jt.nn.Module):
    """``torch.ao.quantization.QuantStub``: identity until a model is converted.

    Eager models (and remote Transformers code) build these stubs whether or
    not quantization is requested. Jittor ships no AO observers, fake-quant or
    convert pass, so the stubs stay what torch's are before ``convert``: the
    identity. Nothing here pretends to quantize.
    """

    def __init__(self, qconfig=None):
        super().__init__()
        self.qconfig = qconfig

    def execute(self, x):
        return x

    def forward(self, x):
        return self.execute(x)


class DeQuantStub(QuantStub):
    """``torch.ao.quantization.DeQuantStub``: identity until converted."""


class FloatFunctional(jt.nn.Module):
    """``torch.ao.nn.quantized.FloatFunctional``: float ops behind named methods.

    Used in place of operators so a quantization pass can attach observers;
    before any such pass the methods are the plain float operations.
    """

    def forward(self, x):
        raise RuntimeError("FloatFunctional is not intended to use the 'forward'. "
                           "Please use the underlying operation")

    def execute(self, x):
        return self.forward(x)

    def add(self, x, y):
        return x + y

    def add_scalar(self, x, y):
        return x + y

    def mul(self, x, y):
        return x * y

    def mul_scalar(self, x, y):
        return x * y

    def cat(self, x, dim=0):
        return jt.concat(list(x), dim=dim)

    def add_relu(self, x, y):
        return jt.nn.relu(x + y)

    def matmul(self, x, y):
        return jt.matmul(x, y)


class OperatorExportTypes:
    ONNX = 0
    ONNX_ATEN = 1
    ONNX_ATEN_FALLBACK = 2

class CustomGraphPass(metaclass=_abc.ABCMeta):
    @_abc.abstractmethod
    def __call__(self, graph):
        raise NotImplementedError

    @_abc.abstractmethod
    def uuid(self):
        raise NotImplementedError


class OpaqueBase(object):
    pass


class TransformGetItemToIndex(_TransformGetItemToIndex):
    def __init__(self):
        super().__init__(_compiler_context().target_namespace)


def _vmap_tree_flatten(x, *args, **kwargs):
    return _compiler_context().target_namespace.utils._pytree.tree_flatten(x)


def _vmap_tree_unflatten(leaves, spec):
    return _compiler_context().target_namespace.utils._pytree.tree_unflatten(leaves, spec)


def _vmap_broadcast_to_and_flatten(in_dims, spec):
    leaves = _compiler_context().target_namespace.utils._pytree.tree_leaves(spec)
    n = len(leaves) if leaves else 1
    if isinstance(in_dims, (list, tuple)):
        flat, _ = _compiler_context().target_namespace.utils._pytree.tree_flatten(in_dims)
        return flat if len(flat) == n else None
    return [in_dims] * n


def _vmap_validate_and_get_batch_size(flat_in_dims, flat_args):
    for in_dim, arg in zip(flat_in_dims, flat_args):
        if in_dim is not None and hasattr(arg, "shape"):
            return int(arg.shape[in_dim])
    return 0


def _func_resolve(module, name):
    # navigate module.<a>.<b>.<2>... -> (owner, leaf_attr); supports int (Sequential)
    owner = module
    parts = name.split(".")
    for p in parts[:-1]:
        if p.isdigit() and hasattr(owner, "__getitem__"):
            owner = owner[int(p)]
        else:
            owner = getattr(owner, p)
    return owner, parts[-1]


def _functional_call(module, parameters_and_buffers, args=None, kwargs=None,
                     *, tie_weights=True, strict=False, **_):
    # torch.func.functional_call: run module.forward with the given params/buffers
    # swapped in (then restored), without mutating the module. Accepts a dict or a
    # sequence of dicts (merged), matching torch.
    if args is None:
        args = ()
    elif isinstance(args, jt.Var) or not isinstance(args, (tuple, list)):
        args = (args,)
    else:
        args = tuple(args)
    if kwargs is None:
        kwargs = {}
    if isinstance(parameters_and_buffers, (list, tuple)):
        merged = {}
        for d in parameters_and_buffers:
            merged.update(d)
        parameters_and_buffers = merged
    alias_groups = {}
    expected_names = set()
    if tie_weights or strict:
        for iter_fn in (getattr(module, "named_parameters", None),
                        getattr(module, "named_buffers", None)):
            if not callable(iter_fn):
                continue
            try:
                pairs = list(iter_fn(remove_duplicate=False))
            except TypeError:
                pairs = list(iter_fn())
            for full_name, tensor in pairs:
                if isinstance(tensor, jt.Var):
                    expected_names.add(full_name)
                    if tie_weights:
                        alias_groups.setdefault(id(tensor), []).append(full_name)
    resolved_targets = []
    seen_targets = {}
    covered_names = set()
    unexpected_keys = []
    for name, val in parameters_and_buffers.items():
        if strict and name not in expected_names:
            unexpected_keys.append(name)
            continue
        owner, attr = _func_resolve(module, name)
        orig = getattr(owner, attr, None)
        names_to_set = [name]
        if tie_weights and isinstance(orig, jt.Var) and id(orig) in alias_groups:
            names_to_set = alias_groups[id(orig)]
        for target_name in names_to_set:
            covered_names.add(target_name)
            t_owner, t_attr = _func_resolve(module, target_name)
            key = (id(t_owner), t_attr)
            if key in seen_targets:
                if seen_targets[key] is not val:
                    raise ValueError(
                        f"functional_call received conflicting replacements for tied tensor {target_name!r}"
                    )
                continue
            seen_targets[key] = val
            resolved_targets.append((t_owner, t_attr, getattr(t_owner, t_attr, None), val))
    if strict:
        missing_keys = sorted(expected_names - covered_names)
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                f"Error(s) in functional_call: missing keys: {missing_keys}; "
                f"unexpected keys: {sorted(unexpected_keys)}"
            )
    saved = []
    try:
        for owner, attr, orig, val in resolved_targets:
            saved.append((owner, attr, orig))
            setattr(owner, attr, val)
        return module(*args, **kwargs)
    finally:
        for owner, attr, orig in reversed(saved):
            setattr(owner, attr, orig)


def _prepare_diff_input(value):
    if isinstance(value, jt.Var) and value.is_stop_grad():
        alias = value.clone()
        alias.start_grad()
        return alias
    return value


def _func_grad_core(f, argnums, has_aux, want_value):
    def wrapped(*args, **kwargs):
        single = isinstance(argnums, int)
        nums = (argnums,) if single else tuple(argnums)
        call_args = list(args)
        with jt.enable_grad():
            inputs = []
            for idx in nums:
                diff_arg = _prepare_diff_input(call_args[idx])
                call_args[idx] = diff_arg
                inputs.append(diff_arg)
            out = f(*call_args, **kwargs)
            aux = None
            if has_aux:
                out, aux = out
            grads = jt.grad(out, inputs)            # list, aligned with inputs
        g0 = grads[0] if single else tuple(grads)
        if want_value:
            val = (out, aux) if has_aux else out
            return (g0, val)
        return (g0, aux) if has_aux else g0
    return wrapped


def _func_grad(f, argnums=0, has_aux=False):
    return _func_grad_core(f, argnums, has_aux, want_value=False)


def _func_grad_and_value(f, argnums=0, has_aux=False):
    return _func_grad_core(f, argnums, has_aux, want_value=True)


def _jacrev(f, argnums=0):
    # reverse-mode Jacobian: one backward pass per scalar output component.
    def wrapped(*args, **kwargs):
        call_args = list(args)
        with jt.enable_grad():
            x = _prepare_diff_input(call_args[argnums])
            call_args[argnums] = x
            out = f(*call_args, **kwargs)
            flat = out.reshape(-1)
            rows = [jt.grad(flat[i], [x])[0].reshape(-1) for i in range(int(flat.shape[0]))]
            J = jt.stack(rows, dim=0)
            return J.reshape(list(out.shape) + list(x.shape))
    return wrapped


def _stack_module_state(models):
    from collections import OrderedDict
    models = list(models)
    ps = [dict(m.named_parameters()) for m in models]
    bs = [dict(m.named_buffers()) for m in models]
    params = OrderedDict((k, jt.stack([d[k] for d in ps], dim=0)) for k in ps[0])
    buffers = OrderedDict((k, jt.stack([d[k] for d in bs], dim=0))
                          for k in (bs[0] if bs and bs[0] else {}))
    return params, buffers


class _BroadcastingList:
    def __getitem__(self, unused):
        return typing.List


def _api_rsqrt(input, *, out=None):
    res = 1.0 / jt.sqrt(input)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def _api_mul(input, other, *, out=None):
    res = input * other
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def _cmp_out(result, out):
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


def _api_gt(a, b, *, out=None):
    return _cmp_out(a > b, out)


def _api_lt(a, b, *, out=None):
    return _cmp_out(a < b, out)


def _api_ge(a, b, *, out=None):
    return _cmp_out(a >= b, out)


def _api_le(a, b, *, out=None):
    return _cmp_out(a <= b, out)


def _api_eq(a, b, *, out=None):
    return _cmp_out(a == b, out)


def _api_cid(f=None, *a, **k):
    return f if f is not None and callable(f) else _identity


def _api_compiler_is_compiling():
    return compiling()


def _api_compiler_wrap_numpy(fn):
    import numpy as np
    from .utilities import _tree_map_only
    from .tensor import as_tensor

    @_functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with disabled_scope("NumPy executes on the host"):
            inputs, keywords = _tree_map_only(jt.Var, lambda x: x.numpy(), (args, kwargs))
            return _tree_map_only(np.ndarray, as_tensor, fn(*inputs, **keywords))

    return wrapped


def _api_compiler_is_dynamo_compiling():
    return compiling()


def _api_compiler_is_exporting():
    return False


def _api_compiler_reset(*a, **k):
    return None


def _api_compiler_cudagraph_mark_step_begin(*a, **k):
    mark = getattr(jt.core, "_step_cudagraph_mark_step_begin", None)
    if mark is not None:
        mark()
    return None


def _api_jit_script_if_tracing(fn):
    @_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if _api_jit_is_tracing():
            return _jit_call("script", fn, args, kwargs)
        return fn(*args, **kwargs)

    wrapper.__original_fn = fn
    wrapper.__script_if_tracing_wrapper = True
    return wrapper


def _api_jit_ignore(drop=False, **kwargs):
    def ignore(fn):
        fn._torchscript_modifier = "ignore (leave as a call to Python, cannot be torch.jit.save'd)"
        return fn

    if callable(drop):
        return ignore(drop)
    if not isinstance(drop, bool):
        raise RuntimeError("Argument to @torch.jit.ignore must be a bool or a "
                           f"function but got {drop}")
    return _api_jit_unused if drop or kwargs.get("drop_on_export") else ignore


def _api_jit_unused(fn):
    if isinstance(fn, property):
        _api_jit_unused(fn.fget)
        if fn.fset is not None:
            _api_jit_unused(fn.fset)
    else:
        fn._torchscript_modifier = "unused (ignored and replaced with raising of an exception)"
    return fn


def _api_jit_export(fn):
    fn._torchscript_modifier = "export (compile this function even if nothing calls it)"
    return fn


def _api_jit_is_scripting():
    return _jit_mode.get() == "script"


def _api_jit_is_tracing():
    return _jit_mode.get() == "trace"


def _api_jit_interface(obj):
    if not isinstance(obj, type):
        raise RuntimeError("interface must be applied to a class")
    for method in vars(obj).values():
        if isinstance(method, _types2.FunctionType) and "return" not in method.__annotations__:
            raise RuntimeError("interface declarations must have a return type annotated.")
    return obj


def _api_jit_attribute(value, type=None):
    # TorchScript's attribute annotation; outside scripting it is the value.
    return value


def _api_jit_annotate(the_type, the_value):
    return the_value


_FX_PYTREE_NODES = {}
_FX_PYTREE_EXACT_MATCH = {}


def _api_fx_register_pytree_flatten_spec(cls, flatten_fn_spec, flatten_fn_exact_match_spec=None):
    """Accept the FX flatten spec transformers registers for DynamicCache.

    The spec is consumed only by symbolic tracing/export, which Jittor does
    not produce; storing it keeps the registration inspectable without
    pretending a trace exists.
    """
    _FX_PYTREE_NODES[cls] = flatten_fn_spec
    _FX_PYTREE_EXACT_MATCH[cls] = flatten_fn_exact_match_spec


def _api_fx_dict_flatten_spec(d, spec):
    """Flatten a dict in the order recorded by an FX tree spec."""
    return [d[key] for key in spec.context]


def _api_dynamo_disable(fn=None, recursive=True, *, reason=None):
    if fn is None:
        return _functools.partial(_api_dynamo_disable, recursive=recursive, reason=reason)
    if not callable(fn):
        raise AssertionError

    @_functools.wraps(fn)
    def disabled(*args, **kwargs):
        with disabled_scope(reason or "torch.compiler.disable", fn, recursive):
            return fn(*args, **kwargs)

    disabled._torchdynamo_disable = True
    disabled._torchdynamo_disable_recursive = recursive
    disabled._torchdynamo_disable_msg = reason
    return disabled


def _api_dynamo_allow_in_graph(fn):
    if isinstance(fn, (list, tuple)):
        return [_api_dynamo_allow_in_graph(item) for item in fn]
    if not callable(fn):
        raise AssertionError("allow_in_graph expects a callable")
    return fn


def _api_dynamo_nonstrict_trace(traceable_fn):
    if not callable(traceable_fn):
        raise AssertionError("nonstrict_trace expects a callable")
    return traceable_fn


def _api_dynamo_disallow_in_graph(f=None, **k):
    return f if f is not None else _identity


def _api_dynamo_assume_constant_result(f=None, **k):
    return f if f is not None else _identity


def _api_dynamo_is_compiling():
    return compiling()


def _api_dynamo_is_dynamo_compiling():
    return compiling()


def _api_dynamo_mark_static_address(*a, **k):
    return None


def _api_dynamo_mark_dynamic(*a, **k):
    return None


def _api_dynamo_maybe_mark_dynamic(*a, **k):
    return None


def _api_dynamo_list_backends(exclude_tags=("debug", "experimental")):
    return ["eager"]


def _api_dynamo_mark_unbacked(t, index, hint_override=None, strict=False,
                             specialize_on=None, shape_id=None, min=None, max=None):
    """Retain eager dimension annotations without promising Dynamo constraints."""
    if (strict or specialize_on is not None or shape_id is not None
            or min is not None or max is not None):
        raise NotImplementedError(
            "Jittor cannot enforce Dynamo unbacked dimension constraints")
    if isinstance(index, (list, tuple)):
        for dimension in index:
            # Native Torch's sequence form forwards the dimensions, but not
            # hint_override, to its scalar annotation path.
            _api_dynamo_mark_unbacked(t, dimension)
        return
    if not isinstance(index, int):
        raise AssertionError(
            "Expected index to be int, list, or tuple, got %s" % type(index))
    if not hasattr(t, "_dynamo_unbacked_indices"):
        t._dynamo_unbacked_indices = set()
    if not hasattr(t, "_dynamo_hint_overrides"):
        t._dynamo_hint_overrides = {}
    if hint_override:
        t._dynamo_hint_overrides[index] = hint_override
    # This is the metadata produced by the supported eager annotation form.
    # Jittor's compiler does not consume Dynamo specialization annotations.
    t._specialize_on = {index: []}
    t._dynamo_unbacked_indices.add(index)
    t._has_dynamo_dim_marking = True


def _api_dynamo_graph_break(*a, **k):
    return None


def _api_inductor_fresh_cache(cache_entries=None, dir=None, delete=True):
    """Permit guarded imports without pretending Jittor owns Inductor caches."""
    raise NotImplementedError(
        "torch._inductor.utils.fresh_cache requires the PyTorch Inductor "
        "compiler; Jittor does not implement Inductor cache isolation")


def _api_dynamo_warn_once(msg, stacklevel=1):
    """Emit each warning message once on the active Dynamo utils facade."""
    utils = _compiler_context().registry.module_map["torch._dynamo.utils"]
    if msg in utils.warn_once_cache:
        return
    utils.warn_once_cache.add(msg)
    _warnings.warn(msg, stacklevel=stacklevel + 1)


def _api_dynamo_reset(*a, **k):
    return None


def _api_eval_frame_is_dynamo_supported():
    return False


def _api_dynamo_is_compile_supported(*args, **kwargs):
    return False


def _api_functorch_vmap__maybe_remove_batch_dim(x, *a, **k):
    return x


def _api_functorch_vmap__add_batch_dim(x, *a, **k):
    return x


def _api_functorch_vmap__remove_batch_dim(x, *a, **k):
    return x


def _api_functorch_vmap__get_name(func):
    return getattr(func, '__name__', str(func))


def _api_func_ns_vmap(*a, **k):
    return _compiler_context().target_namespace.vmap(*a, **k)


def _api_func_ns_functionalize(fn, **k):
    return fn


def _api_onnx_parse_args(*arg_descriptors, **kwargs):
    return _identity


def _api_onnx_parse_arg(value, desc):
    return value


def _api_onnx_register_custom_op_symbolic(symbolic_name, symbolic_fn, opset_version):
    onnx = _compiler_context().target_namespace.onnx
    onnx._jittor_custom_symbolics[(symbolic_name, opset_version)] = symbolic_fn


class _TensorProtoDataType:
    FLOAT = 1
    UINT8 = 2
    INT8 = 3
    INT16 = 5
    INT32 = 6
    INT64 = 7
    BOOL = 9
    DOUBLE = 11


def _register_fx_fidelity(graph_module_cls):
    """Record what the FX surface does and does not promise.

    Tracing and interpretation are real, eager implementations; what they do
    not provide is torch's compiler artifact (aten graph capture, pickling,
    shape propagation, codegen into compiled kernels).  ``map_arg`` and
    ``map_aggregate`` are structurally identical to torch's and get EXACT.
    """
    detail = ("Eager FX graph model interpreted through Jittor ops; no aten "
              "capture, shape propagation, or compiled artifact.")
    for api, implementation in (
            ("torch.fx.Graph", Graph),
            ("torch.fx.Node", Node),
            ("torch.fx.Proxy", Proxy),
            ("torch.fx.GraphModule", graph_module_cls),
            ("torch.fx.Interpreter", Interpreter),
            ("torch.fx.Transformer", Transformer),
            ("torch.fx.Tracer", Tracer),
            ("torch.fx.symbolic_trace", symbolic_trace),
            ("torch.fx.wrap", wrap)):
        register_fidelity(api, implementation, Fidelity.APPROXIMATE, detail)
    register_fidelity(
        "torch.fx.map_arg", map_arg, Fidelity.EXACT,
        "Recurses over Node arguments exactly as torch.fx.node.map_arg.")
    register_fidelity(
        "torch.fx.node.map_arg", map_arg, Fidelity.EXACT,
        "Recurses over Node arguments exactly as torch.fx.node.map_arg.")
    register_fidelity(
        "torch.fx.node.map_aggregate", map_aggregate, Fidelity.EXACT,
        "Recurses over every aggregate leaf exactly as torch.fx.node.")
    register_fidelity(
        "torch.fx.has_side_effect", has_side_effect, Fidelity.EXACT,
        "Registers a side-effectful callable and returns it unchanged.")


class _TritonHelpers(_types2.ModuleType):
    """Keep Triton optional when only importing compiler utilities."""

    def __getattr__(self, name):
        if name != "libdevice":
            raise AttributeError(name)
        from triton.language.extra import libdevice
        return libdevice


class _FXGraphPickler:
    "Allow importing optional AOT tools while rejecting graph artifacts."

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Serializing compiled FX graphs requires a graph compiler")

    @staticmethod
    def dumps(obj, options=None):
        raise NotImplementedError("Serializing compiled FX graphs requires a graph compiler")

    @staticmethod
    def loads(data, fake_mode):
        raise NotImplementedError("Loading compiled FX graphs requires a graph compiler")

    def reducer_override(self, obj):
        raise NotImplementedError("FX graph reducers require a graph compiler")


class _FXPicklerOptions:
    def __init__(self, ops_filter=None, node_metadata_key_filter=None, ignore_raw_node=False):
        self.ops_filter = ops_filter
        self.node_metadata_key_filter = node_metadata_key_filter
        self.ignore_raw_node = ignore_raw_node


_COMPILER_PLACEHOLDERS = frozenset((OptimizedModule, _FXGraphPickler, _FXPicklerOptions))


def _register_compiler_fidelity(ctx):
    namespaces = [("torch", ctx.target_namespace)]
    prefixes = ("torch.compiler", "torch.jit", "torch.fx", "torch._dynamo",
                "torch._inductor", "torch._functorch", "torch.func", "torch.onnx",
                "torch._opaque_base")
    namespaces.extend((name, module) for name, module in ctx.registry.module_map.items()
                      if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes))
    for namespace, module in namespaces:
        for name, implementation in tuple(vars(module).items()):
            if not callable(implementation) or getattr(implementation, "__module__", None) != __name__:
                continue
            # Keep the existing compile/script/trace limitations more specific.
            if implementation in (compile, script, script_method, trace):
                continue
            if implementation is _api_dynamo_warn_once:
                register_fidelity(namespace + "." + name, implementation, Fidelity.EXACT,
                                  "Message-keyed warning deduplication only; no Dynamo compilation or reset-equivalence claim.")
                continue
            placeholder = implementation in _COMPILER_PLACEHOLDERS
            detail = ("Annotation or unsupported export placeholder; no compiler execution is provided."
                      if placeholder else
                      "Eager compatibility behavior; no Dynamo/FX/TorchScript compiler artifact or full transform equivalence.")
            register_fidelity(namespace + "." + name, implementation,
                              Fidelity.UNIMPLEMENTED if placeholder else Fidelity.APPROXIMATE, detail)


def _inductor_register_decomposition(fn=None, *args, **kwargs):
    def decorator(function):
        return function
    return decorator(fn) if callable(fn) else decorator

def _prims_suggest_memory_format(tensor):
    g = get_install_context(jt).target_namespace
    # Decide from the strides: Jittor's is_contiguous ignores the
    # memory_format argument, so asking it reported channels_last for every
    # contiguous 4D tensor. The channels-last stride tuple for (N, C, H, W)
    # is (H*W*C, 1, W*C, C).
    try:
        shape = tuple(int(size) for size in tensor.shape)
        if len(shape) == 4:
            n, c, h, w = shape
            strides = tuple(int(step) for step in tensor.stride())
            if strides == (h * w * c, 1, w * c, c):
                return g.channels_last
    except (AttributeError, TypeError, ValueError) as exc:
        swallowed("torch._prims_common.suggest_memory_format: read shape and strides", exc)
    return g.contiguous_format

def _prims_make_contiguous_strides_for(shape, memory_format=None):
    strides = []
    acc = 1
    for size in reversed(tuple(shape)):
        strides.append(acc)
        acc *= int(size)
    return tuple(reversed(strides))


def _prims_compute_required_storage_length(shape, strides, storage_offset):
    """Minimum storage length needed to index ``(shape, strides, storage_offset)``."""
    shape = tuple(int(s) for s in shape)
    strides = tuple(int(s) for s in strides)
    if any(s == 0 for s in shape):
        return 0
    required = int(storage_offset) + 1
    for size, stride in zip(shape, strides):
        required += (size - 1) * stride
    return required


_PRIMS_INTEGER_DTYPE_NAMES = frozenset((
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
))


def _prims_is_integer_dtype(dtype):
    """Return True iff ``dtype`` is a signed or unsigned integer dtype (not bool)."""
    if dtype is None:
        return False
    name = getattr(dtype, "_jittor_name", None)
    if name is None:
        name = str(dtype).replace("torch.", "")
    return name in _PRIMS_INTEGER_DTYPE_NAMES


import enum as _enum_prims


class ELEMENTWISE_TYPE_PROMOTION_KIND(_enum_prims.Enum):
    DEFAULT = (0,)
    NO_OPMATH = (1,)
    INT_TO_FLOAT = (2,)
    ALWAYS_BOOL = (3,)
    COMPLEX_TO_FLOAT = (4,)
    BOOL_TO_LONG = (5,)


def _prims_elementwise_dtypes(*args, type_promotion_kind):
    """Return ``(computation_dtype, result_dtype)`` matching ``torch._prims_common.elementwise_dtypes``."""
    target = get_install_context(jt).target_namespace
    vals = [a for a in args if a is not None]
    if not vals:
        dt = target.get_default_dtype()
        return dt, dt
    from .core import _result_type_many
    name = _result_type_many(*vals)
    result_dtype = getattr(target, name)
    if type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT:
        if name in _PRIMS_INTEGER_DTYPE_NAMES or name == "bool":
            result_dtype = target.get_default_dtype()
            name = getattr(result_dtype, "_jittor_name", str(result_dtype).replace("torch.", ""))
    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.BOOL_TO_LONG:
        if name == "bool":
            result_dtype = target.int64
            name = "int64"
    computation_dtype = result_dtype
    if type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT:
        if name == "complex64":
            result_dtype = target.float32
        elif name == "complex128":
            result_dtype = target.float64
        elif name in ("float16", "bfloat16"):
            computation_dtype = target.float32
    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT and name in ("float16", "bfloat16"):
        computation_dtype = target.float32
    elif type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT and name in ("float16", "bfloat16"):
        computation_dtype = target.float32
    if type_promotion_kind is ELEMENTWISE_TYPE_PROMOTION_KIND.ALWAYS_BOOL:
        result_dtype = target.bool
    return computation_dtype, result_dtype

def _prims_maybe_convert_to_dtype(value, dtype):
    current = getattr(value, "dtype", None)
    if current is not None and dtype is not None and current != dtype:
        return value.to(dtype)
    return value

def _api_jit_overload(fn):
    return fn


def _fx_compatibility(is_backward_compatible):
    def _mark(fn):
        if not hasattr(fn, "__doc__") or fn.__doc__ is None:
            fn.__doc__ = ""
        setattr(fn, "_is_backward_compatible", bool(is_backward_compatible))
        return fn
    return _mark


class TorchDynamoException(RuntimeError):
    pass


class Unsupported(TorchDynamoException):
    pass


class InternalTorchDynamoError(TorchDynamoException):
    pass


class BackendCompilerFailed(TorchDynamoException):
    def __init__(self, backend_fn, inner_exception, explanation=None):
        self.backend_name = getattr(backend_fn, "__name__", repr(backend_fn))
        self.inner_exception = inner_exception
        msg = f"backend={self.backend_name!r} raised:\n{type(inner_exception).__name__}: {inner_exception}"
        if explanation:
            msg += f"\n{explanation}"
        super().__init__(msg)


class TorchRuntimeError(TorchDynamoException):
    pass


class _JitEnabledProxy:
    def __init__(self):
        self.enabled = True

    def __bool__(self):
        return bool(self.enabled)


def _dynamo_record_pregraph_bytecode_enter():
    import time
    return time.time_ns()


def _dynamo_record_pregraph_bytecode_exit(start_ns, counters=None):
    import time
    elapsed = max(0, time.time_ns() - int(start_ns))
    if counters is not None:
        counters["pregraph_bytecode"]["time_ns"] += elapsed
    return elapsed


def _dynamo_call_size(x, i=None):
    if i is None:
        return x.size()
    return x.size(i)


def _dynamo_object_setattr_ignore_descriptor(obj, name, value):
    object.__setattr__(obj, name, value)


def _dynamo_dict_keys_getitem(d, key):
    return list(d)[key]


_JIT_RAW_TYPE_NAME_MAPPING = {
    dict: "dict",
    list: "list",
    tuple: "tuple",
    typing.Dict: "Dict",
    typing.List: "List",
    typing.Optional: "Optional",
    typing.Tuple: "Tuple",
}


def _jit_check_args_exist(target_type):
    name = _JIT_RAW_TYPE_NAME_MAPPING.get(target_type)
    if name:
        if name.endswith("ict"):
            raise RuntimeError(
                f"Attempted to use {name} without contained types. "
                f"Please add contained type, e.g. {name}[int, int]"
            )
        raise RuntimeError(
            f"Attempted to use {name} without a contained type. "
            f"Please add a contained type, e.g. {name}[int]"
        )


def _jit_container_checker(obj, target_type):
    origin = typing.get_origin(target_type)
    _jit_check_args_exist(target_type)
    if origin is None:
        return False
    args = typing.get_args(target_type)
    union_type = getattr(_types2, "UnionType", None)
    if origin is typing.Union or (
        union_type is not None and isinstance(origin, type) and issubclass(origin, union_type)
    ):
        if obj is None and type(None) in args:
            return True
        for arg in args:
            if typing.get_origin(arg) is not None:
                if _jit_container_checker(obj, arg):
                    return True
            else:
                _jit_check_args_exist(arg)
                if isinstance(obj, arg):
                    return True
        return False
    if origin is list or origin is typing.List:
        if not args:
            _jit_check_args_exist(typing.List if target_type is typing.List else list)
        if not isinstance(obj, list):
            return False
        el_type = args[0]
        if typing.get_origin(el_type) is not None:
            return all(_jit_container_checker(item, el_type) for item in obj)
        _jit_check_args_exist(el_type)
        return all(isinstance(item, el_type) for item in obj)
    if origin is dict or origin is typing.Dict:
        if len(args) != 2:
            _jit_check_args_exist(typing.Dict if target_type is typing.Dict else dict)
        if not isinstance(obj, dict):
            return False
        key_type, val_type = args[0], args[1]
        for k, v in obj.items():
            if typing.get_origin(key_type) is not None:
                if not _jit_container_checker(k, key_type):
                    return False
            else:
                _jit_check_args_exist(key_type)
                if not isinstance(k, key_type):
                    return False
            if typing.get_origin(val_type) is not None:
                if not _jit_container_checker(v, val_type):
                    return False
            else:
                _jit_check_args_exist(val_type)
                if not isinstance(v, val_type):
                    return False
        return True
    if origin is tuple or origin is typing.Tuple:
        if not args:
            _jit_check_args_exist(typing.Tuple if target_type is typing.Tuple else tuple)
        if not isinstance(obj, tuple):
            return False
        if len(obj) != len(args):
            return False
        for el, el_type in zip(obj, args):
            if typing.get_origin(el_type) is not None:
                if not _jit_container_checker(el, el_type):
                    return False
            else:
                _jit_check_args_exist(el_type)
                if not isinstance(el, el_type):
                    return False
        return True
    return False


def _api_jit_isinstance(obj, target_type):
    """Runtime ``torch.jit.isinstance`` aligned with PyTorch 2.11 ``_jit_internal._isinstance``."""
    import collections.abc as _cabc

    origin = typing.get_origin(target_type)
    if origin is None and isinstance(target_type, _cabc.Container):
        if not isinstance(target_type, tuple):
            raise RuntimeError(
                "The second argument to `torch.jit.isinstance` must be a type "
                "or a tuple of types"
            )
        return any(_api_jit_isinstance(obj, item) for item in target_type)
    if origin is not None:
        return _jit_container_checker(obj, target_type)
    _jit_check_args_exist(target_type)
    return isinstance(obj, target_type)


def _jvp_inputs(tree, primals, tangents):
    prefix = "jvp(f, primals, tangents): "
    if not isinstance(primals, tuple):
        raise RuntimeError(prefix + "Expected primals to be a tuple. "
                           "E.g. it should be valid to call f(*primals).")
    xs, spec = tree.tree_flatten(primals)
    vs, tangent_spec = tree.tree_flatten(tangents)
    if spec != tangent_spec:
        raise RuntimeError(prefix + "Expected primals and tangents to have the same python structure.")
    if not xs:
        raise RuntimeError(prefix + "Expected primals to contain at least one Tensor.")
    for name, leaves in (("primal", xs), ("tangent", vs)):
        for leaf in leaves:
            if not isinstance(leaf, jt.Var):
                raise RuntimeError(prefix + f"Expected {name}s to only contain Tensors, got {type(leaf)}")
            if not (leaf.is_floating_point() or leaf.is_complex()):
                raise ValueError(f"Expected {name} to be floating point or complex, but got: {leaf.dtype}")
    for x, v in zip(xs, vs):
        if tuple(x.shape) != tuple(v.shape):
            raise RuntimeError(
                "Trying to set a forward gradient that has a different size than that of "
                "the original Tensor, this is not supported. Tensor is of size "
                f"{list(x.shape)} while the given forward gradient is of size {list(v.shape)}.")
    return xs, vs, spec


def _jvp_leaf(y, inputs, directions, strict):
    torch = _compiler_context().target_namespace
    if y.requires_grad and (y.is_floating_point() or y.is_complex()):
        # Differentiate the pullback in its seed. autograd.grad provides the
        # real pairing for complex tensors and preserves unused inputs as None.
        seed = torch.zeros_like(y, requires_grad=True)
        grads = torch.autograd.grad(y, inputs, seed, create_graph=True, allow_unused=True)
        active = [(g, v) for g, v in zip(grads, directions) if g is not None and g.requires_grad]
        if active:
            values, weights = zip(*active)
            tangent, = torch.autograd.grad(
                values, seed, weights, create_graph=True, allow_unused=True)
            if tangent is not None:
                # The forward product and quotient rules include a primal term
                # times the fixed operand's zero tangent. Reverse AD elides it
                # for constant Jacobians, losing the zero second derivative.
                if (not tangent.requires_grad
                        and y.grad_fn_name in ("binary.multiply", "binary.divide")):
                    tangent = tangent + y * 0
                return tangent
    if strict:
        raise RuntimeError(
            "jvp(f, primals, tangents, strict=True): The output of f is independent "
            "of the inputs. This is not allowed with strict=True.")
    return torch.zeros_like(y)


def _jvp_restore_grad(value, temporary):
    """Hide gradient edges introduced solely for the two reverse passes."""
    if not value.requires_grad:
        return value
    if jt.flags.no_grad:
        return value.detach()
    if not temporary:
        return value
    # The callable may also close over parameters. Preserve any path to a
    # caller-owned leaf, even when all the supplied primals were fixed.
    root = value.grad_fn
    if root is None:
        return value.detach() if value.id in temporary else value
    stack, seen = [root], set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        leaf = getattr(node, "variable", None)
        if leaf is not None and leaf.id not in temporary:
            return value
        stack.extend(child for child, _ in node.next_functions if child is not None)
    return value.detach()


def _func_jvp(func, primals, tangents, *, strict=False, has_aux=False):
    """Compute a pytree JVP by differentiating the seeded pullback."""
    tree = _compiler_context().target_namespace.utils._pytree
    xs, vs, spec = _jvp_inputs(tree, primals, tangents)
    with jt.enable_grad():
        # Separate repeated or related arguments for partial derivatives while
        # keeping the clone edges back to trainable caller tensors.
        inputs = [x.clone() for x in xs]
        temporary = set()
        for x in inputs:
            if not x.requires_grad:
                x.start_grad()
                temporary.add(x.id)
        result = func(*tree.tree_unflatten(inputs, spec))
        if has_aux:
            if not isinstance(result, tuple) or len(result) != 2:
                raise RuntimeError(
                    "jvp(f, primals, tangents): output of function f should be a tuple: "
                    "(output, aux) if has_aux is True")
            result, aux = result
            aux_leaves, aux_spec = tree.tree_flatten(aux)
            for leaf in aux_leaves:
                if not isinstance(leaf, jt.Var):
                    raise RuntimeError(f"Expected tensors, got unsupported type {type(leaf)}")

        ys, out_spec = tree.tree_flatten(result)
        if not ys:
            raise RuntimeError("jvp(f, primals, tangents): Expected f to have non-empty output")
        for y in ys:
            if not isinstance(y, jt.Var):
                raise RuntimeError(
                    "jvp(f, primals, tangents): expected f(*primals) to return only tensors, "
                    f"got unsupported type {type(y)}")
        dys = [_jvp_leaf(y, inputs, vs, strict) for y in ys]

    def restore(leaves, spec):
        return tree.tree_unflatten([_jvp_restore_grad(y, temporary) for y in leaves], spec)

    result = restore(ys, out_spec)
    # A non-retained primal backward releases unheld intermediates. Keep the
    # shared clone edges alive for a subsequent backward through the tangent.
    # Use a fresh holder in case a linear pullback returned the caller's v.
    shared = tuple(p for p in inputs if p.id not in temporary)
    for i, dy in enumerate(dys):
        dy = _jvp_restore_grad(dy, temporary)
        if shared and dy.requires_grad:
            dy = dy._alias()
            dy._jvp_inputs = shared
        dys[i] = dy
    tangent = tree.tree_unflatten(dys, out_spec)
    if has_aux:
        return result, tangent, restore(aux_leaves, aux_spec)
    return result, tangent


class TracerWarning(UserWarning):
    pass


class TracingCheckError(Exception):
    pass


class Error(Exception):
    pass


def _jit_state_enable(proxy):
    proxy.enabled = True


def _jit_state_disable(proxy):
    proxy.enabled = False


class _DynamoConfig(_types2.SimpleNamespace):
    # Match the mutable aliases exposed by PyTorch's _dynamo.config.
    @property
    def cache_size_limit(self):
        return self.recompile_limit

    @cache_size_limit.setter
    def cache_size_limit(self, value):
        self.recompile_limit = value

    @property
    def accumulated_cache_size_limit(self):
        return self.accumulated_recompile_limit

    @accumulated_cache_size_limit.setter
    def accumulated_cache_size_limit(self, value):
        self.accumulated_recompile_limit = value


def install(ctx):
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    transaction = active_transaction(ctx)
    # ---- elementwise / reduction helpers that may be missing ----
    _bind_missing(g, "rsqrt", _api_rsqrt)
    _install_empty_like(g)
    # module-level comparison ops (torch.gt(a,b) etc.); .gt methods already exist.
    _bind_missing(g, "gt", _api_gt)
    _bind_missing(g, "lt", _api_lt)
    _bind_missing(g, "ge", _api_ge)
    _bind_missing(g, "le", _api_le)
    _bind_missing(g, "eq", _api_eq)
    # torch.compile: jittor already JIT-compiles every op, so the call itself is
    # a pass-through. Handles torch.compile(model), @torch.compile, and
    # torch.compile(mode=...)(model).
    #
    # What is NOT a pass-through are the arguments that assert something about
    # the compilation. `fullgraph=True` is an assertion that the callable
    # compiles into one graph with no breaks -- accepting it silently means
    # that assertion is never checked and never can be. A `backend=` other than
    # the default names a compiler that will not run: a custom backend callable
    # is simply dropped. Those are refused; `mode`/`options`/`dynamic` are
    # performance hints with no correctness claim and stay accepted.
    _COMPILE_DEFAULT_BACKENDS = (None, "", "inductor", "eager", "aot_eager")

    _bind_missing(g, "compile", compile)
    _bind_missing(g, "_disable_dynamo", _api_dynamo_disable)
    import typing as _typing
    _compiler = getattr(g, "compiler", None) or _types2.ModuleType("torch.compiler")
    _cid = _api_cid
    _compiler.is_compiling = _api_compiler_is_compiling
    _compiler.is_dynamo_compiling = _api_compiler_is_dynamo_compiling
    _compiler.is_exporting = _api_compiler_is_exporting
    _compiler.disable = _api_dynamo_disable
    _compiler.allow_in_graph = _api_dynamo_allow_in_graph
    _compiler.assume_constant_result = _cid
    _compiler.wrap_numpy = _api_compiler_wrap_numpy
    _compiler.reset = _api_compiler_reset
    _compiler.cudagraph_mark_step_begin = _api_compiler_cudagraph_mark_step_begin
    _modules["torch.compiler"] = _compiler
    if not hasattr(g, "compiler"):
        g.compiler = _compiler
    _inductor = _types2.ModuleType("torch._inductor")
    _inductor.__path__ = []
    _custom_graph_pass = _types2.ModuleType(
        "torch._inductor.custom_graph_pass")
    _custom_graph_pass.CustomGraphPass = CustomGraphPass
    _custom_graph_pass.CustomGraphPassType = _typing.Union[
        CustomGraphPass, _typing.Callable, type(None)]
    _inductor.custom_graph_pass = _custom_graph_pass
    # torch._inductor.config: read and written by serving stacks that decide
    # graph partitioning from it (vLLM sets custom_should_partition_ops and
    # reads triton.cudagraphs). There is no inductor behind the shim, so these
    # are settings nothing acts on -- but the module has to exist and hold them,
    # or `import torch._inductor.config` fails outright.
    _inductor_config = _types2.ModuleType("torch._inductor.config")
    _inductor_config.custom_should_partition_ops = []
    # torchao reads this at module scope and only treats "EXHAUSTIVE" as the
    # opt-in tuning mode; upstream's default is "DEFAULT".
    _inductor_config.max_autotune_gemm_search_space = "DEFAULT"
    _inductor_config._config = {}
    _inductor_config.triton = _types2.SimpleNamespace(cudagraphs=False)
    _inductor.config = _inductor_config
    # Upstream test harnesses import this helper even for eager-only cases.
    # The module is real and narrowly exported: using the unsupported cache
    # context raises, rather than fabricating a successful no-op context.
    _inductor_utils = _types2.ModuleType("torch._inductor.utils")
    _inductor_utils.fresh_cache = _api_inductor_fresh_cache
    _inductor.utils = _inductor_utils
    # torch._inductor.decomposition: import-time registration hook for custom
    # ops whose decompositions inductor would use. No inductor runs behind this
    # shim, so registering one records nothing and the decorator hands the
    # function back; torchao calls it while defining its custom ops.
    _inductor_decomposition = _types2.ModuleType("torch._inductor.decomposition")

    _inductor_decomposition.register_decomposition = _inductor_register_decomposition
    _inductor.decomposition = _inductor_decomposition
    _modules["torch._inductor.decomposition"] = _inductor_decomposition
    _modules["torch._inductor.utils"] = _inductor_utils
    _modules["torch._inductor"] = _inductor
    _modules["torch._inductor.custom_graph_pass"] = _custom_graph_pass
    _modules["torch._inductor.config"] = _inductor_config
    g._inductor = _inductor
    # The rest of inductor -- codecache, compile_fx, pattern_matcher and a
    # dozen more -- gets imported at module scope by serving stacks whose use
    # of it is gated on a compilation mode this backend never enters. Nothing
    # below runs, so answer those imports rather than failing them; the two
    # modules above keep their real definitions.
    # Only the modules downstream code is KNOWN to reference at import time get
    # fabricated; everything else under the prefix raises a normal ImportError.
    # Fabricating a whole namespace answered `from torch.fx.passes.shape_prop
    # import ShapeProp` too: the class constructed, the pass ran, and every
    # call returned None -- an analysis that silently did nothing.
    #
    # To extend a list, do not guess: run the workload with
    # JITTOR_TORCH_PERMISSIVE_AUDIT=1 (which fabricates everything and records
    # it) and read jittor.compat.permissive.fabricated_modules(). Refused names
    # are recorded in refused_modules() the same way.
    install_permissive_package(
        "torch._inductor", _sys.meta_path,
        transaction=transaction,
        allow=(
            # named by serving stacks at module scope, gated on a compilation
            # mode this backend never enters
            "torch._inductor.codecache",
            "torch._inductor.compile_fx",
            "torch._inductor.pattern_matcher",
        ))
    # The rest of torch's compile-and-dispatch internals, for the same reason:
    # imported at module scope by code whose use of them is gated on a compiled
    # path this backend never enters. The public counterparts that do matter --
    # torch.library, torch.compiler, torch.distributed -- are implemented, and
    # stay implemented: only these underscored namespaces are answered blind.
    # torch.fx joins them for its submodules only: the names above stay real,
    # and it is the graph-pickling and pass machinery underneath -- reached
    # only from the compiled path -- that gets answered blind.
    # torch._dispatch carries the python dispatcher the compiled path enters
    # around a trace. vLLM's compilation backend imports it at module scope
    # while the tracing it belongs to never runs here.
    # These are torch's private compile-and-dispatch plumbing: there is no
    # analysis or rewrite underneath them that could silently no-op, and
    # absence is the expected state, so their subtrees stay permissive.
    for _internal in ("torch._library", "torch._higher_order_ops",
                      "torch._guards", "torch._logging", "torch._dynamo",
                      "torch._dispatch"):
        install_permissive_package(_internal, _sys.meta_path,
                                   transaction=transaction,
                                   allow=(_internal + ".*",))
    # torch.onnx: torchvision's ONNX registration module imports
    # `symbolic_opset11` (and friends) at module scope. There is no ONNX graph
    # here; the names are answered so the import completes and registration is
    # recorded as unsupported.
    install_permissive_package("torch.onnx", _sys.meta_path,
                               transaction=transaction,
                               allow=("torch.onnx.*",))
    # `torch._library.infer_schema` would otherwise be answered by the
    # permissive finder above with a stub whose call returns a stub. torchao
    # calls it at module scope and concatenates the result onto a string, so
    # publish the parent namespace and give that name its real implementation
    # from torch.library. The finder still answers every other
    # `torch._library.*` import.
    _library_module = _types2.ModuleType("torch._library")
    _library_module.__path__ = []
    _modules["torch._library"] = _library_module
    _library_infer_schema = _types2.ModuleType("torch._library.infer_schema")
    _library_infer_schema.infer_schema = _api_library_infer_schema
    _library_module.infer_schema = _library_infer_schema
    _modules["torch._library.infer_schema"] = _library_infer_schema
    _library_custom_ops = _types2.ModuleType("torch._library.custom_ops")
    _library_custom_ops.CustomOpDef = _CustomOpDef
    _library_module.custom_ops = _library_custom_ops
    _modules["torch._library.custom_ops"] = _library_custom_ops
    # torch._prims_common: reference/prim metadata helpers. Libraries import
    # `suggest_memory_format`, `make_contiguous_strides_for` and the wrapper
    # `_maybe_convert_to_dtype` at module scope; the answers are layout
    # arithmetic and do not need a prims interpreter.
    _prims_common = _types2.ModuleType("torch._prims_common")

    _prims_common.TensorLikeType = g.Tensor
    _prims_common.suggest_memory_format = _prims_suggest_memory_format
    _prims_common.make_contiguous_strides_for = _prims_make_contiguous_strides_for
    _prims_common.compute_required_storage_length = _prims_compute_required_storage_length
    _prims_common.is_integer_dtype = _prims_is_integer_dtype
    _prims_common.ELEMENTWISE_TYPE_PROMOTION_KIND = ELEMENTWISE_TYPE_PROMOTION_KIND
    _prims_common.elementwise_dtypes = _prims_elementwise_dtypes
    _prims_wrappers = _types2.ModuleType("torch._prims_common.wrappers")

    _prims_wrappers._maybe_convert_to_dtype = _prims_maybe_convert_to_dtype
    _prims_common.wrappers = _prims_wrappers
    _modules["torch._prims_common"] = _prims_common
    _modules["torch._prims_common.wrappers"] = _prims_wrappers
    g._prims_common = _prims_common
    # torch.fx is NOT one of them. Underneath it live real graph analyses and
    # rewrite passes (shape propagation, partitioning, the pass manager); a
    # fabricated one constructs, runs and returns None, which reads as "the
    # pass found nothing" rather than "the pass does not exist". Only the
    # module a definition site needs is answered.
    install_permissive_package(
        "torch.fx", _sys.meta_path,
        transaction=transaction,
        allow=("torch.fx.immutable_collections", "torch.fx.proxy",
               "torch.fx.node", "torch.fx.graph", "torch.fx.graph_module"))
    # torch 2.11 introduced opaque value types: an object an operator takes as
    # an argument and the graph carries along without inspecting it. Declaring
    # the base is the whole of what a definition site needs -- there is no
    # graph here to hoist a value into, so nothing else about it can matter.
    _opaque_base = _types2.ModuleType("torch._opaque_base")


    _opaque_base.OpaqueBase = OpaqueBase
    _modules["torch._opaque_base"] = _opaque_base
    g._opaque_base = _opaque_base
    _jit = getattr(g, "jit", None) or _types2.SimpleNamespace()


    _jit.script = script
    _jit.script_method = script_method
    _jit.trace = trace
    _jit.trace_module = trace_module
    # TorchScript's annotate() is an eager identity at runtime: it carries a
    # static type hint for the compiler and must return the supplied value.
    # The shim does not emit TorchScript, but downstream code still calls this
    # public helper while defining eager-compatible functions.
    _jit.annotate = _api_jit_annotate
    register_fidelity(
        "torch.compile", compile, Fidelity.APPROXIMATE,
        "Jittor executes eagerly and does not produce a single compiled graph.")
    register_fidelity(
        "torch.jit.script", script, Fidelity.APPROXIMATE,
        "Jittor does not emit a TorchScript artifact.")
    register_fidelity(
        "torch.jit.script_method", script_method, Fidelity.APPROXIMATE,
        "Method binding and execution are eager. No TorchScript artifact is emitted.")
    register_fidelity(
        "torch.jit.trace", trace, Fidelity.APPROXIMATE,
        "Jittor evaluates example inputs once and re-executes Python in tracing mode.")
    _jit.script_if_tracing = _api_jit_script_if_tracing
    # The private spelling torchvision applies at module scope.
    _jit._script_if_tracing = _api_jit_script_if_tracing
    # Script overload decorators are registration-only in eager execution.
    _jit._overload = _api_jit_overload
    _jit._overload_method = _api_jit_overload_method
    _jit._get_overloaded_methods = _get_overloaded_methods
    register_api_bindings(
        _jit, "torch.jit", ("_overload_method", "_get_overloaded_methods"), Fidelity.APPROXIMATE,
        "Register and query eager Python method declarations without compiling TorchScript.")
    _jit.ignore = _api_jit_ignore
    _jit.unused = _api_jit_unused
    _jit.export = _api_jit_export
    _jit.is_scripting = _api_jit_is_scripting
    _jit.is_tracing = _api_jit_is_tracing
    _jit.isinstance = _api_jit_isinstance
    _jit.ScriptModule = g.nn.Module
    # Eager ``script`` returns a Python callable; expose the
    # callable type so libraries using ``isinstance(fn, torch.jit.ScriptFunction)``
    # retain their structural check without fabricating a compiled artifact.
    _jit.ScriptFunction = _types2.FunctionType
    _jit.interface = _api_jit_interface
    _jit.Attribute = _api_jit_attribute
    try:
        from typing import Final as _Final
    except ImportError:  # Python 3.7
        from typing_extensions import Final as _Final
    _jit.Final = _Final
    _jit.TracerWarning = TracerWarning
    _jit.TracingCheckError = TracingCheckError
    _jit.Error = Error
    _jit_state = _types2.ModuleType("torch.jit._state")
    _jit_state._enabled = _JitEnabledProxy()
    _jit_state._python_cu = None
    import functools as _functools
    _jit_state.enable = _functools.partial(_jit_state_enable, _jit_state._enabled)
    _jit_state.disable = _functools.partial(_jit_state_disable, _jit_state._enabled)
    _jit._state = _jit_state
    _modules["torch.jit._state"] = _jit_state
    _bind_missing(g, "jit", _jit)
    _bind_missing(g, "ScriptModule", _jit.ScriptModule)
    _modules.setdefault("torch.jit", _jit)
    # torch.ao: quantization stubs, min/max observers, and qschemes.
    _bind_missing(g, "qscheme", qscheme)
    for _qs_name, _qs_val in QSCHEMES.items():
        _bind_missing(g, _qs_name, _qs_val)
    _adapt_module = ctx.state.get("nn_class_adapter", _identity)
    _ao = _types2.ModuleType("torch.ao")
    _ao.__path__ = []
    _ao_quantization = _types2.ModuleType("torch.ao.quantization")
    _ao_quantization.__path__ = []
    _ao_quantization.QuantStub = _adapt_module(QuantStub)
    _ao_quantization.DeQuantStub = _adapt_module(DeQuantStub)
    _ao_quantization.MinMaxObserver = _adapt_module(MinMaxObserver)
    _ao_quantization.PerChannelMinMaxObserver = _adapt_module(PerChannelMinMaxObserver)
    _ao_observer = _types2.ModuleType("torch.ao.quantization.observer")
    _ao_observer.MinMaxObserver = _ao_quantization.MinMaxObserver
    _ao_observer.PerChannelMinMaxObserver = _ao_quantization.PerChannelMinMaxObserver
    _ao_quantization.observer = _ao_observer
    _ao_fx = _types2.ModuleType("torch.ao.quantization.fx")
    _ao_fx.__path__ = []
    _ao_fx_decomposed = _types2.ModuleType("torch.ao.quantization.fx._decomposed")
    _ao_fx._decomposed = _ao_fx_decomposed
    _ao_quantization.fx = _ao_fx
    _ao_nn = _types2.ModuleType("torch.ao.nn")
    _ao_nn.__path__ = []
    _ao_quantized = _types2.ModuleType("torch.ao.nn.quantized")
    _ao_quantized.FloatFunctional = _adapt_module(FloatFunctional)
    _ao.quantization = _ao_quantization
    _ao.nn = _ao_nn
    _ao_nn.quantized = _ao_quantized
    for _name, _module in (("torch.ao", _ao), ("torch.ao.quantization", _ao_quantization),
                           ("torch.ao.quantization.observer", _ao_observer),
                           ("torch.ao.quantization.fx", _ao_fx),
                           ("torch.ao.quantization.fx._decomposed", _ao_fx_decomposed),
                           ("torch.ao.nn", _ao_nn), ("torch.ao.nn.quantized", _ao_quantized)):
        _modules.setdefault(_name, _module)
    _bind_missing(g, "ao", _modules["torch.ao"])
    bind_quantization_protocols(ctx, _modules["torch.ao.quantization"])
    bind_activation_fusion(ctx)
    register_api_bindings(
        _ao_quantization, "torch.ao.quantization",
        ("MinMaxObserver", "PerChannelMinMaxObserver"),
        Fidelity.APPROXIMATE,
        "Eager min/max calibration observers computing uniform affine/symmetric qparams.",
    )
    # torch.fx: a real, eager graph model.  DeepSpeed imports the graph IR and
    # Interpreter at module scope (runtime.engine -> compile.passes ->
    # profilers.graph_profile), so an importable placeholder is not enough:
    # Node/Graph must carry users and operands, symbolic_trace must record
    # operators, and Interpreter must execute them against Jittor tensors.
    # See compat/torch/fx/ for the supported surface and its limitations.
    _public_graph_module = _adapt_module(GraphModule)
    set_public_graph_module_class(_public_graph_module)
    _fx = _types2.ModuleType("torch.fx")
    # A package, so its submodules can be imported and answered below.
    _fx.__path__ = []
    _fx.Graph = Graph
    _fx.GraphModule = _public_graph_module
    _fx.Proxy = Proxy
    _fx.Node = Node
    _fx.Interpreter = Interpreter
    _fx.Transformer = Transformer
    _fx.Tracer = Tracer
    _fx.TraceError = TraceError
    _fx.symbolic_trace = symbolic_trace
    _fx.wrap = wrap
    _fx.map_arg = map_arg
    _fx.has_side_effect = has_side_effect
    _fx_node = _types2.ModuleType("torch.fx.node")
    _fx_node.Node = Node
    _fx_node.map_arg = map_arg
    _fx_node.map_aggregate = map_aggregate
    _fx_node.Argument = Argument
    _fx_node.Target = Target
    _fx_node.has_side_effect = has_side_effect
    _fx_node._get_qualified_name = _get_qualified_name
    # DeepSpeed's deepcompile passes register effectful overloads here; the
    # interpreter's elimination honours the same set.
    _fx_node._side_effectful_functions = _side_effectful_functions
    _fx_node._legal_ops = _legal_ops
    _fx_graph = _types2.ModuleType("torch.fx.graph")
    _fx_graph.CodeGen = CodeGen
    _fx_graph.Graph = Graph
    _fx_graph.Node = Node
    _fx_graph.PythonCode = PythonCode
    _fx_graph._Namespace = _Namespace
    _fx_proxy = _types2.ModuleType("torch.fx.proxy")
    _fx_proxy.Proxy = Proxy
    _fx_proxy.Attribute = Attribute
    _fx_proxy.ParameterProxy = ParameterProxy
    _fx_proxy.Argument = Argument
    _fx_proxy.TraceError = TraceError
    _fx_proxy.GraphAppendingTracer = GraphAppendingTracer
    _fx_proxy._COPY_META_FIELDS = _COPY_META_FIELDS
    _fx_graph_module = _types2.ModuleType("torch.fx.graph_module")
    _fx_graph_module.GraphModule = _public_graph_module
    _fx_interpreter = _types2.ModuleType("torch.fx.interpreter")
    _fx_interpreter.Interpreter = Interpreter
    _fx_interpreter.Transformer = Transformer
    # torch.fx._symbolic_trace is where torch defines Tracer/symbolic_trace;
    # downstream code imports it directly as well as from torch.fx.
    _fx_symbolic = _types2.ModuleType("torch.fx._symbolic_trace")
    _fx_symbolic.Tracer = Tracer
    _fx_symbolic.symbolic_trace = symbolic_trace
    _fx_symbolic.is_fx_tracing = is_fx_tracing
    _fx_symbolic.is_fx_symbolic_tracing = is_fx_tracing
    _fx_symbolic.wrap = wrap
    _fx_symbolic.TraceError = TraceError
    _fx_symbolic.GraphAppendingTracer = GraphAppendingTracer
    _fx_compat = _types2.ModuleType("torch.fx._compatibility")
    _fx_compat.compatibility = _fx_compatibility
    _fx.node = _fx_node
    _fx.graph = _fx_graph
    _fx.proxy = _fx_proxy
    _fx.graph_module = _fx_graph_module
    _fx.interpreter = _fx_interpreter
    _fx._symbolic_trace = _fx_symbolic
    _fx._compatibility = _fx_compat
    _fx_pickler = _types2.ModuleType("torch.fx._graph_pickler")
    _fx_pickler.GraphPickler = _FXGraphPickler
    _fx_pickler.Options = _FXPicklerOptions
    _fx._graph_pickler = _fx_pickler
    _modules["torch.fx._graph_pickler"] = _fx_pickler
    _modules["torch.fx"] = _fx
    _modules["torch.fx.node"] = _fx_node
    _modules["torch.fx.graph"] = _fx_graph
    _modules["torch.fx.proxy"] = _fx_proxy
    _modules["torch.fx.graph_module"] = _fx_graph_module
    _modules["torch.fx.interpreter"] = _fx_interpreter
    _modules["torch.fx._symbolic_trace"] = _fx_symbolic
    _modules["torch.fx._compatibility"] = _fx_compat
    g.fx = _fx
    _register_fx_fidelity(_public_graph_module)
    # transformers.cache_utils registers an FX flatten spec for DynamicCache
    # at import time (transformers.generation imports cache_utils). The spec is
    # consumed only by torch.export and symbolic tracing, which Jittor does not
    # produce, so accept the registration and keep it inspectable.
    _fx_pytree = _types2.ModuleType("torch.fx._pytree")
    _fx_pytree.SUPPORTED_NODES = _FX_PYTREE_NODES
    _fx_pytree.SUPPORTED_NODES_EXACT_MATCH = _FX_PYTREE_EXACT_MATCH
    _fx_pytree.register_pytree_flatten_spec = _api_fx_register_pytree_flatten_spec
    _fx_pytree._dict_flatten_spec = _api_fx_dict_flatten_spec
    _fx._pytree = _fx_pytree
    _modules["torch.fx._pytree"] = _fx_pytree
    # torch._dynamo: minimal importable stubs for libraries that probe or
    # decorate with Dynamo APIs. Jittor runs eagerly/JIT through its own stack.
    _dynamo = _types2.ModuleType("torch._dynamo")
    # A package, so the submodules below and the permissive ones further down
    # can be imported rather than only read as attributes.
    _dynamo.__path__ = []
    _dynamo.disable = _api_dynamo_disable
    _dynamo.allow_in_graph = _api_dynamo_allow_in_graph
    _dynamo.nonstrict_trace = _api_dynamo_nonstrict_trace
    _dynamo.disallow_in_graph = _api_dynamo_disallow_in_graph
    _dynamo.assume_constant_result = _api_dynamo_assume_constant_result
    _dynamo.is_compiling = _api_dynamo_is_compiling
    _dynamo.is_dynamo_compiling = _api_dynamo_is_dynamo_compiling
    _dynamo.config = _DynamoConfig(
        recompile_limit=8,
        accumulated_recompile_limit=256,
    )
    _dynamo.mark_static_address = _api_dynamo_mark_static_address
    _dynamo.mark_dynamic = _api_dynamo_mark_dynamic
    _dynamo.maybe_mark_dynamic = _api_dynamo_maybe_mark_dynamic
    _dynamo.list_backends = _api_dynamo_list_backends
    _dynamo.graph_break = _api_dynamo_graph_break
    _dynamo.reset = _api_dynamo_reset
    _modules["torch._dynamo"] = _dynamo
    setattr(g, "_dynamo", _dynamo)
    _dynamo_decorators = _types2.ModuleType("torch._dynamo.decorators")
    _dynamo_decorators.mark_unbacked = _api_dynamo_mark_unbacked
    _dynamo.decorators = _dynamo_decorators
    _modules["torch._dynamo.decorators"] = _dynamo_decorators
    _eval_frame = _types2.ModuleType("torch._dynamo.eval_frame")
    _eval_frame.OptimizedModule = ctx.state.get("nn_class_adapter", _identity)(OptimizedModule)
    _eval_frame.is_dynamo_supported = _api_eval_frame_is_dynamo_supported
    _dynamo.OptimizedModule = _eval_frame.OptimizedModule
    _dynamo.eval_frame = _eval_frame
    _modules["torch._dynamo.eval_frame"] = _eval_frame
    _dynamo_utils = _types2.ModuleType("torch._dynamo.utils")
    _dynamo_utils.warn_once_cache = set()
    _dynamo_utils.warn_once = _api_dynamo_warn_once
    _dynamo_utils.disable_cache_limit = _contextlib.nullcontext
    _dynamo_utils.counters = _collections.defaultdict(_collections.Counter)
    _dynamo_utils.is_compile_supported = _api_dynamo_is_compile_supported
    _dynamo_utils.record_pregraph_bytecode_enter = _dynamo_record_pregraph_bytecode_enter
    _dynamo_utils.record_pregraph_bytecode_exit = _functools.partial(
        _dynamo_record_pregraph_bytecode_exit, counters=_dynamo_utils.counters
    )
    _dynamo_utils.call_size = _dynamo_call_size
    _dynamo_utils.object_setattr_ignore_descriptor = _dynamo_object_setattr_ignore_descriptor
    _dynamo_utils.dict_keys_getitem = _dynamo_dict_keys_getitem
    class _DynamoTimed(_contextlib.ContextDecorator):
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
    _dynamo_utils.dynamo_timed = _DynamoTimed
    _dynamo.utils = _dynamo_utils
    _modules["torch._dynamo.utils"] = _dynamo_utils
    _ind_rt = _types2.ModuleType("torch._inductor.runtime")
    _ind_th = _TritonHelpers("torch._inductor.runtime.triton_helpers")
    _ind_rt.triton_helpers = _ind_th
    _modules.setdefault("torch._inductor", _types2.ModuleType("torch._inductor"))
    _modules["torch._inductor"].runtime = _ind_rt
    _modules["torch._inductor.runtime"] = _ind_rt
    _modules["torch._inductor.runtime.triton_helpers"] = _ind_th
    _dynamo_exc = _types2.ModuleType("torch._dynamo.exc")
    _dynamo_exc.TorchDynamoException = TorchDynamoException
    _dynamo_exc.Unsupported = Unsupported
    _dynamo_exc.InternalTorchDynamoError = InternalTorchDynamoError
    _dynamo_exc.BackendCompilerFailed = BackendCompilerFailed
    _dynamo_exc.TorchRuntimeError = TorchRuntimeError
    _dynamo.exc = _dynamo_exc
    _modules["torch._dynamo.exc"] = _dynamo_exc
    _twh = _types2.ModuleType("torch._dynamo._trace_wrapped_higher_order_op")

    _twh.TransformGetItemToIndex = TransformGetItemToIndex
    _modules["torch._dynamo._trace_wrapped_higher_order_op"] = _twh
    _functorch_pkg = _types2.ModuleType("torch._functorch")
    _functorch_vmap = _types2.ModuleType("torch._functorch.vmap")
    _functorch_vmap._maybe_remove_batch_dim = _api_functorch_vmap__maybe_remove_batch_dim
    _functorch_vmap._add_batch_dim = _api_functorch_vmap__add_batch_dim
    _functorch_vmap._remove_batch_dim = _api_functorch_vmap__remove_batch_dim
    _functorch_vmap._broadcast_to_and_flatten = _vmap_broadcast_to_and_flatten
    _functorch_vmap._get_name = _api_functorch_vmap__get_name
    _functorch_vmap._validate_and_get_batch_size = _vmap_validate_and_get_batch_size
    _functorch_vmap.Tensor = getattr(g, "Tensor", jt.Var)
    _functorch_vmap.tree_flatten = _vmap_tree_flatten
    _functorch_vmap.tree_unflatten = _vmap_tree_unflatten
    _functorch_pkg.vmap = _functorch_vmap
    _modules["torch._functorch"] = _functorch_pkg
    _modules["torch._functorch.vmap"] = _functorch_vmap
    setattr(g, "_functorch", _functorch_pkg)
    install_torch_library(g, _modules)
    install_quantized_decomposed(g, _modules.get("torch.ao.quantization.fx._decomposed"))

    # torch.func (functorch): functional transforms used by LoRA / meta-learning /
    # model ensembling (functorch). Jittor's autograd is graph-based, so these are
    # thin wrappers over jt.grad + temporary parameter rebinding.


    _func_ns = _types2.ModuleType("torch.func")
    _func_ns.functional_call = _functional_call
    _func_ns.grad = _func_grad
    _func_ns.grad_and_value = _func_grad_and_value
    _func_ns.vmap = _api_func_ns_vmap   # _vmap is defined later in this fn
    _func_ns.jacrev = _jacrev
    _func_ns.jacfwd = _jacrev          # same numerics; forward-mode falls back to reverse
    _func_ns.jvp = _func_jvp
    _func_ns.stack_module_state = _stack_module_state
    _func_ns.functionalize = _api_func_ns_functionalize
    _modules["torch.func"] = _func_ns
    g.func = _func_ns
    # torch.nn.utils also exposes stateless.functional_call (older API path).
    if not hasattr(g, "functional_call"):
        g.functional_call = _functional_call
    _register_compiler_fidelity(ctx)


def install_parity(ctx):
    import typing
    from ..fx.node import _random_functions

    g = ctx.jittor_module
    # Public random factories are installed after FX. Even an unused draw
    # advances the RNG state and must survive dead-code elimination.
    for name in ("rand", "randn", "randint", "randperm", "rand_like", "randn_like",
                 "randint_like", "normal", "poisson", "bernoulli", "multinomial"):
        fn = getattr(ctx.target_namespace, name, None)
        if callable(fn):
            _random_functions.add(fn)

    registry = ctx.registry
    module = registry.ensure
    annotations = module("torch.jit.annotations")
    for name in ("Any", "List", "Dict", "Tuple", "Optional", "Union", "Callable"):
        setattr(annotations, name, getattr(typing, name, object))


    for dimensions in (1, 2, 3):
        name = "BroadcastingList%d" % dimensions
        if not hasattr(annotations, name):
            setattr(annotations, name, _BroadcastingList())
    annotations.Future = typing.Any
    g.jit.annotations = annotations

    from .. import onnx as onnx_implementation

    onnx = module("torch.onnx")
    onnx.is_in_onnx_export = onnx_implementation.is_in_onnx_export
    onnx.TrainingMode = onnx_implementation.TrainingMode
    # These names let libraries register export metadata during import.
    symbolic_helper = module("torch.onnx.symbolic_helper")
    symbolic_helper.parse_args = _api_onnx_parse_args
    symbolic_helper._parse_arg = _api_onnx_parse_arg
    symbolic_opset11 = module("torch.onnx.symbolic_opset11")
    symbolic_opset11.unsqueeze = None
    symbolic_opset11.squeeze = None
    symbolic_opset11.select = None
    onnx.symbolic_helper = symbolic_helper
    onnx.symbolic_opset11 = symbolic_opset11
    if not hasattr(onnx, "register_custom_op_symbolic"):
        onnx._jittor_custom_symbolics = {}
        onnx.register_custom_op_symbolic = _api_onnx_register_custom_op_symbolic
    _bind_missing(onnx, "TensorProtoDataType", _TensorProtoDataType)
    onnx.export = onnx_implementation.export
    register_fidelity(
        "torch.onnx.export", onnx.export, Fidelity.APPROXIMATE,
        "Inference export via FX for supported tensor operations and modules.",
    )
    onnx.OperatorExportTypes = getattr(
        onnx,
        "OperatorExportTypes",
        OperatorExportTypes,
    )
    onnx_constants = module("torch.onnx._constants")
    onnx_constants.ONNX_ARCHIVE_MODEL_PROTO_NAME = "__MODEL_PROTO"
    onnx_constants.ONNX_MIN_OPSET = 7
    onnx_constants.ONNX_MAX_OPSET = 23
    onnx_constants.ONNX_DEFAULT_OPSET = 20
    onnx_constants.ONNX_CONSTANT_FOLDING_MIN_OPSET = 9
    onnx_constants.ONNX_BASE_OPSET = 9
    onnx_constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET = 20
    onnx_constants.PYTORCH_GITHUB_ISSUES_URL = "https://github.com/pytorch/pytorch/issues"
    onnx._constants = onnx_constants
    g.onnx = onnx
    _register_compiler_fidelity(ctx)
    from jittor.compat.torch import flop_counter as _fc_init
    _fc_init.ensure_default_formulas(g)
