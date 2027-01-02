from ...fidelity import register_api_bindings
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.module import _WALK_CHILDREN, _walk, _walk_modules
from jittor._core.state_dict_hooks import apply_load_post, apply_load_pre, has_load_post_hooks
import collections as _collections
from collections.abc import MutableMapping as _MutableMapping
import functools as _functools
import types as _types
import weakref
import os
import jittor as jt
from jittor import nn
from jittor._core.hooks import _RemovableHandle
from jittor.nn.backends import hooks as _backend_hooks
from jittor.backends.cuda.kernels.nn.rms_norm_training_cuda import _rms_norm_training_cuda
from jittor.backends.cuda.kernels.nn.rms_norm_cuda import (
    _rms_norm_cuda,
    _rms_norm_single_round_cuda,
    _rms_norm_source,
    _rms_norm_weightless_cuda,
)
from ...context import get_install_context, registry_for
from ...fidelity import Fidelity, register_fidelity
from ...parameter_containers import ParameterDictAdapter, ParameterListAdapter
from ...nested import _torch_register_leaf
from ...tensor_layout import (
    CHANNELS_LAST,
    CHANNELS_LAST_3D,
    CONTIGUOUS_FORMAT,
    PRESERVE_FORMAT,
    copy_channels_last,
    copy_channels_last_3d,
    is_channels_last,
    is_channels_last_3d,
    memory_format,
    resolve_meta_strides,
)
from ...tensor_state import get_tensor_state, compatibility_owner
from ...types import _PYTHON_SCALAR_DTYPES, _device_is_cpu, _device_is_cuda, _device_type_name, _is_index, _make_cpu_resident, _make_cuda_resident, _normalize_device_arg, current_accelerator_index, device, dtype, _cuda_index_of
from ....diagnostics import EXPECTED, swallowed
from ....stub_policy import unimplemented as _unimplemented
from .... import fsdp_hooks as _fsdp_hooks
from .lazy import is_lazy

def _pipelining_from_environment():
    """Initial execution-pipelining threshold, read from the environment.

    An env var is the only way a program that never imports this module directly
    -- a benchmark harness, a downstream package's entry point -- can opt in.
    Anything unparseable leaves pipelining off rather than failing an import over
    a tuning knob.
    """
    try:
        return max(0, int(os.environ.get("JITTOR_EXECUTION_PIPELINING", "0")))
    except (TypeError, ValueError):
        return 0


# Jittor's own ``nn.Module`` methods, captured at import time. ``install``
# rebinds the very attributes these delegate to, so a late lookup would recurse;
# nothing in the install order replaces them before this module is imported, and
# ``test_the_captured_module_methods_are_still_native`` pins that rather than
# leaving it assumed.
_ORIG_MODULE_EXECUTE = nn.Module.execute
_ORIG_MODULE_DISPATCH_CALL = nn.Module._dispatch_call
_ORIG_MODULE_NAMED_PARAMETERS = nn.Module.named_parameters
_ORIG_MODULE_NAMED_BUFFERS = nn.Module.named_buffers
_ORIG_MODULE_NAMED_MODULES = nn.Module.named_modules
_ORIG_MODULE_LOAD_STATE_DICT = nn.Module.load_state_dict
_ORIG_MODULE_LOAD_FROM_STATE_DICT = nn.Module._load_from_state_dict
_ORIG_MODULE_REGISTER_BUFFER = nn.Module.register_buffer
_ORIG_MODULE_ADD_MODULE = nn.Module.add_module
_ORIG_MODULE_PARAMETERS = nn.Module.parameters
_ORIG_MODULE_PARAMETER_MAP = nn.Module.__dict__["_parameters"].fget
_ORIG_MODULE_GETATTR = nn.Module.__getattr__
_ORIG_MODULE_REGISTER_BACKWARD_HOOK = nn.Module.register_backward_hook
_ORIG_MODULE_REMOVE_BACKWARD_HOOK = nn.Module.remove_backward_hook

_TORCH_HOOK_TABLES = frozenset({
    "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks",
})


def _getattr(self, name):
    if name in _TORCH_HOOK_TABLES:
        return self._hooks(name, create=True)
    return _ORIG_MODULE_GETATTR(self, name)


def _register_backward_hook(self, hook):
    return _ORIG_MODULE_REGISTER_BACKWARD_HOOK(self, hook)


def _remove_backward_hook(self):
    _ORIG_MODULE_REMOVE_BACKWARD_HOOK(self)


# torch models define forward(); jittor calls execute(). Make the base
# execute() delegate to a subclass-defined forward() so torch models run.
def _execute(self, *args, **kwargs):
    """Route a call to a subclass ``forward()`` when it defines one."""
    fwd = getattr(type(self), "forward", None)
    if fwd is not None and fwd is not _forward_alias:
        return fwd(self, *args, **kwargs)
    return _ORIG_MODULE_EXECUTE(self, *args, **kwargs)


def _forward_alias(self, *args, **kwargs):
    """``forward()`` for a subclass that only defines ``execute()``."""
    return self.execute(*args, **kwargs)


#: Per-class answer from ``_prefer_forward``. Module level so the answer is
#: computed once per class per process rather than once per install; weak, so
#: a class made at run time (a module defined in a function) can be collected.
_dispatch_cache = weakref.WeakKeyDictionary()


# Central dispatch fix: an HF module may SUBCLASS a jittor builtin (e.g.
# transformers OPTLearnedPositionalEmbedding(nn.Embedding)) and override
# forward() with a different signature. The builtin (Embedding) defines its
# own execute(), which MRO-shadows the patched base Module.execute above, so
# `module(...)` -> __call__ -> self.execute(...) lands on the builtin's
# execute() and never sees the subclass forward() -> TypeError.
#
# Decide per class whether the OWN forward() override should take precedence
# over the inherited builtin execute(): it should iff a real (non-alias)
# forward() is defined at an MRO position at least as derived as the nearest
# execute(). Conservative: classes that only define execute() (every native
# jittor module + jittor-native subclasses of builtins) keep calling
# execute() exactly as before; only a genuine, more-derived forward()
# override flips dispatch.
def _prefer_forward(cls):
    """Whether ``cls``'s own ``forward()`` should win over an inherited execute."""
    cached = _dispatch_cache.get(cls)
    if cached is not None:
        return cached
    fwd_idx = exec_idx = None
    for i, c in enumerate(cls.__mro__):
        d = c.__dict__
        if fwd_idx is None and "forward" in d and d["forward"] is not _forward_alias:
            fwd_idx = i
        if exec_idx is None and "execute" in d and d["execute"] is not _execute:
            exec_idx = i
    # forward() wins only if it exists and is no less derived than execute()
    result = fwd_idx is not None and (exec_idx is None or fwd_idx <= exec_idx)
    _dispatch_cache[cls] = result
    return result


def _acl_weightless_rms_norm(value, epsilon):
    from numbers import Real
    if not (jt.compiler.has_acl and jt.flags.use_cuda and isinstance(value, jt.Var)
            and isinstance(epsilon, Real) and not isinstance(epsilon, bool)):
        return None
    from jittor._runtime.dispatch import dispatch_context
    from .extra_api import _dispatch_weightless_rms_norm
    if dispatch_context(value).backend != "acl":
        return None
    return _dispatch_weightless_rms_norm(value, epsilon)


def _acl_bfloat16_rms_norm(value, weight, epsilon):
    """ACL's bfloat16 RMS norm (direct fused kernel on 910B, split fallback if needed)."""
    if not (
        jt.compiler.has_acl
        and jt.flags.use_cuda
        and _jittor_dtype_name(value.dtype) == "bfloat16"
        and _jittor_dtype_name(weight.dtype) == "bfloat16"
    ):
        return None
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(value, weight).backend != "acl":
        return None
    backend = (
        (_backend_hooks.rms_norm_cuda or _rms_norm_cuda)
        if jt.flags.no_grad
        else (_backend_hooks.rms_norm_training_cuda or _backend_hooks.rms_norm_cuda or _rms_norm_cuda)
    )
    return backend(value, weight, epsilon)


def _standard_rms_norm(self, args, kwargs):
    """A fused RMS norm for a recognized forward contract, or None."""
    cls = type(self)
    if (not kwargs and len(args) in (1, 2) and type(cls) is type
            and cls.__getattribute__ is object.__getattribute__):
        fields = object.__getattribute__(self, '__dict__')
        offset = len(args) == 1 and 'eps' in fields and '_norm' in vars(cls)
        gated = len(args) == 2 and 'variance_epsilon' in fields and ('activation' in fields or 'weight' in fields)
        if offset or gated:
            from .rms_contract import contract_rms_norm
            return contract_rms_norm(self, fields, args)
        if len(args) == 1 and 'variance_epsilon' in fields and 'weight' in fields:
            from .rms_contract import contract_rms_norm
            weighted = contract_rms_norm(self, fields, args, weighted=True)
            if weighted is not None:
                return weighted
    cls_name = cls.__name__
    is_diffusers_rms = (
        cls_name == "RMSNorm"
        and type(self).__module__ == "diffusers.models.normalization"
        and "eps" in self.__dict__
        and getattr(self, "bias", None) is None
        and len(getattr(self, "dim", ())) == 1
    )
    is_t5_rms = (
        cls_name.endswith("LayerNorm")
        and "variance_epsilon" in self.__dict__
        and "bias" not in self.__dict__
        and "normalized_shape" not in self.__dict__
    )
    is_gemma4_rms = (
        cls_name == "Gemma4RMSNorm"
        and "eps" in self.__dict__
    )
    if (
        (not cls_name.endswith("RMSNorm") and not is_t5_rms)
        or cls_name.endswith("RMSNormGated")
        or len(args) != 1
        or kwargs
        or ("variance_epsilon" not in self.__dict__ and not is_diffusers_rms and not is_gemma4_rms)
        # Optional affine weights and partial variance are different public
        # forward contracts. Leave their computation with the module owner.
        or getattr(self, "has_weight", True) is False
        or getattr(self, "pass_weight", True) is False
        or getattr(self, "variance_size_override", None) is not None
        # Public native/accelerator dispatch belongs to the module. A class
        # name alone does not establish our weighted RMS precision contract.
        or callable(getattr(self, "forward_native", None))
    ):
        return None
    value = args[0]
    if not isinstance(value, jt.Var):
        return None
    epsilon = self.__dict__["eps"] if (is_diffusers_rms or is_gemma4_rms) else self.__dict__["variance_epsilon"]
    if is_gemma4_rms:
        if getattr(self, "with_scale", False) is False:
            fast = _rms_norm_weightless_cuda(value, epsilon)
            return fast if fast is not None else _acl_weightless_rms_norm(value, epsilon)
        weight = getattr(self, "weight", None)
        if not isinstance(weight, jt.Var):
            return None
        return _rms_norm_single_round_cuda(value, weight, epsilon)
    if is_diffusers_rms and getattr(self, "elementwise_affine", False) is False:
        fast = _rms_norm_weightless_cuda(value, epsilon)
        return fast if fast is not None else _acl_weightless_rms_norm(value, epsilon)
    weight = getattr(self, "weight", None)
    if not isinstance(weight, jt.Var):
        return None
    # Mixed input/weight dtypes have promotion semantics owned by forward.
    if _jittor_dtype_name(value.dtype) != _jittor_dtype_name(weight.dtype):
        return None
    pytorch_order = _acl_bfloat16_rms_norm(value, weight, epsilon)
    if pytorch_order is not None:
        return pytorch_order
    training_backend = (
        _backend_hooks.rms_norm_training_cuda or _rms_norm_training_cuda)
    fast = training_backend(value, weight, epsilon)
    if fast is None:
        backend = _backend_hooks.rms_norm_cuda or _rms_norm_cuda
        fast = backend(value, weight, epsilon)
    return fast


#: Execution-pipelining knob, read from the environment at import and re-read by
#: each install so a fresh install still honours the env var.
_pipeline_state = {"threshold": _pipelining_from_environment(), "mark": 0}


def set_execution_pipelining(pending_ops):
    ''' Launch the pending graph at module boundaries once it holds this many
    ops, instead of waiting for the next sync. 0 (the default) disables it.

    Returns the previous setting. See ``_maybe_pipeline`` for the trade.
    '''
    previous = _pipeline_state["threshold"]
    _pipeline_state["threshold"] = max(0, int(pending_ops))
    _pipeline_state["mark"] = jt.core.number_of_lived_ops()
    return previous


def get_execution_pipelining():
    ''' The current pending-op threshold; 0 when pipelining is off. '''
    return _pipeline_state["threshold"]


def _maybe_pipeline(result):
    """Optionally launch the graph built so far at a module boundary."""
    # A lazy graph reaches the device only at the next sync, so the GPU sits
    # idle for the whole of the Python-side construction: measured on
    # ViT-base, one contiguous ~6ms stall per step, immediately before the
    # first kernel of the forward. Launching the graph built so far at a
    # module boundary -- ``jt.sync`` does not wait for the device -- lets the
    # GPU start while Python keeps building.
    #
    # The cost is fusion: ops either side of a flush cannot fuse, which also
    # regroups floating-point accumulation, so results move by a rounding
    # step. Off unless asked for, and the threshold counts pending ops rather
    # than module calls, so leaf modules do not each trigger one.
    threshold = _pipeline_state["threshold"]
    if threshold <= 0:
        return result
    # Count ops added since the last flush, not ops alive: the live count
    # includes everything the graph still holds, so once it crossed the
    # threshold every later module call would flush and no two ops would ever
    # fuse.
    lived = jt.core.number_of_lived_ops()
    if lived - _pipeline_state["mark"] < threshold:
        if lived < _pipeline_state["mark"]:
            _pipeline_state["mark"] = lived
        return result
    target = result[0] if isinstance(result, (tuple, list)) and result else result
    if isinstance(target, jt.Var):
        jt.sync([target])
        _pipeline_state["mark"] = jt.core.number_of_lived_ops()
    return result


#: Modules whose parameters are already in the backward registry. Kept
#: outside the instance so it cannot show up in ``__dict__`` -- a module's
#: field set is part of its published shape, and tests pin it exactly.
_leaves_published = weakref.WeakSet()
#: The same modules by id, for the native module call's shortcut to ask
#: without a weak reference per call; an entry goes with its module.
_published_ids = set()


_VERIFIED_CHUNK_GDN_CODE = weakref.WeakKeyDictionary()
_CHUNK_GDN_REQUIRED_NAMES = frozenset((
    "l2norm", "pad", "triu", "cumsum", "tril", "masked_fill", "eye", "zeros_like", "zeros",
))
_CHUNK_GDN_PARAM_NAMES = (
    "query", "key", "value", "g", "beta", "chunk_size",
    "initial_state", "output_final_state", "use_qk_l2norm_in_kernel",
)
_CHUNK_GDN_DEFAULTS = (64, None, False, False)


class _ChunkGdnDispatch:
    """Top-level picklable transient dispatcher for verified chunk_gated_delta_rule."""

    __slots__ = ("_fn", "__wrapped__")

    def __init__(self, fn):
        self._fn = fn
        self.__wrapped__ = fn

    def __call__(self, query, key, value, g, beta, chunk_size=64,
                 initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
        from jittor._runtime.dispatch import try_dispatch as _try_dispatch
        res = _try_dispatch(
            "nn.gated_delta.chunk",
            query, key, value, g, beta, chunk_size,
            initial_state, output_final_state, use_qk_l2norm_in_kernel, **kwargs
        )
        if res is not None:
            return res
        return self._fn(
            query, key, value, g, beta, chunk_size=chunk_size,
            initial_state=initial_state, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs
        )

    def __reduce__(self):
        return (_unwrap_chunk_gdn, (self._fn,))


def _unwrap_chunk_gdn(fn):
    return fn


def _verified_chunk_gated_delta_rule(fn):
    if type(fn) is not _types.FunctionType:
        return False
    # Revalidate mutable function attributes on every call so changes to
    # __name__, __defaults__, __kwdefaults__, __code__, or global `torch`
    # immediately bypass the proxy. Cache only the code-object structure check
    # keyed weakly by `fn` (weakrefable on all Python versions) with code identity.
    if (fn.__name__ != "torch_chunk_gated_delta_rule"
            or fn.__defaults__ != _CHUNK_GDN_DEFAULTS
            or fn.__kwdefaults__ is not None):
        return False
    from ...context import get_install_context
    torch_ns = get_install_context(jt).target_namespace
    if torch_ns is None or fn.__globals__.get("torch") is not torch_ns:
        return False
    code = fn.__code__
    cached = _VERIFIED_CHUNK_GDN_CODE.get(fn)
    if cached is not None and cached[0] is code:
        return cached[1]
    code_ok = (
        code.co_argcount == 9
        and code.co_kwonlyargcount == 0
        and code.co_varnames[:9] == _CHUNK_GDN_PARAM_NAMES
        and _CHUNK_GDN_REQUIRED_NAMES.issubset(code.co_names)
    )
    _VERIFIED_CHUNK_GDN_CODE[fn] = (code, code_ok)
    return code_ok


def _dispatch_module_call(self, *args, **kwargs):
    """The call itself, once ``_call`` has done its bookkeeping.

    Separate from ``_call`` because FSDP2 needs it as a callable it can invoke
    around its own all-gather; ``_call`` hands it over as a
    ``functools.partial`` bound to the module.
    """
    # torch lets a module override forward per-INSTANCE (`self.forward = fn`,
    # used by vLLM's samplers / CustomOp dispatch). Honor it before class-level
    # dispatch.
    inst_fwd = self.__dict__.get("forward", None)
    if inst_fwd is not None and callable(inst_fwd):
        return inst_fwd(*args, **kwargs)
    if _active_threads and any_torch_dispatch_mode_on_stack() and len(args) == 1 and not kwargs:
        from jittor.nn.modules.linear import _NATIVE_LINEAR_EXECUTE
        if (type(self).execute is _NATIVE_LINEAR_EXECUTE and "execute" not in self.__dict__
                and not _prefer_forward(type(self))):
            from ...wrapper_subclass import dispatch_torch_dispatch
            torch = get_install_context(jt).target_namespace
            weight, bias = self.weight, self.bias
            operands = (args[0], weight) if bias is None else (args[0], weight, bias)
            handled, result = dispatch_torch_dispatch(torch.ops.aten.linear.default, operands)
            if handled:
                return result
    rms_norm = _standard_rms_norm(self, args, kwargs)
    if rms_norm is not None:
        return rms_norm
    gdn_fn = self.__dict__.get("chunk_gated_delta_rule")
    if gdn_fn is not None and _verified_chunk_gated_delta_rule(gdn_fn):
        proxy = _ChunkGdnDispatch(gdn_fn)
        self.__dict__["chunk_gated_delta_rule"] = proxy
        try:
            if _prefer_forward(type(self)):
                return type(self).forward(self, *args, **kwargs)
            return _ORIG_MODULE_DISPATCH_CALL(self, *args, **kwargs)
        finally:
            if self.__dict__.get("chunk_gated_delta_rule") is proxy:
                self.__dict__["chunk_gated_delta_rule"] = gdn_fn
    if _prefer_forward(type(self)):
        return type(self).forward(self, *args, **kwargs)
    return _ORIG_MODULE_DISPATCH_CALL(self, *args, **kwargs)


# Replace the DISPATCH, not ``__call__``: jittor's ``Module.__call__``
# runs the instance's hooks and then calls ``_dispatch_call``, so patching here
# keeps this dispatch inside the hooks -- where it was when a hook was installed
# by swapping ``cls.__call__`` (see Module._hooks).
def _call(self, *args, **kwargs):
    """``Module._dispatch_call``: leaf publication, FSDP2, then the call."""
    # Publish this module's own parameters as backward leaves, once.
    # `loss.backward()` has no graph walk to find them, so the registry is
    # filled by whoever iterates named_parameters() -- and a training loop
    # that never calls .parameters() (no optimizer, just backward and read
    # .grad) used to get None for every weight, silently, where torch fills
    # them. A module cannot contribute to a loss without being called, so
    # this is the earliest point that is both reliable and paid once.
    if self not in _leaves_published:
        try:
            _leaves_published.add(self)
            _published_ids.add(id(self))
            weakref.finalize(self, _published_ids.discard, id(self))
        except TypeError as exc:
            swallowed("torch/installers/nn.py _call: _leaves_published.add(self)", exc)
        try:
            registry = get_tensor_state(jt).leaf_params
            for _leaf in _ORIG_MODULE_NAMED_PARAMETERS(self, recurse=False):
                _leaf = _leaf[1] if isinstance(_leaf, tuple) else _leaf
                if isinstance(_leaf, jt.Var) and _leaf.requires_grad:
                    registry[id(_leaf)] = _leaf
        except EXPECTED as exc:
            swallowed("torch/installers/nn.py _call: registry = getattr(jt, '_torch_leaf_params', None)", exc)

    # `_fsdp_state` is set only by fsdp2, so a module carrying one is proof
    # that fsdp2 was imported and therefore registered -- see
    # jittor/compat/fsdp_hooks.py for why this file must not import it.
    state = self.__dict__.get("_fsdp_state") or self.__dict__.get("_fsdp_owner_state")
    if state is not None and getattr(state, "true_fsdp_initialized", False):
        _fsdp = _fsdp_hooks.provider()
        if _fsdp is not None:
            return _maybe_pipeline(_fsdp._execute_with_true_fsdp(
                state.true_fsdp_module, _functools.partial(_dispatch_module_call, self),
                *args, **kwargs))
    return _maybe_pipeline(_dispatch_module_call(self, *args, **kwargs))


# torch's named_parameters/named_buffers/named_modules accept extra kwargs
# (remove_duplicate, prefix, recurse) and return iterators; jittor's take
# only `recurse` and return lists, with named_buffers defaulting recurse=
# False (torch defaults True). Wrap to be torch-compatible.
def _named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
    """Torch's ``named_parameters``: an iterator, with prefix/dedup."""
    reg = get_tensor_state(jt).leaf_params
    seen = set()
    for name, v in self._iter_named_vars(
            "parameters", recurse, remove_duplicate=False):
        vid = id(v)
        if remove_duplicate:
            if vid in seen:
                continue
            seen.add(vid)
        # register trainable params as autograd leaves so the no-optimizer
        # loss.backward() path can populate their .grad (see parameters()).
        try:
            if vid not in reg and isinstance(v, jt.Var) and v.requires_grad:
                reg[vid] = v
        except EXPECTED as exc:
            swallowed("torch/installers/nn.py _named_parameters: if isinstance(v, jt.Var) and v.requires_grad:", exc)
        yield (prefix + ("." if prefix else "") + name, v)


def _named_buffers(self, prefix="", recurse=True, remove_duplicate=True):
    """Torch's ``named_buffers``, which defaults ``recurse=True``."""
    seen = set()
    native_named_vars = getattr(self, "_named_vars", None)
    if callable(native_named_vars):
        items = native_named_vars("buffers", recurse=recurse, remove_duplicate=False)
    else:
        items = _ORIG_MODULE_NAMED_BUFFERS(self, recurse=recurse)
    for name, v in items:
        if remove_duplicate and id(v) in seen:
            continue
        seen.add(id(v))
        yield (prefix + ("." if prefix else "") + name, v)


def _has_custom_named_modules(mod):
    if "named_modules" in vars(mod):
        return True
    cls_nm = getattr(type(mod), "named_modules", None)
    return cls_nm not in (_named_modules, _ORIG_MODULE_NAMED_MODULES, None)


def _delegate_custom_named_modules(mod, seen, prefix, remove_duplicate):
    import inspect as _inspect

    supports_torch_kwargs = False
    try:
        params = _inspect.signature(mod.named_modules).parameters
        has_varkw = any(p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values())
        supports_torch_kwargs = has_varkw or all(
            k in params for k in ("memo", "prefix", "remove_duplicate")
        )
    except (TypeError, ValueError):
        supports_torch_kwargs = False
    if supports_torch_kwargs:
        yield from mod.named_modules(
            memo=seen,
            prefix=prefix,
            remove_duplicate=remove_duplicate,
        )
        return
    for item in mod.named_modules():
        name, child = item if isinstance(item, tuple) and len(item) == 2 else ("", item)
        if child in seen:
            continue
        if remove_duplicate:
            seen.add(child)
        sub_prefix = prefix + ("." if prefix and name else "") + name
        yield (sub_prefix, child)


def _named_modules(self, memo=None, prefix="", remove_duplicate=True):
    """Torch's ``named_modules``, accepting memo/prefix/remove_duplicate."""
    seen = set() if memo is None else memo
    if (type(self)._iter_named_modules is not jt.Module._iter_named_modules
            or "_iter_named_modules" in vars(self)):
        modules = self._iter_named_modules(memo=seen if remove_duplicate else None)
        for item in modules:
            if isinstance(item, tuple) and len(item) == 2:
                name, mod = item
            else:
                name, mod = "", item
            if not remove_duplicate and mod in seen:
                continue
            yield (prefix + ("." if prefix and name else "") + name, mod)
        return
    todo = [(prefix, self, True)]
    ancestors = set()
    walk_children = _WALK_CHILDREN
    while todo:
        cur_prefix, current, is_root_step = todo.pop()
        if is_root_step is None:
            ancestors.remove(id(current))
            continue
        if not isinstance(current, jt.Module):
            continue
        cid = id(current)
        if cid in ancestors:
            continue
        if not is_root_step and _has_custom_named_modules(current):
            yield from _delegate_custom_named_modules(
                current, seen, cur_prefix, remove_duplicate
            )
            continue
        if current in seen:
            continue
        if remove_duplicate:
            seen.add(current)
        children_fn = walk_children.get(type(current).dfs)
        if children_fn is None:
            for item in current._iter_named_modules(memo=None):
                name, mod = item if isinstance(item, tuple) and len(item) == 2 else ("", item)
                if mod is not current:
                    if mod in seen:
                        continue
                    if remove_duplicate:
                        seen.add(mod)
                sub_prefix = cur_prefix + ("." if cur_prefix and name else "") + name
                yield (sub_prefix, mod)
            continue
        yield (cur_prefix, current)
        child_pairs = children_fn(current)
        if child_pairs:
            dot = cur_prefix + "." if cur_prefix else ""
            ancestors.add(cid)
            todo.append(("", current, None))
            for key, child in reversed(child_pairs):
                todo.append((dot + str(key), child, False))


# torch's Module.load_state_dict(state, strict=True, assign=False) accepts a
# `strict` kwarg and returns a namedtuple(missing_keys, unexpected_keys);
# jittor's takes only `params` and returns None. Wrap for torch callers
# (peft's set_peft_model_state_dict passes strict=False).
_IncompatibleKeys = _collections.namedtuple(
    "IncompatibleKeys", ["missing_keys", "unexpected_keys"])


def _find_state_owner(root, key):
    """Resolve a dotted state-dict key to ``(owner, leaf_name)``."""
    parts = str(key).split(".")
    obj = root
    for part in parts[:-1]:
        if isinstance(obj, nn.Sequential):
            if part in obj.layers:
                obj = obj.layers[part]
            elif str(part).isdigit() and int(part) in obj.layers:
                obj = obj.layers[int(part)]
            elif hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                return None, None
        elif hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            return None, None
    return obj, parts[-1]


def _find_state_target(root, key):
    """Resolve a dotted state-dict key to the live attribute it names."""
    obj = root
    for part in str(key).split("."):
        if isinstance(obj, nn.Sequential):
            if part in obj.layers:
                obj = obj.layers[part]
            elif str(part).isdigit() and int(part) in obj.layers:
                obj = obj.layers[int(part)]
            elif hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                return None
        elif hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            return None
    return obj


def _state_source_to_var(value):
    """Coerce one state-dict value to a Jittor Var."""
    if isinstance(value, jt.Var):
        return value
    try:
        return jt.array(value.cpu().detach().numpy())
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _state_source_to_var: return jt.array(value.cpu().detach().numpy())", exc)
        return jt.array(value)


def _preserve_target_dtypes_for_load(root, state_dict, *, defer_upload=False):
    """Match source dtype and placement to the live destination."""
    # torch.load_state_dict(assign=False) copies checkpoint values into
    # existing parameters/buffers, preserving both destination dtype and
    # device. Jittor's native load replaces through update(), so normalize
    # both before delegating.
    if not isinstance(state_dict, dict):
        return state_dict
    converted = None
    from ...wrapper_subclass import is_wrapper_subclass
    for key, value in state_dict.items():
        target = _find_state_target(root, key)
        if not isinstance(target, jt.Var) or is_wrapper_subclass(target):
            continue
        if is_wrapper_subclass(value):
            continue
        src = _state_source_to_var(value)
        if not isinstance(src, jt.Var):
            continue
        if src.shape != target.shape:
            continue
        target_dtype = _jittor_dtype_name(target.dtype)
        if _jittor_dtype_name(src.dtype) != target_dtype:
            src = src.cast(target_dtype)
        target_backend = int(target.placement_backend)
        target_index = int(target.device_id)
        source_backend = int(src.placement_backend)
        source_index = int(src.device_id)
        if target_backend >= 0 and (
                source_backend != target_backend
                or (target_backend > 0 and source_index != target_index)):
            if target_backend == 0:
                src = _make_cpu_resident(src)
            elif not (defer_upload and source_backend == 0):
                src = _make_cuda_resident(
                    src, force=True, device=target.device)
        if src is value:
            continue
        if converted is None:
            converted = dict(state_dict)
        converted[key] = src
    return state_dict if converted is None else converted


def _load_fsdp_assigned_dtensor_state(root, state_dict, strict):
    """Gather DTensor values, then load them into FSDP's flat local shards."""
    if not isinstance(state_dict, dict):
        return None
    from jittor.compat import fsdp_hooks
    provider = fsdp_hooks.provider()
    if provider is None:
        return None
    owns_fsdp_parameter = any(
        getattr(_find_state_target(root, key), "_jittor_fsdp2_entry", None)
        is not None for key in state_dict)
    if not owns_fsdp_parameter or not any(
            getattr(value, "_dtensor_global_shape", None) is not None
            for value in state_dict.values()):
        return None

    # The shard owner consumes each DTensor as it writes that parameter.
    # Keeping even lazy gathers in a second dictionary pins every full value.
    provider._load_full_state_dict(
        root, state_dict, strict=strict, already_replicated=True)
    return _IncompatibleKeys([], [])


def _state_dict_key_diff(root, state_dict):
    """(missing, unexpected, mismatched) between a module and a state dict.

    This used to be nothing at all: the wrapper returned
    ``_IncompatibleKeys([], [])`` unconditionally, so ``strict=True`` --
    the whole point of which is to reject a checkpoint that does not match
    the model -- accepted a checkpoint with every key wrong and left the
    model at its random initialisation without a word.
    """
    own = {}
    try:
        # Loading validates the registered namespace after pre-hooks. Export
        # hooks and subclass ``state_dict`` overrides may intentionally present
        # extra metadata or portable checkpoint keys that are stripped before
        # delegating to ``super().load_state_dict(...)``.
        with root._state_dict_hook_scope(False):
            for name, value in jt.Module.state_dict(root).items():
                own[str(name)] = value
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _state_dict_key_diff: for name, value in root.state_dict().items():", exc)
        return [], [], []
    given = list(state_dict.keys()) if hasattr(state_dict, "keys") else []
    given_set = set(str(k) for k in given)
    missing = [k for k in own if k not in given_set]
    unexpected = [str(k) for k in given if str(k) not in own]
    mismatched = []
    for key in given:
        target = own.get(str(key))
        if not isinstance(target, jt.Var):
            continue
        src = state_dict[key]
        if is_lazy(src) and is_lazy(target):
            continue
        src_shape = getattr(src, "shape", None)
        if src_shape is None:
            continue
        if tuple(int(d) for d in src_shape) != tuple(int(d) for d in target.shape):
            mismatched.append((str(key), tuple(int(d) for d in src_shape),
                               tuple(int(d) for d in target.shape)))
    # torch never reports num_batches_tracked as missing for modules that
    # do not keep one; jittor's BatchNorm has no such buffer at all.
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    return missing, unexpected, mismatched


def _checkpoint_local_loader(module):
    loader = module._load_from_state_dict
    # The inherited native hook delegates back to load_state_dict. Use the
    # Torch per-module loader for native modules inside a Torch checkpoint.
    if getattr(loader, "__func__", None) is _ORIG_MODULE_LOAD_FROM_STATE_DICT:
        return _load_from_state_dict.__get__(module)
    return loader


def _load_state_dict(self, state_dict, strict=True, assign=False):
    """Torch's ``load_state_dict``: honours ``strict`` and returns the keys."""
    if assign or getattr(self, "_is_fsdp_module", False):
        fsdp_result = _load_fsdp_assigned_dtensor_state(
            self, state_dict, strict)
        if fsdp_result is not None:
            return fsdp_result
    return _load_state_dict_with_overrides(self, state_dict, strict, assign)


def _load_incompatible_keys(module, strict, missing, unexpected, errors):
    messages = list(errors)
    if strict and unexpected:
        keys = ", ".join('"%s"' % key for key in unexpected)
        messages.insert(0, f"Unexpected key(s) in state_dict: {keys}.")
    if strict and missing:
        keys = ", ".join('"%s"' % key for key in missing)
        messages.insert(0, f"Missing key(s) in state_dict: {keys}.")
    if messages:
        raise RuntimeError(
            "Error(s) in loading state_dict for %s:\n\t%s"
            % (type(module).__name__, "\n\t".join(messages)))
    return _IncompatibleKeys(missing, unexpected)


def _apply_loaded_parameters(self, state_dict, assign, recurse=True, *, _synced=False):
    if not recurse and not state_dict:
        return
    # preserve trainable flags: jittor assign can flip stop_grad
    def named_parameters():
        if recurse:
            return self.named_parameters()
        return self._named_vars("parameters", recurse=False)

    param_requires_grad = {}
    try:
        for name, parameter in named_parameters():
            param_requires_grad[name] = bool(parameter.requires_grad)
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _load_state_dict: read trainable parameters", exc)
    # A lazy-to-lazy checkpoint carries no tensor contents to copy.
    if any(is_lazy(value) for value in state_dict.values()):
        state_dict = {key: value for key, value in state_dict.items() if not is_lazy(value)}
    from ...wrapper_subclass import is_wrapper_subclass
    load_state = state_dict if assign else _preserve_target_dtypes_for_load(
        self, state_dict, defer_upload=True)
    if assign:
        from ...context import get_install_context
        remaining = {}
        param_cls = getattr(getattr(get_install_context(jt).target_namespace, "nn", None), "Parameter", None)
        for key, value in load_state.items():
            target = _find_state_target(self, key)
            if (is_wrapper_subclass(value) or is_wrapper_subclass(target)
                    or (isinstance(value, jt.Var) and isinstance(target, jt.Var))):
                owner, leaf = _find_state_owner(self, key)
                if owner is not None and leaf is not None:
                    assigned = value
                    owner_frontend = getattr(type(owner), "_nn_frontend_owner", None)
                    owner_param_cls = (
                        owner_frontend.Parameter if owner_frontend is not None else param_cls
                    )
                    is_param_slot = (
                        owner_param_cls is not None
                        and (
                            isinstance(target, owner_param_cls)
                            or leaf in vars(owner).get("_parameter_names", ())
                        )
                    )
                    if is_param_slot and isinstance(value, jt.Var):
                        target_requires_grad = bool(target.requires_grad)
                        if not isinstance(value, owner_param_cls):
                            assigned = owner_param_cls(value, requires_grad=target_requires_grad)
                        else:
                            assigned.requires_grad_(target_requires_grad)
                    setattr(owner, leaf, assigned)
                    continue
            remaining[key] = value
        load_state = remaining
    if not assign:
        # Native loading rebinds each holder. Torch's copying form preserves
        # allocations shared with flat optimizer buffers and detached aliases.
        # Pending clones/reads must observe the pre-load bytes, just as eager
        # Torch snapshots do. Synchronization orders execution without a host
        # device wait before the subsequent native buffer writes.
        if not _synced:
            jt.sync_all()
        remaining = {}
        for key, value in load_state.items():
            target = _find_state_target(self, key)
            if isinstance(target, jt.Var) and isinstance(value, jt.Var):
                # Loading copies values, without recording a differentiable
                # in-place update of this existing leaf. Native Module
                # parameters are plain Vars and have no Torch ``copy_`` method.
                with jt.no_grad():
                    if is_wrapper_subclass(target):
                        target.copy_(value)
                    else:
                        # Stage one host tensor at a time. Holding every upload
                        # in load_state doubles device memory for a CPU checkpoint.
                        if target.placement_backend > 0 and value.placement_backend == 0:
                            value = _make_cuda_resident(value, force=True, device=target.device)
                        if not target._copy_view_into(value):
                            target._copy_into(value)
            else:
                remaining[key] = value
        # Passing a copied target to the native loader would call update() on
        # that same holder and rebind its storage, losing detached aliases.
        load_state = remaining
    promoted_parameters = {}
    if assign:
        for name, value in load_state.items():
            parent, _, leaf = str(name).rpartition(".")
            owner = _find_state_target(self, parent) if parent else self
            if not isinstance(owner, nn.Module):
                continue
            previous = getattr(owner, leaf, None)
            if leaf not in owner._buffers:
                continue
            frontend_owner = getattr(type(owner), "_nn_frontend_owner", None)
            parameter_type = (frontend_owner.Parameter if frontend_owner is not None
                              else nn.Parameter)
            if not isinstance(previous, parameter_type):
                continue
            # Torch's assign path preserves a Parameter-valued destination's
            # type and grad flag, even when it was registered as a buffer.
            # Explicit parameter registration removes its old buffer role;
            # ordinary Tensor buffers keep the native loader's role handling.
            requires_grad = bool(previous.requires_grad)
            replacement = _state_source_to_var(value)
            if not isinstance(replacement, parameter_type):
                replacement = parameter_type(replacement, requires_grad=requires_grad)
            replacement.requires_grad = requires_grad
            owner.register_parameter(leaf, replacement)
            promoted_parameters[name] = requires_grad
    # Pre-hooks have already run, before validation and storage-preserving
    # copies. The native loader must not invoke them a second time.
    with self._state_dict_hook_scope(False):
        _ORIG_MODULE_LOAD_STATE_DICT(self, load_state)
    try:
        for name, parameter in named_parameters():
            if name in promoted_parameters:
                want_grad = promoted_parameters[name]
            elif name in param_requires_grad:
                want_grad = param_requires_grad[name]
            else:
                continue
            if is_wrapper_subclass(parameter):
                if bool(parameter.requires_grad) != want_grad:
                    parameter.requires_grad_(want_grad)
            elif want_grad and parameter.is_stop_grad():
                parameter.start_grad()
            elif not want_grad and not parameter.is_stop_grad():
                parameter.stop_grad()
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _load_state_dict: restore trainable parameters", exc)


def _direct_module_children(module):
    children_fn = _WALK_CHILDREN.get(type(module).dfs)
    if children_fn is not None and "dfs" not in module.__dict__:
        return [(str(k), c) for k, c in children_fn(module) if c is not None]
    return [(str(k), c) for k, c in module._modules.items() if c is not None]


def _load_state_dict_with_overrides(root, state_dict, strict, assign):
    from jittor._core.state_dict_hooks import apply_module_load_post

    if not isinstance(state_dict, _collections.abc.Mapping):
        raise TypeError(
            f"Expected state_dict to be dict-like, got {type(state_dict)}."
        )
    if not assign:
        jt.sync_all()
    metadata = getattr(state_dict, "_metadata", None)
    missing, unexpected, errors = [], [], []
    incompatible = _IncompatibleKeys(missing, unexpected)
    root_state = _collections.OrderedDict(state_dict)
    if metadata is not None:
        root_state._metadata = metadata
    ancestors = set()

    def load(module, local_state, prefix=""):
        mid = id(module)
        if mid in ancestors:
            return
        ancestors.add(mid)
        try:
            meta_key = prefix[:-1]
            local_metadata = {} if metadata is None else dict(metadata.get(meta_key, {}))
            if assign:
                local_metadata["assign_to_params_buffers"] = True
            local_metadata["_jt_load_synced"] = True
            _checkpoint_local_loader(module)(
                local_state,
                prefix,
                local_metadata,
                True,
                incompatible.missing_keys,
                incompatible.unexpected_keys,
                errors,
            )
            for name, child in _direct_module_children(module):
                child_prefix = prefix + name + "."
                child_state = _collections.OrderedDict(
                    (k, v) for k, v in local_state.items() if str(k).startswith(child_prefix)
                )
                load(child, child_state, child_prefix)
            apply_module_load_post(module, incompatible)
        finally:
            ancestors.remove(mid)

    load(root, root_state)
    return _load_incompatible_keys(
        root, strict, incompatible.missing_keys, incompatible.unexpected_keys, errors
    )


def _load_from_state_dict(self, state, prefix="", local_metadata=None, strict=True,
                          missing_keys=None, unexpected_keys=None, error_msgs=None):
    if missing_keys is None:
        return _ORIG_MODULE_LOAD_FROM_STATE_DICT(self, state, prefix)
    from ...wrapper_subclass import is_wrapper_subclass

    metadata = dict(local_metadata) if local_metadata is not None else {}
    synced = bool(metadata.pop("_jt_load_synced", False))
    apply_load_pre(self, state, prefix, metadata, strict, missing_keys, unexpected_keys, error_msgs)
    own_state = dict(self._named_vars("state", recurse=False, remove_duplicate=False))
    local_modules = dict(_direct_module_children(self))
    local_values = {}
    for name, target in own_state.items():
        key = prefix + name
        if key not in state:
            if strict and name != "num_batches_tracked":
                missing_keys.append(key)
            continue
        raw_val = state[key]
        if is_lazy(raw_val) and is_lazy(target):
            continue
        value = raw_val if is_wrapper_subclass(raw_val) else _state_source_to_var(raw_val)
        val_shape = getattr(value, "shape", None)
        if val_shape is not None and tuple(int(d) for d in val_shape) != tuple(int(d) for d in target.shape):
            error_msgs.append(
                f"size mismatch for {key}: copying a param with shape {list(val_shape)} "
                f"from checkpoint, the shape in current model is {list(target.shape)}.")
        else:
            local_values[name] = value
    if strict:
        for key in state:
            skey = str(key)
            if not skey.startswith(prefix):
                continue
            name, dot, _ = skey[len(prefix):].partition(".")
            if dot:
                if name not in local_modules and not isinstance(_find_state_target(self, name), nn.Module):
                    unexpected_keys.append(skey)
            elif name not in own_state:
                unexpected_keys.append(skey)
    _apply_loaded_parameters(
        self,
        local_values,
        metadata.get("assign_to_params_buffers", False),
        recurse=False,
        _synced=synced,
    )


# Register every trainable parameter as an autograd "leaf" the first time a
# module's params are enumerated. torch code reads param.grad only after
# enumerating params (optimizer construction, gradient clipping, gradcheck,
# manual inspection all call parameters()/named_parameters() first), so this
# is the reliable hook that lets the optimizer-free loss.backward() path
# populate param.grad. jittor params are trainable-by-default and
# almost never pass through the requires_grad setter, which is why the prior
# registry stayed empty (bert: 0/39 grads exposed). Enumeration is also the
# *leak-safe* hook: only declared parameters are captured -- never transient
# forward activations, which a Module.__setattr__ hook would wrongly retain
# and leak one Var per step. Idempotent (id-keyed); skips frozen params so
# their .grad stays None like torch.
def _register_leaf_params(params):
    """Record trainable parameters as backward leaves, idempotently."""
    try:
        reg = get_tensor_state(jt).leaf_params
        for p in params:
            if isinstance(p, jt.Var) and p.requires_grad:
                reg[id(p)] = p
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _register_leaf_params: register autograd leaves", exc,
                  "these parameters will not receive .grad from a "
                  "loss.backward() that runs without an optimizer")


def _parameter_map_get(self):
    override = vars(self).get("_torch_parameter_mapping_override")
    if override is not None:
        return override
    return _ORIG_MODULE_PARAMETER_MAP(self)


def _parameter_map_set(self, value):
    if not isinstance(value, _MutableMapping):
        raise TypeError("Module._parameters must be assigned a mutable mapping")
    object.__setattr__(self, "_torch_parameter_mapping_override", value)
    vars(self)["_parameters"] = value


def _parameters(self, recurse=True):
    """Torch's ``parameters()``: lazy generator over deduplicated module parameters."""
    if ("named_parameters" in vars(self)
            or type(self).named_parameters is not _named_parameters):
        for _, param in self.named_parameters(recurse=recurse):
            yield param
        return
    reg = get_tensor_state(jt).leaf_params
    it = self._iter_param_vars(recurse)
    try:
        first = next(it)
    except StopIteration:
        return
    vid = id(first)
    if vid not in reg:
        try:
            if isinstance(first, jt.Var) and first.requires_grad:
                reg[vid] = first
        except EXPECTED as exc:
            swallowed("torch/installers/nn.py _register_leaf_params: register autograd leaves", exc,
                      "these parameters will not receive .grad from a "
                      "loss.backward() that runs without an optimizer")
    yield first
    # Resumed past the first parameter: switch to the C++ fast collector so
    # full materializations (`list(model.parameters())`, optimizers, etc.)
    # avoid walking large module trees in Python while keeping `next()` lazy.
    fast = self._collect_param_vars_fast(
        recurse, reg, ParameterDictAdapter._var_attrs)
    if fast is not None:
        if type(fast) is list:
            items = fast
        else:
            items, missing = fast
            if missing:
                _register_leaf_params(missing)
        if items and items[0] is first:
            yield from items[1:]
            return
    for value in it:
        vid = id(value)
        if vid not in reg:
            try:
                if isinstance(value, jt.Var) and value.requires_grad:
                    reg[vid] = value
            except EXPECTED as exc:
                swallowed("torch/installers/nn.py _register_leaf_params: register autograd leaves", exc,
                          "these parameters will not receive .grad from a "
                          "loss.backward() that runs without an optimizer")
        yield value


def _materialize_parameters_fast(parameters):
    """Materialize an unstarted ``Module.parameters()`` generator via C++ fast path."""
    if (type(parameters) is _types.GeneratorType
            and parameters.gi_code is _parameters.__code__
            and parameters.gi_frame is not None
            and parameters.gi_frame.f_lasti <= 0
            and not getattr(parameters, "gi_suspended", False)):
        locs = parameters.gi_frame.f_locals
        owner = locs.get("self")
        recurse = locs.get("recurse", True)
        if (owner is not None
                and "named_parameters" not in vars(owner)
                and type(owner).named_parameters is _named_parameters):
            reg = get_tensor_state(jt).leaf_params
            fast = owner._collect_param_vars_fast(
                recurse, reg, ParameterDictAdapter._var_attrs)
            if fast is not None:
                parameters.close()
                if type(fast) is list:
                    return fast
                items, missing = fast
                if missing:
                    _register_leaf_params(missing)
                return items
    return list(parameters)


# Callable metadata only: the internal zeroing loop still walks live parameters.
_ZERO_GRAD_PARAMETERS = (_parameters, _parameters.__code__, _parameters.__defaults__)


# torch's Module.train(mode=True)/eval() take a mode arg; jittor's train()
# takes none. Wrap to accept it and toggle jittor's real training flag.
#
# The flag that controls layers like Dropout/BatchNorm is `is_train` -- an
# instance attribute read by jittor.nn.Dropout.execute. `is_training` is a
# *method* and `training` a *property*, so they must NEVER be assigned a
# bool (the old code did `m.is_training = False`, which both shadowed the
# method and failed to flip the flag the layers actually read). We set
# `is_train` recursively on every submodule. We deliberately do NOT touch
# parameter stop-grad state (torch's .eval() leaves requires_grad alone),
# so this is purely a mode flip with no gradient side effects.
def _set_is_train(self, mode):
    """Flat sweep of ``is_train`` over this module and its submodules."""
    mode = bool(mode)
    try:
        mods = self.modules() if hasattr(self, "modules") else [self]
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _set_is_train: mods = self.modules() if hasattr(self, 'modules') else ...", exc)
        mods = [self]
    for m in mods:
        try:
            m._set_training_mode(mode)
        except (AttributeError, TypeError) as exc:
            swallowed("torch/installers/nn.py _set_is_train: m.is_train = mode", exc)


def _named_children(self):
    """Torch's ``named_children()``: generator over deduplicated direct children."""
    memo = set()
    for name, module in self._modules.items():
        if module is not None and id(module) not in memo:
            memo.add(id(module))
            yield name, module


def _children(self):
    """Expose direct children as a fresh iterator without changing native traversal."""
    yield from jt.Module.children(self)


def _modules(self, remove_duplicate=True):
    """Expose this module and all submodules as a fresh iterator matching PyTorch."""
    for _, module in self.named_modules(remove_duplicate=remove_duplicate):
        yield module


def _module_apply_fn(self, fn):
    """Torch's ``Module.apply``: recursively apply ``fn`` to direct children then ``self``."""
    for module in self.children():
        module.apply(fn)
    fn(self)
    return self


_module_apply_fn.__name__ = "apply"
_module_apply_fn.__qualname__ = "Module.apply"


def _train(self, mode=True):
    """Torch's ``train(mode)``, recursing through each child's own ``train``."""
    # torch semantics: set this module's flag, then recurse into DIRECT
    # children calling each child's .train(mode) so overridden train()
    # methods run (e.g. e2cnn's R2Conv.train() rebuilds/discards its cached
    # filter; a flat is_train sweep silently bypasses it, leaving stale or
    # empty filters and zero output). For ordinary modules this is
    # behaviourally identical to the old flat sweep.
    if not isinstance(mode, bool):
        raise ValueError("training mode is expected to be boolean")
    if self.__dict__.get("is_train") is mode and _training_matches(self, mode):
        return self
    was_training = self.__dict__.get("is_train", True)
    try:
        self._set_training_mode(mode)
    except (AttributeError, TypeError) as exc:
        swallowed("torch/installers/nn.py _train: self.is_train = mode", exc)
    if was_training and not mode:
        # Waiting for the next compiled call would pin the training graph's
        # private workspace throughout an intervening validation pass.
        from ..compiler import _release_training_steps
        _release_training_steps(self)
    kids = None
    try:
        kids = list(self.children())
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _train: kids = list(self.children())", exc)
        kids = None
    if kids is None:
        _set_is_train(self, mode)          # fallback: flat sweep
        return self
    for child in kids:
        tr = getattr(child, "train", None)
        if callable(tr):
            try:
                tr(mode)
                continue
            except EXPECTED as exc:
                swallowed("torch/installers/nn.py _train: tr(mode)", exc)
        _set_is_train(child, mode)
    return self


_TRAIN_METHODS = {
    "train": _train, "children": _children, "dfs": jt.Module.dfs,
    "_set_training_mode": jt.Module._set_training_mode,
    "__getattribute__": object.__getattribute__,
}


def _training_matches(module, mode):
    from ...nn_modules import module_setattr
    from jittor.nn.modules.container import Sequential
    return jt.core._module_training_matches(
        module, mode, jt.Module, _TRAIN_METHODS,
        (module_setattr, ParameterDictAdapter.__setattr__, Sequential.__setattr__),
        Sequential.dfs)


def _eval(self):
    """Torch's ``eval()``: ``train(False)``, with no gradient side effects."""
    return self.train(False)


_MODULE_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_MODULE_CONVERTIBLE_DTYPES = _MODULE_FLOAT_DTYPES + ("complex64", "complex128")


def _module_cast_var_if_needed(v, ds, copy=False):
    """Cast ``v`` to ``ds``, or return it as-is when that is already its dtype."""
    if getattr(v, "_is_meta", False):
        if copy or _jittor_dtype_name(v.dtype) != ds:
            return _module_meta_placeholder(v, ds=ds, copy=copy)
        return v
    if copy or _jittor_dtype_name(v.dtype) != ds:
        if ds in ("float16", "bfloat16") and _jittor_dtype_name(v.dtype) in ("complex64", "complex128"):
            return v.cast("float32").cast(ds)
        return v.cast(ds)
    return v


def _module_meta_placeholder(v, ds=None, copy=False):
    """Build metadata-only storage through the installed Torch factory."""
    current_dtype = _jittor_dtype_name(v.dtype)
    if ds is not None and current_dtype not in _MODULE_CONVERTIBLE_DTYPES:
        ds = None
    target_dtype = ds if ds is not None else current_dtype
    if (getattr(v, "_is_meta", False) and not copy
            and target_dtype == current_dtype):
        return v
    target = get_install_context(jt).target_namespace
    return target.empty_like(
        v, dtype=dtype._registry[target_dtype], device="meta",
        requires_grad=bool(getattr(v, "requires_grad", not v.is_stop_grad())))


def _module_float_only_conversion(ds, v):
    """Convert only floating-point tensors to ``ds``, preserving complex/int/bool."""
    if hasattr(v, "is_floating_point"):
        is_float = bool(v.is_floating_point())
    else:
        is_float = _jittor_dtype_name(v.dtype) in _MODULE_FLOAT_DTYPES
    if not is_float:
        return v
    return _module_to_conversion(ds, None, False, v)


def _module_cast_float_dtype(self, ds):
    """Cast every floating-point parameter, buffer, and gradient of this module in place."""
    if ds is not None and ds in _MODULE_FLOAT_DTYPES:
        return self._apply(_functools.partial(_module_float_only_conversion, ds))
    return self


def _apply_native_module(module, convert):
    """Apply ``convert`` to a native ``jt.Module`` subtree, honoring child ``_apply``."""
    seen = set()
    for child in module.children():
        if id(child) in seen:
            continue
        seen.add(id(child))
        child_apply = getattr(child, "_apply", None)
        if callable(child_apply):
            child_apply(convert)
        else:
            _apply_native_module(child, convert)
    seen_vars = set()
    for _, value in module._named_vars("owned", recurse=False):
        if id(value) in seen_vars:
            continue
        seen_vars.add(id(value))
        if getattr(type(value), "_is_dtensor_class", False):
            moved = convert(value)
            if moved is not value:
                if (getattr(type(moved), "_is_dtensor_class", False)
                        and bool(getattr(value, "is_meta", False)) == bool(getattr(moved, "is_meta", False))):
                    _rebind_dtensor_inplace(value, moved, convert)
                else:
                    for attr, cur in list(vars(module).items()):
                        if cur is value:
                            object.__setattr__(module, attr, moved)
            continue
        moved = convert(value)
        if moved is not value:
            value._rebind_detached(moved)
            value._jittor_torch_meta = bool(
                getattr(moved, "_is_meta", False))
        gradient = getattr(value, "_torch_grad", None)
        if isinstance(gradient, jt.Var):
            new_gradient = convert(gradient)
            if new_gradient is not gradient:
                gradient._rebind_detached(new_gradient.detach())
                gradient._jittor_torch_meta = bool(
                    getattr(new_gradient, "_is_meta", False))
    return module


def _rebind_dtensor_inplace(target, replacement, convert):
    """Update a standalone DTensor Parameter in place while preserving object identity."""
    orig_rg = bool(getattr(target, "requires_grad", False))
    old_local = target._local_tensor
    new_local = replacement._local_tensor.detach()
    if hasattr(new_local, "_set_requires_grad_mirrored"):
        new_local._set_requires_grad_mirrored(orig_rg)
    elif orig_rg and new_local.is_stop_grad():
        new_local.start_grad()
    elif not orig_rg and not new_local.is_stop_grad():
        new_local.stop_grad()
    object.__setattr__(target, "_local_tensor", new_local)
    for attr in (
        "device_mesh", "placements", "_dtensor_device_mesh",
        "_dtensor_placements", "_dtensor_global_shape",
        "_dtensor_global_stride", "_dtensor_shape_inferred", "_spec",
    ):
        object.__setattr__(target, attr, getattr(replacement, attr))
    if orig_rg:
        jt.Var.start_grad(target)
    else:
        jt.Var.stop_grad(target)
    old_grad = getattr(old_local, "_torch_grad", None)
    if isinstance(old_grad, jt.Var):
        grad_dt = type(target)(
            old_grad, target.device_mesh, target.placements,
            _global_shape=None if target._dtensor_shape_inferred else target._dtensor_global_shape,
            _global_stride=target._dtensor_global_stride,
        )
        new_grad = convert(grad_dt)
        new_grad_local = (
            new_grad._local_tensor
            if getattr(type(new_grad), "_is_dtensor_class", False)
            else new_grad
        )
        if isinstance(new_grad_local, jt.Var):
            object.__setattr__(new_local, "_torch_grad", new_grad_local.detach())


def _module_apply(self, convert, recurse=True):
    """Convert registered tensors through each child's overridable protocol.

    Subclasses can own non-buffer state in ``_apply`` (for example metric
    accumulators). A flat modules() walk bypasses that state entirely.
    """
    if recurse:
        seen = set()
        for child in self.children():
            if id(child) not in seen:
                seen.add(id(child))
                child_apply = getattr(child, "_apply", None)
                if callable(child_apply):
                    child_apply(convert)
                else:
                    _apply_native_module(child, convert)
    return _module_replace_vars(self, convert, recurse=False)


def _module_replace_vars(self, convert, recurse=True):
    """Convert registered tensors, preserving parameter objects and gradients."""
    converted = {}
    try:
        modules = list(self.modules()) if recurse and hasattr(self, "modules") else [self]
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _module_replace_vars: modules = list(self.modules()) if hasattr(self, 'module...", exc)
        modules = [self]
    if not modules or modules[0] is not self:
        modules.insert(0, self)
    if getattr(type(self), "_frontend_tensor_type", None) is not None:
        for module in modules:
            # The role accessor also covers ParameterList/ParameterDict, whose
            # values do not live as ordinary public instance attributes.
            # Process parameters before buffers to match PyTorch's Module._apply.
            roles = tuple(module._var_roles())
            ordered_roles = (
                [entry for entry in roles if entry[2] == "parameter"]
                + [entry for entry in roles if entry[2] in ("buffer", "non_persistent_buffer")]
            )
            for name, value, role in ordered_roles:
                if "_jittor_fsdp2_entry" in vars(value):
                    _fsdp = _fsdp_hooks.provider()
                    if _fsdp is not None and _fsdp._apply_fsdp_param_var(
                            value, convert, role == "parameter"):
                        continue
                identity = id(value)
                is_dtensor = getattr(type(value), "_is_dtensor_class", False)
                if (role == "parameter" and identity in converted
                        and bool(value._is_meta) != bool(converted[identity]._is_meta)):
                    # Native _apply replaces each registered Parameter slot
                    # separately when crossing the meta/storage boundary.
                    identity = (identity, id(module), str(name))
                if identity not in converted:
                    replacement = convert(value)
                    if not isinstance(replacement, jt.Var):
                        raise TypeError(
                            "expected Tensor from Module._apply conversion, got %s"
                            % (type(replacement).__name__,)
                        )
                    if role == "parameter":
                        if (bool(value.requires_grad)
                                and _jittor_dtype_name(replacement.dtype) not in _MODULE_CONVERTIBLE_DTYPES):
                            raise RuntimeError(
                                "data set to a tensor that requires gradients must be "
                                "floating point or complex dtype"
                            )
                        parameter = value
                        if is_dtensor:
                            if replacement is not value:
                                crosses_meta = (
                                    bool(getattr(value, "is_meta", False) or value._is_meta)
                                    != bool(getattr(replacement, "is_meta", False) or replacement._is_meta)
                                )
                                if getattr(type(replacement), "_is_dtensor_class", False) and not crosses_meta:
                                    _rebind_dtensor_inplace(value, replacement, convert)
                                    replacement = value
                                else:
                                    param_cls = type(module)._nn_frontend_owner.Parameter
                                    replacement = param_cls(
                                        replacement, requires_grad=bool(value.requires_grad)
                                    )
                            else:
                                old_grad = getattr(value._local_tensor, "_torch_grad", None)
                                if isinstance(old_grad, jt.Var):
                                    grad_dt = type(value)(
                                        old_grad, value.device_mesh, value.placements,
                                        _global_shape=(
                                            None if value._dtensor_shape_inferred
                                            else value._dtensor_global_shape
                                        ),
                                        _global_stride=value._dtensor_global_stride,
                                    )
                                    new_grad = convert(grad_dt)
                                    new_grad_local = (
                                        new_grad._local_tensor
                                        if getattr(type(new_grad), "_is_dtensor_class", False)
                                        else new_grad
                                    )
                                    if isinstance(new_grad_local, jt.Var) and new_grad_local is not old_grad:
                                        object.__setattr__(
                                            value._local_tensor, "_torch_grad", new_grad_local.detach()
                                        )
                            parameter = replacement
                        else:
                            if replacement is not value:
                                is_wrapper = (
                                    getattr(value, "_torch_wrapper_meta", None) is not None
                                    or getattr(replacement, "_torch_wrapper_meta", None) is not None
                                )
                                crosses_meta = bool(value._is_meta) != bool(replacement._is_meta)
                                if is_wrapper or crosses_meta:
                                    param_cls = type(module)._nn_frontend_owner.Parameter
                                    replacement = param_cls(
                                        replacement, requires_grad=bool(value.requires_grad)
                                    )
                                else:
                                    # Retain detached leaf rebinding for real storage.
                                    on_cpu = replacement.location() == "cpu"
                                    value._rebind_detached(replacement.detach())
                                    if on_cpu:
                                        _make_cpu_resident(value, inplace=True)
                                    replacement = value
                            parameter = replacement
                            gradient = getattr(value, "_torch_grad", None)
                            if isinstance(gradient, jt.Var):
                                new_gradient = convert(gradient)
                                if bool(gradient._is_meta) != bool(new_gradient._is_meta):
                                    parameter._torch_grad = new_gradient
                                elif new_gradient is not gradient:
                                    # Rebind the gradient without writing through a view
                                    # that still points at the old storage.
                                    gradient._rebind_detached(new_gradient.detach())
                    elif replacement is not value:
                        for attribute in ("is_buffer", "persistent"):
                            if hasattr(value, attribute):
                                setattr(replacement, attribute, getattr(value, attribute))
                    converted[identity] = replacement
                replacement = converted[identity]
                if replacement is not value:
                    setattr(module, str(name), replacement)
        return self
    seen = set()
    for module in modules:
        mid = id(module)
        if mid in seen:
            continue
        seen.add(mid)
        attrs = []
        if hasattr(module, "params"):
            attrs.append(("params", getattr(module, "params")))
        attrs.append(("__dict__", getattr(module, "__dict__", {})))
        for _container_name, container in attrs:
            if not isinstance(container, dict):
                continue
            buffer_names = getattr(module, "_buffer_names", set())
            for name, value in list(container.items()):
                if isinstance(value, jt.Var):
                    if _container_name == "__dict__":
                        is_public_param = not (isinstance(name, str) and name.startswith("_"))
                        is_buffer = getattr(value, "is_buffer", False) or name in buffer_names
                        if not (is_public_param or is_buffer):
                            continue
                    vid = id(value)
                    if vid in converted:
                        new_value = converted[vid]
                    else:
                        new_value = convert(value)
                        converted[vid] = new_value
                        if new_value is not value:
                            try:
                                new_value.persistent = getattr(value, "persistent")
                            except (AttributeError, TypeError) as exc:
                                swallowed("torch/installers/nn.py _module_replace_vars: new_value.persistent = getattr(value, 'persistent')", exc)
                            try:
                                new_value.is_buffer = getattr(value, "is_buffer")
                            except (AttributeError, TypeError) as exc:
                                swallowed("torch/installers/nn.py _module_replace_vars: new_value.is_buffer = getattr(value, 'is_buffer')", exc)
                            try:
                                gradient = getattr(value, "_torch_grad", None)
                                if isinstance(gradient, jt.Var):
                                    new_gradient = convert(gradient)
                                    if new_gradient is not gradient:
                                        gradient.assign(new_gradient)
                                    new_value._torch_grad = gradient
                                elif hasattr(value, "_torch_grad"):
                                    new_value._torch_grad = gradient
                            except (AttributeError, TypeError) as exc:
                                swallowed("torch/installers/nn.py _module_replace_vars: new_value._torch_grad = getattr(value, '_torch_grad')", exc)
                            try:
                                if value.is_stop_grad() and not new_value.is_stop_grad():
                                    new_value.stop_grad()
                                elif (not value.is_stop_grad()) and new_value.is_stop_grad():
                                    new_value.start_grad()
                                    _torch_register_leaf(new_value)
                            except EXPECTED as exc:
                                swallowed("torch/installers/nn.py _module_replace_vars: if value.is_stop_grad() and not new_value.is_stop_grad():", exc)
                            try:
                                reg = get_tensor_state(jt).leaf_params
                                if vid in reg:
                                    reg.pop(vid, None)
                                    if not new_value.is_stop_grad():
                                        reg[id(new_value)] = new_value
                            except EXPECTED as exc:
                                swallowed("torch/installers/nn.py _module_replace_vars: reg = getattr(jt, '_torch_leaf_params', None)", exc)
                    if new_value is value:
                        continue
                    container[name] = new_value
    return self

def _invalid_module_to(args, kwargs):
    """Build PyTorch's ``to()`` overload mismatch ``TypeError``."""
    def typename(value):
        if isinstance(value, (dtype, device, memory_format)):
            return "torch." + type(value).__name__
        return type(value).__name__

    parts = [typename(arg) for arg in args]
    parts.extend(f"{key}={typename(kwargs[key])}" for key in reversed(kwargs))
    got = ", ".join(parts) + (", " if not args else "")
    tail = ("bool non_blocking = False, bool copy = False, *, "
            "torch.memory_format memory_format = None)\n")
    return TypeError(
        f"to() received an invalid combination of arguments - got ({got}), but expected one of:\n"
        f" * (torch.device device = None, torch.dtype dtype = None, {tail}"
        f" * (torch.dtype dtype, {tail}"
        f" * (Tensor tensor, {tail}"
    )


def _parse_module_to(args, kwargs):
    """Bind ``nn.Module.to`` overloads matching ``torch._C._nn._parse_to``."""
    options = dict(kwargs)
    has_copy = "copy" in options
    positional_bool_tensor = False
    if args:
        first = args[0]
        if isinstance(first, jt.Var) or isinstance(first, bool):
            fields = ("tensor", "non_blocking", "copy")
            positional_bool_tensor = isinstance(first, bool)
        elif (isinstance(first, dtype)
              or (type(first) is type and first in _PYTHON_SCALAR_DTYPES)):
            fields = ("dtype", "non_blocking", "copy")
        else:
            fields = ("device", "dtype", "non_blocking", "copy")
        if len(args) > len(fields):
            raise _invalid_module_to(args, kwargs)
        if fields[0] == "dtype" and ("device" in options or "tensor" in options):
            raise _invalid_module_to(args, kwargs)
        if fields[0] == "tensor" and ("device" in options or "dtype" in options):
            raise _invalid_module_to(args, kwargs)
        for name, value in zip(fields, args):
            if name in options:
                raise _invalid_module_to(args, kwargs)
            if name == "copy":
                has_copy = True
            options[name] = value

    if "tensor" in options:
        other = options.pop("tensor")
        if "device" in options or "dtype" in options:
            raise _invalid_module_to(args, kwargs)
        if isinstance(other, jt.Var):
            dev = other.device
            dt = dtype._registry[_jittor_dtype_name(other.dtype)]
        elif positional_bool_tensor and isinstance(other, bool):
            dev = device("cpu")
            dt = dtype._registry["bool"]
        else:
            raise _invalid_module_to(args, kwargs)
    else:
        dev = options.pop("device", None)
        dt = options.pop("dtype", None)

    non_blocking = options.pop("non_blocking", False)
    copy = options.pop("copy", False)
    fmt = options.pop("memory_format", None)

    if options or not isinstance(non_blocking, bool) or not isinstance(copy, bool):
        raise _invalid_module_to(args, kwargs)
    if fmt is not None and type(fmt) is not memory_format:
        raise _invalid_module_to(args, kwargs)
    if dt is not None:
        if type(dt) is type and dt in _PYTHON_SCALAR_DTYPES:
            dt = _PYTHON_SCALAR_DTYPES[dt]
        if not isinstance(dt, dtype):
            raise _invalid_module_to(args, kwargs)
    if dev is not None:
        if isinstance(dev, bool):
            raise _invalid_module_to(args, kwargs)
        if _is_index(dev):
            dev = _normalize_device_arg(dev, "torch.nn.Module.to")
        elif isinstance(dev, str):
            raw_dev = dev
            try:
                dev = _normalize_device_arg(raw_dev, "torch.nn.Module.to")
            except RuntimeError as exc:
                if "device type at start of device string" in str(exc):
                    raise RuntimeError("Invalid device string: %r" % (raw_dev,)) from None
                raise
        elif isinstance(dev, device) or isinstance(getattr(dev, "type", None), str):
            dev = _normalize_device_arg(dev, "torch.nn.Module.to")
        else:
            raise _invalid_module_to(args, kwargs)
    if has_copy:
        raise RuntimeError(".to() does not accept copy argument")
    return dev, dt, non_blocking, fmt


def _module_to_conversion(ds, dev, copy, v, memory_format_opt=None):
    """Convert one Var for ``_module_to``: dtype cast, residency, and memory format.

    Split out of ``_module_to`` so this file holds no closures; ``_module_to``
    hands the decoded conversion options over with a partial.
    """
    effective_fmt = (
        memory_format_opt
        if (memory_format_opt is not None and v.ndim in (4, 5))
        else None
    )
    if effective_fmt is CHANNELS_LAST and v.ndim != 4:
        raise RuntimeError("required rank 4 tensor to use channels_last format")
    if effective_fmt is CHANNELS_LAST_3D and v.ndim != 5:
        raise RuntimeError("required rank 5 tensor to use channels_last_3d format")
    if getattr(type(v), "_is_dtensor_class", False):
        is_meta = bool(getattr(v, "is_meta", False) or getattr(v, "_is_meta", False))
        target_meta = _device_type_name(dev) == "meta"
        if is_meta and dev is not None and not target_meta:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        target_ds = None
        if ds is not None and ds in _MODULE_CONVERTIBLE_DTYPES:
            if hasattr(v, "is_floating_point") and hasattr(v, "is_complex"):
                is_convertible = v.is_floating_point() or v.is_complex()
            else:
                is_convertible = _jittor_dtype_name(v.dtype) in _MODULE_CONVERTIBLE_DTYPES
            if is_convertible:
                target_ds = ds
        requested = {}
        if dev is not None:
            requested["device"] = dev
        if target_ds is not None:
            requested["dtype"] = dtype._registry[target_ds]
        if copy:
            requested["copy"] = True
        if effective_fmt is not None:
            requested["memory_format"] = effective_fmt
        if not requested:
            return v
        with jt.no_grad():
            return v.to(**requested)
    frontend_base = next(
        (base for base in reversed(type(v).__mro__)
         if "_frontend_backend" in vars(base)), jt.Var)
    if getattr(type(v), "to", None) is not getattr(frontend_base, "to", None):
        # Module.to applies each parameter's own Tensor.to protocol. Parameter
        # subtypes can convert their storage (for example, quantize it) there;
        # a direct native residency move would bypass that conversion.
        requested = {}
        if dev is not None:
            requested["device"] = dev
        if ds is not None:
            requested["dtype"] = dtype._registry[ds]
        if copy:
            requested["copy"] = True
        if effective_fmt is not None:
            requested["memory_format"] = effective_fmt
        return v.to(**requested)
    is_meta = getattr(v, "_is_meta", False)
    target_meta = _device_type_name(dev) == "meta"
    if is_meta and dev is not None and not target_meta:
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")
    out = v
    target_ds = None
    if ds is not None and ds in _MODULE_CONVERTIBLE_DTYPES:
        if hasattr(v, "is_floating_point") and hasattr(v, "is_complex"):
            is_convertible = v.is_floating_point() or v.is_complex()
        else:
            is_convertible = _jittor_dtype_name(v.dtype) in _MODULE_CONVERTIBLE_DTYPES
        if is_convertible:
            target_ds = ds
    if target_meta or (is_meta and dev is None and (target_ds is not None or effective_fmt is not None)):
        if frontend_base is jt.Var:
            # A native child has no Torch Tensor.to method.
            out = _module_meta_placeholder(v, ds=target_ds, copy=copy)
            if effective_fmt is not None:
                shape = tuple(int(d) for d in out.shape)
                src_strides = tuple(int(s) for s in out._storage_strides())
                target_strides = resolve_meta_strides(
                    shape, src_strides=src_strides, memory_format=effective_fmt,
                )
                if target_strides != src_strides:
                    out = jt.core.meta_to(out, _jittor_dtype_name(out.dtype), list(target_strides))
            return out
        requested = {}
        if target_meta:
            requested["device"] = dev
        if target_ds is not None:
            requested["dtype"] = dtype._registry[target_ds]
        if copy:
            requested["copy"] = True
        if effective_fmt is not None:
            requested["memory_format"] = effective_fmt
        with jt.no_grad():
            return v.to(**requested)
    if target_ds is not None:
        out = _module_cast_var_if_needed(out, target_ds, copy=copy)
    # A moved view must be rebound instead of assigning through its old storage.
    if _device_is_cpu(dev):
        out = _make_cpu_resident(out, inplace=out is v and getattr(v, "_base", None) is None)
    elif _device_is_cuda(dev):
        kind = _device_type_name(dev)
        # A bare .to("cuda")/.cuda() is the *current* device, as in torch --
        # `model_on_cuda1.cuda()` with current_device()==0 lands on cuda:0.
        # Resolve the full target once and pass it straight to the first copy
        # so unavailable backends fail cleanly and cross-card moves never stage
        # through card 0.
        idx = _cuda_index_of(dev)
        if idx is None:
            idx = current_accelerator_index()
        target_dev = device(kind, int(idx))
        inplace = out is v and getattr(v, "_base", None) is None
        out = _make_cuda_resident(out, force=True, inplace=inplace, device=target_dev)
    if effective_fmt is CONTIGUOUS_FORMAT:
        if not out._storage_is_contiguous():
            from jittor._core.var import device_scope_like
            with device_scope_like(out, prefer_reference=True), jt.no_grad():
                out = out.contiguous()
    elif effective_fmt is CHANNELS_LAST:
        if not is_channels_last(out):
            from jittor._core.var import device_scope_like
            with device_scope_like(out, prefer_reference=True), jt.no_grad():
                out = copy_channels_last(out)
    elif effective_fmt is CHANNELS_LAST_3D:
        if not is_channels_last_3d(out):
            from jittor._core.var import device_scope_like
            with device_scope_like(out, prefer_reference=True), jt.no_grad():
                out = copy_channels_last_3d(out)
    return out


def _module_to(self, *args, **kwargs):
    """Torch's ``Module.to``: cast floating/complex tensors, migrate residency, convert layout."""
    dev, dt, _non_blocking, convert_to_format = _parse_module_to(args, kwargs)
    ds = dt.name if dt is not None else None
    if ds is not None and ds not in _MODULE_CONVERTIBLE_DTYPES:
        raise TypeError(
            "nn.Module.to only accepts floating point or complex dtypes, "
            "but got desired dtype=%s" % (dt,)
        )
    dev_kind = _device_type_name(dev)
    if dev_kind in ("cuda", "npu"):
        from ...frontend import _placement_request
        _placement_request(jt, dev)
    if dev is not None or ds is not None or convert_to_format is not None:
        # `_apply` rebinds every parameter and buffer with ``.data = ...``;
        # outside a write scope each of those resolves its destination's
        # readers with a process-wide sync.  On the H3 video VAE (561
        # storages, 10.4 GiB) that made one `module.to(device)` take 14 s
        # where the copies alone are 0.9 s.
        from jittor.compat.torch.installers.tensor.method_api import (
            _optimizer_write_scope)
        with _optimizer_write_scope():
            return self._apply(
                _functools.partial(
                    _module_to_conversion, ds, dev, False,
                    memory_format_opt=convert_to_format,
                ))
    return self


def _module_empty_conversion(dev, value):
    owner = compatibility_owner(jt)
    if getattr(type(value), "_is_dtensor_class", False):
        local = value._local_tensor
        new_local = owner.empty_like(
            local, device=dev, requires_grad=bool(getattr(value, "requires_grad", False))
        )
        if not new_local._is_meta and not local._is_meta and local._mem_ptr_now:
            new_local.sync()
        return value._wrap_local_like(new_local)
    out = owner.empty_like(value, device=dev, requires_grad=not value.is_stop_grad())
    # EmptyOp is lazy. Allocate before _apply releases the old storage so
    # the allocator cannot hand its address straight back to this parameter.
    if not out._is_meta and not value._is_meta and value._mem_ptr_now:
        out.sync()
    return out


def _module_to_empty(self, *, device, recurse=True):
    """Allocate fresh parameters and buffers without copying their storage."""
    dev = None if device is None else _normalize_device_arg(device, "torch.nn.Module.to_empty")
    dev_kind = _device_type_name(dev)
    if dev_kind in ("cuda", "npu"):
        from ...frontend import _placement_request
        _placement_request(jt, dev)
    from jittor.compat.torch.installers.tensor.method_api import (
        _optimizer_write_scope)
    with _optimizer_write_scope():
        return self._apply(
            _functools.partial(_module_empty_conversion, dev), recurse=recurse)


_module_to_empty.__name__ = "to_empty"
_module_to_empty.__qualname__ = "Module.to_empty"


def _module_accelerator_device(kind, dev):
    """The device ``Module.cuda``/``Module.npu`` was asked for.

    torch's signature is ``cuda(device: int | torch.device | None)``. Only the
    ``int`` spelling used to be read: ``model.cuda(torch.device("cuda", 1))``
    and ``model.cuda("cuda:1")`` both fell through to a bare ``"cuda"``, which
    means "the current device", so the model landed on device 0 while the
    caller had named device 1 -- and nothing said so.
    """
    if dev is None:
        return kind
    if isinstance(dev, bool):
        raise TypeError("Module.%s(): a bool is not a device" % (kind,))
    if _is_index(dev):
        return device(kind, int(dev))
    if isinstance(dev, device):
        resolved = dev
    elif not isinstance(dev, str) and getattr(dev, "type", None) is not None:
        # A device object from another library (a real torch.device in a mixed
        # process); read its fields rather than its repr.
        resolved = device(dev.type, getattr(dev, "index", None))
    else:
        resolved = device(dev)
    if resolved.type != kind:
        raise ValueError("Expected a %s device, but got: %s" % (kind, dev))
    return resolved


def _module_cuda(self, dev=None):
    """Torch's ``Module.cuda``, optionally pinned to one device index."""
    return _module_to(self, _module_accelerator_device("cuda", dev))


def _module_npu(self, dev=None):
    """Torch's ``Module.npu``, optionally pinned to one device index."""
    return _module_to(self, _module_accelerator_device("npu", dev))


def _module_cpu(self):
    """Torch's ``Module.cpu``."""
    return _module_to(self, "cpu")


def _module_float(self):
    """Torch's ``Module.float``."""
    return _module_cast_float_dtype(self, "float32")


def _module_double(self):
    """Torch's ``Module.double``."""
    return _module_cast_float_dtype(self, "float64")


def _module_half(self):
    """Torch's ``Module.half``."""
    return _module_cast_float_dtype(self, "float16")


def _module_bfloat16(self):
    """Torch's ``Module.bfloat16``."""
    return _module_cast_float_dtype(self, "bfloat16")


# torch's zero_grad() clears each param's .grad so the next backward starts
# fresh; the optimizer-free backward path accumulates with += (matching
# torch), so a real reset is required. The prior no-op left grads silently
# accumulating across steps. Clear only this module's parameters; an
# optimizer can also own parameters belonging to other modules.
def _zero_grad_live_modules(root):
    """Read each registered child as reached, including later siblings."""
    pending = [iter((root,))]
    seen = {}
    while pending:
        for module in pending[-1]:
            if not isinstance(module, jt.Module) or id(module) in seen:
                continue
            seen[id(module)] = module
            if type(module).dfs not in _WALK_CHILDREN:
                # Retain custom traversal for modules that supply their own dfs.
                yield from _walk_modules(module)
                continue
            yield module
            pending.append(iter(module._modules.values()))
            break
        else:
            pending.pop()


def _zero_grad_live_params(self):
    """Snapshot only each module's own parameters before releasing gradients."""
    seen = {}
    for module in _zero_grad_live_modules(self):
        for _, param, role in module._var_roles():
            if role != "parameter" or id(param) in seen:
                continue
            # Hold the parameters as the public parameter view does, so
            # identities stay unique even if a callback removes a child.
            seen[id(param)] = param
            _register_leaf_params((param,))
            yield param


# The collector reads raw dictionaries. In particular, it cannot see instance
# overrides of the role methods or a child view supplied independently of dfs.
_ZERO_GRAD_SHADOWS = frozenset((
    "_var_roles", "_var_attrs", "dfs", "_collect_param_vars_fast",
    "_torch_parameter_mapping_override",
))
_ZERO_GRAD_METHODS = _ZERO_GRAD_SHADOWS | {"_modules", "__getattribute__", "__dict__", "__class__"}
_ZERO_GRAD_BASE = {name: vars(jt.Module).get(name, ...) for name in _ZERO_GRAD_METHODS}
_ZERO_GRAD_SEQ = {name: vars(nn.Sequential).get(name, ...) for name in _ZERO_GRAD_METHODS | {"layers"}}


def _zero_grad_plain_tree(root, frontend):
    """Check live storage without calling user descriptors or proxy lookups."""
    from jittor._core.module import _ModuleChildren, _ModuleVars

    base, seq, sequential_type = jt.Module, nn.Sequential, frontend.nn.Sequential
    for owner, methods in ((base, _ZERO_GRAD_BASE), (seq, _ZERO_GRAD_SEQ)):
        namespace = vars(owner)
        if any(namespace.get(k, ...) is not v for k, v in methods.items()):
            return False

    # A value with a custom __class__ can participate in the live isinstance
    # checks even though the native collector only sees its physical type.
    # Compare identities before hashing a class with a possible custom metaclass.
    ordinary = set(map(id, (int, float, str, bool, type(None), tuple, list, dict, set,
                            _collections.OrderedDict, _ModuleChildren, _ModuleVars,
                            frontend.Tensor, frontend.nn.Parameter)))
    todo = [root]
    seen = set()
    checked = set()
    while todo:
        module = todo.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        cls = type(module)
        if type(cls) is not type:
            return False
        sequential = cls is sequential_type
        if cls not in checked:
            for owner in cls.__mro__:
                if owner is base:
                    break
                if sequential and owner is seq:
                    continue
                if not _ZERO_GRAD_METHODS.isdisjoint(vars(owner)) or (
                        sequential and "layers" in vars(owner)):
                    return False
            checked.add(cls)
        attrs = vars(module)
        if type(attrs) is not dict or not _ZERO_GRAD_SHADOWS.isdisjoint(attrs):
            return False
        if sequential:
            layers = attrs.get("layers")
            if type(layers) is not dict and type(layers) is not _collections.OrderedDict:
                return False
            attrs = layers
        else:
            view = attrs.get("_modules")
            if view is not None and (type(view) is not _ModuleChildren or "values" in vars(view)):
                return False
        for value in attrs.values():
            kind = type(value)
            if id(kind) in ordinary:
                continue
            if type(kind) is not type or not issubclass(kind, base):
                return False
            todo.append(value)
    return True


def _zero_grad_fast_params(root):
    from ...optimizer_adam import _grad_slot_protocol_intact
    from ...tensor_object_state import TensorObjectState
    from ..tensor.autograd_api import _grad_get, _rg_get

    frontend = get_install_context(jt).target_namespace
    tensor, parameter = frontend.Tensor, frontend.nn.Parameter
    # Inspect raw descriptors before the shared protocol check can bind them.
    # Parameter normally inherits all three properties from Tensor.
    attrs = vars(tensor)
    grad, slot, requires = attrs.get("grad"), attrs.get("_torch_grad"), attrs.get("requires_grad")
    if (not {"grad", "_torch_grad", "requires_grad", "__getattribute__"}.isdisjoint(vars(parameter))
            or "__getattribute__" in attrs
            or type(grad) is not property or grad.fget is not _grad_get
            or type(requires) is not property or requires.fget is not _rg_get
            or type(slot) is not property or type(slot.fget) is not _types.FunctionType
            or type(slot.fset) is not _types.FunctionType):
        return None
    if not _grad_slot_protocol_intact(frontend, check_grad_setter=True):
        return None
    if not _zero_grad_plain_tree(root, frontend):
        return None
    fast = root._collect_param_vars_fast(True, get_tensor_state(jt).leaf_params)
    if fast is None:
        return None
    items, missing = (fast, ()) if type(fast) is list else fast
    for p in items:
        if type(p) is not tensor and type(p) is not parameter:
            return None
        state = vars(p).get("_torch_object_state")
        if state is not None and type(state) is not TensorObjectState:
            return None
    if missing:
        _register_leaf_params(missing)
    return items


def _sanitize_grad_for_zero(grad):
    """Clear autograd tracking before zeroing a retained gradient tensor."""
    if grad.requires_grad:
        if grad.grad_fn is not None:
            grad.detach_()
        else:
            grad.requires_grad_(False)


def _zero_grad(self, set_to_none=True):
    """Torch's ``zero_grad``: a real reset, honoring ``set_to_none``.

    ``set_to_none=False`` must leave ``.grad`` as an all-zero tensor of the same
    shape and dtype. Dropping it to None
    instead is silently wrong rather than loud: gradient clipping and gradient
    accumulation are both written as ``if p.grad is not None``, so every
    parameter gets skipped and no error is ever raised.
    """
    parameters = self.parameters
    original, code, defaults = _ZERO_GRAD_PARAMETERS
    stock = (type(parameters) is _types.MethodType
             and parameters.__self__ is self and parameters.__func__ is original
             and original.__code__ is code and original.__defaults__ is defaults)

    params = None
    if stock and set_to_none is True:
        from weakref import getweakrefcount
        from ...optimizer_adam import (
            _TENSOR_OBJECT_STATE,
            _clear_module_grad_slots,
            _grad_slot_protocol_intact,
        )
        from ...context import get_install_context
        from ...tensor_state import get_tensor_state
        frontend = get_install_context(jt).target_namespace
        if _grad_slot_protocol_intact(frontend, check_grad_setter=True):
            # The native collector avoids constructing a Python ParameterList
            # and its materialization wrapper on every training step.
            params = _zero_grad_fast_params(self)
            canonical = (frontend.Tensor, frontend.nn.Parameter)
            if params is not None:
                if not get_tensor_state(jt).active_optimizers:
                    to_clear = []
                    for p in params:
                        if type(p) not in canonical:
                            to_clear = None
                            break
                        attrs = p.__dict__
                        if "_jittor_fsdp2_entry" in attrs:
                            to_clear = None
                            break
                        state = attrs.get("_torch_object_state")
                        if state is None and "_torch_grad" not in attrs:
                            continue
                        if type(state) is not _TENSOR_OBJECT_STATE:
                            to_clear = None
                            break
                        grad = state.grad
                        if grad is not None:
                            if type(grad) not in canonical or getweakrefcount(grad):
                                to_clear = None
                                break
                            to_clear.append(state)
                    if to_clear is not None:
                        for state in to_clear:
                            state.grad = None
                        return None
                elif _clear_module_grad_slots(params, canonical):
                    return None
        # A setter or gradient finalizer may change the remaining tree.
        params = None

    if stock and set_to_none is False:
        params = _zero_grad_fast_params(self)
    if params is None:
        params = _zero_grad_live_params(self) if stock else parameters()

    pending = []
    for p in params:
        grad = getattr(p, "_torch_grad", None)
        if grad is None:
            continue
        if set_to_none is False:
            # Keep tensor identity and resolve pending readers in one batch.
            _sanitize_grad_for_zero(grad)
            pending.append(grad)
        elif set_to_none:
            # Let the setter release this gradient before advancing the walk.
            del grad
            p.grad = None
        else:
            # A custom truth test can inspect the preceding parameter.
            _sanitize_grad_for_zero(grad)
            grad.zero_()
    if pending:
        if _active_threads and any_torch_dispatch_mode_on_stack():
            for grad in pending:
                grad.zero_()
        else:
            from ..tensor.method_api import _api_zero_batch
            _api_zero_batch(pending)
    return None


def _buffers(self, recurse=True):
    """Torch's ``buffers()``: generator over module buffers, honoring ``recurse``."""
    for _, buf in self.named_buffers(recurse=recurse):
        yield buf


def _get_submodule(self, target):
    """Torch's ``get_submodule``, resolving a dotted path to an ``nn.Module``."""
    if target == "":
        return self
    mod = self
    for item in target.split("."):
        if not hasattr(mod, item):
            raise AttributeError(
                mod._get_name() + " has no attribute `" + item + "`"
            )
        mod = getattr(mod, item)
        if not isinstance(mod, jt.Module):
            raise AttributeError("`" + item + "` is not an nn.Module")
    return mod


def _set_submodule(self, target, module, strict=False):
    """Replace or add a child module at a dotted path."""
    if target == "":
        raise ValueError("Cannot set the submodule without a target name!")
    if not isinstance(module, jt.Module):
        raise ValueError(
            "`module` is not an nn.Module, found %s" % (type(module),)
        )
    atoms = target.split(".")
    if len(atoms) == 1:
        parent = self
    else:
        parent = self.get_submodule(".".join(atoms[:-1]))
    leaf = atoms[-1]
    if strict and not hasattr(parent, leaf):
        raise AttributeError(
            parent._get_name() + " has no attribute `" + leaf + "`"
        )
    if hasattr(parent, leaf):
        previous = getattr(parent, leaf)
        if not isinstance(previous, jt.Module):
            raise AttributeError("`" + leaf + "` is not an nn.Module")
    setattr(parent, leaf, module)


def _get_parameter(self, target):
    """Torch's ``get_parameter``: a parameter, never a buffer."""
    module_path, _, param_name = target.rpartition(".")
    mod = self.get_submodule(module_path)
    if not hasattr(mod, param_name):
        raise AttributeError(
            mod._get_name() + " has no attribute `" + param_name + "`"
        )
    v = getattr(mod, param_name)
    # `requires_grad` cannot classify it -- a buffer registered from a torch
    # factory is not stop_grad either, so asking that question returned
    # buffers from `get_parameter`, which torch answers with AttributeError.
    # The leaf module's own registry is authoritative. A global
    # named_parameters() lookup deduplicates tied weights, so a valid alias
    # such as lm_head.weight disappears behind embed_tokens.weight.
    parameters = getattr(mod, "_parameters", {})
    if (isinstance(v, jt.Var) and param_name in parameters
            and parameters[param_name] is v):
        return v
    raise AttributeError("`" + param_name + "` is not an nn.Parameter")


def _get_buffer(self, target):
    """Torch's ``get_buffer``: a registered buffer (including ``None``), never a parameter."""
    module_path, _, buffer_name = target.rpartition(".")
    mod = self.get_submodule(module_path)
    if not hasattr(mod, buffer_name):
        raise AttributeError(
            mod._get_name() + " has no attribute `" + buffer_name + "`"
        )
    v = getattr(mod, buffer_name)
    buffers = getattr(mod, "_buffers", {})
    if buffer_name in buffers and buffers[buffer_name] is v:
        return v
    raise AttributeError("`" + buffer_name + "` is not a buffer")


def _register_parameter(self, name, param):
    """Torch's ``register_parameter``: an explicit "this is a parameter"."""
    # This is torch's explicit "this attribute is a parameter" call, so
    # it carries the same weight as wrapping the value in nn.Parameter --
    # a torch-authored class otherwise only registers by that wrapper, and
    # the value handed here need not have gone through it (vLLM builds its
    # typed ModelWeightParameter through its own metaclass __call__).
    if not self.__dict__.get("_native_parameter_construction", False):
        if not isinstance(name, str):
            raise TypeError(
                f"parameter name should be a string. Got {type(name).__name__}"
            )
        if "." in name:
            raise KeyError('parameter name can\'t contain "."')
        if name == "":
            raise KeyError('parameter name can\'t be empty string ""')
        if (hasattr(self, name)
                and name not in self.__dict__.get("_parameter_names", ())
                and name not in self._parameters):
            raise KeyError(f"attribute '{name}' already exists")
    if param is not None and not isinstance(param, jt.Var):
        raise TypeError("registered parameter must be a tensor or None")
    self.__dict__.setdefault("_parameter_names", set()).add(name)
    self.__dict__.setdefault("_non_parameter_names", set()).discard(name)
    self.__dict__.setdefault("_buffer_names", set()).discard(name)
    self.__dict__.setdefault("_non_persistent_buffer_names", set()).discard(name)
    object.__setattr__(self, name, param)


def _register_buffer(self, name, tensor=None, persistent=True, **kwargs):
    """Torch's ``register_buffer`` with PyTorch name/collision validation."""
    if tensor is None and "value" in kwargs:
        tensor = kwargs.pop("value")
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(
            "register_buffer() got an unexpected keyword argument '%s'" % unexpected
        )
    if not self.__dict__.get("_native_parameter_construction", False):
        if not isinstance(name, str):
            raise TypeError(
                f"buffer name should be a string. Got {type(name).__name__}"
            )
        if "." in name:
            raise KeyError('buffer name can\'t contain "."')
        if name == "":
            raise KeyError('buffer name can\'t be empty string ""')
        if (hasattr(self, name)
                and name not in self.__dict__.get("_buffer_names", ())
                and name not in self._buffers):
            raise KeyError(f"attribute '{name}' already exists")
    if tensor is not None and not isinstance(tensor, jt.Var):
        raise TypeError(
            f"cannot assign '{type(tensor).__name__}' object to buffer "
            f"'{name}' (torch Tensor or None required)"
        )
    return _ORIG_MODULE_REGISTER_BUFFER(self, name, tensor, persistent=persistent)


def _add_module(self, name, module):
    """Torch's ``add_module`` with PyTorch name/type/collision validation."""
    if not isinstance(module, jt.Module) and module is not None:
        raise TypeError(f"{type(module).__name__} is not a Module subclass")
    if not isinstance(name, str):
        raise TypeError(f"module name should be a string. Got {type(name).__name__}")
    if not self.__dict__.get("_native_parameter_construction", False):
        if hasattr(self, name) and name not in self._modules:
            raise KeyError(f"attribute '{name}' already exists")
        if "." in name:
            raise KeyError(f'module name can\'t contain ".", got: {name}')
        if name == "":
            raise KeyError('module name can\'t be empty string ""')
    return _ORIG_MODULE_ADD_MODULE(self, name, module)


def _share_memory_tensor(value):
    """Move a single parameter or buffer tensor into shared memory."""
    return value.share_memory_()


def _module_share_memory(self):
    """Torch's ``Module.share_memory``: move parameters and buffers to shared memory."""
    return self._apply(_share_memory_tensor)


_module_share_memory.__name__ = "share_memory"
_module_share_memory.__qualname__ = "Module.share_memory"


def _module_type_conversion(dst_type, value):
    """Convert one parameter or buffer via ``Tensor.type(dst_type)``."""
    return value.type(dst_type)


def _module_type(self, dst_type):
    """Torch's ``Module.type``: cast parameters and buffers to ``dst_type``."""
    return self._apply(_functools.partial(_module_type_conversion, dst_type))


_module_type.__name__ = "type"
_module_type.__qualname__ = "Module.type"


def _replicate_for_data_parallel(self):
    """Torch's ``Module._replicate_for_data_parallel`` shallow replica helper."""
    replica = self.__new__(type(self))
    replica.__dict__ = self.__dict__.copy()
    for view_key in ("_parameters", "_buffers", "_modules", "_torch_parameter_mapping_override"):
        replica.__dict__.pop(view_key, None)
    for set_key in (
        "_parameter_names",
        "_non_parameter_names",
        "_buffer_names",
        "_non_persistent_buffer_names",
        "_module_none_names",
    ):
        names = replica.__dict__.get(set_key)
        if isinstance(names, set):
            replica.__dict__[set_key] = names.copy()
    if isinstance(self, jt.nn.Sequential) and isinstance(replica.__dict__.get("layers"), dict):
        copied_layers = replica.__dict__["layers"].copy()
        replica.__dict__["layers"] = copied_layers
        replica.__dict__["_modules"] = copied_layers
    if isinstance(self, (ParameterListAdapter, ParameterDictAdapter)):
        values = replica.__dict__.get("_values")
        if isinstance(values, list):
            replica.__dict__["_values"] = list(values)
            replica.__dict__.setdefault("_non_parameter_names", set()).update(
                str(index) for index in range(len(values))
            )
        elif isinstance(values, dict):
            replica.__dict__["_values"] = values.copy()
            replica.__dict__.setdefault("_non_parameter_names", set()).update(values.keys())
    for param_name in tuple(self._parameters):
        replica.__dict__.pop(param_name, None)
    if "_parameter_names" in replica.__dict__:
        replica.__dict__["_parameter_names"] = set()
    replica._is_replica = True
    _ = replica._parameters
    _ = replica._buffers
    _ = replica._modules
    return replica


# torch's nn.Module keeps `_non_persistent_buffers_set`, a set of the
# *immediate* (non-recursive) buffer attribute names that were registered
# with persistent=False. transformers' from_pretrained reads it via
# `named_non_persistent_buffers()` (parent._non_persistent_buffers_set).
# jittor instead tags each buffer Var with `.persistent`; derive the set
# from that. It's a property so it stays correct as buffers are (de)added.
def _nonpersist_set(self):
    """The immediate buffer names registered with ``persistent=False``.

    Read from the names the module tracks, not from per-Var tags: those tags
    are lost the moment a buffer Var is replaced (a dtype cast, a weight
    load), which is exactly why ``Module.register_buffer`` keeps
    ``_non_persistent_buffer_names`` instead.
    """
    return set(self.__dict__.get("_non_persistent_buffer_names", ()))


# Fidelity for the promoted Module methods. Every entry is APPROXIMATE: these
# wrap jittor's own Module, whose parameter/buffer bookkeeping is attribute-based
# rather than torch's ordered `_parameters`/`_buffers` dicts, so ordering and
# edge-case reporting can differ even where values agree. Only claim EXACT with
# evidence, per the cohort-promotion skill.
register_fidelity(
    "torch.nn.Module.execute", _execute, Fidelity.APPROXIMATE,
    "Routes to a torch-style forward() when the subclass defines one, else to "
    "jittor's execute(). Hooks fire in registration order. Does not implement "
    "torch's full _call_impl (no global forward pre-hooks, no __torch_function__ "
    "dispatch).")
register_fidelity(
    "torch.nn.Module.named_parameters", _named_parameters, Fidelity.APPROXIMATE,
    "Yields (name, Var) for trainable Vars reachable by attribute walk. "
    "recurse=, prefix= and remove_duplicate= honored. Order follows attribute "
    "definition order, which matches "
    "torch for modules built in __init__ but is not guaranteed for modules "
    "assembled dynamically.")
register_fidelity(
    "torch.nn.Module.named_buffers", _named_buffers, Fidelity.APPROXIMATE,
    "Yields (name, Var) for buffer-tagged Vars, including non-persistent ones, "
    "matching torch. Buffer identity comes from jittor's .is_buffer tag rather "
    "than a separate _buffers dict.")
register_fidelity(
    "torch.nn.Module.named_modules", _named_modules, Fidelity.APPROXIMATE,
    "Yields ('', self) first then descendants, as torch does. memo= and "
    "remove_duplicate= are honored. Container children are enumerated through "
    "jittor's named_modules, so ordering within a ModuleList follows insertion.")
register_fidelity(
    "torch.nn.Module.load_state_dict", _load_state_dict, Fidelity.APPROXIMATE,
    "Returns a namedtuple with missing_keys/unexpected_keys like torch, and "
    "preserves each target parameter's existing dtype so loading a float32 "
    "checkpoint into a half module stays half. assign= is accepted but always "
    "copies into the existing Var so parameter identity survives.")
register_fidelity(
    "torch.nn.Module.parameters", _parameters, Fidelity.APPROXIMATE,
    "Returns a lazy generator over module parameters that also registers "
    "trainable parameters as autograd leaves as they are yielded, matching "
    "PyTorch's single-pass iterator semantics.")
register_fidelity(
    "torch.nn.Module.train", _train, Fidelity.APPROXIMATE,
    "Sets is_train recursively and returns self. Does not distinguish torch's "
    "per-module training flag from jittor's is_train, which some jittor-native "
    "layers read directly.")
register_fidelity(
    "torch.nn.Module.eval", _eval, Fidelity.APPROXIMATE,
    "Equivalent to train(False); returns self. Same caveat as train().")
register_fidelity(
    "torch.nn.Module._apply", _module_apply, Fidelity.APPROXIMATE,
    "Recursively invokes child _apply overrides and converts registered "
    "parameters, their gradients and buffers while preserving parameter "
    "identity. Does not implement Torch future swap/set-data policies.")
register_fidelity(
    "torch.nn.Module.to", _module_to, Fidelity.APPROXIMATE,
    "In place like torch: casts floating/complex Vars (integer buffers "
    "survive to(float64)), migrates residency for cpu/cuda/npu, converts "
    "4D/5D memory_format layouts, and validates overloads, keeping parameter "
    "object identity so a live optimizer or state_dict stays valid. "
    "non_blocking= is accepted and ignored; supports cpu/cuda/npu and "
    "metadata-only meta tensors.")
register_fidelity(
    "torch.nn.Module.to_empty", _module_to_empty, Fidelity.APPROXIMATE,
    "Reallocates parameters and buffers without copying values. device=None "
    "keeps each tensor on its own device. Follows native meta Parameter replacement and recurse= policy.")
register_fidelity(
    "torch.nn.Module.cuda", _module_cuda, Fidelity.APPROXIMATE,
    "Delegates to to(); a bare .cuda() keeps a parameter on the device it is "
    "already on rather than forcing device 0.")
register_fidelity(
    "torch.nn.Module.zero_grad", _zero_grad, Fidelity.APPROXIMATE,
    "Honors set_to_none: True (the torch default) clears .grad to None, False "
    "leaves an all-zero tensor of the same shape and dtype. Also forwards to a "
    "bridged optimizer's zero_grad when one is active. Returns None.")


def _module_extra_repr(self):
    """Return Torch Module's empty default without inspecting its initializer."""
    return ""


def _linear_training_dispatch_state(nn, dispatch):
    """Live owners for the native small CUDA training product, or None."""
    import importlib
    import inspect

    linear = importlib.import_module("jittor.nn.functional.linear")
    modules = importlib.import_module("jittor.nn.modules.linear")
    if (dispatch._NATIVE_SELECT is not jt.core._kernel_select
            or modules.Linear.execute is not modules._NATIVE_LINEAR_EXECUTE):
        return None
    missing = object()
    checks = list(linear._NATIVE_LINEAR_BINDINGS)
    checks.extend((
        (vars(modules), "linear", linear._NATIVE_LINEAR_FUNCTION),
        (vars(jt.nn), "matmul_transpose",
         linear._NATIVE_LINEAR_MATMUL_TRANSPOSE),
        (vars(dispatch), "_NATIVE_SELECT", jt.core._kernel_select),
        (vars(dispatch), "_kernels", dispatch._kernels),
    ))
    # Other providers must execute their own predicates exactly once. Inspect
    # immutable registration tuples without speculatively calling a predicate.
    for name, implementation, supports in linear._NATIVE_LINEAR_KERNELS:
        key = (name, "cuda")
        entries = dispatch._kernels.get(key, ())
        if len(entries) != 1:
            return None
        entry = entries[0]
        if (entry.implementation is not implementation or entry.supports is not supports
                or entry.priority != 0 or entry.runtime_modes is not None
                or (entry.dtypes is not None and "float32" not in entry.dtypes)):
            return None
        checks.append((dispatch._kernels, key, entries))
        key = (name, "*")
        entries = dispatch._kernels.get(key, missing)
        if entries is not missing and entries:
            return None
        checks.append((dispatch._kernels, key, entries))
    tensor_type = getattr(nn.Module, "_frontend_tensor_type", None)
    if tensor_type is None:
        return None
    types = (jt.Var, tensor_type, nn.Parameter)
    attributes = ("dtype", "shape", "requires_grad", "placement_backend",
                  "_storage_is_contiguous", "__add__", "__radd__",
                  "__getattribute__", "__torch_function__",
                  "_frontend_native_requires_grad", "_frontend_tensor_type")
    type_checks = tuple(
        (cls, name, inspect.getattr_static(cls, name, missing))
        for cls in types for name in attributes
    )
    return (tuple(checks), type_checks, types,
            inspect.getattr_static(nn.Module, "__getattribute__"), missing)


def _rocm_bfloat16_rms_state(nn, dispatch, kernels):
    """Guard the stock hooks and the round-before-weight HIP registration."""
    import inspect
    from jittor.backends.rocm.kernels import rms_norm

    registry = dispatch._kernels
    inference = ('nn.rms_norm.inference', 'rocm')
    entries = registry.get(inference, ())
    if (len(entries) != 1 or entries[0].implementation is not kernels._rms_norm
            or entries[0].supports is not kernels._supports_rms_norm
            or entries[0].runtime_modes is not None
            or entries[0].dtypes != frozenset(('float16', 'bfloat16', 'float32'))):
        return None
    checks = [(registry, inference, entries)]
    training = ('nn.rms_norm.training', 'rocm')
    training_entries = registry.get(training)
    if training_entries:
        from jittor.backends.rocm.kernels import rms_norm_training
        if (len(training_entries) != 1
                or training_entries[0].implementation is not kernels._rms_norm_training
                or training_entries[0].supports is not kernels._supports_rms_norm_training
                or training_entries[0].runtime_modes is not None
                or training_entries[0].dtypes != frozenset(('float16', 'bfloat16', 'float32'))):
            return None
        checks.extend((vars(rms_norm_training), name, getattr(rms_norm_training, name)) for name in (
            'supports_training', '_supports', '_output_requires_grad'))
    checks.append((registry, training, training_entries))
    for key in (('nn.rms_norm.training', '*'), ('nn.rms_norm.inference', '*')):
        if registry.get(key):
            return None
        checks.append((registry, key, registry.get(key)))
    hooks = vars(_backend_hooks)
    checks.extend((hooks, name, hooks.get(name)) for name in (
        '__getattr__', '_OPERATIONS', '_CALLS', '_is_registered', 'dispatch_context',
        'registered_kernel', 'try_dispatch'))
    # Direct names on the hook module would take precedence over __getattr__.
    checks.extend((hooks, name, None) for name in ('rms_norm_cuda', 'rms_norm_training_cuda'))
    checks.extend((vars(dispatch), name, getattr(dispatch, name)) for name in (
        '_kernels', 'try_dispatch', 'registered_kernel', 'dispatch_context', 'select_kernel', '_NATIVE_SELECT'))
    checks.extend((vars(rms_norm), name, getattr(rms_norm, name)) for name in (
        'supported', '_supported', 'rms_norm', '_rms_norm', '_source'))
    checks.append((globals(), '_jittor_dtype_name', _jittor_dtype_name))
    hook_entries = []
    for name, operation in (('rms_norm_cuda', 'nn.rms_norm.inference'),
                            ('rms_norm_training_cuda', 'nn.rms_norm.training')):
        operations, calls = _backend_hooks._OPERATIONS, _backend_hooks._CALLS
        registered_name, call = operations.get(name), calls.get(name)
        if (type(registered_name) is not str or registered_name != operation
                or type(call) is not _backend_hooks._HookCall or call._operation != operation):
            return None
        hook_entries.extend(((operations, name, registered_name), (calls, name, call)))
    tensor = nn.Module._frontend_tensor_type
    parameter = nn.Parameter
    tensor_slots, parameter_slots = (tuple(inspect.getattr_static(kind, name) for name in ('dtype', 'shape'))
                                     for kind in (tensor, parameter))
    return (tuple(checks), kernels._rms_norm, tensor, parameter, tensor_slots, parameter_slots,
            type(_backend_hooks), _backend_hooks._HookCall, _backend_hooks._HookCall.__call__,
            tuple(hook_entries), rms_norm._source)


def _rocm_linear_dispatch_bindings(dispatch):
    """Live owners for the no-grad ROCm dense Linear shortcut."""
    import importlib
    from jittor.backends.rocm.libraries import install as rocm_libraries

    linear = importlib.import_module("jittor.nn.functional.linear")
    modules = importlib.import_module("jittor.nn.modules.linear")
    checks = []
    for op, implementation, supports in (
        ("linear_bias_accumulator", rocm_libraries._hipblas_linear_bias,
         rocm_libraries._supports_linear_bias),
        ("matmul", rocm_libraries._hipblas_matmul, rocm_libraries._supports_matmul),
    ):
        key = (op, "rocm")
        entries = dispatch._kernels.get(key, ())
        if (len(entries) != 1 or entries[0].implementation is not implementation
                or entries[0].supports is not supports):
            return None
        wildcard = (op, "*")
        wildcard_entries = dispatch._kernels.get(wildcard)
        if wildcard_entries:
            return None
        checks.extend(((dispatch._kernels, key, entries),
                       (dispatch._kernels, wildcard, wildcard_entries)))
    return linear._NATIVE_LINEAR_BINDINGS + (
        (vars(modules), "linear", linear._NATIVE_LINEAR_FUNCTION),
        (vars(jt.nn), "matmul_transpose", linear._NATIVE_LINEAR_MATMUL_TRANSPOSE),
        (vars(dispatch), "_NATIVE_SELECT", jt.core._kernel_select),
        (vars(dispatch), "_kernels", dispatch._kernels),
    ) + tuple(checks)


def _rocm_int8_dispatch_bindings(dispatch):
    import importlib
    from jittor.backends.rocm.libraries import install as rocm_libraries

    linear = importlib.import_module("jittor.nn.functional.linear")
    key, wildcard = ("int8_matmul", "rocm"), ("int8_matmul", "*")
    entries = dispatch._kernels.get(key, ())
    wildcard_entries = dispatch._kernels.get(wildcard)
    if (len(entries) != 1 or entries[0].implementation is not rocm_libraries._hipblas_int8_matmul
            or entries[0].supports is not rocm_libraries._supports_matmul or wildcard_entries):
        return None
    owners = tuple(entry for entry in linear._NATIVE_LINEAR_BINDINGS if entry[0] is vars(dispatch))
    return owners + (
        (vars(dispatch), "_NATIVE_SELECT", jt.core._kernel_select),
        (vars(dispatch), "_kernels", dispatch._kernels),
        (dispatch._kernels, key, entries),
        (dispatch._kernels, wildcard, wildcard_entries),
    )


def _bind_rocm_silu_provider(nn):
    """Keep the registered lazy provider; accelerate its dense no-grad body."""
    import inspect
    from jittor._runtime import step_capture
    from jittor.backends.rocm.kernels import hard_activation, pointwise

    # The provider can be shared by multiple frontends. Do not stack bindings.
    fallback = hard_activation.silu
    if (not inspect.isfunction(fallback)
            or fallback.__module__ != hard_activation.__name__
            or fallback.__name__ != 'silu'):
        return
    if jt.code is not jt._native_code:
        return
    checks = [(vars(module), name, getattr(module, name))
              for module, names in (
                  (jt, ('code', '_native_code')),
                  (step_capture, ('tracing',)),
                  (pointwise, ('activation', '_code', '_source', '_output_requires_grad',
                               '_stop_grad_outputs')),
              ) for name in names]
    attrs = ('dtype', 'shape', 'numel', '_storage_is_contiguous', '_storage_offset',
             'stop_grad', 'var_ptr', '_saved_storage_version', '__getattribute__',
             '__setattr__', '__torch_function__', '_torch_wrapper_meta')
    kinds = (jt.Var, nn.Module._frontend_tensor_type)
    types = tuple((kind, tuple((name, inspect.getattr_static(kind, name, None))
                              for name in attrs)) for kind in dict.fromkeys(kinds))
    header, source = pointwise._source(('silu',), False)
    fast = jt.core._bind_rocm_silu_provider(fallback, tuple(checks), types,
                                           step_capture.tracing, header, source)
    if fast is not None:
        hard_activation.silu = fast


def _install_module_methods(nn, registry=None):
    """Bind the torch-compatible ``nn.Module`` methods; all are module level."""
    registry = registry_for(jt, registry)
    _nn_dict = vars(nn)
    M = _nn_dict.get("Module")
    _bind_canonical = getattr(jt.core, "_bind_canonical_torch_frontend", None)
    if _bind_canonical is not None:
        import inspect
        from ..cuda import api as _cuda_api
        from ...tensor_object_state import TensorObjectState
        from ....transaction import active_transaction
        _cuda_api_dict = vars(_cuda_api)
        _frontend_tensor_type = (
            inspect.getattr_static(M, "_frontend_tensor_type", None)
            if isinstance(M, type) else None
        )
        _prev_canonical = _bind_canonical(
            _frontend_tensor_type,
            _nn_dict.get("Parameter"),
            _nn_dict.get("Buffer"),
            _cuda_api_dict.get("_api_c_mod__disabled_torch_function_impl"),
            _cuda_api_dict,
            TensorObjectState,
        )
        _tx = active_transaction()
        _restore_canonical = getattr(jt.core, "_restore_canonical_torch_frontend", None)
        if _tx is not None and _prev_canonical is not None:
            if _restore_canonical is not None:
                _tx.record_undo(
                    _functools.partial(_restore_canonical, _prev_canonical)
                )
            else:
                _tx.record_undo(
                    _functools.partial(_bind_canonical, *_prev_canonical[:6])
                )
    if M is None:
        M = nn.Module
    if getattr(jt.compiler, 'has_rocm', False):
        from ...context import get_install_context
        from ...grad import _bind_rocm_clip_l2
        from .rms_contract import bind_tensor_contract
        bind_tensor_contract(get_install_context(jt))
        _bind_rocm_clip_l2()
        _bind_rocm_silu_provider(nn)

    # A fresh install re-reads the pipelining env var and forgets any threshold a
    # previous one had been asked for.
    _pipeline_state["threshold"] = _pipelining_from_environment()
    _pipeline_state["mark"] = 0

    from .repr_contracts import _module_get_name, _module_repr
    M.execute = _execute
    M.extra_repr = _module_extra_repr
    M.__repr__ = _module_repr
    M.__str__ = _module_repr
    M._get_name = _module_get_name
    if not hasattr(M, "forward"):
        M.forward = _forward_alias
    M._dispatch_call = _call
    from ... import nn_frontend as _nn_frontend
    from ...types import active_device_context as _active_device_context
    from jittor.nn.functional import matrix as _matrix
    from jittor.nn.modules.linear import Linear as _NativeLinear
    from jittor.nn.modules.dropout import Dropout as _NativeDropout
    from jittor.nn.modules.convolution import Conv as _NativeConv
    from jittor.nn.modules.normalization import BatchNorm as _NativeBatchNorm
    from jittor.nn.backends import cudnn as _cudnn_backend
    from jittor.nn.functional import normalization as _normalization
    from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as _lt_linear
    from jittor.backends.cuda.kernels.nn import layer_norm_cuda as _layer_norm_cuda
    from jittor.backends.cuda.kernels.nn import rms_norm_cuda as _rms_backend
    from jittor.nn.modules.normalization import LayerNorm as _NativeLayerNorm
    from .activation import _Activation
    from jittor.nn.modules.activation import _FunctionModule as _NativeFunctionModule
    from jittor.nn.functional import activation as _activation
    from jittor._core import arg_policy as _arg_policy
    from jittor.nn.modules.normalization import GroupNorm as _NativeGroupNorm
    from jittor.nn.functional import convolution as _convolution
    from jittor.backends.cuda.kernels.nn import group_norm_cuda as _group_norm_cuda
    from jittor._runtime import dispatch as _kernel_dispatch
    if _kernel_dispatch._NATIVE_SELECT is None:
        _kernel_dispatch._bind_native_select()
    _rms_selector_state = None
    if _kernel_dispatch._NATIVE_SELECT is jt.core._kernel_select:
        _rms_selector_state = (
            globals(), _acl_bfloat16_rms_norm, _backend_hooks,
            _rms_norm_training_cuda, _rms_norm_cuda, vars(_kernel_dispatch),
            _kernel_dispatch.select_kernel, _kernel_dispatch._NATIVE_DISPATCH_CONTEXT,
            _kernel_dispatch._NATIVE_SELECT,
        )
    # What `_dispatch_module_call` consults, so the native call can run it:
    # see `module_call_bind` in src/bindings/pyjt/py_module_call.h.
    _dispatch_parts = {
        "prefer_forward": _prefer_forward,
        "standard_rms_norm": _standard_rms_norm,
        "rms_selector_state": _rms_selector_state,
        "rms_getattr_state": (globals(), _getattr, _getattr.__code__,
                              _ORIG_MODULE_GETATTR, _ORIG_MODULE_GETATTR.__code__,
                              _TORCH_HOOK_TABLES),
        "linear_execute": _NativeLinear.execute,
        "linear_training_state": _linear_training_dispatch_state(nn, _kernel_dispatch),
        "matmul_kernel": _matrix._cublas_matmul,
        "rms_norm_inference": _rms_norm_cuda.__wrapped__,
        "rms_norm_source": _rms_norm_source,
        "add_rms_norm_source": _rms_backend._add_rms_norm_source,
        "dropout_execute": _NativeDropout.execute,
        "function_module_execute": _NativeFunctionModule.execute,
        "torch_activation_execute": _Activation.execute,
        "nn_namespace": jt.nn,
        "relu_function": _activation.relu,
        "silu_function": _activation.silu,
        "hardswish_function": _activation.hardswish,
        "hardsigmoid_function": _activation.hardsigmoid,
        "group_norm_execute": _NativeGroupNorm.execute,
        "group_norm_function": _normalization.group_norm,
        "group_norm_kernel": getattr(_group_norm_cuda._group_norm_cuda, "__wrapped__", None),
        "group_norm_nhwc_source": _group_norm_cuda._group_norm_nhwc_source,
        "group_norm_activations": _group_norm_cuda._ACTIVATIONS,
        "group_norm_nhwc_build": jt.core._group_norm_nhwc_build,
        "partial": _functools.partial,
        "residual_offers": _activation._RESIDUAL_OFFERS,
        "arg_policy_warned": _arg_policy._warned,
        "conv_execute": _NativeConv.execute,
        "conv_function": _convolution.conv2d,
        "conv_forward": _NativeConv._conv_forward,
        "conv_cudnn_kernel": getattr(_cudnn_backend._try_cudnn_conv2d, "__wrapped__", None),
        "cudnn_backend": _cudnn_backend,
        "conv_filter_key": _cudnn_backend._FILTER_OHWI,
        "batch_norm_execute": _NativeBatchNorm.execute,
        "bn_coefficients_key": _normalization._EVAL_COEFFICIENTS,
        "lt_linear_header": _lt_linear._HEADER,
        "lt_linear_source": _lt_linear._source,
        "lt_linear_act_build": jt.core._lt_linear_act_build,
        "layer_norm_execute": _NativeLayerNorm.execute,
        "layer_norm_function": _normalization.layer_norm,
        "layer_norm_inference": _layer_norm_cuda._layer_norm_no_grad_cuda.__wrapped__,
        "layer_norm_source": _layer_norm_cuda._affine_source,
        "layer_norm_weight_only_source": _layer_norm_cuda._weight_only_source,
        "residual_layer_norm_source": _layer_norm_cuda._residual_layer_norm_source,
        "acl_possible": bool(getattr(jt.compiler, "has_acl", 0)),
    }
    if getattr(jt.compiler, "has_rocm", False):
        from jittor.backends.rocm import kernels as _rocm_kernels
        from . import convolution as _torch_convolution
        from jittor.backends.rocm.kernels import normalization as _rocm_norm
        from jittor.backends.rocm.libraries import install as _rocm_libraries
        _dispatch_parts.update(
            rocm_linear_kernel=_rocm_libraries._hipblas_linear_bias,
            rocm_matmul_kernel=_rocm_libraries._hipblas_matmul,
            rocm_int8_kernel=_rocm_libraries._hipblas_int8_matmul,
            rocm_int8_bindings=_rocm_int8_dispatch_bindings(_kernel_dispatch),
            rocm_linear_bindings=_rocm_linear_dispatch_bindings(_kernel_dispatch),
            rocm_conv_kernel=_rocm_kernels._conv2d,
            rocm_bfloat16_rms_state=_rocm_bfloat16_rms_state(nn, _kernel_dispatch, _rocm_kernels),
            torch_conv2d_state=_torch_convolution._native_conv2d_state(nn),
            rocm_group_kernel=_rocm_kernels._group_norm,
            rocm_layer_kernel=_rocm_kernels._layer_norm,
            rocm_norm_source=_rocm_norm._source,
            rocm_norm_header=_rocm_norm._HEADER,
            rocm_layer_header=_rocm_norm._LAYER_HEADER,
            rocm_group_build=jt.core._group_norm_rocm_build,
        )
    jt.core._module_call_bind(M, _call, _dispatch_module_call, _published_ids,
                              _pipeline_state, _active_device_context,
                              _nn_frontend.python_module_call, _dispatch_parts)
    _nn_frontend._NATIVE_CALL = jt.core._module_call
    M.set_execution_pipelining = staticmethod(set_execution_pipelining)
    M.get_execution_pipelining = staticmethod(get_execution_pipelining)
    M.named_parameters = _named_parameters
    M.named_buffers = _named_buffers
    M.named_modules = _named_modules
    M.__getattr__ = _getattr
    M.register_backward_hook = _register_backward_hook
    M.remove_backward_hook = _remove_backward_hook
    M.load_state_dict = _load_state_dict
    M._load_from_state_dict = _load_from_state_dict
    M._parameters = property(_parameter_map_get, _parameter_map_set)
    M.parameters = _parameters
    M.named_children = _named_children
    for _container_name in ("Sequential", "ModuleList"):
        _container_cls = _nn_dict.get(_container_name)
        if isinstance(_container_cls, type) and issubclass(_container_cls, M):
            _container_cls.named_children = _named_children
    M.children = _children
    M.modules = _modules
    M.apply = _module_apply_fn
    M.train = _train
    M.eval = _eval
    M._apply = _module_apply
    M._replicate_for_data_parallel = _replicate_for_data_parallel
    M.to = _module_to
    M.to_empty = _module_to_empty
    M.cuda = _module_cuda
    M.npu = _module_npu
    M.cpu = _module_cpu
    M.zero_grad = _zero_grad
    M.float = _module_float
    M.double = _module_double
    M.half = _module_half
    M.bfloat16 = _module_bfloat16
    if not hasattr(M, "buffers"):
        M.buffers = _buffers
    if not hasattr(M, "get_submodule"):
        M.get_submodule = _get_submodule
    if not hasattr(M, "set_submodule"):
        M.set_submodule = _set_submodule
    if not hasattr(M, "get_parameter"):
        M.get_parameter = _get_parameter
    if not hasattr(M, "get_buffer"):
        M.get_buffer = _get_buffer
    if not hasattr(M, "register_parameter"):
        M.register_parameter = _register_parameter
    M.register_buffer = _register_buffer
    nn_owner = getattr(nn.Module, "_nn_frontend_owner", None)
    if nn_owner is not None:
        nn_owner.default_register_parameter = M.register_parameter
        nn_owner.default_register_buffer = M.register_buffer
    M.add_module = _add_module
    if not hasattr(M, "type"):
        M.type = _module_type
    if not hasattr(M, "share_memory"):
        M.share_memory = _module_share_memory
    if not isinstance(M.__dict__.get("_non_persistent_buffers_set"), property):
        M._non_persistent_buffers_set = property(_nonpersist_set)

    register_api_bindings(M, 'torch.nn.Module',
        ('__setattr__', 'add_module', 'apply', 'bfloat16', 'buffers', 'children', 'cpu', 'cuda', 'double', 'eval', 'execute', 'float', 'forward', 'get_buffer', 'get_execution_pipelining', 'get_parameter', 'get_submodule', 'half', 'load_state_dict', 'modules', 'named_buffers', 'named_children', 'named_modules', 'named_parameters', 'npu', 'parameters', 'register_buffer', 'register_parameter', 'set_execution_pipelining', 'set_submodule', 'share_memory', 'to', 'to_empty', 'train', 'type', 'zero_grad') + tuple(()),
        Fidelity.APPROXIMATE, 'Module state and parameter management over native holders; Torch lazy iterator, meta, and layout semantics are approximate')
    register_api_bindings(M, 'torch.nn.Module', ('extra_repr',),
        Fidelity.EXACT, 'Torch Module default extra_repr is empty; explicit subclass overrides retain normal MRO precedence')
    register_api_bindings(M, 'torch.nn.Module',
        ('register_state_dict_post_hook', 'register_load_state_dict_pre_hook',
         'register_load_state_dict_post_hook'),
        Fidelity.APPROXIMATE, 'State export hooks and load pre/post-hooks over native module traversal; metadata is limited to available module versions')
