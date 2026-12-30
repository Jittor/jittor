"""Torch-semantics Adam/AdamW step for the stable optimizer adapters.
Split out of ``optimizer_api`` by size. Helpers that stay there are reached
through a call-time import of that module: ``optimizer_api`` imports this one,
and an import at module level here would put both on an import-time cycle.
"""
from contextlib import nullcontext
from functools import partial
import jittor as jt
from types import GetSetDescriptorType
from weakref import getweakrefcount
from jittor.optim.algorithms.adam import adam_update, _cuda_adam_updates, _supports_cuda_adam
from jittor.optim.base import _effective_device, _update_preserve_dtype
from jittor._runtime import dispatch as _dispatch
from jittor.optim.algorithms.adam import apply_adam_update
from .context import get_install_context
from . import tensor_object_state as _tensor_object_state
from .installers.tensor.method_api import (
    _optimizer_write_scope, _optimizer_update, _optimizer_update_many,
)
from .installers.tensor.autograd_api import _grad_set, _rg_get
from .tensor_state import get_tensor_state
from ..diagnostics import EXPECTED, swallowed
_TENSOR_OBJECT_STATE = _tensor_object_state.TensorObjectState
_ORIG_GRAD_SLOT = _tensor_object_state._GRAD_PUBLICATION_PROTOCOL[1]
_ORIG_GRAD_FGET_CODE = _tensor_object_state._GRAD_PUBLICATION_PROTOCOL[2]
_ORIG_GRAD_FGET_CLOSURE = _tensor_object_state._GRAD_PUBLICATION_PROTOCOL[3]
_ORIG_GRAD_FSET_CODE = _tensor_object_state._GRAD_PUBLICATION_PROTOCOL[4]
_ORIG_GET_STATE = _tensor_object_state._GRAD_PUBLICATION_PROTOCOL[6]
_ORIG_OPTIMIZER_UPDATE = _optimizer_update
_ORIG_OPTIMIZER_UPDATE_MANY = _optimizer_update_many
def _grad_slot_protocol_intact(frontend, *, check_grad_setter=False):
    """True when Tensor/Parameter gradient accessors have not been patched."""
    if (_tensor_object_state.TensorObjectState.grad is not _ORIG_GRAD_SLOT
            or _tensor_object_state.get_tensor_object_state is not _ORIG_GET_STATE):
        return False
    for cls in (frontend.Tensor, frontend.nn.Parameter):
        prop = getattr(cls, "_torch_grad", None)
        if not isinstance(prop, property) or prop.fget is None or prop.fset is None:
            return False
        if (prop.fget.__code__ is not _ORIG_GRAD_FGET_CODE
                or prop.fset.__code__ is not _ORIG_GRAD_FSET_CODE):
            return False
        fget_closure = prop.fget.__closure__
        if (not fget_closure
                or tuple(cell.cell_contents for cell in fget_closure) != _ORIG_GRAD_FGET_CLOSURE):
            return False
        if check_grad_setter:
            gprop = getattr(cls, "grad", None)
            if not isinstance(gprop, property) or gprop.fset is not _grad_set:
                return False
    return True
def _can_fast_clear_grads(opt, frontend):
    if _grad_slot_protocol_intact(frontend, check_grad_setter=True):
        return (frontend.Tensor, frontend.nn.Parameter)
    return ()
def _clear_module_grad_slots(params, canonical_types):
    """Clear stock gradient slots only for parameters in this module."""
    states = {}
    for p in params:
        if type(p) not in canonical_types:
            return False
        attrs = p.__dict__
        if "_jittor_fsdp2_entry" in attrs:
            return False
        state = attrs.get("_torch_object_state")
        if state is None and "_torch_grad" not in attrs:
            continue
        if type(state) is not _TENSOR_OBJECT_STATE:
            return False
        grad = state.grad
        if grad is not None:
            # A finalizer can replace a child before its turn in the walk.
            if type(grad) not in canonical_types or getweakrefcount(grad):
                return False
            states[id(p)] = state
    if not states:
        return True
    # Re-read groups on every call so parameter replacements, aliases and
    # multiple optimizers are all reflected. Invalidate each index just once.
    for ref in get_tensor_state(jt).active_optimizers:
        opt = ref() if callable(ref) else ref
        if opt is None:
            continue
        changed = False
        for group in opt.param_groups:
            grads = group.get("grads")
            for i, p in enumerate(group["params"]):
                if id(p) in states:
                    if grads is not None and i < len(grads):
                        grads[i] = None
                    changed = True
        if changed:
            object.__setattr__(opt, "_grad_map", {})
            object.__setattr__(opt, "_torch_backward_advanced_n_step", False)
    for state in states.values():
        state.grad = None
    return True
def _fast_clear_param_grads(params, canonical_types):
    for param in params:
        if type(param) in canonical_types:
            pdict = param.__dict__
            if "_jittor_fsdp2_entry" not in pdict:
                state = pdict.get("_torch_object_state")
                if type(state) is _TENSOR_OBJECT_STATE:
                    state.grad = None
                    continue
                if state is None and "_torch_grad" not in pdict:
                    continue
        if not isinstance(param, jt.Var):
            continue
        try:
            param.grad = None
        except (AttributeError, TypeError) as exc:
            swallowed("torch/optimizers.py _zero_grad_compat: _p.grad = _value", exc)
            object.__setattr__(param, "_torch_grad", None)
_NATIVE_SHAPE = jt.core.Var.__dict__["shape"]
_NATIVE_GETATTRIBUTE = jt.core.Var.__getattribute__
_NATIVE_REQUIRES_GRAD = jt.core.Var.__dict__["requires_grad"]
_BUILTIN_CUDA_FUSED_ADAMW_MOD = None
def _class_descriptor(cls, name):
    """Inspect an owner without invoking a replacement descriptor."""
    for base in type.__getattribute__(cls, "__mro__"):
        fields = type.__getattribute__(base, "__dict__")
        if name in fields:
            return fields[name]
    return None
def _adam_native_metadata_types():
    if type(_NATIVE_SHAPE) is not GetSetDescriptorType:
        return ()
    frontend = get_install_context(jt).target_namespace
    return tuple(
        cls for cls in (jt.core.Var, frontend.Tensor, frontend.nn.Parameter)
        if _class_descriptor(cls, "shape") is _NATIVE_SHAPE
        and _class_descriptor(cls, "__getattribute__") is _NATIVE_GETATTRIBUTE
    )
def _adam_state_shape_changes(params, moments, variances):
    """Check current shapes without publishing per-tensor Python shapes."""
    native_types = _adam_native_metadata_types()
    if native_types:
        changes = jt.core._try_optimizer_shape_changes(
            params, moments, variances, native_types)
        if changes is not None:
            return changes
    resized = []
    for index, param in enumerate(params):
        if index >= len(moments) or index >= len(variances):
            continue
        moment, variance = moments[index], variances[index]
        if (type(param) in native_types and type(moment) in native_types
                and type(variance) in native_types):
            moment_shape = _NATIVE_SHAPE.__get__(moment)
            param_shape = _NATIVE_SHAPE.__get__(param)
            changed = (moment_shape != param_shape
                       or _NATIVE_SHAPE.__get__(variance) != param_shape)
        else:
            changed = (tuple(moment.shape) != tuple(param.shape)
                       or tuple(variance.shape) != tuple(param.shape))
        if changed:
            resized.append(index)
    return resized
class _CaptureStepEpoch:
    def __init__(self, indices, uniform):
        self.indices, self.count, self.uniform, self.valid = indices, 0, uniform, True
class _AdamStep:
    """Keep native bookkeeping until a caller asks for the tensor state.
    An exposed tensor is authoritative, including writes through aliases or
    NumPy, which need not advance an autograd version. Do not cache its value.
    Unobserved counters keep ordinary optimizer capture free of host reads.
    """
    def __init__(self, value, *, device=None, dtype=None):
        self._capture_epoch = None
        self.counter = value if isinstance(value, jt.Var) else None
        self._value = value if self.counter is None else None
        self.device = device
        self.dtype = dtype

    @property
    def value(self):
        epoch = getattr(self, '_capture_epoch', None)
        return self._value if epoch is None else self._value + epoch.count

    @value.setter
    def value(self, value):
        self._detach_capture_epoch()
        self._value = value

    def _detach_capture_epoch(self):
        epoch = getattr(self, '_capture_epoch', None)
        if epoch is not None:
            self._value += epoch.count
            epoch.valid = False
            self._capture_epoch = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['value'] = self.value
        state.pop('_value', None)
        state.pop('_capture_epoch', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._value = self.__dict__.pop('value', self.__dict__.get('_value'))
        self._capture_epoch = None

    def tensor(self):
        if self.counter is None:
            self._detach_capture_epoch()
            g = get_install_context(jt).target_namespace
            self.counter = g.tensor(float(self.value), dtype=self.dtype, device=self.device)
        return self.counter

    def __int__(self):
        return int(self.value) if self.counter is None else int(float(self))

    def __float__(self):
        if type(self.counter) is jt.Var:
            return float(self.counter.copy().item())
        return float(self.value if self.counter is None else self.counter.item())

    def __eq__(self, other):
        return int(self) == int(other)

    def set(self, value):
        self.value = value
        if self.counter is not None:
            with jt.no_grad():
                if type(self.counter) is jt.Var:
                    self.counter._copy_into(jt.full_like(self.counter, value))
                else:
                    self.counter.fill_(value)

class _AdamSteps(list):
    """Native step bookkeeping backed by Torch's mutable scalar state.

    Uninitialized slots stay integer zero. Once initialized, numeric writes
    update the existing tensor so references from ``state``/``state_dict``
    remain live; explicit tensor assignments replace it, just like a dict.
    Native update and replay code still read the entries with int()/float().
    """
    def __init__(self, group, values):
        super().__init__(values)
        self._capture_epoch = None
        self.configure(group)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('_capture_epoch', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._capture_epoch = None

    def configure(self, group):
        # Do not retain the owning dict: it owns this list, and a cycle would
        # keep discarded optimizers' parameters and lazy graphs alive.
        self.fused = group.get("fused", False)
        # Only fused counters live on the parameter device. Read current
        # placements when that policy is selected, including after a move.
        self.devices = (tuple(parameter.device for parameter in group["params"])
                        if self.fused else ())

    def _advance_capture_steps(self, indices):
        if type(self) is _AdamSteps and type(indices) in (list, tuple):
            key = tuple(indices)
            epoch = self._capture_epoch
            if epoch is not None and epoch.valid and epoch.indices == key:
                epoch.count += 1
                return
            items = [list.__getitem__(self, index) for index in key]
            if (len(set(key)) == len(key)
                    and len({id(old) for old in items}) == len(items)
                    and all(type(old) is _AdamStep and old.counter is None
                            and type(old.value) is int for old in items)):
                epoch = _CaptureStepEpoch(key, len({old.value for old in items}) <= 1)
                for old in items:
                    old._detach_capture_epoch()
                    old._capture_epoch = epoch
                self._capture_epoch = epoch
                epoch.count = 1
                return
        # Unobserved slots contain owned Python integers. Update those in
        # place without calling int()/the tensor-aware setter per parameter.
        # Exposed counters remain authoritative, including NumPy alias writes.
        for index in indices:
            old = list.__getitem__(self, index)
            if type(old) is _AdamStep and old.counter is None and type(old.value) is int:
                old.value += 1
            else:
                self[index] = int(old) + 1

    def _capture_steps_uniform(self, indices):
        key = tuple(indices)
        epoch = self._capture_epoch
        if epoch is not None and epoch.valid and epoch.indices == key:
            return epoch.uniform
        # Exposed counters can change through unversioned aliases. Their
        # values stay authoritative; only private integer epochs are cached.
        return len({int(self[index]) for index in key}) <= 1

    def __setitem__(self, index, value):
        old = self[index]
        if isinstance(old, jt.Var) and not isinstance(value, jt.Var):
            old = _AdamStep(old)
            super().__setitem__(index, old)
        if isinstance(old, _AdamStep):
            old._detach_capture_epoch()
        if isinstance(value, jt.Var):
            return super().__setitem__(index, _AdamStep(value))
        if isinstance(old, _AdamStep):
            old.set(value)
            return
        if value != 0:
            g = get_install_context(jt).target_namespace
            fused = self.fused
            device = self.devices[index] if fused else "cpu"
            dtype = g.float64 if not fused and g.get_default_dtype() == g.float64 else g.float32
            value = _AdamStep(value, dtype=dtype, device=device)
        super().__setitem__(index, value)

def _method_contract(owner, name):
    method = _class_descriptor(owner, name)
    return (owner, name, method, getattr(method, "__code__", None))

# Implementation identities only. Parameter collections, eligibility, shapes
# and numeric counters are read again in each native call. In particular an
# exposed step Tensor is never represented by a cached host value.
_ADAM_METADATA_PROTOCOL = (
    _AdamStep, _AdamSteps,
    tuple(_method_contract(owner, name) for owner, names in (
        (_AdamStep, ("__int__", "set", "_detach_capture_epoch", "__getattribute__", "__setattr__", "__dict__")),
        (_AdamSteps, ("__getitem__", "__setitem__")),
    ) for name in names),
    _NATIVE_SHAPE, _NATIVE_REQUIRES_GRAD, _NATIVE_GETATTRIBUTE,
    (_rg_get, _rg_get.__code__), globals(), jt,
    tuple((name, value) for name, value in (
        ("int", int), ("list", list), ("zip", zip), ("enumerate", enumerate),
        ("isinstance", isinstance), ("bool", bool), ("type", type), ("getattr", getattr),
    )),
    (_AdamStep.value, _AdamStep.value.fget, _AdamStep.value.fget.__code__,
     _AdamStep.value.fset, _AdamStep.value.fset.__code__),
)

def _adam_metadata_batch(group, grads, steps, advance=False):
    frontend = get_install_context(jt).target_namespace
    return jt.core._try_optimizer_adam_entries(
        group, grads, steps,
        (jt.core.Var, frontend.Tensor, frontend.nn.Parameter),
        _ADAM_METADATA_PROTOCOL, advance)

def _cuda_adamw_fe_false(pg, grads, steps, lr, b0, b1, wd, eps, group_decoupled=True):
    from jittor.backends.cuda.kernels.optim import fused_adamw_cuda as _f
    return _f._try_cuda_adamw_foreach_false(
        pg, grads, steps, lr, b0, b1, wd, eps, _eager_cuda_adamw_writers_intact,
        _optimizer_write_scope, _try_batch_update, _update_preserve_dtype,
        group_decoupled=group_decoupled)

def _eager_cuda_adamw_writers_intact(active):
    """True when canonical tensor/batch writers have not been patched."""
    if _optimizer_update_many is not _ORIG_OPTIMIZER_UPDATE_MANY:
        return False
    frontend = get_install_context(jt).target_namespace
    allowed = (jt.Var, frontend.Tensor, frontend.nn.Parameter)
    if (getattr(frontend.Tensor, "_optimizer_update", None) is not _ORIG_OPTIMIZER_UPDATE
            or getattr(frontend.nn.Parameter, "_optimizer_update", None) is not _ORIG_OPTIMIZER_UPDATE
            or getattr(jt.Var, "_optimizer_update", None) not in (None, _ORIG_OPTIMIZER_UPDATE)):
        return False
    for p, m, v, _, _ in active:
        if type(p) not in allowed or type(m) not in allowed or type(v) not in allowed:
            return False
    return True

def _try_batch_update(active, updates):
    """Batch canonical writes, preserving custom writers and capture paths."""
    from jittor._runtime import step_capture
    if step_capture.active() or step_capture.tracing():
        return False
    # Providers may return iterators. Leave those intact for the ordinary
    # writer instead of consuming their updates during a speculative check.
    if type(updates) not in (list, tuple) or len(updates) != len(active):
        return False
    if any(type(triple) not in (list, tuple) or len(triple) != 3 for triple in updates):
        return False
    frontend = get_install_context(jt).target_namespace
    allowed = (jt.Var, frontend.Tensor, frontend.nn.Parameter)
    packed = jt.core._try_pack_optimizer_updates(
        active, updates, allowed, _optimizer_update, _BATCH_UPDATE_PROTOCOL)
    if packed is not None:
        return _optimizer_update_many(packed[0], packed[1])
    targets, values = [], []
    for (p, m, v, _, _), triple in zip(active, updates):
        for target, value in zip((p, m, v), triple):
            if (type(target) not in allowed or type(value) not in allowed
                    or getattr(type(target), '_optimizer_update', None) is not _optimizer_update):
                return False
            targets.append(target)
            values.append(value)
    return _optimizer_update_many(targets, values)

# Implementation identities only; the native call reads all rows and classes anew.
_BATCH_UPDATE_PROTOCOL = (
    _try_batch_update, _try_batch_update.__code__,
    tuple((name, value) for name, value in (
        ("type", type), ("list", list), ("tuple", tuple), ("len", len),
        ("zip", zip), ("getattr", getattr), ("any", any),
    )),
)

_CACHED_OPT_API = _CACHED_STEP_CAPTURE = None
def _get_opt_api():
    global _CACHED_OPT_API
    if _CACHED_OPT_API is None:
        from . import optimizer_api as _mod
        _CACHED_OPT_API = _mod
    return _CACHED_OPT_API

def _get_step_capture():
    global _CACHED_STEP_CAPTURE
    if _CACHED_STEP_CAPTURE is None:
        from jittor._runtime import step_capture as _mod
        _CACHED_STEP_CAPTURE = _mod
    return _CACHED_STEP_CAPTURE

def _adam_step(self, loss, retain_graph, closure, kwargs, decoupled_weight_decay):
    _api = _get_opt_api()
    for group in self.param_groups:
        _api._validate_adam_execution_options(group)
        _api._sync_adam_group_params(group, validate_shapes=True)
        if group.get('maximize') and _api._optimizer_maybe_has_fsdp_params(self):
            raise NotImplementedError('FSDP Adam/AdamW maximize=True is not supported')
        group.setdefault('fused', getattr(self, 'fused', None))
    native_fsdp_loss = None
    if closure is None and callable(loss):
        closure = loss
        loss = None
    if closure is not None:
        with jt.enable_grad():
            loss = closure()
    _fsdp2_step = _api._load_fsdp2_for_optimizer(self)
    if _fsdp2_step is not None and _fsdp2_step.optimizer_has_fsdp_params(self):
        if loss is not None and closure is None:
            native_fsdp_loss = loss
            loss.backward(retain_graph=retain_graph)
            loss = None
        if not _fsdp2_step.optimizer_step(
                self, None, retain_graph=retain_graph,
                native_kind="adamw" if decoupled_weight_decay else "adam"):
            raise NotImplementedError(
                f"FSDP2 optimizer step is not implemented for {type(self).__name__}")
        if not _fsdp2_step.optimizer_has_non_fsdp_params(self):
            if native_fsdp_loss is not None:
                try:
                    self.post_step()
                except EXPECTED as exc:
                    swallowed("torch/optimizers.py _adam_step_torch: self.post_step()", exc)
            else:
                jt.flags.node_order = 0
                object.__setattr__(
                    self, "_torch_backward_advanced_n_step", False)
            return native_fsdp_loss if native_fsdp_loss is not None else loss
        _fsdp2_step.clear_fsdp_optimizer_grads(self)
    pre_step_loss = None if closure is not None and _api._optimizer_has_ready_grads(self) else loss
    self.pre_step(pre_step_loss, retain_graph)
    if loss is None or closure is not None:
        # ZeRO-3 sets a flat parameter's grad before temporarily rebinding its
        # optimizer group. The tensor owns the current grad; an old group slot
        # can be empty or refer to the preceding subgroup/step.
        need_recheck = closure is not None or pre_step_loss is not None or _fsdp2_step is not None
        frontend = get_install_context(jt).target_namespace
        fast_grad_read = (_fsdp2_step is None and _grad_slot_protocol_intact(frontend))
        canonical_types = (frontend.Tensor, frontend.nn.Parameter) if fast_grad_read else ()
        state_cls = _TENSOR_OBJECT_STATE
        for pg in self.param_groups:
            if need_recheck:
                _api._validate_adam_execution_options(pg)
                _api._sync_adam_group_params(pg, validate_shapes=True)
            if fast_grad_read:
                resolved_grads = []
                for param in pg.get("params", ()):
                    if type(param) in canonical_types:
                        st = param.__dict__.get("_torch_object_state")
                        if type(st) is state_cls:
                            resolved_grads.append(st.grad)
                            continue
                    resolved_grads.append(getattr(param, "_torch_grad", None))
                pg["grads"] = resolved_grads
            else:
                pg["grads"] = [
                    None if (_fsdp2_step is not None
                             and _fsdp2_step.is_fsdp_managed_param(param))
                    else getattr(param, "_torch_grad", None)
                    for param in pg.get("params", ())
                ]
    if not _api._optimizer_has_ready_grads(self):
        if native_fsdp_loss is not None:
            self.post_step()
        else:
            jt.flags.node_order = 0
            object.__setattr__(
                self, "_torch_backward_advanced_n_step", False)
        return native_fsdp_loss if native_fsdp_loss is not None else loss
    step_capture = _get_step_capture()
    if not getattr(self, "_torch_backward_advanced_n_step", False):
        self.n_step = int(getattr(self, "n_step", 0)) + 1
        step_capture.on_replay(lambda: setattr(self, "n_step", int(self.n_step) + 1))
    jt.flags.node_order = 1
    for pg in self.param_groups:
        lr = pg.get("lr", self.lr)
        eps = pg.get("eps", self.eps)
        weight_decay = pg.get("weight_decay", self.weight_decay)
        b0, b1 = pg.get("betas", self.betas)
        group_decoupled = bool(pg.get("decoupled_weight_decay", decoupled_weight_decay))
        param_steps = _api._torch_param_steps(pg)
        # Frozen/unused parameters may have no grads; step() is a no-op.
        grads = pg.get("grads") or [None] * len(pg["params"])
        fused_impl = None
        fused = pg.get("fused", getattr(self, "fused", None))
        count_decay = group_decoupled and fused is not True and weight_decay != 0
        maximize = bool(pg.get("maximize"))
        # Zero decay can use AdamW; coupled decay/maximize uses optim.adam_fused.
        coupled = not group_decoupled and (weight_decay != 0 or maximize)
        foreach = pg.get("foreach")
        want_fused = (fused is not False and (fused is True or foreach is not False)
                      and not pg.get("amsgrad") and (coupled or not maximize)
                      and (not coupled or all(isinstance(x, (int, float))
                                              for x in (lr, b0, b1, weight_decay, eps))))
        active = []
        metadata_batched = False
        unpatched_builtin_selection = False
        if want_fused:
            active = _adam_metadata_batch(pg, grads, param_steps)
            if active is not None:
                metadata_batched = True
            else:
                active = []
                for i, (p, g, v, m) in enumerate(zip(
                        pg["params"], grads, pg["values"], pg["m"])):
                    if not p.requires_grad or not isinstance(g, jt.Var) \
                            or g.shape != p.shape:
                        continue
                    active.append((p, m, v, g, int(param_steps[i])))
            if active:
                # Zero-decay Adam matches AdamW; CUDA accepts live step/LR.
                first_p = active[0][0]
                pb0 = first_p.placement_backend
                dev0 = first_p.device_id
                single_dev_fast = (pb0 >= 0)
                if single_dev_fast:
                    for p_e, m_e, v_e, g_e, _ in active:
                        if (p_e.placement_backend != pb0 or p_e.device_id != dev0
                                or m_e.placement_backend != pb0 or m_e.device_id != dev0
                                or v_e.placement_backend != pb0 or v_e.device_id != dev0
                                or g_e.placement_backend != pb0 or g_e.device_id != dev0):
                            single_dev_fast = False
                            break
                single_dev_aligned = False
                if coupled:
                    if single_dev_fast and _dispatch.dispatch_context(first_p).backend == "cuda":
                        fused_impl = _dispatch.select_kernel("optim.adam_fused", active)
                        reg = _dispatch._kernels.get(("optim.adam_fused", "cuda"))
                        unpatched_builtin_selection = bool(
                            fused_impl is _cuda_adam_updates and reg and len(reg) == 1
                            and reg[0].implementation is fused_impl and reg[0].supports is _supports_cuda_adam
                            and _dispatch.select_kernel is _dispatch._NATIVE_SELECT_OWNER
                            and _dispatch.dispatch_context is _dispatch._NATIVE_DISPATCH_CONTEXT)
                elif single_dev_fast:
                    single_dev_aligned = True
                    if group_decoupled or _dispatch.dispatch_context(first_p).backend in ("cuda", "rocm", "acl"):
                        fused_impl = _dispatch.select_kernel("optim.adamw_fused", active)
                        if (fused_impl is not None
                                and _dispatch.select_kernel is _dispatch._NATIVE_SELECT_OWNER
                                and _dispatch.dispatch_context is _dispatch._NATIVE_DISPATCH_CONTEXT):
                            reg = _dispatch._kernels.get(("optim.adamw_fused", "cuda"))
                            if (reg and len(reg) == 1 and reg[0].implementation is fused_impl
                                    and getattr(fused_impl, "_is_builtin_cuda_fused_adamw", False)):
                                global _BUILTIN_CUDA_FUSED_ADAMW_MOD
                                if _BUILTIN_CUDA_FUSED_ADAMW_MOD is None:
                                    from jittor.backends.cuda.kernels.optim import fused_adamw_cuda as _fac
                                    _BUILTIN_CUDA_FUSED_ADAMW_MOD = _fac
                                _fac = _BUILTIN_CUDA_FUSED_ADAMW_MOD
                                if (fused_impl is _fac._cuda_fused_adamw_updates
                                        and reg[0].supports is _fac._supports):
                                    unpatched_builtin_selection = True
                else:
                    by_dev = {}
                    aligned = True
                    for entry in active:
                        dev = _effective_device(entry[0])
                        if (_effective_device(entry[1]) != dev
                                or _effective_device(entry[2]) != dev
                                or _effective_device(entry[3]) != dev):
                            aligned = False
                            break
                        by_dev.setdefault(dev, []).append(entry)
                    if aligned:
                        if len(by_dev) == 1:
                            single_dev_aligned = True
                            if group_decoupled or _dispatch.dispatch_context(active[0][0]).backend in ("cuda", "rocm", "acl"):
                                fused_impl = _dispatch.select_kernel("optim.adamw_fused", active)
                        elif all(dev >= 0 and _dispatch.dispatch_context(dev_entries[0][0]).backend in ("cuda", "rocm")
                                 for dev, dev_entries in by_dev.items()):
                            chosen = None
                            for dev_entries in by_dev.values():
                                cand = _dispatch.select_kernel("optim.adamw_fused", dev_entries)
                                if cand is None or (chosen is not None and cand is not chosen):
                                    chosen = None
                                    break
                                chosen = cand
                            fused_impl = chosen
                if (fused_impl is None and single_dev_aligned and group_decoupled
                        and _fsdp2_step is None and closure is None):
                    from .optimizer_state import _select_rocm_bf16_adamw
                    fused_impl = _select_rocm_bf16_adamw(
                        self, pg, active, decoupled_weight_decay, lr, b0, b1,
                        weight_decay, eps, step_capture, _optimizer_update)
        if fused_impl is not None:
            # Provider selection is an observable callback boundary; rebuild
            # unless the unpatched builtin CUDA provider ran outside capture.
            if (metadata_batched and unpatched_builtin_selection
                    and not step_capture.active() and not step_capture.tracing()
                    and len(active) == len(pg["params"])
                    and all(type(c) is _AdamStep for c in list.__iter__(param_steps))):
                for counter in list.__iter__(param_steps):
                    counter._value += 1
                stepped = None
            else:
                stepped = _adam_metadata_batch(pg, grads, param_steps, advance=True)
                if stepped is not None:
                    params_l, moments_l, values_l = pg["params"], pg["m"], pg["values"]
                    active = [
                        (params_l[i], moments_l[i], values_l[i], grads[i],
                         param_steps[i]._value - 1)
                        for i in stepped
                    ]
                else:
                    stepped = []
                    active = []
                    for i, (p, g, v, m) in enumerate(zip(
                            pg["params"], grads, pg["values"], pg["m"])):
                        if not p.requires_grad or not isinstance(g, jt.Var) \
                                or g.shape != p.shape:
                            continue
                        cur_step = int(param_steps[i])
                        param_steps[i] = cur_step + 1
                        stepped.append(i)
                        active.append((p, m, v, g, cur_step))
            builtin_cuda = getattr(fused_impl, "_builtin_cuda_fused_adamw_identity", None) is fused_impl
            torch_foreach = builtin_cuda and fused is not True
            lr_arg = lr
            if (not coupled and not step_capture.active() and not step_capture.tracing()
                    and not isinstance(lr_arg, jt.Var) and _eager_cuda_adamw_writers_intact(active)):
                with jt.no_grad():
                    if builtin_cuda or getattr(fused_impl, "_is_builtin_cuda_fused_adamw", False):
                        eager = jt.core._try_cuda_eager_fused_adamw(
                            active, float(lr), float(b0), float(b1), float(weight_decay), float(eps), torch_foreach)
                    else:
                        acl = getattr(jt.core, "_try_acl_eager_fused_adamw", None)
                        eager = (acl and getattr(fused_impl, "_is_builtin_acl_fused_adamw", False)
                                 and acl(active, float(lr), float(b0), float(b1), float(weight_decay), float(eps)))
                    if eager:
                        if count_decay:
                            for p, _, _, _, _ in active:
                                p._bump_inplace_version()
                        continue
            if step_capture.active():   # a replay advances these without step()
                if coupled:
                    step_capture.guard(lambda g=pg: bool(g.get("maximize")))
                    step_capture.guard(lambda g=pg: bool(g.get("decoupled_weight_decay")))
                elif not group_decoupled:
                    # A nonzero coupled Adam decay requires the ordinary
                    # update; a live scalar must not change algorithm kind.
                    step_capture.guard(lambda g=pg: g.get('weight_decay', self.weight_decay) == 0)
                lr_arg = step_capture.live_fused_update(
                    fused_impl, lr, param_steps, stepped, lambda g=pg: g.get("lr", self.lr),
                    lambda g=pg: (tuple(g.get("betas", self.betas)),
                                  g.get("weight_decay", self.weight_decay), g.get("eps", self.eps)),
                    self.__dict__.get("_amp_found_inf"), self)
            if coupled:
                updates = fused_impl(active, lr_arg, b0, b1, weight_decay, eps, torch_math=True, maximize=maximize)
            elif torch_foreach:
                updates = fused_impl(active, lr_arg, b0, b1, weight_decay, eps, torch_foreach=True)
            else:
                updates = fused_impl(active, lr_arg, b0, b1, weight_decay, eps)
            with _optimizer_write_scope():
                copied = _try_batch_update(active, updates)
                for (p, m, v, _, _), (new_p, new_m, new_v) in zip(
                        active, updates):  # fused_adamw keeps each input's dtype
                    if not copied:
                        _api._update_in_target_dtype(p, new_p, count_decay and not step_capture.active())
                        _update_preserve_dtype(m, new_m)
                        _update_preserve_dtype(v, new_v)
                    elif count_decay:
                        p._bump_inplace_version()
                    if p.is_stop_grad():
                        p.start_grad()
            continue
        step_capture.refuse("the per-parameter Adam update bakes its step count in")
        if (foreach is False and fused is None and jt.flags.use_cuda and (group_decoupled or weight_decay == 0)
                and not pg.get("amsgrad") and not pg.get("maximize") and not step_capture.active() and not step_capture.tracing()
                and not isinstance(lr, jt.Var)
                and _cuda_adamw_fe_false(pg, grads, param_steps, lr, b0, b1, weight_decay, eps,
                                         group_decoupled=group_decoupled)):
            continue
        scalar_adamw = (group_decoupled and fused is not True
                        and (foreach is False or (foreach is None and fused is False)))
        single = len(pg["params"]) == 1 and not step_capture.active() and not step_capture.tracing()
        write_variance = (_api._write_adamw_variance if group_decoupled and fused is not True
                          and foreach is not True else None)
        with nullcontext() if single else _optimizer_write_scope():
            for i, (p, g, v, m) in enumerate(zip(
                    pg["params"], grads, pg["values"], pg["m"])):
                was_trainable = bool(p.requires_grad)
                if not was_trainable or not isinstance(g, jt.Var) or list(g.shape) != list(p.shape):
                    continue
                if (foreach is False and group_decoupled and fused is None
                        and not step_capture.active() and not step_capture.tracing()
                        and not jt.core.graph_capture_active() and not jt.flags.keep_graph
                        and p.is_floating_point() and hasattr(m, "lerp_") and hasattr(v, "addcmul_")
                        and getattr(type(p), "_optimizer_update", None) is _ORIG_OPTIMIZER_UPDATE):
                    from .optim_frontend import _ordered_adamw_update
                    _ordered_adamw_update(p, g, m, v, param_steps, i, lr, b0, b1, weight_decay, eps, maximize)
                    continue
                param_steps[i] = int(param_steps[i]) + 1
                grad = -g if pg.get("maximize", False) else g
                if (_api._jittor_dtype_name(p.dtype) == "bfloat16" and all(
                        _class_descriptor(type(t), "_optimizer_update") is _ORIG_OPTIMIZER_UPDATE for t in (p, v, m))):
                    apply_adam_update(p, grad, v, m, lr=lr, eps=eps, weight_decay=weight_decay, betas=(b0, b1),
                                      step=param_steps[i], torch_math=True, scalar_adamw=scalar_adamw,
                                      decoupled_weight_decay=group_decoupled, variance_writer=write_variance,
                                      parameter_writer=partial(_api._update_in_target_dtype, count_decay=count_decay))
                else:
                    _api._update_in_target_dtype(p, adam_update(
                        p, grad, v, m, lr=lr, eps=eps, weight_decay=weight_decay,
                        betas=(b0, b1), step=param_steps[i], decoupled_weight_decay=group_decoupled,
                        torch_math=True, scalar_adamw=scalar_adamw, variance_writer=write_variance,
                    ), count_decay)
                try:
                    if was_trainable and p.is_stop_grad():
                        p.start_grad()
                except EXPECTED as exc:
                    swallowed("torch/optimizers.py _adam_step_torch: if was_trainable and p.is_stop_grad():", exc)
    # The torch loss.backward(); optimizer.step() spelling keeps grads
    # until an explicit zero_grad(). Preserve Jittor's historical
    # step(loss) behavior for callers using that native shorthand.
    if (loss is not None and closure is None) or native_fsdp_loss is not None:
        self.post_step()
    else:
        jt.flags.node_order = 0
    object.__setattr__(self, "_torch_backward_advanced_n_step", False)
    return native_fsdp_loss if native_fsdp_loss is not None else loss

def _validate_adam_execution_options(options):
    for name in ("amsgrad", "differentiable", "capturable"):
        if options.get(name, False):
            raise NotImplementedError(
                "Adam/AdamW %s=True is not supported by this frontend" % name)

def _initialize_adam(self, params, lr, args, kwargs, name):
    from . import optimizer_api as _api
    # Normalize Torch's positional signature (betas, eps, weight_decay) into
    # explicit keywords so native Jittor's (eps, betas, weight_decay) order
    # cannot swap betas and eps when passed positionally.
    if args:
        positional_names = ("betas", "eps", "weight_decay")
        if len(args) > len(positional_names):
            raise TypeError(
                "%s() takes at most %d positional arguments (%d given)"
                % (name, 2 + len(positional_names), 2 + len(args)))
        for key, value in zip(positional_names, args):
            if key in kwargs:
                raise TypeError(
                    "%s() got multiple values for argument %r" % (name, key))
            kwargs[key] = value
        args = ()
    # These are execution-policy options in Torch. Native Jittor's initializer
    # does not accept them, but downstream optimizers inspect the group values.
    foreach = kwargs.pop("foreach", None)
    decoupled_weight_decay = bool(kwargs.pop("decoupled_weight_decay", name == "AdamW"))
    options = {
        "amsgrad": kwargs.pop("amsgrad", False),
        "maximize": kwargs.pop("maximize", False),
        "capturable": kwargs.pop("capturable", False),
        "differentiable": kwargs.pop("differentiable", False),
    }
    _validate_adam_execution_options(options)
    fused = kwargs.pop("fused", None) if name == "Adam" else kwargs.get("fused", None)
    result = _api._initialize_default(self, params, lr, args, kwargs, name)
    self._on_state_realign = _api._adam_state_realigned
    options.update(foreach=foreach, fused=fused, decoupled_weight_decay=decoupled_weight_decay)
    for key, value in options.items():
        setattr(self, key, value)
    defaults = {"lr": self.lr, "betas": self.betas, "eps": self.eps,
                "weight_decay": self.weight_decay, **options}
    for group in self.param_groups:
        for key, value in defaults.items():
            group.setdefault(key, value)
        _validate_adam_execution_options(group)
        group["_torch_adam_params"] = tuple(group["params"])
    return result
