"""FSDP2 parameter metadata, sharding, and forward lifecycle."""

import sys
import threading
import types
import weakref

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor.distributed.fsdp import storage as _storage

import jittor as jt
from jittor import nn

from . import common, dtensor
from .compat_types import FSDPState
from ..torch.parameter_containers import ParameterDictAdapter, ParameterListAdapter
from ..diagnostics import EXPECTED, swallowed


_EXPORTS = (
    "_flat_local_overlap",
    "_flat_entry_slices",
    "_refresh_flat_entry_shards",
    "_mark_fsdp_param_var",
    "_fsdp_param_entry",
    "is_fsdp_managed_param",
    "_fsdp_var_to_local",
    "_fsdp_var_full_tensor",
    "_fsdp_var_redistribute",
    "_named_parameters_with_owner",
    "_iter_modules",
    "_iter_fsdp_modules",
    "_apply_fsdp_attr",
    "_init_true_fsdp_state",
    "_unshard_module_params",
    "_reshard_module_params",
    "_release_full_params",
    "_execute_with_true_fsdp",
    "_install_true_fsdp_execute",
)


# Remember the order of taped gathers without keeping a module or graph alive.
_pending_states = weakref.WeakValueDictionary()


def _materialize_initial_shard(shard):
    return _storage._materialize_initial_shard(shard)


def _flat_local_overlap(state, entry):
    return _storage._flat_local_overlap(state, entry)


def _flat_entry_slices(state, flat_var):
    return _storage._flat_entry_slices(state, flat_var, api=sys.modules[__name__])


@common._state_frontend
def _refresh_flat_entry_shards(state):
    result = _storage._refresh_flat_entry_shards(state, api=sys.modules[__name__])
    _bind_parameter_aliases(state, "shard")
    return result


def _bind_entry_aliases(entry, value):
    for owner, attr in getattr(entry, "aliases", ((entry.owner, entry.attr),)):
        object.__setattr__(owner, attr, value)


def _public_shard(state, entry):
    """Publish a logical DTensor while the optimizer owns padded flat storage."""
    if not getattr(state, "frontend_type", None) or not hasattr(entry, "local_shape"):
        return entry.shard
    public = getattr(entry, "public_param", None)
    if public is None or entry.public_storage is not entry.shard:
        local = entry.shard
        if common._prod(entry.local_shape) != entry.shard_numel:
            local = local[:common._prod(entry.local_shape)]
        local = local.reshape(entry.local_shape)
        want_rg = bool(getattr(entry, "requires_grad", False))
        if hasattr(local, "_set_requires_grad_mirrored"):
            local._set_requires_grad_mirrored(want_rg)
        elif want_rg and local.is_stop_grad():
            local.start_grad()
        elif not want_rg and not local.is_stop_grad():
            local.stop_grad()
        if (public is None
                or bool(getattr(public, "_is_meta", False))
                != bool(getattr(local, "_is_meta", False))):
            public = dtensor.DTensor(local, state.mesh, (dtensor.Shard(0),), shape=entry.shape)
            entry.public_param = public
            object.__setattr__(public, "is_leaf", entry.shard.is_backward_leaf)
            object.__setattr__(public, "_jittor_fsdp2_state", state)
            object.__setattr__(public, "_jittor_fsdp2_entry", entry)
            object.__setattr__(public, "_jittor_fsdp2_role", "shard")
        else:
            object.__setattr__(public, "_local_tensor", local)
            if want_rg:
                jt.Var.start_grad(public)
            else:
                jt.Var.stop_grad(public)
        entry.public_storage = entry.shard
    return public


def _bind_parameter_aliases(state, role):
    for entry in getattr(state, "true_fsdp_params", ()):
        value = entry.full_param if role == "full" else _public_shard(state, entry)
        _bind_entry_aliases(entry, value)


class _ShardTensorMethod:
    """Resolve the current shard through weak metadata, never retain its Var."""

    def __init__(self, function, state, entry, role):
        self.function = function
        self.state = weakref.ref(state)
        self.entry = weakref.ref(entry) if entry is not None else None
        self.role = role

    def _resolve_tensor(self, state, entry):
        if entry is None:
            return state.true_fsdp_flat_shard
        if self.role == "grad_shard":
            for current, gradient in zip(
                state.true_fsdp_params, getattr(state, "true_fsdp_last_grads", ())
            ):
                if current is entry:
                    return gradient
            gradient = getattr(entry.shard, "_torch_grad", None)
            if isinstance(gradient, jt.Var):
                return gradient
            raise ReferenceError("the FSDP gradient has been released")
        if self.role == "full" and getattr(entry, "full_param", None) is not None:
            return entry.full_param
        return entry.shard

    def __call__(self, *args, **kwargs):
        state = self.state()
        entry = self.entry() if self.entry is not None else None
        if state is None or self.entry is not None and entry is None:
            raise ReferenceError("the FSDP parameter state has been released")
        tensor = self._resolve_tensor(state, entry)
        return self.function(tensor, *args, **kwargs)


def _fsdp_var_size(var, dim=None):
    """A sharded parameter's Torch-facing size is its global parameter size."""
    entry = getattr(var, "_jittor_fsdp2_entry", None)
    shape = tuple(getattr(entry, "shape", tuple(var.shape)))
    if dim is None:
        return shape
    dim = int(dim)
    if dim < 0:
        dim += len(shape)
    if dim < 0 or dim >= len(shape):
        raise IndexError("dimension out of range")
    return shape[dim]


def _parameter_requires_grad(param):
    return _storage._parameter_requires_grad(param)


def _mark_fsdp_param_var(var, state, entry, role):
    try:
        object.__setattr__(var, "_jittor_fsdp2_state", state)
        object.__setattr__(var, "_jittor_fsdp2_entry", entry)
        object.__setattr__(var, "_jittor_fsdp2_module", getattr(state, "true_fsdp_module", None))
        object.__setattr__(var, "_jittor_fsdp2_role", role)
        object.__setattr__(
            var, "size", _ShardTensorMethod(_fsdp_var_size, state, entry, role)
        )
        object.__setattr__(
            var,
            "_dtensor_device_mesh",
            getattr(state, "mesh", None)
            or dtensor.init_device_mesh("cuda", (common._world_size(),)),
        )
        object.__setattr__(var, "_dtensor_placements", (dtensor.Shard(0),))
        object.__setattr__(var, "device_mesh", getattr(var, "_dtensor_device_mesh"))
        object.__setattr__(var, "placements", getattr(var, "_dtensor_placements"))
        object.__setattr__(
            var,
            "_spec",
            types.SimpleNamespace(
                mesh=getattr(var, "_dtensor_device_mesh"),
                placements=getattr(var, "_dtensor_placements"),
            ),
        )
        # Resolve through weak metadata. Bound native methods retain each
        # temporary Var and leak every superseded all-gathered parameter.
        object.__setattr__(
            var, "to_local", _ShardTensorMethod(_fsdp_var_to_local, state, entry, role)
        )
        object.__setattr__(
            var, "full_tensor", _ShardTensorMethod(_fsdp_var_full_tensor, state, entry, role)
        )
        object.__setattr__(
            var, "redistribute", _ShardTensorMethod(_fsdp_var_redistribute, state, entry, role)
        )
        getattr(var, "__dict__", {}).pop("_local_tensor", None)
    except EXPECTED as exc:
        swallowed(
            "fsdp2/shard.py _mark_fsdp_param_var: object.__setattr__(var, '_jittor_fsdp2_state', state)",
            exc,
        )
    return var


def _fsdp_param_entry(param):
    state = getattr(param, "_jittor_fsdp2_state", None)
    entry = getattr(param, "_jittor_fsdp2_entry", None)
    if state is None or entry is None:
        return None, None
    if not getattr(state, "true_fsdp_initialized", False):
        return None, None
    return state, entry


def is_fsdp_managed_param(param):
    state, entry = _fsdp_param_entry(param)
    return state is not None and entry is not None


def _fsdp_var_to_local(self, *args, **kwargs):
    state, entry = _fsdp_param_entry(self)
    if state is None or entry is None:
        return self
    if getattr(self, "_jittor_fsdp2_role", None) == "grad_shard":
        return self
    return entry.shard


def _fsdp_var_full_tensor(self, *args, **kwargs):
    raw_state = getattr(self, "_jittor_fsdp2_state", None)
    raw_entry = getattr(self, "_jittor_fsdp2_entry", None)
    if (
        raw_state is not None
        and raw_entry is None
        and getattr(raw_state, "true_fsdp_initialized", False)
        and getattr(self, "_jittor_fsdp2_role", None) == "flat_shard"
    ):
        return common._all_gather_shards(self, getattr(raw_state, "shard_group", None))
    state, entry = _fsdp_param_entry(self)
    if state is None or entry is None:
        return self
    if getattr(self, "_jittor_fsdp2_role", None) == "grad_shard":
        return common._full_gradient_from_shard(self, state, entry)
    if (
        getattr(state, "true_fsdp_unsharded", False)
        and getattr(entry, "full_param", None) is not None
    ):
        return entry.full_param
    if getattr(state, "true_fsdp_flat", False):
        full_flat = common._all_gather_shards(
            state.true_fsdp_flat_shard, getattr(state, "shard_group", None)
        )
        return common._unpack_flat_param(state, full_flat, entry)
    gathered = common._all_gather_shards(entry.shard, getattr(state, "shard_group", None))
    full_flat = (
        gathered
        if entry.padded_numel == entry.numel
        else common._slice_flat(gathered, 0, entry.numel)
    )
    return full_flat.reshape(entry.shape)


def _fsdp_var_redistribute(self, device_mesh=None, placements=None, **kwargs):
    try:
        if device_mesh is not None:
            object.__setattr__(self, "_dtensor_device_mesh", device_mesh)
            object.__setattr__(self, "device_mesh", device_mesh)
        if placements is not None:
            object.__setattr__(self, "_dtensor_placements", tuple(placements))
            object.__setattr__(self, "placements", tuple(placements))
        object.__setattr__(
            self,
            "_spec",
            types.SimpleNamespace(
                mesh=getattr(self, "_dtensor_device_mesh", None),
                placements=getattr(self, "_dtensor_placements", ()),
            ),
        )
    except EXPECTED as exc:
        swallowed("fsdp2/shard.py _fsdp_var_redistribute: if device_mesh is not None:", exc)
    return self


def _named_parameters_with_owner(module, recurse=True):
    out = []
    seen = set()

    def child_items(mod):
        try:
            items = mod.named_children()
            if items is not None:
                return list(items)
        except EXPECTED as exc:
            swallowed("fsdp2/shard.py child_items: items = mod.named_children()", exc)
        try:
            modules = getattr(mod, "_modules", None)
            if callable(modules):
                modules = modules()
            if isinstance(modules, dict):
                return list(modules.items())
        except EXPECTED as exc:
            swallowed("fsdp2/shard.py child_items: modules = getattr(mod, '_modules', None)", exc)
        return []

    def visit(mod, prefix=""):
        for name, value, role in mod._var_roles():
            if role != "parameter" or id(value) in seen:
                continue
            seen.add(id(value))
            pname = f"{prefix}.{name}" if prefix else str(name)
            out.append((pname, mod, name, value))
        if recurse:
            for name, value in child_items(mod):
                if isinstance(value, nn.Module):
                    child_prefix = f"{prefix}.{name}" if prefix else str(name)
                    visit(value, child_prefix)

    visit(module)
    return out


def _parameter_aliases(module, recurse=True):
    aliases = {}
    visited = set()

    def visit(mod):
        if id(mod) in visited:
            return
        visited.add(id(mod))
        for name, value, role in mod._var_roles():
            if role == "parameter":
                aliases.setdefault(id(value), []).append((mod, name))
        if recurse:
            for _, child in child_items(mod):
                if isinstance(child, nn.Module):
                    visit(child)

    def child_items(mod):
        try:
            items = mod.named_children()
            if items is not None:
                return list(items)
        except EXPECTED as exc:
            swallowed("fsdp2/shard.py _parameter_aliases: items = mod.named_children()", exc)
        modules = getattr(mod, "_modules", None)
        if callable(modules):
            modules = modules()
        return list(modules.items()) if isinstance(modules, dict) else []

    visit(module)
    return aliases


def _iter_modules(module, recurse=True):
    if recurse and hasattr(module, "modules"):
        try:
            return list(module.modules())
        except EXPECTED as exc:
            swallowed("fsdp2/shard.py _iter_modules: return list(module.modules())", exc)
    return [module]


def _iter_fsdp_modules(module, recurse=True):
    return [m for m in _iter_modules(module, recurse) if getattr(m, "_is_fsdp_module", False)]


def _apply_fsdp_attr(module, name, value, recurse=True):
    targets = _iter_fsdp_modules(module, recurse) or [module]
    for m in targets:
        st = getattr(m, "_fsdp_state", None)
        if st is None:
            st = common.StateRecord()
            object.__setattr__(m, "_fsdp_state", st)
        setattr(st, name, value)


def _init_true_fsdp_state(module, state):
    tensor_types = set()
    for param in module.parameters():
        if is_fsdp_managed_param(param):
            continue
        raw = param._local_tensor if getattr(type(param), "_is_dtensor_class", False) else param
        if getattr(type(raw), "_frontend_backend", None) is not None:
            tensor_types.add(getattr(type(raw), "_frontend_result_type", type(raw)))
    if len(tensor_types) > 1:
        raise TypeError("FSDP parameters must use one tensor frontend")
    state.frontend_type = next(iter(tensor_types), None)
    with common._frontend_scope(state):
        return _init_true_fsdp_state_impl(module, state)


def _init_true_fsdp_state_impl(module, state):
    if getattr(state, "true_fsdp_initialized", False):
        return state
    state.true_fsdp_module = module
    if not common._in_true_distributed():
        state.true_fsdp_initialized = False
        return state
    group = getattr(state, "shard_group", None)
    ws = common._world_size() if group is None else group.size()
    rank = common._rank() if group is None else group.rank()
    ignored_ids = {id(param) for param in getattr(state, "ignored_params", ())}
    params = [
        item
        for item in _named_parameters_with_owner(module, recurse=True)
        if not is_fsdp_managed_param(item[3]) and id(item[3]) not in ignored_ids
    ]
    aliases = _parameter_aliases(module, recurse=True)
    for _, owner, _, _ in params:
        if isinstance(owner, (nn.ParameterList, ParameterListAdapter, ParameterDictAdapter)):
            raise NotImplementedError(
                "FSDP2 cannot shard ParameterList/ParameterDict: its parameter "
                "storage needs container-aware replacement at every shard transition"
            )
    total_numel = sum(common._param_numel(param) for _, _, _, param in params)
    initialized = _storage._init_true_fsdp_state_impl(
        module,
        state,
        params,
        world_size=ws,
        rank=rank,
        shard_dim0=True,
        flat=common._fsdp2_flat_enabled(ws, total_numel, offload=state.offload_params),
        api=sys.modules[__name__],
    )
    for entry, (_, owner, attr, param) in zip(state.true_fsdp_params, params):
        entry.aliases = aliases.get(id(param), ((owner, attr),))
        if entry.shape:
            rows = common._ceil_div(entry.shape[0], ws)
            count = max(0, min(rows, entry.shape[0] - rank * rows))
            entry.local_shape = (count,) + entry.shape[1:]
    _bind_parameter_aliases(state, "shard")
    return initialized


def _unshard_module_params(module):
    with common._frontend_scope(getattr(module, "_fsdp_state", None)):
        return _unshard_module_params_impl(module)


def _compute_shard(state, master_shard):
    return _storage._compute_shard(state, master_shard)


def _cast_floating_tree(value, target):
    return _storage._cast_floating_tree(value, target)


def _unshard_module_params_impl(module):
    state = getattr(module, "_fsdp_state", None)
    entries = getattr(state, "true_fsdp_params", ())
    captured = [getattr(e.owner, e.attr) for e in entries]
    from jittor.autograd.checkpoint import _rematerializing
    replay = (entries and not state.true_fsdp_unsharded and not jt.flags.no_grad
              and _rematerializing.get()
              and state.reshard_after_forward and any(e.requires_grad for e in entries))
    result = _storage._unshard_module_params_impl(module, api=sys.modules[__name__])
    if replay:
        state.checkpoint_shards = captured
        state.checkpoint_backward = True
        op = _CheckpointGather()
        op.state = state
        for entry, full in zip(entries, op(*captured)):
            if entry.requires_grad:
                entry.pending_full_params.pop()
            else:
                full.stop_grad()
            entry.full_param = full
    if state is not None and getattr(state, "true_fsdp_unsharded", False):
        _bind_parameter_aliases(state, "full")
        if isinstance(state, FSDPState) and not jt.flags.no_grad and any(
                e.requires_grad for e in entries):
            _pending_states[id(state)] = state
    return result


def _reshard_module_params(module):
    result = _storage._reshard_module_params(module)
    state = getattr(module, "_fsdp_state", None)
    if state is not None and not getattr(state, "true_fsdp_unsharded", False):
        captured = vars(state).pop("checkpoint_shards", None)
        if captured is not None:
            for entry, value in zip(state.true_fsdp_params, captured):
                _bind_entry_aliases(entry, value)
                entry.full_param = None
        else:
            _bind_parameter_aliases(state, "shard")
    return result


#: Attribute on the FSDP state counting how deep we are inside this module's
#: own forward. See :func:`_execute_with_true_fsdp`.
_EXECUTE_DEPTH_ATTR = "true_fsdp_execute_depth"


def _release_full_params(state):
    if not getattr(state, "true_fsdp_unsharded", False):
        _pending_states.pop(id(state), None)
    return _storage._release_full_params(state)


def _execute_with_true_fsdp(module, orig_execute, *args, **kwargs):
    from jittor.autograd.checkpoint import _rematerializing, _replay_accumulator
    if _rematerializing.get():
        state = getattr(module, "_fsdp_state", None)
        entries = getattr(state, "true_fsdp_params", ())
        # A checkpoint taken inside an unsharded unit has already rebound
        # the full leaves. Replacing them would disconnect its VJP.
        if any(getattr(e.owner, e.attr) is not getattr(e, "public_param", e.shard)
               and tuple(getattr(e.owner, e.attr).shape) != tuple(e.shard.shape)
               for e in entries):
            if (getattr(state, "reshard_after_forward", False) and not state.true_fsdp_execute_depth
                    and _replay_accumulator.get() is None):
                for entry in entries:
                    value = getattr(entry.owner, entry.attr)
                    if value.requires_grad and value.placement_backend > 0:
                        value.register_hook(lambda g, _s=state: _evict_replay_gradient(g, _s))
            return orig_execute(*args, **kwargs)
    return _storage._execute_with_true_fsdp(
        module, orig_execute, *args, api=sys.modules[__name__], **kwargs
    )


def _wrapped_execute(self, *args, **kwargs):
    return _execute_with_true_fsdp(self, self._fsdp_orig_execute, *args, **kwargs)


def _install_true_fsdp_execute(module):
    state = getattr(module, "_fsdp_state", None)
    if state is None or not getattr(state, "true_fsdp_initialized", False):
        return module
    if getattr(module, "_fsdp_orig_execute", None) is not None:
        return module
    orig_execute = getattr(module, "execute", None)
    if not callable(orig_execute):
        return module
    object.__setattr__(module, "_fsdp_orig_execute", orig_execute)

    object.__setattr__(module, "execute", types.MethodType(_wrapped_execute, module))
    if getattr(state, "true_fsdp_params", None):
        _install_managed_forward(module, state)
    return module


def _install_managed_forward(module, state):
    """Route direct subtree calls through the unit owning its parameters."""
    from functools import wraps

    def visit(child):
        if child is not module and "_fsdp_state" in vars(child):
            return False
        owns = id(child) in owners
        for _, nested in child.named_children():
            owns |= visit(nested)
        if owns:
            object.__setattr__(child, "_fsdp_owner_state", state)
            forward = getattr(child, "forward", None)
            if callable(forward) and ("forward" in vars(child) or
                    getattr(forward, "__func__", None) is not getattr(nn.Module, "forward", None)):
                @wraps(forward)
                def wrapped(*args, **kwargs):
                    return _execute_with_true_fsdp(module, forward, *args, **kwargs)
                object.__setattr__(child, "forward", wrapped)
        return owns

    owners = {id(owner) for entry in state.true_fsdp_params for owner, _ in entry.aliases}
    visit(module)


class _CheckpointGather(jt.Function):
    """Connect a checkpoint's detached shard leaves to this unit's gathers."""

    def execute(self, *shards):
        state = self.state
        return tuple(entry.full_param for entry in state.true_fsdp_params)

    def grad(self, *grads):
        # Autograd may visit independent branches in different orders on
        # different ranks. Stage local contributions here and perform
        # reduce-scatter in the optimizer's deterministic state order once
        # replay finishes. On Ascend ACL (64 GiB HBM), avoid 396 synchronous
        # per-parameter D2H copies and stage detached gradients on device with
        # one non-blocking flush per FSDP unit unless CPU staging is requested.
        stage_on_device = _acl_stage_on_device(self.state)
        to_flush = []
        for entry, grad in zip(self.state.true_fsdp_params, grads):
            if grad is None or not entry.requires_grad:
                continue
            contribution = grad.detach() if stage_on_device else grad.detach().cpu()
            previous = getattr(entry, "backward_contribution", None)
            if previous is not None:
                contribution = previous + contribution
            if stage_on_device:
                to_flush.append(contribution)
            else:
                contribution.sync()
            entry.backward_contribution = contribution
        if to_flush:
            jt.sync(to_flush, False, False)
        return (None,) * len(grads)


def _acl_stage_on_device(state=None):
    return common._acl_stage_on_device(state)


def _evict_replay_gradient(gradient, state=None):
    if _acl_stage_on_device(state):
        return
    gradient.migrate_to_cpu()


_FSDP_CONVERTIBLE_DTYPES = (
    "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
)
_APPLIED_FSDP_PARAM_IDS = threading.local()


def _applied_id_set():
    seen = getattr(_APPLIED_FSDP_PARAM_IDS, "ids", None)
    if seen is None:
        seen = set()
        _APPLIED_FSDP_PARAM_IDS.ids = seen
    return seen


def _is_fsdp_param_already_applied(value):
    seen = getattr(_APPLIED_FSDP_PARAM_IDS, "ids", None)
    return bool(seen and id(value) in seen)


def _pad_shard_local(local, shard_numel):
    if getattr(local, "_is_meta", False):
        return _storage._meta_shard_var(shard_numel, local.dtype)
    flat = common._flatten_var(local.detach())
    n = int(flat.numel()) if callable(getattr(flat, "numel", None)) else common._param_numel(flat)
    if n == int(shard_numel):
        return flat
    if n == 0:
        return common._zeros_like_shape(flat, (int(shard_numel),))
    return common._pad_flat(flat, shard_numel)


def _convert_entry_grad_var(state, entry, raw_grad, fn):
    if not isinstance(raw_grad, jt.Var):
        return None
    public = getattr(entry, "public_param", None)
    if getattr(type(public), "_is_dtensor_class", False) and hasattr(entry, "local_shape"):
        local_g = raw_grad[:common._prod(entry.local_shape)].reshape(entry.local_shape)
        grad_dt = dtensor.DTensor(local_g, public.device_mesh, public.placements, shape=entry.shape)
        new_grad = fn(grad_dt)
        new_local = new_grad._local_tensor if getattr(type(new_grad), "_is_dtensor_class", False) else new_grad
        with common._frontend_scope(state), jt.no_grad():
            return _pad_shard_local(new_local, entry.shard_numel)
    new_grad = fn(raw_grad)
    return new_grad.detach() if isinstance(new_grad, jt.Var) else None


def _set_entry_grad_caches(state, entry, index, new_grad):
    object.__setattr__(entry.shard, "_torch_grad", new_grad)
    entry.last_grad = new_grad
    public = getattr(entry, "public_param", None)
    if public is not None and public is not entry.shard:
        object.__setattr__(public, "_torch_grad", new_grad)
    cached_grads = getattr(state, "true_fsdp_last_grads", None)
    if cached_grads is not None:
        if isinstance(cached_grads, tuple):
            cached_grads = list(cached_grads)
            state.true_fsdp_last_grads = cached_grads
        if isinstance(cached_grads, list) and 0 <= index < len(cached_grads):
            cached_grads[index] = new_grad


def _unpack_flat_state(state):
    if not getattr(state, "true_fsdp_flat", False):
        return
    with common._frontend_scope(state), jt.no_grad():
        for entry in state.true_fsdp_params:
            old_grad = getattr(entry.shard, "_torch_grad", None)
            if getattr(entry.shard, "_is_meta", False):
                local = _storage._meta_shard_var(entry.shard_numel, entry.shard.dtype)
            else:
                local = _storage._materialize_initial_shard(entry.shard)
            entry.shard = _mark_fsdp_param_var(local, state, entry, "shard")
            if entry.requires_grad:
                entry.shard.start_grad()
            else:
                entry.shard.stop_grad()
            if isinstance(old_grad, jt.Var):
                object.__setattr__(entry.shard, "_torch_grad", old_grad)
            entry.public_storage = None
    state.true_fsdp_flat = False
    state.true_fsdp_flat_shard = None
    state.true_fsdp_last_flat_grad = None
    state.true_fsdp_flat_full_param = None
    if not getattr(state, "true_fsdp_unsharded", False):
        _bind_parameter_aliases(state, "shard")


def _apply_fsdp_state(state, fn, *, target_entries=None):
    """Apply ``nn.Module._apply`` conversion to FSDP2 shards and public DTensors."""
    entries = list(state.true_fsdp_params if target_entries is None else target_entries)
    if not entries:
        return []
    unsharded = bool(getattr(state, "true_fsdp_unsharded", False))
    results = {}
    any_changed = False
    for entry in entries:
        current = entry.full_param if unsharded else getattr(entry, "public_param", entry.shard)
        replacement = fn(current)
        if not isinstance(replacement, jt.Var):
            raise TypeError(
                "expected Tensor from Module._apply conversion, got %s"
                % (type(replacement).__name__,)
            )
        rep_local = (
            replacement._local_tensor
            if getattr(type(replacement), "_is_dtensor_class", False)
            else replacement
        )
        if entry.requires_grad and _jittor_dtype_name(rep_local.dtype) not in _FSDP_CONVERTIBLE_DTYPES:
            raise RuntimeError(
                "data set to a tensor that requires gradients must be "
                "floating point or complex dtype"
            )
        if replacement is not current:
            any_changed = True
        results[id(entry)] = (current, replacement, rep_local)

    if not any_changed:
        entry_indices = {id(e): idx for idx, e in enumerate(state.true_fsdp_params)}
        cached_grads = getattr(state, "true_fsdp_last_grads", None)
        grad_changed = False
        for entry in entries:
            idx = entry_indices.get(id(entry), -1)
            old_grad = getattr(entry.shard, "_torch_grad", None)
            if not isinstance(old_grad, jt.Var) and cached_grads is not None and 0 <= idx < len(cached_grads):
                old_grad = cached_grads[idx]
            if isinstance(old_grad, jt.Var):
                new_grad = _convert_entry_grad_var(state, entry, old_grad, fn)
                if new_grad is not None and new_grad is not old_grad:
                    _set_entry_grad_caches(state, entry, idx, new_grad)
                    grad_changed = True
            if unsharded and getattr(entry, "full_param", None) is not None:
                old_fg = getattr(entry.full_param, "_torch_grad", None)
                if isinstance(old_fg, jt.Var):
                    new_fg = fn(old_fg)
                    if isinstance(new_fg, jt.Var) and new_fg is not old_fg:
                        new_fg = new_fg.detach()
                        object.__setattr__(entry.full_param, "_torch_grad", new_fg)
                        entry.full_public_grad = new_fg
                        grad_changed = True
        if grad_changed:
            state.true_fsdp_last_flat_grad = None
        return [
            entry.full_param if unsharded else getattr(entry, "public_param", entry.shard)
            for entry in entries
        ]

    cached_grads = getattr(state, "true_fsdp_last_grads", None)
    old_grads = {}
    old_full_grads = {}
    for idx, entry in enumerate(state.true_fsdp_params):
        og = getattr(entry.shard, "_torch_grad", None)
        if not isinstance(og, jt.Var) and cached_grads is not None and idx < len(cached_grads):
            og = cached_grads[idx]
        old_grads[id(entry)] = og
        if unsharded and getattr(entry, "full_param", None) is not None:
            old_full_grads[id(entry)] = getattr(entry.full_param, "_torch_grad", None)
    rebuilt_public = False

    def _shard_from_entry_result(entry):
        if id(entry) not in results:
            return entry.shard
        _cur, _rep, rep_local = results[id(entry)]
        if unsharded:
            if getattr(rep_local, "_is_meta", False):
                return _storage._meta_shard_var(entry.shard_numel, rep_local.dtype)
            flat = common._flatten_var(rep_local.detach())
            padded = common._pad_flat(flat, entry.padded_numel)
            return common._slice_flat(
                padded, int(state.true_fsdp_rank) * int(entry.shard_numel), int(entry.shard_numel)
            )
        return _pad_shard_local(rep_local, entry.shard_numel)

    if unsharded:
        state.true_fsdp_flat_full_param = None
        for entry in entries:
            current, replacement, _ = results[id(entry)]
            if replacement is not current:
                entry.full_public_grad = None
                if getattr(replacement, "_is_meta", False) != getattr(current, "_is_meta", False):
                    entry.full_param = _mark_fsdp_param_var(replacement, state, entry, "full")
                    if entry.requires_grad:
                        entry.full_param.start_grad()
                    else:
                        entry.full_param.stop_grad()
                    _bind_entry_aliases(entry, entry.full_param)
                else:
                    on_cpu = replacement.location() == "cpu"
                    current._rebind_detached(replacement.detach())
                    if on_cpu and current.location() != "cpu":
                        current._rebind_detached(replacement.detach().cpu())

    if getattr(state, "true_fsdp_flat", False):
        with common._frontend_scope(state), jt.no_grad():
            padded = [_shard_from_entry_result(entry) for entry in state.true_fsdp_params]
        keys = {
            (
                _jittor_dtype_name(p.dtype),
                str(getattr(p, "device", p.location())),
                bool(getattr(p, "_is_meta", False)),
            )
            for p in padded
        }
        if len(keys) == 1:
            all_meta = bool(getattr(padded[0], "_is_meta", False))
            with common._frontend_scope(state), jt.no_grad():
                if all_meta:
                    new_flat = _storage._meta_shard_var(
                        state.true_fsdp_flat_shard_numel, padded[0].dtype
                    )
                else:
                    joined = padded[0] if len(padded) == 1 else jt.concat(padded, dim=0)
                    new_flat = _storage._materialize_initial_shard(joined)
            with common._frontend_scope(state):
                prev_public = {id(e): getattr(e, "public_param", None) for e in state.true_fsdp_params}
                state.true_fsdp_flat_shard = _mark_fsdp_param_var(new_flat, state, None, "flat_shard")
                if any(e.requires_grad for e in state.true_fsdp_params):
                    new_flat.start_grad()
                else:
                    new_flat.stop_grad()
                for e in state.true_fsdp_params:
                    e.dtype = new_flat.dtype
                    if not unsharded:
                        e.full_param = None
                        e.full_public_grad = None
                        e.pending_full_params = []
                _storage._refresh_flat_entry_shards(state, api=sys.modules[__name__])
                if not unsharded:
                    _bind_parameter_aliases(state, "shard")
                for e in state.true_fsdp_params:
                    if getattr(e, "public_param", None) is not prev_public[id(e)]:
                        rebuilt_public = True
        else:
            _unpack_flat_state(state)

    if not getattr(state, "true_fsdp_flat", False):
        for entry in entries:
            prev_public = getattr(entry, "public_param", None)
            with common._frontend_scope(state), jt.no_grad():
                new_shard = _shard_from_entry_result(entry)
                if not getattr(new_shard, "_is_meta", False):
                    new_shard = _storage._materialize_initial_shard(new_shard)
            with common._frontend_scope(state):
                entry.shard = _mark_fsdp_param_var(new_shard, state, entry, "shard")
                if entry.requires_grad:
                    entry.shard.start_grad()
                else:
                    entry.shard.stop_grad()
                entry.dtype = entry.shard.dtype
                entry.public_storage = None
                if not unsharded:
                    entry.full_param = None
                    entry.full_public_grad = None
                    entry.pending_full_params = []
                    _bind_entry_aliases(entry, _public_shard(state, entry))
                if getattr(entry, "public_param", None) is not prev_public:
                    rebuilt_public = True

    state.true_fsdp_last_flat_grad = None
    if not unsharded:
        state.true_fsdp_flat_full_param = None
    for idx, entry in enumerate(state.true_fsdp_params):
        old_grad = old_grads.get(id(entry))
        if isinstance(old_grad, jt.Var):
            if id(entry) in results:
                new_grad = _convert_entry_grad_var(state, entry, old_grad, fn)
            else:
                new_grad = old_grad
            if isinstance(new_grad, jt.Var):
                _set_entry_grad_caches(state, entry, idx, new_grad)
        if unsharded and getattr(entry, "full_param", None) is not None:
            old_fg = old_full_grads.get(id(entry))
            if isinstance(old_fg, jt.Var):
                new_fg = fn(old_fg).detach() if id(entry) in results else old_fg
                if isinstance(new_fg, jt.Var):
                    object.__setattr__(entry.full_param, "_torch_grad", new_fg)
                    entry.full_public_grad = new_fg

    if rebuilt_public:
        from . import optimizer as _fsdp_optimizer
        _fsdp_optimizer._refresh_all_optimizer_fsdp_params((state,))

    return [
        entry.full_param if unsharded else getattr(entry, "public_param", entry.shard)
        for entry in entries
    ]


def _apply_fsdp_param_var(value, fn, is_parameter=True):
    """Handle one FSDP-managed parameter inside ``Module._apply``."""
    if _is_fsdp_param_already_applied(value):
        return True
    if not is_parameter:
        return False
    state, entry = _fsdp_param_entry(value)
    if state is None or entry is None:
        return False
    _apply_fsdp_state(state, fn, target_entries=(entry,))
    return True


def _apply_fsdp_module(module, fn, *, recurse=True, super_apply):
    state = getattr(module, "_fsdp_state", None)
    if state is None or not getattr(state, "true_fsdp_initialized", False):
        return super_apply(fn, recurse=recurse)
    entries = (
        list(state.true_fsdp_params)
        if recurse
        else [e for e in state.true_fsdp_params if e.owner is module]
    )
    applied_values = _apply_fsdp_state(state, fn, target_entries=entries) if entries else []
    seen = _applied_id_set()
    added = [id(v) for v in applied_values if id(v) not in seen]
    seen.update(added)
    try:
        return super_apply(fn, recurse=recurse)
    finally:
        for vid in added:
            seen.discard(vid)
