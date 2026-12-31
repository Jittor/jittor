"""Live optimizer state mappings and per-parameter step metadata.

Update arithmetic stays in native optimizer algorithms. Public optimizer API
bindings stay in optimizer_api; this module owns their state-view helpers.
"""
from collections import defaultdict
from collections.abc import ItemsView, KeysView, Mapping
import weakref
import jittor as jt
from .tensor_state import get_tensor_state
from ..diagnostics import swallowed
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import placement_scope_like as _placement_scope_like
from .context import get_install_context
from .optimizer_adam import _AdamStep
from .. import optimizer_kinds as _optimizer_kinds
from jittor.optim.algorithms import adam as _adam
from jittor.optim.algorithms.sgd import (
    MOMENTUM_INITIALIZED as _MOMENTUM_INITIALIZED,
    momentum_initialized_flags as _momentum_initialized_flags,
)


def _adam_state_realigned(group, buffers, index, buffer):
    """Only a new variance's first relocation can count toward its first update."""
    if (buffers is group.get("values") and group.get("decoupled_weight_decay")
            and group.get("fused") is not True and group.get("foreach") is not True
            and buffer._autograd_version() == 1):
        steps = group.get("_torch_steps")
        if steps is None or index >= len(steps) or int(steps[index]) == 0:
            buffer._adam_variance_relocation = 1


def _write_adamw_variance(target, value):
    # mul_ and addcmul_ appear as two mutations even with one storage write.
    before = target._autograd_version()
    _adam._update_preserve_dtype(target, value)
    if target._autograd_version() == before + 1:
        if target.__dict__.pop("_adam_variance_relocation", None) != before:
            target._bump_inplace_version()


def _param_steps(pg):
    """Read step counts through optimizer_api, their registered owner."""
    from .optimizer_api import _torch_param_steps
    return _torch_param_steps(pg)


#: Torch state-dict key -> native optimizer buffer key, per optimizer kind.
#: This table is the single owner of the name translation: `state_dict`,
#: `load_state_dict` and the live `state` view all read it, so adding a state
#: key means editing one place instead of three.
_TORCH_TO_NATIVE_STATE = {
    "adam": {"exp_avg": "m", "exp_avg_sq": "values"},
    "adamw": {"exp_avg": "m", "exp_avg_sq": "values"},
    "sgd": {"momentum_buffer": "values"},
    "rmsprop": {"square_avg": "values", "grad_avg": "grad_avgs",
                "momentum_buffer": "momentum_buffers"},
    "adagrad": {"sum": "values"},
    "adan": {"exp_avg": "m", "exp_avg_sq": "v",
             "exp_avg_diff": "d", "pre_grad": "pre_grad"},
}
_NATIVE_TO_TORCH_STATE = {
    kind: {native: torch for torch, native in names.items()}
    for kind, names in _TORCH_TO_NATIVE_STATE.items()
}


_GROUP_INTERNALS = frozenset({
    "params", "grads", "m", "values", "v", "d", "pre_grad", "grad_avgs",
    "momentum_buffers", "_torch_steps", "_adagrad_steps", "_torch_adam_params",
    _MOMENTUM_INITIALIZED,
})


def _loaded_group(kind, saved, current):
    # Only native storage and the live parameters belong to the destination.
    # Old checkpoints acquire the algorithm's __setstate__ defaults, even if
    # the new optimizer was constructed with different execution options.
    group = {k: v for k, v in saved.items() if k not in _GROUP_INTERNALS}
    if "param_names" in current:
        group.setdefault("param_names", current["param_names"])
    if kind in ("adam", "adamw", "sgd", "rmsprop", "adagrad"):
        group.setdefault("maximize", False)
        group.setdefault("foreach", None)
        group.setdefault("differentiable", False)
        if kind != "rmsprop":
            group.setdefault("fused", None)
        if kind in ("adam", "adamw", "rmsprop"):
            group.setdefault("capturable", False)
        if kind in ("adam", "adamw"):
            group.setdefault("amsgrad", False)
            group.setdefault("decoupled_weight_decay", False)
            if kind == "adamw":
                group["decoupled_weight_decay"] = True
        elif kind == "sgd":
            group.setdefault("nesterov", False)
        elif kind == "rmsprop":
            group.setdefault("momentum", 0)
            group.setdefault("centered", False)
    return group


def _native_state_key(kind, torch):
    """The native buffer key for a Torch state key, or None."""
    return _TORCH_TO_NATIVE_STATE.get(kind, {}).get(torch)


def _native_optimizer_buffer(value, existing=None):
    """Give a loaded buffer the same base type as the one it replaces.

    ``load_state_dict`` materialises state through the Torch facade, whose
    Tensor is a ``jt.Var`` subclass with its own promotion rules. Native
    algorithms (Adam, AdamW, Adagrad) keep native Vars in ``param_groups``;
    loading a frontend Tensor there makes the next update take the frontend
    operator path and drift in the last bits. Algorithms whose buffers are
    frontend Tensors (SGD's momentum) must keep that type, because the public
    ``state`` view exposes the object and callers read ``.device`` from it.
    """
    if (existing is not None and type(existing) is jt.Var
            and isinstance(value, jt.Var) and type(value) is not jt.Var):
        return jt.Var(value)
    return value


def _rmsprop_state_enabled(pg, torch_key):
    if torch_key == "grad_avg":
        return bool(pg.get("centered", False))
    if torch_key == "momentum_buffer":
        return float(pg.get("momentum", 0) or 0) > 0
    return True


def _restore_state_buffer(value, param, existing, kind):
    """Align a loaded state tensor to ``param``'s dtype/device in owned storage."""
    if not isinstance(value, jt.Var):
        return value
    p_dtype = _jittor_dtype_name(param.dtype)
    cast_dtype = (param.dtype if kind != "adagrad"
                  and p_dtype.startswith(("float", "bfloat", "complex")) else None)
    target_dev = getattr(param, "device", None)
    with _placement_scope_like(param):
        if target_dev is not None and hasattr(value, "to") and type(value) is not jt.Var:
            kw = {"device": target_dev}
            if cast_dtype is not None:
                kw["dtype"] = cast_dtype
            aligned = value.to(**kw)
        else:
            aligned = value
            if cast_dtype is not None and _jittor_dtype_name(aligned.dtype) != p_dtype:
                aligned = aligned.cast(p_dtype)
            p_backend = int(getattr(param, "placement_backend", -1))
            if p_backend == 0:
                aligned = aligned._copy_to_cpu()
            elif p_backend > 0:
                aligned = aligned.to_device(int(param.device_id))
            elif target_dev is not None and str(target_dev).startswith("cpu"):
                aligned = aligned._copy_to_cpu()
        owned = aligned.clone().stop_grad()
        return _native_optimizer_buffer(owned, existing)


def _restore_adam_step(value, param, pg):
    """Clone a loaded Adam/AdamW step tensor into owned storage matching moments."""
    fused = bool(pg.get("fused") or pg.get("capturable"))
    aligned = value
    if fused:
        if hasattr(aligned, "to") and type(aligned) is not jt.Var:
            f32 = get_install_context(jt).target_namespace.float32
            aligned = aligned.to(device=param.device, dtype=f32)
        elif isinstance(aligned, jt.Var):
            if _jittor_dtype_name(aligned.dtype) != "float32":
                aligned = aligned.cast("float32")
            p_backend = int(getattr(param, "placement_backend", -1))
            if p_backend == 0:
                aligned = aligned._copy_to_cpu()
            elif p_backend > 0:
                aligned = aligned.to_device(int(param.device_id))
    with _placement_scope_like(aligned):
        return aligned.clone().stop_grad()


def _adagrad_step_tensor(value):
    """Create Torch's host step scalar through its placement-aware factory."""
    torch_owner = get_install_context(jt).target_namespace
    return torch_owner.tensor(float(value), dtype=torch_owner.float32, device="cpu").stop_grad()


def _prepare_loaded_group(current, saved, slots, kind, entries):
    """Complete all conversions in new slots, keeping the live buffers untouched."""
    group = dict(saved, params=current["params"])
    for key in _NATIVE_TO_TORCH_STATE.get(kind, ()):
        if isinstance(current.get(key), list):
            group[key] = list(current[key])
    if kind == "sgd":
        group[_MOMENTUM_INITIALIZED] = [False] * len(slots)
    if kind == "adagrad":
        group["_adagrad_steps"] = [_adagrad_step_tensor(step) for _, step in slots]
    steps = _param_steps(group)
    for i, (state, step) in enumerate(slots):
        param = group["params"][i]
        for field, native in _TORCH_TO_NATIVE_STATE.get(kind, {}).items():
            if i >= len(group.get(native, ())):
                continue
            old = group[native][i]
            if field not in state or (field == "momentum_buffer" and state[field] is None):
                group[native][i] = _empty_buffer(old, kind)
                continue
            group[native][i] = _restore_state_buffer(state[field], param, old, kind)
            entries[i][field] = group[native][i]
            if kind == "sgd" and field == "momentum_buffer":
                group[_MOMENTUM_INITIALIZED][i] = True
        if kind in ("adam", "adamw") and isinstance(state.get("step"), jt.Var):
            steps[i] = _restore_adam_step(state["step"], param, group)
        elif (kind in ("adam", "adamw") and step == 0
              and "exp_avg" in state and "exp_avg_sq" in state):
            g = get_install_context(jt).target_namespace
            fused = group.get("fused") or group.get("capturable")
            device = param.device if fused else "cpu"
            dtype = g.float64 if not fused and g.get_default_dtype() == g.float64 else g.float32
            steps[i] = g.tensor(0., dtype=dtype, device=device)
        elif kind != "adagrad":
            steps[i] = step
        if "step" in state:
            entries[i]["step"] = steps[i].tensor() if isinstance(steps[i], _AdamStep) else steps[i]
    # A checkpoint restore can rotate shard views between planning and commit.
    del group["params"]
    group.pop("_torch_adam_params", None)
    return group


def _step_count(value):
    return int(value.item()) if isinstance(value, jt.Var) else int(value)


def _torch_optimizer_kind(opt):
    """Which optimizer's state layout `opt` has.

    Identity through the MRO, not a substring of the class name -- `SGDW`
    and `MyAdamWrapper` used to match rules they do not implement. This
    answer only describes *state layout* (which keys `state` and
    `state_dict()` expose), so unlike the FSDP2 one it does not refuse a
    subclass that overrides step(): such a subclass still keeps the base
    class's state arrays. It falls back to the lowercased class name so an
    unrecognised optimizer keeps its previous, harmless behaviour here.

    See jittor/compat/optimizer_kinds.py.
    """
    return (_optimizer_kinds.kind_of(opt)
            or type(opt).__name__.lower())


def _uses_native_state(kind):
    return kind in _TORCH_TO_NATIVE_STATE or kind == "lbfgs"


def _empty_buffer(buffer, kind):
    """Detach old aliases and preserve the native buffer type and placement."""
    if not isinstance(buffer, jt.Var):
        return None
    factory = jt if type(buffer) is jt.Var else get_install_context(jt).target_namespace
    zero = factory.zeros_like(buffer)
    if kind == "sgd":
        zero = zero.contiguous()
    return zero.stop_grad()


def _load_custom_parameter_state(value, param, group, field=None):
    if isinstance(value, jt.Var):
        if field == "step":
            if not (group.get("fused") or group.get("capturable")):
                return value
            dtype = get_install_context(jt).target_namespace.float32
        else:
            dtype = param.dtype if param.is_floating_point() else value.dtype
        return value.to(device=param.device, dtype=dtype)
    if isinstance(value, Mapping):
        return {key: _load_custom_parameter_state(item, param, group, key)
                for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return type(value)(_load_custom_parameter_state(item, param, group) for item in value)
    return value


class _StateDict(dict):
    """Route dict's C-level mutators through the write-through operations."""

    _missing = object()

    def __getitem__(self, key):
        self._refresh()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        self._refresh()
        return dict.get(self, key, default)

    def __contains__(self, key):
        return self.get(key, self._missing) is not self._missing

    def __or__(self, other):
        self._refresh()
        return dict.__or__(self, other)

    def __ror__(self, other):
        self._refresh()
        return dict.__ror__(self, other)

    def __iter__(self):
        self._refresh()
        return dict.__iter__(self)

    def __len__(self):
        self._refresh()
        return dict.__len__(self)

    def keys(self):
        self._refresh()
        return dict.keys(self)

    def items(self):
        self._refresh()
        return dict.items(self)

    def values(self):
        self._refresh()
        return dict.values(self)

    def __eq__(self, other):
        self._refresh()
        if isinstance(other, _StateDict):
            other._refresh()
        return dict.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    def __repr__(self):
        self._refresh()
        return dict.__repr__(self)

    def __reversed__(self):
        self._refresh()
        return dict.__reversed__(self)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def pop(self, key, default=_missing, /):
        value = self.get(key, self._missing)
        if value is not self._missing:
            del self[key]
            return value
        if default is self._missing:
            raise KeyError(key)
        return default

    def popitem(self):
        if not self:
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(self))
        return key, self.pop(key)


def _state_key(param):
    # Native Var has no Python hash. Torch tensors and user-defined keys
    # keep their normal dict semantics. The entry retains the Var itself.
    return (jt.Var, id(param)) if type(param) is jt.Var else param


class _ParamState(_StateDict):
    def __new__(cls, *args, **kwargs):
        # Reconstructing a mapping from entries produces a detached copy.
        if len(args) <= 1:
            return dict(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, owner, param, values):
        dict.__init__(self, values)
        self._owner_ref = weakref.ref(owner)
        self._param = param

    def _owner(self):
        owner = self._owner_ref()
        if owner is not None and dict.get(owner, _state_key(self._param)) is self:
            return owner

    def _refresh(self):
        # An empty entry can be retained across the first native update.
        # Initialized Adam and SGD entries already hold live tensors.
        owner = self._owner()
        if owner is not None and (not dict.__len__(self) or owner._kind in ("rmsprop", "adan")):
            owner.get(self._param)

    def __setitem__(self, key, value):
        self._refresh()
        owner = self._owner()
        if owner is not None:
            owner._set_field(self._param, key, value)
        dict.__setitem__(self, key, value)
        if owner is not None:
            owner._track_entry(self._param, self)

    def __delitem__(self, key):
        self._refresh()
        dict.__delitem__(self, key)
        owner = self._owner()
        if owner is not None:
            owner._delete_field(self._param, key, self)

    def clear(self):
        owner = self._owner()
        if owner is not None:
            owner._reset(self._param)
        dict.clear(self)

    def __reduce__(self):
        return dict, (dict(self),)

    def copy(self):
        return dict(self)

    __copy__ = copy

    def __deepcopy__(self, memo):
        from copy import deepcopy
        result = {}
        memo[id(self)] = result
        for key, value in self.items():
            result[key] = deepcopy(value, memo)
        return result


class _StateItems(ItemsView):
    def __iter__(self):
        # A single pass avoids looking up every parameter in every group.
        self._mapping._refresh()
        for key, entry in dict.items(self._mapping):
            yield (entry._param if isinstance(entry, _ParamState) else key), entry


class _OptState(_StateDict):
    """Expose native slots lazily, keeping custom fields in the live dict.

    Native updates don't visit this mapping. Refresh just the requested slot
    on lookup, or walk groups once for iteration and checkpoint export.
    """

    def __init__(self, opt):
        self._opt = weakref.proxy(opt)
        self._kind = _torch_optimizer_kind(opt)
        self._incomplete = {}

    def _find(self, param):
        for pg in self._opt.param_groups:
            for i, p in enumerate(pg.get("params", [])):
                if p is param:
                    return pg, i
        return None, None

    def _slot(self, key):
        return self._find(key) if _uses_native_state(self._kind) else (None, None)

    def _track_entry(self, param, entry):
        # A partial entry must stay incomplete until the caller repairs it.
        if self._kind not in ("adam", "adamw", "rmsprop", "adagrad"):
            return
        self._incomplete.pop(id(param), None)
        if not dict.__len__(entry) and self._kind != "adagrad":
            return
        group = self._find(param)[0] if self._kind == "rmsprop" else None
        for key in (*_TORCH_TO_NATIVE_STATE[self._kind], "step"):
            if group is not None and not _rmsprop_state_enabled(group, key):
                continue
            if not dict.__contains__(entry, key):
                if key == "step" and self._kind in ("adam", "adamw"):
                    # Adam permits seeding both moments before its first step.
                    # A previously initialized counter is an _AdamStep, even
                    # when the caller has reset the tensor's value to zero.
                    pg, i = self._find(param)
                    if not _param_steps(pg)[i]:
                        continue
                self._incomplete[id(param)] = key
                return

    def _restore(self, entries, extra):
        dict.clear(self)
        self._incomplete.clear()
        dict.update(self, extra)
        for param, values in entries.values():
            dict.__setitem__(self, _state_key(param), _ParamState(self, param, values))
            self._track_entry(param, values)

    def _rebind(self, replacements):
        for old, new in replacements:
            if dict.__contains__(self, old):
                entry = dict.pop(self, old)
                if isinstance(entry, _ParamState):
                    entry._param = new
                dict.__setitem__(self, new, entry)
            if id(old) in self._incomplete:
                self._incomplete[id(new)] = self._incomplete.pop(id(old))

    def _reset(self, param):
        pg, i = self._slot(param)
        if pg is None:
            return
        self._reset_slot(pg, i, _param_steps(pg))
        self._sync_n_step()

    def _reset_slot(self, pg, i, steps):
        param = pg["params"][i]
        self._incomplete.pop(id(param), None)
        if "_adagrad_steps" in pg:
            self._incomplete[id(param)] = "sum"
            steps[i] = _adagrad_step_tensor(0)
        else:
            list.__setitem__(steps, i, 0)
        if self._kind == "sgd":
            _momentum_initialized_flags(pg)[i] = False
        for key in _NATIVE_TO_TORCH_STATE.get(self._kind, ()):
            buffers = pg.get(key)
            if isinstance(buffers, list) and i < len(buffers):
                buffers[i] = _empty_buffer(buffers[i], self._kind)

    def _delete_field(self, param, key, entry):
        if not dict.__len__(entry):
            self._reset(param)
        elif self._kind == "sgd" and key == "momentum_buffer":
            self._set_field(param, key, None)
        else:
            self._track_entry(param, entry)

    def _sync_n_step(self):
        self._opt.n_step = max(
            (_step_count(step) for pg in self._opt.param_groups
             for step in _param_steps(pg)), default=0)

    def _set_field(self, param, key, value):
        pg, i = self._find(param)
        if pg is None:
            raise KeyError(param)
        kind = self._kind
        if key == "step":
            if isinstance(value, jt.Var) and kind not in ("adam", "adamw"):
                value = value.item()
            steps = _param_steps(pg)
            if kind == "adagrad":
                steps[i].update(_adagrad_step_tensor(value))
            else:
                steps[i] = value if isinstance(value, jt.Var) else int(value)
            self._sync_n_step()
            return
        target = _native_state_key(kind, key)
        buffers = pg.get(target) if target is not None else None
        if kind == "sgd" and key == "momentum_buffer" and value is None:
            # torch's "no buffer yet": the next momentum update seeds it.
            if isinstance(buffers, list) and i < len(buffers) \
                    and isinstance(buffers[i], jt.Var):
                buffers[i] = _empty_buffer(buffers[i], kind)
            _momentum_initialized_flags(pg)[i] = False
            return
        if isinstance(buffers, list) and i < len(buffers):
            # A live `state[p][key] = value` keeps the caller's object: the
            # Torch contract exposes that exact tensor. Only checkpoint
            # loading has to restore the native base type.
            buffers[i] = value
            if kind == "sgd" and key == "momentum_buffer":
                _momentum_initialized_flags(pg)[i] = True

    def _refresh_slot(self, param, pg, i, step):
        entry = dict.get(self, _state_key(param))
        kind = self._kind
        if id(param) in self._incomplete:
            return
        if kind == "sgd":
            if not _momentum_initialized_flags(pg)[i]:
                return
        elif kind != "adagrad" and not isinstance(step, _AdamStep) and int(step) <= 0:
            return
        if entry is None:
            entry = _ParamState(self, param, {})
            dict.__setitem__(self, _state_key(param), entry)
        for native, key in _NATIVE_TO_TORCH_STATE[kind].items():
            if kind == "rmsprop" and not _rmsprop_state_enabled(pg, key):
                continue
            if native in pg and i < len(pg[native]):
                dict.__setitem__(entry, key, pg[native][i])
        if kind != "sgd":
            if isinstance(step, _AdamStep):
                step = step.tensor()
            elif kind != "adagrad":
                step = float(step)
            dict.__setitem__(entry, "step", step)

    def _refresh(self):
        if self._kind in _NATIVE_TO_TORCH_STATE:
            for pg in self._opt.param_groups:
                steps = _param_steps(pg)
                for i, param in enumerate(pg["params"]):
                    self._refresh_slot(param, pg, i, steps[i])

    def get(self, param, default=None):
        pg, i = self._slot(param)
        if pg is not None and self._kind in _NATIVE_TO_TORCH_STATE:
            self._refresh_slot(param, pg, i, _param_steps(pg)[i])
        return dict.get(self, _state_key(param), default)

    def __getitem__(self, param):
        result = self.get(param, self._missing)
        if result is self._missing:
            result = {} if self._slot(param)[0] is None else _ParamState(self, param, {})
            dict.__setitem__(self, _state_key(param), result)
        return result

    def __setitem__(self, param, value):
        if self._slot(param)[0] is None:
            dict.__setitem__(self, _state_key(param), value)
            return
        if not isinstance(value, Mapping):
            raise TypeError("optimizer state must be a mapping")
        if dict.get(self, _state_key(param)) is value:
            return
        entry = _ParamState(self, param, value)
        self._reset(param)
        for key, item in entry.items():
            self._set_field(param, key, item)
        dict.__setitem__(self, _state_key(param), entry)
        self._track_entry(param, entry)

    def __delitem__(self, param):
        if param not in self:
            raise KeyError(param)
        self._reset(param)
        dict.__delitem__(self, _state_key(param))

    def clear(self):
        self._incomplete.clear()
        if _uses_native_state(self._kind):
            for pg in self._opt.param_groups:
                steps = _param_steps(pg)
                for i in range(len(steps)):
                    self._reset_slot(pg, i, steps)
            self._opt.n_step = 0
        dict.clear(self)

    def __iter__(self):
        return (key for key, _ in self.items())

    def __reversed__(self):
        self._refresh()
        for key in dict.__reversed__(self):
            entry = dict.__getitem__(self, key)
            yield entry._param if isinstance(entry, _ParamState) else key

    def keys(self):
        return KeysView(self)

    def items(self):
        return _StateItems(self)

    def copy(self):
        return defaultdict(dict, self.items())

    __copy__ = copy

    def __reduce__(self):
        return defaultdict, (dict, dict(self.items()))

    def setdefault(self, param, default=None):
        if default is None and self._slot(param)[0] is not None:
            return self[param]
        return super().setdefault(param, default)

    def get_state_dict_key(self, param):
        return self._find(param)


def _validate_active_state(opt, *, grad_at=None):
    # Native buffers remain allocated when a public key is deleted. Check
    # incomplete entries before dispatch, only for parameters with gradients.
    view = opt.__dict__.get("_torch_state_view")
    if view is None or not view._incomplete:
        return
    for pg in opt.param_groups:
        grads = pg.get("grads") or ()
        for i, param in enumerate(pg["params"]):
            missing = view._incomplete.get(id(param))
            if missing is None:
                continue
            if grad_at is not None:
                grad = grad_at(grads, i, param)
            else:
                grad = grads[i] if i < len(grads) else None
            if grad is not None:
                raise KeyError(missing)


def _state_setter(self, value):
    if not isinstance(value, Mapping):
        raise TypeError("optimizer state must be a mapping")
    view = self.state
    if value is not view:
        view.clear()
        view.update(value)


def _bf16_replay_signature(opt, group, decoupled_weight_decay=True):
    # Replacing a list slot is different from changing its existing tensor:
    # the retained step graph owns the old Python holder, not the mapping.
    params = group['params']
    return (tuple(map(id, opt.param_groups)), id(group.get('_torch_steps')),
            tuple((id(p), p.requires_grad,
                   bool(getattr(getattr(p, '_jittor_gradient_hooks', None), 'hooks', None)),
                   bool(getattr(p, '_torch_post_accumulate_hooks', None)),
                   hasattr(p, '_jittor_ddp_state'), hasattr(p, '_jittor_fsdp2_entry')) for p in params),
            tuple(map(id, group['m'])), tuple(map(id, group['values'])), int(jt.flags.amp_reg),
            bool(group.get('decoupled_weight_decay', decoupled_weight_decay)),
            tuple(group.get(k) for k in ('fused', 'foreach', 'amsgrad', 'maximize',
                                         'differentiable', 'capturable')),
            opt.__dict__.get('_amp_found_inf') is None)


def _select_rocm_bf16_adamw(opt, pg, active, decoupled_weight_decay, lr, b0, b1,
                            weight_decay, eps, step_capture, optimizer_update_fn):
    from jittor._runtime import dispatch as _dispatch
    from .context import get_install_context
    if (opt.__dict__.get('_amp_found_inf') is not None
            or not all(type(x) in (float, int) for x in (lr, b0, b1, weight_decay, eps))
            or _dispatch.dispatch_context(active[0][0]).backend != 'rocm'):
        return None
    frontend = get_install_context(jt).target_namespace
    types = (jt.core.Var, frontend.Tensor, frontend.nn.Parameter)
    if not (all(type(t) in types for row in active for t in row[:4])
            and all(type(t) is jt.Var or getattr(type(t), '_optimizer_update', None)
                    is optimizer_update_fn for row in active for t in row[:3])):
        return None
    fused_impl = _dispatch.select_kernel('optim.torch_adamw_bf16', active)
    if fused_impl is not None and step_capture.active():
        # An optimizer-only closure could be reading stale external
        # .grad objects on every replay. Do not extend admission to it.
        if not step_capture.captures_gradients_of([row[0] for row in active]):
            step_capture.refuse('BF16 AdamW needs gradients from the captured backward')
        step_capture.guard(
            lambda g=pg, d=decoupled_weight_decay: _bf16_replay_signature(opt, g, d)
        )
    return fused_impl


def _clear_other_optimizers_grads(opt, param_ids):
    if not param_ids:
        return
    for ref in get_tensor_state(jt).active_optimizers:
        other = ref() if callable(ref) else ref
        if other is None or other is opt:
            continue
        cleared_here = set()
        has_remaining_grad = False
        for group in getattr(other, "param_groups", []):
            grads = group.get("grads")
            for i, p in enumerate(group.get("params", [])):
                pid = id(p)
                if pid in param_ids:
                    if grads is not None and i < len(grads):
                        grads[i] = None
                    cleared_here.add(pid)
                else:
                    g_i = grads[i] if (grads is not None and i < len(grads)) else None
                    if g_i is not None or (isinstance(p, jt.Var) and getattr(p, "_torch_grad", None) is not None):
                        has_remaining_grad = True
        if cleared_here:
            try:
                grad_map = getattr(other, "_grad_map", None)
                if isinstance(grad_map, dict):
                    for pid in cleared_here:
                        grad_map.pop(pid, None)
                if not has_remaining_grad:
                    object.__setattr__(other, "_torch_backward_advanced_n_step", False)
            except (AttributeError, TypeError) as exc:
                swallowed("torch/optimizer_state.py _clear_other_optimizers_grads", exc)
