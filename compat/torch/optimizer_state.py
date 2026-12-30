"""Live optimizer state mappings and per-parameter step metadata.

Update arithmetic stays in native optimizer algorithms. Public optimizer API
bindings stay in optimizer_api; this module owns their state-view helpers.
"""
from collections.abc import Mapping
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


# Parameter identities, live gradients and native slot arrays belong to the
# optimizer. They are never hyperparameters in a Torch state dict.
_RUNTIME_GROUP_FIELDS = frozenset({
    "params", "grads", "_torch_steps", "_adagrad_steps", "_torch_adam_params",
    _MOMENTUM_INITIALIZED,
}).union(*_NATIVE_TO_TORCH_STATE.values())


def _prepare_loaded_steps(group, slots, kind, g):
    # Never reset counters in a shallow copy. The live Adam counters and SGD
    # flags can still be referenced by callers of state or state_dict.
    group.pop("_torch_steps", None)
    if kind == "sgd":
        group[_MOMENTUM_INITIALIZED] = [False] * len(slots)
    if kind == "adagrad":
        group["_adagrad_steps"] = [_adagrad_step_tensor(step) for _, step in slots]
        return
    steps = _param_steps(group)
    for i, (state, step) in enumerate(slots):
        if kind in ("adam", "adamw") and isinstance(state.get("step"), jt.Var):
            steps[i] = _restore_adam_step(state["step"], group["params"][i], group)
        elif (kind in ("adam", "adamw") and step == 0
              and "exp_avg" in state and "exp_avg_sq" in state):
            fused = group.get("fused") or group.get("capturable")
            device = group["params"][i].device if fused else "cpu"
            dtype = g.float64 if not fused and g.get_default_dtype() == g.float64 else g.float32
            steps[i] = g.tensor(0., dtype=dtype, device=device)
        else:
            steps[i] = step


def _prepare_loaded_group(current, saved, slots, kind):
    """Build replacement state off to the side, including all fallible casts."""
    g = get_install_context(jt).target_namespace
    group = dict(current)
    group.update((key, val) for key, val in saved.items() if key not in _RUNTIME_GROUP_FIELDS)
    _prepare_loaded_steps(group, slots, kind, g)

    for native, field in _NATIVE_TO_TORCH_STATE.get(kind, {}).items():
        buffers = group.get(native)
        if not isinstance(buffers, list):
            continue
        prepared = list(buffers)
        for i, (old, (state, _)) in enumerate(zip(buffers, slots)):
            if field in state and not (field == "momentum_buffer" and state[field] is None):
                prepared[i] = _restore_state_buffer(state[field], group["params"][i], old, kind)
                if kind == "sgd":
                    group[_MOMENTUM_INITIALIZED][i] = True
            elif isinstance(old, jt.Var):
                # Absent parameters lose their state. Keep frontend tensors
                # for SGD and native Vars for the native Adam kernels.
                zeros_like = jt.zeros_like if type(old) is jt.Var else g.zeros_like
                prepared[i] = zeros_like(old).stop_grad()
        group[native] = prepared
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


def _optimizer_extra_state(opt):
    """State outside native buffers belongs to the optimizer, not the view."""
    return vars(opt).setdefault("_torch_extra_state", {})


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


class _ParamState(dict):
    def __new__(cls, *args, **kwargs):
        # Reconstructing a mapping from entries produces a detached copy.
        # Only the (owner, param, values) form is a write-through view.
        if len(args) <= 1:
            return dict(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, owner, param, values):
        dict.__init__(self, values)
        self._owner = owner
        self._param = param
    def __setitem__(self, key, value):
        self._owner._set_field(self._param, key, value)
        dict.__setitem__(self, key, value)
    def update(self, *args, **kwargs):
        values = dict(*args, **kwargs)
        for key, value in values.items():
            self[key] = value
    def __reduce__(self):
        return dict, (dict(self),)
    def __copy__(self):
        return dict(self)
    def __deepcopy__(self, memo):
        from copy import deepcopy
        result = {}
        memo[id(self)] = result
        for key, value in self.items():
            result[key] = deepcopy(value, memo)
        return result


class _OptState:
    def __init__(self, opt):
        self._opt = opt
        self._kind = _torch_optimizer_kind(opt)
    def _find(self, param):
        for pg in self._opt.param_groups:
            for i, p in enumerate(pg.get("params", [])):
                if p is param:
                    return pg, i
        return None, None
    def _slot(self, key):
        return self._find(key) if _uses_native_state(self._kind) else (None, None)

    def _keys(self):
        if _uses_native_state(self._kind):
            for pg in self._opt.param_groups:
                for p in pg.get("params", []):
                    marker = object()
                    if self.get(p, marker) is not marker:
                        yield p
        yield from _optimizer_extra_state(self._opt)
    def _reset_slot(self, pg, i):
        steps = _param_steps(pg)
        if "_adagrad_steps" in pg:
            steps[i].update(_adagrad_step_tensor(0))
        else:
            list.__setitem__(steps, i, 0)
        if _torch_optimizer_kind(self._opt) == "sgd":
            _momentum_initialized_flags(pg)[i] = False
        for key in ("m", "values", "v", "d", "pre_grad", "grad_avgs", "momentum_buffers"):
            buffers = pg.get(key)
            if not isinstance(buffers, list) or i >= len(buffers):
                continue
            buffer = buffers[i]
            buffers[i] = (jt.zeros_like(buffer).stop_grad()
                          if isinstance(buffer, jt.Var) else None)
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
                buffers[i] = jt.zeros_like(buffers[i]).stop_grad()
            _momentum_initialized_flags(pg)[i] = False
            return
        if isinstance(buffers, list) and i < len(buffers):
            # A live `state[p][key] = value` keeps the caller's object: the
            # Torch contract exposes that exact tensor. Only checkpoint
            # loading has to restore the native base type.
            buffers[i] = value
            if kind == "sgd" and key == "momentum_buffer":
                _momentum_initialized_flags(pg)[i] = True
    def get(self, param, default=None):
        pg, i = self._slot(param)
        if pg is None:
            return _optimizer_extra_state(self._opt).get(param, default)
        kind = self._kind
        steps = _param_steps(pg)
        if kind == "adagrad":
            return _ParamState(self, param, {
                "sum": pg["values"][i], "step": steps[i]})
        if not isinstance(steps[i], _AdamStep) and int(steps[i]) <= 0:
            return default
        names = _NATIVE_TO_TORCH_STATE.get(kind, {})

        def present():
            return {torch: pg[native][i]
                    for native, torch in names.items() if native in pg and i < len(pg[native])}

        if kind in ("adam", "adamw") and "m" in pg and "values" in pg:
            return _ParamState(self, param, {
                **present(), "step": steps[i].tensor() if isinstance(steps[i], _AdamStep) else float(steps[i])})
        if kind == "sgd":
            # Present exactly while a buffer exists, like torch: independent
            # of the *current* momentum, so pausing momentum keeps it.
            if "values" in pg and _momentum_initialized_flags(pg)[i]:
                return _ParamState(self, param, present())
            return default
        if kind == "rmsprop" and "values" in pg:
            return _ParamState(self, param, {
                **{k: v for k, v in present().items() if _rmsprop_state_enabled(pg, k)},
                "step": float(steps[i]),
            })
        if kind == "adan":
            return _ParamState(self, param, {
                **present(), "step": float(steps[i])})
        return default
    def __getitem__(self, param):
        if self._slot(param)[0] is None:
            return _optimizer_extra_state(self._opt).setdefault(param, {})
        r = self.get(param, None)
        if r is None:
            # torch's Optimizer.state is a defaultdict(dict): reading the
            # state of a parameter that has not been updated yet creates an
            # empty entry instead of raising. DeepSpeed's ZeRO-2 mixed
            # precision linkage reads every optimizer group's entry right
            # after stepping only the first group, so this read has to answer.
            return _ParamState(self, param, {})
        return r
    def __setitem__(self, param, d):
        pg, i = self._slot(param)
        if pg is None:
            _optimizer_extra_state(self._opt)[param] = d
            return
        if not isinstance(d, Mapping):
            raise TypeError("optimizer state must be a mapping")
        values = dict(d)
        self._reset_slot(pg, i)
        for key, value in values.items():
            if key != "step":
                self._set_field(param, key, value)
        self._set_field(param, "step", values.get("step", 1 if values else 0))
    def __delitem__(self, param):
        pg, i = self._slot(param)
        if pg is None:
            del _optimizer_extra_state(self._opt)[param]
            return
        marker = object()
        if self.get(param, marker) is marker:
            raise KeyError(param)
        self._reset_slot(pg, i)
        self._sync_n_step()
    def __contains__(self, param):
        marker = object()
        return self.get(param, marker) is not marker
    def __iter__(self):
        return self._keys()
    def __len__(self):
        return sum(1 for _ in self._keys())
    def keys(self):
        return list(self._keys())
    def values(self):
        return [self.get(p, {}) for p in self._keys()]
    def items(self):
        return [(p, self.get(p, {})) for p in self._keys()]
    def setdefault(self, param, default=None):
        if self._slot(param)[0] is None:
            return _optimizer_extra_state(self._opt).setdefault(param, default)
        marker = object()
        state = self.get(param, marker)
        if state is not marker:
            return state
        if default is None:
            default = {}
        if not isinstance(default, Mapping):
            raise TypeError("optimizer state must be a mapping")
        values = dict(default)
        if values:
            self[param] = values
            return self[param]
        # Return a live empty entry: writes through this object initialize the
        # optimizer's native buffers exactly as writes through state[param].
        return _ParamState(self, param, {})
    def get_state_dict_key(self, param):
        return self._find(param)


def _state_setter(self, value):
    if not isinstance(value, Mapping):
        raise TypeError("optimizer state must be a mapping")
    view = self.state
    for param in list(view.keys()):
        del view[param]
    _optimizer_extra_state(self).clear()
    for param, entry in value.items():
        view[param] = entry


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
