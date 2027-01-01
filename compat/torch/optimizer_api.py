"""Stable optimizer state and update adapters, sharing native mathematics."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from collections.abc import Mapping
import weakref as _weakref
import jittor as jt
import numpy as np
from .context import get_install_context
from .optimizer_adam import (
    _AdamStep, _AdamSteps, _adam_state_shape_changes,
    _can_fast_clear_grads, _fast_clear_param_grads,
)
from ..diagnostics import EXPECTED, swallowed
from typing import Any, Dict, List
from .. import fsdp_hooks as _fsdp_hooks
from .optimizer_state import (
    _adam_state_realigned, _write_adamw_variance,
    _OptState, _ParamState, _TORCH_TO_NATIVE_STATE,
    _adagrad_step_tensor, _torch_optimizer_kind, _load_custom_parameter_state,
    _empty_buffer, _uses_native_state, _restore_adam_step, _restore_state_buffer,
    _GROUP_INTERNALS, _loaded_group, _validate_active_state, _clear_other_optimizers_grads,
)
from jittor.optim.base import _update_preserve_dtype
from jittor.optim.algorithms.sgd import (
    momentum_initialized_flags as _momentum_initialized_flags,
)
from .tensor_state import get_tensor_state
from .installers.tensor.autograd_api import _optimizer_maybe_has_fsdp_params

DeviceDict = dict


def _get_value(value):
    """Return an eager optimizer scalar without compiler-only graph handling."""
    return value.item() if isinstance(value, jt.Var) else value


def _stack_if_compiling(values):
    """Mirror Torch eager behavior; the compatibility frontend is not Dynamo."""
    return values


def _disable_dynamo_if_unsupported(single_tensor_fn=None):
    """Keep optimizer callables unchanged when Dynamo is unavailable."""
    def decorate(function):
        return function
    return decorate


def _default_to_fused_or_foreach(params, differentiable, use_fused=False):
    """Select the single-tensor optimizer path implemented by this frontend."""
    return False, False


def _view_as_real(params, *state_and_grads):
    """Convert complex optimizer tensors to their real views in place."""
    for index, parameter in enumerate(params):
        if _jittor_dtype_name(parameter.dtype).startswith("complex"):
            params[index] = jt.nn.view_as_real(parameter)
            for values in state_and_grads:
                values[index] = jt.nn.view_as_real(values[index])


def _get_capturable_supported_devices(supports_xla=True):
    """Return accelerator kinds supported by Jittor's capturable path."""
    return ["cuda"]


def _init(self, *a, **k):
    self._init_optimizer_hooks()
    params = a[0] if a else k.get('params')
    defaults = k.get('defaults')
    if len(a) >= 2 and isinstance(a[1], Mapping):
        defaults = a[1]
    if isinstance(defaults, Mapping):
        # Torch's Optimizer.__init__(params, defaults): third-party optimizers
        # (schedulefree and friends) subclass this and rely on their custom
        # defaults being copied into every parameter group and on state[p]
        # being a mutable mapping. Jittor's native signature is (params, lr),
        # so installing it directly would drop the custom keys.
        values = dict(defaults)
        groups = list(params)
        if not groups:
            raise ValueError("optimizer got an empty parameter list")
        if not isinstance(groups[0], Mapping):
            groups = [{'params': groups}]
        # The native Optimizer exposes `defaults` as a read-only property
        # derived from the non-underscore instance attributes, so seed the
        # individual keys instead of assigning the mapping itself.
        for key, value in values.items():
            if key not in ('param_groups', 'params', 'defaults'):
                setattr(self, key, value)
        self.param_groups = []
        self.lr = values.get('lr')
        self.param_sync_iter = 10000
        self.n_step = 0
        self._grad_map = {}
        self._absent_grads = set()
        object.__setattr__(self, '_Optimizer__zero_grad', True)
        object.__setattr__(self, '_Optimizer__input_params', [])
        for group in groups:
            group = dict(group)
            for key, value in values.items():
                group.setdefault(key, value)
            self.add_param_group(group)
        reg = get_tensor_state(jt).active_optimizers
        reg[:] = [r for r in reg if r() is not None and r() is not self]
        reg.append(_weakref.ref(self))
        return
    _context = get_install_context(jt)
    _orig_init = _context.state["optimizer_native_api"]['_orig_init']
    _orig_init(self, *a, **k)
    # Maintain a registry of ALL live optimizers (not just the last). torch
    # supports several optimizers active at once (3DGS has a Gaussian Adam +
    # an exposure Adam); loss.backward() must fill grads for every one. Hold
    # weakrefs, pruned of dead entries + this same object.
    reg = get_tensor_state(jt).active_optimizers
    reg[:] = [r for r in reg if r() is not None and r() is not self]
    reg.append(_weakref.ref(self))
    try:
        for pg in self.param_groups:
            pg.setdefault("lr", self.lr)
    except EXPECTED as exc:
        swallowed("torch/optimizers.py _init: for pg in self.param_groups:", exc)


def _torch_param_steps(pg):
    if "_adagrad_steps" in pg:
        return pg["_adagrad_steps"]
    if "m" in pg and "values" in pg:
        pg.setdefault("_torch_adam_params", tuple(pg.get("params", ())))
    _sync_adam_group_params(pg)
    params = list(pg.get("params", []))
    steps = pg.get("_torch_steps")
    if not isinstance(steps, list):
        steps = pg["_torch_steps"] = [0] * len(params)
    while len(steps) < len(params):
        steps.append(0)
    if len(steps) > len(params):
        del steps[len(params):]
    if '_torch_adam_params' in pg and not isinstance(steps, _AdamSteps):
        steps = pg['_torch_steps'] = _AdamSteps(pg, steps)
    elif isinstance(steps, _AdamSteps):
        steps.configure(pg)
    return steps


def _sync_adam_group_params(pg, *, replacements=(), validate_shapes=False):
    """Realign state by identity, including explicit same-parameter view changes.

    FSDP supplies old/new views of the same logical parameter. Ordinary user
    additions and reordering still pass through the identity-based mapping;
    only those explicit substitutions inherit the preceding view's state.
    """
    previous = pg.get("_torch_adam_params")
    if previous is None:
        return
    current = tuple(pg.get("params", ()))
    if len(current) == len(previous) and all(a is b for a, b in zip(current, previous)):
        if not validate_shapes:
            return
        # AutoTP can shard a Parameter through param.data = shard after the
        # client constructed AdamW. Identity stays the same, but eager zero
        # moments still have the original shape.
        moments, variances = pg.get("m", ()), pg.get("values", ())
        resized = _adam_state_shape_changes(current, moments, variances)
        if resized:
            steps = pg.get("_torch_steps", ())
            if any(index < len(steps) and int(steps[index]) != 0 for index in resized):
                raise RuntimeError(
                    "Adam parameter shape changed after optimizer state was populated; "
                    "rebuild the optimizer or restore state for the new parameter layout")
            from jittor.optim.algorithms.adam import _state_buffer
            for index in resized:
                moments[index] = _state_buffer(current[index])
                variances[index] = _state_buffer(current[index])
        return
    from jittor.optim.algorithms.adam import _state_buffer
    rebound = {id(old): (old, new) for old, new in replacements}
    identities = []
    for parameter in previous:
        replacement = rebound.get(id(parameter))
        identities.append(replacement[1] if replacement is not None
                          and replacement[0] is parameter else parameter)
    positions = {id(parameter): index for index, parameter in enumerate(identities)}
    for key in ("m", "values", "_torch_steps"):
        old_values = pg.get(key, ())
        result = []
        for parameter in current:
            old_index = positions.get(id(parameter))
            if old_index is not None and identities[old_index] is parameter and old_index < len(old_values):
                result.append(old_values[old_index])
            else:
                result.append(0 if key == "_torch_steps" else _state_buffer(parameter))
        pg[key] = _AdamSteps(pg, result) if isinstance(old_values, _AdamSteps) else result
    pg["_torch_adam_params"] = current


def _state_dict_torch(self):
    for hook in self._optimizer_state_dict_pre_hooks.values():
        hook(self)
    _context = get_install_context(jt)
    g = _context.target_namespace
    kind = _torch_optimizer_kind(self)
    param_ids: Dict[int, int] = {}
    param_groups = []
    next_id = 0
    for pg in self.param_groups:
        group = {}
        params = []
        for p in pg.get("params", []):
            pid = param_ids.get(id(p))
            if pid is None:
                pid = next_id
                next_id += 1
                param_ids[id(p)] = pid
            params.append(pid)
        for k, v in pg.items():
            if k in _GROUP_INTERNALS:
                continue
            group[k] = v
        group.setdefault("lr", pg.get("lr", getattr(self, "lr", 0.0)))
        if kind in ("adam", "adamw"):
            group.setdefault("betas", pg.get(
                "betas", getattr(self, "betas", (0.9, 0.999))))
            group.setdefault("eps", pg.get(
                "eps", getattr(self, "eps", 1e-8)))
            group.setdefault("weight_decay", pg.get(
                "weight_decay", getattr(self, "weight_decay", 0)))
            group.setdefault("amsgrad", False)
            group.setdefault("maximize", False)
            group.setdefault("foreach", None)
            group.setdefault("capturable", False)
            group.setdefault("differentiable", False)
            group.setdefault("fused", getattr(self, "fused", None))
        elif kind == "sgd":
            for key, default in (
                    ("momentum", 0), ("dampening", 0),
                    ("weight_decay", 0), ("nesterov", False)):
                group.setdefault(key, pg.get(
                    key, getattr(self, key, default)))
            group.setdefault("maximize", False)
            group.setdefault("foreach", getattr(self, "foreach", None))
            group.setdefault("differentiable", False)
            group.setdefault("fused", getattr(self, "fused", None))
        elif kind == "rmsprop":
            group.setdefault("alpha", pg.get(
                "alpha", getattr(self, "alpha", 0.99)))
            group.setdefault("eps", pg.get(
                "eps", getattr(self, "eps", 1e-8)))
            group.setdefault("weight_decay", pg.get(
                "weight_decay", getattr(self, "weight_decay", 0)))
            group.setdefault("momentum", 0)
            group.setdefault("centered", False)
            group.setdefault("capturable", False)
            group.setdefault("foreach", None)
            group.setdefault("maximize", False)
            group.setdefault("differentiable", False)
        group["params"] = params
        param_groups.append(group)
    state = {}
    for key, entry in self.state.items():
        pid = param_ids[id(key)] if isinstance(key, jt.Var) else key
        if isinstance(entry, _ParamState):
            entry = dict(dict.items(entry))
            if kind in ("rmsprop", "adan") and "step" in entry:
                entry["step"] = g.tensor(entry["step"], dtype=g.float32)
        state[pid] = entry
    result = {"state": state, "param_groups": param_groups}
    for hook in self._optimizer_state_dict_post_hooks.values():
        replacement = hook(self, result)
        if replacement is not None:
            result = replacement
    return result


def _load_state_dict_torch(self, state_dict):
    _context = get_install_context(jt)
    g = _context.target_namespace
    _native_load_state_dict = _context.state["optimizer_native_api"]['_native_load_state_dict']
    if not isinstance(state_dict, Mapping):
        raise TypeError("loaded optimizer state_dict must be a mapping")
    if "defaults" in state_dict and "param_groups" not in state_dict:
        result = _native_load_state_dict(self, state_dict)
        self.__dict__.pop("_torch_state_view", None)
        return result
    saved_groups = state_dict["param_groups"]
    saved_state = state_dict["state"]
    kind = _torch_optimizer_kind(self)
    native_state = _uses_native_state(kind)
    if not isinstance(saved_groups, (list, tuple)):
        raise TypeError("loaded optimizer param_groups must be a sequence")
    if not isinstance(saved_state, Mapping):
        raise TypeError("loaded optimizer state must be a mapping")
    if len(saved_groups) != len(self.param_groups):
        raise ValueError(
            "loaded state dict has a different number of parameter groups")
    load_plan = []
    max_step = 0
    extra_state = {}
    entries = {}
    consumed_keys = set()
    missing = object()
    for saved_pg, current_pg in zip(saved_groups, self.param_groups):
        if not isinstance(saved_pg, Mapping):
            raise TypeError("loaded optimizer parameter group must be a mapping")
        saved_params = saved_pg["params"]
        saved_pg = _loaded_group(kind, saved_pg, current_pg)
        if not isinstance(saved_params, (list, tuple)):
            raise TypeError("loaded optimizer group params must be a sequence")
        if len(saved_params) != len(current_pg.get("params", [])):
            raise ValueError(
                "loaded state dict contains a parameter group that "
                "doesn't match the size of optimizer's group")
        if kind == "adagrad":
            self._validate_options(dict(current_pg, **saved_pg))
        slots = []
        for param_index, pid in enumerate(saved_params):
            try:
                key = pid
                st = saved_state.get(key, missing)
                if st is missing and native_state:
                    # Older serialized native optimizer state can spell its
                    # parameter IDs as strings.
                    legacy_key = str(pid)
                    legacy = saved_state.get(legacy_key)
                    fields = _TORCH_TO_NATIVE_STATE.get(kind, {})
                    if isinstance(legacy, Mapping) and ("step" in legacy or any(k in legacy for k in fields)):
                        key, st = legacy_key, legacy
                if st is not missing:
                    consumed_keys.add(key)
            except (TypeError, ValueError) as error:
                raise TypeError("loaded optimizer state key is invalid") from error
            if not native_state:
                if st is not missing:
                    param = current_pg["params"][param_index]
                    extra_state[param] = _load_custom_parameter_state(st, param, saved_pg)
                slots.append(({}, 0))
                continue
            present = st is not missing
            if not present:
                st = {}
            if not isinstance(st, Mapping):
                raise TypeError("loaded optimizer parameter state must be a mapping")
            st = dict(st)
            if kind == "adagrad":
                value = st.get("sum")
                param = current_pg["params"][param_index]
                if not isinstance(value, jt.Var) or list(value.shape) != list(param.shape):
                    raise ValueError("loaded Adagrad sum must match its parameter shape")
                if _jittor_dtype_name(value.dtype) != "float32":
                    raise NotImplementedError("loaded Adagrad sum must be float32")
                if "step" not in st:
                    raise ValueError("loaded Adagrad state requires step")
            if kind in ("adam", "adamw", "rmsprop") and st and "step" not in st:
                raise KeyError("step")
            if present:
                param = current_pg["params"][param_index]
                fields = _TORCH_TO_NATIVE_STATE.get(kind, {})
                for key in fields.keys() & st.keys():
                    if key == "momentum_buffer" and st[key] is None:
                        continue
                    if not isinstance(st[key], jt.Var):
                        raise TypeError(f"loaded optimizer {key} must be a tensor")
                entries[id(param)] = (param, {
                    k: _load_custom_parameter_state(v, param, saved_pg, k)
                    for k, v in st.items() if k not in fields and k != "step"
                })
            step = 1 if st else 0
            if "step" in st:
                value = st["step"]
                if isinstance(value, jt.Var):
                    value = value.item()
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError("loaded optimizer step must be numeric") from error
                if not np.isfinite(numeric) or numeric < 0 or numeric != int(numeric):
                    raise ValueError(
                        "loaded optimizer step must be a non-negative integer")
                step = int(numeric)
            max_step = max(max_step, step)
            slots.append((st, step))
        load_plan.append((saved_pg, slots))
    extra_state.update((key, value) for key, value in saved_state.items()
                       if key not in consumed_keys)
    # Apply only after the complete input has been validated. This keeps
    # malformed loads atomic instead of leaving half-reset moments.
    for pg, (saved_pg, slots) in zip(self.param_groups, load_plan):
        for key in list(pg):
            if key not in _GROUP_INTERNALS:
                del pg[key]
        pg.update(saved_pg)
        steps = _torch_param_steps(pg)
        for i in range(len(steps)):
            if kind != "adagrad":
                list.__setitem__(steps, i, 0)
            if kind == "sgd":
                _momentum_initialized_flags(pg)[i] = False
        for i, (st, step) in enumerate(slots):
            for torch_key, native in _TORCH_TO_NATIVE_STATE.get(kind, {}).items():
                if i >= len(pg.get(native, ())):
                    continue
                if torch_key not in st or (torch_key == "momentum_buffer" and st[torch_key] is None):
                    pg[native][i] = _empty_buffer(pg[native][i], kind)
                    continue
                pg[native][i] = _restore_state_buffer(
                    st[torch_key], pg["params"][i], pg[native][i], kind)
                entries[id(pg["params"][i])][1][torch_key] = pg[native][i]
                if kind == "sgd" and torch_key == "momentum_buffer":
                    _momentum_initialized_flags(pg)[i] = True
            if kind == "adagrad":
                steps[i].update(_adagrad_step_tensor(step))
            elif kind in ("adam", "adamw") and isinstance(st.get("step"), jt.Var):
                steps[i] = _restore_adam_step(st["step"], pg["params"][i], pg)
            elif kind in ("adam", "adamw") and step == 0 and "exp_avg" in st and "exp_avg_sq" in st:
                fused = pg.get("fused") or pg.get("capturable")
                device = pg["params"][i].device if fused else "cpu"
                dtype = g.float64 if not fused and g.get_default_dtype() == g.float64 else g.float32
                steps[i] = g.tensor(0., dtype=dtype, device=device)
            else:
                steps[i] = step
            if "step" in st:
                entries[id(pg["params"][i])][1]["step"] = (
                    steps[i].tensor() if isinstance(steps[i], _AdamStep) else steps[i])
    self.n_step = max_step
    self.state._restore(entries, extra_state)
    return None


def _zero_grad_compat(self, set_to_none=True):
    _context = get_install_context(jt)
    _orig_zero = _context.state["optimizer_native_api"]['_orig_zero']
    _canonical_types = _can_fast_clear_grads(self, _context.target_namespace) if set_to_none else ()
    _has_other_opts = False
    if _canonical_types:
        for _ref in get_tensor_state(jt).active_optimizers:
            _other = _ref() if callable(_ref) else _ref
            if _other is not None and _other is not self:
                _has_other_opts = True
                break
    _cleared_ids = set() if _has_other_opts else None
    for _pg in getattr(self, "param_groups", []):
        _params = list(_pg.get("params", []))
        _new_grads: List[Any] = []
        if set_to_none:
            if "grads" in _pg:
                _pg["grads"] = [None] * len(_params)
        else:
            _old_grads = list(_pg.get("grads") or [])
            for _i, _p in enumerate(_params):
                _old = _old_grads[_i] if _i < len(_old_grads) else None
                _published = getattr(_p, "_torch_grad", None) if isinstance(_p, jt.Var) else None
                if isinstance(_p, jt.Var) and (isinstance(_old, jt.Var) or isinstance(_published, jt.Var)):
                    _existing = _old if isinstance(_old, jt.Var) else _published
                    _existing.update(jt.zeros_like(_existing))
                    _existing.stop_grad().stop_fuse()
                    _new_grads.append(_existing)
                else:
                    _new_grads.append(None)
            if any(isinstance(_g, jt.Var) for _g in _new_grads):
                _pg["grads"] = _new_grads
            else:
                _pg.pop("grads", None)
        if _canonical_types:
            if _cleared_ids is not None:
                for _p in _params:
                    if isinstance(_p, jt.Var):
                        _cleared_ids.add(id(_p))
            _fast_clear_param_grads(_params, _canonical_types)
            continue
        for _i, _p in enumerate(_params):
            if not isinstance(_p, jt.Var):
                continue
            _value = None
            if not set_to_none and _i < len(_new_grads):
                _value = _new_grads[_i]
            try:
                _p.grad = _value
            except (AttributeError, TypeError) as exc:
                swallowed("torch/optimizers.py _zero_grad_compat: _p.grad = _value", exc)
                object.__setattr__(_p, "_torch_grad", _value)
    if _cleared_ids:
        _clear_other_optimizers_grads(self, _cleared_ids)
    try:
        object.__setattr__(self, "_grad_map", {})
    except (AttributeError, TypeError) as exc:
        swallowed("torch/optimizers.py _zero_grad_compat: object.__setattr__(self, '_grad_map', {})", exc)
    result = _orig_zero(self)
    _fsdp2_zero = _fsdp_hooks.provider()
    if _fsdp2_zero is not None and _fsdp2_zero.optimizer_has_fsdp_params(self):
        _fsdp2_zero.refresh_visible_full_grads(self)
    object.__setattr__(self, "_torch_backward_advanced_n_step", False)
    return result


def _backward_with_step_marker(self, *args, **kwargs):
    _context = get_install_context(jt)
    _orig_backward = _context.state["optimizer_native_api"]['_orig_backward']
    result = _orig_backward(self, *args, **kwargs)
    object.__setattr__(self, "_torch_backward_advanced_n_step", True)
    return result


def _optimizer_has_ready_grads(opt):
    for _pg in getattr(opt, "param_groups", []):
        _grads = _pg.get("grads")
        if not _grads:
            continue
        for _p, _g in zip(_pg.get("params", []), _grads):
            if isinstance(_p, jt.Var) and isinstance(_g, jt.Var) and _p.shape == _g.shape:
                return True
    return False


def _advance_ready_param_steps(opt):
    for pg in getattr(opt, "param_groups", []):
        steps = _torch_param_steps(pg)
        grads = pg.get("grads") or []
        for i, (param, grad) in enumerate(zip(pg.get("params", []), grads)):
            if isinstance(param, jt.Var) and isinstance(grad, jt.Var) \
                    and param.shape == grad.shape:
                steps[i] = int(steps[i]) + 1


def _advance_trainable_param_steps(opt):
    for pg in getattr(opt, "param_groups", []):
        steps = _torch_param_steps(pg)
        for i, param in enumerate(pg.get("params", [])):
            if isinstance(param, jt.Var) and param.requires_grad:
                steps[i] = int(steps[i]) + 1


def _load_fsdp2_for_optimizer(opt):
    # The seam, not an import: this file is below fsdp2 in the dependency
    # order (jittor/compat/fsdp_hooks.py). The guard is what makes the
    # `None` answer safe -- `_jittor_fsdp2_state` is set only by fsdp2, and
    # fsdp2 registers itself when imported, so an optimizer holding a
    # sharded parameter always finds a provider here.
    if not _optimizer_maybe_has_fsdp_params(opt):
        return None
    return _fsdp_hooks.provider()


class LBFGS(jt.optim.Optimizer):
    def __init__(self, params, lr=1.0, *args, **kwargs):
        super().__init__(params, lr)
    def step(self, closure=None):
        raise NotImplementedError("torch.optim.LBFGS is not implemented by the jittor torch shim")


def _lsd(self, state_dict):
    if not isinstance(state_dict, Mapping):
        raise TypeError("loaded optimizer state_dict must be a mapping")
    state = dict(state_dict)
    for hook in self._optimizer_load_state_dict_pre_hooks.values():
        replacement = hook(self, state)
        if replacement is not None:
            state = replacement
    _context = get_install_context(jt)
    _orig_lsd = _context.state["optimizer_native_api"]['_orig_lsd']
    trainable = []
    try:
        for pg in self.param_groups:
            for p in pg.get("params", []):
                if p.requires_grad:
                    trainable.append(p)
    except EXPECTED as exc:
        swallowed("torch/optimizers.py _lsd: for pg in self.param_groups:", exc)
    r = _orig_lsd(self, state)
    for p in trainable:
        try: p.start_grad()
        except EXPECTED as exc: swallowed("torch/optimizers.py _lsd: p.start_grad()", exc)
    for hook in self._optimizer_load_state_dict_post_hooks.values():
        hook(self)
    return r


def _state_getter(self):
    view = self.__dict__.get("_torch_state_view")
    if view is None:
        view = self._torch_state_view = self._OptState(self)
    return view


def _lbfgs_type(base):
    if base is jt.optim.Optimizer:
        return LBFGS
    return type("LBFGS", (LBFGS, base), {"__module__": "torch.optim"})


def _check_step_modes(optimizer, has_loss):
    for group in optimizer.param_groups:
        if not (group.get("capturable") or group.get("differentiable")):
            continue
        for param in group["params"]:
            if not has_loss and param.grad is None:
                continue
            if group.get("capturable"):
                if param.device.type == "cpu":
                    raise AssertionError("If capturable=True, params and state_steps "
                                         "must be on supported devices")
                raise NotImplementedError("Capturable optimizer updates are not supported")
            if param.is_leaf and param.requires_grad:
                raise RuntimeError("a leaf Variable that requires grad is being used "
                                   "in an in-place operation.")
            raise NotImplementedError("Differentiable optimizer updates are not supported")


def _step_with_closure(self, loss, retain_graph, closure, kwargs, native_kind):
    from jittor._runtime import step_capture   # only SGD hands its books to a capture
    if native_kind != "sgd": step_capture.refuse(f"a captured step cannot replay {native_kind}")
    _orig_step = get_install_context(jt).state["optimizer_native_api"]["steps"][native_kind]
    called_closure = False
    native_fsdp_loss = None
    if closure is None and callable(loss):
        closure = loss
        loss = None
    if closure is not None:
        with jt.enable_grad():
            loss = closure()
        called_closure = True
    _check_step_modes(self, loss is not None and not called_closure)
    _fsdp2_step = _load_fsdp2_for_optimizer(self)
    if _fsdp2_step is not None and _fsdp2_step.optimizer_has_fsdp_params(self):
        if loss is not None and not called_closure:
            native_fsdp_loss = loss
            loss.backward(retain_graph=retain_graph)
            loss = None
        if not _fsdp2_step.optimizer_step(
                self, None, retain_graph=retain_graph, native_kind=native_kind):
            raise NotImplementedError(
                f"FSDP2 optimizer step is not implemented for {type(self).__name__}")
        if not _fsdp2_step.optimizer_has_non_fsdp_params(self):
            if native_fsdp_loss is not None:
                try:
                    self.post_step()
                except EXPECTED as exc:
                    swallowed("torch/optimizers.py _step_torch_closure: self.post_step()", exc)
            else:
                jt.flags.node_order = 0
                object.__setattr__(
                    self, "_torch_backward_advanced_n_step", False)
            return loss if called_closure else None
        _fsdp2_step.clear_fsdp_optimizer_grads(self)
    _validate_active_state(self)
    torch_style = native_fsdp_loss is None and (loss is None or called_closure)
    if torch_style and not _optimizer_has_ready_grads(self):
        jt.flags.node_order = 0
        object.__setattr__(
            self, "_torch_backward_advanced_n_step", False)
        return loss if called_closure else None
    if not torch_style:
        if loss is None and not getattr(
                self, "_torch_backward_advanced_n_step", False):
            self.n_step = int(getattr(self, "n_step", 0)) + 1
        if native_kind != "adagrad":
            if loss is None:
                _advance_ready_param_steps(self)
            else:
                _advance_trainable_param_steps(self)
        out = _orig_step(self, loss, retain_graph=retain_graph)
        object.__setattr__(self, "_torch_backward_advanced_n_step", False)
        return out
    # Native SGD/RMSprop/Adan always post_step()->zero_grad(). Torch
    # keeps parameter.grad until the caller explicitly clears it.
    previous_post = self.__dict__.get("post_step", None)
    had_post = "post_step" in self.__dict__
    previous_step = int(getattr(self, "n_step", 0))
    if not getattr(self, "_torch_backward_advanced_n_step", False):
        self.n_step = previous_step + 1
    if native_kind != "adagrad":
        _advance_ready_param_steps(self)
    from .optimizers import replay_books_of_step
    replay_books_of_step(self)
    self.post_step = _torch_post_step
    try:
        # Torch optimizer updates do not record parameter writes. The closure
        # has already run with its own grad mode before this native step.
        with jt.no_grad():
            out = _orig_step(self, None, retain_graph=retain_graph)
    finally:
        object.__setattr__(self, "_torch_backward_advanced_n_step", False)
        if had_post:
            self.post_step = previous_post
        else:
            self.__dict__.pop("post_step", None)
    return loss if called_closure and out is None else out


def _torch_post_step():
    jt.flags.node_order = 0


# The Adam/AdamW update lives in its own module (it is most of the file's
# implementation); bound here under the names the rest of the package uses.
from .optimizer_adam import (  # noqa: E402
    _adam_step, _initialize_adam,
    _validate_adam_execution_options,
)


def _update_in_target_dtype(target, value, count_decay=False):
    # AdamW combines mul_ and addcdiv_ into one store. Only supply
    # the missing increment if the writer actually recorded one mutation.
    before = target._autograd_version() if count_decay else None
    _update_preserve_dtype(target, value)
    if count_decay and target._autograd_version() == before + 1:
        target._bump_inplace_version()


def adam_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    return _adam_step(self, loss, retain_graph, closure, kwargs, False)


def adamw_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    return _adam_step(self, loss, retain_graph, closure, kwargs, True)


def _initialize_default(self, params, lr, args, kwargs, name):
    initializer = get_install_context(jt).state["optimizer_native_api"]["initializers"][name]
    return initializer(self, params, lr, *args, **kwargs)

def sgd_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    return _step_with_closure(self, loss, retain_graph, closure, kwargs, 'sgd')


def rmsprop_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    return _step_with_closure(self, loss, retain_graph, closure, kwargs, 'rmsprop')


def adan_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    return _step_with_closure(self, loss, retain_graph, closure, kwargs, 'adan')


def adagrad_step(self, loss=None, retain_graph=False, closure=None, **kwargs):
    """Reuse native Adagrad, preserving Torch gradients and closure returns."""
    if kwargs:
        raise TypeError("unexpected Adagrad.step options: %s" % sorted(kwargs))
    if _optimizer_maybe_has_fsdp_params(self):
        raise NotImplementedError("Adagrad FSDP updates are not supported")
    from jittor.optim.algorithms.adagrad import _validate_tensor
    for group in self.param_groups:
        self._validate_options(group)
        for grad in group.get("grads", ()):
            if grad is not None:
                _validate_tensor(grad, "gradients")
    return _step_with_closure(self, loss, retain_graph, closure, kwargs, 'adagrad')


_STEP_APIS = {"sgd": sgd_step, "rmsprop": rmsprop_step, "adan": adan_step,
              "adagrad": adagrad_step}

def sgd_init(self, params, lr=1e-3, momentum=0, dampening=0,
             weight_decay=0, nesterov=False, **kwargs):
    return _initialize_default(self, params, lr, (), dict(
        kwargs, momentum=momentum, dampening=dampening,
        weight_decay=weight_decay, nesterov=nesterov), 'SGD')


def adam_init(self, params, lr=1e-3, *args, **kwargs):
    return _initialize_adam(self, params, lr, args, kwargs, 'Adam')


def adamw_init(self, params, lr=1e-3, *args, **kwargs):
    if len(args) < 3: kwargs.setdefault('weight_decay', 0.01)  # torch's; native (eps, betas, wd): 0
    return _initialize_adam(self, params, lr, args, kwargs, 'AdamW')


def rmsprop_init(self, params, lr=1e-2, alpha=0.99, eps=1e-8,
                 weight_decay=0, momentum=0, centered=False, capturable=False,
                 foreach=None, maximize=False, differentiable=False):
    # Torch RMSprop defaults to lr=1e-2 and orders positional args (alpha, eps).
    if momentum < 0.0:
        raise ValueError("Invalid momentum value: {}".format(momentum))
    self.differentiable = differentiable
    res = _initialize_default(self, params, lr, (), dict(
        alpha=alpha, eps=eps, weight_decay=weight_decay), 'RMSprop')
    self.momentum = momentum
    self.centered = bool(centered)
    self.maximize = maximize
    self.capturable = capturable
    self.foreach = foreach
    for pg in self.param_groups:
        for key in ("alpha", "eps", "weight_decay", "momentum", "centered",
                    "maximize", "capturable", "foreach", "differentiable"):
            pg.setdefault(key, getattr(self, key))
    return res


def adan_init(self, params, lr=1e-3, *args, **kwargs):
    return _initialize_default(self, params, lr, args, kwargs, 'Adan')


_INITIALIZER_APIS = {
    'SGD': sgd_init,
    'Adam': adam_init,
    'AdamW': adamw_init,
    'RMSprop': rmsprop_init,
    'Adan': adan_init,
}


def reconcile_optimizer_state(optimizer):
    """Validate the public optimizer state view after external device movement.

    This build keeps the public state view and the execution buffers in one
    place: moment tensors live in ``param_groups`` and every public ``state``
    write is applied through that same view. An optimizer helper that moves
    tensors through the public dictionaries has therefore already rebound the
    storage that ``step()`` reads, so there is no second copy to migrate.

    The bridge only checks that the public layout is intact and returns
    ``None``. It never replaces tensors, dictionaries, gradients, or scalar
    steps, and it must be called outside optimizer execution.
    """
    groups = getattr(optimizer, "param_groups", None)
    state = getattr(optimizer, "state", None)
    if type(groups) is not list or not callable(getattr(state, "items", None)):
        raise TypeError("reconciliation requires a public optimizer state view")
    for group in groups:
        if type(group) is not dict:
            raise TypeError("optimizer parameter groups must remain real dicts")
        params = group.get("params")
        if type(params) not in (list, tuple):
            raise ValueError("optimizer parameter topology changed before reconciliation")
    return None
