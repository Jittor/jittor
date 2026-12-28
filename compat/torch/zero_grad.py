"""Shared gradient clearing for Module and Optimizer.

Module traversal stays with the module API. Both entry points invalidate
optimizer slots by parameter identity and publish retained storage in place.
"""
from weakref import getweakrefcount

import jittor as jt

from ..diagnostics import swallowed
from .context import get_install_context
from .optimizer_adam import _grad_slot_protocol_intact
from .tensor_object_state import TensorObjectState as _TENSOR_OBJECT_STATE
from .tensor_state import get_tensor_state


def _publish_grad(param, value):
    try:
        param.grad = value
    except (AttributeError, TypeError) as exc:
        swallowed("torch/zero_grad.py _publish_grad", exc)
        object.__setattr__(param, "_torch_grad", value)


def _optimizer_grad_ids():
    """Candidates for the same optimizer-slot fallback as Tensor.grad."""
    for ref in get_tensor_state(jt).active_optimizers:
        opt = ref() if callable(ref) else ref
        if opt is not None:
            for group in opt.param_groups:
                for param, grad in zip(group["params"], group.get("grads") or ()):
                    if isinstance(grad, jt.Var):
                        yield id(param)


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
    if len(states) != len(params):
        # An optimizer can own a gradient that has not been published on
        # the tensor. Use the live getter and setter for such parameters.
        missing = {id(p) for p in params if id(p) not in states}
        if not missing.isdisjoint(_optimizer_grad_ids()):
            return False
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
        _publish_grad(param, None)


def _retained_gradients(group, params):
    """Resolve optimizer slots first, including gradients set by the caller."""
    old = list(group.get("grads") or ())
    result = []
    for i, param in enumerate(params):
        value = None
        if isinstance(param, jt.Var):
            value = old[i] if i < len(old) else None
            if not isinstance(value, jt.Var):
                value = getattr(param, "_torch_grad", None)
        result.append(value if isinstance(value, jt.Var) else None)
    if any(value is not None for value in result):
        group["grads"] = result
    else:
        group.pop("grads", None)
    return result


def _has_peer(optimizer):
    for ref in get_tensor_state(jt).active_optimizers:
        peer = ref() if callable(ref) else ref
        if peer is not None and peer is not optimizer:
            return True
    return False


def _clear_optimizer_grad_slots(optimizer, set_to_none):
    canonical = ()
    if set_to_none:
        frontend = get_install_context(jt).target_namespace
        if _grad_slot_protocol_intact(frontend, check_grad_setter=True):
            canonical = (frontend.Tensor, frontend.nn.Parameter)
    cleared_ids = set() if canonical and _has_peer(optimizer) else None
    retained = []
    for group in getattr(optimizer, "param_groups", ()):
        params = list(group.get("params", ()))
        if set_to_none:
            if "grads" in group:
                group["grads"] = [None] * len(params)
            if canonical:
                if cleared_ids is not None:
                    cleared_ids.update(id(p) for p in params if isinstance(p, jt.Var))
                _fast_clear_param_grads(params, canonical)
            else:
                for p in params:
                    if isinstance(p, jt.Var):
                        _publish_grad(p, None)
            continue
        grads = _retained_gradients(group, params)
        for p, value in zip(params, grads):
            if isinstance(p, jt.Var):
                _publish_grad(p, value)
            if value is not None:
                retained.append(value)

    if retained:
        # Readers in a different group can alias these buffers. Defer writes
        # until every group has contributed its pending gradients.
        from .installers.tensor.method_api import _api_zero_batch
        with jt.no_grad():
            _api_zero_batch(retained)
        for grad in retained:
            grad.stop_grad().stop_fuse()
    return cleared_ids
