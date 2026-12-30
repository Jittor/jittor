"""Gradient lookup and norm clipping shared by nn.utils and FSDP."""
import jittor as jt
from jittor.optim.base import _update_preserve_dtype

from .... import fsdp_hooks as _fsdp_hooks
from ....diagnostics import EXPECTED, swallowed
from ...context import get_install_context
from ...grad import (
    _check_clip_writes,
    _clip_grad_norm_device,
    _clip_grads_with_norm_device,
    _get_total_norm_device,
    _finish_shard_norm,
    _preserve_grad_readers,
)
from ...tensor_state import latest_optimizer


def _tensor_list(tensors):
    return [tensors] if isinstance(tensors, jt.Var) else list(tensors)


_GRADS_OF_STATE_CLS = None
_GRADS_OF_PROTOCOL_FN = None


def _stock_grad_types(frontend):
    from ..tensor.autograd_api import _grad_get

    types = (frontend.Tensor, frontend.nn.Parameter)
    if all(getattr(cls.grad, "fget", None) is _grad_get for cls in types):
        return types
    return ()


def _optimizer_grads(opt, frontend, params, include_missing=False):
    """Resolve optimizer and published gradients once per clipping call."""
    from jittor.optim.base import Optimizer
    from ...tensor_state import get_tensor_state

    if getattr(opt.find_grad, "__func__", None) is not Optimizer.find_grad:
        return None

    # A missing .grad also consults other live optimizers. Only read the
    # published slot directly when that and custom accessors are ruled out.
    canonical = _stock_grad_types(frontend)
    direct = all(type(p) in canonical for p in params)
    if direct:
        for ref in get_tensor_state(jt).active_optimizers:
            other = ref()
            if other is not None and other is not opt:
                direct = False
                break

    # In the usual training loop the optimizer and .grad publish exactly
    # the same objects in parameter order. In that case shape/device checks
    # cannot change the result (a rejected slot falls back to .grad).
    # Compare live identities, never a snapshot from a previous step.
    if direct and len(opt.param_groups) == 1:
        group = opt.param_groups[0]
        slots = group.get("grads")
        owned = group.get("params")
        from ...optim_frontend import _TrackedParamList
        if (type(slots) is list and (type(owned) is list or type(owned) is _TrackedParamList)
                and len(slots) == len(owned) == len(params)):
            from ...optimizer_adam import _grad_slot_protocol_intact
            from ...tensor_object_state import TensorObjectState
            if _grad_slot_protocol_intact(frontend):
                for p, owner, grad in zip(params, owned, slots):
                    if p is not owner:
                        break
                    state = p.__dict__.get("_torch_object_state")
                    if type(state) is not TensorObjectState or state.grad is not grad:
                        break
                else:
                    # The live slots say nothing about parameters removed
                    # since find_grad last populated its cache.
                    if opt._grad_map:
                        opt._grad_map = {}
                    return slots if include_missing else [g for g in slots if g is not None]

    # find_grad rebuilds the entire map on each miss so that in-place edits
    # to parameter groups are visible. Take one fresh snapshot here. Never
    # cache negative results across calls.
    opt._build_grad_map()
    by_id = opt._grad_map
    fallback = "_torch_grad" if direct else "grad"
    out = []
    for p in params:
        grad = by_id.get(id(p))
        if grad is None:
            grad = getattr(p, fallback, None)
        if include_missing or grad is not None:
            out.append(grad)
    return out


def _grads_of(params, *, include_missing=False):
    global _GRADS_OF_STATE_CLS, _GRADS_OF_PROTOCOL_FN
    frontend = get_install_context(jt).target_namespace
    opt = latest_optimizer(frontend)
    if opt is not None and isinstance(params, (list, tuple)) and params:
        batch = _optimizer_grads(opt, frontend, params, include_missing)
        if batch is not None:
            return batch
    if opt is None and not include_missing:
        state_cls = _GRADS_OF_STATE_CLS
        proto_fn = _GRADS_OF_PROTOCOL_FN
        if state_cls is None:
            from ...tensor_object_state import TensorObjectState as state_cls
            from ...optimizer_adam import _grad_slot_protocol_intact as proto_fn
            _GRADS_OF_STATE_CLS = state_cls
            _GRADS_OF_PROTOCOL_FN = proto_fn
        if proto_fn(frontend):
            canonical = _stock_grad_types(frontend)
            out = []
            for p in params:
                if type(p) in canonical:
                    st = p.__dict__.get("_torch_object_state")
                    if type(st) is state_cls:
                        gg = st.grad
                        if gg is not None:
                            out.append(gg)
                        continue
                gg = getattr(p, "grad", None)
                if gg is not None:
                    out.append(gg)
            return out
    out = []
    for p in params:
        gg = None
        if opt is not None:
            try:
                gg = opt.find_grad(p)
            except EXPECTED as exc:
                swallowed("torch/installers/nn/norm_utils.py: opt.find_grad", exc)
                gg = None
        if gg is None:
            gg = getattr(p, "grad", None)
        if include_missing or gg is not None:
            out.append(gg)
    return out


def _parameters_are_sharded(parameters):
    """True when these gradients are FSDP *shards*.

    Each rank then holds a different slice of the same logical
    gradient, so the norm has to be combined across ranks before the
    root is taken -- otherwise every rank clips by its own slice's
    norm, which is always too small, and each scales by a different
    coefficient. For DDP the answer is False and must stay False: its
    ranks already hold the same averaged gradient, so reducing would
    count one norm N times.

    Asked through the seam rather than by importing fsdp2, which sits
    above this file (jittor/compat/fsdp_hooks.py).
    """
    fsdp = _fsdp_hooks.provider()
    if fsdp is None:
        return False
    for p in parameters:
        if isinstance(p, jt.Var) and fsdp.is_fsdp_managed_param(p):
            return True
    return False


def _as_frontend_norm_tensor(total_norm):
    tensor_type = get_install_context(jt).state["Var"]
    if isinstance(total_norm, tensor_type):
        return total_norm
    return tensor_type(total_norm)


def _total_norm(tensors, norm_type, error_if_nonfinite):
    # NCCL/HCCL cannot gather a host scalar. Stage only local norms on
    # the shard mesh, once per group, before combining them with replicas.
    if any(getattr(t, "_fsdp_norm_group", None) is not None for t in tensors):
        from ...foreach import _foreach_norm_impl
        norms = _foreach_norm_impl(tensors, float(norm_type), keep_wide=True)
        total = _get_total_norm_device(norms, norm_type)
        return _finish_shard_norm(total, tensors, error_if_nonfinite)
    return _get_total_norm_device(tensors, norm_type, error_if_nonfinite)


def clip_grad_norm_(parameters, max_norm, norm_type=2.0,
                    error_if_nonfinite=False, foreach=None, **k):
    del foreach
    parameters = _tensor_list(parameters)
    sharded = _parameters_are_sharded(parameters)
    grads = _grads_of(parameters, include_missing=sharded)
    if sharded:
        # A replacement or a custom optimizer slot may have lost its mesh.
        # Keep missing entries in position until matching the owning parameter.
        fsdp = _fsdp_hooks.provider()
        for param, grad in zip(parameters, grads):
            if grad is not None:
                fsdp._mark_parameter_grad(param, grad)
        grads = [g for g in grads if g is not None]
    # Run device reduction and frontend wrapping under no_grad so the returned
    # norm is always a detached leaf torch.Tensor (matching PyTorch), even for
    # empty or native-Var gradient lists.
    with jt.no_grad():
        if sharded and any(getattr(getattr(p, "_jittor_fsdp2_state", None),
                                   "offload_params", False) for p in parameters):
            total_norm = _total_norm(grads, norm_type, error_if_nonfinite)
            _clip_grads_with_norm_device(grads, max_norm, total_norm)
        else:
            total_norm = _clip_grad_norm_device(
                grads, max_norm, norm_type, error_if_nonfinite,
                shard_reduce=sharded)
        return _as_frontend_norm_tensor(total_norm)


def clip_grad_value_(parameters, clip_value, foreach=None, **k):
    del foreach
    with jt.no_grad():
        grads = _grads_of(_tensor_list(parameters))
        _check_clip_writes(grads)
        _preserve_grad_readers(grads)
        for grad in grads:
            _update_preserve_dtype(grad, grad.clamp(-clip_value, clip_value))


def _get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False,
                    foreach=None):
    del foreach
    with jt.no_grad():
        total = _total_norm(_tensor_list(tensors), norm_type, error_if_nonfinite)
        return _as_frontend_norm_tensor(total)


def _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=None):
    del foreach
    grads = _grads_of(_tensor_list(parameters))
    with jt.no_grad():
        _clip_grads_with_norm_device(grads, max_norm, total_norm)
