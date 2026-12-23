from ...grad import _clip_grads_with_norm_device, _get_total_norm_device

import jittor as _jt


@_jt.no_grad()
def _get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False,
                    foreach=None):
    del foreach
    if isinstance(tensors, _jt.Var):
        tensors = [tensors]
    tensors = list(tensors)
    offloaded = any(getattr(g, "_fsdp_offloaded", False) for g in tensors)
    from .extra_api import _as_frontend_norm_tensor
    total_norm = _get_total_norm_device(
        tensors, norm_type, error_if_nonfinite, shard_reduce=offloaded)
    return _as_frontend_norm_tensor(total_norm)


@_jt.no_grad()
def _clip_grads_with_norm_(parameters, max_norm, total_norm,
                           foreach=None):
    del foreach
    if isinstance(parameters, _jt.Var):
        parameters = [parameters]
    from .extra_api import _grads_of
    grads = _grads_of(list(parameters))
    if grads and getattr(grads[0], "_fsdp_offloaded", False):
        total_norm = total_norm.to(grads[0].device)
    _clip_grads_with_norm_device(grads, max_norm, total_norm)
