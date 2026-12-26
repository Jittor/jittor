from ...grad import _clip_grads_with_norm_device, _get_total_norm_device
from ....diagnostics import EXPECTED, swallowed

import jittor as _jt

def _get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False,
                    foreach=None):
    del foreach
    if isinstance(tensors, _jt.Var):
        tensors = [tensors]
    from ...context import get_install_context
    with _jt.no_grad():
        total_norm = _get_total_norm_device(
            list(tensors), norm_type, error_if_nonfinite)
        tensor_type = get_install_context(_jt).state["Var"]
        if isinstance(total_norm, tensor_type):
            return total_norm
        return tensor_type(total_norm)

def _clip_grads_with_norm_(parameters, max_norm, total_norm,
                           foreach=None):
    del foreach
    if isinstance(parameters, _jt.Var):
        parameters = [parameters]
    params = list(parameters)
    from ...tensor_state import latest_optimizer
    opt = latest_optimizer(_jt)
    grads = []
    if opt is not None:
        from jittor.optim.base import Optimizer
        if getattr(opt.find_grad, "__func__", None) is Optimizer.find_grad:
            opt._build_grad_map()
            by_id = opt._grad_map
            for parameter in params:
                grad = by_id.get(id(parameter))
                if grad is None:
                    grad = getattr(parameter, "grad", None)
                if grad is not None:
                    grads.append(grad)
            _clip_grads_with_norm_device(grads, max_norm, total_norm)
            return
    for parameter in params:
        grad = None
        if opt is not None:
            try:
                grad = opt.find_grad(parameter)
            except EXPECTED as exc:
                swallowed("torch/installers/nn.py _clip_grads_with_norm_: grad = opt.find_grad(parameter)", exc)
                grad = None
        if grad is None:
            grad = getattr(parameter, "grad", None)
        if grad is not None:
            grads.append(grad)
    _clip_grads_with_norm_device(grads, max_norm, total_norm)
