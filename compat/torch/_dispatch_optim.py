"""TorchDispatchMode-observable in-place SGD and Adam/AdamW optimizer steps."""
import math

import jittor as jt
from jittor.optim.algorithms.sgd import momentum_initialized_flags

from ._dispatch_mode import _disable_current_modes
from .context import get_install_context


def _param_grad(pg, idx, param):
    """Resolve parameter gradient matching ``_adam_step``'s ``_torch_grad`` precedence."""
    pdict = getattr(param, "__dict__", None)
    if pdict is not None:
        st = pdict.get("_torch_object_state")
        if st is not None:
            return st.grad
        if "_torch_grad" in pdict:
            return pdict["_torch_grad"]
    grads = pg.get("grads")
    if grads and idx < len(grads):
        return grads[idx]
    return getattr(param, "grad", None)


def _ensure_torch_tensor(value, torch_mod):
    if type(value) is jt.Var:
        from ._dispatch_mode import _wrap_raw_jt_var
        return _wrap_raw_jt_var(value, torch_mod.Tensor)
    return value


def dispatch_sgd_step(opt, closure=None):
    """Run PyTorch-equivalent in-place SGD updates so TorchDispatchMode observes ``add_``/``mul_``."""
    torch = get_install_context(jt).target_namespace
    aten = torch.ops.aten
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()

    with torch.no_grad():
        group_work = []
        for pg in opt.param_groups:
            params = pg.get("params", [])
            active = []
            for i, p in enumerate(params):
                grad = _param_grad(pg, i, p)
                if grad is None or not isinstance(grad, jt.Var):
                    continue
                active.append((i, p, _ensure_torch_tensor(grad, torch)))
            if active:
                group_work.append((pg, active))

        if not group_work:
            object.__setattr__(opt, "_torch_backward_advanced_n_step", False)
            return loss

        opt.n_step = int(getattr(opt, "n_step", 0)) + 1
        for pg, active in group_work:
            pg["n_step"] = int(pg.get("n_step", 0)) + 1
            lr = float(pg.get("lr", getattr(opt, "lr", 0.0)))
            momentum = float(pg.get("momentum", getattr(opt, "momentum", 0.0)))
            weight_decay = float(pg.get("weight_decay", getattr(opt, "weight_decay", 0.0)))
            dampening = float(pg.get("dampening", getattr(opt, "dampening", 0.0)))
            nesterov = bool(pg.get("nesterov", getattr(opt, "nesterov", False)))
            maximize = bool(pg.get("maximize", getattr(opt, "maximize", False)))
            initialized = momentum_initialized_flags(pg)
            values = pg.get("values")
            if not isinstance(values, list):
                values = pg["values"] = []

            for i, p, d_p in active:
                if maximize:
                    d_p = aten.neg.default(d_p)
                if weight_decay != 0.0:
                    d_p = d_p.add(p, alpha=weight_decay)
                if momentum != 0.0:
                    if not initialized[i]:
                        buf = d_p.clone().detach()
                        if i < len(values):
                            values[i] = buf
                        else:
                            while len(values) < i:
                                values.append(None)
                            values.append(buf)
                        initialized[i] = True
                    else:
                        buf = _ensure_torch_tensor(values[i], torch)
                        buf.mul_(momentum).add_(d_p, alpha=1.0 - dampening)
                        values[i] = buf
                    d_p = d_p.add(buf, alpha=momentum) if nesterov else buf
                p.add_(d_p, alpha=-lr)
    object.__setattr__(opt, "_torch_backward_advanced_n_step", False)
    return loss


def dispatch_adam_step(opt, closure=None, *, decoupled_weight_decay=False):
    """Run PyTorch-equivalent in-place Adam/AdamW updates under TorchDispatchMode."""
    from .optimizer_api import _torch_param_steps

    torch = get_install_context(jt).target_namespace
    aten = torch.ops.aten
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()

    with torch.no_grad():
        group_work = []
        for pg in opt.param_groups:
            params = pg.get("params", [])
            resolved_grads = []
            active = []
            for i, p in enumerate(params):
                grad = _param_grad(pg, i, p)
                resolved_grads.append(grad)
                if grad is None or not isinstance(grad, jt.Var):
                    continue
                active.append((i, p, _ensure_torch_tensor(grad, torch)))
            pg["grads"] = resolved_grads
            if active:
                group_work.append((pg, active))

        if not group_work:
            object.__setattr__(opt, "_torch_backward_advanced_n_step", False)
            return loss

        opt.n_step = int(getattr(opt, "n_step", 0)) + 1
        for pg, active in group_work:
            lr = float(pg.get("lr", getattr(opt, "lr", 1e-3)))
            betas = pg.get("betas", getattr(opt, "betas", (0.9, 0.999)))
            beta1, beta2 = float(betas[0]), float(betas[1])
            eps = float(pg.get("eps", getattr(opt, "eps", 1e-8)))
            weight_decay = float(pg.get("weight_decay", getattr(opt, "weight_decay", 0.0)))
            amsgrad = bool(pg.get("amsgrad", getattr(opt, "amsgrad", False)))
            maximize = bool(pg.get("maximize", getattr(opt, "maximize", False)))
            decoupled = bool(pg.get("decoupled_weight_decay", decoupled_weight_decay))

            steps = _torch_param_steps(pg)
            moments = pg.setdefault("m", [])
            variances = pg.setdefault("values", [])
            max_variances = pg.setdefault("max_v", []) if amsgrad else None

            # Pass 1: lazy state initialization (matches PyTorch's init-before-update order).
            for i, p, _grad in active:
                if int(steps[i]) == 0:
                    with _disable_current_modes():
                        zero_step = torch.tensor(0.0, dtype=torch.float32)
                    step_t = aten.lift_fresh.default(zero_step)
                    steps[i] = step_t
                    exp_avg = aten.zeros_like.default(
                        p, memory_format=torch.preserve_format, pin_memory=False
                    )
                    exp_avg_sq = aten.zeros_like.default(
                        p, memory_format=torch.preserve_format, pin_memory=False
                    )
                    while len(moments) <= i:
                        moments.append(None)
                    while len(variances) <= i:
                        variances.append(None)
                    moments[i] = exp_avg
                    variances[i] = exp_avg_sq
                    if amsgrad:
                        max_sq = aten.zeros_like.default(
                            p, memory_format=torch.preserve_format, pin_memory=False
                        )
                        while len(max_variances) <= i:
                            max_variances.append(None)
                        max_variances[i] = max_sq

            # Pass 2: in-place parameter updates matching PyTorch's single-tensor Adam/AdamW.
            for i, p, grad in active:
                step_entry = steps[i]
                if hasattr(step_entry, "tensor"):
                    # Materializing a previously eager counter must not emit tensor-creation events.
                    with _disable_current_modes():
                        step_t = _ensure_torch_tensor(step_entry.tensor(), torch)
                elif isinstance(step_entry, jt.Var):
                    step_t = _ensure_torch_tensor(step_entry, torch)
                else:
                    with _disable_current_modes():
                        step_t = torch.tensor(float(step_entry), dtype=torch.float32)
                    steps[i] = step_t
                exp_avg = _ensure_torch_tensor(moments[i], torch)
                exp_avg_sq = _ensure_torch_tensor(variances[i], torch)
                if exp_avg is not moments[i]:
                    moments[i] = exp_avg
                if exp_avg_sq is not variances[i]:
                    variances[i] = exp_avg_sq

                if maximize:
                    grad = aten.neg.default(grad)
                step_t.add_(1)
                step_val = float(step_t.item())

                if weight_decay != 0.0:
                    if decoupled:
                        p.mul_(1.0 - lr * weight_decay)
                    else:
                        grad = grad.add(p, alpha=weight_decay)

                exp_avg.lerp_(grad, 1.0 - beta1)
                exp_avg_sq.mul_(beta2)
                exp_avg_sq.addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step_val
                bias_correction2 = 1.0 - beta2 ** step_val
                step_size = lr / bias_correction1
                bias_correction2_sqrt = math.sqrt(bias_correction2)

                if amsgrad:
                    max_sq = _ensure_torch_tensor(max_variances[i], torch)
                    if max_sq is not max_variances[i]:
                        max_variances[i] = max_sq
                    torch.maximum(max_sq, exp_avg_sq, out=max_sq)
                    denom = (aten.sqrt.default(max_sq) / bias_correction2_sqrt).add_(eps)
                else:
                    denom = (aten.sqrt.default(exp_avg_sq) / bias_correction2_sqrt).add_(eps)

                p.addcdiv_(exp_avg, denom, value=-step_size)

    object.__setattr__(opt, "_torch_backward_advanced_n_step", False)
    return loss
