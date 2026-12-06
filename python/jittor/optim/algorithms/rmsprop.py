"""RMSprop optimizer."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ..base import (
    Optimizer, _grad_matches_param, _normalize_param_group, _param_requires_grad,
    _state_buffer, _update_preserve_dtype,
)


def _rmsprop_component_update(p, g, v, ga, mb, *, lr, eps, alpha, weight_decay,
                              momentum, centered, maximize):
    if maximize:
        g = -g
    if weight_decay != 0:
        g = g + p * weight_decay
    v_new = alpha * v + (1.0 - alpha) * g * g
    if centered:
        ga_new = alpha * ga + (1.0 - alpha) * g
        avg = jt.sqrt(v_new - ga_new * ga_new) + eps
    else:
        ga_new = ga
        avg = jt.sqrt(v_new) + eps
    if momentum > 0:
        mb_new = momentum * mb + g / avg
        p_new = p - lr * mb_new
    else:
        mb_new = mb
        p_new = p - lr * g / avg
    return p_new, v_new, ga_new, mb_new


class RMSprop(Optimizer):
    """ RMSprop Optimizer.
    Args:
        params(list): parameters of model.
        lr(float): learning rate.
        eps(float): term added to the denominator to avoid division by zero, default 1e-8.
        alpha(float): smoothing constant, default 0.99.
        weight_decay(float): coupled L2 penalty, default 0.
        momentum(float): momentum factor, default 0.
        centered(bool): normalize the gradient by an estimation of its variance, default False.

    Example:
        optimizer = nn.RMSprop(model.parameters(), lr)
        optimizer.step(loss)
    """
    def __init__(self, params, lr=1e-2, eps=1e-8, alpha=0.99, weight_decay=0):
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        super().__init__(params, lr)
        self.eps = eps
        self.alpha = alpha
        self.weight_decay = weight_decay

        # initialize required arguments for each param_groups
        for pg in self.param_groups:
            pg["values"] = [_state_buffer(p) for p in pg["params"]]
            pg["grad_avgs"] = [_state_buffer(p) for p in pg["params"]]
            pg["momentum_buffers"] = [_state_buffer(p) for p in pg["params"]]

    def add_param_group(self, group):
        _normalize_param_group(group)
        self._apply_group_defaults(group)
        group["values"] = [_state_buffer(p) for p in group["params"]]
        group["grad_avgs"] = [_state_buffer(p) for p in group["params"]]
        group["momentum_buffers"] = [_state_buffer(p) for p in group["params"]]
        self.param_groups.append(group)

    def step(self, loss=None, retain_graph=False):
        self.pre_step(loss, retain_graph)
        absent = getattr(self, "_absent_grads", ())
        for pg in self.param_groups:
            grads = pg.get("grads")
            if not grads:
                continue
            lr = pg.get("lr", self.lr)
            eps = pg.get("eps", self.eps)
            alpha = pg.get("alpha", self.alpha)
            weight_decay = pg.get("weight_decay", self.weight_decay)
            momentum = pg.get("momentum", getattr(self, "momentum", 0))
            centered = bool(pg.get("centered", getattr(self, "centered", False)))
            maximize = bool(pg.get("maximize", getattr(self, "maximize", False)))
            params = pg["params"]
            values = pg["values"]
            grad_avgs = pg.setdefault("grad_avgs", [_state_buffer(p) for p in params])
            mom_bufs = pg.setdefault("momentum_buffers", [_state_buffer(p) for p in params])
            for p, g, v, ga, mb in zip(params, grads, values, grad_avgs, mom_bufs):
                if not _param_requires_grad(p) or not _grad_matches_param(p, g) or id(p) in absent:
                    continue
                if _jittor_dtype_name(p.dtype).startswith("complex"):
                    # PyTorch updates real and imaginary components independently
                    # via view_as_real. Splitting real/imag avoids complex squaring.
                    pr, vr, gar, mbr = _rmsprop_component_update(
                        p.real, g.real, v.real, ga.real, mb.real,
                        lr=lr, eps=eps, alpha=alpha, weight_decay=weight_decay,
                        momentum=momentum, centered=centered, maximize=maximize,
                    )
                    pi, vi, gai, mbi = _rmsprop_component_update(
                        p.imag, g.imag, v.imag, ga.imag, mb.imag,
                        lr=lr, eps=eps, alpha=alpha, weight_decay=weight_decay,
                        momentum=momentum, centered=centered, maximize=maximize,
                    )
                    _update_preserve_dtype(v, jt.nn.view_as_complex(jt.stack([vr, vi], dim=-1)))
                    if centered:
                        _update_preserve_dtype(ga, jt.nn.view_as_complex(jt.stack([gar, gai], dim=-1)))
                    if momentum > 0:
                        _update_preserve_dtype(mb, jt.nn.view_as_complex(jt.stack([mbr, mbi], dim=-1)))
                    _update_preserve_dtype(p, jt.nn.view_as_complex(jt.stack([pr, pi], dim=-1)))
                else:
                    p_new, v_new, ga_new, mb_new = _rmsprop_component_update(
                        p, g, v, ga, mb,
                        lr=lr, eps=eps, alpha=alpha, weight_decay=weight_decay,
                        momentum=momentum, centered=centered, maximize=maximize,
                    )
                    _update_preserve_dtype(v, v_new)
                    if centered:
                        _update_preserve_dtype(ga, ga_new)
                    if momentum > 0:
                        _update_preserve_dtype(mb, mb_new)
                    _update_preserve_dtype(p, p_new)
        self.post_step()
