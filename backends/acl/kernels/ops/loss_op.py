"""Native CANN aclnn loss kernels (BCE, BCEWithLogits, SmoothL1, NLLLoss)."""

import jittor as jt
from ._code import acl_emit, acl_program, cached_program, scalar_key

_REDUCTION_ENUM = {"none": 0, "mean": 1, "sum": 2}
_PROGRAMS = {}




def _loss_attrs(reduction, beta=1.0, ignore_index=-100, has_weight=False, has_pos_weight=False):
    return {
        "reduction": int(_REDUCTION_ENUM[reduction]),
        "beta": float(beta),
        "ignoreIndex": int(ignore_index),
        "hasWeight": bool(has_weight),
        "hasPosWeight": bool(has_pos_weight),
    }


class BinaryCrossEntropyACL(jt.Function):
    def execute(self, x, target, weight=None, reduction="mean"):
        self.x = x
        self.target = target
        self.weight = weight
        self.reduction = reduction
        has_w = weight is not None
        attrs = _loss_attrs(reduction, has_weight=has_w)
        n_in = 3 if has_w else 2
        key = ("bce_fwd", reduction, has_w)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("BinaryCrossEntropy", n_in, 1, attributes=attrs))
        out_shape = list(x.shape) if reduction == "none" else []
        inputs = [x, target, weight] if has_w else [x, target]
        return acl_emit(prog, inputs, [x.dtype], [out_shape])[0]

    def grad(self, grad_out):
        has_w = self.weight is not None
        attrs = _loss_attrs(self.reduction, has_weight=has_w)
        n_in = 4 if has_w else 3
        key = ("bce_bwd", self.reduction, has_w)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("BinaryCrossEntropyBackward", n_in, 1, attributes=attrs))
        inputs = [grad_out, self.x, self.target, self.weight] if has_w else [grad_out, self.x, self.target]
        dx = acl_emit(prog, inputs, [self.x.dtype], [self.x.shape])[0]
        if has_w:
            return dx, None, None
        return dx, None


class BCEWithLogitsACL(jt.Function):
    def execute(self, x, target, weight=None, pos_weight=None, reduction="mean"):
        self.x = x
        self.target = target
        self.weight = weight
        self.pos_weight = pos_weight
        self.reduction = reduction
        has_w = weight is not None
        has_pw = pos_weight is not None
        attrs = _loss_attrs(reduction, has_weight=has_w, has_pos_weight=has_pw)
        inputs = [x, target]
        if has_w:
            inputs.append(weight)
        if has_pw:
            inputs.append(pos_weight)
        key = ("bcewl_fwd", reduction, has_w, has_pw)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("BinaryCrossEntropyWithLogits", len(inputs), 1, attributes=attrs))
        out_shape = list(x.shape) if reduction == "none" else []
        return acl_emit(prog, inputs, [x.dtype], [out_shape])[0]

    def grad(self, grad_out):
        has_w = self.weight is not None
        has_pw = self.pos_weight is not None
        attrs = _loss_attrs(self.reduction, has_weight=has_w, has_pos_weight=has_pw)
        inputs = [grad_out, self.x, self.target]
        if has_w:
            inputs.append(self.weight)
        if has_pw:
            inputs.append(self.pos_weight)
        key = ("bcewl_bwd", self.reduction, has_w, has_pw)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("BinaryCrossEntropyWithLogitsBackward", len(inputs), 1, attributes=attrs))
        dx = acl_emit(prog, inputs, [self.x.dtype], [self.x.shape])[0]
        if has_w and has_pw:
            return dx, None, None, None
        if has_w or has_pw:
            return dx, None, None
        return dx, None


class SmoothL1LossACL(jt.Function):
    def execute(self, x, target, reduction="mean", beta=1.0):
        self.x = x
        self.target = target
        self.reduction = reduction
        self.beta = float(beta)
        attrs = _loss_attrs(reduction, beta=self.beta)
        key = ("smooth_l1_fwd", reduction, scalar_key(self.beta))
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("SmoothL1Loss", 2, 1, attributes=attrs))
        out_shape = list(x.shape) if reduction == "none" else []
        return acl_emit(prog, [x, target], [x.dtype], [out_shape])[0]

    def grad(self, grad_out):
        attrs = _loss_attrs(self.reduction, beta=self.beta)
        key = ("smooth_l1_bwd", self.reduction, scalar_key(self.beta))
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("SmoothL1LossBackward", 3, 1, attributes=attrs))
        dx = acl_emit(prog, [grad_out, self.x, self.target], [self.x.dtype], [self.x.shape])[0]
        dt = None if self.target.is_stop_grad() else (-dx)
        return dx, dt


class NLLLossACL(jt.Function):
    def execute(self, x, target, weight=None, ignore_index=-100, reduction="mean"):
        tgt = target if str(target.dtype) == "int64" else target.cast("int64")
        eff_weight = weight if weight is not None else jt.ones((int(x.shape[1]),), dtype=x.dtype).stop_grad()
        self.x = x
        self.tgt = tgt
        self.eff_weight = eff_weight
        self.had_weight = weight is not None
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        attrs = _loss_attrs(reduction, ignore_index=self.ignore_index, has_weight=True)
        key = ("nll_fwd", reduction, self.ignore_index, True)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("NLLLoss", 3, 2, attributes=attrs))
        out_shape = [int(x.shape[0])] if reduction == "none" else []
        out, total_weight = acl_emit(prog, [x, tgt, eff_weight], [x.dtype, x.dtype], [out_shape, [1]])
        self.total_weight = total_weight.stop_grad()
        return out

    def grad(self, grad_out):
        attrs = _loss_attrs(self.reduction, ignore_index=self.ignore_index, has_weight=True)
        key = ("nll_bwd", self.reduction, self.ignore_index, True)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("NLLLossBackward", 5, 1, attributes=attrs))
        dx = acl_emit(
            prog,
            [grad_out, self.x, self.tgt, self.total_weight, self.eff_weight],
            [self.x.dtype],
            [self.x.shape],
        )[0]
        if self.had_weight:
            return dx, None, None
        return dx, None
