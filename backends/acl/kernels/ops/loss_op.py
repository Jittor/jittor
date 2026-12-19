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


def _emit_weighted_bce(op_name, key_prefix, x, target, reduction, weight=None, pos_weight=None, grad_out=None):
    has_w, has_pw = weight is not None, pos_weight is not None
    attrs = _loss_attrs(reduction, has_weight=has_w, has_pos_weight=has_pw)
    inputs = [x, target] if grad_out is None else [grad_out, x, target]
    if has_w:
        inputs.append(weight)
    if has_pw:
        inputs.append(pos_weight)
    key = (key_prefix, reduction, has_w, has_pw)
    prog = cached_program(_PROGRAMS, key, lambda: acl_program(op_name, len(inputs), 1, attributes=attrs))
    out_shape = list(x.shape) if (grad_out is not None or reduction == "none") else []
    return acl_emit(prog, inputs, [x.dtype], [out_shape])[0]


class BinaryCrossEntropyACL(jt.Function):
    def execute(self, x, target, weight=None, reduction="mean"):
        self.x, self.target, self.weight, self.reduction = x, target, weight, reduction
        return _emit_weighted_bce("BinaryCrossEntropy", "bce_fwd", x, target, reduction, weight=weight)

    def grad(self, grad_out):
        dx = _emit_weighted_bce(
            "BinaryCrossEntropyBackward", "bce_bwd", self.x, self.target, self.reduction,
            weight=self.weight, grad_out=grad_out,
        )
        return (dx, None, None) if self.weight is not None else (dx, None)


class BCEWithLogitsACL(jt.Function):
    def execute(self, x, target, weight=None, pos_weight=None, reduction="mean"):
        self.x, self.target, self.weight, self.pos_weight, self.reduction = x, target, weight, pos_weight, reduction
        return _emit_weighted_bce(
            "BinaryCrossEntropyWithLogits", "bcewl_fwd", x, target, reduction,
            weight=weight, pos_weight=pos_weight,
        )

    def grad(self, grad_out):
        dx = _emit_weighted_bce(
            "BinaryCrossEntropyWithLogitsBackward", "bcewl_bwd", self.x, self.target, self.reduction,
            weight=self.weight, pos_weight=self.pos_weight, grad_out=grad_out,
        )
        n_opt = (self.weight is not None) + (self.pos_weight is not None)
        return (dx,) + (None,) * (1 + n_opt)


class SmoothL1LossACL(jt.Function):
    def execute(self, x, target, reduction="mean", beta=1.0):
        self.x, self.target, self.reduction, self.beta = x, target, reduction, float(beta)
        attrs = _loss_attrs(reduction, beta=self.beta)
        prog = cached_program(_PROGRAMS, ("smooth_l1_fwd", reduction, scalar_key(self.beta)),
                              lambda: acl_program("SmoothL1Loss", 2, 1, attributes=attrs))
        return acl_emit(prog, [x, target], [x.dtype], [list(x.shape) if reduction == "none" else []])[0]

    def grad(self, grad_out):
        attrs = _loss_attrs(self.reduction, beta=self.beta)
        prog = cached_program(_PROGRAMS, ("smooth_l1_bwd", self.reduction, scalar_key(self.beta)),
                              lambda: acl_program("SmoothL1LossBackward", 3, 1, attributes=attrs))
        dx = acl_emit(prog, [grad_out, self.x, self.target], [self.x.dtype], [self.x.shape])[0]
        return dx, (None if self.target.is_stop_grad() else (-dx))


class NLLLossACL(jt.Function):
    def execute(self, x, target, weight=None, ignore_index=-100, reduction="mean"):
        tgt = target if str(target.dtype) == "int64" else target.cast("int64")
        eff_weight = weight if weight is not None else jt.ones((int(x.shape[1]),), dtype=x.dtype).stop_grad()
        self.x, self.tgt, self.eff_weight = x, tgt, eff_weight
        self.had_weight, self.ignore_index, self.reduction = weight is not None, int(ignore_index), reduction
        attrs = _loss_attrs(reduction, ignore_index=self.ignore_index, has_weight=True)
        prog = cached_program(_PROGRAMS, ("nll_fwd", reduction, self.ignore_index, True),
                              lambda: acl_program("NLLLoss", 3, 2, attributes=attrs))
        out, total_weight = acl_emit(
            prog, [x, tgt, eff_weight], [x.dtype, x.dtype],
            [[int(x.shape[0])] if reduction == "none" else [], [1]],
        )
        self.total_weight = total_weight.stop_grad()
        return out

    def grad(self, grad_out):
        attrs = _loss_attrs(self.reduction, ignore_index=self.ignore_index, has_weight=True)
        prog = cached_program(_PROGRAMS, ("nll_bwd", self.reduction, self.ignore_index, True),
                              lambda: acl_program("NLLLossBackward", 5, 1, attributes=attrs))
        dx = acl_emit(
            prog, [grad_out, self.x, self.tgt, self.total_weight, self.eff_weight],
            [self.x.dtype], [self.x.shape],
        )[0]
        return (dx, None, None) if self.had_weight else (dx, None)
