"""Native CANN aclnn loss kernels (BCE, BCEWithLogits, SmoothL1, NLLLoss)."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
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


def _nll_emit(x, tgt, weight, ignore_index, reduction):
    has_w = weight is not None
    attrs = _loss_attrs(reduction, ignore_index=ignore_index, has_weight=has_w)
    out_shape = [int(x.shape[0])] if reduction == "none" else []
    if has_w:
        prog = cached_program(_PROGRAMS, ("nll_fwd", reduction, ignore_index, True),
                              lambda: acl_program("NLLLoss", 3, 2, attributes=attrs))
        return acl_emit(prog, [x, tgt, weight], [x.dtype, x.dtype], [out_shape, [1]])
    prog = cached_program(_PROGRAMS, ("nll_fwd", reduction, ignore_index, False),
                          lambda: acl_program("NLLLoss", 2, 3, attributes=attrs))
    res = acl_emit(prog, [x, tgt], [x.dtype, x.dtype, x.dtype], [out_shape, [1], [int(x.shape[1])]])
    return res[0], res[1]


def nll_loss_acl_infer(x, target, weight=None, ignore_index=-100, reduction="mean"):
    tgt = target if _jittor_dtype_name(target.dtype) == "int64" else target.cast("int64")
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    tgt_c = tgt if tgt._storage_is_contiguous() else tgt.contiguous()
    w_c = None if weight is None else (weight if weight._storage_is_contiguous() else weight.contiguous())
    return _nll_emit(x_c, tgt_c, w_c, int(ignore_index), reduction)[0]


class NLLLossACL(jt.Function):
    def execute(self, x, target, weight=None, ignore_index=-100, reduction="mean"):
        tgt = target if _jittor_dtype_name(target.dtype) == "int64" else target.cast("int64")
        x_c = x if x._storage_is_contiguous() else x.contiguous()
        tgt_c = tgt if tgt._storage_is_contiguous() else tgt.contiguous()
        w_c = None if weight is None else (weight if weight._storage_is_contiguous() else weight.contiguous())
        self.x, self.tgt, self.weight = x_c, tgt_c, w_c
        self.had_weight, self.ignore_index, self.reduction = w_c is not None, int(ignore_index), reduction
        out, total_weight = _nll_emit(x_c, tgt_c, w_c, self.ignore_index, reduction)
        self.total_weight = total_weight.stop_grad()
        return out

    def grad(self, grad_out):
        g_c = grad_out if grad_out._storage_is_contiguous() else grad_out.contiguous()
        attrs = _loss_attrs(self.reduction, ignore_index=self.ignore_index, has_weight=self.had_weight)
        if self.had_weight:
            prog = cached_program(_PROGRAMS, ("nll_bwd", self.reduction, self.ignore_index, True),
                                  lambda: acl_program("NLLLossBackward", 5, 1, attributes=attrs))
            dx = acl_emit(
                prog, [g_c, self.x, self.tgt, self.total_weight, self.weight],
                [self.x.dtype], [self.x.shape],
            )[0]
            return dx, None, None
        prog = cached_program(_PROGRAMS, ("nll_bwd", self.reduction, self.ignore_index, False),
                              lambda: acl_program("NLLLossBackward", 4, 2, attributes=attrs))
        dx = acl_emit(
            prog, [g_c, self.x, self.tgt, self.total_weight],
            [self.x.dtype, self.x.dtype], [self.x.shape, [int(self.x.shape[1])]],
        )[0]
        return dx, None


def _ce_nll_emit(x, tgt, weight, ignore_index, reduction):
    has_w = weight is not None
    attrs = _loss_attrs(reduction, ignore_index=ignore_index, has_weight=has_w)
    out_shape = [int(x.shape[0])] if reduction == "none" else []
    if has_w:
        prog = cached_program(_PROGRAMS, ("ce_nll_fwd", reduction, ignore_index, True),
                              lambda: acl_program("CrossEntropyNLL", 3, 3, attributes=attrs))
        return acl_emit(prog, [x, tgt, weight], [x.dtype, x.dtype, x.dtype], [out_shape, x.shape, [1]])
    prog = cached_program(_PROGRAMS, ("ce_nll_fwd", reduction, ignore_index, False),
                          lambda: acl_program("CrossEntropyNLL", 2, 4, attributes=attrs))
    res = acl_emit(
        prog, [x, tgt], [x.dtype, x.dtype, x.dtype, x.dtype],
        [out_shape, x.shape, [1], [int(x.shape[1])]],
    )
    return res[0], res[1], res[2]


def cross_entropy_nll_acl_infer(x, target, weight=None, ignore_index=-100, reduction="mean"):
    tgt = target if _jittor_dtype_name(target.dtype) == "int64" else target.cast("int64")
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    tgt_c = tgt if tgt._storage_is_contiguous() else tgt.contiguous()
    w_c = None if weight is None else (weight if weight._storage_is_contiguous() else weight.contiguous())
    return _ce_nll_emit(x_c, tgt_c, w_c, int(ignore_index), reduction)[0]


class CrossEntropyNLLACL(jt.Function):
    def execute(self, x, target, weight=None, ignore_index=-100, reduction="mean"):
        tgt = target if _jittor_dtype_name(target.dtype) == "int64" else target.cast("int64")
        x_c = x if x._storage_is_contiguous() else x.contiguous()
        tgt_c = tgt if tgt._storage_is_contiguous() else tgt.contiguous()
        w_c = None if weight is None else (weight if weight._storage_is_contiguous() else weight.contiguous())
        self.tgt, self.weight = tgt_c, w_c
        self.had_weight, self.ignore_index, self.reduction = w_c is not None, int(ignore_index), reduction
        out, log_prob, total_weight = _ce_nll_emit(x_c, tgt_c, w_c, self.ignore_index, reduction)
        self.log_prob = log_prob.stop_grad()
        self.total_weight = total_weight.stop_grad()
        return out

    def grad(self, grad_out):
        g_c = grad_out if grad_out._storage_is_contiguous() else grad_out.contiguous()
        attrs = _loss_attrs(self.reduction, ignore_index=self.ignore_index, has_weight=self.had_weight)
        if self.had_weight:
            prog = cached_program(_PROGRAMS, ("ce_nll_bwd", self.reduction, self.ignore_index, True),
                                  lambda: acl_program("CrossEntropyNLLBackward", 5, 2, attributes=attrs))
            dx = acl_emit(
                prog, [g_c, self.log_prob, self.tgt, self.total_weight, self.weight],
                [self.log_prob.dtype, self.log_prob.dtype], [self.log_prob.shape, self.log_prob.shape],
            )[0]
            return dx, None, None
        prog = cached_program(_PROGRAMS, ("ce_nll_bwd", self.reduction, self.ignore_index, False),
                              lambda: acl_program("CrossEntropyNLLBackward", 4, 3, attributes=attrs))
        dx = acl_emit(
            prog, [g_c, self.log_prob, self.tgt, self.total_weight],
            [self.log_prob.dtype, self.log_prob.dtype, self.log_prob.dtype],
            [self.log_prob.shape, self.log_prob.shape, [int(self.log_prob.shape[1])]],
        )[0]
        return dx, None

NLLLossACL._acl_fast_emit = staticmethod(nll_loss_acl_infer)
CrossEntropyNLLACL._acl_fast_emit = staticmethod(cross_entropy_nll_acl_infer)
