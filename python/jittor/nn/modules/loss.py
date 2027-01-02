"""Stateful loss modules exposed through :mod:`jittor.nn`."""

import jittor as jt
from ..functional.loss import _legacy_reduction


def _validate_buffer_tensor(name, value):
    if value is not None and not isinstance(value, jt.Var):
        raise TypeError(
            f"cannot assign '{type(value).__name__}' object to buffer '{name}' "
            "(torch Tensor or None required)"
        )


class CrossEntropyLoss(jt.Module):
    def __init__(self, weight=None, ignore_index=-100, reduction="mean"):
        self.weight = weight
        self.ignore_index = ignore_index
        self.reduction = reduction

    def execute(self, output, target):
        return jt.nn.cross_entropy_loss(
            output,
            target,
            self.weight,
            self.ignore_index,
            reduction=self.reduction,
        )


class MSELoss(jt.Module):
    def __init__(self, size_average=None, reduce=None, reduction="mean"):
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = _legacy_reduction(reduction, size_average, reduce)

    def execute(self, output, target):
        return jt.nn.mse_loss(output, target, self.reduction)


class BCELoss(jt.Module):
    def __init__(self, weight=None, size_average=None, reduce=None, reduction="mean"):
        _validate_buffer_tensor("weight", weight)
        self.register_buffer("weight", weight)
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = _legacy_reduction(reduction, size_average, reduce)

    def execute(self, output, target):
        return jt.nn.binary_cross_entropy(
            output,
            target,
            weight=self.weight,
            reduction=self.reduction,
        )


class L1Loss(jt.Module):
    def __init__(self, size_average=None, reduce=None, reduction="mean"):
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = _legacy_reduction(reduction, size_average, reduce)

    def execute(self, output, target):
        return jt.nn.l1_loss(output, target, reduction=self.reduction)


class BCEWithLogitsLoss(jt.Module):
    def __init__(
        self,
        weight=None,
        pos_weight=None,
        size_average=None,
        reduction="mean",
        *,
        reduce=None,
    ):
        _validate_buffer_tensor("weight", weight)
        _validate_buffer_tensor("pos_weight", pos_weight)
        self.register_buffer("weight", weight)
        self.register_buffer("pos_weight", pos_weight)
        self.size_average = size_average
        self.reduction = _legacy_reduction(reduction, size_average, reduce)

    def execute(self, output, target):
        return jt.nn.binary_cross_entropy_with_logits(
            output,
            target,
            self.weight,
            self.pos_weight,
            self.size_average,
            self.reduction,
        )


class KLDivLoss(jt.Module):
    def __init__(
        self,
        size_average=None,
        reduce=None,
        reduction: str = "mean",
        log_target: bool = False,
    ):
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = _legacy_reduction(reduction, size_average, reduce)
        self.log_target = log_target

    def execute(self, input: jt.Var, target: jt.Var) -> jt.Var:
        from ..functional.loss import kl_div

        return kl_div(input, target, reduction=self.reduction, log_target=self.log_target)


__all__ = [
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "KLDivLoss",
    "L1Loss",
    "MSELoss",
]
