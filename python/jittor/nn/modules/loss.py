"""Stateful loss modules exposed through :mod:`jittor.nn`."""

import jittor as jt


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
    def __init__(self, reduction="mean"):
        self.reduction = reduction

    def execute(self, output, target):
        return jt.nn.mse_loss(output, target, self.reduction)


class BCELoss(jt.Module):
    def __init__(self, weight=None, size_average=None, reduce=None, reduction="mean"):
        self.weight = weight
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def execute(self, output, target):
        return jt.nn.binary_cross_entropy(
            output,
            target,
            weight=self.weight,
            size_average=self.size_average,
            reduce=self.reduce,
            reduction=self.reduction,
        )


class L1Loss(jt.Module):
    def __init__(self, size_average=None, reduce=None, reduction="mean"):
        if size_average is not None or reduce is not None:
            if reduce is False:
                reduction = "none"
            elif size_average is False:
                reduction = "sum"
            else:
                reduction = "mean"
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def execute(self, output, target):
        return jt.nn.l1_loss(output, target, reduction=self.reduction)


class BCEWithLogitsLoss(jt.Module):
    def __init__(
        self,
        weight=None,
        pos_weight=None,
        size_average=True,
        reduction=None,
    ):
        self.pos_weight = pos_weight
        self.weight = weight
        self.size_average = size_average
        self.reduction = reduction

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
    def __init__(self, reduction: str = "mean", log_target: bool = False):
        self.reduction = reduction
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
