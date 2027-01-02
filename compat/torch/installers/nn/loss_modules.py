"""Stable loss and pixel-rearrangement layer implementations."""
import jittor as jt
from jittor import Module
from jittor.nn.functional.loss import _legacy_reduction
from ...context import get_install_context


class _FunctionalLoss(Module):
    def __init__(self, *, reduction="mean", size_average=None, reduce=None, **options):
        super().__init__()
        self.reduction = _legacy_reduction(reduction, size_average, reduce)
        self._option_names = tuple(options)
        for key, value in options.items():
            setattr(self, key, value)

    def execute(self, *inputs):
        functions = get_install_context(jt).state["nn_functional_native"]["loss_functions"]
        options = {key: getattr(self, key) for key in self._option_names}
        return functions[self.functional_name](*inputs, reduction=self.reduction, **options)


class BCEWithLogitsLoss(jt.nn.BCEWithLogitsLoss):
    def __init__(self, weight=None, size_average=None, reduce=None,
                 reduction="mean", pos_weight=None):
        super().__init__(weight=weight, pos_weight=pos_weight, size_average=size_average,
                         reduce=reduce, reduction=reduction)


class CrossEntropyLoss(Module):
    def __init__(self, weight=None, size_average=None, ignore_index=-100,
                 reduce=None, reduction="mean", label_smoothing=0.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        if size_average is not None or reduce is not None:
            from .extra_api import _Reduction
            reduction = _Reduction.legacy_get_string(size_average, reduce)
        self.reduction = reduction

    def execute(self, input, target):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.cross_entropy(
            input, target, weight=self.weight, ignore_index=self.ignore_index,
            reduction=self.reduction, label_smoothing=self.label_smoothing,
        )


class CTCLoss(Module):
    def __init__(self, blank=0, reduction="mean", zero_infinity=False):
        super().__init__()
        self.blank = blank
        self.reduction = reduction
        self.zero_infinity = zero_infinity

    def execute(self, log_probs, targets, input_lengths, target_lengths):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.ctc_loss(
            log_probs, targets, input_lengths, target_lengths,
            blank=self.blank, reduction=self.reduction, zero_infinity=self.zero_infinity,
        )


class HuberLoss(_FunctionalLoss):
    functional_name = "huber_loss"

    def __init__(self, reduction="mean", delta=1.0):
        super().__init__(reduction=reduction, delta=delta)


class SmoothL1Loss(_FunctionalLoss):
    functional_name = "smooth_l1_loss"

    def __init__(self, size_average=None, reduce=None, reduction="mean", beta=1.0):
        super().__init__(size_average=size_average, reduce=reduce, reduction=reduction, beta=beta)


class MarginRankingLoss(_FunctionalLoss):
    functional_name = "margin_ranking_loss"

    def __init__(self, margin=0.0, size_average=None, reduce=None, reduction="mean"):
        super().__init__(margin=margin, size_average=size_average, reduce=reduce, reduction=reduction)


class CosineEmbeddingLoss(MarginRankingLoss):
    functional_name = "cosine_embedding_loss"


class GaussianNLLLoss(_FunctionalLoss):
    functional_name = "gaussian_nll_loss"

    def __init__(self, *, full=False, eps=1e-6, reduction="mean"):
        super().__init__(full=full, eps=eps, reduction=reduction)


class NLLLoss(Module):
    functional_name = "nll_loss"

    def __init__(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
        super().__init__()
        self.register_buffer("weight", weight)
        self.ignore_index = ignore_index
        self.reduction = _legacy_reduction(reduction, size_average, reduce)

    def execute(self, input, target):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.nll_loss(input, target, weight=self.weight,
                                   ignore_index=self.ignore_index, reduction=self.reduction)


class PoissonNLLLoss(_FunctionalLoss):
    functional_name = "poisson_nll_loss"

    def __init__(self, log_input=True, full=False, size_average=None,
                 eps=1e-8, reduce=None, reduction="mean"):
        super().__init__(log_input=log_input, full=full, eps=eps,
                         size_average=size_average, reduce=reduce, reduction=reduction)


class PixelShuffle(Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def execute(self, value):
        return get_install_context(jt).target_namespace.nn.functional.pixel_shuffle(value, self.upscale_factor)


class PixelUnshuffle(Module):
    def __init__(self, downscale_factor):
        super().__init__()
        self.downscale_factor = downscale_factor

    def execute(self, value):
        return get_install_context(jt).target_namespace.nn.functional.pixel_unshuffle(value, self.downscale_factor)


class UpsamplingNearest2d(Module):
    def __init__(self, size=None, scale_factor=None):
        super().__init__()
        if size is not None and scale_factor is not None:
            raise ValueError("only one of size or scale_factor should be defined")
        self.size = size
        self.scale_factor = scale_factor

    def execute(self, value):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.interpolate(value, size=self.size, scale_factor=self.scale_factor, mode="nearest")


class UpsamplingBilinear2d(Module):
    def __init__(self, size=None, scale_factor=None):
        super().__init__()
        if size is not None and scale_factor is not None:
            raise ValueError("only one of size or scale_factor should be defined")
        self.size = size
        self.scale_factor = scale_factor

    def execute(self, value):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.interpolate(value, size=self.size, scale_factor=self.scale_factor,
                                      mode="bilinear", align_corners=True)


class MultiLabelMarginLoss(_FunctionalLoss):
    functional_name = "multilabel_margin_loss"

    def __init__(self, size_average=None, reduce=None, reduction="mean"):
        super().__init__(size_average=size_average, reduce=reduce, reduction=reduction)


LOSS_CLASSES = (HuberLoss, SmoothL1Loss, MarginRankingLoss, CosineEmbeddingLoss,
                GaussianNLLLoss, NLLLoss, PoissonNLLLoss, MultiLabelMarginLoss)
