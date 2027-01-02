"""Stateful normalization modules."""

import jittor as jt
from jittor import Module, init

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ..functional.normalization import (
    _BATCH_NORM_DIMS,
    _batch_norm_eval,
    _batch_norm_train,
    _cast_half_output,
    _check_batch_norm_input,
    _unbiased,
    _update_running_stat,
)
from ... import _arg_policy


def _constant_parameter(shape, dtype, value):
    """A constant-initialised parameter that owns its storage.

    ``init.constant`` returns ``jt.array(value).unary(dtype).broadcast(shape)``
    -- an expression with no buffer of its own. That is the right answer for a
    temporary, but a parameter is read by every forward pass, and a consumer
    that needs real memory (any of the fused normalisation kernels, on any
    accelerator) cannot use the broadcast: it materialises the constant again,
    from scratch, on every call. On the ACL backend a 512-element LayerNorm
    weight cost a 12.8 us device launch per parameter per forward -- 16
    launches and 0.2 ms per step of a four-block transformer, to copy 8 KB that
    never changes. ``contiguous()`` is still lazy, so the buffer is filled once,
    on first use, and then reused.
    """
    return init.constant(shape, dtype, value).contiguous()


class BatchNorm(Module):
    _sync = False

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        is_train=True,
        sync=True,
        track_running_stats=True,
        device=None,
        dtype=None,
    ):
        self.sync = sync
        self.num_features = num_features
        self.is_train = is_train
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else "float32"
        self.weight = _constant_parameter((num_features,), init_dtype, 1.0) if affine else None
        self.bias = _constant_parameter((num_features,), init_dtype, 0.0) if affine else None
        if not track_running_stats:
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                self.register_buffer(name, None)
            return
        # register_buffer, not a tagged assignment. Tagging the Var
        # (`object.__setattr__(buf, "is_buffer", True)`) records the classification
        # on the OBJECT, and the object does not survive being replaced: after
        # `bn.running_mean = jt.zeros(n)` -- which is how a checkpoint load, a dtype
        # cast or a hand-written reset writes it -- the new Var carries no tag and
        # running_mean became a trainable parameter, so the optimizer's weight decay
        # started dragging the running statistics towards zero. register_buffer
        # records the NAME on the module, which no reassignment can lose. That name
        # set is exactly the mechanism this bypassed.
        self.register_buffer(
            "running_mean", _constant_parameter((num_features,), init_dtype, 0.0).stop_grad()
        )
        self.register_buffer(
            "running_var", _constant_parameter((num_features,), init_dtype, 1.0).stop_grad()
        )
        # Keep num_batches_tracked non-persistent for exponential moving average
        # to preserve legacy Jittor checkpoints, but persist it when momentum is
        # None because cumulative moving average depends on the batch count.
        self.register_buffer(
            "num_batches_tracked",
            _constant_parameter((1,), "int32", 0.0).stop_grad(),
            persistent=momentum is None,
        )

    def execute(self, x):
        # Parameters and buffers live here; the arithmetic lives in
        # nn.functional.normalization, which nn.functional.batch_norm also
        # calls. This used to be a second transcription, and its two training
        # branches did not even agree with each other: with distributed sync the statistics
        # came from E[x^2]-E[x]^2 and the output was a scale-shift of raw x
        # differentiated by composite autodiff, without sync they came from the
        # two-pass formula and went through the stable closed-form backward.
        # Whether the job was distributed decided the numbers and the gradient.
        channels = self.num_features
        if channels == 0:
            # A lazy module loaded from a checkpoint can have an inferred
            # channel count only in its parameters or running statistics.
            reference = self.weight if self.weight is not None else self.running_mean
            channels = reference.shape[0] if reference is not None else None
        torch_bn = getattr(type(self), "_torch_batch_norm", False)
        if torch_bn:
            ranks = getattr(type(self), "_expected_input_ranks", None)
            if ranks is not None and x.ndim not in ranks:
                expected = " or ".join(f"{rank}D" for rank in ranks)
                raise ValueError(f"expected {expected} input (got {x.ndim}D input)")
            instance_sync = vars(self).get("sync", self._sync)
            sync = False
            if self._sync:
                if x.ndim < 2:
                    raise ValueError(f"expected at least 2D input (got {x.ndim}D input)")
                if x.shape[1] == 0:
                    raise ValueError("SyncBatchNorm number of input channels should be non-zero")
                if self.is_train:
                    from jittor import distributed as dist
                    sync = instance_sync and dist.is_initialized() and dist.get_world_size(
                        getattr(self, "process_group", None)) > 1
            elif instance_sync and self.is_train:
                from jittor import distributed as dist
                sync = dist.is_initialized() and dist.get_world_size(
                    getattr(self, "process_group", None)) > 1
            # Torch counts the batch before functional validation, even on error.
            # Defer the counter bump across the valid training path so the fused
            # CUDA statistics kernel can update it together with running_mean/var.
            count_batch = (
                self.is_train and self.track_running_stats
                and self.num_batches_tracked is not None
            )
            batch_stats = self.is_train or (self.running_mean is None and self.running_var is None)
            if not batch_stats:
                if self.running_mean is None:
                    raise RuntimeError("running_mean must be defined in evaluation mode")
                if self.running_var is None:
                    raise RuntimeError("running_var must be defined in evaluation mode")
            # Synchronized statistics cover all ranks, so a local singleton is valid.
            shape = x.shape
            if batch_stats and not sync and shape[0] == 1 and all(size == 1 for size in shape[2:]):
                if count_batch:
                    self.num_batches_tracked.update(self.num_batches_tracked + 1)
                raise ValueError(
                    "Expected more than 1 value per channel when training, "
                    f"got input size torch.Size({list(shape)})"
                )
            if x.numel() == 0:
                if count_batch:
                    self.num_batches_tracked.update(self.num_batches_tracked + 1)
                empty = None
                for parameter in (self.weight, self.bias):
                    if parameter is not None:
                        term = parameter.sum() * 0
                        empty = term if empty is None else empty + term
                return x.clone() if empty is None else x + empty.cast(x.dtype)
            if channels is not None and shape[1] != channels:
                if count_batch:
                    self.num_batches_tracked.update(self.num_batches_tracked + 1)
                for name in ("running_mean", "running_var", "weight", "bias"):
                    if getattr(self, name) is not None:
                        raise RuntimeError(f"{name} should contain {shape[1]} elements not {channels}")
        else:
            count_batch = False
            _check_batch_norm_input(x, channels, type(self).__name__)
            batch_stats = (self.is_train or not self.track_running_stats
                           or self.running_mean is None or self.running_var is None)
        ndim = x.ndim
        dims = _BATCH_NORM_DIMS[ndim] if ndim < len(_BATCH_NORM_DIMS) else (0, *range(2, ndim))
        if not batch_stats:
            return _batch_norm_eval(
                x, dims, self.running_mean, self.running_var, self.weight, self.bias, self.eps
            )
        if not torch_bn:
            from jittor import distributed as dist
            sync = vars(self).get("sync", self._sync) and dist.is_initialized()
        weight = self.weight if self.weight is not None else 1.0
        bias = self.bias if self.bias is not None else 0.0
        total_count = None
        stats_updated = False
        if sync:
            from ..functional.normalization import (
                _affine,
                _batch_statistics_with_count,
                _bn_normalize,
            )
            x_stats = x.float32() if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16") else x
            xmean, xvar, total_count = _batch_statistics_with_count(
                x_stats, dims, True, process_group=getattr(self, "process_group", None)
            )
            xhat = _bn_normalize(x_stats, xmean, xvar, dims, self.eps)
            norm_x = _cast_half_output(_affine(xhat, weight, bias, x.shape[1], x.ndim), x)
        else:
            running_stats = (
                (self.running_mean, self.running_var, self.momentum, self.num_batches_tracked)
                if (self.is_train and self.track_running_stats) else None
            )
            norm_x, xmean, xvar, stats_updated = _batch_norm_train(
                x, dims, weight, bias, self.eps, sync=False,
                running_stats=running_stats,
                return_updated=True,
            )
        if self.is_train and self.track_running_stats and not stats_updated:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.update(self.num_batches_tracked + 1)
            if self.momentum is None:
                exp_avg_factor = (
                    1.0 / self.num_batches_tracked.float32()
                    if self.num_batches_tracked is not None
                    else 1.0
                )
            else:
                exp_avg_factor = self.momentum
            if self.running_mean is not None:
                _update_running_stat(self.running_mean, xmean, exp_avg_factor)
            if self.running_var is not None:
                _update_running_stat(
                    self.running_var,
                    _unbiased(xvar, x, dims, total_count=total_count),
                    exp_avg_factor,
                )
        return norm_x


BatchNorm1d = BatchNorm
BatchNorm2d = BatchNorm
BatchNorm3d = BatchNorm


class InstanceNorm(Module):
    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        is_train=True,
        sync=True,
    ):
        # This module has no running statistics: it normalises every sample with
        # its own spatial statistics in both train and eval mode. That makes
        # three of its parameters inert rather than merely unused.
        if momentum != 0.1:
            _arg_policy.ignored(
                "jittor.nn.InstanceNorm",
                "momentum",
                momentum,
                "momentum only ever weights a running-statistics update, and "
                "this module tracks no running statistics",
            )
        if not is_train:
            _arg_policy.ignored(
                "jittor.nn.InstanceNorm",
                "is_train",
                is_train,
                "with no running statistics there is no eval-mode behaviour to "
                "switch to, so both modes normalise with per-sample statistics",
            )
        if not sync:
            _arg_policy.ignored(
                "jittor.nn.InstanceNorm",
                "sync",
                sync,
                "the statistics are per sample and never cross rank "
                "boundaries, so there is nothing for this flag to turn off",
            )
        self.sync = sync
        self.num_features = num_features
        self.is_train = is_train
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = _constant_parameter((num_features,), "float32", 1.0) if affine else 1.0
        self.bias = _constant_parameter((num_features,), "float32", 0.0) if affine else 0.0

    _spatial_dims = None

    def execute(self, x):
        if self._spatial_dims is not None and x.ndim == self._spatial_dims + 1:
            return jt.nn.instance_norm(
                x.unsqueeze(0), weight=self.weight, bias=self.bias, eps=self.eps
            ).squeeze(0)
        return jt.nn.instance_norm(x, weight=self.weight, bias=self.bias, eps=self.eps)


class InstanceNorm1d(InstanceNorm):
    _spatial_dims = 1


class InstanceNorm2d(InstanceNorm):
    _spatial_dims = 2


class InstanceNorm3d(InstanceNorm):
    _spatial_dims = 3


class LayerNorm(Module):
    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else "float32"
        self.weight = (
            _constant_parameter(normalized_shape, init_dtype, 1.0) if elementwise_affine else None
        )
        self.bias = (
            _constant_parameter(normalized_shape, init_dtype, 0.0)
            if elementwise_affine and bias
            else None
        )

    def execute(self, x):
        # fp32_guard lives on the functional; applying it here too would cast
        # twice.
        return jt.nn.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, self.eps, self.elementwise_affine
        )

    def reset_parameters(self):
        with jt.no_grad():
            if isinstance(self.weight, jt.Var):
                self.weight.update(jt.ones_like(self.weight))
            if isinstance(self.bias, jt.Var):
                self.bias.update(jt.zeros_like(self.bias))


LayerNorm1d = LayerNorm
LayerNorm2d = LayerNorm
LayerNorm3d = LayerNorm


class GroupNorm(Module):
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True, is_train=True):
        if num_groups == 0:
            raise ZeroDivisionError("integer modulo by zero")
        if num_groups < 0:
            raise ValueError("num_groups must be greater than 0")
        if num_channels % num_groups != 0:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = _constant_parameter((num_channels,), "float32", 1.0) if affine else None
        self.bias = _constant_parameter((num_channels,), "float32", 0.0) if affine else None

    def execute(self, x):
        if x.shape[1] != self.num_channels:
            raise ValueError(
                "GroupNorm: expected %s channels (num_channels), but got %s; "
                "input shape %s" % (self.num_channels, x.shape[1], tuple(x.shape))
            )
        return jt.nn.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
