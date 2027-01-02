"""Functional normalization implementations exposed through :mod:`jittor.nn`."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from functools import lru_cache, wraps
import math

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad
from jittor._core.hooks import _backward_grad_mode

from ... import _arg_policy
from ._layout import channels_last_source
from .activation import offer_activation
from ._amp import prefers_half as _amp_prefers_half
from ..backends import hooks as _backend_hooks
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import dispatch_context, select_kernel as _select_kernel
from jittor._runtime.amp_context import torch_autocast_active_for
from jittor.backends.cuda.kernels.nn.batch_norm_training_cuda import (
    _batch_norm_cuda,
    _batch_norm_cuda_statistics,
    _batch_norm_eval_cuda,
    _supports_batch_norm_eval,
    _supports_batch_norm_training,
)
from jittor.backends.cuda.kernels.nn.group_norm_cuda import _group_norm_cuda, _offer_group_norm_silu
from jittor.backends.cuda.kernels.nn.layer_norm_cuda import _layer_norm_no_grad_cuda
from jittor.backends.cuda.kernels.nn.layer_norm_training_cuda import _layer_norm_cuda

_ORIG_LN_CUDA = _layer_norm_cuda
_ORIG_LN_NO_GRAD_CUDA_WRAPPER = _layer_norm_no_grad_cuda
_ORIG_LN_NO_GRAD_CUDA = getattr(_layer_norm_no_grad_cuda, "__wrapped__", _layer_norm_no_grad_cuda)
_ORIG_GN_CUDA_WRAPPER = _group_norm_cuda
_ORIG_GN_CUDA = getattr(_group_norm_cuda, "__wrapped__", _group_norm_cuda)
_ORIG_BN_CUDA_WRAPPER = _batch_norm_cuda
_ORIG_BN_CUDA = getattr(_batch_norm_cuda, "__wrapped__", _batch_norm_cuda)
_ORIG_BN_CUDA_STATS_WRAPPER = _batch_norm_cuda_statistics
_ORIG_BN_CUDA_STATS = getattr(
    _batch_norm_cuda_statistics, "__wrapped__", _batch_norm_cuda_statistics
)
_ORIG_BN_EVAL_CUDA = _batch_norm_eval_cuda
_ORIG_JT_CODE = jt.code
_BN_FLOAT32_DTYPES = frozenset(("float32",))
from jittor._runtime.dispatch import backend_op as _backend_op, registered_kernel as _registered_kernel
_BACKEND_GROUP_NORM = _backend_op("group_norm")
_BACKEND_LAYER_NORM = _backend_op("layer_norm")
_ORIG_BACKEND_HOOKS = _backend_hooks
_ORIG_DISPATCH_CONTEXT = dispatch_context
_ORIG_SELECT_KERNEL = _select_kernel


@lru_cache(maxsize=128)
def _bn_function_cls(dims, eps):
    # Normalize x with statistics supplied from OUTSIDE, so one body serves both
    # local statistics and statistics all-reduced across MPI ranks. The module
    # used to carry two: the sync branch scaled raw x by `weight/sqrt(var+eps)`
    # and let composite autodiff differentiate through it, the non-sync branch
    # called _ln_normalize -- different variance formula, different expression,
    # different backward. Whether MPI was initialised decided the numbers.
    #
    # The grads below are the closed form written per input. Chained through
    # `mean` and `var` they reproduce rstd*(g - mean(g) - xhat*mean(g*xhat))
    # exactly, and every intermediate stays O(1)-scaled -- no (var+eps)^-1.5
    # times raw x that has to catastrophically cancel. When the statistics were
    # all-reduced, the chain runs back through mpi_all_reduce, which is what
    # makes the cross-rank gradient right.
    class _BN(jt.Function):
        def _run_call(self, *inputs):
            # Keep replayable inputs for a differentiable second backward. The
            # saved forward statistics are intentionally detached by the CUDA
            # provider, so reconstructing from the input is required for the
            # Hessian path.
            self.saved = tuple(jt.ops.reshape(value, value.shape)
                               if isinstance(value, jt.Var) else value
                               for value in inputs)
            return super()._run_call(*inputs)

        def execute(self, x, mean, var):
            rstd = jt.rsqrt(var + eps).broadcast(x, dims)
            xhat = (x - mean.broadcast(x, dims)) * rstd
            self.xhat = xhat
            self.rstd = rstd
            return xhat

        def grad(self, g):
            if not _backward_grad_mode.get():
                xhat, rstd = self.xhat, self.rstd
            else:
                x, mean, var = self.saved
                rstd = jt.rsqrt(var + eps).broadcast(x, dims)
                xhat = (x - mean.broadcast(x, dims)) * rstd
            return (
                g * rstd,                                   # d/dx
                -(g * rstd).sum(dims),                      # d/dmean
                -0.5 * (g * xhat * rstd * rstd).sum(dims),  # d/dvar
            )
    return _BN


def _bn_normalize(x, mean, var, dims, eps):
    cls = _bn_function_cls(tuple(dims), float(eps))
    return cls.apply(x, mean, var)


def _batch_statistics_with_count(x, dims, sync, process_group=None):
    """Mean, variance, and total sample count over ``dims``, optionally synced."""
    if not sync:
        xmean = jt.mean(x, dims=dims)
        deviation = x - xmean.broadcast(x, dims)
        xvar = jt.mean(deviation * deviation, dims=dims)
        count = 1
        for dim in dims:
            count *= int(x.shape[dim])
        return xmean, xvar, count
    from jittor import distributed as dist
    local_count = 1
    for dim in dims:
        local_count *= int(x.shape[dim])
    local_sum = jt.sum(x, dims=dims)
    global_sum = dist.all_reduce(local_sum, op="sum", group=process_group)
    if global_sum is None:
        global_sum = local_sum
    # Match device/dtype of local_sum for count reduction.
    ctx = dispatch_context(local_sum)
    cur = dispatch_context()
    if ctx.backend == "cpu" and cur.backend != "cpu":
        with jt.flag_scope(use_cuda=0):
            count_val = jt.full((1,), float(local_count), dtype=local_sum.dtype).cpu()
    else:
        count_val = jt.full((1,), float(local_count), dtype=local_sum.dtype)
        if ctx.backend == "cpu":
            count_val = count_val.cpu()
        elif ctx.device_id >= 0 and getattr(count_val, "device_id", -1) != ctx.device_id:
            count_val = count_val.to_device(ctx.device_id)
    count_val = count_val.stop_grad()
    global_count = dist.all_reduce(count_val, op="sum", group=process_group)
    if global_count is None:
        global_count = count_val
    denom = global_count.maximum(1.0)
    xmean = global_sum / denom
    deviation = x - xmean.broadcast(x, dims)
    local_sq = jt.sum(deviation * deviation, dims=dims)
    global_sq = dist.all_reduce(local_sq, op="sum", group=process_group)
    if global_sq is None:
        global_sq = local_sq
    xvar = global_sq / denom
    return xmean, xvar, global_count


def _batch_statistics(x, dims, sync, process_group=None):
    """Mean and variance over ``dims``, optionally reduced across ranks."""
    xmean, xvar, _ = _batch_statistics_with_count(
        x, dims, sync, process_group=process_group)
    return xmean, xvar


def _check_batch_norm_input(x, num_features, name):
    """Name the channel mismatch before the per-channel reshape trips on it.

    Left to ``_affine`` it surfaced as "shape [1,4,1,1,] is invalid for input
    of shape [3,]", a reshape the caller never wrote.
    """
    if x.ndim < 2:
        raise jt.JittorShapeError(
            "%s expected an input of at least 2 dims (N, C, ...), but got a "
            "%d-D input of shape %s." % (name, x.ndim, list(x.shape)))
    if num_features is not None and x.shape[1] != num_features:
        raise jt.JittorShapeError(
            "%s expected input with %d channels (num_features), but got %d "
            "channels; input shape %s." % (name, num_features, x.shape[1],
                                           list(x.shape)))


def _affine(xhat, weight, bias, num_features, ndim):
    """Per-channel scale and shift, skipped entirely when it is the identity."""
    weight_is_var = isinstance(weight, jt.Var)
    bias_is_var = isinstance(bias, jt.Var)
    if not weight_is_var and not bias_is_var:
        if weight == 1 and bias == 0:
            return xhat
        return xhat * weight + bias
    shape = [1, num_features] + [1] * (ndim - 2)
    if weight_is_var:
        weight = weight.reshape(shape)
    if bias_is_var:
        bias = bias.reshape(shape)
    return xhat * weight + bias


def _cast_half_output(out, x):
    """Preserve float16/bfloat16 activation dtype after FP32 normalization."""
    dtype = x.dtype
    if out.dtype != dtype and _jittor_dtype_name(dtype) in ("float16", "bfloat16"):
        return out.cast(dtype)
    return out


def _update_running_stat(buf, target, momentum):
    updated = buf + (target.reshape((-1,)) - buf) * momentum
    if updated.dtype != buf.dtype:
        updated = updated.cast(buf.dtype)
    buf.update(updated)


@lru_cache(maxsize=1)
def _bn_train_cuda_default_fastpath(generation):
    # True iff the CUDA training BN dispatch table has only the stock built-in
    # kernels and no wildcard or statistics override that could intercept.
    with _dispatch._lock:
        if (_dispatch._kernels.get(("nn.batch_norm.training.statistics", "cuda"))
                or _dispatch._kernels.get(("nn.batch_norm.training.statistics", "*"))):
            return False
        if (_dispatch._kernels.get(("nn.batch_norm.training", "*"))
                or _dispatch._kernels.get(("nn.batch_norm.training_statistics", "*"))):
            return False
        train_entries = _dispatch._kernels.get(("nn.batch_norm.training", "cuda"), ())
        stats_entries = _dispatch._kernels.get(("nn.batch_norm.training_statistics", "cuda"), ())
        return (
            len(train_entries) == 1
            and train_entries[0].implementation is _ORIG_BN_CUDA
            and train_entries[0].supports is _supports_batch_norm_training
            and train_entries[0].dtypes == _BN_FLOAT32_DTYPES
            and train_entries[0].runtime_modes is None
            and len(stats_entries) == 1
            and stats_entries[0].implementation is _ORIG_BN_CUDA_STATS
            and stats_entries[0].supports is _supports_batch_norm_training
            and stats_entries[0].dtypes == _BN_FLOAT32_DTYPES
            and stats_entries[0].runtime_modes is None
        )


def _batch_norm_train(x, dims, weight, bias, eps, sync=False, process_group=None,
                      running_stats=None, return_updated=False):
    """Training-mode batch norm. Returns ``(y, mean, var)`` (or
    ``(y, mean, var, stats_updated)`` when ``return_updated=True``).

    The single body behind ``nn.BatchNorm.execute`` and
    ``nn.functional.batch_norm(training=True)``; the caller decides what to do
    with the statistics (the module updates its running buffers, the functional
    updates the buffers it was handed).
    """
    amp_reg = jt.flags.amp_reg
    if (not sync
            and not amp_reg
            and _backend_hooks is _ORIG_BACKEND_HOOKS
            and "batch_norm_cuda" not in _backend_hooks.__dict__
            and _batch_norm_cuda is _ORIG_BN_CUDA_WRAPPER
            and _batch_norm_cuda_statistics is _ORIG_BN_CUDA_STATS_WRAPPER
            and _dispatch.select_kernel is _ORIG_SELECT_KERNEL
            and _select_kernel is _ORIG_SELECT_KERNEL
            and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
            and isinstance(x, jt.Var)
            and isinstance(weight, jt.Var)
            and isinstance(bias, jt.Var)
            and _bn_train_cuda_default_fastpath(_dispatch.generation)):
        xb = x.placement_backend
        if (xb == 1 and weight.placement_backend == 1 and bias.placement_backend == 1
                and x.device_id == weight.device_id == bias.device_id
                and not x._is_meta and not weight._is_meta and not bias._is_meta):
            is_cuda = True
        elif (xb < 0 and weight.placement_backend < 0 and bias.placement_backend < 0
                and not x._is_meta and not weight._is_meta and not bias._is_meta):
            is_cuda = jt.core.dispatch_context((x, weight, bias))[0] == "cuda"
        else:
            is_cuda = False
        if is_cuda:
            xdt = x.dtype
            if (_jittor_dtype_name(xdt) == "float32"
                    and (weight.dtype is xdt or _jittor_dtype_name(weight.dtype) == "float32")
                    and (bias.dtype is xdt or _jittor_dtype_name(bias.dtype) == "float32")
                    and _supports_batch_norm_training(x, weight, bias, eps)):
                fast = _ORIG_BN_CUDA_STATS(
                    x, weight, bias, eps,
                    running_stats=running_stats,
                    return_updated=return_updated,
                )
                if fast is not None:
                    return fast
    if not sync:
        statistics_provider = _select_kernel("nn.batch_norm.training.statistics", x, weight, bias, eps)
        if statistics_provider is not None:
            fast = statistics_provider(x, weight, bias, eps)
            if fast is not None:
                return (*fast, False) if return_updated else fast
    if amp_reg and _amp_prefers_half() and torch_autocast_active_for(x):
        input_dtype = _jittor_dtype_name(x.dtype)
        if input_dtype in ("float32", "float16", "bfloat16"):
            # BatchNorm's statistics and affine use FP32 opmath. Torch preserves
            # the activation dtype at the output, even inside autocast.
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                wide, mean, var, updated = _batch_norm_train(
                    x.float32(), dims, weight, bias, eps, sync,
                    running_stats=running_stats, return_updated=True,
                )
                out = wide if input_dtype == "float32" else wide.cast(input_dtype)
                return (out, mean, var, updated) if return_updated else (out, mean, var)
    if not sync:
        # Fused CUDA kernel for the local case. It computes its own statistics,
        # so it cannot serve the all-reduced ones; it is a backend accelerator
        # for this same function, pinned against it by
        # tests/nn/test_norm_unification.py. functional.batch_norm never
        # reached it before -- training=True went down the generic path only.
        #
        # It hands back the statistics it normalized with, for the running
        # buffers. Computing them here as well ran two more reductions over
        # the activation per layer, 6.7 ms of a ResNet-50 training step.
        # A kernel registered over ours keeps the old contract: the output
        # alone, with the statistics computed here.
        selected = None
        if _backend_hooks.batch_norm_cuda is not None:
            selected = _select_kernel("nn.batch_norm.training", x, weight, bias, eps)
        if selected is _batch_norm_cuda.__wrapped__:
            stats_selected = _select_kernel("nn.batch_norm.training_statistics", x, weight, bias, eps)
            if stats_selected is _batch_norm_cuda_statistics.__wrapped__:
                fast = stats_selected(
                    x, weight, bias, eps,
                    running_stats=running_stats,
                    return_updated=return_updated,
                )
            else:
                fast = _batch_norm_cuda_statistics(x, weight, bias, eps)
                if fast is not None and return_updated:
                    fast = (*fast, False)
            if fast is not None:
                return fast
        elif selected is not None:
            stats_fn = getattr(selected, "_statistics_kernel", None)
            if stats_fn is not None:
                fast = stats_fn(x, weight, bias, eps)
                if fast is not None:
                    return (*fast, False) if return_updated else fast
            else:
                y = selected(x, weight, bias, eps)
                if y is not None:
                    res = (y,) + _batch_statistics(x, dims, sync)
                    return (*res, False) if return_updated else res
    x_stats = x.float32() if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16") else x
    xmean, xvar = _batch_statistics(x_stats, dims, sync, process_group=process_group)
    xhat = _bn_normalize(x_stats, xmean, xvar, dims, eps)
    res = (_cast_half_output(_affine(xhat, weight, bias, x.shape[1], x.ndim), x), xmean, xvar)
    return (*res, False) if return_updated else res


@lru_cache(maxsize=1)
def _eval_requires_grad(generation):
    # The built-in predicate always declines no_grad. Check *all* entries,
    # including wildcard and other backend providers, once per registry change.
    with _dispatch._lock:
        return all(entry.supports is _supports_batch_norm_eval
                   for (op, _), entries in _dispatch._kernels.items()
                   if op == "nn.batch_norm.eval" for entry in entries)


def _batch_norm_eval(x, dims, running_mean, running_var, weight, bias, eps):
    """Eval-mode batch norm: normalize with the tracked statistics."""
    no_grad = jt.flags.no_grad
    # The read-only legacy hook proxies the same registry as the optional
    # kernel. Respect an explicit replacement and any custom selector/context.
    backend = (
        _backend_hooks.__dict__.get("batch_norm_eval_cuda")
        if _backend_hooks is _ORIG_BACKEND_HOOKS
        else getattr(_backend_hooks, "batch_norm_eval_cuda", None)
    )
    if (backend is not None or not no_grad
            or _batch_norm_eval_cuda is not _ORIG_BN_EVAL_CUDA
            or _dispatch.select_kernel is not _select_kernel
            or _dispatch.dispatch_context is not _ORIG_DISPATCH_CONTEXT
            or not _eval_requires_grad(_dispatch.generation)):
        fast = (backend or _batch_norm_eval_cuda)(
            x, weight, bias, running_mean, running_var, eps)
        if fast is not None:
            return fast
    scale, shift = _batch_norm_eval_coefficients(running_mean, running_var, weight, bias, eps)
    if no_grad:
        attrs = getattr(x, "__dict__", None)
        if attrs:
            depthwise = attrs.get("_jt_depthwise_affine")
            conv = attrs.get("_jt_conv_affine")
            if depthwise is not None or conv is not None:
                fused = _batch_norm_affine_offer(x, scale, shift, depthwise, conv)
                if fused is not None:
                    return fused
    return _cast_half_output(x * scale.broadcast(x, dims) + shift.broadcast(x, dims), x)


def _batch_norm_affine_offer(x, scale, shift, depthwise, conv):
    """Only convolution outputs need to check epilogue eligibility or build closures."""
    if (x.is_finished or jt.flags.amp_reg
            or not isinstance(scale, jt.Var) or not isinstance(shift, jt.Var)):
        return None
    channels = x.shape[1]
    if (scale.ndim != 1 or shift.ndim != 1
            or scale.shape[0] != channels or shift.shape[0] != channels):
        return None
    dtype, sd, bd = x.dtype, scale.dtype, shift.dtype
    if depthwise is not None and depthwise[0] == x.id and sd == dtype and bd == dtype:
        build = depthwise[1]
        fused = build(scale, shift)
        if fused is not None:
            scale_stamp, shift_stamp = scale._saved_storage_version(), shift._saved_storage_version()

            def activate(kind):
                if (kind == "silu" and jt.flags.no_grad and not jt.flags.amp_reg
                        and scale._saved_storage_version() == scale_stamp
                        and shift._saved_storage_version() == shift_stamp):
                    return build(scale, shift, silu=True)
                return None

            offer_activation(fused, activate)
            return fused
    if (conv is None or conv[0] != x.id
            or (sd != dtype and _jittor_dtype_name(sd) != "float32")
            or (bd != dtype and _jittor_dtype_name(bd) != "float32")):
        return None
    build_conv = conv[1]
    built = build_conv(scale=scale, shift=shift)
    if built is None:
        return None
    fused_view, fused_storage = built
    scale_stamp, shift_stamp = scale._saved_storage_version(), shift._saved_storage_version()

    def can_activate(kind):
        return (kind in ("relu", "silu", "gelu_tanh", "sigmoid")
                and jt.flags.no_grad and not jt.flags.amp_reg
                and scale._saved_storage_version() == scale_stamp
                and shift._saved_storage_version() == shift_stamp)

    def activate_conv(kind):
        if not can_activate(kind):
            return None
        res = build_conv(scale=scale, shift=shift, act=kind)
        return None if res is None else res[0]

    def activate_residual(kind, r, storage=False):
        if not can_activate(kind):
            return None
        r_nhwc = r if storage else channels_last_source(r)
        if r_nhwc is None:
            return None
        res = build_conv(scale=scale, shift=shift, residual=r_nhwc, act=kind)
        return None if res is None else res[0]

    offer_activation(fused_view, activate_conv, residual=activate_residual, storage=fused_storage)
    return fused_view


_EVAL_COEFFICIENTS = "_jittor_batch_norm_eval_coefficients"


def _eval_scalar_token(value):
    """Hashable/comparable token for non-Var scalar affine arguments."""
    if isinstance(value, (int, float)):
        return type(value), value
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return type(value), getattr(value, "dtype", None), value.item()
    return None


def _batch_norm_eval_coefficients(running_mean, running_var, weight, bias, eps):
    """Keep one scale/shift pair on the variance while its inputs are unchanged.

    A host cache stamp includes the Var id, storage identity and mutation
    counter. An empty stamp means external writes cannot be tracked. Keep
    the pair together in a 2-tuple so the pointer-only native reader defers
    to this versioned path instead of reusing stale in-place mutations or
    bypassing dynamically registered eval kernels.
    """
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    flags = jt.flags
    no_grad = flags.no_grad
    w_var = isinstance(weight, jt.Var)
    b_var = isinstance(bias, jt.Var)
    tracked = isinstance(running_var, jt.Var) and isinstance(running_mean, jt.Var)
    keep = (tracked and (no_grad or (
        (not w_var or weight.is_stop_grad()) and (not b_var or bias.is_stop_grad())
        and running_mean.is_stop_grad() and running_var.is_stop_grad())))
    attrs = getattr(running_var, "__dict__", None) if tracked else None
    if keep:
        m = running_mean._host_cache_version()
        v = running_var._host_cache_version()
        w = weight._host_cache_version() if w_var else _eval_scalar_token(weight)
        b = bias._host_cache_version() if b_var else _eval_scalar_token(bias)
        eps_f = float(eps)
        if _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT:
            backend, device_id = jt.core.dispatch_context(())
            if backend == "acl_legacy":
                backend = "acl"
        else:
            ctx = _dispatch.dispatch_context()
            backend = ctx.backend
            device_id = ctx.device_id
        amp_reg = flags.amp_reg
        if m and v and w and b:
            cached = attrs.get(_EVAL_COEFFICIENTS) if attrs is not None else None
            if cached is not None:
                key = cached[0]
                if (key[0] == m and key[1] == v
                        and key[2] is w_var and key[3] == w
                        and key[4] is b_var and key[5] == b
                        and key[6] == eps_f and key[7] == no_grad
                        and key[8] == amp_reg and key[9] == backend
                        and key[10] == device_id):
                    return cached[1]
        else:
            keep = False
    scale = weight / jt.sqrt(running_var + eps)
    pair = scale, bias - running_mean * scale
    if keep:
        key = (m, v, w_var, w, b_var, b, eps_f, no_grad, amp_reg, backend, device_id)
        setattr(running_var, _EVAL_COEFFICIENTS, (key, pair))
    elif attrs is not None:
        attrs.pop(_EVAL_COEFFICIENTS, None)
    return pair


def _unbiased(var, x, dims, world_size=1, total_count=None):
    """Bessel-corrected variance for the running buffer, as torch stores it."""
    if total_count is not None:
        if isinstance(total_count, jt.Var):
            safe_denom = (total_count - 1.0).maximum(1.0)
            factor = jt.ternary(total_count > 1.0, total_count / safe_denom, jt.ones_like(total_count))
            return var * factor
        return var * (total_count / (total_count - 1)) if total_count > 1 else var
    count = world_size
    for dim in dims:
        count *= x.shape[dim]
    return var * (count / (count - 1)) if count > 1 else var


_BATCH_NORM_DIMS = ((), (), (0,), (0, 2), (0, 2, 3), (0, 2, 3, 4))


def batch_norm(x, running_mean, running_var, weight=1, bias=0, training=False,
               momentum=0.1, eps=1e-05):
    """Batch normalization, ``torch.nn.functional.batch_norm``'s signature.

    Shares its body with :class:`jittor.nn.BatchNorm`; the module holds the
    parameters and the running buffers and nothing else. Before that the two
    were separate transcriptions and this one never reached the fused CUDA
    kernel in training mode.
    """
    shape = x.shape
    ndim = len(shape)
    if ndim < 2:
        raise jt.JittorShapeError(
            "batch_norm expected an input of at least 2 dims (N, C, ...), but got a "
            "%d-D input of shape %s." % (ndim, list(shape)))
    channels = int(shape[1])
    if training and int(x.numel() // channels) <= 1:
        raise ValueError(f"Expected more than 1 value per channel when training, got input size {tuple(shape)}")
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    _Var = jt.Var
    w_var = isinstance(weight, _Var)
    b_var = isinstance(bias, _Var)
    rm_var = isinstance(running_mean, _Var)
    rv_var = isinstance(running_var, _Var)
    w_shape = weight.shape if w_var else None
    if w_shape is not None and len(w_shape) == 1 and w_shape[0] != channels:
        raise RuntimeError(f"weight should contain {channels} elements not {w_shape[0]}")
    if b_var:
        b_shape = bias.shape
        if len(b_shape) == 1 and b_shape[0] != channels:
            raise RuntimeError(f"bias should contain {channels} elements not {b_shape[0]}")
    rm_shape = running_mean.shape if rm_var else None
    if rm_shape is not None and len(rm_shape) == 1 and rm_shape[0] != channels:
        raise RuntimeError(f"running_mean should contain {channels} elements not {rm_shape[0]}")
    if rv_var:
        rv_shape = running_var.shape
        if len(rv_shape) == 1 and rv_shape[0] != channels:
            raise RuntimeError(f"running_var should contain {channels} elements not {rv_shape[0]}")
    if rm_shape is not None and len(rm_shape) != 1 and rm_shape[0] != channels:
        _check_batch_norm_input(x, rm_shape[0], "batch_norm")
    elif rm_shape is None and w_shape is not None and len(w_shape) != 1 and w_shape[0] != channels:
        _check_batch_norm_input(x, w_shape[0], "batch_norm")
    dims = _BATCH_NORM_DIMS[ndim] if ndim < len(_BATCH_NORM_DIMS) else (0, *range(2, ndim))
    if training:
        tracking = rm_var and rv_var
        running_stats = (running_mean, running_var, momentum, None) if tracking else None
        norm_x, xmean, xvar, stats_updated = _batch_norm_train(
            x, dims, weight, bias, eps,
            running_stats=running_stats,
            return_updated=True,
        )
        if tracking and not stats_updated:
            _update_running_stat(running_mean, xmean, momentum)
            _update_running_stat(running_var, _unbiased(xvar, x, dims), momentum)
        return norm_x
    return _batch_norm_eval(x, dims, running_mean, running_var, weight, bias, eps)


def _instance_norm_can_use_group_norm(x, weight, bias, eps):
    if not isinstance(x, jt.Var) or getattr(x, "_is_meta", False) or x.ndim < 3:
        return False
    if any(int(d) <= 0 for d in x.shape):
        return False
    xdt = _jittor_dtype_name(x.dtype)
    if xdt not in ("float32", "float16", "bfloat16"):
        return False
    try:
        eps_f = float(eps)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return False
    channels = int(x.shape[1])
    for param in (weight, bias):
        if isinstance(param, jt.Var):
            if getattr(param, "_is_meta", False):
                return False
            if param.ndim != 1 or int(param.shape[0]) != channels:
                return False
            if _jittor_dtype_name(param.dtype) != xdt:
                return False
    return True


def instance_norm(x,
    running_mean = None,
    running_var = None,
    weight = 1,
    bias = 0,
    momentum = 0.1,
    eps = 1e-5):
    ''' Per-sample normalisation over the spatial dims, like ``torch.nn.functional.instance_norm``.

    ``running_mean``/``running_var``/``momentum`` describe running-statistics
    tracking, which this implementation does not have; see ``jittor._arg_policy``
    and ``tests/ops/test_ignored_arguments.py``.
    '''
    if momentum != 0.1:
        # In torch momentum only ever feeds the running-stat update. There is no
        # such update here, so no value of it can change anything -- and the
        # caller who bothered to pass one is asking for tracking.
        _arg_policy.ignored(
            "jittor.nn.instance_norm", "momentum", momentum,
            "momentum only ever weights a running-statistics update, and no "
            "running statistics are tracked, so every value behaves like the "
            "default")
    if running_mean is not None or running_var is not None:
        # torch updates these from the batch and, once tracking is on, uses them
        # instead of the per-sample statistics in eval mode. Accepting them and
        # normalising per-sample anyway returns different numbers than asked for.
        _arg_policy.unsupported(
            "jittor.nn.instance_norm", "running_mean/running_var",
            "not None",
            "the running statistics are neither updated nor used, so the buffers "
            "stay at their initial values and eval-mode normalisation silently "
            "uses per-sample statistics instead of the tracked ones")
    if x.ndim < 3:
        raise ValueError(f"Expected more than 1 spatial element when training, got input size {tuple(x.shape)}")
    if _instance_norm_can_use_group_norm(x, weight, bias, eps):
        return group_norm(x, int(x.shape[1]), weight, bias, eps)
    dims = list(range(2,x.ndim))
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    if getattr(x, "_is_meta", False):
        with jt.flag_scope(use_cuda=0):
            xhat = _ln_normalize(x, dims, eps)
            return _restore_half_dtype(_affine(xhat, weight, bias, x.shape[1], x.ndim), x)
    xhat = _ln_normalize(x, dims, eps)   # stable custom backward, see _ln_normalize
    return _restore_half_dtype(_affine(xhat, weight, bias, x.shape[1], x.ndim), x)


def _ln_statistics(x, dims, eps):
    mean = jt.mean(x, dims=dims, keepdims=1)
    deviation = x - mean
    var = jt.mean(deviation * deviation, dims=dims, keepdims=1)
    rstd = jt.rsqrt(var + eps)
    return mean, rstd, deviation * rstd


_LN_NODE_META = {}


@lru_cache(maxsize=128)
def _ln_function_cls(dims, eps, cpu_bf16_affine=False):
    # Normalize x -> (x-mean)/sqrt(var+eps) over `dims` with a numerically-STABLE
    # custom backward (the closed form torch's fused LN uses). The composite-autodiff
    # backward forms huge terms (x * d/dx[1/sqrt(var+eps)] ~ (var+eps)^-1.5) that must
    # catastrophically cancel to the true input-grad -> float32 error (~1% for small-
    # variance inputs; negligible for std~1). torch's fused LN avoids it; this matches.
    # jt.Function: invoked via .apply(); tape_together makes grad() the backward
    # (overriding the composite path inside execute).
    class _LN(jt.Function):
        def _run_call(self, *inputs):
            # New holders retain the original graph for higher derivatives
            # and survive caller assign/rebinding. Public reshape is a
            # replayable view and a direct Python reference is mutable.
            self.saved = tuple(jt.ops.reshape(value, value.shape)
                               if isinstance(value, jt.Var) else value
                               for value in inputs)
            out = super()._run_call(*inputs)
            if isinstance(out, jt.Var) and not jt.flags.no_grad:
                nid = int(out.grad_fn_node_id)
                if nid >= 0:
                    if len(_LN_NODE_META) >= 256:
                        _LN_NODE_META.pop(next(iter(_LN_NODE_META)))
                    _LN_NODE_META[nid] = (dims, float(eps))
            return out

        def execute(self, x, weight=1.0, bias=0.0):
            # float16/bfloat16 are computed in float32 and handed back in
            # float32; `_restore_half_dtype` at the caller narrows the result
            # after the affine, which is where torch rounds too. `jt.mean`
            # already accumulates a half reduction in float32
            # (src/ops/reduce_op.cc), but it rounds the *result* back to the
            # input's dtype, and everything between the two means ran at that
            # width: the deviation, its square -- where a half has no exponent
            # room to spare -- the variance, and the reciprocal square root.
            # Measured against the closed form at float64 on the same rounded
            # input, 16x1024 normal input: float16 3.02e-3 on CPU and 3.40e-3
            # on CUDA where real torch 2.13 is 9.75e-4, bfloat16 4.02e-2 / 2.93e-2
            # against torch's 3.87e-3. torch's fused kernel takes its statistics
            # in `acc_type<T, true>`, which is float for both half types.
            #
            # float64 is NOT touched: upcasting is for a *narrow* input, and
            # `x.float32()` on a wide one throws away what the caller asked for.
            narrow = _jittor_dtype_name(x.dtype) in ("float16", "bfloat16")
            self.narrow_dtype = x.dtype if narrow else None
            if narrow:
                x = x.float32()
            mean, rstd, xhat = _ln_statistics(x, dims, eps)
            self.xhat = xhat
            self.rstd = rstd
            if cpu_bf16_affine:
                return (xhat * weight + bias).cast(self.narrow_dtype)
            return xhat
        def grad(self, g):
            if cpu_bf16_affine:
                x, weight, bias = self.saved
                x = x.float32()
                mean, rstd, _ = _ln_statistics(x, dims, eps)
                # CPU non-mixed BF16 LayerNorm stores statistics in BF16.
                # Forward uses its unrounded FP32 statistics, while backward
                # consumes the rounded saved values, including affine grads.
                mean = mean.cast(self.narrow_dtype).float32()
                rstd = rstd.cast(self.narrow_dtype).float32()
                g = g.float32()
                weighted = g * (weight.float32() if isinstance(weight, jt.Var) else weight)
                average = jt.mean(weighted, dims=dims, keepdims=1)
                cross = jt.mean(weighted * x, dims=dims, keepdims=1)
                slope = (average * mean - cross) * rstd * rstd * rstd
                intercept = -slope * mean - average * rstd
                dx = (rstd * weighted + slope * x + intercept).cast(self.narrow_dtype)
                outer = tuple(range(x.ndim - len(dims)))
                dw = db = None
                if isinstance(weight, jt.Var):
                    # CPU's reduced-precision affine partials also live in
                    # BF16. Keeping them wide until the final sum changes the
                    # small weight gradients that feed optimizer moments.
                    dw = (g * (rstd * x - rstd * mean)).cast(weight.dtype)
                    dw = (dw.sum(outer) if outer else dw).cast(weight.dtype)
                if isinstance(bias, jt.Var):
                    db = (g.sum(outer) if outer else g).cast(bias.dtype)
                return dx, dw, db
            # dL/dx = rstd*(g - mean(g) - xhat*mean(g*xhat)) over the normalized dims.
            # When higher-order gradients can be requested (no_grad is False),
            # recompute statistics from the differentiable saved input so second
            # derivatives capture the dependence of xhat and rstd on x.
            if jt.flags.no_grad:
                xhat, rstd = self.xhat, self.rstd
            else:
                x_in = self.saved[0]
                if self.narrow_dtype is not None:
                    x_in = x_in.float32()
                _, rstd, xhat = _ln_statistics(x_in, dims, eps)
            # Same reason as the forward: the saved `xhat`/`rstd` are float32
            # for a half input, so the seed joins them there rather than
            # dragging the whole closed form down to the input's width.
            if self.narrow_dtype is not None and \
                    _jittor_dtype_name(g.dtype) != "float32":
                g = g.float32()
            mg = jt.mean(g, dims=dims, keepdims=1)
            mgx = jt.mean(g * xhat, dims=dims, keepdims=1)
            dx = rstd * (g - mg - xhat * mgx)
            # The cotangent goes back to the Var the caller handed `apply()`,
            # which is still the half one -- `x.float32()` above is inside the
            # tape, not before it.
            if self.narrow_dtype is not None:
                dx = dx.cast(self.narrow_dtype)
            return dx
    return _LN


def _ln_normalize(x, dims, eps):
    # Cache the immutable Function class by reduction axes and epsilon. A fresh
    # Function instance/tape is still created by apply() for every invocation.
    cls = _ln_function_cls(tuple(dims), float(eps))
    return cls.apply(x)


def group_norm(x,
    num_groups,
    weight = 1,
    bias = 0,
    eps=1e-05):
    N = x.shape[0]
    C = x.shape[1]
    # Restore the full input shape for any spatial rank (1d/2d/3d data, i.e.
    # 3d/4d/5d tensors). Only fall back to (N, C) when there is no spatial dim.
    if x.ndim >= 3:
        output_shape = x.shape
    else:
        output_shape = (N, C)
    assert C % num_groups == 0
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    if (_backend_hooks is _ORIG_BACKEND_HOOKS
            and _group_norm_cuda is _ORIG_GN_CUDA_WRAPPER
            and isinstance(x, jt.Var) and x._storage_is_contiguous()
            and not jt.flags.amp_reg):
        acl_gn = getattr(jt.core, "_acl_eager_group_norm", None)
        if (acl_gn is not None and jt.flags.no_grad
                and _dispatch.select_kernel is _select_kernel
                and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
                and _backend_hooks.__dict__.get("group_norm_cuda") is None):
            fast_acl = acl_gn(x, int(num_groups), weight, bias, float(eps))
            if fast_acl is not None:
                return fast_acl
        if _registered_kernel("nn.group_norm", "cuda") is _ORIG_GN_CUDA:
            need_grad = _output_requires_grad(x, weight, bias)
            custom_train = (
                need_grad
                and _select_kernel('nn.group_norm.training', x, num_groups, weight, bias, eps) is not None
            )
            if not custom_train:
                fast = _BACKEND_GROUP_NORM(x, int(num_groups), weight, bias, float(eps), 0)
                if fast is not None:
                    if not fast.is_finished:
                        _offer_group_norm_silu(fast, x, int(num_groups), weight, bias, float(eps))
                    return fast
    if _output_requires_grad(x, weight, bias):
        training = _select_kernel('nn.group_norm.training', x, num_groups, weight, bias, eps)
        if training is not None:
            fast = training(x, num_groups, weight, bias, eps)
            if fast is not None:
                return fast
    backend = _backend_hooks.group_norm_cuda or _group_norm_cuda
    fast = backend(x, num_groups, weight, bias, eps)
    if fast is not None:
        if _jittor_dtype_name(fast.dtype) != _jittor_dtype_name(x.dtype):
            return _restore_half_dtype(fast, x)
        return fast
    xg = x.reshape((N, num_groups, C//num_groups, -1))
    xhat = _ln_normalize(xg, [2,3], eps).reshape(output_shape)  # stable custom backward
    return _restore_half_dtype(_affine(xhat, weight, bias, C, len(output_shape)), x)


def fp32_guard(func):
    @wraps(func)
    def wrapper(*args, **kw):
        if jt.flags.amp_level == 0:
            return func(*args, **kw)
        new_args = []
        need_cast = False
        dtype = None
        for arg in args:
            if isinstance(arg, jt.Var) and _jittor_dtype_name(arg.dtype) in ("float16", "bfloat16"):
                dtype = arg.dtype
                new_args.append(arg.float32())
                need_cast = True
            else:
                new_args.append(arg)
        with jt.flag_scope(amp_level=0):
            result = func(*new_args, **kw)
            if need_cast and isinstance(result, jt.Var) and _jittor_dtype_name(result.dtype) == "float32":
                result = result.cast(dtype)
        return result

    return wrapper


@fp32_guard
def _restore_half_dtype(result, x):
    """Return a fast-path result at the input's dtype for half types.

    ATen's normalisation kernels accumulate in float32 and hand back the input's
    dtype, so `bfloat16` in means `bfloat16` out. The CUDA fast paths here
    return the accumulator's dtype instead, which silently widened every
    bfloat16 model that normalises with them to float32 -- matmuls leave the
    tensor cores and attention leaves the flash backend. Only half types are
    narrowed: a float64 input must not be truncated to the kernel's float32.
    """
    if result is None:
        return None
    name = str(x.dtype).replace("torch.", "")
    if name in ("float16", "bfloat16") and \
            str(result.dtype).replace("torch.", "") != name:
        return result.cast(name)
    return result


def layer_norm(
    x,
    normalized_shape,
    weight=1,
    bias=0,
    eps: float = 1e-5,
    elementwise_affine: bool = True,
):
    dispatch = getattr(x, '_jt_op_dispatch', None) or getattr(weight, '_jt_op_dispatch', None) or getattr(bias, '_jt_op_dispatch', None)
    if dispatch is not None:
        w_arg = None if (type(weight) in (int, float) and weight == 1) else weight
        b_arg = None if (type(bias) in (int, float) and bias == 0) else bias
        return dispatch('layer_norm', x, normalized_shape, w_arg, b_arg, eps)
    normalized_shape = tuple(normalized_shape)
    rank = len(normalized_shape)
    if not rank or rank > x.ndim:
        raise ValueError("layer_norm normalized_shape must match trailing input dimensions")
    if tuple(x.shape[-rank:]) != normalized_shape:
        raise ValueError("layer_norm normalized_shape must match trailing input dimensions")
    for name, value in (("weight", weight), ("bias", bias)):
        if isinstance(value, jt.Var) and tuple(value.shape) != normalized_shape:
            raise ValueError("layer_norm {} must match normalized_shape".format(name))
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    input_dtype = _jittor_dtype_name(x.dtype)
    if (_amp_prefers_half()
            and (input_dtype in ("float16", "bfloat16")
                 or (input_dtype == "float32" and torch_autocast_active_for(x)))):
        # CPU autocast preserves storage dtype. Accelerator autocast keeps
        # the widened result while native AMP restores its input dtype.
        autocast = torch_autocast_active_for(x)
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            if autocast and dispatch_context(x).backend == "cpu":
                return layer_norm(x, normalized_shape, weight, bias, eps, elementwise_affine)
            wide = None
            if (_output_requires_grad(x, weight, bias) and len(normalized_shape) == 1
                    and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)):
                from jittor._runtime.dispatch import try_dispatch
                wide = try_dispatch("nn.add_layer_norm.amp_training",
                                    x, normalized_shape, weight, bias, eps)
            if wide is None:
                wide = layer_norm(x.float32(), normalized_shape, weight, bias,
                                  eps, elementwise_affine)
        if autocast:
            return wide
        return wide.cast(_jittor_dtype_name(x.dtype))
    # The two relays are mutually exclusive by construction: the training one
    # requires `_output_requires_grad(x, weight, bias)` and the inference one
    # requires its negation. Trying both meant every layer_norm paid two full
    # dispatch rounds -- argument walk, placement, candidate list, dtype names,
    # predicate -- to discover that one of them could never match. Ask the
    # question once and try only the relay that can answer it. The half-dtype
    # restore still wraps whichever relay ran: both return in the accumulation
    # dtype and the caller expects the input's.
    if _output_requires_grad(x, weight, bias):
        fast = _layer_norm_cuda(x, normalized_shape, weight, bias, eps)
    else:
        fast = None
        if (rank == 1 and isinstance(x, jt.Var) and x.is_finished
                and _layer_norm_no_grad_cuda is _ORIG_LN_NO_GRAD_CUDA_WRAPPER
                and jt.code is _ORIG_JT_CODE and not jt.flags.amp_reg
                and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)):
            if _registered_kernel("nn.layer_norm.inference", "cuda") is _ORIG_LN_NO_GRAD_CUDA:
                fast = _BACKEND_LAYER_NORM(x, weight, bias, float(eps))
        if fast is None:
            fast = _layer_norm_no_grad_cuda(x, normalized_shape, weight, bias, eps)
    if fast is not None:
        if (_jittor_dtype_name(fast.dtype) != input_dtype
                and input_dtype in ("float16", "bfloat16")):
            return _restore_half_dtype(fast, x)
        return fast
    dims = [-i for i in range(rank, 0, -1)]
    if (dispatch_context(x, weight, bias).backend == "cpu"
            and _jittor_dtype_name(x.dtype) == "bfloat16"
            and all(not isinstance(value, jt.Var)
                    or _jittor_dtype_name(value.dtype) == "bfloat16"
                    for value in (weight, bias))):
        return _ln_function_cls(tuple(dims), float(eps), True).apply(x, weight, bias)
    xhat = _ln_normalize(x, dims, eps)
    return _restore_half_dtype(xhat * weight + bias, x)
