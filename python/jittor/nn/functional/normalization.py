"""Functional normalization implementations exposed through :mod:`jittor.nn`."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from functools import lru_cache, wraps

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad

from ... import _arg_policy
from ._amp import prefers_half as _amp_prefers_half
from ..backends import hooks as _backend_hooks
from jittor._runtime.dispatch import dispatch_context, select_kernel as _select_kernel
from jittor._runtime.amp_context import torch_autocast_active as _torch_autocast_active
from jittor.backends.cuda.kernels.nn.batch_norm_training_cuda import (
    _batch_norm_cuda,
    _batch_norm_cuda_statistics,
    _batch_norm_eval_cuda,
)
from jittor.backends.cuda.kernels.nn.group_norm_cuda import _group_norm_cuda
from jittor.backends.cuda.kernels.nn.layer_norm_cuda import _layer_norm_no_grad_cuda
from jittor.backends.cuda.kernels.nn.layer_norm_training_cuda import _layer_norm_cuda

_ORIG_LN_CUDA = _layer_norm_cuda
_ORIG_LN_NO_GRAD_CUDA = _layer_norm_no_grad_cuda
_ACL_FAST_LAYER_NORM = getattr(jt.core, "_acl_fast_layer_norm", None)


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
        def execute(self, x, mean, var):
            rstd = jt.rsqrt(var + eps).broadcast(x, dims)
            xhat = (x - mean.broadcast(x, dims)) * rstd
            self.xhat = xhat
            self.rstd = rstd
            return xhat

        def grad(self, g):
            xhat, rstd = self.xhat, self.rstd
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
    if out.dtype != x.dtype and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        return out.cast(x.dtype)
    return out


def _update_running_stat(buf, target, momentum):
    updated = buf + (target.reshape((-1,)) - buf) * momentum
    if updated.dtype != buf.dtype:
        updated = updated.cast(buf.dtype)
    buf.update(updated)


def _batch_norm_train(x, dims, weight, bias, eps, sync=False, process_group=None):
    """Training-mode batch norm. Returns ``(y, mean, var)``.

    The single body behind ``nn.BatchNorm.execute`` and
    ``nn.functional.batch_norm(training=True)``; the caller decides what to do
    with the statistics (the module updates its running buffers, the functional
    updates the buffers it was handed).
    """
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
            fast = _batch_norm_cuda_statistics(x, weight, bias, eps)
            if fast is not None:
                return fast
        elif selected is not None:
            return (selected(x, weight, bias, eps),) + _batch_statistics(x, dims, sync)
    x_stats = x.float32() if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16") else x
    xmean, xvar = _batch_statistics(x_stats, dims, sync, process_group=process_group)
    xhat = _bn_normalize(x_stats, xmean, xvar, dims, eps)
    return _cast_half_output(_affine(xhat, weight, bias, x.shape[1], x.ndim), x), xmean, xvar


def _batch_norm_eval(x, dims, running_mean, running_var, weight, bias, eps):
    """Eval-mode batch norm: normalize with the tracked statistics."""
    backend = _backend_hooks.batch_norm_eval_cuda or _batch_norm_eval_cuda
    fast = backend(
        x, weight, bias, running_mean, running_var, eps)
    if fast is not None:
        return fast
    scale, shift = _batch_norm_eval_coefficients(running_mean, running_var, weight, bias, eps)
    offer = getattr(x, "_jt_depthwise_affine", None)
    if (offer is not None and offer[0] == x.id and not x.is_finished
            and jt.flags.no_grad and not jt.flags.amp_reg
            and all(isinstance(term, jt.Var) and term.dtype == x.dtype
                    and tuple(term.shape) == (x.shape[1],) for term in (scale, shift))):
        build = offer[1]
        fused = build(scale, shift)
        if fused is not None:
            from .activation import offer_activation

            stamps = scale._saved_storage_version(), shift._saved_storage_version()

            def activate(kind):
                if (kind == "silu" and jt.flags.no_grad and not jt.flags.amp_reg
                        and (scale._saved_storage_version(), shift._saved_storage_version()) == stamps):
                    return build(scale, shift, silu=True)
                return None

            offer_activation(fused, activate)
            return fused
    conv_offer = getattr(x, "__dict__", {}).get("_jt_conv_affine")
    if (conv_offer is not None and conv_offer[0] == x.id and not x.is_finished
            and jt.flags.no_grad and not jt.flags.amp_reg
            and all(isinstance(term, jt.Var)
                    and tuple(term.shape) == (x.shape[1],)
                    and (term.dtype == x.dtype or _jittor_dtype_name(term.dtype) == "float32")
                    for term in (scale, shift))):
        build_conv = conv_offer[1]
        built = build_conv(scale=scale, shift=shift)
        if built is not None:
            from .activation import offer_activation
            from ._layout import channels_last_source

            fused_view, fused_storage = built
            stamps = scale._saved_storage_version(), shift._saved_storage_version()

            def _conv_activate(kind):
                if (kind in ("relu", "silu", "gelu_tanh", "sigmoid")
                        and jt.flags.no_grad and not jt.flags.amp_reg
                        and (scale._saved_storage_version(), shift._saved_storage_version()) == stamps):
                    res = build_conv(scale=scale, shift=shift, act=kind)
                    return None if res is None else res[0]
                return None

            def _conv_residual(kind, r, storage=False):
                if (kind in ("relu", "silu", "gelu_tanh", "sigmoid")
                        and jt.flags.no_grad and not jt.flags.amp_reg
                        and (scale._saved_storage_version(), shift._saved_storage_version()) == stamps):
                    r_nhwc = r if storage else channels_last_source(r)
                    if r_nhwc is None:
                        return None
                    res = build_conv(scale=scale, shift=shift, residual=r_nhwc, act=kind)
                    return None if res is None else res[0]
                return None

            offer_activation(fused_view, _conv_activate, residual=_conv_residual, storage=fused_storage)
            return fused_view
    return _cast_half_output(x * scale.broadcast(x, dims) + shift.broadcast(x, dims), x)


#: Where the tracked statistics keep the per-channel scale and shift an
#: inference batch norm was last computed with, and what they were computed
#: from.
_EVAL_COEFFICIENTS = "_jittor_batch_norm_eval_coefficients"


def _batch_norm_eval_coefficients(running_mean, running_var, weight, bias, eps):
    """``(weight / sqrt(var + eps), bias - mean * scale)``, kept between calls.

    They only change when a parameter or a statistic does, and every one of
    those changes rebinds the holder to a new Var -- so the Vars' identities
    are the key. Recomputing them was a kernel per batch norm per step: 53 of
    a batch-1 ResNet-50's 212, and a tenth of its device time. Only when no
    gradient flows through them: a kept Var must not carry one step's
    graph into the next.
    """
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    tracked = isinstance(running_var, jt.Var) and isinstance(running_mean, jt.Var)
    inputs = (weight, bias, running_mean, running_var)
    keep = tracked and (jt.flags.no_grad or all(
        v.is_stop_grad() for v in inputs if isinstance(v, jt.Var)))
    if keep:
        key = tuple(v.var_ptr if isinstance(v, jt.Var) else v for v in inputs) + (float(eps),)
        cached = getattr(running_var, _EVAL_COEFFICIENTS, None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
    scale = weight / jt.sqrt(running_var + eps)
    shift = bias - running_mean * scale
    if keep:
        setattr(running_var, _EVAL_COEFFICIENTS, (key, scale, shift))
    return scale, shift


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


def batch_norm(x, running_mean, running_var, weight=1, bias=0, training=False,
               momentum=0.1, eps=1e-05):
    """Batch normalization, ``torch.nn.functional.batch_norm``'s signature.

    Shares its body with :class:`jittor.nn.BatchNorm`; the module holds the
    parameters and the running buffers and nothing else. Before that the two
    were separate transcriptions and this one never reached the fused CUDA
    kernel in training mode.
    """
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    num_features = next((int(v.shape[0]) for v in (running_mean, weight)
                         if isinstance(v, jt.Var)), None)
    _check_batch_norm_input(x, num_features, "batch_norm")
    dims = [0] + list(range(2, x.ndim))
    tracking = isinstance(running_mean, jt.Var) and isinstance(running_var, jt.Var)
    if training:
        norm_x, xmean, xvar = _batch_norm_train(x, dims, weight, bias, eps)
        if tracking:
            _update_running_stat(running_mean, xmean, momentum)
            _update_running_stat(running_var, _unbiased(xvar, x, dims), momentum)
        return norm_x
    return _batch_norm_eval(x, dims, running_mean, running_var, weight, bias, eps)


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
    dims = list(range(2,x.ndim))
    xhat = _ln_normalize(x, dims, eps)   # stable custom backward, see _ln_normalize
    weight = 1.0 if weight is None else weight
    bias = 0.0 if bias is None else bias
    return _affine(xhat, weight, bias, x.shape[1], x.ndim)


def _ln_statistics(x, dims, eps):
    mean = jt.mean(x, dims=dims, keepdims=1)
    deviation = x - mean
    var = jt.mean(deviation * deviation, dims=dims, keepdims=1)
    rstd = jt.rsqrt(var + eps)
    return mean, rstd, deviation * rstd


class _LayerNormMixedAffineSum(jt.Function):
    """CPU BF16 row partials with an FP32 result and differentiable adjoint."""

    def execute(self, rows):
        self.input_shape = tuple(rows.shape)
        # ATen cf30153, layer_norm_kernel.cpp: mixed affine buffers use the
        # input dtype; map3 computes in float then writes BF16 after EACH row.
        # The second pass merges thread buffers in float. ParallelOpenMP.h
        # assigns ceil(M/min(team_size, M)) contiguous rows per worker.
        # Obtain the actual OpenMP team at execution, including dynamic or
        # nested regions, rather than baking a configured thread count into JIT.
        return jt.code(
            [rows.shape[1]], "float32", [rows],
            cpu_header='#ifdef _OPENMP\n#include <omp.h>\n#endif\n#include <vector>\n#include "type/fp16_compute.h"',
            cpu_src=r"""
                const int64_t M = in0_shape0, N = in0_shape1;
                #ifdef _OPENMP
                const int capacity = omp_in_parallel() ? 1 : omp_get_max_threads();
                #else
                const int capacity = 1;
                #endif
                std::vector<float> partials(size_t(capacity) * N, 0.0f);
                #ifdef _OPENMP
                #pragma omp parallel if(M > 1 && !omp_in_parallel())
                #endif
                {
                    #ifdef _OPENMP
                    const int tid = omp_get_thread_num();
                    const int team = omp_get_num_threads();
                    #else
                    const int tid = 0, team = 1;
                    #endif
                    const int64_t tasks = std::min<int64_t>(team, M);
                    const int64_t chunk = tasks ? (M + tasks - 1) / tasks : 0;
                    const int64_t start = tid * chunk;
                    const int64_t end = std::min(M, start + chunk);
                    float* partial = partials.data() + size_t(tid) * N;
                    for (int64_t i = start; i < end; ++i)
                        for (int64_t j = 0; j < N; ++j)
                            partial[j] = float(jittor::bfloat16(partial[j] + @in0(i,j)));
                }
                for (int64_t j = 0; j < N; ++j) {
                    volatile float total = 0.0f;
                    for (int t = 0; t < capacity; ++t)
                        total += partials[size_t(t) * N + j];
                    @out(j) = total;
                }
            """,
        )

    def grad(self, g):
        # Casts have the identity adjoint. Keep this as tensor arithmetic so
        # differentiating an affine gradient retains its input/cotangent graph.
        return g.broadcast(self.input_shape, [0])


def _ln_mixed_affine_sum(value, rank):
    columns = 1
    for size in value.shape[-rank:]:
        columns *= size
    rows = 1
    for size in value.shape[:-rank]:
        rows *= size
    return _LayerNormMixedAffineSum.apply(value.reshape((rows, columns))).reshape(value.shape[-rank:])


@lru_cache(maxsize=128)
def _ln_function_cls(dims, eps, cpu_bf16_affine=False, cpu_bf16_mixed=False):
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
            return super()._run_call(*inputs)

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
            if cpu_bf16_mixed:
                # Mixed CPU forward uses FP32 mean/rstd and affine parameters.
                return ((rstd * x - rstd * mean) * weight + bias).cast(self.narrow_dtype)
            if cpu_bf16_affine:
                return (xhat * weight + bias).cast(self.narrow_dtype)
            return xhat
        def grad(self, g):
            if cpu_bf16_affine or cpu_bf16_mixed:
                x, weight, bias = self.saved
                x = x.float32()
                mean, rstd, _ = _ln_statistics(x, dims, eps)
                # CPU non-mixed BF16 LayerNorm stores statistics in BF16.
                # Forward uses its unrounded FP32 statistics, while backward
                # consumes the rounded saved values, including affine grads.
                if not cpu_bf16_mixed:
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
                if cpu_bf16_mixed:
                    if isinstance(weight, jt.Var):
                        dw = _ln_mixed_affine_sum(g * (rstd * x - rstd * mean), len(dims))
                    if isinstance(bias, jt.Var):
                        db = _ln_mixed_affine_sum(g, len(dims))
                    return dx, dw, db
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
    backend = _backend_hooks.group_norm_cuda or _group_norm_cuda
    fast = _restore_half_dtype(backend(x, num_groups, weight, bias, eps), x)
    if fast is not None:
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
    try:
        if (
            _ACL_FAST_LAYER_NORM is not None
            and elementwise_affine
            and _layer_norm_cuda is _ORIG_LN_CUDA
            and _layer_norm_no_grad_cuda is _ORIG_LN_NO_GRAD_CUDA
            and type(eps) in (float, int)
        ):
            fast = _ACL_FAST_LAYER_NORM(x, normalized_shape, weight, bias, float(eps))
            if fast is not None:
                return fast
    except NameError:
        pass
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
    if (_amp_prefers_half() and _torch_autocast_active()
            and _jittor_dtype_name(x.dtype) == "bfloat16"
            and dispatch_context(x, weight, bias).backend == "cpu"):
        # CPU autocast keeps the BF16 input/output domain. Widening x before
        # calling LayerNorm also changes its mixed-affine backward policy.
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return layer_norm(x, normalized_shape, weight, bias, eps, elementwise_affine)
    if (_amp_prefers_half()
            and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16")):
        # Other autocast policies retain the wide-result path. Disable AMP
        # for the whole computation so its FP32 intermediates remain wide.
        # Native AMP, described by the register alone, restores input dtype.
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            wide = None
            if (_output_requires_grad(x, weight, bias) and len(normalized_shape) == 1
                    and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)):
                from jittor._runtime.dispatch import try_dispatch
                wide = try_dispatch("nn.add_layer_norm.amp_training",
                                    x, normalized_shape, weight, bias, eps)
            if wide is None:
                wide = layer_norm(x.float32(), normalized_shape, weight, bias,
                                  eps, elementwise_affine)
        if _torch_autocast_active():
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
        fast = _layer_norm_no_grad_cuda(x, normalized_shape, weight, bias, eps)
    if fast is not None:
        # The restore only ever changes a half-typed result, so ask that
        # question first and keep `_restore_half_dtype` off every call that is
        # not in half. It has to be asked on the normalised spelling: a torch
        # frontend tensor reports `torch.bfloat16` where the native Var reports
        # `bfloat16`, which is why `_restore_half_dtype` itself strips the
        # prefix before comparing. Comparing the dtype objects directly -- by
        # `!=` or by identity -- calls that pair different and sends a float32
        # result into the restore, where it dies on `.dsize`.
        if str(x.dtype).replace("torch.", "") in ("float16", "bfloat16"):
            return _restore_half_dtype(fast, x)
        return fast
    dims = [-i for i in range(rank, 0, -1)]
    if (dispatch_context(x, weight, bias).backend == "cpu"
            and _jittor_dtype_name(x.dtype) == "bfloat16"
            and all(not isinstance(value, jt.Var)
                    or _jittor_dtype_name(value.dtype) == "bfloat16"
                    for value in (weight, bias))):
        return _ln_function_cls(tuple(dims), float(eps), True).apply(x, weight, bias)
    if (dispatch_context(x, weight, bias).backend == "cpu"
            and _jittor_dtype_name(x.dtype) == "bfloat16"
            and isinstance(weight, jt.Var)
            and all(not isinstance(value, jt.Var)
                    or _jittor_dtype_name(value.dtype) == "float32"
                    for value in (weight, bias))):
        return _ln_function_cls(tuple(dims), float(eps), cpu_bf16_mixed=True).apply(x, weight, bias)
    xhat = _ln_normalize(x, dims, eps)
    return _restore_half_dtype(xhat * weight + bias, x)
