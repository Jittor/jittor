"""Functional loss implementations exposed through :mod:`jittor.nn`."""

import sys

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime import dispatch as _dispatch_mod
from jittor._runtime.dispatch import backend_op, dispatch_context, registered_kernel, try_dispatch

from .vector import cosine_similarity

_CUDA_LOSS_KERNELS_LOADED = False
_CUDA_EAGER_CE = None  # retained for monkeypatch compatibility; unified path uses _BACKEND_CROSS_ENTROPY
_ORIG_CE_CUDA = None
_ORIG_NLL_CUDA = None
_BACKEND_LOSS = backend_op("loss")
_BACKEND_CROSS_ENTROPY = backend_op("cross_entropy")
_BACKEND_NLL_LOSS = backend_op("nll_loss")
_RED_MODE = {"none": 0, "sum": 1, "mean": 2}
_KL_RED_MODE = {"none": 0, "sum": 1, "mean": 2, "batchmean": 3}


def _try_backend_loss(x, target, loss_kind, param, red_mode):
    if isinstance(x, jt.Var) and x.numel() > 0:
        return _BACKEND_LOSS(x, target, loss_kind, param, red_mode)
    return None


def _ensure_cuda_loss_kernels():
    global _CUDA_LOSS_KERNELS_LOADED
    if not _CUDA_LOSS_KERNELS_LOADED:
        _CUDA_LOSS_KERNELS_LOADED = True
        from jittor.backends.cuda.kernels.nn import loss_cuda as _cuda_loss_kernels  # noqa: F401

#: the reductions every torch loss accepts
_REDUCTIONS = ("none", "mean", "sum")


def _check_reduction(reduction, allowed=_REDUCTIONS):
    """Reject an unrecognised ``reduction``.

    Each loss used to spell its own reduction dispatch, and they disagreed
    about what an unknown value means: ``cross_entropy_loss`` fell through to
    the per-element branch (silently ``'none'``), ``l1_loss`` fell through to
    ``mean``, and ``mse_loss`` handed the string to ``Var.reduce`` and got
    jittor's internal "no such reduce". Two of the three returned a number.
    """
    if reduction not in allowed:
        raise ValueError(f"{reduction} is not a valid value for reduction")


def _reduce(loss, reduction, allowed=_REDUCTIONS):
    """Apply a torch-style ``reduction`` to a per-element loss."""
    _check_reduction(reduction, allowed)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def _legacy_reduction(reduction, size_average, reduce):
    """Translate torch's deprecated ``size_average``/``reduce`` pair.

    Follows ``torch.nn._reduction.legacy_get_string``: both default to *True*
    when left as ``None``. The copies of this translation in this module read
    ``size_average=None`` as false and answered ``'sum'`` where torch says
    ``'mean'``.
    """
    if size_average is None and reduce is None:
        return reduction
    if size_average is None:
        size_average = True
    if reduce is None:
        reduce = True
    if not reduce:
        return "none"
    return "mean" if size_average else "sum"


class _CrossEntropyRows(jt.Function):
    """Per-row ``(logsumexp(x) - x[target]) * weight`` with a closed-form backward.

    The composite it replaces -- a one-hot from ``index(1) == target``, then
    ``x - max``, ``exp``, ``x * onehot`` -- left autodiff several ``[N, C]``
    tensors to keep or rebuild, and ``index`` materialised an ``[N, C]`` int32
    grid of its own. With C the vocabulary that is the whole problem: at
    Qwen3's 151936 classes and 2048 rows each one is 1.16 GB, and the loss of
    a 4x512 training step peaked at 4.93 GB live against PyTorch's 4.64 GB,
    enough to push the step off a 24 GB card.

    Here the forward reduces straight to ``[N]`` (the shift and ``exp`` fuse
    into the reduction) and gathers the target logit with ``reindex``; the
    backward is ``softmax(x) * g - g at the target column``, one fused
    elementwise pass. Peak is the input and its gradient -- 2.32 GB on the
    same case. Half inputs are computed in float32, as ``_LN`` does, and the
    gradient is handed back in the input's dtype.
    """

    def execute(self, x, target, target_weight):
        rows = x.shape[0]
        # Torch inputs can arrive as a materialized host target beside a
        # lazy CUDA output.  The comparison in ``ternary`` requires all
        # operands to use one backend; make the index and its per-row weight
        # follow the output's device before composing the row expression.
        # Ask the shared placement resolver: a lazy CUDA Var may not have a
        # native device_id yet, and reading the global CUDA flag bypasses the
        # runtime's device-selection contract.
        context = dispatch_context(x)
        if context.backend == "cuda":
            target = target.to_device(context.device_id)
            target_weight = target_weight.to_device(context.device_id)
        self.narrow_dtype = (x.dtype if _jittor_dtype_name(x.dtype)
                             in ("float16", "bfloat16") else None)
        x_in = x
        if self.narrow_dtype is not None:
            x = x.float32()
        # An ignored or zero-weight target still has to index somewhere; its
        # weight is 0, so mask its row explicitly rather than multiplying by 0
        # (a -inf/NaN logit on an ignored row otherwise produces inf * 0 = NaN).
        active = target_weight != 0
        safe = jt.ternary(active, target, jt.zeros_like(target))
        # Spelled exactly as the composite did: under the Torch frontend
        # `x.max(1)` is torch's (values, indices) pair.
        top = x.max([1], keepdims=True)
        # Keep the normalization in shifted coordinates. Adding top back
        # before subtracting a target logit loses log(sum(exp)) for large
        # common offsets, corrupting both the loss and exp(x - lse) in grad.
        shifted = x - top
        logsum = shifted.exp().sum([1], keepdims=True).log().reshape((rows,))
        picked = x.reindex([rows], ["i0", "@e0(i0)"], extras=[safe])
        # Retain only per-row normalization values beside the original logits;
        # recompute the shift in the fused backward instead of saving [N, C].
        self.saved = (x_in, safe, top, logsum, target_weight)
        # Gather before shifting the target: sharing `shifted` between the
        # reduction and gather would materialize another full [N, C] tensor.
        row_loss = (logsum - (picked - top.reshape((rows,)))) * target_weight
        return jt.ternary(active, row_loss, jt.zeros_like(row_loss))

    def grad(self, dloss):
        # Not cleared: a retain_graph backward may call grad() again.
        x_in, safe, top, logsum, target_weight = self.saved
        x = x_in.float32() if self.narrow_dtype is not None else x_in
        active = target_weight != 0
        scale = jt.ternary(active, dloss * target_weight, jt.zeros_like(target_weight))
        # `scale` at each row's target column and 0 elsewhere, built by the
        # reindex itself -- a one-hot from `index(1) == target` would
        # materialise an [N, C] index grid first.
        at_target = scale.reindex(x.shape, ["i0"], overflow_value=0,
                                  overflow_conditions=["i1 != @e0(i0)"],
                                  extras=[safe])
        if not jt.flags.no_grad:
            # Higher-order differentiation (e.g. create_graph=True): recompute
            # the per-row normalization from the rebound caller input so the
            # cross-class Hessian terms remain connected in the graph.
            top = x.max([1], keepdims=True).stop_grad()
            logsum = (x - top).exp().sum([1], keepdims=True).log().reshape((x.shape[0],))
        logp = (x - top) - logsum.broadcast(x, [1])
        dx = jt.ternary(
            active.broadcast(x, [1]),
            logp.exp() * scale.broadcast(x, [1]) - at_target,
            jt.zeros_like(x),
        )
        if self.narrow_dtype is not None:
            dx = dx.cast(self.narrow_dtype)
        return dx, None, None


def _checked_class_target(target, classes, ignore_index):
    """`target`, made to fail where an entry is neither a class nor ignored.

    The former loss weighted every target outside ``[0, C)`` by 0, so a label
    of 20 among 10 classes, or a -1 that was meant as ``ignore_index``, was
    silently left out of the loss. torch raises "Target 20 is out of bounds".
    Routing the targets through a bounds-checked index gives the same
    IndexError, lazily, when the loss is computed, without a sync; valid ones
    pass through unchanged. Negative ones are sent past the end first, since
    an index wraps them.
    """
    probe = jt.ternary(target < 0, jt.full_like(target, classes), target)
    keep = None
    if ignore_index is not None:
        keep = target == ignore_index
        probe = jt.ternary(keep, jt.zeros_like(target), probe)
    from jittor._core.var import device_scope_like
    with device_scope_like(target):
        checked = jt.arange(classes, dtype=target.dtype)[probe]
    return checked if keep is None else jt.ternary(keep, target, checked)


def _ce_cast_candidate(x, target, weight, tensor_type=jt.Var):
    if not isinstance(x, jt.Var) or not isinstance(target, jt.Var):
        return False
    if type(x) is not tensor_type:
        return False
    # A frame observer can retain the entire operand tuple without adding
    # a reference to its element, invalidating the native ownership proof.
    if sys.gettrace() is not None or sys.getprofile() is not None:
        return False
    if (weight is not None or x.ndim not in (2, 4) or x.is_finished
            or _jittor_dtype_name(x.dtype) != "float32"
            or _jittor_dtype_name(target.dtype) not in ("int32", "int64")
            or jt.flags.amp_reg or jt.flags.keep_graph or x._autograd_version()
            or (x._producer_unary() != "float32" and x._producer_name() != "reshape"
                and not (jt.flags.no_grad and x._producer_name() == "clone"))
            or jt.core.graph_capture_active() or jt.core._state_capture_active()
            or dispatch_context(x).backend != "cuda"):
        return False
    from jittor._runtime import step_capture
    if step_capture.tracing():
        return False
    # A caller-installed kernel (including wildcard overrides) must still see the requested FP32 operand.
    if _ORIG_CE_CUDA is None:
        _ensure_canonical_loss_cuda()
    return _loss_cuda_is_canonical("nn.cross_entropy_loss", _ORIG_CE_CUDA)


def _ce_cast_input(operand):
    # The frontend packs its local into a singleton tuple before calling.
    # Native code can then require exactly one reference to its element,
    # independent of how many frames forward the tuple. Keep the original
    # Python object, its view provenance and all its state on every miss.
    narrow = _BACKEND_CROSS_ENTROPY(operand)
    return operand[0] if narrow is None else narrow


_LOSS_CANON_CACHE = {}


def _ensure_canonical_loss_cuda():
    global _ORIG_CE_CUDA, _ORIG_NLL_CUDA
    if _ORIG_CE_CUDA is None:
        _ensure_cuda_loss_kernels()
        from jittor.backends.cuda.kernels.nn import loss_cuda as _lc
        _ORIG_CE_CUDA = _lc._cross_entropy_cuda
        _ORIG_NLL_CUDA = _lc._nll_loss_cuda


def _loss_cuda_is_canonical(op_name, orig_fn):
    gen = _dispatch_mod.generation
    cached = _LOSS_CANON_CACHE.get(op_name)
    if cached is not None and cached[0] == gen:
        return cached[1]
    entries = _dispatch_mod._candidates(op_name, "cuda")
    ok = (len(entries) == 1 and entries[0].implementation is orig_fn)
    _LOSS_CANON_CACHE[op_name] = (gen, ok)
    return ok


def _try_ce_single_path(output, target, weight, ignore_index, reduction, out_f32):
    if (not isinstance(output, jt.Var) or not isinstance(target, jt.Var)
            or (weight is not None and not isinstance(weight, jt.Var))
            or output.ndim != 2 or target.ndim != 1
            or output.shape[0] != target.shape[0]
            or output.shape[0] <= 0 or output.shape[1] <= 0
            or reduction not in _RED_MODE):
        return None
    if _ORIG_CE_CUDA is None:
        _ensure_canonical_loss_cuda()
    if not _loss_cuda_is_canonical("nn.cross_entropy_loss", _ORIG_CE_CUDA):
        return None
    if weight is not None:
        if weight.ndim != 1 or int(weight.shape[0]) != int(output.shape[1]):
            raise jt.JittorShapeError(
                "cross_entropy_loss: weight must have shape (%d,), got %s"
                % (int(output.shape[1]), list(weight.shape)))
        if weight.dtype != output.dtype:
            return None
    has_ign = ignore_index is not None
    ign = int(ignore_index) if has_ign else 0
    rmode = _RED_MODE[reduction]
    if weight is None:
        return _BACKEND_CROSS_ENTROPY(output, target, has_ign, ign, rmode, bool(out_f32))
    return _BACKEND_CROSS_ENTROPY(output, target, weight, has_ign, ign, rmode, bool(out_f32))


def cross_entropy_loss(output, target, weight=None, ignore_index=None, reduction='mean', *, _preserve_half_dtype=False):
    if output.ndim == 1 and target.ndim == 0:
        # Treat a single class vector as one row for every backend.
        loss = cross_entropy_loss(output.unsqueeze(0), target.unsqueeze(0),
                                  weight=weight, ignore_index=ignore_index, reduction=reduction,
                                  _preserve_half_dtype=_preserve_half_dtype)
        return loss.reshape(()) if reduction == "none" else loss
    if not _preserve_half_dtype and not output.is_finished and _ce_cast_candidate(output, target, weight):
        output = (output,)
        output = _ce_cast_input(output)
    out_f32 = not _preserve_half_dtype
    fast = _try_ce_single_path(output, target, weight, ignore_index, reduction, out_f32)
    if fast is not None:
        return fast
    _ensure_cuda_loss_kernels()
    fast = try_dispatch("nn.cross_entropy_loss", output, target, weight=weight,
                        ignore_index=ignore_index, reduction=reduction)
    if fast is not None:
        return fast
    if output.ndim >= 2:
        target = _checked_class_target(target, int(output.shape[1]), ignore_index)
    target_shape = target.shape
    if len(output.shape) > 2:
        c_dim = output.shape[1]
        perm = (0,) + tuple(range(2, len(output.shape))) + (1,)
        output = output.transpose(perm)
        output = output.reshape((-1, c_dim))

    target = target.reshape((-1, ))
    if target.shape[0] != output.shape[0]:
        # Otherwise it surfaces as a broadcasting failure of an internal
        # multiply, naming neither the loss nor the batch sizes.
        raise jt.JittorShapeError(
            "cross_entropy_loss: expected one target per input row, but the "
            "input has %d rows and the target %d elements (target shape %s)."
            % (output.shape[0], target.shape[0], list(target_shape)))
    target_weight = ((target >= 0) & (target < output.shape[1])).float32()
    if weight is not None:
        if weight.ndim != 1 or int(weight.shape[0]) != int(output.shape[1]):
            raise jt.JittorShapeError(
                "cross_entropy_loss: weight must have shape (%d,), got %s"
                % (int(output.shape[1]), list(weight.shape)))
        safe_target = target if ignore_index is None else jt.ternary(
            target == ignore_index, jt.zeros_like(target), target)
        target_weight = target_weight * weight[safe_target]
    if ignore_index is not None:
        target_weight = jt.ternary(
            target==ignore_index,
            jt.zeros_like(target_weight),
            target_weight
        )

    # The custom forward and the normalization share these row weights.
    # Give that boundary its own storage: a fused mask producer otherwise
    # leaves the parallel CPU denominator with only one worker's partial sum.
    target_weight = target_weight.clone()
    loss = try_dispatch("nn.cross_entropy.rows", output, target, target_weight)
    if loss is None:
        loss = _CrossEntropyRows.apply(output, target, target_weight)
    _check_reduction(reduction)
    if reduction == 'sum':
        return loss.sum()
    if reduction == 'mean':
        # Torch divides by the sum of selected class weights. That denominator
        # may legitimately be negative; clamping it to a positive epsilon
        # changes both the sign and scale of the result.
        return loss.sum() / target_weight.sum()
    return loss.reshape(target_shape)


# PyTorch and older Jittor applications use this shorter spelling.  The native
# implementation remains the owner; Torch mode may wrap this object for extra
# keyword features such as label smoothing.
cross_entropy = cross_entropy_loss


def _is_half_var(value):
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    return isinstance(value, jt.Var) and _jittor_dtype_name(value.dtype) in ("float16", "bfloat16")


def _to_fp32_if_half(value):
    return value.float32() if _is_half_var(value) else value


def mse_loss(output, target, reduction="mean"):
    _check_reduction(reduction)
    from jittor._runtime.amp_context import torch_autocast_active_for
    if torch_autocast_active_for(output) and (_is_half_var(output) or _is_half_var(target)):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return mse_loss(_to_fp32_if_half(output), _to_fp32_if_half(target), reduction=reduction)
    res = _try_backend_loss(output, target, 3, 1.0, _RED_MODE[reduction])
    if res is not None:
        return res
    loss = (output-target).sqr()
    return _reduce(loss, reduction)


def bce_loss(output, target, weight=None, size_average=True):
    loss = - (target * jt.log(jt.maximum(output, 1e-20)) + (1 - target) * jt.log(jt.maximum(1 - output, 1e-20)))

    if weight is not None:
        loss *= weight

    if size_average:
        return loss.mean()
    else:
        return loss.sum()


def l1_loss(output, target, reduction="mean"):
    _check_reduction(reduction)
    res = _try_backend_loss(output, target, 4, 1.0, _RED_MODE[reduction])
    if res is not None:
        return res
    loss = (output-target).abs()
    return _reduce(loss, reduction)


def smooth_l1_loss(y_true, y_pred, reduction="mean", beta=1.0):
    """Implements Smooth-L1 loss.
    y_true and y_pred are typically: [N, 4], but could be any shape.

    Args:
         y_true - ground truth
         y_pred - predictions
         reduction - the mode of cal loss which must be in ['mean','sum','none']
         beta - distance at which the quadratic loss becomes linear
    """
    if beta < 0:
        raise RuntimeError("smooth_l1_loss does not support negative beta")
    if beta == 0:
        return l1_loss(y_true, y_pred, reduction)
    _check_reduction(reduction)
    res = _try_backend_loss(y_true, y_pred, 0, float(beta), _RED_MODE[reduction])
    if res is not None:
        return res
    fast = try_dispatch("nn.smooth_l1_loss", y_true, y_pred, reduction=reduction, beta=beta)
    if fast is not None:
        return fast
    diff = jt.abs(y_true - y_pred)
    bounded = jt.minimum(diff, beta)
    loss = jt.ternary(diff < beta, 0.5 * bounded * (bounded / beta), diff - 0.5 * beta)
    return _reduce(loss, reduction)


def huber_loss(input, target, reduction="mean", delta=1.0, weight=None):
    """Huber loss with the PyTorch reduction and ``delta`` contract."""
    if delta <= 0:
        raise ValueError("delta must be greater than zero")
    _check_reduction(reduction)
    if weight is not None:
        if weight.shape != input.shape:
            raise ValueError("Weights and input must have the same size.")
        # Huber averages weighted elements, regardless of the sum of weights.
        loss = huber_loss(input, target, reduction="none", delta=delta)
        return _reduce(loss * weight, reduction)
    res = _try_backend_loss(input, target, 1, float(delta), _RED_MODE[reduction])
    if res is not None:
        return res
    distance = (input - target).abs()
    loss = jt.ternary(
        distance < delta,
        0.5 * distance * distance,
        delta * (distance - 0.5 * delta),
    )
    return _reduce(loss, reduction)


def _reduce_broadcast_grad(grad, target_shape):
    target_shape = tuple(int(s) for s in target_shape)
    if tuple(int(s) for s in grad.shape) == target_shape:
        return grad
    while len(grad.shape) > len(target_shape):
        grad = grad.sum(0)
    for axis, size in enumerate(target_shape):
        if size == 1 and int(grad.shape[axis]) != 1:
            grad = grad.sum(axis, keepdims=True)
    return grad


class _BinaryCrossEntropy(jt.Function):
    """Per-element BCE with PyTorch's clamped forward log and 1e-12 backward floor."""

    def _run_call(self, x, target):
        self.saved = (jt.ops.reshape(x, x.shape), jt.ops.reshape(target, target.shape))
        return super()._run_call(x, target)

    def execute(self, x, target):
        narrow = _jittor_dtype_name(x.dtype) in ("float16", "bfloat16")
        self.narrow_dtype = x.dtype if narrow else None
        if narrow:
            x_c = x.float32()
            t_c = target.float32()
        else:
            x_c = x
            t_c = target if _jittor_dtype_name(target.dtype) == _jittor_dtype_name(x.dtype) else target.cast(x.dtype)
        log_input = jt.maximum(jt.log(jt.maximum(x_c, 1e-44)), -100.0)
        log_inverse = jt.maximum(jt.log(jt.maximum(1.0 - x_c, 1e-44)), -100.0)
        out = -(t_c * log_input + (1.0 - t_c) * log_inverse)
        return out.cast(self.narrow_dtype) if narrow else out

    def grad(self, g):
        x, target = self.saved
        narrow = self.narrow_dtype is not None
        x_c = x.float32() if narrow else x
        t_c = target.float32() if narrow else (
            target if _jittor_dtype_name(target.dtype) == _jittor_dtype_name(x_c.dtype) else target.cast(x_c.dtype)
        )
        g_c = g.float32() if narrow else (
            g if _jittor_dtype_name(g.dtype) == _jittor_dtype_name(x_c.dtype) else g.cast(x_c.dtype)
        )
        omx = 1.0 - x_c
        dx = None
        if not x.is_stop_grad():
            denom = jt.maximum(x_c * omx, 1e-12)
            dx = _reduce_broadcast_grad(g_c * (x_c - t_c) / denom, x.shape)
            if narrow:
                dx = dx.cast(x.dtype)
        dt = None
        if not target.is_stop_grad():
            log_input = jt.maximum(jt.log(jt.maximum(x_c, 1e-44)), -100.0)
            log_inverse = jt.maximum(jt.log(jt.maximum(omx, 1e-44)), -100.0)
            dt = _reduce_broadcast_grad(g_c * (log_inverse - log_input), target.shape)
            if _jittor_dtype_name(dt.dtype) != _jittor_dtype_name(target.dtype):
                dt = dt.cast(target.dtype)
        return dx, dt


class _StableSoftplusNeg(jt.Function):
    """Numerically stable ``log(1 + exp(-x))`` with smooth analytical derivative at ``x == 0``."""

    def _run_call(self, x):
        self.saved_x = jt.ops.reshape(x, x.shape)
        return super()._run_call(x)

    def execute(self, x):
        max_val = jt.maximum(-x, 0.0)
        return max_val + jt.log1p((-jt.abs(x)).exp())

    def grad(self, g):
        return -g * jt.sigmoid(-self.saved_x)


def binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None,
                        reduction="mean"):
    """Binary cross entropy for probabilities in ``[0, 1]``."""
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    if _jittor_dtype_name(input.dtype) not in ("float16", "bfloat16", "float32", "float64"):
        raise RuntimeError("binary_cross_entropy only supports floating point input")
    if _jittor_dtype_name(target.dtype) != _jittor_dtype_name(input.dtype):
        raise RuntimeError("Found dtype %s but expected %s" % (_jittor_dtype_name(target.dtype).title(), _jittor_dtype_name(input.dtype).title()))
    # PyTorch 2.11 CUDA uses a device-side assert for BCE range violations,
    # so retain the eager host check only on CPU.
    if getattr(input, "is_cuda", False) is False:
        if bool((input < 0).any()) or bool((input > 1).any()):
            raise RuntimeError("all elements of input should be between 0 and 1")
        if bool((target < 0).any()) or bool((target > 1).any()):
            raise RuntimeError("all elements of target should be between 0 and 1")
    if weight is None:
        res = _try_backend_loss(input, target, 2, 1.0, _RED_MODE[reduction])
        if res is not None:
            return res
    fast = try_dispatch("nn.binary_cross_entropy", input, target, weight=weight, reduction=reduction)
    if fast is not None:
        return fast
    if not isinstance(target, jt.Var):
        target = jt.array(target, dtype=input.dtype)
    loss = _BinaryCrossEntropy.apply(input, target)
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def kl_div(input, target, size_average=None, reduce=None, reduction="mean",
           log_target=False):
    """Kullback-Leibler divergence with Torch-compatible reductions."""
    if size_average is not None or reduce is not None:
        # Legacy flags choose the kernel reduction, but the original string
        # still controls PyTorch's subsequent division by the batch size.
        mode = _legacy_reduction(reduction, size_average, reduce)
        result = kl_div(input, target, reduction=mode, log_target=log_target)
        return result / input.shape[0] if reduction == "batchmean" and input.ndim else result
    allowed = _REDUCTIONS + ("batchmean",)
    _check_reduction(reduction, allowed)
    if reduction != "batchmean" or (input.ndim >= 1 and input.shape[0] > 0):
        res = _try_backend_loss(input, target, 6 if log_target else 5, 1.0, _KL_RED_MODE[reduction])
        if res is not None:
            return res
    if log_target:
        loss = jt.exp(target) * (target - input)
    else:
        from ..._core.var import device_scope_like
        if not isinstance(target, jt.Var):
            with device_scope_like(input, prefer_reference=True):
                target = jt.array(target, dtype=input.dtype)
        with device_scope_like(input, prefer_reference=True):
            zero_t = target == 0
            safe_x = jt.ternary(zero_t & jt.isinf(input), jt.zeros_like(input), input)
            xlogy_tt = jt.ternary(zero_t, jt.zeros_like(target), target * jt.log(target))
            loss = xlogy_tt - target * safe_x
    if reduction == "batchmean":
        return loss.sum() if input.ndim == 0 else loss.sum() / input.shape[0]
    return _reduce(loss, reduction, allowed)


def margin_ranking_loss(input1, input2, target, margin=0.0,
                        size_average=None, reduce=None, reduction="mean"):
    from ..._core.var import device_scope_like
    if input1.ndim != input2.ndim or input1.ndim != target.ndim:
        raise RuntimeError("margin_ranking_loss : All input tensors should have same dimension")
    raw = -target * (input1 - input2) + margin
    with device_scope_like(raw, prefer_reference=True):
        loss = jt.ternary(raw < 0.0, jt.zeros_like(raw).stop_grad(), raw)
    reduction = _legacy_reduction(reduction, size_average, reduce)
    return _reduce(loss, reduction)


def cosine_embedding_loss(input1, input2, target, margin=0.0,
                          size_average=None, reduce=None, reduction="mean"):
    from ..._core.var import device_scope_like
    if not isinstance(input1, jt.Var):
        input1 = jt.array(input1)
    with device_scope_like(input1, prefer_reference=True):
        if not isinstance(input2, jt.Var):
            input2 = jt.array(input2, dtype=input1.dtype)
        if not isinstance(target, jt.Var):
            target = jt.array(target)
        prod = input1 * input2
        dim = 0 if prod.ndim == 1 else 1
        eps = 1e-12
        prod_sum = prod.sum(dim=dim)
        mag_sq1 = (input1 * input1).sum(dim=dim) + eps
        mag_sq2 = (input2 * input2).sum(dim=dim) + eps
        cosine = prod_sum / jt.sqrt(mag_sq1 * mag_sq2)
        neg_raw = cosine - margin
        zeros = jt.zeros_like(cosine)
        neg_loss = jt.ternary(neg_raw < 0.0, zeros, neg_raw)
        loss = jt.ternary(
            target == 1,
            1.0 - cosine,
            jt.ternary(target == -1, neg_loss, zeros),
        )
    reduction = _legacy_reduction(reduction, size_average, reduce)
    return _reduce(loss, reduction)


def gaussian_nll_loss(input, target, var, full=False, eps=1e-6, reduction="mean"):
    if reduction not in _REDUCTIONS:
        raise ValueError(f"{reduction} is not valid")
    # PyTorch 2.11 raises ValueError synchronously for negative variance on CPU and CUDA.
    if isinstance(var, jt.Var) and bool((var < 0).any()):
        raise ValueError("var has negative entry/entries")
    if isinstance(var, jt.Var) and var.shape != input.shape:
        if tuple(var.shape) == tuple(input.shape[:-1]):
            var = var.unsqueeze(-1)
        elif (var.ndim != input.ndim or
              [v for v, d in zip(var.shape, input.shape) if v != d] != [1]):
            raise ValueError("var is of incorrect size")
    # Match PyTorch: clamp variance at eps in forward while preserving unit
    # derivative with respect to `var` even where `var < eps`.
    clamped = jt.maximum(var, eps)
    variance = var + (clamped - var).detach()
    loss = 0.5 * (jt.log(variance) + (input - target) ** 2 / variance)
    if full:
        loss = loss + 0.5 * 1.8378770664093453
    return _reduce(loss, reduction)


def nll_loss(output,target,weight=None,ignore_index=-100,reduction='mean'):
    _check_reduction(reduction)
    if _jittor_dtype_name(target.dtype) not in ("int64",):
        raise RuntimeError("expected scalar type Long but found %s" % _jittor_dtype_name(target.dtype).title())
    if output.ndim >= 3:
        expected_target = (int(output.shape[0]),) + tuple(int(s) for s in output.shape[2:])
        if tuple(int(s) for s in target.shape) != expected_target:
            raise jt.JittorShapeError(
                f"nll_loss expects target shape {expected_target} for output shape {tuple(output.shape)}, "
                f"got {tuple(target.shape)}"
            )
        n_classes = int(output.shape[1])
        perm = [0] + list(range(2, output.ndim)) + [1]
        flat_out = output.permute(*perm).reshape((-1, n_classes))
        flat_tgt = target.reshape((-1,))
        res = nll_loss(flat_out, flat_tgt, weight=weight, ignore_index=ignore_index, reduction=reduction)
        if reduction == "none":
            return res.reshape(target.shape)
        return res
    if output.ndim == 1 and target.ndim == 0:
        res = nll_loss(
            output.unsqueeze(0), target.unsqueeze(0),
            weight=weight, ignore_index=ignore_index, reduction=reduction,
        )
        return res.reshape(()) if reduction == "none" else res
    if output.ndim == 0:
        raise jt.JittorShapeError("nll_loss expects an output with at least one dimension")
    rows = 1 if output.ndim == 1 else output.shape[0]
    if target.ndim != 1 or target.shape[0] != rows:
        raise jt.JittorShapeError(
            f"nll_loss expects one target per row, got target shape {tuple(target.shape)} "
            f"for output shape {tuple(output.shape)}"
        )
    n_classes = output.shape[-1]
    if weight is not None and (weight.ndim != 1 or weight.shape[0] != n_classes):
        raise jt.JittorShapeError(
            f"nll_loss weight must have shape ({n_classes},), got {tuple(weight.shape)}"
        )
    if (isinstance(output, jt.Var) and isinstance(target, jt.Var)
            and output.ndim == 2 and output.shape[0] > 0 and output.shape[1] > 0
            and reduction in _RED_MODE):
        if _ORIG_NLL_CUDA is None:
            _ensure_canonical_loss_cuda()
        if _loss_cuda_is_canonical("nn.nll_loss", _ORIG_NLL_CUDA):
            if weight is None:
                res = _BACKEND_NLL_LOSS(output, target, int(ignore_index), _RED_MODE[reduction])
                if res is not None:
                    return res
            elif isinstance(weight, jt.Var) and weight.ndim == 1:
                res = _BACKEND_NLL_LOSS(output, target, weight, int(ignore_index), _RED_MODE[reduction])
                if res is not None:
                    return res
    _ensure_cuda_loss_kernels()
    fast = try_dispatch("nn.nll_loss", output, target, weight=weight,
                        ignore_index=ignore_index, reduction=reduction)
    if fast is not None:
        return fast
    if n_classes == 0:
        if target.numel() > 0 and bool((target != ignore_index).any()):
            raise IndexError("Target is out of bounds for nll_loss with 0 classes")
        zero_anchor = (output * 0).sum()
        loss = jt.zeros_like(target).cast(output.dtype) + zero_anchor
        if reduction == "mean":
            return loss.sum() / jt.zeros((), dtype=output.dtype)
        if reduction == "sum":
            return loss.sum()
        return loss
    # reindex fills out-of-range reads with zero and ordinary indexing wraps
    # negative labels. Neither should silently change the loss.
    # Both the class table and its out-of-bounds sentinel need to fit.
    if _jittor_dtype_name(target.dtype) in ("int8", "uint8", "int16", "uint16"):
        target = target.int32()
    target = _checked_class_target(target, n_classes, ignore_index)
    ignored = target == ignore_index
    safe_target = jt.ternary(ignored, jt.zeros_like(target), target)
    if weight is None:
        row_weight = jt.ternary(
            ignored, jt.zeros_like(target).float32(), jt.ones_like(target).float32()
        )
    else:
        row_weight = jt.ternary(
            ignored, jt.zeros_like(target).cast(weight.dtype), weight[safe_target]
        )
    active = row_weight != 0
    if output.ndim == 2:
        picked = output.reindex([output.shape[0]], ["i0", "@e0(i0)"], extras=[safe_target])
        raw_loss = -picked * row_weight
        loss = jt.ternary(active, raw_loss, jt.zeros_like(raw_loss))
    else:
        picked = output[safe_target[0]]
        w0 = row_weight[0]
        raw_loss = -picked * w0
        loss = jt.ternary(w0 != 0, raw_loss, jt.zeros_like(raw_loss))
    if reduction == "mean":
        return loss.sum() / row_weight.sum()
    if reduction == "sum":
        return loss.sum()
    return loss


def binary_cross_entropy_with_logits(output, target, weight=None, pos_weight=None, size_average=True, reduction=None):
    if not (target.shape == output.shape):
        raise ValueError(f"Target size ({target.shape}) must be the same as output size ({output.shape})")

    from jittor._runtime.amp_context import torch_autocast_active_for
    if (torch_autocast_active_for(output)
            and any(_is_half_var(v) for v in (output, target, weight, pos_weight))):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return binary_cross_entropy_with_logits(
                _to_fp32_if_half(output), _to_fp32_if_half(target),
                weight=_to_fp32_if_half(weight), pos_weight=_to_fp32_if_half(pos_weight),
                size_average=size_average, reduction=reduction)

    eff_reduction = reduction if reduction is not None else ("mean" if size_average else "sum")
    if eff_reduction in _REDUCTIONS:
        if weight is None and pos_weight is None:
            res = _try_backend_loss(output, target, 7, 1.0, _RED_MODE[eff_reduction])
            if res is not None:
                return res
            _ensure_cuda_loss_kernels()
        fast = try_dispatch("nn.bce_with_logits", output, target,
                            weight=weight, pos_weight=pos_weight, reduction=eff_reduction)
        if fast is not None:
            return fast

    # The stable formula below is exact for any FINITE logit, but literal +/-inf
    # (e.g. Grounding-DINO's ContrastiveEmbed masks padding logits with -inf) makes
    # (1-target)*(-inf) and inf-inf produce NaN. Only clamp non-finite entries so
    # large finite wrong-sign logits retain accurate loss and non-zero gradients.
    clamped = jt.minimum(jt.maximum(output, -50.0), 50.0)
    output = jt.ternary(jt.isfinite(output), output, clamped)
    softplus_neg = _StableSoftplusNeg.apply(output)
    if pos_weight is not None:
        log_weight = (pos_weight-1)*target + 1
        loss = (1-target)*output + log_weight * softplus_neg
    else:
        loss = (1-target)*output + softplus_neg
    if weight is not None:
        loss *=weight

    # torch supports reduction='none'/'sum'/'mean'; the original only had the
    # size_average bool (no per-element 'none'). When reduction is given it wins.
    if reduction is not None:
        return _reduce(loss, reduction)
    return loss.mean() if size_average else loss.sum()
