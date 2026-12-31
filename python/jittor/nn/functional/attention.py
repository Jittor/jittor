"""Canonical scaled dot-product attention."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from contextlib import nullcontext
import math

import jittor as jt
from jittor._core.flags import _output_requires_grad
from jittor._runtime.dispatch import dispatch_context, select_kernel, try_dispatch


def _attention_bias(scores, attn_mask, is_causal):
    """``scores`` with the masks applied as ``-inf`` / additive terms."""
    if is_causal:
        query_length, source_length = int(scores.shape[-2]), int(scores.shape[-1])
        causal = _make_on_device(
            scores,
            lambda: jt.triu(jt.ones((query_length, source_length), dtype="bool"), diagonal=1),
        )
        neg_inf = _make_on_device(
            scores,
            lambda: jt.array(float("-inf")).cast(scores.dtype),
        )
        scores = jt.ternary(causal, neg_inf.broadcast(scores.shape), scores)
    if attn_mask is not None:
        if _jittor_dtype_name(attn_mask.dtype) == "bool":
            neg_inf = _make_on_device(
                scores,
                lambda: jt.array(float("-inf")).cast(scores.dtype),
            )
            scores = jt.ternary(attn_mask, scores, neg_inf.broadcast(scores.shape))
        else:
            scores = scores + attn_mask.cast(scores.dtype)
    return scores


#: The mask whose causal verdict `_exactly_causal` last computed: (key, verdict).
_EXACT_CAUSAL = (None, False)


def _make_on_device(ref, factory):
    """Construct a helper tensor via ``factory()`` on ``ref``'s backend/device."""
    if ref._is_meta:
        from jittor._core.var import device_scope_like
        with device_scope_like(ref):
            return factory()
    ctx = dispatch_context(ref)
    cur = dispatch_context()
    if cur.backend == ctx.backend and (ctx.device_id < 0 or cur.device_id == ctx.device_id):
        return factory()
    from jittor._core.var import device_scope_like
    flag_scope = getattr(jt, "flag_scope", None)
    if ctx.backend == "cpu":
        if flag_scope is not None:
            with flag_scope(use_cuda=0), device_scope_like(ref, prefer_reference=True):
                out = factory()
                cpu_fn = getattr(out, "cpu", None)
                return cpu_fn() if cpu_fn is not None else out
        return factory()
    if ctx.backend in ("cuda", "rocm") and flag_scope is not None:
        with flag_scope(use_cuda=1), device_scope_like(ref, prefer_reference=True):
            out = factory()
            to_device = getattr(out, "to_device", None)
            if to_device is not None and ctx.device_id >= 0:
                if (getattr(out, "placement_backend", -1) <= 0
                        or getattr(out, "device_id", -1) != ctx.device_id):
                    out = to_device(ctx.device_id)
            return out
    out = factory()
    to_device = getattr(out, "to_device", None)
    if to_device is not None and ctx.device_id >= 0 and getattr(out, "device_id", -1) != ctx.device_id:
        out = to_device(ctx.device_id)
    return out


def _exactly_causal(mask, query_length, source_length, batch=1):
    """Whether `mask` is literally the causal keep-mask.

    Transformers builds a ``[1, 1, lq, lk]`` boolean causal mask and hands a
    view of it to every layer; a mask carrying one block per batch is the same
    statement when every block matches. A fused kernel reads either as
    ``is_causal``; handed the mask instead, it splits the work into gemms plus
    a score-sized bias. The check is exact -- every block has to equal
    ``tril(ones)`` -- so a padded or differently laid out mask keeps the
    general path.
    """
    if _jittor_dtype_name(mask.dtype) != "bool":
        return False
    if len(mask.shape) != 4 or query_length != source_length or query_length < 2:
        return False
    blocks = int(mask.shape[0])
    if int(mask.shape[1]) != 1 or blocks not in (1, int(batch)):
        return False
    if int(mask.shape[-2]) != query_length or int(mask.shape[-1]) != source_length:
        return False
    mask = _skip_clones(mask)

    def _cache_key():
        base = mask._view_base_id() if mask._is_view() else -1
        sv = mask._saved_storage_version()
        ver = tuple(sv[1:]) if base >= 0 and len(sv) >= 3 else tuple(sv)
        return (base, mask.var_ptr if base < 0 else 0, tuple(mask.shape),
                mask._storage_offset(), tuple(mask._storage_strides()), ver)

    global _EXACT_CAUSAL
    try:
        key = _cache_key()
    except (AttributeError, RuntimeError, TypeError):
        key = None
    cached_key, cached_verdict = _EXACT_CAUSAL
    if key is not None and cached_key == key:
        return cached_verdict
    with jt.no_grad():
        expected = _make_on_device(
            mask,
            lambda: jt.tril(jt.ones((query_length, source_length), dtype="bool")),
        )
        blocks_value = mask.reshape((blocks, query_length, source_length))
        if blocks == 1:
            verdict = bool(
                (blocks_value.reshape((query_length, source_length)) == expected).all().item()
            )
        else:
            verdict = bool(
                (blocks_value == expected.broadcast(blocks_value.shape)).all().item()
            )
    try:
        key = _cache_key()
    except (AttributeError, RuntimeError, TypeError):
        key = None
    if key is not None:
        _EXACT_CAUSAL = (key, verdict)
    return verdict


def _exactly_causal_traced(mask, query_length, source_length, batch=1, *, pure_const=False):
    """Check whether `mask` is literally causal using a guarded StepCapture predicate."""
    if _jittor_dtype_name(mask.dtype) != "bool":
        return False
    if len(mask.shape) != 4 or query_length != source_length or query_length < 2:
        return False
    blocks = int(mask.shape[0])
    if int(mask.shape[1]) != 1 or blocks not in (1, int(batch)):
        return False
    if int(mask.shape[-2]) != query_length or int(mask.shape[-1]) != source_length:
        return False
    from jittor._runtime.step_capture import guarded_predicate
    with jt.no_grad():
        expected = _make_on_device(
            mask,
            lambda: jt.tril(jt.ones((query_length, source_length), dtype="bool")),
        )
        blocks_value = mask.reshape((blocks, query_length, source_length))
        if blocks == 1:
            expr = (blocks_value.reshape((query_length, source_length)) == expected).all()
        else:
            expr = (blocks_value == expected.broadcast(blocks_value.shape)).all()
    if pure_const:
        res = expr._step_guarded_predicate(-1)
        if res is None or len(res[1]) != 0:
            return False
        return bool(res[0])
    verdict = guarded_predicate(expr)
    return bool(verdict) if verdict is not None else False


def causal_mask_rewrite(query, key, attn_mask, is_causal):
    """Whether this call's mask should be handed on as ``is_causal``.

    The verdict costs one host read of a mask that a decoder rebuilds every
    step. Outside a capture that is cheap and buys a fused causal kernel.
    Inside an active StepCapture, evaluate it only through a guarded
    predicate over constants and pre-trace leaves (or strictly constant
    expressions with zero leaves when training) so any dynamic mask input
    stays on the general path and any mutated pre-trace leaf invalidates the
    capture cleanly.
    """
    if attn_mask is None or is_causal:
        return False
    if len(query.shape) != 4 or len(key.shape) != 4:
        return False
    if dispatch_context().backend not in ("cuda", "rocm", "cpu"):
        return False
    # The guarded predicate may execute a reduction and read its result.
    # Only the Python step trace (before stream recording) can do that safely.
    if jt.core.graph_capture_active():
        return False
    from jittor._runtime import graph_replay, step_capture
    if bool(graph_replay._TRACING[0]):
        terms = graph_replay._current_trace_mask_terms()
        if terms is None:
            return False
        q_len, k_len, batch = int(query.shape[-2]), int(key.shape[-2]), int(query.shape[0])
        ver = tuple(attn_mask._host_cache_version())
        cache_key = ("causal", ver, q_len, k_len, batch) if ver else None
        if cache_key is not None:
            cached = terms.get(cache_key)
            if cached is not None:
                return cached
        verdict = _exactly_causal_traced(
            attn_mask, q_len, k_len, batch, pure_const=True)
        if cache_key is not None:
            terms[cache_key] = verdict
        return verdict
    if step_capture.tracing():
        cap = step_capture._ACTIVE
        if cap is None:
            return False
        q_len, k_len, batch = int(query.shape[-2]), int(key.shape[-2]), int(query.shape[0])
        cache_key = ("causal", attn_mask.var_ptr, q_len, k_len, batch)
        cached = cap.mask_terms.get(cache_key)
        if cached is not None:
            return cached
        verdict = _exactly_causal_traced(
            attn_mask, q_len, k_len, batch, pure_const=(cap.scalar_epoch is None))
        cap.mask_terms[cache_key] = verdict
        return verdict
    return _exactly_causal(attn_mask, int(query.shape[-2]), int(key.shape[-2]),
                           int(query.shape[0]))


#: The mask whose padded-tail causal verdict `_exactly_padded_causal` last computed.
_EXACT_PADDED_CAUSAL = (None, False)


def _padded_causal_expr(mask, query_length, source_length, batch):
    blocks = int(mask.shape[0])
    expected = _make_on_device(
        mask,
        lambda: jt.tril(jt.ones((query_length, query_length), dtype="bool")),
    )
    prefix = mask[:, :, :, :query_length].reshape((blocks, query_length, query_length))
    suffix = mask[:, :, :, query_length:]
    if blocks == 1:
        prefix_ok = (prefix.reshape((query_length, query_length)) == expected).all()
    else:
        prefix_ok = (prefix == expected.broadcast(prefix.shape)).all()
    return prefix_ok & jt.logical_not(suffix.any())


def _exactly_padded_causal(mask, query_length, source_length, batch=1):
    """Whether a rectangular [1|B, 1, Lq, Lk] (Lq < Lk) bool mask is [tril(Lq), False]."""
    if _jittor_dtype_name(mask.dtype) != "bool":
        return False
    if len(mask.shape) != 4 or query_length < 2 or source_length <= query_length:
        return False
    blocks = int(mask.shape[0])
    if int(mask.shape[1]) != 1 or blocks not in (1, int(batch)):
        return False
    if int(mask.shape[-2]) != query_length or int(mask.shape[-1]) != source_length:
        return False
    mask = _skip_clones(mask)

    def _cache_key():
        base = mask._view_base_id() if mask._is_view() else -1
        sv = mask._saved_storage_version()
        ver = tuple(sv[1:]) if base >= 0 and len(sv) >= 3 else tuple(sv)
        return (base, mask.var_ptr if base < 0 else 0, tuple(mask.shape),
                mask._storage_offset(), tuple(mask._storage_strides()), ver)

    global _EXACT_PADDED_CAUSAL
    try:
        key = _cache_key()
    except (AttributeError, RuntimeError, TypeError):
        key = None
    cached_key, cached_verdict = _EXACT_PADDED_CAUSAL
    if key is not None and cached_key == key:
        return cached_verdict
    with jt.no_grad():
        verdict = bool(_padded_causal_expr(mask, query_length, source_length, batch).item())
    try:
        key = _cache_key()
    except (AttributeError, RuntimeError, TypeError):
        key = None
    if key is not None:
        _EXACT_PADDED_CAUSAL = (key, verdict)
    return verdict


def _exactly_padded_causal_traced(mask, query_length, source_length, batch=1, *, pure_const=False):
    if _jittor_dtype_name(mask.dtype) != "bool":
        return False
    if len(mask.shape) != 4 or query_length < 2 or source_length <= query_length:
        return False
    blocks = int(mask.shape[0])
    if int(mask.shape[1]) != 1 or blocks not in (1, int(batch)):
        return False
    if int(mask.shape[-2]) != query_length or int(mask.shape[-1]) != source_length:
        return False
    from jittor._runtime.step_capture import guarded_predicate
    with jt.no_grad():
        expr = _padded_causal_expr(mask, query_length, source_length, batch)
    if pure_const:
        res = expr._step_guarded_predicate(-1)
        if res is None or len(res[1]) != 0:
            return False
        return bool(res[0])
    verdict = guarded_predicate(expr)
    return bool(verdict) if verdict is not None else False


def padded_causal_mask_rewrite(query, key, attn_mask, is_causal, value=None):
    """Whether a rectangular bool mask is causal on ``[:Lq]`` and all-False on ``[Lq:]``.

    Static KV-cache prefill passes ``K, V`` of shape ``[B, H, max_cache_len, D]``
    with a ``[1|B, 1, Lq, max_cache_len]`` mask whose ``[:Lq]`` prefix is lower
    triangular and whose tail ``[Lq:]`` is masked out. Slicing ``K, V`` to ``[:Lq]``
    and setting ``is_causal=True`` lets prefill use fused BF16/FP16 Flash/cuDNN
    attention instead of FP32 composite math attention.
    """
    if attn_mask is None or is_causal:
        return False
    if len(query.shape) != 4 or len(key.shape) != 4:
        return False
    q_len, k_len = int(query.shape[-2]), int(key.shape[-2])
    if q_len < 2 or k_len <= q_len:
        return False
    if value is not None:
        if len(value.shape) != 4 or int(value.shape[-2]) != k_len:
            return False
    if dispatch_context().backend not in ("cuda", "rocm", "cpu"):
        return False
    if jt.core.graph_capture_active():
        return False
    from jittor._runtime import graph_replay, step_capture
    batch = int(query.shape[0])
    if bool(graph_replay._TRACING[0]):
        terms = graph_replay._current_trace_mask_terms()
        if terms is None:
            return False
        ver = tuple(attn_mask._host_cache_version())
        cache_key = ("padded_causal", ver, q_len, k_len, batch) if ver else None
        if cache_key is not None:
            cached = terms.get(cache_key)
            if cached is not None:
                return cached
        verdict = _exactly_padded_causal_traced(
            attn_mask, q_len, k_len, batch, pure_const=True)
        if cache_key is not None:
            terms[cache_key] = verdict
        return verdict
    if step_capture.tracing():
        cap = step_capture._ACTIVE
        if cap is None:
            return False
        cache_key = ("padded_causal", attn_mask.var_ptr, q_len, k_len, batch)
        cached = cap.mask_terms.get(cache_key)
        if cached is not None:
            return cached
        verdict = _exactly_padded_causal_traced(
            attn_mask, q_len, k_len, batch, pure_const=(cap.scalar_epoch is None))
        cap.mask_terms[cache_key] = verdict
        return verdict
    return _exactly_padded_causal(attn_mask, q_len, k_len, batch)


def _product(a, b, trans_a=False, trans_b=False):
    """``a @ b`` reading either operand transposed in place.

    ``matmul`` folds a transpose into the kernel only when it is a view of a
    stored tensor; the probabilities and score gradients below are
    intermediates, and their ``.transpose(-2, -1)`` became a full copy of an
    ``Lq x Lk`` matrix on every call -- 2.5 ms of a 21 ms attention step at
    4096 tokens. The batched kernel takes the flags directly, as matmul's own
    backward does.
    """
    if len(a.shape) == len(b.shape) >= 3 and a.shape[:-2] == b.shape[:-2]:
        kernel = select_kernel("batched_matmul", a, b, trans_a, trans_b)
        if kernel is not None:
            return kernel(a, b, trans_a, trans_b)
    return jt.nn.matmul(
        a.transpose(-2, -1) if trans_a else a, b.transpose(-2, -1) if trans_b else b
    )


def _softmax_precision(x):
    """``x`` at least float32: half precision widens, float64 keeps its own.

    The softmax and its gradient row sums are what float16 cannot hold, so
    they are taken in float32. That used to be an unconditional
    ``.float32()``, which narrowed float64 attention to float32: its forward
    agreed with a float64 reference to only ~1e-7, and gradcheck, which
    differentiates numerically at float64 step sizes, failed outright.
    """
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        return x.float32()
    return x


def _opmath_scope(query):
    # Explicit FP32 operands must stay FP32 inside a caller's autocast region.
    # Float32/64 attention keeps its existing policy and implementation.
    return (
        jt.flag_scope(amp_reg=jt.amp_flags.disabled)
        if _jittor_dtype_name(query.dtype) in ("float16", "bfloat16")
        else nullcontext()
    )


def _attention_scale_factors(query, scale):
    # Balance expanding FP32 scales: applying the whole scale to Q can
    # overflow even when the scaled dot product is finite. Preserve the
    # usual shrinking scale and wider arithmetic's existing scalar path.
    if _jittor_dtype_name(query.dtype) == "float32" and abs(scale) > 1.0:
        root = math.sqrt(abs(scale))
        return (-root if scale < 0 else root), root
    return scale, 1.0


def _attention_probabilities(query, key, attn_mask, is_causal, scale):
    """Softmax over keys, in float32 or wider."""
    query, key = _softmax_precision(query), _softmax_precision(key)
    query_scale, key_scale = _attention_scale_factors(query, scale)
    scores = _product(query * query_scale,
                      key if key_scale == 1.0 else key * key_scale, trans_b=True)
    scores = _attention_bias(_softmax_precision(scores), attn_mask, is_causal)
    if 0 in scores.shape:
        return scores
    top = scores.max([-1], keepdims=True)
    top = jt.ternary(jt.isinf(top), jt.zeros_like(top), top)
    weights = (scores - top).exp()
    total = weights.sum([-1], keepdims=True)
    # A fully masked row is all zeros here; dividing by 1 keeps it so.
    return weights / jt.ternary(total > 0, total, jt.ones_like(total))


def _attention_gradients(query, key, value, probabilities, grad_out, scale, *,
                         rounded_output=None, return_score_gradients=False):
    """Native attention backward, optionally preserving fused BF16 rounding.

    Short fused BF16 attention forms the softmax row term from its rounded
    output and rounds dS before the Q/K products. Scaling those FP32 products
    afterwards preserves the unscaled dS quantization boundary. This option
    belongs only to the explicitly admitted reduced-precision provider;
    ordinary opmath and its higher derivatives keep their original formula.
    """
    wide_query, wide_key, wide_value = (
        _softmax_precision(tensor) for tensor in (query, key, value)
    )
    if rounded_output is not None:
        grad_out = grad_out.cast(query.dtype)
    grad_out = grad_out.cast(wide_value.dtype)
    if rounded_output is None:
        grad_value = _product(probabilities, grad_out, trans_a=True)
    else:
        grad_value = _product(
            _softmax_precision(probabilities.cast(query.dtype)), grad_out, trans_a=True
        )
    grad_prob = _product(grad_out, wide_value, trans_b=True)
    if rounded_output is None:
        row = (probabilities * grad_prob).sum([-1], keepdims=True)
    else:
        row = (grad_out * _softmax_precision(rounded_output)).sum([-1], keepdims=True)
    grad_scores = probabilities * (grad_prob - row)
    if rounded_output is None:
        query_scale, key_scale = _attention_scale_factors(wide_query, scale)
        scaled_key = wide_key if key_scale == 1.0 else wide_key * key_scale
        grad_query = _product(grad_scores, scaled_key) * query_scale
        grad_key = _product(grad_scores, wide_query * query_scale, trans_a=True)
        if key_scale != 1.0:
            grad_key = grad_key * key_scale
    else:
        grad_scores = _softmax_precision(grad_scores.cast(query.dtype))
        grad_query = _product(grad_scores, wide_key) * scale
        grad_key = _product(grad_scores, wide_query, trans_a=True) * scale
    if tuple(int(s) for s in grad_query.shape) != tuple(int(s) for s in query.shape):
        grad_query = _reduce_broadcast_gradient(grad_query, query.shape)
    if tuple(int(s) for s in grad_key.shape) != tuple(int(s) for s in key.shape):
        grad_key = _reduce_broadcast_gradient(grad_key, key.shape)
    if tuple(int(s) for s in grad_value.shape) != tuple(int(s) for s in value.shape):
        grad_value = _reduce_broadcast_gradient(grad_value, value.shape)
    result = (grad_query.cast(query.dtype), grad_key.cast(key.dtype), grad_value.cast(value.dtype))
    if return_score_gradients:
        return result, grad_scores
    return result


def _reduce_broadcast_gradient(gradient, shape):
    """Sum ``gradient`` over the axes a broadcast expanded to reach ``shape``."""
    shape = tuple(int(size) for size in shape)
    while len(gradient.shape) > len(shape):
        gradient = gradient.sum(0)
    for axis, size in enumerate(shape):
        if size == 1 and int(gradient.shape[axis]) != 1:
            gradient = gradient.sum(axis, keepdims=True)
    return gradient


class _MemoryEfficientAttention(jt.Function):
    """Attention whose backward recomputes the probabilities.

    The composite below keeps the ``[..., Lq, Lk]`` softmax for its backward,
    and autodiff keeps the scores that produced it: one attention call at the
    SD1.5 UNet's 64x64 resolution (4096 tokens, 8 heads) retained 522 MB
    after its forward and peaked at 1.5 GB in its backward, where PyTorch's
    memory-efficient kernel retains 5 MB. Five such layers per forward is how
    an SD1.5 UNet training step ran out of a 24 GB card PyTorch trains it on
    in 17 GB. Here the forward keeps q, k, v and the output; the backward
    recomputes the probabilities from q and k, and holds the ``Lq x Lk``
    tensors only while that one layer's gradient is computed.

    The softmax is built from max/exp/sum ops rather than the backend's fused
    softmax kernel the composite uses. The kernel is faster in isolation, but
    it is opaque to fusion, so its input and output are both materialized;
    with it the SD1.5 UNet step peaked at 21.1 GB and ran out of the card
    again, against 20.2 GB and a 5% faster step without it.

    Rows every key is masked out of produce 0, as the composite's
    ``zero_all_neg_inf`` softmax does, and get zero gradient.
    """

    def _run_call(self, query, key, value, *args, **kw):
        # Function tapes its inputs for the custom first backward. Recompute
        # from the original inputs so that this backward remains connected
        # when the caller differentiates it a second time.
        # Raw reshape makes a stable, differentiable holder without the
        # public view's assignment-replay metadata. Rebinding the caller's
        # holder must not change the inputs used to recompute this forward.
        self.saved = tuple(jt.ops.reshape(tensor, tensor.shape) for tensor in (query, key, value))
        return super()._run_call(query, key, value, *args, **kw)

    def execute(self, query, key, value, attn_mask, is_causal, scale):
        self.attn_mask, self.is_causal, self.scale = attn_mask, is_causal, scale
        with _opmath_scope(query):
            out = _product(self._probabilities(query, key), _softmax_precision(value))
            return out.cast(query.dtype)

    def _probabilities(self, query, key):
        return _attention_probabilities(query, key, self.attn_mask, self.is_causal, self.scale)

    def grad(self, grad_out):
        query, key, value = self.saved
        with _opmath_scope(query):
            probabilities = self._probabilities(query, key)
            result, score_gradients = _attention_gradients(
                query, key, value, probabilities, grad_out, self.scale,
                return_score_gradients=True,
            )
        # An additive floating mask participates in the scores, so its
        # gradient is the score gradient reduced over the dimensions the
        # broadcast expanded. A boolean mask selects, not adds, and carries no
        # gradient (Torch returns None for it as well).
        grad_mask = None
        if self.attn_mask is not None and _jittor_dtype_name(self.attn_mask.dtype) != "bool":
            grad_mask = _reduce_broadcast_gradient(
                score_gradients, self.attn_mask.shape).cast(self.attn_mask.dtype)
        return result + (grad_mask, None, None)

def _expand_heads(query, tensor, name):
    """`tensor` with each head repeated to match `query`'s head count."""
    query_heads, heads = int(query.shape[-3]), int(tensor.shape[-3])
    if heads == query_heads:
        return tensor
    if heads <= 0 or query_heads % heads != 0:
        raise RuntimeError("%s heads must divide query heads for GQA" % name)
    return tensor.repeat_interleave(query_heads // heads, dim=-3)


def _shape(tensor):
    return tuple(int(size) for size in tensor.shape)


def _skip_clones(var):
    """Unwrap pending zero-copy ``clone`` nodes without dropping a grad barrier."""
    flags = getattr(jt, "flags", None)
    no_grad = bool(getattr(flags, "no_grad", False))
    # Native detach() attaches a grad barrier to the producing clone op while
    # leaving the output Var is_stop_grad() False, so never unwrap clone ops
    # when autograd is active.
    if not no_grad:
        return var
    while (
        getattr(var, "_producer_name", None) is not None
        and not var.is_finished
        and var._producer_name() == "clone"
    ):
        var = var._input(0)
    return var


def _repeated_heads(tensor):
    """``(source, group)`` when `tensor` is a repeat of `source`'s heads still to run.

    Transformers' ``repeat_kv`` -- ``x[:, :, None].expand(b, h, group, s, d)
    .reshape(b, h * group, s, d)`` -- which it calls before attention whenever
    it builds an explicit mask, as it does under ``torch.compile`` or on NPU.
    Read in place, the copy of every key and value head `group` times is never
    made, and the backward does not keep it.
    """
    flags = getattr(jt, "flags", None)
    no_grad = bool(getattr(flags, "no_grad", False))
    orig = tensor
    if not no_grad and getattr(orig, "retains_grad", False):
        return None
    tensor = _skip_clones(tensor)
    while (
        getattr(tensor, "_producer_name", None) is not None
        and not tensor.is_finished
        and tensor._producer_name() == "contiguous"
    ):
        if not no_grad and getattr(tensor, "retains_grad", False):
            return None
        tensor = _skip_clones(tensor._input(0))
    producer_name = getattr(tensor, "_producer_name", None)
    if producer_name is None or tensor.is_finished or producer_name() != "reshape":
        return None
    if not no_grad and getattr(tensor, "retains_grad", False):
        return None
    expanded = _skip_clones(tensor._input(0))
    if expanded.is_finished:
        return None
    if expanded._producer_name() == "contiguous":
        if not no_grad and getattr(expanded, "retains_grad", False):
            return None
        expanded = _skip_clones(expanded._input(0))
        if expanded.is_finished:
            return None
    if expanded._producer_name() != "broadcast_to":
        return None
    if not no_grad and getattr(expanded, "retains_grad", False):
        return None
    shape = _shape(expanded)
    if len(shape) != 5 or _shape(tensor) != (shape[0], shape[1] * shape[2]) + shape[3:]:
        return None
    b, heads, group, length, dim = shape
    unsqueezed = _skip_clones(expanded._input(0))
    while not unsqueezed.is_finished and unsqueezed._producer_name() == "contiguous":
        if not no_grad and getattr(unsqueezed, "retains_grad", False):
            return None
        unsqueezed = _skip_clones(unsqueezed._input(0))
    if _shape(unsqueezed) != (b, heads, 1, length, dim):
        return None
    if not no_grad and getattr(unsqueezed, "retains_grad", False):
        return None
    src = None
    if not unsqueezed.is_finished and unsqueezed._producer_name() in ("getitem", "reshape", "unsqueeze"):
        cand = _skip_clones(unsqueezed._input(0))
        if _shape(cand) == (b, heads, length, dim):
            src = cand
    if src is None:
        src = unsqueezed.reshape((b, heads, length, dim))
    if not no_grad:
        orig_stop = orig.is_stop_grad()
        src_stop = src.is_stop_grad()
        if orig_stop and not src_stop:
            src = src.stop_grad()
        elif not orig_stop and src_stop:
            return None
    return src, group


#: The `nn.fused_attention` kernel that answered the last call this module
#: answered with one, for a caller that remembers the route (the Torch
#: frontend's `scaled_dot_product_attention`); the caller clears it.
LAST_FUSED_KERNEL = [None]
LAST_GROUPED_KERNEL = [None]


def _capture_prefers_batched_fp32(query, key):
    from jittor._runtime import step_capture

    if (not step_capture.active() or len(query.shape) != 4 or len(key.shape) != 4
            or tuple(query.shape[:2]) != tuple(key.shape[:2])):
        return False
    batch, heads, queries, width = (int(size) for size in query.shape)
    keys = int(key.shape[-2])
    scores = batch * heads * queries * keys
    if not (0 < queries and 0 < keys and scores >= (1 << 18)):
        return False
    if max(queries, keys) <= 128 and scores <= (4 << 20):
        return True
    # Dense batched GEMMs can pay for storing the probabilities when the
    # sequences are short relative to the projected features. Cap both that
    # expansion and the absolute size of one FP32 score buffer (128 MiB).
    return max(queries, keys) <= 4 * width and scores <= (32 << 20)


def _scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
    *,
    allow_reduced_precision=False,
    use_fused=True,
):
    """Compute scaled dot-product attention with Torch-compatible masks.

    ``enable_gqa`` lets ``key`` and ``value`` have fewer heads than ``query``,
    as PyTorch's does. A kernel that reads the shared heads in place
    (``nn.fused_attention_gqa``) runs it as it is; otherwise the heads are
    repeated first -- a copy of every key and value head per query head, which
    the backward then keeps.

    ``allow_reduced_precision`` permits a fused backend's low-precision
    probability products on its admitted shapes. The default preserves the
    stricter FP32-opmath policy for small BF16 heads. It does not change the
    precision of the math fallback.
    """
    if type(allow_reduced_precision) is not bool:
        raise TypeError("allow_reduced_precision must be bool")
    if 0 in query.shape or 0 in key.shape or 0 in value.shape:
        use_fused = False
    if use_fused and len(query.shape) == 4 and int(query.shape[2]) == 1:
        decoded = try_dispatch(
            "nn.sdpa_decode",
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )
        if decoded is not None:
            return decoded
    if causal_mask_rewrite(query, key, attn_mask, is_causal):
        # The mask says exactly what `is_causal` says, and a fused kernel runs
        # the latter as one engine call where the former becomes a bias.
        attn_mask, is_causal = None, True
    precision_options = (
        {"allow_reduced_precision": True}
        if allow_reduced_precision
        and not enable_gqa
        and (_jittor_dtype_name(query.dtype) == "bfloat16" or
             (_jittor_dtype_name(query.dtype) == "float16" and
              dispatch_context(query, key, value).backend == "rocm"))
        else {}
    )
    if use_fused and not enable_gqa and len(query.shape) == 4:
        repeated_key, repeated_value = _repeated_heads(key), _repeated_heads(value)
        if (
            repeated_key is not None
            and repeated_value is not None
            and repeated_key[1] == repeated_value[1]
        ):
            fused = try_dispatch(
                "nn.fused_attention_gqa",
                query,
                repeated_key[0],
                repeated_value[0],
                attn_mask=attn_mask,
                dropout_p=float(dropout_p or 0.0),
                is_causal=is_causal,
                scale=scale,
                **precision_options,
            )
            if fused is not None:
                return fused
    grouped_inputs = None
    if enable_gqa and (
        int(key.shape[-3]) != int(query.shape[-3]) or int(value.shape[-3]) != int(query.shape[-3])
    ):
        # The ROCm compact-KV provider has its own validated reduced-precision
        # fused contract. Preserve the older strict GQA policy on other
        # backends, and do not leak this permission into the expanded-head
        # math fallback when the provider declines.
        gqa_precision = (
            {"allow_reduced_precision": True}
            if use_fused and allow_reduced_precision
            and _jittor_dtype_name(query.dtype) in ("float16", "bfloat16")
            and dispatch_context(query, key, value).backend == "rocm"
            else precision_options
        )
        options = dict(attn_mask=attn_mask, dropout_p=float(dropout_p or 0.0),
                       is_causal=is_causal, scale=scale, **gqa_precision)
        grouped_kernel = select_kernel("nn.fused_attention_gqa", query, key, value,
                                       **options) if use_fused else None
        if grouped_kernel is not None:
            fused = grouped_kernel(query, key, value, **options)
            if fused is not None:
                LAST_GROUPED_KERNEL[0] = grouped_kernel
                return fused
        grouped_inputs = (key, value)
        key = _expand_heads(query, key, "key")
        value = _expand_heads(query, value, "value")
    query_dtype = _jittor_dtype_name(query.dtype)
    if (
        _jittor_dtype_name(key.dtype) != query_dtype
        or _jittor_dtype_name(value.dtype) != query_dtype
    ):
        raise RuntimeError("query, key and value must have the same dtype")
    probability = float(dropout_p or 0.0)
    if probability < 0.0 or probability > 1.0:
        raise ValueError("dropout probability must be between 0 and 1")
    if attn_mask is not None:
        # Names are names: `_jittor_dtype_name` of one is itself, and it was
        # asked five more times here on every call.
        mask_dtype = _jittor_dtype_name(attn_mask.dtype)
        if mask_dtype != "bool" and "float" not in mask_dtype:
            raise AssertionError("only bool and floating attention masks are supported")
        if (
            mask_dtype != "bool"
            and mask_dtype != query_dtype
            and not (mask_dtype == "float32" and query_dtype in ("bfloat16", "float16", "float64"))
        ):
            raise RuntimeError("attention mask dtype must match query dtype or be float32")
    fast = try_dispatch(
        "nn.scaled_dot_product_attention",
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=probability,
        is_causal=is_causal,
        scale=scale,
    ) if use_fused else None
    if fast is not None:
        return fast
    # A fused kernel never writes the [..., Lq, Lk] scores to memory; see
    # backends/cuda/kernels/nn/cudnn_attention_cuda.py. It declines what it
    # cannot run, and everything below is the path for that.
    fused_scale = scale
    flags = getattr(jt, "flags", None)
    if use_fused and flags is not None and flags.no_grad and not flags.amp_reg:
        from ._layout import peel_attention_qkv_views
        fused_q, fused_k, fused_v, fused_scale = peel_attention_qkv_views(
            query, key, value, scale
        )
    else:
        fused_q, fused_k, fused_v = query, key, value
    fused_kernel = select_kernel(
        "nn.fused_attention",
        fused_q,
        fused_k,
        fused_v,
        attn_mask=attn_mask,
        dropout_p=probability,
        is_causal=is_causal,
        scale=fused_scale,
        **precision_options,
    ) if use_fused else None
    fused = (
        None
        if fused_kernel is None
        else fused_kernel(
            fused_q,
            fused_k,
            fused_v,
            attn_mask=attn_mask,
            dropout_p=probability,
            is_causal=is_causal,
            scale=fused_scale,
            **precision_options,
        )
    )
    if fused is not None:
        LAST_FUSED_KERNEL[0] = fused_kernel
        return fused
    if grouped_inputs is not None and query_dtype in ("float16", "bfloat16"):
        # Math attention reduces the gradients of shared K/V heads in
        # opmath precision, then casts the reduced result to the input dtype.
        key = _expand_heads(query, _softmax_precision(grouped_inputs[0]), "key")
        value = _expand_heads(query, _softmax_precision(grouped_inputs[1]), "value")
    query_length = int(query.shape[-2])
    head_dim = int(query.shape[-1])
    if int(value.shape[-1]) == 0 or query_length == 0:
        return jt.empty(tuple(query.shape[:-1]) + (int(value.shape[-1]),), dtype=query.dtype)
    scale_factor = (1.0 / math.sqrt(head_dim) if head_dim > 0 else 1.0) if scale is None else scale
    if probability == 0.0 and _output_requires_grad(query, key, value):
        if (use_fused and query_dtype in ("float16", "bfloat16")
                and dispatch_context(query, key, value).backend == "cuda"):
            # The math path widens these operands and builds full score
            # matrices in backward. A CUDA tile can use that opmath dtype
            # without materializing the matrices.
            with _opmath_scope(query):
                out = try_dispatch(
                    "nn.fused_attention",
                    _softmax_precision(query), _softmax_precision(key), _softmax_precision(value),
                    attn_mask=_softmax_precision(attn_mask) if attn_mask is not None else None,
                    is_causal=is_causal, scale=scale,
                )
            if out is not None:
                return out.cast(query_dtype)
        # Short bounded FP32 captured steps intentionally decline tiled
        # `fused_attention_f32` to avoid recomputing scores in backward.
        # Keep them on `_composite` so probabilities are computed once with
        # the fused CUB softmax forward and backward instead of recomputing
        # Q@K^T and scalar max/sum reductions inside `_MemoryEfficientAttention`.
        if (use_fused and query_dtype == "float32"
                and dispatch_context(query, key, value).backend == "cuda"
                and _capture_prefers_batched_fp32(query, key)
                and (attn_mask is None or not _output_requires_grad(attn_mask))):
            return _composite(
                query, key, value, attn_mask, probability, is_causal,
                scale_factor, query_dtype
            )
        # This is a strict math provider even when explicit MATH disables
        # fused/reduced-precision attention. Unhandled layouts, masks and
        # workspace sizes retain the original recomputing owner below.
        out = try_dispatch("nn.math_attention.training", query, key, value,
                           attn_mask=attn_mask, is_causal=is_causal, scale=scale_factor)
        if out is not None:
            return out
        return _MemoryEfficientAttention.apply(
            query, key, value, attn_mask, bool(is_causal), float(scale_factor)
        )
    # A backend may implement the same FP32-opmath sequence as one native
    # inference op. This is a math provider, not a fused-attention backend:
    # explicit Torch MATH policy can use it too, without changing fused stats.
    if not enable_gqa:
        math_output = try_dispatch(
            "nn.math_attention.inference", query, key, value,
            attn_mask=attn_mask, dropout_p=probability,
            is_causal=is_causal, scale=scale_factor,
        )
        if math_output is not None:
            return math_output
    block = _query_block(query, key, is_causal)
    if block is None:
        return _composite(
            query, key, value, attn_mask, probability, is_causal, scale_factor, query_dtype
        )
    # Softmax is per query row, so blocks of rows are exact; each block's
    # scores are dead once its output is, and the executor runs the blocks in
    # the order they were built.
    outputs = []
    for start in range(0, query_length, block):
        stop = min(start + block, query_length)
        mask = attn_mask
        if mask is not None and len(mask.shape) >= 2 and int(mask.shape[-2]) == query_length:
            mask = mask[..., start:stop, :]
        outputs.append(
            _composite(
                query[..., start:stop, :],
                key,
                value,
                mask,
                probability,
                False,
                scale_factor,
                query_dtype,
            )
        )
    return jt.concat(outputs, dim=-2)


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                 is_causal=False, scale=None, enable_gqa=False, *,
                                 allow_reduced_precision=False):
    """Compute scaled dot-product attention with backend fusion when available."""
    return _scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa,
        allow_reduced_precision=allow_reduced_precision)


scaled_dot_product_attention.__doc__ = _scaled_dot_product_attention.__doc__


#: Score bytes, counted at 4 per element, above which attention without a
#: backward runs in blocks of queries. The composite builds the whole
#: ``[..., Lq, Lk]`` score matrix and its softmax: at the SD1.5 UNet's 64x64
#: resolution that is 1 GiB per call where PyTorch's fused kernel holds none,
#: and a 20-step sampling run peaked 0.9 GB above PyTorch's.
#:
#: Blocks are no slower on the device, but they cost the pipelined step:
#: at 64 MiB a Qwen3-0.6B prefill (28 calls, 4 blocks each) took 64.1 ms
#: instead of 51.5, and in a 20-step SD1.5 sampling loop 2 or 3 blocks per
#: call measured 1528-1534 ms against 1535 unsplit while 4 and 8 blocks took
#: 1649-1685 ms. Why four is the step was not isolated (auto-flush places its
#: cuts differently), so blocks are kept large: that prefill is not split,
#: and the SD1.5 call is split in three, peaking at 394 MiB instead of 1064.
_SCORE_CHUNK_BYTES = 384 << 20


def _query_block(query, key, is_causal):
    """Queries per block when the scores are too large to build at once, else None.

    Causal attention is not split: its mask is laid out for the whole query
    range.
    """
    if is_causal:
        return None
    rows = 1
    for size in query.shape[:-2]:
        rows *= int(size)
    per_query = rows * int(key.shape[-2]) * 4
    if per_query * int(query.shape[-2]) <= _SCORE_CHUNK_BYTES:
        return None
    return max(1, _SCORE_CHUNK_BYTES // per_query)


def _composite(query, key, value, attn_mask, probability, is_causal, scale_factor, query_dtype):
    """Attention built from matmuls and a softmax."""
    compute_dtype = _jittor_dtype_name(query.dtype)
    if compute_dtype in ("float16", "bfloat16"):
        with _opmath_scope(query):
            return _composite(
                _softmax_precision(query),
                _softmax_precision(key),
                _softmax_precision(value),
                attn_mask,
                probability,
                is_causal,
                scale_factor,
                query_dtype,
            )
    query_length = int(query.shape[-2])
    source_length = int(key.shape[-2])
    scores = None
    if (compute_dtype == "float32" and len(query.shape) == len(key.shape) == 4
            and query.shape[:2] == key.shape[:2]
            and dispatch_context(query, key).backend == "cuda"):
        kernel = select_kernel("batched_matmul", query, key, False, True)
        from jittor.nn.functional.matrix import _cublas_batched_matmul
        if kernel is _cublas_batched_matmul:
            # The op's storage adapter keeps the logical inputs in the gradient
            # graph, including inputs backed by strided transpose views.
            scores = kernel(query, key, trans_b=True, alpha=float(scale_factor))
    if scores is None:
        scores = jt.nn.matmul(query, key.transpose(-2, -1))
        if scale_factor != 1.0:
            scores = scores * scale_factor
    softmax_options = dict(log=False, zero_all_neg_inf=attn_mask is not None, dim=-1)
    fast_softmax = select_kernel("nn.softmax", scores, **softmax_options)
    skip_row_valid = fast_softmax is not None and (is_causal or attn_mask is not None)
    valid_positions = None
    causal = None
    if is_causal or attn_mask is not None:
        negative = _make_on_device(
            scores,
            lambda: jt.array(float("-inf")).cast(scores.dtype),
        )
        if hasattr(negative, "stop_grad"):
            negative = negative.stop_grad()

    if is_causal:
        causal = _make_on_device(
            scores,
            lambda: jt.triu(
                jt.ones((query_length, source_length), dtype="bool"),
                diagonal=1,
            ),
        )
        scores = jt.ternary(
            causal,
            negative.broadcast(scores.shape),
            scores,
        )
        if not skip_row_valid:
            valid_positions = jt.logical_not(causal)

    if attn_mask is not None:
        if _jittor_dtype_name(attn_mask.dtype) == "bool":
            if not skip_row_valid:
                valid_positions = (
                    attn_mask if valid_positions is None else valid_positions & attn_mask
                )
            scores = jt.ternary(
                attn_mask,
                scores,
                negative.broadcast(scores.shape),
            )
        else:
            if not skip_row_valid:
                negative_infinity = jt.isinf(attn_mask) & (attn_mask < 0)
                finite_positions = jt.logical_not(negative_infinity)
                valid_positions = (
                    finite_positions
                    if valid_positions is None
                    else valid_positions & finite_positions
                )
            scores = scores + attn_mask

    row_valid = valid_positions.sum(-1, keepdims=True) > 0 if valid_positions is not None else None
    if row_valid is not None:
        scores = jt.ternary(row_valid, scores, jt.zeros_like(scores))
    weights = (
        fast_softmax(scores, **softmax_options)
        if fast_softmax is not None
        else None
    )
    if weights is None:
        if skip_row_valid:
            if is_causal and causal is not None:
                valid_positions = jt.logical_not(causal)
            if attn_mask is not None:
                if _jittor_dtype_name(attn_mask.dtype) == "bool":
                    valid_positions = (
                        attn_mask if valid_positions is None else valid_positions & attn_mask
                    )
                else:
                    negative_infinity = jt.isinf(attn_mask) & (attn_mask < 0)
                    finite_positions = jt.logical_not(negative_infinity)
                    valid_positions = (
                        finite_positions
                        if valid_positions is None
                        else valid_positions & finite_positions
                    )
            row_valid = (
                valid_positions.sum(-1, keepdims=True) > 0
                if valid_positions is not None
                else None
            )
            if row_valid is not None:
                scores = jt.ternary(row_valid, scores, jt.zeros_like(scores))
        weights = jt.nn.softmax(scores, dim=-1)
    if row_valid is not None:
        weights = jt.ternary(row_valid, weights, jt.zeros_like(weights))
    if probability > 0.0:
        weights = jt.nn.dropout(weights, p=probability, is_train=True)
    if _jittor_dtype_name(weights.dtype) != _jittor_dtype_name(value.dtype):
        weights = weights.cast(value.dtype)
    output = None
    if (compute_dtype == "float32" and len(query.shape) == len(value.shape) == 4
            and dispatch_context(query, value).backend == "cuda"
            and query.numel() >= (1 << 18) and not query._storage_is_contiguous()):
        _, heads, rows, width = query.shape
        if tuple(query._storage_strides()) == (rows * heads * width, width, heads * width, 1):
            from jittor.nn.functional.matrix import _cublas_batched_matmul

            kernel = select_kernel("batched_matmul", weights, value, False, False)
            if kernel is _cublas_batched_matmul:
                # Keep the sequence dimension outside the heads in storage.
                # A consumer can merge the heads after a metadata transpose.
                output = kernel(weights, value, sequence_major_output=True)
    if output is None:
        output = jt.nn.matmul(weights, value)
    return output if _jittor_dtype_name(output.dtype) == query_dtype else output.cast(query_dtype)


__all__ = ["scaled_dot_product_attention"]
