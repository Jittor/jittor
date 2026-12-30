"""Public Mixture-of-Experts routing, alignment, and permutation operators.

Provides general-purpose MoE building blocks shared across inference and
training frontends:

- ``moe_topk``: softmax, sigmoid, and sqrt-softplus Top-K routing with optional
  correction bias, renormalization, scaling, padding mask, and source indices.
- ``moe_grouped_topk``: single-group and multi-group Top-K routing (DeepSeek /
  no-aux-loss style) for probability or sigmoid scores.
- ``moe_hash_route``: deterministic token-to-expert table lookup routing.
- ``moe_batched_align_block_size``: block-aligned routing layout from
  per-expert token counts.
- ``moe_grouped_align_block_size``: per-group (e.g. multi-adapter) deterministic
  block-aligned expert grouping with optional active/enabled masks and remapping.
- ``moe_permute``: stable expert-grouped token permutation returning permuted
  activations, cumulative expert offsets, and forward/inverse index maps.
"""

import math
import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")
_MASK_DTYPES = ("bool", "uint8", "int8", "int32", "int64")
_FP32_MAX = 3.4028234663852886e38
_INT32_MAX = 2147483647
_INT64_MAX = (1 << 63) - 1
_DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int32": 4,
    "int64": 8,
}


def _check_alloc_bytes(numel, elem_bytes, name):
    if numel < 0 or numel * elem_bytes > _INT64_MAX:
        raise ValueError("%s allocation size exceeds int64 addressable byte range" % name)


def _jt():
    import jittor as jt
    return jt


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)


def _check_finite_fp32_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("%s must be a finite real scalar" % name)
    fval = float(value)
    if not math.isfinite(fval) or abs(fval) > _FP32_MAX:
        raise ValueError("%s must be finite and representable in float32" % name)
    return fval


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.moe_routing_cuda  # noqa: F401


def _to_fp32_numpy(var):
    return var.detach().float32().numpy().astype(np.float32, copy=False)


def _to_int64_numpy(var):
    return var.detach().int64().numpy().astype(np.int64, copy=False)


def _to_bool_numpy(var):
    return var.detach().bool().numpy().astype(np.bool_, copy=False)


def _np_sqrt_softplus(x_f32):
    """Numerically stable sqrt(softplus(x)) in float32 without underflow at large negative x."""
    x = np.asarray(x_f32, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # For x < -30: softplus(x) = exp(x) * (1 - exp(x)/2 + ...), so sqrt(softplus(x)) == exp(0.5 * x) in FP32.
        sp = np.where(
            x > np.float32(20.0),
            x,
            np.log1p(np.exp(np.minimum(x, np.float32(20.0)), dtype=np.float32), dtype=np.float32),
        )
        mid = np.sqrt(sp, dtype=np.float32)
        low = np.exp(np.float32(0.5) * np.minimum(x, np.float32(-30.0)), dtype=np.float32)
        out = np.where(x < np.float32(-30.0), low, mid)
    return np.where(np.isfinite(out), out, np.float32(0.0))


def _np_sigmoid(x_f32):
    """Sign-stable FP32 sigmoid avoiding exp(-x) overflow on negative inputs."""
    x = np.asarray(x_f32, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        pos = x >= np.float32(0.0)
        ex_pos = np.exp(np.where(pos, -x, np.float32(0.0)), dtype=np.float32)
        ex_neg = np.exp(np.where(pos, np.float32(0.0), x), dtype=np.float32)
        out = np.where(
            pos,
            np.float32(1.0) / (np.float32(1.0) + ex_pos),
            ex_neg / (np.float32(1.0) + ex_neg),
        ).astype(np.float32)
    return np.where(np.isfinite(out), out, np.float32(0.0))


def _np_scores(logits_f32, scoring):
    if scoring == "softmax":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            row_max = np.max(logits_f32, axis=1, keepdims=True)
            shifted = logits_f32 - row_max
            num = np.exp(shifted, dtype=np.float32)
            # Accumulate denominator in FP64 so CPU and CUDA tree reduction agree
            # on selection-sensitive softmax scores.
            denom = np.sum(num, axis=1, keepdims=True, dtype=np.float64)
            scores = (num.astype(np.float64) / denom).astype(np.float32, copy=False)
        return np.where(np.isfinite(scores), scores, np.float32(0.0))
    if scoring == "sigmoid":
        return _np_sigmoid(logits_f32)
    if scoring == "sqrt_softplus":
        return _np_sqrt_softplus(logits_f32)
    raise ValueError("Unsupported scoring mode: %r" % (scoring,))


def _empty_grad_zero(src, shape, dtype, needs_grad, jt):
    """Return a zero tensor preserving autograd connectivity when ``needs_grad``."""
    with _device_scope_like(src, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        out = jt.zeros(shape, dtype=dtype)
        if needs_grad:
            ez = src.reshape((-1,))[:0].sum().cast(dtype)
            out = out + ez.reshape((1,) * len(shape)).broadcast(shape)
        else:
            out = out.stop_grad()
        return out


def _get_amp_safe_fn_cls(jt):
    cls = getattr(_get_amp_safe_fn_cls, "_cls", None)
    if cls is not None and issubclass(cls, jt.Function):
        return cls

    class _AmpSafeFn(jt.Function):
        def __init__(self, fn, out_dtypes, jt_mod, fwd_override=None):
            self._fn = fn
            self._out_dtypes = tuple(out_dtypes)
            self._jt = jt_mod
            self._fwd_override = fwd_override

        def execute(self, *args):
            self._args = args
            jt_mod = self._jt
            with _device_scope_like(args[0], prefer_reference=True), jt_mod.flag_scope(
                amp_reg=jt_mod.amp_flags.disabled
            ):
                if self._fwd_override is not None:
                    return jt_mod.array(self._fwd_override, dtype=self._out_dtypes[0])
                outs = self._fn(*(a.detach().float64() for a in args))
                res = tuple(o.cast(dt) for o, dt in zip(outs, self._out_dtypes))
            return res[0] if len(res) == 1 else res

        def grad(self, *dys):
            args = self._args
            n_in = len(args)
            req = [i for i, a in enumerate(args) if not bool(a.is_stop_grad())]
            act = [(i, d) for i, d in enumerate(dys) if d is not None]
            if not req or not act:
                return None if n_in == 1 else (None,) * n_in
            fn = self._fn
            jt_mod = self._jt
            req_set = set(req)

            def _vjp(*vargs):
                xs = [v.start_grad() if i in req_set else v for i, v in enumerate(vargs[:n_in])]
                ys = fn(*xs)
                loss = None
                for (i, _), d in zip(act, vargs[n_in:]):
                    term = (ys[i] * d).sum()
                    loss = term if loss is None else (loss + term)
                return tuple(jt_mod.grad(loss, [xs[i] for i in req]))

            req_dtypes = tuple(_dtype_name(args[i].dtype) for i in req)
            gs = _AmpSafeFn(_vjp, req_dtypes, jt_mod)(*args, *(d for _, d in act))
            if len(req) == 1:
                gs = (gs,)
            out = [None] * n_in
            for idx, g in zip(req, gs):
                out[idx] = g
            return out[0] if n_in == 1 else tuple(out)

    _get_amp_safe_fn_cls._cls = _AmpSafeFn
    return _AmpSafeFn


def _route_weights_differentiable(
    logits,
    idx_np,
    valid_np,
    fwd_weights_np,
    *,
    scoring,
    renormalize,
    scale,
    eps=0.0,
    active_np=None,
    jt=None,
):
    """Exact FP32 forward parity with CUDA and AMP-safe FP64 differentiable routing."""
    def _route_graph(x64):
        idx_jt = jt.array(idx_np, dtype="int32").stop_grad()
        valid_jt = (
            jt.array(valid_np, dtype="bool").stop_grad()
            if valid_np is not None
            else None
        )
        is_fin = jt.isfinite(x64)
        not_fin = jt.logical_not(is_fin)
        is_neg_inf = not_fin & (x64 < 0.0)
        is_pos_inf = not_fin & (x64 > 0.0)
        zeros = jt.zeros_like(x64)
        safe_x = jt.where(is_fin, x64, zeros)
        active = (
            (is_fin & jt.array(active_np, dtype="bool").stop_grad())
            if active_np is not None
            else is_fin
        )

        if renormalize and eps == 0.0 and scoring in ("softmax", "sigmoid", "sqrt_softplus"):
            x_sel = jt.gather(safe_x, 1, idx_jt)
            act_sel = jt.gather(active.int32(), 1, idx_jt) > 0
            if valid_jt is not None:
                act_sel = act_sel & valid_jt
            if scoring == "sigmoid":
                pos_inf_sel = jt.gather(is_pos_inf.int32(), 1, idx_jt) > 0
                if valid_jt is not None:
                    pos_inf_sel = pos_inf_sel & valid_jt
                inc_sel = act_sel | pos_inf_sel
            else:
                pos_inf_sel = None
                inc_sel = act_sel
            has_act = inc_sel.any(dim=-1, keepdims=True)
            if scoring == "softmax":
                u_sel = x_sel
            elif scoring == "sigmoid":
                pos = x_sel >= 0.0
                xp = jt.where(pos, x_sel, jt.zeros_like(x_sel))
                ax = jt.where(pos, x_sel, -x_sel)
                u_sel = (x_sel - xp) - jt.log(1.0 + jt.exp(-ax))
                # Saturated +Inf sigmoid entries have score 1.0 -> log(1.0) = 0.0 (constant).
                u_sel = jt.where(pos_inf_sel, jt.zeros_like(u_sel), u_sel)
            else:  # sqrt_softplus: log(sqrt(softplus(x))) = 0.5 * log(softplus(x))
                low = x_sel < -30.0
                mx = jt.where(low, jt.zeros_like(x_sel), x_sel)
                mp = mx >= 0.0
                mxp = jt.where(mp, mx, jt.zeros_like(mx))
                ma = jt.where(mp, mx, -mx)
                sp = mxp + jt.log(1.0 + jt.exp(-ma))
                u_sel = jt.where(low, 0.5 * x_sel, 0.5 * jt.log(sp))
            u_max = jt.where(inc_sel, u_sel, jt.full_like(u_sel, -1e300)).max(
                dim=-1, keepdims=True
            ).stop_grad()
            u_shift = jt.where(inc_sel & has_act, u_sel - u_max, jt.zeros_like(u_sel))
            ex = jt.where(inc_sel & has_act, jt.exp(u_shift), jt.zeros_like(u_sel))
            esum = ex.sum(dim=-1, keepdims=True)
            safe_sum = jt.where(has_act & (esum > 0.0), esum, jt.ones_like(esum))
            w_diff = jt.where(has_act & (esum > 0.0), ex / safe_sum, jt.zeros_like(ex))
        else:
            if scoring == "softmax":
                # Valid softmax rows may contain -Inf masks, but no NaN/+Inf and at least one finite entry.
                row_ok = (is_fin | is_neg_inf).all(dim=-1, keepdims=True) & is_fin.any(
                    dim=-1, keepdims=True
                )
                row_max = jt.where(
                    is_fin, safe_x, jt.full_like(safe_x, -1e300)
                ).max(dim=-1, keepdims=True).stop_grad()
                valid_entry = is_fin & row_ok
                ex = jt.where(
                    valid_entry,
                    jt.exp(jt.where(valid_entry, safe_x - row_max, zeros)),
                    zeros,
                )
                esum = ex.sum(dim=-1, keepdims=True)
                safe_esum = jt.where(row_ok & (esum > 0.0), esum, jt.ones_like(esum))
                scores = jt.where(row_ok & (esum > 0.0), ex / safe_esum, zeros)
            elif scoring in ("sigmoid", "grouped_sigmoid"):
                pos = safe_x >= 0.0
                x_pos = jt.where(pos, safe_x, zeros)
                x_neg = jt.where(pos, zeros, safe_x)
                eb = jt.where(pos, jt.exp(-x_pos), jt.exp(x_neg))
                inv = 1.0 / (1.0 + eb)
                scores = jt.where(pos, inv, eb * inv)
            elif scoring == "sqrt_softplus":
                low_mask = safe_x < -30.0
                mid_x = jt.where(low_mask, zeros, safe_x)
                mid_pos = mid_x >= 0.0
                mid_x_pos = jt.where(mid_pos, mid_x, zeros)
                mid_abs = jt.where(mid_pos, mid_x, -mid_x)
                sp = mid_x_pos + jt.log(1.0 + jt.exp(-mid_abs))
                low_x = jt.where(low_mask, safe_x, jt.full_like(safe_x, -30.0))
                scores = jt.where(low_mask, jt.exp(0.5 * low_x), jt.sqrt(sp))
            elif scoring in ("identity", "probability"):
                scores = safe_x
            else:
                raise ValueError("Unsupported scoring mode: %r" % (scoring,))

            scores = jt.where(active, scores, zeros)
            if scoring in ("sigmoid", "grouped_sigmoid"):
                # Saturated +Inf sigmoid entries contribute constant 1.0 to normalization denominators.
                scores = jt.where(is_pos_inf, jt.ones_like(scores), scores)
            gathered = jt.gather(scores, 1, idx_jt)
            if valid_jt is not None:
                gathered = jt.where(valid_jt, gathered, jt.zeros_like(gathered))
            if renormalize:
                denom = gathered.sum(dim=-1, keepdims=True) + float(eps)
                if float(eps) > 0.0:
                    # Grouped routing always divides by (sum + eps), including negative sums.
                    use_norm = jt.isfinite(denom) & (denom != 0.0)
                    safe_denom = jt.where(use_norm, denom, jt.ones_like(denom))
                    w_diff = jt.where(use_norm, gathered / safe_denom, jt.zeros_like(gathered))
                else:
                    # Hash identity routing falls back to unnormalized weights when sum <= 0.
                    use_norm = denom > 0.0
                    safe_denom = jt.where(use_norm, denom, jt.ones_like(denom))
                    w_diff = jt.where(use_norm, gathered / safe_denom, gathered)
            else:
                w_diff = gathered

        if float(scale) != 1.0:
            w_diff = w_diff * float(scale)
        return (w_diff,)

    return _get_amp_safe_fn_cls(jt)(
        _route_graph, ("float32",), jt, fwd_override=fwd_weights_np
    )(logits)


def _renorm_scale_rows_f64(chosen_w_np, valid_mask_np, renormalize, scale):
    """Exact sequential FP64 row sum + normalize-before-scale matching CUDA."""
    rows, k = chosen_w_np.shape
    out = np.zeros((rows, k), dtype=np.float32)
    scale_d = float(scale)
    for r in range(rows):
        total = 0.0
        for j in range(k):
            if valid_mask_np is None or valid_mask_np[r, j]:
                total += float(chosen_w_np[r, j])
        use_norm = renormalize and (total > 0.0)
        for j in range(k):
            if valid_mask_np is not None and not valid_mask_np[r, j]:
                out[r, j] = np.float32(0.0)
            else:
                v = float(chosen_w_np[r, j])
                res = (v / total) * scale_d if use_norm else (v * scale_d)
                out[r, j] = np.float32(res)
    return out


def moe_topk(
    logits,
    k,
    *,
    scoring="softmax",
    renormalize=False,
    correction_bias=None,
    scaling_factor=1.0,
    padding_mask=None,
    return_source_indices=False,
    index_dtype="int32",
):
    """Route each token row in ``logits`` to its top-``k`` experts.

    Parameters
    ----------
    logits : jt.Var
        2-D tensor of shape ``[rows, experts]`` with float16, bfloat16, or float32 dtype.
    k : int
        Number of experts selected per token (``1 <= k <= experts``).
    scoring : str, default "softmax"
        One of ``"softmax"``, ``"sigmoid"``, or ``"sqrt_softplus"``.
    renormalize : bool, default False
        If True, divide each row's selected weights by their FP64 sum (when positive).
    correction_bias : jt.Var, optional
        1-D tensor of shape ``[experts]`` added to scores only during expert selection.
    scaling_factor : float, default 1.0
        Scalar multiplier applied to the final routing weights.
    padding_mask : jt.Var, optional
        1-D boolean/integer mask of shape ``[rows]``; truthy rows emit expert index ``-1``.
        For ``scoring="sqrt_softplus"``, padded rows also zero their routing weights;
        for ``"softmax"`` and ``"sigmoid"``, selected score weights are preserved.
    return_source_indices : bool, default False
        If True, also return ``source_indices`` of shape ``[rows, k]`` (int32) where
        ``source_indices[row, rank] = rank * rows + row``.
    index_dtype : str, default "int32"
        Output dtype for ``topk_indices`` (``"int32"`` or ``"int64"``).

    Notes
    -----
    The native CUDA inference kernel supports ``k <= 32``. Calls with
    ``k > 32`` or requiring autograd fall back to the portable path, which
    synchronizes to host and is not CUDA-graph-capturable.
    """
    jt = _jt()
    _check_var(logits, "logits", jt)
    if logits.ndim != 2:
        raise ValueError("moe_topk requires 2-D logits [rows, experts]")
    if _dtype_name(logits.dtype) not in _FLOAT_DTYPES:
        raise ValueError("moe_topk requires float16, bfloat16, or float32 logits")
    rows, experts = int(logits.shape[0]), int(logits.shape[1])
    if experts < 1 or experts > _INT32_MAX:
        raise ValueError("moe_topk requires 1 <= experts <= INT32_MAX")
    if not _is_int(k) or not 1 <= k <= experts:
        raise ValueError("moe_topk requires 1 <= k <= experts")
    if scoring not in ("softmax", "sigmoid", "sqrt_softplus"):
        raise ValueError("moe_topk scoring must be 'softmax', 'sigmoid', or 'sqrt_softplus'")
    if not isinstance(renormalize, bool):
        raise TypeError("moe_topk renormalize must be bool")
    if not isinstance(return_source_indices, bool):
        raise TypeError("moe_topk return_source_indices must be bool")
    if index_dtype not in _INT_DTYPES:
        raise ValueError("moe_topk index_dtype must be 'int32' or 'int64'")
    if return_source_indices and rows * k > _INT32_MAX + 1:
        raise ValueError("moe_topk source_indices exceed int32 range")
    scale = _check_finite_fp32_scalar(scaling_factor, "scaling_factor")

    if correction_bias is not None:
        _check_var(correction_bias, "correction_bias", jt)
        if correction_bias.ndim != 1 or int(correction_bias.shape[0]) != experts:
            raise ValueError("moe_topk correction_bias must have shape [experts]")
        if _dtype_name(correction_bias.dtype) not in _FLOAT_DTYPES:
            raise ValueError("moe_topk correction_bias must be float16, bfloat16, or float32")

    if padding_mask is not None:
        _check_var(padding_mask, "padding_mask", jt)
        if padding_mask.ndim != 1 or int(padding_mask.shape[0]) != rows:
            raise ValueError("moe_topk padding_mask must have shape [rows]")
        if _dtype_name(padding_mask.dtype) not in _MASK_DTYPES:
            raise ValueError("moe_topk padding_mask must be bool or integer")

    _check_alloc_bytes(rows * k, _DTYPE_BYTES[index_dtype], "moe_topk indices")
    needs_grad = (not jt.flags.no_grad) and bool(logits.requires_grad)
    if rows == 0:
        empty_w = _empty_grad_zero(logits, (0, k), "float32", needs_grad, jt)
        with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            empty_i = jt.empty((0, k), dtype=index_dtype).stop_grad()
            if return_source_indices:
                return empty_w, empty_i, jt.empty((0, k), dtype="int32").stop_grad()
            return empty_w, empty_i

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_topk.inference",
        logits,
        correction_bias,
        padding_mask,
    )
    if kernel is not None:
        out = kernel(
            logits,
            k,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scale,
            padding_mask=padding_mask,
            return_source_indices=return_source_indices,
            index_dtype=index_dtype,
        )
        if out is not None:
            return out

    needs_grad = (not jt.flags.no_grad) and bool(logits.requires_grad)
    logits_f32 = _to_fp32_numpy(logits)
    scores_np = _np_scores(logits_f32, scoring)
    pad_np = _to_bool_numpy(padding_mask) if padding_mask is not None else None
    if pad_np is not None and scoring == "sqrt_softplus":
        scores_np = np.where(pad_np[:, None], np.float32(0.0), scores_np)

    if correction_bias is not None:
        bias_np = _to_fp32_numpy(correction_bias)
        choice_np = (scores_np + bias_np[None, :]).astype(np.float32, copy=False)
    else:
        choice_np = scores_np.copy()
    if pad_np is not None and scoring == "sqrt_softplus":
        choice_np = np.where(pad_np[:, None], np.float32(0.0), choice_np)

    winners_np = np.empty((rows, k), dtype=np.int64)
    chosen_w_np = np.empty((rows, k), dtype=np.float32)
    for r in range(rows):
        row_c = choice_np[r]
        used = np.zeros(experts, dtype=np.bool_)
        for j in range(k):
            best_idx = -1
            best_val = -np.inf
            for e in range(experts):
                if used[e]:
                    continue
                v = float(row_c[e])
                if best_idx < 0 or (not math.isnan(v) and (math.isnan(best_val) or v > best_val)):
                    best_val = v
                    best_idx = e
            used[best_idx] = True
            winners_np[r, j] = best_idx
            chosen_w_np[r, j] = scores_np[r, best_idx]

    weights_np = _renorm_scale_rows_f64(chosen_w_np, None, renormalize, scale)
    with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        if needs_grad:
            active_np = np.isfinite(logits_f32) & (scores_np > np.float32(0.0))
            weights = _route_weights_differentiable(
                logits,
                winners_np.astype(np.int32),
                None,
                weights_np,
                scoring=scoring,
                renormalize=renormalize,
                scale=scale,
                eps=0.0,
                active_np=active_np,
                jt=jt,
            )
        else:
            weights = jt.array(weights_np, dtype="float32").stop_grad()

        if pad_np is not None:
            out_idx_np = np.where(pad_np[:, None], -1, winners_np)
        else:
            out_idx_np = winners_np
        indices = jt.array(
            out_idx_np.astype(np.int32 if index_dtype == "int32" else np.int64),
            dtype=index_dtype,
        ).stop_grad()

        if return_source_indices:
            src_np = (np.arange(k, dtype=np.int64)[None, :] * np.int64(rows)
                      + np.arange(rows, dtype=np.int64)[:, None]).astype(np.int32)
            return weights, indices, jt.array(src_np, dtype="int32").stop_grad()
        return weights, indices


def moe_grouped_topk(
    scores,
    k,
    *,
    num_groups=1,
    topk_groups=1,
    scoring="probability",
    correction_bias=None,
    renormalize=False,
    scaling_factor=1.0,
):
    """Single-group or multi-group MoE Top-K routing.

    When ``scoring="probability"``, ``scores`` are used directly without
    re-applying softmax. When ``scoring="sigmoid"``, ``0.5 * tanh(0.5 * x) + 0.5``
    is applied in float32. Returns ``(topk_weights [rows, k] float32,
    topk_indices [rows, k] int32)``.

    The native CUDA inference kernel supports ``k <= 32`` and
    ``num_groups <= 256``. Calls exceeding those limits or requiring autograd
    fall back to the portable path, which synchronizes to host and is not
    CUDA-graph-capturable.
    """
    jt = _jt()
    _check_var(scores, "scores", jt)
    if scores.ndim != 2:
        raise ValueError("moe_grouped_topk requires 2-D scores [rows, experts]")
    if _dtype_name(scores.dtype) not in _FLOAT_DTYPES:
        raise ValueError("moe_grouped_topk requires float16, bfloat16, or float32 scores")
    rows, experts = int(scores.shape[0]), int(scores.shape[1])
    if experts < 1 or experts > _INT32_MAX:
        raise ValueError("moe_grouped_topk requires 1 <= experts <= INT32_MAX")
    if not _is_int(num_groups) or num_groups < 1 or experts % num_groups != 0:
        raise ValueError("moe_grouped_topk requires num_groups >= 1 dividing experts")
    if not _is_int(topk_groups) or not 1 <= topk_groups <= num_groups:
        raise ValueError("moe_grouped_topk requires 1 <= topk_groups <= num_groups")
    group_size = experts // num_groups
    if not _is_int(k) or not 1 <= k <= topk_groups * group_size:
        raise ValueError("moe_grouped_topk requires 1 <= k <= topk_groups * (experts // num_groups)")
    if scoring not in ("probability", "sigmoid"):
        raise ValueError("moe_grouped_topk scoring must be 'probability' or 'sigmoid'")
    if not isinstance(renormalize, bool):
        raise TypeError("moe_grouped_topk renormalize must be bool")
    scale = _check_finite_fp32_scalar(scaling_factor, "scaling_factor")

    if correction_bias is not None:
        _check_var(correction_bias, "correction_bias", jt)
        if correction_bias.ndim != 1 or int(correction_bias.shape[0]) != experts:
            raise ValueError("moe_grouped_topk correction_bias must have shape [experts]")
        if _dtype_name(correction_bias.dtype) not in _FLOAT_DTYPES:
            raise ValueError("moe_grouped_topk correction_bias must be float16, bfloat16, or float32")

    _check_alloc_bytes(rows * k, 4, "moe_grouped_topk outputs")
    needs_grad = (not jt.flags.no_grad) and bool(scores.requires_grad)
    if rows == 0:
        with _device_scope_like(scores, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            return (
                _empty_grad_zero(scores, (0, k), "float32", needs_grad, jt),
                jt.empty((0, k), dtype="int32").stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_grouped_topk.inference",
        scores,
        correction_bias,
    )
    if kernel is not None:
        out = kernel(
            scores,
            k,
            num_groups=num_groups,
            topk_groups=topk_groups,
            scoring=scoring,
            correction_bias=correction_bias,
            renormalize=renormalize,
            scaling_factor=scale,
        )
        if out is not None:
            return out

    needs_grad = (not jt.flags.no_grad) and bool(scores.requires_grad)
    raw_np = _to_fp32_numpy(scores)
    if scoring == "sigmoid":
        # Compute correctly-rounded FP32 tanhf(0.5 * x) via FP64 -> FP32 so CPU
        # inference, CPU autograd, and CUDA tanhf match bit-for-bit on saturation boundaries.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            t_f32 = np.tanh((np.float32(0.5) * raw_np).astype(np.float64)).astype(np.float32)
            s_np = (np.float32(0.5) * t_f32 + np.float32(0.5)).astype(np.float32)
    else:
        s_np = raw_np.astype(np.float32, copy=True)

    if correction_bias is not None:
        bias_np = _to_fp32_numpy(correction_bias)
        choice_np = (s_np + bias_np[None, :]).astype(np.float32, copy=False)
    else:
        choice_np = s_np.copy()
    # Canonicalize signed zero only for comparison/selection.
    choice_np = np.where(choice_np == np.float32(0.0), np.float32(0.0), choice_np)

    winners_np = np.empty((rows, k), dtype=np.int32)
    chosen_w_np = np.empty((rows, k), dtype=np.float32)
    for r in range(rows):
        row_c = choice_np[r]
        if num_groups > 1 and topk_groups < num_groups:
            g_scores = np.empty(num_groups, dtype=np.float32)
            for g in range(num_groups):
                base = g * group_size
                if group_size == 1:
                    g_scores[g] = row_c[base]
                else:
                    first_v = -np.inf
                    second_v = -np.inf
                    for offset in range(group_size):
                        v = float(row_c[base + offset])
                        if v > first_v:
                            second_v = first_v
                            first_v = v
                        elif v > second_v:
                            second_v = v
                    g_scores[g] = np.float32(first_v) + np.float32(second_v)
            allowed = np.zeros(experts, dtype=np.bool_)
            g_used = np.zeros(num_groups, dtype=np.bool_)
            for _ in range(topk_groups):
                best_g = -1
                best_gv = -np.inf
                for g in range(num_groups):
                    if g_used[g]:
                        continue
                    gv = float(g_scores[g])
                    if best_g < 0 or (not math.isnan(gv) and (math.isnan(best_gv) or gv > best_gv)):
                        best_gv = gv
                        best_g = g
                g_used[best_g] = True
                allowed[best_g * group_size:(best_g + 1) * group_size] = True
        else:
            allowed = np.ones(experts, dtype=np.bool_)

        used = ~allowed
        for j in range(k):
            best_e = -1
            best_v = -np.inf
            for e in range(experts):
                if used[e]:
                    continue
                v = float(row_c[e])
                if best_e < 0 or (not math.isnan(v) and (math.isnan(best_v) or v > best_v)):
                    best_v = v
                    best_e = e
            used[best_e] = True
            winners_np[r, j] = best_e
            chosen_w_np[r, j] = s_np[r, best_e]

    out_w = np.empty((rows, k), dtype=np.float32)
    scale_d = np.float64(scale)
    eps_d = np.float64(1e-20)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for r in range(rows):
            total = np.float64(0.0)
            for j in range(k):
                total = np.float64(total + np.float64(chosen_w_np[r, j]))
            denom = np.float64(total + eps_d)
            for j in range(k):
                v = np.float64(chosen_w_np[r, j])
                res = (v / denom) * scale_d if renormalize else (v * scale_d)
                out_w[r, j] = np.float32(res)

    with _device_scope_like(scores, prefer_reference=True), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        if needs_grad:
            active_np = (
                (np.isfinite(raw_np) & np.isfinite(s_np) & (s_np > np.float32(0.0)))
                if scoring == "sigmoid"
                else None
            )
            weights = _route_weights_differentiable(
                scores,
                winners_np.astype(np.int32),
                None,
                out_w,
                scoring="grouped_sigmoid" if scoring == "sigmoid" else "probability",
                renormalize=renormalize,
                scale=scale,
                eps=1e-20,
                active_np=active_np,
                jt=jt,
            )
        else:
            weights = jt.array(out_w, dtype="float32").stop_grad()

        return weights, jt.array(winners_np, dtype="int32").stop_grad()


def moe_hash_route(
    logits,
    token_ids,
    expert_table,
    *,
    scoring="sqrt_softplus",
    renormalize=False,
    scaling_factor=1.0,
    padding_mask=None,
):
    """Deterministic table/hash-based MoE routing.

    Parameters
    ----------
    logits : jt.Var
        2-D tensor ``[rows, experts]`` (float16, bfloat16, or float32).
    token_ids : jt.Var
        1-D tensor ``[rows]`` (int32 or int64) indexing rows of ``expert_table``.
    expert_table : jt.Var
        2-D tensor ``[vocab, k]`` (int32 or int64) mapping token IDs to ``k`` experts.
    scoring : str, default "sqrt_softplus"
        One of ``"sqrt_softplus"``, ``"sigmoid"``, or ``"identity"``.
    renormalize : bool, default False
        If True, divide each row's valid selected scores by their FP64 sum (when positive).
    scaling_factor : float, default 1.0
        Scalar multiplier applied to the final routing weights.
    padding_mask : jt.Var, optional
        1-D boolean/integer mask ``[rows]``; truthy rows emit weight ``0`` and index ``-1``.
    """
    jt = _jt()
    _check_var(logits, "logits", jt)
    _check_var(token_ids, "token_ids", jt)
    _check_var(expert_table, "expert_table", jt)
    if logits.ndim != 2:
        raise ValueError("moe_hash_route requires 2-D logits [rows, experts]")
    if _dtype_name(logits.dtype) not in _FLOAT_DTYPES:
        raise ValueError("moe_hash_route requires float16, bfloat16, or float32 logits")
    rows, experts = int(logits.shape[0]), int(logits.shape[1])
    if experts < 1 or experts > _INT32_MAX:
        raise ValueError("moe_hash_route requires 1 <= experts <= INT32_MAX")
    if token_ids.ndim != 1 or int(token_ids.shape[0]) != rows:
        raise ValueError("moe_hash_route token_ids must have shape [rows]")
    if _dtype_name(token_ids.dtype) not in _INT_DTYPES:
        raise ValueError("moe_hash_route token_ids must be int32 or int64")
    if expert_table.ndim != 2 or int(expert_table.shape[0]) < 1 or int(expert_table.shape[1]) < 1:
        raise ValueError("moe_hash_route expert_table must be non-empty 2-D [vocab, k]")
    idx_dtype = _dtype_name(expert_table.dtype)
    if idx_dtype not in _INT_DTYPES:
        raise ValueError("moe_hash_route expert_table must be int32 or int64")
    if scoring not in ("sqrt_softplus", "sigmoid", "identity"):
        raise ValueError("moe_hash_route scoring must be 'sqrt_softplus', 'sigmoid', or 'identity'")
    if not isinstance(renormalize, bool):
        raise TypeError("moe_hash_route renormalize must be bool")
    scale = _check_finite_fp32_scalar(scaling_factor, "scaling_factor")
    if padding_mask is not None:
        _check_var(padding_mask, "padding_mask", jt)
        if padding_mask.ndim != 1 or int(padding_mask.shape[0]) != rows:
            raise ValueError("moe_hash_route padding_mask must have shape [rows]")
        if _dtype_name(padding_mask.dtype) not in _MASK_DTYPES:
            raise ValueError("moe_hash_route padding_mask must be bool or integer")

    vocab, k = int(expert_table.shape[0]), int(expert_table.shape[1])
    _check_alloc_bytes(rows * k, _DTYPE_BYTES[idx_dtype], "moe_hash_route outputs")
    needs_grad = (not jt.flags.no_grad) and bool(logits.requires_grad)
    if rows == 0:
        with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            return (
                _empty_grad_zero(logits, (0, k), "float32", needs_grad, jt),
                jt.empty((0, k), dtype=idx_dtype).stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_hash_route.inference",
        logits,
        token_ids,
        expert_table,
        padding_mask,
    )
    if kernel is not None:
        out = kernel(
            logits,
            token_ids,
            expert_table,
            scoring=scoring,
            renormalize=renormalize,
            scaling_factor=scale,
            padding_mask=padding_mask,
        )
        if out is not None:
            return out

    logits_np = _to_fp32_numpy(logits)
    tids_np = _to_int64_numpy(token_ids)
    table_np = _to_int64_numpy(expert_table)
    pad_np = _to_bool_numpy(padding_mask) if padding_mask is not None else None

    raw_w = np.zeros((rows, k), dtype=np.float32)
    valid_m = np.zeros((rows, k), dtype=np.bool_)
    out_i = np.full((rows, k), -1, dtype=np.int64)
    for r in range(rows):
        if pad_np is not None and pad_np[r]:
            continue
        tid = int(tids_np[r])
        if tid < 0 or tid >= vocab:
            continue
        for j in range(k):
            e = int(table_np[tid, j])
            if e < 0 or e >= experts:
                continue
            out_i[r, j] = e
            valid_m[r, j] = True
            x = np.float32(logits_np[r, e])
            if scoring == "sqrt_softplus":
                v = np.float32(_np_sqrt_softplus(x))
            elif scoring == "sigmoid":
                v = np.float32(_np_sigmoid(x))
            else:
                v = x if np.isfinite(x) else np.float32(0.0)
            raw_w[r, j] = v

    out_w = _renorm_scale_rows_f64(raw_w, valid_m, renormalize, scale)
    with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        if needs_grad:
            safe_idx = np.where(valid_m, out_i, 0).astype(np.int32)
            if scoring == "sqrt_softplus":
                active_np = np.isfinite(logits_np) & (_np_sqrt_softplus(logits_np) > np.float32(0.0))
            elif scoring == "sigmoid":
                sig_np = _np_sigmoid(logits_np)
                active_np = np.isfinite(logits_np) & np.isfinite(sig_np) & (sig_np > np.float32(0.0))
            else:
                active_np = None
            weights = _route_weights_differentiable(
                logits,
                safe_idx,
                valid_m,
                out_w,
                scoring=scoring,
                renormalize=renormalize,
                scale=scale,
                eps=0.0,
                active_np=active_np,
                jt=jt,
            )
        else:
            weights = jt.array(out_w, dtype="float32").stop_grad()
        indices = jt.array(
            out_i.astype(np.int32 if idx_dtype == "int32" else np.int64),
            dtype=idx_dtype,
        ).stop_grad()
    return weights, indices


def moe_batched_align_block_size(expert_num_tokens, max_tokens_per_batch, block_size):
    """Build block-aligned MoE routing buffers from per-expert token counts.

    Returns ``(sorted_token_ids [capacity] int32, expert_ids [num_blocks] int32,
    num_tokens_post_pad [1] int32)`` where
    ``capacity = num_experts * ceil(max_tokens_per_batch / block_size) * block_size``.
    """
    jt = _jt()
    _check_var(expert_num_tokens, "expert_num_tokens", jt)
    if expert_num_tokens.ndim != 1 or int(expert_num_tokens.shape[0]) < 1:
        raise ValueError("moe_batched_align_block_size requires non-empty 1-D expert_num_tokens")
    if _dtype_name(expert_num_tokens.dtype) not in _INT_DTYPES:
        raise ValueError("moe_batched_align_block_size requires int32 or int64 expert_num_tokens")
    if not _is_int(max_tokens_per_batch) or not 0 <= max_tokens_per_batch <= _INT32_MAX:
        raise ValueError("moe_batched_align_block_size requires 0 <= max_tokens_per_batch <= INT32_MAX")
    if not _is_int(block_size) or not 1 <= block_size <= _INT32_MAX:
        raise ValueError("moe_batched_align_block_size requires 1 <= block_size <= INT32_MAX")

    num_experts = int(expert_num_tokens.shape[0])
    if num_experts > _INT32_MAX:
        raise ValueError("moe_batched_align_block_size requires num_experts <= INT32_MAX")
    blocks_per_expert = (max_tokens_per_batch + block_size - 1) // block_size
    capacity = num_experts * blocks_per_expert * block_size
    if capacity > _INT32_MAX:
        raise ValueError("moe_batched_align_block_size capacity exceeds int32 range")
    _check_alloc_bytes(num_experts, 8, "moe_batched_align_block_size offsets")
    num_blocks = capacity // block_size

    if capacity == 0:
        with _device_scope_like(expert_num_tokens, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            return (
                jt.empty((0,), dtype="int32").stop_grad(),
                jt.empty((0,), dtype="int32").stop_grad(),
                jt.zeros((1,), dtype="int32").stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_batched_align_block_size.inference",
        expert_num_tokens,
    )
    if kernel is not None:
        out = kernel(expert_num_tokens, max_tokens_per_batch, block_size)
        if out is not None:
            return out

    counts = _to_int64_numpy(expert_num_tokens)
    clamped = np.clip(counts, 0, max_tokens_per_batch)
    sorted_ids = np.full((capacity,), num_experts * max_tokens_per_batch, dtype=np.int32)
    expert_ids = np.full((num_blocks,), -1, dtype=np.int32)
    offset = 0
    for e in range(num_experts):
        n = int(clamped[e])
        padded = ((n + block_size - 1) // block_size) * block_size
        if n > 0:
            sorted_ids[offset:offset + n] = np.arange(n, dtype=np.int32) + np.int32(e * max_tokens_per_batch)
            n_blk = padded // block_size
            b_start = offset // block_size
            expert_ids[b_start:b_start + n_blk] = np.int32(e)
        offset += padded
    with _device_scope_like(expert_num_tokens, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        return (
            jt.array(sorted_ids, dtype="int32").stop_grad(),
            jt.array(expert_ids, dtype="int32").stop_grad(),
            jt.array(np.array([offset], dtype=np.int32), dtype="int32").stop_grad(),
        )


def moe_grouped_align_block_size(
    topk_ids,
    group_ids,
    num_experts,
    block_size,
    num_groups,
    *,
    enabled_groups=None,
    active_groups=None,
    expert_map=None,
):
    """Per-group deterministic stable MoE block alignment (e.g. multi-LoRA slots).

    Returns ``(sorted_token_ids [num_groups, max_tokens_padded] int32,
    expert_ids [num_groups, max_blocks] int32,
    num_tokens_post_pad [num_groups] int32)``.
    """
    jt = _jt()
    _check_var(topk_ids, "topk_ids", jt)
    _check_var(group_ids, "group_ids", jt)
    if topk_ids.ndim != 2 or int(topk_ids.shape[1]) < 1:
        raise ValueError("moe_grouped_align_block_size requires 2-D topk_ids [tokens, topk]")
    if _dtype_name(topk_ids.dtype) not in _INT_DTYPES:
        raise ValueError("moe_grouped_align_block_size requires int32 or int64 topk_ids")
    tokens, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if group_ids.ndim != 1 or int(group_ids.shape[0]) != tokens:
        raise ValueError("moe_grouped_align_block_size requires 1-D group_ids [tokens]")
    if _dtype_name(group_ids.dtype) not in _INT_DTYPES:
        raise ValueError("moe_grouped_align_block_size requires int32 or int64 group_ids")
    if not _is_int(num_experts) or num_experts < 1 or num_experts > _INT32_MAX:
        raise ValueError("moe_grouped_align_block_size requires 1 <= num_experts <= INT32_MAX")
    if not _is_int(block_size) or not 1 <= block_size <= _INT32_MAX:
        raise ValueError("moe_grouped_align_block_size requires 1 <= block_size <= INT32_MAX")
    if not _is_int(num_groups) or num_groups < 1 or num_groups > _INT32_MAX:
        raise ValueError("moe_grouped_align_block_size requires 1 <= num_groups <= INT32_MAX")

    if enabled_groups is not None:
        _check_var(enabled_groups, "enabled_groups", jt)
        if enabled_groups.ndim != 1 or int(enabled_groups.shape[0]) < num_groups:
            raise ValueError("moe_grouped_align_block_size enabled_groups must be 1-D with len >= num_groups")
        if _dtype_name(enabled_groups.dtype) not in _MASK_DTYPES:
            raise ValueError("moe_grouped_align_block_size enabled_groups must be bool or integer")

    if active_groups is not None:
        _check_var(active_groups, "active_groups", jt)
        if active_groups.ndim != 1:
            raise ValueError("moe_grouped_align_block_size active_groups must be 1-D")
        if _dtype_name(active_groups.dtype) not in _INT_DTYPES:
            raise ValueError("moe_grouped_align_block_size active_groups must be int32 or int64")

    if expert_map is not None:
        _check_var(expert_map, "expert_map", jt)
        if expert_map.ndim != 1 or int(expert_map.shape[0]) != num_experts:
            raise ValueError("moe_grouped_align_block_size expert_map must have shape [num_experts]")
        if _dtype_name(expert_map.dtype) not in _INT_DTYPES:
            raise ValueError("moe_grouped_align_block_size expert_map must be int32 or int64")

    n = tokens * topk
    if n > _INT32_MAX:
        raise ValueError("moe_grouped_align_block_size route count exceeds int32 range")
    if n == 0:
        with _device_scope_like(topk_ids, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            return (
                jt.empty((num_groups, 0), dtype="int32").stop_grad(),
                jt.empty((num_groups, 0), dtype="int32").stop_grad(),
                jt.zeros((num_groups,), dtype="int32").stop_grad(),
            )
    max_tokens_padded = min(n + num_experts * (block_size - 1), n * block_size)
    if num_groups * max_tokens_padded > _INT32_MAX:
        raise ValueError("moe_grouped_align_block_size total capacity exceeds int32 range")
    _check_alloc_bytes(num_groups * num_experts, 8, "moe_grouped_align_block_size offsets")
    max_blocks = (max_tokens_padded + block_size - 1) // block_size
    _check_alloc_bytes(num_groups * max_blocks, 4, "moe_grouped_align_block_size expert_ids")

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_grouped_align_block_size.inference",
        topk_ids,
        group_ids,
        enabled_groups,
        active_groups,
        expert_map,
    )
    if kernel is not None:
        out = kernel(
            topk_ids,
            group_ids,
            num_experts,
            block_size,
            num_groups,
            enabled_groups=enabled_groups,
            active_groups=active_groups,
            expert_map=expert_map,
        )
        if out is not None:
            return out

    routes_np = _to_int64_numpy(topk_ids).reshape(-1)
    gids_np = _to_int64_numpy(group_ids)
    emap_np = _to_int64_numpy(expert_map) if expert_map is not None else None
    enabled_np = _to_int64_numpy(enabled_groups) if enabled_groups is not None else None
    active_set = set(_to_int64_numpy(active_groups).tolist()) if active_groups is not None else None

    sorted_ids = np.full((num_groups, max_tokens_padded), n, dtype=np.int32)
    expert_ids = np.full((num_groups, max_blocks), -1, dtype=np.int32)
    totals = np.zeros((num_groups,), dtype=np.int32)

    resolved = np.full((n,), -1, dtype=np.int64)
    for i in range(n):
        e = int(routes_np[i])
        if 0 <= e < num_experts:
            if emap_np is not None:
                e = int(emap_np[e])
            if 0 <= e < num_experts:
                resolved[i] = e

    for g in range(num_groups):
        if enabled_np is not None and enabled_np[g] == 0:
            continue
        if active_set is not None and g not in active_set:
            continue
        buckets = [[] for _ in range(num_experts)]
        for i in range(n):
            if int(gids_np[i // topk]) == g:
                e = int(resolved[i])
                if e >= 0:
                    buckets[e].append(i)
        offset = 0
        for e in range(num_experts):
            items = buckets[e]
            cnt = len(items)
            if cnt == 0:
                continue
            padded = ((cnt + block_size - 1) // block_size) * block_size
            sorted_ids[g, offset:offset + cnt] = np.array(items, dtype=np.int32)
            n_blk = padded // block_size
            b_start = offset // block_size
            expert_ids[g, b_start:b_start + n_blk] = np.int32(e)
            offset += padded
        totals[g] = np.int32(offset)

    with _device_scope_like(topk_ids, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        return (
            jt.array(sorted_ids, dtype="int32").stop_grad(),
            jt.array(expert_ids, dtype="int32").stop_grad(),
            jt.array(totals, dtype="int32").stop_grad(),
        )


def moe_permute(x, topk_ids, num_experts, *, stable=True):
    """Permute token rows by expert ID in deterministic stable order.

    Parameters
    ----------
    x : jt.Var
        2-D tensor ``[tokens, hidden]`` (float16, bfloat16, or float32).
    topk_ids : jt.Var
        2-D tensor ``[tokens, topk]`` (int32 or int64) with expert IDs in ``[0, num_experts)``.
    num_experts : int
        Total number of experts (``>= 1``).
    stable : bool, default True
        Retained for API clarity; within-expert ordering is always deterministic and stable.

    Returns
    -------
    tuple of jt.Var
        ``(permuted_x [tokens*topk, hidden], expert_first_token_offset [num_experts+1] int64,
        inv_permuted_idx [tokens, topk] int32, permuted_idx [tokens*topk] int32)``.
    """
    jt = _jt()
    _check_var(x, "x", jt)
    _check_var(topk_ids, "topk_ids", jt)
    if x.ndim != 2:
        raise ValueError("moe_permute requires 2-D x [tokens, hidden]")
    if _dtype_name(x.dtype) not in _FLOAT_DTYPES:
        raise ValueError("moe_permute requires float16, bfloat16, or float32 x")
    if topk_ids.ndim != 2 or int(topk_ids.shape[1]) < 1:
        raise ValueError("moe_permute requires 2-D topk_ids [tokens, topk]")
    if _dtype_name(topk_ids.dtype) not in _INT_DTYPES:
        raise ValueError("moe_permute requires int32 or int64 topk_ids")
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(topk_ids.shape[1])
    if int(topk_ids.shape[0]) != tokens:
        raise ValueError("moe_permute topk_ids.shape[0] must match x.shape[0]")
    if not _is_int(num_experts) or num_experts < 1 or num_experts > _INT32_MAX:
        raise ValueError("moe_permute requires 1 <= num_experts <= INT32_MAX")
    if not isinstance(stable, bool):
        raise TypeError("moe_permute stable must be bool")

    expanded = tokens * topk
    if expanded > _INT32_MAX:
        raise ValueError("moe_permute expanded rows exceed int32 range")
    _check_alloc_bytes(num_experts + 1, 8, "moe_permute expert_first_token_offset")
    _check_alloc_bytes(expanded * hidden, _DTYPE_BYTES[_dtype_name(x.dtype)], "moe_permute permuted_x")
    _check_alloc_bytes(expanded, 4, "moe_permute index maps")
    needs_grad = (not jt.flags.no_grad) and bool(x.requires_grad)
    if tokens == 0:
        with _device_scope_like(x, prefer_reference=True), jt.flag_scope(
            amp_reg=jt.amp_flags.disabled
        ):
            return (
                _empty_grad_zero(x, (0, hidden), x.dtype, needs_grad, jt),
                jt.zeros((num_experts + 1,), dtype="int64").stop_grad(),
                jt.zeros((0, topk), dtype="int32").stop_grad(),
                jt.zeros((0,), dtype="int32").stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.moe_permute.inference",
        x,
        topk_ids,
    )
    if kernel is not None:
        out = kernel(x, topk_ids, num_experts, stable=stable)
        if out is not None:
            return out

    routes_np = _to_int64_numpy(topk_ids).reshape(-1)
    buckets = [[] for _ in range(num_experts)]
    for i in range(expanded):
        e = int(routes_np[i])
        if 0 <= e < num_experts:
            buckets[e].append(i)

    offsets_np = np.zeros((num_experts + 1,), dtype=np.int64)
    perm_np = np.full((expanded,), -1, dtype=np.int32)
    inv_np = np.full((expanded,), -1, dtype=np.int32)
    pos = 0
    for e in range(num_experts):
        offsets_np[e] = pos
        for idx in buckets[e]:
            perm_np[pos] = np.int32(idx)
            inv_np[idx] = np.int32(pos)
            pos += 1
    offsets_np[num_experts] = pos

    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        if hidden == 0:
            permuted_x = _empty_grad_zero(x, (expanded, 0), x.dtype, needs_grad, jt)
        else:
            row_src_np = np.where(perm_np >= 0, perm_np // topk, 0).astype(np.int32)
            valid_mask_np = perm_np >= 0
            row_src = jt.array(row_src_np, dtype="int32").stop_grad()
            permuted_x = x[row_src]
            if not bool(np.all(valid_mask_np)):
                mask_jt = jt.array(valid_mask_np, dtype="bool").unsqueeze(1).stop_grad()
                permuted_x = jt.where(mask_jt, permuted_x, jt.zeros_like(permuted_x).stop_grad())
            if not needs_grad:
                permuted_x = permuted_x.stop_grad()

        return (
            permuted_x,
            jt.array(offsets_np, dtype="int64").stop_grad(),
            jt.array(inv_np.reshape(tokens, topk), dtype="int32").stop_grad(),
            jt.array(perm_np, dtype="int32").stop_grad(),
        )


__all__ = [
    "moe_topk",
    "moe_grouped_topk",
    "moe_hash_route",
    "moe_batched_align_block_size",
    "moe_grouped_align_block_size",
    "moe_permute",
]
