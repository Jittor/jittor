"""Public squared-ReLU and gated RMSNorm primitives.

Provides general-purpose ops with portable differentiable CPU/GPU graphs
and native CUDA inference kernels:

- ``relu2`` / ``ReLU2``: squared ReLU ``max(x, 0)^2`` preserving NaN and
  normalizing ``-0.0`` to ``+0.0``.
- ``gated_rms_norm`` / ``GatedRMSNorm``: fused RMSNorm with elementwise
  activated gate (``silu``/``swish``, ``gelu``, ``relu``, ``sigmoid``, or
  ``none``), supporting both ``norm_before_gate=True`` (e.g. Gated DeltaNet)
  and ``norm_before_gate=False`` (e.g. Mamba-2), optional ``weight=None``,
  and optional ``weight_offset``.
"""

import math

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.module import Module
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_CUDA_DTYPES = ("float16", "bfloat16", "float32")
_ACTIVATIONS = {
    "none": "none",
    "silu": "silu",
    "swish": "silu",
    "gelu": "gelu",
    "relu": "relu",
    "sigmoid": "sigmoid",
}
_INV_SQRT2 = 0.70710678118654752440
_INV_SQRT_2PI = 0.39894228040143267794


def _jt():
    import jittor as jt
    return jt


_INT64_MAX = 0x7FFFFFFFFFFFFFFF


def _check_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)


def _check_alloc_elems(total_elems, elem_bytes=8, name="tensor"):
    if total_elems < 0 or total_elems * elem_bytes > _INT64_MAX:
        raise ValueError("%s element count overflows allocation bounds: %d" % (name, total_elems))


def _scaled_rms_norm_fp64(val, eps_f, jt):
    """Overflow/underflow-safe RMSNorm in FP64 preserving exact derivatives and NaN/Inf."""
    abs_val = jt.abs(val)
    row_max = abs_val.max(dim=-1, keepdims=True)
    sqrt_eps = math.sqrt(eps_f) if eps_f > 0.0 else 0.0
    scale_raw = jt.maximum(row_max, sqrt_eps) if sqrt_eps > 0.0 else row_max
    # Treat scale as a positive finite constant per row so forward and higher-order
    # derivatives are algebraically identical to val / sqrt(mean(val^2) + eps)
    # without any abs/max subgradient kinks.
    is_finite = jt.isfinite(row_max)
    use_scaled = is_finite & (scale_raw > 0.0)
    safe_m = jt.where(use_scaled, scale_raw, jt.ones_like(scale_raw)).stop_grad()
    scaled_val = val / safe_m
    eps_ratio = (sqrt_eps / safe_m) if sqrt_eps > 0.0 else 0.0
    eps_scaled = (eps_ratio * eps_ratio) if sqrt_eps > 0.0 else 0.0
    rms_scaled = jt.sqrt((scaled_val * scaled_val).mean(dim=-1, keepdims=True) + eps_scaled)
    norm_scaled = scaled_val / rms_scaled
    # Unscaled fallback only executes for zero-with-eps=0 or non-finite rows.
    safe_unscaled_val = jt.where(use_scaled, jt.zeros_like(val), val)
    norm_unscaled = safe_unscaled_val * jt.rsqrt((safe_unscaled_val * safe_unscaled_val).mean(dim=-1, keepdims=True) + eps_f)
    return jt.where(use_scaled, norm_scaled, norm_unscaled)


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.gated_ops_cuda  # noqa: F401


def _empty_grad_zero(sources, shape, dtype, needs_grad, ref, jt):
    with _device_scope_like(ref, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        out = jt.zeros(shape, dtype=dtype)
        if needs_grad:
            for src in sources:
                if src is not None and bool(src.requires_grad):
                    ez = src.reshape((-1,))[:0].sum().cast(dtype)
                    if shape:
                        ez = ez.reshape((1,) * len(shape)).broadcast(shape)
                    out = out + ez
        else:
            out = out.stop_grad()
        return out


def _apply_gate_activation(g, activation, jt):
    """Apply gate activation in FP64 with overflow- and cancellation-safe tails."""
    if activation == "none":
        return g
    zero = jt.zeros_like(g)
    if activation == "relu":
        return jt.where(g <= zero, zero, g)
    if activation == "sigmoid":
        pos = g >= zero
        g_pos = jt.where(pos, g, zero)
        g_neg = jt.where(pos, zero, g)
        e_branch = jt.where(pos, jt.exp(-g_pos), jt.exp(g_neg))
        inv = 1.0 / (1.0 + e_branch)
        return jt.where(pos, inv, e_branch * inv)
    if activation == "silu":
        pos = g >= zero
        g_pos = jt.where(pos, g, zero)
        g_neg = jt.where(pos, zero, g)
        e_branch = jt.where(pos, jt.exp(-g_pos), jt.exp(g_neg))
        inv = 1.0 / (1.0 + e_branch)
        neg_zero = jt.logical_not(pos) & (e_branch == zero)
        g_neg_safe = jt.where(pos | neg_zero, zero, g)
        return jt.where(pos, g_pos * inv, jt.where(neg_zero, zero, (g_neg_safe * e_branch) * inv))
    # gelu: exact erf on g >= -6.5 (FP64 keeps 1e-6+ accuracy down to -6.5);
    # asymptotic expansion on deep negative tail (-39 < g < -6.5) covers the
    # full representable FP64 range (down to subnormal ~5e-324 near -38.6)
    # without 1 + erf cancellation or g*g overflow, preserving smooth derivatives.
    main_mask = g >= -6.5
    g_main = jt.where(main_mask, g, zero)
    val_main = 0.5 * g_main * (1.0 + jt.erf(g_main * _INV_SQRT2))
    tail_mask = jt.logical_not(main_mask) & (g > -39.0)
    g_tail = jt.where(tail_mask, g, jt.ones_like(g) * (-6.5))
    inv_g2 = 1.0 / (g_tail * g_tail)
    asym = 1.0 + inv_g2 * (-1.0 + inv_g2 * (3.0 + inv_g2 * (-15.0 + inv_g2 * 105.0)))
    val_tail = (-_INV_SQRT_2PI) * asym * jt.exp(-0.5 * (g_tail * g_tail))
    val_neg = jt.where(tail_mask, val_tail, jt.where(g == g, zero, g))
    return jt.where(main_mask, val_main, val_neg)


def _get_amp_safe_fn_cls(jt):
    cls = getattr(_get_amp_safe_fn_cls, "_cls", None)
    if cls is not None and issubclass(cls, jt.Function):
        return cls

    class _AmpSafeFn(jt.Function):
        def __init__(self, fn, out_dtypes, jt_mod):
            self._fn = fn
            self._out_dtypes = tuple(out_dtypes)
            self._jt = jt_mod

        def execute(self, *args):
            self._args = args
            self._req_mask = tuple(
                (not bool(a.is_stop_grad())) and bool(a.requires_grad) for a in args
            )
            jt_mod = self._jt
            with _device_scope_like(args[0], prefer_reference=True), jt_mod.flag_scope(
                amp_reg=jt_mod.amp_flags.disabled
            ):
                outs = self._fn(*(a.detach().float64() for a in args))
                res = tuple(o.cast(dt) for o, dt in zip(outs, self._out_dtypes))
            return res[0] if len(res) == 1 else res

        def grad(self, *dys):
            args = self._args
            n_in = len(args)
            req = [i for i, need in enumerate(self._req_mask) if need]
            act = [(i, d) for i, d in enumerate(dys) if d is not None]
            if not req or not act:
                return None if n_in == 1 else (None,) * n_in
            fn = self._fn
            jt_mod = self._jt
            req_set = set(req)

            def _vjp(*vargs):
                with jt_mod.flag_scope(no_grad=0):
                    xs = [v.start_grad() if i in req_set else v for i, v in enumerate(vargs[:n_in])]
                    ys = fn(*xs)
                    loss = None
                    for (i, _), d in zip(act, vargs[n_in:]):
                        term = (ys[i] * d).sum()
                        loss = term if loss is None else (loss + term)
                    return tuple(jt_mod.grad(loss, [xs[i] for i in req]))

            req_dtypes = tuple(_dtype_name(args[i].dtype) for i in req)
            outer_no_grad = bool(jt_mod.flags.no_grad)
            with jt_mod.flag_scope(no_grad=0):
                gs = _AmpSafeFn(_vjp, req_dtypes, jt_mod)(*args, *(d for _, d in act))
            if len(req) == 1:
                gs = (gs,)
            if outer_no_grad:
                gs = tuple(g.stop_grad() for g in gs)
            out = [None] * n_in
            for idx, g in zip(req, gs):
                out[idx] = g
            return out[0] if n_in == 1 else tuple(out)

    _get_amp_safe_fn_cls._cls = _AmpSafeFn
    return _AmpSafeFn


def relu2(x):
    """Apply squared ReLU: ``max(x, 0)^2``.

    Clamps non-positive values (including ``-0.0`` and ``-inf``) to ``+0.0``
    and preserves ``NaN``. Uses FP32 accumulation for FP16/BF16/FP32 inputs
    and FP64 for FP64 inputs.
    """
    jt = _jt()
    _check_var(x, "x", jt)
    dtype = _dtype_name(x.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("relu2 dtype must be one of %r, got %s" % (_FLOAT_DTYPES, dtype))

    orig_shape = tuple(int(s) for s in x.shape)
    total = 1
    for dim in orig_shape:
        total *= dim
    _check_alloc_elems(total, 8, "relu2")
    needs_grad = (not bool(jt.flags.no_grad)) and bool(x.requires_grad)

    if total == 0:
        return _empty_grad_zero((x,), orig_shape, dtype, needs_grad, x, jt)

    if jt.flags.use_cuda and not needs_grad and dtype in _CUDA_DTYPES:
        _maybe_load_cuda_kernels(jt)
        kernel = select_kernel("nn.relu2.inference", x)
        if kernel is not None:
            res = kernel(x)
            if res is not None:
                return res

    acc_dtype = "float64" if dtype == "float64" else "float32"
    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        xa = x.cast(acc_dtype)
        zero = jt.zeros_like(xa)
        pos = jt.where(xa <= zero, zero, xa)
        out = (pos * pos).cast(dtype)
        return out if needs_grad else out.stop_grad()


class ReLU2(Module):
    """Stateless module applying :func:`relu2`."""

    def execute(self, x):
        return relu2(x)


def gated_rms_norm(
    x,
    weight,
    gate,
    eps=1e-6,
    *,
    activation="silu",
    norm_before_gate=True,
    weight_offset=0.0,
):
    """Fused RMSNorm with elementwise activated gating.

    Parameters
    ----------
    x : jt.Var
        Floating-point input tensor of shape ``[..., hidden]`` (``hidden > 0``).
    weight : jt.Var or None
        Optional 1D ``[hidden]`` affine scale weight.
    gate : jt.Var
        Floating-point gate tensor with the exact same shape as ``x``.
    eps : float, default 1e-6
        Non-negative finite RMSNorm epsilon.
    activation : str, default "silu"
        Gate activation: ``"silu"`` (alias ``"swish"``), ``"gelu"``,
        ``"relu"``, ``"sigmoid"``, or ``"none"``.
    norm_before_gate : bool, default True
        If True, compute ``rmsnorm(x, weight) * act(gate)``; otherwise compute
        ``rmsnorm(x * act(gate), weight)``.
    weight_offset : float, default 0.0
        Additive offset added to ``weight`` when ``weight is not None``.
    """
    jt = _jt()
    _check_var(x, "x", jt)
    _check_var(gate, "gate", jt)
    if weight is not None:
        _check_var(weight, "weight", jt)

    if not isinstance(norm_before_gate, bool):
        raise TypeError("norm_before_gate must be a bool")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a non-negative finite float")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError("eps must be a non-negative finite float, got %r" % (eps,))
    if isinstance(weight_offset, bool) or not isinstance(weight_offset, (int, float)):
        raise TypeError("weight_offset must be a finite float")
    offset_f = float(weight_offset)
    if not math.isfinite(offset_f):
        raise ValueError("weight_offset must be finite, got %r" % (weight_offset,))
    if not isinstance(activation, str):
        raise TypeError("activation must be a str")
    act = _ACTIVATIONS.get(activation)
    if act is None:
        raise ValueError(
            "activation must be one of %r, got %r" % (tuple(sorted(_ACTIVATIONS)), activation)
        )

    x_dtype = _dtype_name(x.dtype)
    g_dtype = _dtype_name(gate.dtype)
    if x_dtype not in _FLOAT_DTYPES:
        raise ValueError("x dtype must be one of %r, got %s" % (_FLOAT_DTYPES, x_dtype))
    if g_dtype not in _FLOAT_DTYPES:
        raise ValueError("gate dtype must be one of %r, got %s" % (_FLOAT_DTYPES, g_dtype))
    w_dtype = None
    if weight is not None:
        w_dtype = _dtype_name(weight.dtype)
        if w_dtype not in _FLOAT_DTYPES:
            raise ValueError("weight dtype must be one of %r, got %s" % (_FLOAT_DTYPES, w_dtype))

    x_shape = tuple(int(s) for s in x.shape)
    g_shape = tuple(int(s) for s in gate.shape)
    if len(x_shape) < 1 or x_shape[-1] <= 0:
        raise ValueError("x must have rank >= 1 and positive last dimension, got %r" % (x_shape,))
    if g_shape != x_shape:
        raise ValueError("gate shape %r must match x shape %r" % (g_shape, x_shape))
    hidden = x_shape[-1]
    if weight is not None:
        w_shape = tuple(int(s) for s in weight.shape)
        if len(w_shape) != 1 or w_shape[0] != hidden:
            raise ValueError("weight must be 1D [%d], got %r" % (hidden, w_shape))

    total_rows = 1
    for dim in x_shape[:-1]:
        total_rows *= dim
    _check_alloc_elems(total_rows * hidden, 8, "gated_rms_norm")
    needs_grad = (not bool(jt.flags.no_grad)) and any(
        bool(t.requires_grad) for t in (x, weight, gate) if t is not None
    )

    if total_rows == 0:
        return _empty_grad_zero((x, weight, gate), x_shape, x_dtype, needs_grad, x, jt)

    cuda_dtypes_ok = (
        x_dtype in _CUDA_DTYPES
        and g_dtype in _CUDA_DTYPES
        and (w_dtype is None or w_dtype in _CUDA_DTYPES)
    )
    if jt.flags.use_cuda and not needs_grad and cuda_dtypes_ok:
        _maybe_load_cuda_kernels(jt)
        probe_tensors = (x, gate) if weight is None else (x, weight, gate)
        kernel = select_kernel("nn.gated_rms_norm.inference", *probe_tensors)
        if kernel is not None:
            res = kernel(
                x, weight, gate,
                eps=eps_f,
                activation=act,
                norm_before_gate=norm_before_gate,
                weight_offset=offset_f,
            )
            if res is not None:
                return res

    def _norm_graph(*g_args):
        xa, g_in = g_args[0], g_args[1]
        ga = _apply_gate_activation(g_in, act, jt)
        wa = None
        if weight is not None:
            wa = g_args[2].reshape((1,) * (len(x_shape) - 1) + (hidden,))
            if offset_f != 0.0:
                wa = wa + offset_f
        if norm_before_gate:
            u = _scaled_rms_norm_fp64(xa, eps_f, jt)
            if wa is not None:
                u = u * wa
            y = u * ga
        else:
            v = xa * ga
            y = _scaled_rms_norm_fp64(v, eps_f, jt)
            if wa is not None:
                y = y * wa
        return (y,)

    if needs_grad:
        fn_args = (x, gate, weight) if weight is not None else (x, gate)
        return _get_amp_safe_fn_cls(jt)(_norm_graph, (x_dtype,), jt)(*fn_args)

    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        g_args = (x.float64(), gate.float64(), weight.float64()) if weight is not None else (x.float64(), gate.float64())
        return _norm_graph(*g_args)[0].cast(x_dtype).stop_grad()


class GatedRMSNorm(Module):
    """Stateful RMSNorm with elementwise activated gating."""

    def __init__(
        self,
        hidden_size,
        eps=1e-6,
        *,
        activation="silu",
        norm_before_gate=True,
        weight_offset=0.0,
        elementwise_affine=True,
        dtype="float32",
    ):
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive int, got %r" % (hidden_size,))
        if not isinstance(norm_before_gate, bool):
            raise TypeError("norm_before_gate must be a bool")
        if not isinstance(elementwise_affine, bool):
            raise TypeError("elementwise_affine must be a bool")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("eps must be a non-negative finite float")
        eps_f = float(eps)
        if not math.isfinite(eps_f) or eps_f < 0.0:
            raise ValueError("eps must be a non-negative finite float, got %r" % (eps,))
        if isinstance(weight_offset, bool) or not isinstance(weight_offset, (int, float)):
            raise TypeError("weight_offset must be a finite float")
        offset_f = float(weight_offset)
        if not math.isfinite(offset_f):
            raise ValueError("weight_offset must be finite, got %r" % (weight_offset,))
        if not isinstance(activation, str) or activation not in _ACTIVATIONS:
            raise ValueError(
                "activation must be one of %r, got %r" % (tuple(sorted(_ACTIVATIONS)), activation)
            )
        dt = _dtype_name(dtype)
        if dt not in _FLOAT_DTYPES:
            raise ValueError("dtype must be one of %r, got %r" % (_FLOAT_DTYPES, dtype))

        self.hidden_size = hidden_size
        self.eps = eps_f
        self.activation = _ACTIVATIONS[activation]
        self.norm_before_gate = norm_before_gate
        self.weight_offset = offset_f
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            jt = _jt()
            self.weight = jt.init.constant((hidden_size,), dt, 1.0).contiguous()
        else:
            self.weight = None

    def execute(self, x, gate):
        jt = _jt()
        _check_var(x, "x", jt)
        x_shape = tuple(int(s) for s in x.shape)
        if len(x_shape) < 1 or x_shape[-1] != self.hidden_size:
            raise ValueError(
                "expected x last dimension %d, got %r" % (self.hidden_size, x_shape)
            )
        return gated_rms_norm(
            x,
            self.weight,
            gate,
            eps=self.eps,
            activation=self.activation,
            norm_before_gate=self.norm_before_gate,
            weight_offset=self.weight_offset,
        )
