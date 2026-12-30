"""Fast Walsh-Hadamard Transform (FWHT) along the last power-of-two dimension."""
import math
import numpy as np

_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32", "float64")
_HADAMARD_FUNCTION_CLS = None


def _validate_scale(scale):
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("hadamard_transform scale must be a finite real scalar")
    value = float(scale)
    if not math.isfinite(value):
        raise ValueError("hadamard_transform scale must be finite")
    return value


def _hadamard_portable(x, scale_f, out_dtype, orig_shape, numel, width):
    import jittor as jt
    from jittor._core.var import device_scope_like

    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    if numel == 0:
        with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
             device_scope_like(x, prefer_reference=True):
            return (x * 0.0).cast(out_dtype)

    if width == 1:
        with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
             device_scope_like(x, prefer_reference=True):
            if scale_f == 1.0:
                return x.clone()
            scale_v = jt.array(np.asarray(scale_f, dtype=np.float64))
            return (x.float64() * scale_v).cast(out_dtype)

    with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
         device_scope_like(x, prefer_reference=True):
        rows = numel // width
        h = x.float64().reshape((rows, width))
        prescaled = None
        if out_dtype == "float64":
            log_w = width.bit_length() - 1
            thresh = jt.array(np.asarray([[math.ldexp(1.0, 1022 - log_w)]], dtype=np.float64))
            prescaled = (jt.abs(h).max(dim=1, keepdims=True) > thresh).stop_grad()
            inv_w = jt.array(np.asarray([[math.ldexp(1.0, -log_w)]], dtype=np.float64))
            one = jt.array(np.asarray([[1.0]], dtype=np.float64))
            h = h * jt.ternary(prescaled, inv_w, one).stop_grad()

        step = 1
        while step < width:
            paired = h.reshape((rows, width // (2 * step), 2, step))
            a = paired[:, :, 0, :]
            b = paired[:, :, 1, :]
            h = jt.stack([a + b, a - b], dim=2).reshape((rows, width))
            step *= 2

        if prescaled is not None:
            scale_v = jt.array(np.asarray([[scale_f]], dtype=np.float64))
            if abs(scale_f) <= 1.0:
                scale_w = jt.array(np.asarray([[scale_f * float(width)]], dtype=np.float64))
                h = h * jt.ternary(prescaled, scale_w, scale_v).stop_grad()
            else:
                w_v = jt.array(np.asarray([[float(width)]], dtype=np.float64))
                one = jt.array(np.asarray([[1.0]], dtype=np.float64))
                h = (h * jt.ternary(prescaled, w_v, one).stop_grad()) * scale_v
        elif scale_f != 1.0:
            scale_v = jt.array(np.asarray(scale_f, dtype=np.float64))
            h = h * scale_v
        return h.reshape(orig_shape).cast(out_dtype)


def _get_hadamard_function_cls():
    global _HADAMARD_FUNCTION_CLS
    if _HADAMARD_FUNCTION_CLS is not None:
        return _HADAMARD_FUNCTION_CLS

    import jittor as jt
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor._core.var import device_scope_like

    class _HadamardTransformFunction(jt.Function):
        """Differentiable Sylvester FWHT with self-adjoint overflow-safe backward.

        Because the Sylvester Hadamard matrix ``H_n`` is symmetric, the adjoint of
        ``y = scale * (x @ H_n)`` is ``dx = scale * (dy @ H_n)`` -- the identical
        transform applied independently to ``grad_output`` with its own per-row
        overflow guard, avoiding premature ``grad_output * (scale * width)``
        overflow when differentiating through a prescaled forward row.
        """

        def __init__(self, scale_f, out_dtype, orig_shape, numel, width):
            self.scale_f = scale_f
            self.out_dtype = out_dtype
            self.orig_shape = orig_shape
            self.numel = numel
            self.width = width

        def execute(self, x):
            return _hadamard_portable(
                x, self.scale_f, self.out_dtype, self.orig_shape, self.numel, self.width
            )

        def grad(self, grad_output):
            if grad_output is None:
                return None
            amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
            g_dtype = _jittor_dtype_name(grad_output.dtype)
            if g_dtype != self.out_dtype:
                with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
                     device_scope_like(grad_output, prefer_reference=True):
                    grad_output = grad_output.cast("float64")
                gx = hadamard_transform(grad_output, scale=self.scale_f)
                if self.out_dtype != "float64":
                    with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
                         device_scope_like(grad_output, prefer_reference=True):
                        gx = gx.cast(self.out_dtype)
                return gx
            return hadamard_transform(grad_output, scale=self.scale_f)

    _HADAMARD_FUNCTION_CLS = _HadamardTransformFunction
    return _HADAMARD_FUNCTION_CLS


def hadamard_transform(x, *, scale=1.0):
    """Apply the Sylvester Fast Walsh-Hadamard Transform along the last axis.

    Computes ``scale * (x @ H_n)`` along the trailing dimension of power-of-two
    width ``n = 2**k``, where ``H_1 = [[1]]`` and
    ``H_{2m} = [[H_m, H_m], [H_m, -H_m]]``.

    For ``scale = n ** -0.5``, the transform is orthonormal and involutory
    (``hadamard_transform(hadamard_transform(x, scale=s), scale=s) == x``).

    On CUDA inference for supported widths, dispatches to a native CUDA
    warp-shuffle / shared-memory FWHT kernel (with two-pass Kronecker
    factorization for large widths). Otherwise executes a differentiable
    ``O(N log N)`` butterfly implementation in float64 with overflow-safe
    per-row power-of-two prescaling for extreme float64 magnitudes, a
    self-adjoint custom backward pass, and casts back to ``x.dtype``.
    Note: when a float64 row triggers per-row overflow prescaling
    (``max(|row|) > 2^(1022 - log2(n))``), every entry in that row is
    prescaled by ``1 / n`` before the butterfly, so deep subnormal entries in
    the same extreme-magnitude row may underflow prior to cancellation.
    """
    import jittor as jt
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor._core.flags import _output_requires_grad
    from jittor._runtime.dispatch import try_dispatch

    if not isinstance(x, jt.Var):
        raise TypeError("hadamard_transform expects a jittor.Var input")
    if x.ndim < 1:
        raise ValueError("hadamard_transform requires an input tensor with ndim >= 1")
    out_dtype = _jittor_dtype_name(x.dtype)
    if out_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "hadamard_transform supports float16, bfloat16, float32, or float64, got %r"
            % (out_dtype,)
        )
    orig_shape = tuple(int(d) for d in x.shape)
    width = orig_shape[-1]
    if width <= 0 or (width & (width - 1)) != 0:
        raise ValueError(
            "hadamard_transform last dimension must be a positive power of two, got %d"
            % width
        )
    scale_f = _validate_scale(scale)

    numel = 1
    for d in orig_shape:
        numel *= d

    if numel > 0 and width > 1:
        from jittor.backends.cuda.kernels.nn import hadamard_cuda as _hadamard_cuda  # noqa: F401

        fast = try_dispatch("nn.hadamard_transform.inference", x, scale=scale_f)
        if fast is not None:
            return fast

    if _output_requires_grad(x):
        return _get_hadamard_function_cls()(
            scale_f, out_dtype, orig_shape, numel, width
        )(x)

    return _hadamard_portable(x, scale_f, out_dtype, orig_shape, numel, width)


__all__ = ["hadamard_transform"]
