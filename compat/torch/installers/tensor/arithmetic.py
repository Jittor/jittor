"""Torch tensor arithmetic ownership."""

import math

import jittor as jt
import numpy as np

from jittor._core.dtypes import var_dtype_name
from jittor._runtime.dispatch import backend_op

from ..._dispatch_mode import _active_threads
from ..._tf_fast import maybe_dispatch_unary_tf
from ...context import get_install_context

_BACKEND_BINARY_EXT = backend_op("binary_ext")
_ARITH_PLAIN_TYPES = ()
from ...types import _device_type_name, _dtype_to_str


def _scaled_add_operands(left, right, alpha, *, inplace=False):
    """Apply alpha after promotion, including the CPU Half range check."""
    if isinstance(alpha, np.generic) and alpha.dtype.kind in "biuf":
        alpha = alpha.item()
    if not isinstance(left, jt.Var):
        return left, right * alpha
    common = left_dtype = var_dtype_name(left)
    if isinstance(right, jt.Var):
        right_dtype = var_dtype_name(right)
        has_half = "float16" in (left_dtype, right_dtype)
        if left_dtype != right_dtype and (has_half or inplace):
            namespace = get_install_context(jt).target_namespace
            common = _dtype_to_str(namespace.result_type(left, right))
            if common is not None:
                if has_half and left_dtype != common:
                    left = left.cast(common)
                if right_dtype != common:
                    right = right.cast(common)
    if common == "float16" and isinstance(alpha, (int, float)) and _device_type_name(left.device) == "cpu":
        if abs(alpha) > 65504 and math.isfinite(alpha):
            raise RuntimeError("value cannot be converted to type c10::Half without overflow")
        alpha = float(np.float16(alpha))
    return left, right * alpha


def _round_half_gradient(grad):
    return grad.float16().float32()


def _half_scalar_product(x, scale):
    """Keep the FP32 multiply differentiable, including its mixed derivatives."""
    # Round each product before the broadcast reduction and its sum after
    # reduction. Both hooks belong to this use only, never to the caller's
    # scalar, which may also feed unrelated FP32 expressions.
    local = jt.ops.reshape(scale, (1,))
    # A broadcast can be cloned for a higher derivative. Give its
    # consumer a private view so the hook stays on the differentiated path.
    expanded = jt.ops.reshape(local.broadcast(x), x.shape)
    local._set_grad_hook(_round_half_gradient)
    expanded._set_grad_hook(_round_half_gradient)
    return (x.float32() * expanded).float16()


def foreach_zero_(tensors):
    """Clear detached/no-grad tensor lists through the existing zero_ owner."""
    from importlib import import_module
    owner = import_module(__package__)
    if not isinstance(tensors, (list, tuple)):
        raise TypeError("_foreach_zero_ requires a list or tuple of Tensors")
    if not tensors:
        raise RuntimeError("Tensor list must have at least one tensor.")
    # Validate the whole list before any write. The native zero_ owner does not
    # provide Torch's ZeroBackward edge, so do not silently detach that path.
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, owner.jt.Var):
            raise TypeError("expected Tensor as element %d" % index)
        if tensor._has_view_provenance() and not tensor._storage_view_is_physical():
            raise NotImplementedError("_foreach_zero_ view tensor lists are unsupported")
        if not tensor._storage_is_contiguous():
            raise NotImplementedError("_foreach_zero_ non-contiguous tensor lists are unsupported")
        if tensor.requires_grad and not owner.jt.flags.no_grad:
            if tensor.is_leaf:
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
            raise NotImplementedError("_foreach_zero_ differentiable tensor lists are unsupported")
    with owner.jt.no_grad():
        for tensor in tensors:
            tensor.zero_()
    return tensors


def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    """Replace NaN, +inf, and -inf without altering finite values."""
    extra_kw = {}
    if nan != 0.0:
        extra_kw["nan"] = nan
    if posinf is not None:
        extra_kw["posinf"] = posinf
    if neginf is not None:
        extra_kw["neginf"] = neginf
    handled, res = maybe_dispatch_unary_tf(
        nan_to_num, input, extra_kwargs=extra_kw or None, op_name="nan_to_num"
    )
    if handled:
        return res
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    jt = _owner.jt
    dname = str(input.dtype).replace("torch.", "")
    if dname in ("complex64", "complex128"):
        as_real = jt.nn.view_as_real(input)
        cleaned = nan_to_num(as_real, nan=nan, posinf=posinf, neginf=neginf)
        return jt.nn.view_as_complex(cleaned)
    if dname not in ("float16", "bfloat16", "float32", "float64"):
        return input.clone()
    if nan is None:
        nan = 0.0
    if posinf is None or neginf is None:
        if dname == "float64":
            fmax = 1.7976931348623157e+308
        elif dname == "float16":
            fmax = 65504.0
        elif dname == "bfloat16":
            fmax = 3.3895313892515355e+38
        else:
            fmax = _owner._FLOAT32_MAX
        upper = fmax if posinf is None else posinf
        lower = -fmax if neginf is None else neginf
    else:
        upper = posinf
        lower = neginf
    nan_val = 0.0 if nan is None else float(nan)
    upper_f = float(upper)
    lower_f = float(lower)
    if (dname in ("float16", "bfloat16", "float32")
            and getattr(input, "placement_backend", 0) == 2
            and int(input.numel()) > 0):
        import math
        if math.isfinite(nan_val) and math.isfinite(upper_f) and math.isfinite(lower_f):
            from jittor.backends.acl.kernels.ops.nantonum_op import nan_to_num_acl
            acl_out = nan_to_num_acl(input, nan_val, upper_f, lower_f)
            if acl_out is not None:
                return acl_out
    from jittor._core.var import device_scope_like
    from jittor._runtime.dispatch import dispatch_context
    if (dname in ("float16", "bfloat16", "float32", "float64")
            and (jt.flags.no_grad or not getattr(input, "requires_grad", False))
            and dispatch_context(input).backend == "cuda"
            and input.numel() > 0):
        # Single-pass CUDA kernel avoids allocating 3 full_like buffers + 6 ops.
        src = input if input._storage_is_contiguous() else input.contiguous()
        if dname == "float64":
            cuda_src = """
__global__ static void jt_nan_to_num_f64(const double* __restrict__ inp, double* __restrict__ out,
                                         int64_t n, double nan_v, double pos_v, double neg_v) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = inp[i];
    if (isnan(v)) v = nan_v;
    else if (isinf(v)) v = (v > 0.0) ? pos_v : neg_v;
    out[i] = v;
}
int64_t n = in0->num;
if (n > 0) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    jt_nan_to_num_f64<<<blocks, threads>>>((const double*)in0_p, (double*)out0_p, n,
                                           data["nan"], data["upper"], data["lower"]);
}
"""
        elif dname == "float32":
            cuda_src = """
__global__ static void jt_nan_to_num_f32(const float* __restrict__ inp, float* __restrict__ out,
                                         int64_t n, float nan_v, float pos_v, float neg_v) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = inp[i];
    if (isnan(v)) v = nan_v;
    else if (isinf(v)) v = (v > 0.0f) ? pos_v : neg_v;
    out[i] = v;
}
int64_t n = in0->num;
if (n > 0) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    jt_nan_to_num_f32<<<blocks, threads>>>((const float*)in0_p, (float*)out0_p, n,
                                           (float)data["nan"], (float)data["upper"], (float)data["lower"]);
}
"""
        else:
            # float16 / bfloat16: vectorized 4 elements per thread via in0_type
            cuda_src = """
__global__ static void jt_nan_to_num_16(const in0_type* __restrict__ inp, out0_type* __restrict__ out,
                                        int64_t n, float nan_v, float pos_v, float neg_v) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = (float)inp[idx + k];
            if (isnan(v)) v = nan_v;
            else if (isinf(v)) v = (v > 0.0f) ? pos_v : neg_v;
            out[idx + k] = (out0_type)v;
        }
    } else {
        for (int64_t i = idx; i < n && i < idx + 4; ++i) {
            float v = (float)inp[i];
            if (isnan(v)) v = nan_v;
            else if (isinf(v)) v = (v > 0.0f) ? pos_v : neg_v;
            out[i] = (out0_type)v;
        }
    }
}
int64_t n = in0->num;
if (n > 0) {
    int threads = 256;
    int blocks = (int)((n + threads * 4 - 1) / (threads * 4));
    jt_nan_to_num_16<<<blocks, threads>>>(in0_p, out0_p, n,
                                          (float)data["nan"], (float)data["upper"], (float)data["lower"]);
}
"""
        nan_val = 0.0 if nan is None else float(nan)
        return jt.code(
            src.shape, dname, [src],
            cuda_src=cuda_src,
            data={"nan": nan_val, "upper": float(upper), "lower": float(lower)},
        ).stop_grad()
    with device_scope_like(input, prefer_reference=True):
        def _const_like(val):
            if dname == "float64":
                import numpy as _np
                return jt.array(_np.array(val, dtype=_np.float64), dtype="float64").broadcast(input.shape).stop_grad()
            return jt.full_like(input, val).stop_grad()
        is_nan = jt.isnan(input)
        is_posinf = input == float("inf")
        is_neginf = input == float("-inf")
        out = jt.ternary(is_nan, _const_like(nan_val), input)
        out = jt.ternary(is_posinf, _const_like(upper_f), out)
        out = jt.ternary(is_neginf, _const_like(lower_f), out)
    return out


def logaddexp(input, other):
    """Return ``log(exp(input) + exp(other))`` without overflowing exp()."""
    if not _active_threads and type(input) in _ARITH_PLAIN_TYPES and type(other) in _ARITH_PLAIN_TYPES:
        if input.dtype == other.dtype and not input._is_meta and not other._is_meta:
            res = _BACKEND_BINARY_EXT(input, other, 9)
            if res is not None:
                return res
    elif _active_threads or (_ARITH_PLAIN_TYPES and (
            (type(input) not in _ARITH_PLAIN_TYPES and not isinstance(input, (int, float, bool)))
            or (type(other) not in _ARITH_PLAIN_TYPES and not isinstance(other, (int, float, bool))))):
        from ...wrapper_subclass import dispatch_public_op
        handled, res = dispatch_public_op("logaddexp", (input, other), {}, logaddexp)
        if handled:
            return res
    from ..core import _promote_to_float_dtype
    common_name = _promote_to_float_dtype(input, other)
    if not isinstance(input, jt.Var):
        input = jt.array(input, dtype=common_name)
    if not isinstance(other, jt.Var):
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            other = jt.array(other, dtype=common_name)
    if var_dtype_name(input) != common_name:
        input = input.cast(common_name)
    if var_dtype_name(other) != common_name:
        other = other.cast(common_name)
    if not getattr(input, "_is_meta", False) and not getattr(other, "_is_meta", False):
        res = _BACKEND_BINARY_EXT(input, other, 9)
        if res is not None:
            return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.logaddexp", input, other)
    if fast is not None:
        return fast

    compute_name = "float32" if common_name in ("float16", "bfloat16") else common_name

    class _LogAddExp(jt.Function):
        def execute(self, a, b):
            from jittor._core.var import device_scope_like
            self.a = a
            self.b = b
            with device_scope_like(a, prefer_reference=True):
                ac = a.cast(compute_name) if str(a.dtype).replace("torch.", "") != compute_name else a
                bc = b.cast(compute_name) if str(b.dtype).replace("torch.", "") != compute_name else b
                shift = jt.maximum(ac, bc)
                same_inf = (ac == bc) & jt.isinf(ac)
                safe_diff = jt.ternary(same_inf, jt.zeros_like(shift).stop_grad(), jt.abs(ac - bc))
                out = jt.ternary(same_inf, shift, shift + jt.log1p(jt.exp(-safe_diff)))
                if str(out.dtype).replace("torch.", "") != common_name:
                    out = out.cast(common_name)
                return out

        def grad(self, grad_output):
            from jittor.ops.numerical import _reduce_broadcast_num
            a, b = self.a, self.b
            ac = a.cast(compute_name) if str(a.dtype).replace("torch.", "") != compute_name else a
            bc = b.cast(compute_name) if str(b.dtype).replace("torch.", "") != compute_name else b
            gc = grad_output.cast(compute_name) if str(grad_output.dtype).replace("torch.", "") != compute_name else grad_output
            da = _reduce_broadcast_num(gc * jt.sigmoid(ac - bc), a.shape)
            db = _reduce_broadcast_num(gc * jt.sigmoid(bc - ac), b.shape)
            if str(da.dtype).replace("torch.", "") != str(a.dtype).replace("torch.", ""):
                da = da.cast(a.dtype)
            if str(db.dtype).replace("torch.", "") != str(b.dtype).replace("torch.", ""):
                db = db.cast(b.dtype)
            return da, db

    return _LogAddExp.apply(input, other)
