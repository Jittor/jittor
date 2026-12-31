"""Torch tensor arithmetic ownership."""

import math

import jittor as jt
import numpy as np

from jittor._core.dtypes import var_dtype_name
from ...context import get_install_context
from ...frontend import tensor_frontend
from ...tensor_state import compatibility_owner
from ...types import _device_type_name, _dtype_to_str


def _add_sub_number(value, name):
    if isinstance(value, jt.Var):
        if value.ndim or value.requires_grad:
            raise TypeError(f"{name} expects a number for alpha")
        return value.item()
    if isinstance(value, np.generic) and value.dtype.kind in "biufc":
        value = value.item()
    if not isinstance(value, (int, float, complex)):
        raise TypeError(f"{name} expects numeric scalars")
    return value


def _boolean_operand(value):
    if isinstance(value, jt.Var):
        return var_dtype_name(value) == "bool"
    return isinstance(value, (bool, np.bool_))


def _prepare_add_sub(left, right, alpha, *, subtract, inplace):
    """Check the original operands before scaling or entering an eager writer."""
    name = "sub" if subtract else "add"
    default_scale = type(alpha) is int and alpha == 1
    if not default_scale:
        alpha = _add_sub_number(alpha, name)
        if isinstance(alpha, int) and not -(1 << 63) <= alpha < (1 << 64):
            raise OverflowError("alpha is outside the integer scalar range")
    if subtract and (_boolean_operand(left) or _boolean_operand(right)):
        if inplace:
            left._check_inplace_autograd()
        raise RuntimeError("Subtraction with bool tensors is not supported")
    has_tensor = isinstance(left, jt.Var) or isinstance(right, jt.Var)
    if has_tensor and default_scale:
        return left, right, alpha, None

    # Check the scalar category before value shortcuts such as 1.0 == 1.
    if not isinstance(left, jt.Var):
        left = _add_sub_number(left, name)
    if not isinstance(right, jt.Var):
        right = _add_sub_number(right, name)
    namespace = get_install_context(jt).target_namespace
    dtype = namespace.result_type(left, right)
    if isinstance(alpha, bool) and dtype != namespace.bool:
        raise RuntimeError("Boolean alpha only supported for Boolean results.")
    if isinstance(alpha, float) and not (dtype.is_floating_point or dtype.is_complex):
        raise RuntimeError("For integral input tensors, alpha must not be a floating point number.")
    if isinstance(alpha, complex) and not dtype.is_complex:
        raise RuntimeError("For non-complex input tensors, alpha must not be a complex number.")
    if not has_tensor:
        left = namespace.tensor(left, dtype=dtype)
    if dtype == namespace.bool:
        # Multiplication by an integer would promote the RHS. Keep even a
        # zero contribution on its original device and in its original shape.
        if not alpha:
            right = right * False if isinstance(right, jt.Var) else False
        alpha = 1
    return left, right, alpha, _dtype_to_str(dtype)


def _scaled_add_sub(left, right, alpha, common, subtract):
    """Scale in the promoted dtype and round CUDA reduced floats only once."""
    if alpha == 1:
        return left - right if subtract else left + right
    work = common
    if common in ("float16", "bfloat16"):
        ref = left if isinstance(left, jt.Var) else right
        device = _device_type_name(ref.device)
        # A CPU scalar tensor may accompany a device-resident RHS.
        if device == "cpu" and ref.ndim == 0 and isinstance(right, jt.Var):
            device = _device_type_name(right.device)
        if device == "cuda":
            work = "float32"
        elif device == "cpu" and common == "float16":
            if abs(alpha) > 65504 and math.isfinite(alpha):
                raise RuntimeError("value cannot be converted to type c10::Half without overflow")
            alpha = float(np.float16(alpha))
    # A Python scalar can promote a narrow tensor even on the left.
    if isinstance(left, jt.Var) and var_dtype_name(left) != work:
        left = left.cast(work)
    if isinstance(right, jt.Var) and var_dtype_name(right) != work:
        right = right.cast(work)
    scaled = right * alpha
    result = left - scaled if subtract else left + scaled
    return result.cast(common) if work != common else result


def _reduced_scalar_product(x, scale, dtype):
    """Multiply with a typed FP32 scale, retaining reduced-dtype gradients."""
    if jt.flags.no_grad or scale.is_stop_grad():
        return (x.float32() * scale).cast(dtype)

    def round_gradient(grad):
        return grad.cast(dtype).float32()

    # Round each product before the broadcast reduction and its sum after
    # reduction. Both hooks belong to this use only, never to the caller's
    # scalar, which may also feed unrelated FP32 expressions.
    local = jt.ops.reshape(scale, (1,))
    # A broadcast can be cloned for a higher derivative. Give its
    # consumer a private view so the hook stays on the differentiated path.
    expanded = jt.ops.reshape(local.broadcast(x), x.shape)
    local._set_grad_hook(round_gradient)
    expanded._set_grad_hook(round_gradient)
    return (x.float32() * expanded).cast(dtype)


_EAGER_SHIFT = getattr(jt.core, "_cuda_eager_bitwise", None)


def _bitwise_binary(fn, left, right, *, shift_out=None):
    # Promotion must happen before broadcasting. Once a scalar has
    # expanded, the kernel cannot distinguish its rank from the vector's.
    if (shift_out is None and isinstance(left, jt.Var) and isinstance(right, jt.Var)
            and left.dtype == right.dtype):
        return fn(left, right)
    from ..core import _result_type_many
    dtype = _result_type_many(left, right)
    if not dtype.startswith(("int", "uint", "bool")):
        return fn(left, right)

    def operand(value):
        if isinstance(value, jt.Var):
            return value if var_dtype_name(value) == dtype else jt.unary(value, dtype)
        if isinstance(value, int):
            return jt.array(value, dtype=dtype)
        return value

    left, right = operand(left), operand(right)
    # CUDA left shift keeps high bits when writing a wider integer output.
    # Wrap scalar operands to their common dtype first. Other backends
    # truncate the shift result before the destination cast.
    if (isinstance(shift_out, jt.Var) and shift_out.placement_backend == 1
            and dtype != "bool" and isinstance(left, jt.Var) and isinstance(right, jt.Var)):
        target = var_dtype_name(shift_out)
        if target.startswith(("int", "uint")) and np.dtype(target).itemsize > np.dtype(dtype).itemsize:
            left, right = jt.unary(left, target), jt.unary(right, target)
    return fn(left, right)


def _bitwise_shift(input, other, out, fn, opcode, name):
    if out is None and _EAGER_SHIFT is not None:
        result = _EAGER_SHIFT(input, other, opcode)
        if result is not None:
            return result
    like = input if isinstance(input, jt.Var) else other
    with tensor_frontend(compatibility_owner(jt).Var, like=like, default_placement=False):
        result = _bitwise_binary(fn, input, other, shift_out=out if fn is jt.left_shift else None)
    if out is None:
        return result
    from ..core import _write_tensor_out
    return _write_tensor_out(out, result, name, (input, other), check_overlap=True)


def bitwise_left_shift(input, other, *, out=None):
    return _bitwise_shift(input, other, out, jt.left_shift, 3, "bitwise_left_shift")


def bitwise_right_shift(input, other, *, out=None):
    return _bitwise_shift(input, other, out, jt.right_shift, 4, "bitwise_right_shift")


def tensor_bitwise_left_shift(self, other):
    return bitwise_left_shift(self, other)


def tensor_bitwise_right_shift(self, other):
    return bitwise_right_shift(self, other)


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


_CE_BINARY_LOGADDEXP = None
_CE_BINARY_LOGADDEXP_PROBED = False


def logaddexp(input, other):
    """Return ``log(exp(input) + exp(other))`` without overflowing exp()."""
    global _CE_BINARY_LOGADDEXP, _CE_BINARY_LOGADDEXP_PROBED
    if not _CE_BINARY_LOGADDEXP_PROBED:
        import jittor as _jt_ce
        _CE_BINARY_LOGADDEXP = getattr(_jt_ce.core, "_cuda_eager_binary", None)
        _CE_BINARY_LOGADDEXP_PROBED = True
    if _CE_BINARY_LOGADDEXP is not None:
        out = _CE_BINARY_LOGADDEXP(input, other, 9)
        if out is not None:
            return out
    from importlib import import_module as _import_module
    from jittor._runtime.dispatch import backend_op
    from ..core import _promote_to_float_dtype
    _owner = _import_module(__package__)
    jt = _owner.jt
    common_name = _promote_to_float_dtype(input, other)
    if not isinstance(input, jt.Var):
        input = jt.array(input, dtype=common_name)
    if not isinstance(other, jt.Var):
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            other = jt.array(other, dtype=common_name)
    if str(input.dtype).replace("torch.", "") != common_name:
        input = input.cast(common_name)
    if str(other.dtype).replace("torch.", "") != common_name:
        other = other.cast(common_name)
    res = backend_op("binary_ext")(input, other, 9)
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
