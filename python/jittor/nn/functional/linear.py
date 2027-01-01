"""Functional linear transformation."""

import os
import jittor as jt
from jittor._runtime.dispatch import dispatch_context, register_kernel, select_kernel
from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
    lt_linear_cuda as _lt_linear_cuda,
    lt_linear_capture_cuda as _lt_linear_capture_cuda,
    lt_linear_train_cuda as _lt_linear_train_cuda,
    compute_dtype_name,
)
from jittor._core.dtypes import dtype_name

from ._amp import bias_for_compute_dtype
from ._parallel_linear import try_parallel_linear
from .matrix import _bfloat16_matmul_accumulator, _check_matmul_shapes

_ORIG_LT_LINEAR_CUDA = _lt_linear_cuda
_ORIG_LT_LINEAR_CAPTURE_CUDA = _lt_linear_capture_cuda
_ORIG_LT_LINEAR_TRAIN_CUDA = _lt_linear_train_cuda
_ORIG_SELECT_KERNEL = select_kernel
_ACL_FAST_LINEAR = getattr(jt.core, "_acl_fast_linear", None)


_ROCM_LINEAR_INFERENCE = getattr(jt.core, "_rocm_linear_inference", None)


def linear(x, weight, bias=None):
    """Return ``x * weight.T`` with an optional bias."""
    try:
        if (
            _ACL_FAST_LINEAR is not None
            and select_kernel is _ORIG_SELECT_KERNEL
            and _lt_linear_cuda is _ORIG_LT_LINEAR_CUDA
            and _lt_linear_capture_cuda is _ORIG_LT_LINEAR_CAPTURE_CUDA
            and _lt_linear_train_cuda is _ORIG_LT_LINEAR_TRAIN_CUDA
        ):
            fast = _ACL_FAST_LINEAR(x, weight, bias)
            if fast is not None:
                return fast
    except NameError:
        pass
    dispatch = getattr(weight, "_jt_op_dispatch", None) or getattr(x, "_jt_op_dispatch", None)
    if dispatch is not None:
        return dispatch("linear", x, weight, bias)
    if os.environ.get("JT_ACL_AUTO_PACK_LINEAR") == "1":
        from jittor.backends.acl.inference import acl_auto_packed_linear
        auto_packed = acl_auto_packed_linear(x, weight, bias)
        if auto_packed is not None:
            return auto_packed
    packed = try_parallel_linear(x, weight, bias, _unpacked_linear)
    if packed is not None:
        return packed
    return _unpacked_linear(x, weight, bias)


def _unpacked_linear(x, weight, bias):
    if _ROCM_LINEAR_INFERENCE is not None:
        fast = _ROCM_LINEAR_INFERENCE(x, weight, bias)
        if fast is not None:
            return fast
    if bias is not None:
        # cuBLASLt folds the bias into the GEMM's epilogue, which is the same
        # one-rounding order the bf16 accumulator below exists to preserve:
        # for a bf16 product that path is six operators (a cast of the bias, a
        # matmul, an add and a cast back, plus contiguity), and this is one.
        # Diffusers' own Linear reaches this function directly, so the module
        # below is not where the fold has to live.
        fast = _lt_linear_cuda(x, weight, bias)
        if fast is not None:
            return fast
        if (jt.flags.no_grad and not jt.flags.amp_reg
                and isinstance(x, jt.Var) and isinstance(weight, jt.Var)
                and isinstance(bias, jt.Var)
                and x.ndim >= 3 and not x._storage_is_contiguous()
                and weight._storage_is_contiguous() and bias._storage_is_contiguous()
                and len(weight.shape) == 2 and int(x.shape[-1]) == int(weight.shape[1])
                and dtype_name(x.dtype) in ("float16", "bfloat16", "float32")
                and dispatch_context(x, weight).backend == "cuda"):
            # A rank>=3 non-contiguous activation (e.g. permute().reshape())
            # has to be materialized dense before cuBLAS anyway; doing so here
            # lets cuBLASLt fold the bias and FP32 accumulator into one kernel
            # instead of falling back to separate matmul + cast + add + cast.
            fast = _lt_linear_cuda(x.contiguous(), weight, bias)
            if fast is not None:
                return fast
    elif jt.flags.keep_graph == 2:
        fast = _lt_linear_capture_cuda(x, weight)
        if fast is not None:
            return fast
    accumulator_kernel = (
        select_kernel("linear_bias_accumulator", x, weight, bias) if bias is not None else None
    )
    if accumulator_kernel is not None:
        # The bias belongs to the GEMM's FP32 accumulator. Rounding the product
        # to BF16 before adding it introduces a second rounding, which can
        # change small residual gradients and even the direction of an update.
        # Keep BF16 GEMM operands and the native differentiable backward. The
        # CPU uses the same accumulator boundary with oneDNN or native opmath.
        _check_matmul_shapes(x, weight, trans_b=True, op="linear", names=("input", "weight"))
        if (
            len(weight.shape) != 2
            or len(bias.shape) != 1
            or int(bias.shape[0]) != int(weight.shape[0])
        ):
            raise jt.JittorShapeError(
                "linear: bias must match the rank-2 weight's output dimension"
            )
        return accumulator_kernel(x, weight, bias)
    # A large training product on CUDA: its GEMMs picked by timing, and the
    # bias gradient computed by the weight gradient's where that pays.
    fast = _lt_linear_train_cuda(x, weight, bias)
    if fast is not None:
        return fast
    x = jt.nn.matmul_transpose(x, weight, _op="linear", _names=("input", "weight"))
    if bias is None:
        return x
    # Under the amp register the product is already the compute dtype. A bias
    # that is still wider -- a float32 Parameter, which is what torch keeps --
    # must not lift the result back: torch's autocast casts the bias along with
    # the rest of the linear operator, and a fused linear would keep one dtype
    # here. See `_amp.bias_for_compute_dtype` for why the shim needs it and
    # native jittor does not.
    return x + bias_for_compute_dtype(x, bias)


def _supports_cpu_bias_accumulator(x, weight, bias):
    return (
        isinstance(bias, jt.Var)
        and x.dtype.is_float()
        and weight.dtype.is_float()
        and compute_dtype_name(x, weight) == "bfloat16"
        and bias.ndim == 1
        and int(bias.shape[0]) == int(weight.shape[0])
        and (dtype_name(bias.dtype) == "bfloat16" or jt.flags.amp_reg)
    )


def _cpu_bias_accumulator(x, weight, bias):
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        x, weight, bias = (value.cast("bfloat16") for value in (x, weight, bias))
        shape = x.shape[:-1] + (weight.shape[0],)
        # An inferred dimension beside K=0 loses the known number of rows.
        rows = 1
        for extent in x.shape[:-1]:
            rows *= int(extent)
        matrix = x.reshape((rows, x.shape[-1])).contiguous()
        product = _bfloat16_matmul_accumulator(matrix, weight.contiguous()).reshape(shape)
        return (product + bias.float32()).cast("bfloat16")


register_kernel(
    "linear_bias_accumulator",
    "cpu",
    _cpu_bias_accumulator,
    dtypes={"float16", "bfloat16", "float32", "float64"},
    supports=_supports_cpu_bias_accumulator,
)


# Native module dispatch may construct the ordinary CUDA matmul and bias add
# together. These are code/registry identities, never tensor or graph values.
# Capture them during import so a helper replaced before a Torch installation
# is still authoritative when that installation binds its native dispatcher.
_NATIVE_LINEAR_FUNCTION = linear
_NATIVE_LINEAR_MATMUL_TRANSPOSE = _check_matmul_shapes.__globals__["matmul_transpose"]
_NATIVE_LINEAR_BINDINGS = tuple(
    (scope, key, scope[key])
    for scope, names in (
        (globals(), ("_ROCM_LINEAR_INFERENCE", "_lt_linear_cuda", "_lt_linear_train_cuda", "select_kernel",
                     "bias_for_compute_dtype", "_check_matmul_shapes")),
        (_check_matmul_shapes.__globals__,
         ("matmul_transpose", "_matmul_2d_cublas", "_matmul_kernel_dispatch",
          "select_kernel", "get_library_ops", "_cublas_matmul",
          "_check_matmul_shapes", "_supports_cublas_complex")),
        (_lt_linear_cuda.__globals__,
         ("_supports", "_supports_training", "_output_requires_grad",
          "_on_the_device", "compute_dtype_name", "_jittor_dtype_name",
          "_MIN_ROWS", "_MIN_PRODUCT", "_CUDA_BUILD")),
        (select_kernel.__globals__, ("select_kernel", "dispatch_context",
                                    "_NATIVE_DISPATCH_CONTEXT")),
    )
    for key in names
)
_NATIVE_LINEAR_KERNELS = (
    ("matmul", _check_matmul_shapes.__globals__["_cublas_matmul"],
     _check_matmul_shapes.__globals__["_supports_cublas_complex"]),
    ("linear_bias_accumulator", _lt_linear_cuda.__globals__["_linear_bias_accumulator"],
     _lt_linear_cuda.__globals__["_supports_bias_accumulator"]),
)


__all__ = ["linear"]
