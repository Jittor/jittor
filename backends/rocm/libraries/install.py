"""Publish only SDK providers that have compiled native implementations."""

from pathlib import Path

from ..build import library_build


def _matmul_operands(a, b):
    import jittor as jt
    if jt.flags.amp_reg and a.dtype.is_float() and b.dtype.is_float():
        dtype = jt.binary_dtype_infer("multiply", a.dtype, b.dtype)
        if a.dtype != dtype or b.dtype != dtype:
            a, b = a.cast(dtype), b.cast(dtype)
    return a, b


def _hipblas_matmul(a, b, trans_a=False, trans_b=False):
    from jittor._runtime.backend_libraries import get_library_ops
    a, b = _matmul_operands(a, b)
    return get_library_ops("hipblas").hipblas_matmul(a, b, trans_a, trans_b)


def _hipblas_int8_matmul(a, b, trans_a=False, trans_b=False):
    from jittor._runtime.backend_libraries import get_library_ops
    return get_library_ops("hipblas").hipblas_matmul(a, b, trans_a, trans_b)


def _hipblas_batched_matmul(a, b, trans_a=False, trans_b=False):
    from jittor._runtime.backend_libraries import get_library_ops
    a, b = _matmul_operands(a, b)
    return get_library_ops("hipblas").hipblas_batched_matmul(a, b, trans_a, trans_b)


def _supports_batched_matmul(a, b, trans_a=False, trans_b=False):
    # Strided-batch GEMM handles dense, equally sized batches. Other batch
    # broadcasts retain the existing same-device contraction route.
    return (a.ndim >= 3 and a.ndim == b.ndim and a.dtype == b.dtype
            and a.shape[:-2] == b.shape[:-2])


def _supports_matmul(a, b, trans_a=False, trans_b=False):
    if b.ndim != 2 or a.dtype != b.dtype:
        return False
    if a.ndim == 2:
        return True
    from jittor._core.dtypes import dtype_name
    return (a.ndim > 2 and not trans_a and dtype_name(a.dtype) in ("float32", "float16", "bfloat16"))


def _fp32_expansion(x, weight):
    # Large expansion products amortize Lt dispatch and eliminate a material
    # FP32 bias pass. Contractions and small outputs may prefer ordinary BLAS.
    # Keep this performance gate aligned with rocm_linear_inference.
    import jittor as jt
    k, n = x.shape[-1], weight.shape[0]
    rows = x.numel() // k
    return (jt.core.float32_precision_state()[0] == 'highest'
            and max(k, n, rows) <= 2147483647 and n >= 2*k
            and rows*n >= 1 << 20 and rows*n*k >= 1 << 27)

_LINEAR_EPILOGUES = {"relu": 1, "gelu_tanh": 2, "silu": 3}
_ACTIVATION_OWNERS = {
    "relu": (("nn.relu", None),),
    "gelu_tanh": (("nn.gelu.inference", "_gelu_gelu"), ("nn.gelu", None)),
    "silu": (("nn.silu", "_silu"), ("nn.silu.inference", "_silu_inference")),
}


def _supports_linear_activation(y, act):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    if (act not in _LINEAR_EPILOGUES or not jt.flags.no_grad or jt.flags.amp_reg
            or y.is_finished or not y.is_stop_grad() or y.ndim < 2 or y.numel() < 256):
        return False
    producer = y._producer_op()
    if producer == "binary.add" and dtype_name(y.dtype) == "float32":
        inputs = y._inputs()
        return (len(inputs) == 2 and not inputs[0].is_finished
                and inputs[0]._producer_op() == "hipblas_matmul" and y._storage_is_contiguous())
    return producer in ("hipblas_linear_bias", "hipblas_matmul") and y._storage_is_contiguous()


def _try_linear_activation(y, act):
    from jittor._runtime import dispatch
    from jittor._runtime.backend_libraries import get_library_ops
    from jittor._runtime.core_api import _stop_grad_outputs

    # A custom contraction or activation registration owns its semantics.
    if (dispatch.select_kernel is not dispatch._NATIVE_SELECT_OWNER
            or dispatch.dispatch_context is not dispatch._NATIVE_DISPATCH_CONTEXT):
        return None
    for op, owner in (("matmul", _hipblas_matmul), ("linear_bias_accumulator", _hipblas_linear_bias)):
        entries = dispatch._candidates(op, "rocm")
        if len(entries) != 1 or entries[0].implementation is not owner:
            return None
    from .. import kernels
    for op, name in _ACTIVATION_OWNERS[act]:
        if any(entry.implementation is not _relu_linear_epilogue
               and (name is None or getattr(entry.implementation, "__module__", None) != kernels.__name__
                    or getattr(entry.implementation, "__name__", None) != name)
               for entry in dispatch._candidates(op, "rocm")):
            return None
    ops = get_library_ops("hipblas")
    if y.is_finished:
        return None
    # Initially an ordinary activation consuming y. The graph optimizer can
    # detach y only when no other graph edge or holder will read it.
    return _stop_grad_outputs(ops.hipblas_linear_epilogue(y, _LINEAR_EPILOGUES[act]))


def _supports_relu_linear_epilogue(y, inplace=False):
    return not inplace and _supports_linear_activation(y, "relu")


def _relu_linear_epilogue(y, inplace=False):
    return _try_linear_activation(y, "relu")


def _hipblas_linear_bias(x, weight, bias):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
    from jittor._runtime.backend_libraries import get_library_ops
    if not _output_requires_grad(x, weight, bias):
        if dtype_name(x.dtype) == 'float32':
            if _fp32_expansion(x, weight):
                from jittor._runtime.dispatch import select_kernel
                if select_kernel('matmul', x, weight, False, True) is not _hipblas_matmul:
                    return _stop_grad_outputs(jt.nn.matmul_transpose(x, weight) + bias)
                fused = getattr(get_library_ops('hipblas'), 'hipblas_linear_bias', None)
                if fused is not None:
                    return _stop_grad_outputs(fused(x, weight, bias))
            return _stop_grad_outputs(_hipblas_matmul(x, weight, False, True) + bias)
        # Preserve the public matmul override contract. An application that
        # replaced or disabled this registered primitive still owns its
        # contraction, rather than being silently bypassed by the epilogue.
        from jittor._runtime.dispatch import select_kernel
        if select_kernel('matmul', x, weight, False, True) is not _hipblas_matmul:
            return _stop_grad_outputs(jt.nn.matmul_transpose(x, weight) + bias)
        # Like Torch, round a low-precision GEMM with bias only once. The
        # native provider owns the fused epilogue and its same-device fallback.
        ops = get_library_ops('hipblas')
        fused = getattr(ops, 'hipblas_linear_bias', None)
        if fused is not None:
            return _stop_grad_outputs(fused(x, weight, bias))
        accumulated = ops.hipblas_matmul(x, weight, False, True, True)
        return _stop_grad_outputs((accumulated + bias.float32()).cast(x.dtype))
    dtype = jt.binary_dtype_infer("multiply", x.dtype, weight.dtype)
    x, weight, bias = x.cast(dtype), weight.cast(dtype), bias.cast(dtype)
    # A training Linear rounds the GEMM+bias only once. Exposing the FP32
    # accumulator avoids the extra half rounding before adding the bias.
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        ops = get_library_ops("hipblas")
        fused = getattr(ops, "hipblas_linear_bias", None)
        if fused is not None:
            return fused(x, weight, bias)
        accumulated = ops.hipblas_matmul(x, weight, False, True, True)
        return (accumulated + bias.float32()).cast(dtype)


def _supports_linear_bias(x, weight, bias):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._runtime.core_api import _output_requires_grad
    if not (all(isinstance(v, jt.Var) and dtype_name(v.dtype) in ("float32", "float16", "bfloat16")
                for v in (x, weight, bias))
            and x.ndim >= 2 and weight.ndim == 2 and bias.ndim == 1
            and x.numel() > 0 and weight.numel() > 0
            and x.shape[-1] == weight.shape[1] and bias.shape[0] == weight.shape[0]):
        return False
    if max(x.numel() // x.shape[-1], x.shape[-1], weight.shape[0]) > 2147483647:
        return False
    # The hipBLAS op adapter packs strided inputs. Keep them on the same
    # single-rounding path as dense half operands instead of rounding the
    # matmul before the bias on the generic fallback.
    if _output_requires_grad(x, weight, bias):
        dtype = dtype_name(jt.binary_dtype_infer("multiply", x.dtype, weight.dtype))
        return (dtype in ("float16", "bfloat16")
                and (jt.flags.amp_reg or all(dtype_name(v.dtype) == dtype for v in (x, weight, bias))))
    dtype = dtype_name(x.dtype)
    if jt.flags.amp_reg or not all(dtype_name(v.dtype) == dtype for v in (weight, bias)):
        return False
    return (dtype in ('float16', 'bfloat16')
            or all(v._storage_is_contiguous() for v in (x, weight, bias)))


def _rocprim_scan(x, reverse=False):
    from jittor._runtime.backend_libraries import get_library_ops
    return get_library_ops("rocprim").rocprim_cumsum(x, reverse)


def _axis_sum(x, dim):
    from ..kernels.scan import cumsum
    return cumsum(x, dim)


def _supports_axis_sum(x, dim):
    from ..kernels.scan import supported_sum
    return supported_sum(x, dim)


def _axis_product(x, dim):
    from ..kernels.scan import cumprod
    return cumprod(x, dim)


def _supports_axis_product(x, dim):
    from ..kernels.scan import supported_product
    return supported_product(x, dim)


def _batched_scan(x, reverse=False):
    from ..kernels.scan import scan_rows
    return scan_rows(x, reverse)


def _supports_batched_scan(x, reverse=False):
    from ..kernels.scan import supported_rows
    return supported_rows(x, reverse)


def install_libraries(context):
    """Build native sources without CUDA aliases or source transformation."""
    root = Path(__file__).resolve().parents[1]
    sdk = context.config.resources["rocm_home"]
    specs = [library_build(sdk, root, name) for name in ("hipblas", "rocprim", "hiprand")]
    fft = library_build(sdk, root, "hipfft", optional=True)
    if fft is not None:
        specs.append(fft)
    modules = []
    for spec in specs:
        module = context.compile_custom_ops(
            spec.sources, return_module=True, extra_flags=spec.extra_flags,
            backend="accelerator")
        modules.append((spec.name, module))
    for name, module in modules:
        context.publish_library(name, module)
    return tuple(modules)


def install_kernels():
    """Run after core loading; native domain imports may follow this step."""
    from jittor._runtime.backend_libraries import get_library_ops
    from jittor._runtime.dispatch import register_kernel, native_rule
    if get_library_ops("hipfft") is not None:
        from ..kernels import real_fft
        register_kernel("fft.rfft", "rocm", real_fft.rfft, dtypes={"float32"},
                        supports=real_fft.supports_rfft, priority=100)
        register_kernel("fft.irfft", "rocm", real_fft.irfft, dtypes={"complex64"},
                        supports=real_fft.supports_irfft, priority=100)
    native_rule("rocm_linear_bias")(_supports_linear_bias)
    native_rule("rocm_matmul")(_supports_matmul)
    native_rule("rocm_batched_matmul")(_supports_batched_matmul)
    register_kernel("matmul", "rocm", _hipblas_matmul,
                    dtypes={"float32", "float64", "float16", "bfloat16"}, supports=_supports_matmul, priority=100)
    register_kernel("int8_matmul", "rocm", _hipblas_int8_matmul,
                    dtypes={"int8"}, supports=_supports_matmul, priority=100)
    register_kernel("linear_bias_accumulator", "rocm", _hipblas_linear_bias,
                    dtypes={"float32", "float16", "bfloat16"}, supports=_supports_linear_bias, priority=100)
    # A typed dgemm entry alone does not establish full-precision FP64 math
    # on every SDK; admit only the independently validated FP32 batch path.
    register_kernel("batched_matmul", "rocm", _hipblas_batched_matmul,
                    dtypes={"float32", "float16", "bfloat16"}, supports=_supports_batched_matmul, priority=100)
    ops = get_library_ops("hipblas")
    if ops is not None and hasattr(ops, "hipblas_linear_epilogue"):
        dtypes = {"float32", "float16", "bfloat16"}
        register_kernel("linear_activation", "rocm", _try_linear_activation,
                        dtypes=dtypes, supports=_supports_linear_activation)
        # nn.ReLU's no-provider module shortcut otherwise builds unary.relu
        # directly. A real ROCm ReLU provider routes it through dispatch.
        register_kernel("nn.relu", "rocm", _relu_linear_epilogue,
                        dtypes=dtypes, supports=_supports_relu_linear_epilogue, priority=100)
    register_kernel("misc.scan_2d", "rocm", _rocprim_scan,
                    dtypes={"float32", "float64", "int32", "int64"}, priority=100)
    scan_dtypes = {'float16', 'bfloat16', 'float32', 'int8', 'uint8',
                   'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'}
    register_kernel('misc.scan_2d', 'rocm', _batched_scan, dtypes=scan_dtypes,
                    supports=_supports_batched_scan, priority=200)
    register_kernel('tensor.cumsum', 'rocm', _axis_sum, dtypes=scan_dtypes,
                    supports=_supports_axis_sum, priority=100)
    register_kernel('tensor.cumprod', 'rocm', _axis_product, dtypes=scan_dtypes,
                    supports=_supports_axis_product, priority=100)
