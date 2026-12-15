"""Single-round FP32-opmath hard activations for native HIP inference."""
from functools import lru_cache
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x):
    return (isinstance(x, jt.Var) and not jt.flags.amp_reg
            and dtype_name(x.dtype) in ('float32', 'float16', 'bfloat16')
            and 0 < x.numel() <= 2147483647 and not _output_requires_grad(x))


@lru_cache(maxsize=3)
def _source(kind):
    # Widen before forming x+3 and the product, so the narrow intermediate
    # cannot overflow or round a second time. Propagate NaN explicitly (HIP
    # fminf/fmaxf otherwise choose the non-NaN operand). The multiply by 1/6
    # is the same FP32 arithmetic used by the native HIP activation.
    expr = {
        'hardswish': '(value >= 3.f ? value : (value <= -3.f ? 0.f : value * (value + 3.f) * (1.f / 6.f)))',
        'hardsigmoid': 'clipped * (1.f / 6.f)',
        'silu': 'value / (1.f + expf(-value))',
    }[kind]
    return r'''
    __global__ __launch_bounds__(256) static void hip_hard_activation(
            const in0_type* input, out0_type* output, int count) {
        const int64_t stride = int64_t(gridDim.x) * blockDim.x;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
            const float value = float(input[i]);
            const float clipped = fminf(fmaxf(value + 3.f, 0.f), 6.f);
            const float result = isnan(value) ? value : %s;
            output[i] = out0_type(result);
        }
        return;
    }
    const int count = out0->num;
    const int blocks = int(std::min<int64_t>((int64_t(count) + 255) / 256, 65535));
    hip_hard_activation<<<blocks, 256>>>(in0_p, out0_p, count);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % expr


def _fusible_activation(x, kind):
    # Keep the FP32 opmath and the cast at the activation boundary, including
    # when a consumer uses a narrow result. Capture the expression rather than
    # requiring a separate code op (and possibly a strided-input copy).
    # Use native ops rather than Torch tensor methods, which may dispatch to
    # an opaque provider again (notably for exp on a noncontiguous view).
    ops = jt.core.ops
    wide = ops.float32(x)
    if kind == 'silu':
        result = ops.divide(wide, ops.add(1., ops.exp(ops.negative(wide))))
    elif kind == 'hardswish':
        inner = ops.multiply(ops.multiply(wide, ops.add(wide, 3.)), 1. / 6.)
        result = ops.ternary(
            ops.unary(wide, 'isnan'), wide,
            ops.ternary(ops.greater_equal(wide, 3.), wide,
                        ops.ternary(ops.less_equal(wide, -3.), 0., inner)))
    else:
        clipped = ops.minimum(6., ops.maximum(0., ops.add(wide, 3.)))
        result = ops.ternary(ops.unary(wide, 'isnan'), wide, ops.multiply(clipped, 1. / 6.))
    return _stop_grad_outputs(result.cast(x.dtype))


def hard_activation(x, kind):
    if jt.flags.keep_graph:
        return _fusible_activation(x, kind)
    source = x if x._storage_is_contiguous() else x.contiguous()
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [source],
        cuda_header='#include <hip/hip_runtime.h>\n#include <algorithm>\n#include <cmath>',
        cuda_src=_source(kind), backend='rocm'))


def hardswish(x):
    return hard_activation(x, 'hardswish')


def hardsigmoid(x):
    return hard_activation(x, 'hardsigmoid')


def silu(x):
    # Keep the scalar/layout-aware path for small or offset tensors. For a
    # dense gate, the multiply frontend can replace the unexecuted activation
    # with a single rounded SwiGLU launch.
    if jt.flags.keep_graph or not x._storage_is_contiguous() or x._storage_offset() or x.numel() < 1024:
        return hard_activation(x, 'silu')
    from .pointwise import activation

    out = activation(x, ('silu',))
    out._jt_silu_operand = (x, x.var_ptr, x._saved_storage_version(),
                            out.var_ptr, out._saved_storage_version())
    return out
