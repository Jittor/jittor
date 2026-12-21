"""HIP convolution and history update for one causal depthwise decode token."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x, state, weight, bias, activation):
    if not all(isinstance(v, jt.Var) for v in (x, state, weight)):
        return False
    dtype = dtype_name(x.dtype)
    if dtype not in ('bfloat16', 'float16', 'float32'):
        return False
    if (state.dtype != x.dtype or weight.dtype != x.dtype or activation not in (None, 'silu')
            or (jt.flags.amp_reg and not torch_autocast_active()) or _output_requires_grad(x, state, weight, bias)):
        return False
    if x.ndim != 3 or x.shape[-1] != 1 or state.ndim != 3 or weight.ndim != 2:
        return False
    batch, channels, _ = x.shape
    taps = state.shape[-1]
    if not (0 < taps <= 9 and 0 < batch * channels * taps <= 2147483647):
        return False
    if tuple(state.shape) != (batch, channels, taps) or tuple(weight.shape) != (channels, taps):
        return False
    return bias is None or (isinstance(bias, jt.Var) and bias.dtype == x.dtype
                            and tuple(bias.shape) == (channels,))


@lru_cache(maxsize=36)
def _source(taps, with_bias, silu):
    bias_arg = ', const in3_type* bias' if with_bias else ''
    bias_input = ', in3_p' if with_bias else ''
    bias_add = 'sum += float(bias[channel]);' if with_bias else ''
    activation = 'value = value / (1.0f + expf(-value));' if silu else ''
    return r'''
    __global__ static void hip_causal_conv_decode(
            const in0_type* x, const in1_type* state, const in2_type* weight,
            out0_type* output, out1_type* next_state%(bias_arg)s, int size, int channels) {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= size) return;
        const int channel = index %% channels;
        const int offset = index * %(taps)d;
        const int filter = channel * %(taps)d;
        float sum = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < %(taps)d; ++tap) {
            const auto sample = tap + 1 < %(taps)d ? state[offset + tap + 1] : x[index];
            next_state[offset + tap] = out1_type(sample);
            sum = fmaf(float(sample), float(weight[filter + tap]), sum);
        }
        %(bias_add)s
        // Conv1d materializes its input-dtype result before applying SiLU.
        float value = float(out0_type(sum));
        %(activation)s
        output[index] = out0_type(value);
    }
    constexpr int threads = 128;
    const int size = out0->num;
    hip_causal_conv_decode<<<(size + (long long)threads - 1) / threads, threads>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p%(bias_input)s, size, in0->shape[1]);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % dict(taps=taps, bias_arg=bias_arg, bias_input=bias_input, bias_add=bias_add,
               activation=activation)


def causal_conv1d_decode(x, state, weight, bias=None, activation=None):
    if not supported(x, state, weight, bias, activation):
        return None
    inputs = [x, state, weight] + ([bias] if bias is not None else [])
    inputs = [v if v._storage_is_contiguous() else v.contiguous() for v in inputs]
    outputs = jt.code([x.shape, state.shape], [x.dtype, state.dtype], inputs,
                      cuda_header='#include <hip/hip_runtime.h>',
                      cuda_src=_source(int(state.shape[-1]), bias is not None, activation == 'silu'))
    return tuple(_stop_grad_outputs(outputs))
