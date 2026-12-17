"""Coalesced CUDA 1D depthwise conv1d and conv_transpose1d inference kernels.

Handles groups == C_in == C_out on 3D (N, C, L) tensors in float32, float16,
and bfloat16, including zero-copy channel-broadcast (1, 1, K) filters used by
alias-free audio resampling (BigVGAN / DAC / HiFi-GAN).
"""
from __future__ import annotations

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import register_kernel

_SUPPORTED_DTYPES = ("float32", "float16", "bfloat16")
_PURE_WEIGHT_VIEW_PRODUCERS = frozenset(("", "getitem", "reshape", "transpose", "permute", "broadcast_to", "expand"))

_CONV1D_HEADER = r"""
#include <stddef.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ T jt_dw_finalize(float acc, float bval, int has_bias) {
    T conv_val = static_cast<T>(acc);
    return has_bias ? static_cast<T>(static_cast<float>(conv_val) + bval) : conv_val;
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_dw_conv1d_smem_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int64_t NC, int64_t C, int64_t L_in, int64_t L_out, int64_t K,
    int64_t stride, int64_t pad, int64_t dilation,
    int shared_w, int has_bias
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int64_t o_base = (int64_t)blockIdx.x * 1024;
    int64_t i_start = o_base * stride - pad;
    int64_t tile_span = (int64_t)1023 * stride + (K - 1) * dilation + 1;
    float* sw = smem;
    float* sx = smem + K;

    for (int64_t nc = (int64_t)blockIdx.y; nc < NC; nc += (int64_t)gridDim.y) {
        if (nc != (int64_t)blockIdx.y) {
            __syncthreads();
        }
        int64_t c = nc % C;
        const T* w_ptr = shared_w ? w : (w + (size_t)c * (size_t)K);
        for (int64_t k = tid; k < K; k += 256) {
            sw[k] = static_cast<float>(w_ptr[k]);
        }

        const T* x_row = x + (size_t)nc * (size_t)L_in;
        for (int64_t idx = tid; idx < tile_span; idx += 256) {
            int64_t pos = i_start + idx;
            sx[idx] = (pos >= 0 && pos < L_in) ? static_cast<float>(x_row[pos]) : 0.0f;
        }
        __syncthreads();

        float bval = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        T* y_row = y + (size_t)nc * (size_t)L_out;
        int64_t o0 = o_base + tid;
        if (o_base + 1024 <= L_out) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int64_t b0 = (int64_t)tid * stride;
            int64_t b1 = (int64_t)(tid + 256) * stride;
            int64_t b2 = (int64_t)(tid + 512) * stride;
            int64_t b3 = (int64_t)(tid + 768) * stride;
            #pragma unroll 4
            for (int64_t k = 0; k < K; ++k) {
                float wk = sw[k];
                int64_t kd = k * dilation;
                acc0 = fmaf(sx[b0 + kd], wk, acc0);
                acc1 = fmaf(sx[b1 + kd], wk, acc1);
                acc2 = fmaf(sx[b2 + kd], wk, acc2);
                acc3 = fmaf(sx[b3 + kd], wk, acc3);
            }
            y_row[o0]       = jt_dw_finalize<T>(acc0, bval, has_bias);
            y_row[o0 + 256] = jt_dw_finalize<T>(acc1, bval, has_bias);
            y_row[o0 + 512] = jt_dw_finalize<T>(acc2, bval, has_bias);
            y_row[o0 + 768] = jt_dw_finalize<T>(acc3, bval, has_bias);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int64_t o = o0 + (int64_t)u * 256;
                if (o < L_out) {
                    float acc = 0.0f;
                    int64_t local_base = (int64_t)(tid + u * 256) * stride;
                    #pragma unroll 4
                    for (int64_t k = 0; k < K; ++k) {
                        acc = fmaf(sx[local_base + k * dilation], sw[k], acc);
                    }
                    y_row[o] = jt_dw_finalize<T>(acc, bval, has_bias);
                }
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_dw_conv1d_direct_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int64_t NC, int64_t C, int64_t L_in, int64_t L_out, int64_t K,
    int64_t stride, int64_t pad, int64_t dilation,
    int shared_w, int has_bias
) {
    int64_t o = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (o >= L_out) return;
    int64_t base = o * stride - pad;
    for (int64_t nc = (int64_t)blockIdx.y; nc < NC; nc += (int64_t)gridDim.y) {
        int64_t c = nc % C;
        const T* x_row = x + (size_t)nc * (size_t)L_in;
        const T* w_ptr = shared_w ? w : (w + (size_t)c * (size_t)K);
        float bval = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            int64_t pos = base + k * dilation;
            if (pos >= 0 && pos < L_in) {
                acc = fmaf(static_cast<float>(x_row[pos]), static_cast<float>(w_ptr[k]), acc);
            }
        }
        y[(size_t)nc * (size_t)L_out + (size_t)o] = jt_dw_finalize<T>(acc, bval, has_bias);
    }
}
"""

_CONV1D_SRC = r"""
int64_t N = (int64_t)in0_shape0;
int64_t C = (int64_t)in0_shape1;
int64_t L_in = (int64_t)in0_shape2;
int64_t L_out = (int64_t)out0_shape2;
int64_t K = (int64_t)in1_shape2;
int64_t NC = N * C;
if (NC > 0 && L_out > 0) {
    int64_t stride = @STRIDE;
    int64_t pad = (int64_t)data["pad"];
    int64_t dilation = @DILATION;
    int shared_w = @SHARED_W;
    int has_bias = @HAS_BIAS;
    int64_t tile_span = (int64_t)1023 * stride + (K - 1) * dilation + 1;
    unsigned int grid_y = (unsigned int)(NC > 65535 ? 65535 : NC);
    if (tile_span > 0 && K + tile_span <= 10240) {
        dim3 grid((unsigned int)((L_out + 1023) / 1024), grid_y);
        size_t smem_bytes = (size_t)(K + tile_span) * sizeof(float);
        jt_dw_conv1d_smem_kernel<in0_type><<<grid, 256, smem_bytes>>>(
            in0_p, in1_p, in2_p, out0_p,
            NC, C, L_in, L_out, K, stride, pad, dilation, shared_w, has_bias);
    } else {
        dim3 grid((unsigned int)((L_out + 255) / 256), grid_y);
        jt_dw_conv1d_direct_kernel<in0_type><<<grid, 256>>>(
            in0_p, in1_p, in2_p, out0_p,
            NC, C, L_in, L_out, K, stride, pad, dilation, shared_w, has_bias);
    }
}
"""

_CONV_TRANSPOSE1D_HEADER = r"""
#include <stddef.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ T jt_dw_finalize(float acc, float bval, int has_bias) {
    T conv_val = static_cast<T>(acc);
    return has_bias ? static_cast<T>(static_cast<float>(conv_val) + bval) : conv_val;
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_dw_conv_transpose1d_smem_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int64_t NC, int64_t C, int64_t L_in, int64_t L_out, int64_t K,
    int64_t stride, int64_t pad, int shared_w, int has_bias
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int64_t o_base = (int64_t)blockIdx.x * 1024;
    int64_t num_min = o_base + pad - (K - 1);
    int64_t i_start = (num_min >= 0) ? (num_min / stride) : -((-num_min + stride - 1) / stride);
    int64_t num_max = o_base + 1023 + pad;
    int64_t i_end = (num_max >= 0) ? (num_max / stride) : -((-num_max + stride - 1) / stride);
    int64_t tile_span = i_end - i_start + 1;
    float* sw = smem;
    float* sx = smem + K;

    for (int64_t nc = (int64_t)blockIdx.y; nc < NC; nc += (int64_t)gridDim.y) {
        if (nc != (int64_t)blockIdx.y) {
            __syncthreads();
        }
        int64_t c = nc % C;
        const T* w_ptr = shared_w ? w : (w + (size_t)c * (size_t)K);
        for (int64_t k = tid; k < K; k += 256) {
            sw[k] = static_cast<float>(w_ptr[k]);
        }

        const T* x_row = x + (size_t)nc * (size_t)L_in;
        for (int64_t idx = tid; idx < tile_span; idx += 256) {
            int64_t pos = i_start + idx;
            sx[idx] = (pos >= 0 && pos < L_in) ? static_cast<float>(x_row[pos]) : 0.0f;
        }
        __syncthreads();

        float bval = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        T* y_row = y + (size_t)nc * (size_t)L_out;
        int64_t o0 = o_base + tid;
        if ((256 % stride) == 0 && o_base + 1024 <= L_out) {
            int64_t step_i = 256 / stride;
            int64_t op0 = o0 + pad;
            int64_t rem = op0 % stride;
            if (rem < 0) rem += stride;
            int64_t p0 = (op0 - rem) / stride - i_start;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int64_t k = rem; k < K; k += stride, --p0) {
                float wk = sw[k];
                acc0 = fmaf(sx[p0],              wk, acc0);
                acc1 = fmaf(sx[p0 + step_i],     wk, acc1);
                acc2 = fmaf(sx[p0 + 2 * step_i], wk, acc2);
                acc3 = fmaf(sx[p0 + 3 * step_i], wk, acc3);
            }
            y_row[o0]       = jt_dw_finalize<T>(acc0, bval, has_bias);
            y_row[o0 + 256] = jt_dw_finalize<T>(acc1, bval, has_bias);
            y_row[o0 + 512] = jt_dw_finalize<T>(acc2, bval, has_bias);
            y_row[o0 + 768] = jt_dw_finalize<T>(acc3, bval, has_bias);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int64_t o = o0 + (int64_t)u * 256;
                if (o < L_out) {
                    float acc = 0.0f;
                    int64_t op = o + pad;
                    int64_t rem = op % stride;
                    if (rem < 0) rem += stride;
                    int64_t i_pos = (op - rem) / stride;
                    for (int64_t k = rem; k < K; k += stride, --i_pos) {
                        acc = fmaf(sx[i_pos - i_start], sw[k], acc);
                    }
                    y_row[o] = jt_dw_finalize<T>(acc, bval, has_bias);
                }
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_dw_conv_transpose1d_direct_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int64_t NC, int64_t C, int64_t L_in, int64_t L_out, int64_t K,
    int64_t stride, int64_t pad, int64_t dilation, int shared_w, int has_bias
) {
    int64_t o = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (o >= L_out) return;
    int64_t op = o + pad;
    for (int64_t nc = (int64_t)blockIdx.y; nc < NC; nc += (int64_t)gridDim.y) {
        int64_t c = nc % C;
        const T* x_row = x + (size_t)nc * (size_t)L_in;
        const T* w_ptr = shared_w ? w : (w + (size_t)c * (size_t)K);
        float bval = has_bias ? static_cast<float>(bias[c]) : 0.0f;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            int64_t num = op - k * dilation;
            if (num >= 0 && (num % stride) == 0) {
                int64_t i = num / stride;
                if (i < L_in) {
                    acc = fmaf(static_cast<float>(x_row[i]), static_cast<float>(w_ptr[k]), acc);
                }
            }
        }
        y[(size_t)nc * (size_t)L_out + (size_t)o] = jt_dw_finalize<T>(acc, bval, has_bias);
    }
}
"""

_CONV_TRANSPOSE1D_SRC = r"""
int64_t N = (int64_t)in0_shape0;
int64_t C = (int64_t)in0_shape1;
int64_t L_in = (int64_t)in0_shape2;
int64_t L_out = (int64_t)out0_shape2;
int64_t K = (int64_t)in1_shape2;
int64_t NC = N * C;
if (NC > 0 && L_out > 0) {
    int64_t stride = @STRIDE;
    int64_t pad = (int64_t)data["pad"];
    int64_t dilation = @DILATION;
    int shared_w = @SHARED_W;
    int has_bias = @HAS_BIAS;
    int64_t tile_span = ((int64_t)1023 + K) / stride + 3;
    unsigned int grid_y = (unsigned int)(NC > 65535 ? 65535 : NC);
    if (dilation == 1 && tile_span > 0 && K + tile_span <= 10240) {
        dim3 grid((unsigned int)((L_out + 1023) / 1024), grid_y);
        size_t smem_bytes = (size_t)(K + tile_span) * sizeof(float);
        jt_dw_conv_transpose1d_smem_kernel<in0_type><<<grid, 256, smem_bytes>>>(
            in0_p, in1_p, in2_p, out0_p,
            NC, C, L_in, L_out, K, stride, pad, shared_w, has_bias);
    } else {
        dim3 grid((unsigned int)((L_out + 255) / 256), grid_y);
        jt_dw_conv_transpose1d_direct_kernel<in0_type><<<grid, 256>>>(
            in0_p, in1_p, in2_p, out0_p,
            NC, C, L_in, L_out, K, stride, pad, dilation, shared_w, has_bias);
    }
}
"""


def _peel_broadcast_weight(jt, weight, c: int, kw: int, dtype: str):
    """Detect zero-copy broadcast (1, 1, K) -> (C, 1, K) filter."""
    if c > 1:
        if weight._producer_name() == "broadcast_to":
            inps = weight._inputs()
            if (inps and isinstance(inps[0], jt.Var) and len(inps[0].shape) == 3
                    and int(inps[0].shape[0]) == 1 and int(inps[0].shape[1]) == 1
                    and int(inps[0].shape[2]) == kw
                    and _jittor_dtype_name(inps[0].dtype) == dtype):
                src = inps[0]
                return (src if src._storage_is_contiguous() else src.contiguous()), 1
        if (not weight._storage_is_contiguous()
                and weight._producer_name() in _PURE_WEIGHT_VIEW_PRODUCERS):
            st = tuple(int(x) for x in weight._storage_strides())
            if len(st) == 3 and st[0] == 0 and st[2] == 1:
                base = weight._view_base_object()
                if (isinstance(base, jt.Var)
                        and _jittor_dtype_name(base.dtype) == dtype
                        and base._storage_is_contiguous()
                        and int(base._storage_offset()) == 0
                        and int(weight._storage_offset()) == 0
                        and tuple(int(s) for s in base.shape) == (1, 1, kw)):
                    return base, 1
    return (weight if weight._storage_is_contiguous() else weight.contiguous()), 0


def _dummy_bias(jt, dtype):
    return jt.empty((1,), dtype=dtype)


def _autocast_allows_dtype(jt, dtype: str) -> bool:
    amp_reg = getattr(jt.flags, "amp_reg", 0)
    if not amp_reg:
        return True
    if amp_reg & jt.amp_flags.prefer16:
        return dtype == "float16"
    if amp_reg & jt.amp_flags.prefer_bfloat16:
        return dtype == "bfloat16"
    return True


def _validate_depthwise_conv1d(jt, input, weight, bias, stride, padding, dilation, groups):
    if not isinstance(input, jt.Var) or not isinstance(weight, jt.Var):
        return None
    if input.dim() != 3 or weight.dim() != 3:
        return None
    n, c, l_in = (int(s) for s in input.shape)
    c_out, cpg, kw = (int(s) for s in weight.shape)
    stride, padding, dilation, groups = int(stride), int(padding), int(dilation), int(groups)
    if (n <= 0 or l_in <= 0 or groups != c or c_out != c or cpg != 1
            or groups < 1 or kw <= 0 or stride <= 0 or dilation <= 0 or padding < 0):
        return None
    if _output_requires_grad(input, weight, bias):
        return None
    dtype = _jittor_dtype_name(input.dtype)
    if (dtype not in _SUPPORTED_DTYPES
            or _jittor_dtype_name(weight.dtype) != dtype
            or not _autocast_allows_dtype(jt, dtype)):
        return None
    if bias is not None:
        if (not isinstance(bias, jt.Var) or bias.dim() != 1
                or int(bias.shape[0]) != c or _jittor_dtype_name(bias.dtype) != dtype):
            return None
    eff_k = dilation * (kw - 1) + 1
    if l_in + 2 * padding < eff_k:
        return None
    l_out = (l_in + 2 * padding - eff_k) // stride + 1
    if l_out <= 0:
        return None
    return n, c, l_in, kw, l_out, stride, padding, dilation, dtype


def _supports_depthwise_conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    import jittor as jt
    return _validate_depthwise_conv1d(jt, input, weight, bias, stride, padding, dilation, groups) is not None


def depthwise_conv1d_cuda(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    import jittor as jt
    parsed = _validate_depthwise_conv1d(jt, input, weight, bias, stride, padding, dilation, groups)
    if parsed is None:
        return None
    n, c, _l_in, kw, l_out, stride, padding, dilation, dtype = parsed
    x_c = input if input._storage_is_contiguous() else input.contiguous()
    w_c, shared_w = _peel_broadcast_weight(jt, weight, c, kw, dtype)
    has_bias = 1 if bias is not None else 0
    b_c = (bias if bias._storage_is_contiguous() else bias.contiguous()) if bias is not None else _dummy_bias(jt, x_c.dtype)
    src = (
        _CONV1D_SRC
        .replace("@STRIDE", str(stride))
        .replace("@DILATION", str(dilation))
        .replace("@SHARED_W", str(shared_w))
        .replace("@HAS_BIAS", str(has_bias))
    )
    return jt.code(
        (n, c, l_out), x_c.dtype, [x_c, w_c, b_c],
        cuda_header=_CONV1D_HEADER, cuda_src=src,
        data={"pad": float(padding)},
    )


def _validate_depthwise_conv_transpose1d(jt, input, weight, bias, stride, padding, output_padding, groups, dilation):
    if not isinstance(input, jt.Var) or not isinstance(weight, jt.Var):
        return None
    if input.dim() != 3 or weight.dim() != 3:
        return None
    n, c, l_in = (int(s) for s in input.shape)
    w_cin, w_cout_g, kw = (int(s) for s in weight.shape)
    stride, padding, output_padding, groups, dilation = (
        int(stride), int(padding), int(output_padding), int(groups), int(dilation)
    )
    if (n <= 0 or l_in <= 0 or groups != c or w_cin != c or w_cout_g != 1
            or groups < 1 or kw <= 0 or stride <= 0 or dilation <= 0
            or padding < 0 or output_padding < 0
            or (output_padding >= stride and output_padding >= dilation)):
        return None
    if _output_requires_grad(input, weight, bias):
        return None
    dtype = _jittor_dtype_name(input.dtype)
    if (dtype not in _SUPPORTED_DTYPES
            or _jittor_dtype_name(weight.dtype) != dtype
            or not _autocast_allows_dtype(jt, dtype)):
        return None
    if bias is not None:
        if (not isinstance(bias, jt.Var) or bias.dim() != 1
                or int(bias.shape[0]) != c or _jittor_dtype_name(bias.dtype) != dtype):
            return None
    l_out = (l_in - 1) * stride - 2 * padding + dilation * (kw - 1) + output_padding + 1
    if l_out <= 0:
        return None
    return n, c, l_in, kw, l_out, stride, padding, output_padding, dilation, dtype


def _supports_depthwise_conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    import jittor as jt
    return _validate_depthwise_conv_transpose1d(
        jt, input, weight, bias, stride, padding, output_padding, groups, dilation
    ) is not None


def depthwise_conv_transpose1d_cuda(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    import jittor as jt
    parsed = _validate_depthwise_conv_transpose1d(
        jt, input, weight, bias, stride, padding, output_padding, groups, dilation
    )
    if parsed is None:
        return None
    n, c, _l_in, kw, l_out, stride, padding, _output_padding, dilation, dtype = parsed
    x_c = input if input._storage_is_contiguous() else input.contiguous()
    w_c, shared_w = _peel_broadcast_weight(jt, weight, c, kw, dtype)
    has_bias = 1 if bias is not None else 0
    b_c = (bias if bias._storage_is_contiguous() else bias.contiguous()) if bias is not None else _dummy_bias(jt, x_c.dtype)
    src = (
        _CONV_TRANSPOSE1D_SRC
        .replace("@STRIDE", str(stride))
        .replace("@DILATION", str(dilation))
        .replace("@SHARED_W", str(shared_w))
        .replace("@HAS_BIAS", str(has_bias))
    )
    return jt.code(
        (n, c, l_out), x_c.dtype, [x_c, w_c, b_c],
        cuda_header=_CONV_TRANSPOSE1D_HEADER, cuda_src=src,
        data={"pad": float(padding)},
    )


register_kernel("nn.depthwise_conv1d", "cuda", depthwise_conv1d_cuda, supports=_supports_depthwise_conv1d)
register_kernel("nn.depthwise_conv_transpose1d", "cuda", depthwise_conv_transpose1d_cuda, supports=_supports_depthwise_conv_transpose1d)
