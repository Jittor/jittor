"""Fused CUDA kernels for NHWC channels-first channel mean, variance, and LayerNorm.

Models such as ConvNeXt apply channels-first LayerNorm over 4-D ``(N, C, H, W)``
activations whose physical storage is dense NHWC ``(N, H, W, C)``. Reducing
along ``dim=1`` through generic NCHW strided kernels reads across stride-``C``
pixels and materializes FP32 cast, squared-difference, mean, variance, sqrt,
and normalized intermediates. These kernels:
  1. Reduce mean and variance directly over the contiguous NHWC channel axis
     with warp shuffles and FP32 accumulation (peeling unexecuted FP16/BF16 ->
     FP32 casts).
  2. Collapse the full ``(x - u) / sqrt(var + eps)`` -> optional cast ->
     optional ``weight * y + bias`` chain into a single register-cached
     single-pass NHWC kernel reading ``x`` once and writing the final activation
     once.
"""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like


_NHWC_CHANNEL_NORM_HEADER = r"""
#include <cmath>
#include <cstdint>
#include <type/fp16_compute.h>

__device__ __forceinline__ float _jt_nhwc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <typename InT, typename OutT>
__global__ void _jt_nhwc_channel_mean_warp_k(
    const InT* __restrict__ xp,
    OutT* __restrict__ yp,
    int64_t pixels,
    int64_t C
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const InT* row = xp + pix * C;
    float sum = 0.0f;
    for (int64_t c = lane; c < C; c += 32) {
        sum += static_cast<float>(row[c]);
    }
    sum = _jt_nhwc_warp_sum(sum);
    if (lane == 0) {
        yp[pix] = static_cast<OutT>(sum / static_cast<float>(C));
    }
}

template <typename InT, typename OutT, int VEC>
__global__ void _jt_nhwc_channel_mean_vec_k(
    const uint4* __restrict__ xp,
    OutT* __restrict__ yp,
    int64_t pixels,
    int64_t Cvec,
    float inv_c
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const uint4* row = xp + pix * Cvec;
    float sum = 0.0f;
    for (int64_t v = lane; v < Cvec; v += 32) {
        const uint4 raw = __ldg(&row[v]);
        const InT* p = reinterpret_cast<const InT*>(&raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            sum += static_cast<float>(p[k]);
        }
    }
    sum = _jt_nhwc_warp_sum(sum);
    if (lane == 0) {
        yp[pix] = static_cast<OutT>(sum * inv_c);
    }
}

template <typename InT, typename MeanT, typename OutT>
__global__ void _jt_nhwc_channel_var_warp_k(
    const InT* __restrict__ xp,
    const MeanT* __restrict__ up,
    OutT* __restrict__ yp,
    int64_t pixels,
    int64_t C
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const InT* row = xp + pix * C;
    const float u = static_cast<float>(up[pix]);
    float sum = 0.0f;
    for (int64_t c = lane; c < C; c += 32) {
        const float d = static_cast<float>(row[c]) - u;
        sum += d * d;
    }
    sum = _jt_nhwc_warp_sum(sum);
    if (lane == 0) {
        yp[pix] = static_cast<OutT>(sum / static_cast<float>(C));
    }
}

template <typename InT, typename MeanT, typename OutT, int VEC>
__global__ void _jt_nhwc_channel_var_vec_k(
    const uint4* __restrict__ xp,
    const MeanT* __restrict__ up,
    OutT* __restrict__ yp,
    int64_t pixels,
    int64_t Cvec,
    float inv_c
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const uint4* row = xp + pix * Cvec;
    const float u = static_cast<float>(up[pix]);
    float sum = 0.0f;
    for (int64_t v = lane; v < Cvec; v += 32) {
        const uint4 raw = __ldg(&row[v]);
        const InT* p = reinterpret_cast<const InT*>(&raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const float d = static_cast<float>(p[k]) - u;
            sum += d * d;
        }
    }
    sum = _jt_nhwc_warp_sum(sum);
    if (lane == 0) {
        yp[pix] = static_cast<OutT>(sum * inv_c);
    }
}

template <typename InT, typename OutT, typename VecIn, typename VecOut,
          int VEC, int ITERS, bool HAS_AFFINE>
__global__ void _jt_nhwc_norm_reg_k(
    const VecIn* __restrict__ xp,
    const VecOut* __restrict__ wp,
    const VecOut* __restrict__ bp,
    VecOut* __restrict__ yp,
    int64_t pixels,
    int64_t Cvec,
    float inv_c,
    float eps
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const VecIn* xrow = xp + pix * Cvec;
    VecOut* yrow = yp + pix * Cvec;

    float vals[ITERS][VEC];
    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int64_t v = (int64_t)it * 32 + lane;
        if (v < Cvec) {
            const VecIn raw = __ldg(&xrow[v]);
            const InT* p = reinterpret_cast<const InT*>(&raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float val = static_cast<float>(p[k]);
                vals[it][k] = val;
                sum += val;
            }
        }
    }
    const float u = _jt_nhwc_warp_sum(sum) * inv_c;

    float vsum = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int64_t v = (int64_t)it * 32 + lane;
        if (v < Cvec) {
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float d = vals[it][k] - u;
                vsum += d * d;
            }
        }
    }
    const float inv_std = rsqrtf(_jt_nhwc_warp_sum(vsum) * inv_c + eps);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int64_t v = (int64_t)it * 32 + lane;
        if (v < Cvec) {
            VecOut out_raw;
            OutT* op = reinterpret_cast<OutT*>(&out_raw);
            if (HAS_AFFINE) {
                const VecOut w_raw = __ldg(&wp[v]);
                const VecOut b_raw = __ldg(&bp[v]);
                const OutT* wv = reinterpret_cast<const OutT*>(&w_raw);
                const OutT* bv = reinterpret_cast<const OutT*>(&b_raw);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const OutT yn = static_cast<OutT>((vals[it][k] - u) * inv_std);
                    op[k] = static_cast<OutT>(
                        static_cast<float>(wv[k]) * static_cast<float>(yn)
                        + static_cast<float>(bv[k])
                    );
                }
            } else {
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    op[k] = static_cast<OutT>((vals[it][k] - u) * inv_std);
                }
            }
            yrow[v] = out_raw;
        }
    }
}

template <typename InT, typename OutT, bool HAS_AFFINE>
__global__ void _jt_nhwc_norm_2pass_k(
    const InT* __restrict__ xp,
    const OutT* __restrict__ wp,
    const OutT* __restrict__ bp,
    OutT* __restrict__ yp,
    int64_t pixels,
    int64_t C,
    float inv_c,
    float eps
) {
    const int64_t pix = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (pix >= pixels) return;
    const InT* xrow = xp + pix * C;
    OutT* yrow = yp + pix * C;

    float sum = 0.0f;
    for (int64_t c = lane; c < C; c += 32) {
        sum += static_cast<float>(__ldg(&xrow[c]));
    }
    const float u = _jt_nhwc_warp_sum(sum) * inv_c;

    float vsum = 0.0f;
    for (int64_t c = lane; c < C; c += 32) {
        const float d = static_cast<float>(__ldg(&xrow[c])) - u;
        vsum += d * d;
    }
    const float inv_std = rsqrtf(_jt_nhwc_warp_sum(vsum) * inv_c + eps);

    for (int64_t c = lane; c < C; c += 32) {
        const OutT yn = static_cast<OutT>((static_cast<float>(__ldg(&xrow[c])) - u) * inv_std);
        if (HAS_AFFINE) {
            yrow[c] = static_cast<OutT>(
                static_cast<float>(__ldg(&wp[c])) * static_cast<float>(yn)
                + static_cast<float>(__ldg(&bp[c]))
            );
        } else {
            yrow[c] = yn;
        }
    }
}
"""

_NHWC_VAR_REGISTRY = {}
_NHWC_MEAN_REGISTRY = {}


class _VarLease:
    __slots__ = ("keys", "registry")

    def __init__(self, keys, registry=_NHWC_VAR_REGISTRY):
        self.keys = keys
        self.registry = registry

    def __del__(self):
        for k in self.keys:
            self.registry.pop(k, None)


def _nhwc_producer_node(x, n, h, w, c):
    """Return the underlying dense ``[N, H, W, C]`` producer Var of a channels-last view ``x``."""
    if (not x.is_finished and x._producer_op() == "transpose"
            and tuple(int(a) for a in x._producer_transpose_axes()) == (0, 3, 1, 2)):
        inps = x._inputs()
        if (len(inps) == 1
                and tuple(int(s) for s in inps[0].shape) == (n, h, w, c)
                and inps[0]._storage_is_contiguous()
                and inps[0]._storage_offset() == 0):
            return inps[0]
    return None


def _peel_cast_node(node):
    """If ``node`` is an unexecuted FP16/BF16 -> FP32 cast with contiguous input, return that input."""
    if (not node.is_finished and node._producer_op() == "unary.cast"
            and _dtype_name(node.dtype) == "float32"):
        inps = node._inputs()
        if (len(inps) == 1 and inps[0]._storage_is_contiguous()
                and inps[0]._storage_offset() == 0
                and tuple(inps[0].shape) == tuple(node.shape)
                and _dtype_name(inps[0].dtype) in ("float16", "bfloat16")):
            return inps[0]
    return node


def _peel_nhwc_or_cast(x):
    """Return dense NHWC source ``[N, H, W, C]`` for ``x``, peeling an unexecuted FP32 cast if present."""
    from jittor.nn.functional._layout import channels_last_source

    n, c, h, w = (int(v) for v in x.shape)
    prod = _nhwc_producer_node(x, n, h, w, c)
    if prod is not None:
        return _peel_cast_node(prod)
    src = channels_last_source(x)
    if src is not None:
        return _peel_cast_node(src)
    if (not x.is_finished and x._producer_op() == "unary.cast"
            and _dtype_name(x.dtype) == "float32"):
        inps = x._inputs()
        if len(inps) == 1 and _dtype_name(inps[0].dtype) in ("float16", "bfloat16"):
            src2 = channels_last_source(inps[0])
            if src2 is not None:
                return src2
    return None


def _peel_pixel_mean_source(u, n, h, w):
    """Return dense ``[N, H, W, 1]`` or ``[N, 1, H, W]`` storage for a per-pixel mean tensor."""
    cur = u
    while not cur.is_finished and cur._producer_op() in ("broadcast_to", "transpose"):
        inps = cur._inputs()
        if len(inps) != 1:
            break
        cur = inps[0]
    shape = tuple(int(s) for s in cur.shape)
    if shape not in ((n, 1, h, w), (n, h, w, 1)):
        return None
    if _dtype_name(cur.dtype) not in ("float32", "float16", "bfloat16"):
        return None
    if cur._storage_is_contiguous() and cur._storage_offset() == 0:
        return cur
    from jittor.nn.functional._layout import channels_last_source
    if shape == (n, 1, h, w):
        src = channels_last_source(cur)
        if src is not None and src._storage_is_contiguous() and src._storage_offset() == 0:
            return src
    return None


@lru_cache(maxsize=8)
def _mean_launch(elem_bytes):
    vec16 = 16 // elem_bytes
    return f"""
    const int64_t pixels = (int64_t)in0->shape[0] * (int64_t)in0->shape[1] * (int64_t)in0->shape[2];
    const int64_t C = (int64_t)in0->shape[3];
    if (pixels > 0 && C > 0) {{
        constexpr int warps_per_blk = 4;
        constexpr int threads = warps_per_blk * 32;
        const int blocks = (int)((pixels + warps_per_blk - 1) / warps_per_blk);
        const size_t row_bytes = (size_t)C * sizeof(in0_type);
        if ((row_bytes & 15u) == 0 && (((size_t)in0_p) & 15u) == 0) {{
            _jt_nhwc_channel_mean_vec_k<in0_type, out0_type, {vec16}><<<blocks, threads>>>(
                reinterpret_cast<const uint4*>(in0_p), out0_p, pixels, C / {vec16}, 1.0f / (float)C
            );
        }} else {{
            _jt_nhwc_channel_mean_warp_k<in0_type, out0_type><<<blocks, threads>>>(
                in0_p, out0_p, pixels, C
            );
        }}
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=8)
def _var_launch(elem_bytes):
    vec16 = 16 // elem_bytes
    return f"""
    const int64_t pixels = (int64_t)in0->shape[0] * (int64_t)in0->shape[1] * (int64_t)in0->shape[2];
    const int64_t C = (int64_t)in0->shape[3];
    if (pixels > 0 && C > 0) {{
        constexpr int warps_per_blk = 4;
        constexpr int threads = warps_per_blk * 32;
        const int blocks = (int)((pixels + warps_per_blk - 1) / warps_per_blk);
        const size_t row_bytes = (size_t)C * sizeof(in0_type);
        if ((row_bytes & 15u) == 0 && (((size_t)in0_p) & 15u) == 0) {{
            _jt_nhwc_channel_var_vec_k<in0_type, in1_type, out0_type, {vec16}><<<blocks, threads>>>(
                reinterpret_cast<const uint4*>(in0_p), in1_p, out0_p, pixels, C / {vec16}, 1.0f / (float)C
            );
        }} else {{
            _jt_nhwc_channel_var_warp_k<in0_type, in1_type, out0_type><<<blocks, threads>>>(
                in0_p, in1_p, out0_p, pixels, C
            );
        }}
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=16)
def _norm_launch(in_bytes, out_bytes, has_affine):
    ha = "true" if has_affine else "false"
    w_cast = lambda vt: f"reinterpret_cast<const {vt}*>(in1_p)" if has_affine else f"static_cast<const {vt}*>(nullptr)"
    b_cast = lambda vt: f"reinterpret_cast<const {vt}*>(in2_p)" if has_affine else f"static_cast<const {vt}*>(nullptr)"
    w_scalar = "in1_p" if has_affine else "static_cast<const out0_type*>(nullptr)"
    b_scalar = "in2_p" if has_affine else "static_cast<const out0_type*>(nullptr)"
    ptr_expr = "((size_t)in0_p | (size_t)out0_p | (size_t)in1_p | (size_t)in2_p)" if has_affine else "((size_t)in0_p | (size_t)out0_p)"

    branches = []
    if in_bytes == 2 and out_bytes == 2:
        # Half -> Half: VEC=8 (uint4) for C>=256, VEC=4 (uint2) for C>=128, VEC=2 (uint32_t) for C>=64
        branches.append(f"""
        if ((C & 7) == 0 && C >= 256 && C <= 1024 && (ptr_bits & 15u) == 0) {{
            const int64_t Cvec = C >> 3;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint4, uint4, 8, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint4*>(in0_p), {w_cast('uint4')}, {b_cast('uint4')},
                    reinterpret_cast<uint4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 2) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint4, uint4, 8, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint4*>(in0_p), {w_cast('uint4')}, {b_cast('uint4')},
                    reinterpret_cast<uint4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 3) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint4, uint4, 8, 3, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint4*>(in0_p), {w_cast('uint4')}, {b_cast('uint4')},
                    reinterpret_cast<uint4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint4, uint4, 8, 4, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint4*>(in0_p), {w_cast('uint4')}, {b_cast('uint4')},
                    reinterpret_cast<uint4*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else if ((C & 3) == 0 && C >= 128 && C <= 256 && (ptr_bits & 7u) == 0) {{
            const int64_t Cvec = C >> 2;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, uint2, 4, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('uint2')}, {b_cast('uint2')},
                    reinterpret_cast<uint2*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, uint2, 4, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('uint2')}, {b_cast('uint2')},
                    reinterpret_cast<uint2*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else if ((C & 1) == 0 && C >= 64 && C <= 128 && (ptr_bits & 3u) == 0) {{
            const int64_t Cvec = C >> 1;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint32_t, uint32_t, 2, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p), {w_cast('uint32_t')}, {b_cast('uint32_t')},
                    reinterpret_cast<uint32_t*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint32_t, uint32_t, 2, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p), {w_cast('uint32_t')}, {b_cast('uint32_t')},
                    reinterpret_cast<uint32_t*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else {{
            _jt_nhwc_norm_2pass_k<in0_type, out0_type, {ha}><<<blocks, threads>>>(
                in0_p, {w_scalar}, {b_scalar}, out0_p, pixels, C, inv_c, eps);
        }}
        """)
    elif in_bytes == 2 and out_bytes == 4:
        # Half -> Float: VEC=4 (uint2 in, float4 out) for C=128..1024, VEC=2 (uint32_t in, float2 out) for C=64..128
        branches.append(f"""
        if ((C & 3) == 0 && C >= 128 && C <= 512 && (ptr_bits & 15u) == 0) {{
            const int64_t Cvec = C >> 2;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, float4, 4, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 2) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, float4, 4, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 3) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, float4, 4, 3, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint2, float4, 4, 4, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint2*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else if ((C & 1) == 0 && C >= 64 && C <= 128 && (ptr_bits & 7u) == 0) {{
            const int64_t Cvec = C >> 1;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint32_t, float2, 2, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p), {w_cast('float2')}, {b_cast('float2')},
                    reinterpret_cast<float2*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, uint32_t, float2, 2, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p), {w_cast('float2')}, {b_cast('float2')},
                    reinterpret_cast<float2*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else {{
            _jt_nhwc_norm_2pass_k<in0_type, out0_type, {ha}><<<blocks, threads>>>(
                in0_p, {w_scalar}, {b_scalar}, out0_p, pixels, C, inv_c, eps);
        }}
        """)
    elif in_bytes == 4 and out_bytes == 4:
        branches.append(f"""
        if ((C & 3) == 0 && C >= 128 && C <= 512 && (ptr_bits & 15u) == 0) {{
            const int64_t Cvec = C >> 2;
            const int64_t iters = (Cvec + 31) >> 5;
            if (iters == 1) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, float4, float4, 4, 1, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 2) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, float4, float4, 4, 2, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else if (iters == 3) {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, float4, float4, 4, 3, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }} else {{
                _jt_nhwc_norm_reg_k<in0_type, out0_type, float4, float4, 4, 4, {ha}><<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p), {w_cast('float4')}, {b_cast('float4')},
                    reinterpret_cast<float4*>(out0_p), pixels, Cvec, inv_c, eps);
            }}
        }} else {{
            _jt_nhwc_norm_2pass_k<in0_type, out0_type, {ha}><<<blocks, threads>>>(
                in0_p, {w_scalar}, {b_scalar}, out0_p, pixels, C, inv_c, eps);
        }}
        """)
    else:
        branches.append(f"""
        _jt_nhwc_norm_2pass_k<in0_type, out0_type, {ha}><<<blocks, threads>>>(
            in0_p, {w_scalar}, {b_scalar}, out0_p, pixels, C, inv_c, eps);
        """)

    return f"""
    const int64_t pixels = (int64_t)in0->shape[0] * (int64_t)in0->shape[1] * (int64_t)in0->shape[2];
    const int64_t C = (int64_t)in0->shape[3];
    if (pixels > 0 && C > 0) {{
        constexpr int warps_per_blk = 4;
        constexpr int threads = warps_per_blk * 32;
        const int blocks = (int)((pixels + warps_per_blk - 1) / warps_per_blk);
        const float inv_c = 1.0f / (float)C;
        const float eps = (float)data["eps"];
        const size_t ptr_bits = {ptr_expr};
        {branches[0]}
        CHECK(0 == cudaGetLastError());
    }}
    """


def _emit_fused_norm(x_src, out_dtype_name, eps_val, weight_1d=None, bias_1d=None):
    from jittor.nn.functional._layout import channels_last_view

    n, h, w, c = (int(v) for v in x_src.shape)
    in_dt = _dtype_name(x_src.dtype)
    in_bytes = 2 if in_dt in ("float16", "bfloat16") else 4
    out_bytes = 2 if out_dtype_name in ("float16", "bfloat16") else 4
    has_affine = (weight_1d is not None and bias_1d is not None)
    inputs = [x_src, weight_1d, bias_1d] if has_affine else [x_src]
    with device_scope_like(x_src):
        out = jt.code(
            [n, h, w, c],
            out_dtype_name,
            inputs,
            cuda_header=_NHWC_CHANNEL_NORM_HEADER,
            cuda_src=_norm_launch(in_bytes, out_bytes, has_affine),
            data={"eps": float(eps_val)},
        ).stop_grad()
        view = channels_last_view(out)
    if not has_affine:
        view.__dict__["_jt_nhwc_norm"] = (
            view.id, x_src, x_src._saved_storage_version(),
            float(eps_val), out_dtype_name,
        )
        # Signal py_compat_fast's binary multiply guard to fall back to Python
        # so weight[:, None, None] * norm can tag for affine fusion.
        view.__dict__["_jt_plain_ln"] = ("nhwc_norm",)
    return view


def try_nhwc_channel_mean_cuda(x):
    """Fast CUDA channel-mean for 4-D NHWC tensors reducing over ``dim=1`` with ``keepdim=True``.

    Also fuses ``(x - u)^2 .mean(1, keepdim=True)`` and ``x_half.float().mean(1, keepdim=True)``.
    Returns a ``channels_last_view`` of shape ``(N, 1, H, W)`` or ``None``.
    """
    if (not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg
            or x.ndim != 4 or x.placement_backend not in (-1, 1)):
        return None
    out_dname = _dtype_name(x.dtype)
    if out_dname not in ("float32", "float16", "bfloat16"):
        return None
    n, c, h, w = (int(v) for v in x.shape)
    if n <= 0 or c <= 0 or h <= 0 or w <= 0 or n * h * w > 262144 * 4:
        return None

    from jittor.nn.functional._layout import channels_last_view

    # Case 1: Fused variance (x - u)^2 .mean(1, keepdim=True)
    sq_node = _nhwc_producer_node(x, n, h, w, c)
    if sq_node is None:
        sq_node = x
    if not sq_node.is_finished and sq_node._producer_op() == "binary.multiply":
        m_inps = sq_node._inputs()
        if len(m_inps) == 2 and m_inps[0].id == m_inps[1].id:
            diff = m_inps[0]
            if not diff.is_finished and diff._producer_op() == "binary.subtract":
                s_inps = diff._inputs()
                if len(s_inps) == 2:
                    raw_x, raw_u = s_inps[0], s_inps[1]
                    x_src = None
                    u_src = None
                    if tuple(int(s) for s in raw_x.shape) == (n, h, w, c):
                        cand = _peel_cast_node(raw_x)
                        if cand._storage_is_contiguous() and cand._storage_offset() == 0:
                            x_src = cand
                        u_src = _peel_pixel_mean_source(raw_u, n, h, w)
                    else:
                        x_src = _peel_nhwc_or_cast(raw_x)
                        u_src = _peel_pixel_mean_source(raw_u, n, h, w)
                    if x_src is not None and u_src is not None:
                        in_dt = _dtype_name(x_src.dtype)
                        elem_bytes = 2 if in_dt in ("float16", "bfloat16") else 4
                        with device_scope_like(x):
                            out = jt.code(
                                [n, h, w, 1],
                                x.dtype,
                                [x_src, u_src],
                                cuda_header=_NHWC_CHANNEL_NORM_HEADER,
                                cuda_src=_var_launch(elem_bytes),
                            ).stop_grad()
                            view = channels_last_view(out)
                        entry = (
                            x_src, x_src._saved_storage_version(),
                            u_src, u_src._saved_storage_version(),
                        )
                        _NHWC_VAR_REGISTRY[out.id] = entry
                        _NHWC_VAR_REGISTRY[view.id] = entry
                        view.__dict__["_jt_var_lease"] = _VarLease([out.id, view.id])
                        return view

    # Case 2: Direct NHWC channel mean (fusing optional FP16/BF16 -> FP32 cast)
    x_src = _peel_nhwc_or_cast(x)
    if x_src is None:
        return None
    in_dt = _dtype_name(x_src.dtype)
    if in_dt not in ("float32", "float16", "bfloat16"):
        return None
    elem_bytes = 2 if in_dt in ("float16", "bfloat16") else 4
    with device_scope_like(x):
        out = jt.code(
            [n, h, w, 1],
            x.dtype,
            [x_src],
            cuda_header=_NHWC_CHANNEL_NORM_HEADER,
            cuda_src=_mean_launch(elem_bytes),
        ).stop_grad()
        view = channels_last_view(out)
    mean_entry = (x_src.id, x_src._saved_storage_version())
    _NHWC_MEAN_REGISTRY[out.id] = mean_entry
    _NHWC_MEAN_REGISTRY[view.id] = mean_entry
    view.__dict__["_jt_mean_lease"] = _VarLease([out.id, view.id], _NHWC_MEAN_REGISTRY)
    return view


def _peel_scalar_eps_float(node):
    """Extract constant float scalar epsilon from an unexecuted host ``array`` op."""
    cur = node
    while not cur.is_finished and cur._producer_op() in ("broadcast_to", "transpose"):
        inps = cur._inputs()
        if len(inps) != 1:
            break
        cur = inps[0]
    numel = 1
    for s in cur.shape:
        numel *= int(s)
    if numel != 1 or cur._producer_name() != "array":
        return None
    try:
        val = float(cur.item())
    except (TypeError, ValueError, RuntimeError):
        return None
    if not (val >= 0.0 and val < float("inf")):
        return None
    return val


def _unwrap_var_reg(node):
    """Find ``_NHWC_VAR_REGISTRY`` entry for ``node`` (unwrapping transpose/broadcast)."""
    cur = node
    while True:
        hit = _NHWC_VAR_REGISTRY.get(cur.id)
        if hit is not None:
            return hit
        if cur.is_finished or cur._producer_op() not in ("transpose", "broadcast_to"):
            return None
        inps = cur._inputs()
        if len(inps) != 1:
            return None
        cur = inps[0]


def try_nhwc_channel_norm_div_cuda(num, denom):
    """Fuse ``(x - u) / sqrt(var + eps)`` into one single-pass NHWC LayerNorm kernel."""
    if (not _NHWC_VAR_REGISTRY or not jt.flags.use_cuda or not jt.flags.no_grad
            or jt.flags.amp_reg or not isinstance(num, jt.Var)
            or not isinstance(denom, jt.Var) or num.ndim != 4 or denom.ndim != 4
            or denom.shape[1] != 1 or num.is_finished or denom.is_finished):
        return None
    n, c, h, w = (int(v) for v in num.shape)
    if tuple(int(v) for v in denom.shape) != (n, 1, h, w):
        return None
    out_dname = _dtype_name(num.dtype)
    if out_dname not in ("float32", "float16", "bfloat16"):
        return None

    # Unwrap denom: optional transpose -> unary.sqrt -> binary.add(var, eps)
    dnode = denom
    if dnode._producer_op() == "transpose":
        inps = dnode._inputs()
        if len(inps) != 1:
            return None
        dnode = inps[0]
    if dnode.is_finished or dnode._producer_op() != "unary.sqrt":
        return None
    s_inps = dnode._inputs()
    if len(s_inps) != 1:
        return None
    add_node = s_inps[0]
    if add_node.is_finished or add_node._producer_op() != "binary.add":
        return None
    a_inps = add_node._inputs()
    if len(a_inps) != 2:
        return None
    var_entry = _unwrap_var_reg(a_inps[0])
    eps_node = a_inps[1]
    if var_entry is None:
        var_entry = _unwrap_var_reg(a_inps[1])
        eps_node = a_inps[0]
    if var_entry is None:
        return None
    eps_val = _peel_scalar_eps_float(eps_node)
    if eps_val is None:
        return None
    x_src, x_ver, u_src, u_ver = var_entry
    if (x_src._saved_storage_version() != x_ver
            or u_src._saved_storage_version() != u_ver
            or tuple(int(v) for v in x_src.shape) != (n, h, w, c)):
        return None

    # Verify num is binary.subtract(x_cast_or_x, broadcast(u_src)) on the same x_src & u_src.
    sub_node = _nhwc_producer_node(num, n, h, w, c)
    if sub_node is None:
        sub_node = num
    if sub_node.is_finished or sub_node._producer_op() != "binary.subtract":
        return None
    sub_inps = sub_node._inputs()
    if len(sub_inps) != 2:
        return None
    raw_x, raw_u = sub_inps[0], sub_inps[1]
    if tuple(int(s) for s in raw_x.shape) == (n, h, w, c):
        num_x = _peel_cast_node(raw_x)
    else:
        num_x = _peel_nhwc_or_cast(raw_x)
    num_u = _peel_pixel_mean_source(raw_u, n, h, w)
    if num_x is None or num_u is None or num_x.id != x_src.id or num_u.id != u_src.id:
        return None
    if _NHWC_MEAN_REGISTRY.get(u_src.id) != (x_src.id, x_ver):
        return None

    return _emit_fused_norm(x_src, out_dname, eps_val)


def try_nhwc_channel_norm_cast_cuda(tensor, target_dtype_name):
    """Fuse ``norm.to(dtype)`` directly into the single-pass NHWC LayerNorm kernel."""
    tag = getattr(tensor, "__dict__", {}).get("_jt_nhwc_norm")
    if (tag is None or tag[0] != tensor.id or tensor.is_finished
            or not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg):
        return None
    if target_dtype_name not in ("float16", "bfloat16", "float32"):
        return None
    _, x_src, x_ver, eps_val, _ = tag
    if x_src._saved_storage_version() != x_ver:
        return None
    return _emit_fused_norm(x_src, target_dtype_name, eps_val)


def _extract_channel_vec_1d(param, c, dtype_name_expected):
    if not isinstance(param, jt.Var) or _dtype_name(param.dtype) != dtype_name_expected:
        return None
    shape = tuple(int(s) for s in param.shape)
    if shape not in ((c, 1, 1), (1, c, 1, 1)):
        return None
    cur = param
    while not cur.is_finished and cur._producer_op() in (
            "reshape", "unsqueeze", "getitem", "broadcast_to", "slice"):
        inps = cur._inputs()
        if len(inps) != 1:
            break
        inp = inps[0]
        if _dtype_name(inp.dtype) != dtype_name_expected:
            break
        inp_numel = 1
        for s in inp.shape:
            inp_numel *= int(s)
        if inp_numel != c:
            break
        cur = inp
    if (tuple(int(s) for s in cur.shape) == (c,)
            and cur._storage_is_contiguous() and cur._storage_offset() == 0):
        return cur
    if cur._storage_is_contiguous() and cur._storage_offset() == 0:
        return cur.reshape((c,))
    return None


def tag_nhwc_norm_mul(left, right, out):
    """Tag ``weight[:, None, None] * nhwc_norm`` for fusion with a following ``+ bias[:, None, None]``."""
    if not isinstance(out, jt.Var) or out.is_finished:
        return out
    norm_var = None
    weight_var = None
    tag = getattr(left, "__dict__", {}).get("_jt_nhwc_norm")
    if tag is not None and tag[0] == left.id and not left.is_finished:
        norm_var, weight_var = left, right
    else:
        tag = getattr(right, "__dict__", {}).get("_jt_nhwc_norm")
        if tag is not None and tag[0] == right.id and not right.is_finished:
            norm_var, weight_var = right, left
    if norm_var is None or not isinstance(weight_var, jt.Var):
        return out
    _, x_src, x_ver, eps_val, out_dt = tag
    c = int(x_src.shape[3])
    w_1d = _extract_channel_vec_1d(weight_var, c, out_dt)
    if w_1d is None or _dtype_name(out.dtype) != out_dt:
        return out
    out.__dict__["_jt_nhwc_norm_mul"] = (
        out.id, x_src, x_ver, eps_val, out_dt, w_1d, w_1d._saved_storage_version(),
    )
    # Signal py_compat_fast's binary add guard to fall back to Python so
    # scaled + bias[:, None, None] can fuse into the 1-pass affine kernel.
    out.__dict__["_jt_mod_ln_mul"] = ("nhwc_norm",)
    return out


def try_nhwc_channel_norm_affine_add_cuda(mul_var, bias_var):
    """Fuse ``weight * nhwc_norm + bias`` into one single-pass NHWC LayerNorm+Affine kernel."""
    tag = getattr(mul_var, "__dict__", {}).get("_jt_nhwc_norm_mul")
    if (tag is None or tag[0] != mul_var.id or mul_var.is_finished
            or not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg):
        return None
    _, x_src, x_ver, eps_val, out_dt, w_1d, w_ver = tag
    if (x_src._saved_storage_version() != x_ver
            or w_1d._saved_storage_version() != w_ver):
        return None
    c = int(x_src.shape[3])
    b_1d = _extract_channel_vec_1d(bias_var, c, out_dt)
    if b_1d is None:
        return None
    return _emit_fused_norm(x_src, out_dt, eps_val, weight_1d=w_1d, bias_1d=b_1d)
