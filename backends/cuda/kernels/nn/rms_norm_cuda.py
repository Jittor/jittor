"""CUDA inference kernels for multi-head RMS normalization."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import math
import weakref
from functools import lru_cache

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime import dispatch as _dispatch_mod
from jittor._runtime.dispatch import _NATIVE_DISPATCH_CONTEXT, backend_op, dispatch_context, native_rule, optional_kernel

from ._inference import cached_source

_BACKEND_RMS_NORM = backend_op("rms_norm")


_autocast_probe = None


def _autocast_enabled():
    # Resolved once: the attribute lookup showed up in a decode profile at
    # thousands of calls per step, in front of a one-microsecond kernel.
    amp_reg = getattr(jt.flags, "amp_reg", 0)
    if amp_reg and (amp_reg & (jt.amp_flags.prefer16 | jt.amp_flags.prefer_bfloat16)):
        return True
    global _autocast_probe
    if _autocast_probe is None:
        _autocast_probe = getattr(jt, "is_autocast_enabled", None) or False
    probe = _autocast_probe
    if not callable(probe):
        return False
    try:
        return bool(probe())
    except Exception:
        return True


def _autocast_allows_fast_path(x, gamma=None, residual=None):
    if not _autocast_enabled():
        return True
    if not isinstance(x, jt.Var) or _jittor_dtype_name(x.dtype) != "float32":
        return False
    if gamma is not None:
        if not isinstance(gamma, jt.Var) or _jittor_dtype_name(gamma.dtype) != "float32":
            return False
    if residual is not None:
        if not isinstance(residual, jt.Var) or _jittor_dtype_name(residual.dtype) != "float32":
            return False
    return True


_FP32_MAX = 3.4028234663852886e38


def _valid_weight_offset(weight_offset):
    if isinstance(weight_offset, bool) or not isinstance(weight_offset, (int, float)):
        return False
    value = float(weight_offset)
    return math.isfinite(value) and abs(value) <= _FP32_MAX


def _rms_norm_contract(x, gamma, epsilon, residual=None):
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if residual is not None and not isinstance(residual, jt.Var):
        return None
    if _output_requires_grad(x, gamma, residual):
        return None
    try:
        if not _autocast_allows_fast_path(x, gamma, residual):
            return None
        x_shape = tuple(int(size) for size in x.shape)
        gamma_shape = tuple(int(size) for size in gamma.shape)
        epsilon_value = float(epsilon)
    except Exception:
        return None
    if not x_shape or any(size <= 0 for size in x_shape):
        return None
    hidden_size = x_shape[-1]
    if hidden_size > 16384 or gamma_shape != (hidden_size,):
        return None
    if residual is not None and tuple(int(size) for size in residual.shape) != x_shape:
        return None
    if _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    if residual is not None and _jittor_dtype_name(residual.dtype) != _jittor_dtype_name(x.dtype):
        return None
    if _jittor_dtype_name(gamma.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    if not math.isfinite(epsilon_value) or epsilon_value <= 0:
        return None

    threads = 32
    while threads < min(hidden_size, 1024):
        threads *= 2
    return hidden_size, threads, threads // 32, epsilon_value


_RMS_NORM_SUBWARP_2B = r"""
    __global__ __launch_bounds__(128) static void rms_norm_subwarp_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            out0_type* __restrict__ y,
            long long rows,
            float eps,
            float w_off = 0.0f) {
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0) {
            constexpr int kGroup = %(vec2_group)d;
            constexpr int kVecN = %(vec2_n)d;
            constexpr int kRowsPerBlock = 128 / kGroup;
            long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
            int lane = threadIdx.x & (kGroup - 1);
            bool active = (row < rows) && (lane < kVecN);
            float sum = 0.0f;
            uint4 raw = make_uint4(0, 0, 0, 0);
            if (active) {
%(subwarp_load)s
                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float val = static_cast<float>(vp[k]);
                    sum += val * val;
                }
            }
            #pragma unroll
            for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            if (active) {
                float inv = rsqrtf(sum / %(hidden_size)d.0f + eps);
                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                uint4 outraw;
                out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
                if (g_vec) {
                    uint4 graw = reinterpret_cast<const uint4*>(gamma)[lane];
                    const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float normalized = static_cast<float>(vp[k]) * inv;
                        if (%(round_before_weight)d)
                            normalized = static_cast<float>(out0_type(normalized));
                        float scale = static_cast<float>(gp[k]);
                        if (%(has_weight_offset)d) scale += w_off;
                        op[k] = out0_type(normalized * scale);
                    }
                } else {
                    int d = lane * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float normalized = static_cast<float>(vp[k]) * inv;
                        if (%(round_before_weight)d)
                            normalized = static_cast<float>(out0_type(normalized));
                        float scale = static_cast<float>(gamma[d + k]);
                        if (%(has_weight_offset)d) scale += w_off;
                        op[k] = out0_type(normalized * scale);
                    }
                }
                uint4* y8 = reinterpret_cast<uint4*>(y + row * %(hidden_size)dLL);
                y8[lane] = outraw;
            }
        }
    }
"""


_RMS_NORM_SOURCE = r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
""" + _RMS_NORM_SUBWARP_2B + r"""    __global__ __launch_bounds__(%(vec2_threads)d) static void rms_norm_vec2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            out0_type* __restrict__ y,
            float eps,
            float w_off = 0.0f) {
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0) {
            constexpr int kVecN = %(vec2_n)d;
            constexpr int kThreads = %(vec2_threads)d;
            constexpr int kWarps = %(vec2_warps)d;
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row_offset = (long long)blockIdx.x * %(hidden_size)dLL;
            int tid = threadIdx.x;
            int lane = tid & 31;
            int warp = tid >> 5;
            __shared__ float warp_buf[kWarps];
            __shared__ float inverse_rms;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + row_offset);
            uint4* y8 = reinterpret_cast<uint4*>(y + row_offset);
            uint4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        uint4 raw = x8[v];
                        cache[i] = raw;
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float val = static_cast<float>(vp[k]);
                            sum += val * val;
                        }
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    uint4 raw = x8[v];
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float val = static_cast<float>(vp[k]);
                        sum += val * val;
                    }
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            const uint4* g8 = g_vec ? reinterpret_cast<const uint4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        uint4 raw = cache[i];
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        uint4 outraw;
                        out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                        if (g_vec) {
                            uint4 graw = g8[v];
                            const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(vp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gp[k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        } else {
                            int d = v * 8;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(vp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gamma[d + k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        }
                        y8[v] = outraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    uint4 raw = x8[v];
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    uint4 outraw;
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    if (g_vec) {
                        uint4 graw = g8[v];
                        const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float normalized = static_cast<float>(vp[k]) * inv;
                            if (%(round_before_weight)d)
                                normalized = static_cast<float>(out0_type(normalized));
                            float scale = static_cast<float>(gp[k]);
                            if (%(has_weight_offset)d) scale += w_off;
                            op[k] = out0_type(normalized * scale);
                        }
                    } else {
                        int d = v * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float normalized = static_cast<float>(vp[k]) * inv;
                            if (%(round_before_weight)d)
                                normalized = static_cast<float>(out0_type(normalized));
                            float scale = static_cast<float>(gamma[d + k]);
                            if (%(has_weight_offset)d) scale += w_off;
                            op[k] = out0_type(normalized * scale);
                        }
                    }
                    y8[v] = outraw;
                }
            }
        }
    }
    __global__ __launch_bounds__(128) static void rms_norm_subwarp_4b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            out0_type* __restrict__ y,
            long long rows,
            float eps,
            float w_off = 0.0f) {
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0) {
            constexpr int kGroup = %(vec4_group)d;
            constexpr int kVecN = %(vec4_n)d;
            constexpr int kRowsPerBlock = 128 / kGroup;
            long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
            int lane = threadIdx.x & (kGroup - 1);
            bool active = (row < rows) && (lane < kVecN);
            float sum = 0.0f;
            float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                const float4* x4 = reinterpret_cast<const float4*>(x + row * %(hidden_size)dLL);
                val = x4[lane];
                sum = val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
            }
            #pragma unroll
            for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            if (active) {
                float inv = rsqrtf(sum / %(hidden_size)d.0f + eps);
                float4 gv;
                if (sizeof(in1_type) == 4 && ((((size_t)gamma) & 15u) == 0)) {
                    gv = reinterpret_cast<const float4*>(gamma)[lane];
                } else {
                    int d = lane * 4;
                    gv = make_float4(
                        static_cast<float>(gamma[d]),
                        static_cast<float>(gamma[d + 1]),
                        static_cast<float>(gamma[d + 2]),
                        static_cast<float>(gamma[d + 3]));
                }
                if (%(has_weight_offset)d) {
                    gv.x += w_off;
                    gv.y += w_off;
                    gv.z += w_off;
                    gv.w += w_off;
                }
                float4 outv;
                outv.x = (val.x * inv) * gv.x;
                outv.y = (val.y * inv) * gv.y;
                outv.z = (val.z * inv) * gv.z;
                outv.w = (val.w * inv) * gv.w;
                float4* y4 = reinterpret_cast<float4*>(y + row * %(hidden_size)dLL);
                y4[lane] = outv;
            }
        }
    }
    __global__ __launch_bounds__(%(vec4_threads)d) static void rms_norm_vec4b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            out0_type* __restrict__ y,
            float eps,
            float w_off = 0.0f) {
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0) {
            constexpr int kVecN = %(vec4_n)d;
            constexpr int kThreads = %(vec4_threads)d;
            constexpr int kWarps = %(vec4_warps)d;
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row_offset = (long long)blockIdx.x * %(hidden_size)dLL;
            int tid = threadIdx.x;
            int lane = tid & 31;
            int warp = tid >> 5;
            __shared__ float warp_buf[kWarps];
            __shared__ float inverse_rms;
            const float4* x4 = reinterpret_cast<const float4*>(x + row_offset);
            float4* y4 = reinterpret_cast<float4*>(y + row_offset);
            float4 cache[kVecCache ? (kVecPer > 0 ? kVecPer : 1) : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        float4 val = x4[v];
                        cache[i] = val;
                        sum += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    float4 val = x4[v];
                    sum += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in1_type) == 4) && ((((size_t)gamma) & 15u) == 0);
            const float4* g4 = g_vec ? reinterpret_cast<const float4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        float4 val = cache[i];
                        float4 gv;
                        if (g_vec) {
                            gv = g4[v];
                        } else {
                            int d = v * 4;
                            gv = make_float4(
                                static_cast<float>(gamma[d]),
                                static_cast<float>(gamma[d + 1]),
                                static_cast<float>(gamma[d + 2]),
                                static_cast<float>(gamma[d + 3]));
                        }
                        if (%(has_weight_offset)d) {
                            gv.x += w_off;
                            gv.y += w_off;
                            gv.z += w_off;
                            gv.w += w_off;
                        }
                        float4 outv;
                        outv.x = (val.x * inv) * gv.x;
                        outv.y = (val.y * inv) * gv.y;
                        outv.z = (val.z * inv) * gv.z;
                        outv.w = (val.w * inv) * gv.w;
                        y4[v] = outv;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    float4 val = x4[v];
                    float4 gv;
                    if (g_vec) {
                        gv = g4[v];
                    } else {
                        int d = v * 4;
                        gv = make_float4(
                            static_cast<float>(gamma[d]),
                            static_cast<float>(gamma[d + 1]),
                            static_cast<float>(gamma[d + 2]),
                            static_cast<float>(gamma[d + 3]));
                    }
                    if (%(has_weight_offset)d) {
                        gv.x += w_off;
                        gv.y += w_off;
                        gv.z += w_off;
                        gv.w += w_off;
                    }
                    float4 outv;
                    outv.x = (val.x * inv) * gv.x;
                    outv.y = (val.y * inv) * gv.y;
                    outv.z = (val.z * inv) * gv.z;
                    outv.w = (val.w * inv) * gv.w;
                    y4[v] = outv;
                }
            }
        }
    }
    __global__ static void rms_norm(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            out0_type* __restrict__ y,
            float eps,
            float w_off = 0.0f) {
        long long row = blockIdx.x;
        long long row_offset = row * %(hidden_size)dLL;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(launch_warps)d];
        __shared__ float inverse_rms;
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && (%(hidden_size)d %% 4 == 0)
                && ((((size_t)x | (size_t)y) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 4;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 4;
            const float4* x4 = reinterpret_cast<const float4*>(x + row_offset);
            float4* y4 = reinterpret_cast<float4*>(y + row_offset);
            float4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        float4 val = x4[v];
                        cache[i] = val;
                        sum += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    float4 val = x4[v];
                    sum += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in1_type) == 4) && ((((size_t)gamma) & 15u) == 0);
            const float4* g4 = g_vec ? reinterpret_cast<const float4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        float4 val = cache[i];
                        float4 gv;
                        if (g_vec) {
                            gv = g4[v];
                        } else {
                            int d = v * 4;
                            gv = make_float4(
                                static_cast<float>(gamma[d]),
                                static_cast<float>(gamma[d + 1]),
                                static_cast<float>(gamma[d + 2]),
                                static_cast<float>(gamma[d + 3]));
                        }
                        if (%(has_weight_offset)d) {
                            gv.x += w_off;
                            gv.y += w_off;
                            gv.z += w_off;
                            gv.w += w_off;
                        }
                        float4 outv;
                        outv.x = (val.x * inv) * gv.x;
                        outv.y = (val.y * inv) * gv.y;
                        outv.z = (val.z * inv) * gv.z;
                        outv.w = (val.w * inv) * gv.w;
                        y4[v] = outv;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    float4 val = x4[v];
                    float4 gv;
                    if (g_vec) {
                        gv = g4[v];
                    } else {
                        int d = v * 4;
                        gv = make_float4(
                            static_cast<float>(gamma[d]),
                            static_cast<float>(gamma[d + 1]),
                            static_cast<float>(gamma[d + 2]),
                            static_cast<float>(gamma[d + 3]));
                    }
                    if (%(has_weight_offset)d) {
                        gv.x += w_off;
                        gv.y += w_off;
                        gv.z += w_off;
                        gv.w += w_off;
                    }
                    float4 outv;
                    outv.x = (val.x * inv) * gv.x;
                    outv.y = (val.y * inv) * gv.y;
                    outv.z = (val.z * inv) * gv.z;
                    outv.w = (val.w * inv) * gv.w;
                    y4[v] = outv;
                }
            }
            return;
        }
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && (%(hidden_size)d %% 8 == 0)
                && ((((size_t)x | (size_t)y) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 8;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 2;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + row_offset);
            uint4* y8 = reinterpret_cast<uint4*>(y + row_offset);
            uint4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 raw = x8[v];
                        cache[i] = raw;
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float val = static_cast<float>(vp[k]);
                            sum += val * val;
                        }
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 raw = x8[v];
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float val = static_cast<float>(vp[k]);
                        sum += val * val;
                    }
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            const uint4* g8 = g_vec ? reinterpret_cast<const uint4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 raw = cache[i];
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        uint4 outraw;
                        out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                        if (g_vec) {
                            uint4 graw = g8[v];
                            const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(vp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gp[k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        } else {
                            int d = v * 8;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(vp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gamma[d + k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        }
                        y8[v] = outraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 raw = x8[v];
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    uint4 outraw;
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    if (g_vec) {
                        uint4 graw = g8[v];
                        const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float normalized = static_cast<float>(vp[k]) * inv;
                            if (%(round_before_weight)d)
                                normalized = static_cast<float>(out0_type(normalized));
                            float scale = static_cast<float>(gp[k]);
                            if (%(has_weight_offset)d) scale += w_off;
                            op[k] = out0_type(normalized * scale);
                        }
                    } else {
                        int d = v * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float normalized = static_cast<float>(vp[k]) * inv;
                            if (%(round_before_weight)d)
                                normalized = static_cast<float>(out0_type(normalized));
                            float scale = static_cast<float>(gamma[d + k]);
                            if (%(has_weight_offset)d) scale += w_off;
                            op[k] = out0_type(normalized * scale);
                        }
                    }
                    y8[v] = outraw;
                }
            }
            return;
        }
        constexpr int kPer = (%(hidden_size)d + %(launch_threads)d - 1) / %(launch_threads)d;
        constexpr bool kCache = kPer <= 16;
        float cache[kCache ? kPer : 1];
        float sum = 0.0f;
        if (kCache) {
            #pragma unroll
            for (int i = 0; i < kPer; ++i) {
                int dim = tid + i * %(launch_threads)d;
                if (dim < %(hidden_size)d) {
                    float value = static_cast<float>(x[row_offset + dim]);
                    cache[i] = value;
                    sum += value * value;
                }
            }
        } else {
            for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
                float value = static_cast<float>(x[row_offset + dim]);
                sum += value * value;
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0)
                inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
        }
        __syncthreads();
        float inv = inverse_rms;
        if (kCache) {
            #pragma unroll
            for (int i = 0; i < kPer; ++i) {
                int dim = tid + i * %(launch_threads)d;
                if (dim < %(hidden_size)d) {
                    float normalized = cache[i] * inv;
                    if (%(round_before_weight)d)
                        normalized = static_cast<float>(out0_type(normalized));
                    float scale = static_cast<float>(gamma[dim]);
                    if (%(has_weight_offset)d) scale += w_off;
                    y[row_offset + dim] = out0_type(normalized * scale);
                }
            }
        } else {
            for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
                long long index = row_offset + dim;
                float normalized = static_cast<float>(x[index]) * inv;
                if (%(round_before_weight)d)
                    normalized = static_cast<float>(out0_type(normalized));
                float scale = static_cast<float>(gamma[dim]);
                if (%(has_weight_offset)d) scale += w_off;
                y[index] = out0_type(normalized * scale);
            }
        }
    }
    float eps = static_cast<float>(data["eps"]);
    %(weight_offset_init)s
    long long rows = in0->num / %(hidden_size)d;
    if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0
            && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
        if (%(vec2_subwarp)d) {
            constexpr int kRowsPerBlock = 128 / %(vec2_group)d;
            rms_norm_subwarp_2b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
                in0_p, in1_p, out0_p, rows, eps, w_off);
        } else {
            rms_norm_vec2b<<<(unsigned)rows, %(vec2_threads)d>>>(in0_p, in1_p, out0_p, eps, w_off);
        }
    } else if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0
            && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
        if (%(vec4_subwarp)d) {
            constexpr int kRowsPerBlock = 128 / %(vec4_group)d;
            rms_norm_subwarp_4b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
                in0_p, in1_p, out0_p, rows, eps, w_off);
        } else {
            rms_norm_vec4b<<<(unsigned)rows, %(vec4_threads)d>>>(in0_p, in1_p, out0_p, eps, w_off);
        }
    } else {
        rms_norm<<<(unsigned)rows, %(launch_threads)d>>>(in0_p, in1_p, out0_p, eps, w_off);
    }
    CHECK(0 == cudaGetLastError());
    """


def _vec_launch_params(hidden_size, elem_per_vec):
    if hidden_size % elem_per_vec != 0:
        return 0, 0, 8, 32, 1
    vec_n = hidden_size // elem_per_vec
    if vec_n <= 32:
        group = 8 if vec_n <= 8 else (16 if vec_n <= 16 else 32)
        return vec_n, 1, group, 32, 1
    vec_threads = ((min(vec_n, 256) + 31) // 32) * 32
    return vec_n, 0, 32, vec_threads, vec_threads // 32


@lru_cache(maxsize=256)
def _format_rms_norm_source(template, hidden_size, threads, warps,
                            round_before_weight, subwarp_load=None,
                            has_weight_offset=False):
    # Cap block size at 512 threads so SM89 (1536 threads/SM) runs 3 blocks/SM
    # at 100% occupancy instead of 1 block/SM (66.7%) with 1024 threads.
    launch_threads = min(threads, 512)
    vec2_n, vec2_subwarp, vec2_group, vec2_threads, vec2_warps = _vec_launch_params(hidden_size, 8)
    vec4_n, vec4_subwarp, vec4_group, vec4_threads, vec4_warps = _vec_launch_params(hidden_size, 4)
    if subwarp_load is None:
        subwarp_load = (
            f"                const uint4* x8 = reinterpret_cast<const uint4*>(x + row * {hidden_size}LL);\n"
            "                raw = x8[lane];"
        )
    has_off = int(bool(has_weight_offset))
    weight_offset_init = (
        'const float w_off = static_cast<float>(data["weight_offset"]);'
        if has_off else "constexpr float w_off = 0.0f;"
    )
    return template % {
        "subwarp_load": subwarp_load,
        "hidden_size": hidden_size,
        "threads": threads,
        "warps": warps,
        "launch_threads": launch_threads,
        "launch_warps": launch_threads // 32,
        "vec2_n": vec2_n,
        "vec2_subwarp": vec2_subwarp,
        "vec2_group": vec2_group,
        "vec2_threads": vec2_threads,
        "vec2_warps": vec2_warps,
        "vec4_n": vec4_n,
        "vec4_subwarp": vec4_subwarp,
        "vec4_group": vec4_group,
        "vec4_threads": vec4_threads,
        "vec4_warps": vec4_warps,
        "round_before_weight": int(round_before_weight),
        "has_weight_offset": has_off,
        "weight_offset_init": weight_offset_init,
    }


def _rms_norm_source(hidden_size, threads, warps, epsilon_value=None,
                     round_before_weight=True, has_weight_offset=False):
    """The CUDA source of the kernel below for one contract.

    Also what the native module call (`src/bindings/pyjt/py_module_call.cc`)
    builds the same operator from, so the two cannot drift apart.
    ``epsilon_value`` is accepted for caller compatibility; epsilon is passed
    at runtime via ``CodeOp::data["eps"]`` so different eps values share one
    compiled kernel.
    """
    return _format_rms_norm_source(
        _RMS_NORM_SOURCE, hidden_size, threads, warps, round_before_weight,
        has_weight_offset=has_weight_offset)


@native_rule("rms_norm_inference")
def _rms_norm_supported(x, gamma, epsilon=1e-6):
    return _rms_norm_contract(x, gamma, epsilon) is not None


@optional_kernel("nn.rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_rms_norm_supported)
def _rms_norm_cuda(x, gamma, epsilon=1e-6):
    """Inference-only fused CUDA RMSNorm, or ``None`` when unsupported."""
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if _autocast_allows_fast_path(x, gamma):
        hidden = int(x.shape[-1]) if x.ndim >= 1 else 0
        dtype = _jittor_dtype_name(x.dtype)
        if (0 < hidden <= 256 and hidden % 8 == 0
                and dtype in ("bfloat16", "float16")
                and isinstance(gamma, jt.Var) and gamma._storage_is_contiguous()
                and _rms_norm_contract(x, gamma, epsilon) is not None
                and dispatch_context(x, gamma).backend == "cuda"):
            layout = _resolve_dense_view_layout(x, allow_packed=True)
            if layout is not None and layout[3]:
                base, strides, offset, _ = layout
                return _emit_packed_rms_norm_view(
                    x, base, strides, offset, gamma, epsilon,
                    round_before_weight=True)
        if x._storage_is_contiguous():
            result = None
            if (dtype in ("float32", "float16", "bfloat16")
                    and _jittor_dtype_name(gamma.dtype) == dtype
                    and _rms_norm_contract(x, gamma, epsilon) is not None
                    and dispatch_context(x, gamma).backend == "cuda"):
                result = _BACKEND_RMS_NORM(x, gamma, float(epsilon), True)
            if result is None:
                result = jt.core._try_rms_norm_cuda(x, gamma, epsilon, _rms_norm_source)
            if result is not None:
                if (0 < hidden <= 512 and hidden % 8 == 0
                        and dtype in ("bfloat16", "float16")
                        and isinstance(gamma, jt.Var) and gamma._storage_is_contiguous()):
                    layout = _resolve_dense_view_layout(x, allow_packed=(hidden > 256))
                    if layout is not None:
                        _tag_rms_norm_src(
                            result, layout[0], layout[1], layout[2],
                            gamma, epsilon, round_before_weight=True)
                return result
        elif dispatch_context(x, gamma).backend == "cuda":
            layout = _physical_row_order(x)
            if layout is not None:
                result = jt.core._try_rms_norm_cuda(
                    layout[0], gamma, epsilon, _rms_norm_source)
                if result is not None:
                    return result._storage_permute(layout[1])
            if (dtype in ("float32", "float16", "bfloat16")
                    and _jittor_dtype_name(gamma.dtype) == dtype
                    and _rms_norm_contract(x, gamma, epsilon) is not None):
                out = _BACKEND_RMS_NORM(x, gamma, float(epsilon))
                if out is not None:
                    return out
    return _rms_norm_cuda_code(x, gamma, epsilon, round_before_weight=True)


_WARP_RMS_NORM_4096 = r"""
    __global__ static void warp_rms_norm_4096(@ARGS_DEF, float eps%(w_off_param)s) {
        @PRECALC
        constexpr int width = 4096;
        const int row = blockIdx.x * blockDim.y + threadIdx.y;
        const int lane = threadIdx.x;
        if (row >= in0_shape0) return;
        // Accumulate the four interleaved streams independently, as the
        // float32 last-axis reduction does before rounding the BF16 output.
        float accumulators[4] = {};
        for (int column = lane * 4; column < width; column += 32 * 4) {
            #pragma unroll
            for (int item = 0; item < 4; ++item) {
                const float x = %(load_reduction)s;
                accumulators[item] = __fadd_rn(accumulators[item], __fmul_rn(x, x));
            }
        }
        float sum = accumulators[0];
        #pragma unroll
        for (int item = 1; item < 4; ++item)
            sum = __fadd_rn(sum, accumulators[item]);
        for (int offset = 16; offset > 0; offset /= 2)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
        const float mean = __shfl_sync(0xffffffff, sum, 0) * (1.0f / width);
        const float scale = rsqrtf(__fadd_rn(mean, eps));
        for (int column = lane; column < width; column += 32) {
            const float x = %(load_output)s;
            const float weight = %(weight)s;
            @out0(row, column) = out0_type(__fmul_rn(__fmul_rn(x, scale), weight));
            %(store_residual)s
        }
    }
    float eps = static_cast<float>(data["eps"]);
    %(w_off_init)s
    warp_rms_norm_4096<<<(in0_shape0 + 7) / 8, dim3(32, 8)>>>(@ARGS, eps%(w_off_arg)s);
    CHECK(0 == cudaGetLastError());
    """


@lru_cache(maxsize=32)
def _warp_rms_norm_source(residual=False, has_weight_offset=False):
    def load(column):
        x = f"float(@in0(row, {column}))"
        return f"__fadd_rn({x}, float(@in1(row, {column})))" if residual else x

    has_off = bool(has_weight_offset)
    weight = "float(in2_p[column])" if residual else "in1_p[column]"
    if has_off:
        weight = f"__fadd_rn({weight}, w_off)"
    return _WARP_RMS_NORM_4096 % {
        "w_off_param": ", float w_off" if has_off else "",
        "w_off_init": 'float w_off = static_cast<float>(data["weight_offset"]);' if has_off else "",
        "w_off_arg": ", w_off" if has_off else "",
        "load_reduction": load("column + item"),
        "load_output": load("column"),
        "weight": weight,
        "store_residual": "@out1(row, column) = out1_type(x);" if residual else "",
    }


def _is_wide_bfloat16_row(x):
    return x.ndim == 2 and x.shape[1] == 4096 and _jittor_dtype_name(x.dtype) == "bfloat16"


_PARALLEL_LINEAR_MOD = None
_NEOX_ROPE_CUDA_IMPL = None
_CUDA_EXPLICIT_PB = None


def _is_cuda_triplet_fast(x, a, b):
    global _CUDA_EXPLICIT_PB
    live_ctx = _dispatch_mod.dispatch_context
    native_ctx = (dispatch_context is _NATIVE_DISPATCH_CONTEXT
                  and live_ctx is _NATIVE_DISPATCH_CONTEXT)
    if native_ctx:
        cuda_pb = _CUDA_EXPLICIT_PB
        if cuda_pb is not None:
            x_pb = x.placement_backend
            if (x_pb == cuda_pb and a.placement_backend == cuda_pb
                    and b.placement_backend == cuda_pb):
                x_dev = x.device_id
                if x_dev >= 0 and a.device_id == x_dev and b.device_id == x_dev:
                    return True
    ctx_fn = dispatch_context if dispatch_context is not _NATIVE_DISPATCH_CONTEXT else live_ctx
    try:
        backend = ctx_fn(x, a, b).backend
    except RuntimeError:
        return False
    if backend != "cuda":
        return False
    if (native_ctx and _CUDA_EXPLICIT_PB is None
            and x.placement_backend >= 0
            and a.placement_backend == x.placement_backend
            and b.placement_backend == x.placement_backend
            and x.device_id >= 0
            and a.device_id == x.device_id
            and b.device_id == x.device_id):
        _CUDA_EXPLICIT_PB = x.placement_backend
    return True


def _active_packed_planner():
    global _PARALLEL_LINEAR_MOD
    mod = _PARALLEL_LINEAR_MOD
    if mod is None:
        from jittor.nn.functional import _parallel_linear as mod
        _PARALLEL_LINEAR_MOD = mod
    planner = mod._PLANNER.get()
    if isinstance(planner, mod.PackedLinears) and planner.slices:
        return planner
    return None


def _get_neox_rope_cuda_impl():
    global _NEOX_ROPE_CUDA_IMPL
    fn = _NEOX_ROPE_CUDA_IMPL
    if fn is None:
        from .rope_cuda import _neox_rope_cuda
        fn = getattr(_neox_rope_cuda, "__wrapped__", _neox_rope_cuda)
        _NEOX_ROPE_CUDA_IMPL = fn
    return fn


def _resolve_dense_view_layout(tensor, *, allow_packed=True):
    """Resolve a (possibly pending) strided view or PackedLinears slice to dense storage."""
    if not isinstance(tensor, jt.Var) or tensor.ndim < 1:
        return None
    shape = tuple(int(n) for n in tensor.shape)
    strides = tuple(int(s) for s in tensor._storage_strides())
    if (len(strides) != len(shape) or any(n <= 0 for n in shape)
            or strides[-1] != 1 or any(s < 0 for s in strides)):
        return None
    root = tensor
    seen = set()
    while not root._storage_is_contiguous():
        rvp = int(root.var_ptr)
        if rvp in seen:
            return None
        seen.add(rvp)
        parent = root._view_base_object()
        if not isinstance(parent, jt.Var):
            if root.is_finished or not root._producer_is_view():
                return None
            ins = root._inputs()
            if not ins:
                return None
            parent = ins[0]
        if not isinstance(parent, jt.Var) or parent.var_ptr == root.var_ptr:
            return None
        root = parent
    if (_jittor_dtype_name(root.dtype) != _jittor_dtype_name(tensor.dtype)
            or int(root.placement_backend) != int(tensor.placement_backend)):
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((n - 1) * s for n, s in zip(shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    if allow_packed and _active_packed_planner() is not None:
        lookup_packed_slice = _PARALLEL_LINEAR_MOD.lookup_packed_slice
        packed_root = root
        packed_info = lookup_packed_slice(packed_root)
        pseen = set()
        while packed_info is None and int(packed_root.var_ptr) not in pseen:
            pseen.add(int(packed_root.var_ptr))
            parent = packed_root._view_base_object()
            if not isinstance(parent, jt.Var):
                if packed_root.is_finished or not packed_root._producer_is_view():
                    break
                ins = packed_root._inputs()
                if not ins:
                    break
                parent = ins[0]
            if (not isinstance(parent, jt.Var) or parent.var_ptr == packed_root.var_ptr
                    or not parent._storage_is_contiguous()
                    or int(parent._storage_offset()) != int(packed_root._storage_offset())):
                break
            packed_root = parent
            packed_info = lookup_packed_slice(packed_root)
        if packed_info is not None:
            packed, start, stop = packed_info
            slice_cout = int(stop) - int(start)
            if (isinstance(packed, jt.Var) and packed._storage_is_contiguous()
                    and _jittor_dtype_name(packed.dtype) == _jittor_dtype_name(packed_root.dtype)
                    and int(packed.placement_backend) == int(packed_root.placement_backend)
                    and (packed.device_id < 0 or packed_root.device_id < 0 or packed.device_id == packed_root.device_id)
                    and packed.ndim == packed_root.ndim and packed.ndim >= 2
                    and tuple(int(d) for d in packed_root.shape[:-1]) == tuple(int(d) for d in packed.shape[:-1])
                    and int(packed_root.shape[-1]) == slice_cout and slice_cout > 0
                    and int(start) >= 0 and int(stop) <= int(packed.shape[-1])):
                total_cout = int(packed.shape[-1])
                in_row_span = offset % slice_cout
                ok = True
                new_strides = []
                for n, s in zip(shape, strides):
                    if n <= 1:
                        new_strides.append(s)
                    elif s < slice_cout:
                        in_row_span += (n - 1) * s
                        new_strides.append(s)
                    elif s % slice_cout == 0:
                        new_strides.append((s // slice_cout) * total_cout)
                    else:
                        ok = False
                        break
                if ok and in_row_span < slice_cout:
                    new_offset = (offset // slice_cout) * total_cout + (offset % slice_cout) + int(start)
                    new_end = new_offset + sum((n - 1) * s for n, s in zip(shape, new_strides))
                    if new_offset >= 0 and new_end < int(packed.numel()):
                        return (packed.detach() if packed.requires_grad else packed), tuple(new_strides), new_offset, True
    return (root.detach() if root.requires_grad else root), strides, offset, False


_RMS_NORM_SRC = {}
_RMS_NORM_LIVE_BY_PTR = {}
_RMS_NORM_LIVE_TAGS = 0


def _evict_rms_norm_src(var_ptr, entry):
    global _RMS_NORM_LIVE_TAGS
    if _RMS_NORM_LIVE_TAGS > 0:
        _RMS_NORM_LIVE_TAGS -= 1
    if _RMS_NORM_SRC.get(var_ptr) is entry:
        _RMS_NORM_SRC.pop(var_ptr, None)
    live = _RMS_NORM_LIVE_BY_PTR.get(var_ptr)
    if live is not None and live[1] is entry:
        _RMS_NORM_LIVE_BY_PTR.pop(var_ptr, None)


def _tag_rms_norm_src(out, base, strides, offset, gamma, epsilon,
                      round_before_weight=False):
    global _RMS_NORM_LIVE_TAGS
    try:
        base_ref = weakref.ref(base)
        gamma_ref = weakref.ref(gamma)
    except TypeError:
        return out
    ptr = int(out.var_ptr)
    entry = (
        (ptr, out._saved_storage_version()),
        base_ref,
        tuple(int(s) for s in strides),
        int(offset),
        gamma_ref,
        (int(gamma.var_ptr), gamma._saved_storage_version()),
        float(epsilon),
        (int(base.var_ptr), base._saved_storage_version()),
        bool(round_before_weight),
    )
    if len(_RMS_NORM_SRC) >= 256:
        _RMS_NORM_SRC.pop(next(iter(_RMS_NORM_SRC)), None)
    _RMS_NORM_SRC[ptr] = entry
    try:
        out_ref = weakref.ref(out)
        out._jt_rms_norm_src = entry
        weakref.finalize(out, _evict_rms_norm_src, ptr, entry)
        _RMS_NORM_LIVE_BY_PTR[ptr] = (out_ref, entry)
        _RMS_NORM_LIVE_TAGS += 1
    except (TypeError, AttributeError):
        _RMS_NORM_SRC.pop(ptr, None)
        _RMS_NORM_LIVE_BY_PTR.pop(ptr, None)
    return out


def _resolve_rms_entry(entry, stamp):
    if entry is None or entry[0] != stamp:
        return None
    base = entry[1]()
    gamma = entry[4]()
    if base is None or gamma is None:
        return None
    return (
        entry[0], base, entry[2], entry[3],
        gamma, entry[5], entry[6], entry[7], entry[8],
    )


def _first_input_if_pending(tensor):
    """Return producer input 0 while ``tensor`` is unexecuted, or None if flushed."""
    if not isinstance(tensor, jt.Var) or tensor.is_finished:
        return None
    ins = tensor._inputs()
    return ins[0] if ins else None


def _lookup_rms_norm_src(x):
    if not isinstance(x, jt.Var) or x.is_finished:
        return None
    ptr = int(x.var_ptr)
    stamp = (ptr, x._saved_storage_version())
    if x.is_finished:
        return None
    entry = getattr(x, "_jt_rms_norm_src", None)
    if entry is not None:
        resolved = _resolve_rms_entry(entry, stamp)
        if resolved is not None:
            return None if x.is_finished else resolved
    resolved = _resolve_rms_entry(_RMS_NORM_SRC.get(ptr), stamp)
    if resolved is not None:
        return None if x.is_finished else resolved
    # Unwrap an optional pending contiguous/clone + zero-copy transpose/permute
    # that leaves the normalized last axis intact (e.g. norm_q -> transpose(1, 2) -> RoPE).
    cur = x
    if not cur.is_finished and cur._producer_name() in ("contiguous", "clone"):
        parent = _first_input_if_pending(cur)
        if isinstance(parent, jt.Var) and not parent.is_finished:
            cur = parent
    if cur.is_finished:
        return None
    axes = tuple(int(a) for a in cur._producer_transpose_axes())
    src = None
    if axes and axes[-1] == len(axes) - 1:
        src = _first_input_if_pending(cur)
    else:
        if cur.is_finished:
            return None
        cand = cur._view_base_object()
        if not isinstance(cand, jt.Var) and not cur.is_finished and cur._producer_is_view():
            cand = _first_input_if_pending(cur)
        if (isinstance(cand, jt.Var) and not cand.is_finished and not cur.is_finished
                and cand.ndim == cur.ndim and cand._storage_is_contiguous()
                and int(cand._storage_offset()) == int(cur._storage_offset())):
            cur_st = tuple(int(s) for s in cur._storage_strides())
            cand_st = tuple(int(s) for s in cand._storage_strides())
            if (len(cur_st) == len(cand_st) == cur.ndim and cur.ndim > 0
                    and cur_st[-1] == 1 and cand_st[-1] == 1):
                used = set()
                inferred = []
                ok = True
                for d_c, s_c in zip(cur.shape[:-1], cur_st[:-1]):
                    match = None
                    for idx, (d_s, s_s) in enumerate(zip(cand.shape[:-1], cand_st[:-1])):
                        if idx not in used and int(d_s) == int(d_c) and (int(d_c) == 1 or s_s == s_c):
                            match = idx
                            break
                    if match is None:
                        ok = False
                        break
                    used.add(match)
                    inferred.append(match)
                if ok:
                    axes = tuple(inferred) + (cur.ndim - 1,)
                    src = cand
    if axes and axes[-1] == len(axes) - 1 and isinstance(src, jt.Var) and not src.is_finished:
        sptr = int(src.var_ptr)
        sstamp = (sptr, src._saved_storage_version())
        if cur.is_finished or src.is_finished:
            return None
        sentry = _resolve_rms_entry(getattr(src, "_jt_rms_norm_src", None), sstamp)
        if sentry is None:
            sentry = _resolve_rms_entry(_RMS_NORM_SRC.get(sptr), sstamp)
        if sentry is None:
            live = _RMS_NORM_LIVE_BY_PTR.get(sptr)
            if live is not None and live[0]() is not None:
                sentry = _resolve_rms_entry(live[1], sstamp)
        if sentry is not None and len(sentry[2]) == len(axes):
            if cur.is_finished or src.is_finished:
                return None
            perm_strides = tuple(sentry[2][a] for a in axes)
            return (
                stamp, sentry[1], perm_strides, sentry[3],
                sentry[4], sentry[5], sentry[6], sentry[7], sentry[8],
            )
    return None


def _rms_norm_row_offset_expr(shape, strides, offset, use_int32=False):
    row_size = 1
    lit = "" if use_int32 else "LL"
    row_expr = "((int)row)" if use_int32 else "row"
    indices = [f"{offset}{lit}"] if offset else []
    for dim, stride in reversed(tuple(zip(shape[:-1], strides[:-1]))):
        if dim > 1 and stride:
            if row_size == 1:
                indices.append(f"({row_expr} % {dim}{lit}) * {stride}{lit}")
            else:
                indices.append(f"({row_expr} / {row_size}{lit} % {dim}{lit}) * {stride}{lit}")
        row_size *= dim
    return " + ".join(indices) if indices else f"0{lit}"


def _rms_norm_view_fits_int32(shape, strides, offset):
    rows = 1
    for d in shape[:-1]:
        rows *= d
    max_elem = offset + sum((d - 1) * s for d, s in zip(shape, strides))
    return rows < (1 << 30) and max_elem < (1 << 30)


def _load_half8(ptr, raw, dtype="in0_type"):
    """A DLPack base may itself be offset, even with storage_offset == 0."""
    return f"""if ((reinterpret_cast<uintptr_t>({ptr}) & 15u) == 0) {{
                {raw} = *reinterpret_cast<const uint4*>({ptr});
            }} else {{
                {dtype}* elements = reinterpret_cast<{dtype}*>(&{raw});
                #pragma unroll
                for (int k = 0; k < 8; ++k) elements[k] = {ptr}[k];
            }}"""


def _load_float8(ptr, values):
    return f"""float {values}[8];
            if ((reinterpret_cast<uintptr_t>({ptr}) & 15u) == 0) {{
                float4 a = *reinterpret_cast<const float4*>({ptr});
                float4 b = *reinterpret_cast<const float4*>({ptr} + 4);
                {values}[0] = a.x; {values}[1] = a.y; {values}[2] = a.z; {values}[3] = a.w;
                {values}[4] = b.x; {values}[5] = b.y; {values}[6] = b.z; {values}[7] = b.w;
            }} else {{
                #pragma unroll
                for (int k = 0; k < 8; ++k) {values}[k] = {ptr}[k];
            }}"""


@lru_cache(maxsize=128)
def _rms_norm_view_source(shape, strides, offset, round_before_weight=False):
    hidden = shape[-1]
    use_int32 = _rms_norm_view_fits_int32(shape, strides, offset)
    row_offset = _rms_norm_row_offset_expr(shape, strides, offset, use_int32=use_int32)
    load = f"""
                const in0_type* src = x + ({row_offset}) + lane * 8;
                {_load_half8("src", "raw")}"""
    launch = r"""
    const long long rows = out0->num / %(hidden_size)d;
    constexpr int kRowsPerBlock = 128 / %(vec2_group)d;
    rms_norm_subwarp_2b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
        in0_p, in1_p, out0_p, rows, static_cast<float>(data["eps"]));
    CHECK(0 == cudaGetLastError());
    """
    return _format_rms_norm_source(
        _RMS_NORM_SUBWARP_2B + launch, hidden, 32, 1, bool(round_before_weight), load)


@lru_cache(maxsize=128)
def _rms_norm_dual_view_source(shape, strides, offset0, offset1, round_before_weight=False):
    hidden = shape[-1]
    vec2_n, _, vec2_group, _, _ = _vec_launch_params(hidden, 8)
    use_int32_0 = _rms_norm_view_fits_int32(shape, strides, offset0)
    use_int32_1 = _rms_norm_view_fits_int32(shape, strides, offset1)
    use_int32 = use_int32_0 and use_int32_1
    base_row_off = _rms_norm_row_offset_expr(shape, strides, 0, use_int32=use_int32)
    lit = "" if use_int32 else "LL"
    rbw = 1 if round_before_weight else 0
    load_stmt = _load_half8("src", "raw")
    return f"""
    __global__ __launch_bounds__(128) static void rms_norm_dual_subwarp_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma0,
            const in2_type* __restrict__ gamma1,
            out0_type* __restrict__ y0,
            out1_type* __restrict__ y1,
            long long rows,
            float eps) {{
        constexpr int kGroup = {vec2_group};
        constexpr int kVecN = {vec2_n};
        constexpr int kRowsPerBlock = 128 / kGroup;
        long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
        int lane = threadIdx.x & (kGroup - 1);
        bool active = (row < rows) && (lane < kVecN);
        bool second = (blockIdx.y != 0);
        float sum = 0.0f;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (active) {{
            const in0_type* src = x + (second ? {offset1}{lit} : {offset0}{lit}) + ({base_row_off}) + lane * 8;
            {load_stmt}
            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {{
                float val = static_cast<float>(vp[k]);
                sum += val * val;
            }}
        }}
        #pragma unroll
        for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (active) {{
            float inv = rsqrtf(sum / {hidden}.0f + eps);
            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
            const in1_type* gamma = second ? reinterpret_cast<const in1_type*>(gamma1) : gamma0;
            out0_type* y = second ? reinterpret_cast<out0_type*>(y1) : y0;
            uint4 outraw;
            out0_type* op = reinterpret_cast<out0_type*>(&outraw);
            bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            if (g_vec) {{
                uint4 graw = reinterpret_cast<const uint4*>(gamma)[lane];
                const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float normalized = static_cast<float>(vp[k]) * inv;
                    if ({rbw})
                        normalized = static_cast<float>(out0_type(normalized));
                    op[k] = out0_type(normalized * static_cast<float>(gp[k]));
                }}
            }} else {{
                int d = lane * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float normalized = static_cast<float>(vp[k]) * inv;
                    if ({rbw})
                        normalized = static_cast<float>(out0_type(normalized));
                    op[k] = out0_type(normalized * static_cast<float>(gamma[d + k]));
                }}
            }}
            uint4* y8 = reinterpret_cast<uint4*>(y + row * {hidden}LL);
            y8[lane] = outraw;
        }}
    }}
    const long long rows = out0->num / {hidden};
    constexpr int kRowsPerBlock = 128 / {vec2_group};
    rms_norm_dual_subwarp_2b<<<dim3((unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 2), 128>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p, rows, static_cast<float>(data["eps"]));
    CHECK(0 == cudaGetLastError());
    """


_LAST_PACKED_RMS = {}


def _evict_last_packed_rms(base_ptr, entry):
    if _LAST_PACKED_RMS.get(base_ptr) is entry:
        _LAST_PACKED_RMS.pop(base_ptr, None)


def _emit_packed_rms_norm_view(x, base, strides, offset, gamma, epsilon, *,
                               round_before_weight):
    shape = tuple(int(s) for s in x.shape)
    dtype = _jittor_dtype_name(x.dtype)
    base_ptr = int(base.var_ptr)
    base_stamp = (base_ptr, base._saved_storage_version())
    gamma_stamp = (int(gamma.var_ptr), gamma._saved_storage_version())
    eps_val = float(epsilon)
    rbw = bool(round_before_weight)
    prev = _LAST_PACKED_RMS.get(base_ptr)
    if prev is not None:
        (prev_ref, prev_base_stamp, prev_shape, prev_strides, prev_offset,
         prev_gamma_ref, prev_gamma_stamp, prev_dtype, prev_eps, prev_rbw) = prev
        prev_out = prev_ref()
        prev_gamma = prev_gamma_ref()
        if (prev_out is not None
                and prev_gamma is not None
                and prev_base_stamp == base_stamp
                and prev_shape == shape
                and prev_strides == strides
                and prev_offset != offset
                and prev_dtype == dtype
                and prev_eps == eps_val
                and prev_rbw == rbw
                and _jittor_dtype_name(prev_gamma.dtype) == _jittor_dtype_name(gamma.dtype)
                and (int(prev_gamma.var_ptr), prev_gamma._saved_storage_version()) == prev_gamma_stamp
                and jt.core._can_replace_pending_var(prev_out)):
            dual_src = _rms_norm_dual_view_source(
                shape, strides, prev_offset, offset, round_before_weight=rbw)
            y0_new, y1_new = _stop_grad_outputs(jt.code(
                [shape, shape], [x.dtype, x.dtype], [base, prev_gamma, gamma],
                cuda_src=dual_src,
                data={"eps": eps_val, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))
            if jt.core._replace_pending_var(prev_out, y0_new):
                _LAST_PACKED_RMS.pop(base_ptr, None)
                _tag_rms_norm_src(
                    prev_out, base, strides, prev_offset, prev_gamma, eps_val,
                    round_before_weight=rbw)
                return _tag_rms_norm_src(
                    y1_new, base, strides, offset, gamma, eps_val,
                    round_before_weight=rbw)
    source = _rms_norm_view_source(
        shape, strides, offset, round_before_weight=rbw)
    out = _stop_grad_outputs(jt.code(
        shape, x.dtype, [base, gamma], cuda_src=source,
        data={"eps": eps_val, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))
    if len(_LAST_PACKED_RMS) >= 128:
        _LAST_PACKED_RMS.pop(next(iter(_LAST_PACKED_RMS)), None)
    entry = (
        weakref.ref(out), base_stamp, shape, strides, offset,
        weakref.ref(gamma), gamma_stamp, dtype, eps_val, rbw,
    )
    _LAST_PACKED_RMS[base_ptr] = entry
    weakref.finalize(out, _evict_last_packed_rms, base_ptr, entry)
    return _tag_rms_norm_src(
        out, base, strides, offset, gamma, eps_val, round_before_weight=rbw)


def _rms_norm_interleaved_rope_row_offset(shape, strides, offset, use_int32=False):
    return _rms_norm_row_offset_expr(shape, strides, offset, use_int32=use_int32)


@lru_cache(maxsize=128)
def _rms_norm_interleaved_rope_source(shape, x_strides, x_offset, cos_strides, sin_strides,
                                      round_before_weight=False):
    hidden = shape[-1]
    vec2_n, _, vec2_group, _, _ = _vec_launch_params(hidden, 8)
    use_int32 = _rms_norm_view_fits_int32(shape, x_strides, x_offset)
    x_row_off = _rms_norm_interleaved_rope_row_offset(shape, x_strides, x_offset, use_int32=use_int32)
    cos_row_off = _rms_norm_interleaved_rope_row_offset(shape, cos_strides, 0, use_int32=use_int32)
    sin_row_off = _rms_norm_interleaved_rope_row_offset(shape, sin_strides, 0, use_int32=use_int32)
    rbw = 1 if round_before_weight else 0
    load_stmt = _load_half8("src", "raw")
    return f"""
    __global__ __launch_bounds__(128) static void rms_norm_interleaved_rope_subwarp_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            const in2_type* __restrict__ cos_p,
            const in3_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            long long rows,
            float eps) {{
        constexpr int kGroup = {vec2_group};
        constexpr int kVecN = {vec2_n};
        constexpr int kRowsPerBlock = 128 / kGroup;
        long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
        int lane = threadIdx.x & (kGroup - 1);
        bool active = (row < rows) && (lane < kVecN);
        float sum = 0.0f;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (active) {{
            const in0_type* src = x + ({x_row_off}) + lane * 8;
            {load_stmt}
            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {{
                float val = static_cast<float>(vp[k]);
                sum += val * val;
            }}
        }}
        #pragma unroll
        for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (active) {{
            float inv = rsqrtf(sum / {hidden}.0f + eps);
            const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
            float yv[8];
            bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            if (g_vec) {{
                uint4 graw = reinterpret_cast<const uint4*>(gamma)[lane];
                const in1_type* gp = reinterpret_cast<const in1_type*>(&graw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float normalized = static_cast<float>(vp[k]) * inv;
                    if ({rbw})
                        normalized = static_cast<float>(out0_type(normalized));
                    yv[k] = static_cast<float>(out0_type(normalized * static_cast<float>(gp[k])));
                }}
            }} else {{
                int d = lane * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float normalized = static_cast<float>(vp[k]) * inv;
                    if ({rbw})
                        normalized = static_cast<float>(out0_type(normalized));
                    yv[k] = static_cast<float>(out0_type(normalized * static_cast<float>(gamma[d + k])));
                }}
            }}
            const float* cp = reinterpret_cast<const float*>(cos_p) + ({cos_row_off}) + lane * 8;
            const float* sp = reinterpret_cast<const float*>(sin_p) + ({sin_row_off}) + lane * 8;
            {_load_float8("cp", "cv")}
            {_load_float8("sp", "sv")}
            uint4 outraw;
            out0_type* op = reinterpret_cast<out0_type*>(&outraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {{
                float real = yv[2 * p];
                float imag = yv[2 * p + 1];
                op[2 * p]     = out0_type(__fadd_rn(__fmul_rn(real, cv[2 * p]), __fmul_rn(-imag, sv[2 * p])));
                op[2 * p + 1] = out0_type(__fadd_rn(__fmul_rn(imag, cv[2 * p + 1]), __fmul_rn(real, sv[2 * p + 1])));
            }}
            uint4* y8 = reinterpret_cast<uint4*>(y + row * {hidden}LL);
            y8[lane] = outraw;
        }}
    }}
    const long long rows = out0->num / {hidden};
    constexpr int kRowsPerBlock = 128 / {vec2_group};
    rms_norm_interleaved_rope_subwarp_2b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, rows, static_cast<float>(data["eps"]));
    CHECK(0 == cudaGetLastError());
    """


@optional_kernel("nn.rms_norm_interleaved_rope.inference", "cuda")
def _rms_norm_interleaved_rope_cuda(x, cos, sin):
    """Fused subwarp RMSNorm + interleaved RoPE for half/bf16."""
    rms_tag = _lookup_rms_norm_src(x)
    if rms_tag is None:
        return None
    if (_autocast_enabled() or not isinstance(cos, jt.Var) or not isinstance(sin, jt.Var)):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16"):
        return None
    if _jittor_dtype_name(cos.dtype) != "float32" or _jittor_dtype_name(sin.dtype) != "float32":
        return None
    if not cos._storage_is_contiguous() or not sin._storage_is_contiguous():
        return None
    shape = tuple(int(s) for s in x.shape)
    if len(shape) < 2 or any(s <= 0 for s in shape):
        return None
    hidden = shape[-1]
    if hidden > 256 or hidden % 8 != 0:
        return None
    y_stamp, base, x_strides, x_offset, gamma, gamma_stamp, eps_value, base_stamp, rbw = rms_tag
    if ((int(x.var_ptr), x._saved_storage_version()) != y_stamp
            or (int(gamma.var_ptr), gamma._saved_storage_version()) != gamma_stamp
            or (int(base.var_ptr), base._saved_storage_version()) != base_stamp):
        return None
    if _output_requires_grad(base, gamma, cos, sin):
        return None
    if (not gamma._storage_is_contiguous() or tuple(int(s) for s in gamma.shape) != (hidden,)
            or _jittor_dtype_name(gamma.dtype) not in ("bfloat16", "float16", "float32")
            or _jittor_dtype_name(base.dtype) != dtype):
        return None
    if dispatch_context(base, gamma, cos, sin).backend != "cuda":
        return None
    freq_strides = []
    for freqs in (cos, sin):
        if freqs.ndim > len(shape):
            return None
        dims = (1,) * (len(shape) - freqs.ndim) + tuple(int(s) for s in freqs.shape)
        if dims[-1] != hidden or any(a not in (1, b) for a, b in zip(dims, shape)):
            return None
        stride = 1
        fstrides = []
        for dim in reversed(dims):
            fstrides.append(stride if dim != 1 else 0)
            stride *= dim
        freq_strides.append(tuple(reversed(fstrides)))
    source = _rms_norm_interleaved_rope_source(
        shape, x_strides, x_offset, freq_strides[0], freq_strides[1],
        round_before_weight=rbw)
    return _stop_grad_outputs(
        jt.code(shape, x.dtype, [base, gamma, cos, sin], cuda_src=source,
                data={"eps": eps_value, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))


@optional_kernel("nn.rms_norm.view.inference", "cuda", supports=_rms_norm_supported)
def _rms_norm_view_cuda(x, gamma, epsilon):
    """Single-round RMSNorm over short half-precision rows in a strided view."""
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    hidden = int(x.shape[-1])
    dtype = _jittor_dtype_name(x.dtype)
    if (hidden > 256 or hidden % 8 or dtype not in ("bfloat16", "float16")
            or not gamma._storage_is_contiguous()):
        return None
    layout = _resolve_dense_view_layout(x, allow_packed=True)
    if layout is not None:
        base, strides, offset, is_packed = layout
        # Prefer the strided view kernel when reading directly from a PackedLinears
        # buffer or a non-dense-permutation view so the upstream slice copy drops out.
        if is_packed or _physical_row_order(x) is None:
            return _emit_packed_rms_norm_view(
                x, base, strides, offset, gamma, epsilon,
                round_before_weight=False)
    if _physical_row_order(x) is not None:
        return _rms_norm_cuda_code(x, gamma, epsilon, round_before_weight=False)
    return None


def _rms_norm_single_round_supported(x, gamma, epsilon=1e-6, weight_offset=0.0):
    return _valid_weight_offset(weight_offset) and _rms_norm_contract(x, gamma, epsilon) is not None


@optional_kernel("nn.rms_norm.single_round.inference", "cuda",
                 supports=_rms_norm_single_round_supported)
def _rms_norm_single_round_cuda(x, gamma, epsilon=1e-6, weight_offset=0.0):
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if not _valid_weight_offset(weight_offset):
        return None
    offset_value = float(weight_offset)
    if (_is_wide_bfloat16_row(x) and _jittor_dtype_name(gamma.dtype) == "float32"
            and _rms_norm_contract(x, gamma, epsilon) is not None):
        has_off = bool(offset_value)
        source = _warp_rms_norm_source(residual=False, has_weight_offset=has_off)
        code_data = {"eps": float(epsilon)}
        if has_off:
            code_data["weight_offset"] = offset_value
        return _stop_grad_outputs(
            jt.code(x.shape, x.dtype, [x, gamma], cuda_src=source,
                    data=code_data, backend="cuda"))
    hidden = int(x.shape[-1])
    dtype = _jittor_dtype_name(x.dtype)
    if (not offset_value
            and 0 < hidden <= 512 and hidden % 8 == 0 and dtype in ("bfloat16", "float16")
            and gamma._storage_is_contiguous()
            and dispatch_context(x, gamma).backend == "cuda"):
        layout = _resolve_dense_view_layout(x, allow_packed=True)
        if layout is not None:
            base, strides, offset, is_packed = layout
            if is_packed and hidden <= 256:
                return _emit_packed_rms_norm_view(
                    x, base, strides, offset, gamma, epsilon,
                    round_before_weight=False)
            out = _rms_norm_cuda_code(x, gamma, epsilon, round_before_weight=False)
            if out is not None:
                return _tag_rms_norm_src(out, base, strides, offset, gamma, epsilon)
            return None
    return _rms_norm_cuda_code(
        x, gamma, epsilon, round_before_weight=False, weight_offset=offset_value)


def _physical_row_order(x):
    """A dense permutation of the row axes, plus its inverse, if one exists."""
    strides = tuple(x._storage_strides())
    last = len(strides) - 1
    if strides[last] != 1 or any(s <= 0 for s in strides):
        return None
    axes = tuple(sorted(range(last), key=strides.__getitem__, reverse=True)) + (last,)
    if axes == tuple(range(last + 1)):
        return None
    matrix = x._storage_permute(jt.NanoVector(axes))
    if not matrix._storage_is_contiguous():
        return None
    inverse = jt.NanoVector(tuple(axes.index(axis) for axis in range(last + 1)))
    return matrix, inverse


def _rms_norm_cuda_code(x, gamma, epsilon, *, round_before_weight, weight_offset=0.0):
    if not _valid_weight_offset(weight_offset):
        return None
    contract = _rms_norm_contract(x, gamma, epsilon)
    if contract is None:
        return None
    hidden_size, threads, warps, epsilon_value = contract
    offset_value = float(weight_offset)
    has_offset = bool(offset_value)
    layout = None
    if not x._storage_is_contiguous() and dispatch_context(x, gamma).backend == "cuda":
        layout = _physical_row_order(x)
    matrix = x if layout is None else layout[0]
    # The residual/sandwich matcher in py_module_call.cc consumes the
    # _jt_rms_norm_rbw tag on a pending, aligned half-precision CodeOp.
    allow_residual = (not has_offset and jt.flags.no_grad and hidden_size % 8 == 0
                      and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16")
                      and matrix._storage_is_contiguous() and gamma._storage_is_contiguous())
    if not round_before_weight and not allow_residual and not has_offset:
        normalized = _BACKEND_RMS_NORM(matrix, gamma, epsilon_value, False)
        if normalized is not None:
            return normalized if layout is None else normalized._storage_permute(layout[1])
    cuda_src = _rms_norm_source(
        hidden_size, threads, warps, epsilon_value, round_before_weight,
        has_weight_offset=has_offset)
    code_data = {"eps": epsilon_value}
    if has_offset:
        code_data["weight_offset"] = offset_value
    else:
        code_data["_jt_rms_norm_rbw"] = 1.0 if round_before_weight else 0.0
    normalized = _stop_grad_outputs(
        jt.code(matrix.shape, matrix.dtype, [matrix, gamma], cuda_src=cuda_src,
                data=code_data))
    return normalized if layout is None else normalized._storage_permute(layout[1])


def _rms_norm_weightless_contract(x, epsilon):
    if not isinstance(x, jt.Var):
        return None
    if _output_requires_grad(x):
        return None
    try:
        if not _autocast_allows_fast_path(x):
            return None
        x_shape = tuple(int(size) for size in x.shape)
        epsilon_value = float(epsilon)
    except Exception:
        return None
    if not x_shape or any(size <= 0 for size in x_shape):
        return None
    hidden_size = x_shape[-1]
    if hidden_size > 16384:
        return None
    if _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    if not math.isfinite(epsilon_value) or epsilon_value <= 0:
        return None
    threads = 32
    while threads < min(hidden_size, 1024):
        threads *= 2
    return hidden_size, threads, threads // 32, epsilon_value


_RMS_NORM_WEIGHTLESS_SOURCE = r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __global__ __launch_bounds__(128) static void rms_norm_wl_subwarp_2b(
            const in0_type* __restrict__ x, out0_type* __restrict__ y,
            long long rows, float eps) {
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0) {
            constexpr int kGroup = %(vec2_group)d;
            constexpr int kVecN = %(vec2_n)d;
            constexpr int kRowsPerBlock = 128 / kGroup;
            long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
            int lane = threadIdx.x & (kGroup - 1);
            bool active = (row < rows) && (lane < kVecN);
            float sum = 0.0f;
            uint4 raw = make_uint4(0, 0, 0, 0);
            if (active) {
                const uint4* x8 = reinterpret_cast<const uint4*>(x + row * %(hidden_size)dLL);
                raw = x8[lane];
                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float val = static_cast<float>(vp[k]);
                    sum += val * val;
                }
            }
            #pragma unroll
            for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            if (active) {
                float inv = rsqrtf(sum / %(hidden_size)d.0f + eps);
                const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                uint4 outraw;
                out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    op[k] = out0_type(static_cast<float>(vp[k]) * inv);
                reinterpret_cast<uint4*>(y + row * %(hidden_size)dLL)[lane] = outraw;
            }
        }
    }
    __global__ __launch_bounds__(%(vec2_threads)d) static void rms_norm_wl_vec2b(
            const in0_type* __restrict__ x, out0_type* __restrict__ y, float eps) {
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0) {
            constexpr int kVecN = %(vec2_n)d;
            constexpr int kThreads = %(vec2_threads)d;
            constexpr int kWarps = %(vec2_warps)d;
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row_offset = (long long)blockIdx.x * %(hidden_size)dLL;
            int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            __shared__ float warp_buf[kWarps];
            __shared__ float inverse_rms;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + row_offset);
            uint4* y8 = reinterpret_cast<uint4*>(y + row_offset);
            uint4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        uint4 raw = x8[v];
                        cache[i] = raw;
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { float val = static_cast<float>(vp[k]); sum += val * val; }
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    uint4 raw = x8[v];
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { float val = static_cast<float>(vp[k]); sum += val * val; }
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&cache[i]);
                        uint4 outraw;
                        out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) op[k] = out0_type(static_cast<float>(vp[k]) * inv);
                        y8[v] = outraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    uint4 raw = x8[v], outraw;
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) op[k] = out0_type(static_cast<float>(vp[k]) * inv);
                    y8[v] = outraw;
                }
            }
        }
    }
    __global__ __launch_bounds__(128) static void rms_norm_wl_subwarp_4b(
            const in0_type* __restrict__ x, out0_type* __restrict__ y,
            long long rows, float eps) {
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0) {
            constexpr int kGroup = %(vec4_group)d;
            constexpr int kVecN = %(vec4_n)d;
            constexpr int kRowsPerBlock = 128 / kGroup;
            long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
            int lane = threadIdx.x & (kGroup - 1);
            bool active = (row < rows) && (lane < kVecN);
            float sum = 0.0f;
            float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                val = reinterpret_cast<const float4*>(x + row * %(hidden_size)dLL)[lane];
                sum = val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
            }
            #pragma unroll
            for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            if (active) {
                float inv = rsqrtf(sum / %(hidden_size)d.0f + eps);
                reinterpret_cast<float4*>(y + row * %(hidden_size)dLL)[lane] =
                    make_float4(val.x * inv, val.y * inv, val.z * inv, val.w * inv);
            }
        }
    }
    __global__ __launch_bounds__(%(vec4_threads)d) static void rms_norm_wl_vec4b(
            const in0_type* __restrict__ x, out0_type* __restrict__ y, float eps) {
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0) {
            constexpr int kVecN = %(vec4_n)d;
            constexpr int kThreads = %(vec4_threads)d;
            constexpr int kWarps = %(vec4_warps)d;
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row_offset = (long long)blockIdx.x * %(hidden_size)dLL;
            int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            __shared__ float warp_buf[kWarps];
            __shared__ float inverse_rms;
            const float4* x4 = reinterpret_cast<const float4*>(x + row_offset);
            float4* y4 = reinterpret_cast<float4*>(y + row_offset);
            float4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        float4 r = x4[v];
                        cache[i] = r;
                        sum += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    float4 r = x4[v];
                    sum += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < kWarps ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * kThreads;
                    if (v < kVecN) {
                        float4 r = cache[i];
                        y4[v] = make_float4(r.x * inv, r.y * inv, r.z * inv, r.w * inv);
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += kThreads) {
                    float4 r = x4[v];
                    y4[v] = make_float4(r.x * inv, r.y * inv, r.z * inv, r.w * inv);
                }
            }
        }
    }
    __global__ __launch_bounds__(%(launch_threads)d) static void rms_norm_wl_scalar(
            const in0_type* __restrict__ x, out0_type* __restrict__ y, float eps) {
        long long row_offset = (long long)blockIdx.x * %(hidden_size)dLL;
        int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        __shared__ float warp_buf[%(launch_warps)d];
        __shared__ float inverse_rms;
        float sum = 0.0f;
        for (int d = tid; d < %(hidden_size)d; d += %(launch_threads)d) {
            float val = static_cast<float>(x[row_offset + d]);
            sum += val * val;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
        }
        __syncthreads();
        float inv = inverse_rms;
        for (int d = tid; d < %(hidden_size)d; d += %(launch_threads)d)
            y[row_offset + d] = out0_type(static_cast<float>(x[row_offset + d]) * inv);
    }
    long long rows = in0->num / %(hidden_size)d;
    float eps = static_cast<float>(data["eps"]);
    bool aligned16 = ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0);
    if (rows > 0) {
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && %(vec2_n)d > 0 && aligned16) {
            if (%(vec2_subwarp)d) {
                constexpr int kRowsPerBlock = 128 / %(vec2_group)d;
                long long blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
                rms_norm_wl_subwarp_2b<<<(unsigned)blocks, 128>>>(in0_p, out0_p, rows, eps);
            } else {
                rms_norm_wl_vec2b<<<(unsigned)rows, %(vec2_threads)d>>>(in0_p, out0_p, eps);
            }
        } else if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && %(vec4_n)d > 0 && aligned16) {
            if (%(vec4_subwarp)d) {
                constexpr int kRowsPerBlock = 128 / %(vec4_group)d;
                long long blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
                rms_norm_wl_subwarp_4b<<<(unsigned)blocks, 128>>>(in0_p, out0_p, rows, eps);
            } else {
                rms_norm_wl_vec4b<<<(unsigned)rows, %(vec4_threads)d>>>(in0_p, out0_p, eps);
            }
        } else {
            rms_norm_wl_scalar<<<(unsigned)rows, %(launch_threads)d>>>(in0_p, out0_p, eps);
        }
    }
    CHECK(0 == cudaGetLastError());
"""


def _rms_norm_weightless_supported(x, epsilon=1e-6):
    return _rms_norm_weightless_contract(x, epsilon) is not None


@lru_cache(maxsize=128)
def _rms_norm_weightless_view_source(shape, strides, offset):
    """Strided/packed-slice weightless RMSNorm for BF16/FP16 (D <= 512, D % 8 == 0)."""
    hidden = shape[-1]
    vec_n = hidden // 8
    if vec_n <= 32:
        group = 1
        while group < vec_n:
            group <<= 1
        iters = 1
    else:
        group = 32
        iters = (vec_n + 31) // 32
    rows_per_block = 128 // group
    use_int32 = _rms_norm_view_fits_int32(shape, strides, offset)
    row_off = _rms_norm_row_offset_expr(shape, strides, offset, use_int32=use_int32)
    load_stmt = _load_half8("src", "raw[i]")
    return f"""
    __global__ __launch_bounds__(128) static void rms_norm_wl_view_2b(
            const in0_type* __restrict__ x, out0_type* __restrict__ y,
            long long rows, float eps) {{
        constexpr int kGroup = {group};
        constexpr int kVecN = {vec_n};
        constexpr int kIters = {iters};
        constexpr int kRowsPerBlock = {rows_per_block};
        long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
        int lane = threadIdx.x & (kGroup - 1);
        float sum = 0.0f;
        uint4 raw[kIters];
        if (row < rows) {{
            const in0_type* base_row = x + ({row_off});
            #pragma unroll
            for (int i = 0; i < kIters; ++i) {{
                int v = lane + i * kGroup;
                if (v < kVecN) {{
                    const in0_type* src = base_row + v * 8;
                    {load_stmt}
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw[i]);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {{
                        float val = static_cast<float>(vp[k]);
                        sum += val * val;
                    }}
                }}
            }}
        }}
        #pragma unroll
        for (int off = kGroup >> 1; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (row < rows) {{
            float inv = rsqrtf(sum / {hidden}.0f + eps);
            uint4* y8 = reinterpret_cast<uint4*>(y + row * {hidden}LL);
            #pragma unroll
            for (int i = 0; i < kIters; ++i) {{
                int v = lane + i * kGroup;
                if (v < kVecN) {{
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw[i]);
                    uint4 outraw;
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k)
                        op[k] = out0_type(static_cast<float>(vp[k]) * inv);
                    y8[v] = outraw;
                }}
            }}
        }}
    }}
    const long long rows = out0->num / {hidden};
    constexpr int kRowsPerBlock = {rows_per_block};
    if (rows > 0) {{
        rms_norm_wl_view_2b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
            in0_p, out0_p, rows, static_cast<float>(data["eps"]));
    }}
    CHECK(0 == cudaGetLastError());
    """


_LAST_PACKED_WL_RMS = {}


def _evict_last_packed_wl_rms(base_ptr, entry):
    if _LAST_PACKED_WL_RMS.get(base_ptr) is entry:
        _LAST_PACKED_WL_RMS.pop(base_ptr, None)


@optional_kernel("nn.rms_norm.weightless.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_rms_norm_weightless_supported)
def _rms_norm_weightless_cuda(x, epsilon=1e-6):
    """Inference-only weightless fused CUDA RMSNorm."""
    contract = _rms_norm_weightless_contract(x, epsilon)
    if contract is None:
        return None
    hidden_size, threads, warps, epsilon_value = contract
    dtype = _jittor_dtype_name(x.dtype)
    if (0 < hidden_size <= 512 and hidden_size % 8 == 0
            and dtype in ("bfloat16", "float16")
            and dispatch_context(x).backend == "cuda"):
        layout = _resolve_dense_view_layout(x, allow_packed=True)
        if layout is not None:
            base, strides, offset, is_packed = layout
            if is_packed or not x._storage_is_contiguous():
                shape = tuple(int(s) for s in x.shape)
                cuda_src = _rms_norm_weightless_view_source(shape, strides, offset)
                out = _stop_grad_outputs(
                    jt.code(shape, x.dtype, [base], cuda_src=cuda_src,
                            data={"eps": epsilon_value}))
                if is_packed and hidden_size % 16 == 0:
                    base_ptr = int(base.var_ptr)
                    base_stamp = (base_ptr, base._saved_storage_version())
                    if len(_LAST_PACKED_WL_RMS) >= 128:
                        _LAST_PACKED_WL_RMS.pop(next(iter(_LAST_PACKED_WL_RMS)), None)
                    entry = (
                        weakref.ref(out), base_stamp, shape, strides, offset,
                        dtype, float(epsilon_value),
                    )
                    _LAST_PACKED_WL_RMS[base_ptr] = entry
                    weakref.finalize(out, _evict_last_packed_wl_rms, base_ptr, entry)
                return out
    # Weightless has a direct launcher but no lazy FastRmsNormOp constructor.
    out = _BACKEND_RMS_NORM(x, None, epsilon_value, False)
    if out is not None:
        return out
    cuda_src = _format_rms_norm_source(
        _RMS_NORM_WEIGHTLESS_SOURCE, hidden_size, threads, warps, False,
    )
    return _stop_grad_outputs(
        jt.code(x.shape, x.dtype, [x], cuda_src=cuda_src, data={"eps": epsilon_value})
    )


def _add_rms_norm_supported(x, residual, gamma, epsilon=1e-6, weight_offset=0.0):
    return (
        _valid_weight_offset(weight_offset)
        and _rms_norm_contract(x, gamma, epsilon, residual=residual) is not None
    )


@optional_kernel("nn.add_rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_add_rms_norm_supported)
def _fused_add_rms_norm_cuda(x, residual, gamma, epsilon=1e-6, weight_offset=0.0):
    """Inference-only fused residual add and CUDA RMSNorm."""
    return _fused_add_rms_norm_cuda_code(
        x, residual, gamma, epsilon, round_before_weight=True,
        weight_offset=float(weight_offset))


@optional_kernel("nn.add_rms_norm.single_round.inference", "cuda",
                 supports=_add_rms_norm_supported)
def _fused_add_rms_norm_single_round_cuda(x, residual, gamma, epsilon=1e-6, weight_offset=0.0):
    return _fused_add_rms_norm_cuda_code(
        x, residual, gamma, epsilon, round_before_weight=False,
        weight_offset=float(weight_offset))


def _fp32_residual_supported(x, residual, gamma, epsilon=1e-6, weight_offset=0.0):
    return _add_rms_norm_supported(x, residual, gamma, epsilon, weight_offset)


@optional_kernel("nn.add_rms_norm.fp32_residual.inference", "cuda",
                 supports=_fp32_residual_supported)
def _fused_add_rms_norm_fp32_residual_cuda(x, residual, gamma, epsilon=1e-6, weight_offset=0.0):
    if not _valid_weight_offset(weight_offset):
        return None
    offset_value = float(weight_offset)
    if (_is_wide_bfloat16_row(x)
            and _rms_norm_contract(x, gamma, epsilon, residual=residual) is not None):
        has_off = bool(offset_value)
        source = _warp_rms_norm_source(residual=True, has_weight_offset=has_off)
        code_data = {"eps": float(epsilon)}
        if has_off:
            code_data["weight_offset"] = offset_value
        return _stop_grad_outputs(jt.code(
            [x.shape, x.shape], [x.dtype, x.dtype], [x, residual, gamma],
            cuda_src=source, data=code_data, backend="cuda"))
    return _fused_add_rms_norm_cuda_code(
        x, residual, gamma, epsilon, round_before_weight=False,
        fp32_residual=True, weight_offset=offset_value)


def _fused_add_rms_norm_cuda_code(x, residual, gamma, epsilon, *,
                                  round_before_weight, fp32_residual=False, weight_offset=0.0):
    if not _valid_weight_offset(weight_offset):
        return None
    contract = _rms_norm_contract(x, gamma, epsilon, residual=residual)
    if contract is None:
        return None
    hidden_size, threads, warps, epsilon_value = contract
    x_dtype = _jittor_dtype_name(x.dtype)
    offset_value = float(weight_offset)
    cuda_src = _add_rms_norm_source(
        hidden_size, threads, x_dtype, round_before_weight, fp32_residual, offset_value)
    code_data = {"eps": epsilon_value}
    if offset_value:
        code_data["weight_offset"] = offset_value
    return _stop_grad_outputs(jt.code(
        [x.shape, x.shape], [x.dtype, x.dtype], [x, residual, gamma],
        cuda_src=cuda_src,
        data=code_data,
    ))


def _add_rms_norm_source(hidden_size, threads, x_dtype, round_before_weight=True,
                         fp32_residual=False, weight_offset=0.0, has_residual_scale=False):
    vec2_n = (hidden_size // 8) if (not fp32_residual and x_dtype in ("float16", "bfloat16") and hidden_size % 8 == 0) else 0
    if vec2_n > 0:
        launch_threads = ((min(vec2_n, 256) + 31) // 32) * 32
    elif x_dtype == "float32" and hidden_size % 4 == 0:
        vec_n = hidden_size // 4
        launch_threads = ((min(vec_n, 256) + 31) // 32) * 32
    else:
        launch_threads = min(threads, 256 if (fp32_residual or hidden_size <= 1024) else 512)
    launch_warps = launch_threads // 32
    scale_param = ", const in3_type* __restrict__ res_scale" if has_residual_scale else ""
    scale_arg = ", in3_p" if has_residual_scale else ""
    scale_load = "float rscale = static_cast<float>(res_scale[0]);" if has_residual_scale else ""
    scale_apply_2b = "tv = out1_type(static_cast<float>(tv) * rscale);" if has_residual_scale else ""
    scale_apply_scalar = "value = static_cast<float>(out1_type(value * rscale));" if has_residual_scale else ""
    has_off = int(bool(weight_offset))
    weight_offset_init = (
        'const float w_off = static_cast<float>(data["weight_offset"]);'
        if has_off else "constexpr float w_off = 0.0f;"
    )
    return cached_source(r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __device__ __forceinline__ float4 jt_add_rms_inf_ldcs_f4(const float4* p) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(p);
    #else
        return *p;
    #endif
    }
    __device__ __forceinline__ uint4 jt_add_rms_inf_ldcs_u4(const uint4* p) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(p);
    #else
        return *p;
    #endif
    }
    __global__ __launch_bounds__(%(launch_threads)d) static void fused_add_rms_norm(
            const in0_type* __restrict__ x, const in1_type* __restrict__ residual,
            const in2_type* __restrict__ gamma, out0_type* __restrict__ y,
            out1_type* __restrict__ residual_out, float eps, float w_off%(scale_param)s) {
        %(scale_load)s
        long long row = blockIdx.x;
        long long row_offset = row * %(hidden_size)dLL;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(launch_warps)d];
        __shared__ float inverse_rms;
        if (!%(has_residual_scale)d && sizeof(in0_type) == 4 && sizeof(in1_type) == 4
                && sizeof(out0_type) == 4 && sizeof(out1_type) == 4
                && (%(hidden_size)d %% 4 == 0)
                && ((((size_t)x | (size_t)residual | (size_t)y | (size_t)residual_out) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 4;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 4;
            const float4* x4 = reinterpret_cast<const float4*>(x + row_offset);
            const float4* r4 = reinterpret_cast<const float4*>(residual + row_offset);
            float4* y4 = reinterpret_cast<float4*>(y + row_offset);
            float4* t4 = reinterpret_cast<float4*>(residual_out + row_offset);
            float4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        float4 xv = jt_add_rms_inf_ldcs_f4(x4 + v);
                        float4 rv = jt_add_rms_inf_ldcs_f4(r4 + v);
                        float4 tv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
                        t4[v] = tv;
                        cache[i] = tv;
                        sum += tv.x * tv.x + tv.y * tv.y + tv.z * tv.z + tv.w * tv.w;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    float4 xv = jt_add_rms_inf_ldcs_f4(x4 + v);
                    float4 rv = jt_add_rms_inf_ldcs_f4(r4 + v);
                    float4 tv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
                    t4[v] = tv;
                    sum += tv.x * tv.x + tv.y * tv.y + tv.z * tv.z + tv.w * tv.w;
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in2_type) == 4) && ((((size_t)gamma) & 15u) == 0);
            const float4* g4 = g_vec ? reinterpret_cast<const float4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        float4 tv = cache[i];
                        float4 gv;
                        if (g_vec) {
                            gv = g4[v];
                        } else {
                            int d = v * 4;
                            gv = make_float4(
                                static_cast<float>(gamma[d]),
                                static_cast<float>(gamma[d + 1]),
                                static_cast<float>(gamma[d + 2]),
                                static_cast<float>(gamma[d + 3]));
                        }
                        if (%(has_weight_offset)d) {
                            gv.x += w_off;
                            gv.y += w_off;
                            gv.z += w_off;
                            gv.w += w_off;
                        }
                        float4 outv;
                        outv.x = (tv.x * inv) * gv.x;
                        outv.y = (tv.y * inv) * gv.y;
                        outv.z = (tv.z * inv) * gv.z;
                        outv.w = (tv.w * inv) * gv.w;
                        y4[v] = outv;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    float4 tv = t4[v];
                    float4 gv;
                    if (g_vec) {
                        gv = g4[v];
                    } else {
                        int d = v * 4;
                        gv = make_float4(
                            static_cast<float>(gamma[d]),
                            static_cast<float>(gamma[d + 1]),
                            static_cast<float>(gamma[d + 2]),
                            static_cast<float>(gamma[d + 3]));
                    }
                    if (%(has_weight_offset)d) {
                        gv.x += w_off;
                        gv.y += w_off;
                        gv.z += w_off;
                        gv.w += w_off;
                    }
                    float4 outv;
                    outv.x = (tv.x * inv) * gv.x;
                    outv.y = (tv.y * inv) * gv.y;
                    outv.z = (tv.z * inv) * gv.z;
                    outv.w = (tv.w * inv) * gv.w;
                    y4[v] = outv;
                }
            }
            return;
        }
        if (!%(fp32_residual)d && sizeof(in0_type) == 2 && sizeof(in1_type) == 2
                && sizeof(out0_type) == 2 && sizeof(out1_type) == 2
                && (%(hidden_size)d %% 8 == 0)
                && ((((size_t)x | (size_t)residual | (size_t)y | (size_t)residual_out) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 8;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 2;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + row_offset);
            const uint4* r8 = reinterpret_cast<const uint4*>(residual + row_offset);
            uint4* y8 = reinterpret_cast<uint4*>(y + row_offset);
            uint4* t8 = reinterpret_cast<uint4*>(residual_out + row_offset);
            uint4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 xraw = jt_add_rms_inf_ldcs_u4(x8 + v);
                        uint4 rraw = jt_add_rms_inf_ldcs_u4(r8 + v);
                        uint4 traw;
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                        const in1_type* rp = reinterpret_cast<const in1_type*>(&rraw);
                        out1_type* tp = reinterpret_cast<out1_type*>(&traw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            out1_type tv = out1_type(static_cast<float>(xp[k]) + static_cast<float>(rp[k]));
                            %(scale_apply_2b)s
                            tp[k] = tv;
                            float val = static_cast<float>(tv);
                            sum += val * val;
                        }
                        t8[v] = traw;
                        cache[i] = traw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 xraw = jt_add_rms_inf_ldcs_u4(x8 + v);
                    uint4 rraw = jt_add_rms_inf_ldcs_u4(r8 + v);
                    uint4 traw;
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                    const in1_type* rp = reinterpret_cast<const in1_type*>(&rraw);
                    out1_type* tp = reinterpret_cast<out1_type*>(&traw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        out1_type tv = out1_type(static_cast<float>(xp[k]) + static_cast<float>(rp[k]));
                        %(scale_apply_2b)s
                        tp[k] = tv;
                        float val = static_cast<float>(tv);
                        sum += val * val;
                    }
                    t8[v] = traw;
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0)
                    inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inverse_rms;
            bool g_vec = (sizeof(in2_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            const uint4* g8 = g_vec ? reinterpret_cast<const uint4*>(gamma) : nullptr;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 traw = cache[i];
                        const out1_type* tp = reinterpret_cast<const out1_type*>(&traw);
                        uint4 outraw;
                        out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                        if (g_vec) {
                            uint4 graw = g8[v];
                            const in2_type* gp = reinterpret_cast<const in2_type*>(&graw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(tp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gp[k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        } else {
                            int d = v * 8;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float normalized = static_cast<float>(tp[k]) * inv;
                                if (%(round_before_weight)d)
                                    normalized = static_cast<float>(out0_type(normalized));
                                float scale = static_cast<float>(gamma[d + k]);
                                if (%(has_weight_offset)d) scale += w_off;
                                op[k] = out0_type(normalized * scale);
                            }
                        }
                        y8[v] = outraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 traw = t8[v];
                    const out1_type* tp = reinterpret_cast<const out1_type*>(&traw);
                    uint4 outraw;
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    int d = v * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float normalized = static_cast<float>(tp[k]) * inv;
                        if (%(round_before_weight)d)
                            normalized = static_cast<float>(out0_type(normalized));
                        float scale = static_cast<float>(gamma[d + k]);
                        if (%(has_weight_offset)d) scale += w_off;
                        op[k] = out0_type(normalized * scale);
                    }
                    y8[v] = outraw;
                }
            }
            return;
        }
        constexpr int kPer = (%(hidden_size)d + %(launch_threads)d - 1) / %(launch_threads)d;
        constexpr bool kCache = kPer <= 16;
        float cache[kCache ? kPer : 1];
        float sum = 0.0f;
        if (kCache) {
            #pragma unroll
            for (int i = 0; i < kPer; ++i) {
                int dim = tid + i * %(launch_threads)d;
                if (dim < %(hidden_size)d) {
                    long long index = row_offset + dim;
                    float value = static_cast<float>(x[index]) + static_cast<float>(residual[index]);
                    if (!%(fp32_residual)d) value = static_cast<float>(out1_type(value));
                    %(scale_apply_scalar)s
                    residual_out[index] = out1_type(value);
                    cache[i] = value;
                    sum += value * value;
                }
            }
        } else {
            for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
                long long index = row_offset + dim;
                float value = static_cast<float>(x[index]) + static_cast<float>(residual[index]);
                if (!%(fp32_residual)d) value = static_cast<float>(out1_type(value));
                %(scale_apply_scalar)s
                residual_out[index] = out1_type(value);
                sum += value * value;
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0)
                inverse_rms = rsqrtf(total / %(hidden_size)d.0f + eps);
        }
        __syncthreads();
        float inv = inverse_rms;
        if (kCache) {
            #pragma unroll
            for (int i = 0; i < kPer; ++i) {
                int dim = tid + i * %(launch_threads)d;
                if (dim < %(hidden_size)d) {
                    float normalized = cache[i] * inv;
                    if (%(round_before_weight)d)
                        normalized = static_cast<float>(out0_type(normalized));
                    float scale = static_cast<float>(gamma[dim]);
                    if (%(has_weight_offset)d) scale += w_off;
                    y[row_offset + dim] = out0_type(normalized * scale);
                }
            }
        } else {
            for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
                long long index = row_offset + dim;
                float value = %(fp32_residual)d
                    ? (static_cast<float>(x[index]) + static_cast<float>(residual[index]))
                    : static_cast<float>(residual_out[index]);
                float normalized = value * inv;
                if (%(round_before_weight)d)
                    normalized = static_cast<float>(out0_type(normalized));
                float scale = static_cast<float>(gamma[dim]);
                if (%(has_weight_offset)d) scale += w_off;
                y[index] = out0_type(normalized * scale);
            }
        }
    }
    float eps = static_cast<float>(data["eps"]);
    %(weight_offset_init)s
    long long rows = in0->num / %(hidden_size)d;
    fused_add_rms_norm<<<(unsigned)rows, %(launch_threads)d>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p, eps, w_off%(scale_arg)s);
    CHECK(0 == cudaGetLastError());
    """, {
        "hidden_size": hidden_size,
        "launch_threads": launch_threads,
        "launch_warps": launch_warps,
        "vec2_n": vec2_n,
        "round_before_weight": int(round_before_weight),
        "fp32_residual": int(fp32_residual),
        "has_weight_offset": has_off,
        "weight_offset_init": weight_offset_init,
        "has_residual_scale": int(bool(has_residual_scale)),
        "scale_param": scale_param,
        "scale_arg": scale_arg,
        "scale_load": scale_load,
        "scale_apply_2b": scale_apply_2b,
        "scale_apply_scalar": scale_apply_scalar,
    })


def _sandwich_rms_norm_source(hidden_size, x_dtype, post_round_before_weight=False,
                              pre_round_before_weight=False, has_residual_scale=False):
    """Single-pass fused sandwich RMSNorm:
        updated_residual = (residual + rms_norm(raw_x, w_post, eps_post)) [* res_scale]
        pre_normed       = rms_norm(updated_residual, w_pre, eps_pre)
    """
    vec2_n = (hidden_size // 8) if (x_dtype in ("float16", "bfloat16") and hidden_size % 8 == 0) else 0
    launch_threads = ((min(vec2_n, 256) + 31) // 32) * 32 if vec2_n > 0 else 256
    launch_warps = launch_threads // 32
    scale_param = ", const in4_type* __restrict__ res_scale" if has_residual_scale else ""
    scale_arg = ", in4_p" if has_residual_scale else ""
    scale_load = "float rscale = static_cast<float>(res_scale[0]);" if has_residual_scale else ""
    scale_apply_2b = "tv = out1_type(static_cast<float>(tv) * rscale);" if has_residual_scale else ""
    scale_apply_scalar = "value = static_cast<float>(out1_type(value * rscale));" if has_residual_scale else ""
    return cached_source(r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __device__ __forceinline__ uint4 jt_sand_ldcs_u4(const uint4* p) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(p);
    #else
        return *p;
    #endif
    }
    __global__ __launch_bounds__(%(launch_threads)d) static void fused_sandwich_rms_norm(
            const in0_type* __restrict__ raw_x, const in1_type* __restrict__ w_post,
            const in2_type* __restrict__ residual, const in3_type* __restrict__ w_pre,
            out0_type* __restrict__ y, out1_type* __restrict__ residual_out,
            float eps_post, float eps_pre%(scale_param)s) {
        %(scale_load)s
        long long row = blockIdx.x;
        long long row_offset = row * %(hidden_size)dLL;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(launch_warps)d];
        __shared__ float inv_shared;
        if (sizeof(in0_type) == 2 && sizeof(in1_type) == 2 && sizeof(in2_type) == 2
                && sizeof(in3_type) == 2 && sizeof(out0_type) == 2 && sizeof(out1_type) == 2
                && (%(hidden_size)d %% 8 == 0)
                && ((((size_t)raw_x | (size_t)w_post | (size_t)residual | (size_t)w_pre
                      | (size_t)y | (size_t)residual_out) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 8;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 2;
            const uint4* x8 = reinterpret_cast<const uint4*>(raw_x + row_offset);
            const uint4* wp8 = reinterpret_cast<const uint4*>(w_post);
            const uint4* r8 = reinterpret_cast<const uint4*>(residual + row_offset);
            const uint4* g8 = reinterpret_cast<const uint4*>(w_pre);
            uint4* y8 = reinterpret_cast<uint4*>(y + row_offset);
            uint4* t8 = reinterpret_cast<uint4*>(residual_out + row_offset);
            uint4 cache[kVecCache ? kVecPer : 1];
            float sum1 = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 xraw = jt_sand_ldcs_u4(x8 + v);
                        cache[i] = xraw;
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float val = static_cast<float>(xp[k]);
                            sum1 += val * val;
                        }
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 xraw = jt_sand_ldcs_u4(x8 + v);
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float val = static_cast<float>(xp[k]);
                        sum1 += val * val;
                    }
                }
            }
            sum1 = warp_sum(sum1);
            if (lane == 0) warp_buf[warp] = sum1;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps_post);
            }
            __syncthreads();
            float inv1 = inv_shared;
            float sum2 = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 xraw = cache[i];
                        uint4 wpraw = wp8[v];
                        uint4 rraw = jt_sand_ldcs_u4(r8 + v);
                        uint4 traw;
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                        const in1_type* wpp = reinterpret_cast<const in1_type*>(&wpraw);
                        const in2_type* rp = reinterpret_cast<const in2_type*>(&rraw);
                        out1_type* tp = reinterpret_cast<out1_type*>(&traw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float pn = static_cast<float>(xp[k]) * inv1;
                            if (%(post_rbw)d) pn = static_cast<float>(out1_type(pn));
                            out1_type pv = out1_type(pn * static_cast<float>(wpp[k]));
                            out1_type tv = out1_type(static_cast<float>(rp[k]) + static_cast<float>(pv));
                            %(scale_apply_2b)s
                            tp[k] = tv;
                            float val = static_cast<float>(tv);
                            sum2 += val * val;
                        }
                        t8[v] = traw;
                        cache[i] = traw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 xraw = x8[v];
                    uint4 wpraw = wp8[v];
                    uint4 rraw = jt_sand_ldcs_u4(r8 + v);
                    uint4 traw;
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                    const in1_type* wpp = reinterpret_cast<const in1_type*>(&wpraw);
                    const in2_type* rp = reinterpret_cast<const in2_type*>(&rraw);
                    out1_type* tp = reinterpret_cast<out1_type*>(&traw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float pn = static_cast<float>(xp[k]) * inv1;
                        if (%(post_rbw)d) pn = static_cast<float>(out1_type(pn));
                        out1_type pv = out1_type(pn * static_cast<float>(wpp[k]));
                        out1_type tv = out1_type(static_cast<float>(rp[k]) + static_cast<float>(pv));
                        %(scale_apply_2b)s
                        tp[k] = tv;
                        float val = static_cast<float>(tv);
                        sum2 += val * val;
                    }
                    t8[v] = traw;
                }
            }
            sum2 = warp_sum(sum2);
            if (lane == 0) warp_buf[warp] = sum2;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps_pre);
            }
            __syncthreads();
            float inv2 = inv_shared;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 traw = cache[i];
                        uint4 graw = g8[v];
                        uint4 outraw;
                        const out1_type* tp = reinterpret_cast<const out1_type*>(&traw);
                        const in3_type* gp = reinterpret_cast<const in3_type*>(&graw);
                        out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float normalized = static_cast<float>(tp[k]) * inv2;
                            if (%(pre_rbw)d) normalized = static_cast<float>(out0_type(normalized));
                            op[k] = out0_type(normalized * static_cast<float>(gp[k]));
                        }
                        y8[v] = outraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 traw = t8[v];
                    uint4 graw = g8[v];
                    uint4 outraw;
                    const out1_type* tp = reinterpret_cast<const out1_type*>(&traw);
                    const in3_type* gp = reinterpret_cast<const in3_type*>(&graw);
                    out0_type* op = reinterpret_cast<out0_type*>(&outraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float normalized = static_cast<float>(tp[k]) * inv2;
                        if (%(pre_rbw)d) normalized = static_cast<float>(out0_type(normalized));
                        op[k] = out0_type(normalized * static_cast<float>(gp[k]));
                    }
                    y8[v] = outraw;
                }
            }
            return;
        }
        float sum1 = 0.0f;
        for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
            float val = static_cast<float>(raw_x[row_offset + dim]);
            sum1 += val * val;
        }
        sum1 = warp_sum(sum1);
        if (lane == 0) warp_buf[warp] = sum1;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps_post);
        }
        __syncthreads();
        float inv1 = inv_shared;
        float sum2 = 0.0f;
        for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
            long long idx = row_offset + dim;
            float pn = static_cast<float>(raw_x[idx]) * inv1;
            if (%(post_rbw)d) pn = static_cast<float>(out1_type(pn));
            out1_type pv = out1_type(pn * static_cast<float>(w_post[dim]));
            float value = static_cast<float>(out1_type(static_cast<float>(residual[idx]) + static_cast<float>(pv)));
            %(scale_apply_scalar)s
            residual_out[idx] = out1_type(value);
            sum2 += value * value;
        }
        sum2 = warp_sum(sum2);
        if (lane == 0) warp_buf[warp] = sum2;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps_pre);
        }
        __syncthreads();
        float inv2 = inv_shared;
        for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
            long long idx = row_offset + dim;
            float normalized = static_cast<float>(residual_out[idx]) * inv2;
            if (%(pre_rbw)d) normalized = static_cast<float>(out0_type(normalized));
            y[idx] = out0_type(normalized * static_cast<float>(w_pre[dim]));
        }
    }
    float eps_post = static_cast<float>(data["eps_post"]);
    float eps_pre = static_cast<float>(data["eps_pre"]);
    long long rows = in0->num / %(hidden_size)d;
    fused_sandwich_rms_norm<<<(unsigned)rows, %(launch_threads)d>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, out1_p, eps_post, eps_pre%(scale_arg)s);
    CHECK(0 == cudaGetLastError());
    """, {
        "hidden_size": hidden_size,
        "launch_threads": launch_threads,
        "launch_warps": launch_warps,
        "post_rbw": int(post_round_before_weight),
        "pre_rbw": int(pre_round_before_weight),
        "scale_param": scale_param,
        "scale_arg": scale_arg,
        "scale_load": scale_load,
        "scale_apply_2b": scale_apply_2b,
        "scale_apply_scalar": scale_apply_scalar,
    })


def _rms_norm_add_source(hidden_size, x_dtype, round_before_weight=False):
    """Single-pass fused post-norm residual add:
        out = residual + rms_norm(raw_x, w_post, eps)
    """
    vec2_n = (hidden_size // 8) if (x_dtype in ("float16", "bfloat16") and hidden_size % 8 == 0) else 0
    launch_threads = ((min(vec2_n, 256) + 31) // 32) * 32 if vec2_n > 0 else 256
    launch_warps = launch_threads // 32
    return cached_source(r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __device__ __forceinline__ uint4 jt_rna_ldcs_u4(const uint4* p) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(p);
    #else
        return *p;
    #endif
    }
    __global__ __launch_bounds__(%(launch_threads)d) static void fused_rms_norm_add(
            const in0_type* __restrict__ raw_x, const in1_type* __restrict__ w_post,
            const in2_type* __restrict__ residual, out0_type* __restrict__ out, float eps) {
        long long row = blockIdx.x;
        long long row_offset = row * %(hidden_size)dLL;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(launch_warps)d];
        __shared__ float inv_shared;
        if (sizeof(in0_type) == 2 && sizeof(in1_type) == 2 && sizeof(in2_type) == 2
                && sizeof(out0_type) == 2 && (%(hidden_size)d %% 8 == 0)
                && ((((size_t)raw_x | (size_t)w_post | (size_t)residual | (size_t)out) & 15u) == 0)) {
            constexpr int kVecN = %(hidden_size)d / 8;
            constexpr int kVecPer = (kVecN + %(launch_threads)d - 1) / %(launch_threads)d;
            constexpr bool kVecCache = kVecPer > 0 && kVecPer <= 4;
            const uint4* x8 = reinterpret_cast<const uint4*>(raw_x + row_offset);
            const uint4* wp8 = reinterpret_cast<const uint4*>(w_post);
            const uint4* r8 = reinterpret_cast<const uint4*>(residual + row_offset);
            uint4* o8 = reinterpret_cast<uint4*>(out + row_offset);
            uint4 cache[kVecCache ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 xraw = jt_rna_ldcs_u4(x8 + v);
                        cache[i] = xraw;
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float val = static_cast<float>(xp[k]);
                            sum += val * val;
                        }
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 xraw = jt_rna_ldcs_u4(x8 + v);
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float val = static_cast<float>(xp[k]);
                        sum += val * val;
                    }
                }
            }
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps);
            }
            __syncthreads();
            float inv = inv_shared;
            if (kVecCache) {
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {
                    int v = tid + i * %(launch_threads)d;
                    if (v < kVecN) {
                        uint4 xraw = cache[i];
                        uint4 wpraw = wp8[v];
                        uint4 rraw = jt_rna_ldcs_u4(r8 + v);
                        uint4 oraw;
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                        const in1_type* wpp = reinterpret_cast<const in1_type*>(&wpraw);
                        const in2_type* rp = reinterpret_cast<const in2_type*>(&rraw);
                        out0_type* op = reinterpret_cast<out0_type*>(&oraw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float pn = static_cast<float>(xp[k]) * inv;
                            if (%(rbw)d) pn = static_cast<float>(out0_type(pn));
                            out0_type pv = out0_type(pn * static_cast<float>(wpp[k]));
                            op[k] = out0_type(static_cast<float>(rp[k]) + static_cast<float>(pv));
                        }
                        o8[v] = oraw;
                    }
                }
            } else {
                for (int v = tid; v < kVecN; v += %(launch_threads)d) {
                    uint4 xraw = x8[v];
                    uint4 wpraw = wp8[v];
                    uint4 rraw = jt_rna_ldcs_u4(r8 + v);
                    uint4 oraw;
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&xraw);
                    const in1_type* wpp = reinterpret_cast<const in1_type*>(&wpraw);
                    const in2_type* rp = reinterpret_cast<const in2_type*>(&rraw);
                    out0_type* op = reinterpret_cast<out0_type*>(&oraw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float pn = static_cast<float>(xp[k]) * inv;
                        if (%(rbw)d) pn = static_cast<float>(out0_type(pn));
                        out0_type pv = out0_type(pn * static_cast<float>(wpp[k]));
                        op[k] = out0_type(static_cast<float>(rp[k]) + static_cast<float>(pv));
                    }
                    o8[v] = oraw;
                }
            }
            return;
        }
        float sum = 0.0f;
        for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
            float val = static_cast<float>(raw_x[row_offset + dim]);
            sum += val * val;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(launch_warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) inv_shared = rsqrtf(total / %(hidden_size)d.0f + eps);
        }
        __syncthreads();
        float inv = inv_shared;
        for (int dim = tid; dim < %(hidden_size)d; dim += %(launch_threads)d) {
            long long idx = row_offset + dim;
            float pn = static_cast<float>(raw_x[idx]) * inv;
            if (%(rbw)d) pn = static_cast<float>(out0_type(pn));
            out0_type pv = out0_type(pn * static_cast<float>(w_post[dim]));
            out[idx] = out0_type(static_cast<float>(residual[idx]) + static_cast<float>(pv));
        }
    }
    float eps = static_cast<float>(data["eps"]);
    long long rows = in0->num / %(hidden_size)d;
    fused_rms_norm_add<<<(unsigned)rows, %(launch_threads)d>>>(in0_p, in1_p, in2_p, out0_p, eps);
    CHECK(0 == cudaGetLastError());
    """, {
        "hidden_size": hidden_size,
        "launch_threads": launch_threads,
        "launch_warps": launch_warps,
        "rbw": int(round_before_weight),
    })


def _multihead_rms_norm_contract(x, gamma, scale=None, min_norm=1e-12):
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if _output_requires_grad(x, gamma):
        return None
    if _autocast_enabled():
        return None
    if _jittor_dtype_name(x.dtype) != "bfloat16" or _jittor_dtype_name(gamma.dtype) != "float32":
        return None

    try:
        x_shape = tuple(int(size) for size in x.shape)
        gamma_shape = tuple(int(size) for size in gamma.shape)
        scale_value = math.sqrt(float(x_shape[-1])) if scale is None else float(scale)
        min_norm_value = float(min_norm)
    except Exception:
        return None
    if len(x_shape) < 2:
        return None
    num_heads, head_dim = x_shape[-2:]
    if (
        num_heads <= 0
        or head_dim <= 0
        or head_dim > 4096
        or gamma_shape != (num_heads, head_dim)
        or any(size <= 0 for size in x_shape[:-2])
    ):
        return None
    if not math.isfinite(scale_value) or not math.isfinite(min_norm_value) or min_norm_value <= 0:
        return None
    return num_heads, head_dim, scale_value, min_norm_value


def _multihead_rms_norm_supported(x, gamma, scale=None, min_norm=1e-12):
    return _multihead_rms_norm_contract(x, gamma, scale, min_norm) is not None


@optional_kernel("nn.multihead_rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_multihead_rms_norm_supported)
def multihead_rms_norm_cuda(x, gamma, scale=None, min_norm=1e-12):
    """Fused inference normalization for matching (..., heads, dim) / (heads, dim).

    The default scale is sqrt(head_dim); unsupported contracts return None.
    """
    num_heads, head_dim, scale_value, min_norm_value = _multihead_rms_norm_contract(
        x, gamma, scale, min_norm)

    if head_dim <= 256:
        rows_per_block = 8
        cuda_src = cached_source(r"""
        __device__ __forceinline__ float warp_sum(float value) {
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }
        __global__ static void multihead_rms_norm(
                const in0_type* x, const in1_type* gamma, out0_type* y,
                int rows) {
            int warp = threadIdx.x >> 5;
            int lane = threadIdx.x & 31;
            int row = blockIdx.x * %(rows_per_block)d + warp;
            if (row >= rows) return;

            float sum = 0.0f;
            for (int dim = lane; dim < %(head_dim)d; dim += 32) {
                float value = static_cast<float>(
                    x[row * %(head_dim)d + dim]);
                sum += value * value;
            }
            sum = warp_sum(sum);
            float denominator = sqrtf(
                __shfl_sync(0xffffffff, sum, 0));
            if (denominator < %(min_norm).9g)
                denominator = %(min_norm).9g;
            float factor = %(scale).9g / denominator;

            int head = row %% %(num_heads)d;
            for (int dim = lane; dim < %(head_dim)d; dim += 32) {
                int index = row * %(head_dim)d + dim;
                float value = static_cast<float>(x[index]);
                float weight = static_cast<float>(
                    gamma[head * %(head_dim)d + dim]);
                y[index] = out0_type(value * weight * factor);
            }
        }
        int rows = in0->num / %(head_dim)d;
        multihead_rms_norm<<<
            (rows + %(rows_per_block)d - 1) / %(rows_per_block)d, 256>>>(
                in0_p, in1_p, out0_p, rows);
        CHECK(0 == cudaGetLastError());
        """, {
            "head_dim": head_dim,
            "min_norm": min_norm_value,
            "num_heads": num_heads,
            "rows_per_block": rows_per_block,
            "scale": scale_value,
        })
        return _stop_grad_outputs(
            jt.code(x.shape, x.dtype, [x, gamma], cuda_src=cuda_src))

    threads = 32
    while threads < min(head_dim, 1024):
        threads *= 2
    warps = threads // 32
    cuda_src = r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    })
    __global__ static void multihead_rms_norm(
            const in0_type* x, const in1_type* gamma, out0_type* y) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(warps)d];
        __shared__ float denominator;
        float sum = 0.0f;
        for (int dim = tid; dim < %(head_dim)d; dim += blockDim.x) {
            float value = static_cast<float>(x[row * %(head_dim)d + dim]);
            sum += value * value;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) {
                denominator = sqrtf(total);
                if (denominator < %(min_norm).9g) denominator = %(min_norm).9g;
            }
        }
        __syncthreads();
        int head = row %% %(num_heads)d;
        for (int dim = tid; dim < %(head_dim)d; dim += blockDim.x) {
            float value = static_cast<float>(x[row * %(head_dim)d + dim]);
            float weight = static_cast<float>(
                gamma[head * %(head_dim)d + dim]);
            y[row * %(head_dim)d + dim] = out0_type(
                value / denominator * weight * %(scale).9g);
        }
    }
    int rows = in0->num / %(head_dim)d;
    multihead_rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
    CHECK(0 == cudaGetLastError());
    """ % {
        "warps": warps,
        "head_dim": head_dim,
        "min_norm": min_norm_value,
        "num_heads": num_heads,
        "scale": scale_value,
        "threads": threads,
    }
    return _stop_grad_outputs(
        jt.code(x.shape, x.dtype, [x, gamma], cuda_src=cuda_src))


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    acc = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = acc
        acc *= shape[axis]
    return tuple(strides)


def _plan_neox_broadcast_factor(tensor):
    """Plan zero-copy collapse of a pending or finished zero-stride broadcast factor.

    Returns ``(base, collapsed_shape, dense_strides)`` where ``dense_strides`` is
    ``None`` when ``base`` is already densely contiguous with ``collapsed_shape``,
    or a tuple of contiguous strides for ``base._strided_view(..., 0)`` when
    zero-stride broadcast axes must be collapsed. Returns ``None`` when ``tensor``
    is not a valid contiguous or zero-stride-broadcasted dense factor.
    """
    if not isinstance(tensor, jt.Var):
        return None
    if tensor.placement_backend < 0 and getattr(tensor, "is_meta", False):
        return None
    cur = tensor
    if not cur.is_finished:
        while not cur.is_finished and cur._producer_name() == "broadcast_to":
            parent = _first_input_if_pending(cur)
            if not isinstance(parent, jt.Var):
                break
            cnd = cur.ndim
            pnd = parent.ndim
            extra = cnd - pnd
            if extra < 0:
                break
            cshape = cur.shape
            cstrides = cur._storage_strides()
            pshape = parent.shape
            pstrides = parent._storage_strides()
            if len(cstrides) != cnd or len(pstrides) != pnd:
                break
            ok = True
            for i in range(cnd):
                b = cshape[i]
                a = 1 if i < extra else pshape[i - extra]
                if a != 1 and a != b:
                    ok = False
                    break
                if b > 1:
                    expected_s = (0 if i < extra else pstrides[i - extra]) if a == b else 0
                    if cstrides[i] != expected_s:
                        ok = False
                        break
            if not ok:
                break
            cur = parent
    ndim = cur.ndim
    if ndim < 1:
        return None
    shape = cur.shape
    if cur._storage_is_contiguous():
        if ndim == 4:
            d0, d1, d2, d3 = shape[0], shape[1], shape[2], shape[3]
            if d0 <= 0 or d1 <= 0 or d2 <= 0 or d3 <= 0:
                return None
            return cur, (d0, d1, d2, d3), None
        out_shape = []
        for i in range(ndim):
            d = shape[i]
            if d <= 0:
                return None
            out_shape.append(d)
        return cur, tuple(out_shape), None
    is_fin = cur.is_finished
    if not is_fin and not cur._producer_is_view():
        return None
    strides = cur._storage_strides()
    if len(strides) != ndim or strides[ndim - 1] != 1:
        return None
    collapsed = [1] * ndim
    dense_strides = [1] * ndim
    has_broadcast = False
    expected = 1
    for axis in range(ndim - 1, -1, -1):
        d = shape[axis]
        if d <= 0:
            return None
        s = strides[axis]
        if d == 1:
            collapsed[axis] = 1
            dense_strides[axis] = expected
        elif s == 0:
            if axis == ndim - 1:
                return None
            has_broadcast = True
            collapsed[axis] = 1
            dense_strides[axis] = expected
        else:
            if s != expected:
                return None
            collapsed[axis] = d
            dense_strides[axis] = expected
            expected *= d
    if not has_broadcast:
        return None
    offset = cur._storage_offset()
    if offset < 0:
        return None
    if is_fin and offset + expected > cur._physical_storage_numel():
        return None
    return cur, tuple(collapsed), tuple(dense_strides)


def _plan_neox_broadcast_pair(x, cos, sin):
    """Return collapse plan for ``(cos, sin)`` when zero-stride broadcast views block ``_neox_rope``."""
    from .rope_cuda import _neox_logical_shapes_match

    # Validate the logical factors before the producer walk strips broadcasts.
    if not _neox_logical_shapes_match(x, cos, sin):
        return None
    if x.placement_backend < 0 and getattr(x, "is_meta", False):
        return None
    x0, x1, x2, x3 = x.shape
    if x3 & 1:
        return None
    x_dt = x.dtype
    if cos.dtype != x_dt or sin.dtype != x_dt:
        return None
    if _jittor_dtype_name(x_dt) not in ("bfloat16", "float16", "float32"):
        return None
    c_plan = _plan_neox_broadcast_factor(cos)
    if c_plan is None:
        return None
    s_plan = _plan_neox_broadcast_factor(sin)
    if s_plan is None:
        return None
    c_base, c_shape, c_strides = c_plan
    s_base, s_shape, s_strides = s_plan
    cn = len(c_shape)
    sn = len(s_shape)
    if cn > 4 or sn > 4:
        return None
    if c_strides is None and s_strides is None and c_base is cos and s_base is sin and cn == sn:
        return None
    if c_base.dtype != x_dt or s_base.dtype != x_dt:
        return None
    if not _is_cuda_triplet_fast(x, c_base, s_base):
        return None
    if (c_base is not cos or s_base is not sin) and not _is_cuda_triplet_fast(x, cos, sin):
        return None
    if cn == 4:
        c0, c1, c2, c3 = c_shape
    else:
        cp = (1,) * (4 - cn) + c_shape
        c0, c1, c2, c3 = cp
    if sn == 4:
        s0, s1, s2, s3 = s_shape
    else:
        sp = (1,) * (4 - sn) + s_shape
        s0, s1, s2, s3 = sp
    if c0 != s0 or c1 != s1 or c2 != s2 or c3 != s3 or c3 != x3:
        return None
    if (c0 != 1 and c0 != x0) or (c1 != 1 and c1 != x1) or (c2 != 1 and c2 != x2):
        return None
    if cn > sn:
        trim = cn - sn
        c_shape = c_shape[trim:]
        c_strides = (
            c_strides[trim:] if c_strides is not None else _contiguous_strides(c_shape)
        )
    elif sn > cn:
        trim = sn - cn
        s_shape = s_shape[trim:]
        s_strides = (
            s_strides[trim:] if s_strides is not None else _contiguous_strides(s_shape)
        )
    return c_base, c_shape, c_strides, s_base, s_shape, s_strides


def _collapse_neox_broadcast_pair(x, cos, sin):
    """Materialize zero-copy contiguous views for broadcast-expanded NeoX cos/sin."""
    plan = _plan_neox_broadcast_pair(x, cos, sin)
    if plan is None:
        return None
    c_base, c_shape, c_strides, s_base, s_shape, s_strides = plan
    cos_out = (
        c_base._strided_view(jt.NanoVector(c_shape), jt.NanoVector(c_strides), 0)
        if c_strides is not None else c_base
    )
    sin_out = (
        s_base._strided_view(jt.NanoVector(s_shape), jt.NanoVector(s_strides), 0)
        if s_strides is not None else s_base
    )
    return cos_out, sin_out


def _resolve_neox_freq_layout(freqs, target_shape):
    """Unwrap broadcast_to views on NeoX cos/sin and compute per-axis strides."""
    if not isinstance(freqs, jt.Var) or freqs.ndim < 1 or freqs.ndim > len(target_shape):
        return None
    orig_dims = (1,) * (len(target_shape) - freqs.ndim) + tuple(int(s) for s in freqs.shape)
    if orig_dims[-1] != target_shape[-1] or any(a not in (1, b) for a, b in zip(orig_dims, target_shape)):
        return None
    was_finished = freqs.is_finished
    plan = _plan_neox_broadcast_factor(freqs)
    if plan is None:
        return None
    cur, shape, strides = plan
    if strides is not None:
        # A flush during the producer walk invalidates the pending layout.
        if not was_finished:
            return None
        cur = cur._strided_view(jt.NanoVector(shape), jt.NanoVector(strides), 0)
    dims = (1,) * (len(target_shape) - cur.ndim) + tuple(int(s) for s in cur.shape)
    if dims[-1] != target_shape[-1] or any(a not in (1, b) for a, b in zip(dims, target_shape)):
        return None
    stride = 1
    fstrides = []
    for dim in reversed(dims):
        fstrides.append(stride if dim != 1 else 0)
        stride *= dim
    if _jittor_dtype_name(cur.dtype) not in ("bfloat16", "float16", "float32"):
        return None
    return cur, tuple(reversed(fstrides))


def _neox_rotate_source(half, freq_is_f32, cos_type, sin_type, lane, lo, hi):
    """Apply the same product rounding as standalone NeoX RoPE in every fusion."""
    def load(name, row, dtype, offset):
        ptr = name + "_ptr"
        address = f"{row} + {lane} * 8 + {offset}"
        if freq_is_f32:
            return f"""
            const float* {ptr} = reinterpret_cast<const float*>({row}) + {lane} * 8 + {offset};
            {_load_float8(ptr, name)}"""
        raw = name + "_raw"
        return f"""
            const {dtype}* {ptr} = {address};
            uint4 {raw};
            {_load_half8(ptr, raw, dtype)}
            const {dtype}* {name} = reinterpret_cast<const {dtype}*>(&{raw});"""

    loads = (load("clo", "cos_row", cos_type, 0) + load("chi", "cos_row", cos_type, half)
             + load("slo", "sin_row", sin_type, 0) + load("shi", "sin_row", sin_type, half))
    if freq_is_f32:
        rotate = """
                olo[k] = out0_type(__fadd_rn(__fmul_rn(a, clo[k]), __fmul_rn(-b, slo[k])));
                ohi[k] = out0_type(__fadd_rn(__fmul_rn(b, chi[k]), __fmul_rn(a, shi[k])));"""
    else:
        rotate = """
                out0_type p1a = out0_type(a * static_cast<float>(clo[k]));
                out0_type p1b = out0_type((-b) * static_cast<float>(slo[k]));
                olo[k] = out0_type(static_cast<float>(p1a) + static_cast<float>(p1b));
                out0_type p2a = out0_type(b * static_cast<float>(chi[k]));
                out0_type p2b = out0_type(a * static_cast<float>(shi[k]));
                ohi[k] = out0_type(static_cast<float>(p2a) + static_cast<float>(p2b));"""
    return f"""{loads}
            #pragma unroll
            for (int k = 0; k < 8; ++k) {{
                float a = static_cast<float>({lo}[k]);
                float b = static_cast<float>({hi}[k]);
                {rotate}
            }}"""


@lru_cache(maxsize=128)
def _rms_norm_neox_rope_source(shape, x_strides, x_offset, cos_strides, sin_strides,
                               freq_is_f32=False, round_before_weight=False):
    """Single-pass subwarp RMSNorm + NeoX half-split RoPE for half/bf16 (D <= 512, D % 16 == 0)."""
    hidden = shape[-1]
    half = hidden // 2
    half_vec = half // 8
    group = 1
    while group < half_vec:
        group <<= 1
    rows_per_block = 128 // group
    use_int32 = _rms_norm_view_fits_int32(shape, x_strides, x_offset)
    x_row_off = _rms_norm_row_offset_expr(shape, x_strides, x_offset, use_int32=use_int32)
    cos_row_off = _rms_norm_row_offset_expr(shape, cos_strides, 0, use_int32=use_int32)
    sin_row_off = _rms_norm_row_offset_expr(shape, sin_strides, 0, use_int32=use_int32)
    rbw = 1 if round_before_weight else 0
    rotate = _neox_rotate_source(half, freq_is_f32, "in2_type", "in3_type", "lane", "ylo", "yhi")
    return f"""
    __global__ __launch_bounds__(128) static void rms_norm_neox_rope_subwarp_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma,
            const in2_type* __restrict__ cos_p,
            const in3_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            long long rows,
            float eps) {{
        constexpr int kGroup = {group};
        constexpr int kHalfVec = {half_vec};
        constexpr int kRowsPerBlock = {rows_per_block};
        long long row = (long long)blockIdx.x * kRowsPerBlock + (threadIdx.x / kGroup);
        int lane = threadIdx.x & (kGroup - 1);
        bool active = (row < rows) && (lane < kHalfVec);
        float sum = 0.0f;
        uint4 lo_raw = make_uint4(0, 0, 0, 0);
        uint4 hi_raw = make_uint4(0, 0, 0, 0);
        if (active) {{
            const in0_type* row_ptr = x + ({x_row_off});
            const in0_type* src_lo = row_ptr + lane * 8;
            const in0_type* src_hi = row_ptr + {half} + lane * 8;
            {_load_half8("src_lo", "lo_raw")}
            {_load_half8("src_hi", "hi_raw")}
            const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
            const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
            float sum_lo = 0.0f, sum_hi = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {{
                float vlo = static_cast<float>(lp[k]);
                float vhi = static_cast<float>(hp[k]);
                sum_lo += vlo * vlo;
                sum_hi += vhi * vhi;
            }}
            sum = sum_lo + sum_hi;
        }}
        #pragma unroll
        for (int offset = kGroup >> 1; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (active) {{
            float inv = rsqrtf(sum / {hidden}.0f + eps);
            const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
            const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
            float ylo[8], yhi[8];
            bool g_vec = (sizeof(in1_type) == 2) && ((((size_t)gamma) & 15u) == 0);
            if (g_vec) {{
                uint4 gl_raw = reinterpret_cast<const uint4*>(gamma)[lane];
                uint4 gh_raw = reinterpret_cast<const uint4*>(gamma + {half})[lane];
                const in1_type* glp = reinterpret_cast<const in1_type*>(&gl_raw);
                const in1_type* ghp = reinterpret_cast<const in1_type*>(&gh_raw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float nlo = static_cast<float>(lp[k]) * inv;
                    float nhi = static_cast<float>(hp[k]) * inv;
                    if ({rbw}) {{
                        nlo = static_cast<float>(out0_type(nlo));
                        nhi = static_cast<float>(out0_type(nhi));
                    }}
                    ylo[k] = static_cast<float>(out0_type(nlo * static_cast<float>(glp[k])));
                    yhi[k] = static_cast<float>(out0_type(nhi * static_cast<float>(ghp[k])));
                }}
            }} else {{
                int d = lane * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float nlo = static_cast<float>(lp[k]) * inv;
                    float nhi = static_cast<float>(hp[k]) * inv;
                    if ({rbw}) {{
                        nlo = static_cast<float>(out0_type(nlo));
                        nhi = static_cast<float>(out0_type(nhi));
                    }}
                    ylo[k] = static_cast<float>(out0_type(nlo * static_cast<float>(gamma[d + k])));
                    yhi[k] = static_cast<float>(out0_type(nhi * static_cast<float>(gamma[{half} + d + k])));
                }}
            }}
            const in2_type* cos_row = cos_p + ({cos_row_off});
            const in3_type* sin_row = sin_p + ({sin_row_off});
            uint4 out_lo_raw, out_hi_raw;
            out0_type* olo = reinterpret_cast<out0_type*>(&out_lo_raw);
            out0_type* ohi = reinterpret_cast<out0_type*>(&out_hi_raw);
            {rotate}
            out0_type* dst_row = y + row * {hidden}LL;
            reinterpret_cast<uint4*>(dst_row)[lane] = out_lo_raw;
            reinterpret_cast<uint4*>(dst_row + {half})[lane] = out_hi_raw;
        }}
    }}
    const long long rows = out0->num / {hidden};
    constexpr int kRowsPerBlock = {rows_per_block};
    rms_norm_neox_rope_subwarp_2b<<<(unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock), 128>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, rows, static_cast<float>(data["eps"]));
    CHECK(0 == cudaGetLastError());
    """


_LAST_PACKED_RMS_ROPE = {}


def _evict_last_packed_rms_rope(base_ptr, entry):
    if _LAST_PACKED_RMS_ROPE.get(base_ptr) is entry:
        _LAST_PACKED_RMS_ROPE.pop(base_ptr, None)


@lru_cache(maxsize=128)
def _rms_norm_neox_rope_multi_source(
        q_shape, q_strides, q_offset, q_cos_strides, q_sin_strides,
        k_shape, k_strides, k_offset, k_cos_strides, k_sin_strides,
        v_spec=None, freq_is_f32=False, round_before_weight=False):
    """Fused 2-way (Q/K RMSNorm+NeoX RoPE) or 3-way (+ weightless V RMSNorm) kernel on packed QKV."""
    hidden = q_shape[-1]
    half = hidden // 2
    half_vec = half // 8
    group = 1
    while group < half_vec:
        group <<= 1
    rows_per_block = 128 // group
    rbw = 1 if round_before_weight else 0

    def _rows(sh):
        r = 1
        for d in sh[:-1]:
            r *= int(d)
        return r

    q_rows = _rows(q_shape)
    k_rows = _rows(k_shape)
    q_blocks = (q_rows + rows_per_block - 1) // rows_per_block
    k_blocks = (k_rows + rows_per_block - 1) // rows_per_block
    has_v = v_spec is not None
    if has_v:
        v_shape, v_strides, v_offset = v_spec
        v_rows = _rows(v_shape)
        v_blocks = (v_rows + rows_per_block - 1) // rows_per_block
    else:
        v_rows, v_blocks = 0, 0
    total_blocks = q_blocks + k_blocks + v_blocks

    def _load_pair(sh, st, off):
        u32 = _rms_norm_view_fits_int32(sh, st, off)
        expr = _rms_norm_row_offset_expr(sh, st, off, use_int32=u32)
        ld = _load_half8("p_lo", "lo_raw") + _load_half8("p_hi", "hi_raw")
        return expr, ld

    q_row_off, q_ld = _load_pair(q_shape, q_strides, q_offset)
    k_row_off, k_ld = _load_pair(k_shape, k_strides, k_offset)
    qc_off = _rms_norm_row_offset_expr(q_shape, q_cos_strides, 0, use_int32=True)
    qs_off = _rms_norm_row_offset_expr(q_shape, q_sin_strides, 0, use_int32=True)
    kc_off = _rms_norm_row_offset_expr(k_shape, k_cos_strides, 0, use_int32=True)
    ks_off = _rms_norm_row_offset_expr(k_shape, k_sin_strides, 0, use_int32=True)

    freq_apply = _neox_rotate_source(half, freq_is_f32, "in3_type", "in4_type", "lane", "rlo", "rhi")

    def _norm_rope_branch(tag, row_off_expr, ld_stmt, gamma_var, c_off_expr, s_off_expr, y_var, max_rows):
        return f"""
            long long row = (long long)local_bid * {rows_per_block} + (threadIdx.x / {group});
            bool active = (row < {max_rows}LL) && (lane < {half_vec});
            float sum = 0.0f;
            uint4 lo_raw = make_uint4(0, 0, 0, 0), hi_raw = make_uint4(0, 0, 0, 0);
            if (active) {{
                const in0_type* x_row = x + ({row_off_expr});
                const in0_type* p_lo = x_row + lane * 8;
                const in0_type* p_hi = x_row + {half} + lane * 8;
                {ld_stmt}
                const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
                const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
                float sum_lo = 0.0f, sum_hi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float a = static_cast<float>(lp[k]);
                    float b = static_cast<float>(hp[k]);
                    sum_lo += a * a;
                    sum_hi += b * b;
                }}
                sum = sum_lo + sum_hi;
            }}
            #pragma unroll
            for (int off = {group} >> 1; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (active) {{
                float inv = rsqrtf(sum / {hidden}.0f + eps);
                const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
                const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
                float rlo[8], rhi[8];
                if ((sizeof(in1_type) == 2) && ((((size_t){gamma_var}) & 15u) == 0)) {{
                    uint4 glo_raw = reinterpret_cast<const uint4*>({gamma_var})[lane];
                    uint4 ghi_raw = reinterpret_cast<const uint4*>({gamma_var} + {half})[lane];
                    const in1_type* glo = reinterpret_cast<const in1_type*>(&glo_raw);
                    const in1_type* ghi = reinterpret_cast<const in1_type*>(&ghi_raw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {{
                        float nl = static_cast<float>(lp[k]) * inv;
                        float nh = static_cast<float>(hp[k]) * inv;
                        if ({rbw}) {{
                            nl = static_cast<float>(out0_type(nl));
                            nh = static_cast<float>(out0_type(nh));
                        }}
                        rlo[k] = static_cast<float>(out0_type(nl * static_cast<float>(glo[k])));
                        rhi[k] = static_cast<float>(out0_type(nh * static_cast<float>(ghi[k])));
                    }}
                }} else {{
                    int d = lane * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {{
                        float nl = static_cast<float>(lp[k]) * inv;
                        float nh = static_cast<float>(hp[k]) * inv;
                        if ({rbw}) {{
                            nl = static_cast<float>(out0_type(nl));
                            nh = static_cast<float>(out0_type(nh));
                        }}
                        rlo[k] = static_cast<float>(out0_type(nl * static_cast<float>({gamma_var}[d + k])));
                        rhi[k] = static_cast<float>(out0_type(nh * static_cast<float>({gamma_var}[{half} + d + k])));
                    }}
                }}
                const in3_type* cos_row = cos_p + ({c_off_expr});
                const in4_type* sin_row = sin_p + ({s_off_expr});
                uint4 out_lo_raw, out_hi_raw;
                out0_type* olo = reinterpret_cast<out0_type*>(&out_lo_raw);
                out0_type* ohi = reinterpret_cast<out0_type*>(&out_hi_raw);
                {freq_apply}
                out0_type* dst_row = {y_var} + row * {hidden}LL;
                reinterpret_cast<uint4*>(dst_row)[lane] = out_lo_raw;
                reinterpret_cast<uint4*>(dst_row + {half})[lane] = out_hi_raw;
            }}"""

    q_branch = _norm_rope_branch("q", q_row_off, q_ld, "gamma_q", qc_off, qs_off, "yq", q_rows)
    k_branch = _norm_rope_branch("k", k_row_off, k_ld, "gamma_k", kc_off, ks_off, "yk", k_rows)
    if has_v:
        v_row_off, v_ld = _load_pair(v_shape, v_strides, v_offset)
        v_param = ", out2_type* __restrict__ yv, float eps_v"
        v_arg = ", out2_p, static_cast<float>(data[\"eps_v\"])"
        v_branch = f""" else {{
            int local_bid = (int)blockIdx.x - {q_blocks + k_blocks};
            long long row = (long long)local_bid * {rows_per_block} + (threadIdx.x / {group});
            bool active = (row < {v_rows}LL) && (lane < {half_vec});
            float sum = 0.0f;
            uint4 lo_raw = make_uint4(0, 0, 0, 0), hi_raw = make_uint4(0, 0, 0, 0);
            if (active) {{
                const in0_type* x_row = x + ({v_row_off});
                const in0_type* p_lo = x_row + lane * 8;
                const in0_type* p_hi = x_row + {half} + lane * 8;
                {v_ld}
                const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
                const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
                float sum_lo = 0.0f, sum_hi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    float a = static_cast<float>(lp[k]);
                    float b = static_cast<float>(hp[k]);
                    sum_lo += a * a;
                    sum_hi += b * b;
                }}
                sum = sum_lo + sum_hi;
            }}
            #pragma unroll
            for (int off = {group} >> 1; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (active) {{
                float inv = rsqrtf(sum / {hidden}.0f + eps_v);
                const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
                const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
                uint4 out_lo_raw, out_hi_raw;
                out2_type* olo = reinterpret_cast<out2_type*>(&out_lo_raw);
                out2_type* ohi = reinterpret_cast<out2_type*>(&out_hi_raw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {{
                    olo[k] = out2_type(static_cast<float>(lp[k]) * inv);
                    ohi[k] = out2_type(static_cast<float>(hp[k]) * inv);
                }}
                out2_type* dst_row = yv + row * {hidden}LL;
                reinterpret_cast<uint4*>(dst_row)[lane] = out_lo_raw;
                reinterpret_cast<uint4*>(dst_row + {half})[lane] = out_hi_raw;
            }}
        }}"""
    else:
        v_param = ""
        v_arg = ""
        v_branch = ""

    return f"""
    __global__ __launch_bounds__(128) static void rms_norm_neox_rope_multi_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ gamma_q,
            const in2_type* __restrict__ gamma_k,
            const in3_type* __restrict__ cos_p,
            const in4_type* __restrict__ sin_p,
            out0_type* __restrict__ yq,
            out1_type* __restrict__ yk,
            float eps{v_param}) {{
        int lane = threadIdx.x & ({group} - 1);
        if ((int)blockIdx.x < {q_blocks}) {{
            int local_bid = (int)blockIdx.x;
            {q_branch}
        }} else if ((int)blockIdx.x < {q_blocks + k_blocks}) {{
            int local_bid = (int)blockIdx.x - {q_blocks};
            {k_branch}
        }}{v_branch}
    }}
    rms_norm_neox_rope_multi_2b<<<{total_blocks}u, 128>>>(
        in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p,
        static_cast<float>(data["eps"]){v_arg});
    CHECK(0 == cudaGetLastError());
    """


def _try_rms_norm_neox_rope_cuda(x, cos, sin):
    """Fuse pending RMSNorm + NeoX RoPE into one subwarp kernel (and merge packed Q/K/V)."""
    rms_tag = _lookup_rms_norm_src(x)
    if rms_tag is None:
        return None
    if _autocast_enabled() or not isinstance(cos, jt.Var) or not isinstance(sin, jt.Var):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16"):
        return None
    cos_dt = _jittor_dtype_name(cos.dtype)
    sin_dt = _jittor_dtype_name(sin.dtype)
    if cos_dt != sin_dt or cos_dt not in (dtype, "float32"):
        return None
    shape = tuple(int(s) for s in x.shape)
    if len(shape) < 2 or any(s <= 0 for s in shape):
        return None
    hidden = shape[-1]
    if hidden > 512 or hidden % 16 != 0:
        return None
    y_stamp, base, x_strides, x_offset, gamma, gamma_stamp, eps_value, base_stamp, rbw = rms_tag
    if ((int(x.var_ptr), x._saved_storage_version()) != y_stamp
            or (int(gamma.var_ptr), gamma._saved_storage_version()) != gamma_stamp
            or (int(base.var_ptr), base._saved_storage_version()) != base_stamp):
        return None
    if _output_requires_grad(base, gamma, cos, sin):
        return None
    if (not gamma._storage_is_contiguous() or tuple(int(s) for s in gamma.shape) != (hidden,)
            or _jittor_dtype_name(gamma.dtype) not in ("bfloat16", "float16", "float32")
            or _jittor_dtype_name(base.dtype) != dtype):
        return None
    c_lay = _resolve_neox_freq_layout(cos, shape)
    s_lay = _resolve_neox_freq_layout(sin, shape)
    if c_lay is None or s_lay is None:
        return None
    cos_base, cos_strides = c_lay
    sin_base, sin_strides = s_lay
    if dispatch_context(base, gamma, cos_base, sin_base).backend != "cuda":
        return None
    freq_is_f32 = (cos_dt == "float32")
    base_ptr = int(base.var_ptr)
    # The collapsed views are temporary wrappers. Match the live input views
    # across Q/K calls, including when their dense parents have been released.
    cos_stamp = (int(cos.var_ptr), cos._saved_storage_version())
    sin_stamp = (int(sin.var_ptr), sin._saved_storage_version())

    prev = _LAST_PACKED_RMS_ROPE.get(base_ptr)
    if prev is not None:
        (prev_q_ref, prev_base_stamp, q_shape, q_strides, q_offset,
         q_gamma_ref, q_gamma_stamp, prev_cos_ref, prev_cos_stamp, q_cos_strides,
         prev_sin_ref, prev_sin_stamp, q_sin_strides, prev_dtype, prev_f32,
         prev_eps, prev_rbw) = prev
        prev_q = prev_q_ref()
        q_gamma = q_gamma_ref()
        prev_cos = prev_cos_ref()
        prev_sin = prev_sin_ref()
        if (prev_q is not None and q_gamma is not None
                and prev_cos is not None and prev_sin is not None
                and prev_base_stamp == base_stamp
                and prev_cos_stamp == cos_stamp and prev_sin_stamp == sin_stamp
                and q_shape[-1] == hidden and q_offset != x_offset
                and prev_dtype == dtype and prev_f32 == freq_is_f32
                and prev_eps == eps_value and prev_rbw == rbw
                and _jittor_dtype_name(q_gamma.dtype) == _jittor_dtype_name(gamma.dtype)
                and (int(q_gamma.var_ptr), q_gamma._saved_storage_version()) == q_gamma_stamp
                and jt.core._can_replace_pending_var(prev_q)):
            v_entry = _LAST_PACKED_WL_RMS.get(base_ptr)
            v_match = None
            if v_entry is not None:
                v_ref, v_base_stamp, v_shape, v_strides, v_offset, v_dtype, v_eps = v_entry
                prev_v = v_ref()
                if (prev_v is not None and v_base_stamp == base_stamp
                        and v_shape[-1] == hidden and v_dtype == dtype
                        and v_offset != q_offset and v_offset != x_offset
                        and jt.core._can_replace_pending_var(prev_v)):
                    v_match = (prev_v, (v_shape, v_strides, v_offset), v_eps)
            if v_match is not None:
                prev_v, v_spec, v_eps = v_match
                multi_src = _rms_norm_neox_rope_multi_source(
                    q_shape, q_strides, q_offset, q_cos_strides, q_sin_strides,
                    shape, x_strides, x_offset, cos_strides, sin_strides,
                    v_spec=v_spec, freq_is_f32=freq_is_f32, round_before_weight=rbw)
                yq_new, yk_new, yv_new = _stop_grad_outputs(jt.code(
                    [q_shape, shape, v_spec[0]], [x.dtype, x.dtype, x.dtype],
                    [base, q_gamma, gamma, cos_base, sin_base],
                    cuda_src=multi_src,
                    data={"eps": eps_value, "eps_v": v_eps, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))
                if jt.core._replace_pending_var(prev_q, yq_new):
                    jt.core._replace_pending_var(prev_v, yv_new)
                    _LAST_PACKED_RMS_ROPE.pop(base_ptr, None)
                    _LAST_PACKED_WL_RMS.pop(base_ptr, None)
                    return yk_new
            else:
                multi_src = _rms_norm_neox_rope_multi_source(
                    q_shape, q_strides, q_offset, q_cos_strides, q_sin_strides,
                    shape, x_strides, x_offset, cos_strides, sin_strides,
                    v_spec=None, freq_is_f32=freq_is_f32, round_before_weight=rbw)
                yq_new, yk_new = _stop_grad_outputs(jt.code(
                    [q_shape, shape], [x.dtype, x.dtype],
                    [base, q_gamma, gamma, cos_base, sin_base],
                    cuda_src=multi_src,
                    data={"eps": eps_value, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))
                if jt.core._replace_pending_var(prev_q, yq_new):
                    _LAST_PACKED_RMS_ROPE.pop(base_ptr, None)
                    return yk_new

    source = _rms_norm_neox_rope_source(
        shape, x_strides, x_offset, cos_strides, sin_strides,
        freq_is_f32=freq_is_f32, round_before_weight=rbw)
    out = _stop_grad_outputs(
        jt.code(shape, x.dtype, [base, gamma, cos_base, sin_base], cuda_src=source,
                data={"eps": eps_value, "_jt_rms_norm_rbw": 1.0 if rbw else 0.0}))
    if len(_LAST_PACKED_RMS_ROPE) >= 128:
        _LAST_PACKED_RMS_ROPE.pop(next(iter(_LAST_PACKED_RMS_ROPE)), None)
    entry = (
        weakref.ref(out), base_stamp, shape, x_strides, x_offset,
        weakref.ref(gamma), gamma_stamp, weakref.ref(cos), cos_stamp, cos_strides,
        weakref.ref(sin), sin_stamp, sin_strides, dtype, freq_is_f32,
        eps_value, rbw,
    )
    _LAST_PACKED_RMS_ROPE[base_ptr] = entry
    weakref.finalize(out, _evict_last_packed_rms_rope, base_ptr, entry)
    return out


@lru_cache(maxsize=128)
def _packed_neox_rope_source(shape, x_strides, x_offset, cos_strides, sin_strides,
                             freq_is_f32=False):
    """Single-pass NeoX half-split RoPE reading directly from a PackedLinears view."""
    hidden = shape[-1]
    half = hidden // 2
    half_vec = half // 8
    use_int32 = _rms_norm_view_fits_int32(shape, x_strides, x_offset)
    x_row_off = _rms_norm_row_offset_expr(shape, x_strides, x_offset, use_int32=use_int32)
    c_row_off = _rms_norm_row_offset_expr(shape, cos_strides, 0, use_int32=True)
    s_row_off = _rms_norm_row_offset_expr(shape, sin_strides, 0, use_int32=True)
    rotate = _neox_rotate_source(half, freq_is_f32, "in1_type", "in2_type", "v", "lp", "hp")
    return f"""
    __global__ __launch_bounds__(256) static void packed_neox_rope_2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ cos_p,
            const in2_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            long long total_vec) {{
        long long idx = (long long)blockIdx.x * 256LL + threadIdx.x;
        if (idx >= total_vec) return;
        long long row = idx / {half_vec};
        int v = (int)(idx - row * {half_vec});
        const in0_type* x_row = x + ({x_row_off});
        const in0_type* p_lo = x_row + v * 8;
        const in0_type* p_hi = x_row + {half} + v * 8;
        uint4 lo_raw, hi_raw;
        {_load_half8("p_lo", "lo_raw")}
        {_load_half8("p_hi", "hi_raw")}
        const in0_type* lp = reinterpret_cast<const in0_type*>(&lo_raw);
        const in0_type* hp = reinterpret_cast<const in0_type*>(&hi_raw);
        const in1_type* cos_row = cos_p + ({c_row_off});
        const in2_type* sin_row = sin_p + ({s_row_off});
        uint4 out_lo_raw, out_hi_raw;
        out0_type* olo = reinterpret_cast<out0_type*>(&out_lo_raw);
        out0_type* ohi = reinterpret_cast<out0_type*>(&out_hi_raw);
        {rotate}
        out0_type* dst_row = y + row * {hidden}LL;
        reinterpret_cast<uint4*>(dst_row)[v] = out_lo_raw;
        reinterpret_cast<uint4*>(dst_row + {half})[v] = out_hi_raw;
    }}
    const long long total_vec = (out0->num / {hidden}) * {half_vec};
    if (total_vec > 0) {{
        packed_neox_rope_2b<<<(unsigned)((total_vec + 255) / 256), 256>>>(
            in0_p, in1_p, in2_p, out0_p, total_vec);
    }}
    CHECK(0 == cudaGetLastError());
    """


def _try_packed_neox_rope_cuda(x, cos, sin):
    """Peel a PackedLinears slice copy out of NeoX RoPE when reading a packed view."""
    if _active_packed_planner() is None:
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16"):
        return None
    cos_dt = _jittor_dtype_name(cos.dtype)
    sin_dt = _jittor_dtype_name(sin.dtype)
    if cos_dt != sin_dt or cos_dt not in (dtype, "float32"):
        return None
    shape = tuple(int(s) for s in x.shape)
    if len(shape) < 2 or any(s <= 0 for s in shape):
        return None
    hidden = shape[-1]
    if hidden > 512 or hidden % 16 != 0:
        return None
    layout = _resolve_dense_view_layout(x, allow_packed=True)
    if layout is None:
        return None
    base, x_strides, x_offset, is_packed = layout
    if not is_packed:
        return None
    c_lay = _resolve_neox_freq_layout(cos, shape)
    s_lay = _resolve_neox_freq_layout(sin, shape)
    if c_lay is None or s_lay is None:
        return None
    cos_base, cos_strides = c_lay
    sin_base, sin_strides = s_lay
    if dispatch_context(base, cos_base, sin_base).backend != "cuda":
        return None
    source = _packed_neox_rope_source(
        shape, x_strides, x_offset, cos_strides, sin_strides,
        freq_is_f32=(cos_dt == "float32"))
    return _stop_grad_outputs(
        jt.code(shape, x.dtype, [base, cos_base, sin_base], cuda_src=source))


def _neox_rope_rms_or_tag_supports(x, cos, sin):
    if (_autocast_enabled() or not isinstance(x, jt.Var)
            or not isinstance(cos, jt.Var) or not isinstance(sin, jt.Var)):
        return False
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16", "float32"):
        return False
    if _output_requires_grad(x, cos, sin):
        return False
    if dtype != "float32":
        if ((_RMS_NORM_LIVE_TAGS or _RMS_NORM_SRC or getattr(x, "_jt_rms_norm_src", None) is not None)
                and _lookup_rms_norm_src(x) is not None):
            return True
        nd = x.ndim
        hidden = x.shape[nd - 1] if nd >= 2 else 0
        if dtype == "bfloat16" and nd == 4 and hidden == 64:
            return True
        if 16 <= hidden <= 512 and (hidden & 15) == 0 and _active_packed_planner() is not None:
            layout = _resolve_dense_view_layout(x, allow_packed=True)
            if layout is not None and layout[3]:
                return True
    if not cos._storage_is_contiguous() or not sin._storage_is_contiguous():
        return _plan_neox_broadcast_pair(x, cos, sin) is not None
    return False


_NEOX_ROPE_BF16_SRC = {}


def _evict_neox_rope_bf16_src(var_ptr, entry):
    if _NEOX_ROPE_BF16_SRC.get(var_ptr) is entry:
        _NEOX_ROPE_BF16_SRC.pop(var_ptr, None)


def _tag_neox_rope_bf16_src(out, x, cosine, sine):
    ptr = int(out.var_ptr)
    entry = (
        (ptr, out._saved_storage_version()),
        x,
        cosine,
        sine,
        (x._saved_storage_version(),
         cosine._saved_storage_version(),
         sine._saved_storage_version()),
    )
    if len(_NEOX_ROPE_BF16_SRC) >= 256:
        _NEOX_ROPE_BF16_SRC.pop(next(iter(_NEOX_ROPE_BF16_SRC)), None)
    _NEOX_ROPE_BF16_SRC[ptr] = entry
    weakref.finalize(out, _evict_neox_rope_bf16_src, ptr, entry)
    out._jt_pending_neox_rope_bf16 = entry
    return out


def _lookup_neox_rope_bf16_src(tensor):
    if not isinstance(tensor, jt.Var) or tensor.is_finished:
        return None
    ptr = int(tensor.var_ptr)
    stamp = (ptr, tensor._saved_storage_version())
    entry = getattr(tensor, "_jt_pending_neox_rope_bf16", None)
    if entry is None or entry[0] != stamp:
        entry = _NEOX_ROPE_BF16_SRC.get(ptr)
    if entry is None or entry[0] != stamp:
        return None
    return entry[1], entry[2], entry[3], entry[4]


@optional_kernel("nn.neox_rope.inference", "cuda", priority=10,
                 supports=_neox_rope_rms_or_tag_supports)
def _neox_rope_rms_or_tag_cuda(x, cos, sin):
    """Fuse RMSNorm+NeoX RoPE, peel PackedLinears views, collapse broadcast views, or tag BF16 RoPE."""
    if _RMS_NORM_LIVE_TAGS or _RMS_NORM_SRC or getattr(x, "_jt_rms_norm_src", None) is not None:
        fused = _try_rms_norm_neox_rope_cuda(x, cos, sin)
        if fused is not None:
            return fused
    collapsed = None
    out = _try_packed_neox_rope_cuda(x, cos, sin)
    if out is None:
        if not cos._storage_is_contiguous() or not sin._storage_is_contiguous():
            collapsed = _collapse_neox_broadcast_pair(x, cos, sin)
            if collapsed is not None:
                cos, sin = collapsed
        out = _get_neox_rope_cuda_impl()(x, cos, sin)
    if (out is not None and collapsed is None and not out.is_finished
            and x.ndim == 4 and x.shape[3] == 64
            and _jittor_dtype_name(x.dtype) == "bfloat16"
            and not _output_requires_grad(x, cos, sin)):
        _tag_neox_rope_bf16_src(out, x, cos, sin)
    return out


__all__ = ["multihead_rms_norm_cuda"]
