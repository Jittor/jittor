"""Fused tiled & wide-reduction CUDA kernels for Euclidean pairwise distance (`cdist`, p=2)."""

from functools import lru_cache
from math import prod

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad, _stop_grad_outputs

_SUPPORTED_DTYPES = ("float32", "float16", "bfloat16", "float64")


def supports_cdist_l2(x1, x2, p=2.0):
    import jittor as jt
    if p != 2 and p != 2.0:
        return False
    if not isinstance(x1, jt.Var) or not isinstance(x2, jt.Var):
        return False
    if x1.ndim < 2 or x1.ndim != x2.ndim:
        return False
    if tuple(x1.shape[:-2]) != tuple(x2.shape[:-2]):
        return False
    if int(x1.shape[-1]) != int(x2.shape[-1]):
        return False
    d1 = _jittor_dtype_name(x1.dtype)
    if d1 not in _SUPPORTED_DTYPES or d1 != _jittor_dtype_name(x2.dtype):
        return False
    if _output_requires_grad((x1, x2)):
        return False
    m, n, d = int(x1.shape[-2]), int(x2.shape[-2]), int(x1.shape[-1])
    b = prod(int(s) for s in x1.shape[:-2]) if x1.ndim > 2 else 1
    if b <= 0 or m <= 0 or n <= 0 or d <= 0:
        return False
    # For tiny output pair counts with ultra-wide features, a single-CTA-per-pair
    # kernel leaves SMs idle; defer to Jittor's multi-SM reduction (lower cutoff for FP64).
    wide_cap = 16384 if d1 == "float64" else 65536
    if (b * m * n) < 128 and d > wide_cap:
        return False
    return (
        ((m + 31) // 32) <= 65535
        and ((n + 31) // 32) <= 2147483647
    )


_CDIST_HEADER = r"""
#include <math.h>
#include <string.h>

__device__ __forceinline__ static float _cdist_fma(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
__device__ __forceinline__ static double _cdist_fma(double a, double b, double c) {
    return fma(a, b, c);
}
__device__ __forceinline__ static float _cdist_sqrt(float x) {
    return sqrtf(x);
}
__device__ __forceinline__ static double _cdist_sqrt(double x) {
    return sqrt(x);
}

// Baseline-equivalent 32x32 FP32 kernel using 32-bit coordinates (when M, N fit
// in int32) with 64-bit address multiplications, preserving the 40-register SASS
// for odd-width FP32 shapes that cannot use the float4 64x64 path.
template <int _Unused = 0>
__global__ static void jt_cdist_l2_f32_32x32(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ out,
        int64_t B, int64_t M, int64_t N, int64_t D) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;
    __shared__ float sa[BM][BK + 1];
    __shared__ float sb[BN][BK + 1];
    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int tid = ty * 16 + tx;
    const int r0 = blockIdx.y * BM + ty;
    const int r1 = r0 + 16;
    const int c0 = blockIdx.x * BN + tx;
    const int c1 = c0 + 16;

    for (int64_t batch = blockIdx.z; batch < B; batch += gridDim.z) {
        const float* ap = a + batch * M * D;
        const float* bp = b + batch * N * D;
        float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

        if (D <= BK) {
            const int d_int = (int)D;
            for (int idx = tid; idx < BM * d_int; idx += 256) {
                int r = idx / d_int;
                int k = idx % d_int;
                int gr = blockIdx.y * BM + r;
                sa[r][k] = (gr < M) ? ap[static_cast<int64_t>(gr) * D + k] : 0.0f;
            }
            for (int idx = tid; idx < BN * d_int; idx += 256) {
                int c = idx / d_int;
                int k = idx % d_int;
                int gc = blockIdx.x * BN + c;
                sb[c][k] = (gc < N) ? bp[static_cast<int64_t>(gc) * D + k] : 0.0f;
            }
            __syncthreads();
            for (int k = 0; k < d_int; ++k) {
                float a0 = sa[ty][k];
                float a1 = sa[ty + 16][k];
                float b0 = sb[tx][k];
                float b1 = sb[tx + 16][k];
                float d00 = a0 - b0;
                float d01 = a0 - b1;
                float d10 = a1 - b0;
                float d11 = a1 - b1;
                acc00 = __fmaf_rn(d00, d00, acc00);
                acc01 = __fmaf_rn(d01, d01, acc01);
                acc10 = __fmaf_rn(d10, d10, acc10);
                acc11 = __fmaf_rn(d11, d11, acc11);
            }
            __syncthreads();
        } else {
            for (int64_t k0 = 0; k0 < D; k0 += BK) {
                int k_lim = (int)(D - k0 < BK ? D - k0 : BK);
                for (int idx = tid; idx < BM * k_lim; idx += 256) {
                    int r = idx / k_lim;
                    int k = idx % k_lim;
                    int gr = blockIdx.y * BM + r;
                    sa[r][k] = (gr < M) ? ap[static_cast<int64_t>(gr) * D + k0 + k] : 0.0f;
                }
                for (int idx = tid; idx < BN * k_lim; idx += 256) {
                    int c = idx / k_lim;
                    int k = idx % k_lim;
                    int gc = blockIdx.x * BN + c;
                    sb[c][k] = (gc < N) ? bp[static_cast<int64_t>(gc) * D + k0 + k] : 0.0f;
                }
                __syncthreads();
                for (int k = 0; k < k_lim; ++k) {
                    float a0 = sa[ty][k];
                    float a1 = sa[ty + 16][k];
                    float b0 = sb[tx][k];
                    float b1 = sb[tx + 16][k];
                    float d00 = a0 - b0;
                    float d01 = a0 - b1;
                    float d10 = a1 - b0;
                    float d11 = a1 - b1;
                    acc00 = __fmaf_rn(d00, d00, acc00);
                    acc01 = __fmaf_rn(d01, d01, acc01);
                    acc10 = __fmaf_rn(d10, d10, acc10);
                    acc11 = __fmaf_rn(d11, d11, acc11);
                }
                __syncthreads();
            }
        }

        float* op = out + batch * M * N;
        if (r0 < M) {
            if (c0 < N) op[static_cast<int64_t>(r0) * N + c0] = sqrtf(acc00);
            if (c1 < N) op[static_cast<int64_t>(r0) * N + c1] = sqrtf(acc01);
        }
        if (r1 < M) {
            if (c0 < N) op[static_cast<int64_t>(r1) * N + c0] = sqrtf(acc10);
            if (c1 < N) op[static_cast<int64_t>(r1) * N + c1] = sqrtf(acc11);
        }
    }
}

template <typename ElemT, typename AccT>
__global__ static void jt_cdist_l2_32x32_t(
        const ElemT* __restrict__ a,
        const ElemT* __restrict__ b,
        ElemT* __restrict__ out,
        int64_t B, int64_t M, int64_t N, int64_t D) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;
    __shared__ AccT sa[BM][BK + 1];
    __shared__ AccT sb[BN][BK + 1];
    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int tid = ty * 16 + tx;
    const int64_t row_base = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t col_base = static_cast<int64_t>(blockIdx.x) * BN;
    const int64_t r0 = row_base + ty;
    const int64_t r1 = r0 + 16;
    const int64_t c0 = col_base + tx;
    const int64_t c1 = c0 + 16;

    for (int64_t batch = blockIdx.z; batch < B; batch += gridDim.z) {
        const ElemT* ap = a + batch * M * D;
        const ElemT* bp = b + batch * N * D;
        AccT acc00 = AccT(0), acc01 = AccT(0), acc10 = AccT(0), acc11 = AccT(0);

        if (D <= BK) {
            const int d_int = static_cast<int>(D);
            for (int idx = tid; idx < BM * d_int; idx += 256) {
                int r = idx / d_int;
                int k = idx % d_int;
                int64_t gr = row_base + r;
                sa[r][k] = (gr < M) ? static_cast<AccT>(ap[gr * D + k]) : AccT(0);
            }
            for (int idx = tid; idx < BN * d_int; idx += 256) {
                int c = idx / d_int;
                int k = idx % d_int;
                int64_t gc = col_base + c;
                sb[c][k] = (gc < N) ? static_cast<AccT>(bp[gc * D + k]) : AccT(0);
            }
            __syncthreads();
            for (int k = 0; k < d_int; ++k) {
                AccT a0 = sa[ty][k];
                AccT a1 = sa[ty + 16][k];
                AccT b0 = sb[tx][k];
                AccT b1 = sb[tx + 16][k];
                AccT d00 = a0 - b0;
                AccT d01 = a0 - b1;
                AccT d10 = a1 - b0;
                AccT d11 = a1 - b1;
                acc00 = _cdist_fma(d00, d00, acc00);
                acc01 = _cdist_fma(d01, d01, acc01);
                acc10 = _cdist_fma(d10, d10, acc10);
                acc11 = _cdist_fma(d11, d11, acc11);
            }
            __syncthreads();
        } else {
            for (int64_t k0 = 0; k0 < D; k0 += BK) {
                int k_lim = static_cast<int>((D - k0) < BK ? (D - k0) : BK);
                for (int idx = tid; idx < BM * k_lim; idx += 256) {
                    int r = idx / k_lim;
                    int k = idx % k_lim;
                    int64_t gr = row_base + r;
                    sa[r][k] = (gr < M) ? static_cast<AccT>(ap[gr * D + k0 + k]) : AccT(0);
                }
                for (int idx = tid; idx < BN * k_lim; idx += 256) {
                    int c = idx / k_lim;
                    int k = idx % k_lim;
                    int64_t gc = col_base + c;
                    sb[c][k] = (gc < N) ? static_cast<AccT>(bp[gc * D + k0 + k]) : AccT(0);
                }
                __syncthreads();
                for (int k = 0; k < k_lim; ++k) {
                    AccT a0 = sa[ty][k];
                    AccT a1 = sa[ty + 16][k];
                    AccT b0 = sb[tx][k];
                    AccT b1 = sb[tx + 16][k];
                    AccT d00 = a0 - b0;
                    AccT d01 = a0 - b1;
                    AccT d10 = a1 - b0;
                    AccT d11 = a1 - b1;
                    acc00 = _cdist_fma(d00, d00, acc00);
                    acc01 = _cdist_fma(d01, d01, acc01);
                    acc10 = _cdist_fma(d10, d10, acc10);
                    acc11 = _cdist_fma(d11, d11, acc11);
                }
                __syncthreads();
            }
        }

        ElemT* op = out + batch * M * N;
        if (r0 < M) {
            if (c0 < N) op[r0 * N + c0] = static_cast<ElemT>(_cdist_sqrt(acc00));
            if (c1 < N) op[r0 * N + c1] = static_cast<ElemT>(_cdist_sqrt(acc01));
        }
        if (r1 < M) {
            if (c0 < N) op[r1 * N + c0] = static_cast<ElemT>(_cdist_sqrt(acc10));
            if (c1 < N) op[r1 * N + c1] = static_cast<ElemT>(_cdist_sqrt(acc11));
        }
    }
}

// Templated so non-FP32 compilation units never trigger -Wunused-function.
template <typename Dummy = void>
__global__ static void jt_cdist_l2_f32_64x64(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ out,
        int64_t B, int64_t M, int64_t N, int64_t D) {
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ float sa[BM][BK + 1];
    __shared__ float sb[BN][BK + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row = static_cast<int>(blockIdx.y) * BM;
    const int col = static_cast<int>(blockIdx.x) * BN;
    const int lane_row = tid >> 3;
    const int lane_k = (tid & 7) << 2;

    for (int64_t batch = blockIdx.z; batch < B; batch += gridDim.z) {
        const float* ap = a + batch * M * D;
        const float* bp = b + batch * N * D;
        float acc[4][4] = {};
        for (int64_t k0 = 0; k0 < D; k0 += BK) {
            const int limit = (D - k0) < BK ? static_cast<int>(D - k0) : BK;
            #pragma unroll
            for (int i = 0; i < BM; i += 32) {
                const int r = lane_row + i;
                const int64_t k = k0 + lane_k;
                const float4 va = (row + r < M && lane_k < limit)
                    ? *reinterpret_cast<const float4*>(ap + static_cast<int64_t>(row + r) * D + k)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 vb = (col + r < N && lane_k < limit)
                    ? *reinterpret_cast<const float4*>(bp + static_cast<int64_t>(col + r) * D + k)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sa[r][lane_k] = va.x;
                sa[r][lane_k + 1] = va.y;
                sa[r][lane_k + 2] = va.z;
                sa[r][lane_k + 3] = va.w;
                sb[r][lane_k] = vb.x;
                sb[r][lane_k + 1] = vb.y;
                sb[r][lane_k + 2] = vb.z;
                sb[r][lane_k + 3] = vb.w;
            }
            __syncthreads();
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                float av[4], bv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    av[i] = sa[ty + 16 * i][k];
                    bv[i] = sb[tx + 16 * i][k];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float delta = av[i] - bv[j];
                        acc[i][j] = __fmaf_rn(delta, delta, acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
        float* op = out + batch * M * N;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row + ty + 16 * i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = col + tx + 16 * j;
                if (r < M && c < N) op[static_cast<int64_t>(r) * N + c] = sqrtf(acc[i][j]);
            }
        }
    }
}

template <typename ElemT>
__global__ static void jt_cdist_l2_16f_64x64(
        const ElemT* __restrict__ a,
        const ElemT* __restrict__ b,
        ElemT* __restrict__ out,
        int64_t B, int64_t M, int64_t N, int64_t D) {
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ float sa[BM][BK + 1];
    __shared__ float sb[BN][BK + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * BN;
    // 256 threads = 64 rows x 4 lanes/row x 8 elements/lane (128-bit uint4 load).
    const int lane_row = tid >> 2;
    const int lane_k = (tid & 3) << 3;

    for (int64_t batch = blockIdx.z; batch < B; batch += gridDim.z) {
        const ElemT* ap = a + batch * M * D;
        const ElemT* bp = b + batch * N * D;
        float acc[4][4] = {};
        for (int64_t k0 = 0; k0 < D; k0 += BK) {
            const int limit = (D - k0) < BK ? static_cast<int>(D - k0) : BK;
            const int64_t k = k0 + lane_k;
            if (row + lane_row < M && lane_k < limit) {
                uint4 raw = *reinterpret_cast<const uint4*>(ap + (row + lane_row) * D + k);
                ElemT elems[8];
                memcpy(elems, &raw, sizeof(elems));
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sa[lane_row][lane_k + u] = static_cast<float>(elems[u]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sa[lane_row][lane_k + u] = 0.0f;
                }
            }
            if (col + lane_row < N && lane_k < limit) {
                uint4 raw = *reinterpret_cast<const uint4*>(bp + (col + lane_row) * D + k);
                ElemT elems[8];
                memcpy(elems, &raw, sizeof(elems));
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sb[lane_row][lane_k + u] = static_cast<float>(elems[u]);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sb[lane_row][lane_k + u] = 0.0f;
                }
            }
            __syncthreads();
            #pragma unroll 4
            for (int kk = 0; kk < limit; ++kk) {
                float av[4], bv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    av[i] = sa[ty + 16 * i][kk];
                    bv[i] = sb[tx + 16 * i][kk];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float delta = av[i] - bv[j];
                        acc[i][j] = __fmaf_rn(delta, delta, acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
        ElemT* op = out + batch * M * N;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t r = row + ty + 16 * i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = col + tx + 16 * j;
                if (r < M && c < N) op[r * N + c] = static_cast<ElemT>(sqrtf(acc[i][j]));
            }
        }
    }
}

// Parallel 256-thread block-per-pair reduction dispatched by dtype-dependent tile
// utilization and feature-width thresholds. Uses coalesced unit-stride reads across
// D, with Neumaier-compensated FP32 per-thread accumulation + double tree reduction
// for 16-bit/32-bit floats to mitigate wide-D ordering drift (preserving Inf/NaN),
// and direct FP64 FMA accumulation for double to keep peak FP64 throughput.
template <typename ElemT, typename AccT>
__global__ __launch_bounds__(256) static void jt_cdist_l2_wide_reduce_t(
        const ElemT* __restrict__ a,
        const ElemT* __restrict__ b,
        ElemT* __restrict__ out,
        int64_t B, int64_t M, int64_t N, int64_t D) {
    __shared__ double s_red[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t mn = M * N;
    const int64_t total_pairs = B * mn;

    for (int64_t pair = static_cast<int64_t>(blockIdx.x);
         pair < total_pairs;
         pair += static_cast<int64_t>(gridDim.x)) {
        const int64_t batch = pair / mn;
        const int64_t rem = pair - batch * mn;
        const int64_t r = rem / N;
        const int64_t c = rem - r * N;
        const ElemT* ap = a + (batch * M + r) * D;
        const ElemT* bp = b + (batch * N + c) * D;

        double val;
        if constexpr (sizeof(AccT) >= 8) {
            double acc = 0.0;
            for (int64_t k = tid; k < D; k += 256) {
                const double delta = static_cast<double>(ap[k]) - static_cast<double>(bp[k]);
                acc = fma(delta, delta, acc);
            }
            val = acc;
        } else {
            float sum = 0.0f;
            float comp = 0.0f;
            for (int64_t k = tid; k < D; k += 256) {
                const float delta = static_cast<float>(ap[k]) - static_cast<float>(bp[k]);
                const float sq = delta * delta;
                const float t = sum + sq;
                if (isfinite(t)) {
                    comp += (sum >= sq) ? ((sum - t) + sq) : ((sq - t) + sum);
                }
                sum = t;
            }
            val = static_cast<double>(sum) + static_cast<double>(comp);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset);
        }
        if (lane == 0) s_red[wid] = val;
        __syncthreads();
        if (tid == 0) {
            double total = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                         + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            out[pair] = static_cast<ElemT>(sqrt(total));
        }
        if (pair + static_cast<int64_t>(gridDim.x) < total_pairs) {
            __syncthreads();
        }
    }
}
"""


@lru_cache(maxsize=8)
def _cdist_l2_kernel(dname):
    import jittor as jt
    if dname == "float32":
        # Preserve dense tiled SMEM for FP32 across all feature widths; use wide_reduce
        # only when tile reuse or occupancy is low (asymmetric or small point sets).
        wide_cond = "(min_mn < 8 || tiles32 < 32) && D >= 256"
        dispatch = """
        if (use_wide) {
            jt_cdist_l2_wide_reduce_t<in0_type, float><<<wide_blocks, 256>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else if (M >= 64 && N >= 64 && D >= 32 && (D & 3) == 0 &&
            cols <= 65535 && batches * rows * cols >= 64 &&
            ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)) & 15) == 0) {
            const dim3 grid((unsigned)cols, (unsigned)rows, batches);
            jt_cdist_l2_f32_64x64<><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else if (M <= 2147483615LL && N <= 2147483615LL) {
            const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), batches);
            jt_cdist_l2_f32_32x32<><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else {
            const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), batches);
            jt_cdist_l2_32x32_t<in0_type, float><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        }
        """
    elif dname in ("float16", "bfloat16"):
        # Use wide_reduce for wide D (>4096) or whenever 32x32 tile utilization is low
        # (min(M, N) < 48 or < 64 tiles) at D >= 256, avoiding the underutilized 32x32 cliff.
        wide_cond = "(D > 4096) || ((min_mn < 48 || tiles32 < 64) && D >= 256)"
        dispatch = """
        if (use_wide) {
            jt_cdist_l2_wide_reduce_t<in0_type, float><<<wide_blocks, 256>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else if (M >= 64 && N >= 64 && D >= 32 && (D & 7) == 0 &&
            cols <= 65535 && batches * rows * cols >= 64 &&
            ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)) & 15) == 0) {
            const dim3 grid((unsigned)cols, (unsigned)rows, batches);
            jt_cdist_l2_16f_64x64<in0_type><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else {
            const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), batches);
            jt_cdist_l2_32x32_t<in0_type, float><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        }
        """
    else:
        # FP64 uses direct FMA in wide_reduce; favor wide_reduce whenever 32x32 tiles
        # under-saturate the GPU (< 128 tiles or min(M, N) < 32) at D >= 128.
        wide_cond = "(min_mn < 32 || tiles32 < 128) && D >= 128"
        dispatch = """
        if (use_wide) {
            jt_cdist_l2_wide_reduce_t<in0_type, double><<<wide_blocks, 256>>>(in0_p, in1_p, out0_p, B, M, N, D);
        } else {
            const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), batches);
            jt_cdist_l2_32x32_t<in0_type, double><<<grid, block>>>(in0_p, in1_p, out0_p, B, M, N, D);
        }
        """
    src = f"""
    const int64_t B = in0_shape0;
    const int64_t M = in0_shape1;
    const int64_t D = in0_shape2;
    const int64_t N = in1_shape1;
    const dim3 block(16, 16);
    const unsigned batches = (unsigned)(B < 65535 ? B : 65535);
    const int64_t rows = (M + 63) / 64, cols = (N + 63) / 64;
    const int64_t tiles32 = B * ((M + 31) / 32) * ((N + 31) / 32);
    const int64_t total_pairs = B * M * N;
    const int64_t min_mn = M < N ? M : N;
    const unsigned wide_blocks = (unsigned)(total_pairs < 65535 ? total_pairs : 65535);
    const bool use_wide = {wide_cond};
    {dispatch}
    CHECK(0 == cudaGetLastError());
    """
    return jt.compile_code(cuda_header=_CDIST_HEADER, cuda_src=src, backend="cuda")


def cdist_l2_cuda(x1, x2, p=2.0):
    dname = _jittor_dtype_name(x1.dtype)
    batch_shape = tuple(int(s) for s in x1.shape[:-2])
    b = prod(batch_shape) if batch_shape else 1
    m, d = int(x1.shape[-2]), int(x1.shape[-1])
    n = int(x2.shape[-2])
    a = (x1 if x1._storage_is_contiguous() else x1.contiguous()).reshape(b, m, d)
    c = (x2 if x2._storage_is_contiguous() else x2.contiguous()).reshape(b, n, d)
    kernel = _cdist_l2_kernel(dname)
    out = kernel((b, m, n), x1.dtype, [a, c])
    if x1.ndim != 3:
        out = out.reshape(*batch_shape, m, n)
    return _stop_grad_outputs(out)
