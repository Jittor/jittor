"""Fused tiled CUDA kernel for Euclidean pairwise distance (`cdist`, p=2)."""

from math import prod

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad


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
    if _jittor_dtype_name(x1.dtype) != "float32" or _jittor_dtype_name(x2.dtype) != "float32":
        return False
    if _output_requires_grad((x1, x2)):
        return False
    m, n, d = int(x1.shape[-2]), int(x2.shape[-2]), int(x1.shape[-1])
    b = prod(int(s) for s in x1.shape[:-2]) if x1.ndim > 2 else 1
    return b > 0 and m > 0 and n > 0 and d > 0 and ((m + 31) // 32) <= 65535


_CDIST_HEADER = r"""
__global__ static void jt_cdist_l2_f32(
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
                sa[r][k] = (gr < M) ? ap[gr * D + k] : 0.0f;
            }
            for (int idx = tid; idx < BN * d_int; idx += 256) {
                int c = idx / d_int;
                int k = idx % d_int;
                int gc = blockIdx.x * BN + c;
                sb[c][k] = (gc < N) ? bp[gc * D + k] : 0.0f;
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
                    sa[r][k] = (gr < M) ? ap[gr * D + k0 + k] : 0.0f;
                }
                for (int idx = tid; idx < BN * k_lim; idx += 256) {
                    int c = idx / k_lim;
                    int k = idx % k_lim;
                    int gc = blockIdx.x * BN + c;
                    sb[c][k] = (gc < N) ? bp[gc * D + k0 + k] : 0.0f;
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
            if (c0 < N) op[r0 * N + c0] = sqrtf(acc00);
            if (c1 < N) op[r0 * N + c1] = sqrtf(acc01);
        }
        if (r1 < M) {
            if (c0 < N) op[r1 * N + c0] = sqrtf(acc10);
            if (c1 < N) op[r1 * N + c1] = sqrtf(acc11);
        }
    }
}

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
    const int row = blockIdx.y * BM, col = blockIdx.x * BN;
    // Eight lanes cover one row. Each thread loads two rows of each input.
    const int lane_row = tid >> 3;
    const int lane_k = (tid & 7) << 2;

    for (int64_t batch = blockIdx.z; batch < B; batch += gridDim.z) {
        const float* ap = a + batch * M * D;
        const float* bp = b + batch * N * D;
        float acc[4][4] = {};
        for (int64_t k0 = 0; k0 < D; k0 += BK) {
            const int limit = D - k0 < BK ? int(D - k0) : BK;
            #pragma unroll
            for (int i = 0; i < BM; i += 32) {
                const int r = lane_row + i;
                const int64_t k = k0 + lane_k;
                const float4 va = row + r < M && lane_k < limit
                    ? *reinterpret_cast<const float4*>(ap + (row + r) * D + k)
                    : make_float4(0, 0, 0, 0);
                const float4 vb = col + r < N && lane_k < limit
                    ? *reinterpret_cast<const float4*>(bp + (col + r) * D + k)
                    : make_float4(0, 0, 0, 0);
                // Padding removes bank conflicts when reading a column.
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
                if (r < M && c < N) op[r * N + c] = sqrtf(acc[i][j]);
            }
        }
    }
}
"""

_CDIST_SRC = r"""
const int64_t B = in0_shape0;
const int64_t M = in0_shape1;
const int64_t D = in0_shape2;
const int64_t N = in1_shape1;
const dim3 block(16, 16);
const unsigned batches = (unsigned)(B < 65535 ? B : 65535);
const int64_t rows = (M + 63) / 64, cols = (N + 63) / 64;
// A single 64x64 CTA would starve small problems of parallelism.
if (M >= 64 && N >= 64 && D >= 32 && (D & 3) == 0 &&
    cols <= 65535 && batches * rows * cols >= 64 &&
    ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)) & 15) == 0) {
    const dim3 grid((unsigned)cols, (unsigned)rows, batches);
    jt_cdist_l2_f32_64x64<<<grid, block>>>(
        in0_p, in1_p, out0_p, B, M, N, D);
} else {
    const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), batches);
    jt_cdist_l2_f32<<<grid, block>>>(
        in0_p, in1_p, out0_p, B, M, N, D);
}
CHECK(0 == cudaGetLastError());
"""


def cdist_l2_cuda(x1, x2, p=2.0):
    import jittor as jt
    batch_shape = tuple(int(s) for s in x1.shape[:-2])
    b = prod(batch_shape) if batch_shape else 1
    m, d = int(x1.shape[-2]), int(x1.shape[-1])
    n = int(x2.shape[-2])
    a = x1.contiguous().reshape(b, m, d)
    c = x2.contiguous().reshape(b, n, d)
    out = jt.code((b, m, n), jt.float32, [a, c],
                  cuda_header=_CDIST_HEADER, cuda_src=_CDIST_SRC, backend="cuda")
    if x1.ndim != 3:
        out = out.reshape(*batch_shape, m, n)
    return out
