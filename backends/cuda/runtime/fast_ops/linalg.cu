// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Native CUDA batched FP32 linear algebra (solve, inv, det, slogdet, cholesky, qr, svd):
// single-launch shared-memory kernels + lazy dlopen cuSOLVER fallback (zero CuPy dependency).
#include <atomic>
#include <climits>
#include <dlfcn.h>
#include <vector>
#include "common.cuh"

namespace jittor {
using namespace fast_ops_detail;
namespace {

__global__ __launch_bounds__(256) void k_solve_batched_lu_f32(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ X,
    int N, int K, int* __restrict__ singular_flag
) {
    extern __shared__ float smem[];
    const int lda = N + 1;
    float* sA = smem;
    float* sB = smem + N * lda;
    __shared__ float s_piv_val[8];
    __shared__ int s_piv_row[8];
    __shared__ int s_best_row;
    __shared__ float s_inv_piv;
    __shared__ int s_zero_piv;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float* Ab = A + static_cast<int64_t>(b) * N * N;
    const float* Bb = B + static_cast<int64_t>(b) * N * K;
    float* Xb = X + static_cast<int64_t>(b) * N * K;

    for (int idx = tid; idx < N * N; idx += 256) {
        int r = idx / N;
        int c = idx - r * N;
        sA[r * lda + c] = Ab[idx];
    }
    for (int idx = tid; idx < N * K; idx += 256) {
        sB[idx] = Bb[idx];
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        // Find partial pivot in column k across rows [k, N)
        float max_v = -1.0f;
        int max_r = k;
        for (int r = k + tid; r < N; r += 256) {
            float av = ::fabsf(sA[r * lda + k]);
            if (isnan(av) ? !isnan(max_v) : (!isnan(max_v) && av > max_v)) {
                max_v = av;
                max_r = r;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, max_v, off);
            int orow = __shfl_down_sync(0xffffffffu, max_r, off);
            bool take = isnan(ov)
                ? (!isnan(max_v) || orow < max_r)
                : (!isnan(max_v) && (ov > max_v || (ov == max_v && orow < max_r)));
            if (take) { max_v = ov; max_r = orow; }
        }
        if (lane == 0) { s_piv_val[wid] = max_v; s_piv_row[wid] = max_r; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_piv_val[0];
            int br = s_piv_row[0];
            for (int w = 1; w < 8; ++w) {
                float wv = s_piv_val[w];
                int wr = s_piv_row[w];
                bool take = isnan(wv)
                    ? (!isnan(bv) || wr < br)
                    : (!isnan(bv) && (wv > bv || (wv == bv && wr < br)));
                if (take) {
                    bv = wv;
                    br = wr;
                }
            }
            s_best_row = br;
            float pv = sA[br * lda + k];
            if (pv == 0.0f) {
                atomicMin(singular_flag, b);
                s_zero_piv = 1;
                s_inv_piv = 0.0f;
            } else {
                s_zero_piv = 0;
                s_inv_piv = 1.0f / pv;
            }
        }
        __syncthreads();
        if (s_zero_piv) return;
        float inv_piv = s_inv_piv;
        int piv = s_best_row;
        if (piv != k) {
            for (int c = k + tid; c < N; c += 256) {
                float t = sA[k * lda + c];
                sA[k * lda + c] = sA[piv * lda + c];
                sA[piv * lda + c] = t;
            }
            for (int j = tid; j < K; j += 256) {
                float t = sB[k * K + j];
                sB[k * K + j] = sB[piv * K + j];
                sB[piv * K + j] = t;
            }
            __syncthreads();
        }
        // Eliminate rows r = k+1 .. N-1 in parallel across 8 warps (1 warp per row)
        for (int r = k + 1 + wid; r < N; r += 8) {
            float factor = sA[r * lda + k] * inv_piv;
            for (int c = k + 1 + lane; c < N; c += 32) {
                sA[r * lda + c] = ::fmaf(-factor, sA[k * lda + c], sA[r * lda + c]);
            }
            for (int j = lane; j < K; j += 32) {
                sB[r * K + j] = ::fmaf(-factor, sB[k * K + j], sB[r * K + j]);
            }
        }
        __syncthreads();
    }

    // Back-substitution: U * X = Y
    for (int k = N - 1; k >= 0; --k) {
        float inv_d = 1.0f / sA[k * lda + k];
        for (int j = tid; j < K; j += 256) {
            sB[k * K + j] *= inv_d;
        }
        __syncthreads();
        for (int r = wid; r < k; r += 8) {
            float aik = sA[r * lda + k];
            for (int j = lane; j < K; j += 32) {
                sB[r * K + j] = ::fmaf(-aik, sB[k * K + j], sB[r * K + j]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < N * K; idx += 256) {
        Xb[idx] = sB[idx];
    }
}

} // namespace

namespace {

__global__ __launch_bounds__(512) void k_inv_batched_lu_f32(
    const float* __restrict__ A, float* __restrict__ out,
    int N, int* __restrict__ singular_flag
) {
    extern __shared__ float smem[];
    const int lda = N + 1;
    float* sA = smem;
    float* sB = smem + N * lda;
    __shared__ int s_best_row;
    __shared__ float s_inv_piv;
    __shared__ int s_zero_piv;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int NN = N * N;

    const float* Ab = A + static_cast<int64_t>(b) * NN;
    float* Ob = out + static_cast<int64_t>(b) * NN;

    for (int idx = tid; idx < NN; idx += 512) {
        int r = idx / N;
        int c = idx - r * N;
        sA[r * lda + c] = Ab[idx];
        sB[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        if (tid < 32) {
            float max_v = -1.0f;
            int max_r = k;
            for (int r = k + lane; r < N; r += 32) {
                float av = ::fabsf(sA[r * lda + k]);
                if (isnan(av) ? !isnan(max_v) : (!isnan(max_v) && av > max_v)) {
                    max_v = av;
                    max_r = r;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, max_v, off);
                int orow = __shfl_down_sync(0xffffffffu, max_r, off);
                bool take = isnan(ov)
                    ? (!isnan(max_v) || orow < max_r)
                    : (!isnan(max_v) && (ov > max_v || (ov == max_v && orow < max_r)));
                if (take) { max_v = ov; max_r = orow; }
            }
            if (lane == 0) {
                s_best_row = max_r;
                float pv = sA[max_r * lda + k];
                if (pv == 0.0f) {
                    atomicMin(singular_flag, b);
                    s_zero_piv = 1;
                    s_inv_piv = 0.0f;
                } else {
                    s_zero_piv = 0;
                    s_inv_piv = 1.0f / pv;
                }
            }
        }
        __syncthreads();
        if (s_zero_piv) return;
        float inv_piv = s_inv_piv;
        int piv = s_best_row;
        if (piv != k) {
            for (int c = k + tid; c < N; c += 512) {
                float t = sA[k * lda + c];
                sA[k * lda + c] = sA[piv * lda + c];
                sA[piv * lda + c] = t;
            }
            for (int j = tid; j < N; j += 512) {
                float t = sB[k * N + j];
                sB[k * N + j] = sB[piv * N + j];
                sB[piv * N + j] = t;
            }
            __syncthreads();
        }
        for (int r = k + 1 + wid; r < N; r += 16) {
            float factor = sA[r * lda + k] * inv_piv;
            for (int c = k + 1 + lane; c < N; c += 32) {
                sA[r * lda + c] = ::fmaf(-factor, sA[k * lda + c], sA[r * lda + c]);
            }
            for (int j = lane; j < N; j += 32) {
                sB[r * N + j] = ::fmaf(-factor, sB[k * N + j], sB[r * N + j]);
            }
        }
        __syncthreads();
    }

    for (int k = N - 1; k >= 0; --k) {
        float inv_d = 1.0f / sA[k * lda + k];
        for (int j = tid; j < N; j += 512) {
            sB[k * N + j] *= inv_d;
        }
        __syncthreads();
        for (int r = wid; r < k; r += 16) {
            float f = sA[r * lda + k];
            for (int j = lane; j < N; j += 32) {
                sB[r * N + j] = ::fmaf(-f, sB[k * N + j], sB[r * N + j]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < NN; idx += 512) {
        Ob[idx] = sB[idx];
    }
}

__global__ __launch_bounds__(512) void k_det_slogdet_batched_lu_f32(
    const float* __restrict__ A,
    float* __restrict__ out_det, float* __restrict__ out_sign, float* __restrict__ out_logabs,
    int N
) {
    extern __shared__ float smem[];
    const int lda = N + 1;
    float* sA = smem;
    __shared__ int s_best_row;
    __shared__ float s_inv_piv;
    __shared__ int s_parity;
    __shared__ int s_singular;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int NN = N * N;

    const float* Ab = A + static_cast<int64_t>(b) * NN;
    __shared__ int s_has_nan;
    if (tid == 0) { s_parity = 0; s_singular = 0; s_has_nan = 0; }
    __syncthreads();

    for (int idx = tid; idx < NN; idx += 512) {
        int r = idx / N;
        int c = idx - r * N;
        float v = Ab[idx];
        if (isnan(v)) s_has_nan = 1;
        sA[r * lda + c] = v;
    }
    __syncthreads();
    if (s_has_nan) {
        if (tid == 0) {
            if (out_det) out_det[b] = CUDART_NAN_F;
            if (out_sign) out_sign[b] = CUDART_NAN_F;
            if (out_logabs) out_logabs[b] = CUDART_NAN_F;
        }
        return;
    }

    for (int k = 0; k < N; ++k) {
        if (tid < 32) {
            float max_v = -1.0f;
            int max_r = k;
            for (int r = k + lane; r < N; r += 32) {
                float av = ::fabsf(sA[r * lda + k]);
                if (isnan(av) ? !isnan(max_v) : (!isnan(max_v) && av > max_v)) {
                    max_v = av;
                    max_r = r;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, max_v, off);
                int orow = __shfl_down_sync(0xffffffffu, max_r, off);
                bool take = isnan(ov)
                    ? (!isnan(max_v) || orow < max_r)
                    : (!isnan(max_v) && (ov > max_v || (ov == max_v && orow < max_r)));
                if (take) { max_v = ov; max_r = orow; }
            }
            if (lane == 0) {
                s_best_row = max_r;
                if (max_r != k) s_parity ^= 1;
                float pv = sA[max_r * lda + k];
                if (pv == 0.0f) {
                    s_singular = 1;
                    s_inv_piv = 0.0f;
                } else if (!isfinite(pv)) {
                    s_singular = 2;
                    s_inv_piv = 0.0f;
                } else {
                    s_inv_piv = 1.0f / pv;
                }
            }
        }
        __syncthreads();
        if (s_singular != 0) break;
        int piv = s_best_row;
        if (piv != k) {
            for (int c = k + tid; c < N; c += 512) {
                float t = sA[k * lda + c];
                sA[k * lda + c] = sA[piv * lda + c];
                sA[piv * lda + c] = t;
            }
            __syncthreads();
        }
        float inv_piv = s_inv_piv;
        for (int r = k + 1 + wid; r < N; r += 16) {
            float factor = sA[r * lda + k] * inv_piv;
            for (int c = k + 1 + lane; c < N; c += 32) {
                sA[r * lda + c] = ::fmaf(-factor, sA[k * lda + c], sA[r * lda + c]);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_singular == 1) {
            if (out_det) out_det[b] = 0.0f;
            if (out_sign) out_sign[b] = 0.0f;
            if (out_logabs) out_logabs[b] = -CUDART_INF_F;
        } else if (s_singular == 2) {
            if (out_det) out_det[b] = CUDART_NAN_F;
            if (out_sign) out_sign[b] = CUDART_NAN_F;
            if (out_logabs) out_logabs[b] = CUDART_NAN_F;
        } else {
            int sign = s_parity ? -1 : 1;
            double logabs = 0.0;
            double prod = static_cast<double>(sign);
            for (int k = 0; k < N; ++k) {
                double d = static_cast<double>(sA[k * lda + k]);
                prod *= d;
                if (d < 0.0) { sign = -sign; d = -d; }
                logabs += ::log(d);
            }
            if (isnan(prod) || isnan(logabs)) {
                if (out_det) out_det[b] = CUDART_NAN_F;
                if (out_sign) out_sign[b] = CUDART_NAN_F;
                if (out_logabs) out_logabs[b] = CUDART_NAN_F;
            } else {
                if (out_det) out_det[b] = static_cast<float>(prod);
                if (out_sign) out_sign[b] = static_cast<float>(sign);
                if (out_logabs) out_logabs[b] = static_cast<float>(logabs);
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_cholesky_batched_f32(
    const float* __restrict__ A, float* __restrict__ L,
    int N, int* __restrict__ fail_flag
) {
    extern __shared__ float smem[];
    const int lda = N + 1;
    float* sL = smem;
    __shared__ float s_inv_piv;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int NN = N * N;

    const float* Ab = A + static_cast<int64_t>(b) * NN;
    float* Lb = L + static_cast<int64_t>(b) * NN;

    for (int idx = tid; idx < NN; idx += 256) {
        int r = idx / N;
        int c = idx - r * N;
        sL[r * lda + c] = (c <= r) ? Ab[idx] : 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        if (tid == 0) {
            float d = sL[k * lda + k];
            if (!(d > 0.0f) || !isfinite(d)) {
                atomicMin(fail_flag, b);
                s_inv_piv = 0.0f;
            } else {
                float rd = ::sqrtf(d);
                sL[k * lda + k] = rd;
                s_inv_piv = 1.0f / rd;
            }
        }
        __syncthreads();
        float inv_piv = s_inv_piv;
        if (inv_piv == 0.0f) return;
        for (int r = k + 1 + tid; r < N; r += 256) {
            sL[r * lda + k] *= inv_piv;
        }
        __syncthreads();
        for (int r = k + 1 + wid; r < N; r += 8) {
            float lrk = sL[r * lda + k];
            for (int c = k + 1 + lane; c <= r; c += 32) {
                sL[r * lda + c] = ::fmaf(-lrk, sL[c * lda + k], sL[r * lda + c]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < NN; idx += 256) {
        int r = idx / N;
        int c = idx - r * N;
        Lb[idx] = sL[r * lda + c];
    }
}

// Householder QR with exact LAPACK SLARFG sign convention (beta = -copysign(norm, alpha))
__global__ __launch_bounds__(256) void k_qr_batched_f32(
    const float* __restrict__ A, float* __restrict__ Q, float* __restrict__ R,
    int M, int N, int mode_id
) {
    extern __shared__ float smem[];
    const int K = (M < N) ? M : N;
    const int q_cols = (mode_id == 1) ? M : K;
    const int r_rows = (mode_id == 1) ? M : K;
    const int ldr = N + 1;
    const int ldq = q_cols + 1;
    float* sR = smem;
    float* s_tau = sR + M * ldr;
    float* sQ = (mode_id == 2) ? nullptr : (s_tau + K);

    __shared__ float s_wsum[8];
    __shared__ float s_beta;
    __shared__ float s_inv_v0;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float* Ab = A + static_cast<int64_t>(b) * M * N;
    for (int idx = tid; idx < M * N; idx += 256) {
        int r = idx / N;
        int c = idx - r * N;
        sR[r * ldr + c] = Ab[idx];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float xnorm_sq = 0.0f;
        for (int r = k + 1 + tid; r < M; r += 256) {
            float v = sR[r * ldr + k];
            xnorm_sq = ::fmaf(v, v, xnorm_sq);
        }
        xnorm_sq = warp_allsum_f32(xnorm_sq);
        if (lane == 0) s_wsum[wid] = xnorm_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_wsum[w];
            float alpha = sR[k * ldr + k];
            float xnorm = ::sqrtf(tot);
            if (xnorm == 0.0f) {
                s_tau[k] = 0.0f;
                s_beta = alpha;
                s_inv_v0 = 0.0f;
            } else {
                float norm = ::hypotf(alpha, xnorm);
                float beta = (alpha >= 0.0f) ? -norm : norm;
                float v0 = alpha - beta;
                s_tau[k] = (beta - alpha) / beta;
                s_beta = beta;
                s_inv_v0 = 1.0f / v0;
            }
        }
        __syncthreads();
        float tau = s_tau[k];
        if (tau != 0.0f) {
            float inv_v0 = s_inv_v0;
            for (int r = k + 1 + tid; r < M; r += 256) {
                sR[r * ldr + k] *= inv_v0;
            }
            if (tid == 0) sR[k * ldr + k] = s_beta;
            __syncthreads();
            for (int c = k + 1 + wid; c < N; c += 8) {
                float dot = (lane == 0) ? sR[k * ldr + c] : 0.0f;
                for (int r = k + 1 + lane; r < M; r += 32) {
                    dot = ::fmaf(sR[r * ldr + k], sR[r * ldr + c], dot);
                }
                dot = warp_allsum_f32(dot);
                float sc = tau * dot;
                if (lane == 0) sR[k * ldr + c] -= sc;
                for (int r = k + 1 + lane; r < M; r += 32) {
                    sR[r * ldr + c] = ::fmaf(-sc, sR[r * ldr + k], sR[r * ldr + c]);
                }
            }
            __syncthreads();
        }
    }

    float* Rb = R + static_cast<int64_t>(b) * r_rows * N;
    for (int idx = tid; idx < r_rows * N; idx += 256) {
        int r = idx / N;
        int c = idx - r * N;
        Rb[idx] = (c >= r) ? sR[r * ldr + c] : 0.0f;
    }

    if (mode_id != 2) {
        for (int idx = tid; idx < M * q_cols; idx += 256) {
            int r = idx / q_cols;
            int c = idx - r * q_cols;
            sQ[r * ldq + c] = (r == c) ? 1.0f : 0.0f;
        }
        __syncthreads();
        for (int k = K - 1; k >= 0; --k) {
            float tau = s_tau[k];
            if (tau == 0.0f) continue;
            for (int c = k + wid; c < q_cols; c += 8) {
                float dot = (lane == 0) ? sQ[k * ldq + c] : 0.0f;
                for (int r = k + 1 + lane; r < M; r += 32) {
                    dot = ::fmaf(sR[r * ldr + k], sQ[r * ldq + c], dot);
                }
                dot = warp_allsum_f32(dot);
                float sc = tau * dot;
                if (lane == 0) sQ[k * ldq + c] -= sc;
                for (int r = k + 1 + lane; r < M; r += 32) {
                    sQ[r * ldq + c] = ::fmaf(-sc, sR[r * ldr + k], sQ[r * ldq + c]);
                }
            }
            __syncthreads();
        }
        float* Qb = Q + static_cast<int64_t>(b) * M * q_cols;
        for (int idx = tid; idx < M * q_cols; idx += 256) {
            int r = idx / q_cols;
            int c = idx - r * q_cols;
            Qb[idx] = sQ[r * ldq + c];
        }
    }
}

// Parallel One-Sided Hestenes-Jacobi SVD (M >= N) with 32-warp circle-method round-robin pairing
__global__ __launch_bounds__(1024, 1) void k_svd_jacobi_batched_f32(
    const float* __restrict__ A,
    float* __restrict__ U, float* __restrict__ S, float* __restrict__ Vh,
    int M, int N, int* __restrict__ fallback_flag
) {
    extern __shared__ float smem[];
    const int ldu = M + 1;
    const int ldv = N + 1;
    float* sU = smem;                     // column-major [N][ldu]
    float* sV = sU + N * ldu;             // column-major [N][ldv]
    float* s_sigma = sV + N * ldv;        // [N]
    int* s_perm = reinterpret_cast<int*>(s_sigma + N); // [N]
    __shared__ int s_rotated;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float* Ab = A + static_cast<int64_t>(b) * M * N;
    for (int idx = tid; idx < M * N; idx += 1024) {
        int r = idx / N;
        int c = idx - r * N;
        sU[c * ldu + r] = Ab[idx];
    }
    for (int idx = tid; idx < N * N; idx += 1024) {
        int r = idx / N;
        int c = idx - r * N;
        sV[c * ldv + r] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int n_even = (N + 1) & ~1;
    const int half = n_even >> 1;
    const int n_rounds = n_even - 1;
    constexpr int MAX_SWEEPS = 24;
    bool converged = false;

    for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        if (tid == 0) s_rotated = 0;
        __syncthreads();
        for (int rd = 0; rd < n_rounds; ++rd) {
            for (int i = wid; i < half; i += 32) {
                int p, q;
                if (i == 0) {
                    p = 0;
                    q = 1 + (rd % n_rounds);
                } else {
                    p = 1 + ((rd + i) % n_rounds);
                    q = 1 + ((rd + n_rounds - i) % n_rounds);
                }
                if (p >= N || q >= N) continue;
                if (p > q) { int tmp = p; p = q; q = tmp; }

                float* up_col = sU + p * ldu;
                float* uq_col = sU + q * ldu;
                double a = 0.0, bb = 0.0, c = 0.0;
                float up0 = 0.0f, up1 = 0.0f, uq0 = 0.0f, uq1 = 0.0f;
                if (M <= 64) {
                    if (lane < M) {
                        up0 = up_col[lane];
                        uq0 = uq_col[lane];
                        double d0 = static_cast<double>(up0);
                        double d1 = static_cast<double>(uq0);
                        a += d0 * d0;
                        bb += d1 * d1;
                        c += d0 * d1;
                    }
                    if (lane + 32 < M) {
                        up1 = up_col[lane + 32];
                        uq1 = uq_col[lane + 32];
                        double d0 = static_cast<double>(up1);
                        double d1 = static_cast<double>(uq1);
                        a += d0 * d0;
                        bb += d1 * d1;
                        c += d0 * d1;
                    }
                } else {
                    for (int r = lane; r < M; r += 32) {
                        double up = static_cast<double>(up_col[r]);
                        double uq = static_cast<double>(uq_col[r]);
                        a += up * up;
                        bb += uq * uq;
                        c += up * uq;
                    }
                }
                a = warp_allsum_f64(a);
                bb = warp_allsum_f64(bb);
                c = warp_allsum_f64(c);

                double prod_norm = ::sqrt(a * bb);
                double abs_c = ::fabs(c);
                int do_rot = (abs_c > 1.0e-7 * prod_norm) ? 1 : 0;
                if (do_rot) {
                    float cs = 1.0f, sn = 0.0f;
                    if (lane == 0) {
                        if (abs_c > 2.0e-7 * prod_norm) s_rotated = 1;
                        double tau = (bb - a) / (2.0 * c);
                        double abs_tau = ::fabs(tau);
                        double t = (abs_tau > 1e12)
                            ? (0.5 / tau)
                            : ((tau >= 0.0 ? 1.0 : -1.0) / (abs_tau + ::sqrt(abs_tau * abs_tau + 1.0)));
                        double dcs = 1.0 / ::sqrt(t * t + 1.0);
                        double dsn = t * dcs;
                        cs = static_cast<float>(dcs);
                        sn = static_cast<float>(dsn);
                    }
                    cs = __shfl_sync(0xffffffffu, cs, 0);
                    sn = __shfl_sync(0xffffffffu, sn, 0);
                    if (M <= 64) {
                        if (lane < M) {
                            up_col[lane] = ::fmaf(cs, up0, -sn * uq0);
                            uq_col[lane] = ::fmaf(sn, up0,  cs * uq0);
                        }
                        if (lane + 32 < M) {
                            up_col[lane + 32] = ::fmaf(cs, up1, -sn * uq1);
                            uq_col[lane + 32] = ::fmaf(sn, up1,  cs * uq1);
                        }
                    } else {
                        for (int r = lane; r < M; r += 32) {
                            float up = up_col[r];
                            float uq = uq_col[r];
                            up_col[r] = ::fmaf(cs, up, -sn * uq);
                            uq_col[r] = ::fmaf(sn, up,  cs * uq);
                        }
                    }
                    float* vp_col = sV + p * ldv;
                    float* vq_col = sV + q * ldv;
                    if (N <= 64) {
                        if (lane < N) {
                            float vp = vp_col[lane];
                            float vq = vq_col[lane];
                            vp_col[lane] = ::fmaf(cs, vp, -sn * vq);
                            vq_col[lane] = ::fmaf(sn, vp,  cs * vq);
                        }
                        if (lane + 32 < N) {
                            float vp = vp_col[lane + 32];
                            float vq = vq_col[lane + 32];
                            vp_col[lane + 32] = ::fmaf(cs, vp, -sn * vq);
                            vq_col[lane + 32] = ::fmaf(sn, vp,  cs * vq);
                        }
                    } else {
                        for (int r = lane; r < N; r += 32) {
                            float vp = vp_col[r];
                            float vq = vq_col[r];
                            vp_col[r] = ::fmaf(cs, vp, -sn * vq);
                            vq_col[r] = ::fmaf(sn, vp,  cs * vq);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (s_rotated == 0) {
            converged = true;
            break;
        }
    }

    for (int j = wid; j < N; j += 32) {
        float norm_sq = 0.0f;
        for (int r = lane; r < M; r += 32) {
            float v = sU[j * ldu + r];
            norm_sq = ::fmaf(v, v, norm_sq);
        }
        norm_sq = warp_allsum_f32(norm_sq);
        if (lane == 0) {
            s_sigma[j] = ::sqrtf(norm_sq);
            s_perm[j] = j;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 1; i < N; ++i) {
            float key_s = s_sigma[i];
            int key_p = s_perm[i];
            int j = i - 1;
            while (j >= 0 && s_sigma[j] < key_s) {
                s_sigma[j + 1] = s_sigma[j];
                s_perm[j + 1] = s_perm[j];
                --j;
            }
            s_sigma[j + 1] = key_s;
            s_perm[j + 1] = key_p;
        }
        float max_s = s_sigma[0];
        float min_s = s_sigma[N - 1];
        if (!converged || !isfinite(max_s) || max_s == 0.0f || min_s <= 1e-6f * max_s) {
            atomicExch(fallback_flag, 1);
            s_rotated = 1;
        } else {
            s_rotated = 0;
        }
    }
    __syncthreads();
    if (s_rotated != 0) return;

    float* Ub = U + static_cast<int64_t>(b) * M * N;
    float* Sb = S + static_cast<int64_t>(b) * N;
    float* Vhb = Vh + static_cast<int64_t>(b) * N * N;

    for (int k = tid; k < N; k += 1024) {
        Sb[k] = s_sigma[k];
    }
    for (int idx = tid; idx < M * N; idx += 1024) {
        int r = idx / N;
        int k = idx - r * N;
        int j = s_perm[k];
        Ub[idx] = sU[j * ldu + r] / s_sigma[k];
    }
    for (int idx = tid; idx < N * N; idx += 1024) {
        int k = idx / N;
        int c = idx - k * N;
        int j = s_perm[k];
        Vhb[idx] = sV[j * ldv + c];
    }
}

// ---- cuSOLVER helper kernels (large / rectangular / rank-deficient fallback) ----
__global__ void k_set_identity_f32(float* __restrict__ dst, int N) {
    int64_t total = static_cast<int64_t>(N) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int r = static_cast<int>(idx / N);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
        dst[idx] = (r == c) ? 1.0f : 0.0f;
    }
}

__global__ void k_tril_zero_upper_f32(float* __restrict__ mat, int N) {
    int64_t total = static_cast<int64_t>(N) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int r = static_cast<int>(idx / N);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
        if (c > r) mat[idx] = 0.0f;
    }
}

__global__ void k_transpose_2d_f32(
    const float* __restrict__ src, float* __restrict__ dst, int rows, int cols
) {
    int64_t total = static_cast<int64_t>(rows) * cols;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int r = static_cast<int>(idx / cols);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * cols);
        dst[static_cast<int64_t>(c) * rows + r] = src[idx];
    }
}

__global__ void k_extract_upper_r_colmajor_f32(
    const float* __restrict__ qr_cm, float* __restrict__ R_rm, int M, int N, int r_rows
) {
    int64_t total = static_cast<int64_t>(r_rows) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int r = static_cast<int>(idx / N);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
        R_rm[idx] = (c >= r) ? qr_cm[static_cast<int64_t>(c) * M + r] : 0.0f;
    }
}

__global__ __launch_bounds__(256) void k_check_nonfinite_batched_f32(
    const float* __restrict__ A, int64_t mat_elems, int64_t total_elems,
    int* __restrict__ first_bad_batch
) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (!isfinite(A[idx])) {
            atomicMin(first_bad_batch, static_cast<int>(idx / mat_elems));
        }
    }
}

__global__ __launch_bounds__(256) void k_lu_piv_to_det_slogdet_f32(
    const float* __restrict__ lu, const int* __restrict__ ipiv, const int* __restrict__ info,
    int N, float* __restrict__ out_det, float* __restrict__ out_sign, float* __restrict__ out_logabs
) {
    __shared__ int s_has_nan;
    if (threadIdx.x == 0) s_has_nan = 0;
    __syncthreads();
    const int64_t nn = static_cast<int64_t>(N) * N;
    for (int64_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
        if (isnan(lu[idx])) {
            s_has_nan = 1;
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (s_has_nan) {
        if (out_det) *out_det = CUDART_NAN_F;
        if (out_sign) *out_sign = CUDART_NAN_F;
        if (out_logabs) *out_logabs = CUDART_NAN_F;
        return;
    }
    if (*info > 0) {
        if (out_det) *out_det = 0.0f;
        if (out_sign) *out_sign = 0.0f;
        if (out_logabs) *out_logabs = -CUDART_INF_F;
        return;
    }
    int parity = 0;
    for (int i = 0; i < N; ++i) {
        if (ipiv[i] != i + 1) parity ^= 1;
    }
    int sign = parity ? -1 : 1;
    double logabs = 0.0;
    double prod = static_cast<double>(sign);
    for (int i = 0; i < N; ++i) {
        double d = static_cast<double>(lu[static_cast<int64_t>(i) * N + i]);
        if (d == 0.0) {
            if (out_det) *out_det = 0.0f;
            if (out_sign) *out_sign = 0.0f;
            if (out_logabs) *out_logabs = -CUDART_INF_F;
            return;
        }
        prod *= d;
        if (d < 0.0) { sign = -sign; d = -d; }
        logabs += ::log(d);
    }
    if (isnan(prod) || isnan(logabs)) {
        if (out_det) *out_det = CUDART_NAN_F;
        if (out_sign) *out_sign = CUDART_NAN_F;
        if (out_logabs) *out_logabs = CUDART_NAN_F;
    } else {
        if (out_det) *out_det = static_cast<float>(prod);
        if (out_sign) *out_sign = static_cast<float>(sign);
        if (out_logabs) *out_logabs = static_cast<float>(logabs);
    }
}

// ---- Lazy dlopen cuSOLVER (large / rectangular / rank-deficient CUDA linalg) ----
struct CusolverApi {
    using Handle = void*;
    using CreateFn = int(*)(Handle*);
    using SetStreamFn = int(*)(Handle, cudaStream_t);
    using SgetrfBufFn = int(*)(Handle, int, int, float*, int, int*);
    using SgetrfFn = int(*)(Handle, int, int, float*, int, float*, int*, int*);
    using SgetrsFn = int(*)(Handle, int, int, int, const float*, int, const int*, float*, int, int*);
    using SpotrfBufFn = int(*)(Handle, int, int, float*, int, int*);
    using SpotrfFn = int(*)(Handle, int, int, float*, int, float*, int, int*);
    using SgeqrfBufFn = int(*)(Handle, int, int, float*, int, int*);
    using SgeqrfFn = int(*)(Handle, int, int, float*, int, float*, float*, int, int*);
    using SorgqrBufFn = int(*)(Handle, int, int, int, const float*, int, const float*, int*);
    using SorgqrFn = int(*)(Handle, int, int, int, float*, int, const float*, float*, int, int*);
    using SgesvdBufFn = int(*)(Handle, int, int, int*);
    using SgesvdFn = int(*)(Handle, signed char, signed char, int, int,
                            float*, int, float*, float*, int, float*, int,
                            float*, int, float*, int*);
    using SgesvdaBufFn = int(*)(Handle, int, int, int, int,
                                const float*, int, long long,
                                const float*, long long,
                                const float*, int, long long,
                                const float*, int, long long,
                                int*, int);
    using SgesvdaFn = int(*)(Handle, int, int, int, int,
                             const float*, int, long long,
                             float*, long long,
                             float*, int, long long,
                             float*, int, long long,
                             float*, int, int*, double*, int);

    std::atomic<bool> initialized{false};
    bool ok = false;
    CreateFn create = nullptr;
    SetStreamFn set_stream = nullptr;
    SgetrfBufFn sgetrf_buf = nullptr;
    SgetrfFn sgetrf = nullptr;
    SgetrsFn sgetrs = nullptr;
    SpotrfBufFn spotrf_buf = nullptr;
    SpotrfFn spotrf = nullptr;
    SgeqrfBufFn sgeqrf_buf = nullptr;
    SgeqrfFn sgeqrf = nullptr;
    SorgqrBufFn sorgqr_buf = nullptr;
    SorgqrFn sorgqr = nullptr;
    SgesvdBufFn sgesvd_buf = nullptr;
    SgesvdFn sgesvd = nullptr;
    SgesvdaBufFn sgesvda_buf = nullptr;
    SgesvdaFn sgesvda = nullptr;
    Handle handles[16] = {};

    bool ensure_loaded() {
        if (initialized.load(std::memory_order_acquire)) return ok;
        std::lock_guard<std::mutex> lk(fast_ops_detail::lib_path_mutex());
        if (initialized.load(std::memory_order_relaxed)) return ok;
        auto load_syms = [&](void* lib) {
            create     = reinterpret_cast<CreateFn>(dlsym(lib, "cusolverDnCreate"));
            set_stream = reinterpret_cast<SetStreamFn>(dlsym(lib, "cusolverDnSetStream"));
            sgetrf_buf = reinterpret_cast<SgetrfBufFn>(dlsym(lib, "cusolverDnSgetrf_bufferSize"));
            sgetrf     = reinterpret_cast<SgetrfFn>(dlsym(lib, "cusolverDnSgetrf"));
            sgetrs     = reinterpret_cast<SgetrsFn>(dlsym(lib, "cusolverDnSgetrs"));
            spotrf_buf = reinterpret_cast<SpotrfBufFn>(dlsym(lib, "cusolverDnSpotrf_bufferSize"));
            spotrf     = reinterpret_cast<SpotrfFn>(dlsym(lib, "cusolverDnSpotrf"));
            sgeqrf_buf = reinterpret_cast<SgeqrfBufFn>(dlsym(lib, "cusolverDnSgeqrf_bufferSize"));
            sgeqrf     = reinterpret_cast<SgeqrfFn>(dlsym(lib, "cusolverDnSgeqrf"));
            sorgqr_buf = reinterpret_cast<SorgqrBufFn>(dlsym(lib, "cusolverDnSorgqr_bufferSize"));
            sorgqr     = reinterpret_cast<SorgqrFn>(dlsym(lib, "cusolverDnSorgqr"));
            sgesvd_buf = reinterpret_cast<SgesvdBufFn>(dlsym(lib, "cusolverDnSgesvd_bufferSize"));
            sgesvd     = reinterpret_cast<SgesvdFn>(dlsym(lib, "cusolverDnSgesvd"));
            sgesvda_buf = reinterpret_cast<SgesvdaBufFn>(dlsym(lib, "cusolverDnSgesvdaStridedBatched_bufferSize"));
            sgesvda     = reinterpret_cast<SgesvdaFn>(dlsym(lib, "cusolverDnSgesvdaStridedBatched"));
        };
        load_syms(RTLD_DEFAULT);
        if (!create || !set_stream || !sgetrf || !spotrf || !sgeqrf || !sgesvd) {
            static const char* kNames[] = {"libcusolver.so.12", "libcusolver.so.11", "libcusolver.so.13", "libcusolver.so"};
            void* lib = fast_ops_detail::try_open_shared_lib(fast_ops_detail::registered_lib_path(2), kNames, 4);
            if (lib) load_syms(lib);
        }
        ok = (create && set_stream && sgetrf_buf && sgetrf && sgetrs &&
              spotrf_buf && spotrf && sgeqrf_buf && sgeqrf && sorgqr_buf && sorgqr &&
              sgesvd_buf && sgesvd);
        if (ok) initialized.store(true, std::memory_order_release);
        return ok;
    }

    Handle get_handle(int dev_id, cudaStream_t stream) {
        if (dev_id < 0 || dev_id >= 16 || !ensure_loaded()) return nullptr;
        if (!handles[dev_id]) {
            std::lock_guard<std::mutex> lk(fast_ops_detail::lib_path_mutex());
            if (!handles[dev_id]) {
                Handle h = nullptr;
                if (create(&h) != 0 || !h) return nullptr;
                handles[dev_id] = h;
            }
        }
        if (set_stream(handles[dev_id], stream) != 0) return nullptr;
        return handles[dev_id];
    }
};

static CusolverApi g_cusolver;

__global__ __launch_bounds__(256) void k_transpose_batched_2d_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    int batch, int R, int C
) {
    const int64_t RC = static_cast<int64_t>(R) * C;
    const int64_t total = static_cast<int64_t>(batch) * RC;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t b = idx / RC;
        const int64_t rem = idx - b * RC;
        const int r = static_cast<int>(rem / C);
        const int c = static_cast<int>(rem - static_cast<int64_t>(r) * C);
        dst[b * RC + static_cast<int64_t>(c) * R + r] = src[idx];
    }
}

// Sanitize LU pivot/diagonal entries on device only when `sgetrf` reported a
// non-zero `devInfo`, so batched `sgetrs` never reads unvalidated pivots or
// divides by zero while preserving the single host sync per batch.
__global__ __launch_bounds__(256) void k_sanitize_lu_if_failed_f32(
    float* __restrict__ d_lu, int* __restrict__ d_ipiv, const int* __restrict__ d_info, int N
) {
    if (*d_info == 0) return;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        d_ipiv[i] = i + 1;
        d_lu[static_cast<int64_t>(i) * N + i] = 1.0f;
    }
}

static inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > (SIZE_MAX / a)) return false;
    out = a * b;
    return true;
}

static inline bool checked_align256_size(size_t n, size_t& out) {
    if (n > SIZE_MAX - 255u) return false;
    out = (n + 255u) & ~size_t(255u);
    return true;
}

static inline bool checked_add_size(size_t a, size_t b, size_t& out) {
    if (a > SIZE_MAX - b) return false;
    out = a + b;
    return true;
}

static inline bool checked_buf_bytes(size_t elems, size_t elem_size, size_t& out) {
    size_t raw = 0;
    return checked_mul_size(elems, elem_size, raw) && checked_align256_size(raw, out);
}

static inline bool checked_sum_sizes(std::initializer_list<size_t> parts, size_t& total) {
    total = 0;
    for (size_t s : parts) {
        if (!checked_add_size(total, s, total)) return false;
    }
    return true;
}

} // anonymous namespace

int cuda_fast_solve_batched_f32(
    int dev_id, const float* A, const float* B, float* X,
    int64_t batch, int64_t N, int64_t K
) {
    if (batch <= 0 || N <= 0 || K <= 0 || dev_id < 0 || dev_id >= 16) return 0;
    if (batch > 2147483647LL || N > 2147483647LL || K > 2147483647LL) return 0;
    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    if (N <= 128 && K <= 128 && batch <= 65535) {
        size_t smem_bytes = static_cast<size_t>(N * (N + 1) + N * K) * sizeof(float);
        if (smem_bytes <= 48000) {
            *sc.h_count = 0x7fffffff;
            checkCudaErrors(cudaMemcpyAsync(sc.d_count, sc.h_count, sizeof(int), cudaMemcpyHostToDevice, stream));
            k_solve_batched_lu_f32<<<static_cast<unsigned>(batch), 256, smem_bytes, stream>>>(
                A, B, X, static_cast<int>(N), static_cast<int>(K), sc.d_count);
            checkCudaErrors(cudaGetLastError());
            checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            return (*sc.h_count == 0x7fffffff) ? 1 : (-1 - *sc.h_count);
        }
    }
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int ni = static_cast<int>(N), ki = static_cast<int>(K);
    int lwork = 0;
    if (g_cusolver.sgetrf_buf(h, ni, ni, X, ni, &lwork) != 0) return 0;
    size_t nn_sz = 0, nk_sz = 0, mat_bytes = 0, rhs_bytes = 0, work_bytes = 0, ipiv_bytes = 0, info_bytes = 0, total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(N), static_cast<size_t>(N), nn_sz)
            || !checked_mul_size(static_cast<size_t>(N), static_cast<size_t>(K), nk_sz)
            || !checked_buf_bytes(nn_sz, sizeof(float), mat_bytes)
            || !checked_buf_bytes(nk_sz, sizeof(float), rhs_bytes)
            || !checked_buf_bytes(static_cast<size_t>(std::max(lwork, 1)), sizeof(float), work_bytes)
            || !checked_buf_bytes(static_cast<size_t>(N), sizeof(int), ipiv_bytes)
            || !checked_buf_bytes(static_cast<size_t>(batch) * 2u, sizeof(int), info_bytes)
            || !checked_sum_sizes({mat_bytes, rhs_bytes, work_bytes, ipiv_bytes, info_bytes}, total_bytes)) {
        return 0;
    }
    uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_bytes));
    if (!base) return 0;
    float* d_lu = reinterpret_cast<float*>(base);
    float* d_bcm = reinterpret_cast<float*>(base + mat_bytes);
    float* d_work = reinterpret_cast<float*>(base + mat_bytes + rhs_bytes);
    int* d_ipiv = reinterpret_cast<int*>(base + mat_bytes + rhs_bytes + work_bytes);
    int* d_info = reinterpret_cast<int*>(base + mat_bytes + rhs_bytes + work_bytes + ipiv_bytes);
    int64_t nn = N * N, nk = N * K;
    int64_t factorized = 0;
    int64_t solved = 0;
    bool api_failed = false;
    for (int64_t b = 0; b < batch; ++b) {
        checkCudaErrors(cudaMemcpyAsync(d_lu, A + b * nn, static_cast<size_t>(nn) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (g_cusolver.sgetrf(h, ni, ni, d_lu, ni, d_work, d_ipiv, d_info + 2 * b) != 0) {
            api_failed = true;
            break;
        }
        factorized = b + 1;
        k_sanitize_lu_if_failed_f32<<<1, 256, 0, stream>>>(d_lu, d_ipiv, d_info + 2 * b, ni);
        if (K == 1) {
            checkCudaErrors(cudaMemcpyAsync(X + b * nk, B + b * nk, static_cast<size_t>(nk) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (g_cusolver.sgetrs(h, 1 /*OP_T*/, ni, 1, d_lu, ni, d_ipiv, X + b * nk, ni, d_info + 2 * b + 1) != 0) {
                api_failed = true;
                break;
            }
            solved = b + 1;
        } else {
            k_transpose_2d_f32<<<grid_blocks(nk), 256, 0, stream>>>(B + b * nk, d_bcm, ni, ki);
            if (g_cusolver.sgetrs(h, 1 /*OP_T*/, ni, ki, d_lu, ni, d_ipiv, d_bcm, ni, d_info + 2 * b + 1) != 0) {
                api_failed = true;
                break;
            }
            solved = b + 1;
            k_transpose_2d_f32<<<grid_blocks(nk), 256, 0, stream>>>(d_bcm, X + b * nk, ki, ni);
        }
    }
    if (factorized > 0) {
        const size_t info_count = static_cast<size_t>(factorized) * 2u - (solved < factorized ? 1u : 0u);
        std::vector<int> h_info(info_count, 0);
        checkCudaErrors(cudaMemcpyAsync(
            h_info.data(), d_info, info_count * sizeof(int), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));
        for (int64_t b = 0; b < factorized; ++b) {
            int getrf_info = h_info[static_cast<size_t>(2 * b)];
            if (getrf_info != 0) return (getrf_info > 0) ? (-1 - static_cast<int>(b)) : 0;
            if (b < solved && h_info[static_cast<size_t>(2 * b + 1)] != 0) return 0;
        }
    }
    if (api_failed) return 0;
    checkCudaErrors(cudaGetLastError());
    return 1;
}

int cuda_fast_inv_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N
) {
    if (batch <= 0 || N <= 0 || dev_id < 0 || dev_id >= 16) return 0;
    if (batch > 2147483647LL || N > 2147483647LL) return 0;
    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    if (N <= 76 && batch <= 65535) {
        size_t smem_bytes = static_cast<size_t>(N * (N + 1) + N * N) * sizeof(float);
        if (smem_bytes <= 48000) {
            *sc.h_count = 0x7fffffff;
            checkCudaErrors(cudaMemcpyAsync(sc.d_count, sc.h_count, sizeof(int), cudaMemcpyHostToDevice, stream));
            k_inv_batched_lu_f32<<<static_cast<unsigned>(batch), 512, smem_bytes, stream>>>(
                A, out, static_cast<int>(N), sc.d_count);
            checkCudaErrors(cudaGetLastError());
            checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            return (*sc.h_count == 0x7fffffff) ? 1 : (-1 - *sc.h_count);
        }
    }
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int ni = static_cast<int>(N);
    int lwork = 0;
    if (g_cusolver.sgetrf_buf(h, ni, ni, out, ni, &lwork) != 0) return 0;
    size_t nn_sz = 0, mat_bytes = 0, work_bytes = 0, ipiv_bytes = 0, info_bytes = 0, total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(N), static_cast<size_t>(N), nn_sz)
            || !checked_buf_bytes(nn_sz, sizeof(float), mat_bytes)
            || !checked_buf_bytes(static_cast<size_t>(std::max(lwork, 1)), sizeof(float), work_bytes)
            || !checked_buf_bytes(static_cast<size_t>(N), sizeof(int), ipiv_bytes)
            || !checked_buf_bytes(static_cast<size_t>(batch) * 2u, sizeof(int), info_bytes)
            || !checked_sum_sizes({mat_bytes, work_bytes, ipiv_bytes, info_bytes}, total_bytes)) {
        return 0;
    }
    uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_bytes));
    if (!base) return 0;
    float* d_lu = reinterpret_cast<float*>(base);
    float* d_work = reinterpret_cast<float*>(base + mat_bytes);
    int* d_ipiv = reinterpret_cast<int*>(base + mat_bytes + work_bytes);
    int* d_info = reinterpret_cast<int*>(base + mat_bytes + work_bytes + ipiv_bytes);
    int64_t nn = N * N;
    int64_t factorized = 0;
    int64_t solved = 0;
    bool api_failed = false;
    for (int64_t b = 0; b < batch; ++b) {
        checkCudaErrors(cudaMemcpyAsync(d_lu, A + b * nn, static_cast<size_t>(nn) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (g_cusolver.sgetrf(h, ni, ni, d_lu, ni, d_work, d_ipiv, d_info + 2 * b) != 0) {
            api_failed = true;
            break;
        }
        factorized = b + 1;
        k_sanitize_lu_if_failed_f32<<<1, 256, 0, stream>>>(d_lu, d_ipiv, d_info + 2 * b, ni);
        float* ob = out + b * nn;
        k_set_identity_f32<<<grid_blocks(nn), 256, 0, stream>>>(ob, ni);
        if (g_cusolver.sgetrs(h, 0 /*N*/, ni, ni, d_lu, ni, d_ipiv, ob, ni, d_info + 2 * b + 1) != 0) {
            api_failed = true;
            break;
        }
        solved = b + 1;
    }
    if (factorized > 0) {
        const size_t info_count = static_cast<size_t>(factorized) * 2u - (solved < factorized ? 1u : 0u);
        std::vector<int> h_info(info_count, 0);
        checkCudaErrors(cudaMemcpyAsync(
            h_info.data(), d_info, info_count * sizeof(int), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));
        for (int64_t b = 0; b < factorized; ++b) {
            int getrf_info = h_info[static_cast<size_t>(2 * b)];
            if (getrf_info != 0) return (getrf_info > 0) ? (-1 - static_cast<int>(b)) : 0;
            if (b < solved && h_info[static_cast<size_t>(2 * b + 1)] != 0) return 0;
        }
    }
    if (api_failed) return 0;
    checkCudaErrors(cudaGetLastError());
    return 1;
}

int cuda_fast_det_slogdet_batched_f32(
    int dev_id, const float* A, float* out_det, float* out_sign, float* out_logabs,
    int64_t batch, int64_t N
) {
    if (batch <= 0 || N <= 0 || dev_id < 0 || dev_id >= 16) return 0;
    cudaStream_t stream = fast_ops_stream(dev_id);
    if (N <= 108 && batch <= 65535) {
        size_t smem_bytes = static_cast<size_t>(N * (N + 1)) * sizeof(float);
        if (smem_bytes <= 48000) {
            k_det_slogdet_batched_lu_f32<<<static_cast<unsigned>(batch), 512, smem_bytes, stream>>>(
                A, out_det, out_sign, out_logabs, static_cast<int>(N));
            checkCudaErrors(cudaGetLastError());
            return 1;
        }
    }
    if (N > 2147483647LL) return 0;
    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int ni = static_cast<int>(N);
    int lwork = 0;
    if (g_cusolver.sgetrf_buf(h, ni, ni, const_cast<float*>(A), ni, &lwork) != 0) return 0;
    size_t nn_sz = 0, mat_bytes = 0, work_bytes = 0, ipiv_bytes = 0, total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(N), static_cast<size_t>(N), nn_sz)
            || !checked_buf_bytes(nn_sz, sizeof(float), mat_bytes)
            || !checked_buf_bytes(static_cast<size_t>(std::max(lwork, 1)), sizeof(float), work_bytes)
            || !checked_buf_bytes(static_cast<size_t>(N), sizeof(int), ipiv_bytes)
            || !checked_sum_sizes({mat_bytes, work_bytes, ipiv_bytes}, total_bytes)) {
        return 0;
    }
    uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_bytes));
    if (!base) return 0;
    float* d_lu = reinterpret_cast<float*>(base);
    float* d_work = reinterpret_cast<float*>(base + mat_bytes);
    int* d_ipiv = reinterpret_cast<int*>(base + mat_bytes + work_bytes);
    int64_t nn = N * N;
    for (int64_t b = 0; b < batch; ++b) {
        checkCudaErrors(cudaMemcpyAsync(d_lu, A + b * nn, static_cast<size_t>(nn) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (g_cusolver.sgetrf(h, ni, ni, d_lu, ni, d_work, d_ipiv, sc.d_count) != 0) return 0;
        k_lu_piv_to_det_slogdet_f32<<<1, 256, 0, stream>>>(
            d_lu, d_ipiv, sc.d_count, ni,
            out_det ? (out_det + b) : nullptr,
            out_sign ? (out_sign + b) : nullptr,
            out_logabs ? (out_logabs + b) : nullptr);
    }
    checkCudaErrors(cudaGetLastError());
    return 1;
}

int cuda_fast_cholesky_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N
) {
    if (batch <= 0 || N <= 0 || dev_id < 0 || dev_id >= 16) return 0;
    if (batch > 2147483647LL || N > 2147483647LL) return 0;
    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    if (N <= 108 && batch <= 65535) {
        size_t smem_bytes = static_cast<size_t>(N * (N + 1)) * sizeof(float);
        if (smem_bytes <= 48000) {
            *sc.h_count = 0x7fffffff;
            checkCudaErrors(cudaMemcpyAsync(sc.d_count, sc.h_count, sizeof(int), cudaMemcpyHostToDevice, stream));
            k_cholesky_batched_f32<<<static_cast<unsigned>(batch), 256, smem_bytes, stream>>>(
                A, out, static_cast<int>(N), sc.d_count);
            checkCudaErrors(cudaGetLastError());
            checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            return (*sc.h_count == 0x7fffffff) ? 1 : (-1 - *sc.h_count);
        }
    }
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int ni = static_cast<int>(N);
    int lwork = 0;
    // Row-major lower-triangular L == col-major upper-triangular U = L^T (CUBLAS_FILL_MODE_UPPER = 1)
    if (g_cusolver.spotrf_buf(h, 1 /*UPPER*/, ni, out, ni, &lwork) != 0) return 0;
    size_t work_bytes = 0, info_bytes = 0, total_bytes = 0;
    if (!checked_buf_bytes(static_cast<size_t>(std::max(lwork, 1)), sizeof(float), work_bytes)
            || !checked_buf_bytes(static_cast<size_t>(batch), sizeof(int), info_bytes)
            || !checked_sum_sizes({work_bytes, info_bytes}, total_bytes)) {
        return 0;
    }
    uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_bytes));
    if (!base) return 0;
    float* d_work = reinterpret_cast<float*>(base);
    int* d_info = reinterpret_cast<int*>(base + work_bytes);
    int64_t nn = N * N;
    int64_t factorized = 0;
    bool api_failed = false;
    for (int64_t b = 0; b < batch; ++b) {
        float* ob = out + b * nn;
        checkCudaErrors(cudaMemcpyAsync(ob, A + b * nn, static_cast<size_t>(nn) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (g_cusolver.spotrf(h, 1 /*UPPER*/, ni, ob, ni, d_work, lwork, d_info + b) != 0) {
            api_failed = true;
            break;
        }
        factorized = b + 1;
        k_tril_zero_upper_f32<<<grid_blocks(nn), 256, 0, stream>>>(ob, ni);
    }
    if (factorized > 0) {
        std::vector<int> h_info(static_cast<size_t>(factorized), 0);
        checkCudaErrors(cudaMemcpyAsync(
            h_info.data(), d_info, h_info.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));
        for (int64_t b = 0; b < factorized; ++b) {
            int info = h_info[static_cast<size_t>(b)];
            if (info != 0) return (info > 0) ? (-1 - static_cast<int>(b)) : 0;
        }
    }
    if (api_failed) return 0;
    checkCudaErrors(cudaGetLastError());
    return 1;
}

int cuda_fast_qr_batched_f32(
    int dev_id, const float* A, float* Q, float* R,
    int64_t batch, int64_t M, int64_t N, int mode_id
) {
    if (batch <= 0 || M <= 0 || N <= 0 || mode_id < 0 || mode_id > 2 || dev_id < 0 || dev_id >= 16) return 0;
    cudaStream_t stream = fast_ops_stream(dev_id);
    int64_t K = (M < N) ? M : N;
    int64_t q_cols = (mode_id == 1) ? M : K;
    int64_t r_rows = (mode_id == 1) ? M : K;
    if (M <= 76 && N <= 76 && batch <= 65535) {
        size_t smem_floats = static_cast<size_t>(M * (N + 1) + K + (mode_id == 2 ? 0 : M * (q_cols + 1)));
        size_t smem_bytes = smem_floats * sizeof(float);
        if (smem_bytes <= 48000) {
            k_qr_batched_f32<<<static_cast<unsigned>(batch), 256, smem_bytes, stream>>>(
                A, Q, R, static_cast<int>(M), static_cast<int>(N), mode_id);
            checkCudaErrors(cudaGetLastError());
            return 1;
        }
    }
    if (M > 2147483647LL || N > 2147483647LL) return 0;
    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K), qci = static_cast<int>(q_cols);
    int lwork_geqrf = 0, lwork_orgqr = 0;
    if (g_cusolver.sgeqrf_buf(h, mi, ni, R, mi, &lwork_geqrf) != 0) return 0;
    if (mode_id != 2) {
        if (g_cusolver.sorgqr_buf(h, mi, qci, ki, Q, mi, R, &lwork_orgqr) != 0) return 0;
    }
    int lwork = std::max(std::max(lwork_geqrf, lwork_orgqr), 1);
    int64_t q_cols_buf = std::max<int64_t>(N, q_cols);
    size_t acm_elems = 0, acm_bytes = 0, tau_bytes = 0, work_bytes = 0, total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(M), static_cast<size_t>(q_cols_buf), acm_elems)
            || !checked_buf_bytes(acm_elems, sizeof(float), acm_bytes)
            || !checked_buf_bytes(static_cast<size_t>(K), sizeof(float), tau_bytes)
            || !checked_buf_bytes(static_cast<size_t>(lwork), sizeof(float), work_bytes)
            || !checked_sum_sizes({acm_bytes, tau_bytes, work_bytes}, total_bytes)) {
        return 0;
    }
    uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_bytes));
    if (!base) return 0;
    float* d_acm = reinterpret_cast<float*>(base);
    float* d_tau = reinterpret_cast<float*>(base + acm_bytes);
    float* d_work = reinterpret_cast<float*>(base + acm_bytes + tau_bytes);
    for (int64_t b = 0; b < batch; ++b) {
        k_transpose_2d_f32<<<grid_blocks(M * N), 256, 0, stream>>>(A + b * M * N, d_acm, mi, ni);
        if (g_cusolver.sgeqrf(h, mi, ni, d_acm, mi, d_tau, d_work, lwork, sc.d_count) != 0) return 0;
        k_extract_upper_r_colmajor_f32<<<grid_blocks(r_rows * N), 256, 0, stream>>>(
            d_acm, R + b * r_rows * N, mi, ni, static_cast<int>(r_rows));
        if (mode_id != 2) {
            if (g_cusolver.sorgqr(h, mi, qci, ki, d_acm, mi, d_tau, d_work, lwork, sc.d_count) != 0) return 0;
            // d_acm is col-major [M, q_cols] == row-major [q_cols, M]; transpose to row-major [M, q_cols]
            k_transpose_2d_f32<<<grid_blocks(M * q_cols), 256, 0, stream>>>(
                d_acm, Q + b * M * q_cols, qci, mi);
        }
    }
    checkCudaErrors(cudaGetLastError());
    return 1;
}

int cuda_fast_svd_batched_f32(
    int dev_id, const float* A, float* U, float* S, float* Vh,
    int64_t batch, int64_t M, int64_t N
) {
    if (batch <= 0 || M <= 0 || N <= 0 || dev_id < 0 || dev_id >= 16) return 0;
    if (batch > 2147483647LL || M > 2147483647LL || N > 2147483647LL) return 0;
    if (M > INT64_MAX / N) return 0;
    const int64_t mat_elems = M * N;
    if (batch > INT64_MAX / mat_elems) return 0;
    const int64_t total_elems = batch * mat_elems;

    std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
    auto& sc = fast_ops_detail::device_scratch(dev_id);
    if (!sc.ensure_counts()) return 0;
    {
        *sc.h_count = 0x7fffffff;
        checkCudaErrors(cudaMemcpyAsync(sc.d_count, sc.h_count, sizeof(int), cudaMemcpyHostToDevice, stream));
        k_check_nonfinite_batched_f32<<<grid_blocks(total_elems), 256, 0, stream>>>(
            A, mat_elems, total_elems, sc.d_count);
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));
        if (*sc.h_count != 0x7fffffff) return -1 - (*sc.h_count);
    }
    // On consumer Ada/Ampere GPUs FP64 throughput is 1/64 of FP32, so the
    // FP64-accumulating shared-memory Jacobi SVD wins for small matrices
    // (N <= 32) or large batches (batch >= 16), while cuSOLVER sgesvd is
    // ~3x faster for small batches of N=48..76.
    const bool use_jacobi = M >= N && ((M <= 32 && N <= 32) || (batch >= 16 && M <= 64 && N <= 64)) && batch <= 65535;
    if (use_jacobi) {
        size_t smem_bytes = static_cast<size_t>(N * (M + 1) + N * (N + 1) + N) * sizeof(float)
                          + static_cast<size_t>(N) * sizeof(int);
        if (smem_bytes <= 48000) {
            checkCudaErrors(cudaMemsetAsync(sc.d_count, 0, sizeof(int), stream));
            k_svd_jacobi_batched_f32<<<static_cast<unsigned>(batch), 1024, smem_bytes, stream>>>(
                A, U, S, Vh, static_cast<int>(M), static_cast<int>(N), sc.d_count);
            checkCudaErrors(cudaGetLastError());
            checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            if (*sc.h_count == 0) return 1;
        }
    }
    void* h = g_cusolver.get_handle(dev_id, stream);
    if (!h) return 0;
    int64_t K = (M < N) ? M : N;
    int mi = static_cast<int>(M), ni = static_cast<int>(N), ki = static_cast<int>(K);
    // True strided-batched GPU SVD (cusolverDnSgesvdaStridedBatched): runs all
    // batch matrices in parallel (~20x faster than serial sgesvd on [16,128,128]).
    // Validates every batch item's d_info == 0 and falls back to exact sgesvd
    // automatically on rank-deficient or non-convergent inputs.
    if (batch >= 2 && M <= 1024 && N <= 1024 && g_cusolver.sgesvda_buf && g_cusolver.sgesvda) {
        constexpr int64_t kMaxChunk = 32;
        constexpr size_t kMaxWorkBytes = 64u * 1024u * 1024u;
        const int64_t chunk_cap = std::min<int64_t>(batch, kMaxChunk);
        const int m_cs = (M <= N) ? ni : mi;
        const int n_cs = (M <= N) ? mi : ni;
        const long long sA = static_cast<long long>(M) * N;
        const long long sS = static_cast<long long>(K);
        const long long sU_cs = static_cast<long long>(m_cs) * K;
        const long long sV_cs = static_cast<long long>(n_cs) * K;
        const float* probe_u = (M <= N) ? Vh : U;
        const float* probe_v = (M <= N) ? U : Vh;
        int lwork_probe = 0;
        if (g_cusolver.sgesvda_buf(
                h, 1, ki, m_cs, n_cs,
                A, m_cs, sA, S, sS, probe_u, m_cs, sU_cs, probe_v, n_cs, sV_cs,
                &lwork_probe, static_cast<int>(chunk_cap)) == 0
                && lwork_probe > 0
                && static_cast<size_t>(lwork_probe) * sizeof(float) <= kMaxWorkBytes) {
            size_t acm_b  = (M > N) ? align256(static_cast<size_t>(chunk_cap) * M * N * sizeof(float)) : 0;
            size_t tcm_b  = align256(static_cast<size_t>(chunk_cap) * M * K * sizeof(float));
            size_t info_b = align256(static_cast<size_t>(chunk_cap) * sizeof(int));
            size_t work_b = align256(static_cast<size_t>(lwork_probe) * sizeof(float));
            uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(acm_b + tcm_b + info_b + work_b));
            if (base) {
                float* d_acm  = acm_b ? reinterpret_cast<float*>(base) : nullptr;
                float* d_tcm  = reinterpret_cast<float*>(base + acm_b);
                int*   d_info = reinterpret_cast<int*>(base + acm_b + tcm_b);
                float* d_work = reinterpret_cast<float*>(base + acm_b + tcm_b + info_b);
                double h_rnrm[kMaxChunk];
                int h_info[kMaxChunk];
                bool all_ok = true;
                for (int64_t b0 = 0; b0 < batch && all_ok; b0 += chunk_cap) {
                    const int cb = static_cast<int>(std::min<int64_t>(chunk_cap, batch - b0));
                    int lwork = lwork_probe;
                    if (cb != static_cast<int>(chunk_cap)) {
                        if (g_cusolver.sgesvda_buf(
                                h, 1, ki, m_cs, n_cs,
                                A, m_cs, sA, S, sS, probe_u, m_cs, sU_cs, probe_v, n_cs, sV_cs,
                                &lwork, cb) != 0 || lwork > lwork_probe) {
                            all_ok = false;
                            break;
                        }
                    }
                    const float* d_in_a = nullptr;
                    float* d_out_u_cs = nullptr;
                    float* d_out_v_cs = nullptr;
                    if (M <= N) {
                        // Row-major A[M,N] IS col-major A^T[N,M]; cuSOLVER U_cs[N,K] IS row-major Vh[K,N].
                        d_in_a = A + b0 * M * N;
                        d_out_u_cs = Vh + b0 * K * N;
                        d_out_v_cs = d_tcm;
                    } else {
                        k_transpose_batched_2d_f32<<<grid_blocks(static_cast<int64_t>(cb) * M * N), 256, 0, stream>>>(
                            A + b0 * M * N, d_acm, cb, mi, ni);
                        d_in_a = d_acm;
                        d_out_u_cs = d_tcm;
                        // cuSOLVER V_cs[N,K] col-major IS row-major Vh[K,N].
                        d_out_v_cs = Vh + b0 * K * N;
                    }
                    int st = g_cusolver.sgesvda(
                        h, 1, ki, m_cs, n_cs,
                        d_in_a, m_cs, sA,
                        S + b0 * K, sS,
                        d_out_u_cs, m_cs, sU_cs,
                        d_out_v_cs, n_cs, sV_cs,
                        d_work, lwork, d_info, h_rnrm, cb);
                    if (st != 0) {
                        all_ok = false;
                        break;
                    }
                    checkCudaErrors(cudaMemcpyAsync(
                        h_info, d_info, static_cast<size_t>(cb) * sizeof(int),
                        cudaMemcpyDeviceToHost, stream));
                    checkCudaErrors(cudaStreamSynchronize(stream));
                    for (int i = 0; i < cb; ++i) {
                        if (h_info[i] != 0) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (!all_ok) break;
                    // d_tcm holds col-major [M, K] == row-major [K, M]; transpose -> row-major U[M, K].
                    k_transpose_batched_2d_f32<<<grid_blocks(static_cast<int64_t>(cb) * M * K), 256, 0, stream>>>(
                        d_tcm, U + b0 * M * K, cb, ki, mi);
                }
                if (all_ok) {
                    checkCudaErrors(cudaGetLastError());
                    return 1;
                }
            }
        }
    }
    if (M >= N) {
        int lwork = 0;
        if (g_cusolver.sgesvd_buf(h, mi, ni, &lwork) != 0) return 0;
        lwork = std::max(lwork, 1);
        size_t mn_sz = 0, mk_sz = 0, kn_sz = 0;
        size_t acm_b = 0, ucm_b = 0, vtcm_b = 0, work_b = 0, rwork_b = 0, info_b = 0, total_b = 0;
        if (!checked_mul_size(static_cast<size_t>(M), static_cast<size_t>(N), mn_sz)
                || !checked_mul_size(static_cast<size_t>(M), static_cast<size_t>(K), mk_sz)
                || !checked_mul_size(static_cast<size_t>(K), static_cast<size_t>(N), kn_sz)
                || !checked_buf_bytes(mn_sz, sizeof(float), acm_b)
                || !checked_buf_bytes(mk_sz, sizeof(float), ucm_b)
                || !checked_buf_bytes(kn_sz, sizeof(float), vtcm_b)
                || !checked_buf_bytes(static_cast<size_t>(lwork), sizeof(float), work_b)
                || !checked_buf_bytes(static_cast<size_t>(std::max<int64_t>(K, 1)), sizeof(float), rwork_b)
                || !checked_buf_bytes(static_cast<size_t>(batch), sizeof(int), info_b)
                || !checked_sum_sizes({acm_b, ucm_b, vtcm_b, work_b, rwork_b, info_b}, total_b)) {
            return 0;
        }
        uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_b));
        if (!base) return 0;
        float* d_acm  = reinterpret_cast<float*>(base);
        float* d_ucm  = reinterpret_cast<float*>(base + acm_b);
        float* d_vtcm = reinterpret_cast<float*>(base + acm_b + ucm_b);
        float* d_work = reinterpret_cast<float*>(base + acm_b + ucm_b + vtcm_b);
        float* d_rwork = reinterpret_cast<float*>(base + acm_b + ucm_b + vtcm_b + work_b);
        int* d_info = reinterpret_cast<int*>(base + acm_b + ucm_b + vtcm_b + work_b + rwork_b);
        int64_t factorized = 0;
        bool api_failed = false;
        for (int64_t b = 0; b < batch; ++b) {
            k_transpose_2d_f32<<<grid_blocks(M * N), 256, 0, stream>>>(A + b * M * N, d_acm, mi, ni);
            if (g_cusolver.sgesvd(h, 'S', 'S', mi, ni, d_acm, mi, S + b * K, d_ucm, mi, d_vtcm, ki, d_work, lwork, d_rwork, d_info + b) != 0) {
                api_failed = true;
                break;
            }
            factorized = b + 1;
            // d_ucm is col-major [M, K] == row-major [K, M]; transpose -> row-major U[M, K]
            k_transpose_2d_f32<<<grid_blocks(M * K), 256, 0, stream>>>(d_ucm, U + b * M * K, ki, mi);
            // d_vtcm is col-major [K, N] == row-major [N, K]; transpose -> row-major Vh[K, N]
            k_transpose_2d_f32<<<grid_blocks(K * N), 256, 0, stream>>>(d_vtcm, Vh + b * K * N, ni, ki);
        }
        if (factorized > 0) {
            std::vector<int> h_info(static_cast<size_t>(factorized), 0);
            checkCudaErrors(cudaMemcpyAsync(
                h_info.data(), d_info, h_info.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            for (int64_t b = 0; b < factorized; ++b) {
                if (h_info[static_cast<size_t>(b)] < 0) return 0;
                if (h_info[static_cast<size_t>(b)] > 0) return static_cast<int>(-1 - b);
            }
        }
        if (api_failed) return 0;
    } else {
        // M < N: row-major A[M, N] IS col-major A^T[N, M] (rows=N > cols=M)!
        // gesvd(A^T) -> U_cs[N, M] col-major (== Vh[M, N] row-major), VT_cs[M, M] col-major (== U[M, M] row-major)!
        int lwork = 0;
        if (g_cusolver.sgesvd_buf(h, ni, mi, &lwork) != 0) return 0;
        lwork = std::max(lwork, 1);
        size_t mn_sz = 0, acm_b = 0, work_b = 0, rwork_b = 0, info_b = 0, total_b = 0;
        if (!checked_mul_size(static_cast<size_t>(M), static_cast<size_t>(N), mn_sz)
                || !checked_buf_bytes(mn_sz, sizeof(float), acm_b)
                || !checked_buf_bytes(static_cast<size_t>(lwork), sizeof(float), work_b)
                || !checked_buf_bytes(static_cast<size_t>(std::max<int64_t>(K, 1)), sizeof(float), rwork_b)
                || !checked_buf_bytes(static_cast<size_t>(batch), sizeof(int), info_b)
                || !checked_sum_sizes({acm_b, work_b, rwork_b, info_b}, total_b)) {
            return 0;
        }
        uint8_t* base = static_cast<uint8_t*>(sc.ensure_buf(total_b));
        if (!base) return 0;
        float* d_at = reinterpret_cast<float*>(base);
        float* d_work = reinterpret_cast<float*>(base + acm_b);
        float* d_rwork = reinterpret_cast<float*>(base + acm_b + work_b);
        int* d_info = reinterpret_cast<int*>(base + acm_b + work_b + rwork_b);
        int64_t factorized = 0;
        bool api_failed = false;
        for (int64_t b = 0; b < batch; ++b) {
            checkCudaErrors(cudaMemcpyAsync(d_at, A + b * M * N, static_cast<size_t>(M * N) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (g_cusolver.sgesvd(h, 'S', 'S', ni, mi, d_at, ni, S + b * K, Vh + b * K * N, ni, U + b * M * K, ki, d_work, lwork, d_rwork, d_info + b) != 0) {
                api_failed = true;
                break;
            }
            factorized = b + 1;
        }
        if (factorized > 0) {
            std::vector<int> h_info(static_cast<size_t>(factorized), 0);
            checkCudaErrors(cudaMemcpyAsync(
                h_info.data(), d_info, h_info.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            for (int64_t b = 0; b < factorized; ++b) {
                if (h_info[static_cast<size_t>(b)] < 0) return 0;
                if (h_info[static_cast<size_t>(b)] > 0) return static_cast<int>(-1 - b);
            }
        }
        if (api_failed) return 0;
    }
    checkCudaErrors(cudaGetLastError());
    return 1;
}



// ============================================================================
// Unified precompiled CUDA dot (single-block) and 2D inner product kernels
// ============================================================================
namespace {

template <int DTYPE>
__global__ __launch_bounds__(256) void k_dot_single_block(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t n
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;

    if constexpr (DTYPE == 0) {
        const float* af = static_cast<const float*>(a);
        const float* bf = static_cast<const float*>(b);
        if (is_aligned16(af) && is_aligned16(bf)) {
            const int64_t n4 = n >> 2;
            const float4* a4 = reinterpret_cast<const float4*>(af);
            const float4* b4 = reinterpret_cast<const float4*>(bf);
            for (int64_t i = tid; i < n4; i += 256) {
                float4 va = a4[i];
                float4 vb = b4[i];
                acc = ::fmaf(va.x, vb.x, acc);
                acc = ::fmaf(va.y, vb.y, acc);
                acc = ::fmaf(va.z, vb.z, acc);
                acc = ::fmaf(va.w, vb.w, acc);
            }
            for (int64_t i = (n4 << 2) + tid; i < n; i += 256) {
                acc = ::fmaf(af[i], bf[i], acc);
            }
        } else {
            for (int64_t i = tid; i < n; i += 256) {
                acc = ::fmaf(af[i], bf[i], acc);
            }
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* au = static_cast<const uint16_t*>(a);
        const uint16_t* bu = static_cast<const uint16_t*>(b);
        if (is_aligned16(au) && is_aligned16(bu)) {
            const int64_t n8 = n >> 3;
            const uint4* a8 = reinterpret_cast<const uint4*>(au);
            const uint4* b8 = reinterpret_cast<const uint4*>(bu);
            for (int64_t i = tid; i < n8; i += 256) {
                uint4 va = a8[i];
                uint4 vb = b8[i];
                float a0, a1, b0, b1;
                unpack_pair_16f<IS_BF16>(va.x, a0, a1);
                unpack_pair_16f<IS_BF16>(vb.x, b0, b1);
                acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                unpack_pair_16f<IS_BF16>(va.y, a0, a1);
                unpack_pair_16f<IS_BF16>(vb.y, b0, b1);
                acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                unpack_pair_16f<IS_BF16>(va.z, a0, a1);
                unpack_pair_16f<IS_BF16>(vb.z, b0, b1);
                acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                unpack_pair_16f<IS_BF16>(va.w, a0, a1);
                unpack_pair_16f<IS_BF16>(vb.w, b0, b1);
                acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
            }
            for (int64_t i = (n8 << 3) + tid; i < n; i += 256) {
                acc = ::fmaf(load_elem_f32<DTYPE>(a, i), load_elem_f32<DTYPE>(b, i), acc);
            }
        } else {
            for (int64_t i = tid; i < n; i += 256) {
                acc = ::fmaf(load_elem_f32<DTYPE>(a, i), load_elem_f32<DTYPE>(b, i), acc);
            }
        }
    }

    acc = warp_allsum_f32(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) store_elem_f32<DTYPE>(out, 0, v);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(128) void k_inner_2d_warp(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t M, int64_t N, int64_t K
) {
    const int64_t total = M * N;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    const bool vec_ok = (DTYPE == 0)
        ? (((K & 3) == 0) && is_aligned16(a) && is_aligned16(b))
        : (((K & 7) == 0) && is_aligned16(a) && is_aligned16(b));

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 4 + wid; idx < total; idx += stride) {
        const int64_t m = idx / N;
        const int64_t n = idx - m * N;
        float acc = 0.0f;
        if constexpr (DTYPE == 0) {
            const float* ar = static_cast<const float*>(a) + m * K;
            const float* br = static_cast<const float*>(b) + n * K;
            if (vec_ok) {
                const int64_t k4 = K >> 2;
                const float4* a4 = reinterpret_cast<const float4*>(ar);
                const float4* b4 = reinterpret_cast<const float4*>(br);
                for (int64_t k = lane; k < k4; k += 32) {
                    float4 va = a4[k];
                    float4 vb = b4[k];
                    acc = ::fmaf(va.x, vb.x, acc);
                    acc = ::fmaf(va.y, vb.y, acc);
                    acc = ::fmaf(va.z, vb.z, acc);
                    acc = ::fmaf(va.w, vb.w, acc);
                }
            } else {
                for (int64_t k = lane; k < K; k += 32) {
                    acc = ::fmaf(ar[k], br[k], acc);
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* ar = static_cast<const uint16_t*>(a) + m * K;
            const uint16_t* br = static_cast<const uint16_t*>(b) + n * K;
            if (vec_ok) {
                const int64_t k8 = K >> 3;
                const uint4* a8 = reinterpret_cast<const uint4*>(ar);
                const uint4* b8 = reinterpret_cast<const uint4*>(br);
                for (int64_t k = lane; k < k8; k += 32) {
                    uint4 va = a8[k];
                    uint4 vb = b8[k];
                    float a0, a1, b0, b1;
                    unpack_pair_16f<IS_BF16>(va.x, a0, a1);
                    unpack_pair_16f<IS_BF16>(vb.x, b0, b1);
                    acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                    unpack_pair_16f<IS_BF16>(va.y, a0, a1);
                    unpack_pair_16f<IS_BF16>(vb.y, b0, b1);
                    acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                    unpack_pair_16f<IS_BF16>(va.z, a0, a1);
                    unpack_pair_16f<IS_BF16>(vb.z, b0, b1);
                    acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                    unpack_pair_16f<IS_BF16>(va.w, a0, a1);
                    unpack_pair_16f<IS_BF16>(vb.w, b0, b1);
                    acc = ::fmaf(a0, b0, ::fmaf(a1, b1, acc));
                }
            } else {
                for (int64_t k = lane; k < K; k += 32) {
                    acc = ::fmaf(load_elem_f32<DTYPE>(ar, k), load_elem_f32<DTYPE>(br, k), acc);
                }
            }
        }
        acc = warp_allsum_f32(acc);
        if (lane == 0) store_elem_f32<DTYPE>(out, idx, acc);
    }
}

} // namespace

void cuda_fast_dot_single_block(
    const void* a, const void* b, void* out, int64_t n, int dtype_id
) {
    if (n < 0) return;
    cudaStream_t st = fast_ops_stream();
    if (dtype_id == 0)      k_dot_single_block<0><<<1, 256, 0, st>>>(a, b, out, n);
    else if (dtype_id == 1) k_dot_single_block<1><<<1, 256, 0, st>>>(a, b, out, n);
    else if (dtype_id == 2) k_dot_single_block<2><<<1, 256, 0, st>>>(a, b, out, n);
    else return;
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inner_2d(
    const void* a, const void* b, void* out,
    int64_t M, int64_t N, int64_t K, int dtype_id
) {
    if (M <= 0 || N <= 0 || K < 0) return;
    if (M > INT64_MAX / N) return;
    const int64_t total = M * N;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 3) / 4, 65535));
    cudaStream_t st = fast_ops_stream();
    if (dtype_id == 0)      k_inner_2d_warp<0><<<blocks, 128, 0, st>>>(a, b, out, M, N, K);
    else if (dtype_id == 1) k_inner_2d_warp<1><<<blocks, 128, 0, st>>>(a, b, out, M, N, K);
    else if (dtype_id == 2) k_inner_2d_warp<2><<<blocks, 128, 0, st>>>(a, b, out, M, N, K);
    else return;
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
