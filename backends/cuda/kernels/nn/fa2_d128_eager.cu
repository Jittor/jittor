// Eager CPython C-API / CUDA extension for SM80/SM89 FlashAttention-2 D=128
// forward (BF16, with or without natural-log LSE stats) and backward
// (BF16/FP16). Launches directly on Jittor's per-thread compute stream
// (`cudaStreamPerThread`) while enforcing Jittor's exact stream-safety
// contract (active user stream, pending side-stream joins, and cross-thread
// compute-stream handoff).

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <limits>
#include <cstdint>
#include <dlfcn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "fa2_d128_bwd_kernels.cuh"

namespace jittor {

// ---------------------------------------------------------------------------
// Proven SM80/SM89 BF16 D=128 FlashAttention-2 forward kernel
// (BM=32, BN=64, WD=2, 4 warps = 128 threads, 28 KB dynamic SMEM, 3 CTAs/SM)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float jt_bf16_fa2_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void jt_bf16_fa2_cp16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void jt_bf16_fa2_mma(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void jt_bf16_fa2_ldm4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void jt_bf16_fa2_ldm4_t(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ int jt_bf16_fa2_swz(int row, int col_chunk) {
    return (col_chunk ^ (row & 7)) * 8;
}

template <bool IS_CAUSAL, bool SEQ_MAJOR_OUT, bool RETURN_STATS>
__global__ __launch_bounds__(128, 3)
static void jt_bf16_mma_fa2_d128_eager(
        const __nv_bfloat16* __restrict__ Q, int qsb, int qsh, int qss,
        const __nv_bfloat16* __restrict__ K, int ksb, int ksh, int kss,
        const __nv_bfloat16* __restrict__ V, int vsb, int vsh, int vss,
        __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
        int H, int group_size, int Lq, int Lk, float scale_log2e) {
    constexpr int D_CHUNKS = 2;
    constexpr int WD = 2;
    const int q_tiles = (Lq + 31) / 32;
    const int bh_count = static_cast<int>(gridDim.x / static_cast<unsigned>(q_tiles));
    const int q_tile_raw = static_cast<int>(blockIdx.x / static_cast<unsigned>(bh_count));
    const int bh = static_cast<int>(blockIdx.x - static_cast<unsigned>(q_tile_raw) * static_cast<unsigned>(bh_count));
    const int q_block = (IS_CAUSAL ? (q_tiles - 1 - q_tile_raw) : q_tile_raw) * 32;
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = (group_size == 1) ? h : (h / group_size);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WD;
    const int wd = warp - wm * WD;
    const int r0_local = lane >> 2;
    const int r1_local = r0_local + 8;
    const int r0 = q_block + wm * 16 + r0_local;
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;
    const int q_row_off = wm * 16;

    const int t_start = 0;
    const int t_end = IS_CAUSAL ? ((min(Lk, q_block + 32) + 63) / 64) : ((Lk + 63) / 64);
    const int full_hi = IS_CAUSAL ? (min(Lk, q_block) / 64) : (Lk / 64);
    const int t_full_start = 0;
    const int t_full_end = max(0, min(t_end, full_hi));

    const __nv_bfloat16* qb = Q + b * qsb + h * qsh;
    const __nv_bfloat16* kb = K + b * ksb + h_kv * ksh;
    const __nv_bfloat16* vb = V + b * vsb + h_kv * vsh;

    extern __shared__ __align__(16) __nv_bfloat16 smem_dyn[];
    __nv_bfloat16* sQ = smem_dyn;
    __nv_bfloat16* sKV = sQ + 32 * 128;
    __nv_bfloat16* sP = sKV + 2 * 64 * 64;
    __shared__ float smem_max[2][WD][16];
    __shared__ float smem_sum[2][WD][16];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 4;
        int col_chunk = idx & 15;
        int dc = col_chunk >> 3;
        int c = col_chunk & 7;
        int qr = q_block + r;
        __nv_bfloat16* dst = sQ + dc * (32 * 64) + r * 64 + jt_bf16_fa2_swz(r, c);
        if (qr < Lq) {
            jt_bf16_fa2_cp16(dst, qb + qr * qss + col_chunk * 8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\n");
    __syncthreads();

    auto load_kv = [&](int k0, int dc, const __nv_bfloat16* src, int ss, __nv_bfloat16* dst) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
            if (kr < Lk) {
                jt_bf16_fa2_cp16(dp, src + kr * ss + dc * 64 + c * 8);
            } else {
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float o_reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_reg[j][0] = o_reg[j][1] = o_reg[j][2] = o_reg[j][3] = 0.0f;
    float m_scaled[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};

    if (t_start < t_end) {
        load_kv(t_start * 64, 0, kb, kss, sKV);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    for (int t = t_start; t < t_end; ++t) {
        const int k0 = t * 64;
        float s_reg[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_reg[j][0] = s_reg[j][1] = s_reg[j][2] = s_reg[j][3] = 0.0f;

        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            __nv_bfloat16* sk_cur = sKV + (dc & 1) * (64 * 64);
            __nv_bfloat16* sk_nxt = sKV + ((dc + 1) & 1) * (64 * 64);
            if (dc + 1 < D_CHUNKS) {
                load_kv(k0, dc + 1, kb, kss, sk_nxt);
            } else {
                load_kv(k0, 0, vb, vss, sk_nxt);
            }
            const __nv_bfloat16* sQc = sQ + dc * (32 * 64);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int qr = q_row_off + (lane & 15);
                int qc = kt * 2 + ((lane >> 4) & 1);
                uint32_t q0, q1, q2, q3;
                jt_bf16_fa2_ldm4(q0, q1, q2, q3, sQc + qr * 64 + jt_bf16_fa2_swz(qr, qc));
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int kr = (wd * 2 + nt) * 16 + (lane & 15);
                    uint32_t b0, b1, b2, b3;
                    jt_bf16_fa2_ldm4(b0, b2, b1, b3, sk_cur + kr * 64 + jt_bf16_fa2_swz(kr, qc));
                    jt_bf16_fa2_mma(s_reg[nt*2+0][0], s_reg[nt*2+0][1], s_reg[nt*2+0][2], s_reg[nt*2+0][3],
                                    q0, q1, q2, q3, b0, b1);
                    jt_bf16_fa2_mma(s_reg[nt*2+1][0], s_reg[nt*2+1][1], s_reg[nt*2+1][2], s_reg[nt*2+1][3],
                                    q0, q1, q2, q3, b2, b3);
                }
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }

        float wmax[2] = {-INFINITY, -INFINITY};
        if (t >= t_full_start && t < t_full_end) {
            if (scale_log2e >= 0.0f) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmax[0] = fmaxf(wmax[0], fmaxf(s_reg[j][0], s_reg[j][1]));
                    wmax[1] = fmaxf(wmax[1], fmaxf(s_reg[j][2], s_reg[j][3]));
                }
                wmax[0] *= scale_log2e;
                wmax[1] *= scale_log2e;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmax[0] = fmaxf(wmax[0], fmaxf(s_reg[j][0] * scale_log2e, s_reg[j][1] * scale_log2e));
                    wmax[1] = fmaxf(wmax[1], fmaxf(s_reg[j][2] * scale_log2e, s_reg[j][3] * scale_log2e));
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c0 = k0 + wd * 32 + j * 8 + col_in_tile;
                if constexpr (IS_CAUSAL) {
                    if (c0 < Lk && c0 <= r0)         wmax[0] = fmaxf(wmax[0], s_reg[j][0] * scale_log2e);
                    if (c0 + 1 < Lk && c0 + 1 <= r0) wmax[0] = fmaxf(wmax[0], s_reg[j][1] * scale_log2e);
                    if (c0 < Lk && c0 <= r1)         wmax[1] = fmaxf(wmax[1], s_reg[j][2] * scale_log2e);
                    if (c0 + 1 < Lk && c0 + 1 <= r1) wmax[1] = fmaxf(wmax[1], s_reg[j][3] * scale_log2e);
                } else {
                    if (c0 < Lk)     wmax[0] = fmaxf(wmax[0], s_reg[j][0] * scale_log2e);
                    if (c0 + 1 < Lk) wmax[0] = fmaxf(wmax[0], s_reg[j][1] * scale_log2e);
                    if (c0 < Lk)     wmax[1] = fmaxf(wmax[1], s_reg[j][2] * scale_log2e);
                    if (c0 + 1 < Lk) wmax[1] = fmaxf(wmax[1], s_reg[j][3] * scale_log2e);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            wmax[r] = fmaxf(wmax[r], __shfl_xor_sync(0xffffffffu, wmax[r], 2));
            wmax[r] = fmaxf(wmax[r], __shfl_xor_sync(0xffffffffu, wmax[r], 1));
        }
        if ((lane & 3) == 0) {
            smem_max[wm][wd][r0_local] = wmax[0];
            smem_max[wm][wd][r1_local] = wmax[1];
        }
        __syncthreads();

        float rmax[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int w = 0; w < WD; ++w) {
            rmax[0] = fmaxf(rmax[0], smem_max[wm][w][r0_local]);
            rmax[1] = fmaxf(rmax[1], smem_max[wm][w][r1_local]);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (rmax[r] > m_scaled[r]) {
                if (m_scaled[r] > -INFINITY) {
                    float a = jt_bf16_fa2_exp2f(m_scaled[r] - rmax[r]);
                    l_sum[r] *= a;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        o_reg[j][r * 2 + 0] *= a;
                        o_reg[j][r * 2 + 1] *= a;
                    }
                }
                m_scaled[r] = rmax[r];
            }
        }

        const float neg_m0 = (m_scaled[0] > -INFINITY) ? -m_scaled[0] : 0.0f;
        const float neg_m1 = (m_scaled[1] > -INFINITY) ? -m_scaled[1] : 0.0f;
        float psum[2] = {0.0f, 0.0f};
        if (t >= t_full_start && t < t_full_end) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col_local = wd * 32 + j * 8 + col_in_tile;
                // Match the rounded scaled maximum. An FMA can leave a large
                // positive residual even when all logits are identical.
                float p00 = jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][0], scale_log2e) + neg_m0);
                float p01 = jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][1], scale_log2e) + neg_m0);
                float p10 = jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][2], scale_log2e) + neg_m1);
                float p11 = jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][3], scale_log2e) + neg_m1);
                psum[0] += p00 + p01;
                psum[1] += p10 + p11;
                int cc = col_local >> 3;
                int off = col_local & 7;
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r0_local) * 64 + jt_bf16_fa2_swz(q_row_off + r0_local, cc) + off) =
                    __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r1_local) * 64 + jt_bf16_fa2_swz(q_row_off + r1_local, cc) + off) =
                    __floats2bfloat162_rn(p10, p11);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col_local = wd * 32 + j * 8 + col_in_tile;
                int cg = k0 + col_local;
                float p00, p01, p10, p11;
                if constexpr (IS_CAUSAL) {
                    p00 = (cg < Lk && cg <= r0)         ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][0], scale_log2e) + neg_m0) : 0.0f;
                    p01 = (cg + 1 < Lk && cg + 1 <= r0) ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][1], scale_log2e) + neg_m0) : 0.0f;
                    p10 = (cg < Lk && cg <= r1)         ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][2], scale_log2e) + neg_m1) : 0.0f;
                    p11 = (cg + 1 < Lk && cg + 1 <= r1) ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][3], scale_log2e) + neg_m1) : 0.0f;
                } else {
                    p00 = (cg < Lk)     ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][0], scale_log2e) + neg_m0) : 0.0f;
                    p01 = (cg + 1 < Lk) ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][1], scale_log2e) + neg_m0) : 0.0f;
                    p10 = (cg < Lk)     ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][2], scale_log2e) + neg_m1) : 0.0f;
                    p11 = (cg + 1 < Lk) ? jt_bf16_fa2_exp2f(__fmul_rn(s_reg[j][3], scale_log2e) + neg_m1) : 0.0f;
                }
                psum[0] += p00 + p01;
                psum[1] += p10 + p11;
                int cc = col_local >> 3;
                int off = col_local & 7;
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r0_local) * 64 + jt_bf16_fa2_swz(q_row_off + r0_local, cc) + off) =
                    __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r1_local) * 64 + jt_bf16_fa2_swz(q_row_off + r1_local, cc) + off) =
                    __floats2bfloat162_rn(p10, p11);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
        }
        if ((lane & 3) == 0) {
            smem_sum[wm][wd][r0_local] = psum[0];
            smem_sum[wm][wd][r1_local] = psum[1];
        }
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < WD; ++w) {
            l_sum[0] += smem_sum[wm][w][r0_local];
            l_sum[1] += smem_sum[wm][w][r1_local];
        }

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int pr = q_row_off + (lane & 15);
            int pc = kt * 2 + ((lane >> 4) & 1);
            jt_bf16_fa2_ldm4(p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                             sP + pr * 64 + jt_bf16_fa2_swz(pr, pc));
        }

        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            __nv_bfloat16* sv_cur = sKV + ((D_CHUNKS + dc) & 1) * (64 * 64);
            __nv_bfloat16* sv_nxt = sKV + ((D_CHUNKS + dc + 1) & 1) * (64 * 64);
            if (dc + 1 < D_CHUNKS) {
                load_kv(k0, dc + 1, vb, vss, sv_nxt);
            } else if (t + 1 < t_end) {
                load_kv((t + 1) * 64, 0, kb, kss, sv_nxt);
            }
            int o_base = dc * 4;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int vr = kt * 16 + (lane & 15);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int vc = (wd * 2 + nt) * 2 + ((lane >> 4) & 1);
                    uint32_t b0, b1, b2, b3;
                    jt_bf16_fa2_ldm4_t(b0, b1, b2, b3, sv_cur + vr * 64 + jt_bf16_fa2_swz(vr, vc));
                    jt_bf16_fa2_mma(o_reg[o_base + nt*2 + 0][0], o_reg[o_base + nt*2 + 0][1],
                                    o_reg[o_base + nt*2 + 0][2], o_reg[o_base + nt*2 + 0][3],
                                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
                    jt_bf16_fa2_mma(o_reg[o_base + nt*2 + 1][0], o_reg[o_base + nt*2 + 1][1],
                                    o_reg[o_base + nt*2 + 1][2], o_reg[o_base + nt*2 + 1][3],
                                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b2, b3);
                }
            }
            if (dc + 1 < D_CHUNKS || t + 1 < t_end) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }
    }

    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    if constexpr (RETURN_STATS) {
        if (wd == 0 && (lane & 3) == 0) {
            const float lse0 = (l_sum[0] > 0.0f) ? (m_scaled[0] * 0.6931471805599453f + logf(l_sum[0])) : -INFINITY;
            const float lse1 = (l_sum[1] > 0.0f) ? (m_scaled[1] * 0.6931471805599453f + logf(l_sum[1])) : -INFINITY;
            const long long base_lse = static_cast<long long>(bh) * Lq;
            if (r0 < Lq) LSE[base_lse + r0] = lse0;
            if (r1 < Lq) LSE[base_lse + r1] = lse1;
        }
    } else {
        (void)LSE;
    }
    const long long out_off_r0 = SEQ_MAJOR_OUT
        ? ((static_cast<long long>(b) * Lq + r0) * static_cast<long long>(H) * 128LL + static_cast<long long>(h) * 128LL)
        : ((static_cast<long long>(bh) * Lq + r0) * 128LL);
    const long long out_off_r1 = SEQ_MAJOR_OUT
        ? ((static_cast<long long>(b) * Lq + r1) * static_cast<long long>(H) * 128LL + static_cast<long long>(h) * 128LL)
        : ((static_cast<long long>(bh) * Lq + r1) * 128LL);
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        int o_base = dc * 4;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int col0 = dc * 64 + (wd * 2 + nt) * 16 + col_in_tile;
            int col1 = col0 + 8;
            if (r0 < Lq) {
                *reinterpret_cast<__nv_bfloat162*>(O + out_off_r0 + col0) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 0][0] * inv0, o_reg[o_base + nt*2 + 0][1] * inv0);
                *reinterpret_cast<__nv_bfloat162*>(O + out_off_r0 + col1) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 1][0] * inv0, o_reg[o_base + nt*2 + 1][1] * inv0);
            }
            if (r1 < Lq) {
                *reinterpret_cast<__nv_bfloat162*>(O + out_off_r1 + col0) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 0][2] * inv1, o_reg[o_base + nt*2 + 0][3] * inv1);
                *reinterpret_cast<__nv_bfloat162*>(O + out_off_r1 + col1) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 1][2] * inv1, o_reg[o_base + nt*2 + 1][3] * inv1);
            }
        }
    }
}

} // namespace jittor

// ---------------------------------------------------------------------------
// Jittor core eager CUDA launch bridge (resolved via stable C ABI)
// ---------------------------------------------------------------------------

namespace {

using fn_eager_launch_cb_t = int (*)(void* cuda_stream,
                                     void* const* in_ptrs,
                                     size_t n_inputs,
                                     void* const* out_ptrs,
                                     size_t n_outputs,
                                     void* user_ctx);

using fn_cuda_eager_launch_t = int (*)(int dev_id,
                                       const char* op_name,
                                       const void* const* in_vars,
                                       size_t n_inputs,
                                       const void* const* out_vars,
                                       size_t n_outputs,
                                       const size_t* in_aligns,
                                       const size_t* out_aligns,
                                       const size_t* in_min_bytes,
                                       const size_t* out_min_bytes,
                                       fn_eager_launch_cb_t launch_fn,
                                       void* user_ctx,
                                       char* err_buf,
                                       size_t err_buf_len);

constexpr int kEagerLaunchOk = 0;
constexpr int kEagerLaunchDeclined = 1;
constexpr int64_t kMaxCudaGridX = 0x7fffffffLL;
constexpr int64_t kMaxCudaGridY = 65535LL;

fn_cuda_eager_launch_t g_cuda_eager_launch = nullptr;

void resolve_jittor_eager_launch_hook() {
    g_cuda_eager_launch = reinterpret_cast<fn_cuda_eager_launch_t>(
        dlsym(RTLD_DEFAULT, "jittor_cuda_eager_launch"));
}

inline bool safe_align256(size_t n, size_t& out) {
    if (n > std::numeric_limits<size_t>::max() - 255u) return false;
    out = (n + 255u) & ~size_t(255u);
    return true;
}

template <bool IS_CAUSAL, bool SEQ_MAJOR_OUT, bool RETURN_STATS>
inline void dispatch_fwd_inst(
        cudaStream_t stream,
        const __nv_bfloat16* q, int qsb, int qsh, int qss,
        const __nv_bfloat16* k, int ksb, int ksh, int kss,
        const __nv_bfloat16* v, int vsb, int vsh, int vss,
        __nv_bfloat16* o, float* lse,
        int B, int H, int group_size, int Lq, int Lk, float scale_log2e) {
    constexpr size_t SMEM_BYTES = (32 * 128 + 2 * 64 * 64 + 32 * 64) * sizeof(__nv_bfloat16);
    const int64_t q_blocks = (static_cast<int64_t>(Lq) + 31LL) / 32LL;
    const unsigned grid_x = static_cast<unsigned>(static_cast<int64_t>(B) * H * q_blocks);
    jittor::jt_bf16_mma_fa2_d128_eager<IS_CAUSAL, SEQ_MAJOR_OUT, RETURN_STATS>
        <<<dim3(grid_x), 128, SMEM_BYTES, stream>>>(
            q, qsb, qsh, qss,
            k, ksb, ksh, kss,
            v, vsb, vsh, vss,
            o, lse,
            H, group_size, Lq, Lk, scale_log2e);
}

struct FwdLaunchCtx {
    int B, H, Hkv, Lq, Lk;
    bool q_seq, k_seq, v_seq, out_seq, is_causal, has_lse;
    float scale_log2e;
    cudaError_t cuda_err = cudaSuccess;
};

int launch_fwd_bf16_cb(void* cuda_stream,
                       void* const* in_ptrs, size_t n_inputs,
                       void* const* out_ptrs, size_t n_outputs,
                       void* user_ctx) {
    auto* ctx = static_cast<FwdLaunchCtx*>(user_ctx);
    if (n_inputs != 3 || (ctx->has_lse ? n_outputs != 2 : n_outputs != 1)) {
        ctx->cuda_err = cudaErrorInvalidValue;
        return -static_cast<int>(cudaErrorInvalidValue);
    }
    const int B = ctx->B;
    const int H = ctx->H;
    const int Hkv = ctx->Hkv;
    const int Lq = ctx->Lq;
    const int Lk = ctx->Lk;
    const int qss = ctx->q_seq ? (H * 128) : 128;
    const int qsh = ctx->q_seq ? 128 : (Lq * 128);
    const int qsb = ctx->q_seq ? (Lq * qss) : (H * qsh);

    const int kss = ctx->k_seq ? (Hkv * 128) : 128;
    const int ksh = ctx->k_seq ? 128 : (Lk * 128);
    const int ksb = ctx->k_seq ? (Lk * kss) : (Hkv * ksh);

    const int vss = ctx->v_seq ? (Hkv * 128) : 128;
    const int vsh = ctx->v_seq ? 128 : (Lk * 128);
    const int vsb = ctx->v_seq ? (Lk * vss) : (Hkv * vsh);

    const int group_size = H / Hkv;
    const auto* q_p = static_cast<const __nv_bfloat16*>(in_ptrs[0]);
    const auto* k_p = static_cast<const __nv_bfloat16*>(in_ptrs[1]);
    const auto* v_p = static_cast<const __nv_bfloat16*>(in_ptrs[2]);
    auto* o_p = static_cast<__nv_bfloat16*>(out_ptrs[0]);
    auto* lse_p = ctx->has_lse ? static_cast<float*>(out_ptrs[1]) : nullptr;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    const int mode = (ctx->is_causal ? 4 : 0) | (ctx->out_seq ? 2 : 0) | (ctx->has_lse ? 1 : 0);
    switch (mode) {
        case 0: dispatch_fwd_inst<false, false, false>(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 1: dispatch_fwd_inst<false, false, true >(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 2: dispatch_fwd_inst<false, true,  false>(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 3: dispatch_fwd_inst<false, true,  true >(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 4: dispatch_fwd_inst<true,  false, false>(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 5: dispatch_fwd_inst<true,  false, true >(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 6: dispatch_fwd_inst<true,  true,  false>(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        case 7: dispatch_fwd_inst<true,  true,  true >(stream, q_p, qsb, qsh, qss, k_p, ksb, ksh, kss, v_p, vsb, vsh, vss, o_p, lse_p, B, H, group_size, Lq, Lk, ctx->scale_log2e); break;
        default: break;
    }

    cudaError_t err = cudaGetLastError();
    ctx->cuda_err = err;
    return (err == cudaSuccess) ? 0 : -static_cast<int>(err);
}

template <typename T, bool CAUSAL, bool SPLIT_HEAD, int SPLIT_M, bool REDUCE_DKV>
inline cudaError_t dispatch_bwd_inst(
        cudaStream_t stream,
        const T* q, const T* k, const T* v, const T* o, const T* grad_o, const float* lse,
        T* dq, T* dk, T* dv, uint8_t* ws, size_t ws_bytes,
        int B, int Hq, int Hkv, int Sq, int Skv,
        bool q_seq, bool k_seq, bool v_seq, bool do_seq,
        float scale, int dev_id) {
    size_t delta_bytes = 0;
    size_t dq_acc_bytes = 0;
    size_t part_bytes = 0;
    const size_t b_sz = static_cast<size_t>(B);
    const size_t hq_sz = static_cast<size_t>(Hq);
    const size_t sq_sz = static_cast<size_t>(Sq);
    const size_t skv_sz = static_cast<size_t>(Skv);
    if (!safe_align256(b_sz * hq_sz * sq_sz * sizeof(float), delta_bytes)
            || !safe_align256(b_sz * hq_sz * sq_sz * 128u * sizeof(float), dq_acc_bytes)) {
        return cudaErrorInvalidValue;
    }
    if (REDUCE_DKV) {
        if (!safe_align256(static_cast<size_t>(SPLIT_M) * b_sz * hq_sz * skv_sz * 128u * sizeof(float),
                           part_bytes)) {
            return cudaErrorInvalidValue;
        }
    }
    if (ws_bytes < delta_bytes + dq_acc_bytes + 2u * part_bytes) {
        return cudaErrorInvalidValue;
    }

    const int64_t n_tiles = (static_cast<int64_t>(Skv) + 63LL) / 64LL;
    const int64_t main_gx = static_cast<int64_t>(B) * (SPLIT_HEAD ? Hq : Hkv);
    const int64_t pre_gx = (static_cast<int64_t>(Sq) + 15LL) / 16LL;
    const int64_t conv_s_max = (REDUCE_DKV && Skv > Sq)
        ? static_cast<int64_t>(Skv) : static_cast<int64_t>(Sq);
    const int64_t conv_gx = (conv_s_max + 15LL) / 16LL;
    if (n_tiles <= 0 || n_tiles > kMaxCudaGridY
            || main_gx <= 0 || main_gx > kMaxCudaGridX
            || pre_gx <= 0 || pre_gx > kMaxCudaGridX
            || conv_gx <= 0 || conv_gx > kMaxCudaGridX) {
        return cudaErrorInvalidValue;
    }

    float* delta_p = reinterpret_cast<float*>(ws);
    float* dq_acc_p = reinterpret_cast<float*>(ws + delta_bytes);
    float* dk_part_p = REDUCE_DKV ? reinterpret_cast<float*>(ws + delta_bytes + dq_acc_bytes) : nullptr;
    float* dv_part_p = REDUCE_DKV ? reinterpret_cast<float*>(ws + delta_bytes + dq_acc_bytes + part_bytes) : nullptr;

    const int64_t q_ss = q_seq ? static_cast<int64_t>(Hq) * 128LL : 128LL;
    const int64_t q_sh = q_seq ? 128LL : static_cast<int64_t>(Sq) * 128LL;
    const int64_t q_sb = q_seq ? static_cast<int64_t>(Sq) * q_ss : static_cast<int64_t>(Hq) * q_sh;

    const int64_t k_ss = k_seq ? static_cast<int64_t>(Hkv) * 128LL : 128LL;
    const int64_t k_sh = k_seq ? 128LL : static_cast<int64_t>(Skv) * 128LL;
    const int64_t k_sb = k_seq ? static_cast<int64_t>(Skv) * k_ss : static_cast<int64_t>(Hkv) * k_sh;

    const int64_t v_ss = v_seq ? static_cast<int64_t>(Hkv) * 128LL : 128LL;
    const int64_t v_sh = v_seq ? 128LL : static_cast<int64_t>(Skv) * 128LL;
    const int64_t v_sb = v_seq ? static_cast<int64_t>(Skv) * v_ss : static_cast<int64_t>(Hkv) * v_sh;

    const int64_t do_ss = do_seq ? static_cast<int64_t>(Hq) * 128LL : 128LL;
    const int64_t do_sh = do_seq ? 128LL : static_cast<int64_t>(Sq) * 128LL;
    const int64_t do_sb = do_seq ? static_cast<int64_t>(Sq) * do_ss : static_cast<int64_t>(Hq) * do_sh;

    const int64_t p_ss = 128LL;
    const int64_t p_sh = static_cast<int64_t>(Skv) * 128LL;
    const int64_t p_sb = static_cast<int64_t>(Hq) * p_sh;
    const int64_t split_stride = REDUCE_DKV ? static_cast<int64_t>(B) * p_sb : 0LL;

    constexpr size_t SMEM_BYTES = (4 * 64 * 128) * sizeof(T) + (64 * 128) * sizeof(float) + 128 * sizeof(float);
    static std::atomic<uint64_t> smem_mask{0};
    const uint64_t bit = 1ull << dev_id;
    if ((smem_mask.load(std::memory_order_acquire) & bit) == 0) {
        cudaError_t err = cudaFuncSetAttribute(
            jittor::jt_fa2_bwd_d128_kernel<T, CAUSAL, SPLIT_HEAD, SPLIT_M, REDUCE_DKV>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(SMEM_BYTES));
        if (err != cudaSuccess) return err;
        smem_mask.fetch_or(bit, std::memory_order_release);
    }

    const unsigned grid_h = static_cast<unsigned>(Hq < 65535 ? Hq : 65535);
    const unsigned grid_b = static_cast<unsigned>(B < 65535 ? B : 65535);
    const dim3 pre_grid(static_cast<unsigned>(pre_gx), grid_h, grid_b);
    jittor::jt_fa2_bwd_preprocess_d128<T><<<pre_grid, 256, 0, stream>>>(
        o, grad_o, delta_p, dq_acc_p,
        B, Hq, Sq,
        q_sb, q_sh, q_ss, do_sb, do_sh, do_ss);

    const int64_t main_dk_sb = REDUCE_DKV ? p_sb : k_sb;
    const int64_t main_dk_sh = REDUCE_DKV ? p_sh : k_sh;
    const int64_t main_dk_ss = REDUCE_DKV ? p_ss : k_ss;
    const int64_t main_dv_sb = REDUCE_DKV ? p_sb : v_sb;
    const int64_t main_dv_sh = REDUCE_DKV ? p_sh : v_sh;
    const int64_t main_dv_ss = REDUCE_DKV ? p_ss : v_ss;

    if constexpr (REDUCE_DKV) {
        jittor::jt_fa2_bwd_d128_kernel<T, CAUSAL, SPLIT_HEAD, SPLIT_M, true>
            <<<dim3(static_cast<unsigned>(main_gx), static_cast<unsigned>(n_tiles), static_cast<unsigned>(SPLIT_M)),
               256, SMEM_BYTES, stream>>>(
                q, k, v, grad_o, lse, delta_p,
                dq_acc_p, dk_part_p, dv_part_p,
                B, Hq, Hkv, Sq, Skv,
                q_sb, q_sh, q_ss,
                k_sb, k_sh, k_ss,
                v_sb, v_sh, v_ss,
                do_sb, do_sh, do_ss,
                main_dk_sb, main_dk_sh, main_dk_ss,
                main_dv_sb, main_dv_sh, main_dv_ss,
                split_stride,
                scale);
    } else {
        jittor::jt_fa2_bwd_d128_kernel<T, CAUSAL, SPLIT_HEAD, SPLIT_M, false>
            <<<dim3(static_cast<unsigned>(main_gx), static_cast<unsigned>(n_tiles), static_cast<unsigned>(SPLIT_M)),
               256, SMEM_BYTES, stream>>>(
                q, k, v, grad_o, lse, delta_p,
                dq_acc_p, dk, dv,
                B, Hq, Hkv, Sq, Skv,
                q_sb, q_sh, q_ss,
                k_sb, k_sh, k_ss,
                v_sb, v_sh, v_ss,
                do_sb, do_sh, do_ss,
                main_dk_sb, main_dk_sh, main_dk_ss,
                main_dv_sb, main_dv_sh, main_dv_ss,
                split_stride,
                scale);
    }

    const dim3 conv_grid(static_cast<unsigned>(conv_gx), grid_h, grid_b);
    jittor::jt_fa2_bwd_convert_d128<T, REDUCE_DKV, SPLIT_M><<<conv_grid, 256, 0, stream>>>(
        dq_acc_p, dk_part_p, dv_part_p,
        dq, dk, dv,
        B, Hq, Hkv, Sq, Skv,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        split_stride,
        scale);

    return cudaGetLastError();
}

template <typename T>
inline cudaError_t dispatch_bwd_dtype(
        cudaStream_t stream,
        const void* q, const void* k, const void* v, const void* o, const void* grad_o, const float* lse,
        void* dq, void* dk, void* dv, uint8_t* ws, size_t ws_bytes,
        int B, int Hq, int Hkv, int Sq, int Skv,
        bool q_seq, bool k_seq, bool v_seq, bool do_seq,
        bool is_causal, bool split_head, int split_m, bool reduce_dkv,
        float scale, int dev_id) {
    const auto* qp = static_cast<const T*>(q);
    const auto* kp = static_cast<const T*>(k);
    const auto* vp = static_cast<const T*>(v);
    const auto* op = static_cast<const T*>(o);
    const auto* dop = static_cast<const T*>(grad_o);
    auto* dqp = static_cast<T*>(dq);
    auto* dkp = static_cast<T*>(dk);
    auto* dvp = static_cast<T*>(dv);

    // Valid mode combinations (split_m in {1, 2}):
    // 0: causal=0, split_head=0, split_m=1, reduce=0
    // 1: causal=0, split_head=1, split_m=1, reduce=0
    // 2: causal=0, split_head=1, split_m=1, reduce=1
    // 3: causal=0, split_head=1, split_m=2, reduce=1
    // 4: causal=1, split_head=0, split_m=1, reduce=0
    // 5: causal=1, split_head=1, split_m=1, reduce=0
    // 6: causal=1, split_head=1, split_m=1, reduce=1
    // 7: causal=1, split_head=1, split_m=2, reduce=1
    if (!split_head) {
        if (split_m != 1 || reduce_dkv) return cudaErrorInvalidValue;
        return is_causal
            ? dispatch_bwd_inst<T, true, false, 1, false>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id)
            : dispatch_bwd_inst<T, false, false, 1, false>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id);
    }
    if (split_m == 2) {
        if (!reduce_dkv) return cudaErrorInvalidValue;
        return is_causal
            ? dispatch_bwd_inst<T, true, true, 2, true>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id)
            : dispatch_bwd_inst<T, false, true, 2, true>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id);
    }
    if (split_m != 1) return cudaErrorInvalidValue;
    if (reduce_dkv) {
        return is_causal
            ? dispatch_bwd_inst<T, true, true, 1, true>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id)
            : dispatch_bwd_inst<T, false, true, 1, true>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id);
    }
    if (Hq != Hkv) return cudaErrorInvalidValue;
    return is_causal
        ? dispatch_bwd_inst<T, true, true, 1, false>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id)
        : dispatch_bwd_inst<T, false, true, 1, false>(stream, qp, kp, vp, op, dop, lse, dqp, dkp, dvp, ws, ws_bytes, B, Hq, Hkv, Sq, Skv, q_seq, k_seq, v_seq, do_seq, scale, dev_id);
}

struct BwdLaunchCtx {
    size_t ws_bytes;
    int B, Hq, Hkv, Sq, Skv;
    bool q_seq, k_seq, v_seq, do_seq;
    bool is_causal, is_bf16, split_head;
    int split_m;
    bool reduce_dkv;
    float scale;
    int dev_id;
    cudaError_t cuda_err = cudaSuccess;
};

int launch_bwd_d128_cb(void* cuda_stream,
                       void* const* in_ptrs, size_t n_inputs,
                       void* const* out_ptrs, size_t n_outputs,
                       void* user_ctx) {
    auto* ctx = static_cast<BwdLaunchCtx*>(user_ctx);
    if (n_inputs != 6 || n_outputs != 4) {
        ctx->cuda_err = cudaErrorInvalidValue;
        return -static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const float* lse_p = static_cast<const float*>(in_ptrs[5]);
    uint8_t* ws_p = static_cast<uint8_t*>(out_ptrs[3]);
    cudaError_t err = ctx->is_bf16
        ? dispatch_bwd_dtype<__nv_bfloat16>(
              stream,
              in_ptrs[0], in_ptrs[1], in_ptrs[2], in_ptrs[3], in_ptrs[4], lse_p,
              out_ptrs[0], out_ptrs[1], out_ptrs[2], ws_p, ctx->ws_bytes,
              ctx->B, ctx->Hq, ctx->Hkv, ctx->Sq, ctx->Skv,
              ctx->q_seq, ctx->k_seq, ctx->v_seq, ctx->do_seq,
              ctx->is_causal, ctx->split_head, ctx->split_m, ctx->reduce_dkv,
              ctx->scale, ctx->dev_id)
        : dispatch_bwd_dtype<__half>(
              stream,
              in_ptrs[0], in_ptrs[1], in_ptrs[2], in_ptrs[3], in_ptrs[4], lse_p,
              out_ptrs[0], out_ptrs[1], out_ptrs[2], ws_p, ctx->ws_bytes,
              ctx->B, ctx->Hq, ctx->Hkv, ctx->Sq, ctx->Skv,
              ctx->q_seq, ctx->k_seq, ctx->v_seq, ctx->do_seq,
              ctx->is_causal, ctx->split_head, ctx->split_m, ctx->reduce_dkv,
              ctx->scale, ctx->dev_id);
    ctx->cuda_err = err;
    return (err == cudaSuccess) ? 0 : -static_cast<int>(err);
}

// launch_fwd_bf16(
//     q_var, k_var, v_var, o_var, lse_var,
//     B, H, Hkv, Lq, Lk,
//     q_seq, k_seq, v_seq, out_seq, is_causal,
//     scale_log2e, dev_id) -> bool
bool device_sm_is_ampere_ada(int dev_id) {
    if (dev_id < 0 || dev_id >= 64) return false;
    static std::atomic<int> dev_sm[64] = {};
    int sm = dev_sm[dev_id].load(std::memory_order_acquire);
    if (sm == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess
                || cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id) != cudaSuccess) {
            return false;
        }
        sm = maj * 10 + min;
        dev_sm[dev_id].store(sm, std::memory_order_release);
    }
    return sm >= 80 && sm < 90;
}

PyObject* py_launch_fwd_bf16(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 17) {
        PyErr_Format(PyExc_TypeError, "launch_fwd_bf16 expected 17 arguments, got %zd", nargs);
        return nullptr;
    }
    if (!g_cuda_eager_launch) {
        Py_RETURN_FALSE;
    }
    const uint64_t q_v = PyLong_AsUnsignedLongLong(args[0]);
    const uint64_t k_v = PyLong_AsUnsignedLongLong(args[1]);
    const uint64_t v_v = PyLong_AsUnsignedLongLong(args[2]);
    const uint64_t o_v = PyLong_AsUnsignedLongLong(args[3]);
    const uint64_t lse_v = PyLong_AsUnsignedLongLong(args[4]);
    const int64_t B64 = PyLong_AsLongLong(args[5]);
    const int64_t H64 = PyLong_AsLongLong(args[6]);
    const int64_t Hkv64 = PyLong_AsLongLong(args[7]);
    const int64_t Lq64 = PyLong_AsLongLong(args[8]);
    const int64_t Lk64 = PyLong_AsLongLong(args[9]);
    const bool q_seq = PyObject_IsTrue(args[10]) != 0;
    const bool k_seq = PyObject_IsTrue(args[11]) != 0;
    const bool v_seq = PyObject_IsTrue(args[12]) != 0;
    const bool out_seq = PyObject_IsTrue(args[13]) != 0;
    const bool is_causal = PyObject_IsTrue(args[14]) != 0;
    const float scale_log2e = static_cast<float>(PyFloat_AsDouble(args[15]));
    const int dev_id = static_cast<int>(PyLong_AsLong(args[16]));
    if (PyErr_Occurred()) return nullptr;

    if (!q_v || !k_v || !v_v || !o_v || !device_sm_is_ampere_ada(dev_id)) {
        Py_RETURN_FALSE;
    }
    if (B64 <= 0 || H64 <= 0 || Hkv64 <= 0 || (H64 % Hkv64) != 0 || Lq64 <= 0 || Lk64 <= 0
            || B64 > kMaxCudaGridX || H64 > kMaxCudaGridX || Hkv64 > kMaxCudaGridX
            || Lq64 > kMaxCudaGridX || Lk64 > kMaxCudaGridX) {
        Py_RETURN_FALSE;
    }
    const int64_t q_blocks = (Lq64 + 31LL) / 32LL;
    if (B64 > kMaxCudaGridX / H64 || (B64 * H64) > kMaxCudaGridX / q_blocks) {
        Py_RETURN_FALSE;
    }
    if (B64 > ((1LL << 30) / 128LL) / H64 || (B64 * H64) > ((1LL << 30) / 128LL) / Lq64
            || B64 > ((1LL << 30) / 128LL) / Hkv64 || (B64 * Hkv64) > ((1LL << 30) / 128LL) / Lk64) {
        Py_RETURN_FALSE;
    }
    const int64_t q_elems = B64 * H64 * Lq64 * 128LL;
    const int64_t k_elems = B64 * Hkv64 * Lk64 * 128LL;
    if (q_elems >= (1LL << 30) || k_elems >= (1LL << 30)) {
        Py_RETURN_FALSE;
    }

    const void* in_vars[3] = {
        reinterpret_cast<const void*>(static_cast<uintptr_t>(q_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(k_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(v_v)),
    };
    const size_t in_aligns[3] = {16u, 16u, 16u};
    const size_t q_bytes = static_cast<size_t>(q_elems) * sizeof(__nv_bfloat16);
    const size_t kv_bytes = static_cast<size_t>(k_elems) * sizeof(__nv_bfloat16);
    const size_t lse_bytes = static_cast<size_t>(B64 * H64 * Lq64) * sizeof(float);
    const size_t in_min_bytes[3] = {q_bytes, kv_bytes, kv_bytes};
    const void* out_vars[2] = {
        reinterpret_cast<const void*>(static_cast<uintptr_t>(o_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(lse_v)),
    };
    const size_t out_aligns[2] = {16u, 4u};
    const size_t out_min_bytes[2] = {q_bytes, lse_v ? lse_bytes : 0u};
    const size_t n_outputs = lse_v ? 2u : 1u;

    FwdLaunchCtx ctx;
    ctx.B = static_cast<int>(B64);
    ctx.H = static_cast<int>(H64);
    ctx.Hkv = static_cast<int>(Hkv64);
    ctx.Lq = static_cast<int>(Lq64);
    ctx.Lk = static_cast<int>(Lk64);
    ctx.q_seq = q_seq;
    ctx.k_seq = k_seq;
    ctx.v_seq = v_seq;
    ctx.out_seq = out_seq;
    ctx.is_causal = is_causal;
    ctx.has_lse = (lse_v != 0);
    ctx.scale_log2e = scale_log2e;

    char err_buf[256] = {};
    const int rc = g_cuda_eager_launch(
        dev_id, "fa2_d128_eager_fwd_bf16",
        in_vars, 3u, out_vars, n_outputs,
        in_aligns, out_aligns,
        in_min_bytes, out_min_bytes,
        launch_fwd_bf16_cb, &ctx,
        err_buf, sizeof(err_buf));
    if (rc == kEagerLaunchDeclined) {
        Py_RETURN_FALSE;
    }
    if (rc != kEagerLaunchOk) {
        if (ctx.cuda_err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "fa2_d128_eager fwd launch failed: %s",
                         cudaGetErrorString(ctx.cuda_err));
        } else {
            PyErr_Format(PyExc_RuntimeError, "fa2_d128_eager fwd launch failed: %s",
                         err_buf[0] ? err_buf : "core eager launch error");
        }
        return nullptr;
    }
    Py_RETURN_TRUE;
}

// launch_bwd_d128(
//     q_var, k_var, v_var, o_var, do_var, lse_var,
//     dq_var, dk_var, dv_var, ws_var, ws_bytes,
//     B, Hq, Hkv, Sq, Skv,
//     q_seq, k_seq, v_seq, do_seq,
//     is_causal, is_bf16, split_head, split_m, reduce_dkv,
//     scale, dev_id) -> bool
PyObject* py_launch_bwd_d128(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 27) {
        PyErr_Format(PyExc_TypeError, "launch_bwd_d128 expected 27 arguments, got %zd", nargs);
        return nullptr;
    }
    if (!g_cuda_eager_launch) {
        Py_RETURN_FALSE;
    }
    const uint64_t q_v = PyLong_AsUnsignedLongLong(args[0]);
    const uint64_t k_v = PyLong_AsUnsignedLongLong(args[1]);
    const uint64_t v_v = PyLong_AsUnsignedLongLong(args[2]);
    const uint64_t o_v = PyLong_AsUnsignedLongLong(args[3]);
    const uint64_t do_v = PyLong_AsUnsignedLongLong(args[4]);
    const uint64_t lse_v = PyLong_AsUnsignedLongLong(args[5]);
    const uint64_t dq_v = PyLong_AsUnsignedLongLong(args[6]);
    const uint64_t dk_v = PyLong_AsUnsignedLongLong(args[7]);
    const uint64_t dv_v = PyLong_AsUnsignedLongLong(args[8]);
    const uint64_t ws_v = PyLong_AsUnsignedLongLong(args[9]);
    const size_t ws_bytes = static_cast<size_t>(PyLong_AsUnsignedLongLong(args[10]));
    const int64_t B64 = PyLong_AsLongLong(args[11]);
    const int64_t Hq64 = PyLong_AsLongLong(args[12]);
    const int64_t Hkv64 = PyLong_AsLongLong(args[13]);
    const int64_t Sq64 = PyLong_AsLongLong(args[14]);
    const int64_t Skv64 = PyLong_AsLongLong(args[15]);
    const bool q_seq = PyObject_IsTrue(args[16]) != 0;
    const bool k_seq = PyObject_IsTrue(args[17]) != 0;
    const bool v_seq = PyObject_IsTrue(args[18]) != 0;
    const bool do_seq = PyObject_IsTrue(args[19]) != 0;
    const bool is_causal = PyObject_IsTrue(args[20]) != 0;
    const bool is_bf16 = PyObject_IsTrue(args[21]) != 0;
    const bool split_head = PyObject_IsTrue(args[22]) != 0;
    const int split_m = static_cast<int>(PyLong_AsLong(args[23]));
    const bool reduce_dkv = PyObject_IsTrue(args[24]) != 0;
    const float scale = static_cast<float>(PyFloat_AsDouble(args[25]));
    const int dev_id = static_cast<int>(PyLong_AsLong(args[26]));
    if (PyErr_Occurred()) return nullptr;

    if (!q_v || !k_v || !v_v || !o_v || !do_v || !lse_v || !dq_v || !dk_v || !dv_v || !ws_v) {
        Py_RETURN_FALSE;
    }
    if (!device_sm_is_ampere_ada(dev_id)) {
        Py_RETURN_FALSE;
    }
    if (B64 <= 0 || Hq64 <= 0 || Hkv64 <= 0 || (Hq64 % Hkv64) != 0
            || Sq64 <= 0 || Skv64 <= 0 || (split_m != 1 && split_m != 2)
            || B64 > kMaxCudaGridX || Hq64 > kMaxCudaGridX || Hkv64 > kMaxCudaGridX
            || Sq64 > kMaxCudaGridX || Skv64 > kMaxCudaGridX) {
        Py_RETURN_FALSE;
    }
    if (!split_head && (split_m != 1 || reduce_dkv)) {
        Py_RETURN_FALSE;
    }
    if (split_head && Hq64 != Hkv64 && !reduce_dkv) {
        Py_RETURN_FALSE;
    }
    if (split_m > 1 && (!split_head || !reduce_dkv)) {
        Py_RETURN_FALSE;
    }
    // Overflow-safe grid dimension bounds (CUDA grid.y <= 65535, grid.x <= 2^31-1).
    const int64_t n_tiles = (Skv64 + 63LL) / 64LL;
    const int64_t head_dim_g = split_head ? Hq64 : Hkv64;
    if (n_tiles <= 0 || n_tiles > kMaxCudaGridY || B64 > kMaxCudaGridX / head_dim_g) {
        Py_RETURN_FALSE;
    }
    const int64_t pre_gx = (Sq64 + 15LL) / 16LL;
    const int64_t conv_s_max = (reduce_dkv && Skv64 > Sq64) ? Skv64 : Sq64;
    const int64_t conv_gx = (conv_s_max + 15LL) / 16LL;
    if (pre_gx <= 0 || pre_gx > kMaxCudaGridX || conv_gx <= 0 || conv_gx > kMaxCudaGridX) {
        Py_RETURN_FALSE;
    }

    const void* in_vars[6] = {
        reinterpret_cast<const void*>(static_cast<uintptr_t>(q_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(k_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(v_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(o_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(do_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(lse_v)),
    };
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t b_sz = static_cast<size_t>(B64);
    const size_t hq_sz = static_cast<size_t>(Hq64);
    const size_t hkv_sz = static_cast<size_t>(Hkv64);
    const size_t sq_sz = static_cast<size_t>(Sq64);
    const size_t skv_sz = static_cast<size_t>(Skv64);
    if (b_sz > max_sz / hq_sz || (b_sz * hq_sz) > max_sz / sq_sz
            || (b_sz * hq_sz * sq_sz) > max_sz / (128u * 2u)
            || (b_sz * hq_sz * sq_sz) > max_sz / sizeof(float)
            || b_sz > max_sz / hkv_sz || (b_sz * hkv_sz) > max_sz / skv_sz
            || (b_sz * hkv_sz * skv_sz) > max_sz / (128u * 2u)) {
        Py_RETURN_FALSE;
    }
    const size_t q_bytes = b_sz * hq_sz * sq_sz * 128u * 2u;
    const size_t kv_bytes = b_sz * hkv_sz * skv_sz * 128u * 2u;
    const size_t lse_bytes = b_sz * hq_sz * sq_sz * sizeof(float);
    size_t req_delta = 0u, req_dq_acc = 0u, req_part = 0u;
    if (!safe_align256(lse_bytes, req_delta)
            || !safe_align256(b_sz * hq_sz * sq_sz * 128u * sizeof(float), req_dq_acc)) {
        Py_RETURN_FALSE;
    }
    if (reduce_dkv) {
        if ((static_cast<size_t>(split_m) * b_sz * hq_sz) > max_sz / skv_sz
                || (static_cast<size_t>(split_m) * b_sz * hq_sz * skv_sz) > max_sz / (128u * sizeof(float))
                || !safe_align256(static_cast<size_t>(split_m) * b_sz * hq_sz * skv_sz * 128u * sizeof(float), req_part)) {
            Py_RETURN_FALSE;
        }
    }
    if (req_delta > max_sz - req_dq_acc || req_part > (max_sz - req_delta - req_dq_acc) / 2u) {
        Py_RETURN_FALSE;
    }
    const size_t req_ws = req_delta + req_dq_acc + 2u * req_part;
    if (ws_bytes < req_ws) {
        Py_RETURN_FALSE;
    }
    const size_t in_aligns[6] = {16u, 16u, 16u, 16u, 16u, 4u};
    const size_t in_min_bytes[6] = {q_bytes, kv_bytes, kv_bytes, q_bytes, q_bytes, lse_bytes};
    const void* out_vars[4] = {
        reinterpret_cast<const void*>(static_cast<uintptr_t>(dq_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(dk_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(dv_v)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(ws_v)),
    };
    const size_t out_aligns[4] = {16u, 16u, 16u, 16u};
    const size_t out_min_bytes[4] = {q_bytes, kv_bytes, kv_bytes, ws_bytes};

    BwdLaunchCtx ctx;
    ctx.ws_bytes = ws_bytes;
    ctx.B = static_cast<int>(B64);
    ctx.Hq = static_cast<int>(Hq64);
    ctx.Hkv = static_cast<int>(Hkv64);
    ctx.Sq = static_cast<int>(Sq64);
    ctx.Skv = static_cast<int>(Skv64);
    ctx.q_seq = q_seq;
    ctx.k_seq = k_seq;
    ctx.v_seq = v_seq;
    ctx.do_seq = do_seq;
    ctx.is_causal = is_causal;
    ctx.is_bf16 = is_bf16;
    ctx.split_head = split_head;
    ctx.split_m = split_m;
    ctx.reduce_dkv = reduce_dkv;
    ctx.scale = scale;
    ctx.dev_id = dev_id;

    char err_buf[256] = {};
    const int rc = g_cuda_eager_launch(
        dev_id, "fa2_d128_eager_bwd",
        in_vars, 6u, out_vars, 4u,
        in_aligns, out_aligns,
        in_min_bytes, out_min_bytes,
        launch_bwd_d128_cb, &ctx,
        err_buf, sizeof(err_buf));
    if (rc == kEagerLaunchDeclined) {
        Py_RETURN_FALSE;
    }
    if (rc != kEagerLaunchOk) {
        if (ctx.cuda_err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "fa2_d128_eager bwd launch failed: %s",
                         cudaGetErrorString(ctx.cuda_err));
        } else {
            PyErr_Format(PyExc_RuntimeError, "fa2_d128_eager bwd launch failed: %s",
                         err_buf[0] ? err_buf : "core eager launch error");
        }
        return nullptr;
    }
    Py_RETURN_TRUE;
}

PyObject* py_stream_hooks_ready(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    return PyBool_FromLong(g_cuda_eager_launch != nullptr ? 1 : 0);
}

PyMethodDef g_methods[] = {
    {"launch_fwd_bf16", reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(py_launch_fwd_bf16)), METH_FASTCALL,
     "Launch SM80/SM89 BF16 D=128 FA2 forward eagerly via core cuda_eager_launch."},
    {"launch_bwd_d128", reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(py_launch_bwd_d128)), METH_FASTCALL,
     "Launch SM80/SM89 BF16/FP16 D=128 FA2 backward eagerly via core cuda_eager_launch."},
    {"stream_hooks_ready", py_stream_hooks_ready, METH_NOARGS,
     "Return True if Jittor core cuda_eager_launch C ABI resolved."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef g_module = {
    PyModuleDef_HEAD_INIT,
    "_jt_fa2_d128_eager",
    "Eager CUDA launch module for SM80/SM89 FA2 D=128 forward and backward.",
    -1,
    g_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

} // namespace

PyMODINIT_FUNC PyInit__jt_fa2_d128_eager(void) {
    resolve_jittor_eager_launch_hook();
    return PyModule_Create(&g_module);
}
