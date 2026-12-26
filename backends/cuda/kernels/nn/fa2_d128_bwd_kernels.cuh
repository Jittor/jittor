#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace jittor {

__device__ __forceinline__ float jt_fa2_d128_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void jt_fa2_d128_cp16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (valid) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void jt_fa2_d128_ldm4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void jt_fa2_d128_ldm4_t(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <typename T>
__device__ __forceinline__ void jt_fa2_d128_mma(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]);

template <>
__device__ __forceinline__ void jt_fa2_d128_mma<__nv_bfloat16>(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <>
__device__ __forceinline__ void jt_fa2_d128_mma<__half>(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <typename T>
__device__ __forceinline__ uint32_t jt_fa2_d128_pack2(float a, float b);

template <>
__device__ __forceinline__ uint32_t jt_fa2_d128_pack2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <>
__device__ __forceinline__ uint32_t jt_fa2_d128_pack2<__half>(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ float2 jt_fa2_d128_unpack2(uint32_t bits);

template <>
__device__ __forceinline__ float2 jt_fa2_d128_unpack2<__nv_bfloat16>(uint32_t bits) {
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&bits);
    return __bfloat1622float2(v);
}

template <>
__device__ __forceinline__ float2 jt_fa2_d128_unpack2<__half>(uint32_t bits) {
    __half2 v = *reinterpret_cast<const __half2*>(&bits);
    return __half22float2(v);
}

__device__ __forceinline__ void jt_fa2_d128_red_add(float* addr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ int jt_fa2_d128_swz(int row, int col_chunk) {
    return col_chunk ^ (row & 7);
}

template <typename T>
__device__ __forceinline__ void jt_fa2_d128_load_64x128_async(
        T* smem, const T* gmem_base, int64_t row_stride, int row_start, int max_rows) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = threadIdx.x + i * 256;
        int r = idx >> 4;
        int c = idx & 15;
        int gr = row_start + r;
        jt_fa2_d128_cp16(
            smem + r * 128 + jt_fa2_d128_swz(r, c) * 8,
            gmem_base + (int64_t)gr * row_stride + c * 8,
            gr < max_rows);
    }
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_fa2_bwd_preprocess_d128(
        const T* __restrict__ O,
        const T* __restrict__ dO,
        float* __restrict__ Delta,
        float* __restrict__ dQ_accum,
        int B, int Hq, int Sq,
        int64_t o_sb, int64_t o_sh, int64_t o_ss,
        int64_t do_sb, int64_t do_sh, int64_t do_ss) {
    int sq = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
    if (sq >= Sq) return;
    int lane16 = threadIdx.x & 15;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int b = (int)blockIdx.z; b < B; b += (int)gridDim.z) {
        for (int h = (int)blockIdx.y; h < Hq; h += (int)gridDim.y) {
            int64_t row_idx = ((int64_t)b * (int64_t)Hq + (int64_t)h) * (int64_t)Sq + (int64_t)sq;
            const T* o_row = O + (int64_t)b * o_sb + (int64_t)h * o_sh + (int64_t)sq * o_ss;
            const T* do_row = dO + (int64_t)b * do_sb + (int64_t)h * do_sh + (int64_t)sq * do_ss;
            uint4 ov = *reinterpret_cast<const uint4*>(o_row + lane16 * 8);
            uint4 dov = *reinterpret_cast<const uint4*>(do_row + lane16 * 8);
            float4* dst = reinterpret_cast<float4*>(dQ_accum + row_idx * 128LL + lane16 * 8);
            dst[0] = z;
            dst[1] = z;
            const uint32_t* o32 = reinterpret_cast<const uint32_t*>(&ov);
            const uint32_t* d32 = reinterpret_cast<const uint32_t*>(&dov);
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 a = jt_fa2_d128_unpack2<T>(o32[k]);
                float2 d = jt_fa2_d128_unpack2<T>(d32[k]);
                acc = fmaf(a.x, d.x, acc);
                acc = fmaf(a.y, d.y, acc);
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (lane16 == 0) Delta[row_idx] = acc;
        }
    }
}

template <typename T, bool REDUCE_DKV>
struct jt_fa2_d128_kv_out {
    using type = T;
};

template <typename T>
struct jt_fa2_d128_kv_out<T, true> {
    using type = float;
};

template <typename T, bool CAUSAL, bool SPLIT_HEAD, int SPLIT_M, bool REDUCE_DKV>
__global__ __launch_bounds__(256, 1) static void jt_fa2_bwd_d128_kernel(
        const T* __restrict__ Q,
        const T* __restrict__ K,
        const T* __restrict__ V,
        const T* __restrict__ dO,
        const float* __restrict__ LSE,
        const float* __restrict__ Delta,
        float* __restrict__ dQ_accum,
        typename jt_fa2_d128_kv_out<T, REDUCE_DKV>::type* __restrict__ dK_out,
        typename jt_fa2_d128_kv_out<T, REDUCE_DKV>::type* __restrict__ dV_out,
        int B, int Hq, int Hkv, int Sq, int Skv,
        int64_t q_sb, int64_t q_sh, int64_t q_ss,
        int64_t k_sb, int64_t k_sh, int64_t k_ss,
        int64_t v_sb, int64_t v_sh, int64_t v_ss,
        int64_t do_sb, int64_t do_sh, int64_t do_ss,
        int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
        int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
        int64_t split_stride,
        float scale) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int D = 128;
    constexpr float LOG2E = 1.4426950408889634074f;

    const int n_tile = (int)blockIdx.y;
    const int n_start = n_tile * BN;
    if (n_start >= Skv) return;

    const int group = Hq / Hkv;
    const int b = SPLIT_HEAD ? ((int)blockIdx.x / Hq) : ((int)blockIdx.x / Hkv);
    const int out_h = SPLIT_HEAD ? ((int)blockIdx.x - b * Hq) : ((int)blockIdx.x - b * Hkv);
    const int hkv = SPLIT_HEAD ? (out_h / group) : out_h;
    const int gh_start = 0;
    const int gh_end = SPLIT_HEAD ? 1 : group;

    const int full_start_m = CAUSAL ? (n_start / BM) : 0;
    const int full_num_m = (Sq + BM - 1) / BM;
    int m_lo = full_start_m;
    int m_hi = full_num_m;
    const int sm_id = (SPLIT_M > 1) ? (int)blockIdx.z : 0;
    if (SPLIT_M > 1) {
        int total_m = full_num_m - full_start_m;
        if (total_m < 0) total_m = 0;
        int chunk = (total_m + SPLIT_M - 1) / SPLIT_M;
        m_lo = full_start_m + sm_id * chunk;
        m_hi = m_lo + chunk;
        if (m_hi > full_num_m) m_hi = full_num_m;
    }
    const int m_count = (m_hi > m_lo) ? (m_hi - m_lo) : 0;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm4 = warp >> 1;
    const int wn2 = warp & 1;
    const int wr2 = warp >> 2;
    const int wd4 = warp & 3;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const T* k_ptr = K + (int64_t)b * k_sb + (int64_t)hkv * k_sh;
    const T* v_ptr = V + (int64_t)b * v_sb + (int64_t)hkv * v_sh;

    // 96.5 KB dynamic SMEM:
    //   sK (16KB) | sV (16KB) | sQ (16KB) | sdO (16KB) |
    //   sDQ (32KB = sP (8KB) | sdS (8KB) | sExtra (16KB)) | sLse (256B) | sDelta (256B)
    extern __shared__ char smem_raw[];
    T* sK = reinterpret_cast<T*>(smem_raw);
    T* sV = sK + BN * D;
    T* sQ = sV + BN * D;
    T* sdO = sQ + BM * D;
    T* sP = sdO + BM * D;
    T* sdS = sP + BM * BN;
    float* sDQ = reinterpret_cast<float*>(sP);
    float* sLse = sDQ + BM * D;
    float* sDelta = sLse + BM;

    float dk_acc[2][4][4];
    float dv_acc[2][4][4];
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            dk_acc[ri][ci][0] = dk_acc[ri][ci][1] = dk_acc[ri][ci][2] = dk_acc[ri][ci][3] = 0.0f;
            dv_acc[ri][ci][0] = dv_acc[ri][ci][1] = dv_acc[ri][ci][2] = dv_acc[ri][ci][3] = 0.0f;
        }
    }

    if (m_count > 0) {
        const float scale_log2 = scale * LOG2E;
        const int b_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
        const int b_k_half = (lane >> 3) & 1;
        const int bt_row_off = (lane & 15);
        const int bt_col_half = (lane >> 4) & 1;
        const int pt_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
        const int pt_col_half = (lane >> 3) & 1;
        const int dq_col = threadIdx.x & 127;
        const int dq_cc = dq_col >> 3;
        const int dq_off = dq_col & 7;
        const int dq_row_off = threadIdx.x >> 7;

        const int first_m = m_lo * BM;
        const int first_hq = SPLIT_HEAD ? out_h : (hkv * group + gh_start);
        const int first_bhq = b * Hq + first_hq;
        jt_fa2_d128_load_64x128_async<T>(sK, k_ptr, k_ss, n_start, Skv);
        jt_fa2_d128_load_64x128_async<T>(sV, v_ptr, v_ss, n_start, Skv);
        jt_fa2_d128_load_64x128_async<T>(
            sQ, Q + (int64_t)b * q_sb + (int64_t)first_hq * q_sh, q_ss, first_m, Sq);
        jt_fa2_d128_load_64x128_async<T>(
            sdO, dO + (int64_t)b * do_sb + (int64_t)first_hq * do_sh, do_ss, first_m, Sq);
        asm volatile("cp.async.commit_group;\n" ::);
        if (threadIdx.x < BM) {
            int gm = first_m + threadIdx.x;
            sLse[threadIdx.x] = (gm < Sq) ? (LSE[(int64_t)first_bhq * Sq + gm] * LOG2E) : 0.0f;
            sDelta[threadIdx.x] = (gm < Sq) ? Delta[(int64_t)first_bhq * Sq + gm] : 0.0f;
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        int prev_m_start = -1;
        float* prev_dq_head = nullptr;

        for (int gh = gh_start; gh < gh_end; ++gh) {
            const int hq = SPLIT_HEAD ? out_h : (hkv * group + gh);
            const int bhq = b * Hq + hq;
            const T* q_ptr = Q + (int64_t)b * q_sb + (int64_t)hq * q_sh;
            const T* do_ptr = dO + (int64_t)b * do_sb + (int64_t)hq * do_sh;
            float* dq_acc_head = dQ_accum + (int64_t)bhq * Sq * D;

            for (int step = 0; step < m_count; ++step) {
                const int m_tile = m_lo + step;
                const int m_start = m_tile * BM;

                // GEMM 1: S = Q @ K^T -> [64, 64] (4x2 warps)
                // Concurrently drain rows 0..31 of previous tile's sDQ (clearing sP+sdS).
                float s_acc[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    s_acc[j][0] = s_acc[j][1] = s_acc[j][2] = s_acc[j][3] = 0.0f;

                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    int qr = wm4 * 16 + bt_row_off;
                    int qc = kd * 2 + bt_col_half;
                    uint32_t qa[4], b0[2], b1[2], b2[2], b3[2];
                    jt_fa2_d128_ldm4(qa[0], qa[1], qa[2], qa[3],
                                     sQ + qr * D + jt_fa2_d128_swz(qr, qc) * 8);
                    int kr0 = wn2 * 32 + b_row_off;
                    int kr1 = kr0 + 16;
                    int kc = kd * 2 + b_k_half;
                    jt_fa2_d128_ldm4(b0[0], b0[1], b1[0], b1[1],
                                     sK + kr0 * D + jt_fa2_d128_swz(kr0, kc) * 8);
                    jt_fa2_d128_ldm4(b2[0], b2[1], b3[0], b3[1],
                                     sK + kr1 * D + jt_fa2_d128_swz(kr1, kc) * 8);
                    jt_fa2_d128_mma<T>(s_acc[0], qa, b0, s_acc[0]);
                    jt_fa2_d128_mma<T>(s_acc[1], qa, b1, s_acc[1]);
                    jt_fa2_d128_mma<T>(s_acc[2], qa, b2, s_acc[2]);
                    jt_fa2_d128_mma<T>(s_acc[3], qa, b3, s_acc[3]);
                    if (prev_m_start >= 0) {
                        #pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
                            int row = (kd * 2 + ii) * 2 + dq_row_off;
                            int gm = prev_m_start + row;
                            if (gm < Sq) {
                                float val = sDQ[row * D + jt_fa2_d128_swz(row, dq_cc) * 8 + dq_off];
                                jt_fa2_d128_red_add(prev_dq_head + (int64_t)gm * D + dq_col, val);
                            }
                        }
                    }
                }
                if (prev_m_start >= 0) {
                    __syncthreads();
                }

                // Softmax -> P in registers + store to sP
                const int r0 = wm4 * 16 + g;
                const int r1 = r0 + 8;
                const int gm0 = m_start + r0;
                const int gm1 = m_start + r1;
                const float l0 = sLse[r0];
                const float l1 = sLse[r1];
                const float d0 = sDelta[r0];
                const float d1 = sDelta[r1];
                const bool need_mask = (m_start + BM > Sq) || (n_start + BN > Skv)
                    || (CAUSAL && (m_start < n_start + BN));

                float p_reg[4][4];
                if (need_mask) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int c0 = wn2 * 32 + j * 8 + t4 * 2;
                        int gn0 = n_start + c0;
                        int gn1 = gn0 + 1;
                        bool m00 = (gm0 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm0);
                        bool m01 = (gm0 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm0);
                        bool m10 = (gm1 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm1);
                        bool m11 = (gm1 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm1);
                        p_reg[j][0] = m00 ? jt_fa2_d128_ex2(fmaf(s_acc[j][0], scale_log2, -l0)) : 0.0f;
                        p_reg[j][1] = m01 ? jt_fa2_d128_ex2(fmaf(s_acc[j][1], scale_log2, -l0)) : 0.0f;
                        p_reg[j][2] = m10 ? jt_fa2_d128_ex2(fmaf(s_acc[j][2], scale_log2, -l1)) : 0.0f;
                        p_reg[j][3] = m11 ? jt_fa2_d128_ex2(fmaf(s_acc[j][3], scale_log2, -l1)) : 0.0f;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p_reg[j][0] = jt_fa2_d128_ex2(fmaf(s_acc[j][0], scale_log2, -l0));
                        p_reg[j][1] = jt_fa2_d128_ex2(fmaf(s_acc[j][1], scale_log2, -l0));
                        p_reg[j][2] = jt_fa2_d128_ex2(fmaf(s_acc[j][2], scale_log2, -l1));
                        p_reg[j][3] = jt_fa2_d128_ex2(fmaf(s_acc[j][3], scale_log2, -l1));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int cc = wn2 * 4 + j;
                    *reinterpret_cast<uint32_t*>(sP + r0 * BN + jt_fa2_d128_swz(r0, cc) * 8 + t4 * 2) =
                        jt_fa2_d128_pack2<T>(p_reg[j][0], p_reg[j][1]);
                    *reinterpret_cast<uint32_t*>(sP + r1 * BN + jt_fa2_d128_swz(r1, cc) * 8 + t4 * 2) =
                        jt_fa2_d128_pack2<T>(p_reg[j][2], p_reg[j][3]);
                }

                // GEMM 2: dP = dO @ V^T -> [64, 64] (sdO already prefetched, zero barrier!)
                float dp_acc[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    dp_acc[j][0] = dp_acc[j][1] = dp_acc[j][2] = dp_acc[j][3] = 0.0f;

                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    int dr = wm4 * 16 + bt_row_off;
                    int dc = kd * 2 + bt_col_half;
                    uint32_t da[4], b0[2], b1[2], b2[2], b3[2];
                    jt_fa2_d128_ldm4(da[0], da[1], da[2], da[3],
                                     sdO + dr * D + jt_fa2_d128_swz(dr, dc) * 8);
                    int vr0 = wn2 * 32 + b_row_off;
                    int vr1 = vr0 + 16;
                    int vc = kd * 2 + b_k_half;
                    jt_fa2_d128_ldm4(b0[0], b0[1], b1[0], b1[1],
                                     sV + vr0 * D + jt_fa2_d128_swz(vr0, vc) * 8);
                    jt_fa2_d128_ldm4(b2[0], b2[1], b3[0], b3[1],
                                     sV + vr1 * D + jt_fa2_d128_swz(vr1, vc) * 8);
                    jt_fa2_d128_mma<T>(dp_acc[0], da, b0, dp_acc[0]);
                    jt_fa2_d128_mma<T>(dp_acc[1], da, b1, dp_acc[1]);
                    jt_fa2_d128_mma<T>(dp_acc[2], da, b2, dp_acc[2]);
                    jt_fa2_d128_mma<T>(dp_acc[3], da, b3, dp_acc[3]);
                }

                // dS = P * (dP - Delta) -> store to sdS
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int cc = wn2 * 4 + j;
                    float ds00 = p_reg[j][0] * (dp_acc[j][0] - d0);
                    float ds01 = p_reg[j][1] * (dp_acc[j][1] - d0);
                    float ds10 = p_reg[j][2] * (dp_acc[j][2] - d1);
                    float ds11 = p_reg[j][3] * (dp_acc[j][3] - d1);
                    *reinterpret_cast<uint32_t*>(sdS + r0 * BN + jt_fa2_d128_swz(r0, cc) * 8 + t4 * 2) =
                        jt_fa2_d128_pack2<T>(ds00, ds01);
                    *reinterpret_cast<uint32_t*>(sdS + r1 * BN + jt_fa2_d128_swz(r1, cc) * 8 + t4 * 2) =
                        jt_fa2_d128_pack2<T>(ds10, ds11);
                }
                __syncthreads();

                // GEMM 3: dV += P^T @ dO -> [64, 128] (2x4 warps)
                // Concurrently drain rows 32..47 of previous tile's sDQ.
                #pragma unroll
                for (int km = 0; km < 4; ++km) {
                    int pr = km * 16 + pt_row_off;
                    int pc0 = wr2 * 4 + pt_col_half;
                    int pc1 = pc0 + 2;
                    uint32_t pa0[4], pa1[4], b0[2], b1[2], b2[2], b3[2];
                    jt_fa2_d128_ldm4_t(pa0[0], pa0[1], pa0[2], pa0[3],
                                       sP + pr * BN + jt_fa2_d128_swz(pr, pc0) * 8);
                    jt_fa2_d128_ldm4_t(pa1[0], pa1[1], pa1[2], pa1[3],
                                       sP + pr * BN + jt_fa2_d128_swz(pr, pc1) * 8);
                    int dr = km * 16 + bt_row_off;
                    int dc0 = wd4 * 4 + bt_col_half;
                    int dc1 = dc0 + 2;
                    jt_fa2_d128_ldm4_t(b0[0], b0[1], b1[0], b1[1],
                                       sdO + dr * D + jt_fa2_d128_swz(dr, dc0) * 8);
                    jt_fa2_d128_ldm4_t(b2[0], b2[1], b3[0], b3[1],
                                       sdO + dr * D + jt_fa2_d128_swz(dr, dc1) * 8);
                    jt_fa2_d128_mma<T>(dv_acc[0][0], pa0, b0, dv_acc[0][0]);
                    jt_fa2_d128_mma<T>(dv_acc[1][0], pa1, b0, dv_acc[1][0]);
                    jt_fa2_d128_mma<T>(dv_acc[0][1], pa0, b1, dv_acc[0][1]);
                    jt_fa2_d128_mma<T>(dv_acc[1][1], pa1, b1, dv_acc[1][1]);
                    jt_fa2_d128_mma<T>(dv_acc[0][2], pa0, b2, dv_acc[0][2]);
                    jt_fa2_d128_mma<T>(dv_acc[1][2], pa1, b2, dv_acc[1][2]);
                    jt_fa2_d128_mma<T>(dv_acc[0][3], pa0, b3, dv_acc[0][3]);
                    jt_fa2_d128_mma<T>(dv_acc[1][3], pa1, b3, dv_acc[1][3]);
                    if (prev_m_start >= 0) {
                        #pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
                            int row = (16 + km * 2 + ii) * 2 + dq_row_off;
                            int gm = prev_m_start + row;
                            if (gm < Sq) {
                                float val = sDQ[row * D + jt_fa2_d128_swz(row, dq_cc) * 8 + dq_off];
                                jt_fa2_d128_red_add(prev_dq_head + (int64_t)gm * D + dq_col, val);
                            }
                        }
                    }
                }

                // GEMM 4: dK += dS^T @ Q -> [64, 128] (2x4 warps)
                // Concurrently drain rows 48..63 of previous tile's sDQ.
                #pragma unroll
                for (int km = 0; km < 4; ++km) {
                    int pr = km * 16 + pt_row_off;
                    int pc0 = wr2 * 4 + pt_col_half;
                    int pc1 = pc0 + 2;
                    uint32_t dsa0[4], dsa1[4], b0[2], b1[2], b2[2], b3[2];
                    jt_fa2_d128_ldm4_t(dsa0[0], dsa0[1], dsa0[2], dsa0[3],
                                       sdS + pr * BN + jt_fa2_d128_swz(pr, pc0) * 8);
                    jt_fa2_d128_ldm4_t(dsa1[0], dsa1[1], dsa1[2], dsa1[3],
                                       sdS + pr * BN + jt_fa2_d128_swz(pr, pc1) * 8);
                    int qr = km * 16 + bt_row_off;
                    int qc0 = wd4 * 4 + bt_col_half;
                    int qc1 = qc0 + 2;
                    jt_fa2_d128_ldm4_t(b0[0], b0[1], b1[0], b1[1],
                                       sQ + qr * D + jt_fa2_d128_swz(qr, qc0) * 8);
                    jt_fa2_d128_ldm4_t(b2[0], b2[1], b3[0], b3[1],
                                       sQ + qr * D + jt_fa2_d128_swz(qr, qc1) * 8);
                    jt_fa2_d128_mma<T>(dk_acc[0][0], dsa0, b0, dk_acc[0][0]);
                    jt_fa2_d128_mma<T>(dk_acc[1][0], dsa1, b0, dk_acc[1][0]);
                    jt_fa2_d128_mma<T>(dk_acc[0][1], dsa0, b1, dk_acc[0][1]);
                    jt_fa2_d128_mma<T>(dk_acc[1][1], dsa1, b1, dk_acc[1][1]);
                    jt_fa2_d128_mma<T>(dk_acc[0][2], dsa0, b2, dk_acc[0][2]);
                    jt_fa2_d128_mma<T>(dk_acc[1][2], dsa1, b2, dk_acc[1][2]);
                    jt_fa2_d128_mma<T>(dk_acc[0][3], dsa0, b3, dk_acc[0][3]);
                    jt_fa2_d128_mma<T>(dk_acc[1][3], dsa1, b3, dk_acc[1][3]);
                    if (prev_m_start >= 0) {
                        #pragma unroll
                        for (int ii = 0; ii < 2; ++ii) {
                            int row = (24 + km * 2 + ii) * 2 + dq_row_off;
                            int gm = prev_m_start + row;
                            if (gm < Sq) {
                                float val = sDQ[row * D + jt_fa2_d128_swz(row, dq_cc) * 8 + dq_off];
                                jt_fa2_d128_red_add(prev_dq_head + (int64_t)gm * D + dq_col, val);
                            }
                        }
                    }
                }

                // Both sQ and sdO are now dead; prefetch next (sQ, sdO, sLse, sDelta)
                // behind GEMM 5 + sDQ staging (including across GQA heads).
                __syncthreads();
                const bool has_next_m = (step + 1 < m_count);
                const bool has_next_gh = (!has_next_m) && (!SPLIT_HEAD) && (gh + 1 < gh_end);
                if (has_next_m || has_next_gh) {
                    const int nxt_m = has_next_m ? ((m_lo + step + 1) * BM) : first_m;
                    const int nxt_hq = has_next_m ? hq : (hkv * group + gh + 1);
                    const int nxt_bhq = b * Hq + nxt_hq;
                    const T* nxt_qp = has_next_m ? q_ptr : (Q + (int64_t)b * q_sb + (int64_t)nxt_hq * q_sh);
                    const T* nxt_dop = has_next_m ? do_ptr : (dO + (int64_t)b * do_sb + (int64_t)nxt_hq * do_sh);
                    jt_fa2_d128_load_64x128_async<T>(sQ, nxt_qp, q_ss, nxt_m, Sq);
                    jt_fa2_d128_load_64x128_async<T>(sdO, nxt_dop, do_ss, nxt_m, Sq);
                    asm volatile("cp.async.commit_group;\n" ::);
                    if (threadIdx.x < BM) {
                        int gm = nxt_m + threadIdx.x;
                        sLse[threadIdx.x] = (gm < Sq) ? (LSE[(int64_t)nxt_bhq * Sq + gm] * LOG2E) : 0.0f;
                        sDelta[threadIdx.x] = (gm < Sq) ? Delta[(int64_t)nxt_bhq * Sq + gm] : 0.0f;
                    }
                }

                // GEMM 5: dQ_tile = dS @ K -> [64, 128] (2x4 warps)
                float dq_acc[2][4][4];
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    #pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        dq_acc[ri][ci][0] = dq_acc[ri][ci][1] = dq_acc[ri][ci][2] = dq_acc[ri][ci][3] = 0.0f;
                    }
                }

                #pragma unroll
                for (int kn = 0; kn < 4; ++kn) {
                    int mr0 = wr2 * 32 + bt_row_off;
                    int mr1 = mr0 + 16;
                    int mc = kn * 2 + bt_col_half;
                    uint32_t dsa0[4], dsa1[4], b0[2], b1[2], b2[2], b3[2];
                    jt_fa2_d128_ldm4(dsa0[0], dsa0[1], dsa0[2], dsa0[3],
                                     sdS + mr0 * BN + jt_fa2_d128_swz(mr0, mc) * 8);
                    jt_fa2_d128_ldm4(dsa1[0], dsa1[1], dsa1[2], dsa1[3],
                                     sdS + mr1 * BN + jt_fa2_d128_swz(mr1, mc) * 8);
                    int kr = kn * 16 + bt_row_off;
                    int kc0 = wd4 * 4 + bt_col_half;
                    int kc1 = kc0 + 2;
                    jt_fa2_d128_ldm4_t(b0[0], b0[1], b1[0], b1[1],
                                       sK + kr * D + jt_fa2_d128_swz(kr, kc0) * 8);
                    jt_fa2_d128_ldm4_t(b2[0], b2[1], b3[0], b3[1],
                                       sK + kr * D + jt_fa2_d128_swz(kr, kc1) * 8);
                    jt_fa2_d128_mma<T>(dq_acc[0][0], dsa0, b0, dq_acc[0][0]);
                    jt_fa2_d128_mma<T>(dq_acc[1][0], dsa1, b0, dq_acc[1][0]);
                    jt_fa2_d128_mma<T>(dq_acc[0][1], dsa0, b1, dq_acc[0][1]);
                    jt_fa2_d128_mma<T>(dq_acc[1][1], dsa1, b1, dq_acc[1][1]);
                    jt_fa2_d128_mma<T>(dq_acc[0][2], dsa0, b2, dq_acc[0][2]);
                    jt_fa2_d128_mma<T>(dq_acc[1][2], dsa1, b2, dq_acc[1][2]);
                    jt_fa2_d128_mma<T>(dq_acc[0][3], dsa0, b3, dq_acc[0][3]);
                    jt_fa2_d128_mma<T>(dq_acc[1][3], dsa1, b3, dq_acc[1][3]);
                }

                // Stage dQ into sDQ (32 KB = [sP|sdS|sExtra], disjoint from sQ and sdO)
                __syncthreads();
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int r_a = wr2 * 32 + ri * 16 + g;
                    int r_b = r_a + 8;
                    #pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        int cc = wd4 * 4 + ci;
                        int off = t4 * 2;
                        *reinterpret_cast<float2*>(
                            sDQ + r_a * D + jt_fa2_d128_swz(r_a, cc) * 8 + off) =
                            make_float2(dq_acc[ri][ci][0], dq_acc[ri][ci][1]);
                        *reinterpret_cast<float2*>(
                            sDQ + r_b * D + jt_fa2_d128_swz(r_b, cc) * 8 + off) =
                            make_float2(dq_acc[ri][ci][2], dq_acc[ri][ci][3]);
                    }
                }

                if (has_next_m || has_next_gh) {
                    asm volatile("cp.async.wait_group 0;\n" ::);
                    __syncthreads();
                    prev_m_start = m_start;
                    prev_dq_head = dq_acc_head;
                } else {
                    __syncthreads();
                    #pragma unroll
                    for (int iter = 0; iter < 32; ++iter) {
                        int row = iter * 2 + dq_row_off;
                        int gm = m_start + row;
                        if (gm < Sq) {
                            float val = sDQ[row * D + jt_fa2_d128_swz(row, dq_cc) * 8 + dq_off];
                            jt_fa2_d128_red_add(dq_acc_head + (int64_t)gm * D + dq_col, val);
                        }
                    }
                    prev_m_start = -1;
                }
            }
        }
    }

    // Epilogue: store dK (scaled) and dV through sK/sV with coalesced 128-bit writes.
    // When REDUCE_DKV is true, keep split/GQA partials in FP32 so opposite-sign
    // partials never overflow FP16 before reduction.
    __syncthreads();
    using OutKV = typename jt_fa2_d128_kv_out<T, REDUCE_DKV>::type;
    OutKV* dk_ptr = dK_out + (int64_t)sm_id * split_stride + (int64_t)b * dk_sb + (int64_t)out_h * dk_sh;
    OutKV* dv_ptr = dV_out + (int64_t)sm_id * split_stride + (int64_t)b * dv_sb + (int64_t)out_h * dv_sh;
    if constexpr (REDUCE_DKV) {
        // sK (16KB) + sV (16KB) = 32KB == 64 * 128 * sizeof(float).
        float* s_part = reinterpret_cast<float*>(sK);
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int r_a = wr2 * 32 + ri * 16 + g;
            int r_b = r_a + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int c0 = wd4 * 32 + ci * 8 + t4 * 2;
                *reinterpret_cast<float2*>(s_part + r_a * D + c0) =
                    make_float2(dk_acc[ri][ci][0] * scale, dk_acc[ri][ci][1] * scale);
                *reinterpret_cast<float2*>(s_part + r_b * D + c0) =
                    make_float2(dk_acc[ri][ci][2] * scale, dk_acc[ri][ci][3] * scale);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = threadIdx.x + i * 256;
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n_start + r;
            if (gn < Skv) {
                *reinterpret_cast<float4*>(dk_ptr + (int64_t)gn * dk_ss + c * 4) =
                    *reinterpret_cast<const float4*>(s_part + r * D + c * 4);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int r_a = wr2 * 32 + ri * 16 + g;
            int r_b = r_a + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int c0 = wd4 * 32 + ci * 8 + t4 * 2;
                *reinterpret_cast<float2*>(s_part + r_a * D + c0) =
                    make_float2(dv_acc[ri][ci][0], dv_acc[ri][ci][1]);
                *reinterpret_cast<float2*>(s_part + r_b * D + c0) =
                    make_float2(dv_acc[ri][ci][2], dv_acc[ri][ci][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = threadIdx.x + i * 256;
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n_start + r;
            if (gn < Skv) {
                *reinterpret_cast<float4*>(dv_ptr + (int64_t)gn * dv_ss + c * 4) =
                    *reinterpret_cast<const float4*>(s_part + r * D + c * 4);
            }
        }
    } else {
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int r_a = wr2 * 32 + ri * 16 + g;
            int r_b = r_a + 8;
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                int c0 = wd4 * 32 + ci * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(sK + r_a * D + c0) =
                    jt_fa2_d128_pack2<T>(dk_acc[ri][ci][0] * scale, dk_acc[ri][ci][1] * scale);
                *reinterpret_cast<uint32_t*>(sK + r_b * D + c0) =
                    jt_fa2_d128_pack2<T>(dk_acc[ri][ci][2] * scale, dk_acc[ri][ci][3] * scale);
                *reinterpret_cast<uint32_t*>(sV + r_a * D + c0) =
                    jt_fa2_d128_pack2<T>(dv_acc[ri][ci][0], dv_acc[ri][ci][1]);
                *reinterpret_cast<uint32_t*>(sV + r_b * D + c0) =
                    jt_fa2_d128_pack2<T>(dv_acc[ri][ci][2], dv_acc[ri][ci][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = threadIdx.x + i * 256;
            int r = idx >> 4;
            int c = idx & 15;
            int gn = n_start + r;
            if (gn < Skv) {
                *reinterpret_cast<uint4*>(dk_ptr + (int64_t)gn * dk_ss + c * 8) =
                    *reinterpret_cast<const uint4*>(sK + r * D + c * 8);
                *reinterpret_cast<uint4*>(dv_ptr + (int64_t)gn * dv_ss + c * 8) =
                    *reinterpret_cast<const uint4*>(sV + r * D + c * 8);
            }
        }
    }
}

template <typename T, bool REDUCE_DKV, int SPLIT_M>
__global__ __launch_bounds__(256) static void jt_fa2_bwd_convert_d128(
        const float* __restrict__ dQ_accum,
        const float* __restrict__ dK_part,
        const float* __restrict__ dV_part,
        T* __restrict__ dQ,
        T* __restrict__ dK,
        T* __restrict__ dV,
        int B, int Hq, int Hkv, int Sq, int Skv,
        int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
        int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
        int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
        int64_t split_stride,
        float scale) {
    int s_pos = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
    int lane16 = threadIdx.x & 15;
    for (int b = (int)blockIdx.z; b < B; b += (int)gridDim.z) {
        for (int h = (int)blockIdx.y; h < Hq; h += (int)gridDim.y) {
            if (s_pos < Sq) {
                int64_t row_idx = ((int64_t)b * (int64_t)Hq + (int64_t)h) * (int64_t)Sq + (int64_t)s_pos;
                const float4* src = reinterpret_cast<const float4*>(dQ_accum + row_idx * 128LL + lane16 * 8);
                float4 v0 = src[0];
                float4 v1 = src[1];
                uint4 packed;
                packed.x = jt_fa2_d128_pack2<T>(v0.x * scale, v0.y * scale);
                packed.y = jt_fa2_d128_pack2<T>(v0.z * scale, v0.w * scale);
                packed.z = jt_fa2_d128_pack2<T>(v1.x * scale, v1.y * scale);
                packed.w = jt_fa2_d128_pack2<T>(v1.z * scale, v1.w * scale);
                *reinterpret_cast<uint4*>(
                    dQ + (int64_t)b * dq_sb + (int64_t)h * dq_sh + (int64_t)s_pos * dq_ss + lane16 * 8) = packed;
            }
            if (REDUCE_DKV && h < Hkv && s_pos < Skv) {
                int group = Hq / Hkv;
                float ksum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float vsum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                int64_t part_sh = (int64_t)Skv * 128LL;
                int64_t part_sb = (int64_t)Hq * part_sh;
                int64_t base_off = (int64_t)b * part_sb
                    + (int64_t)(h * group) * part_sh + (int64_t)s_pos * 128LL + lane16 * 8;
                #pragma unroll
                for (int sm = 0; sm < SPLIT_M; ++sm) {
                    int64_t sm_off = base_off + (int64_t)sm * split_stride;
                    for (int gh = 0; gh < group; ++gh) {
                        const float4* kp4 = reinterpret_cast<const float4*>(dK_part + sm_off + (int64_t)gh * part_sh);
                        const float4* vp4 = reinterpret_cast<const float4*>(dV_part + sm_off + (int64_t)gh * part_sh);
                        float4 k0 = kp4[0];
                        float4 k1 = kp4[1];
                        float4 v0 = vp4[0];
                        float4 v1 = vp4[1];
                        ksum[0] += k0.x;
                        ksum[1] += k0.y;
                        ksum[2] += k0.z;
                        ksum[3] += k0.w;
                        ksum[4] += k1.x;
                        ksum[5] += k1.y;
                        ksum[6] += k1.z;
                        ksum[7] += k1.w;
                        vsum[0] += v0.x;
                        vsum[1] += v0.y;
                        vsum[2] += v0.z;
                        vsum[3] += v0.w;
                        vsum[4] += v1.x;
                        vsum[5] += v1.y;
                        vsum[6] += v1.z;
                        vsum[7] += v1.w;
                    }
                }
                uint4 kp, vp;
                kp.x = jt_fa2_d128_pack2<T>(ksum[0], ksum[1]);
                kp.y = jt_fa2_d128_pack2<T>(ksum[2], ksum[3]);
                kp.z = jt_fa2_d128_pack2<T>(ksum[4], ksum[5]);
                kp.w = jt_fa2_d128_pack2<T>(ksum[6], ksum[7]);
                vp.x = jt_fa2_d128_pack2<T>(vsum[0], vsum[1]);
                vp.y = jt_fa2_d128_pack2<T>(vsum[2], vsum[3]);
                vp.z = jt_fa2_d128_pack2<T>(vsum[4], vsum[5]);
                vp.w = jt_fa2_d128_pack2<T>(vsum[6], vsum[7]);
                *reinterpret_cast<uint4*>(
                    dK + (int64_t)b * dk_sb + (int64_t)h * dk_sh + (int64_t)s_pos * dk_ss + lane16 * 8) = kp;
                *reinterpret_cast<uint4*>(
                    dV + (int64_t)b * dv_sb + (int64_t)h * dv_sh + (int64_t)s_pos * dv_ss + lane16 * 8) = vp;
            }
        }
    }
}

} // namespace jittor
