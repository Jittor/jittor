#include <cstdint>
#include "kernel_operator.h"
#include "acl/acl.h"
using namespace AscendC;

static constexpr uint32_t HD = 128;
static constexpr uint32_t CHUNK_BT = 64;
static constexpr uint32_t FULL_S = HD * HD;          // 16384
static constexpr uint32_t HALF_S = 64 * HD;          // 8192
static constexpr uint32_t CHUNK_MAT = CHUNK_BT * HD; // 8192
static constexpr uint32_t HALF_MAT = 32 * HD;        // 4096

// Per-AIC workspace stride in bytes (96 KB per AIC core; 20 * 96 KB = 1.92 MB, 100% L2 resident!):
//   0      ..  32 KB: ws_WH_f  [64, 128]  fp32
//   32 KB  ..  96 KB: ws_dH_f  [128, 128] fp32
// AIC reads H_bf and v_new directly from hallGm / vnewGm (eliminating 48 KiB/chunk duplicate writes!).
static constexpr uint64_t WS_STRIDE_BYTES = 96ULL * 1024ULL;
static constexpr uint64_t OFF_WH_F  = 0ULL;
static constexpr uint64_t OFF_DH_F  = 32ULL * 1024ULL;

// Helper for AIC: load 2D ND matrix [M, K] bf16 from GM into L1 NZ [K/16, M, 16]
__aicore__ inline void aic_load_nd_to_l1_nz(
    LocalTensor<bfloat16_t>& l1,
    GlobalTensor<bfloat16_t>& gm,
    uint64_t gm_off,
    uint16_t M,
    uint16_t K
) {
    Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = M;
    p.dValue = K;
    p.srcNdMatrixStride = 0;
    p.srcDValue = K;
    p.dstNzC0Stride = M;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    DataCopy(l1, gm[gm_off], p);
}

// Helper for AIC: LoadData L1 NZ [K/16, M, 16] -> L0A [M/16, K/16, 16, 16] (row-major tile order)
__aicore__ inline void aic_l1_to_l0a(
    LocalTensor<bfloat16_t>& l0a,
    LocalTensor<bfloat16_t>& l1,
    uint32_t m_tiles,
    uint32_t k_tiles
) {
    for (uint32_t mt = 0; mt < m_tiles; ++mt) {
        LoadData2DParams ld(mt, (uint8_t)k_tiles, (uint16_t)m_tiles, 0, 0, false, 0);
        LoadData(l0a[mt * k_tiles * 256], l1, ld);
    }
}

// Helper for AIC: LoadData L1 NZ [N/16, K, 16] -> L0B [K/16, N/16, 16, 16] (transposed 16x16 fractals)
__aicore__ inline void aic_l1_to_l0b(
    LocalTensor<bfloat16_t>& l0b,
    LocalTensor<bfloat16_t>& l1,
    uint32_t k_tiles,
    uint32_t n_tiles
) {
    for (uint32_t kt = 0; kt < k_tiles; ++kt) {
        LoadData2DParams ld(kt, (uint8_t)n_tiles, (uint16_t)k_tiles, 0, 0, true, 0);
        LoadData(l0b[kt * n_tiles * 256], l1, ld);
    }
}

extern "C" __global__ __aicore__ void acl_gdn_chunk_h_mix_kernel(
    GM_ADDR w_addr,        // [Hv, TotalNC, 64, 128] bf16
    GM_ADDR u_addr,        // [Hv, TotalNC, 64, 128] bf16
    GM_ADDR kdt_addr,      // [Hv, TotalNC, 64, 128] bf16
    GM_ADDR glast_addr,    // [Hv, TotalNC, 8] fp32
    GM_ADDR seq_cu_addr,   // [N+1] int32
    GM_ADDR slot_addr,     // [N] int32
    GM_ADDR init_addr,     // [N] int32
    GM_ADDR hall_addr,     // [Hv, TotalNC, 128, 128] bf16
    GM_ADDR vnew_addr,     // [Hv, TotalNC, 64, 128] bf16
    GM_ADDR state_addr,    // [num_slots, Hv, 128, 128] fp32 (in-place!)
    GM_ADDR ws_addr,       // [20 * WS_STRIDE_BYTES] uint8
    uint32_t N,
    uint32_t H_v,
    uint32_t TotalNC,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    uint32_t total_tasks = N * H_v;

    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf_H;
        TBuf<TPosition::VECCALC> buf_Hbf;
        TBuf<TPosition::VECCALC> buf_V;
        TBuf<TPosition::VECCALC> buf_WH;
        TBuf<TPosition::VECCALC> buf_io;

        pipe.InitBuffer(buf_H,   HALF_S * sizeof(float));        // 32 KB
        pipe.InitBuffer(buf_Hbf, HALF_S * sizeof(bfloat16_t));   // 16 KB
        pipe.InitBuffer(buf_V,   HALF_MAT * sizeof(float));      // 16 KB
        pipe.InitBuffer(buf_WH,  HALF_MAT * sizeof(float));      // 16 KB
        pipe.InitBuffer(buf_io,  HALF_MAT * sizeof(bfloat16_t)); //  8 KB

        LocalTensor<float> H = buf_H.Get<float>();
        LocalTensor<bfloat16_t> Hbf = buf_Hbf.Get<bfloat16_t>();
        LocalTensor<float> V = buf_V.Get<float>();
        LocalTensor<float> WH = buf_WH.Get<float>();
        LocalTensor<bfloat16_t> io = buf_io.Get<bfloat16_t>();

        uint32_t v_idx = GetBlockIdx();
        uint32_t aic_id = v_idx >> 1;
        uint32_t sub_id = v_idx & 1;
        uint32_t aic_num = GetBlockNum();

        __gm__ uint8_t* my_ws = (__gm__ uint8_t*)ws_addr + (uint64_t)aic_id * WS_STRIDE_BYTES;
        GlobalTensor<bfloat16_t> uGm, hallGm, vnewGm;
        GlobalTensor<float> glastGm, stGm, wsWHGm, wsDHGm;
        GlobalTensor<int32_t> cuGm, slotGm, initGm;

        uGm.SetGlobalBuffer((__gm__ bfloat16_t*)u_addr);
        hallGm.SetGlobalBuffer((__gm__ bfloat16_t*)hall_addr);
        vnewGm.SetGlobalBuffer((__gm__ bfloat16_t*)vnew_addr);
        glastGm.SetGlobalBuffer((__gm__ float*)glast_addr);
        stGm.SetGlobalBuffer((__gm__ float*)state_addr);
        cuGm.SetGlobalBuffer((__gm__ int32_t*)seq_cu_addr, N + 1);
        slotGm.SetGlobalBuffer((__gm__ int32_t*)slot_addr, N);
        initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr, N);

        wsWHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_WH_F));
        wsDHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_DH_F));

        uint64_t h_half_off = (uint64_t)sub_id * HALF_S;
        uint64_t m_half_off = (uint64_t)sub_id * HALF_MAT;

        for (uint32_t task = aic_id; task < total_tasks; task += aic_num) {
            uint32_t r = task / H_v;
            uint32_t hv = task - r * H_v;
            int32_t c0 = cuGm.GetValue(r);
            int32_t c1 = cuGm.GetValue(r + 1);
            int32_t slot = slotGm.GetValue(r);
            int32_t has_init = initGm.GetValue(r);
            if (c1 <= c0) continue;

            if (has_init && slot >= 0 && static_cast<uint32_t>(slot) < num_slots) {
                DataCopy(H, stGm[((uint64_t)slot * H_v + hv) * FULL_S + h_half_off], HALF_S);
            } else {
                Duplicate<float>(H, 0.0f, HALF_S);
            }
            PipeBarrier<PIPE_ALL>();

            for (int32_t c = c0; c < c1; ++c) {
                uint64_t chunk_id = (uint64_t)hv * TotalNC + (uint64_t)c;
                uint64_t mat_off = chunk_id * CHUNK_MAT + m_half_off;
                uint64_t h_off = chunk_id * FULL_S + h_half_off;

                // Step 1: Write H_bf once to h_all, signal AIC (Flag 0)
                Cast(Hbf, H, RoundMode::CAST_RINT, HALF_S);
                PipeBarrier<PIPE_ALL>();
                DataCopy(hallGm[h_off], Hbf, HALF_S);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

                // Overlap: preload U[c] while AIC computes W @ H!
                DataCopy(io, uGm[mat_off], HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                Cast(V, io, RoundMode::CAST_NONE, HALF_MAT);

                // Step 3: Wait for AIC WH (Flag 1), compute v_new = U - WH, write once to v_new, signal AIC (Flag 2)
                CrossCoreWaitFlag(1);
                DataCopy(WH, wsWHGm[m_half_off], HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                Sub(V, V, WH, HALF_MAT);
                PipeBarrier<PIPE_V>();
                Cast(io, V, RoundMode::CAST_RINT, HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                DataCopy(vnewGm[mat_off], io, HALF_MAT);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(2);

                // Overlap: decay H *= decay while AIC computes K_decay^T @ v_new!
                float decay = glastGm.GetValue(chunk_id * 8);
                Muls(H, H, decay, HALF_S);
                PipeBarrier<PIPE_V>();

                // Step 5: Wait for AIC dH (Flag 3), H += dH
                CrossCoreWaitFlag(3);
                DataCopy(WH, wsDHGm[h_half_off], HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                Add(H[0], H[0], WH, HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                DataCopy(WH, wsDHGm[h_half_off + HALF_MAT], HALF_MAT);
                PipeBarrier<PIPE_ALL>();
                Add(H[HALF_MAT], H[HALF_MAT], WH, HALF_MAT);
                PipeBarrier<PIPE_ALL>();
            }

            if (slot >= 0 && static_cast<uint32_t>(slot) < num_slots) {
                DataCopy(stGm[((uint64_t)slot * H_v + hv) * FULL_S + h_half_off], H, HALF_S);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    if ASCEND_IS_AIC {
        TPipe pipe;
        TQue<QuePosition::A1, 1> qA1;
        TQue<QuePosition::B1, 1> qB1;
        TQue<QuePosition::A2, 1> qA2;
        TQue<QuePosition::B2, 1> qB2;
        TQue<QuePosition::CO1, 1> qCO1;

        pipe.InitBuffer(qA1, 1, CHUNK_MAT * sizeof(bfloat16_t)); // 16 KB
        pipe.InitBuffer(qB1, 1, FULL_S * sizeof(bfloat16_t));    // 32 KB
        pipe.InitBuffer(qA2, 1, CHUNK_MAT * sizeof(bfloat16_t)); // 16 KB
        pipe.InitBuffer(qB2, 1, FULL_S * sizeof(bfloat16_t));    // 32 KB
        pipe.InitBuffer(qCO1, 1, FULL_S * sizeof(float));        // 64 KB

        uint32_t aic_id = GetBlockIdx();
        uint32_t aic_num = GetBlockNum();
        __gm__ uint8_t* my_ws = (__gm__ uint8_t*)ws_addr + (uint64_t)aic_id * WS_STRIDE_BYTES;

        GlobalTensor<bfloat16_t> wGm, kdtGm, hallGm, vnewGm;
        GlobalTensor<float> wsWHGm, wsDHGm;
        GlobalTensor<int32_t> cuGm;

        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_addr);
        kdtGm.SetGlobalBuffer((__gm__ bfloat16_t*)kdt_addr);
        hallGm.SetGlobalBuffer((__gm__ bfloat16_t*)hall_addr);
        vnewGm.SetGlobalBuffer((__gm__ bfloat16_t*)vnew_addr);
        cuGm.SetGlobalBuffer((__gm__ int32_t*)seq_cu_addr, N + 1);

        wsWHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_WH_F));
        wsDHGm.SetGlobalBuffer((__gm__ float*)(my_ws + OFF_DH_F));

        for (uint32_t task = aic_id; task < total_tasks; task += aic_num) {
            uint32_t r = task / H_v;
            uint32_t hv = task - r * H_v;
            int32_t c0 = cuGm.GetValue(r);
            int32_t c1 = cuGm.GetValue(r + 1);
            if (c1 <= c0) continue;

            for (int32_t c = c0; c < c1; ++c) {
                uint64_t chunk_id = (uint64_t)hv * TotalNC + (uint64_t)c;
                uint64_t mat_off = chunk_id * CHUNK_MAT;
                uint64_t h_full_off = chunk_id * FULL_S;

                // Step 2: WH [64, 128] = W [64, 128] @ H_bf [128, 128]
                LocalTensor<bfloat16_t> l1a = qA1.AllocTensor<bfloat16_t>();
                aic_load_nd_to_l1_nz(l1a, wGm, mat_off, CHUNK_BT, HD);
                qA1.EnQue(l1a);

                CrossCoreWaitFlag(0);
                LocalTensor<bfloat16_t> l1b = qB1.AllocTensor<bfloat16_t>();
                aic_load_nd_to_l1_nz(l1b, hallGm, h_full_off, HD, HD);
                qB1.EnQue(l1b);

                l1a = qA1.DeQue<bfloat16_t>();
                l1b = qB1.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> l0a = qA2.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> l0b = qB2.AllocTensor<bfloat16_t>();
                aic_l1_to_l0a(l0a, l1a, CHUNK_BT / 16, HD / 16); // 4 x 8
                aic_l1_to_l0b(l0b, l1b, HD / 16, HD / 16);       // 8 x 8
                qA2.EnQue(l0a); qB2.EnQue(l0b);
                qA1.FreeTensor(l1a); qB1.FreeTensor(l1b);

                l0a = qA2.DeQue<bfloat16_t>();
                l0b = qB2.DeQue<bfloat16_t>();
                LocalTensor<float> l0c = qCO1.AllocTensor<float>();
                MmadParams mm1;
                mm1.m = CHUNK_BT; mm1.n = HD; mm1.k = HD; mm1.cmatrixInitVal = true;
                Mmad(l0c, l0a, l0b, mm1);
                qCO1.EnQue(l0c);
                qA2.FreeTensor(l0a); qB2.FreeTensor(l0b);

                l0c = qCO1.DeQue<float>();
                FixpipeParamsV220 fp1; fp1.nSize = HD; fp1.mSize = CHUNK_BT; fp1.srcStride = CHUNK_BT; fp1.dstStride = HD; fp1.ndNum = 1; fp1.srcNdStride = 0; fp1.dstNdStride = 0; fp1.quantPre = QuantMode_t::NoQuant;
                Fixpipe(wsWHGm[0], l0c, fp1);
                qCO1.FreeTensor(l0c);
                CrossCoreSetFlag<0x2, PIPE_FIX>(1);

                // Step 4: dH [128, 128] = K_decay^T [128, 64] @ v_new [64, 128]
                LocalTensor<bfloat16_t> l1a2 = qA1.AllocTensor<bfloat16_t>();
                aic_load_nd_to_l1_nz(l1a2, kdtGm, mat_off, CHUNK_BT, HD);
                qA1.EnQue(l1a2);

                CrossCoreWaitFlag(2);
                LocalTensor<bfloat16_t> l1b2 = qB1.AllocTensor<bfloat16_t>();
                aic_load_nd_to_l1_nz(l1b2, vnewGm, mat_off, CHUNK_BT, HD);
                qB1.EnQue(l1b2);

                l1a2 = qA1.DeQue<bfloat16_t>();
                l1b2 = qB1.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> l0a2 = qA2.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> l0b2 = qB2.AllocTensor<bfloat16_t>();
                LoadData(l0a2, l1a2, LoadData2DParams(0, (uint8_t)((HD / 16) * (CHUNK_BT / 16)), 1, 0, 0, true, 0));
                aic_l1_to_l0b(l0b2, l1b2, CHUNK_BT / 16, HD / 16); // 4 x 8
                qA2.EnQue(l0a2); qB2.EnQue(l0b2);
                qA1.FreeTensor(l1a2); qB1.FreeTensor(l1b2);

                l0a2 = qA2.DeQue<bfloat16_t>();
                l0b2 = qB2.DeQue<bfloat16_t>();
                LocalTensor<float> l0c2 = qCO1.AllocTensor<float>();
                MmadParams mm2;
                mm2.m = HD; mm2.n = HD; mm2.k = CHUNK_BT; mm2.cmatrixInitVal = true;
                Mmad(l0c2, l0a2, l0b2, mm2);
                qCO1.EnQue(l0c2);
                qA2.FreeTensor(l0a2); qB2.FreeTensor(l0b2);

                l0c2 = qCO1.DeQue<float>();
                FixpipeParamsV220 fp2; fp2.nSize = HD; fp2.mSize = HD; fp2.srcStride = HD; fp2.dstStride = HD; fp2.ndNum = 1; fp2.srcNdStride = 0; fp2.dstNdStride = 0; fp2.quantPre = QuantMode_t::NoQuant;
                Fixpipe(wsDHGm[0], l0c2, fp2);
                qCO1.FreeTensor(l0c2);
                CrossCoreSetFlag<0x2, PIPE_FIX>(3);
            }
        }
    }
}

extern "C" void acl_gdn_chunk_h_mix_v3_launch(
    void* w, void* u, void* kdt, void* glast, void* seq_cu, void* slot, void* init,
    void* hall, void* vnew, void* state, void* ws,
    uint32_t N, uint32_t H_v, uint32_t TotalNC, uint32_t num_slots, void* stream
) {
    uint32_t grid = N * H_v;
    if (grid > 20) grid = 20;
    if (grid == 0) return;
    acl_gdn_chunk_h_mix_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)w, (uint8_t*)u, (uint8_t*)kdt, (uint8_t*)glast,
        (uint8_t*)seq_cu, (uint8_t*)slot, (uint8_t*)init,
        (uint8_t*)hall, (uint8_t*)vnew, (uint8_t*)state, (uint8_t*)ws,
        N, H_v, TotalNC, num_slots
    );
}
