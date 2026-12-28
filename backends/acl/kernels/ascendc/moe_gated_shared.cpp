#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Fused out[r, :] = routed[r, :] + sigmoid(gate[r]) * shared[r, :] (all BF16).
// Splits by (row, tile_of_1024) so N=16, H=2048 runs in 1 single wave of 32 cores!
extern "C" __global__ __aicore__ void acl_moe_add_gated_shared_kernel(
    GM_ADDR routed_gm,
    GM_ADDR shared_gm,
    GM_ADDR gate_gm,
    GM_ADDR out_gm,
    int32_t N,
    int32_t H,
    int32_t ntiles_h
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    int32_t tile = (H + ntiles_h - 1) / ntiles_h;
    int32_t tile_pad = ((tile + 15) / 16) * 16;

    GlobalTensor<bfloat16_t> gr, gs, gg, go;
    gr.SetGlobalBuffer((__gm__ bfloat16_t*)routed_gm);
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)shared_gm);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)gate_gm);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_s0, ub_s1, ub_r0, ub_r1, ub_o0, ub_o1, ub_sf, ub_rf, ub_gbf, ub_gf;
    pipe.InitBuffer(ub_s0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_s1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_r0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_r1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_o0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_o1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_sf,  tile_pad * sizeof(float));
    pipe.InitBuffer(ub_rf,  tile_pad * sizeof(float));
    pipe.InitBuffer(ub_gbf, 16 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_gf,  16 * sizeof(float));

    LocalTensor<bfloat16_t> ls[2] = {ub_s0.Get<bfloat16_t>(), ub_s1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lr[2] = {ub_r0.Get<bfloat16_t>(), ub_r1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lo[2] = {ub_o0.Get<bfloat16_t>(), ub_o1.Get<bfloat16_t>()};
    LocalTensor<float> lsf = ub_sf.Get<float>();
    LocalTensor<float> lrf = ub_rf.Get<float>();
    LocalTensor<bfloat16_t> lgbf = ub_gbf.Get<bfloat16_t>();
    LocalTensor<float> lgf = ub_gf.Get<float>();

    const event_t ev_in[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t ev_out[2] = {EVENT_ID2, EVENT_ID3};
    bool aligned_all = (H % 16 == 0) && (tile % 16 == 0) && (H % ntiles_h == 0);

    #define MOE_LOAD_TILE(IDX, BUF) do {         int32_t _r = (IDX) / ntiles_h;         int32_t _d0 = ((IDX) % ntiles_h) * tile;         int32_t _len = (H - _d0 < tile) ? (H - _d0) : tile;         int64_t _off = (int64_t)_r * H + _d0;         if (aligned_all) {             DataCopy(ls[BUF], gs[_off], tile);             DataCopy(lr[BUF], gr[_off], tile);         } else {             DataCopyExtParams _cp{(uint16_t)1, (uint32_t)(_len * sizeof(bfloat16_t)), 0, 0, 0};             DataCopyPadExtParams<bfloat16_t> _pad{false, 0, 0, (bfloat16_t)0};             DataCopyPad(ls[BUF], gs[_off], _cp, _pad);             DataCopyPad(lr[BUF], gr[_off], _cp, _pad);         }         SetFlag<HardEvent::MTE2_V>(ev_in[BUF]);     } while (0)

    MOE_LOAD_TILE(s, 0);
    SetFlag<HardEvent::MTE3_V>(ev_out[0]);
    SetFlag<HardEvent::MTE3_V>(ev_out[1]);

    int32_t cached_r = -1;
    float cached_sig = 0.0f;

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t cur = (idx - s) & 1;
        int32_t nxt = cur ^ 1;
        if (idx + 1 < e) {
            if (idx > s) WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
            MOE_LOAD_TILE(idx + 1, nxt);
        }
        int32_t r = idx / ntiles_h;
        int32_t d0 = (idx % ntiles_h) * tile;
        int32_t len = (H - d0 < tile) ? (H - d0) : tile;
        int32_t len_pad = ((len + 15) / 16) * 16;

        if (r != cached_r) {
            bfloat16_t g_raw = gg.GetValue(r);
            lgbf.SetValue(0, g_raw);
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            Cast(lgf, lgbf, RoundMode::CAST_NONE, 16);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, 16);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, 16);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            cached_sig = 1.0f / lgf.GetValue(0);
            cached_r = r;
        }

        WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
        Cast(lsf, ls[cur], RoundMode::CAST_NONE, len_pad);
        Cast(lrf, lr[cur], RoundMode::CAST_NONE, len_pad);
        SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
        PipeBarrier<PIPE_V>();
        Axpy<float, float>(lrf, lsf, cached_sig, len_pad);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
        Cast(lo[cur], lrf, RoundMode::CAST_RINT, len_pad);
        SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
        WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
        int64_t off = (int64_t)r * H + d0;
        if (aligned_all) {
            DataCopy(go[off], lo[cur], tile);
        } else {
            DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(go[off], lo[cur], cp_out);
        }
        SetFlag<HardEvent::MTE3_V>(ev_out[cur]);
    }
    WaitFlag<HardEvent::MTE3_V>(ev_out[0]);
    WaitFlag<HardEvent::MTE3_V>(ev_out[1]);
    WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
    if (e - s >= 2) WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
    #undef MOE_LOAD_TILE
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_moe_add_gated_shared_launch(
    void* routed, void* shared, void* gate, void* out,
    int32_t N, int32_t H, int32_t ntiles_h,
    uint32_t nblk, void* stream
) {
    acl_moe_add_gated_shared_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)routed, (GM_ADDR)shared, (GM_ADDR)gate, (GM_ADDR)out,
        N, H, ntiles_h);
}
