#include "kernel_operator.h"
#include <acl/acl.h>
#include <cstdint>

using namespace AscendC;

__aicore__ inline float bf16_to_f32(bfloat16_t v) {
    uint16_t bits = *reinterpret_cast<uint16_t*>(&v);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return *reinterpret_cast<float*>(&u);
}

constexpr uint32_t C_TW = 16;    // tokens per conv1d chunk
constexpr uint32_t C_CW = 512;   // channels per conv1d tile
constexpr uint32_t FP_BT = 64;
constexpr uint32_t FP_HD = 128;
constexpr uint32_t FP_ELEM = FP_BT * FP_HD;  // 8192

// 1a. 2D-parallel tiled causal_conv1d_prefill + SiLU (read-only conv_state, 40-core saturated!)
extern "C" __global__ __aicore__ void acl_gdn_conv1d_prefill_v2_kernel(
    GM_ADDR x_addr,         // [T, x_stride] bf16
    GM_ADDR st_addr,        // [num_slots, 3, D] bf16 (read-only here!)
    GM_ADDR w_addr,         // [4, D] bf16
    GM_ADDR cu_addr,        // [N+1] int32
    GM_ADDR idx_addr,       // [N] int32
    GM_ADDR init_addr,      // [N] int32
    GM_ADDR cseq_addr,      // [num_tchunks] int32 (seq id)
    GM_ADDR cpos_addr,      // [num_tchunks] int32 (token offset within total T)
    GM_ADDR clen_addr,      // [num_tchunks] int32 (1..16 valid tokens)
    GM_ADDR out_addr,       // [T, D] bf16
    uint32_t num_tchunks,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: xwin [19*512 bf16 = 19KB], w [4*512 fp32 = 8KB], acc [16*512 fp32 = 32KB],
    //     tmp [16*512 fp32 = 32KB], ob [16*512 bf16 = 16KB], wb [4*512 bf16 = 4KB] -> total 111 KB
    TBuf<TPosition::VECCALC> b_xw, b_wb, b_wf, b_acc, b_tmp, b_ob;
    pipe.InitBuffer(b_xw,  (C_TW + 3) * C_CW * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wb,  4 * C_CW * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wf,  4 * C_CW * sizeof(float));
    pipe.InitBuffer(b_acc, C_TW * C_CW * sizeof(float));
    pipe.InitBuffer(b_tmp, C_TW * C_CW * sizeof(float));
    pipe.InitBuffer(b_ob,  C_TW * C_CW * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> xw  = b_xw.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> wb  = b_wb.Get<bfloat16_t>();
    LocalTensor<float>      wf  = b_wf.Get<float>();
    LocalTensor<float>      acc = b_acc.Get<float>();
    LocalTensor<float>      tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> ob  = b_ob.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> xGm, stGm, wGm, oGm;
    GlobalTensor<int32_t> cuGm, idxGm, initGm, cseqGm, cposGm, clenGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)st_addr);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_addr);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);
    cuGm.SetGlobalBuffer((__gm__ int32_t*)cu_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr);
    initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr);
    cseqGm.SetGlobalBuffer((__gm__ int32_t*)cseq_addr);
    cposGm.SetGlobalBuffer((__gm__ int32_t*)cpos_addr);
    clenGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t n_ctiles = (D + C_CW - 1) / C_CW;
    uint32_t total_tasks = num_tchunks * n_ctiles;

    int32_t cached_ct = -1;
    for (uint32_t task = bid; task < total_tasks; task += bnum) {
        // Group tasks by ct so weights stay hot in UB!
        uint32_t ct = task / num_tchunks;
        uint32_t tc = task % num_tchunks;
        uint32_t c_off = ct * C_CW;
        uint32_t clen_c = (D - c_off < C_CW) ? (D - c_off) : C_CW;
        uint32_t cpad = (clen_c + 15) & ~15u;

        if ((int32_t)ct != cached_ct) {
            for (int k = 0; k < 4; ++k) {
                DataCopy(wb[k * C_CW], wGm[(uint64_t)k * D + c_off], cpad);
            }
            PipeBarrier<PIPE_ALL>();
            for (int k = 0; k < 4; ++k) {
                Cast(wf[k * C_CW], wb[k * C_CW], RoundMode::CAST_NONE, cpad);
            }
            PipeBarrier<PIPE_V>();
            cached_ct = (int32_t)ct;
        }

        int32_t seq_id = cseqGm.GetValue(tc);
        int32_t t0     = cposGm.GetValue(tc);
        int32_t tlen   = clenGm.GetValue(tc);
        int32_t seq_s  = cuGm.GetValue(seq_id);
        int32_t slot   = idxGm.GetValue(seq_id);
        int32_t has_i  = initGm.GetValue(seq_id);

        bool valid_slot = (slot >= 0 && static_cast<uint32_t>(slot) < num_slots);
        // Load 3 history tokens + tlen current tokens into xw[0 .. 3+tlen-1]
        // Zero history slots first if needed
        bool need_zero_hist = (t0 - seq_s < 3) && !(has_i != 0 && valid_slot);
        if (need_zero_hist) {
            Duplicate<int16_t>(xw.ReinterpretCast<int16_t>(), (int16_t)0, 3 * C_CW);
            PipeBarrier<PIPE_ALL>();
        }
        for (int32_t j = 0; j < 3; ++j) {
            int32_t pos = t0 - 3 + j;
            if (pos >= seq_s) {
                DataCopy(xw[j * C_CW], xGm[(uint64_t)pos * x_stride + c_off], cpad);
            } else if (has_i != 0 && valid_slot) {
                int32_t h_idx = 3 + (pos - seq_s); // 0, 1, or 2
                uint64_t soff = (uint64_t)slot * 3 * D + (uint64_t)h_idx * D + c_off;
                DataCopy(xw[j * C_CW], stGm[soff], cpad);
            }
        }
        for (int32_t i = 0; i < tlen; ++i) {
            DataCopy(xw[(3 + i) * C_CW], xGm[(uint64_t)(t0 + i) * x_stride + c_off], cpad);
        }
        PipeBarrier<PIPE_ALL>();

        uint32_t n_el = (uint32_t)tlen * C_CW;
        // Tap 0: xw[0..tlen-1] * wf[0]
        Cast(acc, xw[0], RoundMode::CAST_NONE, n_el);
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < tlen; ++i) {
            Mul(acc[i * C_CW], acc[i * C_CW], wf[0], cpad);
        }
        // Taps 1, 2, 3
        for (int tap = 1; tap < 4; ++tap) {
            Cast(tmp, xw[tap * C_CW], RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < tlen; ++i) {
                Mul(tmp[i * C_CW], tmp[i * C_CW], wf[tap * C_CW], cpad);
            }
            PipeBarrier<PIPE_V>();
            Add(acc, acc, tmp, n_el);
            PipeBarrier<PIPE_V>();
        }

        // Batched SiLU on ALL tlen * C_CW elements at once!
        Muls(tmp, acc, -1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, n_el);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Div(acc, acc, tmp, n_el);
        PipeBarrier<PIPE_V>();
        Cast(ob, acc, RoundMode::CAST_RINT, n_el);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < tlen; ++i) {
            DataCopy(oGm[(uint64_t)(t0 + i) * D + c_off], ob[i * C_CW], cpad);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// 1b. Race-free conv_state tail saver (runs right after conv1d_prefill_v2 on same stream!)
extern "C" __global__ __aicore__ void acl_gdn_conv1d_save_state_kernel(
    GM_ADDR x_addr,
    GM_ADDR st_addr,
    GM_ADDR cu_addr,
    GM_ADDR idx_addr,
    GM_ADDR init_addr,
    uint32_t N,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_s;
    pipe.InitBuffer(b_s, 3 * C_CW * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> sb = b_s.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> xGm, stGm;
    GlobalTensor<int32_t> cuGm, idxGm, initGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)st_addr);
    cuGm.SetGlobalBuffer((__gm__ int32_t*)cu_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr);
    initGm.SetGlobalBuffer((__gm__ int32_t*)init_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t n_ctiles = (D + C_CW - 1) / C_CW;
    uint32_t total = N * n_ctiles;

    for (uint32_t task = bid; task < total; task += bnum) {
        uint32_t r  = task / n_ctiles;
        uint32_t ct = task % n_ctiles;
        int32_t slot = idxGm.GetValue(r);
        if (slot < 0 || static_cast<uint32_t>(slot) >= num_slots) continue;
        int32_t s0 = cuGm.GetValue(r);
        int32_t s1 = cuGm.GetValue(r + 1);
        int32_t L = s1 - s0;
        if (L <= 0) continue;
        int32_t has_i = initGm.GetValue(r);
        uint32_t c_off = ct * C_CW;
        uint32_t clen_c = (D - c_off < C_CW) ? (D - c_off) : C_CW;
        uint32_t cpad = (clen_c + 15) & ~15u;

        Duplicate<int16_t>(sb.ReinterpretCast<int16_t>(), (int16_t)0, 3 * C_CW);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < 3; ++j) {
            int32_t pos = s1 - 3 + j;
            if (pos >= s0) {
                DataCopy(sb[j * C_CW], xGm[(uint64_t)pos * x_stride + c_off], cpad);
            } else if (has_i != 0) {
                int32_t old_j = 3 + (pos - s0);
                uint64_t soff = (uint64_t)slot * 3 * D + (uint64_t)old_j * D + c_off;
                DataCopy(sb[j * C_CW], stGm[soff], cpad);
            }
        }
        PipeBarrier<PIPE_ALL>();
        uint64_t dst = (uint64_t)slot * 3 * D + c_off;
        for (int32_t j = 0; j < 3; ++j) {
            DataCopy(stGm[dst + (uint64_t)j * D], sb[j * C_CW], cpad);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// 2. Fast Prefill Prep V6: Grouped by (H_k, rep_blk, chunk) to share Q/K/ba DMA & L2-norm
// across rep=H_v/H_k heads + double-buffered TQue<VECOUT, 2> async output streaming.
extern "C" __global__ __aicore__ void acl_gdn_prefill_prep_v2_kernel(
    GM_ADDR qkv_addr,
    GM_ADDR ba_addr,
    GM_ADDR alog_addr,
    GM_ADDR dtb_addr,
    GM_ADDR cstart_addr,
    GM_ADDR clen_addr,
    GM_ADDR q_bf_addr,
    GM_ADDR q_g_bf_addr,
    GM_ADDR k_bf_addr,
    GM_ADDR k_beta_bf_addr,
    GM_ADDR k_w_in_addr,
    GM_ADDR v_u_in_addr,
    GM_ADDR k_decay_addr,
    GM_ADDR g_exp_last_addr,
    GM_ADDR dec_i_addr,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t TotalNC
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t REP_BLK = 4u;
    TPipe pipe;
    // UB: xb(16KB) + xf(32KB) + tf(32KB) + qOut(2x16KB=32KB) + vec(10KB) + mi(16KB) = 138 KB
    TBuf<TPosition::VECCALC> buf_xb, buf_xf, buf_tf, buf_vec, buf_mi;
    TQue<QuePosition::VECOUT, 2> qOut;
    pipe.InitBuffer(buf_xb,  FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xf,  FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_tf,  FP_ELEM * sizeof(float));
    pipe.InitBuffer(qOut, 2, FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_vec, 2560 * sizeof(float));
    pipe.InitBuffer(buf_mi,  FP_BT * FP_BT * sizeof(float));

    LocalTensor<bfloat16_t> xb = buf_xb.Get<bfloat16_t>();
    LocalTensor<float> xf = buf_xf.Get<float>();
    LocalTensor<float> tf = buf_tf.Get<float>();
    LocalTensor<float> vbuf = buf_vec.Get<float>();
    LocalTensor<float> mi = buf_mi.Get<float>();

    LocalTensor<float> beta_all = vbuf[0];     // [4 * 64]
    LocalTensor<float> gexp_all = vbuf[256];   // [4 * 64]
    LocalTensor<float> bwg_all  = vbuf[512];   // [4 * 64]
    LocalTensor<float> gl_all   = vbuf[768];   // [4 * 64]
    LocalTensor<float> gcum_v   = vbuf[1024];  // [64]
    LocalTensor<float> neg_gc   = vbuf[1088];  // [64]
    LocalTensor<float> row_s    = vbuf[1152];  // [64]
    LocalTensor<float> gdiff_v  = vbuf[1216];  // [64]
    LocalTensor<float> ones_v   = vbuf[1280];  // [128]
    LocalTensor<float> row_bc   = vbuf[1408];  // [512] = 64 blocks of 8 floats for Brcb!

    // Pre-build 64x64 inclusive lower-triangular mask ONCE per core!
    Duplicate<float>(mi, 0.0f, FP_BT * FP_BT);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < (int)FP_BT; ++i) {
        for (int j = 0; j <= i; ++j) {
            mi.SetValue(i * FP_BT + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> qkvGm, baGm, dtbGm;
    GlobalTensor<bfloat16_t> qBfGm, qgBfGm, kBfGm, kbBfGm, kwGm, vuGm, kdGm;
    GlobalTensor<float> alogGm, gelGm, diGm;
    GlobalTensor<int32_t> csGm, clGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr);
    baGm.SetGlobalBuffer((__gm__ bfloat16_t*)ba_addr);
    alogGm.SetGlobalBuffer((__gm__ float*)alog_addr);
    dtbGm.SetGlobalBuffer((__gm__ bfloat16_t*)dtb_addr);
    csGm.SetGlobalBuffer((__gm__ int32_t*)cstart_addr);
    clGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);

    qBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_bf_addr);
    qgBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_g_bf_addr);
    kBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_bf_addr);
    kbBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_beta_bf_addr);
    kwGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_w_in_addr);
    vuGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_u_in_addr);
    kdGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_decay_addr);
    gelGm.SetGlobalBuffer((__gm__ float*)g_exp_last_addr);
    diGm.SetGlobalBuffer((__gm__ float*)dec_i_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t rep = H_v / H_k;
    uint32_t n_rblk = (rep + REP_BLK - 1u) / REP_BLK;
    uint32_t total_groups = H_k * n_rblk * TotalNC;
    uint32_t k_dim = H_k * FP_HD;
    uint32_t qkv_dim = (2 * H_k + H_v) * FP_HD;
    uint32_t ba_stride = 2 * H_v;
    const float q_scale = 0.08838834764831845f;

    float neg_exp_a_tbl[64];
    float dtb_tbl[64];
    uint32_t hv_pre = (H_v <= 64) ? H_v : 64;
    if (hv_pre > 0) {
        Duplicate<float>(row_s, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t h = 0; h < hv_pre; ++h) {
            row_s.SetValue(h, alogGm.GetValue(h));
            dtb_tbl[h] = bf16_to_f32(dtbGm.GetValue(h));
        }
        PipeBarrier<PIPE_ALL>();
        Exp(row_s, row_s, 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t h = 0; h < hv_pre; ++h) {
            neg_exp_a_tbl[h] = -row_s.GetValue(h);
        }
    }

    uint16_t qkv_src_stride = (uint16_t)((qkv_dim - FP_HD) >> 4);
    bool can_batch_ba = ((ba_stride & 15) == 0) && (FP_BT * ba_stride <= FP_ELEM);

    BrcbRepeatParams brcb_p;
    brcb_p.dstBlkStride = 1;
    brcb_p.dstRepStride = 8;

    BinaryRepeatParams row_scale_p;
    row_scale_p.dstBlkStride = 1;
    row_scale_p.src0BlkStride = 1;
    row_scale_p.src1BlkStride = 0;
    row_scale_p.dstRepStride = 16;
    row_scale_p.src0RepStride = 16;
    row_scale_p.src1RepStride = 1;

    BinaryRepeatParams half_add_p;
    half_add_p.dstBlkStride = 1;
    half_add_p.src0BlkStride = 1;
    half_add_p.src1BlkStride = 1;
    half_add_p.dstRepStride = 16;
    half_add_p.src0RepStride = 16;
    half_add_p.src1RepStride = 16;

    BinaryRepeatParams decay_add_p;
    decay_add_p.dstBlkStride = 1;
    decay_add_p.src0BlkStride = 1;
    decay_add_p.src1BlkStride = 0;
    decay_add_p.dstRepStride = 8;
    decay_add_p.src0RepStride = 0;
    decay_add_p.src1RepStride = 1;

    for (uint32_t g = bid; g < total_groups; g += bnum) {
        uint32_t c = g % TotalNC;
        uint32_t hr = g / TotalNC;
        uint32_t hk = hr / n_rblk;
        uint32_t rblk = hr - hk * n_rblk;
        uint32_t r_off = rblk * REP_BLK;
        uint32_t n_sub = rep - r_off;
        if (n_sub > REP_BLK) n_sub = REP_BLK;
        uint32_t hv_base = hk * rep + r_off;

        int32_t t0 = csGm.GetValue(c);
        int32_t tlen = clGm.GetValue(c);
        if (tlen < 0) tlen = 0;
        if (tlen > (int32_t)FP_BT) tlen = (int32_t)FP_BT;

        uint32_t n_el = (uint32_t)tlen * FP_HD;
        uint32_t pad_el = FP_ELEM - n_el;
        uint8_t tl8 = (uint8_t)tlen;

        // 1. Load ba ONCE for all n_sub heads sharing (hk, c), then compute per-head scalars + dec_i.
        if (tlen > 0 && can_batch_ba) {
            DataCopy(xb, baGm[(uint64_t)t0 * ba_stride], (uint32_t)tlen * ba_stride);
            PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t s = 0; s < n_sub; ++s) {
            uint32_t hv = hv_base + s;
            uint32_t task = hv * TotalNC + c;
            LocalTensor<float> beta_v = beta_all[s * FP_BT];
            LocalTensor<float> gexp_v = gexp_all[s * FP_BT];
            LocalTensor<float> bwg_v  = bwg_all[s * FP_BT];
            LocalTensor<float> gl_exp = gl_all[s * FP_BT];

            float neg_exp_a, dtb_val;
            if (hv < hv_pre) {
                neg_exp_a = neg_exp_a_tbl[hv];
                dtb_val = dtb_tbl[hv];
            } else {
                float alog_val = alogGm.GetValue(hv);
                dtb_val = bf16_to_f32(dtbGm.GetValue(hv));
                Duplicate<float>(row_s, 0.0f, 8);
                PipeBarrier<PIPE_ALL>();
                row_s.SetValue(0, alog_val);
                PipeBarrier<PIPE_ALL>();
                Exp(row_s, row_s, 8);
                PipeBarrier<PIPE_ALL>();
                neg_exp_a = -row_s.GetValue(0);
            }

            Duplicate<float>(beta_v, 0.0f, FP_BT);
            Duplicate<float>(ones_v, 0.0f, FP_BT);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if (tlen > 0 && can_batch_ba) {
                for (int32_t i = 0; i < tlen; ++i) {
                    uint32_t boff = (uint32_t)i * ba_stride;
                    beta_v.SetValue(i, bf16_to_f32(xb.GetValue(boff + hv)));
                    ones_v.SetValue(i, bf16_to_f32(xb.GetValue(boff + H_v + hv)) + dtb_val);
                }
            } else {
                for (int32_t i = 0; i < tlen; ++i) {
                    uint64_t boff = (uint64_t)(t0 + i) * ba_stride;
                    beta_v.SetValue(i, bf16_to_f32(baGm.GetValue(boff + hv)));
                    ones_v.SetValue(i, bf16_to_f32(baGm.GetValue(boff + H_v + hv)) + dtb_val);
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            Muls(gdiff_v, beta_v, -1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Exp(gdiff_v, gdiff_v, FP_BT);
            PipeBarrier<PIPE_V>();
            Adds(gdiff_v, gdiff_v, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Reciprocal(beta_v, gdiff_v, FP_BT);

            Mins(gdiff_v, ones_v, 20.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Exp(gdiff_v, gdiff_v, FP_BT);
            PipeBarrier<PIPE_V>();
            Adds(gdiff_v, gdiff_v, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Ln(gdiff_v, gdiff_v, FP_BT);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            float acc_g = 0.0f;
            for (int32_t i = 0; i < (int32_t)FP_BT; ++i) {
                if (i < tlen) {
                    float xsp = ones_v.GetValue(i);
                    float sp = (xsp > 20.0f) ? xsp : gdiff_v.GetValue(i);
                    acc_g += neg_exp_a * sp;
                    gcum_v.SetValue(i, acc_g);
                } else {
                    beta_v.SetValue(i, 0.0f);
                    gcum_v.SetValue(i, acc_g);
                }
            }
            float g_last = acc_g;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            Exp(gexp_v, gcum_v, FP_BT);
            Muls(neg_gc, gcum_v, -1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Adds(gl_exp, neg_gc, g_last, FP_BT);
            PipeBarrier<PIPE_V>();
            Mins(gl_exp, gl_exp, 0.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Exp(gl_exp, gl_exp, FP_BT);
            Mul(bwg_v, beta_v, gexp_v, FP_BT);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            row_s.SetValue(0, gexp_v.GetValue(FP_BT - 1));
            PipeBarrier<PIPE_ALL>();
            DataCopy(gelGm[(uint64_t)task * 8], row_s, 8);
            PipeBarrier<PIPE_ALL>();

            // Build 64x64 inclusive lower-triangular decay matrix and stream via qOut
            Brcb(row_bc, gcum_v, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Add(xf, neg_gc, row_bc, (uint64_t)64, (uint8_t)64, decay_add_p);
            PipeBarrier<PIPE_V>();
            Mins(xf, xf, 0.0f, FP_BT * FP_BT);
            PipeBarrier<PIPE_V>();
            Exp(xf, xf, FP_BT * FP_BT);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> d_out = qOut.AllocTensor<float>();
            Mul(d_out, xf, mi, FP_BT * FP_BT);
            qOut.EnQue(d_out);
            d_out = qOut.DeQue<float>();
            DataCopy(diGm[(uint64_t)task * FP_BT * FP_BT], d_out, FP_BT * FP_BT);
            qOut.FreeTensor(d_out);
        }

        DataCopyParams qkv_p;
        qkv_p.blockCount = (uint16_t)tlen;
        qkv_p.blockLen = 8;
        qkv_p.srcStride = qkv_src_stride;
        qkv_p.dstStride = 0;

        // 2. Q: load & L2-normalize ONCE per (hk, c), reuse across all n_sub heads!
        PipeBarrier<PIPE_ALL>();
        if (tlen > 0) {
            DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + (uint64_t)hk * FP_HD], qkv_p);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(xf, xb, RoundMode::CAST_NONE, n_el);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Mul(tf, xf, xf, n_el);
            PipeBarrier<PIPE_V>();
            Add(tf[0], tf[0], tf[64], (uint64_t)64, tl8, half_add_p);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(row_s, tf, 64, tlen, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(row_s, row_s, 1e-6f, FP_BT);
            PipeBarrier<PIPE_V>();
            Sqrt(row_s, row_s, FP_BT);
            Duplicate<float>(tf, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Div(row_s, tf, row_s, FP_BT);
            PipeBarrier<PIPE_V>();
            Muls(row_s, row_s, q_scale, FP_BT);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, row_s, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(xf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(xf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        if (pad_el > 0) {
            Duplicate<float>(xf[n_el], 0.0f, pad_el);
            PipeBarrier<PIPE_V>();
        }
        // Single BF16 cast of normalized Q emitted to all n_sub heads
        {
            LocalTensor<bfloat16_t> ob_q = qOut.AllocTensor<bfloat16_t>();
            Cast(ob_q, xf, RoundMode::CAST_RINT, FP_ELEM);
            qOut.EnQue(ob_q);
            ob_q = qOut.DeQue<bfloat16_t>();
            for (uint32_t s = 0; s < n_sub; ++s) {
                uint64_t out_off = (uint64_t)((hv_base + s) * TotalNC + c) * FP_ELEM;
                DataCopy(qBfGm[out_off], ob_q, FP_ELEM);
            }
            qOut.FreeTensor(ob_q);
        }
        for (uint32_t s = 0; s < n_sub; ++s) {
            uint64_t out_off = (uint64_t)((hv_base + s) * TotalNC + c) * FP_ELEM;
            if (tlen > 0) {
                Brcb(row_bc, gexp_all[s * FP_BT], (uint8_t)8, brcb_p);
                PipeBarrier<PIPE_V>();
                Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
                Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
                PipeBarrier<PIPE_V>();
            }
            if (pad_el > 0) {
                Duplicate<float>(tf[n_el], 0.0f, pad_el);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<bfloat16_t> ob = qOut.AllocTensor<bfloat16_t>();
            Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
            qOut.EnQue(ob);
            ob = qOut.DeQue<bfloat16_t>();
            DataCopy(qgBfGm[out_off], ob, FP_ELEM);
            qOut.FreeTensor(ob);
        }

        // 3. K: load & L2-normalize ONCE per (hk, c), reuse across all n_sub heads!
        if (tlen > 0) {
            DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + k_dim + (uint64_t)hk * FP_HD], qkv_p);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(xf, xb, RoundMode::CAST_NONE, n_el);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            Mul(tf, xf, xf, n_el);
            PipeBarrier<PIPE_V>();
            Add(tf[0], tf[0], tf[64], (uint64_t)64, tl8, half_add_p);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(row_s, tf, 64, tlen, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(row_s, row_s, 1e-6f, FP_BT);
            PipeBarrier<PIPE_V>();
            Sqrt(row_s, row_s, FP_BT);
            Duplicate<float>(tf, 1.0f, FP_BT);
            PipeBarrier<PIPE_V>();
            Div(row_s, tf, row_s, FP_BT);
            PipeBarrier<PIPE_V>();
            Brcb(row_bc, row_s, (uint8_t)8, brcb_p);
            PipeBarrier<PIPE_V>();
            Mul(xf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
            Mul(xf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
            PipeBarrier<PIPE_V>();
        }
        if (pad_el > 0) {
            Duplicate<float>(xf[n_el], 0.0f, pad_el);
            Duplicate<float>(tf[n_el], 0.0f, pad_el);
            PipeBarrier<PIPE_V>();
        }
        {
            LocalTensor<bfloat16_t> ob_k = qOut.AllocTensor<bfloat16_t>();
            Cast(ob_k, xf, RoundMode::CAST_RINT, FP_ELEM);
            qOut.EnQue(ob_k);
            ob_k = qOut.DeQue<bfloat16_t>();
            for (uint32_t s = 0; s < n_sub; ++s) {
                uint64_t out_off = (uint64_t)((hv_base + s) * TotalNC + c) * FP_ELEM;
                DataCopy(kBfGm[out_off], ob_k, FP_ELEM);
            }
            qOut.FreeTensor(ob_k);
        }
        for (uint32_t s = 0; s < n_sub; ++s) {
            uint64_t out_off = (uint64_t)((hv_base + s) * TotalNC + c) * FP_ELEM;
            if (tlen > 0) {
                Brcb(row_bc, beta_all[s * FP_BT], (uint8_t)8, brcb_p);
                PipeBarrier<PIPE_V>();
                Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
                Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
                PipeBarrier<PIPE_V>();
            }
            {
                LocalTensor<bfloat16_t> ob = qOut.AllocTensor<bfloat16_t>();
                Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
                qOut.EnQue(ob);
                ob = qOut.DeQue<bfloat16_t>();
                DataCopy(kbBfGm[out_off], ob, FP_ELEM);
                qOut.FreeTensor(ob);
            }
            if (tlen > 0) {
                Brcb(row_bc, bwg_all[s * FP_BT], (uint8_t)8, brcb_p);
                PipeBarrier<PIPE_V>();
                Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
                Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
                PipeBarrier<PIPE_V>();
            }
            {
                LocalTensor<bfloat16_t> ob = qOut.AllocTensor<bfloat16_t>();
                Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
                qOut.EnQue(ob);
                ob = qOut.DeQue<bfloat16_t>();
                DataCopy(kwGm[out_off], ob, FP_ELEM);
                qOut.FreeTensor(ob);
            }
            if (tlen > 0) {
                Brcb(row_bc, gl_all[s * FP_BT], (uint8_t)8, brcb_p);
                PipeBarrier<PIPE_V>();
                Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
                Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
                PipeBarrier<PIPE_V>();
            }
            {
                LocalTensor<bfloat16_t> ob = qOut.AllocTensor<bfloat16_t>();
                Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
                qOut.EnQue(ob);
                ob = qOut.DeQue<bfloat16_t>();
                DataCopy(kdGm[out_off], ob, FP_ELEM);
                qOut.FreeTensor(ob);
            }
        }

        // 4. V: per-head load + beta scale, streamed via qOut
        for (uint32_t s = 0; s < n_sub; ++s) {
            uint32_t hv = hv_base + s;
            uint64_t out_off = (uint64_t)(hv * TotalNC + c) * FP_ELEM;
            if (tlen > 0) {
                DataCopy(xb, qkvGm[(uint64_t)t0 * qkv_dim + 2 * k_dim + (uint64_t)hv * FP_HD], qkv_p);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                Cast(xf, xb, RoundMode::CAST_NONE, n_el);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                PipeBarrier<PIPE_V>();
                Brcb(row_bc, beta_all[s * FP_BT], (uint8_t)8, brcb_p);
                PipeBarrier<PIPE_V>();
                Mul(tf[0],  xf[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
                Mul(tf[64], xf[64], row_bc, (uint64_t)64, tl8, row_scale_p);
                PipeBarrier<PIPE_V>();
            }
            if (pad_el > 0) {
                Duplicate<float>(tf[n_el], 0.0f, pad_el);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<bfloat16_t> ob = qOut.AllocTensor<bfloat16_t>();
            Cast(ob, tf, RoundMode::CAST_RINT, FP_ELEM);
            qOut.EnQue(ob);
            ob = qOut.DeQue<bfloat16_t>();
            DataCopy(vuGm[out_off], ob, FP_ELEM);
            qOut.FreeTensor(ob);
        }
    }
}

// 3b. Fast block-8 fused (Cast(kkt_bf) * dec_s) -> D_inv (8x 8x8 diag inverses) + A_off (strict block-lower)
// Followed by exact 6-BMM Cube-Neumann: (I + B^4)(I + B^2)(I - B) D_inv (zero concat, zero slice!)
extern "C" __global__ __aicore__ void acl_gdn_solve_tril_64_v3_kernel(
    GM_ADDR kkt_bf_addr,
    GM_ADDR dec_s_addr,
    GM_ADDR dinv_addr,
    GM_ADDR aoff_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_kb, b_a, b_d, b_om, b_id, b_ob;
    pipe.InitBuffer(b_kb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_a,  4096 * sizeof(float));
    pipe.InitBuffer(b_d,  4096 * sizeof(float));
    pipe.InitBuffer(b_om, 4096 * sizeof(float));
    pipe.InitBuffer(b_id, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> Kb = b_kb.Get<bfloat16_t>();
    LocalTensor<float> A  = b_a.Get<float>();
    LocalTensor<float> D  = b_d.Get<float>();
    LocalTensor<float> Om = b_om.Get<float>();
    LocalTensor<float> Id = b_id.Get<float>();
    LocalTensor<bfloat16_t> Ob = b_ob.Get<bfloat16_t>();

    Duplicate<float>(Id, 0.0f, 4096);
    Duplicate<float>(Om, 0.0f, 4096);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 64; ++i) {
        Id.SetValue(i * 64 + i, 1.0f);
        int bi = i >> 3;
        for (int j = 0; j < (bi << 3); ++j) {
            Om.SetValue(i * 64 + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> kbGm, diGm, aoGm;
    GlobalTensor<float> dsGm;
    kbGm.SetGlobalBuffer((__gm__ bfloat16_t*)kkt_bf_addr);
    dsGm.SetGlobalBuffer((__gm__ float*)dec_s_addr);
    diGm.SetGlobalBuffer((__gm__ bfloat16_t*)dinv_addr);
    aoGm.SetGlobalBuffer((__gm__ bfloat16_t*)aoff_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(Kb, kbGm[off], 4096);
        DataCopy(D, dsGm[off], 4096);
        PipeBarrier<PIPE_ALL>();

        Cast(A, Kb, RoundMode::CAST_NONE, 4096);
        Sub(D, D, Id, 4096);
        PipeBarrier<PIPE_V>();
        Mul(A, A, D, 4096);
        PipeBarrier<PIPE_V>();
        Mul(D, A, Om, 4096);
        PipeBarrier<PIPE_V>();
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        Adds(D, Id, 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aoGm[off], Ob, 4096);

        // Solve 8 diagonal 8x8 blocks: ONLY 7 PIPE_V barriers, 224 Axpy(8) ops!
        for (int j = 0; j < 7; ++j) {
            for (int q = 0; q < 8; ++q) {
                int base = q * 8;
                int j_off = (base + j) * 64 + base;
                for (int i = j + 1; i < 8; ++i) {
                    float a_ij = A.GetValue((base + i) * 64 + base + j);
                    if (a_ij != 0.0f) {
                        Axpy<float, float>(D[(base + i) * 64 + base], D[j_off], -a_ij, 8);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(diGm[off], Ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void acl_gdn_solve_tril_16_split_kernel(
    GM_ADDR kkt_bf_addr,
    GM_ADDR dec_s_addr,
    GM_ADDR dinv_addr,
    GM_ADDR aoff_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_kb, b_a, b_d, b_om, b_id, b_ob;
    pipe.InitBuffer(b_kb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_a,  4096 * sizeof(float));
    pipe.InitBuffer(b_d,  4096 * sizeof(float));
    pipe.InitBuffer(b_om, 4096 * sizeof(float));
    pipe.InitBuffer(b_id, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> Kb = b_kb.Get<bfloat16_t>();
    LocalTensor<float> A  = b_a.Get<float>();
    LocalTensor<float> D  = b_d.Get<float>();
    LocalTensor<float> Om = b_om.Get<float>();
    LocalTensor<float> Id = b_id.Get<float>();
    LocalTensor<bfloat16_t> Ob = b_ob.Get<bfloat16_t>();

    Duplicate<float>(Id, 0.0f, 4096);
    Duplicate<float>(Om, 0.0f, 4096);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 64; ++i) {
        Id.SetValue(i * 64 + i, 1.0f);
        int bi = i >> 4;
        for (int j = 0; j < (bi << 4); ++j) {
            Om.SetValue(i * 64 + j, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> kbGm, diGm, aoGm;
    GlobalTensor<float> dsGm;
    kbGm.SetGlobalBuffer((__gm__ bfloat16_t*)kkt_bf_addr);
    dsGm.SetGlobalBuffer((__gm__ float*)dec_s_addr);
    diGm.SetGlobalBuffer((__gm__ bfloat16_t*)dinv_addr);
    aoGm.SetGlobalBuffer((__gm__ bfloat16_t*)aoff_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(Kb, kbGm[off], 4096);
        DataCopy(D, dsGm[off], 4096);
        PipeBarrier<PIPE_ALL>();

        Cast(A, Kb, RoundMode::CAST_NONE, 4096);
        Sub(D, D, Id, 4096);
        PipeBarrier<PIPE_V>();
        Mul(A, A, D, 4096);
        PipeBarrier<PIPE_V>();
        Mul(D, A, Om, 4096);
        PipeBarrier<PIPE_V>();
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        Adds(D, Id, 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aoGm[off], Ob, 4096);

        for (int j = 0; j < 15; ++j) {
            int vlen = (j < 8) ? 8 : 16;
            for (int q = 0; q < 4; ++q) {
                int base = q * 16;
                int j_off = (base + j) * 64 + base;
                for (int i = j + 1; i < 16; ++i) {
                    float a_ij = A.GetValue((base + i) * 64 + base + j);
                    if (a_ij != 0.0f) {
                        Axpy<float, float>(D[(base + i) * 64 + base], D[j_off], -a_ij, vlen);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(Ob, D, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(diGm[off], Ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

// 3c. Fused bf16(fp32(qk_bf16) * dec_i_f32) -> eliminates 64 MB/layer FP32 intermediates!
extern "C" __global__ __aicore__ void acl_gdn_mul_cast_bf16_kernel(
    GM_ADDR qk_bf_addr,
    GM_ADDR dec_f32_addr,
    GM_ADDR out_bf_addr,
    uint32_t M_chunks
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_qb, b_qf, b_df, b_ob;
    pipe.InitBuffer(b_qb, 4096 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_qf, 4096 * sizeof(float));
    pipe.InitBuffer(b_df, 4096 * sizeof(float));
    pipe.InitBuffer(b_ob, 4096 * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> qb = b_qb.Get<bfloat16_t>();
    LocalTensor<float> qf = b_qf.Get<float>();
    LocalTensor<float> df = b_df.Get<float>();
    LocalTensor<bfloat16_t> ob = b_ob.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> qkGm, outGm;
    GlobalTensor<float> decGm;
    qkGm.SetGlobalBuffer((__gm__ bfloat16_t*)qk_bf_addr);
    decGm.SetGlobalBuffer((__gm__ float*)dec_f32_addr);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bf_addr);

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    for (uint32_t c = bid; c < M_chunks; c += bnum) {
        uint64_t off = (uint64_t)c * 4096;
        DataCopy(qb, qkGm[off], 4096);
        DataCopy(df, decGm[off], 4096);
        PipeBarrier<PIPE_ALL>();
        Cast(qf, qb, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_V>();
        Mul(qf, qf, df, 4096);
        PipeBarrier<PIPE_V>();
        Cast(ob, qf, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(outGm[off], ob, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}

// 4. Batched 64-row out_norm_fused (100% vectorized via Brcb + Rsqrt + BinaryRepeatParams!)
extern "C" __global__ __aicore__ void acl_gdn_prefill_out_norm_v2_kernel(
    GM_ADDR oi_addr,
    GM_ADDR oa_addr,
    GM_ADDR qkvz_addr,
    GM_ADDR nw_addr,
    GM_ADDR cstart_addr,
    GM_ADDR clen_addr,
    GM_ADDR out_addr,
    uint32_t H_v,
    uint32_t TotalNC,
    uint32_t qkv_dim,
    float eps,
    uint32_t gate_sigmoid
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    // UB: b0(16KB) + b1(16KB) + f0(32KB) + f1(32KB) + f2(32KB) + w(0.5KB) + s(2.5KB) = 131 KB
    TBuf<TPosition::VECCALC> buf_b0, buf_b1, buf_f0, buf_f1, buf_f2, buf_w, buf_s;
    pipe.InitBuffer(buf_b0, FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_b1, FP_ELEM * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f0, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_f1, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_f2, FP_ELEM * sizeof(float));
    pipe.InitBuffer(buf_w,  FP_HD * sizeof(float));
    pipe.InitBuffer(buf_s,  640 * sizeof(float));

    LocalTensor<bfloat16_t> b0 = buf_b0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> b1 = buf_b1.Get<bfloat16_t>();
    LocalTensor<float> f0 = buf_f0.Get<float>();
    LocalTensor<float> f1 = buf_f1.Get<float>();
    LocalTensor<float> f2 = buf_f2.Get<float>();
    LocalTensor<float> wf = buf_w.Get<float>();
    LocalTensor<float> sbuf = buf_s.Get<float>();
    LocalTensor<float> sb = sbuf[0];         // [64]
    LocalTensor<float> row_bc = sbuf[64];    // [512]

    GlobalTensor<bfloat16_t> oiGm, oaGm, qkvzGm, nwGm, outGm;
    GlobalTensor<int32_t> csGm, clGm;
    oiGm.SetGlobalBuffer((__gm__ bfloat16_t*)oi_addr);
    oaGm.SetGlobalBuffer((__gm__ bfloat16_t*)oa_addr);
    qkvzGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkvz_addr);
    nwGm.SetGlobalBuffer((__gm__ bfloat16_t*)nw_addr);
    csGm.SetGlobalBuffer((__gm__ int32_t*)cstart_addr);
    clGm.SetGlobalBuffer((__gm__ int32_t*)clen_addr);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);

    DataCopy(b0, nwGm[0], FP_HD);
    PipeBarrier<PIPE_ALL>();
    Cast(wf, b0, RoundMode::CAST_NONE, FP_HD);
    PipeBarrier<PIPE_ALL>();

    BrcbRepeatParams brcb_p;
    brcb_p.dstBlkStride = 1;
    brcb_p.dstRepStride = 8;

    BinaryRepeatParams half_add_p;
    half_add_p.dstBlkStride = 1;
    half_add_p.src0BlkStride = 1;
    half_add_p.src1BlkStride = 1;
    half_add_p.dstRepStride = 16;
    half_add_p.src0RepStride = 16;
    half_add_p.src1RepStride = 16;

    BinaryRepeatParams row_scale_p;
    row_scale_p.dstBlkStride = 1;
    row_scale_p.src0BlkStride = 1;
    row_scale_p.src1BlkStride = 0;
    row_scale_p.dstRepStride = 16;
    row_scale_p.src0RepStride = 16;
    row_scale_p.src1RepStride = 1;

    BinaryRepeatParams w_mul_p;
    w_mul_p.dstBlkStride = 1;
    w_mul_p.src0BlkStride = 1;
    w_mul_p.src1BlkStride = 1;
    w_mul_p.dstRepStride = 16;
    w_mul_p.src0RepStride = 16;
    w_mul_p.src1RepStride = 0;

    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    uint32_t total = H_v * TotalNC;
    uint32_t qkvz_stride = qkv_dim + H_v * FP_HD;
    const float inv_d = 1.0f / 128.0f;

    for (uint32_t task = bid; task < total; task += bnum) {
        uint32_t hv = task / TotalNC;
        uint32_t c  = task % TotalNC;
        int32_t t0 = csGm.GetValue(c);
        int32_t tlen = clGm.GetValue(c);
        if (tlen <= 0) continue;
        if (tlen > (int32_t)FP_BT) tlen = (int32_t)FP_BT;
        uint32_t n_el = (uint32_t)tlen * FP_HD;
        uint8_t tl8 = (uint8_t)tlen;
        uint64_t ch_base = (uint64_t)task * FP_ELEM;

        // 1. Single burst load of o_inter & o_intra (all tlen*128 elems!)
        DataCopy(b0, oiGm[ch_base], n_el);
        DataCopy(b1, oaGm[ch_base], n_el);
        PipeBarrier<PIPE_ALL>();
        Cast(f0, b0, RoundMode::CAST_NONE, n_el);
        Cast(f1, b1, RoundMode::CAST_NONE, n_el);
        // Ensure VEC finishes reading b1 before MTE2 overlaps the z load into b1!
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        {
            DataCopyParams zp;
            zp.blockCount = (uint16_t)tlen;
            zp.blockLen = 8;
            zp.srcStride = (uint16_t)((qkvz_stride - FP_HD) >> 4);
            zp.dstStride = 0;
            DataCopy(b1, qkvzGm[(uint64_t)t0 * qkvz_stride + qkv_dim + (uint64_t)hv * FP_HD], zp);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, n_el);
        PipeBarrier<PIPE_V>();

        // 2. 100% Vectorized RMSNorm across all tlen rows (overlapped with MTE2 z load!)
        Mul(f1, f0, f0, n_el);
        Duplicate<float>(sb, 0.0f, FP_BT);
        PipeBarrier<PIPE_V>();
        Add(f1[0], f1[0], f1[64], (uint64_t)64, tl8, half_add_p);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sb, f1, 64, tlen, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(sb, sb, inv_d, FP_BT);
        PipeBarrier<PIPE_V>();
        Adds(sb, sb, eps, FP_BT);
        PipeBarrier<PIPE_V>();
        Rsqrt(sb, sb, FP_BT);
        PipeBarrier<PIPE_V>();
        Brcb(row_bc, sb, (uint8_t)8, brcb_p);
        PipeBarrier<PIPE_V>();
        Mul(f0[0],  f0[0],  row_bc, (uint64_t)64, tl8, row_scale_p);
        Mul(f0[64], f0[64], row_bc, (uint64_t)64, tl8, row_scale_p);
        PipeBarrier<PIPE_V>();
        Mul(f0[0],  f0[0],  wf[0],  (uint64_t)64, tl8, w_mul_p);
        Mul(f0[64], f0[64], wf[64], (uint64_t)64, tl8, w_mul_p);
        PipeBarrier<PIPE_V>();

        // 3. Wait for overlapped z load, then compute SiLU/Sigmoid gate
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(f1, b1, RoundMode::CAST_NONE, n_el);
        PipeBarrier<PIPE_V>();
        Muls(f2, f1, -1.0f, n_el);
        PipeBarrier<PIPE_V>();
        Exp(f2, f2, n_el);
        PipeBarrier<PIPE_V>();
        Adds(f2, f2, 1.0f, n_el);
        PipeBarrier<PIPE_V>();
        if (gate_sigmoid) {
            Div(f0, f0, f2, n_el);
        } else {
            Div(f1, f1, f2, n_el);
            PipeBarrier<PIPE_V>();
            Mul(f0, f0, f1, n_el);
        }
        PipeBarrier<PIPE_V>();
        Cast(b0, f0, RoundMode::CAST_RINT, n_el);
        PipeBarrier<PIPE_ALL>();

        // 4. Batched write out (tlen DataCopy calls, ONE single MTE3 barrier!)
        {
            DataCopyParams op;
            op.blockCount = (uint16_t)tlen;
            op.blockLen = 8;
            op.srcStride = 0;
            op.dstStride = (uint16_t)((H_v - 1) * 8);
            DataCopy(outGm[((uint64_t)t0 * H_v + hv) * FP_HD], b0, op);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_gdn_conv1d_prefill_v2_launch(
    void* x, void* st, void* w, void* cu, void* idx, void* init,
    void* cseq, void* cpos, void* clen, void* out,
    uint32_t N, uint32_t num_tchunks, uint32_t D, uint32_t x_stride, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t n_ct = (D + C_CW - 1) / C_CW;
    uint32_t grid = num_tchunks * n_ct;
    if (grid > cores) grid = cores;
    if (grid > 0) {
        acl_gdn_conv1d_prefill_v2_kernel<<<grid, nullptr, stream>>>(
            (uint8_t*)x, (uint8_t*)st, (uint8_t*)w, (uint8_t*)cu, (uint8_t*)idx, (uint8_t*)init,
            (uint8_t*)cseq, (uint8_t*)cpos, (uint8_t*)clen, (uint8_t*)out,
            num_tchunks, D, x_stride, num_slots
        );
    }
    uint32_t sgrid = N * n_ct;
    if (sgrid > cores) sgrid = cores;
    if (sgrid > 0) {
        acl_gdn_conv1d_save_state_kernel<<<sgrid, nullptr, stream>>>(
            (uint8_t*)x, (uint8_t*)st, (uint8_t*)cu, (uint8_t*)idx, (uint8_t*)init,
            N, D, x_stride, num_slots
        );
    }
}

extern "C" void acl_gdn_prefill_prep_v2_launch(
    void* qkv, void* ba, void* alog, void* dtb, void* cs, void* cl,
    void* q_bf, void* q_g_bf, void* k_bf, void* k_beta_bf,
    void* k_w_in, void* v_u_in, void* k_decay, void* g_exp_last,
    void* dec_i,
    uint32_t H_k, uint32_t H_v, uint32_t TotalNC, uint32_t cores, void* stream
) {
    if (H_k == 0u || H_v == 0u || TotalNC == 0u) return;
    uint32_t rep = H_v / H_k;
    uint32_t n_rblk = (rep + 3u) / 4u;
    uint32_t grid = H_k * n_rblk * TotalNC;
    if (grid > cores) grid = cores;
    if (grid == 0u) return;
    acl_gdn_prefill_prep_v2_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qkv, (uint8_t*)ba, (uint8_t*)alog, (uint8_t*)dtb, (uint8_t*)cs, (uint8_t*)cl,
        (uint8_t*)q_bf, (uint8_t*)q_g_bf, (uint8_t*)k_bf, (uint8_t*)k_beta_bf,
        (uint8_t*)k_w_in, (uint8_t*)v_u_in, (uint8_t*)k_decay, (uint8_t*)g_exp_last,
        (uint8_t*)dec_i, H_k, H_v, TotalNC
    );
}

extern "C" void acl_gdn_mul_cast_bf16_launch(
    void* qk_bf, void* dec_f32, void* out_bf, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_mul_cast_bf16_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qk_bf, (uint8_t*)dec_f32, (uint8_t*)out_bf, M_chunks
    );
}

extern "C" void acl_gdn_solve_tril_64_v3_launch(
    void* kkt_bf, void* dec_s, void* dinv, void* aoff, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_solve_tril_64_v3_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)kkt_bf, (uint8_t*)dec_s, (uint8_t*)dinv, (uint8_t*)aoff, M_chunks
    );
}

extern "C" void acl_gdn_solve_tril_16_split_launch(
    void* kkt_bf, void* dec_s, void* dinv, void* aoff, uint32_t M_chunks, uint32_t cores, void* stream
) {
    uint32_t grid = M_chunks;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_solve_tril_16_split_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)kkt_bf, (uint8_t*)dec_s, (uint8_t*)dinv, (uint8_t*)aoff, M_chunks
    );
}

extern "C" void acl_gdn_prefill_out_norm_v2_launch(
    void* oi, void* oa, void* qkvz, void* nw, void* cs, void* cl, void* out,
    uint32_t H_v, uint32_t TotalNC, uint32_t qkv_dim, float eps, uint32_t gate_sigmoid, uint32_t cores, void* stream
) {
    uint32_t grid = H_v * TotalNC;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_prefill_out_norm_v2_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)oi, (uint8_t*)oa, (uint8_t*)qkvz, (uint8_t*)nw, (uint8_t*)cs, (uint8_t*)cl, (uint8_t*)out,
        H_v, TotalNC, qkv_dim, eps, gate_sigmoid
    );
}
