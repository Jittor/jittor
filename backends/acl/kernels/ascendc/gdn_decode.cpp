#include "kernel_operator.h"
#include <acl/acl.h>
#include <cstdint>

using namespace AscendC;

static constexpr int32_t CONV_TILE = 1024;
static constexpr int32_t HD = 128;
static constexpr int32_t CHUNK_BT = 64;
static constexpr int32_t HALF_K = 64;
static constexpr int32_t HALF_S = HALF_K * HD;   // 8192 floats = 32 KB
static constexpr int32_t FULL_S = HD * HD;       // 16384 floats = 64 KB

// ---------------------------------------------------------------------------
// 1. Decode: causal_conv1d_update + SiLU (reads [0..D) from strided mixed_qkvz)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void acl_gdn_conv1d_update_silu_kernel(
    GM_ADDR x_addr,          // [B, x_stride] bf16
    GM_ADDR state_addr,      // [num_slots, 3, D] bf16 (in-place update)
    GM_ADDR weight_addr,     // [4, D] bf16
    GM_ADDR idx_addr,        // [B] int32 (<0 or >=num_slots -> zero out, skip state)
    GM_ADDR out_addr,        // [B, D] bf16
    uint32_t B,
    uint32_t D,
    uint32_t x_stride,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16;
    TBuf<TPosition::VECCALC> buf_f32;
    pipe.InitBuffer(buf_bf16, CONV_TILE * sizeof(bfloat16_t) * 9);
    pipe.InitBuffer(buf_f32,  CONV_TILE * sizeof(float) * 4);

    LocalTensor<bfloat16_t> b_all = buf_bf16.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> s0_b = b_all[0];
    LocalTensor<bfloat16_t> s1_b = b_all[CONV_TILE * 1];
    LocalTensor<bfloat16_t> s2_b = b_all[CONV_TILE * 2];
    LocalTensor<bfloat16_t> x_b  = b_all[CONV_TILE * 3];
    LocalTensor<bfloat16_t> w0_b = b_all[CONV_TILE * 4];
    LocalTensor<bfloat16_t> w1_b = b_all[CONV_TILE * 5];
    LocalTensor<bfloat16_t> w2_b = b_all[CONV_TILE * 6];
    LocalTensor<bfloat16_t> w3_b = b_all[CONV_TILE * 7];
    LocalTensor<bfloat16_t> o_b  = b_all[CONV_TILE * 8];

    LocalTensor<float> f_all = buf_f32.Get<float>();
    LocalTensor<float> acc_f = f_all[0];
    LocalTensor<float> tmp_f = f_all[CONV_TILE * 1];
    LocalTensor<float> w_f   = f_all[CONV_TILE * 2];
    LocalTensor<float> sig_f = f_all[CONV_TILE * 3];

    GlobalTensor<bfloat16_t> xGm, stGm, wGm, oGm;
    GlobalTensor<int32_t> idxGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)state_addr);
    wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight_addr, (uint64_t)4 * D);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr, B);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, (uint64_t)B * D);

    uint32_t n_tiles = (D + CONV_TILE - 1) / CONV_TILE;
    uint32_t total_tasks = B * n_tiles;
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();

    for (uint32_t task = bid; task < total_tasks; task += bnum) {
        uint32_t b = task / n_tiles;
        uint32_t t = task - b * n_tiles;
        uint32_t off = t * CONV_TILE;
        uint32_t len = (D - off < CONV_TILE) ? (D - off) : CONV_TILE;
        uint32_t len_pad = ((len + 15) / 16) * 16;

        int32_t slot = idxGm.GetValue(b);
        if (slot < 0 || static_cast<uint32_t>(slot) >= num_slots) {
            Duplicate<float>(acc_f, 0.0f, len_pad);
            PipeBarrier<PIPE_V>();
            Cast(o_b, acc_f, RoundMode::CAST_RINT, len_pad);
            PipeBarrier<PIPE_ALL>();
            DataCopy(oGm[(uint64_t)b * D + off], o_b, len_pad);
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        uint64_t s_base = (uint64_t)slot * 3 * D + off;
        DataCopy(s0_b, stGm[s_base], len_pad);
        DataCopy(s1_b, stGm[s_base + D], len_pad);
        DataCopy(s2_b, stGm[s_base + 2 * D], len_pad);
        DataCopy(x_b,  xGm[(uint64_t)b * x_stride + off], len_pad);
        DataCopy(w0_b, wGm[off], len_pad);
        DataCopy(w1_b, wGm[(uint64_t)D + off], len_pad);
        DataCopy(w2_b, wGm[(uint64_t)2 * D + off], len_pad);
        DataCopy(w3_b, wGm[(uint64_t)3 * D + off], len_pad);
        PipeBarrier<PIPE_ALL>();

        DataCopy(stGm[s_base],         s1_b, len_pad);
        DataCopy(stGm[s_base + D],     s2_b, len_pad);
        DataCopy(stGm[s_base + 2 * D], x_b,  len_pad);

        Cast(acc_f, s0_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w0_b, RoundMode::CAST_NONE, len_pad);
        Mul(acc_f, acc_f, w_f, len_pad);

        Cast(tmp_f, s1_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w1_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Cast(tmp_f, s2_b, RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w2_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Cast(tmp_f, x_b,  RoundMode::CAST_NONE, len_pad);
        Cast(w_f,   w3_b, RoundMode::CAST_NONE, len_pad);
        Mul(tmp_f, tmp_f, w_f, len_pad);
        Add(acc_f, acc_f, tmp_f, len_pad);

        Muls(sig_f, acc_f, -1.0f, len_pad);
        Exp(sig_f, sig_f, len_pad);
        Adds(sig_f, sig_f, 1.0f, len_pad);
        Div(acc_f, acc_f, sig_f, len_pad);

        Cast(o_b, acc_f, RoundMode::CAST_RINT, len_pad);
        PipeBarrier<PIPE_ALL>();
        DataCopy(oGm[(uint64_t)b * D + off], o_b, len_pad);
        PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 2. Decode Mega-Kernel: L2Norm(q,k) + Gating + FP32 128x128 SSM Update + Gated RMSNorm
//    Reads z directly from mixed_qkvz[:, D:] and (b, a) directly from ba [B, 2*H_v]!
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void acl_gdn_decode_mega_kernel(
    GM_ADDR qkv_addr,        // [B, D_qkv] bf16
    GM_ADDR qkvz_addr,       // [B, D_qkv + H_v*128] bf16 (z starts at offset D_qkv)
    GM_ADDR ba_addr,         // [B, 2 * H_v] bf16 (first H_v = b, second H_v = a)
    GM_ADDR a_log_addr,      // [H_v] fp32
    GM_ADDR dt_bias_addr,    // [H_v] bf16
    GM_ADDR norm_w_addr,     // [128] bf16
    GM_ADDR state_addr,      // [num_slots, H_v, 128, 128] fp32 (in-place update)
    GM_ADDR idx_addr,        // [B] int32
    GM_ADDR out_addr,        // [B, H_v, 128] bf16
    uint32_t B,
    uint32_t H_k,
    uint32_t H_v,
    float eps,
    uint32_t gate_sigmoid,
    uint32_t num_slots
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t total_tasks = B * H_v;
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    if (bid >= total_tasks) return;
    uint32_t n_my = (total_tasks - bid + bnum - 1) / bnum;

    // UB layout: S[2] (128 KB) + acc16 (8 KB) + vec (5 KB) + bf[2] (2.5 KB) + misc (0.75 KB) = 144.25 KB < 192 KB
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_S0, buf_S1, buf_acc, buf_vec, buf_bf0, buf_bf1, buf_misc;
    pipe.InitBuffer(buf_S0,   FULL_S * sizeof(float));
    pipe.InitBuffer(buf_S1,   FULL_S * sizeof(float));
    pipe.InitBuffer(buf_acc,  16 * HD * sizeof(float));
    pipe.InitBuffer(buf_vec,  HD * sizeof(float) * 10);
    pipe.InitBuffer(buf_bf0,  HD * sizeof(bfloat16_t) * 5);
    pipe.InitBuffer(buf_bf1,  HD * sizeof(bfloat16_t) * 5);
    pipe.InitBuffer(buf_misc, HD * sizeof(bfloat16_t) * 3);

    LocalTensor<float> S_buf[2] = {buf_S0.Get<float>(), buf_S1.Get<float>()};
    LocalTensor<float> acc = buf_acc.Get<float>();

    LocalTensor<float> vec    = buf_vec.Get<float>();
    LocalTensor<float> q_f    = vec[0];
    LocalTensor<float> k_f    = vec[HD * 1];
    LocalTensor<float> v_f    = vec[HD * 2];
    LocalTensor<float> z_f    = vec[HD * 3];
    LocalTensor<float> nw_f   = vec[HD * 4];
    LocalTensor<float> vhat_f = vec[HD * 5];
    LocalTensor<float> o_f    = vec[HD * 6];
    LocalTensor<float> tmp128 = vec[HD * 7];
    LocalTensor<float> work_f = vec[HD * 8];
    LocalTensor<float> red_f  = vec[HD * 9];

    LocalTensor<bfloat16_t> bf_buf[2] = {buf_bf0.Get<bfloat16_t>(), buf_bf1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> misc_b = buf_misc.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> nw_b   = misc_b[0];
    LocalTensor<bfloat16_t> zero_b = misc_b[HD * 1];
    LocalTensor<bfloat16_t> sc_b   = misc_b[HD * 2];

    const uint32_t k_dim = H_k * HD;
    const uint32_t v_dim = H_v * HD;
    const uint32_t qkv_dim = 2 * k_dim + v_dim;
    const uint32_t qkvz_stride = qkv_dim + v_dim;
    const uint32_t heads_per_k = H_v / H_k;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    GlobalTensor<bfloat16_t> qkvGm, qkvzGm, baGm, dtGm, nwGm, outGm;
    GlobalTensor<float> alogGm, stGm;
    GlobalTensor<int32_t> idxGm;

    qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_addr);
    qkvzGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkvz_addr);
    baGm.SetGlobalBuffer((__gm__ bfloat16_t*)ba_addr);
    alogGm.SetGlobalBuffer((__gm__ float*)a_log_addr, H_v);
    dtGm.SetGlobalBuffer((__gm__ bfloat16_t*)dt_bias_addr, H_v);
    nwGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_w_addr, HD);
    stGm.SetGlobalBuffer((__gm__ float*)state_addr);
    idxGm.SetGlobalBuffer((__gm__ int32_t*)idx_addr, B);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr);

    DataCopy(nw_b, nwGm[0], HD);
    Duplicate<float>(o_f, 0.0f, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(nw_f, nw_b, RoundMode::CAST_NONE, HD);
    Cast(zero_b, o_f, RoundMode::CAST_RINT, HD);
    PipeBarrier<PIPE_ALL>();

    const event_t ev_in[2]   = {EVENT_ID0, EVENT_ID1};
    const event_t ev_out[2]  = {EVENT_ID2, EVENT_ID3};
    const event_t ev_free[2] = {EVENT_ID4, EVENT_ID5};

    uint32_t t_bi[2], t_hv[2];
    int32_t  t_slot[2];
    bool     t_valid[2];
    uint64_t t_st_off[2], t_out_off[2];

    #define GDN_LOAD_TASK(TI, BUF) do { \
        uint32_t _task = bid + (TI) * bnum; \
        uint32_t _bi = _task / H_v; \
        uint32_t _hv = _task - _bi * H_v; \
        uint32_t _hk = _hv / heads_per_k; \
        int32_t _sl = idxGm.GetValue(_bi); \
        bool _ok = (_sl >= 0 && static_cast<uint32_t>(_sl) < num_slots); \
        t_bi[BUF] = _bi; \
        t_hv[BUF] = _hv; \
        t_slot[BUF] = _sl; \
        t_valid[BUF] = _ok; \
        t_out_off[BUF] = ((uint64_t)_bi * H_v + _hv) * HD; \
        if (_ok) { \
            uint64_t _qkv_base = (uint64_t)_bi * qkv_dim; \
            uint64_t _z_off = (uint64_t)_bi * qkvz_stride + qkv_dim + (uint64_t)_hv * HD; \
            uint64_t _st_off = ((uint64_t)_sl * H_v + _hv) * FULL_S; \
            t_st_off[BUF] = _st_off; \
            DataCopy(bf_buf[BUF][0],      qkvGm[_qkv_base + (uint64_t)_hk * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 1], qkvGm[_qkv_base + k_dim + (uint64_t)_hk * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 2], qkvGm[_qkv_base + 2 * k_dim + (uint64_t)_hv * HD], HD); \
            DataCopy(bf_buf[BUF][HD * 3], qkvzGm[_z_off], HD); \
            DataCopy(S_buf[BUF],          stGm[_st_off], FULL_S); \
        } \
        SetFlag<HardEvent::MTE2_V>(ev_in[BUF]); \
    } while (0)

    // Prime double-buffered pipeline
    GDN_LOAD_TASK(0u, 0);
    if (n_my >= 2u) {
        GDN_LOAD_TASK(1u, 1);
    }

    float k_arr[HD];
    float q_arr[HD];

    for (uint32_t ti = 0; ti < n_my; ++ti) {
        int cur = static_cast<int>(ti & 1u);
        WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);

        if (!t_valid[cur]) {
            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(outGm[t_out_off[cur]], zero_b, HD);
            SetFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
        } else {
            uint32_t bi = t_bi[cur];
            uint32_t hv = t_hv[cur];
            LocalTensor<float> S_cur = S_buf[cur];
            LocalTensor<bfloat16_t> q_b = bf_buf[cur][0];
            LocalTensor<bfloat16_t> k_b = bf_buf[cur][HD * 1];
            LocalTensor<bfloat16_t> v_b = bf_buf[cur][HD * 2];
            LocalTensor<bfloat16_t> z_b = bf_buf[cur][HD * 3];
            LocalTensor<bfloat16_t> o_b = bf_buf[cur][HD * 4];

            // Scalar loads from small metadata tensors
            uint64_t ba_base = (uint64_t)bi * (2 * H_v);
            bfloat16_t b_raw  = baGm.GetValue(ba_base + hv);
            bfloat16_t a_raw  = baGm.GetValue(ba_base + H_v + hv);
            bfloat16_t dt_raw = dtGm.GetValue(hv);
            float alog_val    = alogGm.GetValue(hv);

            sc_b.SetValue(0, b_raw);
            sc_b.SetValue(1, a_raw);
            sc_b.SetValue(2, dt_raw);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);

            Cast(q_f, q_b, RoundMode::CAST_NONE, HD);
            Cast(k_f, k_b, RoundMode::CAST_NONE, HD);
            Cast(v_f, v_b, RoundMode::CAST_NONE, HD);
            Cast(z_f, z_b, RoundMode::CAST_NONE, HD);
            Cast(tmp128, sc_b, RoundMode::CAST_NONE, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);

            float b_val  = tmp128.GetValue(0);
            float a_val  = tmp128.GetValue(1);
            float dt_val = tmp128.GetValue(2);

            // beta = sigmoid(b_val); g_exp = exp(-exp(alog_val) * softplus(a_val + dt_val))
            float x_sp = a_val + dt_val;
            red_f.SetValue(0, -b_val);
            red_f.SetValue(1, alog_val);
            red_f.SetValue(2, (x_sp > 20.0f) ? 0.0f : x_sp);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Exp(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float beta = 1.0f / (1.0f + red_f.GetValue(0));
            float exp_alog = red_f.GetValue(1);
            float sp = x_sp;
            if (x_sp <= 20.0f) {
                red_f.SetValue(3, 1.0f + red_f.GetValue(2));
                SetFlag<HardEvent::S_V>(EVENT_ID6);
                WaitFlag<HardEvent::S_V>(EVENT_ID6);
                Ln(red_f, red_f, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID6);
                WaitFlag<HardEvent::V_S>(EVENT_ID6);
                sp = red_f.GetValue(3);
            }
            red_f.SetValue(0, -exp_alog * sp);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Exp(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float g_exp = red_f.GetValue(0);

            // L2 norm on q_f (with q_scale) and k_f in parallel
            Mul(tmp128, q_f, q_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f, tmp128, work_f, HD);
            PipeBarrier<PIPE_V>();
            Mul(tmp128, k_f, k_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f[8], tmp128, work_f, HD);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            red_f.SetValue(0, red_f.GetValue(0) + 1e-6f);
            red_f.SetValue(1, red_f.GetValue(8) + 1e-6f);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Rsqrt(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float q_inv = red_f.GetValue(0) * q_scale;
            float k_inv = red_f.GetValue(1);
            Muls(q_f, q_f, q_inv, HD);
            Muls(k_f, k_f, k_inv, HD);
            // Decay state S *= g_exp while scalar pipe waits for q_f/k_f
            Muls(S_cur, S_cur, g_exp, FULL_S);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);

            #pragma unroll 8
            for (uint32_t r = 0; r < HD; ++r) {
                k_arr[r] = k_f.GetValue(r);
                q_arr[r] = q_f.GetValue(r);
            }

            // 1. v_hat = k^T @ S (16 independent accumulators -> only 8 PIPE_V barriers!)
            Duplicate<float>(acc, 0.0f, 16 * HD);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < HD; r += 16) {
                #pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    Axpy<float, float>(acc[j * HD], S_cur[(r + j) * HD], k_arr[r + j], HD);
                }
                PipeBarrier<PIPE_V>();
            }
            Add(acc[0], acc[0], acc[8 * HD], 8 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[4 * HD], 4 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[2 * HD], 2 * HD); PipeBarrier<PIPE_V>();
            Add(vhat_f, acc[0], acc[HD], HD);         PipeBarrier<PIPE_V>();

            // 2. v_delta = (v - v_hat) * beta
            Sub(v_f, v_f, vhat_f, HD);
            PipeBarrier<PIPE_V>();
            Muls(v_f, v_f, beta, HD);
            PipeBarrier<PIPE_V>();

            // 3. Rank-1 update S += outer(k, v_delta) (all 128 rows disjoint -> ZERO inner barriers!)
            for (uint32_t r = 0; r < HD; ++r) {
                Axpy<float, float>(S_cur[r * HD], v_f, k_arr[r], HD);
            }
            PipeBarrier<PIPE_V>();

            // 4. o = q^T @ S (16 independent accumulators)
            Duplicate<float>(acc, 0.0f, 16 * HD);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < HD; r += 16) {
                #pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    Axpy<float, float>(acc[j * HD], S_cur[(r + j) * HD], q_arr[r + j], HD);
                }
                PipeBarrier<PIPE_V>();
            }
            Add(acc[0], acc[0], acc[8 * HD], 8 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[4 * HD], 4 * HD); PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[2 * HD], 2 * HD); PipeBarrier<PIPE_V>();
            Add(o_f, acc[0], acc[HD], HD);            PipeBarrier<PIPE_V>();

            // 5. Gated RMSNorm
            Mul(tmp128, o_f, o_f, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(red_f, tmp128, work_f, HD);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            red_f.SetValue(0, red_f.GetValue(0) * (1.0f / 128.0f) + eps);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            Rsqrt(red_f, red_f, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            float o_inv = red_f.GetValue(0);
            Muls(o_f, o_f, o_inv, HD);
            PipeBarrier<PIPE_V>();
            Mul(o_f, o_f, nw_f, HD);
            Muls(tmp128, z_f, -1.0f, HD);
            PipeBarrier<PIPE_V>();
            Exp(tmp128, tmp128, HD);
            PipeBarrier<PIPE_V>();
            Adds(tmp128, tmp128, 1.0f, HD);
            PipeBarrier<PIPE_V>();
            if (gate_sigmoid) {
                Div(o_f, o_f, tmp128, HD);
            } else {
                Div(z_f, z_f, tmp128, HD);
                PipeBarrier<PIPE_V>();
                Mul(o_f, o_f, z_f, HD);
            }
            PipeBarrier<PIPE_V>();
            Cast(o_b, o_f, RoundMode::CAST_RINT, HD);

            SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
            WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
            DataCopy(stGm[t_st_off[cur]], S_cur, FULL_S);
            DataCopy(outGm[t_out_off[cur]], o_b, HD);
            SetFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
        }

        if (ti + 2u < n_my) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev_free[cur]);
            GDN_LOAD_TASK(ti + 2u, cur);
        }
    }

    WaitFlag<HardEvent::MTE3_MTE2>(ev_free[(n_my - 1u) & 1u]);
    if (n_my >= 2u) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev_free[(n_my - 2u) & 1u]);
    }
    #undef GDN_LOAD_TASK
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_gdn_conv1d_update_silu_launch(
    void* x, void* state, void* weight, void* idx, void* out,
    uint32_t B, uint32_t D, uint32_t x_stride, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t n_tiles = (D + CONV_TILE - 1) / CONV_TILE;
    uint32_t grid = B * n_tiles;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_conv1d_update_silu_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)x, (uint8_t*)state, (uint8_t*)weight, (uint8_t*)idx, (uint8_t*)out,
        B, D, x_stride, num_slots
    );
}

extern "C" void acl_gdn_decode_mega_launch(
    void* qkv, void* qkvz, void* ba, void* a_log, void* dt_bias,
    void* norm_w, void* state, void* idx, void* out,
    uint32_t B, uint32_t H_k, uint32_t H_v, float eps, uint32_t gate_sigmoid, uint32_t num_slots, uint32_t cores, void* stream
) {
    uint32_t grid = B * H_v;
    if (grid > cores) grid = cores;
    if (grid == 0) return;
    acl_gdn_decode_mega_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)qkv, (uint8_t*)qkvz, (uint8_t*)ba, (uint8_t*)a_log,
        (uint8_t*)dt_bias, (uint8_t*)norm_w, (uint8_t*)state, (uint8_t*)idx,
        (uint8_t*)out, B, H_k, H_v, eps, gate_sigmoid, num_slots
    );
}
