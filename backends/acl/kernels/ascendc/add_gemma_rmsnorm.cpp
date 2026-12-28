#include <cmath>
#include <cstdint>
#include "kernel_operator.h"
using namespace AscendC;

// Fused single-pass 40-AIV Add + GemmaRmsNorm (BF16) with TQue ping-pong pipelining:
//   x_out = bf16(fp32(x) + fp32(residual))
//   y_out = bf16((fp32(x_out) / sqrt(mean(fp32(x_out)^2) + eps)) * (fp32(gamma) + 1.0f))
// Matches aclnnAdd + aclnnGemmaRmsNorm rounding semantics while overlapping MTE2/V/MTE3
// via fine-grained TQue + PIPE_V->PIPE_S events (zero PIPE_ALL stalls in the hot loop).
// Supports contiguous BF16 rows with D <= 8192 and D % 16 == 0.
template <int32_t QUE_DEPTH>
__aicore__ inline void add_gemma_rmsnorm_bf16_impl(
    GM_ADDR x_addr,
    GM_ADDR res_addr,
    GM_ADDR gamma_addr,
    GM_ADDR y_out_addr,
    GM_ADDR x_out_addr,
    uint32_t num_rows,
    uint32_t D,
    float eps
) {
    TPipe pipe;
    TQue<QuePosition::VECIN, QUE_DEPTH> qIn;
    TQue<QuePosition::VECOUT, QUE_DEPTH> qOut;
    TBuf<TPosition::VECCALC> b_xf, b_rf, b_wf, b_work, b_sum;

    pipe.InitBuffer(qIn, QUE_DEPTH, 2u * D * sizeof(bfloat16_t));
    pipe.InitBuffer(qOut, QUE_DEPTH, 2u * D * sizeof(bfloat16_t));
    pipe.InitBuffer(b_xf, D * sizeof(float));
    pipe.InitBuffer(b_rf, D * sizeof(float));
    pipe.InitBuffer(b_wf, D * sizeof(float));
    pipe.InitBuffer(b_work, 256u * sizeof(float));
    pipe.InitBuffer(b_sum, 16u * sizeof(float));

    LocalTensor<float> xf = b_xf.Get<float>();
    LocalTensor<float> rf = b_rf.Get<float>();
    LocalTensor<float> wf = b_wf.Get<float>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sum_t = b_sum.Get<float>();

    GlobalTensor<bfloat16_t> xGm, resGm, gammaGm, yGm, xoutGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_addr);
    resGm.SetGlobalBuffer((__gm__ bfloat16_t*)res_addr);
    gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma_addr);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t*)y_out_addr);
    xoutGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_out_addr);

    // Load gamma once per core and precompute (fp32(gamma) + 1.0f).
    {
        LocalTensor<bfloat16_t> g_in = qIn.template AllocTensor<bfloat16_t>();
        DataCopy(g_in, gammaGm[0], D);
        qIn.EnQue(g_in);
        g_in = qIn.template DeQue<bfloat16_t>();
        Cast(wf, g_in, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Adds(wf, wf, 1.0f, D);
        PipeBarrier<PIPE_V>();
        qIn.FreeTensor(g_in);
    }

    const float inv_d = 1.0f / static_cast<float>(static_cast<int32_t>(D));
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();

    for (uint32_t r = bid; r < num_rows; r += bnum) {
        uint64_t off = static_cast<uint64_t>(r) * static_cast<uint64_t>(D);

        // Stage 1 (MTE2): load x and residual into ping-pong VECIN slot
        LocalTensor<bfloat16_t> in_t = qIn.template AllocTensor<bfloat16_t>();
        DataCopy(in_t[0], xGm[off], D);
        DataCopy(in_t[D], resGm[off], D);
        qIn.EnQue(in_t);

        // Stage 2 (V): compute x_out = bf16(x + res), y_out = bf16(rms(x_out) * (gamma + 1))
        in_t = qIn.template DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> out_t = qOut.template AllocTensor<bfloat16_t>();
        Cast(xf, in_t[0], RoundMode::CAST_NONE, D);
        Cast(rf, in_t[D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        qIn.FreeTensor(in_t);

        Add(xf, xf, rf, D);
        PipeBarrier<PIPE_V>();
        Cast(out_t[D], xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(xf, out_t[D], RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        Mul(rf, xf, xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(sum_t, rf, work, D);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float inv_rms = 1.0f / sqrt(sum_t.GetValue(0) * inv_d + eps);
        Muls(xf, xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(xf, xf, wf, D);
        PipeBarrier<PIPE_V>();
        Cast(out_t[0], xf, RoundMode::CAST_RINT, D);
        qOut.EnQue(out_t);

        // Stage 3 (MTE3): write y_out and x_out concurrently with next row's MTE2/V
        out_t = qOut.template DeQue<bfloat16_t>();
        DataCopy(yGm[off], out_t[0], D);
        DataCopy(xoutGm[off], out_t[D], D);
        qOut.FreeTensor(out_t);
    }
}

extern "C" __global__ __aicore__ void acl_add_gemma_rmsnorm_bf16_kernel(
    GM_ADDR x_addr,
    GM_ADDR res_addr,
    GM_ADDR gamma_addr,
    GM_ADDR y_out_addr,
    GM_ADDR x_out_addr,
    uint32_t num_rows,
    uint32_t D,
    float eps
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (num_rows == 0u || D == 0u || D > 8192u || (D & 15u) != 0u) return;
    if (D <= 5120u) {
        add_gemma_rmsnorm_bf16_impl<2>(x_addr, res_addr, gamma_addr, y_out_addr, x_out_addr, num_rows, D, eps);
    } else {
        add_gemma_rmsnorm_bf16_impl<1>(x_addr, res_addr, gamma_addr, y_out_addr, x_out_addr, num_rows, D, eps);
    }
}

extern "C" void acl_add_gemma_rmsnorm_bf16_launch(
    void* x, void* res, void* gamma, void* y_out, void* x_out,
    uint32_t num_rows, uint32_t D, float eps, uint32_t cores, void* stream
) {
    if (num_rows == 0u || D == 0u || cores == 0u) return;
    uint32_t grid = (num_rows < cores) ? num_rows : cores;
    acl_add_gemma_rmsnorm_bf16_kernel<<<grid, nullptr, stream>>>(
        (uint8_t*)x, (uint8_t*)res, (uint8_t*)gamma, (uint8_t*)y_out, (uint8_t*)x_out,
        num_rows, D, eps
    );
}
