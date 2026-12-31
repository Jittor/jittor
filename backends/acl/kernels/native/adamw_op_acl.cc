#include <aclnnop/aclnn_apply_adam_w_v2.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_foreach_mul_scalar.h>
#include <aclnnop/aclnn_foreach_add_list.h>
#include <aclnnop/aclnn_foreach_add_scalar.h>
#include <aclnnop/aclnn_foreach_addcdiv_scalar.h>
#include <aclnnop/aclnn_foreach_addcmul_scalar.h>
#include <aclnnop/aclnn_foreach_norm.h>
#include <aclnnop/aclnn_foreach_sqrt.h>
#include <cmath>
#include <aclnnop/aclnn_minimum.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_ne_tensor.h>
#include <aclnnop/aclnn_norm.h>
#include <aclnnop/aclnn_reciprocal.h>
#include <aclnnop/aclnn_s_where.h>
#include <memory>

#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "adamw_op_acl.h"
#include "core/var.h"
#include "ops/composite/fused_adamw_op.h"
#include "acl_runtime.h"
#include "runtime/graph_capture.h"
#include "matmul_op_acl.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace jittor
{
    AdamWListOpRunner::AdamWListOpRunner() : BaseOpRunner("AdamWList")
    {
    }

    namespace
    {
        void destroy_adamw_event(aclrtEvent event) noexcept
        {
            const auto status = aclrtDestroyEvent(event);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL shutdown: aclrtDestroyEvent (AdamW) failed with status %d\n",
                             int(status));
        }

        // A pinned source must stay immutable until its H2D DMA completes.
        // The pool mutex serializes submission, not device consumption.
        struct AdamWUploadSlot
        {
            aclrtEvent event = nullptr;
            bool pending = false;
            bool poisoned = false;

            bool upload(float *device, float *host, const float *values, size_t count, aclrtStream stream)
            {
                if (poisoned)
                    throw std::runtime_error("ACL AdamW upload slot has unresolved DMA");
                if (!event && (aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC) != ACL_SUCCESS || !event))
                    return false;
                if (pending && aclrtSynchronizeEvent(event) != ACL_SUCCESS)
                    throw std::runtime_error("ACL AdamW upload event synchronization failed");
                pending = false;
                const size_t bytes = count * sizeof(float);
                std::memcpy(host, values, bytes);
                if (aclrtMemcpyAsync(device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)
                        != ACL_SUCCESS)
                    return false;
                if (aclrtRecordEvent(event, stream) == ACL_SUCCESS)
                    pending = true;
                else if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
                {
                    poisoned = true;
                    throw std::runtime_error("ACL AdamW could not establish upload completion");
                }
                return true;
            }

            bool release() noexcept
            {
                if (poisoned || (pending && aclrtSynchronizeEvent(event) != ACL_SUCCESS))
                    return false;
                if (event) destroy_adamw_event(event);
                return true;
            }
        };

        struct AclEagerAdamWDeviceState
        {
            static constexpr size_t kStepSlots = 256;
            float *host_steps = nullptr;
            float *dev_steps = nullptr;
            size_t next_slot = 0;
            AdamWUploadSlot step_uploads[kStepSlots];
            void *workspace = nullptr;
            size_t workspace_cap = 0;
            void *clip_scratch = nullptr;
            size_t clip_scratch_cap = 0;
            float *clip_host_one = nullptr;
            float *clip_dev_one = nullptr;
            void *foreach_tmp = nullptr;
            size_t foreach_tmp_cap = 0;
            float *foreach_host_coeff = nullptr;
            float *foreach_dev_coeff = nullptr;
            size_t foreach_coeff_slot = 0;
            static constexpr size_t kForeachCoeffSlots = 64;
            static constexpr size_t kForeachCoeffStride = 8;
            AdamWUploadSlot coeff_uploads[kForeachCoeffSlots];
            static constexpr size_t kDescSlots = 8;
            void *host_descs[kDescSlots] = {nullptr};
            size_t host_descs_cap[kDescSlots] = {0};
            aclrtEvent desc_events[kDescSlots] = {nullptr};
            bool desc_event_recorded[kDescSlots] = {false};
            size_t desc_slot = 0;
            void *dev_descs = nullptr;
            size_t dev_descs_cap = 0;
            bool desc_poisoned = false;
            std::vector<void *> quarantined_dev_descs;
            std::vector<void *> quarantined_host_descs;
            struct GraphDescAlloc {
                void *host = nullptr;
                void *dev = nullptr;
            };
            std::vector<GraphDescAlloc> graph_descs;
        };

        constexpr uint64_t kAscendCAdamWTile = 2048ull;

        struct AscendCAdamWDesc
        {
            uint64_t p_in_addr;
            uint64_t m_in_addr;
            uint64_t v_in_addr;
            uint64_t g_addr;
            uint64_t p_out_addr;
            uint64_t m_out_addr;
            uint64_t v_out_addr;
            uint64_t numel;
            uint64_t tile_start;
        };

        using LaunchAscendCAdamWFn = void (*)(
            void *, uint32_t, uint64_t, const void *, uint32_t,
            float, float, float, float, float, float, float,
            float, float, float,
            uint32_t, void *);

        bool ascendc_adamw_enabled()
        {
            static const bool enabled = []() {
                if (std::strncmp(acl_soc_name(), "Ascend310", 9) == 0)
                    return false;
                const char *v = std::getenv("ACL_FUSED_ADAMW_ASCENDC");
                return !(v && v[0] == '0' && v[1] == '\0');
            }();
            return enabled;
        }

        // Single parameterized AscendC source generator shared by FP32, FP16,
        // and BF16 fused multi-tensor AdamW kernels.
        std::string ascendc_adamw_source(int dtype_id)
        {
            const char *prefix = nullptr;
            if (dtype_id == 0)
            {
                prefix =
                    "#define JT_ADAMW_T float\n"
                    "#define JT_ADAMW_ELEM_BYTES 4u\n"
                    "#define JT_ADAMW_ALIGN_MASK 7u\n"
                    "#define JT_ADAMW_LOWP 0\n"
                    "#define JT_ADAMW_KERNEL_NAME jt_fused_adamw_f32_v2_kernel\n"
                    "#define JT_ADAMW_LAUNCH_NAME jt_fused_adamw_f32_v2_launch\n";
            }
            else if (dtype_id == 1)
            {
                prefix =
                    "#define JT_ADAMW_T half\n"
                    "#define JT_ADAMW_ELEM_BYTES 2u\n"
                    "#define JT_ADAMW_ALIGN_MASK 15u\n"
                    "#define JT_ADAMW_LOWP 1\n"
                    "#define JT_ADAMW_KERNEL_NAME jt_fused_adamw_fp16_v1_kernel\n"
                    "#define JT_ADAMW_LAUNCH_NAME jt_fused_adamw_fp16_v1_launch\n";
            }
            else if (dtype_id == 2)
            {
                prefix =
                    "#define JT_ADAMW_T bfloat16_t\n"
                    "#define JT_ADAMW_ELEM_BYTES 2u\n"
                    "#define JT_ADAMW_ALIGN_MASK 15u\n"
                    "#define JT_ADAMW_LOWP 1\n"
                    "#define JT_ADAMW_KERNEL_NAME jt_fused_adamw_bf16_v1_kernel\n"
                    "#define JT_ADAMW_LAUNCH_NAME jt_fused_adamw_bf16_v1_launch\n";
            }
            else
            {
                return {};
            }

            static const char *kBody = R"ASCENDC(
// generated by jittor backends/acl/kernels/native/adamw_op_acl.cc
#include "kernel_operator.h"
#include <acl/acl.h>
#include <cstdint>
using namespace AscendC;

struct JtAdamWDesc {
    uint64_t p_in_addr;
    uint64_t m_in_addr;
    uint64_t v_in_addr;
    uint64_t g_addr;
    uint64_t p_out_addr;
    uint64_t m_out_addr;
    uint64_t v_out_addr;
    uint64_t numel;
    uint64_t tile_start;
};

constexpr uint32_t JT_ADAMW_TILE = 2048u;

__aicore__ inline bool jt_adamw_resolve_step(
    GM_ADDR step_ptr, uint32_t step_num,
    float &lr_f, float &wd_f, float &wd_scale,
    float &b1, float &one_m_b1, float &b2, float &one_m_b2,
    float &eps_f, float &eps_scaled, float &neg_step_size)
{
    if (step_ptr == nullptr || step_num == 0u) return false;
    const __gm__ float* hp = reinterpret_cast<const __gm__ float*>(step_ptr);
    int32_t step_n = 1;
    if (step_num == 1u) {
        // Legacy scalar step from aclnnApplyAdamWV2 convention: 0-based (step_1 = step + 1).
        float s_val = hp[0];
        if (s_val < 0.0f) s_val = 0.0f;
        step_n = static_cast<int32_t>(s_val + 0.5f) + 1;
    } else {
        // Live capture header: [step_1based, lr, (found_inf, beta1, beta2, wd, eps)].
        if (step_num >= 3u && hp[2] != 0.0f) return true;
        float s_val = hp[0];
        step_n = static_cast<int32_t>(s_val + 0.5f);
        if (step_n < 1) step_n = 1;
        lr_f = hp[1];
        if (step_num >= 7u) {
            if (hp[3] != b1) {
                b1 = hp[3];
                one_m_b1 = 1.0f - b1;
            }
            if (hp[4] != b2) {
                b2 = hp[4];
                one_m_b2 = 1.0f - b2;
            }
            wd_f = hp[5];
            eps_f = hp[6];
        }
        wd_scale = 1.0f - lr_f * wd_f;
    }
    // Cancellation-free binary exponentiation for bc = 1 - beta^step_n:
    //   q_{a+c} = q_a + q_c - q_a * q_c,  q_{2k} = q_k * (2 - q_k).
    float q1 = 0.0f, qb1 = one_m_b1;
    float q2 = 0.0f, qb2 = one_m_b2;
    int32_t e = step_n;
    while (e > 0) {
        if (e & 1) {
            q1 = q1 + qb1 - q1 * qb1;
            q2 = q2 + qb2 - q2 * qb2;
        }
        qb1 = qb1 * (2.0f - qb1);
        qb2 = qb2 * (2.0f - qb2);
        e >>= 1;
    }
    float s2 = 1.0f;
    if (q2 > 0.0f) {
        float g = 0.5f * (1.0f + q2);
        for (int it = 0; it < 14; ++it) {
            g = 0.5f * (g + q2 / g);
        }
        s2 = g;
    }
    eps_scaled = eps_f * s2;
    neg_step_size = -lr_f * s2 / q1;
    return false;
}

extern "C" __global__ __aicore__ void JT_ADAMW_KERNEL_NAME(
    GM_ADDR descs_ptr, uint32_t num_tensors, uint64_t total_tiles,
    GM_ADDR step_ptr, uint32_t step_num,
    float wd_scale, float b1, float one_m_b1, float b2, float one_m_b2,
    float eps_scaled, float neg_step_size,
    float lr_f, float wd_f, float eps_f)
{
    const uint64_t blocks = static_cast<uint64_t>(GetBlockNum());
    const uint64_t bid = static_cast<uint64_t>(GetBlockIdx());
    const uint64_t t_base = total_tiles / blocks;
    const uint64_t t_rem = total_tiles % blocks;
    const uint64_t t_begin = bid * t_base + (bid < t_rem ? bid : t_rem);
    const uint64_t t_end = t_begin + t_base + (bid < t_rem ? 1ull : 0ull);
    if (t_begin >= t_end) return;

    const bool skip_step = jt_adamw_resolve_step(
        step_ptr, step_num, lr_f, wd_f, wd_scale,
        b1, one_m_b1, b2, one_m_b2, eps_f, eps_scaled, neg_step_size);
    if (skip_step) {
        // GradScaler overflow flag set: preserve p/m/v untouched (in-place is a no-op).
        const __gm__ JtAdamWDesc* sdescs = reinterpret_cast<const __gm__ JtAdamWDesc*>(descs_ptr);
        uint32_t slo = 0u, shi = num_tensors;
        while (slo + 1u < shi) {
            uint32_t mid = (slo + shi) >> 1u;
            if (sdescs[mid].tile_start <= t_begin) slo = mid;
            else shi = mid;
        }
        bool any_oop = false;
        for (uint32_t i = slo; i < num_tensors && sdescs[i].tile_start < t_end; ++i) {
            if (sdescs[i].p_in_addr != sdescs[i].p_out_addr
                    || sdescs[i].m_in_addr != sdescs[i].m_out_addr
                    || sdescs[i].v_in_addr != sdescs[i].v_out_addr) {
                any_oop = true;
                break;
            }
        }
        if (!any_oop) return;
        TPipe spipe;
        TQue<QuePosition::VECIN, 1> sqi;
        TQue<QuePosition::VECOUT, 1> sqo;
        spipe.InitBuffer(sqi, 1, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
        spipe.InitBuffer(sqo, 1, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
        uint32_t scur = slo;
        for (uint64_t tid = t_begin; tid < t_end; ++tid) {
            while (scur + 1u < num_tensors && sdescs[scur + 1u].tile_start <= tid) ++scur;
            const uint64_t off = (tid - sdescs[scur].tile_start) * static_cast<uint64_t>(JT_ADAMW_TILE);
            const uint64_t rem = sdescs[scur].numel - off;
            const uint32_t cur_len = (rem < static_cast<uint64_t>(JT_ADAMW_TILE))
                ? static_cast<uint32_t>(rem) : JT_ADAMW_TILE;
            const uint32_t calc_len = (cur_len + JT_ADAMW_ALIGN_MASK) & ~JT_ADAMW_ALIGN_MASK;
            uint64_t ins[3] = {sdescs[scur].p_in_addr, sdescs[scur].m_in_addr, sdescs[scur].v_in_addr};
            uint64_t outs[3] = {sdescs[scur].p_out_addr, sdescs[scur].m_out_addr, sdescs[scur].v_out_addr};
            for (int k = 0; k < 3; ++k) {
                if (ins[k] == outs[k]) continue;
                GlobalTensor<JT_ADAMW_T> gi, go;
                gi.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(ins[k]) + off, cur_len);
                go.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(outs[k]) + off, cur_len);
                LocalTensor<JT_ADAMW_T> li = sqi.AllocTensor<JT_ADAMW_T>();
                if ((cur_len & JT_ADAMW_ALIGN_MASK) == 0u) {
                    DataCopy(li, gi, cur_len);
                } else {
                    DataCopyExtParams ep{1, cur_len * JT_ADAMW_ELEM_BYTES, 0, 0, 0};
                    DataCopyPadExtParams<JT_ADAMW_T> pp{
                        true, 0, static_cast<uint8_t>(calc_len - cur_len), static_cast<JT_ADAMW_T>(0.0f)};
                    DataCopyPad(li, gi, ep, pp);
                }
                sqi.EnQue(li);
                li = sqi.DeQue<JT_ADAMW_T>();
                LocalTensor<JT_ADAMW_T> lo = sqo.AllocTensor<JT_ADAMW_T>();
                DataCopy(lo, li, calc_len);
                sqi.FreeTensor(li);
                sqo.EnQue(lo);
                lo = sqo.DeQue<JT_ADAMW_T>();
                if ((cur_len & JT_ADAMW_ALIGN_MASK) == 0u) {
                    DataCopy(go, lo, cur_len);
                } else {
                    DataCopyExtParams ep{1, cur_len * JT_ADAMW_ELEM_BYTES, 0, 0, 0};
                    DataCopyPad(go, lo, ep);
                }
                sqo.FreeTensor(lo);
            }
        }
        return;
    }

    const __gm__ JtAdamWDesc* descs = reinterpret_cast<const __gm__ JtAdamWDesc*>(descs_ptr);
    uint32_t lo = 0u, hi = num_tensors;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (descs[mid].tile_start <= t_begin) lo = mid;
        else hi = mid;
    }
    uint32_t cur = lo;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qp, qm, qv, qg;
    TQue<QuePosition::VECOUT, 2> qop, qom, qov;
    pipe.InitBuffer(qp, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qm, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qv, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qg, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qop, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qom, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
    pipe.InitBuffer(qov, 2, JT_ADAMW_TILE * JT_ADAMW_ELEM_BYTES);
#if JT_ADAMW_LOWP
    TBuf<QuePosition::VECCALC> bfp, bfm, bfv, bfg, btmp1;
    pipe.InitBuffer(bfp, JT_ADAMW_TILE * 4u);
    pipe.InitBuffer(bfm, JT_ADAMW_TILE * 4u);
    pipe.InitBuffer(bfv, JT_ADAMW_TILE * 4u);
    pipe.InitBuffer(bfg, JT_ADAMW_TILE * 4u);
    pipe.InitBuffer(btmp1, JT_ADAMW_TILE * 4u);
    LocalTensor<float> fp = bfp.Get<float>();
    LocalTensor<float> fm = bfm.Get<float>();
    LocalTensor<float> fv = bfv.Get<float>();
    LocalTensor<float> fg = bfg.Get<float>();
    LocalTensor<float> tmp1 = btmp1.Get<float>();
#else
    TBuf<QuePosition::VECCALC> btmp1, btmp2;
    pipe.InitBuffer(btmp1, JT_ADAMW_TILE * 4u);
    pipe.InitBuffer(btmp2, JT_ADAMW_TILE * 4u);
    LocalTensor<float> tmp1 = btmp1.Get<float>();
    LocalTensor<float> tmp2 = btmp2.Get<float>();
#endif

    for (uint64_t tid = t_begin; tid < t_end; ++tid) {
        while (cur + 1u < num_tensors && descs[cur + 1u].tile_start <= tid) {
            ++cur;
        }
        const uint64_t off = (tid - descs[cur].tile_start) * static_cast<uint64_t>(JT_ADAMW_TILE);
        const uint64_t rem = descs[cur].numel - off;
        const uint32_t cur_len = (rem < static_cast<uint64_t>(JT_ADAMW_TILE))
            ? static_cast<uint32_t>(rem) : JT_ADAMW_TILE;
        const uint32_t calc_len = (cur_len + JT_ADAMW_ALIGN_MASK) & ~JT_ADAMW_ALIGN_MASK;

        GlobalTensor<JT_ADAMW_T> gpi, gmi, gvi, gg, gpo, gmo, gvo;
        gpi.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].p_in_addr) + off, cur_len);
        gmi.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].m_in_addr) + off, cur_len);
        gvi.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].v_in_addr) + off, cur_len);
        gg.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].g_addr) + off, cur_len);
        gpo.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].p_out_addr) + off, cur_len);
        gmo.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].m_out_addr) + off, cur_len);
        gvo.SetGlobalBuffer(reinterpret_cast<__gm__ JT_ADAMW_T*>(descs[cur].v_out_addr) + off, cur_len);

        LocalTensor<JT_ADAMW_T> lp = qp.AllocTensor<JT_ADAMW_T>();
        LocalTensor<JT_ADAMW_T> lm = qm.AllocTensor<JT_ADAMW_T>();
        LocalTensor<JT_ADAMW_T> lv = qv.AllocTensor<JT_ADAMW_T>();
        LocalTensor<JT_ADAMW_T> lg = qg.AllocTensor<JT_ADAMW_T>();
        if ((cur_len & JT_ADAMW_ALIGN_MASK) == 0u) {
            DataCopy(lp, gpi, cur_len);
            DataCopy(lm, gmi, cur_len);
            DataCopy(lv, gvi, cur_len);
            DataCopy(lg, gg, cur_len);
        } else {
            DataCopyExtParams ep{1, cur_len * JT_ADAMW_ELEM_BYTES, 0, 0, 0};
            DataCopyPadExtParams<JT_ADAMW_T> pp{
                true, 0, static_cast<uint8_t>(calc_len - cur_len), static_cast<JT_ADAMW_T>(0.0f)};
            DataCopyPad(lp, gpi, ep, pp);
            DataCopyPad(lm, gmi, ep, pp);
            DataCopyPad(lv, gvi, ep, pp);
            DataCopyPad(lg, gg, ep, pp);
        }
        qp.EnQue(lp);
        qm.EnQue(lm);
        qv.EnQue(lv);
        qg.EnQue(lg);

        lp = qp.DeQue<JT_ADAMW_T>();
        lm = qm.DeQue<JT_ADAMW_T>();
        lv = qv.DeQue<JT_ADAMW_T>();
        lg = qg.DeQue<JT_ADAMW_T>();

#if JT_ADAMW_LOWP
        Cast(fp, lp, RoundMode::CAST_NONE, calc_len);
        Cast(fm, lm, RoundMode::CAST_NONE, calc_len);
        Cast(fv, lv, RoundMode::CAST_NONE, calc_len);
        Cast(fg, lg, RoundMode::CAST_NONE, calc_len);

        qp.FreeTensor(lp);
        qm.FreeTensor(lm);
        qv.FreeTensor(lv);
        qg.FreeTensor(lg);

        Muls(fm, fm, b1, calc_len);
        Axpy(fm, fg, one_m_b1, calc_len);

        Muls(fv, fv, b2, calc_len);
        Mul(tmp1, fg, fg, calc_len);
        Axpy(fv, tmp1, one_m_b2, calc_len);

        Sqrt(tmp1, fv, calc_len);
        Adds(fg, tmp1, eps_scaled, calc_len);
        Div(tmp1, fm, fg, calc_len);
        Muls(fp, fp, wd_scale, calc_len);
        Axpy(fp, tmp1, neg_step_size, calc_len);

        LocalTensor<JT_ADAMW_T> op = qop.AllocTensor<JT_ADAMW_T>();
        LocalTensor<JT_ADAMW_T> om = qom.AllocTensor<JT_ADAMW_T>();
        LocalTensor<JT_ADAMW_T> ov = qov.AllocTensor<JT_ADAMW_T>();
        Cast(op, fp, RoundMode::CAST_RINT, calc_len);
        Cast(om, fm, RoundMode::CAST_RINT, calc_len);
        Cast(ov, fv, RoundMode::CAST_RINT, calc_len);
#else
        LocalTensor<float> op = qop.AllocTensor<float>();
        LocalTensor<float> om = qom.AllocTensor<float>();
        LocalTensor<float> ov = qov.AllocTensor<float>();

        Muls(om, lm, b1, calc_len);
        Axpy(om, lg, one_m_b1, calc_len);

        Muls(ov, lv, b2, calc_len);
        Mul(tmp1, lg, lg, calc_len);
        Axpy(ov, tmp1, one_m_b2, calc_len);

        Sqrt(tmp1, ov, calc_len);
        Adds(tmp2, tmp1, eps_scaled, calc_len);
        Div(tmp1, om, tmp2, calc_len);
        Muls(op, lp, wd_scale, calc_len);
        Axpy(op, tmp1, neg_step_size, calc_len);

        qp.FreeTensor(lp);
        qm.FreeTensor(lm);
        qv.FreeTensor(lv);
        qg.FreeTensor(lg);
#endif

        qop.EnQue(op);
        qom.EnQue(om);
        qov.EnQue(ov);

        op = qop.DeQue<JT_ADAMW_T>();
        om = qom.DeQue<JT_ADAMW_T>();
        ov = qov.DeQue<JT_ADAMW_T>();

        if ((cur_len & JT_ADAMW_ALIGN_MASK) == 0u) {
            DataCopy(gpo, op, cur_len);
            DataCopy(gmo, om, cur_len);
            DataCopy(gvo, ov, cur_len);
        } else {
            DataCopyExtParams ep{1, cur_len * JT_ADAMW_ELEM_BYTES, 0, 0, 0};
            DataCopyPad(gpo, op, ep);
            DataCopyPad(gmo, om, ep);
            DataCopyPad(gvo, ov, ep);
        }
        qop.FreeTensor(op);
        qom.FreeTensor(om);
        qov.FreeTensor(ov);
    }
}

extern "C" void JT_ADAMW_LAUNCH_NAME(
    void* descs_ptr, uint32_t num_tensors, uint64_t total_tiles,
    const void* step_ptr, uint32_t step_num,
    float wd_scale, float b1, float one_m_b1, float b2, float one_m_b2,
    float eps_scaled, float neg_step_size,
    float lr_f, float wd_f, float eps_f,
    uint32_t bd, void* stream)
{
    JT_ADAMW_KERNEL_NAME<<<bd, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)descs_ptr, num_tensors, total_tiles, (GM_ADDR)step_ptr, step_num,
        wd_scale, b1, one_m_b1, b2, one_m_b2, eps_scaled, neg_step_size,
        lr_f, wd_f, eps_f);
}
)ASCENDC";
            return std::string(prefix) + kBody;
        }

        LaunchAscendCAdamWFn get_ascendc_adamw_launcher(int dtype_id)
        {
            if (!ascendc_adamw_enabled())
                return nullptr;
            if (dtype_id == 0)
            {
                static LaunchAscendCAdamWFn cached = []() {
                    const std::string src = ascendc_adamw_source(0);
                    return reinterpret_cast<LaunchAscendCAdamWFn>(
                        acl_compile_ascendc_kernel(
                            "acl_asc_fused_adamw_f32_v6",
                            src.c_str(),
                            "jt_fused_adamw_f32_v2_launch"));
                }();
                return cached;
            }
            if (dtype_id == 2)
            {
                static LaunchAscendCAdamWFn cached = []() {
                    const std::string src = ascendc_adamw_source(2);
                    return reinterpret_cast<LaunchAscendCAdamWFn>(
                        acl_compile_ascendc_kernel(
                            "acl_asc_fused_adamw_bf16_v5",
                            src.c_str(),
                            "jt_fused_adamw_bf16_v1_launch"));
                }();
                return cached;
            }
            if (dtype_id == 1)
            {
                static LaunchAscendCAdamWFn cached = []() {
                    const std::string src = ascendc_adamw_source(1);
                    return reinterpret_cast<LaunchAscendCAdamWFn>(
                        acl_compile_ascendc_kernel(
                            "acl_asc_fused_adamw_fp16_v5",
                            src.c_str(),
                            "jt_fused_adamw_fp16_v1_launch"));
                }();
                return cached;
            }
            return nullptr;
        }

        struct AclEagerAdamWPool
        {
            std::mutex mu;
            std::unordered_map<int, AclEagerAdamWDeviceState> per_dev;

            AclEagerAdamWDeviceState *get_or_init_locked(int dev)
            {
                auto &st = per_dev[dev];
                if (!st.host_steps)
                {
                    void *h = nullptr;
                    if (aclrtMallocHost(&h, AclEagerAdamWDeviceState::kStepSlots * sizeof(float)) != ACL_SUCCESS || !h)
                        return nullptr;
                    st.host_steps = static_cast<float *>(h);
                }
                if (!st.dev_steps)
                {
                    void *d = nullptr;
                    if (aclrtMalloc(&d, AclEagerAdamWDeviceState::kStepSlots * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d)
                        return nullptr;
                    st.dev_steps = static_cast<float *>(d);
                }
                return &st;
            }

            void clear_on_shutdown() noexcept
            {
                std::lock_guard<std::mutex> lk(mu);
                if (per_dev.empty()) return;
                int32_t prev_dev = -1;
                const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
                int32_t cur_dev = prev_dev;
                for (auto &kv : per_dev)
                {
                    if (cur_dev != kv.first && aclrtSetDevice(kv.first) == ACL_SUCCESS)
                        cur_dev = kv.first;
                    bool drained = true;
                    for (auto &slot : kv.second.step_uploads) drained &= slot.release();
                    for (auto &slot : kv.second.coeff_uploads) drained &= slot.release();
                    // Do not free memory potentially still referenced by a failed DMA.
                    if (!drained) continue;
                    if (kv.second.workspace) aclrtFree(kv.second.workspace);
                    if (kv.second.clip_scratch) aclrtFree(kv.second.clip_scratch);
                    if (kv.second.clip_dev_one) aclrtFree(kv.second.clip_dev_one);
                    if (kv.second.clip_host_one) aclrtFreeHost(kv.second.clip_host_one);
                    if (kv.second.foreach_tmp) aclrtFree(kv.second.foreach_tmp);
                    if (kv.second.foreach_dev_coeff) aclrtFree(kv.second.foreach_dev_coeff);
                    if (kv.second.foreach_host_coeff) aclrtFreeHost(kv.second.foreach_host_coeff);
                    for (auto &gd : kv.second.graph_descs) {
                        if (gd.dev) aclrtFree(gd.dev);
                        if (gd.host) aclrtFreeHost(gd.host);
                    }
                    kv.second.graph_descs.clear();
                    if (!kv.second.desc_poisoned)
                    {
                        if (kv.second.dev_descs) aclrtFree(kv.second.dev_descs);
                        for (size_t s = 0; s < AclEagerAdamWDeviceState::kDescSlots; ++s)
                        {
                            if (kv.second.desc_events[s])
                            {
                                destroy_adamw_event(kv.second.desc_events[s]);
                                kv.second.desc_events[s] = nullptr;
                                kv.second.desc_event_recorded[s] = false;
                            }
                            if (kv.second.host_descs[s]) aclrtFreeHost(kv.second.host_descs[s]);
                        }
                    }
                    if (kv.second.dev_steps) aclrtFree(kv.second.dev_steps);
                    if (kv.second.host_steps) aclrtFreeHost(kv.second.host_steps);
                }
                per_dev.clear();
                if (have_prev && cur_dev != prev_dev)
                    aclrtSetDevice(prev_dev);
            }
        };

        std::atomic<bool> g_eager_adamw_pool_created{false};

        AclEagerAdamWPool &eager_adamw_pool()
        {
            static AclEagerAdamWPool *pool = []() {
                auto *p = new AclEagerAdamWPool();
                g_eager_adamw_pool_created.store(true, std::memory_order_release);
                return p;
            }();
            return *pool;
        }
        bool launch_ascendc_adamw_locked(
            AclEagerAdamWDeviceState *st,
            aclrtStream stream,
            int dtype_id,
            const std::vector<AscendCAdamWDesc> &descs,
            uint64_t total_tiles,
            const void *dev_step_ptr,
            uint32_t step_num,
            float step_f32,
            double lr,
            double beta1,
            double beta2,
            double weight_decay,
            double eps)
        {
            if (descs.empty())
                return true;
            LaunchAscendCAdamWFn launcher = get_ascendc_adamw_launcher(dtype_id);
            if (!launcher)
                return false;
            const size_t bytes = descs.size() * sizeof(AscendCAdamWDesc);
            void *dev_buf = nullptr;
            if (graph_capture_active() || acl_graph_capture_active())
            {
                // Recorded aclmdlRI graphs re-execute the exact addresses seen
                // during capture; allocate dedicated host+device descriptor
                // memory kept alive until all recorded graphs are released.
                void *h = nullptr;
                void *d = nullptr;
                if (aclrtMallocHost(&h, bytes) != ACL_SUCCESS || !h)
                    return false;
                if (aclrtMalloc(&d, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d)
                {
                    aclrtFreeHost(h);
                    return false;
                }
                std::memcpy(h, descs.data(), bytes);
                if (aclrtMemcpyAsync(d, bytes, h, bytes,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS)
                {
                    aclrtFree(d);
                    aclrtFreeHost(h);
                    return false;
                }
                st->graph_descs.push_back({h, d});
                dev_buf = d;
            }
            else
            {
                if (st->desc_poisoned)
                {
                    LOGe << "ACL fused AdamW descriptor ring is poisoned on this device after a prior sync failure; refusing reuse";
                    LOGf << "ACL fused AdamW descriptor ring is poisoned after a prior stream synchronization failure";
                }
                auto quarantine_desc_buffers = [&](size_t slot_idx) {
                    st->desc_poisoned = true;
                    if (st->host_descs[slot_idx])
                    {
                        st->quarantined_host_descs.push_back(st->host_descs[slot_idx]);
                        st->host_descs[slot_idx] = nullptr;
                        st->host_descs_cap[slot_idx] = 0;
                    }
                    if (st->dev_descs)
                    {
                        st->quarantined_dev_descs.push_back(st->dev_descs);
                        st->dev_descs = nullptr;
                        st->dev_descs_cap = 0;
                    }
                };
                const size_t dslot = st->desc_slot++ & (AclEagerAdamWDeviceState::kDescSlots - 1u);
                if (!st->desc_events[dslot])
                {
                    if (aclrtCreateEventExWithFlag(&st->desc_events[dslot], ACL_EVENT_SYNC) != ACL_SUCCESS
                        || !st->desc_events[dslot])
                        return false;
                }
                if (st->desc_event_recorded[dslot])
                {
                    // Wait for the previous async H2D copy reading host_descs[dslot]
                    // to finish before overwriting or reallocating this host slot.
                    aclError ev_err = aclrtSynchronizeEvent(st->desc_events[dslot]);
                    if (ev_err != ACL_SUCCESS)
                    {
                        quarantine_desc_buffers(dslot);
                        LOGe << "ACL fused AdamW host descriptor event sync failed (retcode="
                             << ev_err << "); quarantined descriptor buffers and poisoned device ring";
                        LOGf << "ACL fused AdamW host descriptor event sync failed (retcode="
                             << ev_err << ")";
                    }
                    st->desc_event_recorded[dslot] = false;
                }
                if (bytes > st->host_descs_cap[dslot])
                {
                    if (st->host_descs[dslot])
                    {
                        aclrtFreeHost(st->host_descs[dslot]);
                        st->host_descs[dslot] = nullptr;
                        st->host_descs_cap[dslot] = 0;
                    }
                    void *h = nullptr;
                    if (aclrtMallocHost(&h, bytes) != ACL_SUCCESS || !h)
                        return false;
                    st->host_descs[dslot] = h;
                    st->host_descs_cap[dslot] = bytes;
                }
                if (bytes > st->dev_descs_cap)
                {
                    if (st->dev_descs)
                    {
                        aclError sync_err = aclrtSynchronizeStream(stream);
                        if (sync_err != ACL_SUCCESS)
                        {
                            st->desc_poisoned = true;
                            st->quarantined_dev_descs.push_back(st->dev_descs);
                            st->dev_descs = nullptr;
                            st->dev_descs_cap = 0;
                            LOGe << "ACL fused AdamW stream sync failed before dev_descs growth (retcode="
                                 << sync_err << "); quarantined dev_descs and poisoned device ring";
                            LOGf << "ACL fused AdamW stream sync failed before dev_descs growth (retcode="
                                 << sync_err << ")";
                        }
                        aclrtFree(st->dev_descs);
                        st->dev_descs = nullptr;
                        st->dev_descs_cap = 0;
                    }
                    void *d = nullptr;
                    if (aclrtMalloc(&d, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d)
                        return false;
                    st->dev_descs = d;
                    st->dev_descs_cap = bytes;
                }
                std::memcpy(st->host_descs[dslot], descs.data(), bytes);
                if (aclrtMemcpyAsync(st->dev_descs, bytes, st->host_descs[dslot], bytes,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS)
                    return false;
                aclError rec_err = aclrtRecordEvent(st->desc_events[dslot], stream);
                if (rec_err == ACL_SUCCESS)
                {
                    st->desc_event_recorded[dslot] = true;
                }
                else
                {
                    // Fallback to stream sync if event recording failed so the host
                    // slot is guaranteed not to be reused while H2D DMA is in flight.
                    aclError sync_err = aclrtSynchronizeStream(stream);
                    if (sync_err != ACL_SUCCESS)
                    {
                        quarantine_desc_buffers(dslot);
                        LOGe << "ACL fused AdamW aclrtRecordEvent failed (retcode=" << rec_err
                             << ") and fallback aclrtSynchronizeStream failed (retcode=" << sync_err
                             << "); quarantined descriptor buffers and poisoned device ring";
                        LOGf << "ACL fused AdamW descriptor fallback stream sync failed (record="
                             << rec_err << ", sync=" << sync_err << ")";
                    }
                }
                dev_buf = st->dev_descs;
            }
            const float wd_scale = static_cast<float>(1.0 - lr * weight_decay);
            const float b1 = static_cast<float>(beta1);
            const float one_m_b1 = static_cast<float>(1.0 - beta1);
            const float b2 = static_cast<float>(beta2);
            const float one_m_b2 = static_cast<float>(1.0 - beta2);
            float eps_scaled = 0.0f;
            float neg_step_size = 0.0f;
            if (dev_step_ptr == nullptr || step_num == 0u)
            {
                const double step_1 = static_cast<double>(step_f32) + 1.0;
                const double bc1 = 1.0 - std::pow(beta1, step_1);
                const double bc2 = 1.0 - std::pow(beta2, step_1);
                const double sqrt_bc2 = std::sqrt(bc2);
                eps_scaled = static_cast<float>(eps * sqrt_bc2);
                neg_step_size = static_cast<float>(-lr * sqrt_bc2 / bc1);
            }
            uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
            if (cores < 1u) cores = 1u;
            uint32_t bd = (total_tiles < static_cast<uint64_t>(cores))
                ? static_cast<uint32_t>(total_tiles) : cores;
            launcher(
                dev_buf, static_cast<uint32_t>(descs.size()), total_tiles,
                dev_step_ptr, step_num,
                wd_scale, b1, one_m_b1, b2, one_m_b2, eps_scaled, neg_step_size,
                static_cast<float>(lr), static_cast<float>(weight_decay), static_cast<float>(eps),
                bd, stream);
            return true;
        }

    } // namespace

    void acl_eager_adamw_clear() noexcept
    {
        if (!g_eager_adamw_pool_created.load(std::memory_order_acquire))
            return;
        eager_adamw_pool().clear_on_shutdown();
    }

    void acl_adamw_descs_release_retired() noexcept
    {
        if (!g_eager_adamw_pool_created.load(std::memory_order_acquire))
            return;
        auto &pool = eager_adamw_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.per_dev.empty()) return;
        int32_t prev_dev = -1;
        const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
        int32_t cur_dev = prev_dev;
        for (auto &kv : pool.per_dev)
        {
            if (kv.second.graph_descs.empty()) continue;
            if (cur_dev != kv.first && aclrtSetDevice(kv.first) == ACL_SUCCESS)
                cur_dev = kv.first;
            for (auto &gd : kv.second.graph_descs)
            {
                if (gd.dev) aclrtFree(gd.dev);
                if (gd.host) aclrtFreeHost(gd.host);
            }
            kv.second.graph_descs.clear();
        }
        if (have_prev && cur_dev != prev_dev)
            aclrtSetDevice(prev_dev);
    }

    int64 acl_adamw_graph_desc_count() noexcept
    {
        if (!g_eager_adamw_pool_created.load(std::memory_order_acquire))
            return 0;
        auto &pool = eager_adamw_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        int64 total = 0;
        for (const auto &kv : pool.per_dev)
            total += static_cast<int64>(kv.second.graph_descs.size());
        return total;
    }

    bool acl_try_fused_adamw_op(Op* op)
    {
        if (!ascendc_adamw_enabled() || !acl_backend_is_alive())
            return false;
        auto* _op = static_cast<FusedAdamwOp*>(op);
        const int64_t count = static_cast<int64_t>(_op->parameters.size());
        if (count <= 0)
            return false;
        Var* step = _op->step;
        if (!step || step->dtype() != ns_float32 || !(step->num == 1 || step->num == 2 || step->num == 3 || step->num == 7) || !step->mem_ptr)
            return false;
        const NanoString dt0 = _op->parameters[0]->dtype();
        int dtype_id = -1;
        if (dt0 == ns_float32) dtype_id = 0;
        else if (dt0 == ns_float16) dtype_id = 1;
        else if (dt0 == ns_bfloat16) dtype_id = 2;
        else return false;

        std::vector<AscendCAdamWDesc> descs;
        descs.reserve(static_cast<size_t>(count));
        std::unordered_set<uint64_t> out_ptrs;
        out_ptrs.reserve(static_cast<size_t>(count) * 3u);
        uint64_t total_tiles = 0;
        const uint64_t step_addr = reinterpret_cast<uint64_t>(step->mem_ptr);

        for (int64_t i = 0; i < count; ++i)
        {
            Var* pi = _op->parameters[i];
            Var* mi = _op->moments[i];
            Var* vi = _op->variances[i];
            Var* gi = _op->gradients[i];
            Var* po = _op->new_parameters[i];
            Var* mo = _op->new_moments[i];
            Var* vo = _op->new_variances[i];
            if (!pi || !mi || !vi || !gi || !po || !mo || !vo
                || pi->dtype() != dt0 || mi->dtype() != dt0 || vi->dtype() != dt0
                || gi->dtype() != dt0 || po->dtype() != dt0 || mo->dtype() != dt0
                || vo->dtype() != dt0
                || pi->num != po->num || mi->num != mo->num || vi->num != vo->num
                || pi->num != mi->num || pi->num != vi->num || pi->num != gi->num
                || !pi->is_contiguous() || !mi->is_contiguous() || !vi->is_contiguous()
                || !gi->is_contiguous() || !po->is_contiguous() || !mo->is_contiguous()
                || !vo->is_contiguous())
                return false;
            if (pi->num <= 0) continue;
            const uint64_t pia = reinterpret_cast<uint64_t>(pi->mem_ptr);
            const uint64_t mia = reinterpret_cast<uint64_t>(mi->mem_ptr);
            const uint64_t via = reinterpret_cast<uint64_t>(vi->mem_ptr);
            const uint64_t gia = reinterpret_cast<uint64_t>(gi->mem_ptr);
            const uint64_t poa = reinterpret_cast<uint64_t>(po->mem_ptr);
            const uint64_t moa = reinterpret_cast<uint64_t>(mo->mem_ptr);
            const uint64_t voa = reinterpret_cast<uint64_t>(vo->mem_ptr);
            if (!pia || !mia || !via || !gia || !poa || !moa || !voa
                || ((pia | mia | via | gia | poa | moa | voa) & 31ull) != 0ull)
                return false;
            if (!out_ptrs.insert(poa).second || !out_ptrs.insert(moa).second
                || !out_ptrs.insert(voa).second)
                return false;
            const uint64_t n = static_cast<uint64_t>(pi->num);
            const uint64_t ntiles = (n + kAscendCAdamWTile - 1ull) / kAscendCAdamWTile;
            AscendCAdamWDesc d;
            d.p_in_addr = pia;
            d.m_in_addr = mia;
            d.v_in_addr = via;
            d.g_addr = gia;
            d.p_out_addr = poa;
            d.m_out_addr = moa;
            d.v_out_addr = voa;
            d.numel = n;
            d.tile_start = total_tiles;
            descs.push_back(d);
            total_tiles += ntiles;
        }
        if (out_ptrs.count(step_addr))
            return false;
        for (const auto& d : descs)
        {
            if ((out_ptrs.count(d.p_in_addr) && d.p_in_addr != d.p_out_addr)
                || (out_ptrs.count(d.m_in_addr) && d.m_in_addr != d.m_out_addr)
                || (out_ptrs.count(d.v_in_addr) && d.v_in_addr != d.v_out_addr)
                || out_ptrs.count(d.g_addr))
                return false;
        }
        const int dev = acl_runtime_current_device();
        aclrtStream stream = acl_current_stream();
        if (!stream) return false;
        auto& pool = eager_adamw_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto* st = pool.get_or_init_locked(dev);
        if (!st) return false;
        if (!launch_ascendc_adamw_locked(
                st, stream, dtype_id, descs, total_tiles,
                step->mem_ptr, static_cast<uint32_t>(step->num), 0.0f,
                _op->lr, _op->beta1, _op->beta2,
                _op->weight_decay, _op->eps))
            return false;
        acl_ascendc_maybe_sync();
        return true;
    }

    void AdamWListOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        bool ascendc_handled = false;
        auto attr = dynamic_cast<AdamWAttr *>(op_attr.get());
        CHECK(attr != nullptr);
        int64_t count = attr->tensorCount;
        CHECK(count > 0);
        CHECK(inputTensors.size() == count * 4 + 1);
        CHECK(outputTensors.size() == count * 3);

        auto *step = in_[count * 4];
        // Fast multi-tensor single-launch AscendC path for f32 / bf16 / fp16
        // (supports both in-place and out-of-place with zero D2D copies).
        if (ascendc_adamw_enabled() && step && step->dtype() == ns_float32
            && (step->num == 1 || step->num == 2 || step->num == 3 || step->num == 7)
            && step->mem_ptr)
        {
            const NanoString dt0 = in_[0]->dtype();
            int dtype_id = -1;
            if (dt0 == ns_float32) dtype_id = 0;
            else if (dt0 == ns_float16) dtype_id = 1;
            else if (dt0 == ns_bfloat16) dtype_id = 2;
            if (dtype_id >= 0)
            {
                std::vector<AscendCAdamWDesc> descs;
                descs.reserve(static_cast<size_t>(count));
                std::unordered_set<uint64_t> out_ptrs;
                out_ptrs.reserve(static_cast<size_t>(count) * 3u);
                uint64_t total_tiles = 0;
                bool all_eligible = true;
                const uint64_t step_addr = reinterpret_cast<uint64_t>(step->mem_ptr);

                for (int64_t i = 0; i < count; ++i)
                {
                    Var *pi = in_[i];
                    Var *mi = in_[count + i];
                    Var *vi = in_[count * 2 + i];
                    Var *gi = in_[count * 3 + i];
                    Var *po = out_[i];
                    Var *mo = out_[count + i];
                    Var *vo = out_[count * 2 + i];
                    if (pi->dtype() != dt0 || mi->dtype() != dt0 || vi->dtype() != dt0
                        || gi->dtype() != dt0 || po->dtype() != dt0 || mo->dtype() != dt0
                        || vo->dtype() != dt0
                        || pi->num != po->num || mi->num != mo->num || vi->num != vo->num
                        || pi->num != mi->num || pi->num != vi->num || pi->num != gi->num
                        || !pi->is_contiguous() || !mi->is_contiguous() || !vi->is_contiguous()
                        || !gi->is_contiguous() || !po->is_contiguous() || !mo->is_contiguous()
                        || !vo->is_contiguous())
                    {
                        all_eligible = false;
                        break;
                    }
                    if (pi->num <= 0) continue;
                    const uint64_t pia = reinterpret_cast<uint64_t>(pi->mem_ptr);
                    const uint64_t mia = reinterpret_cast<uint64_t>(mi->mem_ptr);
                    const uint64_t via = reinterpret_cast<uint64_t>(vi->mem_ptr);
                    const uint64_t gia = reinterpret_cast<uint64_t>(gi->mem_ptr);
                    const uint64_t poa = reinterpret_cast<uint64_t>(po->mem_ptr);
                    const uint64_t moa = reinterpret_cast<uint64_t>(mo->mem_ptr);
                    const uint64_t voa = reinterpret_cast<uint64_t>(vo->mem_ptr);
                    if (!pia || !mia || !via || !gia || !poa || !moa || !voa
                        || ((pia | mia | via | gia | poa | moa | voa) & 31ull) != 0ull)
                    {
                        all_eligible = false;
                        break;
                    }
                    if (!out_ptrs.insert(poa).second || !out_ptrs.insert(moa).second
                        || !out_ptrs.insert(voa).second)
                    {
                        all_eligible = false;
                        break;
                    }
                    const uint64_t n = static_cast<uint64_t>(pi->num);
                    const uint64_t ntiles = (n + kAscendCAdamWTile - 1ull) / kAscendCAdamWTile;
                    AscendCAdamWDesc d;
                    d.p_in_addr = pia;
                    d.m_in_addr = mia;
                    d.v_in_addr = via;
                    d.g_addr = gia;
                    d.p_out_addr = poa;
                    d.m_out_addr = moa;
                    d.v_out_addr = voa;
                    d.numel = n;
                    d.tile_start = total_tiles;
                    descs.push_back(d);
                    total_tiles += ntiles;
                }
                if (all_eligible && out_ptrs.count(step_addr))
                    all_eligible = false;
                if (all_eligible)
                {
                    for (const auto &d : descs)
                    {
                        if ((out_ptrs.count(d.p_in_addr) && d.p_in_addr != d.p_out_addr)
                            || (out_ptrs.count(d.m_in_addr) && d.m_in_addr != d.m_out_addr)
                            || (out_ptrs.count(d.v_in_addr) && d.v_in_addr != d.v_out_addr)
                            || out_ptrs.count(d.g_addr))
                        {
                            all_eligible = false;
                            break;
                        }
                    }
                }
                if (all_eligible)
                {
                    const int dev = acl_runtime_current_device();
                    auto &pool = eager_adamw_pool();
                    std::lock_guard<std::mutex> lk(pool.mu);
                    if (auto *st = pool.get_or_init_locked(dev))
                    {
                        ascendc_handled = launch_ascendc_adamw_locked(
                            st, aclstream, dtype_id, descs, total_tiles,
                            step->mem_ptr, static_cast<uint32_t>(step->num), 0.0f,
                            attr->lr, attr->beta1, attr->beta2,
                            attr->weightDecay, attr->eps);
                    }
                }
            }
        }

        if (!ascendc_handled)
        {
            double eff_lr = attr->lr;
            double eff_b1 = attr->beta1;
            double eff_b2 = attr->beta2;
            double eff_wd = attr->weightDecay;
            double eff_eps = attr->eps;
            bool skip_step = false;
            void *step_ptr = step->mem_ptr;
            aclDataType step_acl_dt = get_dtype(step->dtype());

            if (step->num > 1)
            {
                // Live capture header: [step_1based, lr, (found_inf, beta1, beta2, wd, eps)].
                CHECK(step->dtype() == ns_float32
                      && (step->num == 2 || step->num == 3 || step->num == 7)
                      && step->mem_ptr != nullptr)
                    << "fused AdamW live header must be float32 with 2, 3, or 7 elements";
                if (graph_capture_active() || acl_graph_capture_active())
                {
                    graph_capture_refuse(
                        "ACL fused AdamW live-header fallback to aclnnApplyAdamWV2 "
                        "is unsupported during graph capture",
                        false);
                    throw std::runtime_error(
                        "ACL fused AdamW live-header fallback to aclnnApplyAdamWV2 "
                        "is unsupported during graph capture");
                }
                ret = aclrtSynchronizeStream(aclstream);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "fused AdamW live-header stream sync failed: " +
                        acl_error_to_string(ret));
                float hdr[7] = {};
                const size_t hdr_bytes = static_cast<size_t>(step->num) * sizeof(float);
                ret = aclrtMemcpy(
                    hdr, hdr_bytes, step->mem_ptr, hdr_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "fused AdamW live-header D2H read failed: " +
                        acl_error_to_string(ret));
                if (step->num >= 3 && hdr[2] != 0.0f)
                {
                    skip_step = true;
                }
                else
                {
                    int32_t step_n = static_cast<int32_t>(hdr[0] + 0.5f);
                    if (step_n < 1) step_n = 1;
                    const float step_0based = static_cast<float>(step_n - 1);
                    eff_lr = static_cast<double>(hdr[1]);
                    if (step->num >= 7)
                    {
                        eff_b1 = static_cast<double>(hdr[3]);
                        eff_b2 = static_cast<double>(hdr[4]);
                        eff_wd = static_cast<double>(hdr[5]);
                        eff_eps = static_cast<double>(hdr[6]);
                    }
                    const int dev = acl_runtime_current_device();
                    auto &pool = eager_adamw_pool();
                    std::lock_guard<std::mutex> lk(pool.mu);
                    auto *st = pool.get_or_init_locked(dev);
                    CHECK(st != nullptr)
                        << "fused AdamW fallback failed to initialize device step slot";
                    const size_t slot = st->next_slot++ & (AclEagerAdamWDeviceState::kStepSlots - 1u);
                    if (!st->step_uploads[slot].upload(st->dev_steps + slot, st->host_steps + slot,
                                                       &step_0based, 1, aclstream))
                        throw std::runtime_error("fused AdamW live-header step H2D copy failed");
                    step_ptr = st->dev_steps + slot;
                    step_acl_dt = ACL_FLOAT;
                }
            }

            if (skip_step)
            {
                for (int64_t index = 0; index < count; ++index)
                {
                    for (int64_t tensor = 0; tensor < 3; ++tensor)
                    {
                        int64_t position = tensor * count + index;
                        CHECK(in_[position]->size == out_[position]->size);
                        if (in_[position]->mem_ptr == out_[position]->mem_ptr)
                            continue;
                        ret = aclrtMemcpyAsync(
                            out_[position]->mem_ptr, out_[position]->size,
                            in_[position]->mem_ptr, in_[position]->size,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                        if (ret != ACL_SUCCESS)
                            throw std::runtime_error(
                                "fused AdamW skip D2D copy failed: " +
                                acl_error_to_string(ret));
                    }
                }
            }
            else
            {
                // CANN's AdamW tiling requires a one-element vector. Native scalar
                // Vars have rank zero, even though they contain the same single value.
                int64_t one = 1;
                std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> stepTensor(
                    aclCreateTensor(&one, 1, step_acl_dt, &one, 0,
                        ACL_FORMAT_ND, &one, 1, step_ptr), aclDestroyTensor);
                CHECK(stepTensor != nullptr);

                for (int64_t index = 0; index < count; ++index)
                {
                    for (int64_t tensor = 0; tensor < 3; ++tensor)
                    {
                        int64_t position = tensor * count + index;
                        CHECK(in_[position]->size == out_[position]->size);
                        if (in_[position]->mem_ptr == out_[position]->mem_ptr)
                            continue;
                        ret = aclrtMemcpyAsync(
                            out_[position]->mem_ptr, out_[position]->size,
                            in_[position]->mem_ptr, in_[position]->size,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                        if (ret != ACL_SUCCESS)
                            throw std::runtime_error(
                                "fused AdamW D2D copy failed: " +
                                acl_error_to_string(ret));
                    }

                    ret = aclnnApplyAdamWV2GetWorkspaceSize(
                        outputTensors[index], outputTensors[count + index],
                        outputTensors[count * 2 + index], nullptr,
                        inputTensors[count * 3 + index], stepTensor.get(),
                        eff_lr, eff_b1, eff_b2, eff_wd,
                        eff_eps, false, false, &workspaceSize, &executor);
                    launch(ret, aclnnApplyAdamWV2, false);
                }
            }
        }
        syncRun();
    }

    bool acl_fast_fused_adamw(
        void *const *p_ptrs,
        void *const *m_ptrs,
        void *const *v_ptrs,
        const void *const *g_ptrs,
        const int64_t *numels,
        int count,
        int dtype_id,
        float step_f32,
        double lr,
        double beta1,
        double beta2,
        double weight_decay,
        double eps)
    {
        if (count <= 0 || !acl_backend_is_alive())
            return false;
        aclDataType acl_dt = ACL_FLOAT;
        if (dtype_id == 0) acl_dt = ACL_FLOAT;
        else if (dtype_id == 1) acl_dt = ACL_FLOAT16;
        else if (dtype_id == 2) acl_dt = ACL_BF16;
        else return false;

        const int dev = acl_runtime_current_device();
        aclrtStream stream = acl_current_stream();
        if (!stream) return false;

        auto &pool = eager_adamw_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto *st = pool.get_or_init_locked(dev);
        if (!st) return false;

        if (dtype_id == 0 || dtype_id == 1 || dtype_id == 2)
        {
            if (ascendc_adamw_enabled())
            {
                std::vector<AscendCAdamWDesc> descs;
                descs.reserve(static_cast<size_t>(count));
                uint64_t total_tiles = 0;
                bool all_eligible = true;
                for (int i = 0; i < count; ++i)
                {
                    if (numels[i] <= 0) continue;
                    const uint64_t pa = reinterpret_cast<uint64_t>(p_ptrs[i]);
                    const uint64_t ma = reinterpret_cast<uint64_t>(m_ptrs[i]);
                    const uint64_t va = reinterpret_cast<uint64_t>(v_ptrs[i]);
                    const uint64_t ga = reinterpret_cast<uint64_t>(g_ptrs[i]);
                    if (((pa | ma | va | ga) & 31ull) != 0ull
                        || pa == ma || pa == va || ma == va)
                    {
                        all_eligible = false;
                        break;
                    }
                    const uint64_t n = static_cast<uint64_t>(numels[i]);
                    const uint64_t ntiles = (n + kAscendCAdamWTile - 1ull) / kAscendCAdamWTile;
                    AscendCAdamWDesc d;
                    d.p_in_addr = pa;
                    d.m_in_addr = ma;
                    d.v_in_addr = va;
                    d.g_addr = ga;
                    d.p_out_addr = pa;
                    d.m_out_addr = ma;
                    d.v_out_addr = va;
                    d.numel = n;
                    d.tile_start = total_tiles;
                    descs.push_back(d);
                    total_tiles += ntiles;
                }
                if (all_eligible && descs.empty())
                    return true;
                if (all_eligible && launch_ascendc_adamw_locked(
                        st, stream, dtype_id, descs, total_tiles,
                        nullptr, 0u, step_f32, lr, beta1, beta2, weight_decay, eps))
                {
                    return true;
                }
            }
        }

        const float lr_f = static_cast<float>(lr);
        const float b1_f = static_cast<float>(beta1);
        const float b2_f = static_cast<float>(beta2);
        const float wd_f = static_cast<float>(weight_decay);
        const float eps_f = static_cast<float>(eps);

        constexpr int64_t kForeachMaxNumel = 262144;
        constexpr size_t kForeachMinCount = 16;
        constexpr size_t kForeachChunkLimit = 256;

        std::vector<int> small_f32;
        std::vector<int> single_idx;
        if (dtype_id == 0 && count >= static_cast<int>(kForeachMinCount))
        {
            small_f32.reserve(static_cast<size_t>(count));
            single_idx.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i)
            {
                if (numels[i] <= 0) continue;
                if (numels[i] <= kForeachMaxNumel)
                    small_f32.push_back(i);
                else
                    single_idx.push_back(i);
            }
            if (small_f32.size() < kForeachMinCount)
            {
                single_idx.insert(single_idx.end(), small_f32.begin(), small_f32.end());
                small_f32.clear();
            }
        }
        else
        {
            single_idx.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i)
                if (numels[i] > 0) single_idx.push_back(i);
        }

        // Only ApplyAdamWV2 reads a device step. Prepare it before any
        // foreach mutation so an allocation/upload failure is safe to retry.
        std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> stepTensor(nullptr, aclDestroyTensor);
        if (!single_idx.empty())
        {
            const size_t slot = st->next_slot++ & (AclEagerAdamWDeviceState::kStepSlots - 1u);
            if (!st->step_uploads[slot].upload(st->dev_steps + slot, st->host_steps + slot,
                                               &step_f32, 1, stream))
                return false;

            int64_t one = 1;
            stepTensor.reset(
                aclCreateTensor(&one, 1, ACL_FLOAT, &one, 0,
                                ACL_FORMAT_ND, &one, 1, st->dev_steps + slot));
            if (!stepTensor) return false;
        }

        auto ensure_adamw_ws = [&](uint64_t ws_size) -> bool {
            if (ws_size <= st->workspace_cap) return true;
            if (st->workspace)
            {
                if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || aclrtFree(st->workspace) != ACL_SUCCESS)
                    return false;
                st->workspace = nullptr;
                st->workspace_cap = 0;
            }
            void *ws = nullptr;
            if (aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !ws)
                return false;
            st->workspace = ws;
            st->workspace_cap = ws_size;
            return true;
        };

        if (!small_f32.empty())
        {
            if (!st->foreach_host_coeff)
            {
                void *h = nullptr;
                if (aclrtMallocHost(&h, AclEagerAdamWDeviceState::kForeachCoeffSlots *
                                        AclEagerAdamWDeviceState::kForeachCoeffStride * sizeof(float)) != ACL_SUCCESS || !h)
                    return false;
                st->foreach_host_coeff = static_cast<float *>(h);
            }
            if (!st->foreach_dev_coeff)
            {
                void *d = nullptr;
                if (aclrtMalloc(&d, AclEagerAdamWDeviceState::kForeachCoeffSlots *
                                    AclEagerAdamWDeviceState::kForeachCoeffStride * sizeof(float),
                                ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d)
                    return false;
                st->foreach_dev_coeff = static_cast<float *>(d);
            }

            size_t max_chunk_bytes = 0;
            for (size_t off = 0; off < small_f32.size(); off += kForeachChunkLimit)
            {
                size_t chunk_bytes = 0;
                const size_t end = std::min(off + kForeachChunkLimit, small_f32.size());
                for (size_t j = off; j < end; ++j)
                    chunk_bytes += ((static_cast<size_t>(numels[small_f32[j]]) * sizeof(float) + 63u) & ~size_t(63u));
                if (chunk_bytes > max_chunk_bytes) max_chunk_bytes = chunk_bytes;
            }
            if (max_chunk_bytes > st->foreach_tmp_cap)
            {
                if (st->foreach_tmp)
                {
                    aclrtSynchronizeStream(stream);
                    aclrtFree(st->foreach_tmp);
                    st->foreach_tmp = nullptr;
                    st->foreach_tmp_cap = 0;
                }
                void *tb = nullptr;
                if (aclrtMalloc(&tb, max_chunk_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !tb)
                    return false;
                st->foreach_tmp = tb;
                st->foreach_tmp_cap = max_chunk_bytes;
            }

            // CANN aclnnApplyAdamWV2 treats step as 0-based (step_1 = step + 1).
            const double step_1 = static_cast<double>(step_f32) + 1.0;
            const double bc1 = 1.0 - std::pow(beta1, step_1);
            const double bc2 = 1.0 - std::pow(beta2, step_1);
            const double sqrt_bc2 = std::sqrt(bc2);

            const size_t slot = st->foreach_coeff_slot++ & (AclEagerAdamWDeviceState::kForeachCoeffSlots - 1u);
            const size_t offset = slot * AclEagerAdamWDeviceState::kForeachCoeffStride;
            float *dc = st->foreach_dev_coeff + offset;
            const float coefficients[] = {
                static_cast<float>(1.0 - lr * weight_decay),
                static_cast<float>(beta1), static_cast<float>(1.0 - beta1),
                static_cast<float>(beta2), static_cast<float>(1.0 - beta2),
                static_cast<float>(eps * sqrt_bc2), static_cast<float>(-lr * sqrt_bc2 / bc1)
            };
            if (!st->coeff_uploads[slot].upload(dc, st->foreach_host_coeff + offset,
                                                coefficients, 7, stream))
                return false;

            auto mk_c = [&](int idx) {
                int64_t d1 = 1;
                return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
                    aclCreateTensor(&d1, 1, ACL_FLOAT, &d1, 0, ACL_FORMAT_ND, &d1, 1, dc + idx),
                    aclDestroyTensor);
            };
            auto c_wd = mk_c(0), c_b1 = mk_c(1), c_1mb1 = mk_c(2),
                 c_b2 = mk_c(3), c_1mb2 = mk_c(4), c_eps = mk_c(5), c_neg_step = mk_c(6);
            if (!c_wd || !c_b1 || !c_1mb1 || !c_b2 || !c_1mb2 || !c_eps || !c_neg_step)
                return false;

            auto make_list = [&](const std::vector<void *> &ptrs_vec, const std::vector<int64_t> &ns) -> aclTensorList * {
                const size_t k = ptrs_vec.size();
                std::vector<aclTensor *> ts(k, nullptr);
                for (size_t j = 0; j < k; ++j)
                {
                    int64_t n = ns[j];
                    int64_t s1 = 1;
                    ts[j] = aclCreateTensor(&n, 1, ACL_FLOAT, &s1, 0, ACL_FORMAT_ND, &n, 1, ptrs_vec[j]);
                    if (!ts[j])
                    {
                        for (auto *t : ts) if (t) aclDestroyTensor(t);
                        return nullptr;
                    }
                }
                aclTensorList *lst = aclCreateTensorList(ts.data(), k);
                if (!lst) for (auto *t : ts) if (t) aclDestroyTensor(t);
                return lst;
            };

            auto run_mul_s = [&](const std::vector<void *> &x, const aclTensor *sc,
                                 const std::vector<void *> &out, const std::vector<int64_t> &ns) -> bool {
                auto *xl = make_list(x, ns);
                auto *ol = make_list(out, ns);
                if (!xl || !ol) { if (xl) aclDestroyTensorList(xl); if (ol) aclDestroyTensorList(ol); return false; }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachMulScalarGetWorkspaceSize(xl, sc, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachMulScalar(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(xl); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };
            auto run_add_l = [&](const std::vector<void *> &x1, const std::vector<void *> &x2,
                                 const aclTensor *a, const std::vector<void *> &out,
                                 const std::vector<int64_t> &ns) -> bool {
                auto *l1 = make_list(x1, ns), *l2 = make_list(x2, ns), *ol = make_list(out, ns);
                if (!l1 || !l2 || !ol) {
                    if (l1) aclDestroyTensorList(l1);
                    if (l2) aclDestroyTensorList(l2);
                    if (ol) aclDestroyTensorList(ol);
                    return false;
                }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachAddListGetWorkspaceSize(l1, l2, a, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachAddList(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(l1); aclDestroyTensorList(l2); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };
            auto run_addcmul_s = [&](const std::vector<void *> &x1, const std::vector<void *> &x2,
                                     const std::vector<void *> &x3, const aclTensor *sc,
                                     const std::vector<void *> &out, const std::vector<int64_t> &ns) -> bool {
                auto *l1 = make_list(x1, ns), *l2 = make_list(x2, ns), *l3 = make_list(x3, ns), *ol = make_list(out, ns);
                if (!l1 || !l2 || !l3 || !ol) {
                    if (l1) aclDestroyTensorList(l1);
                    if (l2) aclDestroyTensorList(l2);
                    if (l3) aclDestroyTensorList(l3);
                    if (ol) aclDestroyTensorList(ol);
                    return false;
                }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachAddcmulScalarGetWorkspaceSize(l1, l2, l3, sc, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachAddcmulScalar(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(l1); aclDestroyTensorList(l2); aclDestroyTensorList(l3); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };
            auto run_sqrt = [&](const std::vector<void *> &x, const std::vector<void *> &out,
                                const std::vector<int64_t> &ns) -> bool {
                auto *xl = make_list(x, ns), *ol = make_list(out, ns);
                if (!xl || !ol) { if (xl) aclDestroyTensorList(xl); if (ol) aclDestroyTensorList(ol); return false; }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachSqrtGetWorkspaceSize(xl, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachSqrt(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(xl); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };
            auto run_add_s = [&](const std::vector<void *> &x, const aclTensor *sc,
                                 const std::vector<void *> &out, const std::vector<int64_t> &ns) -> bool {
                auto *xl = make_list(x, ns), *ol = make_list(out, ns);
                if (!xl || !ol) { if (xl) aclDestroyTensorList(xl); if (ol) aclDestroyTensorList(ol); return false; }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachAddScalarGetWorkspaceSize(xl, sc, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachAddScalar(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(xl); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };
            auto run_addcdiv_s = [&](const std::vector<void *> &x1, const std::vector<void *> &x2,
                                     const std::vector<void *> &x3, const aclTensor *sc,
                                     const std::vector<void *> &out, const std::vector<int64_t> &ns) -> bool {
                auto *l1 = make_list(x1, ns), *l2 = make_list(x2, ns), *l3 = make_list(x3, ns), *ol = make_list(out, ns);
                if (!l1 || !l2 || !l3 || !ol) {
                    if (l1) aclDestroyTensorList(l1);
                    if (l2) aclDestroyTensorList(l2);
                    if (l3) aclDestroyTensorList(l3);
                    if (ol) aclDestroyTensorList(ol);
                    return false;
                }
                uint64_t ws = 0; aclOpExecutor *ex = nullptr;
                auto r = aclnnForeachAddcdivScalarGetWorkspaceSize(l1, l2, l3, sc, ol, &ws, &ex);
                if (r == ACL_SUCCESS && ensure_adamw_ws(ws))
                    r = aclnnForeachAddcdivScalar(ws ? st->workspace : nullptr, ws, ex, stream);
                else r = ACL_ERROR_INTERNAL_ERROR;
                aclDestroyTensorList(l1); aclDestroyTensorList(l2); aclDestroyTensorList(l3); aclDestroyTensorList(ol);
                return r == ACL_SUCCESS;
            };

            const bool has_wd = (weight_decay != 0.0);
            bool any_foreach_mutated = false;
            auto fail_foreach = [&]() -> bool {
                if (any_foreach_mutated)
                    throw std::runtime_error("acl_fast_fused_adamw foreach failed after mutating earlier tensors");
                return false;
            };
            for (size_t off = 0; off < small_f32.size(); off += kForeachChunkLimit)
            {
                const size_t chunk = std::min(kForeachChunkLimit, small_f32.size() - off);
                std::vector<void *> vp(chunk), vm(chunk), vv(chunk), vg(chunk), vt(chunk);
                std::vector<int64_t> vn(chunk);
                uint8_t *tcur = static_cast<uint8_t *>(st->foreach_tmp);
                for (size_t j = 0; j < chunk; ++j)
                {
                    int idx = small_f32[off + j];
                    vp[j] = p_ptrs[idx];
                    vm[j] = m_ptrs[idx];
                    vv[j] = v_ptrs[idx];
                    vg[j] = const_cast<void *>(g_ptrs[idx]);
                    vn[j] = numels[idx];
                    vt[j] = tcur;
                    tcur += ((static_cast<size_t>(vn[j]) * sizeof(float) + 63u) & ~size_t(63u));
                }
                if (has_wd) {
                    if (!run_mul_s(vp, c_wd.get(), vp, vn)) return fail_foreach();
                    any_foreach_mutated = true;
                }
                if (!run_mul_s(vm, c_b1.get(), vm, vn)) return fail_foreach();
                any_foreach_mutated = true;
                if (!run_add_l(vm, vg, c_1mb1.get(), vm, vn)) return fail_foreach();
                if (!run_mul_s(vv, c_b2.get(), vv, vn)) return fail_foreach();
                if (!run_addcmul_s(vv, vg, vg, c_1mb2.get(), vv, vn)) return fail_foreach();
                if (!run_sqrt(vv, vt, vn)) return fail_foreach();
                if (!run_add_s(vt, c_eps.get(), vt, vn)) return fail_foreach();
                if (!run_addcdiv_s(vp, vm, vt, c_neg_step.get(), vp, vn)) return fail_foreach();
            }
        }

        bool any_single_mutated = !small_f32.empty();
        auto fail_single = [&](const char *phase) -> bool {
            if (any_single_mutated)
                throw std::runtime_error(std::string("acl_fast_fused_adamw ") + phase +
                    " failed after mutating earlier tensors; refusing to retry the bucket");
            return false;
        };
        for (int i : single_idx)
        {
            int64_t n = numels[i];
            int64_t stride = 1;
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> pT(
                aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, p_ptrs[i]),
                aclDestroyTensor);
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> mT(
                aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, m_ptrs[i]),
                aclDestroyTensor);
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> vT(
                aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, v_ptrs[i]),
                aclDestroyTensor);
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> gT(
                aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, const_cast<void *>(g_ptrs[i])),
                aclDestroyTensor);
            if (!pT || !mT || !vT || !gT)
                return fail_single("descriptor creation");

            uint64_t ws_size = 0;
            aclOpExecutor *executor = nullptr;
            auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
                pT.get(), mT.get(), vT.get(), nullptr, gT.get(), stepTensor.get(),
                lr_f, b1_f, b2_f, wd_f, eps_f, false, false, &ws_size, &executor);
            if (ret != ACL_SUCCESS) return fail_single("workspace query");
            if (!ensure_adamw_ws(ws_size)) return fail_single("workspace allocation");
            ret = aclnnApplyAdamWV2(ws_size ? st->workspace : nullptr, ws_size, executor, stream);
            if (ret != ACL_SUCCESS) return fail_single("launch");
            any_single_mutated = true;
        }
        return true;
    }

    int acl_fast_clip_grad_norm(
        void *const *ptrs,
        const int64_t *numels,
        const uint8_t *dtypes,
        int count,
        void *total_norm_out_f32,
        double max_norm,
        double eps)
    {
        if (count <= 0 || !total_norm_out_f32 || !acl_backend_is_alive())
            return 0;

        // Group active non-empty grads into f32 (0) and bf16 (2) buckets.
        // Fall back for f16 (1) or other dtypes to preserve exact fp32
        // norm accumulation without risking fp16 per-tensor norm overflow.
        std::vector<int> b_f32, b_bf16;
        b_f32.reserve(static_cast<size_t>(count));
        b_bf16.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i)
        {
            if (dtypes[i] != 0 && dtypes[i] != 2)
                return 0;
            if (numels[i] <= 0)
                continue;
            if (!ptrs[i])
                return 0;
            if (dtypes[i] == 0)
                b_f32.push_back(i);
            else
                b_bf16.push_back(i);
        }

        const int dev = acl_runtime_current_device();
        aclrtStream stream = acl_current_stream();
        if (!stream)
            return 0;

        const size_t total_active = b_f32.size() + b_bf16.size();
        if (total_active == 0)
        {
            if (aclrtMemsetAsync(total_norm_out_f32, sizeof(float), 0, sizeof(float), stream) != ACL_SUCCESS)
                return 0;
            return 1;
        }

        auto &pool = eager_adamw_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto *st = pool.get_or_init_locked(dev);
        if (!st)
            return 0;

        if (!st->clip_host_one)
        {
            void *h = nullptr;
            if (aclrtMallocHost(&h, sizeof(float)) != ACL_SUCCESS || !h)
                return 0;
            st->clip_host_one = static_cast<float *>(h);
            *st->clip_host_one = 1.0f;
        }
        if (!st->clip_dev_one)
        {
            void *d = nullptr;
            if (aclrtMalloc(&d, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d)
                return 0;
            st->clip_dev_one = static_cast<float *>(d);
            if (aclrtMemcpyAsync(st->clip_dev_one, sizeof(float),
                                 st->clip_host_one, sizeof(float),
                                 ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS)
                return 0;
        }

        auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
        const size_t norms_f32_bytes = align64(total_active * sizeof(float));
        const size_t norms_bf16_bytes = align64(std::max<size_t>(1, b_bf16.size()) * 2u);
        const size_t scalars_bytes = 128u;
        const size_t need_scratch = norms_f32_bytes + norms_bf16_bytes + scalars_bytes;

        if (need_scratch > st->clip_scratch_cap)
        {
            if (st->clip_scratch)
            {
                aclrtSynchronizeStream(stream);
                aclrtFree(st->clip_scratch);
                st->clip_scratch = nullptr;
                st->clip_scratch_cap = 0;
            }
            void *buf = nullptr;
            if (aclrtMalloc(&buf, need_scratch, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !buf)
                return 0;
            st->clip_scratch = buf;
            st->clip_scratch_cap = need_scratch;
        }

        auto ensure_ws = [&](uint64_t ws_size) -> bool {
            if (ws_size <= st->workspace_cap)
                return true;
            if (st->workspace)
            {
                aclrtSynchronizeStream(stream);
                aclrtFree(st->workspace);
                st->workspace = nullptr;
                st->workspace_cap = 0;
            }
            void *ws = nullptr;
            if (aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !ws)
                return false;
            st->workspace = ws;
            st->workspace_cap = ws_size;
            return true;
        };

        auto *base = static_cast<uint8_t *>(st->clip_scratch);
        auto *norms_f32_ptr = reinterpret_cast<float *>(base);
        auto *norms_bf16_ptr = base + norms_f32_bytes;
        auto *scalars_base = base + norms_f32_bytes + norms_bf16_bytes;
        float *denom_ptr = reinterpret_cast<float *>(scalars_base + 0);
        float *inv_denom_ptr = reinterpret_cast<float *>(scalars_base + 16);
        float *raw_coef_ptr = reinterpret_cast<float *>(scalars_base + 32);
        float *coef_min_ptr = reinterpret_cast<float *>(scalars_base + 48);
        float *coef_f32_ptr = reinterpret_cast<float *>(scalars_base + 64);
        uint8_t *is_nan_ptr = scalars_base + 80;

        constexpr size_t kChunkLimit = 256;

        float p_val = 2.0f;
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> pScalar(
            aclCreateScalar(&p_val, ACL_FLOAT), aclDestroyScalar);
        if (!pScalar)
            return 0;

        auto run_foreach_norm_bucket = [&](const std::vector<int> &bucket,
                                           aclDataType acl_dt,
                                           uint8_t *out_base,
                                           size_t elem_bytes) -> bool {
            for (size_t off = 0; off < bucket.size(); off += kChunkLimit)
            {
                const size_t chunk = std::min(kChunkLimit, bucket.size() - off);
                std::vector<aclTensor *> xs(chunk, nullptr), outs(chunk, nullptr);
                bool ok = true;
                for (size_t j = 0; j < chunk; ++j)
                {
                    int idx = bucket[off + j];
                    int64_t n = numels[idx];
                    int64_t stride = 1;
                    xs[j] = aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, ptrs[idx]);
                    int64_t d0 = 1;
                    outs[j] = aclCreateTensor(&d0, 0, acl_dt, &d0, 0, ACL_FORMAT_ND, &d0, 0,
                                              out_base + (off + j) * elem_bytes);
                    if (!xs[j] || !outs[j])
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                {
                    for (auto *t : xs) if (t) aclDestroyTensor(t);
                    for (auto *t : outs) if (t) aclDestroyTensor(t);
                    return false;
                }
                aclTensorList *xList = aclCreateTensorList(xs.data(), chunk);
                aclTensorList *outList = aclCreateTensorList(outs.data(), chunk);
                if (!xList || !outList)
                {
                    if (xList) aclDestroyTensorList(xList); else for (auto *t : xs) if (t) aclDestroyTensor(t);
                    if (outList) aclDestroyTensorList(outList); else for (auto *t : outs) if (t) aclDestroyTensor(t);
                    return false;
                }
                uint64_t ws_size = 0;
                aclOpExecutor *executor = nullptr;
                auto ret = aclnnForeachNormGetWorkspaceSize(xList, pScalar.get(), outList, &ws_size, &executor);
                if (ret == ACL_SUCCESS && ensure_ws(ws_size))
                {
                    ret = aclnnForeachNorm(ws_size ? st->workspace : nullptr, ws_size, executor, stream);
                }
                else
                {
                    ret = ACL_ERROR_INTERNAL_ERROR;
                }
                aclDestroyTensorList(xList);
                aclDestroyTensorList(outList);
                if (ret != ACL_SUCCESS)
                    return false;
            }
            return true;
        };

        // Step 1: Per-tensor L2 norms into contiguous norms_f32_ptr[0..total_active).
        if (!b_f32.empty())
        {
            if (!run_foreach_norm_bucket(b_f32, ACL_FLOAT,
                                         reinterpret_cast<uint8_t *>(norms_f32_ptr), sizeof(float)))
                return 0;
        }
        if (!b_bf16.empty())
        {
            if (!run_foreach_norm_bucket(b_bf16, ACL_BF16, norms_bf16_ptr, 2u))
                return 0;
            int64_t nb = static_cast<int64_t>(b_bf16.size());
            int64_t s1 = 1;
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> srcT(
                aclCreateTensor(&nb, 1, ACL_BF16, &s1, 0, ACL_FORMAT_ND, &nb, 1, norms_bf16_ptr),
                aclDestroyTensor);
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> dstT(
                aclCreateTensor(&nb, 1, ACL_FLOAT, &s1, 0, ACL_FORMAT_ND, &nb, 1,
                                norms_f32_ptr + b_f32.size()),
                aclDestroyTensor);
            if (!srcT || !dstT)
                return 0;
            uint64_t ws_size = 0;
            aclOpExecutor *executor = nullptr;
            auto ret = aclnnCastGetWorkspaceSize(srcT.get(), ACL_FLOAT, dstT.get(), &ws_size, &executor);
            if (ret != ACL_SUCCESS || !ensure_ws(ws_size))
                return 0;
            if (aclnnCast(ws_size ? st->workspace : nullptr, ws_size, executor, stream) != ACL_SUCCESS)
                return 0;
        }

        // Step 2: Combine per-tensor norms -> scalar total_norm_out_f32.
        {
            int64_t tn = static_cast<int64_t>(total_active);
            int64_t s1 = 1;
            int64_t dim0 = 0;
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> normsT(
                aclCreateTensor(&tn, 1, ACL_FLOAT, &s1, 0, ACL_FORMAT_ND, &tn, 1, norms_f32_ptr),
                aclDestroyTensor);
            int64_t d0 = 1;
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> outT(
                aclCreateTensor(&d0, 0, ACL_FLOAT, &d0, 0, ACL_FORMAT_ND, &d0, 0,
                                total_norm_out_f32),
                aclDestroyTensor);
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> dims(
                aclCreateIntArray(&dim0, 1), aclDestroyIntArray);
            if (!normsT || !outT || !dims)
                return 0;
            uint64_t ws_size = 0;
            aclOpExecutor *executor = nullptr;
            auto ret = aclnnNormGetWorkspaceSize(normsT.get(), pScalar.get(), dims.get(), false,
                                                 outT.get(), &ws_size, &executor);
            if (ret != ACL_SUCCESS || !ensure_ws(ws_size))
                return 0;
            if (aclnnNorm(ws_size ? st->workspace : nullptr, ws_size, executor, stream) != ACL_SUCCESS)
                return 0;
        }

        // Step 3: Compute device clip_coef = where(isnan(raw), raw, min(raw, 1.0)).
        int64_t one_dim = 1;
        int64_t one_stride = 1;
        auto mk1 = [&](aclDataType dt, void *ptr) {
            return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
                aclCreateTensor(&one_dim, 1, dt, &one_stride, 0, ACL_FORMAT_ND, &one_dim, 1, ptr),
                aclDestroyTensor);
        };
        auto total1T = mk1(ACL_FLOAT, total_norm_out_f32);
        auto denomT = mk1(ACL_FLOAT, denom_ptr);
        auto invDenomT = mk1(ACL_FLOAT, inv_denom_ptr);
        auto rawCoefT = mk1(ACL_FLOAT, raw_coef_ptr);
        auto oneDevT = mk1(ACL_FLOAT, st->clip_dev_one);
        auto coefMinT = mk1(ACL_FLOAT, coef_min_ptr);
        auto coefF32T = mk1(ACL_FLOAT, coef_f32_ptr);
        auto isNanT = mk1(ACL_BOOL, is_nan_ptr);
        if (!total1T || !denomT || !invDenomT || !rawCoefT || !oneDevT
                || !coefMinT || !coefF32T || !isNanT)
            return 0;

        float eps_f = static_cast<float>(eps);
        float one_f = 1.0f;
        float max_norm_f = static_cast<float>(max_norm);
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> epsS(
            aclCreateScalar(&eps_f, ACL_FLOAT), aclDestroyScalar);
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> oneS(
            aclCreateScalar(&one_f, ACL_FLOAT), aclDestroyScalar);
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> maxNormS(
            aclCreateScalar(&max_norm_f, ACL_FLOAT), aclDestroyScalar);
        if (!epsS || !oneS || !maxNormS)
            return 0;

        auto launch_ws = [&](aclnnStatus get_ret, uint64_t ws_size, aclOpExecutor *ex,
                             aclnnStatus (*fn)(void *, uint64_t, aclOpExecutor *, aclrtStream)) -> bool {
            if (get_ret != ACL_SUCCESS || !ensure_ws(ws_size))
                return false;
            return fn(ws_size ? st->workspace : nullptr, ws_size, ex, stream) == ACL_SUCCESS;
        };

        {
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            if (!launch_ws(aclnnAddsGetWorkspaceSize(total1T.get(), epsS.get(), oneS.get(), denomT.get(), &ws, &ex),
                           ws, ex, aclnnAdds))
                return 0;
            ws = 0; ex = nullptr;
            if (!launch_ws(aclnnReciprocalGetWorkspaceSize(denomT.get(), invDenomT.get(), &ws, &ex),
                           ws, ex, aclnnReciprocal))
                return 0;
            ws = 0; ex = nullptr;
            if (!launch_ws(aclnnMulsGetWorkspaceSize(invDenomT.get(), maxNormS.get(), rawCoefT.get(), &ws, &ex),
                           ws, ex, aclnnMuls))
                return 0;
            ws = 0; ex = nullptr;
            if (!launch_ws(aclnnMinimumGetWorkspaceSize(rawCoefT.get(), oneDevT.get(), coefMinT.get(), &ws, &ex),
                           ws, ex, aclnnMinimum))
                return 0;
            ws = 0; ex = nullptr;
            if (!launch_ws(aclnnNeTensorGetWorkspaceSize(rawCoefT.get(), rawCoefT.get(), isNanT.get(), &ws, &ex),
                           ws, ex, aclnnNeTensor))
                return 0;
            ws = 0; ex = nullptr;
            if (!launch_ws(aclnnSWhereGetWorkspaceSize(isNanT.get(), rawCoefT.get(), coefMinT.get(), coefF32T.get(), &ws, &ex),
                           ws, ex, aclnnSWhere))
                return 0;
        }

        // Step 4: Scale all active gradients in-place in chunks of <= 50.
        bool any_mutated = false;
        auto run_foreach_scale_bucket = [&](const std::vector<int> &bucket,
                                            aclDataType acl_dt) -> bool {
            for (size_t off = 0; off < bucket.size(); off += kChunkLimit)
            {
                const size_t chunk = std::min(kChunkLimit, bucket.size() - off);
                std::vector<aclTensor *> xs(chunk, nullptr), outs(chunk, nullptr);
                bool ok = true;
                for (size_t j = 0; j < chunk; ++j)
                {
                    int idx = bucket[off + j];
                    int64_t n = numels[idx];
                    int64_t stride = 1;
                    xs[j] = aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, ptrs[idx]);
                    outs[j] = aclCreateTensor(&n, 1, acl_dt, &stride, 0, ACL_FORMAT_ND, &n, 1, ptrs[idx]);
                    if (!xs[j] || !outs[j])
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                {
                    for (auto *t : xs) if (t) aclDestroyTensor(t);
                    for (auto *t : outs) if (t) aclDestroyTensor(t);
                    return false;
                }
                aclTensorList *xList = aclCreateTensorList(xs.data(), chunk);
                aclTensorList *outList = aclCreateTensorList(outs.data(), chunk);
                if (!xList || !outList)
                {
                    if (xList) aclDestroyTensorList(xList); else for (auto *t : xs) if (t) aclDestroyTensor(t);
                    if (outList) aclDestroyTensorList(outList); else for (auto *t : outs) if (t) aclDestroyTensor(t);
                    return false;
                }
                uint64_t ws_size = 0;
                aclOpExecutor *executor = nullptr;
                auto ret = aclnnForeachMulScalarGetWorkspaceSize(xList, coefF32T.get(), outList, &ws_size, &executor);
                if (ret == ACL_SUCCESS && ensure_ws(ws_size))
                {
                    ret = aclnnForeachMulScalar(ws_size ? st->workspace : nullptr, ws_size, executor, stream);
                    if (ret == ACL_SUCCESS)
                        any_mutated = true;
                }
                else
                {
                    ret = ACL_ERROR_INTERNAL_ERROR;
                }
                aclDestroyTensorList(xList);
                aclDestroyTensorList(outList);
                if (ret != ACL_SUCCESS)
                    return false;
            }
            return true;
        };

        if (!b_f32.empty() && !run_foreach_scale_bucket(b_f32, ACL_FLOAT))
            return any_mutated ? -1 : 0;
        if (!b_bf16.empty() && !run_foreach_scale_bucket(b_bf16, ACL_BF16))
            return any_mutated ? -1 : 0;

        return 1;
    }
}
