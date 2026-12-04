// Compiled by the device compiler through the ACL AscendC kernel cache.
#pragma once

namespace jittor {

// The host runner and the ccec launch stub share the same by-value ABI.
#define JT_SGD_LAYOUT \
    struct SgdSegment { uint64_t parameter, velocity, gradient, length; }; \
    struct SgdBatch { SgdSegment tensors[64]; }; \
    struct SgdStep { \
        float lr, momentum, decay, retained, sign; \
        float param_scale, grad_scale, velocity_scale, decay_scale; \
        uint32_t uses_momentum, decays, first, nesterov; \
    };

JT_SGD_LAYOUT
#define JT_SGD_STRING_IMPL(...) #__VA_ARGS__
#define JT_SGD_STRING(x) JT_SGD_STRING_IMPL(x)
constexpr char fused_sgd_source[] = R"ASC(
#include "kernel_operator.h"
#include <acl/acl.h>
#include <cstring>
using namespace AscendC;
)ASC" JT_SGD_STRING(JT_SGD_LAYOUT) R"ASC(

// Inline arguments are copied by the runtime, including during RI capture.
// Each block owns a disjoint sequence of tiles across the entire tensor list.
extern "C" __global__ __aicore__ void jt_sgd_update(
    SgdBatch batch, uint32_t count, SgdStep step, GM_ADDR live_rate) {
    constexpr uint32_t tile = 4096;
    if (live_rate) {
        step.lr = *(__gm__ float*)live_rate;
        step.param_scale = 1.f - step.lr * step.decay;
        step.grad_scale = -step.lr * step.sign;
        step.velocity_scale = step.nesterov ? -step.lr * step.momentum : -step.lr;
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> params, grads, velocities;
    TQue<QuePosition::VECOUT, 1> new_params, new_velocities;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(params, 1, tile * sizeof(float));
    pipe.InitBuffer(grads, 1, tile * sizeof(float));
    pipe.InitBuffer(velocities, 1, tile * sizeof(float));
    pipe.InitBuffer(new_params, 1, tile * sizeof(float));
    pipe.InitBuffer(new_velocities, 1, tile * sizeof(float));
    pipe.InitBuffer(scratch, tile * sizeof(float));

    auto term = scratch.Get<float>();
    uint64_t next = GetBlockIdx();
    for (uint32_t i = 0; i < count; ++i) {
        auto& tensor = batch.tensors[i];
        const uint64_t tiles = (tensor.length + tile - 1) / tile;
        GlobalTensor<float> parameter, velocity, gradient;
        parameter.SetGlobalBuffer((__gm__ float*)tensor.parameter);
        velocity.SetGlobalBuffer((__gm__ float*)tensor.velocity);
        gradient.SetGlobalBuffer((__gm__ float*)tensor.gradient);
        for (; next < tiles; next += GetBlockNum()) {
            uint64_t offset = next * tile;
            uint32_t n = tensor.length - offset < tile ? tensor.length - offset : tile;
            DataCopyExtParams bytes{1, n * uint32_t(sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            auto p = params.AllocTensor<float>();
            auto g = grads.AllocTensor<float>();
            DataCopyPad(p, parameter[offset], bytes, pad);
            DataCopyPad(g, gradient[offset], bytes, pad);
            params.EnQue(p);
            grads.EnQue(g);
            if (step.uses_momentum && !step.first) {
                auto v = velocities.AllocTensor<float>();
                DataCopyPad(v, velocity[offset], bytes, pad);
                velocities.EnQue(v);
            }
            p = params.DeQue<float>();
            g = grads.DeQue<float>();
            auto result = new_params.AllocTensor<float>();
            if (step.uses_momentum) {
                auto vout = new_velocities.AllocTensor<float>();
                if (step.first) {
                    Muls(vout, g, step.sign, n);
                } else {
                    auto v = velocities.DeQue<float>();
                    Muls(vout, v, step.momentum, n);
                    velocities.FreeTensor(v);
                    Muls(term, g, step.retained * step.sign, n);
                    Add(vout, vout, term, n);
                }
                if (step.decays) {
                    Muls(term, p, step.decay_scale, n);
                    Add(vout, vout, term, n);
                }
                if (step.nesterov) {
                    if (step.decays) Muls(p, p, step.param_scale, n);
                    Muls(term, g, step.grad_scale, n);
                    Add(p, p, term, n);
                }
                Muls(term, vout, step.velocity_scale, n);
                new_velocities.EnQue(vout);
                vout = new_velocities.DeQue<float>();
                DataCopyPad(velocity[offset], vout, bytes);
                new_velocities.FreeTensor(vout);
            } else {
                if (step.decays) Muls(p, p, step.param_scale, n);
                Muls(term, g, step.grad_scale, n);
            }
            Add(result, p, term, n);
            params.FreeTensor(p);
            grads.FreeTensor(g);
            new_params.EnQue(result);
            result = new_params.DeQue<float>();
            DataCopyPad(parameter[offset], result, bytes);
            new_params.FreeTensor(result);
        }
        next -= tiles;
    }
}

extern "C" void jt_asc_launch(void** args, uint32_t count, uint32_t cores, void* stream) {
    SgdBatch batch{};
    SgdStep step;
    std::memcpy(batch.tensors, args[0], count * sizeof(SgdSegment));
    std::memcpy(&step, args[1], sizeof(step));
    jt_sgd_update<<<cores, nullptr, (aclrtStream)stream>>>(batch, count, step, (GM_ADDR)args[2]);
}
)ASC";

#undef JT_SGD_STRING
#undef JT_SGD_STRING_IMPL
#undef JT_SGD_LAYOUT

} // namespace jittor
