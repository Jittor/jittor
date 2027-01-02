// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#include "ops/tile_contraction_act_bwd_op.h"
#include "ops/tile_contraction_op.h"
#include "runtime/cuda_fast_ops.h"
#include "type/fp16_compute.h"
#include <cmath>

namespace jittor {
namespace {
using Tile = TileContractionOp;

template<class T>
void cpu_act_bwd(const TileContractionActBwdOp& p) {
    const int64 num = p.dpre->num;
    if (num <= 0) return;
    const T* dy = p.upstream->ptr<T>();
    T* out = p.dpre->ptr<T>();
    if (p.act == Tile::Relu) {
        const uint8* mask = p.saved->ptr<uint8>();
        for (int64 i = 0; i < num; ++i)
            out[i] = mask[i] ? dy[i] : T(0.f);
    } else if (p.act == Tile::Gelu) {
        const float* pre = p.saved->ptr<float>();
        for (int64 i = 0; i < num; ++i) {
            float x = pre[i];
            float cdf = 0.5f * std::erfc(-0.7071067811865475f * x);
            out[i] = T(float(dy[i]) * (cdf + x * 0.3989422804014327f * std::exp(-0.5f * x * x)));
        }
    } else {
        const float* pre = p.saved->ptr<float>();
        for (int64 i = 0; i < num; ++i) {
            float x = pre[i];
            float s = 1.f / (1.f + std::exp(-x));
            out[i] = T(float(dy[i]) * s * (1.f + x * (1.f - s)));
        }
    }
}

} // namespace

TileContractionActBwdOp::TileContractionActBwdOp(Var* upstream, Var* saved, int act)
    : upstream(upstream), saved(saved), dpre(nullptr), act(act) {
    USER_CHECK(act >= Tile::Relu && act <= Tile::Silu)
        << "tile_contraction_act_bwd requires relu/gelu/silu activation";
    auto dt = upstream->dtype();
    USER_CHECK(dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
        << "tile_contraction_act_bwd requires float32, float16 or bfloat16 upstream";
    USER_CHECK(saved->dtype() == (act == Tile::Relu ? ns_uint8 : ns_float32))
        << "tile_contraction_act_bwd saved tensor dtype mismatch";
    set_flag(OpFlags::_cpu);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    set_flag(OpFlags::_cuda);
#endif
    set_flag(OpFlags::_manual_set_vnbb);
    dpre = create_output(nullptr, dt);
    dpre->set_flag(VarFlags::_first_order_only);
}

void TileContractionActBwdOp::infer_shape() {
    USER_SHAPE_CHECK(nano_vector_content_eq(upstream->shape, saved->shape))
        << "tile_contraction_act_bwd upstream and saved shapes must match";
    dpre->set_shape(upstream->shape);
}

void TileContractionActBwdOp::run() {
    if (dpre->num <= 0) return;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (execution_backend() == BackendId::Cuda) {
        int dtype = upstream->dtype() == ns_float32 ? 0
                  : upstream->dtype() == ns_float16 ? 1 : 2;
        cuda_tile_contraction_act_bwd(
            upstream->mem_ptr, saved->mem_ptr, dpre->mem_ptr,
            dpre->num, dtype, act);
        return;
    }
#endif
    USER_CHECK(execution_backend() == BackendId::Cpu)
        << "Unsupported tile_contraction_act_bwd backend";
    if (upstream->dtype() == ns_float32) return cpu_act_bwd<float>(*this);
    if (upstream->dtype() == ns_float16) return cpu_act_bwd<float16>(*this);
    cpu_act_bwd<bfloat16>(*this);
}

VarPtr TileContractionActBwdOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "Higher derivatives of contraction backward unsupported";
    return nullptr;
}

} // namespace jittor
