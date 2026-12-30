// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#include "ops/tile_contraction_op.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#if defined(IS_ACL)
#include "runtime/device.h"
#include "runtime/dispatch_context.h"
#endif
#include "type/fp16_compute.h"
#include <cmath>
#include <limits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DEFINE_FLAG(int64, tile_contraction_save_preact_bytes, 64LL << 20,
    "Maximum per-op byte budget for saving TileContractionOp nonlinear "
    "preactivations (uint8 predicate mask for ReLU, float32 preactivation "
    "for GELU/SiLU) to avoid replaying the forward GEMM in backward. "
    "0 disables saving and always replays.");

namespace {
using Tile = TileContractionOp;

auto contract = op_constructor<vector<VarPtr>, vector<Var*>&&, int, bool, bool, int,
                               bool, bool, bool>("tile_contraction");
auto contract_act_bwd = op_constructor<VarPtr, Var*, Var*, int>("tile_contraction_act_bwd");

VarPtr contract_out(vector<Var*>&& tensors, int mode, bool ta, bool tb,
                    int act, bool has_bias, bool has_residual, bool backward) {
    return move(contract(move(tensors), mode, ta, tb, act, has_bias, has_residual, backward)[0]);
}

bool is_effectively_trainable(Var* v) {
    if (!v) return false;
    v->refresh_alias_requires_grad();
    return !v->is_stop_grad()
        && !v->flag(VarFlags::_requires_grad_disabled)
        && !v->flag(VarFlags::_unrecorded_view);
}

bool estimate_saved_fits_budget(const Var* a, const Var* b, const Var* offsets,
                                int mode, bool ta, bool tb, int act, int64 budget) {
    if (budget <= 0 || !a || !b) return false;
    const auto& x = a->shape;
    const auto& w = b->shape;
    const int r = x.size();
    const int s = w.size();
    if (!(r == 2 || (!offsets && r == 3))) return false;
    if (s != (mode == Tile::Packed ? 3 : r)) return false;
    for (int i = 0; i < r; ++i)
        if (x[i] < 0) return false;
    for (int i = 0; i < s; ++i)
        if (w[i] < 0) return false;
    const int64 g = (r == 3) ? x[0] : 1;
    const int64 m = x[r - 2 + ta];
    const int64 n = w[s - 1 - tb];
    if (g <= 0 || m <= 0 || n <= 0) return false;
    const int64 elem_bytes = (act == Tile::Relu) ? 1 : 4;
    const int64 max_elems = budget / elem_bytes;
    if (m > max_elems / g) return false;
    const int64 gm = g * m;
    return n <= max_elems / gm;
}

float epilogue(float x, int act, const float* dy) {
    if (act == Tile::Relu) return x <= 0 ? 0 : (dy ? *dy : x);
    if (act == Tile::Gelu) {
        float cdf = 0.5f * std::erfc(-0.7071067811865475f * x);
        return dy ? *dy * (cdf + x * 0.3989422804014327f * std::exp(-0.5f*x*x)) : x * cdf;
    }
    if (act == Tile::Silu) {
        float s = 1.f / (1.f + std::exp(-x));
        return dy ? *dy * s * (1.f + x * (1.f - s)) : x * s;
    }
    return dy ? *dy : x;
}

template<class T>
void cpu_contract(Tile& p) {
    const T* a = p.a->ptr<T>();
    const T* b = p.b ? p.b->ptr<T>() : nullptr;
    T* y = p.y->ptr<T>();
    uint8* saved_mask = (p.saved && p.act == Tile::Relu) ? p.saved->ptr<uint8>() : nullptr;
    float* saved_pre = (p.saved && p.act != Tile::Relu) ? p.saved->ptr<float>() : nullptr;
    auto offset = [&](int64 e) -> int64 {
        return p.offsets->dtype() == ns_int32 ? p.offsets->ptr<int32>()[e]
                                              : p.offsets->ptr<int64>()[e];
    };
    bool dw = p.mode == Tile::WeightGrad;
    if (p.offsets) {
        USER_CHECK(offset(0) == 0 && offset(p.groups) == (dw ? p.k : p.m))
            << "offsets must span all packed tokens";
        for (int64 e = 0; e < p.groups; ++e)
            USER_CHECK(offset(e) <= offset(e+1)) << "offsets must be nondecreasing";
    }
    for (int64 e = 0; e < p.groups; ++e) {
        int64 first = p.offsets ? offset(e) : 0;
        int64 len = p.offsets ? offset(e+1) - first : p.m;
        if (!p.b) {
            for (int64 j = 0; j < p.n; ++j) {
                float acc = 0;
                for (int64 i = first; i < first+len; ++i) acc += float(a[i*p.n+j]);
                y[e*p.n+j] = T(acc);
            }
            continue;
        }
        int64 m = dw ? p.m : len, k = dw ? len : p.k;
        int64 ai = dw ? first*m : (p.offsets ? first : e*m)*k;
        int64 bi = dw ? first*p.n : e*k*p.n;
        int64 yi = (dw || !p.offsets ? e*m : first)*p.n;
        for (int64 i = 0; i < m; ++i) {
            for (int64 j = 0; j < p.n; ++j) {
                float v = 0;
                for (int64 l = 0; l < k; ++l) {
                    float x = float(a[ai + (p.ta ? l*m+i : i*k+l)]);
                    float w = float(b[bi + (p.tb ? j*k+l : l*p.n+j)]);
                    v = std::fma(x, w, v);
                }
                int64 index = yi + i*p.n+j;
                if (p.bias) v += float(p.bias->ptr<T>()[(p.offsets ? e*p.n : 0)+j]);
                if (p.residual) v += float(p.residual->ptr<T>()[index]);
                if (saved_mask) saved_mask[index] = (v <= 0.f) ? 0u : 1u;
                else if (saved_pre) saved_pre[index] = v;
                float dy = p.upstream ? float(p.upstream->ptr<T>()[index]) : 0;
                y[index] = T(epilogue(v, p.act, p.upstream ? &dy : nullptr));
            }
        }
    }
}

} // namespace

TileContractionOp::TileContractionOp(vector<Var*>&& tensors, int mode, bool ta, bool tb,
                                     int act, bool has_bias, bool has_residual, bool backward)
    : b(nullptr), offsets(nullptr), bias(nullptr), residual(nullptr), upstream(nullptr),
      y(nullptr), saved(nullptr), mode(mode), act(act), ta(ta), tb(tb) {
    USER_CHECK(mode >= Dense && mode <= PackedSum && act >= Identity && act <= Silu)
        << "Unknown contraction or activation";
    bool sum = mode == ColumnSum || mode == PackedSum;
    bool ragged = mode == Packed || mode == WeightGrad || mode == PackedSum;
    USER_CHECK(tensors.size() == size_t(1 + !sum + ragged + has_bias + has_residual + backward))
        << "Invalid tile_contraction operands";
    USER_CHECK((mode == Dense || !has_residual) && (mode != Packed || !ta)
               && (mode != WeightGrad || (ta && !tb))
               && (mode <= Packed || !(act || has_bias || has_residual || backward)))
        << "Unsupported tile_contraction mode combination";
    size_t i = 0;
    a = tensors[i++];
    if (!sum) b = tensors[i++];
    if (ragged) offsets = tensors[i++];
    if (has_bias) bias = tensors[i++];
    if (has_residual) residual = tensors[i++];
    if (backward) upstream = tensors[i++];
    auto dt = a->dtype();
    USER_CHECK(dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
        << "Expected float32, float16 or bfloat16";
    for (auto* v : tensors)
        USER_CHECK(v == offsets ? (v->dtype() == ns_int32 || v->dtype() == ns_int64)
                                : v->dtype() == dt)
            << "Contraction dtypes must match and offsets must be int32 or int64";
    set_flag(OpFlags::_cpu);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    set_flag(OpFlags::_cuda);
#endif
    set_flag(OpFlags::_grads);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, dt);
    if (backward && act != Identity)
        y->set_flag(VarFlags::_first_order_only);

    const bool any_requires_grad = is_effectively_trainable(a)
        || is_effectively_trainable(b)
        || is_effectively_trainable(bias)
        || is_effectively_trainable(residual);
    const bool need_grad = (mode <= Packed) && !backward && !runtime_flag_no_grad() && any_requires_grad;
    bool is_acl_target = false;
#if defined(IS_ACL)
    if (need_grad && act != Identity) {
        const auto target = query_dispatch_context(tensors);
        is_acl_target = (target.backend == "acl" || target.backend == "acl_legacy");
    }
#endif
    if (need_grad && act != Identity && !is_acl_target
            && estimate_saved_fits_budget(a, b, offsets, mode, ta, tb, act,
                                          tile_contraction_save_preact_bytes)) {
        saved = create_output(nullptr, act == Relu ? ns_uint8 : ns_float32);
        saved->set_stop_grad();
    }
    if (need_grad) {
        a->set_flag(VarFlags::_needed_by_backward);
        if (b) b->set_flag(VarFlags::_needed_by_backward);
        if (offsets) offsets->set_flag(VarFlags::_needed_by_backward);
        if (saved) {
            saved->set_flag(VarFlags::_needed_by_backward);
        } else if (act != Identity) {
            if (bias) bias->set_flag(VarFlags::_needed_by_backward);
            if (residual) residual->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void TileContractionOp::infer_shape() {
    const auto& x = a->shape;
    int r = x.size();
    USER_SHAPE_CHECK(r == 2 || (!offsets && r == 3)) << "Invalid contraction input rank";
    groups = r == 3 ? x[0] : 1;
    if (offsets) {
        USER_SHAPE_CHECK(offsets->shape.size() == 1 && offsets->shape[0] >= 2)
            << "Expected offsets[E+1]";
        groups = offsets->shape[0]-1;
    }
    m = x[r-2+ta];
    k = x[r-1-ta];
    NanoVector shape;
    if (!b) {
        n = x[r-1];
        m = x[r-2] * (r == 3 ? x[0] : 1);
        // Dense batches share one [N] bias. Their rows were flattened
        // into m, so only one reduction may write to the output.
        if (!offsets) groups = 1;
        k = 0;
        shape = offsets ? NanoVector{groups, n} : NanoVector{n};
    } else {
        const auto& w = b->shape;
        int s = w.size();
        USER_SHAPE_CHECK(s == (mode == Packed ? 3 : r) && (s == 2 || w[0] == groups)
                         && w[s-2+tb] == k) << "Incompatible contraction dimensions";
        n = w[s-1-tb];
        shape = r == 3 || mode == WeightGrad ? NanoVector{groups,m,n} : NanoVector{m,n};
        NanoVector bs = offsets ? NanoVector{groups,n} : NanoVector{n};
        USER_SHAPE_CHECK(!bias || nano_vector_content_eq(bias->shape, bs)) << "Invalid bias shape";
        for (auto* v : {residual, upstream})
            USER_SHAPE_CHECK(!v || nano_vector_content_eq(v->shape, shape))
                << "Invalid residual or upstream shape";
    }
    y->set_shape(shape);
    if (saved) saved->set_shape(shape);
}

void TileContractionOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (execution_backend() == BackendId::Cuda) {
        USER_CHECK(groups <= INT_MAX && m <= INT_MAX && n <= INT_MAX && k <= INT_MAX)
            << "CUDA contraction dimension exceeds int32";
        auto ptr = [](Var* v) { return v ? v->mem_ptr : nullptr; };
        cuda_tile_contraction({ptr(a), ptr(b), ptr(offsets), ptr(bias), ptr(residual),
            ptr(upstream), ptr(y), ptr(saved), int(groups), int(m), int(n), int(k),
            a->dtype() == ns_float32 ? 0 : a->dtype() == ns_float16 ? 1 : 2,
            act, ta, tb, offsets && offsets->dtype() == ns_int64, mode == WeightGrad, !b});
        return;
    }
#endif
    USER_CHECK(execution_backend() == BackendId::Cpu) << "Unsupported tile_contraction backend";
    if (a->dtype() == ns_float32) return cpu_contract<float>(*this);
    if (a->dtype() == ns_float16) return cpu_contract<float16>(*this);
    cpu_contract<bfloat16>(*this);
}

void TileContractionOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    USER_CHECK(!upstream && mode <= Packed) << "Higher derivatives of contraction backward unsupported";
    // Use saved preactivation/predicate mask when captured within budget;
    // otherwise replay only nonlinear preactivations in FP32.
    VarPtr dp(douts[0]);
    if (act) {
        if (saved) {
            dp = contract_act_bwd(douts[0], saved, act);
        } else {
            vector<Var*> args{a,b};
            if (offsets) args.push_back(offsets);
            if (bias) args.push_back(bias);
            if (residual) args.push_back(residual);
            args.push_back(douts[0]);
            dp = contract_out(move(args), mode, ta, tb, act, bias != nullptr, residual != nullptr, true);
        }
    }
    // Dense transposes are absorbed by swapping operands in the adjoint.
    auto mm = [](Var* x, Var* w, bool tx, bool tw) {
        return contract_out({x,w}, Dense, tx, tw, Identity, false, false, false);
    };
    if (offsets) {
        USER_CHECK(tb) << "Higher derivatives of grouped dX unsupported";
        dins[0] = contract_out({dp,b,offsets}, Packed, false, false, 0, false, false, false);
        dins[1] = contract_out({dp,a,offsets}, WeightGrad, true, false, 0, false, false, false);
        if (bias)
            dins[3] = contract_out({dp,offsets}, PackedSum, false, false, 0, false, false, false);
    } else {
        dins[0] = ta ? mm(b,dp,tb,true) : mm(dp,b,false,!tb);
        dins[1] = tb ? mm(dp,a,true,ta) : mm(a,dp,!ta,false);
        if (bias)
            dins[2] = contract_out({dp}, ColumnSum, false, false, 0, false, false, false);
        if (residual) dins[bias ? 3 : 2] = move(dp);
    }
}

VarPtr TileContractionOp::grad(Var*, Var* dout, Var*, int index) {
    // Single-edge callers must apply the same activation derivative as
    // the engine's shared multi-input VJP. Forward has at most four inputs.
    VarPtr edges[4];
    grads(&dout, edges);
    return move(edges[index]);
}

} // namespace jittor
