// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/linalg/fast_sdpa_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include <climits>
#include <cmath>
#include <vector>

namespace jittor {

DECLARE_FLAG(int, transpose_storage_view);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {

inline int fast_sdpa_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

inline bool fast_sdpa_input_supported(const Var* x) {
    if (x->has_unresolved_storage_layout()) return false;
    if (x->is_contiguous()) return true;
    if (x->shape.size() != 4 || x->storage_strides.size() != 4) return false;
    for (int i = 0; i < 4; ++i) {
        if (x->shape[i] < 0) return false;
        if (x->shape[i] > 1 && x->storage_strides[i] < 0) return false;
    }
    return x->shape[3] <= 1 || x->storage_strides[3] == 1;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
inline void fast_sdpa_strides_4d(const Var* x, int64_t out_st[4]) {
    if (x->storage_strides.size() == 4) {
        for (int i = 0; i < 4; ++i) out_st[i] = x->storage_strides[i];
    } else {
        int64_t s = 1;
        for (int i = 3; i >= 0; --i) {
            out_st[i] = s;
            s *= x->shape[i];
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (x->shape[i] == 1) out_st[i] = 0;
    }
}
#endif

} // namespace

FastSdpaOp::FastSdpaOp(
    Var* q, Var* k, Var* v,
    bool is_causal, bool seq_major_out, float64 scale, bool has_scale
)
    : q(q), k(k), v(v), out(nullptr),
      is_causal(is_causal),
      seq_major_out(seq_major_out && (transpose_storage_view != 0)),
      effective_seq_major_out(false),
      has_scale(has_scale), scale(static_cast<float>(scale)) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_sdpa requires CUDA";
    auto grad_off = [](const Var* x) {
        return x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    };
    USER_CHECK(runtime_flag_no_grad() || (grad_off(q) && grad_off(k) && grad_off(v)))
        << "fast_sdpa is inference-only and requires no_grad or non-differentiable inputs";
    USER_CHECK(!has_scale || std::isfinite(this->scale))
        << "fast_sdpa requires finite scale";
    int dt = fast_sdpa_dtype_id(q->dtype());
    USER_CHECK(dt >= 0 && k->dtype() == q->dtype() && v->dtype() == q->dtype())
        << "fast_sdpa requires matching float32/float16/bfloat16 Q, K, V";
    if (!fast_sdpa_input_supported(q) || !fast_sdpa_input_supported(k)
            || !fast_sdpa_input_supported(v)) {
        VarPtr qc = fast_sdpa_input_supported(q) ? VarPtr() : contiguous_storage(q);
        VarPtr kc = fast_sdpa_input_supported(k) ? VarPtr() : contiguous_storage(k);
        VarPtr vc = fast_sdpa_input_supported(v) ? VarPtr() : contiguous_storage(v);
        if (qc && grad_off(q)) qc->set_stop_grad();
        if (kc && grad_off(k)) kc->set_stop_grad();
        if (vc && grad_off(v)) vc->set_stop_grad();
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, bool, bool, float64, bool>("fast_sdpa");
        forward(ctor(
            qc ? qc.ptr : q, kc ? kc.ptr : k, vc ? vc.ptr : v,
            is_causal, this->seq_major_out, scale, has_scale));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, q->dtype());
    out->set_stop_grad();
}

void FastSdpaOp::infer_shape() {
    USER_CHECK(q->shape.size() == 4 && k->shape.size() == 4 && v->shape.size() == 4)
        << "fast_sdpa expects 4D Q, K, V tensors";
    int64 B = q->shape[0], Hq = q->shape[1], Lq = q->shape[2], D = q->shape[3];
    int64 Hkv = k->shape[1], Lk = k->shape[2];
    USER_CHECK(B > 0 && Hq > 0 && Hkv > 0 && (Hq % Hkv) == 0 && Lq > 0 && Lk > 0
               && (D == 64 || D == 128)
               && Hq <= INT_MAX && Lq <= (1LL << 20) && Lk <= (1LL << 20)
               && B <= INT64_MAX / Hq)
        << "fast_sdpa invalid shape: Q=" << q->shape << " K=" << k->shape;
    int64 bh = B * Hq;
    int64 q_tiles = (D == 64) ? ((Lq + 63) / 64) : ((Lq + 31) / 32);
    USER_CHECK(q_tiles > 0 && bh <= INT_MAX / q_tiles)
        << "fast_sdpa grid overflow: Q=" << q->shape;
    USER_CHECK(k->shape[0] == B && k->shape[3] == D
               && v->shape[0] == B && v->shape[1] == Hkv
               && v->shape[2] == Lk && v->shape[3] == D)
        << "fast_sdpa shape mismatch: Q=" << q->shape << " K=" << k->shape << " V=" << v->shape;
    out->set_shape({B, Hq, Lq, D});
    effective_seq_major_out = false;
    if (seq_major_out && Hq > 1 && Lq > 1) {
        int64 stride_row = Hq * D;
        if (Lq <= INT64_MAX / stride_row) {
            int64 stride_batch = Lq * stride_row;
            std::vector<int64> sv{stride_batch, D, stride_row, 1};
            if (NanoVector::fits(sv)) {
                out->set_storage_strides(sv);
                effective_seq_major_out = true;
            }
        }
    }
}

void FastSdpaOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    const int64_t B = q->shape[0], Hq = q->shape[1], Lq = q->shape[2], D = q->shape[3];
    const int64_t Hkv = k->shape[1], Lk = k->shape[2];
    int64_t qs[4], ks[4], vs[4];
    fast_sdpa_strides_4d(q, qs);
    fast_sdpa_strides_4d(k, ks);
    fast_sdpa_strides_4d(v, vs);
    const float eff_scale = has_scale ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
    const bool ok = cuda_fast_sdpa_fwd(
        q->mem_ptr, k->mem_ptr, v->mem_ptr, out->mem_ptr,
        B, Hq, Hkv, Lq, Lk, D,
        qs[0], qs[1], qs[2],
        ks[0], ks[1], ks[2],
        vs[0], vs[1], vs[2],
        fast_sdpa_dtype_id(q->dtype()),
        is_causal ? 1 : 0,
        effective_seq_major_out ? 1 : 0,
        eff_scale);
    USER_CHECK(ok) << "fast_sdpa unsupported on active CUDA device or shape";
#else
    USER_ERROR << "fast_sdpa requires CUDA";
#endif
}

} // namespace jittor
