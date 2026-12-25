// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/sdpa_decode_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include <climits>
#include <cmath>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static int sdpa_dtype_id(NanoString dtype) {
    if (dtype == ns_float32) return 0;
    if (dtype == ns_float16) return 1;
    if (dtype == ns_bfloat16) return 2;
    return -1;
}

static int sdpa_mask_dtype_id(NanoString dtype) {
    if (dtype == ns_float32) return 0;
    if (dtype == ns_float16) return 1;
    if (dtype == ns_bfloat16) return 2;
    if (dtype == ns_bool) return 3;
    return -1;
}

static void get_strides_nd(const Var* x, int64_t* out_strides, int ndim) {
    if ((int)x->storage_strides.size() == ndim) {
        for (int i = 0; i < ndim; ++i) out_strides[i] = x->storage_strides[i];
        return;
    }
    int64_t s = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        out_strides[i] = s;
        s *= x->shape[i];
    }
}

static bool sdpa_input_supported(const Var* x) {
    if (x->is_contiguous()) return true;
    int nd = (int)x->shape.size();
    if (nd <= 0 || (int)x->storage_strides.size() != nd) return false;
    for (int i = 0; i < nd; ++i) {
        if (x->shape[i] < 0) return false;
        if (x->shape[i] > 1 && x->storage_strides[i] < 0) return false;
    }
    return x->shape[nd - 1] <= 1 || x->storage_strides[nd - 1] == 1;
}

static bool sdpa_mask_supported(const Var* m) {
    if (!m || m->is_contiguous()) return true;
    int nd = (int)m->shape.size();
    if (nd <= 0 || (int)m->storage_strides.size() != nd) return false;
    for (int i = 0; i < nd; ++i) {
        if (m->shape[i] < 0) return false;
        if (m->shape[i] > 1 && m->storage_strides[i] < 0) return false;
    }
    return true;
}

static VarPtr make_sdpa_decode_3(Var* q, Var* k, Var* v, float64 scale) {
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, float64>("sdpa_decode");
    return ctor(q, k, v, scale);
}

static VarPtr make_sdpa_decode_4(Var* q, Var* k, Var* v, Var* mask, float64 scale) {
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, Var*, float64>("sdpa_decode");
    return ctor(q, k, v, mask, scale);
}

static void init_sdpa_decode(SdpaDecodeOp* self, Var* q, Var* k, Var* v, Var* mask, float64 scale) {
    USER_CHECK(runtime_flag_no_grad()) << "sdpa_decode requires no_grad";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "sdpa_decode requires CUDA";
    if (!sdpa_input_supported(q) || !sdpa_input_supported(k)
            || !sdpa_input_supported(v) || !sdpa_mask_supported(mask)) {
        VarPtr qc = sdpa_input_supported(q) ? VarPtr() : contiguous_storage(q);
        VarPtr kc = sdpa_input_supported(k) ? VarPtr() : contiguous_storage(k);
        VarPtr vc = sdpa_input_supported(v) ? VarPtr() : contiguous_storage(v);
        VarPtr mc = sdpa_mask_supported(mask) ? VarPtr() : contiguous_storage(mask);
        Var* qp = qc ? qc.ptr : q;
        Var* kp = kc ? kc.ptr : k;
        Var* vp = vc ? vc.ptr : v;
        Var* mp = mc ? mc.ptr : mask;
        if (mp) self->forward(make_sdpa_decode_4(qp, kp, vp, mp, scale));
        else    self->forward(make_sdpa_decode_3(qp, kp, vp, scale));
        return;
    }
    int dt = sdpa_dtype_id(q->dtype());
    USER_CHECK(dt >= 0 && k->dtype() == q->dtype() && v->dtype() == q->dtype())
        << "sdpa_decode requires matching float32/float16/bfloat16 Q, K, V";
    if (mask) {
        USER_CHECK(sdpa_mask_dtype_id(mask->dtype()) >= 0)
            << "sdpa_decode mask must be bool/float32/float16/bfloat16, got " << mask->dtype();
    }
    self->set_flag(OpFlags::_cuda, 1);
    self->set_flag(OpFlags::_cpu, 0);
    self->set_flag(OpFlags::_manual_set_vnbb);
    self->out = self->create_output(nullptr, q->dtype());
}

SdpaDecodeOp::SdpaDecodeOp(Var* q, Var* k, Var* v, float64 scale)
    : q(q), k(k), v(v), mask(nullptr), out(nullptr), scale(static_cast<float>(scale)) {
    init_sdpa_decode(this, q, k, v, nullptr, scale);
}

SdpaDecodeOp::SdpaDecodeOp(Var* q, Var* k, Var* v, Var* mask, float64 scale)
    : q(q), k(k), v(v), mask(mask), out(nullptr), scale(static_cast<float>(scale)) {
    init_sdpa_decode(this, q, k, v, mask, scale);
}

VarPtr SdpaDecodeOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "sdpa_decode is inference-only and has no backward";
    return nullptr;
}

void SdpaDecodeOp::infer_shape() {
    USER_CHECK(q->shape.size() == 4 && k->shape.size() == 4 && v->shape.size() == 4)
        << "sdpa_decode expects 4D Q, K, V tensors";
    int64 B = q->shape[0], Hq = q->shape[1], Sq = q->shape[2], D = q->shape[3];
    int64 Hkv = k->shape[1], S = k->shape[2];
    USER_CHECK(Sq == 1) << "sdpa_decode requires q_len == 1, got " << Sq;
    USER_CHECK(B > 0 && Hq > 0 && Hkv > 0 && (Hq % Hkv) == 0 && S > 0 && D > 0 && D <= 256
               && B <= INT64_MAX / Hq)
        << "sdpa_decode invalid shape: Q=" << q->shape << " K=" << k->shape;
    USER_CHECK(k->shape[0] == B && k->shape[3] == D
               && v->shape[0] == B && v->shape[1] == Hkv && v->shape[2] == S && v->shape[3] == D)
        << "sdpa_decode shape mismatch: Q=" << q->shape << " K=" << k->shape << " V=" << v->shape;
    if (mask) {
        int mnd = (int)mask->shape.size();
        USER_CHECK(mnd >= 1 && mnd <= 4) << "sdpa_decode mask rank must be 1..4";
        int64 ms[4] = {1, 1, 1, 1};
        for (int i = 0; i < mnd; ++i) ms[4 - mnd + i] = mask->shape[i];
        USER_CHECK((ms[0] == 1 || ms[0] == B)
                   && (ms[1] == 1 || ms[1] == Hq)
                   && (ms[2] == 1)
                   && (ms[3] == 1 || ms[3] == S))
            << "sdpa_decode mask shape " << mask->shape << " not broadcastable to ["
            << B << "," << Hq << ",1," << S << "]";
    }
    out->set_shape(q->shape);
}

void SdpaDecodeOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t B = q->shape[0], Hq = q->shape[1], D = q->shape[3];
    int64_t Hkv = k->shape[1], S = k->shape[2];
    int64_t qs[4], ks[4], vs[4];
    get_strides_nd(q, qs, 4);
    get_strides_nd(k, ks, 4);
    get_strides_nd(v, vs, 4);
    if (B == 1) { qs[0] = 0; ks[0] = 0; vs[0] = 0; }
    if (Hq == 1) qs[1] = 0;
    if (Hkv == 1) { ks[1] = 0; vs[1] = 0; }
    if (S == 1) { ks[2] = 0; vs[2] = 0; }

    const void* q_ptr = q->mem_ptr;
    const void* k_ptr = k->mem_ptr;
    const void* v_ptr = v->mem_ptr;
    const void* m_ptr = nullptr;
    int64_t m_sb = 0, m_sh = 0, m_ss = 0;
    int mask_dt = -1;
    if (mask) {
        mask_dt = sdpa_mask_dtype_id(mask->dtype());
        m_ptr = mask->mem_ptr;
        int mnd = (int)mask->shape.size();
        int64_t raw_st[4] = {0, 0, 0, 0};
        get_strides_nd(mask, raw_st, mnd);
        int64_t ms[4] = {1, 1, 1, 1};
        int64_t st4[4] = {0, 0, 0, 0};
        for (int i = 0; i < mnd; ++i) {
            ms[4 - mnd + i] = mask->shape[i];
            st4[4 - mnd + i] = raw_st[i];
        }
        m_sb = (ms[0] == 1) ? 0 : st4[0];
        m_sh = (ms[1] == 1) ? 0 : st4[1];
        m_ss = (ms[3] == 1) ? 0 : st4[3];
    }
    float eff_scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(D)));
    cuda_fast_sdpa_decode(
        q_ptr, k_ptr, v_ptr, m_ptr, out->mem_ptr,
        B, Hq, Hkv, S, D,
        qs[0], qs[1],
        ks[0], ks[1], ks[2],
        vs[0], vs[1], vs[2],
        m_sb, m_sh, m_ss,
        sdpa_dtype_id(q->dtype()), mask_dt, eff_scale);
#else
    USER_ERROR << "sdpa_decode requires CUDA";
#endif
}

} // namespace jittor
