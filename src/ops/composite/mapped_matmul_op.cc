// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_matmul_op.h"
#include "core/var.h"
#include "core/matmul_layout.h"
#include "ops/op_register.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool, bool, vector<Var*>&&>("mapped_matmul");
static auto make_reduce_mask =
    op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");

MappedMatmulOp::MappedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool allow_reduced_precision, vector<Var*>&& bias) : a(a), b(b), bias(bias), trans_a(trans_a), trans_b(trans_b), allow_reduced_precision(allow_reduced_precision), constructed_no_grad(runtime_flag_no_grad()) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    if (!constructed_no_grad) {
        if (!b->is_stop_grad())
            a->set_flag(VarFlags::_needed_by_backward);
        if (!a->is_stop_grad())
            b->set_flag(VarFlags::_needed_by_backward);
    }
    USER_CHECK(a->dtype().is_float() && b->dtype().is_float())
        << "mapped_matmul requires floating-point operands, but got a:"
        << a->dtype() << "b:" << b->dtype();
    USER_CHECK(a->dtype() == b->dtype())
        << "mapped_matmul operands must have the same dtype, but got a:"
        << a->dtype() << "b:" << b->dtype();
    USER_CHECK(this->bias.size() <= 1)
        << "mapped_matmul accepts at most one bias tensor";
    if (!this->bias.empty()) {
        USER_CHECK(this->bias[0]->dtype() == a->dtype())
            << "mapped_matmul bias dtype must match operands, got bias:"
            << this->bias[0]->dtype() << "and a:" << a->dtype();
    }
    // Both transposed is unreachable, not merely unsupported: a forward is
    // built with at most one transpose and the gradient below preserves that.
    // Saying so here keeps a backend descriptor -- which can present exactly
    // one operand transposed -- from having to invent an answer.
    USER_CHECK(!(trans_a && trans_b))
        << "mapped_matmul transposes at most one operand; transpose the other"
        << "one in the graph instead";

    auto layout_supported = [](const Var* v, bool trans) noexcept -> bool {
        if (!v) return false;
        if (v->is_contiguous()) return true;
        const size_t rank = v->shape.size();
        if (rank < 2 || rank > 4) return false;
        if (rank == 2) {
            const auto layout = classify_matmul_2d_or_flat(v, trans);
            return layout.valid && !layout.dynamic_shape;
        }
        const auto layout = classify_matmul_batched(v, trans);
        return layout.valid && !layout.dynamic_shape
            && layout.batch_layout != MatmulBatchLayout::Unsupported;
    };
    auto bias_supported = [](const Var* v) noexcept -> bool {
        if (!v || v->is_contiguous()) return true;
        if (v->shape.size() != 1 || matmul_layout_detail::has_dynamic_extent(v->shape))
            return false;
        return v->storage_stride(0) >= 0;
    };

    VarPtr at, bt, biast;
    if (!a->is_contiguous() && a->shape.size() >= 2 && !layout_supported(a, trans_a))
        at = contiguous_storage(a);
    if (!b->is_contiguous() && b->shape.size() >= 2 && !layout_supported(b, trans_b))
        bt = contiguous_storage(b);
    if (!this->bias.empty() && !this->bias[0]->is_contiguous() && !bias_supported(this->bias[0]))
        biast = contiguous_storage(this->bias[0]);
    if (at || bt || biast) {
        vector<Var*> next_bias;
        if (!this->bias.empty())
            next_bias.push_back(biast ? biast.ptr : this->bias[0]);
        VarPtr cp = make_mapped_matmul(
            at ? at.ptr : a, bt ? bt.ptr : b,
            trans_a, trans_b, allow_reduced_precision, move(next_bias));
        if (auto* mm = dynamic_cast<MappedMatmulOp*>(cp->input()))
            mm->constructed_no_grad = constructed_no_grad;
        forward(cp);
        return;
    }
    c = create_output(nullptr, a->dtype());
}

VarPtr MappedMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // c = A @ B (+ bias) with A = op(a) and B = op(b); dA = dout @ B^T,
    // dB = A^T @ dout, and dbias = sum(dout, dim=0). A transposed operand
    // receives the transpose of its own gradient in pre-transpose layout, and
    // with the reduced-precision setting of the forward.
    auto make_bwd_matmul = [&](Var* lhs, Var* rhs, bool ta, bool tb) {
        VarPtr res = make_mapped_matmul(lhs, rhs, ta, tb, allow_reduced_precision, {});
        if (auto* mm = dynamic_cast<MappedMatmulOp*>(res->input()))
            mm->constructed_no_grad = false;
        return res;
    };
    if (v_index == 2) {
        return make_reduce_mask(dout, ns_add, 1u, 0u);
    }
    if (v_index == 0) {
        if (trans_a)
            return make_bwd_matmul(b, dout, trans_b, 1);
        return make_bwd_matmul(dout, b, 0, trans_b^1);
    }
    if (trans_b)
        return make_bwd_matmul(dout, a, 1, trans_a);
    return make_bwd_matmul(a, dout, trans_a^1, 0);
}

void MappedMatmulOp::infer_shape() {
    auto adim = a->shape.size();
    auto bdim = b->shape.size();
    USER_CHECKop(adim,>=,2) << "mapped_matmul operands are matrices; a is" << a->shape;
    // Equal ranks, deliberately. The frontend already folds every other case:
    // a 1-D operand is reshaped into a matrix, and a stack of matrices times
    // one matrix is flattened into a single 2-D product. Accepting mixed ranks
    // here would mean carrying a broadcast rule no caller reaches and that the
    // gradient would then have to undo.
    USER_CHECK(adim == bdim)
        << "mapped_matmul operands must have equal rank, but got a:" << a->shape
        << "b:" << b->shape;
    int64 n = a->shape[adim-2], m = a->shape[adim-1];
    int64 m_ = b->shape[bdim-2], k = b->shape[bdim-1];
    if (trans_a) std::swap(n, m);
    if (trans_b) std::swap(m_, k);
    USER_CHECK(m == m_)
        << "mapped_matmul contracted dims must be equal, but got" << m << "and" << m_
        << "for a:" << a->shape << "b:" << b->shape
        << "with trans_a:" << trans_a << "trans_b:" << trans_b;
    if (!bias.empty()) {
        USER_CHECK(adim == 2)
            << "mapped_matmul with bias requires 2-D operands, got rank" << adim;
        USER_CHECK(bias[0]->shape.size() == 1 && bias[0]->shape[0] == k)
            << "mapped_matmul bias must have shape [" << k << "], got" << bias[0]->shape;
    }
    NanoVector shape;
    for (uint i = 0; i + 2 < adim; i++) {
        USER_CHECK(a->shape[i] == b->shape[i])
            << "mapped_matmul batch dims must be equal, but got a:" << a->shape
            << "b:" << b->shape << "-- broadcast them before the product";
        shape.push_back(a->shape[i]);
    }
    shape.push_back(n);
    shape.push_back(k);
    c->set_shape(shape);
}

void MappedMatmulOp::jit_prepare(JK& jk) {
    // The op has one native implementation per backend and no generated body,
    // so this fragment exists to keep it a JIT-keyed op rather than to select
    // a kernel: an op with an empty fragment is executed through the native
    // callback directly, and `Profiler::record_and_run` -- everything
    // `jt.profiler` and bench/launch_count.py report -- only sees the keyed
    // path. Measured back to back against the keyless variant on Ascend950PR,
    // the difference was inside the noise of a shared device (12.8 vs 13.0
    // us/launch for a 32x32 product), so the launch census is free.
    jk << "«T:" << a->dtype() << "«R:" << a->shape.size()
       << "«Ta:" << (trans_a ? 'T' : 'N') << "«Tb:" << (trans_b ? 'T' : 'N');
    if (!bias.empty()) jk << "«B:1";
}

#else
void MappedMatmulOp::jit_run() {
    USER_ERROR << "mapped_matmul is only available through a mapped backend";
}
#endif

} // jittor
