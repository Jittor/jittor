// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_matmul_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

#ifndef JIT

static auto make_mapped_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("mapped_matmul");

MappedMatmulOp::MappedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool allow_reduced_precision) : a(a), b(b), bias(nullptr), trans_a(trans_a), trans_b(trans_b), allow_reduced_precision(allow_reduced_precision) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    USER_CHECK(a->dtype().is_float() && b->dtype().is_float())
        << "mapped_matmul requires floating-point operands, but got a:"
        << a->dtype() << "b:" << b->dtype();
    USER_CHECK(a->dtype() == b->dtype())
        << "mapped_matmul operands must have the same dtype, but got a:"
        << a->dtype() << "b:" << b->dtype();
    c = create_output(nullptr, a->dtype());
}

MappedMatmulOp::MappedMatmulOp(Var* a, Var* b, Var* bias, bool allow_reduced_precision)
    : MappedMatmulOp(a, b, false, true, allow_reduced_precision) {
    USER_CHECK(bias->dtype() == ns_float32 && a->dtype() == bias->dtype())
        << "biased mapped_matmul requires two float32 matrices and a matching bias vector";
    this->bias = bias;
}

VarPtr MappedMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // c = A @ B with A = op(a) and B = op(b); dA = dout @ B^T and
    // dB = A^T @ dout, and a transposed operand receives the transpose of its
    // own gradient. Written back in the pre-transpose layout, so no transpose
    // node is introduced, and with the reduced-precision setting of the
    // forward rather than of whenever the backward is built.
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
    if (bias && a->shape.size() >= 1 && a->shape.size() != 2) {
        static auto reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        static auto contiguous = op_constructor<VarPtr, Var*>("contiguous");
        const int64 rows = out->num / b->shape[0];
        VarPtr dense;
        if (!dout->is_contiguous()) dense = contiguous(dout);
        auto g = reshape(dense ? dense.ptr : dout, {rows, b->shape[0]});
        if (v_index == 2) return make_reduce(g, ns_add, 1u, 0u);
        if (v_index == 0)
            return reshape(make_mapped_matmul(g, b, false, false, allow_reduced_precision), a->shape);
        auto x = reshape(a, {rows, a->shape[a->shape.size()-1]});
        return make_mapped_matmul(g, x, true, false, allow_reduced_precision);
    }
    if (v_index == 2) {
        return make_reduce(dout, ns_add, 1u, 0u);
    }
    if (v_index == 0) {
        if (trans_a)
            return make_mapped_matmul(b, dout, trans_b, 1, allow_reduced_precision);
        return make_mapped_matmul(dout, b, 0, trans_b^1, allow_reduced_precision);
    }
    if (trans_b)
        return make_mapped_matmul(dout, a, 1, trans_a, allow_reduced_precision);
    return make_mapped_matmul(a, dout, trans_a^1, 0, allow_reduced_precision);
}

void MappedMatmulOp::infer_shape() {
    if (bias && a->shape.size() >= 1 && a->shape.size() != 2) {
        USER_CHECK(a->is_contiguous() && b->shape.size() == 2
                && b->shape[1] == a->shape[a->shape.size()-1] && b->shape[0] > 0
                && bias->shape == NanoVector{b->shape[0]}) << "invalid stacked linear geometry";
        NanoVector shape;
        for (uint i = 0; i + 1 < a->shape.size(); ++i) shape.push_back_check_overflow(a->shape[i]);
        shape.push_back_check_overflow(b->shape[0]);
        c->set_shape(shape);
        return;
    }
    if (bias)
        USER_CHECK(a->shape.size() == 2 && b->shape.size() == 2 && bias->shape.size() == 1
                && bias->shape[0] == b->shape[0]) << "mapped_matmul bias shape mismatch";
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
    if (bias) jk << "«B:1";
    jk << "«T:" << a->dtype() << "«R:" << a->shape.size()
       << "«Ta:" << (trans_a ? 'T' : 'N') << "«Tb:" << (trans_b ? 'T' : 'N');
}

#else
void MappedMatmulOp::jit_run() {
    USER_ERROR << "mapped_matmul is only available through a mapped backend";
}
#endif

} // jittor
