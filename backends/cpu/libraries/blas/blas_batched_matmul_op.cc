// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "blas_runtime.h"

#include "core/var.h"
#include "core/matmul_layout.h"
#include "blas_batched_matmul_op.h"
#include "ops/op_register.h"

using namespace std;

namespace jittor {

#ifndef JIT

static auto make_blas_batched_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool>("blas_batched_matmul");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");

static bool blas_batched_layout_supported(const Var* v, bool trans) noexcept {
    if (!v || v->shape.size() < 3) return false;
    const auto layout = classify_matmul_batched(v, trans);
    if (layout.dynamic_shape) return v->is_contiguous();
    return layout.valid && layout.ld <= blas_max_int()
        && (layout.batch_layout == MatmulBatchLayout::Single
            || layout.batch_layout == MatmulBatchLayout::Uniform);
}

BlasBatchedMatmulOp::BlasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b) {
    USER_CHECK(a->dtype() == b->dtype() && blas_gemm_dtype(a->dtype()))
        << "blas batched matmul takes two operands of one dtype (float32/float64/complex64/complex128),"
           " but got a:" << a->dtype() << "b:" << b->dtype();
    VarPtr at, bt;
    if (!a->is_contiguous() && a->shape.size() >= 3
            && !blas_batched_layout_supported(a, trans_a))
        at = contiguous_storage(a);
    if (!b->is_contiguous() && b->shape.size() >= 3
            && !blas_batched_layout_supported(b, trans_b))
        bt = contiguous_storage(b);
    if (at || bt) {
        auto cp = make_blas_batched_matmul(at ? at.ptr : a, bt ? bt.ptr : b, trans_a, trans_b);
        forward(cp);
        return;
    }
    c = create_output(nullptr, a->dtype());
    set_flag(OpFlags::_cpu, 1);
    set_flag(OpFlags::_cuda, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
}

VarPtr BlasBatchedMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // As BlasMatmulOp::grad, per batch: the other operand enters conjugated.
    Var* other = v_index == 0 ? b : a;
    VarPtr other_conj;
    if (other->dtype().is_complex()) {
        other_conj = make_unary(other, ns_conj);
        other = other_conj.ptr;
    }
    if (v_index == 0) {
        if (trans_a)
            return make_blas_batched_matmul(other, dout, trans_b, 1);
        return make_blas_batched_matmul(dout, other, 0, trans_b^1);
    }
    if (trans_b)
        return make_blas_batched_matmul(dout, other, 1, trans_a);
    return make_blas_batched_matmul(other, dout, trans_a^1, 0);
}

void BlasBatchedMatmulOp::infer_shape() {
    auto adim = a->shape.size();
    auto bdim = b->shape.size();
    USER_CHECKop(adim,>=,3);
    USER_CHECKop(adim,==,bdim);
    USER_CHECK(blas_batched_layout_supported(a, trans_a)
               && blas_batched_layout_supported(b, trans_b))
        << "blas batched matmul needs dense or uniform BLAS-strided inputs; got strides"
        << a->storage_strides << "and" << b->storage_strides;
    auto n = a->shape[adim-2], m = a->shape[adim-1];
    auto m_ = b->shape[bdim-2], k = b->shape[bdim-1];
    NanoVector c_shape;
    for (uint i=0; i<adim-2; i++) {
        // One batch stride per operand: broadcast batch dims are expanded by
        // the caller (`_broadcast_batch_dims`) before they reach here.
        USER_CHECKop(a->shape[i],==,b->shape[i]);
        c_shape.push_back_check_overflow(a->shape[i]);
    }
    if (trans_a) swap(n, m);
    if (trans_b) swap(m_, k);
    USER_CHECKop(m,==,m_) << "blas batched matmul inner dimensions must match";
    c_shape.push_back_check_overflow(n);
    c_shape.push_back_check_overflow(k);
    CHECK(matmul_layout_detail::checked_output_size_ok(c_shape, c->dsize()))
        << "blas batched matmul output size overflows int64 for shape " << c_shape;
    c->set_shape(c_shape);
}

void BlasBatchedMatmulOp::jit_prepare(JK& jk) {
    const auto la = classify_matmul_batched(a, trans_a);
    const auto lb = classify_matmul_batched(b, trans_b);
    const bool eff_ta = la.valid ? la.effective_transpose : trans_a;
    const bool eff_tb = lb.valid ? lb.effective_transpose : trans_b;
    jk << "«T:" << a->dtype();
    jk << "«PhysTransA:" << (eff_ta ? 'T' : 'N');
    jk << "«PhysTransB:" << (eff_tb ? 'T' : 'N');
}

#else // JIT
#ifdef JIT_cpu
#pragma clang diagnostic ignored "-Wtautological-compare"
void BlasBatchedMatmulOp::jit_run() {
    const GemmProblem prob = make_gemm_problem_batched(a, b, trans_a, trans_b);
    const MatmulOperandLayout la = classify_matmul_batched(a, trans_a);
    const MatmulOperandLayout lb = classify_matmul_batched(b, trans_b);
    CHECK(prob.valid && la.valid && lb.valid);
    const int64 stride_a = la.batch_layout == MatmulBatchLayout::Single ? 0 : la.batch_stride;
    const int64 stride_b = lb.batch_layout == MatmulBatchLayout::Single ? 0 : lb.batch_stride;
    blas_gemm_execute_strided(a->dtype(), prob.batches, prob.rows, prob.inner, prob.columns,
                              '@PhysTransA' == 'T', '@PhysTransB' == 'T',
                              a->mem_ptr, la.ld, stride_a,
                              b->mem_ptr, lb.ld, stride_b,
                              c->mem_ptr);
}
#endif
#endif // JIT

} // jittor
