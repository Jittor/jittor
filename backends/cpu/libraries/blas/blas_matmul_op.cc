// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "blas_runtime.h"

#include "core/var.h"
#include "core/matmul_layout.h"
#include "blas_matmul_op.h"
#include "ops/op_register.h"

using namespace std;

namespace jittor {

#ifndef JIT

static auto make_blas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("blas_matmul");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");

static bool blas_matmul_layout_supported(const Var* v, bool trans) noexcept {
    if (!v || v->shape.size() != 2) return false;
    const auto layout = classify_matmul_2d_or_flat(v, trans);
    if (layout.dynamic_shape) return v->is_contiguous();
    return layout.valid && layout.ld <= blas_max_int();
}

BlasMatmulOp::BlasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b) {
    USER_CHECK(a->dtype() == b->dtype() && blas_gemm_dtype(a->dtype()))
        << "blas matmul takes two operands of one dtype (float32/float64/complex64/complex128),"
           " but got a:"
        << a->dtype() << "b:" << b->dtype();
    VarPtr at, bt;
    if (!a->is_contiguous() && a->shape.size() == 2
            && !blas_matmul_layout_supported(a, trans_a))
        at = contiguous_storage(a);
    if (!b->is_contiguous() && b->shape.size() == 2
            && !blas_matmul_layout_supported(b, trans_b))
        bt = contiguous_storage(b);
    if (at || bt) {
        auto cp = make_blas_matmul(at ? at.ptr : a, bt ? bt.ptr : b, trans_a, trans_b);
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

VarPtr BlasMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // c = op(a) @ op(b); the gradients come back in the operands' own
    // pre-transpose layouts. Complex: dA = dC op(B)^H and dB = op(A)^H dC,
    // torch's convention and the one cublas_matmul follows -- the other
    // operand enters conjugated, the transpose flags are those of a real GEMM.
    Var* other = v_index == 0 ? b : a;
    VarPtr other_conj;
    if (other->dtype().is_complex()) {
        other_conj = make_unary(other, ns_conj);
        other = other_conj.ptr;
    }
    if (v_index == 0) {
        if (trans_a)
            return make_blas_matmul(other, dout, trans_b, 1);
        return make_blas_matmul(dout, other, 0, trans_b^1);
    }
    if (trans_b)
        return make_blas_matmul(dout, other, 1, trans_a);
    return make_blas_matmul(other, dout, trans_a^1, 0);
}

void BlasMatmulOp::infer_shape() {
    USER_CHECKop(a->shape.size(),==,2);
    USER_CHECKop(b->shape.size(),==,2);
    USER_CHECK(blas_matmul_layout_supported(a, trans_a)
               && blas_matmul_layout_supported(b, trans_b))
        << "blas matmul needs dense or BLAS-strided inputs; got strides" << a->storage_strides
        << "and" << b->storage_strides;
    int64 n = a->shape[0], m = a->shape[1];
    int64 m_ = b->shape[0], k = b->shape[1];
    if (trans_a) swap(n, m);
    if (trans_b) swap(m_, k);
    USER_CHECKop(m,==,m_) << "blas matmul inner dimensions must match";
    NanoVector c_shape;
    c_shape.push_back_check_overflow(n);
    c_shape.push_back_check_overflow(k);
    CHECK(matmul_layout_detail::checked_output_size_ok(c_shape, c->dsize()))
        << "blas matmul output size overflows int64 for shape " << c_shape;
    c->set_shape(c_shape);
}

void BlasMatmulOp::jit_prepare(JK& jk) {
    const auto la = classify_matmul_2d_or_flat(a, trans_a);
    const auto lb = classify_matmul_2d_or_flat(b, trans_b);
    const bool eff_ta = la.valid ? la.effective_transpose : trans_a;
    const bool eff_tb = lb.valid ? lb.effective_transpose : trans_b;
    jk << "«T:" << a->dtype();
    jk << "«PhysTransA:" << (eff_ta ? 'T' : 'N');
    jk << "«PhysTransB:" << (eff_tb ? 'T' : 'N');
}

#else // JIT
#ifdef JIT_cpu
#pragma clang diagnostic ignored "-Wtautological-compare"
void BlasMatmulOp::jit_run() {
    const GemmProblem prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const MatmulOperandLayout la = classify_matmul_2d_or_flat(a, trans_a);
    const MatmulOperandLayout lb = classify_matmul_2d_or_flat(b, trans_b);
    CHECK(prob.valid && la.valid && lb.valid);
    blas_gemm_execute_strided(a->dtype(), 1, prob.rows, prob.inner, prob.columns,
                              '@PhysTransA' == 'T', '@PhysTransB' == 'T',
                              a->mem_ptr, la.ld, 0,
                              b->mem_ptr, lb.ld, 0,
                              c->mem_ptr);
}
#endif
#endif // JIT

} // jittor
