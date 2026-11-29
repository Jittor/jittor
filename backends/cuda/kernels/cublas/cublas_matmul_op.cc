// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************

#include "core/var.h"
#include "cublas_matmul_op.h"
#include "cublas_wrapper.h"
#include "cublas_compute_type.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "runtime/cuda_fast_ops.h"
#endif

using namespace std;

namespace jittor {

#ifndef JIT

static auto make_cublas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");

CublasMatmulOp::CublasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    // TODO: support int8 * int8
    bool complex_pair = a->dtype().is_complex() || b->dtype().is_complex();
    USER_CHECK((a->dtype().is_float() && b->dtype().is_float())
               || (complex_pair && a->dtype() == b->dtype()))
        << "cublas matmul requires floating-point inputs (float16/float32/float64) or two operands"
           " of one complex dtype (complex64/complex128), but got a:"
        << a->dtype() << "b:" << b->dtype();
    // TODO: support diffrent input type
    USER_CHECK(a->dtype().dsize() == b->dtype().dsize())
        << "matmul inputs must have the same dtype, but got a:" << a->dtype() << "b:" << b->dtype();
    // cuBLAS gets one dtype for both operands and the result. The output used
    // to be the operands' dtype, which ignored the auto-mixed-precision
    // register: a float32 product under ``amp_prefer16`` stayed float32 here
    // while the generic (CPU and mixed-dtype) path returned float16, so one
    // model had matmuls in two precisions depending on the backend. Take the
    // dtype from the same inference every other op uses and cast the operands
    // to it, mirroring the cuDNN convolution ops.
    auto dtype = dtype_infer(a->ns, b->ns);
    USER_CHECK(!fp32_output || dtype == ns_bfloat16)
        << "FP32 accumulator output requires BF16 compute operands, got" << dtype;
    auto at = cast_operand_to_compute_dtype(a, dtype);
    auto bt = cast_operand_to_compute_dtype(b, dtype);
    if (at || bt) {
        auto cp = make_cublas_matmul(at ? at.ptr : a, bt ? bt.ptr : b, trans_a, trans_b, fp32_output);
        forward(cp);
        return;
    }
    c = create_output(nullptr, fp32_output ? ns_float32 : dtype);
}

VarPtr CublasMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // c = op(a) @ op(b). Return gradients in the original, pre-transpose
    // layouts so explicit cuBLAS fast paths remain differentiable.
    //
    // The cotangent need not have the GEMM's dtype: a consumer that promoted
    // a half/bf16 product (`y + w_fp32`) hands back a float32 gradient, and a
    // gradient GEMM of float32 with the half operand failed the same-dtype
    // check. Bring it to the saved operand's dtype, which is also the dtype
    // the input's gradient must have.
    VarPtr dout_cast = cast_operand_to_compute_dtype(dout, (v_index == 0 ? b : a)->dtype());
    if (dout_cast) dout = dout_cast.ptr;
    // Complex: dA = dC op(B)^H and dB = op(A)^H dC -- torch's convention, and
    // the one the elementwise multiply's grad already follows
    // (ops/binary_op.cc). Conjugation commutes with transposition, so the
    // branches below stay as they are with the other operand conjugated.
    Var* other = v_index == 0 ? b : a;
    VarPtr other_conj;
    if (other->dtype().is_complex()) {
        other_conj = make_unary(other, ns_conj);
        other = other_conj.ptr;
    }
    if (v_index == 0) {
        if (trans_a)
            return make_cublas_matmul(other, dout, trans_b, 1, false);
        return make_cublas_matmul(dout, other, 0, trans_b^1, false);
    }
    if (trans_b)
        return make_cublas_matmul(dout, other, 1, trans_a, false);
    return make_cublas_matmul(other, dout, trans_a^1, 0, false);
}

// An operand of rank > 2 is the same buffer as its rank-2 flattening: a dense
// row-major `(d0, .., dn-1, m)` is `(d0*..*dn-1, m)`, same pointer, same leading
// dimension. cuBLAS only ever sees the flattened extents, so accepting the
// higher rank here costs nothing at the kernel and saves the caller two pure
// view nodes per call -- `matmul` used to reshape into rank 2 and back out,
// which was 64 of the 408 graph nodes in a transformer decode step.
static void flatten_2d(const NanoVector& shape, int64& rows, int64& cols) {
    rows = 1;
    for (uint i = 0; i + 1 < shape.size(); ++i) rows *= shape[i];
    cols = shape[shape.size() - 1];
}

void CublasMatmulOp::infer_shape() {
    USER_CHECKop(a->shape.size(),>=,2)
        << "cublas matmul requires rank-2 or higher input a, got rank " << a->shape.size();
    USER_CHECKop(b->shape.size(),>=,2)
        << "cublas matmul requires rank-2 or higher input b, got rank " << b->shape.size();
    // The flattening below is only a description of the buffer when the buffer
    // is dense: a strided rank>2 operand would be read at addresses that are
    // not its own. The callers that build a rank>2 operand check this, but the
    // gradients build one too (`matmul(dout, b, ..)` and `matmul(a, dout, ..)`),
    // and a cotangent can arrive as a view -- so the contract is enforced here,
    // where every route passes, rather than at each route.
    USER_CHECK(a->shape.size() == 2 || a->is_contiguous())
        << "cublas matmul needs a dense rank>2 input a; got strides"
        << a->storage_strides << "for shape" << a->shape
        << "(call contiguous() first, or pass rank 2)";
    USER_CHECK(b->shape.size() == 2 || b->is_contiguous())
        << "cublas matmul needs a dense rank>2 input b; got strides"
        << b->storage_strides << "for shape" << b->shape
        << "(call contiguous() first, or pass rank 2)";
    int64 an, am, bn, bm;
    flatten_2d(a->shape, an, am);
    flatten_2d(b->shape, bn, bm);
    // after op(): n x m times m_ x k
    int64 n = an, m = am, m_ = bn, k = bm;
    if (trans_a) swap(n, m);
    if (trans_b) swap(m_, k);
    USER_CHECKop(m,==,m_)
        << "cublas matmul inner dimensions must match, but got " << m << " and " << m_;
    // Without a transpose the result's rows are a's leading axes, so they keep
    // their individual extents; with one they are a's last axis and the result
    // is rank 2. Either way the row count is `n`, which is what the kernel and
    // the allocation see.
    if (!trans_a && a->shape.size() > 2) {
        // `push_back_check_overflow`, not `push_back`: NanoVector packs every
        // dimension into one 64-bit word and the bare push_back does not check
        // that budget. `set_shape({n, k})` below reaches the checked one through
        // the initializer-list constructor, so using the unchecked one here
        // would be the one place a shape past the budget is written silently --
        // and a wrong shape is a wrong allocation and an out-of-bounds write.
        NanoVector cshape;
        for (uint i = 0; i + 1 < a->shape.size(); ++i)
            cshape.push_back_check_overflow(a->shape[i]);
        cshape.push_back_check_overflow(k);
        c->set_shape(cshape);
    } else {
        c->set_shape({n, k});
    }
}

void CublasMatmulOp::jit_prepare(JK& jk) {
    jk << "«T:" << a->dtype();
    if (c->dtype() != a->dtype()) jk << "«Tc:" << c->dtype();
    jk << "«Trans_a:" << (trans_a ? 'T' : 'N');
    jk << "«Trans_b:" << (trans_b ? 'T' : 'N');
    jk << "«op:" << (a->dtype().dsize() == 2? 'H' : (a->dtype().dsize() == 4 ? 'S' : 'D'));
}

#else // JIT
#pragma clang diagnostic ignored "-Wtautological-compare"

void CublasMatmulOp::jit_run() {
    if (!c->num) return;
    cublasHandle_t handle_ = cublas_bind_stream();
    // An empty contraction has a nonempty zero result. cuBLAS still checks
    // leading dimensions for K=0, so our zero-width buffers are not legal
    // GEMM operands. Initialize the result on the same compute stream.
    if (!a->num || !b->num) {
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle_, &stream));
        checkCudaErrors(cudaMemsetAsync(c->ptr<T>(), 0, c->size, stream));
        return;
    }
    const T alpha = 1.0f;
    const T beta  = 0.0f;
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    void* alpha_p = (void*)&alpha_f;
    void* beta_p = (void*)&beta_f;

    // The flattened extents, not shape[0]/shape[1]: an operand of rank > 2 is
    // the same dense buffer as its rank-2 flattening (see infer_shape).
    const auto& as = a->shape;
    const auto& bs = b->shape;
    int64 an = 1, bn = 1;
    for (uint i = 0; i + 1 < as.size(); ++i) an *= as[i];
    for (uint i = 0; i + 1 < bs.size(); ++i) bn *= bs[i];
    auto am = as[as.size()-1];
    auto bm = bs[bs.size()-1];
    auto n = an;
    auto m = am;
    auto k = bm;
    if ('@Trans_a'=='T') {
        n = am;
        m = an;
    }
    if ('@Trans_b'=='T') {
        k = bn;
    }
    bool has_fp16 = a->dtype() == ns_float16
        || b->dtype() == ns_float16 || c->dtype() == ns_float16;
    bool has_bf16 = a->dtype() == ns_bfloat16
        || b->dtype() == ns_bfloat16 || c->dtype() == ns_bfloat16;
    bool has_fp64 = a->dtype() == ns_float64
        || b->dtype() == ns_float64 || c->dtype() == ns_float64
        || c->dtype() == ns_complex128;
    // Precompiled int4-vectorized warp-reduction GEMV for small-batch
    // BF16/FP16 linear projections (M = 1..4, Trans_a = N, Trans_b = T).
    // cuBLAS dispatches tensor-core GEMM tiles here at ~418 GB/s; direct GEMV
    // saturates memory bandwidth (~850-900 GB/s) with exact FP32 accumulation
    // and native CUDA graph capture compatibility.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if ('@Trans_a' == 'N' && '@Trans_b' == 'T'
        && n >= 1 && n <= 4 && k >= 64 && m >= 64
        && a->dtype() == b->dtype()
        && ((reinterpret_cast<uintptr_t>(a->mem_ptr) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(b->mem_ptr) & 15u) == 0)) {
        if ((m & 7) == 0
            && (a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
            && (c->dtype() == a->dtype() || c->dtype() == ns_float32)) {
            cudaStream_t stream;
            checkCudaErrors(cublasGetStream(handle_, &stream));
            cuda_fast_gemv_16f(
                a->mem_ptr, b->mem_ptr, c->mem_ptr,
                n, k, m,
                a->dtype() == ns_bfloat16 ? 1 : 0,
                c->dtype() == ns_float32 ? 1 : 0,
                static_cast<void*>(stream));
            return;
        }
        if ((m & 3) == 0 && a->dtype() == ns_float32 && c->dtype() == ns_float32) {
            cudaStream_t stream;
            checkCudaErrors(cublasGetStream(handle_, &stream));
            cuda_fast_gemv_f32(
                static_cast<const float*>(a->mem_ptr),
                static_cast<const float*>(b->mem_ptr),
                nullptr,
                static_cast<float*>(c->mem_ptr),
                n, k, m, static_cast<void*>(stream));
            return;
        }
    }
#endif
    // a: [n,m], b: [m,k], c: [n,k]
    CublasGemmMode mode = cublas_gemm_mode(has_fp16, has_bf16, has_fp64, c->dtype().is_complex());
    auto computeType = mode.compute;
    auto algo = mode.algo;
    if (mode.typed_alpha) {
        alpha_p = (void*)&alpha;
        beta_p = (void*)&beta;
    }
    LOGvvv << "cublas_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(computeType)
        << "algo=" >> cublas_gemm_algo_name(algo);
    checkCudaErrors(cublasGemmEx(handle_, 
    CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a, 
    k, n, m, alpha_p, 
    b->ptr<T>(),get_dtype(b->dtype()), '@Trans_b' == 'N' ? k : m, 
    a->ptr<T>(),get_dtype(a->dtype()), '@Trans_a' == 'N' ? m : n, beta_p, 
    c->ptr<T>(),get_dtype(c->dtype()), k,
    computeType, algo));
    // checkCudaErrors(cublas@op@@gemm(handle_, 
    // CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a, 
    // k, n, m, &alpha, 
    // b->ptr<T>(), '@Trans_b' == 'N' ? k : m, 
    // a->ptr<T>(), '@Trans_a' == 'N' ? m : n, &beta, 
    // c->ptr<T>(), k));

    
}
#endif // JIT

} // jittor
