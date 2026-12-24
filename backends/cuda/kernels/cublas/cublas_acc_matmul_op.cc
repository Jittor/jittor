// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************

#include <climits>
#include <cstdint>
#include "core/var.h"
#include "core/matmul_layout.h"
#include "cublas_acc_matmul_op.h"
#include "cublas_wrapper.h"
#include "cublas_compute_type.h"

using namespace std;

namespace jittor {

#ifndef JIT

CublasAccMatmulOp::CublasAccMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, int stride_a, int stride_b, int offset_a, int offset_b)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b),stride_a(stride_a),stride_b(stride_b),offset_a(offset_a),offset_b(offset_b) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    // TODO: support int8 * int8
    USER_CHECK(a->dtype().is_float() && b->dtype().is_float())
        << "cublas matmul requires floating-point inputs (float16/float32/float64), but got a:"
        << a->dtype() << "b:" << b->dtype();
    // TODO: support diffrent input type
    USER_CHECK(a->dtype().dsize() == b->dtype().dsize())
        << "matmul inputs must have the same dtype, but got a:" << a->dtype() << "b:" << b->dtype();
    c = create_output(nullptr, a->dtype());
}

void CublasAccMatmulOp::infer_shape() {
    USER_CHECKop(a->shape.size(),==,2)
        << "cublas acc matmul requires rank-2 input a, got rank " << a->shape.size();
    USER_CHECKop(b->shape.size(),==,2)
        << "cublas acc matmul requires rank-2 input b, got rank " << b->shape.size();
    int64 n_full = a->shape[0], m = a->shape[1];
    int64 m_ = b->shape[0], k_full = b->shape[1];
    if (trans_a) {
        swap(n_full, m);
    }
    if (trans_b) {
        swap(m_, k_full);
    }
    if (m >= 0 && m_ >= 0) {
        USER_CHECKop(m,==,m_)
            << "cublas acc matmul inner dimensions must match, but got " << m
            << " and " << m_;
    }
    USER_CHECK(stride_a == -1 || (stride_a >= 0 && (n_full < 0 || stride_a <= n_full)))
        << "cublas acc matmul stride_a out of range: got " << stride_a
        << " for extent " << n_full;
    USER_CHECK(stride_b == -1 || (stride_b >= 0 && (k_full < 0 || stride_b <= k_full)))
        << "cublas acc matmul stride_b out of range: got " << stride_b
        << " for extent " << k_full;
    const int64 n = stride_a != -1 ? int64(stride_a) : n_full;
    const int64 k = stride_b != -1 ? int64(stride_b) : k_full;
    const bool a_concrete = a->shape[0] >= 0 && a->shape[1] >= 0;
    const bool b_concrete = b->shape[0] >= 0 && b->shape[1] >= 0;
    int64 a_num = 0, b_num = 0, a_span = 0, b_span = 0;
    if (a_concrete) {
        CHECK(matmul_layout_detail::checked_mul_i64(a->shape[0], a->shape[1], a_num))
            << "cublas acc matmul input a size overflows int64 for shape " << a->shape;
        const int64 lda = a->shape[1];
        a_span = (n > 0 && m > 0)
            ? (trans_a ? (m - 1) * lda + n : (n - 1) * lda + m)
            : 0;
    }
    if (b_concrete) {
        CHECK(matmul_layout_detail::checked_mul_i64(b->shape[0], b->shape[1], b_num))
            << "cublas acc matmul input b size overflows int64 for shape " << b->shape;
        const int64 ldb = b->shape[1];
        b_span = (k > 0 && m > 0)
            ? (trans_b ? (k - 1) * ldb + m : (m - 1) * ldb + k)
            : 0;
    }
    USER_CHECK(offset_a >= 0 && (!a_concrete || int64(offset_a) <= a_num - a_span))
        << "cublas acc matmul offset_a out of bounds: offset_a=" << offset_a
        << ", span=" << a_span << ", a->num=" << a_num;
    USER_CHECK(offset_b >= 0 && (!b_concrete || int64(offset_b) <= b_num - b_span))
        << "cublas acc matmul offset_b out of bounds: offset_b=" << offset_b
        << ", span=" << b_span << ", b->num=" << b_num;
    NanoVector cshape;
    cshape.push_back_check_overflow(n);
    cshape.push_back_check_overflow(k);
    CHECK(matmul_layout_detail::checked_output_size_ok(cshape, c->dsize()))
        << "cublas acc matmul output size overflows int64 for shape " << cshape;
    c->set_shape(cshape);
}

void CublasAccMatmulOp::jit_prepare(JK& jk) {
    jk << "«T:" << a->dtype();
    jk << "«Trans_a:" << (trans_a ? 'T' : 'N');
    jk << "«Trans_b:" << (trans_b ? 'T' : 'N');
    jk << "«op:" << (a->dtype().dsize() == 2? 'H' : (a->dtype().dsize() == 4 ? 'S' : 'D'));
}

#else // JIT
#pragma clang diagnostic ignored "-Wtautological-compare"

void CublasAccMatmulOp::jit_run() {
    const auto& as = a->shape;
    const auto& bs = b->shape;
    const auto& cs = c->shape;
    const int64 n = cs[0];
    const int64 k = cs[1];
    int64 n_full = as[0];
    int64 m = as[1];
    int64 k_full = bs[1];
    if ('@Trans_a'=='T') {
        n_full = as[1];
        m = as[0];
    }
    if ('@Trans_b'=='T') {
        k_full = bs[0];
    }
    CHECK(n >= 0 && k >= 0 && m >= 0
          && n <= n_full && k <= k_full
          && matmul_layout_detail::checked_output_size_ok(cs, c->dsize()))
        << "cublas_acc_matmul invalid output dimensions: c=" << cs;
    if (n == 0 || k == 0) return;

    auto handle_ = cublas_bind_stream();
    if (m == 0) {
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle_, &stream));
        checkCudaErrors(cudaMemsetAsync(c->ptr<T>(), 0, c->size, stream));
        return;
    }

    const int64 lda = '@Trans_a' == 'N' ? m : n_full;
    const int64 ldb = '@Trans_b' == 'N' ? k_full : m;
    int64 a_num = 0, b_num = 0;
    CHECK(n <= INT_MAX && k <= INT_MAX && m <= INT_MAX
          && lda <= INT_MAX && ldb <= INT_MAX
          && matmul_layout_detail::checked_mul_i64(as[0], as[1], a_num)
          && matmul_layout_detail::checked_mul_i64(bs[0], bs[1], b_num)
          && a_num == a->num && b_num == b->num)
        << "cublas_acc_matmul operand dimensions exceed cuBLAS/int64 ABI limits";
    const int64 a_span = '@Trans_a' == 'T' ? (m - 1) * lda + n : (n - 1) * lda + m;
    const int64 b_span = '@Trans_b' == 'T' ? (k - 1) * ldb + m : (m - 1) * ldb + k;
    CHECK(offset_a >= 0 && int64(offset_a) <= a_num - a_span
          && offset_b >= 0 && int64(offset_b) <= b_num - b_span)
        << "cublas_acc_matmul launch bounds violated:"
        << "n=" << n << "k=" << k << "m=" << m
        << "lda=" << lda << "ldb=" << ldb
        << "offset_a=" << offset_a << "a_span=" << a_span << "a->num=" << a->num
        << "offset_b=" << offset_b << "b_span=" << b_span << "b->num=" << b->num;

    const T alpha = 1.0f;
    const T beta  = 0.0f;
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    void* alpha_p = (void*)&alpha_f;
    void* beta_p = (void*)&beta_f;

    bool has_fp16 = a->dtype() == ns_float16
        || b->dtype() == ns_float16 || c->dtype() == ns_float16;
    bool has_bf16 = a->dtype() == ns_bfloat16
        || b->dtype() == ns_bfloat16 || c->dtype() == ns_bfloat16;
    bool has_fp64 = a->dtype() == ns_float64
        || b->dtype() == ns_float64 || c->dtype() == ns_float64;

    // a: [n,m], b: [m,k], c: [n,k]
    CublasGemmMode mode = cublas_gemm_mode(has_fp16, has_bf16, has_fp64);
    auto computeType = mode.compute;
    auto algo = mode.algo;
    if (mode.typed_alpha) {
        alpha_p = (void*)&alpha;
        beta_p = (void*)&beta;
    }
#if defined(IS_CUDA) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
    if (a->dtype() == ns_float32 && mode.tier != F32_HIGHEST) {
        const uint64_t elem = sizeof(float);
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(a->ptr<T>() + offset_a)
            | reinterpret_cast<uintptr_t>(b->ptr<T>() + offset_b)
            | reinterpret_cast<uintptr_t>(c->ptr<T>());
        const uint64_t ld_bytes = (static_cast<uint64_t>(lda) * elem)
            | (static_cast<uint64_t>(ldb) * elem)
            | (static_cast<uint64_t>(k) * elem);
        if ((ptr_bits & 15u) != 0 || (ld_bytes & 15u) != 0) {
            computeType = CUBLAS_COMPUTE_32F;
            algo = CUBLAS_GEMM_DEFAULT;
        }
    }
#endif
    LOGvvv << "cublas_acc_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(computeType)
        << "algo=" >> cublas_gemm_algo_name(algo);
    checkCudaErrors(cublasGemmEx(handle_,
        CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a,
        static_cast<int>(k), static_cast<int>(n), static_cast<int>(m), alpha_p,
        b->ptr<T>() + offset_b, get_dtype(b->dtype()), static_cast<int>(ldb),
        a->ptr<T>() + offset_a, get_dtype(a->dtype()), static_cast<int>(lda), beta_p,
        c->ptr<T>(), get_dtype(c->dtype()), static_cast<int>(k),
        computeType, algo));
}
#endif // JIT

} // jittor
