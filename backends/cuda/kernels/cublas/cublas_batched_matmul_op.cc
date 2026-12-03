// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Meng-Hao Guo <guomenghao1997@gmail.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************


// cublas_batched_matmul_op.cc
#include "core/var.h"
#include "core/executor.h"
#include <climits>

#include "cublas_batched_matmul_op.h"
#include "cublas_wrapper.h"
#include "cublas_compute_type.h"
#include "runtime/cuda_fast_ops.h"
#if defined(JIT_cuda) && !defined(IS_ROCM) && !defined(IS_COREX)
#include "cublas_row_product.h"
#endif

using namespace std;

namespace jittor {

#ifndef JIT

static auto make_batched_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, float, bool>(
    "cublas_batched_matmul");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");

static bool supports_pitched_matrices(Var* value) {
#ifdef IS_ROCM
    return false;
#else
    // Each matrix has unit column stride and its own leading dimension.
    // Independent batch pointers address both batch axes without a copy.
    return value->dtype() == ns_float32 && value->shape.size() == 4
        && value->num >= (1 << 18) && value->storage_stride(3) == 1
        && value->storage_stride(2) >= value->shape[3]
        && value->storage_stride(2) <= INT_MAX
        && value->storage_stride(0) >= 0 && value->storage_stride(1) >= 0;
#endif
}

static bool is_sequence_major(Var* value) {
    if (value->is_contiguous() || !supports_pitched_matrices(value)) return false;
    const auto& shape = value->shape;
    return value->storage_stride(1) == shape[3]
        && value->storage_stride(2) == shape[1] * shape[3]
        && value->storage_stride(0) == shape[2] * value->storage_stride(2);
}

CublasBatchedMatmulOp::CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b)
    : CublasBatchedMatmulOp(a, b, trans_a, trans_b, 1.0f) {}

CublasBatchedMatmulOp::CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, float alpha)
    : CublasBatchedMatmulOp(a, b, trans_a, trans_b, alpha, false) {}

CublasBatchedMatmulOp::CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b,
        float alpha, bool sequence_major_output)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b), alpha(alpha),
      sequence_major_output(sequence_major_output) {
    // TODO: support int8 * int8
    bool complex_pair = a->dtype().is_complex() || b->dtype().is_complex();
    USER_CHECK((a->dtype().is_float() && b->dtype().is_float())
               || (complex_pair && a->dtype() == b->dtype()))
        << "cublas batched matmul requires floating-point inputs (float16/float32/float64) or"
           " two operands of one complex dtype (complex64/complex128), but got a:"
        << a->dtype() << "b:" << b->dtype();
    // TODO: support diffrent input type
    USER_CHECK(a->dtype().dsize() == b->dtype().dsize())
        << "matmul inputs must have the same dtype, but got a:" << a->dtype() << "b:" << b->dtype();
    // Same as the 2-D cuBLAS op: the output takes the dtype the shared
    // inference selects (which honours the amp register) and the operands are
    // cast to it, rather than the operands' dtype ignoring amplification.
    auto dtype = dtype_infer(a->ns, b->ns);
    auto at = cast_operand_to_compute_dtype(a, dtype);
    auto bt = cast_operand_to_compute_dtype(b, dtype);
    if (!at && !a->is_contiguous() && !supports_pitched_matrices(a))
        at = contiguous_storage(a);
    if (!bt && !b->is_contiguous() && !supports_pitched_matrices(b))
        bt = contiguous_storage(b);
    if (at || bt) {
        auto cp = make_batched_matmul(at ? at.ptr : a, bt ? bt.ptr : b,
                                      trans_a, trans_b, alpha, sequence_major_output);
        forward(cp);
        return;
    }
    c = create_output(nullptr, dtype);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
}


VarPtr CublasBatchedMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // a [b,n,m] b [b,m,k], c[b,n,k]
    // c = alpha * a*b
    // As in CublasMatmulOp::grad: a promoted consumer can hand back a float32
    // cotangent for a half/bf16 product; match the saved operand's dtype.
    VarPtr dout_cast = cast_operand_to_compute_dtype(dout, (v_index == 0 ? b : a)->dtype());
    if (dout_cast) dout = dout_cast.ptr;
    // Complex: the other operand enters conjugated (dA = dC op(B)^H,
    // dB = op(A)^H dC), exactly as in CublasMatmulOp::grad.
    Var* other = v_index == 0 ? b : a;
    VarPtr other_conj;
    if (other->dtype().is_complex()) {
        other_conj = make_unary(other, ns_conj);
        other = other_conj.ptr;
    }
    // Match the saved interleaved operand's layout so its transpose backward
    // can feed the preceding projection with a dense view.
    const bool sequence_major = is_sequence_major(v);
    if (v_index == 0) {
        if (trans_a)
            return make_batched_matmul(other, dout, trans_b, 1, alpha, sequence_major);
        else
            // da = dc*b^T
            return make_batched_matmul(dout, other, 0, trans_b^1, alpha, sequence_major);
    } else {
        if (trans_b)
            return make_batched_matmul(dout, other, 1, trans_a, alpha, sequence_major);
        else
            // db = a^T*dc
            return make_batched_matmul(other, dout, trans_a^1, 0, alpha, sequence_major);
    }
}

void CublasBatchedMatmulOp::infer_shape(){
    auto adim = a->shape.size();
    auto bdim = b->shape.size();
    USER_CHECKop(adim,>=,3)
        << "cublas batched matmul requires rank >= 3 for input a, got " << adim;
    USER_CHECKop(bdim,>=,3)
        << "cublas batched matmul requires rank >= 3 for input b, got " << bdim;
    USER_CHECKop(adim,==,bdim)
        << "cublas batched matmul inputs must have the same rank, got " << adim
        << " and " << bdim;

    auto n = a->shape[adim-2], m = a->shape[adim-1];
    auto m_ = b->shape[adim-2], k = b->shape[adim-1];

    NanoVector c_shape;

    for (int i=0; i<adim-2; i++) {
        USER_CHECKop(a->shape[i],==,b->shape[i])
            << "cublas batched matmul batch dimensions must match at axis " << i
            << ", got " << a->shape[i] << " and " << b->shape[i];
        c_shape.push_back(a->shape[i]);
    }
    if (trans_a) {
        swap(n, m);
    }
    if (trans_b) {
        swap(m_, k);
    }
    USER_CHECKop(m,==,m_)
        << "cublas batched matmul inner dimensions must match, but got " << m
        << " and " << m_;
    c_shape.push_back(n);
    c_shape.push_back(k);

    c->set_shape(c_shape);
#ifndef IS_ROCM
    if (sequence_major_output && c_shape.size() == 4 && c->dtype() == ns_float32)
        c->set_storage_strides(vector<int64>{c_shape[1] * n * k, k, c_shape[1] * k, 1});
#endif
}

void CublasBatchedMatmulOp::run() {
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    if (!c->num) return;
    if (!a->num || !b->num) {
        auto handle = cublas_bind_stream();
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle, &stream));
        checkCudaErrors(cudaMemsetAsync(c->mem_ptr, 0, c->size, stream));
        return;
    }

    const auto& as = a->shape;
    const auto& bs = b->shape;
    const int rank = as.size();
    const auto a_rows = as[rank - 2], a_cols = as[rank - 1];
    const auto b_rows = bs[rank - 2], b_cols = bs[rank - 1];
    const auto rows = trans_a ? a_cols : a_rows;
    const auto inner = trans_a ? a_rows : a_cols;
    const auto columns = trans_b ? b_rows : b_cols;
    const auto batches = a->num / (a_rows * a_cols);
    const auto mode = cublas_gemm_mode(false, false, false);
    if (!trans_a && trans_b && rows == 1 && alpha == 1.0f && c->is_stop_grad()
            && mode.tier == F32_HIGHEST
            && cuda_fast_row_product_f32(a->ptr<float>(), b->ptr<float>(), c->ptr<float>(),
                                         inner, columns, batches))
        return;

    const float beta = 0.0f;
    checkCudaErrors(cublasGemmStridedBatchedEx(cublas_bind_stream(),
        trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
        columns, rows, inner, &alpha,
        b->mem_ptr, CUDA_R_32F, b_cols, b_rows * b_cols,
        a->mem_ptr, CUDA_R_32F, a_cols, a_rows * a_cols, &beta,
        c->mem_ptr, CUDA_R_32F, columns, rows * columns,
        batches, mode.compute, mode.algo));
#endif
}

void CublasBatchedMatmulOp::jit_prepare(JK& jk) {
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    // The strided cuBLAS call and the vectorized row kernel both accept dense
    // operands without code generation. Matrix-pointer setup for pitched
    // operands remains in the JIT implementation.
    if (a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && a->is_contiguous() && b->is_contiguous() && c->is_contiguous())
        return;
#endif
    // Alpha is read from the op instance, so different scales share this kernel.
    jk << "«T:" << a->dtype();
    jk << "«Trans_a:" << (trans_a ? 'T' : 'N');
    jk << "«Trans_b:" << (trans_b ? 'T' : 'N');
    jk << "«op:" << (a->dtype().dsize() == 2? 'H' : (a->dtype().dsize() == 4 ? 'S' : 'D'));
}

#else // JIT
#ifdef JIT_cuda

#ifndef IS_ROCM
template<class Element>
__global__ static void batched_matrix_pointers(
        Element** a_ptrs, Element** b_ptrs, Element** c_ptrs, Element* a, Element* b, Element* c,
        int count, int inner_batches, int64 a_outer, int64 a_inner,
        int64 b_outer, int64 b_inner, int64 c_outer, int64 c_inner) {
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= count) return;
    int outer = batch / inner_batches;
    int inner = batch % inner_batches;
    a_ptrs[batch] = a + outer * a_outer + inner * a_inner;
    b_ptrs[batch] = b + outer * b_outer + inner * b_inner;
    c_ptrs[batch] = c + outer * c_outer + inner * c_inner;
}
#endif

#pragma clang diagnostic ignored "-Wtautological-compare"
void CublasBatchedMatmulOp::jit_run() {
    if (!c->num) return;
    // Zero inner dimensions need a zero fill, not a GEMM with invalid
    // leading dimensions. Use the bound stream so dependent ops see it.
    if (!a->num || !b->num) {
        auto handle = cublas_bind_stream();
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle, &stream));
        checkCudaErrors(cudaMemsetAsync(c->ptr<T>(), 0, c->size, stream));
        return;
    }
    const float alpha_f = alpha;
    const float beta_f  = 0.0f;
    const T alpha_t = T(alpha_f);
    const T beta_t = T(beta_f);
    const void* alpha_p = &alpha_f;
    const void* beta_p = &beta_f;

    const auto& as = a->shape;
    const auto& bs = b->shape;
    auto adim = as.size();
    auto batch_size = as[0];
    for (int i=1; i<adim-2; i++)
        batch_size *= as[i];
    auto n = as[adim-2];
    auto m = as[adim-1];
    auto k = bs[adim-1];
    if ('@Trans_a'=='T') {
        n = as[adim-1];
        m = as[adim-2];
    }
    if ('@Trans_b'=='T') {
        k = bs[adim-2];
    }
#if !defined(IS_ROCM) && !defined(IS_COREX)
    if ('@Trans_a' == 'N' && '@Trans_b' == 'T' && n == 1 && alpha_f == 1.0f && c->is_stop_grad()
            && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && float32_matmul_tier() == F32_HIGHEST
            && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()
            && row_product::launch<float, false, true>(a->ptr<float>(), b->ptr<float>(),
                nullptr, c->ptr<float>(), m, k, batch_size))
        return;
#endif
    auto handle_ = cublas_bind_stream();
    bool has_fp16 = a->dtype() == ns_float16
        || b->dtype() == ns_float16 || c->dtype() == ns_float16;
    bool has_bf16 = a->dtype() == ns_bfloat16
        || b->dtype() == ns_bfloat16 || c->dtype() == ns_bfloat16;
    bool has_fp64 = a->dtype() == ns_float64
        || b->dtype() == ns_float64 || c->dtype() == ns_float64
        || c->dtype() == ns_complex128;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (alpha == 1.0f
        && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
        && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()) {
        const bool small_3x3 = (batch_size >= 64 && n <= 4 && m <= 4 && k <= 4);
        const bool tiny_k = (batch_size <= 65535 && m <= 4 && k >= 32
                             && ((k + 127) / 128) <= 65535 && ((n + 7) / 8) <= 65535);
        const bool tiny_n = (batch_size <= 65535 && k <= 4 && m <= 256 && n >= 32
                             && ((n + 255) / 256) <= 65535);
        if (small_3x3 || tiny_k || tiny_n) {
            cudaStream_t stream;
            checkCudaErrors(cublasGetStream(handle_, &stream));
            cuda_fast_tiny_bmm_f32(
                static_cast<const float*>(a->mem_ptr),
                static_cast<const float*>(b->mem_ptr),
                static_cast<float*>(c->mem_ptr),
                batch_size, n, m, k,
                '@Trans_a' == 'T' ? 1 : 0, '@Trans_b' == 'T' ? 1 : 0,
                static_cast<void*>(stream));
            return;
        }
    }
#endif
    // a: [b,n,m], b: [b,m,k], c: [b,n,k]
    CublasGemmMode mode = cublas_gemm_mode(has_fp16, has_bf16, has_fp64, c->dtype().is_complex());
    auto computeType = mode.compute;
    auto algo = mode.algo;
    if (mode.typed_alpha) {
        alpha_p = &alpha_t;
        beta_p = &beta_t;
    }
    LOGvvv << "cublas_batched_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(computeType)
        << "algo=" >> cublas_gemm_algo_name(algo);
#ifndef IS_ROCM
    if (!a->is_contiguous() || !b->is_contiguous() || !c->is_contiguous()) {
        const auto lda = a->is_contiguous() ? as[3] : a->storage_stride(2);
        const auto ldb = b->is_contiguous() ? bs[3] : b->storage_stride(2);
        const auto ldc = c->is_contiguous() ? k : c->storage_stride(2);
#if CUDART_VERSION >= 11000
        // The FAST modes require aligned matrix pointers for an eight-wide
        // contraction. Use FP32 math if a view or the output pitch breaks it.
        if (mode.tier != F32_HIGHEST && m % 8 == 0
                && ((reinterpret_cast<uintptr_t>(a->mem_ptr)
                        | reinterpret_cast<uintptr_t>(b->mem_ptr)
                        | reinterpret_cast<uintptr_t>(c->mem_ptr)) % 16
                    || (a->storage_stride(0) | a->storage_stride(1)
                        | b->storage_stride(0) | b->storage_stride(1)
                        | c->storage_stride(0) | c->storage_stride(1)) % 4)) {
            computeType = CUBLAS_COMPUTE_32F;
            algo = CUBLAS_GEMM_DEFAULT;
        }
#endif
        auto pointers = runtime_executor().alloc_temp(3 * sizeof(T*) * batch_size);
        auto** a_ptrs = static_cast<T**>(pointers.ptr);
        auto** b_ptrs = a_ptrs + batch_size;
        auto** c_ptrs = b_ptrs + batch_size;
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle_, &stream));
        batched_matrix_pointers<<<(batch_size + 127) / 128, 128, 0, stream>>>(
            a_ptrs, b_ptrs, c_ptrs, a->ptr<T>(), b->ptr<T>(), c->ptr<T>(),
            batch_size, as[1], a->storage_stride(0), a->storage_stride(1),
            b->storage_stride(0), b->storage_stride(1),
            c->storage_stride(0), c->storage_stride(1));
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cublasGemmBatchedEx(handle_,
            CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a,
            k, n, m, alpha_p,
            reinterpret_cast<const void* const*>(b_ptrs), get_dtype(b->dtype()), ldb,
            reinterpret_cast<const void* const*>(a_ptrs), get_dtype(a->dtype()), lda,
            beta_p, reinterpret_cast<void**>(c_ptrs), get_dtype(c->dtype()), ldc,
            batch_size, computeType, algo));
        return;
    }
#endif
    checkCudaErrors(cublasGemmStridedBatchedEx(handle_,
    CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a,
    k, n, m, alpha_p,
    b->ptr<T>(),get_dtype(b->dtype()), '@Trans_b' == 'N' ? k : m, k * m, 
    a->ptr<T>(),get_dtype(a->dtype()), '@Trans_a' == 'N' ? m : n, n * m, beta_p,
    c->ptr<T>(),get_dtype(c->dtype()), k, k * n,
    batch_size,computeType,algo));
}
#endif
#endif // JIT

} // jittor
