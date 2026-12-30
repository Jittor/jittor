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
#include "core/matmul_layout.h"
#include "cublas_matmul_op.h"
#include "cublas_wrapper.h"
#include "cublas_compute_type.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include <atomic>
#include "runtime/cuda_fast_ops.h"
#endif
#if defined(JIT_cuda) && !defined(IS_ROCM) && !defined(IS_COREX)
#include "cublas_row_product.h"
#endif
#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
#include <cublasLt.h>
#include "core/executor.h"
#include "runtime/backend_streams.h"
#include "runtime/device.h"
#include <map>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <unistd.h>
#else
#include <atomic>
#include <process.h>
#include <windows.h>
#endif
#include <tuple>
#endif

using namespace std;

namespace jittor {

#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
static inline bool cublas_cuda_sm80_or_newer() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> sm_major[64];
    int maj = sm_major[dev].load(std::memory_order_relaxed);
    if (maj == 0) {
        int attr_maj = 0;
        if (cudaDeviceGetAttribute(&attr_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        maj = attr_maj > 0 ? attr_maj : -1;
        sm_major[dev].store(maj, std::memory_order_relaxed);
    }
    return maj >= 8;
}

// Eligibility for precompiled streaming GEMV / SM80+ TensorCore small-M GEMM
// (`cuda_fast_gemv_16f` in gemm_sdpa.cu). Covers:
//  - M = 1..16 (any K >= 64 multiple of 8, N >= 64): saturates cold HBM (~810-860 GB/s)
//    and closes the M = 5..16 cuBLAS cliff.
//  - M = 17..32 on SM80+ (K <= 4096, N >= 2048): TensorCore m16n8k16 beats cuBLAS
//    on QKV/O/GateUp projections and vocab lm_head (while deep-K > 4096 uses short_gemm).
static inline bool cuda_fast_gemv_16f_eligible(int64 rows, int64 inner, int64 cols) {
    if (inner < 64 || (inner & 7) != 0 || cols < 64) return false;
    if (rows >= 1 && rows <= 16) return true;
    if (rows >= 17 && rows <= 32 && inner <= 4096 && cols >= 2048) {
        return cublas_cuda_sm80_or_newer();
    }
    return false;
}
#endif

#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX) && CUDART_VERSION >= 11000
static bool tune_bfloat16_product(int64 rows, int64 inner, int64 columns) {
    if (inner < 512 || columns < 512 || inner % 8 || columns % 8) return false;
    return rows >= 8 && rows <= 16384 && columns >= 1024;
}

static bool tune_wide_float32_projection(int64 rows, int64 inner, int64 columns) {
    return rows >= 512 && rows <= 2048 && inner >= 512 && columns >= 2048
        && columns / 2 >= inner;
}
#endif

#ifndef JIT

static auto make_cublas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto sum_axes = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");

static bool cublas_matmul_layout_supported(const Var* v, bool trans) noexcept {
    if (!v || v->shape.size() < 2) return false;
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    const auto layout = classify_matmul_2d_or_flat(v, trans);
    if (layout.dynamic_shape) return v->is_contiguous();
    if (!layout.valid || layout.ld > INT_MAX) return false;
    if (!v->is_contiguous()
            && (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16)
            && (v->storage_offset_bytes & 15) != 0)
        return false;
    return true;
#else
    return v->is_contiguous();
#endif
}

CublasMatmulOp::CublasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output)
    : CublasMatmulOp(a, b, trans_a, trans_b, fp32_output, nullptr) {}

CublasMatmulOp::CublasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b,
        bool fp32_output, Var* bias)
    : a(a), b(b), bias(bias), trans_a(trans_a), trans_b(trans_b) {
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
    USER_CHECK(!bias || (dtype == ns_float32 && bias->dtype() == ns_float32
                         && !fp32_output && !trans_a && trans_b))
        << "cuBLAS fused bias requires a float32 linear product";
    USER_CHECK(!fp32_output || dtype == ns_bfloat16)
        << "FP32 accumulator output requires BF16 compute operands, got" << dtype;
    auto at = cast_operand_to_compute_dtype(a, dtype);
    auto bt = cast_operand_to_compute_dtype(b, dtype);
    // Only materialize when the operand is actually non-contiguous AND its
    // strided layout cannot be consumed directly by cuBLAS. Guarding with
    // `!is_contiguous()` prevents infinite constructor forwarding when a dense
    // operand has an invalid rank or exceeds backend ABI bounds (handled by
    // infer_shape).
    if (!at && !a->is_contiguous() && a->shape.size() >= 2
            && !cublas_matmul_layout_supported(a, trans_a))
        at = contiguous_storage(a);
    if (!bt && !b->is_contiguous() && b->shape.size() >= 2
            && !cublas_matmul_layout_supported(b, trans_b))
        bt = contiguous_storage(b);
    VarPtr biast;
    if (bias && !bias->is_contiguous())
        biast = contiguous_storage(bias);
    if (at || bt || biast) {
        VarPtr cp;
        if (bias) {
            static auto make_biased = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>(
                "cublas_matmul");
            cp = make_biased(at ? at.ptr : a, bt ? bt.ptr : b, trans_a, trans_b, fp32_output,
                             biast ? biast.ptr : bias);
        } else {
            cp = make_cublas_matmul(at ? at.ptr : a, bt ? bt.ptr : b, trans_a, trans_b, fp32_output);
        }
        forward(cp);
        return;
    }
    c = create_output(nullptr, fp32_output ? ns_float32 : dtype);
}

VarPtr CublasMatmulOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index == 2 && bias) {
        NanoVector axes;
        for (uint axis = 0; axis + 1 < dout->shape.size(); ++axis)
            axes.push_back(axis);
        return sum_axes(dout, ns_add, axes, false);
    }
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
    VarPtr res;
    if (v_index == 0) {
        if (trans_a)
            res = make_cublas_matmul(other, dout, trans_b, 1, false);
        else
            res = make_cublas_matmul(dout, other, 0, trans_b^1, false);
    } else if (trans_b) {
        res = make_cublas_matmul(dout, other, 1, trans_a, false);
    } else {
        res = make_cublas_matmul(other, dout, trans_a^1, 0, false);
    }
    if (res && res->shape != v->shape)
        res = make_reshape(res, v->shape);
    return res;
}

// An operand of rank > 2 is the same buffer as its rank-2 flattening: a dense
// (or affine-pitched) row-major `(d0, .., dn-1, m)` is `(d0*..*dn-1, m)`, same
// pointer, same leading dimension. cuBLAS only ever sees the flattened extents,
// so accepting the higher rank here costs nothing at the kernel and saves the
// caller two pure view nodes per call -- `matmul` used to reshape into rank 2
// and back out, which was 64 of the 408 graph nodes in a transformer decode step.
void CublasMatmulOp::infer_shape() {
    USER_CHECKop(a->shape.size(),>=,2)
        << "cublas matmul requires rank-2 or higher input a, got rank " << a->shape.size();
    USER_CHECKop(b->shape.size(),>=,2)
        << "cublas matmul requires rank-2 or higher input b, got rank " << b->shape.size();
    // Every route (forward, backward, or direct op call) must present a layout
    // cuBLAS can read directly: dense/pitched row-major, dense/pitched
    // column-major (2D), or affine-flattenable rank>2 row-major.
    USER_CHECK(cublas_matmul_layout_supported(a, trans_a))
        << "cublas matmul needs a dense or BLAS-strided input a; got strides"
        << a->storage_strides << "for shape" << a->shape
        << "(call contiguous() first, or pass a BLAS-compatible view)";
    USER_CHECK(cublas_matmul_layout_supported(b, trans_b))
        << "cublas matmul needs a dense or BLAS-strided input b; got strides"
        << b->storage_strides << "for shape" << b->shape
        << "(call contiguous() first, or pass a BLAS-compatible view)";
    int64 an = 0, am = 0, bn = 0, bm = 0;
    CHECK(matmul_layout_detail::checked_flatten_2d_allow_dynamic(a->shape, an, am)
          && matmul_layout_detail::checked_flatten_2d_allow_dynamic(b->shape, bn, bm))
        << "cublas matmul flattened dimensions overflow int64";
    // after op(): n x m times m_ x k
    int64 n = an, m = am, m_ = bn, k = bm;
    if (trans_a) swap(n, m);
    if (trans_b) swap(m_, k);
    USER_CHECKop(m,==,m_)
        << "cublas matmul inner dimensions must match, but got " << m << " and " << m_;
    USER_CHECK(!bias || (bias->shape.size() == 1 && bias->shape[0] == k))
        << "cuBLAS bias must match the product's output columns";
    // Without a transpose the result's rows are a's leading axes, so they keep
    // their individual extents; with one they are a's last axis and the result
    // is rank 2. Either way the row count is `n`, which is what the kernel and
    // the allocation see.
    NanoVector cshape;
    if (!trans_a && a->shape.size() > 2) {
        // `push_back_check_overflow`, not `push_back`: NanoVector packs every
        // dimension into one 64-bit word and the bare push_back does not check
        // that budget.
        for (uint i = 0; i + 1 < a->shape.size(); ++i)
            cshape.push_back_check_overflow(a->shape[i]);
        cshape.push_back_check_overflow(k);
    } else {
        cshape.push_back_check_overflow(n);
        cshape.push_back_check_overflow(k);
    }
    CHECK(matmul_layout_detail::checked_output_size_ok(cshape, c->dsize()))
        << "cublas matmul output size overflows int64 for shape " << cshape;
    c->set_shape(cshape);
}

void CublasMatmulOp::run() {
    if (!c->num) return;
    if (!a->num || !b->num) {
        auto handle = cublas_bind_stream();
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle, &stream));
        checkCudaErrors(cudaMemsetAsync(c->mem_ptr, 0, c->size, stream));
        return;
    }

    const GemmProblem prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const MatmulOperandLayout la = classify_matmul_2d_or_flat(a, trans_a);
    const MatmulOperandLayout lb = classify_matmul_2d_or_flat(b, trans_b);
    CHECK(prob.valid && la.valid && lb.valid && la.ld <= INT_MAX && lb.ld <= INT_MAX
          && prob.rows <= INT_MAX && prob.inner <= INT_MAX && prob.columns <= INT_MAX)
        << "cublas_matmul operand layout or dimensions exceed cuBLAS ABI limits";
    const int64 n = prob.rows;
    const int64 m = prob.inner;
    const int64 k = prob.columns;
    const bool eff_ta = la.effective_transpose;
    const bool eff_tb = lb.effective_transpose;
    const int lda = static_cast<int>(la.ld);
    const int ldb = static_cast<int>(lb.ld);
    const auto dtype = a->dtype();
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    if (!bias && !eff_ta && eff_tb && c->is_stop_grad()
            && la.matrix_tight && lb.matrix_tight && c->is_contiguous()) {
        if (dtype == ns_float32 && c->dtype() == ns_float32
                && float32_matmul_tier() == F32_HIGHEST) {
            if (n == 1 && cuda_fast_row_product_f32(
                    a->ptr<float>(), b->ptr<float>(), c->ptr<float>(), m, k))
                return;
            if (n >= 2 && n <= 4 && m >= 64 && (m & 3) == 0 && k >= 64
                    && ((reinterpret_cast<uintptr_t>(a->mem_ptr) & 15u) == 0)
                    && ((reinterpret_cast<uintptr_t>(b->mem_ptr) & 15u) == 0)) {
                cuda_fast_gemv_f32(
                    static_cast<const float*>(a->mem_ptr),
                    static_cast<const float*>(b->mem_ptr),
                    nullptr, static_cast<float*>(c->mem_ptr),
                    n, k, m, nullptr);
                return;
            }
        }
        if ((dtype == ns_bfloat16 || dtype == ns_float16)
                && (c->dtype() == dtype || c->dtype() == ns_float32)
                && cuda_fast_gemv_16f_eligible(n, m, k)
                && ((reinterpret_cast<uintptr_t>(a->mem_ptr) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(b->mem_ptr) & 15u) == 0)) {
            cuda_fast_gemv_16f(
                a->mem_ptr, b->mem_ptr, c->mem_ptr,
                n, k, m,
                dtype == ns_bfloat16 ? 1 : 0,
                c->dtype() == ns_float32 ? 1 : 0,
                nullptr);
            return;
        }
    }
#endif
    auto handle = cublas_bind_stream();
    const auto mode = cublas_gemm_mode(dtype == ns_float16, dtype == ns_bfloat16, false);
    auto compute_type = mode.compute;
    auto algo = mode.algo;
#if defined(IS_CUDA) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
    if (dtype == ns_float32 && mode.tier != F32_HIGHEST) {
        const uint64_t elem = sizeof(float);
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(a->mem_ptr)
            | reinterpret_cast<uintptr_t>(b->mem_ptr)
            | reinterpret_cast<uintptr_t>(c->mem_ptr);
        const uint64_t ld_bytes = (static_cast<uint64_t>(lda) * elem)
            | (static_cast<uint64_t>(ldb) * elem)
            | (static_cast<uint64_t>(k) * elem);
        if ((ptr_bits & 15u) != 0 || (ld_bytes & 15u) != 0) {
            compute_type = CUBLAS_COMPUTE_32F;
            algo = CUBLAS_GEMM_DEFAULT;
        }
    }
#endif
    const float alpha = 1.0f, beta = 0.0f;
    LOGvvv << "cublas_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(compute_type)
        << "algo=" >> cublas_gemm_algo_name(algo);
    checkCudaErrors(cublasGemmEx(handle,
        eff_tb ? CUBLAS_OP_T : CUBLAS_OP_N, eff_ta ? CUBLAS_OP_T : CUBLAS_OP_N,
        static_cast<int>(k), static_cast<int>(n), static_cast<int>(m),
        &alpha, b->mem_ptr, get_dtype(b->dtype()), ldb,
        a->mem_ptr, get_dtype(dtype), lda, &beta,
        c->mem_ptr, get_dtype(c->dtype()), static_cast<int>(k),
        compute_type, algo));
}

void CublasMatmulOp::jit_prepare(JK& jk) {
    const GemmProblem prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const MatmulOperandLayout la = classify_matmul_2d_or_flat(a, trans_a);
    const MatmulOperandLayout lb = classify_matmul_2d_or_flat(b, trans_b);
    const bool eff_ta = la.valid ? la.effective_transpose : trans_a;
    const bool eff_tb = lb.valid ? lb.effective_transpose : trans_b;
    const bool packed = prob.valid && la.valid && lb.valid && la.matrix_tight && lb.matrix_tight;
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    // The cuBLAS ABI accepts opaque data pointers and runtime dtypes. Ordinary
    // unbiased products (and precompiled small-batch BF16/FP16/FP32 GEMVs) can
    // therefore use the precompiled relay without forming a JIT key.
    const auto dtype = a->dtype();
    if (!bias && (c->dtype() == dtype || (dtype == ns_bfloat16 && c->dtype() == ns_float32))) {
        if (dtype == ns_float16 || dtype == ns_bfloat16) {
            bool tune = false;
#if CUDART_VERSION >= 11000
            // The warmup selects a cuBLASLt algorithm before capture.
            // Both dense (trans_b=true) and tight column-major b views present
            // identical physical (eff_ta=N, eff_tb=T) descriptors to cuBLASLt.
            tune = packed && dtype == ns_bfloat16 && c->dtype() == dtype
                && !eff_ta && eff_tb && c->is_stop_grad()
                && prob.inner > 0
                && !cuda_fast_gemv_16f_eligible(prob.rows, prob.inner, prob.columns)
                && tune_bfloat16_product(prob.rows, prob.inner, prob.columns);
#endif
            if (!tune) return;
        }
        if (dtype == ns_float32) {
            if (float32_matmul_tier() != F32_HIGHEST) return;
            const bool short_batch = packed && !eff_ta && !eff_tb
                && prob.rows >= 64 && prob.rows <= 512
                && prob.columns >= 512 && prob.inner >= 2048;
            bool tune = short_batch;
#if CUDART_VERSION >= 11000
            tune = tune || (packed && !eff_ta && eff_tb && c->is_stop_grad()
                && tune_wide_float32_projection(prob.rows, prob.inner, prob.columns));
#endif
            if (!tune) return;
        }
    }
#endif
    jk << "«T:" << a->dtype();
    if (c->dtype() != a->dtype()) jk << "«Tc:" << c->dtype();
    jk << "«PhysTransA:" << (eff_ta ? 'T' : 'N');
    jk << "«PhysTransB:" << (eff_tb ? 'T' : 'N');
    jk << "«op:" << (a->dtype().dsize() == 2? 'H' : (a->dtype().dsize() == 4 ? 'S' : 'D'));
}

#else // JIT
#pragma clang diagnostic ignored "-Wtautological-compare"

#ifdef JIT_cuda
__global__ static void add_gemm_bias(float* output, const float* bias, int64 size, int64 columns) {
    for (int64 i = (int64)blockIdx.x * blockDim.x + threadIdx.x;
            i < size; i += (int64)gridDim.x * blockDim.x)
        output[i] += bias[i % columns];
}

static void launch_gemm_bias(float* output, const float* bias, int64 size, int64 columns) {
    if (size <= 0 || columns <= 0) return;
    const auto blocks = std::min<int64>(65535, (size + 255) / 256);
    add_gemm_bias<<<blocks, 256, 0, cuda_compute_stream(current_device())>>>(output, bias, size, columns);
    checkCudaErrors(cudaGetLastError());
}
#endif

#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
DECLARE_FLAG(string, cache_path);
namespace {

constexpr uint32_t kShortGemmDiskMagic = 0x53474D50u;
constexpr uint32_t kShortGemmDiskVersion = 2u;
struct ShortGemmPolicy {
    uint32_t version;
    int warmups;
    int repeats;
};

constexpr ShortGemmPolicy short_gemm_policy(int rows) {
    // Only the short-row budget changed in policy 2. Larger projections
    // still use the original one warmup and five timed launches.
    return rows <= 64 ? ShortGemmPolicy{2u, 2, 10} : ShortGemmPolicy{1u, 1, 5};
}

struct ShortGemmDiskRecord {
    uint32_t magic;
    uint32_t version;
    uint32_t policy_version;
    uint32_t reserved;
    size_t cublas_ver;
    size_t workspace_budget;
    int major;
    int minor;
    int sm_count;
    int m;
    int n;
    int k;
    int dtype;
    int trans_a;
    int has_bias;
    int selected;
    size_t bytes;
    cublasLtMatmulAlgo_t algo;
    uint64_t checksum;
};

static uint64_t short_gemm_record_checksum(const ShortGemmDiskRecord& rec) {
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&rec);
    const size_t len = offsetof(ShortGemmDiskRecord, checksum);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string short_gemm_cache_file(
        size_t cublas_ver, size_t workspace_budget, int major, int minor, int sm_count,
        int m, int n, int k, int dtype, bool transpose_a, bool has_bias) {
    if (cache_path.empty()) return "";
    std::string dir = cache_path;
    while (!dir.empty() && (dir.back() == '"' || dir.back() == '\'' || dir.back() == '/'))
        dir.pop_back();
    while (!dir.empty() && (dir.front() == '"' || dir.front() == '\''))
        dir.erase(dir.begin());
    if (dir.empty()) return "";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "/short_gemm_v%u_p%u_%zu_ws%zu_sm%d%d_%d_%d_%d_%d_%d_%d%d.bin",
        kShortGemmDiskVersion, short_gemm_policy(n).version, cublas_ver, workspace_budget,
        major, minor, sm_count, m, n, k, dtype,
        transpose_a ? 1 : 0, has_bias ? 1 : 0);
    return dir + buf;
}

static bool short_gemm_write_record_atomic(const std::string& cfile,
                                           const ShortGemmDiskRecord& rec) {
#ifndef _WIN32
    std::string tmpl = cfile + ".tmp.XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    int fd = ::mkstemp(path_buf.data());
    if (fd < 0) return false;
    const char* data = reinterpret_cast<const char*>(&rec);
    size_t remaining = sizeof(rec);
    bool ok = true;
    while (remaining > 0) {
        ssize_t n = ::write(fd, data, remaining);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        data += n;
        remaining -= static_cast<size_t>(n);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok || std::rename(path_buf.data(), cfile.c_str()) != 0) {
        ::unlink(path_buf.data());
        return false;
    }
    return true;
#else
    static std::atomic<uint64_t> win_seq{0};
    std::string tmp = cfile + ".tmp." + std::to_string(_getpid()) + "."
        + std::to_string(++win_seq);
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out.good()) return false;
    out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
    out.close();
    if (!out.good() || !MoveFileExA(tmp.c_str(), cfile.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
#endif
}

struct ShortGemmPlan {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algorithm{};
    size_t bytes = 0;
    bool selected = false;

    ~ShortGemmPlan() {
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};

bool short_gemm(cublasHandle_t blas, int m, int n, int k,
        const void* a, const void* b, void* c, cudaDataType_t dtype,
        bool transpose_a, const float* bias) {
    static std::map<std::tuple<int, int, int, int, int, bool, bool>, ShortGemmPlan> plans;
    static cublasLtHandle_t lt = nullptr;
    constexpr size_t workspace = 32 << 20;
    const float alpha = 1.f, beta = 0.f;
    const int cur_dev = current_device();
    cuda_assert_primary_context(cur_dev);
    const cudaStream_t stream = cuda_compute_stream(cur_dev);
    const auto key = std::make_tuple(cur_dev, m, n, k, dtype, transpose_a, bias != nullptr);
    auto found = plans.find(key);
    if (found == plans.end()) {
        cudaStreamCaptureStatus capture;
        checkCudaErrors(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone || plans.size() >= 256) return false;
        auto& plan = plans[key];
        if ((!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS)
                || cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS
                || cublasLtMatrixLayoutCreate(&plan.a, dtype,
                    transpose_a ? k : m, transpose_a ? m : k, transpose_a ? k : m) != CUBLAS_STATUS_SUCCESS
                || cublasLtMatrixLayoutCreate(&plan.b, dtype, k, n, k) != CUBLAS_STATUS_SUCCESS
                || cublasLtMatrixLayoutCreate(&plan.c, dtype, m, n, m) != CUBLAS_STATUS_SUCCESS)
            return false;
        const cublasOperation_t trans = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        checkCudaErrors(cublasLtMatmulDescSetAttribute(plan.operation,
            CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        if (bias) {
            const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            checkCudaErrors(cublasLtMatmulDescSetAttribute(plan.operation,
                CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
            checkCudaErrors(cublasLtMatmulDescSetAttribute(plan.operation,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        }
        cudaDeviceProp prop{};
        const int dev = current_device();
        checkCudaErrors(cudaGetDeviceProperties(&prop, dev));
        const size_t cublas_ver = cublasLtGetVersion();
        const auto policy = short_gemm_policy(n);
        const std::string cfile = short_gemm_cache_file(
            cublas_ver, workspace, prop.major, prop.minor, prop.multiProcessorCount,
            m, n, k, static_cast<int>(dtype), transpose_a, bias != nullptr);
        bool loaded_from_disk = false;
        if (!cfile.empty()) {
            ShortGemmDiskRecord rec;
            std::memset(&rec, 0, sizeof(rec));
            std::ifstream in(cfile, std::ios::binary);
            char extra = 0;
            if (in.good()
                    && in.read(reinterpret_cast<char*>(&rec), sizeof(rec)).good()
                    && in.gcount() == static_cast<std::streamsize>(sizeof(rec))
                    && !in.read(&extra, 1)
                    && rec.magic == kShortGemmDiskMagic
                    && rec.version == kShortGemmDiskVersion
                    && rec.policy_version == policy.version
                    && rec.reserved == 0u
                    && rec.checksum == short_gemm_record_checksum(rec)
                    && rec.cublas_ver == cublas_ver
                    && rec.workspace_budget == workspace
                    && rec.major == prop.major && rec.minor == prop.minor
                    && rec.sm_count == prop.multiProcessorCount
                    && rec.m == m && rec.n == n && rec.k == k
                    && rec.dtype == static_cast<int>(dtype)
                    && rec.trans_a == (transpose_a ? 1 : 0)
                    && rec.has_bias == (bias != nullptr ? 1 : 0)
                    && (rec.selected == 0 || rec.selected == 1)
                    && rec.bytes <= workspace) {
                if (rec.selected == 0) {
                    if (rec.bytes == 0) {
                        plan.selected = false;
                        plan.bytes = 0;
                        loaded_from_disk = true;
                    }
                } else {
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (cublasLtMatmulAlgoCheck(lt, plan.operation, plan.a, plan.b,
                                                plan.c, plan.c, &rec.algo, &chk) == CUBLAS_STATUS_SUCCESS
                            && chk.state == CUBLAS_STATUS_SUCCESS
                            && chk.workspaceSize <= workspace) {
                        plan.algorithm = rec.algo;
                        plan.bytes = chk.workspaceSize;
                        plan.selected = true;
                        loaded_from_disk = true;
                    }
                }
            }
        }
        if (!loaded_from_disk) {
        auto scratch = runtime_executor().alloc_temp(workspace);
        cublasLtMatmulPreference_t preference = nullptr;
        checkCudaErrors(cublasLtMatmulPreferenceCreate(&preference));
        const uint32_t alignment = 16;
        for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
            checkCudaErrors(cublasLtMatmulPreferenceSetAttribute(preference, attr,
                                                                 &alignment, sizeof(alignment)));
        checkCudaErrors(cublasLtMatmulPreferenceSetAttribute(preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &scratch.size, sizeof(scratch.size)));
        if (dtype == CUDA_R_16BF) {
            // Keep split-K partials in the FP32 accumulation type.
            const uint32_t schemes = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            checkCudaErrors(cublasLtMatmulPreferenceSetAttribute(preference,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &schemes, sizeof(schemes)));
        }
        cublasLtMatmulHeuristicResult_t candidates[32];
        int count = 0;
        auto status = cublasLtMatmulAlgoGetHeuristic(lt, plan.operation, plan.a, plan.b,
            plan.c, plan.c, preference, 32, candidates, &count);
        cublasLtMatmulPreferenceDestroy(preference);
        if (status != CUBLAS_STATUS_SUCCESS || !count) return false;

        cudaEvent_t start, end;
        checkCudaErrors(cudaEventCreate(&start));
        checkCudaErrors(cudaEventCreate(&end));
        auto measure = [&](auto launch) {
            for (int i = 0; i < policy.warmups; ++i)
                if (launch() != CUBLAS_STATUS_SUCCESS) return 1.e30f;
            checkCudaErrors(cudaEventRecord(start, stream));
            for (int repeat = 0; repeat < policy.repeats; ++repeat)
                if (launch() != CUBLAS_STATUS_SUCCESS) return 1.e30f;
            checkCudaErrors(cudaEventRecord(end, stream));
            checkCudaErrors(cudaEventSynchronize(end));
            float elapsed;
            checkCudaErrors(cudaEventElapsedTime(&elapsed, start, end));
            return elapsed;
        };
        float best = measure([&] {
            auto result = cublasGemmEx(blas, trans, CUBLAS_OP_N, m, n, k, &alpha,
                a, dtype, transpose_a ? k : m, b, dtype, k, &beta, c, dtype, m,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (result == CUBLAS_STATUS_SUCCESS && bias)
                launch_gemm_bias(static_cast<float*>(c), bias, (int64)m * n, m);
            return result;
        });
        for (int i = 0; i < count; ++i) {
            const auto& candidate = candidates[i];
            if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize > scratch.size)
                continue;
            float elapsed = measure([&] {
                return cublasLtMatmul(lt, plan.operation, &alpha, a, plan.a, b, plan.b, &beta,
                    c, plan.c, c, plan.c, &candidate.algo, scratch.ptr,
                    candidate.workspaceSize, stream);
            });
            if (elapsed < best * (dtype == CUDA_R_16BF ? 0.990f : 1.0f)) {
                best = elapsed;
                plan.algorithm = candidate.algo;
                plan.bytes = candidate.workspaceSize;
                plan.selected = true;
            }
        }
        checkCudaErrors(cudaEventDestroy(start));
        checkCudaErrors(cudaEventDestroy(end));
        if (!cfile.empty()) {
            ShortGemmDiskRecord rec;
            std::memset(&rec, 0, sizeof(rec));
            rec.magic = kShortGemmDiskMagic;
            rec.version = kShortGemmDiskVersion;
            rec.policy_version = policy.version;
            rec.reserved = 0u;
            rec.cublas_ver = cublas_ver;
            rec.workspace_budget = workspace;
            rec.major = prop.major;
            rec.minor = prop.minor;
            rec.sm_count = prop.multiProcessorCount;
            rec.m = m; rec.n = n; rec.k = k;
            rec.dtype = static_cast<int>(dtype);
            rec.trans_a = transpose_a ? 1 : 0;
            rec.has_bias = bias != nullptr ? 1 : 0;
            rec.selected = plan.selected ? 1 : 0;
            rec.bytes = plan.selected ? plan.bytes : 0;
            if (plan.selected) rec.algo = plan.algorithm;
            rec.checksum = short_gemm_record_checksum(rec);
            short_gemm_write_record_atomic(cfile, rec);
        }
        } // !loaded_from_disk
        found = plans.find(key);
    }
    const auto& plan = found->second;
    if (!plan.selected) return false;
    if (bias)
        checkCudaErrors(cublasLtMatmulDescSetAttribute(plan.operation,
            CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    auto scratch = runtime_executor().alloc_temp(plan.bytes);
    return cublasLtMatmul(lt, plan.operation, &alpha, a, plan.a, b, plan.b, &beta,
        c, plan.c, c, plan.c, &plan.algorithm, scratch.ptr, plan.bytes,
        stream) == CUBLAS_STATUS_SUCCESS;
}
} // namespace
#endif

void CublasMatmulOp::jit_run() {
    if (!c->num) return;
    // An empty contraction has a nonempty zero result. cuBLAS still checks
    // leading dimensions for K=0, so our zero-width buffers are not legal
    // GEMM operands. Initialize the result on the same compute stream.
    if (!a->num || !b->num) {
        auto handle = cublas_bind_stream();
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle, &stream));
        checkCudaErrors(cudaMemsetAsync(c->ptr<T>(), 0, c->size, stream));
#ifdef JIT_cuda
        if (bias) launch_gemm_bias(c->ptr<float>(), bias->ptr<float>(), c->num, bias->num);
#endif
        return;
    }
    const T alpha = 1.0f;
    const T beta  = 0.0f;
    const float alpha_f = 1.0f;
    const float beta_f  = 0.0f;
    void* alpha_p = (void*)&alpha_f;
    void* beta_p = (void*)&beta_f;

    // Logical dimensions come strictly from logical shapes and original
    // trans_a/trans_b; physical BLAS ops and leading dimensions come from
    // `classify_matmul_2d_or_flat`.
    const GemmProblem prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const MatmulOperandLayout la = classify_matmul_2d_or_flat(a, trans_a);
    const MatmulOperandLayout lb = classify_matmul_2d_or_flat(b, trans_b);
    CHECK(prob.valid && la.valid && lb.valid && la.ld <= INT_MAX && lb.ld <= INT_MAX
          && prob.rows <= INT_MAX && prob.inner <= INT_MAX && prob.columns <= INT_MAX)
        << "cublas_matmul operand layout or dimensions exceed cuBLAS ABI limits";
    const int64 n = prob.rows;
    const int64 m = prob.inner;
    const int64 k = prob.columns;
    const int lda = static_cast<int>(la.ld);
    const int ldb = static_cast<int>(lb.ld);
    const bool packed = la.matrix_tight && lb.matrix_tight && c->is_contiguous();
#if defined(JIT_cuda) && !defined(IS_ROCM) && !defined(IS_COREX)
    if (!bias && '@PhysTransA' == 'N' && '@PhysTransB' == 'T' && n == 1 && c->is_stop_grad()
            && a->dtype() == b->dtype() && a->dtype() == c->dtype()
            && packed) {
        if (a->dtype() == ns_bfloat16
                && row_product::launch<bfloat16>(a->ptr<bfloat16>(), b->ptr<bfloat16>(),
                    nullptr, c->ptr<bfloat16>(), m, k))
            return;
        if (a->dtype() == ns_float16
                && row_product::launch<float16>(a->ptr<float16>(), b->ptr<float16>(),
                    nullptr, c->ptr<float16>(), m, k))
            return;
    }
    if (!bias && '@PhysTransA' == 'N' && '@PhysTransB' == 'T' && n == 1 && c->is_stop_grad()
            && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && float32_matmul_tier() == F32_HIGHEST
            && packed
            && row_product::launch<float>(a->ptr<float>(), b->ptr<float>(),
                nullptr, c->ptr<float>(), m, k))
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
    // Precompiled int4-vectorized warp-reduction GEMV for small-batch
    // BF16/FP16 linear projections (M = 1..4, PhysTransA = N, PhysTransB = T).
    // cuBLAS dispatches tensor-core GEMM tiles here at ~418 GB/s; direct GEMV
    // saturates memory bandwidth (~850-900 GB/s) with exact FP32 accumulation
    // and native CUDA graph capture compatibility.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!bias && '@PhysTransA' == 'N' && '@PhysTransB' == 'T' && packed
        && k >= 64 && m >= 64
        && a->dtype() == b->dtype()
        && ((reinterpret_cast<uintptr_t>(a->mem_ptr) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(b->mem_ptr) & 15u) == 0)) {
#if !defined(IS_ROCM)
        if ((a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
            && (c->dtype() == a->dtype() || c->dtype() == ns_float32)
            && cuda_fast_gemv_16f_eligible(n, m, k)) {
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
#else
        if (n >= 1 && n <= 4 && (m & 7) == 0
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
#endif
        if (n >= 1 && n <= 4 && (m & 3) == 0 && a->dtype() == ns_float32 && c->dtype() == ns_float32) {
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
    if (!bias && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
        && packed
        && n >= 256 && m >= 1 && m <= 8 && k >= 1 && k <= 8) {
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle_, &stream));
        cuda_fast_tiny_matmul_f32(
            static_cast<const float*>(a->mem_ptr),
            static_cast<const float*>(b->mem_ptr),
            static_cast<float*>(c->mem_ptr),
            n, m, k, '@PhysTransA' == 'T' ? 1 : 0, '@PhysTransB' == 'T' ? 1 : 0,
            static_cast<void*>(stream));
        return;
    }
#endif
    // a: [n,m], b: [m,k], c: [n,k]
    CublasGemmMode mode = cublas_gemm_mode(has_fp16, has_bf16, has_fp64, c->dtype().is_complex());
    auto computeType = mode.compute;
    auto algo = mode.algo;
#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
    if ((a->dtype() == ns_float32 || a->dtype() == ns_complex64)
            && a->dtype() == b->dtype() && c->dtype() == a->dtype()
            && mode.tier != F32_HIGHEST) {
        const uint64_t elem = static_cast<uint64_t>(a->dtype().dsize());
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(a->mem_ptr)
            | reinterpret_cast<uintptr_t>(b->mem_ptr)
            | reinterpret_cast<uintptr_t>(c->mem_ptr);
        const uint64_t ld_bytes = (static_cast<uint64_t>(lda) * elem)
            | (static_cast<uint64_t>(ldb) * elem)
            | (static_cast<uint64_t>(k) * elem);
        if ((ptr_bits & 15u) != 0 || (ld_bytes & 15u) != 0) {
            computeType = CUBLAS_COMPUTE_32F;
            algo = CUBLAS_GEMM_DEFAULT;
        }
    }
#endif
    if (mode.typed_alpha) {
        alpha_p = (void*)&alpha;
        beta_p = (void*)&beta;
    }
    LOGvvv << "cublas_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(computeType)
        << "algo=" >> cublas_gemm_algo_name(algo);
#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
    // A wide matrix times a short batch can leave cuBLAS' default tile
    // underutilized. Compare cuBLASLt's candidates while warming the shape.
    bool tune_fp32 = packed && ('@PhysTransB' == 'N' || bias) && n >= 64 && n <= 512
        && k >= 512 && m >= (bias ? 512 : 2048);
#if !defined(IS_COREX)
    tune_fp32 = tune_fp32 || (packed && '@PhysTransB' == 'T' && !bias && c->is_stop_grad()
        && tune_wide_float32_projection(n, m, k));
#endif
    if (tune_fp32 && !backend_deterministic_algorithms_enabled()
            && '@PhysTransA' == 'N' && mode.tier == F32_HIGHEST
            && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && ((reinterpret_cast<uintptr_t>(a->mem_ptr) | reinterpret_cast<uintptr_t>(b->mem_ptr)
                 | reinterpret_cast<uintptr_t>(c->mem_ptr)
                 | (bias ? reinterpret_cast<uintptr_t>(bias->mem_ptr) : 0)) & 15) == 0
            && short_gemm(handle_, k, n, m, b->ptr<float>(), a->ptr<float>(), c->ptr<float>(),
                          CUDA_R_32F, '@PhysTransB' == 'T', bias ? bias->ptr<float>() : nullptr))
        return;
#if !defined(IS_COREX)
    if (!backend_deterministic_algorithms_enabled()
            && packed && '@PhysTransA' == 'N' && '@PhysTransB' == 'T' && !bias && c->is_stop_grad()
            && a->dtype() == ns_bfloat16 && b->dtype() == ns_bfloat16 && c->dtype() == ns_bfloat16
            && tune_bfloat16_product(n, m, k)
            && ((reinterpret_cast<uintptr_t>(a->mem_ptr) | reinterpret_cast<uintptr_t>(b->mem_ptr)
                 | reinterpret_cast<uintptr_t>(c->mem_ptr)) & 15) == 0
            && short_gemm(handle_, k, n, m, b->ptr<void>(), a->ptr<void>(), c->ptr<void>(),
                          CUDA_R_16BF, true, nullptr))
        return;
#endif
#endif
    checkCudaErrors(cublasGemmEx(handle_,
        CUBLAS_OP_@PhysTransB, CUBLAS_OP_@PhysTransA,
        static_cast<int>(k), static_cast<int>(n), static_cast<int>(m), alpha_p,
        b->ptr<T>(), get_dtype(b->dtype()), ldb,
        a->ptr<T>(), get_dtype(a->dtype()), lda, beta_p,
        c->ptr<T>(), get_dtype(c->dtype()), static_cast<int>(k),
        computeType, algo));
#ifdef JIT_cuda
    if (bias) launch_gemm_bias(c->ptr<float>(), bias->ptr<float>(), c->num, k);
#endif
    // checkCudaErrors(cublas@op@@gemm(handle_, 
    // CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a, 
    // k, n, m, &alpha, 
    // b->ptr<T>(), '@Trans_b' == 'N' ? k : m, 
    // a->ptr<T>(), '@Trans_a' == 'N' ? m : n, &beta, 
    // c->ptr<T>(), k));

    
}
#endif // JIT

} // jittor
