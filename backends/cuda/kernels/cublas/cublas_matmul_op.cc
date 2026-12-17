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
#if defined(JIT_cuda) && !defined(IS_ROCM) && !defined(IS_COREX)
#include "cublas_row_product.h"
#endif
#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
#include <cublasLt.h>
#include "core/executor.h"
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
    if (!at && !a->is_contiguous())
        at = contiguous_storage(a);
    if (!bt && !b->is_contiguous())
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
    USER_CHECK(!bias || (bias->shape.size() == 1 && bias->shape[0] == k))
        << "cuBLAS bias must match the product's output columns";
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

void CublasMatmulOp::run() {
    if (!c->num) return;
    if (!a->num || !b->num) {
        auto handle = cublas_bind_stream();
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle, &stream));
        checkCudaErrors(cudaMemsetAsync(c->mem_ptr, 0, c->size, stream));
        return;
    }

    int64 a_rows, a_cols, b_rows, b_cols;
    flatten_2d(a->shape, a_rows, a_cols);
    flatten_2d(b->shape, b_rows, b_cols);
    const int64 n = trans_a ? a_cols : a_rows;
    const int64 m = trans_a ? a_rows : a_cols;
    const int64 k = trans_b ? b_rows : b_cols;
    const auto dtype = a->dtype();
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    if (!bias && !trans_a && trans_b && c->is_stop_grad()
            && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()) {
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
                && n >= 1 && n <= 4 && m >= 64 && (m & 7) == 0 && k >= 64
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
    const float alpha = 1.0f, beta = 0.0f;
    LOGvvv << "cublas_matmul algo select:"
        << "precision=" >> float32_precision_tier_name(mode.tier)
        << "computeType=" >> cublas_compute_type_name(mode.compute)
        << "algo=" >> cublas_gemm_algo_name(mode.algo);
    checkCudaErrors(cublasGemmEx(handle,
        trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
        k, n, m, &alpha, b->mem_ptr, get_dtype(b->dtype()), b_cols,
        a->mem_ptr, get_dtype(dtype), a_cols, &beta,
        c->mem_ptr, get_dtype(c->dtype()), k, mode.compute, mode.algo));
}

void CublasMatmulOp::jit_prepare(JK& jk) {
#if defined(IS_CUDA) && !defined(IS_ROCM) && !defined(IS_COREX)
    // The cuBLAS ABI accepts opaque data pointers and runtime dtypes. Ordinary
    // unbiased products (and precompiled small-batch BF16/FP16/FP32 GEMVs) can
    // therefore use the precompiled relay without forming a JIT key.
    const auto dtype = a->dtype();
    if (!bias && (c->dtype() == dtype || (dtype == ns_bfloat16 && c->dtype() == ns_float32))) {
        if (dtype == ns_float16 || dtype == ns_bfloat16) {
            const auto inner = a->shape[a->shape.size() - 1];
            const auto columns = b->shape[0];
            bool tune = false;
#if CUDART_VERSION >= 11000
            // The warmup selects a cuBLASLt algorithm before capture.
            tune = dtype == ns_bfloat16 && c->dtype() == dtype
                && !trans_a && trans_b && c->is_stop_grad()
                && inner > 0 && tune_bfloat16_product(a->num / inner, inner, columns);
#endif
            if (!tune) return;
        }
        if (dtype == ns_float32) {
            if (float32_matmul_tier() != F32_HIGHEST) return;
            int64 a_rows, a_cols, b_rows, b_cols;
            flatten_2d(a->shape, a_rows, a_cols);
            flatten_2d(b->shape, b_rows, b_cols);
            const bool short_batch = !trans_a && !trans_b
                && a_rows >= 64 && a_rows <= 512 && b_cols >= 512 && a_cols >= 2048;
            bool tune = short_batch;
#if CUDART_VERSION >= 11000
            tune = tune || (!trans_a && trans_b && c->is_stop_grad()
                && tune_wide_float32_projection(a_rows, a_cols, b_rows));
#endif
            if (!tune) return;
        }
    }
#endif
    jk << "«T:" << a->dtype();
    if (c->dtype() != a->dtype()) jk << "«Tc:" << c->dtype();
    jk << "«Trans_a:" << (trans_a ? 'T' : 'N');
    jk << "«Trans_b:" << (trans_b ? 'T' : 'N');
    jk << "«op:" << (a->dtype().dsize() == 2? 'H' : (a->dtype().dsize() == 4 ? 'S' : 'D'));
}

#else // JIT
#pragma clang diagnostic ignored "-Wtautological-compare"

#ifdef JIT_cuda
__global__ static void add_gemm_bias(float* output, const float* bias, int64 size, int columns) {
    for (int64 i = (int64)blockIdx.x * blockDim.x + threadIdx.x;
            i < size; i += (int64)gridDim.x * blockDim.x)
        output[i] += bias[i % columns];
}

static void launch_gemm_bias(float* output, const float* bias, int64 size, int columns) {
    const auto blocks = std::min<int64>(65535, (size + 255) / 256);
    add_gemm_bias<<<blocks, 256, 0, cudaStreamPerThread>>>(output, bias, size, columns);
    checkCudaErrors(cudaGetLastError());
}
#endif

#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
DECLARE_FLAG(string, cache_path);
namespace {

constexpr uint32_t kShortGemmDiskMagic = 0x53474D50u;
constexpr uint32_t kShortGemmDiskVersion = 2u;
constexpr uint32_t kShortGemmPolicyVersion = 1u; // 32 candidates, 5 timed repeats, 0.990f BF16 / 1.0f FP32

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
        kShortGemmDiskVersion, kShortGemmPolicyVersion, cublas_ver, workspace_budget,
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
    const auto key = std::make_tuple(current_device(), m, n, k, dtype, transpose_a, bias != nullptr);
    auto found = plans.find(key);
    if (found == plans.end()) {
        cudaStreamCaptureStatus capture;
        checkCudaErrors(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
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
                    && rec.policy_version == kShortGemmPolicyVersion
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
            if (launch() != CUBLAS_STATUS_SUCCESS) return 1.e30f;
            checkCudaErrors(cudaEventRecord(start, cudaStreamPerThread));
            for (int repeat = 0; repeat < 5; ++repeat)
                if (launch() != CUBLAS_STATUS_SUCCESS) return 1.e30f;
            checkCudaErrors(cudaEventRecord(end, cudaStreamPerThread));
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
                    candidate.workspaceSize, cudaStreamPerThread);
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
            rec.policy_version = kShortGemmPolicyVersion;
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
        cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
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
#if defined(JIT_cuda) && !defined(IS_ROCM) && !defined(IS_COREX)
    if (!bias && '@Trans_a' == 'N' && '@Trans_b' == 'T' && n == 1 && c->is_stop_grad()
            && a->dtype() == b->dtype() && a->dtype() == c->dtype()
            && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()) {
        if (a->dtype() == ns_bfloat16
                && row_product::launch<bfloat16>(a->ptr<bfloat16>(), b->ptr<bfloat16>(),
                    nullptr, c->ptr<bfloat16>(), m, k))
            return;
        if (a->dtype() == ns_float16
                && row_product::launch<float16>(a->ptr<float16>(), b->ptr<float16>(),
                    nullptr, c->ptr<float16>(), m, k))
            return;
    }
    if (!bias && '@Trans_a' == 'N' && '@Trans_b' == 'T' && n == 1 && c->is_stop_grad()
            && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && float32_matmul_tier() == F32_HIGHEST
            && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()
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
    // BF16/FP16 linear projections (M = 1..4, Trans_a = N, Trans_b = T).
    // cuBLAS dispatches tensor-core GEMM tiles here at ~418 GB/s; direct GEMV
    // saturates memory bandwidth (~850-900 GB/s) with exact FP32 accumulation
    // and native CUDA graph capture compatibility.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!bias && '@Trans_a' == 'N' && '@Trans_b' == 'T'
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
    if (!bias && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
        && a->is_contiguous() && b->is_contiguous() && c->is_contiguous()
        && n >= 256 && m >= 1 && m <= 8 && k >= 1 && k <= 8) {
        cudaStream_t stream;
        checkCudaErrors(cublasGetStream(handle_, &stream));
        cuda_fast_tiny_matmul_f32(
            static_cast<const float*>(a->mem_ptr),
            static_cast<const float*>(b->mem_ptr),
            static_cast<float*>(c->mem_ptr),
            n, m, k, '@Trans_a' == 'T' ? 1 : 0, '@Trans_b' == 'T' ? 1 : 0,
            static_cast<void*>(stream));
        return;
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
#if defined(JIT_cuda) && !defined(IS_ROCM) && CUDART_VERSION >= 11000
    // A wide matrix times a short batch can leave cuBLAS' default tile
    // underutilized. Compare cuBLASLt's candidates while warming the shape.
    bool tune_fp32 = ('@Trans_b' == 'N' || bias) && n >= 64 && n <= 512
        && k >= 512 && m >= (bias ? 512 : 2048);
#if !defined(IS_COREX)
    tune_fp32 = tune_fp32 || ('@Trans_b' == 'T' && !bias && c->is_stop_grad()
        && tune_wide_float32_projection(n, m, k));
#endif
    if (tune_fp32 && !backend_deterministic_algorithms_enabled()
            && '@Trans_a' == 'N' && mode.tier == F32_HIGHEST
            && a->dtype() == ns_float32 && b->dtype() == ns_float32 && c->dtype() == ns_float32
            && ((reinterpret_cast<uintptr_t>(a->mem_ptr) | reinterpret_cast<uintptr_t>(b->mem_ptr)
                 | reinterpret_cast<uintptr_t>(c->mem_ptr)
                 | (bias ? reinterpret_cast<uintptr_t>(bias->mem_ptr) : 0)) & 15) == 0
            && short_gemm(handle_, k, n, m, b->ptr<float>(), a->ptr<float>(), c->ptr<float>(),
                          CUDA_R_32F, '@Trans_b' == 'T', bias ? bias->ptr<float>() : nullptr))
        return;
#if !defined(IS_COREX)
    if (!backend_deterministic_algorithms_enabled()
            && '@Trans_a' == 'N' && '@Trans_b' == 'T' && !bias && c->is_stop_grad()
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
    CUBLAS_OP_@Trans_b, CUBLAS_OP_@Trans_a, 
    k, n, m, alpha_p, 
    b->ptr<T>(),get_dtype(b->dtype()), '@Trans_b' == 'N' ? k : m, 
    a->ptr<T>(),get_dtype(a->dtype()), '@Trans_a' == 'N' ? m : n, beta_p, 
    c->ptr<T>(),get_dtype(c->dtype()), k,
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
