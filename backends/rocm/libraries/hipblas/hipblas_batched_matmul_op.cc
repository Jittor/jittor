#include "hipblas_batched_matmul_op.h"
#include "hipblas_wrapper.h"
#include "hipblas_matmul_tune.h"
#include "gemm_layout.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"
#include "tiny_batched_matmul.h"
#ifdef HAS_ROCM_HIPBLASLT
#include "hipblaslt_gemm.h"
#endif
#include <algorithm>
#include <climits>
#include <cstdint>

namespace jittor {

HipblasBatchedMatmulOp::HipblasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b) {
    USER_CHECK(a->dtype() == b->dtype()
               && (a->dtype() == ns_float32 || a->dtype() == ns_float16 || a->dtype() == ns_bfloat16))
        << "hipBLAS batched matmul requires matching float32, float16 or bfloat16 inputs";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    c = create_output(nullptr, a->dtype());
}

void HipblasBatchedMatmulOp::infer_shape() {
    const auto rank = a->shape.size();
    USER_CHECK(rank >= 3 && b->shape.size() == rank)
        << "hipBLAS batched matmul requires equal input ranks >= 3";
    for (uint axis=0; axis<rank-2; ++axis)
        USER_CHECK(a->shape[axis] == b->shape[axis])
            << "hipBLAS batched matmul batch dimensions must match at axis " << axis;
    const auto layout = hipblas_gemm_layout(
        a->shape[rank-2], a->shape[rank-1], b->shape[rank-2], b->shape[rank-1],
        trans_a, trans_b);
    NanoVector shape;
    int64 batch = 1;
    for (uint axis=0; axis<rank-2; ++axis) {
        const int64 extent = a->shape[axis];
        USER_CHECK(extent >= 0) << "hipBLAS batched matmul batch dimensions must be nonnegative";
        shape.push_back(extent);
        if (!extent) {
            batch = 0;
        } else if (batch) {
            USER_CHECK(batch <= INT_MAX / extent)
                << "hipBLAS batched matmul batch count must fit int32";
            batch *= extent;
        }
    }
    shape.push_back(layout.rows);
    shape.push_back(layout.columns);
    const int64 max_elements = INT64_MAX / std::max<int64>(1, c->dsize());
    USER_CHECK(__int128(batch) * layout.rows * layout.columns <= max_elements)
        << "hipBLAS batched matmul output size overflows int64";
    c->set_shape(shape);
    batch_count = (layout.rows && layout.columns) ? int(batch) : 0;
}

void HipblasBatchedMatmulOp::run() {
    if (!c->num) return;
    const auto rank = a->shape.size();
    const auto layout = hipblas_gemm_layout(
        a->shape[rank-2], a->shape[rank-1], b->shape[rank-2], b->shape[rank-1],
        trans_a, trans_b);
    const int device = c->device_id;
    if (!layout.inner) {
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
        const auto status = hipMemsetAsync(c->mem_ptr, 0, c->size, stream);
        CHECK(status == hipSuccess) << "hipBLAS empty batched matmul: " << hipGetErrorString(status);
        return;
    }
    const auto left = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto right = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const int64 stride_a = int64(layout.rows) * layout.inner;
    const int64 stride_b = int64(layout.inner) * layout.columns;
    const int64 stride_c = int64(layout.rows) * layout.columns;
    // Row-major C=A*B is column-major C^T=B^T*A^T for every batch.
    const float alpha = 1, beta = 0;
    if (a->dtype() == ns_float32) {
        // Many independent tiny products waste a wave per padded MMAC tile.
        // Pack output elements from adjacent matrices in the same block. The
        // narrow tile bound keeps a per-thread FP32 dot product inexpensive.
        if (c->is_stop_grad() && float32_matmul_tier() == F32_HIGHEST
                && batch_count >= 256 && layout.rows <= 8 && layout.columns <= 8
                && layout.rows * layout.columns <= 32 && layout.inner <= 8
                && a->is_contiguous() && b->is_contiguous()
                && a->num <= INT_MAX && b->num <= INT_MAX && c->num <= INT_MAX) {
            const auto& backend = backend_ops(BackendId::Rocm);
            ASSERTop(backend.current_device(), ==, device);
            auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
            const auto status = launch_tiny_batched_matmul(a->ptr<float>(), b->ptr<float>(),
                c->ptr<float>(), layout.rows, layout.columns, layout.inner,
                unsigned(c->num), trans_a, trans_b, stream);
            CHECK(status == hipSuccess) << "ROCm tiny batched matmul: " << hipGetErrorString(status);
            return;
        }
#if defined(IS_ROCM) && defined(HAS_ROCM_HIPBLASLT)
        if (hipblas_matmul_tune::try_run(device, {left, right, layout.columns, layout.rows,
                layout.inner, layout.lda, layout.ldb, layout.ldc,
                b->ptr<float>(), a->ptr<float>(), c->ptr<float>(),
                stride_b, stride_a, stride_c, batch_count})) return;
#endif
        hipblas_sgemm_policy(device, left, right, layout.columns, layout.rows, layout.inner,
            b->ptr<float>(), layout.lda, a->ptr<float>(), layout.ldb,
            c->ptr<float>(), layout.ldc, c->is_stop_grad(),
            stride_b, stride_a, stride_c, batch_count);
    } else {
#ifdef HAS_ROCM_HIPBLASLT
        if (a->dtype() == ns_bfloat16 && c->is_stop_grad() && !c->flag(VarFlags::_graph_freed)
                && a->is_contiguous() && b->is_contiguous()) {
            auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
            if (try_hipblaslt_bf16_gemm(device, stream, left, right, layout.columns, layout.rows,
                    layout.inner, b->mem_ptr, layout.lda, a->mem_ptr, layout.ldb,
                    c->mem_ptr, layout.ldc, stride_b, stride_a, stride_c, batch_count)) return;
        }
#endif
        auto handle = hipblas_bind_stream(device);
        const auto type = a->dtype() == ns_float16 ? hipblas_gemm_types::f16 : hipblas_gemm_types::bf16;
        check_hipblas(hipblasGemmStridedBatchedEx(handle, left, right,
            layout.columns, layout.rows, layout.inner, &alpha,
            b->mem_ptr, type, layout.lda, stride_b,
            a->mem_ptr, type, layout.ldb, stride_a, &beta,
            c->mem_ptr, type, layout.ldc, stride_c, batch_count,
            hipblas_gemm_types::compute_f32, HIPBLAS_GEMM_DEFAULT), "hipblasGemmStridedBatchedEx half");
    }
}

VarPtr HipblasBatchedMatmulOp::grad(Var*, Var* dout, Var*, int v_index) {
    // A FP32 consumer (e.g. autocast LayerNorm or cross entropy) can
    // supply a wider upstream gradient than the saved half GEMM operands.
    VarPtr cast_dout;
    if (dout->dtype() != a->dtype()) {
        auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
        cast_dout = cast(dout, a->dtype());
        dout = cast_dout.ptr;
    }
    auto matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("hipblas_batched_matmul");
    if (v_index == 0)
        return trans_a ? matmul(b, dout, trans_b, true)
                       : matmul(dout, b, false, !trans_b);
    return trans_b ? matmul(dout, a, true, trans_a)
                   : matmul(a, dout, !trans_a, false);
}

} // namespace jittor
