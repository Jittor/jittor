#include "hipblas_matmul_op.h"
#include "hipblas_wrapper.h"
#include "hipblas_matmul_tune.h"
#include "core/matmul_layout.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "linear_bias.h"
#ifdef HAS_ROCM_HIPBLASLT
#include "hipblaslt_gemm.h"
#endif
#include <hip/hip_runtime.h>
#include <cstring>
#include <map>
#include <array>
#include <algorithm>
#include <tuple>

namespace jittor {
namespace {
int64 dense_rows(Var* a, Var* b, bool trans_a) {
    USER_CHECK(a->shape.size() >= 2 && b->shape.size() == 2
               && (a->shape.size() == 2 || (!trans_a && (a->dtype() == ns_float32 || a->dtype() == ns_float16
                   || a->dtype() == ns_bfloat16))))
        << "hipBLAS matmul requires rank-2 inputs or an untransposed FP32/FP16/BF16 left tensor";
    int64 rows = 1;
    for (int i = 0; i + 1 < a->shape.size(); ++i) {
        const int64 size = a->shape[i];
        USER_CHECK(size >= 0 && (size == 0 || rows <= INT_MAX / size))
            << "hipBLAS flattened rows must fit nonnegative int32";
        rows *= size;
    }
    return rows;
}

bool hipblas_matmul_layout_supported(const Var* v, bool trans) noexcept {
    if (!v || v->shape.size() < 2) return false;
    const auto layout = classify_matmul_2d_or_flat(v, trans);
    if (layout.dynamic_shape) return v->is_contiguous();
    if (!layout.valid || layout.ld > INT_MAX) return false;
    if (!v->is_contiguous()
            && (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16)
            && (v->storage_offset_bytes & 15) != 0)
        return false;
    return true;
}

bool is_wave64_gfx928(int device) {
    static thread_local std::map<int, bool> supported_devices;
    auto found = supported_devices.find(device);
    if (found != supported_devices.end()) return found->second;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, device) == hipSuccess);
    const bool supported = std::strncmp(props.gcnArchName, "gfx928", 6) == 0
        && props.warpSize == 64;
    supported_devices.emplace(device, supported);
    return supported;
}

// Some wide reductions run faster as independent groups of input rows. Both
// paths give each output element the same FP32 accumulation width. Timing
// ordinary calls on their stream avoids an extra launch or a host wait.
void check_row_batch_hip(hipError_t result, const char* operation) {
    CHECK(result == hipSuccess) << operation << ": " << hipGetErrorString(result);
}

struct RowBatchPlan {
    static constexpr std::array<int, 4> options{{1, 8, 8, 1}};
    struct Sample { hipEvent_t begin = nullptr, end = nullptr; };
    std::array<Sample, options.size()> samples{};
    size_t submitted = 0;
    bool observed = false;
    int selected = 0;

    void release_samples() {
        for (auto& sample : samples) {
            if (sample.begin) (void)hipEventDestroy(sample.begin);
            if (sample.end) (void)hipEventDestroy(sample.end);
            sample = {};
        }
    }

    ~RowBatchPlan() { release_samples(); }

    float elapsed(size_t i) const {
        float ms = 0.f;
        auto status = hipEventElapsedTime(&ms, samples[i].begin, samples[i].end);
        check_row_batch_hip(status, "HIP row-batch elapsed time");
        return ms;
    }

    void settle() {
        // A losing first alternate need not be paid for twice. Otherwise
        // finish the ABBA bracket, requiring both alternate samples to show
        // a clear win over both ordinary samples instead of averaging away
        // an unfavourable launch. Every queried event is already complete.
        if (submitted == 2 && elapsed(1) >= 0.95f * elapsed(0))
            selected = 1;
        if (submitted == samples.size()) {
            const float baseline = std::min(elapsed(0), elapsed(3));
            const float batched = std::max(elapsed(1), elapsed(2));
            selected = batched < 0.86f * baseline ? 8 : 1;
        }
        if (selected) release_samples();
    }

    template<class Gemm>
    void run(hipStream_t stream, Gemm gemm) {
        if (selected) {
            submit(gemm, selected);
            return;
        }
        // First observation uses the original library path without timing
        // events. Avoid amortisation overhead for one-off shapes and keep
        // initial SDK solution loading out of the ordinary timing sample.
        if (!observed) {
            observed = true;
            submit(gemm, 1);
            return;
        }
        if (submitted) {
            const auto status = hipEventQuery(samples[submitted-1].end);
            if (status == hipErrorNotReady) {
                submit(gemm, 1);
                return;
            }
            check_row_batch_hip(status, "HIP row-batch event query");
            settle();
            if (selected) {
                submit(gemm, selected);
                return;
            }
        }
        auto& sample = samples[submitted];
        check_row_batch_hip(hipEventCreate(&sample.begin), "HIP row-batch start event");
        check_row_batch_hip(hipEventCreate(&sample.end), "HIP row-batch end event");
        check_row_batch_hip(hipEventRecord(sample.begin, stream), "HIP row-batch record start");
        submit(gemm, options[submitted]);
        if (selected) return;  // The SDK declined the batched candidate.
        check_row_batch_hip(hipEventRecord(sample.end, stream), "HIP row-batch record end");
        ++submitted;
    }

    template<class Gemm>
    void submit(Gemm gemm, int batches) {
        auto status = gemm(batches);
        if (batches == 8 && (status == HIPBLAS_STATUS_NOT_SUPPORTED ||
                status == HIPBLAS_STATUS_ARCH_MISMATCH)) {
            selected = 1;
            release_samples();
            status = gemm(1);
        }
        check_hipblas(status, "hipBLAS narrow matmul");
    }
};

constexpr std::array<int, 4> RowBatchPlan::options;

bool prefer_row_batch_trials(int device, int64 rows, int64 cols, int64 inner) {
    return rows >= 1024 && rows % 8 == 0 && cols >= 256 && inner >= 2 * cols
        && rows * cols >= (1 << 20) && cols % 16 == 0 && inner % 16 == 0
        && is_wave64_gfx928(device);
}

// Only time calls which would be executed anyway. During capture reuse an
// already settled plan, but never create/query timing events or change the
// selected algorithm. This keeps graph replay on the measured geometry.
template<class Gemm>
bool try_row_batch_plan(int device, hipStream_t stream, int dtype,
        int rows, int cols, int inner, Gemm gemm) {
    hipStreamCaptureStatus capture;
    check_row_batch_hip(hipStreamIsCapturing(stream, &capture), "HIP row-batch capture query");
    using Key = std::tuple<int, hipStream_t, int, int, int, int>;
    static thread_local std::map<Key, RowBatchPlan> plans;
    auto key = std::make_tuple(device, stream, dtype, rows, cols, inner);
    auto found = plans.find(key);
    if (capture != hipStreamCaptureStatusNone) {
        if (found == plans.end() || !found->second.selected) return false;
        check_hipblas(gemm(found->second.selected), "hipBLAS captured narrow matmul");
        return true;
    }
    if (found == plans.end()) {
        if (plans.size() >= 64) return false;
        found = plans.try_emplace(key).first;
    }
    found->second.run(stream, gemm);
    return true;
}

} // namespace

bool hip_row_gemv_supported(int device, int64_t rows, int64_t columns) {
    // Aligned row packs and enough workgroups to occupy gfx928. Keep
    // odd K and very wide reductions on the ordinary vendor GEMM path.
    return rows >= 256 && rows <= INT_MAX && columns >= 512 && columns <= 4096
        && columns % 8 == 0 && is_wave64_gfx928(device);
}

HipblasMatmulOp::HipblasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b)
    : HipblasMatmulOp(a, b, trans_a, trans_b, false) {}

HipblasMatmulOp::HipblasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output)
    : a(a), b(b), trans_a(trans_a), trans_b(trans_b) {
    USER_CHECK(a->dtype() == b->dtype()
               && (a->dtype() == ns_float32 || a->dtype() == ns_float64
                   || a->dtype() == ns_float16 || a->dtype() == ns_bfloat16
                   || a->dtype() == ns_int8))
        << "hipBLAS matmul requires matching float32, float64, float16, bfloat16 or int8 inputs";
    if (a->dtype() == ns_float64) hipblas_require_fp64(a->device_id);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    USER_CHECK(!fp32_output || a->dtype() == ns_float16 || a->dtype() == ns_bfloat16)
        << "hipBLAS FP32 accumulator output requires FP16 or BF16 operands";
    VarPtr at, bt;
    if (!a->is_contiguous() && a->shape.size() >= 2
            && !hipblas_matmul_layout_supported(a, trans_a))
        at = contiguous_storage(a);
    if (!b->is_contiguous() && b->shape.size() >= 2
            && !hipblas_matmul_layout_supported(b, trans_b))
        bt = contiguous_storage(b);
    if (at || bt) {
        static auto make_hipblas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>(
            "hipblas_matmul");
        forward(make_hipblas_matmul(at ? at.ptr : a, bt ? bt.ptr : b,
                                    trans_a, trans_b, fp32_output));
        return;
    }
    c = create_output(nullptr, fp32_output ? ns_float32
        : (a->dtype() == ns_int8 ? ns_int32 : a->dtype()));
}

void HipblasMatmulOp::infer_shape() {
    (void)dense_rows(a, b, trans_a);
    const auto prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const int64 b_inner = trans_b ? b->shape[1] : b->shape[0];
    USER_CHECK(prob.valid && prob.inner == b_inner
               && prob.rows >= 0 && prob.columns >= 0 && prob.inner >= 0
               && prob.rows <= INT_MAX && prob.columns <= INT_MAX && prob.inner <= INT_MAX)
        << "hipBLAS matmul inner dimensions must match and fit nonnegative int32";
    NanoVector shape;
    if (a->shape.size() > 2) {
        for (int i = 0; i + 1 < a->shape.size(); ++i) shape.push_back(a->shape[i]);
    } else shape.push_back(prob.rows);
    shape.push_back(prob.columns);
    c->set_shape(shape);
}

void HipblasMatmulOp::run() {
    if (!c->num) return;
    (void)dense_rows(a, b, trans_a);
    const auto prob = make_gemm_problem_2d_or_flat(a, b, trans_a, trans_b);
    const auto la = classify_matmul_2d_or_flat(a, trans_a);
    const auto lb = classify_matmul_2d_or_flat(b, trans_b);
    const int64 b_inner = trans_b ? b->shape[1] : b->shape[0];
    CHECK(prob.valid && prob.inner == b_inner && la.valid && lb.valid
          && prob.rows >= 0 && prob.columns >= 0 && prob.inner >= 0
          && prob.rows <= INT_MAX && prob.columns <= INT_MAX && prob.inner <= INT_MAX
          && la.ld >= 1 && lb.ld >= 1 && la.ld <= INT_MAX && lb.ld <= INT_MAX)
        << "hipBLAS matmul encountered invalid layout at run()";
    const int rows = static_cast<int>(prob.rows);
    const int columns = static_cast<int>(prob.columns);
    const int inner = static_cast<int>(prob.inner);
    const int lda = static_cast<int>(lb.ld);
    const int ldb = static_cast<int>(la.ld);
    const int ldc = std::max(1, columns);
    const int device = c->device_id;
    if (!inner) {
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
        const auto status = hipMemsetAsync(c->mem_ptr, 0, c->size, stream);
        // hipMemsetAsync failing is a runtime fault, not caller input.
        CHECK(status == hipSuccess) << "hipBLAS empty matmul: " << hipGetErrorString(status);
        return;
    }
    const auto left = lb.effective_transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto right = la.effective_transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    if (a->dtype() == ns_float32) {
#if defined(IS_ROCM) && defined(HAS_ROCM_HIPBLASLT)
        if (la.matrix_tight && lb.matrix_tight
                && hipblas_matmul_tune::try_run(device, {left, right, columns, rows,
                inner, lda, ldb, ldc,
                b->ptr<float>(), a->ptr<float>(), c->ptr<float>()})) return;
#endif
        hipblas_sgemm_policy(device, left, right, columns, rows, inner,
            b->ptr<float>(), lda, a->ptr<float>(), ldb,
            c->ptr<float>(), ldc, c->is_stop_grad());
        return;
    }
    // Var::mem_ptr already points to the first logical element. Aligned
    // dense subviews therefore have the same vector-load contract as leaves;
    // test the actual addresses rather than disallow every storage offset.
    if (!trans_a && trans_b && rows == 1 && c->is_stop_grad()
            && (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16)
            && c->dtype() == a->dtype() && a->is_contiguous() && b->is_contiguous()
            && ((uintptr_t(a->mem_ptr) | uintptr_t(b->mem_ptr)) & 15) == 0
            && hip_row_gemv_supported(device, columns, inner)) {
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
        auto error = hip_linear_row_gemv(a->mem_ptr,b->mem_ptr,c->mem_ptr,
            columns,inner,a->dtype() == ns_bfloat16,stream);
        CHECK(error == hipSuccess) << "HIP row GEMV: " << hipGetErrorString(error);
        return;
    }
#ifdef HAS_ROCM_HIPBLASLT
    if (c->dtype() == ns_float32) {
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
        hipblas_mixed_gemm(device, stream, left, right, columns, rows, inner,
            b->mem_ptr, lda, a->mem_ptr, ldb, c->mem_ptr, ldc,
            a->dtype() == ns_bfloat16);
        return;
    }
#endif
    auto handle = hipblas_bind_stream(device);
    if (a->dtype() == ns_float64) {
        hipblas_require_fp64(device);
        const double alpha = 1, beta = 0;
        check_hipblas(hipblasDgemm(handle, left, right,
            columns, rows, inner, &alpha,
            b->ptr<double>(), lda, a->ptr<double>(), ldb,
            &beta, c->ptr<double>(), ldc), "hipblasDgemm");
    } else if (a->dtype() == ns_int8) {
        const int32 alpha = 1, beta = 0;
        check_hipblas(hipblasGemmEx(handle, left, right,
            columns, rows, inner, &alpha,
            b->mem_ptr, hipblas_gemm_types::i8, lda, a->mem_ptr, hipblas_gemm_types::i8, ldb,
            &beta, c->mem_ptr, hipblas_gemm_types::i32, ldc, hipblas_gemm_types::compute_i32,
            HIPBLAS_GEMM_DEFAULT), "hipblasGemmEx int8");
    } else {
        const float alpha = 1, beta = 0;
        const auto type = a->dtype() == ns_float16 ? hipblas_gemm_types::f16 : hipblas_gemm_types::bf16;
        auto gemm = [&](int batches) {
            if (batches == 1)
                return hipblasGemmEx(handle, left, right,
                    columns, rows, inner, &alpha,
                    b->mem_ptr, type, lda, a->mem_ptr, type, ldb,
                    &beta, c->mem_ptr, c->dtype() == ns_float32 ? hipblas_gemm_types::f32 : type,
                    ldc, hipblas_gemm_types::compute_f32, HIPBLAS_GEMM_DEFAULT);
            const auto group_rows = rows / batches;
            return hipblasGemmStridedBatchedEx(handle, left, right,
                columns, group_rows, inner, &alpha,
                b->mem_ptr, type, lda, 0,
                a->mem_ptr, type, ldb, int64(group_rows) * ldb,
                &beta, c->mem_ptr, type, ldc, int64(group_rows) * ldc,
                batches, hipblas_gemm_types::compute_f32, HIPBLAS_GEMM_DEFAULT);
        };
        if (!trans_a && trans_b && c->dtype() == a->dtype() && a->is_contiguous()
                && b->is_contiguous()
                // Backward may release an intermediate before its lazy GEMM
                // runs (including executor replay). It is still a training
                // product, unlike an output constructed under no_grad.
                && (!c->is_stop_grad() || c->flag(VarFlags::_graph_freed))
                && ((uintptr_t(a->mem_ptr) | uintptr_t(b->mem_ptr) | uintptr_t(c->mem_ptr)) & 15) == 0
                && prefer_row_batch_trials(device, rows, columns, inner)) {
            auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
            if (try_row_batch_plan(device, stream, int(type), rows,
                    columns, inner, gemm)) return;
        }
#ifdef HAS_ROCM_HIPBLASLT
        // Training already has a separate row-batch policy and different
        // producer/consumer locality from the isolated BF16 timing trials.
        if (a->dtype() == ns_bfloat16 && c->dtype() == ns_bfloat16
                && c->is_stop_grad() && !c->flag(VarFlags::_graph_freed)
                && a->is_contiguous() && b->is_contiguous()) {
            auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
            if (try_hipblaslt_bf16_gemm(device, stream, left, right, columns, rows,
                    inner, b->mem_ptr, lda, a->mem_ptr, ldb,
                    c->mem_ptr, ldc)) return;
        }
#endif
        check_hipblas(gemm(1), "hipblasGemmEx half");
    }
}

VarPtr HipblasMatmulOp::grad(Var*, Var* dout, Var*, int v_index) {
    // A FP32 consumer (e.g. autocast LayerNorm or cross entropy) can
    // supply a wider upstream gradient than the saved half GEMM operands.
    VarPtr cast_dout;
    if (dout->dtype() != a->dtype()) {
        auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
        cast_dout = cast(dout, a->dtype());
        dout = cast_dout.ptr;
    }
    auto matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("hipblas_matmul");
    if (v_index == 0)
        return trans_a ? matmul(b, dout, trans_b, true)
                       : matmul(dout, b, false, !trans_b);
    if (a->shape.size() > 2) {
        // The weight gradient contracts every leading input dimension. Keep
        // these reshape edges in backward so higher derivatives retain both
        // original operands; inference needs neither view node.
        auto reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        const int64 rows = dense_rows(a, b, false);
        VarPtr aa = reshape(a, {rows, a->shape[a->shape.size()-1]});
        // A view cotangent can have disjoint leading stride groups. Pack it
        // before contracting the flattened rows of the weight gradient.
        VarPtr packed_dout = contiguous_storage(dout);
        VarPtr dd = reshape(packed_dout.ptr, {rows, dout->shape[dout->shape.size()-1]});
        return trans_b ? matmul(dd, aa, true, false)
                       : matmul(aa, dd, true, false);
    }
    return trans_b ? matmul(dout, a, true, trans_a)
                   : matmul(a, dout, !trans_a, false);
}

} // namespace jittor
