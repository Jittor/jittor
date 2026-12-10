#pragma once

#if defined(IS_ROCM) && defined(HAS_ROCM_HIPBLASLT)
#include "hipblas_wrapper.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"
#include "runtime/graph_capture.h"
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <tuple>

namespace jittor::hipblas_matmul_tune {

struct Gemm {
    hipblasOperation_t ta, tb;
    int m, n, k, lda, ldb, ldc;
    const float *a, *b;
    float* c;
    int64 sa = 0, sb = 0, sc = 0;
    int batch = 0;
};

namespace detail {
constexpr uint64_t workspace_limit = 64 << 20;
// On gfx928 the FP32 heuristic list may place faster scratch-free tiles
// beyond the first sixteen entries. Keep the same bounded workspace and
// very-large-product policy while admitting a few more ordinary candidates.
constexpr int candidate_limit = 20;
constexpr size_t plan_limit = 128;

enum class Algorithm { Sgemm, GemmEx, Lt, SplitColumns };

inline void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

inline bool supported(hipblasStatus_t status, const char* operation) {
    if (status == HIPBLAS_STATUS_NOT_SUPPORTED || status == HIPBLAS_STATUS_ARCH_MISMATCH
            || status == HIPBLAS_STATUS_INVALID_VALUE) return false;
    check_hipblas(status, operation);
    return true;
}

struct Plan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    hipblasLtMatmulHeuristicResult_t winner{};
    Algorithm algorithm = Algorithm::Sgemm;
    int groups = 1;
    bool settled = false;

    void clear_layouts() {
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
        desc = nullptr;
        a = b = c = nullptr;
    }
    ~Plan() { clear_layouts(); }
};

// The caller admits only 16-byte aligned base pointers. The complete batch
// strides still matter: later matrices need not have the same alignment.
using Key = std::tuple<int, int, int, int, int, int, int, int, int, int64, int64, int64>;

struct DeviceState {
    bool eligible = false;
    hipblasLtHandle_t handle = nullptr;
    std::map<Key, Plan> plans;
};

struct States {
    std::map<int, DeviceState> devices;
    ~States() {
        if (devices.empty()) return;
        int previous = -1;
        const bool restore = hipGetDevice(&previous) == hipSuccess;
        for (auto& entry : devices) {
            auto& state = entry.second;
            if (state.handle && hipSetDevice(entry.first) == hipSuccess) {
                state.plans.clear();
                (void)hipblasLtDestroy(state.handle);
            }
        }
        if (restore) (void)hipSetDevice(previous);
    }
};

inline int heuristics(DeviceState& state, Plan& plan, const Gemm& g,
        hipblasLtMatmulHeuristicResult_t* results, int limit) {
    if (!state.handle && !supported(hipblasLtCreate(&state.handle), "hipblasLtCreate FP32")) return 0;
    // Deliberately use FP32 operands, accumulator and result for every trial.
    check_hipblas(hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
        "hipblasLt FP32 description");
    check_hipblas(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA,
        &g.ta, sizeof(g.ta)), "hipblasLt FP32 transpose A");
    check_hipblas(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB,
        &g.tb, sizeof(g.tb)), "hipblasLt FP32 transpose B");
    const bool ta = g.ta == HIPBLAS_OP_T, tb = g.tb == HIPBLAS_OP_T;
    check_hipblas(hipblasLtMatrixLayoutCreate(&plan.a, HIP_R_32F, ta ? g.k : g.m, ta ? g.m : g.k,
        g.lda), "hipblasLt FP32 layout A");
    check_hipblas(hipblasLtMatrixLayoutCreate(&plan.b, HIP_R_32F, tb ? g.n : g.k, tb ? g.k : g.n,
        g.ldb), "hipblasLt FP32 layout B");
    check_hipblas(hipblasLtMatrixLayoutCreate(&plan.c, HIP_R_32F, g.m, g.n, g.ldc),
        "hipblasLt FP32 layout C");
    if (g.batch > 1) {
        for (const auto& entry : {std::make_pair(plan.a, g.sa), {plan.b, g.sb}, {plan.c, g.sc}}) {
            check_hipblas(hipblasLtMatrixLayoutSetAttribute(entry.first, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &g.batch, sizeof(g.batch)), "hipblasLt FP32 batch count");
            check_hipblas(hipblasLtMatrixLayoutSetAttribute(entry.first, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &entry.second, sizeof(entry.second)), "hipblasLt FP32 batch stride");
        }
    }
    struct Preference {
        hipblasLtMatmulPreference_t value = nullptr;
        ~Preference() { if (value) hipblasLtMatmulPreferenceDestroy(value); }
    } pref;
    check_hipblas(hipblasLtMatmulPreferenceCreate(&pref.value), "hipblasLt FP32 preference");
    check_hipblas(hipblasLtMatmulPreferenceSetAttribute(pref.value,
        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_limit, sizeof(workspace_limit)),
        "hipblasLt FP32 workspace preference");
    int count = 0;
    return supported(hipblasLtMatmulAlgoGetHeuristic(state.handle, plan.desc, plan.a, plan.b, plan.c,
        plan.c, pref.value, limit, results, &count), "hipblasLt FP32 heuristics") ? count : 0;
}

inline bool submit_lt(const DeviceState& state, const Plan& plan, const Gemm& g,
        const hipblasLtMatmulHeuristicResult_t& result, void* workspace, hipStream_t stream) {
    const float alpha = 1, beta = 0;
    return supported(hipblasLtMatmul(state.handle, plan.desc, &alpha, g.a, plan.a, g.b, plan.b,
        &beta, g.c, plan.c, g.c, plan.c, &result.algo, workspace, result.workspaceSize, stream),
        "hipblasLt FP32 matmul");
}

inline bool submit_ex(hipblasHandle_t handle, const Gemm& g) {
    const float alpha = 1, beta = 0;
    using namespace hipblas_gemm_types;
    auto status = g.batch ? hipblasGemmStridedBatchedEx(handle, g.ta, g.tb, g.m, g.n, g.k,
        &alpha, g.a, f32, g.lda, g.sa, g.b, f32, g.ldb, g.sb, &beta, g.c, f32, g.ldc,
        g.sc, g.batch, compute_f32, HIPBLAS_GEMM_DEFAULT) :
        hipblasGemmEx(handle, g.ta, g.tb, g.m, g.n, g.k, &alpha, g.a, f32, g.lda, g.b,
        f32, g.ldb, &beta, g.c, f32, g.ldc, compute_f32, HIPBLAS_GEMM_DEFAULT);
    return supported(status, "hipBLAS strict FP32 GemmEx");
}

inline bool submit_split_columns(hipblasHandle_t handle, const Gemm& g, int groups) {
    // Split the column-major output into disjoint, contiguous column groups.
    // A is shared (zero batch stride); each group still contracts all of K.
    // This changes Tensile's tile selection without copying or reordering C.
    auto split = g;
    split.batch = groups;
    split.n /= groups;
    split.sb = int64(split.n) * (g.tb == HIPBLAS_OP_T ? 1 : g.ldb);
    split.sc = int64(split.n) * g.ldc;
    return submit_ex(handle, split);
}

inline void submit_sgemm(hipblasHandle_t handle, const Gemm& g) {
    const float alpha = 1, beta = 0;
    check_hipblas(g.batch ? hipblasSgemmStridedBatched(handle, g.ta, g.tb, g.m, g.n, g.k,
        &alpha, g.a, g.lda, g.sa, g.b, g.ldb, g.sb, &beta, g.c, g.ldc, g.sc, g.batch) :
        hipblasSgemm(handle, g.ta, g.tb, g.m, g.n, g.k, &alpha, g.a, g.lda, g.b, g.ldb,
            &beta, g.c, g.ldc), "hipBLAS FP32 baseline");
}

struct Timing {
    hipEvent_t begin = nullptr, end = nullptr;
    ~Timing() {
        if (begin) (void)hipEventDestroy(begin);
        if (end) (void)hipEventDestroy(end);
    }
    template<class Launch>
    float measure(hipStream_t stream, int reps, Launch launch) {
        // Exclude first-use library/solution loading. beta=0 makes every
        // trial independent: only this op's not-yet-published output is used.
        if (!launch()) return 0;
        check_hip(hipEventRecord(begin, stream), "FP32 matmul timing start");
        for (int i = 0; i < reps; ++i)
            if (!launch()) return 0;
        check_hip(hipEventRecord(end, stream), "FP32 matmul timing end");
        check_hip(hipEventSynchronize(end), "FP32 matmul timing wait");
        float ms = 0;
        check_hip(hipEventElapsedTime(&ms, begin, end), "FP32 matmul elapsed time");
        return ms / reps;
    }
};

inline bool can_split_columns(const Gemm& g) {
    // When the shared left operand is very wide relative to the other
    // output extent, a different tile can outweigh rereading that operand.
    return !g.batch && g.tb == HIPBLAS_OP_N && int64(g.m) >= 8LL * g.n
        && g.k <= 4LL * g.n && g.n % 128 == 0;
}

inline void tune(int device, hipStream_t stream, DeviceState& state, Plan& plan,
        const Gemm& g, bool very_large) {
    const int reps = very_large || double(g.m) * g.n * g.k >= (1LL << 31) ? 1 : 2;
    Timing timing;
    check_hip(hipEventCreate(&timing.begin), "FP32 matmul start event");
    check_hip(hipEventCreate(&timing.end), "FP32 matmul end event");
    auto blas = hipblas_bind_stream(device);
    auto measure_baseline = [&] {
        return timing.measure(stream, reps, [&] {
            submit_sgemm(blas, g);
            return true;
        });
    };
    const auto baseline = measure_baseline();
    float best = baseline * 0.90f;
    const auto ex = timing.measure(stream, reps, [&] { return submit_ex(blas, g); });
    if (ex > 0 && ex < best) {
        plan.algorithm = Algorithm::GemmEx;
        best = ex;
    }
    // On large rectangular GEMMs a single library tile often underutilizes
    // the GPU. Try a few independent output groups when each has enough work.
    if (can_split_columns(g)) {
        for (int groups : {2, 4, 8}) {
            if (g.n % (64 * groups)) continue;
            const auto elapsed = timing.measure(stream, reps, [&] {
                return submit_split_columns(blas, g, groups);
            });
            if (elapsed > 0 && elapsed < best) {
                best = elapsed;
                plan.algorithm = Algorithm::SplitColumns;
                plan.groups = groups;
            }
        }
    }
    // Don't perform a long heuristic sweep for very large products when
    // grouping has already yielded a substantial win.
    if (!very_large || best >= baseline * 0.75f) {
        std::array<hipblasLtMatmulHeuristicResult_t, candidate_limit> results{};
        const int count = heuristics(state, plan, g, results.data(), very_large ? 4 : candidate_limit);
        size_t bytes = 0;
        for (int i = 0; i < count; ++i)
            if (results[i].state == HIPBLAS_STATUS_SUCCESS && results[i].workspaceSize <= workspace_limit)
                bytes = std::max(bytes, results[i].workspaceSize);
        auto workspace = bytes ? runtime_executor().alloc_temp(bytes) : Allocation();
        for (int i = 0; i < count; ++i) {
            const auto& result = results[i];
            if (result.state != HIPBLAS_STATUS_SUCCESS || result.workspaceSize > bytes) continue;
            const auto elapsed = timing.measure(stream, reps, [&] {
                return submit_lt(state, plan, g, result, workspace.ptr, stream);
            });
            if (elapsed > 0 && elapsed < best) {
                best = elapsed;
                plan.algorithm = Algorithm::Lt;
                plan.winner = result;
            }
        }
    }
    // Check the baseline at the end too: a slow initial clock or a cold
    // operand cache shouldn't displace a faster steady-state SGEMM.
    const auto reference = plan.algorithm == Algorithm::Sgemm
        ? baseline : std::min(baseline, measure_baseline());
    if (best >= reference * 0.90f) plan.algorithm = Algorithm::Sgemm;
    if (plan.algorithm != Algorithm::Lt) plan.clear_layouts();
    plan.settled = true;
    LOGv << "Strict FP32 hipBLAS plan (m,n,k,batch)" << g.m << g.n << g.k << g.batch
         << "transposes" << int(g.ta) << int(g.tb) << "baseline ms" << reference
         << "algorithm" << int(plan.algorithm) << "selected ms"
         << (plan.algorithm == Algorithm::Sgemm ? reference : best)
         << "groups" << plan.groups << "workspace" << plan.winner.workspaceSize;
}
} // namespace detail

inline bool try_run(int device, const Gemm& g) {
    using namespace detail;
    // Leave decode, small products, offset subviews and relaxed-precision
    // calls on their existing paths. The work threshold amortizes setup.
    if (g.m < 16 || g.n < 16) return false;
    const double work = double(g.m) * g.n * g.k * std::max(g.batch, 1);
    const bool very_large = work >= (1LL << 35);
    if (work < (g.batch ? (1LL << 27) : (1LL << 28))
            || (very_large && !can_split_columns(g))
            || ((uintptr_t(g.a) | uintptr_t(g.b) | uintptr_t(g.c)) & 15)
            || float32_matmul_tier() != F32_HIGHEST) return false;

    // The runtime can submit from distinct threads. Keep the Lt handle and
    // admission/timing state local to the submitting thread and device.
    static thread_local States states;
    const auto& backend = backend_ops(BackendId::Rocm);
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto stream_capturing = [&] {
        hipStreamCaptureStatus capture;
        check_hip(hipStreamIsCapturing(stream, &capture), "FP32 matmul capture query");
        return capture != hipStreamCaptureStatusNone;
    };
    auto dev = states.devices.find(device);
    if (dev == states.devices.end()) {
        if (graph_capture_active() || stream_capturing()) return false;
        hipDeviceProp_t props{};
        check_hip(hipGetDeviceProperties(&props, device), "FP32 matmul device properties");
        dev = states.devices.try_emplace(device).first;
        dev->second.eligible = !std::strncmp(props.gcnArchName, "gfx928", 6)
            && (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    }
    auto& state = dev->second;
    if (!state.eligible) return false;
    const Key key{g.ta, g.tb, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.batch, g.sa, g.sb, g.sc};
    auto entry = state.plans.find(key);
    if (entry == state.plans.end() || !entry->second.settled) {
        if (graph_capture_active() || stream_capturing()) return false;
        // Admit only a bounded number of keys per device/thread. A miss at
        // capacity stays on SGEMM instead of repeatedly tuning evicted shapes.
        if (entry == state.plans.end()) {
            if (state.plans.size() < plan_limit) state.plans.try_emplace(key);
            return false;  // Don't tune a geometry that has only run once.
        }
        tune(device, stream, state, entry->second, g, very_large);
    }
    auto& plan = entry->second;
    if (plan.algorithm == Algorithm::GemmEx) return submit_ex(hipblas_bind_stream(device), g);
    if (plan.algorithm == Algorithm::SplitColumns)
        return submit_split_columns(hipblas_bind_stream(device), g, plan.groups);
    if (plan.algorithm == Algorithm::Lt) {
        ASSERTop(backend.current_device(), ==, device);
        // The executor pins this scratch address until the recording is
        // released. Neither the plan nor the handle owns graph workspace.
        const auto bytes = plan.winner.workspaceSize;
        // For external HIP recordings Jittor cannot retain the allocation.
        if (bytes && !graph_capture_active() && stream_capturing()) return false;
        auto workspace = bytes ? runtime_executor().alloc_temp(bytes) : Allocation();
        return submit_lt(state, plan, g, plan.winner, workspace.ptr, stream);
    }
    return false;
}

} // namespace jittor::hipblas_matmul_tune
#endif // IS_ROCM && HAS_ROCM_HIPBLASLT
