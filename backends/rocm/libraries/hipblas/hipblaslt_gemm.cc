#ifdef IS_ROCM
#include "hipblaslt_gemm.h"
#include "linear_bias.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>

namespace jittor {
namespace {
constexpr size_t workspace_limit = 64 << 20;
constexpr size_t candidate_limit = 12;
constexpr size_t large_candidate_limit = 20;
constexpr size_t plan_limit = 256;
constexpr size_t bf16_plan_limit = 512;

void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

bool unavailable(hipblasStatus_t status) {
    return status == HIPBLAS_STATUS_NOT_SUPPORTED || status == HIPBLAS_STATUS_ARCH_MISMATCH
        || status == HIPBLAS_STATUS_INVALID_VALUE;
}

struct Gemm {
    hipblasOperation_t ta, tb;
    int m, n, k, lda, ldb, ldc;
    hipDataType input, output;
    const void *a, *b, *bias;
    void* c;
    HipblasLtEpilogue epilogue = HipblasLtEpilogue::None;
    int64 stride_a = 0, stride_b = 0, stride_c = 0;
    int batch = 0;
};

hipblasLtEpilogue_t lt_epilogue(HipblasLtEpilogue act, bool bias) {
    switch (act) {
    case HipblasLtEpilogue::Relu: return bias ? HIPBLASLT_EPILOGUE_RELU_BIAS : HIPBLASLT_EPILOGUE_RELU;
    case HipblasLtEpilogue::GeluTanh: return bias ? HIPBLASLT_EPILOGUE_GELU_BIAS : HIPBLASLT_EPILOGUE_GELU;
    // Use the documented ABI values: some upstream headers have no SiLU
    // spelling. An SDK without this epilogue can decline the descriptor or
    // return no algorithms; never substitute another activation.
    case HipblasLtEpilogue::Silu: return static_cast<hipblasLtEpilogue_t>(bias ? 22 : 20);
    default: return bias ? HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_DEFAULT;
    }
}

// Include actual pointer alignment (up to a 16-byte vector load) rather than
// sharing a result tuned on base allocations with an offset view.
unsigned alignment(const void* p) {
    auto address = reinterpret_cast<uintptr_t>(p);
    return unsigned((address | 16) & -(address | 16));
}

using PlanKey = std::tuple<int,int,int,int,int,int,int,int,int,int,HipblasLtEpilogue,
    bool,unsigned,unsigned,unsigned,unsigned,int64,int64,int64,int>;
PlanKey key_for(const Gemm& g) {
    return {g.ta, g.tb, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.input, g.output,
        g.epilogue, g.bias != nullptr, alignment(g.a), alignment(g.b), alignment(g.c), alignment(g.bias),
        g.stride_a, g.stride_b, g.stride_c, g.batch};
}

struct Plan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    std::array<hipblasLtMatmulHeuristicResult_t, large_candidate_limit> candidates;
    const void* bias = nullptr;
    int count = 0, selected = -1, hits = 0;
    uint64_t last_use = 0;
    bool observed = false, settled = false;
    bool unfused_ex = false;

    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    ~Plan() {
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    void set_bias(const void* ptr) {
        if (ptr == bias) return;
        check_hipblas(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
            &ptr, sizeof(ptr)), "hipblasLt bias pointer");
        bias = ptr;
    }
};

struct DeviceState {
    hipblasLtHandle_t handle = nullptr;
    std::map<PlanKey, std::unique_ptr<Plan>> plans;
    // Keep plain GEMMs from evicting already-tuned mixed and fused plans.
    std::map<PlanKey, std::unique_ptr<Plan>> plain_plans;
    // Strict FP32 bias tuning must not evict narrow/mixed-output plans.
    std::map<PlanKey, std::unique_ptr<Plan>> fp32_bias_plans;
    uint64_t calls = 0;
    bool gfx928 = false;

    ~DeviceState() {
        plans.clear();
        plain_plans.clear();
        fp32_bias_plans.clear();
        if (handle) hipblasLtDestroy(handle);
    }
};

struct States {
    std::map<int, std::unique_ptr<DeviceState>> devices;
    ~States() {
        int previous = -1;
        const bool restore = hipGetDevice(&previous) == hipSuccess;
        for (auto& entry : devices) {
            if (!entry.second->handle) continue;
            const auto status = hipSetDevice(entry.first);
            if (status == hipSuccess) entry.second.reset();
            else std::fprintf(stderr, "hipBLASLt teardown: %s\n", hipGetErrorString(status));
        }
        if (restore && hipSetDevice(previous) != hipSuccess)
            std::fprintf(stderr, "hipBLASLt teardown: cannot restore device %d\n", previous);
    }
};

DeviceState& state_for(int device) {
    // ROCm uses a per-thread default stream. The handle and mutable bias
    // descriptors belong to the submitting thread, not to a global lock.
    static thread_local States states;
    auto& state = states.devices[device];
    if (!state) {
        hipDeviceProp_t props{};
        check_hip(hipGetDeviceProperties(&props, device), "hipBLASLt device properties");
        state.reset(new DeviceState);
        state->gfx928 = !std::strncmp(props.gcnArchName, "gfx928", 6)
            && (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    }
    return *state;
}

void build_plan(DeviceState& state, Plan& p, const Gemm& g, int requested,
        uint64_t limit = workspace_limit) {
    if (!state.handle)
        check_hipblas(hipblasLtCreate(&state.handle), "hipblasLtCreate");
    check_hipblas(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
        "hipblasLtMatmulDescCreate");
    check_hipblas(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA,
        &g.ta, sizeof(g.ta)), "hipblasLt TRANSA");
    check_hipblas(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB,
        &g.tb, sizeof(g.tb)), "hipblasLt TRANSB");
    if (g.bias || g.epilogue != HipblasLtEpilogue::None) {
        const auto epilogue = lt_epilogue(g.epilogue, g.bias != nullptr);
        const auto status = hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_EPILOGUE,
            &epilogue, sizeof(epilogue));
        if (g.epilogue != HipblasLtEpilogue::None && unavailable(status)) return;
        check_hipblas(status, "hipblasLt epilogue");
    }
    if (g.bias) {
        check_hipblas(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            &g.output, sizeof(g.output)), "hipblasLt bias dtype");
        p.set_bias(g.bias);
    }
    const bool ta = g.ta == HIPBLAS_OP_T, tb = g.tb == HIPBLAS_OP_T;
    check_hipblas(hipblasLtMatrixLayoutCreate(&p.a, g.input, ta ? g.k : g.m, ta ? g.m : g.k,
        g.lda), "hipblasLt A layout");
    check_hipblas(hipblasLtMatrixLayoutCreate(&p.b, g.input, tb ? g.n : g.k, tb ? g.k : g.n,
        g.ldb), "hipblasLt B layout");
    check_hipblas(hipblasLtMatrixLayoutCreate(&p.c, g.output, g.m, g.n, g.ldc), "hipblasLt C layout");
    if (g.batch > 1) {
        for (const auto& [layout, stride] : {std::make_pair(p.a, g.stride_a),
                {p.b, g.stride_b}, {p.c, g.stride_c}}) {
            check_hipblas(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &g.batch, sizeof(g.batch)), "hipblasLt batch count");
            check_hipblas(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &stride, sizeof(stride)), "hipblasLt batch stride");
        }
    }
    struct Preference {
        hipblasLtMatmulPreference_t value = nullptr;
        ~Preference() { if (value) hipblasLtMatmulPreferenceDestroy(value); }
    } pref;
    check_hipblas(hipblasLtMatmulPreferenceCreate(&pref.value), "hipblasLt preference");
    check_hipblas(hipblasLtMatmulPreferenceSetAttribute(pref.value,
        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)), "hipblasLt workspace preference");
    requested = std::min<int>(requested, int(p.candidates.size()));
    int count = 0;
    auto status = hipblasLtMatmulAlgoGetHeuristic(state.handle, p.desc,
        p.a, p.b, p.c, p.c, pref.value, requested, p.candidates.data(), &count);
    if (!unavailable(status)) {
        check_hipblas(status, "hipblasLtMatmulAlgoGetHeuristic");
        const int n = std::min<int>(count, int(p.candidates.size()));
        for (int i = 0; i < n; ++i) {
            const auto& result = p.candidates[i];
            if (result.state == HIPBLAS_STATUS_SUCCESS && result.workspaceSize <= limit
                    && p.count < int(p.candidates.size()))
                p.candidates[p.count++] = result;
        }
    }
    if (p.count) p.selected = 0;
}

bool submit(hipblasLtHandle_t handle, Plan& p, const Gemm& g, int index,
        void* workspace, hipStream_t stream) {
    const float alpha = 1, beta = 0;
    auto& candidate = p.candidates[index];
    auto status = hipblasLtMatmul(handle, p.desc, &alpha, g.a, p.a, g.b, p.b, &beta,
        g.c, p.c, g.c, p.c, &candidate.algo, workspace, candidate.workspaceSize, stream);
    if (unavailable(status)) return false;
    check_hipblas(status, "hipblasLtMatmul");
    return true;
}

bool gemm_ex(int device, const Gemm& g) {
    const float alpha = 1, beta = 0;
    const auto type = g.input == HIP_R_32F ? hipblas_gemm_types::f32
        : (g.input == HIP_R_16BF ? hipblas_gemm_types::bf16 : hipblas_gemm_types::f16);
    const auto output = g.output == HIP_R_32F ? hipblas_gemm_types::f32 : type;
    const auto handle = hipblas_bind_stream(device);
    const auto status = g.batch ? hipblasGemmStridedBatchedEx(handle, g.ta, g.tb, g.m, g.n, g.k,
        &alpha, g.a, type, g.lda, g.stride_a, g.b, type, g.ldb, g.stride_b, &beta,
        g.c, output, g.ldc, g.stride_c, g.batch, hipblas_gemm_types::compute_f32, HIPBLAS_GEMM_DEFAULT)
        : hipblasGemmEx(handle, g.ta, g.tb, g.m, g.n, g.k, &alpha, g.a, type, g.lda,
            g.b, type, g.ldb, &beta, g.c, output, g.ldc, hipblas_gemm_types::compute_f32,
            HIPBLAS_GEMM_DEFAULT);
    // GemmEx is an optional alternative to SGEMM for strict FP32 bias.
    // Mixed/narrow callers, which rely on GemmEx as their fallback, retain
    // the existing error handling.
    if (g.input == HIP_R_32F && unavailable(status)) return false;
    check_hipblas(status, "hipBLASLt GemmEx baseline");
    return true;
}

bool fp32_bias_ex(int device, hipStream_t stream, const Gemm& g) {
    if (!gemm_ex(device, g)) return false;
    check_hip(hip_linear_bias_f32(static_cast<float*>(g.c),
        static_cast<const float*>(g.bias), int64(g.m) * g.n, g.m, stream),
        "hipBLASLt unfused FP32 bias");
    return true;
}

struct Timing {
    hipEvent_t begin = nullptr, end = nullptr;

    Timing() {
        check_hip(hipEventCreate(&begin), "hipBLASLt start event");
        check_hip(hipEventCreate(&end), "hipBLASLt end event");
    }
    ~Timing() {
        if (begin) (void)hipEventDestroy(begin);
        if (end) (void)hipEventDestroy(end);
    }
    template<class Launch>
    float measure(hipStream_t stream, Launch launch) {
        if (!launch()) return 0;
        check_hip(hipEventRecord(begin, stream), "hipBLASLt record start");
        for (int rep = 0; rep < 2; ++rep)
            if (!launch()) return 0;
        check_hip(hipEventRecord(end, stream), "hipBLASLt record end");
        check_hip(hipEventSynchronize(end), "hipBLASLt synchronize timing");
        float elapsed = 0;
        check_hip(hipEventElapsedTime(&elapsed, begin, end), "hipBLASLt elapsed time");
        return elapsed;
    }
};

void tune(DeviceState& state, Plan& p, const Gemm& g, int device, hipStream_t stream, bool compare_ex,
        const std::function<void()>& fallback) {
    // Each trial overwrites only this op's output (beta=0). There are no
    // host waits or trial allocations on the capture path. Time GemmEx too:
    // some layouts (e.g. BF16 NT) already have a fast mixed-output solution.
    size_t bytes = 0;
    for (int i = 0; i < p.count; ++i)
        bytes = std::max(bytes, p.candidates[i].workspaceSize);
    auto workspace = bytes ? Allocation(runtime_executor().temp_allocator, bytes) : Allocation();
    Timing timing;
    const bool fp32_bias = g.input == HIP_R_32F && g.output == HIP_R_32F && g.bias;
    const bool strict_bias = fp32_bias && g.epilogue == HipblasLtEpilogue::None;
    auto launch_baseline = [&] {
        if (fallback) {
            fallback();
        } else if (compare_ex) {
            gemm_ex(device, g);
        } else {
            // Compare the actual fallback, including its bias pass. The
            // default BLAS math mode and Lt's 32F descriptor both retain
            // strict FP32 accumulation; do not benchmark XF32 candidates.
            const float alpha = 1, beta = 0;
            check_hipblas(hipblasSgemm(hipblas_bind_stream(device), g.ta, g.tb,
                g.m, g.n, g.k, &alpha, static_cast<const float*>(g.a), g.lda,
                static_cast<const float*>(g.b), g.ldb, &beta,
                static_cast<float*>(g.c), g.ldc), "hipBLASLt FP32 fallback timing");
            check_hip(hip_linear_bias_f32(static_cast<float*>(g.c),
                static_cast<const float*>(g.bias), int64(g.m) * g.n, g.m, stream),
                "hipBLASLt FP32 bias timing");
        }
        return true;
    };
    float baseline = (fallback || compare_ex || fp32_bias) ? timing.measure(stream, launch_baseline) : 0;
    auto launch_unfused_ex = [&] { return fp32_bias_ex(device, stream, g); };
    float best = 0.9f * baseline;
    int chosen = -1;
    // Preserve the original fused heuristic on a near tie. Selecting the
    // unfused path must pay for its additional launch and output traffic.
    for (int i = 0; i < p.count; ++i) {
        const float elapsed = timing.measure(stream, [&] {
            return submit(state.handle, p, g, i, workspace.ptr, stream);
        });
        if (elapsed > 0 && ((strict_bias && chosen < 0) || !best
                || elapsed < best * (chosen < 0 ? 1.f : 0.95f))) {
            best = elapsed;
            chosen = i;
        }
    }
    // Compare against a warm baseline as well, especially on a device that
    // entered the sweep at a lower clock. Keep the incumbent on a near tie.
    bool unfused_ex = false;
    if (strict_bias) {
        baseline = std::min(baseline, timing.measure(stream, launch_baseline));
        const auto ex = timing.measure(stream, launch_unfused_ex);
        unfused_ex = ex > 0 && ex < 0.95f * baseline;
        const float unfused = unfused_ex ? ex : baseline;
        if (chosen >= 0) {
            // Retest the winning fused candidate after clocks have settled.
            const auto warm = timing.measure(stream, [&] {
                return submit(state.handle, p, g, chosen, workspace.ptr, stream);
            });
            // Small products were already tuned against SGEMM, with a
            // margin in favor of the fallback. For formerly untuned large
            // products retain the fused incumbent unless unfusing wins.
            const bool previously_tuned = double(g.m) * g.n * g.k <= (1LL << 31);
            if (warm <= 0 || (previously_tuned ? warm >= 0.9f * unfused : unfused < 0.9f * warm))
                chosen = -1;
            else best = warm;
        }
        unfused_ex = chosen < 0 && unfused_ex;
        LOGv << "hipBLASLt strict FP32 bias plan" << chosen << "GemmEx" << unfused_ex
             << "geometry" << g.m << g.n << g.k << "SGEMM+bias ms" << baseline / 2
             << "GemmEx+bias ms" << ex / 2 << "selected ms" << (chosen < 0 ? unfused : best) / 2;
    } else if (compare_ex && g.output == HIP_R_16BF && chosen >= 0) {
        baseline = std::min(baseline, timing.measure(stream, launch_baseline));
        if (best >= 0.9f * baseline) chosen = -1;
    }
    p.unfused_ex = unfused_ex;
    p.selected = chosen;
    p.settled = true;
    if (compare_ex && g.output == HIP_R_16BF)
        LOGvv << "hipBLASLt BF16 plan" << chosen << "geometry" << g.m << g.n << g.k << g.batch
              << "baseline ms" << baseline / 2 << "selected ms" << (chosen < 0 ? baseline : best) / 2
              << "workspace" << (chosen < 0 ? 0 : p.candidates[chosen].workspaceSize);
    if (g.epilogue != HipblasLtEpilogue::None)
        LOGvv << "hipBLASLt activation plan" << int(g.epilogue) << "candidate" << chosen
              << "geometry" << g.n << g.m << g.k;
}

bool try_gemm(int device, hipStream_t stream, const Gemm& g, bool mixed,
        const std::function<void()>& fallback = {}) {
    const double work = double(g.m) * g.n * g.k * std::max(1, g.batch);
    const bool plain = !mixed && !g.bias && g.epilogue == HipblasLtEpilogue::None;
    const bool sizeable = g.m >= 16 && g.n >= 16 && work >= (1 << 24);
    if (plain && (g.input != HIP_R_16BF || g.output != HIP_R_16BF || work < (1LL << 29)
            || g.m < 128 || g.n < 128 || g.k < 128
            || ((uintptr_t(g.a) | uintptr_t(g.b) | uintptr_t(g.c)) & 15)
            || ((g.lda | g.ldb | g.ldc | g.stride_a | g.stride_b | g.stride_c) & 7))) return false;
    if (mixed && (!sizeable || alignment(g.a) < 16 || alignment(g.b) < 16)) return false;
    auto& state = state_for(device);
    const bool activation = g.epilogue != HipblasLtEpilogue::None;
    if ((plain || mixed || activation) && !state.gfx928) return false;
    if (activation && (!fallback || !sizeable || g.ldc != g.m)) return false;
    // Do not autotune small/decode products or expensive same-output
    // one-off GEMMs. Existing biased dispatch otherwise retains its heuristic.
    const bool fp32_bias = g.input == HIP_R_32F && g.output == HIP_R_32F
        && g.bias && g.ldc == g.m;
    // On gfx928 the large BF16 heuristic list can place substantially
    // faster zero-workspace solutions after the first dozen candidates.
    // Tune only repeated, aligned, compute-heavy products; leave the
    // existing workspace cap and small-product policy intact.
    const bool large_bf16 = state.gfx928 && g.input == HIP_R_16BF
        && g.output == HIP_R_16BF && g.bias && work > (1LL << 31)
        && g.m >= 512 && g.n >= 512 && g.k >= 512
        && alignment(g.a) == 16 && alignment(g.b) == 16
        && alignment(g.c) == 16 && alignment(g.bias) == 16;
    // The fused FP32 epilogue and ordinary SGEMM can use different kernel
    // families. In particular, a large output does not guarantee that the
    // fused kernel wins against SGEMM followed by a bias pass. Measure that
    // whole alternative even for large projections, on repeated geometries.
    const bool tune_fp32_bias = state.gfx928 && sizeable && fp32_bias && !activation;
    const bool tune_plan = activation || tune_fp32_bias || (state.gfx928 && sizeable
        && g.input != HIP_R_32F && (mixed || work <= (1LL << 31) || large_bf16));
    auto capturing = [&] {
        if (graph_capture_active()) return true;
        hipStreamCaptureStatus capture;
        check_hip(hipStreamIsCapturing(stream, &capture), "hipBLASLt capture query");
        return capture != hipStreamCaptureStatusNone;
    };
    auto key = key_for(g);
    auto& plans = plain ? state.plain_plans : (tune_fp32_bias ? state.fp32_bias_plans : state.plans);
    auto found = plans.find(key);
    if (found == plans.end()) {
        if (tune_fp32_bias && (capturing() || plans.size() >= plan_limit)) return false;
        if (plain) {
            // No search on a one-off GEMM or a first encounter in capture.
            // Evict least-recently-used plans when capacity is reached.
            if (!capturing()) {
                if (plans.size() >= bf16_plan_limit) {
                    const auto oldest = std::min_element(plans.begin(), plans.end(),
                        [](const auto& a, const auto& b) { return a.second->last_use < b.second->last_use; });
                    plans.erase(oldest);
                }
                auto p = std::make_unique<Plan>();
                p->hits = 1;
                p->last_use = ++state.calls;
                plans.emplace(key, std::move(p));
            }
            return false;
        }
        auto p = std::make_unique<Plan>();
        build_plan(state, *p, g, (large_bf16 || tune_fp32_bias) ? large_candidate_limit
            : (tune_plan ? candidate_limit : 4));
        if (plans.size() == plan_limit) {
            const auto oldest = std::min_element(plans.begin(), plans.end(),
                [](const auto& a, const auto& b) { return a.second->last_use < b.second->last_use; });
            plans.erase(oldest);
        }
        found = plans.emplace(key, std::move(p)).first;
    }
    found->second->last_use = ++state.calls;
    if (plain && !found->second->settled) {
        if (capturing()) return false;
        // Require smaller shapes to repeat across multiple forward passes before
        // paying for 20-candidate hipBLASLt autotuning, so variable-length
        // microbatches (e.g. RL/NLP with small M) do not burn ~50ms tuning
        // one-off geometries, while giant single-layer GEMMs (e.g. lm_head)
        // tune immediately and large-batch transformer layers tune in warmup.
        const bool all_large = g.m >= 512 && g.n >= 512 && g.k >= 512;
        const int tune_after = (all_large && work >= (1LL << 35)) ? 2 : (all_large ? 40 : 120);
        if (++found->second->hits < tune_after) return false;
        // Prefer only scratch-free plans for ordinary BF16. Build and tune into
        // a clean temporary Plan so an exception during tuning never leaves a
        // partially populated cached Plan to overflow candidates or leak handles.
        auto candidate = std::make_unique<Plan>();
        candidate->last_use = found->second->last_use;
        build_plan(state, *candidate, g, g.batch > 1 ? candidate_limit : large_candidate_limit, 0);
        if (candidate->count) tune(state, *candidate, g, device, stream, true, {});
        candidate->settled = true;
        found->second = std::move(candidate);
    }
    auto& p = *found->second;
    if (p.unfused_ex) return fp32_bias_ex(device, stream, g);
    if (p.selected < 0) return false;
    p.set_bias(g.bias);
    if (tune_plan && !p.settled) {
        if (!capturing()) {
            // Avoid paying for all candidates on one-off biased projections.
            // Mixed-output GEMMs can hit the slow fallback on their first call.
            if (mixed || p.observed) tune(state, p, g, device, stream, mixed, fallback);
            p.observed = true;
        }
        // A cold capture or one-off activation uses the fallback, never an
        // unmeasured Lt plan. Captured workspace addresses cannot be retuned.
        if (activation && !p.settled) return false;
    }
    if (p.unfused_ex) return fp32_bias_ex(device, stream, g);
    if (p.selected < 0) return false;
    // Allocate only the already-selected workspace. The executor holds its
    // recorded address for the lifetime of a captured graph.
    const auto bytes = p.candidates[p.selected].workspaceSize;
    // External recordings do not retain Jittor allocator scratch.
    if (bytes && !graph_capture_active() && capturing()) return false;
    auto workspace = bytes ? Allocation(runtime_executor().temp_allocator, bytes) : Allocation();
    return submit(state.handle, p, g, p.selected, workspace.ptr, stream);
}
} // namespace

bool try_hipblaslt_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, hipDataType input, hipDataType output,
    const void* bias, HipblasLtEpilogue epilogue, const std::function<void()>& fallback) {
    return try_gemm(device, stream, {trans_a, trans_b, m, n, k, lda, ldb, ldc,
        input, output, a, b, bias, c, epilogue}, false, fallback);
}

bool try_hipblaslt_bf16_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, int64 stride_a, int64 stride_b,
    int64 stride_c, int batch) {
    return try_gemm(device, stream, {trans_a, trans_b, m, n, k, lda, ldb, ldc,
        HIP_R_16BF, HIP_R_16BF, a, b, nullptr, c, HipblasLtEpilogue::None,
        stride_a, stride_b, stride_c, batch}, false);
}

void hipblas_mixed_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, bool bf16) {
    const Gemm g{trans_a, trans_b, m, n, k, lda, ldb, ldc,
        bf16 ? HIP_R_16BF : HIP_R_16F, HIP_R_32F, a, b, nullptr, c};
    if (!try_gemm(device, stream, g, true)) gemm_ex(device, g);
}

} // namespace jittor
#endif // IS_ROCM
