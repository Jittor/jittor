// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
// Backend (graph API) execution of 2-D convolutions with a plan cache.
//
// The legacy cuDNN API redoes its heuristics and builds an execution plan
// inside every call: on cuDNN 8.9 cudnnGetConvolution*WorkspaceSize plus
// cudnnConvolution* cost about 110us of CPU per call, whether or not the
// descriptors are reused. The backend API builds the plan once per
// (kind, shapes, strides, dtypes, parameters, numerics) and executes it for
// about 12us. Each convolution op tries this path first and keeps its legacy
// code as the fallback for anything the backend declines.
//
// Kernels share the implementation here. Persistent cache storage is owned by
// cudnn_wrapper.cc, so separately loaded JIT translation units share one bank
// per device and teardown has one explicit owner.
#include <algorithm>
#include <cudnn.h>
#include <cstring>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "cudnn_wrapper.h"
#include "core/executor.h"
#include "cudnn_descriptor.h"
#include <memory>
#include "cache_device_scope.h"
#include "stream_compat.h"
#include "runtime/device.h"

namespace jittor {

enum ConvPlanKind { CONV_PLAN_FWD = 0, CONV_PLAN_BWD_DATA = 1, CONV_PLAN_BWD_FILTER = 2 };

// All int64 so the struct has no padding: its bytes are the cache key.
// Extents are 5 wide and spatial parameters 3 wide so one struct covers both
// 2-D (rank 4) and 3-D (rank 5) convolutions; unused tail entries stay zero.
struct ConvPlanRequest {
    int64 kind;
    int64 spatial_dims;         // 2 or 3; tensor rank = spatial_dims + 2
    int64 dtype_x, dtype_w, dtype_y;
    int64 xdim[5], xstride[5], wdim[5], wstride[5], ydim[5], ystride[5];
    int64 pad[3], stride[3], dilation[3];
    int64 allow_tf32;           // tensor-op numerics for fp32 operands
    int64 benchmark;            // time the candidate plans instead of trusting heuristic order
    int64 deterministic;        // require deterministic engines only
    int64 workspace_ratio_bits; // float bit pattern of max_workspace_ratio
};

static_assert(sizeof(ConvPlanRequest) == sizeof(int64) * (9 + 6 * 5 + 3 * 3),
              "ConvPlanRequest has padding; its bytes are the cache key");

struct ConvPlanRequestHash {
    size_t operator()(const ConvPlanRequest& r) const {
        const unsigned char* p = (const unsigned char*)&r;
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof(r); i++) { h ^= p[i]; h *= 1099511628211ull; }
        return (size_t)h;
    }
};
struct ConvPlanRequestEq {
    bool operator()(const ConvPlanRequest& a, const ConvPlanRequest& b) const {
        return memcmp(&a, &b, sizeof(a)) == 0;
    }
};

struct ConvPlanEntry {
    int device = -1;
    cudaStream_t stream = nullptr;
    uint64* destroy_counter = nullptr;
    cudnnBackendDescriptor_t plan = nullptr;
    int64 workspace = 0;
    float best_ms = 1e30f;
    int8_t prefer_legacy_winograd = -1;
    // Descriptors the plan was built from, kept alive with it.
    std::vector<cudnnBackendDescriptor_t> owned;
    bool valid = false;
    ConvPlanEntry() = default;
    ConvPlanEntry(const ConvPlanEntry&) = delete;
    ConvPlanEntry& operator=(const ConvPlanEntry&) = delete;
    ConvPlanEntry(ConvPlanEntry&& other) noexcept
        : device(other.device), stream(other.stream), destroy_counter(other.destroy_counter), plan(other.plan),
          workspace(other.workspace), best_ms(other.best_ms),
          prefer_legacy_winograd(other.prefer_legacy_winograd),
          owned(std::move(other.owned)), valid(other.valid) {
        other.plan = nullptr;
        other.owned.clear();
    }
    ~ConvPlanEntry() {
        if (!plan && owned.empty()) return;
        CacheDeviceScope scope(device, true);
        if (!scope.active) return;
        wait_for_cached_plan(stream);
        if (plan) {
            auto status = cudnnBackendDestroyDescriptor(plan);
            peekCudaErrorsAlways(status);
            if (status == CUDNN_STATUS_SUCCESS && destroy_counter) ++*destroy_counter;
        }
        for (auto iter = owned.rbegin(); iter != owned.rend(); ++iter)
            if (*iter) peekCudaErrorsAlways(cudnnBackendDestroyDescriptor(*iter));
    }
};

using ConvPlanCache = std::unordered_map<ConvPlanRequest, ConvPlanEntry,
    ConvPlanRequestHash, ConvPlanRequestEq>;
ConvPlanCache& conv_plan_cache();
extern std::atomic<uint64> cudnn_plan_cache_epoch;
void initialize_conv_plan_owner(ConvPlanEntry& entry);

// Strides of a KCRS filter stored as oihw (NCHW) or ohwi (NHWC).
inline void conv_plan_filter_strides(int64* s, const int* d, bool nhwc) {
    if (nhwc) { s[0] = (int64)d[1]*d[2]*d[3]; s[1] = 1; s[2] = (int64)d[3]*d[1]; s[3] = d[1]; }
    else      { s[0] = (int64)d[1]*d[2]*d[3]; s[1] = (int64)d[2]*d[3]; s[2] = d[3]; s[3] = 1; }
}

// Strides of a KCDHW filter stored as ocdhw (NCDHW) or odhwc (NDHWC).
inline void conv_plan_filter_strides_3d(int64* s, const int* d, bool ndhwc) {
    if (ndhwc) {
        s[0] = (int64)d[1]*d[2]*d[3]*d[4];
        s[1] = 1;
        s[2] = (int64)d[3]*d[4]*d[1];
        s[3] = (int64)d[4]*d[1];
        s[4] = d[1];
    } else {
        s[0] = (int64)d[1]*d[2]*d[3]*d[4];
        s[1] = (int64)d[2]*d[3]*d[4];
        s[2] = (int64)d[3]*d[4];
        s[3] = d[4];
        s[4] = 1;
    }
}

namespace conv_plan_detail {

struct Desc {
    cudnnBackendDescriptor_t d = nullptr;
    bool ok = true;
    explicit Desc(cudnnBackendDescriptorType_t t) {
        ok = cudnnBackendCreateDescriptor(t, &d) == CUDNN_STATUS_SUCCESS;
    }
    ~Desc() { if (d) cudnnBackendDestroyDescriptor(d); }
    cudnnBackendDescriptor_t release() { auto r = d; d = nullptr; return r; }
    void set(cudnnBackendAttributeName_t n, cudnnBackendAttributeType_t t, int64 count, const void* v) {
        if (ok) ok = cudnnBackendSetAttribute(d, n, t, count, (void*)v) == CUDNN_STATUS_SUCCESS;
    }
    void finalize() { if (ok) ok = cudnnBackendFinalize(d) == CUDNN_STATUS_SUCCESS; }
};

inline bool tensor(Desc& t, int64 uid, int64 dtype, int64 rank, const int64* dims, const int64* strides) {
    cudnnDataType_t dt = (cudnnDataType_t)dtype; int64 align = 16;
    t.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dt);
    t.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, rank, dims);
    t.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, rank, strides);
    t.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
    t.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &align);
    t.finalize();
    return t.ok;
}

// Engines that need runtime compilation are never used; for fp32 operands
// without tensor-op permission, engines that use tensor cores or down-convert
// inputs are skipped so the numerics match the legacy FMA path.
inline bool engine_allowed(cudnnBackendDescriptor_t cfg, bool fp32, bool allow_tf32,
                           bool deterministic) {
    Desc eng(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    int64_t n = 0;
    if (!eng.ok || cudnnBackendGetAttribute(cfg, CUDNN_ATTR_ENGINECFG_ENGINE,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &eng.d) != CUDNN_STATUS_SUCCESS)
        return false;
    cudnnBackendBehaviorNote_t behavior[CUDNN_BEHAVIOR_NOTE_TYPE_COUNT];
    if (cudnnBackendGetAttribute(eng.d, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE,
            CUDNN_BEHAVIOR_NOTE_TYPE_COUNT, &n, behavior) == CUDNN_STATUS_SUCCESS)
        for (int64_t i = 0; i < n; i++)
            if (behavior[i] == CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) return false;
    if ((fp32 && !allow_tf32) || deterministic) {
        cudnnBackendNumericalNote_t numerical[CUDNN_NUMERICAL_NOTE_TYPE_COUNT];
        auto status = cudnnBackendGetAttribute(eng.d, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                CUDNN_TYPE_NUMERICAL_NOTE, CUDNN_NUMERICAL_NOTE_TYPE_COUNT, &n, numerical);
        if (status != CUDNN_STATUS_SUCCESS) {
            if (deterministic) return false;
        } else {
            for (int64_t i = 0; i < n; i++) {
                if (fp32 && !allow_tf32
                        && (numerical[i] == CUDNN_NUMERICAL_NOTE_TENSOR_CORE
                            || numerical[i] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS))
                    return false;
                if (deterministic && numerical[i] == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC)
                    return false;
            }
        }
    }
    return true;
}

inline bool execute(cudnnBackendDescriptor_t plan, void* x, void* w, void* y, void* ws) {
    Desc vp(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    void* ptrs[] = {x, w, y}; int64 uids[] = {1, 2, 3};
    vp.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, ptrs);
    vp.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, uids);
    vp.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &ws);
    vp.finalize();
    if (!vp.ok) return false;
    return cudnnBackendExecute(cudnn_handle, plan, vp.d) == CUDNN_STATUS_SUCCESS;
}

// Builds the plan for a request. Candidate engine configurations come from
// the heuristics (mode B, then A, then the fallback list); with benchmark
// set, up to six candidates are timed on the real buffers, as the legacy
// cudnnFind path does.
inline void build(const ConvPlanRequest& r, ConvPlanEntry& e, void* x, void* w, void* y) {
    e.valid = false;
    const int64 nd = r.spatial_dims;
    if (nd != 2 && nd != 3) return;
    const int64 rank = nd + 2;
    bool fp32 = r.dtype_x == CUDNN_DATA_FLOAT;
    Desc X(CUDNN_BACKEND_TENSOR_DESCRIPTOR), W(CUDNN_BACKEND_TENSOR_DESCRIPTOR), Y(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    if (!tensor(X, 1, r.dtype_x, rank, r.xdim, r.xstride)) return;
    if (!tensor(W, 2, r.dtype_w, rank, r.wdim, r.wstride)) return;
    if (!tensor(Y, 3, r.dtype_y, rank, r.ydim, r.ystride)) return;
    Desc conv(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    cudnnDataType_t comp = CUDNN_DATA_FLOAT; cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
    conv.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp);
    conv.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode);
    conv.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &nd);
    conv.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, nd, r.pad);
    conv.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, nd, r.pad);
    conv.set(CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, nd, r.dilation);
    conv.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, nd, r.stride);
    conv.finalize();
    if (!conv.ok) return;
    cudnnBackendDescriptorType_t optype; cudnnBackendAttributeName_t ax, aw, ay, aconv, aalpha, abeta;
    if (r.kind == CONV_PLAN_FWD) {
        optype = CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR;
        ax = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X; aw = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W;
        ay = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y; aconv = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC;
        aalpha = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA; abeta = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA;
    } else if (r.kind == CONV_PLAN_BWD_DATA) {
        optype = CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR;
        ax = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX; aw = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W;
        ay = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY; aconv = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC;
        aalpha = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA; abeta = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA;
    } else {
        optype = CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR;
        ax = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X; aw = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW;
        ay = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY; aconv = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC;
        aalpha = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA; abeta = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA;
    }
    Desc op(optype);
    float alpha = 1, beta = 0;
    op.set(ax, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &X.d);
    op.set(aw, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &W.d);
    op.set(ay, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &Y.d);
    op.set(aconv, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv.d);
    op.set(aalpha, CUDNN_TYPE_FLOAT, 1, &alpha);
    op.set(abeta, CUDNN_TYPE_FLOAT, 1, &beta);
    op.finalize();
    if (!op.ok) return;
    Desc graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &cudnn_handle);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op.d);
    graph.finalize();
    if (!graph.ok) return;

    const uint32_t bits = r.workspace_ratio_bits;
    float ratio;
    memcpy(&ratio, &bits, sizeof(ratio));
    const int64 limit = cudnn_workspace_limit(ratio);
    cudnnBackendHeurMode_t modes[] = {CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK};
    struct Candidate {
        std::unique_ptr<void, decltype(&cudnnBackendDestroyDescriptor)> plan;
        int64 ws;
        Candidate(cudnnBackendDescriptor_t d, int64 bytes)
            : plan(d, cudnnBackendDestroyDescriptor), ws(bytes) {}
    };
    std::vector<Candidate> candidates;
    Candidate first_with_workspace{nullptr, 0};
    // A search allocation counts towards the peak even if its plan loses.
    // Scale scratch with the working set, leaving room for small GEMM plans
    // and bounding speculative allocations on large devices. Keep the least
    // expensive alternative if no engine fits this soft budget.
    const auto elements = [rank](const int64* dim) {
        int64 total = 1;
        for (int64 i = 0; i < rank; i++) total *= dim[i];
        return total;
    };
    const int64 operand_bytes = (elements(r.xdim) + elements(r.wdim) + elements(r.ydim))
        * (fp32 ? 4 : 2);
    const int64 search_budget = cudnn_search_budget(nd, operand_bytes);
    Candidate smallest_over_budget{nullptr, 0};
    const auto singleton_axis = [&](int axis) {
        return r.xdim[axis] == 1 && r.wdim[axis] == 1 && r.ydim[axis] == 1;
    };
    // For short FP32 signal filters, cuDNN can rank FFT tiling ahead of a
    // direct engine. The workspace and many transform launches dominate for
    // these small stencils. Prefer a workspace-free plan during heuristic
    // selection, keeping cuDNN's first usable plan if it needs scratch.
    const bool prefer_no_workspace = nd == 2 && !r.benchmark && r.kind == CONV_PLAN_FWD
        && fp32 && !r.allow_tf32 && (singleton_axis(2) || singleton_axis(3))
        && r.wdim[2] * r.wdim[3] <= 32;
    cudaStream_t stream = cuda_compute_stream(current_device());
    const bool can_time = r.benchmark && cudnn_can_time(stream);
    int max_candidates = can_time ? 20 : 1;
    for (auto mode : modes) {
        if (mode == CUDNN_HEUR_MODE_FALLBACK && !candidates.empty()) break;
        const int mode_cap = can_time
            ? (mode == CUDNN_HEUR_MODE_B ? 12 : max_candidates)
            : 1;
        Desc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        heur.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph.d);
        heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &mode);
        heur.finalize();
        if (!heur.ok) continue;
        int64_t count = 0;
        if (cudnnBackendGetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                0, &count, nullptr) != CUDNN_STATUS_SUCCESS || count <= 0) continue;
        std::vector<cudnnBackendDescriptor_t> cfgs(count, nullptr);
        for (auto& c : cfgs) cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &c);
        int64_t got = 0;
        cudnnBackendGetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            count, &got, cfgs.data());
        for (int64_t i = 0; i < got && (int)candidates.size() < mode_cap; i++) {
            if (!engine_allowed(cfgs[i], fp32, r.allow_tf32, r.deterministic != 0)) continue;
            Desc plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &cudnn_handle);
            plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfgs[i]);
            plan.finalize();
            if (!plan.ok) continue;
            int64_t n = 0, ws = 0;
            if (cudnnBackendGetAttribute(plan.d, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
                    1, &n, &ws) != CUDNN_STATUS_SUCCESS || ws > limit) continue;
            if (can_time && ws > search_budget) {
                if (!smallest_over_budget.plan || ws < smallest_over_budget.ws) {
                    smallest_over_budget = {plan.release(), ws};
                }
                continue;
            }
            if (prefer_no_workspace && ws > 0) {
                if (!first_with_workspace.plan)
                    first_with_workspace = {plan.release(), ws};
                continue;
            }
            candidates.push_back({plan.release(), ws});
        }
        for (auto c : cfgs) if (c) cudnnBackendDestroyDescriptor(c);
        if (!can_time && !candidates.empty()) break;
    }
    if (candidates.empty() && smallest_over_budget.plan)
        candidates.push_back(std::move(smallest_over_budget));
    if (candidates.empty() && first_with_workspace.plan)
        candidates.push_back(std::move(first_with_workspace));
    if (candidates.empty()) return;
    int best = 0;
    float best_ms = 1e30f;
    if (can_time) {
        // Warm once and time four runs on the active compute stream.
        struct Event {
            cudaEvent_t event;
            Event() { checkCudaErrors(cudaEventCreate(&event)); }
            ~Event() { peekCudaErrorsAlways(cudaEventDestroy(event)); }
        } start, stop;
        for (size_t i = 0; i < candidates.size(); i++) {
            const auto& candidate = candidates[i];
            try {
                CudnnWorkspace ws(candidate.ws, get_allocator(Device{BackendId::Cuda, current_device()}, true));
                auto run = [&] { return execute(candidate.plan.get(), x, w, y, ws.ptr); };
                if (!run()) continue;
                checkCudaErrors(cudaEventRecord(start.event, stream));
                bool ok = run() && run() && run() && run();
                checkCudaErrors(cudaEventRecord(stop.event, stream));
                checkCudaErrors(cudaEventSynchronize(stop.event));
                if (!ok) continue;
                float ms;
                checkCudaErrors(cudaEventElapsedTime(&ms, start.event, stop.event));
                if (ms < best_ms) { best_ms = ms; best = (int)i; }
            } catch (const DeviceOutOfMemoryError&) {
                // A smaller candidate can still fit after a speculative OOM.
                continue;
            }
        }
        if (best_ms >= 1e30f) return;
    }
    e.plan = candidates[best].plan.release();
    e.workspace = candidates[best].ws;
    e.best_ms = best_ms;
    LOGvvv << "cuDNN plan workspace=" >> e.workspace << "limit=" >> limit;
    e.owned.reserve(6);
    e.owned.push_back(X.release()); e.owned.push_back(W.release()); e.owned.push_back(Y.release());
    e.owned.push_back(conv.release()); e.owned.push_back(op.release()); e.owned.push_back(graph.release());
    e.valid = true;
}

} // conv_plan_detail

/** Fill a request from the geometry the three 2-D convolution ops all have.

    They differed in exactly one line -- `req.kind` -- and repeated the other
    fourteen verbatim. The struct's bytes *are* the cache key
    (ConvPlanRequestHash hashes it whole), so a field left unset in one of the
    three copies does not misbehave loudly: it makes two different
    configurations share a plan, and the wrong plan still runs and still
    produces numbers.

    `memset` before the field writes is not tidiness either -- the padding
    between members is hashed with everything else, so an uninitialised gap
    would make the same configuration miss its own cache entry.
 */
inline void conv_plan_fill_policy(
        ConvPlanRequest& r, int64 kind, cudnnDataType_t dtype_x, cudnnMathType_t math_type, float workspace_ratio) {
    // Tensor-op numerics for fp32 operands, and whether to time the
    // candidates: both belong in the key, because both change which plan the
    // build picks.
    r.allow_tf32 = math_type == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    // The default (-1) and an explicit 1 both time candidates; an explicit
    // 0 selects the heuristic path outside inference static-graph capture.
    // During inference static-graph capture (keep_graph == 2 && no_grad),
    // forward half/bf16 convolutions time deterministic heuristic plans once
    // per shape before CUDA-graph replay.
    const bool deterministic = backend_deterministic_algorithms_enabled();
    r.deterministic = deterministic ? 1 : 0;
    const bool half_capture_fwd = kind == CONV_PLAN_FWD
        && (dtype_x == CUDNN_DATA_HALF || dtype_x == CUDNN_DATA_BFLOAT16)
        && cudnn_capture_benchmark_enabled();
    r.benchmark = (!deterministic && (cudnn_benchmark != 0 || half_capture_fwd)) ? 1 : 0;
    uint32_t ws_bits = 0;
    memcpy(&ws_bits, &workspace_ratio, sizeof(ws_bits));
    r.workspace_ratio_bits = ws_bits;
}

inline ConvPlanRequest conv_plan_request(
        int64 kind,
        cudnnDataType_t dtype_x, cudnnDataType_t dtype_w, cudnnDataType_t dtype_y,
        const int dimX[4], const int strideX[4],
        const int dimW[4], bool filter_is_nhwc,
        const int dimY[4], const int strideY[4],
        const int pad[2], const int conv_stride[2], const int dilation[2],
        cudnnMathType_t math_type, float workspace_ratio) {
    ConvPlanRequest r;
    memset(&r, 0, sizeof(r));
    r.kind = kind;
    r.spatial_dims = 2;
    r.dtype_x = dtype_x; r.dtype_w = dtype_w; r.dtype_y = dtype_y;
    for (int i = 0; i < 4; i++) {
        r.xdim[i] = dimX[i]; r.xstride[i] = strideX[i];
        r.ydim[i] = dimY[i]; r.ystride[i] = strideY[i];
        r.wdim[i] = dimW[i];
    }
    conv_plan_filter_strides(r.wstride, dimW, filter_is_nhwc);
    r.pad[0] = pad[0]; r.pad[1] = pad[1];
    r.stride[0] = conv_stride[0]; r.stride[1] = conv_stride[1];
    r.dilation[0] = dilation[0]; r.dilation[1] = dilation[1];
    conv_plan_fill_policy(r, kind, dtype_x, math_type, workspace_ratio);
    return r;
}

inline ConvPlanRequest conv_plan_request_3d(
        int64 kind,
        cudnnDataType_t dtype_x, cudnnDataType_t dtype_w, cudnnDataType_t dtype_y,
        const int dimX[5], const int strideX[5],
        const int dimW[5], bool filter_is_ndhwc,
        const int dimY[5], const int strideY[5],
        const int pad[3], const int conv_stride[3], const int dilation[3],
        cudnnMathType_t math_type, float workspace_ratio) {
    ConvPlanRequest r;
    memset(&r, 0, sizeof(r));
    r.kind = kind;
    r.spatial_dims = 3;
    r.dtype_x = dtype_x; r.dtype_w = dtype_w; r.dtype_y = dtype_y;
    for (int i = 0; i < 5; i++) {
        r.xdim[i] = dimX[i]; r.xstride[i] = strideX[i];
        r.ydim[i] = dimY[i]; r.ystride[i] = strideY[i];
        r.wdim[i] = dimW[i];
    }
    conv_plan_filter_strides_3d(r.wstride, dimW, filter_is_ndhwc);
    for (int i = 0; i < 3; i++) {
        r.pad[i] = pad[i];
        r.stride[i] = conv_stride[i];
        r.dilation[i] = dilation[i];
    }
    conv_plan_fill_policy(r, kind, dtype_x, math_type, workspace_ratio);
    return r;
}

inline ConvPlanEntry* cudnn_conv_backend_entry(const ConvPlanRequest& r, void* x, void* w, void* y) {
    if (r.dtype_x == CUDNN_DATA_DOUBLE || (((uintptr_t)x | (uintptr_t)w | (uintptr_t)y) & 15))
        return nullptr;
    struct LastPlanSlot {
        uint64 epoch = 0;
        cudnnHandle_t handle = nullptr;
        ConvPlanRequest req{};
        ConvPlanEntry* entry = nullptr;
        bool valid = false;
    };
    thread_local LastPlanSlot last;
    const uint64 cur_epoch = cudnn_plan_cache_epoch.load(std::memory_order_acquire);
    if (last.valid && last.epoch == cur_epoch && last.handle == cudnn_handle
            && std::memcmp(&last.req, &r, sizeof(ConvPlanRequest)) == 0) {
        return last.entry;
    }
    auto& cache = conv_plan_cache();
    auto it = cache.find(r);
    if (it == cache.end()) {
        if (cache.size() >= 4096) return nullptr;
        it = cache.emplace(r, ConvPlanEntry()).first;
        initialize_conv_plan_owner(it->second);
        try {
            conv_plan_detail::build(r, it->second, x, w, y);
        } catch (...) {
            cache.erase(it);
            throw;
        }
    }
    auto& e = it->second;
    if (!e.valid) return nullptr;
    last.epoch = cur_epoch;
    last.handle = cudnn_handle;
    last.req = r;
    last.entry = &e;
    last.valid = true;
    return &e;
}

inline void cudnn_conv_backend_execute_entry(const ConvPlanEntry& e, int64 kind, void* x, void* w, void* y) {
    size_t allocation; void* ws = nullptr;
    if (e.workspace) ws = runtime_executor().temp_allocator->alloc(e.workspace, allocation);
    bool ok = conv_plan_detail::execute(e.plan, x, w, y, ws);
    if (ws) runtime_executor().temp_allocator->free(ws, e.workspace, allocation);
    ASSERT(ok) << "cuDNN backend convolution execution failed for kind" << kind;
}

// Runs the convolution through a cached backend plan. Returns false when the
// backend declined the request (also cached), and the caller must then use
// its legacy path.
inline bool cudnn_conv_backend_run(const ConvPlanRequest& r, void* x, void* w, void* y) {
    ConvPlanEntry* e = cudnn_conv_backend_entry(r, x, w, y);
    if (!e) return false;
    cudnn_conv_backend_execute_entry(*e, r.kind, x, w, y);
    return true;
}

} // jittor
