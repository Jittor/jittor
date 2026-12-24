// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
//
// cuDNN Frontend 2-D convolution epilogue fusion (forward inference):
//   Y = act(conv2d(X, W) * scale + bias + residual)
// All intermediate pointwise operations execute in FP32 inside cuDNN's fused
// Tensor Core kernel epilogue without materializing intermediate tensors to
// device memory. Built once as a C++17 shared library beside the cache.

#include <cudnn_frontend.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace fe = cudnn_frontend;

namespace {

enum { DTYPE_HALF = 0, DTYPE_BF16 = 1, DTYPE_FLOAT = 2 };
enum {
    FLAG_X_NCHW = 1,
    FLAG_W_OIHW = 2,
    FLAG_HAS_SCALE = 4,
    FLAG_HAS_BIAS = 8,
    FLAG_HAS_RESIDUAL = 16,
    FLAG_PARAM_FP32 = 32,
    FLAG_BENCHMARK = 64,
};
enum {
    ACT_NONE = 0,
    ACT_RELU = 1,
    ACT_SILU = 2,
    ACT_GELU_TANH = 3,
    ACT_SIGMOID = 4,
};

using Key = std::tuple<
    int, int, int,                           // dtype, act, flags
    int64_t, int64_t, int64_t, int64_t,      // n, cin, h, w
    int64_t, int64_t, int64_t,               // cout, kh, kw
    int64_t, int64_t, int64_t, int64_t,      // sh, sw, ph, pw
    int64_t, int64_t,                        // dh, dw
    cudnnHandle_t>;

struct BenchCand {
    int64_t idx;
    int64_t ws;
};

struct ConvPlan {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> x, w, scale, bias, residual, y;
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> bindings;
    std::mutex plan_mutex;
    int64_t default_plan_idx = 0;
    int64_t default_workspace_size = 0;
    int64_t workspace_size = 0;
    int64_t bench_workspace_size = 0;
    int64_t best_plan_idx = 0;
    bool benchmarked = false;
    bool bench_cands_ready = false;
    std::vector<BenchCand> bench_cands;
};

std::atomic<uint64_t> cache_gen{1};
std::mutex probe_mutex;
std::map<int, cudnnHandle_t> probe_handles;

// Calls are serialized by the corresponding cache or probe mutex. Keep
// insertion order separately so dynamic shapes cannot grow either index.
template<class T>
struct FifoCache {
    std::map<Key, T> values;
    std::deque<Key> order;

    void insert(const Key& key, const T& value) {
        auto it = values.find(key);
        if (it != values.end()) {
            it->second = value;
            return;
        }
        if (order.size() >= 256) {
            ++cache_gen;
            values.erase(order.front());
            order.pop_front();
        }
        order.push_back(key);
        values.emplace(key, value);
    }

    void erase_handle(cudnnHandle_t handle) {
        for (auto it = order.begin(); it != order.end();) {
            if (!handle || std::get<cudnnHandle_t>(*it) == handle) {
                values.erase(*it);
                it = order.erase(it);
            } else ++it;
        }
    }
};

std::mutex cache_mutex;
FifoCache<std::shared_ptr<ConvPlan>> plan_cache;
FifoCache<bool> unsupported;
FifoCache<bool> supported_probe_cache;

using DestroyHandle = void (*)(int, cudnnHandle_t);
extern "C" void jt_cudnn_register_cache(void (*)(cudnnHandle_t, DestroyHandle), bool)
    __attribute__((weak));

void cleanup(cudnnHandle_t handle, DestroyHandle destroy) {
    std::scoped_lock lock(probe_mutex, cache_mutex);
    ++cache_gen;
    plan_cache.erase_handle(handle);
    unsupported.erase_handle(handle);
    supported_probe_cache.erase_handle(handle);
    if (!handle) {
        for (auto& probe : probe_handles) destroy(probe.first, probe.second);
        probe_handles.clear();
    }
}

// Loaded after the wrapper. Detach while this DSO's maps are still alive.
struct CacheRegistration {
    CacheRegistration() {
        if (jt_cudnn_register_cache) jt_cudnn_register_cache(cleanup, true);
    }
    ~CacheRegistration() {
        if (jt_cudnn_register_cache) jt_cudnn_register_cache(cleanup, false);
    }
} registration;

extern "C" void jt_cudnn_conv_epilogue_cache_stats(uint64_t* sizes) {
    std::scoped_lock lock(probe_mutex, cache_mutex);
    *sizes++ = cache_gen.load();
    *sizes++ = probe_handles.size();
    *sizes++ = plan_cache.values.size();
    *sizes++ = unsupported.values.size();
    *sizes++ = supported_probe_cache.values.size();
}

thread_local std::string last_error;

fe::DataType_t io_type(int dtype) {
    if (dtype == DTYPE_BF16) return fe::DataType_t::BFLOAT16;
    if (dtype == DTYPE_FLOAT) return fe::DataType_t::FLOAT;
    return fe::DataType_t::HALF;
}

std::vector<int64_t> nhwc_strides(int64_t c, int64_t h, int64_t w) {
    return {h * w * c, 1, w * c, c};
}

std::vector<int64_t> nchw_strides(int64_t c, int64_t h, int64_t w) {
    return {c * h * w, h * w, w, 1};
}

bool populate_graph(
        ConvPlan& entry, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    const bool has_epilogue = ((flags & (FLAG_HAS_SCALE | FLAG_HAS_BIAS | FLAG_HAS_RESIDUAL)) != 0)
        || (act != ACT_NONE);
    if (has_epilogue && (flags & (FLAG_X_NCHW | FLAG_W_OIHW))) {
        // cuDNN Frontend 9 mis-strides virtual conv_fprop outputs when mixing
        // NCHW input / OIHW filter with NHWC pointwise epilogues.
        return false;
    }

    const int64_t oh = (h + 2 * ph - kh * dh + dh - 1) / sh + 1;
    const int64_t ow = (w + 2 * pw - kw * dw + dw - 1) / sw + 1;
    if (oh <= 0 || ow <= 0) return false;

    entry.graph = std::make_shared<fe::graph::Graph>();
    auto& graph = *entry.graph;
    const auto dt = io_type(dtype);
    const auto param_dt = (flags & FLAG_PARAM_FP32) ? fe::DataType_t::FLOAT : dt;

    graph.set_io_data_type(dt)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    entry.x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("x")
        .set_dim({n, cin, h, w})
        .set_stride((flags & FLAG_X_NCHW) ? nchw_strides(cin, h, w) : nhwc_strides(cin, h, w))
        .set_data_type(dt));

    entry.w = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("w")
        .set_dim({cout, cin, kh, kw})
        .set_stride((flags & FLAG_W_OIHW) ? nchw_strides(cin, kh, kw) : nhwc_strides(cin, kh, kw))
        .set_data_type(dt));

    auto cur = graph.conv_fprop(
        entry.x, entry.w,
        fe::graph::Conv_fprop_attributes()
            .set_name("conv")
            .set_padding({ph, pw})
            .set_stride({sh, sw})
            .set_dilation({dh, dw})
            .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION));

    if (flags & FLAG_HAS_SCALE) {
        entry.scale = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("scale")
            .set_dim({1, cout, 1, 1})
            .set_stride({cout, 1, cout, cout})
            .set_data_type(param_dt));
        cur = graph.pointwise(
            cur, entry.scale,
            fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::MUL));
    }

    if (flags & FLAG_HAS_BIAS) {
        entry.bias = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("bias")
            .set_dim({1, cout, 1, 1})
            .set_stride({cout, 1, cout, cout})
            .set_data_type(param_dt));
        cur = graph.pointwise(
            cur, entry.bias,
            fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    }

    if (flags & FLAG_HAS_RESIDUAL) {
        entry.residual = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("residual")
            .set_dim({n, cout, oh, ow})
            .set_stride(nhwc_strides(cout, oh, ow))
            .set_data_type(dt));
        cur = graph.pointwise(
            cur, entry.residual,
            fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    }

    if (act == ACT_RELU) {
        cur = graph.pointwise(
            cur, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RELU_FWD));
    } else if (act == ACT_SILU) {
        cur = graph.pointwise(
            cur,
            fe::graph::Pointwise_attributes()
                .set_mode(fe::PointwiseMode_t::SWISH_FWD)
                .set_swish_beta(1.0f));
    } else if (act == ACT_GELU_TANH) {
        cur = graph.pointwise(
            cur, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::GELU_APPROX_TANH_FWD));
    } else if (act == ACT_SIGMOID) {
        cur = graph.pointwise(
            cur, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SIGMOID_FWD));
    }

    entry.y = cur;
    entry.y->set_output(true)
        .set_dim({n, cout, oh, ow})
        .set_stride(nhwc_strides(cout, oh, ow))
        .set_data_type(dt);
    return true;
}

std::shared_ptr<ConvPlan> build_plan(
        cudnnHandle_t handle, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    const int graph_flags = flags & ~FLAG_BENCHMARK;
    Key key{dtype, act, graph_flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw, handle};
    struct Recent {
        Key key{};
        std::weak_ptr<ConvPlan> plan;
        uint64_t generation = 0;
    };
    static thread_local Recent recent;
    if (recent.generation == cache_gen.load() && recent.key == key)
        if (auto live = recent.plan.lock()) return live;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = plan_cache.values.find(key);
    if (found != plan_cache.values.end()) {
        recent = {key, found->second, cache_gen.load()};
        return found->second;
    }
    if (unsupported.values.count(key)) return nullptr;

    auto entry = std::make_shared<ConvPlan>();
    if (!populate_graph(*entry, dtype, act, graph_flags,
                        n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw)) {
        unsupported.insert(key, true);
        return nullptr;
    }
    auto& graph = *entry->graph;

    // Prefer HeurMode_t::B (ML heuristic, matching cudnn_conv_plan.h), then A,
    // with a 128 MB workspace cap so large Tensor Core tiles (e.g. 256x128)
    // remain eligible. Build only the top heuristic plan initially so setup
    // stays fast; optional benchmarking times top candidates on real buffers.
    graph.deselect_workspace_greater_than(128 << 20);
    auto status = graph.build(handle, {fe::HeurMode_t::B, fe::HeurMode_t::A});
    if (status.is_bad() || graph.get_execution_plan_count() <= 0) {
        status = graph.build(handle, {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
        if (status.is_bad() || graph.get_execution_plan_count() <= 0) {
            last_error = status.get_message();
            unsupported.insert(key, true);
            return nullptr;
        }
    }
    entry->default_plan_idx = 0;
    entry->default_workspace_size = graph.get_workspace_size();
    entry->workspace_size = entry->default_workspace_size;
    entry->bench_workspace_size = entry->workspace_size;
    entry->best_plan_idx = 0;
    entry->benchmarked = false;

    for (const auto& t : {entry->x, entry->w, entry->scale, entry->bias, entry->residual, entry->y})
        if (t) entry->bindings.emplace(t->get_uid(), nullptr);

    plan_cache.insert(key, entry);
    recent = {key, entry, cache_gen.load()};
    return entry;
}

constexpr int64_t kMaxWorkspaceBytes = 128 << 20;

bool stream_can_benchmark(cudnnHandle_t handle, cudaStream_t& stream_out) {
    stream_out = nullptr;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusActive;
    return cudnnGetStream(handle, &stream_out) == CUDNN_STATUS_SUCCESS
        && cudaStreamIsCapturing(stream_out, &capture) == cudaSuccess
        && capture == cudaStreamCaptureStatusNone;
}

// Caller must hold plan.plan_mutex.
void prepare_bench_candidates(
        ConvPlan& plan,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    if (plan.bench_cands_ready) return;
    plan.bench_cands_ready = true;
    plan.bench_workspace_size = plan.workspace_size;
    const int64_t total_plans = plan.graph->get_execution_plan_count();
    const int64_t oh = (h + 2 * ph - kh * dh + dh - 1) / sh + 1;
    const int64_t ow = (w + 2 * pw - kw * dw + dw - 1) / sw + 1;
    const double macs = (double)n * (double)oh * (double)ow
        * (double)cout * (double)cin * (double)kh * (double)kw;
    const int64_t max_cands = (macs >= 2e10) ? 16 : 8;
    const int64_t limit = std::min<int64_t>(total_plans, max_cands);
    if (limit <= 1) return;
    for (int64_t i = 0; i < limit; ++i) {
        if (i > 0 && plan.graph->build_plan_at_index(i).is_bad())
            continue;
        int64_t ws_i = 0;
        if (plan.graph->get_workspace_size_plan_at_index(i, ws_i).is_bad())
            continue;
        if (ws_i < 0 || ws_i > kMaxWorkspaceBytes) continue;
        plan.bench_cands.push_back({i, ws_i});
        if (ws_i > plan.bench_workspace_size) plan.bench_workspace_size = ws_i;
    }
}

} // namespace

extern "C" {

const char* jt_cudnn_conv_epilogue_last_error() { return last_error.c_str(); }

int jt_cudnn_conv_epilogue_supported_host(
        int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    std::lock_guard<std::mutex> lock(probe_mutex);
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    auto& probe_handle = probe_handles[device];
    if (!probe_handle && cudnnCreate(&probe_handle) != CUDNN_STATUS_SUCCESS) {
        probe_handles.erase(device);
        return 0;
    }
    const int graph_flags = flags & ~FLAG_BENCHMARK;
    Key key{dtype, act, graph_flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw, probe_handle};
    auto cached = supported_probe_cache.values.find(key);
    if (cached != supported_probe_cache.values.end()) return cached->second ? 1 : 0;
    try {
        // Lightweight support check: validate & check_support without invoking
        // build_plans (avoids NVRTC-compiling plans for intermediate graphs
        // that are later replaced by an activation/residual fusion).
        ConvPlan probe;
        if (!populate_graph(probe, dtype, act, graph_flags,
                            n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw)) {
            supported_probe_cache.insert(key, false);
            return 0;
        }
        auto& g = *probe.graph;
        bool ok = g.validate().is_good()
            && g.build_operation_graph(probe_handle).is_good()
            && g.create_execution_plans({fe::HeurMode_t::B, fe::HeurMode_t::A}).is_good()
            && g.check_support(probe_handle).is_good();
        supported_probe_cache.insert(key, ok);
        return ok ? 1 : 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        supported_probe_cache.insert(key, false);
        return 0;
    }
}

int64_t jt_cudnn_conv_epilogue_workspace(
        cudnnHandle_t handle, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    auto plan = build_plan(handle, dtype, act, flags,
                           n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw);
    if (!plan) return -1;
    std::lock_guard<std::mutex> lock(plan->plan_mutex);
    if ((flags & FLAG_BENCHMARK) && !plan->benchmarked) {
        cudaStream_t stream = nullptr;
        if (stream_can_benchmark(handle, stream)) {
            prepare_bench_candidates(
                *plan, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw);
            if (plan->bench_cands.size() > 1) {
                return plan->bench_workspace_size;
            }
        }
    }
    return plan->workspace_size;
}

int jt_cudnn_conv_epilogue_forward(
        cudnnHandle_t handle, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw,
        void* x, void* weight, void* scale, void* bias, void* residual,
        void* y, void* workspace, size_t workspace_bytes) {
    try {
        auto plan = build_plan(handle, dtype, act, flags,
                               n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw);
        if (!plan) return 1;
        std::lock_guard<std::mutex> lock(plan->plan_mutex);
        auto& pack = plan->bindings;
        pack.at(plan->x->get_uid()) = x;
        pack.at(plan->w->get_uid()) = weight;
        pack.at(plan->y->get_uid()) = y;
        if (plan->scale) pack.at(plan->scale->get_uid()) = scale;
        if (plan->bias) pack.at(plan->bias->get_uid()) = bias;
        if (plan->residual) pack.at(plan->residual->get_uid()) = residual;

        // Effective caller-provided workspace capacity (nullptr implies 0 usable bytes).
        const int64_t avail_ws = (workspace == nullptr)
            ? 0
            : static_cast<int64_t>(std::min<size_t>(
                  workspace_bytes,
                  static_cast<size_t>(std::numeric_limits<int64_t>::max())));

        if ((flags & FLAG_BENCHMARK) && !plan->benchmarked) {
            cudaStream_t stream = nullptr;
            if (stream_can_benchmark(handle, stream)) {
                if (!plan->bench_cands_ready) {
                    prepare_bench_candidates(
                        *plan, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw);
                }
                if (plan->bench_cands.size() <= 1) {
                    plan->benchmarked = true;
                } else {
                    // Reuse the caller's single allocator-tracked workspace buffer
                    // instead of stacking a second raw cudaMalloc workspace on top.
                    // Validate every candidate against the caller's actual
                    // workspace_bytes; if any candidate does not fit, keep
                    // plan->benchmarked = false so a caller with full
                    // bench_workspace_size still evaluates all candidates.
                    bool any_fits = false;
                    bool skipped_for_ws = false;
                    for (const auto& c : plan->bench_cands) {
                        if (c.ws <= avail_ws) any_fits = true;
                        else skipped_for_ws = true;
                    }
                    if (any_fits && !skipped_for_ws) {
                        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
                        cudaEventCreate(&ev_start);
                        cudaEventCreate(&ev_stop);
                        int64_t best_idx = plan->best_plan_idx;
                        int64_t best_ws = plan->workspace_size;
                        float best_ms = std::numeric_limits<float>::max();
                        for (const auto& c : plan->bench_cands) {
                            if (c.ws > avail_ws) {
                                skipped_for_ws = true;
                                continue;
                            }
                            if (plan->graph->execute_plan_at_index(handle, pack, workspace, c.idx).is_bad())
                                continue;
                            cudaEventRecord(ev_start, stream);
                            bool ok = plan->graph->execute_plan_at_index(handle, pack, workspace, c.idx).is_good()
                                && plan->graph->execute_plan_at_index(handle, pack, workspace, c.idx).is_good();
                            cudaEventRecord(ev_stop, stream);
                            cudaEventSynchronize(ev_stop);
                            if (ok) {
                                float ms = std::numeric_limits<float>::max();
                                cudaEventElapsedTime(&ms, ev_start, ev_stop);
                                if (ms < best_ms) {
                                    best_ms = ms;
                                    best_idx = c.idx;
                                    best_ws = c.ws;
                                }
                            }
                        }
                        cudaEventDestroy(ev_start);
                        cudaEventDestroy(ev_stop);
                        if (best_ms < std::numeric_limits<float>::max()) {
                            plan->best_plan_idx = best_idx;
                            plan->workspace_size = best_ws;
                        }
                        if (!skipped_for_ws) {
                            plan->benchmarked = true;
                        }
                    }
                }
            }
        }

        // Validate final execution plan against the caller's actual workspace_bytes.
        // Never invoke cuDNN with an undersized workspace even under overlapping
        // callers with different workspace allocations or benchmark flags.
        int64_t exec_idx = plan->best_plan_idx;
        int64_t exec_ws = plan->workspace_size;
        if (exec_ws > avail_ws) {
            exec_idx = -1;
            if (plan->default_workspace_size >= 0 && plan->default_workspace_size <= avail_ws) {
                exec_idx = plan->default_plan_idx;
                exec_ws = plan->default_workspace_size;
            }
            if (exec_idx < 0) {
                for (const auto& c : plan->bench_cands) {
                    if (c.ws >= 0 && c.ws <= avail_ws) {
                        exec_idx = c.idx;
                        exec_ws = c.ws;
                        break;
                    }
                }
            }
            if (exec_idx < 0) {
                last_error = "workspace buffer (" + std::to_string(avail_ws)
                    + " bytes) is smaller than required plan workspace ("
                    + std::to_string(plan->workspace_size) + " bytes)";
                return 1;
            }
        }

        auto status = plan->graph->execute_plan_at_index(handle, pack, workspace, exec_idx);
        if (status.is_good()) return 0;
        last_error = status.get_message();
        return 1;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

} // extern "C"
