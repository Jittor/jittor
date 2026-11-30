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
#include <cstdint>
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

struct ConvPlan {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> x, w, scale, bias, residual, y;
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> bindings;
    std::mutex plan_mutex;
    int64_t best_plan = -1;
    int64_t workspace_size = 0;
    int64_t tune_workspace_size = 0;
    bool tune = false;
};

std::mutex cache_mutex;
std::map<Key, std::shared_ptr<ConvPlan>> plan_cache;
std::map<Key, bool> unsupported;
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

std::shared_ptr<ConvPlan> build_plan(
        cudnnHandle_t handle, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw) {
    Key key{dtype, act, flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw, handle};
    struct Recent {
        Key key{};
        std::shared_ptr<ConvPlan> plan;
    };
    static thread_local Recent recent;
    if (recent.plan && recent.key == key) return recent.plan;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = plan_cache.find(key);
    if (found != plan_cache.end()) {
        recent = {key, found->second};
        return recent.plan;
    }
    if (unsupported.count(key)) return nullptr;

    const bool has_epilogue = ((flags & (FLAG_HAS_SCALE | FLAG_HAS_BIAS | FLAG_HAS_RESIDUAL)) != 0)
        || (act != ACT_NONE);
    if (has_epilogue && (flags & (FLAG_X_NCHW | FLAG_W_OIHW))) {
        // cuDNN Frontend 9 mis-strides virtual conv_fprop outputs when mixing
        // NCHW input / OIHW filter with NHWC pointwise epilogues.
        unsupported[key] = true;
        return nullptr;
    }

    const int64_t oh = (h + 2 * ph - kh * dh + dh - 1) / sh + 1;
    const int64_t ow = (w + 2 * pw - kw * dw + dw - 1) / sw + 1;
    if (oh <= 0 || ow <= 0) {
        unsupported[key] = true;
        return nullptr;
    }

    auto entry = std::make_shared<ConvPlan>();
    entry->graph = std::make_shared<fe::graph::Graph>();
    auto& graph = *entry->graph;
    const auto dt = io_type(dtype);
    const auto param_dt = (flags & FLAG_PARAM_FP32) ? fe::DataType_t::FLOAT : dt;

    graph.set_io_data_type(dt)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    entry->x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("x")
        .set_dim({n, cin, h, w})
        .set_stride((flags & FLAG_X_NCHW) ? nchw_strides(cin, h, w) : nhwc_strides(cin, h, w))
        .set_data_type(dt));

    entry->w = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("w")
        .set_dim({cout, cin, kh, kw})
        .set_stride((flags & FLAG_W_OIHW) ? nchw_strides(cin, kh, kw) : nhwc_strides(cin, kh, kw))
        .set_data_type(dt));

    auto cur = graph.conv_fprop(
        entry->x, entry->w,
        fe::graph::Conv_fprop_attributes()
            .set_name("conv")
            .set_padding({ph, pw})
            .set_stride({sh, sw})
            .set_dilation({dh, dw})
            .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION));

    if (flags & FLAG_HAS_SCALE) {
        entry->scale = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("scale")
            .set_dim({1, cout, 1, 1})
            .set_stride({cout, 1, cout, cout})
            .set_data_type(param_dt));
        cur = graph.pointwise(
            cur, entry->scale,
            fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::MUL));
    }

    if (flags & FLAG_HAS_BIAS) {
        entry->bias = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("bias")
            .set_dim({1, cout, 1, 1})
            .set_stride({cout, 1, cout, cout})
            .set_data_type(param_dt));
        cur = graph.pointwise(
            cur, entry->bias,
            fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    }

    if (flags & FLAG_HAS_RESIDUAL) {
        entry->residual = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("residual")
            .set_dim({n, cout, oh, ow})
            .set_stride(nhwc_strides(cout, oh, ow))
            .set_data_type(dt));
        cur = graph.pointwise(
            cur, entry->residual,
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

    entry->y = cur;
    entry->y->set_output(true)
        .set_dim({n, cout, oh, ow})
        .set_stride(nhwc_strides(cout, oh, ow))
        .set_data_type(dt);

    // Keep workspace bounded to 32 MiB and build all HeurMode_t::A plans so we
    // can pick the fastest Tensor Core engine on the first non-captured call.
    graph.deselect_workspace_greater_than(32 << 20);
    auto status = graph.build(handle, {fe::HeurMode_t::A}, fe::BuildPlanPolicy_t::ALL);
    if (status.is_bad() || graph.get_execution_plan_count() <= 0) {
        status = graph.build(handle, {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
        if (status.is_bad() || graph.get_execution_plan_count() <= 0) {
            last_error = status.get_message();
            unsupported[key] = true;
            return nullptr;
        }
        entry->best_plan = 0;
        entry->workspace_size = graph.get_workspace_size();
        entry->tune_workspace_size = entry->workspace_size;
        entry->tune = false;
    } else {
        const int64_t nplans = graph.get_execution_plan_count();
        const int64_t limit = std::min<int64_t>(nplans, 10);
        int64_t max_ws = 0;
        for (int64_t i = 0; i < limit; ++i) {
            int64_t ws = 0;
            if (graph.get_workspace_size_plan_at_index(i, ws).is_good())
                max_ws = std::max(max_ws, ws);
        }
        entry->best_plan = 0;
        entry->workspace_size = graph.get_workspace_size();
        entry->tune_workspace_size = std::max(entry->workspace_size, max_ws);
        entry->tune = (limit > 1);
    }

    for (const auto& t : {entry->x, entry->w, entry->scale, entry->bias, entry->residual, entry->y})
        if (t) entry->bindings.emplace(t->get_uid(), nullptr);

    plan_cache[key] = entry;
    recent = {key, entry};
    return entry;
}

void tune_bounded(ConvPlan& entry, cudnnHandle_t handle, void* workspace) {
    auto& graph = *entry.graph;
    const int64_t limit = std::min<int64_t>(graph.get_execution_plan_count(), 10);
    cudaStream_t stream = nullptr;
    if (cudnnGetStream(handle, &stream) != CUDNN_STATUS_SUCCESS) {
        entry.tune = false;
        return;
    }
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        entry.tune = false;
        return;
    }
    int64_t best_idx = 0;
    float best_ms = std::numeric_limits<float>::max();
    for (int64_t i = 0; i < limit; ++i) {
        int64_t ws = 0;
        if (!graph.get_workspace_size_plan_at_index(i, ws).is_good()
                || ws > entry.tune_workspace_size)
            continue;
        if (graph.execute_plan_at_index(handle, entry.bindings, workspace, i).is_bad())
            continue;
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            continue;
        float min_ms = std::numeric_limits<float>::max();
        bool ok = true;
        for (int it = 0; it < 3; ++it) {
            cudaEventRecord(ev_start, stream);
            auto st = graph.execute_plan_at_index(handle, entry.bindings, workspace, i);
            cudaEventRecord(ev_stop, stream);
            cudaEventSynchronize(ev_stop);
            if (st.is_bad()) { ok = false; break; }
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_start, ev_stop);
            if (ms < min_ms) min_ms = ms;
        }
        if (ok && min_ms < best_ms) {
            best_ms = min_ms;
            best_idx = i;
        }
    }
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    entry.best_plan = best_idx;
    int64_t ws = entry.workspace_size;
    if (graph.get_workspace_size_plan_at_index(best_idx, ws).is_good())
        entry.workspace_size = ws;
    entry.tune = false;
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
    static std::mutex probe_mutex;
    static cudnnHandle_t probe_handle = nullptr;
    std::lock_guard<std::mutex> lock(probe_mutex);
    if (!probe_handle) {
        if (cudnnCreate(&probe_handle) != CUDNN_STATUS_SUCCESS) {
            probe_handle = nullptr;
            return 0;
        }
    }
    try {
        auto plan = build_plan(probe_handle, dtype, act, flags,
                               n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw);
        return plan ? 1 : 0;
    } catch (const std::exception& e) {
        last_error = e.what();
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
    return plan->tune ? plan->tune_workspace_size : plan->workspace_size;
}

int jt_cudnn_conv_epilogue_forward(
        cudnnHandle_t handle, int dtype, int act, int flags,
        int64_t n, int64_t cin, int64_t h, int64_t w,
        int64_t cout, int64_t kh, int64_t kw,
        int64_t sh, int64_t sw, int64_t ph, int64_t pw,
        int64_t dh, int64_t dw,
        void* x, void* weight, void* scale, void* bias, void* residual,
        void* y, void* workspace) {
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

        if (plan->tune) {
            cudaStream_t stream = nullptr;
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudnnGetStream(handle, &stream) == CUDNN_STATUS_SUCCESS
                    && cudaStreamIsCapturing(stream, &capture) == cudaSuccess
                    && capture == cudaStreamCaptureStatusNone) {
                tune_bounded(*plan, handle, workspace);
            }
        }
        auto status = plan->graph->execute_plan_at_index(handle, pack, workspace, plan->best_plan);
        if (status.is_good()) return 0;
        last_error = status.get_message();
        return 1;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

} // extern "C"
