// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// cuDNN's fused scaled-dot-product attention, behind a C interface.
//
// The cuDNN frontend is header-only C++17; Jittor's JIT compiles operators as
// C++14. So this file is built on its own, once, into a shared library that
// `cudnn_attention_cuda.py` loads with RTLD_GLOBAL, and the `jt.code`
// operators that run inside the executor only call the plain functions
// below. cuDNN itself is not linked here: Jittor has already loaded it
// globally, and the undefined symbols resolve against that copy.
//
// Shapes are [batch, heads, seq, head_dim]. In memory each of q, k and v is
// either that, dense, or [batch, seq, heads, head_dim] -- what a projection
// reshaped into heads and transposed is before the transpose runs; `layout`
// has a bit for each (LAYOUT_Q, _K, _V), and the output, its gradient and the
// query gradient follow q, the key and value gradients k and v. Passing the
// untransposed tensors is what lets a caller skip materializing three
// transposes on the way in and one on the way out. Key/value may have fewer
// heads than the query (grouped-query attention). An additive bias of shape
// [bias_b, bias_h, seq_q, seq_kv] -- bias_b 1 or batch, bias_h 1 or heads, 0
// for none -- carries a constant attention mask in both forward and backward.
// Graphs are built once per shape and kept: building one costs milliseconds.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_frontend.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

namespace fe = cudnn_frontend;

namespace {

enum { DTYPE_HALF = 0, DTYPE_BF16 = 1 };
enum { LAYOUT_Q = 1, LAYOUT_K = 2, LAYOUT_V = 4, LAYOUT_PACKED_QKV = 8, TUNE_FORWARD = 16, LAYOUT_DENSE_OUTPUT = 32, LAYOUT_PACKED_KV = 64 };

using Key = std::tuple<int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                       int, uint32_t, int64_t, int64_t, cudnnHandle_t>;

struct Forward {
    std::mutex plan_mutex;
    bool tune = false;
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> q, k, v, bias, o, stats;
    std::unordered_map<int64_t, void*> bindings;
};

struct Backward {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> q, k, v, bias, o, dout, stats, dq, dk, dv;
};

std::mutex cache_mutex;
std::map<Key, std::shared_ptr<Forward>> forward_cache;
std::map<Key, std::shared_ptr<Backward>> backward_cache;
std::map<Key, bool> unsupported;
thread_local std::string last_error;

fe::DataType_t io_type(int dtype) {
    return dtype == DTYPE_BF16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::HALF;
}

bool bias_uses_io_dtype() {
    // The 9.10.2 SDPA engines on CUDA can read a declared FP32 bias as
    // the Q/K/V dtype. Describing the actual input type avoids that mismatch.
    static const bool required = cudnnGetVersion() == 91002;
    return required;
}

fe::DataType_t bias_type(int dtype) {
    return bias_uses_io_dtype() ? io_type(dtype) : fe::DataType_t::FLOAT;
}

std::vector<int64_t> dims(int64_t b, int64_t h, int64_t s, int64_t d) { return {b, h, s, d}; }
std::vector<int64_t> dense(int64_t h, int64_t s, int64_t d) { return {h * s * d, s * d, d, 1}; }
// Strides of a [b, h, s, d] tensor stored as [b, s, h, d] when `seq_major`,
// or as one slice of a packed [b, s, pack_factor, h, d] tensor when `pack_factor > 1`.
std::vector<int64_t> strides(bool seq_major, int64_t h, int64_t s, int64_t d,
                             int pack_factor = 1) {
    if (pack_factor > 1) return {pack_factor * s * h * d, d, pack_factor * h * d, 1};
    if (seq_major) return {s * h * d, d, h * d, 1};
    return dense(h, s, d);
}

uint32_t bits(float value) {
    uint32_t out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

std::shared_ptr<fe::graph::Tensor_attributes> input(fe::graph::Graph& graph, const char* name,
        int64_t b, int64_t h, int64_t s, int64_t d, bool seq_major, int pack_factor = 1) {
    return graph.tensor(fe::graph::Tensor_attributes()
        .set_name(name).set_dim(dims(b, h, s, d))
        .set_stride(strides(seq_major, h, s, d, pack_factor)));
}

std::shared_ptr<fe::graph::Tensor_attributes> stats_input(fe::graph::Graph& graph,
        int64_t b, int64_t h, int64_t s) {
    return graph.tensor(fe::graph::Tensor_attributes()
        .set_name("stats").set_dim(dims(b, h, s, 1)).set_stride(dense(h, s, 1))
        .set_data_type(fe::DataType_t::FLOAT));
}

bool build(fe::graph::Graph& graph, cudnnHandle_t handle) {
    auto status = graph.build(handle, {fe::HeurMode_t::A});
    if (!status.is_good()) {
        last_error = status.get_message();
        return false;
    }
    return true;
}

std::shared_ptr<Forward> forward_graph(cudnnHandle_t handle, int dtype, int64_t b, int64_t h,
        int64_t hk, int64_t sq, int64_t skv, int64_t d, float scale, int causal, int training,
        int layout, int64_t bias_b, int64_t bias_h) {
    Key key{0, dtype, b, h, hk, sq, skv, d, (layout * 2 + causal) * 2 + training, bits(scale),
            bias_b, bias_h, handle};
    // A handle uses the same shape repeatedly between decode steps. The
    // owning cache keeps the plan stable for both workspace and execution.
    struct Recent {
        Key key{};
        std::shared_ptr<Forward> plan;
    };
    static thread_local Recent recent;
    if (recent.plan && recent.key == key) return recent.plan;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = forward_cache.find(key);
    if (found != forward_cache.end()) {
        recent = {key, found->second};
        return recent.plan;
    }
    if (unsupported.count(key)) return nullptr;
    auto entry = std::make_shared<Forward>();
    entry->graph = std::make_shared<fe::graph::Graph>();
    auto& graph = *entry->graph;
    graph.set_io_data_type(io_type(dtype))
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    const bool packed_qkv = (layout & LAYOUT_PACKED_QKV) != 0;
    const bool packed_kv = (layout & LAYOUT_PACKED_KV) != 0;
    const int q_pack = packed_qkv ? 3 : 1;
    const int kv_pack = packed_qkv ? 3 : (packed_kv ? 2 : 1);
    entry->q = input(graph, "q", b, h, sq, d, (layout & LAYOUT_Q) != 0, q_pack);
    entry->k = input(graph, "k", b, hk, skv, d, (layout & LAYOUT_K) != 0, kv_pack);
    entry->v = input(graph, "v", b, hk, skv, d, (layout & LAYOUT_V) != 0, kv_pack);
    auto options = fe::graph::SDPA_attributes().set_name("sdpa")
        .set_generate_stats(training != 0).set_attn_scale(scale);
    if (causal) options.set_causal_mask(true);
    if (bias_b) {
        entry->bias = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("bias").set_dim({bias_b, bias_h, sq, skv})
            .set_stride({bias_h * sq * skv, sq * skv, skv, 1})
            .set_data_type(bias_type(dtype)));
        options.set_bias(entry->bias);
    }
    auto outputs = graph.sdpa(entry->q, entry->k, entry->v, options);
    entry->o = outputs[0];
    const bool seq_major_output = !(layout & LAYOUT_DENSE_OUTPUT)
        && ((layout & LAYOUT_Q) || packed_qkv);
    entry->o->set_output(true).set_dim(dims(b, h, sq, d))
        .set_stride(strides(seq_major_output, h, sq, d));
    if (training) {
        entry->stats = outputs[1];
        entry->stats->set_output(true).set_data_type(fe::DataType_t::FLOAT)
            .set_dim(dims(b, h, sq, 1)).set_stride(dense(h, sq, 1));
    }
    entry->tune = (layout & TUNE_FORWARD) && !training;
    if (entry->tune) {
        graph.deselect_workspace_greater_than(8 << 20);
        auto status = graph.build(handle, {fe::HeurMode_t::A, fe::HeurMode_t::B},
                                  fe::BuildPlanPolicy_t::ALL);
        if (status.is_bad()) {
            last_error = status.get_message();
            unsupported[key] = true;
            return nullptr;
        }
    } else if (!build(graph, handle)) {
        unsupported[key] = true;
        return nullptr;
    }
    for (const auto& tensor : {entry->q, entry->k, entry->v, entry->o, entry->stats, entry->bias})
        if (tensor) entry->bindings.emplace(tensor->get_uid(), nullptr);
    forward_cache[key] = entry;
    recent = {key, entry};
    return entry;
}

std::shared_ptr<Backward> backward_graph(cudnnHandle_t handle, int dtype, int64_t b, int64_t h,
        int64_t hk, int64_t sq, int64_t skv, int64_t d, float scale, int causal, int layout,
        int64_t bias_b, int64_t bias_h) {
    Key key{1, dtype, b, h, hk, sq, skv, d, layout * 2 + causal, bits(scale), bias_b, bias_h, handle};
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = backward_cache.find(key);
    if (found != backward_cache.end()) return found->second;
    if (unsupported.count(key)) return nullptr;
    auto entry = std::make_shared<Backward>();
    entry->graph = std::make_shared<fe::graph::Graph>();
    auto& graph = *entry->graph;
    graph.set_io_data_type(io_type(dtype))
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    const bool q_major = layout & LAYOUT_Q, k_major = layout & LAYOUT_K,
               v_major = layout & LAYOUT_V;
    entry->q = input(graph, "q", b, h, sq, d, q_major);
    entry->k = input(graph, "k", b, hk, skv, d, k_major);
    entry->v = input(graph, "v", b, hk, skv, d, v_major);
    entry->o = input(graph, "o", b, h, sq, d, q_major);
    entry->dout = input(graph, "dout", b, h, sq, d, q_major);
    entry->stats = stats_input(graph, b, h, sq);
    auto options = fe::graph::SDPA_backward_attributes().set_name("sdpa_backward")
        .set_attn_scale(scale);
    if (causal) options.set_causal_mask(true);
    if (bias_b) {
        entry->bias = graph.tensor(fe::graph::Tensor_attributes()
            .set_name("bias").set_dim({bias_b, bias_h, sq, skv})
            .set_stride({bias_h * sq * skv, sq * skv, skv, 1})
            .set_data_type(bias_type(dtype)));
        options.set_bias(entry->bias);
    }
    auto grads = graph.sdpa_backward(entry->q, entry->k, entry->v, entry->o, entry->dout,
                                     entry->stats, options);
    entry->dq = grads[0];
    entry->dk = grads[1];
    entry->dv = grads[2];
    entry->dq->set_output(true).set_dim(dims(b, h, sq, d))
        .set_stride(strides(q_major, h, sq, d));
    entry->dk->set_output(true).set_dim(dims(b, hk, skv, d))
        .set_stride(strides(k_major, hk, skv, d));
    entry->dv->set_output(true).set_dim(dims(b, hk, skv, d))
        .set_stride(strides(v_major, hk, skv, d));
    if (!build(graph, handle)) {
        unsupported[key] = true;
        return nullptr;
    }
    backward_cache[key] = entry;
    return entry;
}

int run(fe::graph::Graph& graph, cudnnHandle_t handle,
        std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*>& pack,
        void* workspace) {
    auto status = graph.execute(handle, pack, workspace);
    if (!status.is_good()) {
        last_error = status.get_message();
        return 1;
    }
    return 0;
}

} // namespace

extern "C" {

int jt_cudnn_sdpa_bias_uses_io_dtype() {
    return bias_uses_io_dtype();
}

const char* jt_cudnn_sdpa_last_error() { return last_error.c_str(); }

// Builds (and caches) the graphs a call would use; 0 if cuDNN cannot run it.
// `workspace` receives the larger of the two workspace sizes.
int jt_cudnn_sdpa_supported(cudnnHandle_t handle, int dtype, int64_t b, int64_t h, int64_t hk,
        int64_t sq, int64_t skv, int64_t d, float scale, int causal, int training, int layout,
        int64_t bias_b, int64_t bias_h, int64_t* workspace) {
    try {
        auto forward = forward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal, training,
                                     layout, bias_b, bias_h);
        if (!forward) return 0;
        int64_t size = forward->graph->get_workspace_size();
        if (training) {
            auto backward = backward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal,
                                           layout, bias_b, bias_h);
            if (!backward) return 0;
            size = std::max(size, backward->graph->get_workspace_size());
        }
        if (workspace) *workspace = size;
        return 1;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 0;
    }
}

int jt_cudnn_sdpa_supported_host(int dtype, int64_t b, int64_t h, int64_t hk, int64_t sq,
        int64_t skv, int64_t d, float scale, int causal, int training, int layout,
        int64_t bias_b, int64_t bias_h) {
    static std::mutex probe_mutex;
    static cudnnHandle_t probe_handle = nullptr;
    std::lock_guard<std::mutex> lock(probe_mutex);
    if (!probe_handle) {
        if (cudnnCreate(&probe_handle) != CUDNN_STATUS_SUCCESS) {
            probe_handle = nullptr;
            return 0;
        }
    }
    int64_t workspace = 0;
    return jt_cudnn_sdpa_supported(probe_handle, dtype, b, h, hk, sq, skv, d, scale, causal,
                                   training, layout, bias_b, bias_h, &workspace);
}

int64_t jt_cudnn_sdpa_forward_workspace(cudnnHandle_t handle, int dtype, int64_t b, int64_t h,
        int64_t hk, int64_t sq, int64_t skv, int64_t d, float scale, int causal, int training,
        int layout, int64_t bias_b, int64_t bias_h) {
    auto forward = forward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal, training,
                                 layout, bias_b, bias_h);
    if (!forward) return -1;
    std::lock_guard<std::mutex> lock(forward->plan_mutex);
    return forward->tune ? forward->graph->get_autotune_workspace_size()
                         : forward->graph->get_workspace_size();
}

int jt_cudnn_sdpa_forward(cudnnHandle_t handle, int dtype, int64_t b, int64_t h, int64_t hk,
        int64_t sq, int64_t skv, int64_t d, float scale, int causal, int training, int layout,
        int64_t bias_b, int64_t bias_h,
        void* q, void* k, void* v, void* bias, void* o, void* stats, void* workspace) {
    try {
        auto forward = forward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal, training,
                                     layout, bias_b, bias_h);
        if (!forward) return 1;
        std::lock_guard<std::mutex> lock(forward->plan_mutex);
        auto& pack = forward->bindings;
        pack.at(forward->q->get_uid()) = q;
        pack.at(forward->k->get_uid()) = k;
        pack.at(forward->v->get_uid()) = v;
        pack.at(forward->o->get_uid()) = o;
        if (training) pack.at(forward->stats->get_uid()) = stats;
        if (bias_b) pack.at(forward->bias->get_uid()) = bias;
        if (forward->tune) {
            cudaStream_t stream;
            cudaStreamCaptureStatus capture;
            if (cudnnGetStream(handle, &stream) != CUDNN_STATUS_SUCCESS
                    || cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
                last_error = "could not query the cuDNN attention stream";
                return 1;
            }
            if (capture == cudaStreamCaptureStatusNone) {
                auto status = forward->graph->autotune(handle, pack, workspace);
                if (status.is_bad()) {
                    last_error = status.get_message();
                    return 1;
                }
                forward->tune = false;
            }
        }
        auto status = forward->graph->execute(handle, pack, workspace);
        if (status.is_good()) return 0;
        last_error = status.get_message();
        return 1;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

int64_t jt_cudnn_sdpa_backward_workspace(cudnnHandle_t handle, int dtype, int64_t b, int64_t h,
        int64_t hk, int64_t sq, int64_t skv, int64_t d, float scale, int causal, int layout,
        int64_t bias_b, int64_t bias_h) {
    auto backward = backward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal,
                                   layout, bias_b, bias_h);
    return backward ? backward->graph->get_workspace_size() : -1;
}

int jt_cudnn_sdpa_backward(cudnnHandle_t handle, int dtype, int64_t b, int64_t h, int64_t hk,
        int64_t sq, int64_t skv, int64_t d, float scale, int causal, int layout,
        int64_t bias_b, int64_t bias_h, void* q, void* k, void* v, void* o, void* dout,
        void* stats, void* bias,
        void* dq, void* dk, void* dv, void* workspace) {
    try {
        auto backward = backward_graph(handle, dtype, b, h, hk, sq, skv, d, scale, causal,
                                   layout, bias_b, bias_h);
        if (!backward) return 1;
        std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*> pack = {
            {backward->q, q}, {backward->k, k}, {backward->v, v}, {backward->o, o},
            {backward->dout, dout}, {backward->stats, stats},
            {backward->dq, dq}, {backward->dk, dk}, {backward->dv, dv}};
        if (bias_b) pack[backward->bias] = bias;
        return run(*backward->graph, handle, pack, workspace);
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

} // extern "C"
