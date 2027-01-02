// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <Python.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include "core/common.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/composite/code_op.h"

namespace jittor {

struct CudaGatherBridgeHooks {
    bool (*gather_fast_env_ready)(bool check_compat_context,
                                  PyObject* native_ops_state,
                                  PyObject* gather_bindings,
                                  bool& did_ensure);
    PyObject* (*try_jt_gather_cuda)(PyObject* self, PyObject* dim, PyObject* index,
                                    PyObject* frontend, PyObject* canon_type,
                                    PyObject* native_type, PyObject* gather_bindings,
                                    int ndim, int64 axis);
    PyObject* (*direct_launch_guard)();
    uint64 (*cublas_eager_cached_handle_count)();
    void (*record_var_stream)(VarHolder* holder, uint64 stream_handle);
    PyObject* (*sfrl_cached_block_owner_tag)(int device, uint64 ptr);
    VarPtr (*try_eager_cuda_code)(const NanoVector& shape, NanoString dtype,
                                  Var* const* inputs, size_t count,
                                  NativeCudaCode kernel, const char* name);
    void (*run_cat_pair)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_binary)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_silu_mul)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_gelu)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_layer_norm)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_row_product)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_gemv_16f)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_gemv_16f_bias)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    Var* (*unwrap_ready_cuda_view)(Var* v);
    void (*run_eager_sgemm_nt)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_gather_rows_2d_f32)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    void (*run_eager_gather_pairs_2d_f32)(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
    bool (*fast_mean_nvrtc_available)();
    bool (*fast_cublas_eager_available)();
    bool (*fast_cublas_eager_can_launch)(int dev_id);
    bool (*fast_mean_nvrtc_launch_mean)(const float* x, float* out_mean, int64_t n, int dev_id);
    bool (*fast_mean_nvrtc_launch_affine_mean)(const float* src, float* dst, float* out_mean,
                                               int64_t n, float a, float b, int mode, int dev_id);
    bool (*fast_mean_nvrtc_memset_zero_async)(void* ptr, size_t nbytes, int dev_id);
    bool (*fast_mean_nvrtc_memcpy_htod_async)(void* dst, const void* src, size_t nbytes, int dev_id);
    bool (*fast_mean_nvrtc_launch_index_add_dim0_f32)(
        float* out, const void* idx, const float* val, const float* scale,
        int64_t E, int64_t N, int64_t C, float alpha,
        int has_scale, int has_alpha, int idx_i32, int dev_id);
};

EXTERN_LIB std::atomic<const CudaGatherBridgeHooks*> g_cuda_gather_bridge_hooks;
EXTERN_LIB void register_cuda_gather_bridge_hooks(const CudaGatherBridgeHooks* hooks);

inline const CudaGatherBridgeHooks* lookup_cuda_gather_bridge_hooks() noexcept {
    return g_cuda_gather_bridge_hooks.load(std::memory_order_acquire);
}

namespace compat_fast_detail {

inline bool cuda_gather_fast_env_ready(bool check_compat_context,
                                       PyObject* native_ops_state,
                                       PyObject* gather_bindings,
                                       bool& did_ensure) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (!h || !h->gather_fast_env_ready) {
        did_ensure = false;
        return false;
    }
    return h->gather_fast_env_ready(
        check_compat_context, native_ops_state, gather_bindings, did_ensure);
}

inline PyObject* try_jt_gather_cuda(PyObject* self, PyObject* dim, PyObject* index,
                                    PyObject* frontend, PyObject* canon_type,
                                    PyObject* native_type, PyObject* gather_bindings,
                                    int ndim, int64 axis) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->try_jt_gather_cuda) {
        return h->try_jt_gather_cuda(
            self, dim, index, frontend, canon_type, native_type, gather_bindings, ndim, axis);
    }
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

inline VarPtr try_eager_cuda_code(const NanoVector& shape, NanoString dtype, Var* const* inputs,
                                  size_t count, NativeCudaCode kernel, const char* name) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->try_eager_cuda_code) {
        return h->try_eager_cuda_code(shape, dtype, inputs, count, kernel, name);
    }
    return {};
}

void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_silu_mul(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel);

inline Var* unwrap_ready_cuda_view(Var* v) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->unwrap_ready_cuda_view) ? h->unwrap_ready_cuda_view(v) : nullptr;
}

inline bool fast_mean_nvrtc_available() {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_available) ? h->fast_mean_nvrtc_available() : false;
}

inline bool fast_cublas_eager_available() {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_cublas_eager_available) ? h->fast_cublas_eager_available() : false;
}

inline bool fast_cublas_eager_can_launch(int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_cublas_eager_can_launch) ? h->fast_cublas_eager_can_launch(dev_id) : false;
}

inline bool fast_mean_nvrtc_launch_mean(const float* x, float* out_mean, int64_t n, int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_launch_mean)
        ? h->fast_mean_nvrtc_launch_mean(x, out_mean, n, dev_id) : false;
}

inline bool fast_mean_nvrtc_launch_affine_mean(const float* src, float* dst, float* out_mean,
                                               int64_t n, float a, float b, int mode, int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_launch_affine_mean)
        ? h->fast_mean_nvrtc_launch_affine_mean(src, dst, out_mean, n, a, b, mode, dev_id) : false;
}

inline bool fast_mean_nvrtc_memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_memset_zero_async)
        ? h->fast_mean_nvrtc_memset_zero_async(ptr, nbytes, dev_id) : false;
}

inline bool fast_mean_nvrtc_memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_memcpy_htod_async)
        ? h->fast_mean_nvrtc_memcpy_htod_async(dst, src, nbytes, dev_id) : false;
}

inline bool fast_mean_nvrtc_launch_index_add_dim0_f32(
        float* out, const void* idx, const float* val, const float* scale,
        int64_t E, int64_t N, int64_t C, float alpha,
        int has_scale, int has_alpha, int idx_i32, int dev_id) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->fast_mean_nvrtc_launch_index_add_dim0_f32)
        ? h->fast_mean_nvrtc_launch_index_add_dim0_f32(
            out, idx, val, scale, E, N, C, alpha, has_scale, has_alpha, idx_i32, dev_id)
        : false;
}

} // namespace compat_fast_detail
} // namespace jittor
