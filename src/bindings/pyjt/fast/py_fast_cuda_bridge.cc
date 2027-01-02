// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Thin Python/Var* bridge to precompiled CUDA fast_ops kernels and
// cached cuBLAS eager SGEMM (implementations live under
// backends/cuda/runtime/fast_ops/).
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {

using CudaDirectSubmit = int (*)(void*, void*);
static int cuda_direct_launch_with_scope(CudaDirectSubmit submit, void* args) {
    try {
        ExecutorEntryScope entry;
        DirectLaunchScope launch;
        auto stream = launch.begin_compute({BackendId::Cuda, current_device()});
        int rc = submit(args, stream.handle);
        launch.complete();
        return rc;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return -1;
    }
}

PyObject* cuda_direct_launch_guard() {
    return PyCapsule_New(reinterpret_cast<void*>(&cuda_direct_launch_with_scope),
                         "jittor.cuda_direct_launch_guard.v1", nullptr);
}

namespace compat_fast_detail {

#if defined(IS_CUDA) && !defined(IS_COREX)
VarPtr try_eager_cuda_code(const NanoVector& shape, NanoString dtype, Var* const* inputs,
                           size_t count, NativeCudaCode kernel, const char* name) {
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire))
        return {};
    const auto placement = inputs[0]->placement;
    if (!placement.explicit_backend || placement.device.backend != BackendId::Cuda
            || placement.device.index != current_device()
            || placement.device.index < 0 || placement.device.index >= 64)
        return {};
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != placement) return {};
    for (size_t i = 0; i != count; ++i) {
        const auto* input = inputs[i];
        if (!input->is_finished() || input->flag(VarFlags::_kept)
                || input->flag(VarFlags::_execution_failed) || !input->mem_ptr
                || !input->allocator || !input->allocator->is_cuda()
                || input->placement != placement || input->device_id != placement.device.index
                || !input->is_contiguous() || input->storage_offset_bytes != 0)
            return {};
    }
    TryExecutorEntryScope entry;
    if (!entry.owns) return {};
    VarPtr output = alloc_cuda_var(shape, dtype, placement.device.index, shape.size() == 0);
    LaunchRecord launch;
    launch.origin = capture_launch_origin();
    std::strncpy(launch.name, name, sizeof(launch.name) - 1);
    LaunchOperationScope launch_scope(launch);
    DirectLaunchScope launch_guard;
    const auto compute_stream = launch_guard.begin_compute(placement.device, true);
    LaunchErrorScope error_scope(placement.device, true,
                                 reinterpret_cast<uintptr_t>(compute_stream.handle));
    StepTraceDirectOpScope trace(name, placement.device.index, output->size);
    kernel.launch(inputs, output, kernel);
    launch_guard.complete();
    output->finish_pending_liveness();
    return output;
}

void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_cat_pair(inputs[0]->ptr<void>(), inputs[1]->ptr<void>(), out->ptr<void>(),
        out->dsize(), kernel.first, kernel.second, out->num);
}

void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_binary_f32(static_cast<FastBinaryOp>(kernel.first), inputs[0]->ptr<float>(),
            inputs[1]->ptr<float>(), out->ptr<float>(), out->num);
    } else {
        cuda_fast_binary_16f(static_cast<FastBinaryOp>(kernel.first), inputs[0]->mem_ptr,
            inputs[1]->mem_ptr, out->mem_ptr, out->num, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_silu_mul(Var* const* inputs, Var* out, const NativeCudaCode&) {
    const int dt = out->dtype() == ns_float32 ? 0 : (out->dtype() == ns_float16 ? 1 : 2);
    cuda_fast_silu_mul(inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr, out->num, dt, 1);
}

void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_unary_f32(static_cast<FastUnaryOp>(kernel.first), inputs[0]->ptr<float>(),
            out->ptr<float>(), out->num, 0, 0, 0);
    } else {
        cuda_fast_unary_16f(static_cast<FastUnaryOp>(kernel.first), inputs[0]->mem_ptr,
            out->mem_ptr, out->num, 0, 0, 0, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_layer_norm_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        kernel.second ? inputs[2]->ptr<float>() : nullptr, out->ptr<float>(),
        out->num / kernel.first, kernel.first, kernel.scalar);
}

void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(cuda_fast_row_product_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        out->ptr<float>(), kernel.first, kernel.second));
}

void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f_bias(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

#if !defined(_WIN32)
namespace {
void ensure_nvidia_cublas_path_registered() {
    if (!PyGILState_Check()) return;
    static std::once_flag once;
    std::call_once(once, []() {
        PyObject* nc = PyImport_ImportModule("nvidia.cublas");
        if (nc) {
            PyObject* paths = PyObject_GetAttrString(nc, "__path__");
            if (paths) {
                PyObject* it = PyObject_GetIter(paths);
                if (it) {
                    std::string joined;
                    while (PyObject* item = PyIter_Next(it)) {
                        if (PyUnicode_Check(item)) {
                            const char* p = PyUnicode_AsUTF8(item);
                            if (p && *p) {
                                if (!joined.empty()) joined.push_back(':');
                                joined += std::string(p) + "/lib:" + std::string(p) + "/lib64";
                            }
                        }
                        Py_DECREF(item);
                    }
                    Py_DECREF(it);
                    if (!joined.empty()) cuda_fast_cublas_eager_set_wheel_dirs(joined.c_str());
                }
                Py_DECREF(paths);
            }
            Py_DECREF(nc);
        }
        PyErr_Clear();
    });
}
} // namespace

Var* unwrap_ready_cuda_view(Var* v) {
    if (!v) return nullptr;
    static const auto clone_id = get_op_id("clone");
    static const auto reshape_id = get_op_id("reshape");
    Var* cur = v;
    for (int hop = 0; hop < 4 && cur; ++hop) {
        if (cur->is_finished()) {
            return (cur->mem_ptr && cur->allocator && cur->allocator->is_cuda()
                    && cur->is_contiguous()) ? cur : nullptr;
        }
        if (!cur->is_contiguous()) return nullptr;
        Op* op = cur->input();
        if (!op || op->_inputs.size() != 1 || op_has_control_deps(op)) return nullptr;
        if (!op->is_op(reshape_id) && !op->is_op(clone_id)) return nullptr;
        Var* src = op->input(0);
        if (!src || !src->is_contiguous() || src->dtype() != cur->dtype()
                || src->num != cur->num || src->placement != cur->placement)
            return nullptr;
        cur = src;
    }
    return nullptr;
}

void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    ensure_nvidia_cublas_path_registered();
    CHECK(cuda_fast_cublas_eager_sgemm_nt(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        static_cast<int>(kernel.first), static_cast<int>(kernel.second),
        static_cast<int>(inputs[1]->shape[1]), out->device_id));
}

void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 C = kernel.first;
    const int64 N = kernel.second >> 1;
    const int idx_i32 = static_cast<int>(kernel.second & 1);
    CHECK(cuda_fast_eager_gather_rows_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, out->ptr<float>(),
        N, inputs[1]->num, C, idx_i32, out->device_id));
}

void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 N = kernel.first >> 1;
    const int i0_i32 = static_cast<int>(kernel.first & 1);
    const int64 K = kernel.second >> 1;
    const int i1_i32 = static_cast<int>(kernel.second & 1);
    CHECK(cuda_fast_eager_gather_pairs_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->ptr<float>(),
        N, K, inputs[1]->num, i0_i32, i1_i32, out->device_id));
}

bool fast_mean_nvrtc_available() { return true; }
bool fast_cublas_eager_available() {
    ensure_nvidia_cublas_path_registered();
    return cuda_fast_cublas_eager_available();
}
bool fast_cublas_eager_can_launch(int dev_id) {
    ensure_nvidia_cublas_path_registered();
    return cuda_fast_cublas_eager_can_launch(dev_id);
}
bool fast_mean_nvrtc_launch_mean(const float* x, float* out_mean, int64_t n, int dev_id) {
    return cuda_fast_eager_mean_f32(x, out_mean, n, dev_id);
}
bool fast_mean_nvrtc_launch_affine_mean(const float* src, float* dst, float* out_mean,
                                        int64_t n, float a, float b, int mode, int dev_id) {
    return cuda_fast_eager_affine_mean_f32(src, dst, out_mean, n, a, b, mode, dev_id);
}
bool fast_mean_nvrtc_memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
    return cuda_fast_eager_memset_zero_async(ptr, nbytes, dev_id);
}
bool fast_mean_nvrtc_memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
    return cuda_fast_eager_memcpy_htod_async(dst, src, nbytes, dev_id);
}
bool fast_mean_nvrtc_launch_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                               const float* scale, int64_t E, int64_t N, int64_t C,
                                               float alpha, int has_scale, int has_alpha,
                                               int idx_i32, int dev_id) {
    return cuda_fast_eager_index_add_dim0_f32(
        out, idx, val, scale, E, N, C, alpha, has_scale, has_alpha, idx_i32, dev_id);
}
#endif
#endif

} // namespace compat_fast_detail

uint64 fast_cublas_eager_cached_handle_count() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    return cuda_fast_cublas_eager_cached_handle_count();
#else
    return 0;
#endif
}

} // namespace jittor
