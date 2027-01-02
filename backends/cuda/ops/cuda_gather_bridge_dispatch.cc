// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA gather fast-env dispatch, direct-launch guard, SFRL stream bridge,
// and eager fast_ops / cuBLAS SGEMM kernel bridges.

#include "bindings/pyjt/fast/py_fast_gather_dispatch.h"
#include "bindings/pyjt/py_cuda_gather_hooks.h"
#include "mem/allocator/sfrl_allocator.h"
#include "ops/backend_dispatch.h"
#include "ops/dispatch_common.h"
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace jittor {

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {

using namespace compat_fast_detail;

inline bool gather_owner_tuples_match(PyObject* bindings) {
    if (!bindings || !PyTuple_CheckExact(bindings)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1))
                != PyTuple_GET_ITEM(item, 2))
            return false;
    }
    return true;
}

inline bool gather_frontend_types_match(PyObject* self, PyObject* index, PyObject* canon_type) {
    return resolve_gather_canon_type(self, index) == canon_type;
}

bool cuda_gather_fast_env_ready_impl(bool check_compat_context,
                                     PyObject* native_ops_state,
                                     PyObject* gather_bindings,
                                     bool& did_ensure) {
    did_ensure = false;
    static PyObject* k_mod_na = PyUnicode_InternFromString("jittor.compat.torch.native_api");
    static PyObject* k_mod_fe = PyUnicode_InternFromString("jittor.compat.torch.frontend");
    static PyObject* k_mod_ty = PyUnicode_InternFromString("jittor.compat.torch.types");
    static PyObject* k_mod_ai = PyUnicode_InternFromString("jittor.ops.advanced_indexing");
    static PyObject* k_mod_disp = PyUnicode_InternFromString("jittor._runtime.dispatch");
    static PyObject* k_tf = PyUnicode_InternFromString("tensor_frontend");
    static PyObject* k_gf = PyUnicode_InternFromString("_GATHER_FRONTEND");
    static PyObject* k_pr = PyUnicode_InternFromString("_placement_request");
    static PyObject* k_gp = PyUnicode_InternFromString("_GATHER_PLACEMENT");
    static PyObject* k_dd = PyUnicode_InternFromString("default_device");
    static PyObject* k_gdd = PyUnicode_InternFromString("_GATHER_DEFAULT_DEVICE");
    static PyObject* k_defdev = PyUnicode_InternFromString("_DEFAULT_DEVICE");
    static PyObject* k_adc = PyUnicode_InternFromString("_active_device_context");
    static PyObject* k_adc_fn = PyUnicode_InternFromString("active_device_context");
    static PyObject* k_ddc = PyUnicode_InternFromString("_DEFAULT_DEVICE_CONTEXT");
    static PyObject* k_stack = PyUnicode_InternFromString("stack");
    static PyObject* k_loaded = PyUnicode_InternFromString("_CUDA_INDEXING_LOADED");
    static PyObject* k_ensure = PyUnicode_InternFromString("_ensure_cuda_indexing");
    static PyObject* k_gather = PyUnicode_InternFromString("gather");
    static PyObject* k_orig_try = PyUnicode_InternFromString("_ORIG_TRY_DISPATCH");
    static PyObject* k_orig_sel = PyUnicode_InternFromString("_ORIG_SELECT_KERNEL");
    static PyObject* k_orig_dc = PyUnicode_InternFromString("_ORIG_DISPATCH_CONTEXT");
    static PyObject* k_orig_cands = PyUnicode_InternFromString("_ORIG_CANDIDATES");
    static PyObject* k_orig_bof = PyUnicode_InternFromString("_ORIG_BACKEND_OF");
    static PyObject* k_orig_idim = PyUnicode_InternFromString("_ORIG_INDEXING_DIM");
    static PyObject* k_orig_iidx = PyUnicode_InternFromString("_ORIG_INDEXING_INDEX");
    static PyObject* k_orig_dt = PyUnicode_InternFromString("_ORIG_DTYPE_NAME");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");
    static PyObject* k_idim = PyUnicode_InternFromString("_indexing_dim");
    static PyObject* k_iidx = PyUnicode_InternFromString("_indexing_index");
    static PyObject* k_dt = PyUnicode_InternFromString("_jittor_dtype_name");
    static PyObject* k_cgc = PyUnicode_InternFromString("_CANONICAL_GATHER_CUDA");
    static PyObject* k_cgs = PyUnicode_InternFromString("_CANONICAL_GATHER_SUPPORTS");

    bool refreshed_load = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (gather_bindings && !gather_owner_tuples_match(gather_bindings))
            return false;
        PyObject* mods = PyImport_GetModuleDict();
        if (!mods) return false;
        PyObject* m_ai = PyDict_GetItem(mods, k_mod_ai);
        if (!m_ai || !PyModule_Check(m_ai)) return false;
        PyObject* d_ai = PyModule_GetDict(m_ai);
        if (!d_ai) return false;

        if (check_compat_context) {
            PyObject* m_na = PyDict_GetItem(mods, k_mod_na);
            PyObject* m_fe = PyDict_GetItem(mods, k_mod_fe);
            PyObject* m_ty = PyDict_GetItem(mods, k_mod_ty);
            if (!m_na || !m_fe || !m_ty) return false;
            PyObject* d_na = PyModule_GetDict(m_na);
            PyObject* d_fe = PyModule_GetDict(m_fe);
            PyObject* d_ty = PyModule_GetDict(m_ty);
            if (!d_na || !d_fe || !d_ty) return false;

            PyObject* gf = PyDict_GetItem(d_na, k_gf);
            PyObject* gp = PyDict_GetItem(d_na, k_gp);
            PyObject* gdd = PyDict_GetItem(d_na, k_gdd);
            if (!gf || PyDict_GetItem(d_na, k_tf) != gf) return false;
            if (!gp || PyDict_GetItem(d_fe, k_pr) != gp) return false;
            if (!gdd || PyDict_GetItem(d_fe, k_dd) != gdd) return false;
            if (PyDict_GetItem(d_fe, k_defdev) != Py_None) return false;
            PyObject* fe_adc = PyDict_GetItem(d_fe, k_adc);
            PyObject* ty_adc = PyDict_GetItem(d_ty, k_adc_fn);
            if (fe_adc != Py_None && (!ty_adc || fe_adc != ty_adc)) return false;
            PyObject* ddc = PyDict_GetItem(d_ty, k_ddc);
            if (!ddc) return false;
            PyObject* stack = PyObject_GetAttr(ddc, k_stack);
            if (!stack) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
                else return false;
            } else {
                bool non_empty = (stack != Py_None)
                    && (!PyList_CheckExact(stack) || PyList_GET_SIZE(stack) != 0);
                Py_DECREF(stack);
                if (non_empty) return false;
            }

            PyObject* g_fn = PyDict_GetItem(d_ai, k_gather);
            if (!g_fn || !native_op_delegate_matches(native_ops_state, k_gather, g_fn))
                return false;
        }

        if (PyDict_GetItem(d_ai, k_loaded) != Py_True) {
            if (refreshed_load) return false;
            PyObject* ensure_raw = PyDict_GetItem(d_ai, k_ensure);
            if (!ensure_raw) return false;
            Py_INCREF(ensure_raw);
            PyObjHolder ensure_hold(ensure_raw);
            refreshed_load = true;
            did_ensure = true;
            PyObject* r = PyObject_CallNoArgs(ensure_hold.obj);
            if (!r) return false;
            Py_DECREF(r);
            continue;
        }

        PyObject* m_disp = PyDict_GetItem(mods, k_mod_disp);
        if (!m_disp || !PyModule_Check(m_disp)) return false;
        PyObject* d_disp = PyModule_GetDict(m_disp);
        if (!d_disp) return false;
        PyObject* orig_try = PyDict_GetItem(d_ai, k_orig_try);
        PyObject* orig_sel = PyDict_GetItem(d_ai, k_orig_sel);
        PyObject* orig_dc = PyDict_GetItem(d_ai, k_orig_dc);
        PyObject* orig_cands = PyDict_GetItem(d_ai, k_orig_cands);
        PyObject* orig_bof = PyDict_GetItem(d_ai, k_orig_bof);
        if (!orig_try || !orig_sel || !orig_dc || !orig_cands || !orig_bof) return false;
        if (PyDict_GetItem(d_ai, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_sel) != orig_sel
                || PyDict_GetItem(d_disp, k_dc) != orig_dc
                || PyDict_GetItem(d_disp, k_cands) != orig_cands
                || PyDict_GetItem(d_ai, k_idim) != PyDict_GetItem(d_ai, k_orig_idim)
                || PyDict_GetItem(d_ai, k_iidx) != PyDict_GetItem(d_ai, k_orig_iidx)
                || PyDict_GetItem(d_ai, k_dt) != PyDict_GetItem(d_ai, k_orig_dt)) {
            return false;
        }
        PyObject** dc_dict_ptr = _PyObject_GetDictPtr(orig_dc);
        if (!dc_dict_ptr || !*dc_dict_ptr
                || PyDict_GetItem(*dc_dict_ptr, k_bof) != orig_bof) {
            return false;
        }
        PyObject* cgc = PyDict_GetItem(d_ai, k_cgc);
        PyObject* cgs = PyDict_GetItem(d_ai, k_cgs);
        if (!cgc || !cgs) return false;
        static uint64_t cached_epoch = 0;
        static PyObject* cached_cgc = nullptr;
        static PyObject* cached_cgs = nullptr;
        static bool cached_ok = false;
        const uint64_t cur_ep = kernel_registry_epoch();
        if (cached_epoch != cur_ep || cached_cgc != cgc || cached_cgs != cgs) {
            cached_epoch = cur_ep;
            cached_cgc = cgc;
            cached_cgs = cgs;
            cached_ok = kernel_cuda_has_no_candidates("tensor.gather")
                || kernel_is_sole_cuda_provider("tensor.gather", cgc, cgs);
        }
        return cached_ok;
    }
    return false;
}

PyObject* try_jt_gather_cuda_impl(PyObject* self, PyObject* dim, PyObject* index,
                                  PyObject* frontend, PyObject* canon_type,
                                  PyObject* native_type, PyObject* gather_bindings,
                                  int ndim, int64 axis) {
    if (!gather_bindings) return not_implemented();
    Var* x = GET_RAW_PTR(VarHolder, self)->var;
    Var* ids = GET_RAW_PTR(VarHolder, index)->var;
    if (!x || !ids || !x->is_finished() || ids->num <= 0 || x->is_meta || ids->is_meta
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(index)
            || has_custom_op_dispatch_obj(self)
            || has_custom_op_dispatch_obj(index))
        return not_implemented();
    for (int d = 0; d < ndim; ++d)
        if (d != axis && ids->shape[d] != x->shape[d]) return not_implemented();

    bool did_ensure = false;
    if (!cuda_gather_fast_env_ready_impl(false, nullptr, gather_bindings, did_ensure))
        return PyErr_Occurred() ? nullptr : not_implemented();

    if (did_ensure) {
        if (!GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index)
                || !gather_frontend_types_match(self, index, canon_type)
                || has_blocking_torch_wrapper_state(self)
                || has_blocking_torch_wrapper_state(index)
                || has_custom_op_dispatch_obj(self)
                || has_custom_op_dispatch_obj(index))
            return not_implemented();
        x = GET_RAW_PTR(VarHolder, self)->var;
        ids = GET_RAW_PTR(VarHolder, index)->var;
        if (!x || !ids || !x->is_finished() || x->num < 0 || ids->num <= 0
                || x->is_meta || ids->is_meta
                || static_cast<int>(x->shape.size()) != ndim
                || static_cast<int>(ids->shape.size()) != ndim
                || axis < 0 || axis >= ndim
                || (ids->dtype() != ns_int32 && ids->dtype() != ns_int64))
            return not_implemented();
        for (int d = 0; d < ndim; ++d)
            if (d != axis && ids->shape[d] != x->shape[d]) return not_implemented();
        const auto& xp_re = x->placement;
        const auto& ip_re = ids->placement;
        if (xp_re.explicit_backend != ip_re.explicit_backend) return not_implemented();
        if (xp_re.explicit_backend
                && (xp_re.device.backend != ip_re.device.backend
                    || xp_re.device.index != ip_re.device.index))
            return not_implemented();
        if ((frontend != Py_None && !xp_re.explicit_backend)
                || construction_target_backend(x) != BackendId::Cuda)
            return not_implemented();
    }

    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Gather);
    if (!entry.py_fn) return not_implemented();
    const TensorPlacement xp = x->placement;
    static PyObject* k_strict0 = PyLong_FromLong(0);
    static PyObject* k_strict16 = PyLong_FromLong(16);
    static PyObject* k_shape3 = PyLong_FromLong(3);
    const bool use_strict = (canon_type != native_type
                             && xp.explicit_backend && xp.device.backend == BackendId::Cuda);
    PyObject* gargs[5] = {self, index, dim, use_strict ? k_strict16 : k_strict0, k_shape3};
    GraphEntryScope graph_entry{true};
    std::unique_ptr<PyTensorFrontendScope> outer;
    if (frontend != Py_None)
        outer.reset(new PyTensorFrontendScope(reinterpret_cast<PyTypeObject*>(frontend)));
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    std::unique_ptr<TensorPlacementScope> place;
    if (xp.explicit_backend)
        place.reset(new TensorPlacementScope(xp));
    PyObject* res = entry.py_fn(gargs, 5);
    if (!res) return PyErr_Occurred() ? nullptr : not_implemented();
    return res;
}

using CudaDirectSubmit = int (*)(void*, void*);

int cuda_direct_launch_with_scope(CudaDirectSubmit submit, void* args) {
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

PyObject* cuda_direct_launch_guard_impl() {
    return PyCapsule_New(reinterpret_cast<void*>(&cuda_direct_launch_with_scope),
                         "jittor.cuda_direct_launch_guard.v1", nullptr);
}

void cuda_record_var_stream_impl(VarHolder* holder, uint64 stream_handle) {
    if (!holder || !holder->var) return;
    Var* v = holder->var;
    if (!v->is_finished()) {
        if (v->placement.explicit_backend
                && (v->placement.device.backend == BackendId::Cpu
                    || v->placement.device.backend != accelerator_backend_id()))
            return;
        holder->sync(false, false);
        v = holder->var;
        if (!v || !v->is_finished()) return;
    }
    if (!v->allocator || !v->allocator->is_cuda()) return;
    sfrl_record_block_stream(v->allocator, v->allocation, stream_handle);
}

PyObject* sfrl_cached_block_owner_tag_impl(int device, uint64 ptr) {
    uint64 tag = 0;
    if (!sfrl_cached_block_owner_tag(device, ptr, tag)) {
        Py_RETURN_NONE;
    }
    return PyLong_FromUnsignedLongLong(tag);
}

VarPtr try_eager_cuda_code_impl(const NanoVector& shape, NanoString dtype, Var* const* inputs,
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

void run_cat_pair_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_cat_pair(inputs[0]->ptr<void>(), inputs[1]->ptr<void>(), out->ptr<void>(),
        out->dsize(), kernel.first, kernel.second, out->num);
}

void run_eager_binary_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_binary_f32(static_cast<FastBinaryOp>(kernel.first), inputs[0]->ptr<float>(),
            inputs[1]->ptr<float>(), out->ptr<float>(), out->num);
    } else {
        cuda_fast_binary_16f(static_cast<FastBinaryOp>(kernel.first), inputs[0]->mem_ptr,
            inputs[1]->mem_ptr, out->mem_ptr, out->num, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_silu_mul_impl(Var* const* inputs, Var* out, const NativeCudaCode&) {
    const int dt = out->dtype() == ns_float32 ? 0 : (out->dtype() == ns_float16 ? 1 : 2);
    cuda_fast_silu_mul(inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr, out->num, dt, 1);
}

void run_eager_gelu_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_unary_f32(static_cast<FastUnaryOp>(kernel.first), inputs[0]->ptr<float>(),
            out->ptr<float>(), out->num, 0, 0, 0);
    } else {
        cuda_fast_unary_16f(static_cast<FastUnaryOp>(kernel.first), inputs[0]->mem_ptr,
            out->mem_ptr, out->num, 0, 0, 0, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_layer_norm_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_layer_norm_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        kernel.second ? inputs[2]->ptr<float>() : nullptr, out->ptr<float>(),
        out->num / kernel.first, kernel.first, kernel.scalar);
}

void run_eager_row_product_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(cuda_fast_row_product_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        out->ptr<float>(), kernel.first, kernel.second));
}

void run_eager_gemv_16f_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

void run_eager_gemv_16f_bias_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f_bias(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

#if !defined(_WIN32)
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

Var* unwrap_ready_cuda_view_impl(Var* v) {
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

void run_eager_sgemm_nt_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    ensure_nvidia_cublas_path_registered();
    CHECK(cuda_fast_cublas_eager_sgemm_nt(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        static_cast<int>(kernel.first), static_cast<int>(kernel.second),
        static_cast<int>(inputs[1]->shape[1]), out->device_id));
}

void run_eager_gather_rows_2d_f32_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 C = kernel.first;
    const int64 N = kernel.second >> 1;
    const int idx_i32 = static_cast<int>(kernel.second & 1);
    CHECK(cuda_fast_eager_gather_rows_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, out->ptr<float>(),
        N, inputs[1]->num, C, idx_i32, out->device_id));
}

void run_eager_gather_pairs_2d_f32_impl(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 N = kernel.first >> 1;
    const int i0_i32 = static_cast<int>(kernel.first & 1);
    const int64 K = kernel.second >> 1;
    const int i1_i32 = static_cast<int>(kernel.second & 1);
    CHECK(cuda_fast_eager_gather_pairs_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->ptr<float>(),
        N, K, inputs[1]->num, i0_i32, i1_i32, out->device_id));
}

bool fast_mean_nvrtc_available_impl() { return true; }

bool fast_cublas_eager_available_impl() {
    ensure_nvidia_cublas_path_registered();
    return cuda_fast_cublas_eager_available();
}

bool fast_cublas_eager_can_launch_impl(int dev_id) {
    ensure_nvidia_cublas_path_registered();
    return cuda_fast_cublas_eager_can_launch(dev_id);
}

bool fast_mean_nvrtc_launch_mean_impl(const float* x, float* out_mean, int64_t n, int dev_id) {
    return cuda_fast_eager_mean_f32(x, out_mean, n, dev_id);
}

bool fast_mean_nvrtc_launch_affine_mean_impl(const float* src, float* dst, float* out_mean,
                                             int64_t n, float a, float b, int mode, int dev_id) {
    return cuda_fast_eager_affine_mean_f32(src, dst, out_mean, n, a, b, mode, dev_id);
}

bool fast_mean_nvrtc_memset_zero_async_impl(void* ptr, size_t nbytes, int dev_id) {
    return cuda_fast_eager_memset_zero_async(ptr, nbytes, dev_id);
}

bool fast_mean_nvrtc_memcpy_htod_async_impl(void* dst, const void* src, size_t nbytes, int dev_id) {
    return cuda_fast_eager_memcpy_htod_async(dst, src, nbytes, dev_id);
}

bool fast_mean_nvrtc_launch_index_add_dim0_f32_impl(
        float* out, const void* idx, const float* val, const float* scale,
        int64_t E, int64_t N, int64_t C, float alpha,
        int has_scale, int has_alpha, int idx_i32, int dev_id) {
    return cuda_fast_eager_index_add_dim0_f32(
        out, idx, val, scale, E, N, C, alpha, has_scale, has_alpha, idx_i32, dev_id);
}

uint64 fast_cublas_eager_cached_handle_count_impl() {
    return cuda_fast_cublas_eager_cached_handle_count();
}
#else
Var* unwrap_ready_cuda_view_impl(Var*) { return nullptr; }
void run_eager_sgemm_nt_impl(Var* const*, Var*, const NativeCudaCode&) {}
void run_eager_gather_rows_2d_f32_impl(Var* const*, Var*, const NativeCudaCode&) {}
void run_eager_gather_pairs_2d_f32_impl(Var* const*, Var*, const NativeCudaCode&) {}
bool fast_mean_nvrtc_available_impl() { return false; }
bool fast_cublas_eager_available_impl() { return false; }
bool fast_cublas_eager_can_launch_impl(int) { return false; }
bool fast_mean_nvrtc_launch_mean_impl(const float*, float*, int64_t, int) { return false; }
bool fast_mean_nvrtc_launch_affine_mean_impl(const float*, float*, float*, int64_t, float, float, int, int) { return false; }
bool fast_mean_nvrtc_memset_zero_async_impl(void*, size_t, int) { return false; }
bool fast_mean_nvrtc_memcpy_htod_async_impl(void*, const void*, size_t, int) { return false; }
bool fast_mean_nvrtc_launch_index_add_dim0_f32_impl(float*, const void*, const float*, const float*, int64_t, int64_t, int64_t, float, int, int, int, int) { return false; }
uint64 fast_cublas_eager_cached_handle_count_impl() { return 0; }
#endif

static constexpr CudaGatherBridgeHooks kCudaGatherBridgeHooks = {
    cuda_gather_fast_env_ready_impl,
    try_jt_gather_cuda_impl,
    cuda_direct_launch_guard_impl,
    fast_cublas_eager_cached_handle_count_impl,
    cuda_record_var_stream_impl,
    sfrl_cached_block_owner_tag_impl,
    try_eager_cuda_code_impl,
    run_cat_pair_impl,
    run_eager_binary_impl,
    run_eager_silu_mul_impl,
    run_eager_gelu_impl,
    run_eager_layer_norm_impl,
    run_eager_row_product_impl,
    run_eager_gemv_16f_impl,
    run_eager_gemv_16f_bias_impl,
    unwrap_ready_cuda_view_impl,
    run_eager_sgemm_nt_impl,
    run_eager_gather_rows_2d_f32_impl,
    run_eager_gather_pairs_2d_f32_impl,
    fast_mean_nvrtc_available_impl,
    fast_cublas_eager_available_impl,
    fast_cublas_eager_can_launch_impl,
    fast_mean_nvrtc_launch_mean_impl,
    fast_mean_nvrtc_launch_affine_mean_impl,
    fast_mean_nvrtc_memset_zero_async_impl,
    fast_mean_nvrtc_memcpy_htod_async_impl,
    fast_mean_nvrtc_launch_index_add_dim0_f32_impl,
};

struct CudaGatherBridgeHooksRegistrar {
    CudaGatherBridgeHooksRegistrar() {
        register_cuda_gather_bridge_hooks(&kCudaGatherBridgeHooks);
    }
} g_cuda_gather_bridge_hooks_registrar;

} // namespace
#endif  // defined(IS_CUDA) && !defined(IS_COREX)

namespace cuda_dispatch {
void register_gather_bridge() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    register_cuda_gather_bridge_hooks(&kCudaGatherBridgeHooks);
#endif
}
} // namespace cuda_dispatch

} // namespace jittor
