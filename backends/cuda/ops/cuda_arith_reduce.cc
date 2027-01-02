// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"

#if defined(IS_CUDA) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000

namespace jittor {
namespace cuda_arith {

using namespace compat_fast_detail;

namespace {

inline bool eager_cuda_reduce_ready(PyObject* autocast_order, uint64 thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && accelerator_backend_id() == BackendId::Cuda;
}

bool parse_cuda_reduce_args(PyObject* const* args, Py_ssize_t n, PyObject* keywords,
                            bool& has_dim, int64& dim_val, bool& keepdim) {
    has_dim = false;
    dim_val = 0;
    keepdim = false;
    bool has_keepdim = false;
    if (n > 2) return false;
    if (n >= 1) {
        PyObject* d = args[0];
        if (d == Py_None) {
            has_dim = false;
        } else if (PyLong_CheckExact(d) && !PyBool_Check(d)) {
            int overflow = 0;
            dim_val = PyLong_AsLongLongAndOverflow(d, &overflow);
            if (overflow || (dim_val == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                return false;
            }
            has_dim = true;
        } else {
            return false;
        }
    }
    if (n == 2) {
        if (!PyBool_Check(args[1])) return false;
        keepdim = (args[1] == Py_True);
        has_keepdim = true;
    }
    if (keywords) {
        static PyObject* k_dim = PyUnicode_InternFromString("dim");
        static PyObject* k_keepdim = PyUnicode_InternFromString("keepdim");
        const Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* k = PyTuple_GET_ITEM(keywords, i);
            PyObject* v = args[n + i];
            if (k == k_dim) {
                if (n >= 1) return false;
                if (v == Py_None) {
                    has_dim = false;
                } else if (PyLong_CheckExact(v) && !PyBool_Check(v)) {
                    int overflow = 0;
                    dim_val = PyLong_AsLongLongAndOverflow(v, &overflow);
                    if (overflow || (dim_val == -1 && PyErr_Occurred())) {
                        PyErr_Clear();
                        return false;
                    }
                    has_dim = true;
                } else {
                    return false;
                }
            } else if (k == k_keepdim) {
                if (has_keepdim || !PyBool_Check(v)) return false;
                keepdim = (v == Py_True);
                has_keepdim = true;
            } else {
                return false;
            }
        }
    }
    return true;
}

#if !defined(_WIN32)
bool match_pending_affine_f32(Var* y, Var*& out_src, float& out_a, float& out_b,
                              int& out_mode, int dev_id) {
    if (!y || y->is_finished() || y->dtype() != ns_float32) return false;
    Op* op1 = y->input();
    if (!op1 || !op1->is_op(op_ids::binary()) || op1->_inputs.size() != 2) return false;
    NanoString ns1 = op1->ns;
    if (ns1 != ns_add && ns1 != ns_subtract && ns1 != ns_multiply) return false;
    Var* in0 = op1->input(0);
    Var* in1 = op1->input(1);
    if (!in0 || !in1) return false;

    float s1 = 0.0f;
    bool lhs_scalar = false;
    Var* main1 = nullptr;
    if (!in1->is_finished() && extract_pending_host_f32(in1, s1)) {
        main1 = in0;
        lhs_scalar = false;
    } else if (!in0->is_finished() && extract_pending_host_f32(in0, s1)) {
        main1 = in1;
        lhs_scalar = true;
    } else {
        return false;
    }

    auto is_ready_src = [&](Var* v) {
        return v && v->is_finished() && v->mem_ptr && v->allocator && v->allocator->is_cuda()
            && v->is_contiguous() && v->dtype() == ns_float32 && v->shape == y->shape
            && v->device_id == dev_id && !v->flag(VarFlags::_kept)
            && !v->flag(VarFlags::_execution_failed);
    };

    if (is_ready_src(main1)) {
        out_src = main1;
        if (ns1 == ns_multiply) { out_a = s1; out_b = 0.0f; out_mode = 3; }
        else if (ns1 == ns_add) { out_a = 1.0f; out_b = s1; out_mode = 4; }
        else { out_a = 1.0f; out_b = s1; out_mode = lhs_scalar ? 6 : 5; }
        return true;
    }

    if ((ns1 == ns_add || ns1 == ns_subtract) && !main1->is_finished()
            && !main1->holder && !main1->share_src && !main1->share_next
            && main1->_outputs.size() == 1
            && main1->shape == y->shape && main1->dtype() == ns_float32) {
        Op* op0 = main1->input();
        if (op0 && op0->is_op(op_ids::binary()) && op0->ns == ns_multiply && op0->_inputs.size() == 2) {
            Var* m0 = op0->input(0);
            Var* m1 = op0->input(1);
            float s0 = 0.0f;
            Var* src_cand = nullptr;
            if (m1 && !m1->is_finished() && extract_pending_host_f32(m1, s0)) src_cand = m0;
            else if (m0 && !m0->is_finished() && extract_pending_host_f32(m0, s0)) src_cand = m1;
            if (is_ready_src(src_cand)) {
                out_src = src_cand;
                out_a = s0;
                out_b = s1;
                out_mode = (ns1 == ns_add) ? 0 : (lhs_scalar ? 2 : 1);
                return true;
            }
        }
    }
    return false;
}
#endif

} // namespace

PyObject* try_direct_reduce_method(PyObject* self, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords, bool is_mean,
                                   PyObject* autocast_order, uint64 binding_thread) {
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !eager_cuda_reduce_ready(autocast_order, binding_thread)
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    bool has_dim = false, keepdim = false;
    int64 dim_val = 0;
    if (!parse_cuda_reduce_args(args, n, keywords, has_dim, dim_val, keepdim))
        return nullptr;
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_disp = PyUnicode_InternFromString("_jt_op_dispatch");
        PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
        if ((fc && fc != Py_False) || PyDict_GetItem(*dict_ptr, k_disp) != nullptr)
            return nullptr;
    }
    if (has_blocking_torch_wrapper_state(self) || (has_dim && dim_val < -1))
        return nullptr;
    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::ReduceExt);
    if (!entry.py_fn) return nullptr;
    GraphEntryScope graph_entry{true};
    Var* v = GET_RAW_PTR(VarHolder, self)->var;
    if (!v || !v->is_finished() || v->num <= 0) return nullptr;
    const NanoString dt = v->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return nullptr;
    const int nd = static_cast<int>(v->shape.size());
    if (nd < 1) return nullptr;
    PyObjHolder dim_mode_hold;
    PyObject* mode_arg = Py_True;
    if (has_dim) {
        if (dim_val == -1) {
            mode_arg = Py_False;
        } else {
            if (dim_val != nd - 1) return nullptr;
            dim_mode_hold.assign(PyLong_FromLongLong(dim_val));
            if (!dim_mode_hold.obj) return nullptr;
            mode_arg = dim_mode_hold.obj;
        }
    }
    static PyObject* k_sum = PyLong_FromLong(6);
    static PyObject* k_mean = PyLong_FromLong(7);
    static PyObject* k_zero = PyFloat_FromDouble(0.0);
    PyObject* rargs[5] = {
        self,
        is_mean ? k_mean : k_sum,
        k_zero,
        keepdim ? Py_True : Py_False,
        mode_arg,
    };
    PyTensorFrontendScope frontend(Py_TYPE(self));
    return entry.py_fn(rargs, 5);
}

PyObject* try_pending_affine_mean(PyObject* self, PyObject* autocast_order, uint64 binding_thread) {
#if !defined(_WIN32)
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !eager_cuda_reduce_ready(autocast_order, binding_thread)
            || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    GraphEntryScope entry{true};
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* v = holder->var;
    const int cur_dev = current_device();
    if (v->dtype() != ns_float32 || v->num <= 0 || v->is_finished() || v->autograd_alias
            || !v->placement.explicit_backend || v->placement.device.backend != BackendId::Cuda
            || v->device_id != cur_dev || cur_dev < 0 || cur_dev >= 64
            || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || frontend_placement_request().explicit_backend)
        return nullptr;
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
        if (fc && fc != Py_False) return nullptr;
    }
    if (!can_replace_pending_var(self, nullptr)) return nullptr;
    Var* src = nullptr;
    float a = 1.0f, b = 0.0f;
    int mode = 0;
    if (!match_pending_affine_f32(v, src, a, b, mode, cur_dev)) return nullptr;
    FastEagerCudaScope scope(cur_dev, true);
    VarPtr out_y = alloc_cuda_var(v->shape, ns_float32, cur_dev, false);
    VarPtr out_mean = alloc_cuda_var({}, ns_float32, cur_dev, true);
    StepTraceDirectOpScope trace("eager_affine_mean", cur_dev, out_y->size + out_mean->size);
    if (fast_mean_nvrtc_launch_affine_mean(
            static_cast<const float*>(src->mem_ptr),
            static_cast<float*>(out_y->mem_ptr),
            static_cast<float*>(out_mean->mem_ptr),
            v->num, a, b, mode, cur_dev)) {
        auto ver = v->peek_storage_version();
        if (ver) out_y->set_storage_version(std::move(ver));
        VarHolder rep_holder(std::move(out_y));
        holder->swap(&rep_holder);
        return make_py_var_typed(Py_TYPE(self), std::move(out_mean), false);
    }
#else
    (void)self; (void)autocast_order; (void)binding_thread;
#endif
    return nullptr;
}

} // namespace cuda_arith
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000
