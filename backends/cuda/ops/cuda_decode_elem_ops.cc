// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "bindings/pyjt/fast/py_fast_gather_dispatch.h"
#include "ops/backend_dispatch.h"
#include "ops/unary_op.h"
#include "runtime/backend.h"

namespace jittor {
using namespace compat_fast_detail;

namespace cuda_decode_ops {

PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0, double p1, int flags) {
    if (op_id < 0 || op_id > static_cast<int>(FastUnaryOp::Trigamma)) return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    const FastUnaryOp effective_op = static_cast<FastUnaryOp>(op_id);
    const NanoString pre_dt = xv->dtype();
    const bool allow_large_gelu =
        (effective_op == FastUnaryOp::Gelu || effective_op == FastUnaryOp::GeluTanh)
        && (pre_dt == ns_float16 || pre_dt == ns_bfloat16)
        && accelerator_backend_id() == BackendId::Cuda
        && runtime_flag_no_grad()
        && runtime_flag_cuda_kernel_math() == "strict";
    if (!allow_large_gelu && xv->num > kMaxEagerElementwiseNumel) return none();
    bool queried = false;
    if (effective_op == FastUnaryOp::Relu) {
        if (!relu_cuda_override_clear(queried)) return none();
    } else if (effective_op == FastUnaryOp::Clamp) {
        if (!clamp_cuda_override_clear(queried)) return none();
    } else if (effective_op == FastUnaryOp::Sigmoid) {
        if (!sigmoid_cuda_override_clear(queried)) return none();
    }
    if (queried) {
        // Revalidate after potentially reentrant Python candidate lookup
        // in case the input holder was rebound, mutated, or moved off CUDA.
        if (!can_eager_cuda_var(x, xv, dev_id)) return none();
        if (!allow_large_gelu && xv->num > kMaxEagerElementwiseNumel) return none();
    }
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && !((dt == ns_float16 || dt == ns_bfloat16) && eager_16f_autocast_clear()))
        return none();
    const bool non_blocking = allow_large_gelu && xv->num >= (int64(1) << 20);
    if (VarPtr out = try_direct_dispatch_cuda_unary(
            xv, op_id, static_cast<float>(p0), static_cast<float>(p1), flags,
            allow_large_gelu, non_blocking))
        return wrap_like(x, new VarHolder(std::move(out)));
    return none();
}

PyObject* cuda_eager_binary(PyObject* x, PyObject* y, int op_id) {
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && !((dt == ns_float16 || dt == ns_bfloat16) && eager_16f_autocast_clear()))
        return none();
    if (VarPtr out = try_direct_dispatch_cuda_binary(xv, yv, op_id))
        return wrap_like(x, new VarHolder(std::move(out)));
    return none();
}

PyObject* cuda_eager_bitwise(PyObject* x, PyObject* y, int op_id) {
    Var* xv = nullptr;
    int dev_x = -1;
    if (!can_eager_cuda_var(x, xv, dev_x)) return none();
    Var* yv = nullptr;
    if (y && y != Py_None) {
        int dev_y = -1;
        if (!can_eager_cuda_var(y, yv, dev_y)) return none();
    }
    if (VarPtr out = try_direct_dispatch_cuda_bitwise(xv, yv, op_id))
        return wrap_like(x, new VarHolder(std::move(out)));
    return none();
}

PyObject* cuda_eager_predicate(PyObject* x, int op_id) {
    Var* xv = nullptr;
    int dev_x = -1;
    if (!can_eager_cuda_var(x, xv, dev_x)) return none();
    bool queried = false;
    if (!classify_cuda_override_clear(queried)) return none();
    if (queried && !can_eager_cuda_var(x, xv, dev_x)) return none();
    if (VarPtr out = try_direct_dispatch_cuda_predicate(xv, op_id))
        return wrap_like(x, new VarHolder(std::move(out)));
    return none();
}

PyObject* cuda_eager_compare(PyObject* x, PyObject* y, int op_id) {
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (VarPtr out = try_direct_dispatch_cuda_compare(xv, yv, op_id))
        return wrap_like(x, new VarHolder(std::move(out)));
    return none();
}

PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b) {
    Var* cv = nullptr;
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_c = -1, dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(cond, cv, dev_c, false)
            || !can_eager_cuda_var(a, av, dev_a)
            || !can_eager_cuda_var(b, bv, dev_b))
        return none();
    if (VarPtr out = try_direct_dispatch_cuda_where(cv, av, bv))
        return wrap_like(a, new VarHolder(std::move(out)));
    return none();
}

PyObject* fast_torch_gather_cuda(PyObject* x_obj, PyObject* dim_obj, PyObject* idx_obj,
                                 PyObject* tensor_type, PyObject* param_type,
                                 PyObject* native_ops) {
    if (!PyLong_CheckExact(dim_obj) || PyBool_Check(dim_obj)) return nullptr;
    if (!is_plain_compat_var(x_obj, tensor_type, param_type)
            || !is_plain_compat_var(idx_obj, tensor_type, param_type)
            || has_blocking_torch_wrapper_state(x_obj)
            || has_blocking_torch_wrapper_state(idx_obj)
            || has_custom_op_dispatch_obj(x_obj)
            || has_custom_op_dispatch_obj(idx_obj)) {
        return nullptr;
    }
    bool did_ensure = false;
    if (!cuda_gather_fast_env_ready(true, native_ops, nullptr, did_ensure)) return nullptr;
    if (did_ensure) {
        // Revalidate operands after reentrant cold-path import or refresh.
        if (!is_plain_compat_var(x_obj, tensor_type, param_type)
                || !is_plain_compat_var(idx_obj, tensor_type, param_type)
                || has_blocking_torch_wrapper_state(x_obj)
                || has_blocking_torch_wrapper_state(idx_obj)
                || has_custom_op_dispatch_obj(x_obj)
                || has_custom_op_dispatch_obj(idx_obj)) {
            return nullptr;
        }
    }
    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Gather);
    if (!entry.py_fn) return nullptr;
    GraphEntryScope graph_entry{true};
    Var* xv = GET_RAW_PTR(VarHolder, x_obj)->var;
    Var* iv = GET_RAW_PTR(VarHolder, idx_obj)->var;
    // Preserve pending log_softmax -> gather fusion when x is unfinished.
    if (!xv || !iv || xv->is_meta || iv->is_meta || !xv->is_finished()
            || !xv->placement.explicit_backend || xv->placement.device.backend != BackendId::Cuda
            || iv->placement != xv->placement || iv->device_id != xv->device_id) {
        return nullptr;
    }
    static PyObject* k_strict = PyLong_FromLong(16);  // FastGatherOp::strict_bounds
    static PyObject* k_shape3 = PyLong_FromLong(3);   // strict-gather fast path (direct + lazy fallback)
    PyObject* gargs[5] = {x_obj, idx_obj, dim_obj, k_strict, k_shape3};
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(xv->placement);
    return entry.py_fn(gargs, 5);
}


static bool sigmoid_python_bindings_canonical(PyObject* native_ops) {
    static PyObject* k_mod_jt = PyUnicode_InternFromString("jittor");
    static PyObject* k_mod_var = PyUnicode_InternFromString("jittor._core.var");
    static PyObject* k_mod_ai = PyUnicode_InternFromString("jittor.ops.advanced_indexing");
    static PyObject* k_mod_disp = PyUnicode_InternFromString("jittor._runtime.dispatch");
    static PyObject* k_mod_core = PyUnicode_InternFromString("jittor_core");
    static PyObject* k_ops = PyUnicode_InternFromString("ops");
    static PyObject* k_sigmoid = PyUnicode_InternFromString("sigmoid");
    static PyObject* k_try_priv = PyUnicode_InternFromString("_try_dispatch");
    static PyObject* k_native_sig = PyUnicode_InternFromString("_native_sigmoid");
    static PyObject* k_orig_try = PyUnicode_InternFromString("_ORIG_TRY_DISPATCH");
    static PyObject* k_orig_sel = PyUnicode_InternFromString("_ORIG_SELECT_KERNEL");
    static PyObject* k_orig_dc = PyUnicode_InternFromString("_ORIG_DISPATCH_CONTEXT");
    static PyObject* k_orig_cands = PyUnicode_InternFromString("_ORIG_CANDIDATES");
    static PyObject* k_orig_bof = PyUnicode_InternFromString("_ORIG_BACKEND_OF");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");

    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return false;
    PyObject* m_jt = PyDict_GetItem(mods, k_mod_jt);
    PyObject* m_var = PyDict_GetItem(mods, k_mod_var);
    PyObject* m_ai = PyDict_GetItem(mods, k_mod_ai);
    PyObject* m_disp = PyDict_GetItem(mods, k_mod_disp);
    PyObject* m_core = PyDict_GetItem(mods, k_mod_core);
    if (!m_jt || !m_var || !m_ai || !m_disp || !m_core) return false;

    PyObject* d_jt = PyModule_GetDict(m_jt);
    PyObject* d_var = PyModule_GetDict(m_var);
    PyObject* d_ai = PyModule_GetDict(m_ai);
    PyObject* d_disp = PyModule_GetDict(m_disp);
    PyObject* d_core = PyModule_GetDict(m_core);
    if (!d_jt || !d_var || !d_ai || !d_disp || !d_core) return false;

    // 1. Live delegate table matches canonical jittor._core.var.sigmoid
    PyObject* jt_sig = PyDict_GetItem(d_jt, k_sigmoid);
    PyObject* var_sig = PyDict_GetItem(d_var, k_sigmoid);
    if (!jt_sig || jt_sig != var_sig || !compat_fast_detail::native_op_delegate_matches(native_ops, k_sigmoid, jt_sig))
        return false;

    // 2. Live jittor._core.var._native_sigmoid matches immutable C++ jittor_core.ops.sigmoid
    PyObject* core_ops = PyDict_GetItem(d_core, k_ops);
    PyObject* d_ops = (core_ops && PyModule_Check(core_ops)) ? PyModule_GetDict(core_ops) : nullptr;
    PyObject* core_sig = d_ops ? PyDict_GetItem(d_ops, k_sigmoid) : nullptr;
    if (!core_sig || PyDict_GetItem(d_var, k_native_sig) != core_sig)
        return false;

    // 3. Live _try_dispatch & dispatch selector bindings match canonical originals
    PyObject* orig_try = PyDict_GetItem(d_ai, k_orig_try);
    PyObject* orig_sel = PyDict_GetItem(d_ai, k_orig_sel);
    PyObject* orig_dc = PyDict_GetItem(d_ai, k_orig_dc);
    PyObject* orig_cands = PyDict_GetItem(d_ai, k_orig_cands);
    PyObject* orig_bof = PyDict_GetItem(d_ai, k_orig_bof);
    if (!orig_try || !orig_sel || !orig_dc || !orig_cands || !orig_bof) return false;
    if (PyDict_GetItem(d_var, k_try_priv) != orig_try
            || PyDict_GetItem(d_disp, k_try) != orig_try
            || PyDict_GetItem(d_disp, k_sel) != orig_sel
            || PyDict_GetItem(d_disp, k_dc) != orig_dc
            || PyDict_GetItem(d_disp, k_cands) != orig_cands) {
        return false;
    }
    PyObject** dc_dict_ptr = _PyObject_GetDictPtr(orig_dc);
    if (!dc_dict_ptr || !*dc_dict_ptr || PyDict_GetItem(*dc_dict_ptr, k_bof) != orig_bof)
        return false;
    return true;
}

PyObject* fast_torch_sigmoid_lazy_cuda(PyObject* x_obj, PyObject* tensor_type,
                                       PyObject* param_type, PyObject* native_ops) {
    if (has_blocking_torch_wrapper_state(x_obj) || has_custom_op_dispatch_obj(x_obj))
        return nullptr;
    if (!sigmoid_python_bindings_canonical(native_ops)) return nullptr;
    bool queried = false;
    if (!sigmoid_cuda_override_clear(queried)) return nullptr;
    if (queried) {
        if (!is_plain_compat_var(x_obj, tensor_type, param_type)
                || has_blocking_torch_wrapper_state(x_obj)
                || has_custom_op_dispatch_obj(x_obj)
                || !sigmoid_python_bindings_canonical(native_ops)) {
            return nullptr;
        }
    }
    GraphEntryScope entry{true};
    auto* xh = GET_RAW_PTR(VarHolder, x_obj);
    Var* xv = xh->var;
    if (!xv || xv->is_meta) return nullptr;
    const NanoString dt = xv->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || !xv->placement.explicit_backend
            || xv->placement.device.backend != BackendId::Cuda) {
        return nullptr;
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(xv->placement);
    static auto make_sig_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    return to_py_object<VarHolder*>(new VarHolder(make_sig_unary(xh->grad_input(), ns_sigmoid)));
}

PyObject* cuda_eager_embedding_launch(PyObject* idx_obj, PyObject* weight_obj,
                                      NanoString wdt, NanoString idt, int dt_id,
                                      PyObject* tensor_type) {
        Var* ev_i = nullptr;
        Var* ev_w = nullptr;
        int di = -1, dw = -1;
        if (runtime_flag_no_grad()
                && can_eager_cuda_var(idx_obj, ev_i, di, false)
                && can_eager_cuda_var(weight_obj, ev_w, dw, true)
                && di == dw && di >= 0 && di < 64) {
            NanoVector oshape = ev_i->shape;
            oshape.push_back(ev_w->shape[1]);
            VarPtr out;
            {
                FastEagerCudaScope scope(dw, true);
                out = alloc_cuda_var(oshape, wdt, dw, false);
                cuda_fast_embedding(
                    ev_w->mem_ptr, ev_i->mem_ptr, out->mem_ptr, nullptr,
                    ev_w->shape[0], ev_w->shape[1], ev_i->num,
                    idt == ns_int64 ? 1 : 0,
                    0, 0.0f, 2.0f, dt_id, device_index_fault());
            }
            return make_py_var_typed(
                reinterpret_cast<PyTypeObject*>(tensor_type), std::move(out), false);
        }
    return nullptr;
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
