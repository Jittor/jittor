// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA ConvTranspose2d eager cuDNN module fast-dispatch.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "mem/swap.h"
#include "runtime/async_exec.h"
#include "runtime/graph_capture.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include <climits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* ct2d_state = nullptr;
PyObject* ct2d_forward_fn = nullptr;
long long ct2d_sole_gen = -1;
bool ct2d_sole_ok = false;

inline bool conv_transpose2d_attrs_canonical(PyObject* module) {
    if (!conv_attrs_canonical(module, false)) return false;
    PyTypeObject* module_type = Py_TYPE(module);
    static PyObject* k_out_padding = PyUnicode_InternFromString("output_padding");
    static PyObject* k_group = PyUnicode_InternFromString("group");
    if (_PyType_Lookup(module_type, k_group))
        return false;
    PyObject* op_attr = _PyType_Lookup(module_type, k_out_padding);
    if (op_attr) {
        if (!PyTuple_CheckExact(op_attr) || PyTuple_GET_SIZE(op_attr) != 2)
            return false;
        PyObject* o0 = PyTuple_GET_ITEM(op_attr, 0);
        PyObject* o1 = PyTuple_GET_ITEM(op_attr, 1);
        if (PyBool_Check(o0) || !PyLong_CheckExact(o0)
                || PyBool_Check(o1) || !PyLong_CheckExact(o1))
            return false;
    }
    return true;
}

inline bool exact_pair_of_ints(PyObject* obj, int& a, int& b) {
    if (!obj) return false;
    auto parse_exact_int = [](PyObject* o, int& out) -> bool {
        if (!o || PyBool_Check(o) || !PyLong_CheckExact(o)) return false;
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (overflow != 0 || (v == -1 && PyErr_Occurred())
                || v < INT_MIN || v > INT_MAX) {
            PyErr_Clear();
            return false;
        }
        out = static_cast<int>(v);
        return true;
    };
    if (PyLong_CheckExact(obj)) {
        if (!parse_exact_int(obj, a)) return false;
        b = a;
        return true;
    }
    if (PyTuple_CheckExact(obj) && PyTuple_GET_SIZE(obj) == 2) {
        return parse_exact_int(PyTuple_GET_ITEM(obj, 0), a)
            && parse_exact_int(PyTuple_GET_ITEM(obj, 1), b);
    }
    if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) == 2) {
        return parse_exact_int(PyList_GET_ITEM(obj, 0), a)
            && parse_exact_int(PyList_GET_ITEM(obj, 1), b);
    }
    return false;
}

} // namespace

void configure_conv_transpose2d_fast(PyObject* state) {
    if (!state || state == Py_None || !PyTuple_CheckExact(state) || PyTuple_GET_SIZE(state) != 20) {
        assign_ref(ct2d_state, nullptr);
        ct2d_forward_fn = nullptr;
    } else {
        assign_ref(ct2d_state, state);
        ct2d_forward_fn = PyTuple_GET_ITEM(state, 0);
    }
    ct2d_sole_gen = -1;
    ct2d_sole_ok = false;
}

PyObject* conv_transpose2d_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if (!ct2d_state || !ct2d_forward_fn
            || !dict || !runtime_flag_no_grad() || amp_reg
            || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda)
        return nullptr;
    static PyObject* k_conv_name = PyUnicode_InternFromString("_torch_conv_name");
    static PyObject* k_conv_ns = PyUnicode_InternFromString("_torch_conv_namespace");
    static PyObject* k_ct2d = PyUnicode_InternFromString("conv_transpose2d");
    static PyObject* k_tf_ovr = PyUnicode_InternFromString("_torch_function_override");
    static PyObject* k_with_batch = PyUnicode_InternFromString("_with_batch");
    static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
    static PyObject* k_td = PyUnicode_InternFromString("__torch_dispatch__");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_owner = PyUnicode_InternFromString("_NATIVE_TRY_DISPATCH_OWNER");
    static PyObject* k_ns = PyUnicode_InternFromString("_NATIVE_SELECT");
    static PyObject* k_nsfn = PyUnicode_InternFromString("_NATIVE_SELECT_FN");
    static PyObject* k_gen = PyUnicode_InternFromString("generation");
    static PyObject* k_cudnn = PyUnicode_InternFromString("cudnn");
    static PyObject* k_eager_ct2d = PyUnicode_InternFromString("cudnn_eager_conv_transpose2d");
    static PyObject* k_stride = PyUnicode_InternFromString("stride");
    static PyObject* k_padding = PyUnicode_InternFromString("padding");
    static PyObject* k_out_padding = PyUnicode_InternFromString("output_padding");
    static PyObject* k_dilation = PyUnicode_InternFromString("dilation");
    static PyObject* k_groups = PyUnicode_InternFromString("groups");
    static PyObject* k_group = PyUnicode_InternFromString("group");

    Py_INCREF(dict);
    PyObjHolder dict_hold(dict);
    if (!conv_transpose2d_attrs_canonical(module))
        return nullptr;
    if (PyDict_GetItem(dict, k_conv_name) || PyDict_GetItem(dict, k_conv_ns))
        return nullptr;
    PyTypeObject* mtype = Py_TYPE(module);
    PyObject* cname = _PyType_Lookup(mtype, k_conv_name);
    if (!cname || !PyUnicode_CheckExact(cname)
            || PyUnicode_CompareWithASCIIString(cname, "conv_transpose2d") != 0)
        return nullptr;

    PyObject* conv_ct2d_fn = PyTuple_GET_ITEM(ct2d_state, 1);
    PyObject* orig_jt_ct2d = PyTuple_GET_ITEM(ct2d_state, 2);
    PyObject* nn_func_mod = PyTuple_GET_ITEM(ct2d_state, 3);
    PyObject* jt_nn_mod = PyTuple_GET_ITEM(ct2d_state, 4);
    PyObject* tensor_type = PyTuple_GET_ITEM(ct2d_state, 5);
    PyObject* param_type = PyTuple_GET_ITEM(ct2d_state, 6);
    PyObject* orig_t_tf = PyTuple_GET_ITEM(ct2d_state, 7);
    PyObject* orig_p_tf = PyTuple_GET_ITEM(ct2d_state, 8);
    PyObject* cuda_api_mod = PyTuple_GET_ITEM(ct2d_state, 9);
    PyObject* orig_ovr = PyTuple_GET_ITEM(ct2d_state, 10);
    PyObject* conv_mod = PyTuple_GET_ITEM(ct2d_state, 11);
    PyObject* orig_wb = PyTuple_GET_ITEM(ct2d_state, 12);
    PyObject* disp_mod = PyTuple_GET_ITEM(ct2d_state, 13);
    PyObject* orig_sel = PyTuple_GET_ITEM(ct2d_state, 14);
    PyObject* orig_dc = PyTuple_GET_ITEM(ct2d_state, 15);
    PyObject* orig_bof = PyTuple_GET_ITEM(ct2d_state, 16);
    PyObject* get_lib_fn = PyTuple_GET_ITEM(ct2d_state, 17);
    PyObject* ct_mod = PyTuple_GET_ITEM(ct2d_state, 18);
    PyObject* sole_stock_fn = PyTuple_GET_ITEM(ct2d_state, 19);

    if (_PyType_Lookup(mtype, k_conv_ns) != nn_func_mod)
        return nullptr;

    PyObject* d_cuda_api = PyModule_GetDict(cuda_api_mod);
    PyObject* d_conv = PyDict_CheckExact(conv_mod) ? conv_mod : PyModule_GetDict(conv_mod);
    PyObject* d_nn_func = PyModule_GetDict(nn_func_mod);
    PyObject* d_jt_nn = PyModule_GetDict(jt_nn_mod);
    PyObject* d_disp = PyModule_GetDict(disp_mod);
    PyObject* d_ct = PyModule_GetDict(ct_mod);
    if (!d_cuda_api || !d_conv || !d_nn_func || !d_jt_nn || !d_disp || !d_ct)
        return nullptr;
    auto check_dispatch_env = [&]() -> bool {
        if (PyDict_GetItem(d_cuda_api, k_tf_ovr) != orig_ovr
                || PyDict_GetItem(d_conv, k_with_batch) != orig_wb
                || PyDict_GetItem(d_nn_func, k_ct2d) != conv_ct2d_fn
                || PyDict_GetItem(d_jt_nn, k_ct2d) != orig_jt_ct2d)
            return false;
        if (PyDict_GetItem(d_ct, k_sel) != orig_sel
                || PyDict_GetItem(d_disp, k_sel) != orig_sel
                || PyDict_GetItem(d_ct, k_dc) != orig_dc
                || PyDict_GetItem(d_disp, k_dc) != orig_dc
                || PyDict_GetItem(d_disp, k_try) != PyDict_GetItem(d_disp, k_owner))
            return false;
        PyObject* ns_val = PyDict_GetItem(d_disp, k_ns);
        if (ns_val == Py_False || (ns_val && ns_val != Py_None && ns_val != PyDict_GetItem(d_disp, k_nsfn)))
            return false;
        PyObject** dc_dp = _PyObject_GetDictPtr(orig_dc);
        if (!dc_dp || !*dc_dp || PyDict_GetItem(*dc_dp, k_bof) != orig_bof)
            return false;
        auto* t_tp = reinterpret_cast<PyTypeObject*>(tensor_type);
        auto* p_tp = reinterpret_cast<PyTypeObject*>(param_type);
        if (!t_tp->tp_dict || !p_tp->tp_dict) return false;
        if (PyDict_GetItem(t_tp->tp_dict, k_tf) != orig_t_tf
                || PyDict_GetItem(p_tp->tp_dict, k_tf) != orig_p_tf)
            return false;
        PyObject* t_td = _PyType_Lookup(t_tp, k_td);
        PyObject* p_td = _PyType_Lookup(p_tp, k_td);
        if ((t_td && t_td != Py_None) || (p_td && p_td != Py_None))
            return false;
        return true;
    };
    if (!check_dispatch_env()) return nullptr;

    PyObject* weight_raw = PyDict_GetItem(dict, name_weight());
    PyObject* bias_raw = PyDict_GetItem(dict, name_bias());
    if (!weight_raw || bias_raw != Py_None) return nullptr;
    Py_INCREF(weight_raw);
    PyObjHolder weight_hold(weight_raw);
    PyObject* weight = weight_hold.obj;

    PyObject* xt = reinterpret_cast<PyObject*>(Py_TYPE(x));
    PyObject* wt = reinterpret_cast<PyObject*>(Py_TYPE(weight));
    if ((xt != tensor_type && xt != param_type)
            || (wt != tensor_type && wt != param_type))
        return nullptr;
    if (!GET_INITED_FLAG(VarHolder, 1, x) || !GET_INITED_FLAG(VarHolder, 1, weight))
        return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight))
        return nullptr;

    auto read_geometry = [&](int& sh_, int& sw_, int& ph_, int& pw_,
                             int& oph_, int& opw_, int& dh_, int& dw_) -> bool {
        PyObject* groups = PyDict_GetItem(dict, k_groups);
        if (!groups) groups = PyDict_GetItem(dict, k_group);
        if (!groups || PyBool_Check(groups) || !PyLong_CheckExact(groups) || PyLong_AsLong(groups) != 1)
            return false;
        PyObject* stride = PyDict_GetItem(dict, k_stride);
        PyObject* padding = PyDict_GetItem(dict, k_padding);
        PyObject* out_padding = PyDict_GetItem(dict, k_out_padding);
        PyObject* dilation = PyDict_GetItem(dict, k_dilation);
        if (!stride || !padding || !out_padding || !dilation
                || !exact_pair_of_ints(stride, sh_, sw_)
                || !exact_pair_of_ints(padding, ph_, pw_)
                || !exact_pair_of_ints(out_padding, oph_, opw_)
                || !exact_pair_of_ints(dilation, dh_, dw_)) {
            PyErr_Clear();
            return false;
        }
        return !(sh_ <= 0 || sw_ <= 0 || ph_ < 0 || pw_ < 0 || oph_ < 0 || opw_ < 0
                 || dh_ <= 0 || dw_ <= 0 || oph_ >= sh_ || opw_ >= sw_);
    };

    int sh = 0, sw = 0, ph = 0, pw = 0, oph = 0, opw = 0, dh = 0, dw = 0;
    if (!read_geometry(sh, sw, ph, pw, oph, opw, dh, dw))
        return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    Var* wv = GET_RAW_PTR(VarHolder, weight)->var;
    if (!xv || !wv || !xv->is_finished() || !wv->is_finished()
            || !xv->placement.explicit_backend || xv->placement.device.backend != BackendId::Cuda
            || !wv->placement.explicit_backend || wv->placement.device.backend != BackendId::Cuda)
        return nullptr;

    auto read_gen = [&](long long& out_gen) -> bool {
        PyObject* gen_obj = PyDict_GetItem(d_disp, k_gen);
        if (!gen_obj || !PyLong_CheckExact(gen_obj)) return false;
        int overflow = 0;
        long long g = PyLong_AsLongLongAndOverflow(gen_obj, &overflow);
        if (overflow != 0 || (g == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
        out_gen = g;
        return true;
    };

    long long gen = -1;
    if (!read_gen(gen)) return nullptr;
    if (ct2d_sole_gen != gen) {
        bool ok = false;
        {
            GraphLockSuspend python_call;
            PyObject* res = PyObject_Vectorcall(sole_stock_fn, nullptr, 0, nullptr);
            if (!res) {
                PyErr_Clear();
                return nullptr;
            }
            ok = (res == Py_True);
            Py_DECREF(res);
        }
        long long gen_after = -1;
        if (!read_gen(gen_after) || gen_after != gen)
            return nullptr;
        ct2d_sole_gen = gen;
        ct2d_sole_ok = ok;
    }
    if (!ct2d_sole_ok) return nullptr;

    PyObjHolder sh_o(PyLong_FromLong(sh)), sw_o(PyLong_FromLong(sw));
    PyObjHolder ph_o(PyLong_FromLong(ph)), pw_o(PyLong_FromLong(pw));
    PyObjHolder oph_o(PyLong_FromLong(oph)), opw_o(PyLong_FromLong(opw));
    PyObjHolder dh_o(PyLong_FromLong(dh)), dw_o(PyLong_FromLong(dw));
    PyObjHolder g_o(PyLong_FromLong(1));
    if (!sh_o.obj || !sw_o.obj || !ph_o.obj || !pw_o.obj
            || !oph_o.obj || !opw_o.obj || !dh_o.obj || !dw_o.obj || !g_o.obj) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* out = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* lib_arg[1] = {k_cudnn};
        PyObject* cudnn_lib_raw = PyObject_Vectorcall(get_lib_fn, lib_arg, 1, nullptr);
        if (!cudnn_lib_raw) return nullptr;
        PyObjHolder cudnn_lib(cudnn_lib_raw);
        if (cudnn_lib.obj == Py_None) return nullptr;
        PyObject* eager_fn_raw = PyObject_GetAttr(cudnn_lib.obj, k_eager_ct2d);
        if (!eager_fn_raw) {
            PyErr_Clear();
            return nullptr;
        }
        PyObjHolder eager_fn(eager_fn_raw);

        PyObject** live_dp = _PyObject_GetDictPtr(module);
        PyObject* live_dict = live_dp ? *live_dp : nullptr;
        long long gen_now = -1;
        int sh2 = 0, sw2 = 0, ph2 = 0, pw2 = 0, oph2 = 0, opw2 = 0, dh2 = 0, dw2 = 0;
        if (!live_dict || live_dict != dict
                || !check_dispatch_env()
                || !read_gen(gen_now) || gen_now != gen
                || PyDict_GetItem(live_dict, name_weight()) != weight
                || PyDict_GetItem(live_dict, name_bias()) != Py_None
                || !read_geometry(sh2, sw2, ph2, pw2, oph2, opw2, dh2, dw2)
                || sh2 != sh || sw2 != sw || ph2 != ph || pw2 != pw
                || oph2 != oph || opw2 != opw || dh2 != dh || dw2 != dw
                || has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)) {
            return nullptr;
        }
        Var* xv2 = GET_RAW_PTR(VarHolder, x)->var;
        Var* wv2 = GET_RAW_PTR(VarHolder, weight)->var;
        if (!xv2 || !wv2 || !xv2->is_finished() || !wv2->is_finished()
                || !xv2->placement.explicit_backend || xv2->placement.device.backend != BackendId::Cuda
                || !wv2->placement.explicit_backend || wv2->placement.device.backend != BackendId::Cuda) {
            return nullptr;
        }

        PyObject* call_args[12] = {
            x, weight, Py_None,
            sh_o.obj, sw_o.obj, ph_o.obj, pw_o.obj,
            oph_o.obj, opw_o.obj, dh_o.obj, dw_o.obj, g_o.obj
        };
        out = PyObject_Vectorcall(eager_fn.obj, call_args, 12, nullptr);
    }
    if (!out) return nullptr;
    if (out == Py_None) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
