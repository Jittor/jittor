// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA GELU/SiLU activation, GatedMLP, Fused GELU module, and GRN fast-dispatch.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/backend_dispatch.h"
#include "runtime/async_exec.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/graph_capture.h"
#include <cstring>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* nn_namespace = nullptr;
PyObject* residual_offers = nullptr;
PyObject* silu_function = nullptr;
PyObject* fuse_activation_key = nullptr;
PyObject* gelu_function_cached = nullptr;

uint64_t silu_empty_epoch = 0;
bool silu_fast_cuda_ok = false;
uint64_t hardswish_empty_epoch = 0;
bool hardswish_fast_cuda_ok = false;
uint64_t hardsigmoid_empty_epoch = 0;
bool hardsigmoid_fast_cuda_ok = false;
uint64_t gelu_check_epoch = 0;
bool gelu_inf_fast_ok = false;
bool gelu_epilogue_override_ok = false;
bool gelu_no_override_ok = false;

PyObject* gated_mlp_verify_fn = nullptr;
PyObject* gated_mlp_cuda_fn = nullptr;
PyObject* gated_mlp_record_fn = nullptr;
bool gated_mlp_lookup_tried = false;

auto make_fast_silu = op_constructor<VarPtr, Var*>("fast_silu");
auto make_fast_unary_ext =
    op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");

bool has_gelu_input_boundary(Var* v) {
    static const int reshape_id = get_op_id("reshape");
    static const int clone_id = get_op_id("clone");
    while (v && !v->is_finished() && !v->flag(VarFlags::_stop_fuse)) {
        Op* op = v->input();
        if (!op || !((reshape_id >= 0 && op->is_op(reshape_id))
                     || (clone_id >= 0 && op->is_op(clone_id)))
                || op->_inputs.empty())
            break;
        v = op->input(0);
    }
    if (!v) return false;
    if (v->is_finished() || v->flag(VarFlags::_stop_fuse)) return true;
    Op* op = v->input();
    if (!op) return true;
    static const int code_id = op_ids::code();
    static const int mm_id = get_op_id("cublas_matmul");
    static const int bmm_id = get_op_id("cublas_batched_matmul");
    static const int amm_id = get_op_id("cublas_acc_matmul");
    return op->is_op(code_id) || (mm_id >= 0 && op->is_op(mm_id))
        || (bmm_id >= 0 && op->is_op(bmm_id)) || (amm_id >= 0 && op->is_op(amm_id));
}

void refresh_gelu_override_cache() {
    uint64_t cur = kernel_registry_epoch();
    if (gelu_check_epoch == cur) return;
    gelu_check_epoch = cur;
    PyObjHolder tr_impl;
    tr_impl.obj = lookup_module_attr_wrapped(
        "jittor.backends.cuda.kernels.nn.gelu_training_cuda", "_gelu_training_cuda");
    bool train_ok = kernel_cuda_has_no_candidates("nn.gelu.training")
        || (tr_impl.obj && kernel_cuda_sole_candidate("nn.gelu.training", tr_impl.obj));
    gelu_no_override_ok = train_ok && kernel_cuda_has_no_candidates("nn.gelu");
    PyObjHolder inf_impl;
    inf_impl.obj = lookup_module_attr_wrapped(
        "jittor.backends.cuda.kernels.nn.gelu_training_cuda", "_gelu_inference_cuda");
    bool inf_sole = train_ok && inf_impl.obj
        && kernel_cuda_sole_candidate("nn.gelu.inference", inf_impl.obj);
    gelu_inf_fast_ok = inf_sole;
    gelu_epilogue_override_ok = gelu_no_override_ok
        && (kernel_cuda_has_no_candidates("nn.gelu.inference") || inf_sole);
}

bool ensure_gated_mlp_helpers() {
    if (gated_mlp_lookup_tried) return gated_mlp_verify_fn && gated_mlp_cuda_fn;
    gated_mlp_lookup_tried = true;
    PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.cublas.lt_linear_cuda"));
    if (!mod.obj) { PyErr_Clear(); return false; }
    PyObject* verify = PyObject_GetAttrString(mod.obj, "is_standard_gated_mlp_class");
    PyObject* kernel = PyObject_GetAttrString(mod.obj, "lt_gated_mlp_cuda");
    PyObject* record = PyObject_GetAttrString(mod.obj, "record_gated_mlp_discovery");
    if (!verify || !kernel) {
        Py_XDECREF(verify);
        Py_XDECREF(kernel);
        Py_XDECREF(record);
        PyErr_Clear();
        return false;
    }
    if (!record) PyErr_Clear();
    gated_mlp_verify_fn = verify;
    gated_mlp_cuda_fn = kernel;
    gated_mlp_record_fn = record;
    return true;
}

PyObject* plain_biasless_linear_weight(PyObject* mod) {
    if (!mod || !module_call_is_plain_linear_type(mod)) return nullptr;
    PyObject** dptr = _PyObject_GetDictPtr(mod);
    PyObject* d = dptr ? *dptr : nullptr;
    if (!d || module_call_dict_has_hooks_or_fsdp(d)) return nullptr;
    if (PyDict_GetItem(d, name_forward()) || PyDict_GetItem(d, name_execute())) return nullptr;
    PyObject* bias = PyDict_GetItem(d, name_bias());
    if (bias && bias != Py_None) return nullptr;
    PyObject* w = PyDict_GetItem(d, name_weight());
    return (w && is_var(w)) ? w : nullptr;
}

const char* recognize_gated_mlp_act(PyObject* act_obj) {
    if (!act_obj) return nullptr;
    if (act_obj == silu_function) return "silu";
    PyTypeObject* atype = Py_TYPE(act_obj);
    PyObject** adptr = _PyObject_GetDictPtr(act_obj);
    PyObject* adict = adptr ? *adptr : nullptr;
    if (adict && module_call_dict_has_hooks_or_fsdp(adict)) return nullptr;
    if (adict && PyDict_GetItem(adict, name_forward())) return nullptr;
    const char* tname = atype->tp_name;
    if (!tname) return nullptr;
    const char* dot = std::strrchr(tname, '.');
    const char* short_name = dot ? dot + 1 : tname;
    if (std::strcmp(short_name, "SiLU") == 0 || std::strcmp(short_name, "SiLUActivation") == 0)
        return "silu";
    if (std::strcmp(short_name, "GELUTanh") == 0
            || std::strcmp(short_name, "PytorchGELUTanh") == 0
            || std::strcmp(short_name, "NewGELUActivation") == 0)
        return "gelu_tanh";
    if (std::strcmp(short_name, "GELU") == 0 && adict) {
        static PyObject* k_kw = nullptr;
        static PyObject* k_approx = nullptr;
        PyObject* kw = PyDict_GetItem(adict, interned(k_kw, "kw"));
        PyObject* approx = (kw && PyDict_Check(kw))
            ? PyDict_GetItem(kw, interned(k_approx, "approximate"))
            : PyDict_GetItem(adict, interned(k_approx, "approximate"));
        if (approx && PyUnicode_Check(approx) && PyUnicode_CompareWithASCIIString(approx, "tanh") == 0)
            return "gelu_tanh";
    }
    return nullptr;
}

} // namespace

void bind_mlp_act_dispatch(PyObject* dispatch_parts) {
    bind_part(dispatch_parts, nn_namespace, "nn_namespace");
    bind_part(dispatch_parts, residual_offers, "residual_offers");
    bind_part(dispatch_parts, silu_function, "silu_function");
    Py_XDECREF(gated_mlp_verify_fn);
    Py_XDECREF(gated_mlp_cuda_fn);
    Py_XDECREF(gated_mlp_record_fn);
    gated_mlp_verify_fn = nullptr;
    gated_mlp_cuda_fn = nullptr;
    gated_mlp_record_fn = nullptr;
    gated_mlp_lookup_tried = false;
    silu_empty_epoch = 0;
    hardswish_empty_epoch = 0;
    hardsigmoid_empty_epoch = 0;
    gelu_check_epoch = 0;
    Py_XDECREF(gelu_function_cached);
    gelu_function_cached = nullptr;
}

bool gelu_cuda_epilogue_override_ok() {
    refresh_gelu_override_cache();
    return gelu_epilogue_override_ok;
}

PyObject* build_gelu_activation(PyObject* name, PyObject* kw, PyObject* x) {
    if (!nn_namespace || !residual_offers || !kw) return nullptr;
    static PyObject* approx_key = nullptr;
    static PyObject* gelu_tanh_str = nullptr;
    if (!gelu_function_cached) {
        PyObject* modules = PyImport_GetModuleDict();
        PyObject* act_mod = modules
            ? PyDict_GetItemString(modules, "jittor.nn.functional.activation") : nullptr;
        if (act_mod) {
            PyObject* fn = PyObject_GetAttrString(act_mod, "gelu");
            if (fn) gelu_function_cached = fn;
            else PyErr_Clear();
        }
    }
    if (!gelu_function_cached) return nullptr;
    bool is_tanh = false;
    Py_ssize_t nkw = PyDict_GET_SIZE(kw);
    if (nkw == 1) {
        PyObject* approx = PyDict_GetItem(kw, interned(approx_key, "approximate"));
        if (!approx || !PyUnicode_Check(approx)) return nullptr;
        if (PyUnicode_CompareWithASCIIString(approx, "tanh") == 0) is_tanh = true;
        else if (PyUnicode_CompareWithASCIIString(approx, "none") != 0) return nullptr;
    } else if (nkw != 0) {
        return nullptr;
    }
    PyObject* current = PyObject_GetAttr(nn_namespace, name);
    Py_XDECREF(current);
    if (current != gelu_function_cached) { PyErr_Clear(); return nullptr; }
    if (PyDict_GET_SIZE(residual_offers)) return nullptr;
    if (!runtime_flag_no_grad() || amp_reg || keep_graph == 1
            || accelerator_backend_id() != BackendId::Cuda)
        return nullptr;
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    if (!var_on_cuda_or_ambient(v)) return nullptr;
    if (is_tanh) {
        if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
        PyObject** xdict = _PyObject_GetDictPtr(x);
        PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
        if (entry) {
            if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
                    || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
                return nullptr;
            long long id = PyLong_AsLongLong(PyTuple_GET_ITEM(entry, 0));
            if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
            if (id == (long long)v->id && !v->is_finished()) {
                PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
                Py_INCREF(build.obj);
                PyObject* fused = PyObject_CallOneArg(
                    build.obj, interned(gelu_tanh_str, "gelu_tanh"));
                if (!fused || fused != Py_None) return fused;
                Py_DECREF(fused);
            }
        }
        if (!keep_graph && !v->is_finished()) {
            PyObject* epilogue = try_build_lt_linear_epilogue_consumer(
                x, "gelu_tanh", static_cast<int>(FastUnaryOp::GeluTanh), nullptr);
            if (epilogue || PyErr_Occurred()) return epilogue;
        }
    }
    if (keep_graph) return nullptr;
    refresh_gelu_override_cache();
    if (gelu_inf_fast_ok && v->is_contiguous()
            && v->num >= 1024 && has_gelu_input_boundary(v)) {
        PyObject* out = cuda_inference_gelu(x, is_tanh);
        if (!out) return nullptr;
        if (out != Py_None) return out;
        Py_DECREF(out);
    }
    if (!is_tanh && gelu_no_override_ok && !gelu_inf_fast_ok) {
        PyObject* out = fast_gelu(x);
        if (!out) return nullptr;
        if (out != Py_None) return out;
        Py_DECREF(out);
    }
    return nullptr;
}

PyObject* try_fast_silu(PyObject* x) {
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    if (accelerator_backend_id() == BackendId::Cuda
            && !amp_reg && !state_capture_active()
            && var_on_cuda_or_ambient(v) && is_fast_norm_dtype(v->dtype())
            && has_op("fast_silu")) {
        uint64_t cur = kernel_registry_epoch();
        if (silu_empty_epoch != cur) {
            silu_empty_epoch = cur;
            PyObjHolder silu_impl;
            silu_impl.obj = lookup_module_attr_wrapped(
                "jittor.backends.cuda.kernels.nn.silu_cuda", "_silu_no_grad_cuda");
            silu_fast_cuda_ok = kernel_cuda_has_no_candidates("nn.silu")
                || (silu_impl.obj && kernel_cuda_sole_candidate("nn.silu", silu_impl.obj));
        }
        if (silu_fast_cuda_ok) {
            GraphEntryScope graph_entry{true};
            if ((runtime_flag_no_grad() || v->is_stop_grad())
                    && v->num > 0 && v->is_contiguous()
                    && !can_fuse_lazy_unary_input(v, silu_decomposed_ops(v->dtype()))) {
                return wrap_like_input(x, make_fast_silu(v));
            }
        }
    }
    return nullptr;
}

PyObject* try_fast_hard_act(PyObject* x, bool swish) {
    auto* xh = GET_RAW_PTR(VarHolder, x);
    Var* v = xh->var;
    if (accelerator_backend_id() == BackendId::Cuda
            && !amp_reg && !state_capture_active()
            && var_on_cuda_or_ambient(v) && is_fast_norm_dtype(v->dtype())
            && !v->has_dynamic_shape() && has_op("fast_unary_ext")) {
        uint64_t cur = kernel_registry_epoch();
        uint64_t& cached_epoch = swish ? hardswish_empty_epoch : hardsigmoid_empty_epoch;
        bool& cached_ok = swish ? hardswish_fast_cuda_ok : hardsigmoid_fast_cuda_ok;
        if (cached_epoch != cur) {
            cached_epoch = cur;
            cached_ok = kernel_cuda_has_no_candidates(
                swish ? "nn.hardswish" : "nn.hardsigmoid");
        }
        if (cached_ok) {
            GraphEntryScope graph_entry{true};
            const int op_code = static_cast<int>(
                swish ? FastUnaryOp::Hardswish : FastUnaryOp::Hardsigmoid);
            if (v->num > 0 && v->is_contiguous()) {
                const int budget = nvrtc_fusible_unary_ext_budget(op_code, v->dtype(), 0);
                if (budget <= 0 || !can_fuse_lazy_unary_input(v, budget)) {
                    return wrap_like_input(
                        x, make_fast_unary_ext(xh->grad_input(), op_code, 0.0, 0.0, 0));
                }
            }
        }
    }
    return nullptr;
}

PyObject* gated_mlp_inference(PyObject* module, PyObject* dict, PyObject* x, uint8_t* kind_cache) {
    if (!dict || !kind_cache || !runtime_flag_no_grad() || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (*kind_cache == 1) return nullptr;
    static PyObject* k_gate = nullptr;
    static PyObject* k_up = nullptr;
    static PyObject* k_down = nullptr;
    static PyObject* k_act = nullptr;
    PyObject* gate_mod = PyDict_GetItem(dict, interned(k_gate, "gate_proj"));
    PyObject* up_mod = PyDict_GetItem(dict, interned(k_up, "up_proj"));
    PyObject* down_mod = PyDict_GetItem(dict, interned(k_down, "down_proj"));
    PyObject* act_obj = PyDict_GetItem(dict, interned(k_act, "act_fn"));
    if (!gate_mod || !up_mod || !down_mod || !act_obj) return nullptr;
    if (!ensure_gated_mlp_helpers()) return nullptr;
    if (*kind_cache == 0) {
        PyObject* res = nullptr;
        {
            GraphLockSuspend python_call;
            res = PyObject_CallOneArg(gated_mlp_verify_fn, (PyObject*)Py_TYPE(module));
        }
        if (!res) { PyErr_Clear(); *kind_cache = 1; return nullptr; }
        bool ok = (res == Py_True);
        Py_DECREF(res);
        *kind_cache = ok ? 2 : 1;
        if (!ok) return nullptr;
    }
    const char* act_name = recognize_gated_mlp_act(act_obj);
    if (!act_name) return nullptr;
    PyObject* w_gate = plain_biasless_linear_weight(gate_mod);
    PyObject* w_up = plain_biasless_linear_weight(up_mod);
    PyObject* w_down = plain_biasless_linear_weight(down_mod);
    if (!w_gate || !w_up || !w_down) return nullptr;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->dtype() != ns_bfloat16 && xv->dtype() != ns_float16) return nullptr;
    static PyObject* k_silu_str = nullptr;
    static PyObject* k_gelu_tanh_str = nullptr;
    PyObject* act_py = (act_name[0] == 's')
        ? interned(k_silu_str, "silu")
        : interned(k_gelu_tanh_str, "gelu_tanh");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    PyObject* out = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[5] = {x, w_gate, w_up, w_down, act_py};
        out = PyObject_Vectorcall(gated_mlp_cuda_fn, call_vals, 5, nullptr);
    }
    if (!out) return nullptr;
    if (out == Py_None) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

void maybe_record_gated_mlp_discovery(PyObject* module, PyObject* x, uint8_t* kind_cache) {
    if (!kind_cache || !module_call_in_parallel_linear_scope()
            || !runtime_flag_no_grad() || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return;
    if (*kind_cache == 1) return;
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (!dict || module_call_dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward())) return;
    static PyObject* k_gate = nullptr;
    static PyObject* k_up = nullptr;
    static PyObject* k_down = nullptr;
    static PyObject* k_act = nullptr;
    PyObject* gate_mod = PyDict_GetItem(dict, interned(k_gate, "gate_proj"));
    PyObject* up_mod = PyDict_GetItem(dict, interned(k_up, "up_proj"));
    PyObject* down_mod = PyDict_GetItem(dict, interned(k_down, "down_proj"));
    PyObject* act_obj = PyDict_GetItem(dict, interned(k_act, "act_fn"));
    if (!gate_mod || !up_mod || !down_mod || !act_obj) return;
    if (!ensure_gated_mlp_helpers() || !gated_mlp_record_fn) return;
    if (*kind_cache == 0) {
        PyObject* res = nullptr;
        {
            GraphLockSuspend python_call;
            res = PyObject_CallOneArg(gated_mlp_verify_fn, (PyObject*)Py_TYPE(module));
        }
        if (!res) { PyErr_Clear(); *kind_cache = 1; return; }
        bool ok = (res == Py_True);
        Py_DECREF(res);
        *kind_cache = ok ? 2 : 1;
        if (!ok) return;
    }
    if (!recognize_gated_mlp_act(act_obj)) return;
    PyObject* w_gate = plain_biasless_linear_weight(gate_mod);
    PyObject* w_up = plain_biasless_linear_weight(up_mod);
    PyObject* w_down = plain_biasless_linear_weight(down_mod);
    if (!w_gate || !w_up || !w_down) return;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->dtype() != ns_bfloat16 && xv->dtype() != ns_float16) return;
    PyObject* rec = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[4] = {x, w_gate, w_up, w_down};
        rec = PyObject_Vectorcall(gated_mlp_record_fn, call_vals, 4, nullptr);
    }
    if (!rec) PyErr_Clear();
    else Py_DECREF(rec);
}

PyObject* fused_gelu_module_inference(PyObject* module, PyObject* dict, PyObject* x, uint8_t* kind_cache) {
    if (!kind_cache || amp_reg || keep_graph == 1 || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (*kind_cache == 1) return nullptr;
    if (*kind_cache == 0) {
        PyTypeObject* type = Py_TYPE(module);
        const char* tname = type->tp_name;
        uint8_t kind = 1;
        if (tname) {
            const char* dot = std::strrchr(tname, '.');
            const char* sname = dot ? dot + 1 : tname;
            PyObject* mod_name = PyObject_GetAttrString((PyObject*)type, "__module__");
            bool is_hf_act = mod_name && PyUnicode_Check(mod_name)
                && std::strstr(PyUnicode_AsUTF8(mod_name), "transformers.activations") != nullptr;
            Py_XDECREF(mod_name);
            PyErr_Clear();
            if (is_hf_act
                    && (std::strcmp(sname, "NewGELUActivation") == 0
                        || std::strcmp(sname, "PytorchGELUTanh") == 0
                        || std::strcmp(sname, "FastGELUActivation") == 0)) {
                kind = 2;
            }
        }
        *kind_cache = kind;
        if (kind == 1) return nullptr;
    }
    if (!dict || module_call_dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward()))
        return nullptr;
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    if (!runtime_flag_no_grad()) {
        if (v->num <= 0 || !v->is_contiguous() || !var_on_cuda_or_ambient(v)) return nullptr;
        NanoString dt = v->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return nullptr;
        if (!gelu_function_cached) {
            PyObject* modules = PyImport_GetModuleDict();
            PyObject* act_mod = modules
                ? PyDict_GetItemString(modules, "jittor.nn.functional.activation") : nullptr;
            if (act_mod) {
                PyObject* fn = PyObject_GetAttrString(act_mod, "gelu");
                if (fn) gelu_function_cached = fn;
                else PyErr_Clear();
            }
        }
        if (!gelu_function_cached) return nullptr;
        static PyObject* k_tanh_str = nullptr;
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        PyObject* out = nullptr;
        {
            GraphLockSuspend python_call;
            PyObject* call_vals[2] = {x, interned(k_tanh_str, "tanh")};
            out = PyObject_Vectorcall(gelu_function_cached, call_vals, 2, nullptr);
        }
        return out;
    }
    if (!residual_offers || PyDict_GET_SIZE(residual_offers))
        return nullptr;
    if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
    PyObject** xdict = _PyObject_GetDictPtr(x);
    PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
    if (!entry) return nullptr;
    if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
            || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
        return nullptr;
    long long id = PyLong_AsLongLong(PyTuple_GET_ITEM(entry, 0));
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (id != (long long)v->id || v->is_finished()) return nullptr;
    static PyObject* k_gelu_tanh_str = nullptr;
    PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
    Py_INCREF(build.obj);
    PyObject* fused = nullptr;
    {
        GraphLockSuspend python_call;
        fused = PyObject_CallOneArg(build.obj, interned(k_gelu_tanh_str, "gelu_tanh"));
    }
    if (!fused || fused != Py_None) return fused;
    Py_DECREF(fused);
    return nullptr;
}

PyObject* grn_module_inference(PyObject* module, PyObject* dict, PyObject* x, uint8_t* kind_cache) {
    if (!kind_cache || !runtime_flag_no_grad() || amp_reg || keep_graph == 1 || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (*kind_cache == 1) return nullptr;
    if (*kind_cache == 0) {
        PyTypeObject* type = Py_TYPE(module);
        const char* tname = type->tp_name;
        uint8_t kind = 1;
        if (tname) {
            const char* dot = std::strrchr(tname, '.');
            const char* sname = dot ? dot + 1 : tname;
            if (std::strcmp(sname, "GlobalResponseNorm") == 0) {
                PyObject* mod_name = PyObject_GetAttrString((PyObject*)type, "__module__");
                bool is_timm_grn = mod_name && PyUnicode_Check(mod_name)
                    && std::strstr(PyUnicode_AsUTF8(mod_name), "timm.layers.grn") != nullptr;
                Py_XDECREF(mod_name);
                PyErr_Clear();
                if (is_timm_grn) kind = 2;
            }
        }
        *kind_cache = kind;
        if (kind == 1) return nullptr;
    }
    if (!dict || module_call_dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward()))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* eps_obj = PyDict_GetItemString(dict, "eps");
    PyObject* sdim = PyDict_GetItemString(dict, "spatial_dim");
    PyObject* cdim = PyDict_GetItemString(dict, "channel_dim");
    if (!weight || !bias || !is_var(weight) || !is_var(bias) || !eps_obj
            || !(PyFloat_Check(eps_obj) || PyLong_Check(eps_obj)))
        return nullptr;
    if (!sdim || !PyTuple_Check(sdim) || PyTuple_GET_SIZE(sdim) != 2
            || !PyLong_Check(PyTuple_GET_ITEM(sdim, 0)) || !PyLong_Check(PyTuple_GET_ITEM(sdim, 1))
            || PyLong_AsLong(PyTuple_GET_ITEM(sdim, 0)) != 1
            || PyLong_AsLong(PyTuple_GET_ITEM(sdim, 1)) != 2)
        return nullptr;
    if (!cdim || !PyLong_Check(cdim)) return nullptr;
    long cdim_val = PyLong_AsLong(cdim);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (cdim_val != -1 && cdim_val != 3) return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->shape.size() != 4 || !xv->is_contiguous()) return nullptr;
    NanoString dt = xv->dtype();
    if (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32) return nullptr;

    static PyObject* grn_nhwc_fn = nullptr;
    static bool grn_import_tried = false;
    if (!grn_import_tried) {
        grn_import_tried = true;
        GraphLockSuspend python_call;
        PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.math.vector_norm_cuda"));
        if (mod.obj) {
            grn_nhwc_fn = PyObject_GetAttrString(mod.obj, "grn_nhwc_cuda");
        }
        if (!grn_nhwc_fn) PyErr_Clear();
    }
    if (!grn_nhwc_fn) return nullptr;

    PyTensorFrontendScope scope(x, nullptr, 0, false);
    PyObject* out = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[4] = {x, weight, bias, eps_obj};
        out = PyObject_Vectorcall(grn_nhwc_fn, call_vals, 4, nullptr);
    }
    if (!out || out != Py_None) return out;
    Py_DECREF(out);
    return nullptr;
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
