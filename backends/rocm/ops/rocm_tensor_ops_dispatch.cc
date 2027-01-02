// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef IS_ROCM
#include "rocm_fast_common.h"
#include "bindings/pyjt/py_serving_ops.h"
#include <climits>
#include <map>
#include <tuple>

namespace jittor {
VarPtr try_eager_rocm_clone(Var* value);

namespace rocm_fast_ops {
namespace {
using namespace compat_fast_detail;

PyObject* clamp_tensor_owners = nullptr;
PyObject* clamp_tensor_types = nullptr;

auto make_rocm_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_rocm_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_rocm_number = op_constructor<VarPtr, float, Var*>("number");

PyObject* try_eager_clone_tensor_impl(PyObject* source) {
    if (amp_reg || frontend_placement_request().explicit_backend
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type)
            || !GET_INITED_FLAG(VarHolder, 1, source)) Py_RETURN_NONE;
    static auto* wrapper = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* scalar_0d = PyUnicode_InternFromString("_torch_0d");
    static auto* data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static auto* force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* state_key = PyUnicode_InternFromString("_torch_object_state");
    if (!wrapper || !scalar_0d || !data_owner || !force_cpu || !state_key) return nullptr;
    auto* descriptor = _PyType_Lookup(Py_TYPE(source), wrapper);
    if (descriptor && descriptor != Py_None) Py_RETURN_NONE;
    auto** attrs = _PyObject_GetDictPtr(source);
    if (attrs && *attrs && PyDict_GET_SIZE(*attrs)) {
        Py_ssize_t position = 0;
        PyObject *key, *value;
        while (PyDict_Next(*attrs, &position, &key, &value))
            if (!PyUnicode_CheckExact(key)) Py_RETURN_NONE;
        auto* marker = PyDict_GetItem(*attrs, wrapper);
        if (marker && marker != Py_None) Py_RETURN_NONE;
        if (PyDict_GetItem(*attrs, scalar_0d)) Py_RETURN_NONE;
        for (auto* flag_key : {data_owner, force_cpu}) {
            auto* flag = PyDict_GetItem(*attrs, flag_key);
            if (flag && flag != Py_None && flag != Py_False) Py_RETURN_NONE;
        }
        int st = check_inactive_object_state(source, PyDict_GetItem(*attrs, state_key),
                                             {wrapper, scalar_0d, data_owner, force_cpu});
        if (st < 0) return nullptr;
        if (!st) Py_RETURN_NONE;
    }
    auto* holder = GET_RAW_PTR(VarHolder, source);
    if (holder->has_view_provenance() || holder->var->grad_hook) Py_RETURN_NONE;
    auto copy = try_eager_rocm_clone(holder->var);
    if (copy.ptr) return make_py_var_typed(Py_TYPE(source), move(copy), false);
    Py_RETURN_NONE;
}

#if PY_VERSION_HEX >= 0x03090000
PyObject* rocm_clone_call(PyObject* state, PyObject* const* args,
                          Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs == 1 && (!kwnames || PyTuple_GET_SIZE(kwnames) == 0)
            && reinterpret_cast<PyObject*>(Py_TYPE(args[0])) == PyTuple_GET_ITEM(state, 0)
            && Py_TYPE(args[0])->tp_getattro == PyObject_GenericGetAttr) {
        try {
            GraphEntryScope entry{true};
            PyObject* result = try_eager_clone_tensor_impl(args[0]);
            if (result != Py_None) return result;
            Py_DECREF(result);
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 1), args, size_t(nargs), kwnames);
}

PyObject* rocm_silu_provider_call(PyObject* state, PyObject* const* args,
                                  Py_ssize_t nargs, PyObject* kwnames) {
    auto fallback = [&]() {
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(nargs), kwnames);
    };
    if (nargs != 1 || (kwnames && PyTuple_GET_SIZE(kwnames))
            || !runtime_flag_no_grad() || amp_reg || keep_graph
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm)
        return fallback();
    try {
        GraphEntryScope entry{true};
        auto* x = args[0];
        if (!is_var(x) || !GET_INITED_FLAG(VarHolder, 1, x)
                || !bound_tensor_type_unchanged(x, PyTuple_GET_ITEM(state, 2)))
            return fallback();
        auto** dict = _PyObject_GetDictPtr(x);
        if (!dict || (*dict && PyDict_GET_SIZE(*dict))) return fallback();
        auto* checks = PyTuple_GET_ITEM(state, 1);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            auto* row = PyTuple_GET_ITEM(checks, i);
            if (PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1))
                    != PyTuple_GET_ITEM(row, 2)) return fallback();
        }
        PyObjHolder capture;
        capture.obj = PyObject_CallNoArgs(PyTuple_GET_ITEM(state, 3));
        if (!capture.obj) return nullptr;
        int tracing = PyObject_IsTrue(capture.obj);
        if (tracing < 0) return nullptr;
        if (tracing || graph_capture_active() || state_capture_active()) return fallback();
        auto* holder = GET_RAW_PTR(VarHolder, x);
        auto* v = holder->var;
        auto dtype = v->dtype();
        if ((dtype != ns_float32 && dtype != ns_bfloat16 && dtype != ns_float16)
                || v->num < 1024 || v->num > INT_MAX || !v->is_contiguous()
                || v->storage_offset_bytes || holder->has_view_provenance()
                || !v->placement.explicit_backend || v->placement.device.backend != BackendId::Rocm
                || v->device_id != current_device()) return fallback();
        auto request = frontend_placement_request();
        if (request.explicit_backend && request != v->placement) return fallback();
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        PyObjHolder frontend;
        frontend.obj = current_tensor_frontend_type();
        if (frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(x))) return fallback();
        const auto* token = static_cast<const string*>(PyCapsule_GetPointer(
            PyTuple_GET_ITEM(state, 4), "jittor.rocm_silu_source"));
        if (!token) return nullptr;
        static std::map<std::tuple<const string*, int, uint32>, std::shared_ptr<CodeEntrySlot>> slots;
        static auto make_rocm_silu_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
            const string*, const string*, CodeScalars&&, DataMap&&, string&&,
            std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
            std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
        auto key = std::make_tuple(token, int(v->shape.size()), uint32(dtype));
        auto slot = slots.find(key);
        if (slot == slots.end()) {
            if (slots.size() >= 128) slots.clear();
            slot = slots.emplace(key, std::make_shared<CodeEntrySlot>()).first;
        }
        v = holder->grad_input();
        auto out = make_rocm_silu_code(v->shape, dtype, {v}, nullptr, token,
            {}, {}, "rocm", slot->second, {}, "", {}, "", nullptr, nullptr);
        out->set_stop_grad();
        PyObjHolder result;
        result.obj = make_py_var_typed(Py_TYPE(x), move(out), true);
        if (!result.obj) return nullptr;
        auto* output = GET_RAW_PTR(VarHolder, result.obj);
        PyObjHolder input_ptr, input_version, output_ptr, output_version;
        input_ptr.obj = PyLong_FromLongLong(holder->var_ptr());
        input_version.obj = to_py_object(holder->saved_storage_version());
        output_ptr.obj = PyLong_FromLongLong(output->var_ptr());
        output_version.obj = to_py_object(output->saved_storage_version());
        if (!input_ptr.obj || !input_version.obj || !output_ptr.obj || !output_version.obj) return nullptr;
        PyObjHolder tag;
        tag.obj = PyTuple_Pack(5, x, input_ptr.obj, input_version.obj,
            output_ptr.obj, output_version.obj);
        if (!tag.obj || PyObject_SetAttrString(result.obj, "_jt_silu_operand", tag.obj) < 0) return nullptr;
        return result.release();
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}
#endif

PyObject* bind_clone_impl(PyObject* tensor_type, PyObject* fallback) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type) && PyCallable_Check(fallback)
            && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(tensor_type), &PyjtVarHolder.ht_type))
        << "invalid ROCm clone binding";
    static PyMethodDef method = {
        "clone", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(rocm_clone_call)),
        METH_FASTCALL | METH_KEYWORDS, "Copy Tensor storage, preserving gradients."};
    PyObjHolder state;
    state.obj = PyTuple_Pack(2, tensor_type, fallback);
    if (!state.obj) return nullptr;
    PyObjHolder module;
    module.obj = PyUnicode_FromString("torch");
    if (!module.obj) return nullptr;
    PyObjHolder function;
    function.obj = PyCFunction_NewEx(&method, state.obj, module.obj);
    return function.obj ? PyInstanceMethod_New(function.obj) : nullptr;
#else
    (void)tensor_type; (void)fallback;
    Py_RETURN_NONE;
#endif
}

PyObject* bind_silu_provider_impl(PyObject* fallback, PyObject* checks, PyObject* types,
                                  PyObject* tracing, PyObject* header, PyObject* source) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyCallable_Check(fallback) && PyCallable_Check(tracing)
            && PyTuple_CheckExact(checks) && PyTuple_CheckExact(types)
            && PyUnicode_CheckExact(header) && PyUnicode_CheckExact(source))
        << "invalid ROCm SiLU bindings";
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        auto* row = PyTuple_GET_ITEM(checks, i);
        USER_CHECK(PyTuple_CheckExact(row) && PyTuple_GET_SIZE(row) == 3
            && PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))) << "invalid ROCm SiLU owner";
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        USER_CHECK(PyTuple_CheckExact(row) && PyTuple_GET_SIZE(row) == 2
            && PyType_Check(PyTuple_GET_ITEM(row, 0)) && PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
            << "invalid ROCm SiLU type";
        auto* slots = PyTuple_GET_ITEM(row, 1);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(slots); ++j) {
            auto* slot = PyTuple_GET_ITEM(slots, j);
            USER_CHECK(PyTuple_CheckExact(slot) && PyTuple_GET_SIZE(slot) == 2
                && PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0))) << "invalid ROCm SiLU slot";
        }
    }
    const char* h = PyUnicode_AsUTF8(header);
    const char* s = PyUnicode_AsUTF8(source);
    if (!h || !s) return nullptr;
    const auto& token = code_source_token(h, s);
    PyObjHolder capsule;
    capsule.obj = PyCapsule_New(const_cast<string*>(&token), "jittor.rocm_silu_source", nullptr);
    if (!capsule.obj) return nullptr;
    PyObjHolder state;
    state.obj = PyTuple_Pack(5, fallback, checks, types, tracing, capsule.obj);
    if (!state.obj) return nullptr;
    static PyMethodDef method = {
        "silu", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(rocm_silu_provider_call)),
        METH_FASTCALL | METH_KEYWORDS, "Dense ROCm inference SiLU provider."};
    return PyCFunction_NewEx(&method, state.obj, nullptr);
#else
    (void)fallback; (void)checks; (void)types; (void)tracing; (void)header; (void)source;
    Py_RETURN_NONE;
#endif
}

void clamp_tensor_bind_impl(PyObject* bindings, PyObject* types) {
    if (!PyTuple_CheckExact(bindings) || !PyTuple_CheckExact(types))
        throw std::invalid_argument("invalid clamp tensor bindings");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* row = PyTuple_GET_ITEM(bindings, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3
                || !PyDict_CheckExact(PyTuple_GET_ITEM(row, 0)))
            throw std::invalid_argument("invalid clamp owner binding");
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2
                || !PyType_Check(PyTuple_GET_ITEM(row, 0))
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
            throw std::invalid_argument("invalid clamp tensor type");
        auto* attrs = PyTuple_GET_ITEM(row, 1);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(attrs); ++j) {
            auto* attr = PyTuple_GET_ITEM(attrs, j);
            if (!PyTuple_CheckExact(attr) || PyTuple_GET_SIZE(attr) != 2
                    || !PyUnicode_CheckExact(PyTuple_GET_ITEM(attr, 0)))
                throw std::invalid_argument("invalid clamp tensor attribute");
        }
    }
    Py_INCREF(bindings);
    Py_INCREF(types);
    Py_XDECREF(clamp_tensor_owners);
    Py_XDECREF(clamp_tensor_types);
    clamp_tensor_owners = bindings;
    clamp_tensor_types = types;
}

int clamp_tensor_admitted_impl(PyObject* self, Var* x) {
    if (!clamp_tensor_owners || !clamp_tensor_types || amp_reg) return 0;
    const auto& placement = x->placement;
    if (x->dtype() != ns_float32 || !x->shape.size() || !placement.explicit_backend
            || placement.device.backend != BackendId::Rocm
            || placement.device.index != current_device()) return 0;
    PyObjHolder frontend;
    frontend.obj = current_tensor_frontend_type();
    auto* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
    if (frontend.obj != native && frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(self)))
        return 0;
    if (!bound_tensor_type_unchanged(self, clamp_tensor_types)) return 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(clamp_tensor_owners); ++i) {
        auto* row = PyTuple_GET_ITEM(clamp_tensor_owners, i);
        auto* actual = PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1));
        auto* expected = PyTuple_GET_ITEM(row, 2);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return 0;
    }
    if (x->shape.size() == 1) {
        int scalar = logical_scalar_marker(self);
        if (scalar < 0) return -1;
        if (scalar) return 0;
    }
    return 1;
}

PyObject* try_fast_gelu_impl(PyObject* x, Var* var, NanoString own, bool low) {
    if (!((own == ns_float32 || low) && !amp_reg && runtime_flag_no_grad() && runtime_flag_use_cuda()
            && accelerator_backend_id() == BackendId::Rocm && var->num > 0
            && var->is_contiguous() && !var->storage_offset_bytes
            && var->placement.explicit_backend && var->placement.device.backend == BackendId::Rocm
            && GET_INITED_FLAG(VarHolder, 1, x)
            && tensor_type_dispatch_info(Py_TYPE(x)).is_canonical_plain_no_protocol(/*allow_param_and_buffer=*/false)))
        return nullptr;
    static auto* wrapper_key = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* jtd_key = PyUnicode_InternFromString("_jt_op_dispatch");
    static auto* tf_key = PyUnicode_InternFromString("__torch_function__");
    static auto* td_key = PyUnicode_InternFromString("__torch_dispatch__");
    static auto* scalar_0d_key = PyUnicode_InternFromString("_torch_0d");
    static auto* data_owner_key = PyUnicode_InternFromString("_torch_data_owner");
    static auto* force_cpu_key = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* state_key = PyUnicode_InternFromString("_torch_object_state");
    if (!wrapper_key || !jtd_key || !tf_key || !td_key || !scalar_0d_key
            || !data_owner_key || !force_cpu_key || !state_key)
        return nullptr;
    auto** attrs = _PyObject_GetDictPtr(x);
    if (attrs && *attrs) {
        for (PyObject* flag_key : {wrapper_key, jtd_key, tf_key, td_key,
                                   scalar_0d_key, data_owner_key, force_cpu_key}) {
            auto* flag = PyDict_GetItem(*attrs, flag_key);
            if (flag && flag != Py_None && flag != Py_False) return nullptr;
        }
        int st = check_inactive_object_state(x, PyDict_GetItem(*attrs, state_key),
                                             {wrapper_key, jtd_key, tf_key, td_key,
                                              scalar_0d_key, data_owner_key, force_cpu_key});
        if (st <= 0) return nullptr;
    }
    if (amp_reg || !runtime_flag_no_grad() || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Rocm
            || !GET_INITED_FLAG(VarHolder, 1, x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr)
        return nullptr;
    var = GET_RAW_PTR(VarHolder, x)->var;
    if (!var || var->dtype() != own || var->num <= 0 || !var->is_contiguous()
            || var->storage_offset_bytes || !var->placement.explicit_backend
            || var->placement.device.backend != BackendId::Rocm)
        return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    GET_RAW_PTR(VarHolder, x)->observe_alias_history();
    VarPtr compute = low ? make_rocm_unary(var, ns_float32) : VarPtr(var);
    auto half = make_rocm_number(0.5f, compute);
    auto inv_sqrt2 = make_rocm_number(0.7071067811865476f, compute);
    auto one = make_rocm_number(1.f, compute);
    auto scaled = make_rocm_binary(half, compute, ns_multiply);
    auto inner = make_rocm_binary(compute, inv_sqrt2, ns_multiply);
    auto erf = make_rocm_unary(inner, ns_erf);
    auto shifted = make_rocm_binary(one, erf, ns_add);
    auto result = make_rocm_binary(scaled, shifted, ns_multiply);
    if (low) result = make_rocm_unary(result, own);
    unique_ptr<VarHolder> out(new VarHolder(move(result)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

struct RocmFastHooksRegistrar {
    RocmFastHooksRegistrar() {
        RocmFastHooks hooks = {};
        hooks.eager_factory = eager_factory_impl;
        hooks.bind_eager_launchers = bind_eager_launchers_impl;
        hooks.eager_gelu = eager_gelu_impl;
        hooks.eager_softmax = eager_softmax_impl;
        hooks.eager_layer_norm = eager_layer_norm_impl;
        hooks.eager_gather = eager_gather_impl;
        hooks.eager_scatter_inplace = eager_scatter_inplace_impl;
        hooks.try_eager_clone_tensor = try_eager_clone_tensor_impl;
        hooks.bind_clone = bind_clone_impl;
        hooks.bind_silu_provider = bind_silu_provider_impl;
        hooks.join_bind = join_bind_impl;
        hooks.try_join = try_join_impl;
        hooks.scatter_add_bind = scatter_add_bind_impl;
        hooks.scatter_add_update = scatter_add_update_impl;
        hooks.clamp_tensor_bind = clamp_tensor_bind_impl;
        hooks.clamp_tensor_admitted = clamp_tensor_admitted_impl;
        hooks.try_fast_gelu = try_fast_gelu_impl;
        hooks.try_defer_basic_setitem = try_defer_basic_setitem_impl;
        hooks.gather_registry_bind = gather_registry_bind_impl;
        hooks.try_gather_dispatch = try_gather_dispatch_impl;
        register_rocm_fast_hooks(hooks);
    }
};

RocmFastHooksRegistrar g_rocm_fast_hooks_registrar;

} // namespace
} // namespace rocm_fast_ops
} // namespace jittor
#endif
