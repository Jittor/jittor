// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_serving_ops.h"
#include "ops/composite/setitem_op.h"
#include <climits>
#include <map>
#include <tuple>

namespace jittor {
using namespace compat_fast_detail;

#ifdef IS_ROCM
VarPtr try_eager_rocm_clone(Var* value);
#endif

namespace {

#if defined(IS_ROCM) && PY_VERSION_HEX >= 0x03090000
// state owns the frontend and fallback, so separately installed Tensor types
// do not share dispatch state. Unusual signatures go to the Python parser.
PyObject* rocm_clone_call(PyObject* state, PyObject* const* args,
                          Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs == 1 && (!kwnames || PyTuple_GET_SIZE(kwnames) == 0)
            && reinterpret_cast<PyObject*>(Py_TYPE(args[0])) == PyTuple_GET_ITEM(state, 0)
            && Py_TYPE(args[0])->tp_getattro == PyObject_GenericGetAttr) {
        try {
            GraphEntryScope entry{true};
            PyObject* result = try_eager_rocm_clone_tensor(args[0]);
            if (result != Py_None) return result;
            Py_DECREF(result);
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 1), args, size_t(nargs), kwnames);
}
#endif

PyObject* gather_bindings = nullptr;
PyObject* gather_getitem_owner = nullptr;
PyObject* scatter_add_bindings = nullptr;
PyObject* scatter_add_types = nullptr;
PyObject* scatter_add_setitem_owner = nullptr;
PyObject* clamp_tensor_owners = nullptr;
PyObject* clamp_tensor_types = nullptr;
PyObject* rocm_join_state = nullptr;
string rocm_join_header;
int64 rocm_join_mean_min = 0;
#ifdef IS_ROCM
std::map<std::tuple<int, int, int>, const string*> rocm_join_sources;
// CodeOp's compiled ABI includes ranks and dtypes, but not tensor extents.
std::map<std::tuple<int, int, int, uint32>, std::shared_ptr<CodeEntrySlot>> rocm_join_entries;
// Bound types are strongly owned by rocm_join_state. Cache descriptor
// checks only for empty instance dictionaries (no per-instance overrides).
std::map<PyTypeObject*, unsigned int> rocm_join_type_versions;
auto make_rocm_join_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
#endif
auto make_rocm_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
auto make_rocm_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_rocm_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_rocm_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_rocm_number = op_constructor<VarPtr, float, Var*>("number");

bool bound_tensor_type_unchanged(PyObject* value, PyObject* types) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (PyTuple_GET_ITEM(row, 0) != reinterpret_cast<PyObject*>(Py_TYPE(value))) continue;
        auto* checks = PyTuple_GET_ITEM(row, 1);
        PyObject** instance_dict = _PyObject_GetDictPtr(value);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(checks); ++j) {
            auto* check = PyTuple_GET_ITEM(checks, j);
            if (instance_dict && *instance_dict && PyDict_GetItem(*instance_dict, PyTuple_GET_ITEM(check, 0)))
                return false;
            auto* actual = _PyType_Lookup(Py_TYPE(value), PyTuple_GET_ITEM(check, 0));
            auto* expected = PyTuple_GET_ITEM(check, 1);
            if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
        }
        return true;
    }
    return false;
}

#ifdef IS_ROCM
bool join_tensor_type_unchanged(PyObject* value, PyObject* types) {
    auto** dict = _PyObject_GetDictPtr(value);
    if (dict && *dict && PyDict_GET_SIZE(*dict))
        return bound_tensor_type_unchanged(value, types);
    auto* type = Py_TYPE(value);
    auto found = rocm_join_type_versions.find(type);
    if (found != rocm_join_type_versions.end()
            && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && found->second == type->tp_version_tag) return true;
    if (!bound_tensor_type_unchanged(value, types)) return false;
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        rocm_join_type_versions[type] = type->tp_version_tag;
    return true;
}

#if PY_VERSION_HEX >= 0x03090000
// A native implementation of the dense inference provider, not a new
// selection rule. The dispatcher still owns provider selection, and the
// original provider owns unusual layouts, signatures and capture.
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
        // The provider's fixed source is shared across shapes. The compiled
        // ABI depends on rank and dtype; CodeOp separately checks math/index policy.
        const auto* token = static_cast<const string*>(PyCapsule_GetPointer(
            PyTuple_GET_ITEM(state, 4), "jittor.rocm_silu_source"));
        if (!token) return nullptr;
        static std::map<std::tuple<const string*, int, uint32>, std::shared_ptr<CodeEntrySlot>> slots;
        auto key = std::make_tuple(token, int(v->shape.size()), uint32(dtype));
        auto slot = slots.find(key);
        if (slot == slots.end()) {
            if (slots.size() >= 128) slots.clear();
            slot = slots.emplace(key, std::make_shared<CodeEntrySlot>()).first;
        }
        v = holder->grad_input();
        auto out = make_rocm_join_code(v->shape, dtype, {v}, nullptr, token,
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

bool rocm_join_owners_match() {
    if (!rocm_join_state || !tracing_fn) return false;
    PyObject* checks = PyTuple_GET_ITEM(rocm_join_state, 0);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        PyObject* check = PyTuple_GET_ITEM(checks, i);
        PyObject* actual = PyDict_GetItem(PyTuple_GET_ITEM(check, 0), PyTuple_GET_ITEM(check, 1));
        PyObject* expected = PyTuple_GET_ITEM(check, 2);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
    }
    auto* tracing = PyDict_GetItemString(PyTuple_GET_ITEM(rocm_join_state, 5), "_tracing");
    return tracing && (tracing == Py_None || tracing == tracing_fn);
}
#endif

int gather_logical_scalar(PyObject* obj) {
    PyObjHolder marker;
    marker.obj = PyObject_GetAttrString(obj, "_torch_0d");
    if (!marker.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    return PyObject_IsTrue(marker.obj);
}

bool gather_bindings_match(const char* backend) {
    if (!gather_bindings || !gather_getitem_owner) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(gather_bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(gather_bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1))
                != PyTuple_GET_ITEM(item, 2)) return false;
    }
    return kernel_backend_has_no_candidates("tensor.gather", backend)
        && kernel_backend_has_no_candidates("tensor.getitem", backend);
}

bool private_basic_setitem(Op* op, Var* base) {
    if (!op || !op->is_op(op_ids::setitem()) || op->_inputs.size() != 2
            || op->input(0) != base || op->input(1) == base
            || !op->saved_storage_versions.empty()) return false;
    auto* set = static_cast<SetitemOp*>(op);
    if (set->op != ns_void) return false;
    for (int i = 0; i < set->vs.n; ++i) {
        const auto& s = set->vs.slices[i];
        if (!(s.is_int() || s.is_slice() || s.is_ellipsis())) return false;
    }
    return true;
}

} // namespace

#ifdef IS_ROCM
static int check_inactive_object_state(PyObject* owner, PyObject* raw_state,
                                       std::initializer_list<PyObject*> dict_flags) {
    // Returns 1 if inactive (admissible), 0 if active/custom (decline), -1 if Python error set.
    if (!raw_state || raw_state == Py_None) return 1;
    if (!is_canonical_object_state_type(raw_state)) return 0;
    Py_INCREF(owner);
    PyObjHolder owner_ref(owner);
    Py_INCREF(raw_state);
    PyObjHolder state_ref(raw_state);
    for (const char* field : {"scalar_marker", "data_owner", "force_cpu"}) {
        PyObject* attr = PyObject_GetAttrString(state_ref.obj, field);
        if (!attr) {
            if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                PyErr_Clear();
                return 0;
            }
            return -1;
        }
        bool active = (attr != Py_None && attr != Py_False);
        Py_DECREF(attr);
        if (active) return 0;
    }
    if (!GET_INITED_FLAG(VarHolder, 1, owner)) return 0;
    auto** attrs = _PyObject_GetDictPtr(owner);
    if (attrs && *attrs) {
        for (PyObject* flag_key : dict_flags) {
            auto* flag = PyDict_GetItem(*attrs, flag_key);
            if (flag && flag != Py_None && flag != Py_False) return 0;
        }
    }
    return 1;
}
#endif

PyObject* try_eager_rocm_clone_tensor(PyObject* source) {
#ifdef IS_ROCM
    if (amp_reg || frontend_placement_request().explicit_backend
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type)
            || !GET_INITED_FLAG(VarHolder, 1, source)) Py_RETURN_NONE;
    // Exact-type admission is handled by the public callable. In particular,
    // do not bypass the Python protocol of subclasses or wrapper tensors.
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
#else
    (void)source;
#endif
    Py_RETURN_NONE;
}

PyObject* bind_rocm_clone(PyObject* tensor_type, PyObject* fallback) {
#if defined(IS_ROCM) && PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type) && PyCallable_Check(fallback)
            && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(tensor_type), &PyjtVarHolder.ht_type))
        << "invalid ROCm clone binding";
    static PyMethodDef method = {
        "clone", reinterpret_cast<PyCFunction>(rocm_clone_call),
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

PyObject* bind_rocm_silu_provider(PyObject* fallback, PyObject* checks, PyObject* types,
                                  PyObject* tracing, PyObject* header, PyObject* source) {
#if defined(IS_ROCM) && PY_VERSION_HEX >= 0x03090000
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
    static PyMethodDef method = {"silu", reinterpret_cast<PyCFunction>(rocm_silu_provider_call),
        METH_FASTCALL | METH_KEYWORDS, "Dense ROCm inference SiLU provider."};
    return PyCFunction_NewEx(&method, state.obj, nullptr);
#else
    (void)fallback; (void)checks; (void)types; (void)tracing; (void)header; (void)source;
    Py_RETURN_NONE;
#endif
}

namespace compat_fast_detail {

PyObject* try_rocm_join(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct) {
#ifndef IS_ROCM
    (void)items; (void)count; (void)vars; (void)dim; (void)dtype; (void)direct;
    return nullptr;
#else
    if (!runtime_flag_no_grad() || (amp_reg & ~amp_keep_reduce) || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Rocm || !rocm_join_state
            || count > 32 || kernel_op_registered("tensor.setitem")) return nullptr;
    if (!(dtype == ns_bool || dtype == ns_int8 || dtype == ns_int16 || dtype == ns_int32
            || dtype == ns_int64 || dtype == ns_float16 || dtype == ns_bfloat16
            || dtype == ns_float32 || dtype == ns_float64)) return nullptr;
    if (dtype == ns_float32) {
        int64 num = 0;
        bool dense = true, has_view = false;
        for (Py_ssize_t i = 0; i < count; ++i) {
            auto* v = vars[i];
            if (v->num <= 0 || v->num > INT_MAX - num) return nullptr;
            dense = dense && v->is_contiguous();
            has_view = has_view || GET_RAW_PTR(VarHolder, items[i])->has_view_provenance();
            num += v->num;
        }
        if (dense && num >= rocm_join_mean_min && !has_view) return nullptr;
    }
    if (!rocm_join_owners_match()) return nullptr;
    PyObjHolder frontend;
    frontend.obj = current_tensor_frontend_type();
    if (frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(items[0]))) return nullptr;
    PyObjHolder capture;
    capture.obj = PyObject_CallObject(tracing_fn, nullptr);
    if (!capture.obj) return nullptr;
    int active = PyObject_IsTrue(capture.obj);
    if (active != 0) return nullptr;
    int rank = vars[0]->shape.size();
    NanoVector shape = vars[0]->shape;
    int64 num = 0, extent = 0;
    bool dense = true, has_view = false;
    int device = current_device();
    PyObject* join_types = PyTuple_GET_ITEM(rocm_join_state, 1);
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!join_tensor_type_unchanged(items[i], join_types)) return nullptr;
        auto* holder = GET_RAW_PTR(VarHolder, items[i]);
        auto* v = vars[i] = holder->grad_input();
        has_view = has_view || holder->has_view_provenance();
        if (!v->placement.explicit_backend || v->placement.device.backend != BackendId::Rocm
                || v->device_id != device || v->num <= 0 || v->dtype() != dtype
                || (int)v->shape.size() != rank || v->num > INT_MAX - num) return nullptr;
        for (int d = 0; d < rank; ++d)
            if (v->shape[d] <= 0 || (d != dim && v->shape[d] != shape[d])) return nullptr;
        PyObjHolder hint;
        hint.obj = PyObject_GetAttrString(items[i], "_jittor_torch_force_cpu");
        if (hint.obj) {
            int truth = PyObject_IsTrue(hint.obj);
            if (truth != 0) return nullptr;
        } else if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
        } else return nullptr;
        dense = dense && v->is_contiguous();
        num += v->num;
        extent += v->shape[dim];
    }
    auto placement = frontend_placement_request();
    if (placement.explicit_backend && (placement.device.backend != BackendId::Rocm
            || placement.device.index != device)) return nullptr;
    if (!dense) {
        bool channels_last = rank == 4 && dim == 1 && num >= (1 << 18)
            && (dtype == ns_float16 || dtype == ns_bfloat16) && shape[0] <= 65535;
        int64 tiles = 0;
        if (channels_last) for (auto* v : vars) {
            int64 stride = 1;
            if (v->storage_offset_bytes) { channels_last = false; break; }
            for (int axis : {1, 3, 2, 0}) {
                if (v->shape[axis] > 1 && v->storage_stride(axis) != stride) {
                    channels_last = false; break;
                }
                stride *= v->shape[axis];
            }
            tiles += (v->shape[1] + 31) / 32;
            if (!channels_last || tiles > 65535) { channels_last = false; break; }
        }
        direct = !channels_last;
        return nullptr;
    }
    if (dtype == ns_float32 && num >= rocm_join_mean_min && !has_view) return nullptr;
    NanoVector output_shape;
    for (int d = 0; d < rank; ++d) output_shape.push_back(d == dim ? extent : shape[d]);
    const auto key = std::make_tuple(int(count), rank, int(dim));
    auto source = rocm_join_sources.find(key);
    if (source == rocm_join_sources.end()) {
        PyObjHolder text;
        text.obj = PyObject_CallFunction(PyTuple_GET_ITEM(rocm_join_state, 2), "iii", int(count), rank, int(dim));
        if (!text.obj) return nullptr;
        Py_ssize_t length = 0;
        const char* ptr = PyUnicode_AsUTF8AndSize(text.obj, &length);
        if (!ptr) return nullptr;
        if (rocm_join_sources.size() >= 128) rocm_join_sources.clear();
        const auto& token = code_source_token(rocm_join_header, string(ptr, length));
        source = rocm_join_sources.emplace(key, &token).first;
    }
    const auto abi = std::make_tuple(int(count), rank, int(dim), uint32(dtype));
    auto entry = rocm_join_entries.find(abi);
    if (entry == rocm_join_entries.end()) {
        if (rocm_join_entries.size() >= 128) rocm_join_entries.clear();
        entry = rocm_join_entries.emplace(abi, std::make_shared<CodeEntrySlot>()).first;
    }
    // Existing CodeOps hold the slot across binding changes. Each launch still
    // reads live shape and storage from the current graph operands.
    auto out = make_rocm_join_code(output_shape, dtype, vector<Var*>(vars),
        nullptr, source->second, {}, {}, "rocm", entry->second, {}, "", {}, "", nullptr, nullptr);
    out->set_stop_grad();
    return make_py_var_typed(Py_TYPE(items[0]), move(out), true);
#endif
}

int rocm_clamp_tensor_admitted(PyObject* self, Var* x) {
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
        int scalar = gather_logical_scalar(self);
        if (scalar < 0) return -1;
        if (scalar) return 0;
    }
    return 1;
}

PyObject* try_rocm_fast_gelu(PyObject* x, Var* var, NanoString own, bool low) {
    if (!((own == ns_float32 || low) && !amp_reg && runtime_flag_no_grad() && runtime_flag_use_cuda()
            && accelerator_backend_id() == BackendId::Rocm && var->num > 0
            && var->is_contiguous() && !var->storage_offset_bytes
            && var->placement.explicit_backend && var->placement.device.backend == BackendId::Rocm
            && GET_INITED_FLAG(VarHolder, 1, x)
            && is_canonical_plain_torch_type(Py_TYPE(x), /*allow_param_and_buffer=*/false)
            && Py_TYPE(x)->tp_getattro == PyObject_GenericGetAttr))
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
    for (PyObject* hook_key : {wrapper_key, jtd_key, td_key}) {
        auto* hook = _PyType_Lookup(Py_TYPE(x), hook_key);
        if (hook && hook != Py_None) return nullptr;
    }
    if (!is_canonical_disabled_torch_function(Py_TYPE(x)))
        return nullptr;
    auto** attrs = _PyObject_GetDictPtr(x);
    if (attrs && *attrs) {
        for (PyObject* flag_key : {wrapper_key, jtd_key, tf_key, td_key,
                                   scalar_0d_key, data_owner_key, force_cpu_key}) {
            auto* flag = PyDict_GetItem(*attrs, flag_key);
            if (flag && flag != Py_None && flag != Py_False) return nullptr;
        }
#ifdef IS_ROCM
        int st = check_inactive_object_state(x, PyDict_GetItem(*attrs, state_key),
                                             {wrapper_key, jtd_key, tf_key, td_key,
                                              scalar_0d_key, data_owner_key, force_cpu_key});
        if (st <= 0) return nullptr;
#endif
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

bool try_defer_rocm_basic_setitem(PyObject* self, PyObject* value) {
    if (!runtime_flag_no_grad() || graph_capture_active() || !runtime_use_cuda()
            || !is_var(self) || !is_var(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    auto* target = GET_RAW_PTR(VarHolder, self);
    auto* replacement = GET_RAW_PTR(VarHolder, value);
    Var* a = target->var;
    Var* b = replacement->var;
    const auto dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    if (a == b || target->view || target->views || replacement->view || replacement->views
            || a->holder != target || target->var_holder_prev != target || target->var_holder_next != target
            || b->holder != replacement || replacement->var_holder_prev != replacement
            || replacement->var_holder_next != replacement
            || a->liveness.forward.count() != 1 || b->liveness.forward.count() != 1
            || a->shape != b->shape || dtype != b->dtype() || a->num <= 0
            || !a->is_contiguous() || !b->is_contiguous()
            || !a->placement.explicit_backend || a->placement.device.backend != BackendId::Rocm
            || a->placement != b->placement || a->device_id != b->device_id
            || a->device_id != current_device() || !a->is_stop_grad() || !b->is_stop_grad()
            || b->mem_ptr || b->is_finished() || b->storage_offset_bytes || b->share_src || b->share_next
            || b->capture_owners || b->flag(VarFlags::_kept)) return false;
    auto* update = b->input();
    if (!private_basic_setitem(update, a)) return false;

    auto version = a->peek_storage_version();
    auto* alias = a->autograd_alias.get();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return false;
    if (alias && (alias->source || alias->version.use_count() != 1)) return false;
    int version_owners = 0, alias_owners = 0;
    auto* consumer = update;
    auto* node = a;
    bool reaches_empty = false;
    for (int depth = 0; depth < 16; ++depth) {
        if (!node || node->mem_ptr || node->is_finished() || node->storage_offset_bytes
                || node->share_src || node->share_next || node->capture_owners
                || node->flag(VarFlags::_kept) || !node->is_stop_grad()
                || !node->is_contiguous() || node->placement != a->placement
                || node->shape != a->shape || node->dtype() != dtype
                || (node != a && node->holder)) return false;
        if (version && node->peek_storage_version() == version) ++version_owners;
        if (alias && node->autograd_alias.get() == alias) ++alias_owners;
        int readers = 0;
        for (auto* reader : node->outputs())
            if (reader != consumer || ++readers > 1) return false;
        if (readers != 1) return false;
        auto* producer = node->input();
        if (!producer || !producer->saved_storage_versions.empty()) return false;
        if (producer->is_op(op_ids::empty())) { reaches_empty = true; break; }
        if (!producer->is_op(op_ids::setitem()) || producer->_inputs.size() != 2) return false;
        auto* previous = producer->input(0);
        if (!private_basic_setitem(producer, previous)) return false;
        consumer = producer;
        node = previous;
    }
    if (!reaches_empty || (version && version.use_count() != version_owners + 1)
            || (alias && a->autograd_alias.use_count() != alias_owners)) return false;
    if (!version) version = a->storage_version_token();
    target->assign(replacement);
    target->var->set_storage_version(move(version));
    return true;
}

} // namespace compat_fast_detail

void rocm_join_bind(PyObject* state) {
    if (state == Py_None) state = nullptr;
    string header;
    int64 limit = 0;
    if (state) {
        if (!PyTuple_CheckExact(state) || PyTuple_GET_SIZE(state) != 6
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(state, 0))
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(state, 1))
                || !PyCallable_Check(PyTuple_GET_ITEM(state, 2))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(state, 3))
                || !PyLong_CheckExact(PyTuple_GET_ITEM(state, 4))
                || !PyDict_CheckExact(PyTuple_GET_ITEM(state, 5)))
            throw std::invalid_argument("invalid ROCm join bindings");
        auto* checks = PyTuple_GET_ITEM(state, 0);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            auto* row = PyTuple_GET_ITEM(checks, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3
                    || !PyDict_CheckExact(PyTuple_GET_ITEM(row, 0)))
                throw std::invalid_argument("invalid ROCm join owner");
        }
        auto* types = PyTuple_GET_ITEM(state, 1);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
            auto* row = PyTuple_GET_ITEM(types, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2
                    || !PyType_Check(PyTuple_GET_ITEM(row, 0))
                    || !PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
                throw std::invalid_argument("invalid ROCm join tensor type");
            auto* slots = PyTuple_GET_ITEM(row, 1);
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(slots); ++j) {
                auto* slot = PyTuple_GET_ITEM(slots, j);
                if (!PyTuple_CheckExact(slot) || PyTuple_GET_SIZE(slot) != 2
                        || !PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0)))
                    throw std::invalid_argument("invalid ROCm join tensor slot");
            }
        }
        Py_ssize_t length = 0;
        auto* ptr = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(state, 3), &length);
        limit = PyLong_AsLongLong(PyTuple_GET_ITEM(state, 4));
        if (!ptr || PyErr_Occurred() || limit <= 0)
            throw std::invalid_argument("invalid ROCm join source");
        header.assign(ptr, length);
    }
    Py_XINCREF(state);
    Py_XDECREF(rocm_join_state);
    rocm_join_state = state;
    rocm_join_header = move(header);
    rocm_join_mean_min = limit;
#ifdef IS_ROCM
    rocm_join_sources.clear();
    rocm_join_entries.clear();
    rocm_join_type_versions.clear();
#endif
}

void gather_fast_bind(PyObject* bindings, PyObject* getitem_owner) {
    if (!PyTuple_CheckExact(bindings) || !PyCallable_Check(getitem_owner))
        throw std::invalid_argument("invalid gather dispatcher bindings");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(bindings, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3
                || !PyDict_CheckExact(PyTuple_GET_ITEM(item, 0))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(item, 1)))
            throw std::invalid_argument("invalid gather dispatcher binding");
    }
    Py_INCREF(bindings);
    Py_INCREF(getitem_owner);
    Py_XDECREF(gather_bindings);
    Py_XDECREF(gather_getitem_owner);
    gather_bindings = bindings;
    gather_getitem_owner = getitem_owner;
}

PyObject* jt_gather(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend) {
    if (!PyLong_CheckExact(dim) || !PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || Py_TYPE(self) != Py_TYPE(index)
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index))
        return not_implemented();
    PyObject* actual_type = reinterpret_cast<PyObject*>(Py_TYPE(self));
    PyObject* native_type = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
    PyObjHolder active_type;
    active_type.obj = current_tensor_frontend_type();
    if (frontend == Py_None) {
        if (actual_type != native_type && actual_type != active_type.obj) return not_implemented();
    } else if (!PyType_Check(frontend) || actual_type != frontend
            || (active_type.obj != native_type && active_type.obj != frontend)) {
        return not_implemented();
    }
    auto* data_holder = GET_RAW_PTR(VarHolder, self);
    auto* index_holder = GET_RAW_PTR(VarHolder, index);
    Var* x = data_holder->var;
    Var* ids = index_holder->var;
    int ndim = x->shape.size();
    int overflow = 0;
    int64 axis = PyLong_AsLongLongAndOverflow(dim, &overflow);
    if (PyErr_Occurred()) return nullptr;
    if (overflow || ndim == 0 || axis < -ndim || axis >= ndim
            || x->num < 0 || ids->num < 0 || (int)ids->shape.size() != ndim
            || (ids->dtype() != ns_int32 && ids->dtype() != ns_int64)) return not_implemented();
    if (actual_type != native_type && ndim == 1) {
        int a = gather_logical_scalar(self), b = gather_logical_scalar(index);
        if (a < 0 || b < 0) return nullptr;
        if (a || b) return not_implemented();
    }
    if (axis < 0) axis += ndim;
    for (int d = 0; d < ndim; ++d)
        if (d != axis && ids->shape[d] > x->shape[d]) return not_implemented();
    const auto& xp = x->placement;
    const auto& ip = ids->placement;
    if (xp.explicit_backend != ip.explicit_backend) return not_implemented();
    if (xp.explicit_backend && (xp.device.backend != ip.device.backend || xp.device.index != ip.device.index))
        return not_implemented();
    if (frontend != Py_None && !xp.explicit_backend) return not_implemented();
    // CUDA registers its gather kernels lazily. Let the public dispatcher
    // initialize them before considering the generic GetitemOp.
    const auto backend = construction_target_backend(x);
    if (backend == BackendId::Cuda || !gather_bindings_match(backend_name(backend)))
        return not_implemented();
    PyObjHolder method;
    method.obj = PyObject_GetAttrString(self, "getitem");
    if (!method.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
        PyErr_Clear();
        return not_implemented();
    }
    if (!PyMethod_Check(method.obj) || PyMethod_GET_FUNCTION(method.obj) != gather_getitem_owner
            || PyMethod_GET_SELF(method.obj) != self) return not_implemented();

    std::unique_ptr<PyTensorFrontendScope> outer;
    if (frontend != Py_None)
        outer.reset(new PyTensorFrontendScope(reinterpret_cast<PyTypeObject*>(frontend)));
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    x = data_holder->grad_input();
    ids = index_holder->grad_input();
    VarSlices slices(ndim);
    for (int d = 0; d < ndim; ++d) {
        if (d == axis) slices.slices[d].set_var(ids);
        else slices.slices[d].set_str("i" + S(d));
    }
    return to_py_object<VarHolder*>(new VarHolder(make_rocm_getitem(x, move(slices))));
}

void scatter_add_bind(PyObject* bindings, PyObject* types, PyObject* setitem_owner) {
    if (!PyTuple_CheckExact(bindings) || !PyTuple_CheckExact(types) || !PyCallable_Check(setitem_owner))
        throw std::invalid_argument("invalid scatter dispatcher bindings");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* row = PyTuple_GET_ITEM(bindings, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3
                || !PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(row, 1)))
            throw std::invalid_argument("invalid scatter dispatcher binding");
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2
                || !PyType_Check(PyTuple_GET_ITEM(row, 0))
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
            throw std::invalid_argument("invalid scatter tensor type");
        auto* attrs = PyTuple_GET_ITEM(row, 1);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(attrs); ++j) {
            auto* attr = PyTuple_GET_ITEM(attrs, j);
            if (!PyTuple_CheckExact(attr) || PyTuple_GET_SIZE(attr) != 2
                    || !PyUnicode_CheckExact(PyTuple_GET_ITEM(attr, 0)))
                throw std::invalid_argument("invalid scatter tensor attribute");
        }
    }
    Py_INCREF(bindings);
    Py_INCREF(types);
    Py_INCREF(setitem_owner);
    Py_XDECREF(scatter_add_bindings);
    Py_XDECREF(scatter_add_types);
    Py_XDECREF(scatter_add_setitem_owner);
    scatter_add_bindings = bindings;
    scatter_add_types = types;
    scatter_add_setitem_owner = setitem_owner;
}

PyObject* jt_scatter_add_update(PyObject* self, PyObject* dim, PyObject* index, PyObject* src) {
    if (!scatter_add_bindings || !scatter_add_types || !scatter_add_setitem_owner
            || !PyLong_CheckExact(dim) || !PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || Py_TYPE(self) != Py_TYPE(index) || Py_TYPE(self) != Py_TYPE(src)
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index)
            || !GET_INITED_FLAG(VarHolder, 1, src)) return not_implemented();
    auto* data = GET_RAW_PTR(VarHolder, self);
    auto* ids = GET_RAW_PTR(VarHolder, index);
    auto* values = GET_RAW_PTR(VarHolder, src);
    Var* x = data->var;
    Var* i = ids->var;
    Var* y = values->var;
    if (!x->shape.size() || x->num <= 0 || i->num <= 0 || y->num != i->num
            || y->shape != i->shape || i->shape.size() != x->shape.size()
            || x->dtype() != y->dtype()
            || (i->dtype() != ns_int32 && i->dtype() != ns_int64)) return not_implemented();
    int overflow = 0;
    int64 axis = PyLong_AsLongLongAndOverflow(dim, &overflow);
    if (PyErr_Occurred()) return nullptr;
    int rank = x->shape.size();
    if (overflow || axis < -rank || axis >= rank) return not_implemented();
    if (axis < 0) axis += rank;
    for (int d = 0; d < rank; ++d)
        if (d != axis && i->shape[d] > x->shape[d]) return not_implemented();
    const auto& place = x->placement;
    if (!place.explicit_backend || place.device.backend != BackendId::Rocm
            || place.device.index != current_device()) return not_implemented();
    for (auto* v : {i, y}) {
        const auto& p = v->placement;
        if (!p.explicit_backend || p.device.backend != place.device.backend
                || p.device.index != place.device.index) return not_implemented();
    }
    PyObjHolder frontend;
    frontend.obj = current_tensor_frontend_type();
    PyObject* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
    if (frontend.obj != native && frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(self)))
        return not_implemented();
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(scatter_add_bindings); ++j) {
        auto* row = PyTuple_GET_ITEM(scatter_add_bindings, j);
        if (PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1))
                != PyTuple_GET_ITEM(row, 2)) return not_implemented();
    }
    if (kernel_op_registered("tensor.scatter")) return not_implemented();
    for (auto* t : {self, index, src}) {
        if (!bound_tensor_type_unchanged(t, scatter_add_types)) return not_implemented();
        if (Py_TYPE(t) != &PyjtVarHolder.ht_type && rank == 1) {
            int scalar = gather_logical_scalar(t);
            if (scalar < 0) return nullptr;
            if (scalar) return not_implemented();
        }
    }
    PyObjHolder method;
    method.obj = PyObject_GetAttrString(self, "setitem");
    if (!method.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
        PyErr_Clear();
        return not_implemented();
    }
    if (!PyMethod_Check(method.obj) || PyMethod_GET_FUNCTION(method.obj) != scatter_add_setitem_owner
            || PyMethod_GET_SELF(method.obj) != self) return not_implemented();
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarSlices slices(rank);
    i = ids->grad_input();
    for (int d = 0; d < rank; ++d) {
        if (d == axis) slices.slices[d].set_var(i);
        else slices.slices[d].set_str("i" + S(d));
    }
    return to_py_object<VarHolder*>(new VarHolder(
        make_rocm_setitem(data->grad_input(), move(slices), values->grad_input(), ns_add)));
}

void clamp_tensor_bind(PyObject* bindings, PyObject* types) {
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

} // namespace jittor
