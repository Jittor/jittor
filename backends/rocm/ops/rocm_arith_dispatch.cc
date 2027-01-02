// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef IS_ROCM
#include "bindings/pyjt/py_fast_eager_internal.h"
#include "bindings/pyjt/py_rope_provenance.h"

namespace jittor {
namespace rocm_arith {
namespace {

using namespace compat_fast_detail;

#if PY_VERSION_HEX >= 0x03090000

PyObject* rocm_cat_checks = nullptr;
PyObject* rocm_cat_provider = nullptr;
PyObject* rocm_cat_supports = nullptr;
PyObject* rocm_cat_slots = nullptr;
unsigned int rocm_cat_type_version = 0;

inline bool eager_rocm_arithmetic(PyObject* autocast_order, uint64 binding_thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg && runtime_use_cuda()
        && accelerator_backend_id() == BackendId::Rocm
        && autocast_order != nullptr
        && PyThreadState_GetID(PyThreadState_Get()) == binding_thread
        && !PyList_GET_SIZE(autocast_order)
        && !graph_capture_active() && !state_capture_active() && !step_trace_active();
}

bool rocm_cat_type_match(PyObject* obj) {
    auto* type = Py_TYPE(obj);
    auto** dict = _PyObject_GetDictPtr(obj);
    bool empty = !dict || !*dict || !PyDict_GET_SIZE(*dict);
    if (empty && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && rocm_cat_type_version == type->tp_version_tag)
        return true;
    if (!rocm_cat_slots) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rocm_cat_slots); ++i) {
        auto* slot = PyTuple_GET_ITEM(rocm_cat_slots, i);
        auto* name = PyTuple_GET_ITEM(slot, 0);
        auto* expected = PyTuple_GET_ITEM(slot, 1);
        if (!empty && PyDict_GetItem(*dict, name)) return false;
        auto* actual = _PyType_Lookup(type, name);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
    }
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        rocm_cat_type_version = type->tp_version_tag;
    return true;
}

void bind_neox_rope_cat_impl(PyObject* source) {
    for (int i : {1, 2}) {
        auto* checks = PyTuple_GET_ITEM(source, i);
        USER_CHECK(PyTuple_CheckExact(checks)) << "invalid RoPE owner checks";
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(checks); ++j) {
            auto* row = PyTuple_GET_ITEM(checks, j);
            USER_CHECK(PyTuple_CheckExact(row) && PyTuple_GET_SIZE(row) == 3
                && PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))) << "invalid RoPE owner";
        }
    }
    set_rocm_rope_checks(PyTuple_GET_ITEM(source, 1));
    assign_py_ref(rocm_cat_checks, PyTuple_GET_ITEM(source, 2));
    assign_py_ref(rocm_cat_provider, PyTuple_GET_ITEM(source, 3));
    assign_py_ref(rocm_cat_supports, PyTuple_GET_ITEM(source, 4));
    auto* slots = PyTuple_GET_ITEM(source, 5);
    USER_CHECK(PyTuple_CheckExact(slots)) << "invalid concat slots";
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(slots); ++i) {
        auto* slot = PyTuple_GET_ITEM(slots, i);
        USER_CHECK(PyTuple_CheckExact(slot) && PyTuple_GET_SIZE(slot) == 2
            && PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0))) << "invalid concat slot";
    }
    assign_py_ref(rocm_cat_slots, slots);
    rocm_cat_type_version = 0;
}

PyObject* try_plain_binary_impl(
        PyObject* self, PyObject* other, int code,
        PyObject* autocast_order, uint64 binding_thread,
        PyObject* ext_mutable_key, PyObject* rotate_half_key,
        PyObject* const* add_offers, PyObject* const* mul_offers) {
    if (accelerator_backend_id() != BackendId::Rocm || !runtime_use_cuda()
            || !runtime_flag_no_grad() || keep_graph || amp_reg
            || !autocast_order || PyList_GET_SIZE(autocast_order)
            || PyThreadState_GetID(PyThreadState_Get()) != binding_thread
            || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other))
        return nullptr;
    for (auto* obj : {self, other}) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (dict && *dict && PyDict_GET_SIZE(*dict)
                && !(PyDict_GET_SIZE(*dict) == 1
                    && PyDict_GetItem(*dict, ext_mutable_key) == Py_True))
            return nullptr;
    }
    static unsigned int clean_version = 0;
    if (!type_has_no_class_fusion_offers(
            Py_TYPE(self), clean_version, add_offers, mul_offers, rotate_half_key))
        return nullptr;
    GraphEntryScope entry{true};
    auto* a = GET_RAW_PTR(VarHolder, self)->var;
    auto* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!is_floating(a->dtype()) || a->dtype() != b->dtype()
            || !a->placement.explicit_backend || a->placement != b->placement
            || a->placement.device.backend != BackendId::Rocm)
        return nullptr;
    PyObjHolder res(fast_binary(self, other, code));
    if (!res.obj || res.obj == Py_None) return nullptr;
    return res.release();
}

bool eager_binary_ready_impl(
        PyObject* self, PyObject* other,
        PyObject* autocast_order, uint64 binding_thread) {
    return eager_rocm_arithmetic(autocast_order, binding_thread)
        && rocm_rope_owners_match()
        && Py_TYPE(other) == Py_TYPE(self)
        && GET_INITED_FLAG(VarHolder, 1, self)
        && GET_INITED_FLAG(VarHolder, 1, other);
}

bool check_binary_offers_admitted_impl(
        PyObject* self, PyObject* other,
        PyObject* rotate_half_key, PyObject* rope_sin_key,
        PyObject* const* add_offers, PyObject* const* mul_offers) {
    static PyObject* k_rot_stamp = PyUnicode_InternFromString("_jt_rotate_half_stamp");
    static PyObject* k_sin_stamp = PyUnicode_InternFromString("_jt_rope_sin_stamp");
    auto admitted = [&](PyObject* obj) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (!dict || !*dict) return true;
        PyObject* d = *dict;
        const Py_ssize_t sz = PyDict_GET_SIZE(d);
        if (sz == 0) return true;
        Py_ssize_t allowed = 0;
        if (PyDict_GetItem(d, rotate_half_key)) {
            ++allowed;
            if (k_rot_stamp && PyDict_GetItem(d, k_rot_stamp)) ++allowed;
        }
        if (PyDict_GetItem(d, rope_sin_key)) {
            ++allowed;
            if (k_sin_stamp && PyDict_GetItem(d, k_sin_stamp)) ++allowed;
        }
        return allowed == sz;
    };
    if (!admitted(self) || !admitted(other)) return false;
    static unsigned int rocm_clean_ver = 0;
    return type_has_no_class_fusion_offers(
        Py_TYPE(self), rocm_clean_ver, add_offers, mul_offers, rotate_half_key);
}

PyObject* try_eager_cat_impl(
        PyObject* tensors, PyTypeObject* type, int64 axis,
        PyObject* autocast_order, uint64 binding_thread) {
    if (!eager_rocm_arithmetic(autocast_order, binding_thread) || !rocm_rope_owners_match())
        return not_implemented();
    GraphEntryScope entry{true};
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
    auto** items = PySequence_Fast_ITEMS(tensors);
    bool plain = count == 2
        && kernel_backend_has_no_candidates("tensor.cat_exclusive_cumprod", "rocm")
        && !kernel_op_registered("tensor.setitem");
    for (Py_ssize_t i = 0; plain && i < count; ++i) {
        if (Py_TYPE(items[i]) != type || !GET_INITED_FLAG(VarHolder, 1, items[i])
                || type->tp_getattro != PyObject_GenericGetAttr
                || !rocm_cat_type_match(items[i])) {
            plain = false;
            break;
        }
        plain = same_accelerator_placement(GET_RAW_PTR(VarHolder, items[0])->var,
                                           GET_RAW_PTR(VarHolder, items[i])->var);
    }
    if (!plain || !owners_match(rocm_cat_checks) || !concat_selector_unchanged())
        return not_implemented();

    VarPtr source;
    if (axis == -1 || axis == 3) {
        Var* negative = GET_RAW_PTR(VarHolder, items[0])->var;
        Var* positive = GET_RAW_PTR(VarHolder, items[1])->var;
        if (can_read_original_storage(negative) && can_read_original_storage(positive))
            source = matching_rotate_half_source_owned(negative, positive, 3);
        if (source && (source->dtype() != negative->dtype()
                || source->dtype() != positive->dtype()
                || !same_accelerator_placement(source.ptr, positive)))
            source = nullptr;
    }

    auto* a = GET_RAW_PTR(VarHolder, items[0])->var;
    auto* b = GET_RAW_PTR(VarHolder, items[1])->var;
    if ((!a->is_finished() || !b->is_finished())
            && kernel_is_sole_provider("tensor.concat", "rocm",
                rocm_cat_provider, rocm_cat_supports, a->dtype())) {
        PyObjHolder out;
        if (source) {
            out.assign(eager_rotate_half(items[1], source.ptr));
            if (!out.obj) return nullptr;
            if (out.obj != Py_NotImplemented) return out.release();
        }
        out.assign(fast_cat(tensors, axis));
        if (!out.obj) return nullptr;
        if (out.obj != Py_NotImplemented && is_var(out.obj)) {
            if (!GET_RAW_PTR(VarHolder, out.obj)->var->is_stop_grad())
                GET_RAW_PTR(VarHolder, out.obj)->stop_grad();
            if ((axis == -1 || axis == 3)
                    && GET_RAW_PTR(VarHolder, out.obj)->var->shape.size() == 4) {
                PyObjHolder original(rotate_half_source(items[0], items[1], 3));
                if (!original.obj) return nullptr;
                if (original.obj != Py_None
                        && !set_rotate_half_tags(out.obj, original.obj, false))
                    return nullptr;
            }
            return out.release();
        }
        if (out.obj != Py_NotImplemented) return out.release();
    }
    return not_implemented();
}

bool try_fresh_copy_impl(PyObject* dst_obj, PyObject* src_obj) {
#if !defined(IS_COREX)
    return try_rocm_fresh_copy(dst_obj, src_obj);
#else
    (void)dst_obj;
    (void)src_obj;
    return false;
#endif
}

struct RocmArithHooksRegistrar {
    RocmArithHooksRegistrar() {
        RocmArithHooks hooks = {};
        hooks.bind_neox_rope_cat = bind_neox_rope_cat_impl;
        hooks.try_plain_binary = try_plain_binary_impl;
        hooks.eager_binary_ready = eager_binary_ready_impl;
        hooks.check_binary_offers_admitted = check_binary_offers_admitted_impl;
        hooks.try_eager_cat = try_eager_cat_impl;
        hooks.try_fresh_copy = try_fresh_copy_impl;
        register_rocm_arith_hooks(hooks);
    }
};

RocmArithHooksRegistrar g_rocm_arith_hooks_registrar;

#endif // PY_VERSION_HEX >= 0x03090000

} // namespace
} // namespace rocm_arith
} // namespace jittor
#endif // IS_ROCM
