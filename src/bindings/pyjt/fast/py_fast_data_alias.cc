#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
using namespace compat_fast_detail;
namespace {
const char* data_keys[] = {
    "__getattribute__", "__getattr__", "__setattr__", "_torch_0d",
    "_torch_wrapper_meta", "_jittor_torch_meta", "_torch_shared_memory_handle",
    "_torch_shared_memory_spec", "_torch_shared_memory_view_owner", "_view_base_object"
};

// Parameter keeps its private meta flag in a slot so loaders can reuse its
// public __dict__ as constructor kwargs. Only inspect the original CPython
// member descriptor: a property or a changed descriptor needs Python lookup.
bool inactive_meta_slot(PyObject* value, PyObject* descriptor, PyObject* key) {
    if (Py_TYPE(descriptor) != &PyMemberDescr_Type
            || PyDescr_TYPE(descriptor) != Py_TYPE(value)) return false;
    PyObjHolder marker;
    marker.obj = PyObject_GenericGetAttr(value, key);
    if (marker.obj) return marker.obj == Py_False || marker.obj == Py_None;
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return false;
    PyErr_Clear();  // An ordinary materialized parameter has an unset slot.
    return true;
}

bool plain_data_holder(PyObject* context, PyObject* value) {
    PyObject* records = PyTuple_GET_ITEM(context, 0);
    PyObject* keys = PyTuple_GET_ITEM(context, 2);
    PyObject* descriptors = nullptr;
    for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(records); ++i) {
        PyObject* record = PyTuple_GET_ITEM(records, i);
        if (reinterpret_cast<PyObject*>(Py_TYPE(value)) == PyTuple_GET_ITEM(record, 0)) {
            descriptors = PyTuple_GET_ITEM(record, 1);
            break;
        }
    }
    if (!descriptors || !is_var(value)) return false;
    // The native meta flag also covers tensors without a Python marker.
    auto* holder = GET_RAW_PTR(VarHolder, value);
    if (!holder->var || holder->is_meta()) return false;
    for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(keys); ++i) {
        PyObject* key = PyTuple_GET_ITEM(keys, i);
        PyObject* actual = _PyType_Lookup(Py_TYPE(value), key);
        PyObject* expected = PyTuple_GET_ITEM(descriptors, i);
        if (actual != (expected == Py_Ellipsis ? nullptr : expected)) return false;
        // Private descriptors need their Python lookup semantics. Plain None
        // defaults and the false meta flag are equivalent to an absent key.
        if (i<4 || i>=9 || !actual || actual==Py_None) continue;
        if (i==5 && (actual==Py_False || inactive_meta_slot(value, actual, key))) continue;
        return false;
    }
    if (_PyType_Lookup(Py_TYPE(value), PyTuple_GET_ITEM(keys, 9))
            != _PyType_Lookup(&PyjtVarHolder.ht_type, PyTuple_GET_ITEM(keys, 9))) return false;
    PyObject** slot = _PyObject_GetDictPtr(value);
    PyObject* dict = slot ? *slot : nullptr;
    if (dict) {
        Py_ssize_t position = 0;
        PyObject *key, *item;
        // A non-string key can run Python __eq__ during a dictionary probe.
        // Keep those lookups on the Python path, outside the graph lock.
        while (PyDict_Next(dict, &position, &key, &item))
            if (!PyUnicode_CheckExact(key)) return false;
        for (int i=4; i<9; ++i) {
            PyObject* marker = PyDict_GetItem(dict, PyTuple_GET_ITEM(keys, i));
            if (marker && marker!=Py_None && !(i==5 && marker==Py_False))
                return false;
        }
    }
    if (dict && PyDict_GetItem(dict, PyTuple_GET_ITEM(keys, 9))) return false;
    return true;
}

PyObject* plain_metadata_call(PyObject* context, PyObject* value) {
    try {
        GraphEntryScope entry{true};
        PyObjHolder parent;
        PyObject* current = value;
        for (int depth=0; ; ++depth) {
            if (depth==64 || !plain_data_holder(context, current)) {
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_FALSE;
            }
            PyObjHolder next(GET_RAW_PTR(VarHolder, current)->view_base_object());
            if (next.obj == Py_None) Py_RETURN_TRUE;
            // PyObjHolder::assign adopts once; swap releases each previous
            // parent rather than losing its owned reference on traversal.
            std::swap(parent.obj, next.obj);
            current = parent.obj;
        }
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyMethodDef plain_metadata_def = {
    "_plain_data_metadata", plain_metadata_call, METH_O,
    "Whether an ordinary tensor and its view parents have no shared mapping."
};
} // namespace

PyObject* plain_data_metadata(PyObject* value) {
    static PyObject* key = PyUnicode_InternFromString("_torch_plain_data_metadata");
    if (!key) return nullptr;
    PyObject* predicate = _PyType_Lookup(Py_TYPE(value), key);
    if (!predicate || !PyCFunction_Check(predicate)
            || PyCFunction_GET_FUNCTION(predicate) != plain_metadata_call) Py_RETURN_FALSE;
    return plain_metadata_call(PyCFunction_GET_SELF(predicate), value);
}

PyObject* make_plain_data_metadata(PyObject* types) {
    if (!PyTuple_CheckExact(types)) {
        PyErr_SetString(PyExc_TypeError, "metadata predicate needs a tuple of tensor types");
        return nullptr;
    }
    PyObjHolder keys(PyTuple_New(sizeof(data_keys)/sizeof(data_keys[0])));
    PyObjHolder records(PyTuple_New(PyTuple_GET_SIZE(types)));
    if (!keys.obj || !records.obj) return nullptr;
    for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(keys.obj); ++i) {
        PyObject* key = PyUnicode_InternFromString(data_keys[i]);
        if (!key) return nullptr;
        PyTuple_SET_ITEM(keys.obj, i, key);
    }
    for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(types); ++i) {
        PyObject* type = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(type)) {
            PyErr_SetString(PyExc_TypeError, "data getter types must be classes");
            return nullptr;
        }
        PyObjHolder descriptors(PyTuple_New(PyTuple_GET_SIZE(keys.obj)));
        if (!descriptors.obj) return nullptr;
        for (Py_ssize_t j=0; j<PyTuple_GET_SIZE(keys.obj); ++j) {
            PyObject* descriptor = _PyType_Lookup(reinterpret_cast<PyTypeObject*>(type),
                                                PyTuple_GET_ITEM(keys.obj, j));
            if (!descriptor) descriptor = Py_Ellipsis;
            Py_INCREF(descriptor);
            PyTuple_SET_ITEM(descriptors.obj, j, descriptor);
        }
        PyObject* record = PyTuple_Pack(2, type, descriptors.obj);
        if (!record) return nullptr;
        PyTuple_SET_ITEM(records.obj, i, record);
    }
    // A tuple context is traversed by the builtin function's GC support, so
    // retaining the frontend type does not hide a property/type reference cycle.
    PyObjHolder context(PyTuple_Pack(3, records.obj, Py_None, keys.obj));
    return PyCFunction_NewEx(&plain_metadata_def, context.obj, nullptr);
}
} // namespace jittor
