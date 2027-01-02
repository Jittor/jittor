#include "bindings/pyjt/py_type_lifetime.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/var_holder.h"
#include "bindings/pyjt/py_converter.h"
#include <stdexcept>
#include <unordered_map>

namespace jittor {

EXTERN_LIB void register_cleanup_callback(void (*cb)());
extern PyHeapTypeObject PyjtVarHolder;

namespace {
struct Watch {
    PyObject* weak = nullptr;
    vector<void (*)(PyObject*)> forget;
};
// Guarded by the GIL.
std::unordered_map<PyObject*, Watch> watched;
PyObject* collected_callback = nullptr;
PyObject* canonical_size_type = nullptr;
bool shape_cleanup_registered = false;

void assign_shape_ref(PyObject*& slot, PyObject* value) {
    PyObject* next = (value && value != Py_None) ? value : nullptr;
    Py_XINCREF(next);
    PyObject* prev = slot;
    slot = next;
    Py_XDECREF(prev);
}

void cleanup_tensor_shape_descriptor() {
    if (!Py_IsInitialized()) return;
    PyGILState_STATE gstate = PyGILState_Ensure();
    assign_shape_ref(canonical_size_type, nullptr);
    PyGILState_Release(gstate);
}

PyObject* tensor_shape_get(PyObject* self, void* /*closure*/) {
    if (PREDICT_BRANCH_NOT_TAKEN(!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type))) {
        PyErr_SetString(PyExc_TypeError, "descriptor 'shape' requires a 'Tensor' object");
        return nullptr;
    }
    auto* size_tp = reinterpret_cast<PyTypeObject*>(canonical_size_type);
    if (PREDICT_BRANCH_NOT_TAKEN(!size_tp)) {
        PyErr_SetString(PyExc_RuntimeError, "Tensor.shape Size type is not initialized");
        return nullptr;
    }
    try {
        VarHolder* vh = GET_RAW_PTR(VarHolder, self);
        if (PREDICT_BRANCH_NOT_TAKEN(!vh || !vh->var)) {
            PyErr_SetString(PyExc_RuntimeError, "Tensor has no initialized VarHolder");
            return nullptr;
        }
        if (PREDICT_BRANCH_NOT_TAKEN(var_has_dynamic_shape(vh->var)))
            vh->resolve_dynamic_shape();
        const NanoVector& nv = vh->var->shape;
        Py_ssize_t n = static_cast<Py_ssize_t>(nv.size());
        PyObject* out = size_tp->tp_alloc(size_tp, n);
        if (PREDICT_BRANCH_NOT_TAKEN(!out)) return nullptr;
        auto* tup = reinterpret_cast<PyTupleObject*>(out);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyLong_FromLongLong(static_cast<long long>(nv[i]));
            if (PREDICT_BRANCH_NOT_TAKEN(!item)) {
                for (Py_ssize_t j = 0; j < i; ++j) {
                    Py_DECREF(tup->ob_item[j]);
                    tup->ob_item[j] = nullptr;
                }
                Py_DECREF(out);
                return nullptr;
            }
            PyTuple_SET_ITEM(out, i, item);
        }
        return out;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

PyGetSetDef tensor_shape_getset_def = {
    const_cast<char*>("shape"), tensor_shape_get, nullptr,
    const_cast<char*>("Tensor shape as torch.Size"), nullptr
};

PyObject* type_collected(PyObject*, PyObject* weak) {
    for (auto it = watched.begin(); it != watched.end(); ++it) {
        if (it->second.weak != weak) continue;
        PyObject* type = it->first;
        Watch watch = move(it->second);
        // Out of the table before the caches let go of what they hold, which
        // may collect another watched type.
        watched.erase(it);
        for (auto forget : watch.forget) forget(type);
        Py_DECREF(watch.weak);
        break;
    }
    Py_RETURN_NONE;
}

PyMethodDef collected_def = {"_type_collected", type_collected, METH_O, nullptr};
} // namespace

void on_type_collected(PyObject* type, void (*forget)(PyObject* type)) {
    if (!PyType_Check(type) || !PyType_HasFeature((PyTypeObject*)type, Py_TPFLAGS_HEAPTYPE))
        return;
    auto found = watched.find(type);
    if (found == watched.end()) {
        if (!collected_callback) {
            collected_callback = PyCFunction_New(&collected_def, nullptr);
            if (!collected_callback)
                throw std::runtime_error("cannot create the type collection callback");
        }
        PyObject* weak = PyWeakref_NewRef(type, collected_callback);
        if (!weak) throw std::runtime_error("cannot watch a type for collection");
        found = watched.emplace(type, Watch{weak, {}}).first;
    }
    for (auto known : found->second.forget)
        if (known == forget) return;
    found->second.forget.push_back(forget);
}

PyObject* make_tensor_shape_descriptor(PyObject* tensor_type, PyObject* size_type) {
    USER_CHECK(tensor_type && PyType_Check(tensor_type)) << "tensor_type must be a type";
    USER_CHECK(size_type && PyType_Check(size_type)
               && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(size_type), &PyTuple_Type))
        << "size_type must be a tuple subtype";
    if (!shape_cleanup_registered) {
        register_cleanup_callback(cleanup_tensor_shape_descriptor);
        shape_cleanup_registered = true;
    }
    assign_shape_ref(canonical_size_type, size_type);
    PyObject* descr = PyDescr_NewGetSet(
        reinterpret_cast<PyTypeObject*>(tensor_type), &tensor_shape_getset_def);
    if (!descr) throw std::runtime_error("cannot allocate Tensor.shape descriptor");
    return descr;
}

bool is_canonical_tensor_shape_descr(PyObject* descr) noexcept {
    return descr
        && Py_TYPE(descr) == &PyGetSetDescr_Type
        && reinterpret_cast<PyGetSetDescrObject*>(descr)->d_getset == &tensor_shape_getset_def;
}

} // jittor
