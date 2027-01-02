#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
#if defined(IS_ACL)
namespace {
PyObject* gather_owners = nullptr;
PyObject* scatter_owners = nullptr;
PyObject* scatter_method_owner = nullptr;

struct AclIndexRegistry {
    uint64_t epoch = 0;
    bool gather = false;
    bool scatter = false;

    void refresh() {
        auto current = kernel_registry_epoch();
        if (epoch == current) return;
        gather = kernel_backend_sole_unconditional_named_candidate(
            "tensor.gather", "acl", "jittor.backends.acl.kernels.tensor", "gather_acl");
        scatter = kernel_backend_sole_unconditional_named_candidate(
            "tensor.scatter", "acl", "jittor.backends.acl.kernels.tensor", "scatter_acl");
        epoch = current;
    }
};
AclIndexRegistry acl_registry;

bool bindings_match(PyObject* bindings) {
    if (!bindings) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* owner = PyTuple_GET_ITEM(bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(owner, 0), PyTuple_GET_ITEM(owner, 1))
                != PyTuple_GET_ITEM(owner, 2)) return false;
    }
    return true;
}

bool method_matches(PyObject* x, PyObject* key, PyObject* owner) {
    if (!key || !owner || _PyType_Lookup(Py_TYPE(x), key) != owner) return false;
    auto** dict = _PyObject_GetDictPtr(x);
    return !dict || !*dict || !PyDict_GetItem(*dict, key);
}

bool ordinary_acl_gather(PyObject* x) {
    if (!gather_owners || !runtime_use_cuda() || !compat_fast_detail::is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr) return false;
    if (!bindings_match(gather_owners)) return false;
    acl_registry.refresh();
    return acl_registry.gather;
}
} // namespace

bool ordinary_rocm_scatter(PyObject* x) {
    if (!compat_fast_detail::is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr
            || !bindings_match(scatter_owners)) return false;
    acl_registry.refresh();
    static auto* scatter_key = PyUnicode_InternFromString("scatter");
    return acl_registry.scatter && method_matches(x, scatter_key, scatter_method_owner);
}
#endif

void gather_dispatch_bind(PyObject* bindings, PyObject* owner) {
    gather_fast_bind(bindings, owner);
    backend_eager_gather_bind(bindings, owner);
#if defined(IS_ACL)
    Py_INCREF(bindings);
    Py_XDECREF(gather_owners);
    gather_owners = bindings;
    auto* modules = PyImport_GetModuleDict();
    auto* advanced = PyDict_GetItemString(modules, "jittor.ops.advanced_indexing");
    auto* scatter = advanced ? PyDict_GetItemString(PyModule_GetDict(advanced), "_rocm_scatter_bindings") : nullptr;
    auto* scatter_method = advanced ? PyDict_GetItemString(PyModule_GetDict(advanced), "scatter") : nullptr;
    Py_XINCREF(scatter);
    Py_XINCREF(scatter_method);
    Py_XDECREF(scatter_owners);
    Py_XDECREF(scatter_method_owner);
    scatter_owners = scatter;
    scatter_method_owner = scatter_method;
    acl_registry.epoch = 0;
#endif
}

PyObject* gather_dispatch(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend) {
    if (PyObject* fast = try_backend_eager_gather(self, dim, index, frontend))
        return fast;
    if (PyErr_Occurred()) return nullptr;
#if defined(IS_ACL)
    int64 axis;
    if (compat_fast_detail::exact_int(dim, axis) && ordinary_acl_gather(self)) {
        PyObjHolder active(current_tensor_frontend_type());
        const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(self));
        auto* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
        if (frontend == Py_None ? (active.obj == type || (type == native && active.obj == native))
                                : (type == frontend && (active.obj == native || active.obj == frontend))) {
            auto* result = acl_eager_gather_py(self, axis, index);
            if (!result || result != Py_None) return result;
            Py_DECREF(result);
        }
    }
    if (PyErr_Occurred()) return nullptr;
#endif
    return jt_gather(self, dim, index, frontend);
}
} // namespace jittor
