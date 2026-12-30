#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
#if defined(IS_ROCM) || defined(IS_ACL)
namespace {
// Reuse the ordinary gather shortcut's owners so that a custom selector,
// getitem implementation, or frontend type takes the existing fallback.
PyObject* gather_owners = nullptr;
PyObject* getitem_owner = nullptr;
PyObject* scatter_owners = nullptr;
PyObject* setitem_owner = nullptr;
PyObject* scatter_method_owner = nullptr;

// Registration, including scoped overrides and their restoration, advances
// the epoch. Cache only registry decisions, never tensor eligibility.
struct IndexRegistry {
    enum class Gather { Blocked, Empty, Axis };
    uint64_t epoch = 0;
    Gather gather = Gather::Blocked;
    bool scatter = false;

    void refresh() {
        auto current = kernel_registry_epoch();
        if (epoch == current) return;
        gather = Gather::Blocked;
#if defined(IS_ROCM)
        if (kernel_backend_has_no_candidates("tensor.getitem", "rocm")) {
            if (kernel_backend_has_no_candidates("tensor.gather", "rocm"))
                gather = Gather::Empty;
            else if (kernel_backend_sole_named_candidate(
                    "tensor.gather", "rocm", "jittor.backends.rocm.kernels",
                    "_core.axis_gather_gather", "_core.axis_gather_supported",
                    {ns_float16, ns_bfloat16, ns_float32, ns_int32, ns_int64}))
                gather = Gather::Axis;
        }
        scatter = kernel_backend_has_no_candidates("tensor.scatter", "rocm")
            && kernel_backend_has_no_candidates("tensor.setitem", "rocm");
#elif defined(IS_ACL)
        if (kernel_backend_sole_unconditional_named_candidate(
                "tensor.gather", "acl", "jittor.backends.acl.kernels.tensor", "gather_acl"))
            gather = Gather::Empty;
        scatter = kernel_backend_sole_unconditional_named_candidate(
            "tensor.scatter", "acl", "jittor.backends.acl.kernels.tensor", "scatter_acl");
#endif
        epoch = current;
    }
};
IndexRegistry registry;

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

bool axis_gather_candidate_matches(PyObject* x_obj, PyObject* index_obj) {
    if (!compat_fast_detail::is_plain_frontend_var(x_obj)
            || !compat_fast_detail::is_plain_frontend_var(index_obj)
            || !GET_INITED_FLAG(VarHolder, 1, x_obj)
            || !GET_INITED_FLAG(VarHolder, 1, index_obj)) return true;
    auto* x = GET_RAW_PTR(VarHolder, x_obj)->var;
    auto* idx = GET_RAW_PTR(VarHolder, index_obj)->var;
    if (!x || !idx) return true;
    const auto xd = x->dtype();
    const auto id = idx->dtype();
    const int nd = x->shape.size();
    const int64 last = idx->shape.size() ? idx->shape[idx->shape.size() - 1] : 0;
    return nd >= 2 && idx->num >= (1 << 14) && last >= 32 && last <= 2048
        && (xd == ns_float32 || xd == ns_float16 || xd == ns_bfloat16)
        && (id == ns_int32 || id == ns_int64);
}

bool ordinary_rocm_gather(PyObject* x, PyObject* index) {
    if (!gather_owners || !runtime_use_cuda() || !compat_fast_detail::is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr) return false;
    if (!bindings_match(gather_owners)) return false;
    registry.refresh();
    if (registry.gather == IndexRegistry::Gather::Blocked
            || (registry.gather == IndexRegistry::Gather::Axis && axis_gather_candidate_matches(x, index)))
        return false;
#if defined(IS_ACL)
    return true;
#else
    static auto* key = PyUnicode_InternFromString("getitem");
    return method_matches(x, key, getitem_owner);
#endif
}
} // namespace

bool ordinary_rocm_scatter(PyObject* x) {
    if (!compat_fast_detail::is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr
            || !bindings_match(scatter_owners)) return false;
#if defined(IS_ACL)
    registry.refresh();
    static auto* scatter_key = PyUnicode_InternFromString("scatter");
    return registry.scatter && method_matches(x, scatter_key, scatter_method_owner);
#else
    if (!runtime_use_cuda()) return false;
    registry.refresh();
    static auto* key = PyUnicode_InternFromString("setitem");
    return registry.scatter && method_matches(x, key, setitem_owner);
#endif
}
#endif

void gather_dispatch_bind(PyObject* bindings, PyObject* owner) {
    gather_fast_bind(bindings, owner);
#if defined(IS_ROCM) || defined(IS_ACL)
    Py_INCREF(bindings);
    Py_INCREF(owner);
    Py_XDECREF(gather_owners);
    Py_XDECREF(getitem_owner);
    gather_owners = bindings;
    getitem_owner = owner;
    // The advanced indexing module is already loaded at this installation
    // boundary. Its scatter owners are captured before user overrides.
    auto* modules = PyImport_GetModuleDict();
    auto* advanced = PyDict_GetItemString(modules, "jittor.ops.advanced_indexing");
    auto* indexing = PyDict_GetItemString(modules, "jittor.ops.indexing");
    auto* scatter = advanced ? PyDict_GetItemString(PyModule_GetDict(advanced), "_rocm_scatter_bindings") : nullptr;
    auto* setitem = indexing ? PyDict_GetItemString(PyModule_GetDict(indexing), "var_setitem") : nullptr;
    auto* scatter_method = advanced ? PyDict_GetItemString(PyModule_GetDict(advanced), "scatter") : nullptr;
    Py_XINCREF(scatter);
    Py_XINCREF(setitem);
    Py_XINCREF(scatter_method);
    Py_XDECREF(scatter_owners);
    Py_XDECREF(setitem_owner);
    Py_XDECREF(scatter_method_owner);
    scatter_owners = scatter;
    setitem_owner = setitem;
    scatter_method_owner = scatter_method;
    registry.epoch = 0;
#endif
}

PyObject* gather_dispatch(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend) {
#if defined(IS_ROCM) || defined(IS_ACL)
    int64 axis;
    if (compat_fast_detail::exact_int(dim, axis) && ordinary_rocm_gather(self, index)) {
        PyObjHolder active(current_tensor_frontend_type());
        const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(self));
        auto* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
        if (frontend == Py_None ? (active.obj == type || (type == native && active.obj == native))
                                : (type == frontend && (active.obj == native || active.obj == frontend))) {
#ifdef IS_ROCM
            auto* result = rocm_eager_gather(self, axis, index);
#else
            auto* result = acl_eager_gather_py(self, axis, index);
#endif
            if (!result || result != Py_None) return result;
            Py_DECREF(result);
        }
    }
    if (PyErr_Occurred()) return nullptr;
#endif
    return jt_gather(self, dim, index, frontend);
}
} // namespace jittor
