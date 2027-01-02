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
    return acl_registry.gather && acl_dispatch_owners_unchanged();
}
} // namespace

bool ordinary_rocm_scatter(PyObject* x) {
    if (!compat_fast_detail::is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr
            || !bindings_match(scatter_owners)) return false;
    acl_registry.refresh();
    static auto* scatter_key = PyUnicode_InternFromString("scatter");
    return acl_registry.scatter && acl_dispatch_owners_unchanged()
        && method_matches(x, scatter_key, scatter_method_owner);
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

namespace compat_fast_detail {

PyObject* tracing_fn = nullptr;
PyObject* concat_fallback_fn = nullptr;
PyObject* concat_selector_state = nullptr;
PyObject* getitem_selector_state = nullptr;
#if PY_VERSION_HEX >= 0x03090000
PyObject* eager_tensor_type = nullptr;
#endif

bool concat_selector_unchanged() {
    if (!concat_fallback_fn || !concat_selector_state) return false;
    PyObject* owner = PyTuple_GET_ITEM(concat_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(concat_selector_state, 2);
    return PyDict_GetItemString(owner, "select_kernel") == PyTuple_GET_ITEM(concat_selector_state, 1)
        && PyDict_GetItemString(dispatch, "dispatch_context") == PyTuple_GET_ITEM(concat_selector_state, 3)
        && PyDict_GetItemString(dispatch, "_NATIVE_SELECT") == PyTuple_GET_ITEM(concat_selector_state, 4);
}

bool getitem_selector_unchanged() {
    if (!getitem_selector_state) return false;
    static PyObject* k_try_dispatch = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_select_kernel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dispatch_context = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_native_select = PyUnicode_InternFromString("_NATIVE_SELECT");
    PyObject* owner = PyTuple_GET_ITEM(getitem_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(getitem_selector_state, 2);
    return PyDict_GetItem(owner, k_try_dispatch) == PyTuple_GET_ITEM(getitem_selector_state, 1)
        && PyDict_GetItem(dispatch, k_select_kernel) == PyTuple_GET_ITEM(getitem_selector_state, 3)
        && PyDict_GetItem(dispatch, k_dispatch_context) == PyTuple_GET_ITEM(getitem_selector_state, 4)
        && PyDict_GetItem(dispatch, k_native_select) == PyTuple_GET_ITEM(getitem_selector_state, 5);
}

bool cached_retain_owner(PyTypeObject* type) {
    static PyTypeObject* last_type = nullptr;
    static bool last_retain = false;
    if (type == last_type) return last_retain;
    bool retain = false;
    if (type != &PyjtVarHolder.ht_type) {
        static PyObject* ownership = PyUnicode_InternFromString("_frontend_view_base_ownership");
        PyObjHolder requested(PyObject_GetAttr(reinterpret_cast<PyObject*>(type), ownership));
        if (!requested.obj) {
            PyErr_Clear();
        } else if (PyBool_Check(requested.obj)) {
            retain = requested.obj == Py_True;
        }
    }
    last_type = type;
    last_retain = retain;
    return retain;
}

PyObject* make_py_var_typed(PyTypeObject* vh_type, VarPtr&& vp, bool schedule_pending) {
    if (eager_param_type && vh_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        vh_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(std::move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    ptr->bind_python_owner(obj.obj, cached_retain_owner(vh_type));
    if (schedule_pending) schedule_pending_from_python(ptr);
    return obj.release();
}

} // namespace compat_fast_detail

void compat_fast_bind(PyObject* tracing, PyObject* concat_fallback, PyObject* selector_state,
                      PyObject* getitem_state) {
    using namespace compat_fast_detail;
    if (concat_fallback == Py_None) concat_fallback = nullptr;
    if (selector_state == Py_None) selector_state = nullptr;
    if (getitem_state == Py_None) getitem_state = nullptr;
    if (concat_fallback && !PyCallable_Check(concat_fallback))
        throw std::invalid_argument("concat continuation must be callable");
    if (selector_state && (!PyTuple_CheckExact(selector_state)
            || PyTuple_GET_SIZE(selector_state) != 5
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 2))))
        throw std::invalid_argument("invalid concat selector state");
    if (getitem_state && (!PyTuple_CheckExact(getitem_state)
            || PyTuple_GET_SIZE(getitem_state) != 6
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 2))))
        throw std::invalid_argument("invalid getitem selector state");
    Py_XINCREF(tracing);
    Py_XINCREF(concat_fallback);
    Py_XINCREF(selector_state);
    Py_XINCREF(getitem_state);
    Py_XDECREF(tracing_fn);
    Py_XDECREF(concat_fallback_fn);
    Py_XDECREF(concat_selector_state);
    Py_XDECREF(getitem_selector_state);
    tracing_fn = tracing;
    concat_fallback_fn = concat_fallback;
    concat_selector_state = selector_state;
    getitem_selector_state = getitem_state;
}

} // namespace jittor
