#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
#if defined(IS_ROCM)
namespace {
// Reuse the ordinary gather shortcut's owners so that a custom selector,
// getitem implementation, or frontend type takes the existing fallback.
PyObject* gather_owners = nullptr;
PyObject* getitem_owner = nullptr;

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
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(gather_owners); ++i) {
        auto* owner = PyTuple_GET_ITEM(gather_owners, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(owner, 0), PyTuple_GET_ITEM(owner, 1))
                != PyTuple_GET_ITEM(owner, 2)) return false;
    }
    if (!kernel_backend_has_no_candidates("tensor.gather", "rocm")) {
        if (!kernel_backend_sole_named_candidate(
                "tensor.gather", "rocm", "jittor.backends.rocm.kernels", "_core.axis_gather_gather")
                || axis_gather_candidate_matches(x, index))
            return false;
    }
    if (!kernel_backend_has_no_candidates("tensor.getitem", "rocm")) return false;
    static auto* key = PyUnicode_InternFromString("getitem");
    if (!key || _PyType_Lookup(Py_TYPE(x), key) != getitem_owner) return false;
    auto** dict = _PyObject_GetDictPtr(x);
    return !dict || !*dict || !PyDict_GetItem(*dict, key);
}
} // namespace
#endif

void gather_dispatch_bind(PyObject* bindings, PyObject* owner) {
    gather_fast_bind(bindings, owner);
#ifdef IS_ROCM
    Py_INCREF(bindings);
    Py_INCREF(owner);
    Py_XDECREF(gather_owners);
    Py_XDECREF(getitem_owner);
    gather_owners = bindings;
    getitem_owner = owner;
#endif
}

PyObject* gather_dispatch(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend) {
#ifdef IS_ROCM
    int64 axis;
    if (compat_fast_detail::exact_int(dim, axis) && ordinary_rocm_gather(self, index)) {
        PyObjHolder active(current_tensor_frontend_type());
        const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(self));
        auto* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
        if (frontend == Py_None ? (active.obj == type || (type == native && active.obj == native))
                                : (type == frontend && (active.obj == native || active.obj == frontend))) {
            auto* result = rocm_eager_gather(self, axis, index);
            if (!result || result != Py_None) return result;
            Py_DECREF(result);
        }
    }
    if (PyErr_Occurred()) return nullptr;
#endif
    return jt_gather(self, dim, index, frontend);
}
} // namespace jittor
