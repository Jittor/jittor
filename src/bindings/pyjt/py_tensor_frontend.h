#pragma once

#include <Python.h>
#include "core/common.h"
#include "runtime/tensor_placement.h"
#include "runtime/float32_precision.h"

namespace jittor {

// Returns a new reference; absent an explicit frontend, this is native Var.
EXTERN_LIB PyObject* current_tensor_frontend_type();

// Register an actual wrapper, including optional GC-visible view-root
// ownership explicitly requested by its frontend type.
EXTERN_LIB void bind_python_tensor_owner(PyObject* object);

// Fast wrap type lookup for a plain frontend instance: returns an explicit
// active frontend context type if set, otherwise Py_TYPE(self) (new ref).
EXTERN_LIB PyObject* fast_wrap_plain_frontend_type(PyObject* self);

// @pyjt(_set_tensor_frontend_type)
PyObject* set_tensor_frontend_type(PyObject* type);

// @pyjt(_reset_tensor_frontend_type)
void reset_tensor_frontend_type(PyObject* token);

// Construction-only placement override; independent of Runtime execution flags.
// @pyjt(_set_tensor_placement)
PyObject* set_tensor_placement_context(int backend, int device=0);
// @pyjt(_reset_tensor_placement)
void reset_tensor_placement_context(PyObject* token);

// Nested module calls often already have the requested context. In that
// case these return its value as the saved state and restore it only when
// the module changed it.
PyObject* enter_module_tensor_type(PyObject* type);
void leave_module_tensor_type(PyObject* saved);
PyObject* enter_module_tensor_placement(int backend, int device);
void leave_module_tensor_placement(PyObject* saved);
// The placement native constructors (`jt.empty`, `jt.array`, `jt.zeros`)
// stamp on the Vars they build. `_set_tensor_placement` only reaches Vars
// built by a binding inside a frontend scope; outside one -- a native
// `zeros_like` of an explicitly placed tensor -- a constructor read this and
// nothing else, so the result followed the Runtime instead of the reference.
// Returns the previous placement for `_restore_construction_placement`.
// @pyjt(_set_construction_placement)
PyObject* set_construction_placement(int backend, int device=0);
// @pyjt(_restore_construction_placement)
void restore_construction_placement(PyObject* previous);
// The placement the caller asked for, as (backend, index), or None when the
// caller asked for nothing. A `*_like` default reads it so that an explicit
// request outranks the reference tensor's own device.
// @pyjt(_current_tensor_placement)
PyObject* current_tensor_placement_request();

// The same request for native code, not explicit when there is none. A
// binding applies it only inside the frontend scope it enters, which only a
// binding that takes or returns a Var does; one that takes neither (the
// native kernel selector) reads it here.
TensorPlacement frontend_placement_request();

// A frontend type's policies -- its autograd bits and its float32 precision
// tiers -- are read from Python once and kept until this is called. The
// Python side calls it whenever one of them changes (the CUDA runtime state's
// precision fields); see apply_policy.
// @pyjt(_invalidate_frontend_policies)
void invalidate_frontend_policies();

// The float32 precision tiers of a frontend type, from the same cache the
// scopes below read; false when the type publishes none.
bool frontend_precision_tiers(PyObject* type, int& matmul, int& cudnn);

// @pyjt(_set_float32_precision)
PyObject* set_float32_precision_context(int matmul, int cudnn);
// @pyjt(_reset_float32_precision)
void reset_float32_precision_context(PyObject* token);

// Enter and leave the Torch Python frontend's construction scope in two
// binding calls. The resolver still owns Python device/default semantics.
// @pyjt(_enter_tensor_frontend_scope)
PyObject* enter_tensor_frontend_scope(PyObject* type, PyObject* resolve_placement,
                                      PyObject* args, bool stop, bool preserve);
// @pyjt(_leave_tensor_frontend_scope)
void leave_tensor_frontend_scope(PyObject* token);

// Returns true when `tf` (from `_PyType_Lookup(type, "__torch_function__")`)
// is absent, None, or the canonical disabled Torch hook (wrapped in an exact
// built-in `staticmethod` or bound directly). Rejects any user override,
// subclass hook, custom descriptor, or mutated sentinel.
inline bool is_disabled_torch_function_descriptor(PyObject* tf) {
    if (!tf || tf == Py_None) return true;
    static PyObject* cached_disabled_fn = nullptr;
    if (!cached_disabled_fn) {
        static PyObject* k_mod = PyUnicode_InternFromString("jittor.compat.torch.installers.cuda.api");
        static PyObject* k_attr = PyUnicode_InternFromString("_api_c_mod__disabled_torch_function_impl");
        PyObject* mods = PyImport_GetModuleDict();
        if (mods && k_mod && k_attr) {
            if (PyObject* mod = PyDict_GetItem(mods, k_mod)) {
                if (PyObject* fn = PyObject_GetAttr(mod, k_attr)) {
                    cached_disabled_fn = fn; // process-lifetime sentinel reference
                } else {
                    PyErr_Clear();
                }
            }
        }
    }
    if (!cached_disabled_fn) return false;
    if (tf == cached_disabled_fn) return true;
    if (Py_TYPE(tf) == &PyStaticMethod_Type) {
        static PyObject* k_func = PyUnicode_InternFromString("__func__");
        if (!k_func) return false;
        PyObject* fn = PyObject_GetAttr(tf, k_func);
        if (!fn) {
            PyErr_Clear();
            return false;
        }
        const bool match = (fn == cached_disabled_fn);
        Py_DECREF(fn);
        return match;
    }
    return false;
}

// Generated binding scopes infer a frontend only when none is already active.
// A plain native Var never overrides its caller's explicit frontend choice.
class PyTensorFrontendScope {
    PyObject* token_ = nullptr;
    int previous_policy_ = -1;
    TensorPlacement previous_placement_;
    bool restore_placement_ = false;
    Float32PrecisionPolicy previous_precision_;
    bool restore_precision_ = false;
    void apply_policy(PyObject* type, PyObject* candidate=nullptr);
    void restore() noexcept;
    void select(PyObject* self, PyObject** args, int64 count, bool scan_sequences);
public:
    PyTensorFrontendScope();
    explicit PyTensorFrontendScope(PyObject* candidate);
    explicit PyTensorFrontendScope(PyTypeObject* type);
    PyTensorFrontendScope(PyObject* self, PyObject** args, int64 count,
                          bool scan_sequences = false);
    ~PyTensorFrontendScope() noexcept;
    PyTensorFrontendScope(const PyTensorFrontendScope&) = delete;
    PyTensorFrontendScope& operator=(const PyTensorFrontendScope&) = delete;
};

} // namespace jittor
