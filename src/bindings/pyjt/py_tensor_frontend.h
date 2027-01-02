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
EXTERN_LIB bool is_canonical_frontend_type(PyTypeObject* t);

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

// Same-device scopes return both reset tokens, None for a no-op, or
// NotImplemented to leave device switching and custom accessors to Python.
// @pyjt(_try_enter_device_scope_like)
PyObject* try_enter_device_scope_like(PyObject* reference, PyObject* prefer_reference);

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

// Bind the installed Torch frontend's canonical Tensor/Parameter/Buffer types,
// canonical disabled `__torch_function__` sentinel & owning module dict, and
// canonical `TensorObjectState` type (snapshotting its exact C slot descriptors).
// Passing None clears the corresponding slot. Returns a 9-tuple snapshot of the
// previous bindings (including the 3 exact prior slot descriptors) for
// `_restore_canonical_torch_frontend`.
// @pyjt(_bind_canonical_torch_frontend)
PyObject* bind_canonical_torch_frontend(PyObject* tensor_type, PyObject* param_type,
                                        PyObject* buffer_type, PyObject* disabled_tf_fn,
                                        PyObject* cuda_api_dict, PyObject* object_state_type);

// Restore the exact 9-slot canonical frontend snapshot returned by
// `_bind_canonical_torch_frontend` without re-reading class descriptors.
// @pyjt(_restore_canonical_torch_frontend)
void restore_canonical_torch_frontend(PyObject* snapshot);

// True only for exact native `jt.Var` or the exact installed canonical Torch
// `Tensor` (and, when `allow_param_and_buffer` is true, canonical `Parameter`
// or `Buffer`). Rejects all user subclasses regardless of copied class markers.
EXTERN_LIB bool is_canonical_plain_torch_type(PyTypeObject* type, bool allow_param_and_buffer);

// True when `_PyType_Lookup(type, "__torch_function__")` is absent, None, or
// the exact canonical disabled hook (either direct or wrapped in an exact
// built-in `staticmethod`) AND the owning module dict still maps to that exact
// sentinel. Never invokes user descriptors or properties.
EXTERN_LIB bool is_canonical_disabled_torch_function(PyTypeObject* type);

// C-level metaclass base for Torch Tensor/Parameter/Buffer types so class
// attribute lookups stay in C (zero Python frames on the common path) and C++
// fast paths can recognize canonical Tensor metaclasses via tp_getattro.
// @pyjt(_tensor_meta_base)
PyObject* tensor_meta_base();

// True when `fn` is the C tp_getattro of the canonical Tensor metaclass base.
EXTERN_LIB bool is_canonical_tensor_meta_getattro(getattrofunc fn);

// True when `meta` uses standard type attribute lookup (plain `type` or the
// canonical C Tensor metaclass base without Python __getattribute__/__getattr__).
EXTERN_LIB bool is_standard_meta_getattro(PyTypeObject* meta);

// Classification of a raw MRO `__torch_function__` / `__torch_dispatch__` hook
// without invoking arbitrary user descriptors (`__get__`).
enum class TorchHookKind : uint8_t {
    Absent = 0,                 // Attribute not found in MRO
    Disabled = 1,               // Explicit None, staticmethod(None) (matching Python resolved None), or canonical disabled sentinel
    CanonicalTensorDefault = 2, // Exact canonical Tensor's live _tensor_torch_function classmethod
    ActiveStatic = 3,           // Plain function/CFunction or staticmethod/classmethod wrapping one
    Dynamic = 4,                // Unknown/dynamic descriptor or non-standard metaclass lookup
};

enum TensorTypeFlag : uint32_t {
    TTF_NONE                 = 0,
    TTF_IS_VARHOLDER         = 1u << 0,
    TTF_EXACT_VAR            = 1u << 1,
    TTF_EXACT_TENSOR         = 1u << 2,
    TTF_EXACT_PARAM          = 1u << 3,
    TTF_EXACT_BUFFER         = 1u << 4,
    TTF_IS_PARAM_SUBTYPE     = 1u << 5,
    TTF_HAS_FRONTEND_MARKER  = 1u << 6,
    TTF_STD_GETATTRO         = 1u << 7,
    TTF_STD_SETATTRO         = 1u << 8,
    TTF_STD_META             = 1u << 9,
    TTF_NO_META_HOOKS        = 1u << 10,
    TTF_NO_TYPE_WRAPPER_META = 1u << 11,
    TTF_NO_TYPE_JT_DISPATCH  = 1u << 12,
    TTF_TF_WRAPPED           = 1u << 13,
    TTF_TD_WRAPPED           = 1u << 14,
    TTF_TF_USES_SENTINEL     = 1u << 15,
};

// Allocation-free value summary of a Python type's frontend & protocol facts.
// Returned by value so nested Python callbacks can never invalidate a caller's
// reference to a cache entry.
struct TensorTypeDispatchInfo {
    uint32_t flags = TTF_NONE;
    TorchHookKind tf = TorchHookKind::Dynamic;
    TorchHookKind td = TorchHookKind::Dynamic;

    inline bool has(uint32_t mask) const { return (flags & mask) == mask; }

    inline bool has_ordinary_meta_lookup() const {
        return has(TTF_STD_META | TTF_NO_META_HOOKS);
    }

    inline bool has_no_torch_dispatch() const {
        return td == TorchHookKind::Absent || td == TorchHookKind::Disabled;
    }

    inline bool has_disabled_or_default_torch_function() const {
        return tf == TorchHookKind::Absent
            || tf == TorchHookKind::Disabled
            || tf == TorchHookKind::CanonicalTensorDefault;
    }

    // Named policy predicate for fast paths requiring an exact canonical type
    // (Var, Tensor, and optionally Parameter/Buffer) with standard getter,
    // ordinary metaclass lookup, no type-level wrapper/op-dispatch hooks, no
    // __torch_dispatch__ (Absent or Disabled, including staticmethod(None) to match
    // Python's resolved attribute semantics), and disabled/default __torch_function__.
    inline bool is_canonical_plain_no_protocol(bool allow_param_and_buffer) const {
        const bool is_canon = has(TTF_EXACT_VAR) || has(TTF_EXACT_TENSOR)
            || (allow_param_and_buffer && (has(TTF_EXACT_PARAM) || has(TTF_EXACT_BUFFER)));
        if (!is_canon) return false;
        const uint32_t req = TTF_STD_GETATTRO | TTF_STD_META | TTF_NO_META_HOOKS
            | TTF_NO_TYPE_WRAPPER_META | TTF_NO_TYPE_JT_DISPATCH;
        return has(req) && has_no_torch_dispatch() && has_disabled_or_default_torch_function();
    }
};

// Unified cached type-level capability & protocol classification (GIL held).
EXTERN_LIB TensorTypeDispatchInfo tensor_type_dispatch_info(PyTypeObject* tp);

// Invalidate all cached TensorTypeDispatchInfo entries (bumping dispatch epoch).
EXTERN_LIB void invalidate_tensor_type_dispatch_cache();

// Private diagnostic binding returning (flags: int, tf_kind: int, td_kind: int)
// for a Python type, or None if `cls` is not a type.
// @pyjt(_tensor_type_dispatch_flags)
PyObject* py_tensor_type_dispatch_flags(PyObject* cls);

// True when `raw_state` is an exact instance of the installed canonical
// `TensorObjectState` with unmodified C slot descriptors for `scalar_marker`,
// `data_owner`, and `force_cpu`.
EXTERN_LIB bool is_canonical_object_state_type(PyObject* raw_state);

// C getset_descriptor returning torch.Size for Tensor.shape.
// @pyjt(_make_tensor_shape_descriptor)
PyObject* make_tensor_shape_descriptor(PyObject* tensor_type, PyObject* size_type);
EXTERN_LIB bool is_canonical_tensor_shape_descr(PyObject* descr) noexcept;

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
