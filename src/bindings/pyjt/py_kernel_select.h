#pragma once

#include <Python.h>
#include <initializer_list>
#include "core/common.h"
#include "type/nano_string.h"

namespace jittor {

// The dispatcher's selection loop (`jittor/_runtime/dispatch.py`), native.
//
// `select_kernel` runs for every dispatched operator -- a thousand times a
// token of an eager decode -- and in Python it was a walk over the arguments,
// a placement query, a dtype-name lookup per tensor and a loop over the
// candidates, each a handful of interpreter frames. The registry stays in
// Python, which owns registration, priorities and overrides; this keeps a
// snapshot of what it resolved and is told to drop it on every change.

// The functions the native side calls back into: `candidates(op, backend)`
// returns the priority-ordered registrations, `dtype_name(dtype)` the
// canonical name of a native dtype.
// @pyjt(_kernel_select_bind)
void kernel_select_bind(PyObject* candidates, PyObject* dtype_name);

// Every registration changed: forget the resolved candidates and take the
// new set of op names that have any.
// @pyjt(_kernel_select_invalidate)
void kernel_select_invalidate(PyObject* op_names);

// Whether any backend has a registration under `op` (C++ callers).
bool kernel_op_registered(const char* op);

// The caller checks the operands' common CUDA placement and dtype. Returns
// true only if the built-in registered provider would take that dtype.
bool kernel_selects_cublas(const char* op, PyObject* provider, NanoString dtype);

// A builder which implements the sole CUDA provider's support predicate can
// take it directly while the live registration still agrees.
bool kernel_is_sole_cuda_provider(const char* op, PyObject* provider, PyObject* supports);

// As above, but for an explicit backend and operand dtype.
bool kernel_is_sole_provider(const char* op, const char* backend,
                             PyObject* provider, PyObject* supports, NanoString dtype);

// Monotonically incremented whenever kernel registrations or native rules
// change, allowing C++ hot paths to cache dispatch queries without allocations.
uint64_t kernel_registry_epoch();

// True iff the CUDA candidate list for `op` contains exactly one registration
// whose implementation is `expected_impl` and whose runtime_modes (if any) do
// not restrict it away from the current runtime mode.
bool kernel_cuda_sole_candidate(const char* op, PyObject* expected_impl);

// Same contract for the ACL candidate list for `op`.
bool kernel_acl_sole_candidate(const char* op, PyObject* expected_impl);

// True iff the CUDA candidate list for `op` is empty (or `op` is unregistered).
bool kernel_cuda_has_no_candidates(const char* op);

// True iff `op` has >=1 CUDA candidate, every CUDA candidate's implementation
// is in `allowed_tuple`, and `required_impl` is present and active.
bool kernel_cuda_candidates_subset(const char* op, PyObject* required_impl, PyObject* allowed_tuple);

// Same contract for the ACL candidate list for `op`.
bool kernel_acl_has_no_candidates(const char* op);

// True only for the built-in, unrestricted leading clamp provider.
bool kernel_clamp_is_default(const char* backend);

// True iff the candidate list for `op` on `backend` is empty (or `op` is unregistered).
bool kernel_backend_has_no_candidates(const char* op, const char* backend);

// True iff the candidate list for `op` on `backend` has exactly one unrestricted,
// unwrapped function registration matching `(module_name, func_name)` (and, when
// supplied, `supports_func_name` and `expected_dtypes`).
bool kernel_backend_sole_named_candidate(
    const char* op, const char* backend,
    const char* module_name, const char* func_name,
    const char* supports_func_name = nullptr,
    std::initializer_list<NanoString> expected_dtypes = {});

// True iff the candidate list for `op` on `backend` has exactly one stock
// registration (no runtime_modes, no dtypes filter) matching
// `(module_name, func_name)`, and either no `supports` predicate (when
// `supports_func_name == nullptr`) or the exact named predicate
// `(module_name, supports_func_name)`.
bool kernel_backend_sole_unconditional_named_candidate(
    const char* op, const char* backend,
    const char* module_name, const char* func_name,
    const char* supports_func_name = nullptr,
    const char* supports_module_name = nullptr);

// True iff every CUDA candidate for `op` declines under `no_grad` via the
// native `rms_training` rule (or `op` has no CUDA candidates).
bool kernel_cuda_declines_no_grad_rms_training(const char* op);

// Declares that the Python `supports` predicate `fn` answers what the named
// native rule answers, so the loop below can evaluate the rule instead of
// calling back into Python for it. A rule may also say it does not know --
// an argument it does not recognise, a library not loaded yet -- and then
// `fn` itself is asked, so a rule only ever has to be right when it answers.
// Rules:
//   "same_float:<op>"     both leading arguments are Vars of one floating
//                         dtype, and native op <op> is registered
//   "same_float_or_complex:<op>"  as same_float, and one complex dtype
//                         shared by both is accepted as well
//   "rms_norm_inference"  `rms_norm_cuda._rms_norm_contract` holds
//   "rms_norm_training"   declines under `no_grad`
//   "layer_norm_inference" `layer_norm_cuda._supports_layer_norm_inference`
//                         holds, for a Var weight and bias
// @pyjt(_kernel_select_native_rule)
void kernel_select_native_rule(PyObject* fn, const string& rule);

// The implementation `select_kernel(op, *args, **kwargs)` picks, or None.
// @pyjt(_kernel_select)
PyObject* kernel_select(PyObject* op, PyObject* args, PyObject* kwargs);

} // namespace jittor
