// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <Python.h>
#include "core/common.h"
#include "runtime/backend.h"
#include "type/nano_string.h"

namespace jittor {

struct Var;

// Unified backend operator slots. Frontends (python/jittor and compat/torch)
// dispatch through these backend-neutral slots rather than naming backend-
// specific operators (e.g. CUDA fast_* ops). Each backend registers its own
// native differentiable implementation into the flat lock-free table below.
enum class BackendOpSlot : uint16_t {
    UnaryExt = 0,
    BinaryExt,
    Silu,
    Glu,
    Prelu,
    Softmax,
    Loss,
    NllLoss,
    CrossEntropy,
    MultiTensorL2Norm,
    MultiTensorClipScale,
    CosineSim,
    LayerNorm,
    RmsNorm,
    ReduceExt,
    ArgReduce,
    Scan,
    Cumminmax,
    CountNonzero,
    Order,
    Unique,
    Nonzero,
    MaskedSelect,
    Searchsorted,
    Embedding,
    Gather,
    Scatter,
    MaskedFill,
    Shape,
    Repeat,
    Cat2,
    CatN,
    SliceFill,
    AvgPool,
    MaxPool,
    Resize,
    GridSample,
    AffineGrid,
    Pad4d,
    Dot,
    LinalgPair,
    Sdpa,
    Diag,
    GroupNorm,
    Cross,
    Linalg,
    kCount
};

constexpr size_t kBackendOpSlotCount = static_cast<size_t>(BackendOpSlot::kCount);
constexpr size_t kBackendSlotBackendCount = 5; // Cpu, Cuda, Acl, Rocm, Corex

enum BackendDtypeBits : uint32_t {
    kDtypeNone     = 0u,
    kDtypeFloat32  = 1u << 0,
    kDtypeFloat16  = 1u << 1,
    kDtypeBFloat16 = 1u << 2,
    kDtypeFloat64  = 1u << 3,
    kDtypeInt32    = 1u << 4,
    kDtypeInt64    = 1u << 5,
    kDtypeInt16    = 1u << 6,
    kDtypeInt8     = 1u << 7,
    kDtypeUInt8    = 1u << 8,
    kDtypeBool     = 1u << 9,
    kDtypeFloat3   = kDtypeFloat32 | kDtypeFloat16 | kDtypeBFloat16,
    kDtypeFloat4   = kDtypeFloat3 | kDtypeFloat64,
    kDtypeInt32_64 = kDtypeInt32 | kDtypeInt64,
    kDtypeBasic6   = kDtypeFloat3 | kDtypeInt32 | kDtypeInt64 | kDtypeBool,
    kDtypeAll      = 0x3FFu,
};

inline uint32_t backend_dtype_bit(NanoString dt) {
    if (dt == ns_float32) return kDtypeFloat32;
    if (dt == ns_float16) return kDtypeFloat16;
    if (dt == ns_bfloat16) return kDtypeBFloat16;
    if (dt == ns_float64) return kDtypeFloat64;
    if (dt == ns_int32) return kDtypeInt32;
    if (dt == ns_int64) return kDtypeInt64;
    if (dt == ns_int16) return kDtypeInt16;
    if (dt == ns_int8) return kDtypeInt8;
    if (dt == ns_uint8) return kDtypeUInt8;
    if (dt == ns_bool) return kDtypeBool;
    return kDtypeNone;
}

// Fast Python vectorcall backend handler:
// - Returns a new PyObject* reference when handled.
// - Returns nullptr with NO Python error set to decline (caller falls back).
// - Returns nullptr WITH a Python error set to propagate a real error.
using BackendPyDispatchFn = PyObject* (*)(PyObject* const* args, Py_ssize_t nargs);

struct BackendOpEntry {
    BackendPyDispatchFn py_fn = nullptr;
    const char* impl_name = "";
    uint32_t dtype_mask = 0;
    bool allow_amp = false;
};

EXTERN_LIB const char* backend_op_slot_name(BackendOpSlot slot);
EXTERN_LIB bool parse_backend_op_slot(const string& name, BackendOpSlot& out);

EXTERN_LIB void register_backend_op(
    BackendId backend,
    BackendOpSlot slot,
    BackendPyDispatchFn py_fn,
    const char* impl_name,
    uint32_t dtype_mask,
    bool allow_amp = false);

EXTERN_LIB const BackendOpEntry& lookup_backend_op(BackendId backend, BackendOpSlot slot);

// Direct-exec hooks for packed rank-3 CUDA BMM. Registered by the dynamically
// loaded cuBLAS extern op library and CUDA linalg dispatcher so core never
// takes a link dependency on libcublas.
using CudaPackedBmmLaunchFn = bool (*)(
    const void* a_ptr, const void* b_ptr, void* c_ptr,
    int64_t batches, int64_t m, int64_t k, int64_t n,
    NanoString dtype);
using CudaBmmDirectDispatchFn = PyObject* (*)(
    PyObject* a_obj, PyObject* b_obj, PyObject* tensor_type);
EXTERN_LIB void register_cuda_packed_bmm_launcher(CudaPackedBmmLaunchFn fn);
EXTERN_LIB CudaPackedBmmLaunchFn lookup_cuda_packed_bmm_launcher();
EXTERN_LIB void register_cuda_bmm_direct_dispatch(CudaBmmDirectDispatchFn fn);
EXTERN_LIB CudaBmmDirectDispatchFn lookup_cuda_bmm_direct_dispatch();

// Direct-exec hooks for ACL eager matmul/linear/telemetry & optim dispatch.
// Registered by backends/acl/kernels/native/acl_eager_*_dispatch.cc on ACL builds
// so src/bindings/pyjt/ carries zero ACL kernel implementation or CANN headers.
struct AclEagerMatmulHooks {
    PyObject* (*matmul_py)(PyObject*, PyObject*, bool, bool, bool) = nullptr;
    PyObject* (*matmul_fast)(PyObject*, PyObject*, bool, PyObject*) = nullptr;
    PyObject* (*linear_dispatch)(PyObject*, PyObject*, PyObject*, bool) = nullptr;
    int64 (*adamw_graph_desc_count)() = nullptr;
    vector<int64> (*conv_bn_launch_counts)() = nullptr;
    vector<int64> (*training_resize_launch_counts)() = nullptr;
    vector<int64> (*workspace_stats)() = nullptr;
    PyObject* (*extract_linear_ce_inputs)(PyObject*) = nullptr;
};
struct AclEagerOptimHooks {
    bool (*try_fused_adamw)(PyObject*, double, double, double, double, double) = nullptr;
    PyObject* (*try_clip_grad_norm)(PyObject*, double, double, PyObject*) = nullptr;
    bool (*is_pure_forward_op)(const char* op_name) = nullptr;
};
EXTERN_LIB void register_acl_eager_matmul_hooks(const AclEagerMatmulHooks* hooks);
EXTERN_LIB const AclEagerMatmulHooks* lookup_acl_eager_matmul_hooks();
EXTERN_LIB void register_acl_eager_optim_hooks(const AclEagerOptimHooks* hooks);
EXTERN_LIB const AclEagerOptimHooks* lookup_acl_eager_optim_hooks();

// Direct-exec hooks for CUDA eager AdamW, clip_grad_norm, and fast-ops counters.
// Registered by backends/cuda/ops/optim_eager_{adamw,clip}.cc on CUDA builds.
struct CudaEagerAdamwHooks {
    bool (*try_fused_adamw)(PyObject*, double, double, double, double, double, bool, bool) = nullptr;
    uint64 (*slice_write_vec16_count)() = nullptr;
    int (*scratch_wait_event_count)() = nullptr;
};
using CudaEagerClipGradNormFn = PyObject* (*)(
    PyObject*, double, double, PyObject*, double);
EXTERN_LIB void register_cuda_eager_adamw_hooks(const CudaEagerAdamwHooks* hooks);
EXTERN_LIB const CudaEagerAdamwHooks* lookup_cuda_eager_adamw_hooks();
EXTERN_LIB void register_cuda_eager_clip_grad_norm(CudaEagerClipGradNormFn fn);
EXTERN_LIB CudaEagerClipGradNormFn lookup_cuda_eager_clip_grad_norm();
EXTERN_LIB vector<string> backend_dtype_mask_names(uint32_t dtype_mask);

class RegisterBackendOp {
public:
    RegisterBackendOp(BackendId backend, BackendOpSlot slot,
                      BackendPyDispatchFn py_fn, const char* impl_name,
                      uint32_t dtype_mask, bool allow_amp = false) {
        register_backend_op(backend, slot, py_fn, impl_name, dtype_mask, allow_amp);
    }
};

// Returns a fast C++ vectorcall callable for `slot_name` (or raises ValueError
// if `slot_name` is unknown). Calling it dispatches directly into the active
// backend's registered op or returns None when the backend declines.
// @pyjt(_get_backend_op)
PyObject* get_backend_op_callable(const string& slot_name);

// Introspection APIs for tests and diagnostics.
// @pyjt(backend_dispatched_ops)
vector<string> backend_dispatched_ops(const string& backend);

// @pyjt(backend_op_dtypes)
vector<string> backend_op_dtypes(const string& backend, const string& slot_name);

// @pyjt(backend_op_impl_name)
string backend_op_impl_name(const string& backend, const string& slot_name);

// Decomposed op budget for vertical NVRTC fusion of SiLU (`x * sigmoid(x)` in
// fp32, `wide / (exp(-wide) + 1.0)` with fp32 opmath casts in fp16/bf16).
inline int silu_decomposed_ops(NanoString dtype) {
    return dtype == ns_float32 ? 2 : 7;
}

// Returns the decomposed fuser op budget (> 0) for NVRTC-fusible FastUnaryOp
// codes, or 0 to keep the precompiled fast_unary_ext kernel.
EXTERN_LIB int nvrtc_fusible_unary_ext_budget(int op_code, NanoString dtype, int flags_arg = 0);

// Returns true when `x` is a gradient-free, unmaterialized, contiguous
// elementwise/broadcast Var whose fused decomposition (`decomposed_ops` ops)
// fits within `fuse_op_limit` (half precision) and `fuse_op_hard_limit`.
// Bails out whenever `async_exec_inflight != 0` and holds `GraphEntryScope`
// so async worker allocation/completion cannot race with reading `mem_ptr`
// or `input()`.
EXTERN_LIB bool can_fuse_lazy_unary_input(Var* x, int decomposed_ops);

// Python-accessible single-source-of-truth wrapper so Python CUDA fallbacks
// (e.g. pointwise_cuda.py) reuse `nvrtc_fusible_unary_ext_budget` and
// `can_fuse_lazy_unary_input` without duplicating op budgets.
// Read-only backend query: true when `op` is a 2-tensor CUDA FastCat2Op with
// `neg_a=true`, `fill_side=0`, and normalized concatenation axis == `dim`.
using FastCat2NegADimQueryFn = bool(*)(const Op*, int);
EXTERN_LIB void register_fast_cat2_neg_a_dim_query(FastCat2NegADimQueryFn fn);
EXTERN_LIB bool is_fast_cat2_neg_a_dim(const Op* op, int dim);

// @pyjt(_can_fuse_lazy_unary_ext)
bool py_can_fuse_lazy_unary_ext(PyObject* x, int op_code, int flags_arg = 0);

} // namespace jittor
