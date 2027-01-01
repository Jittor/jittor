#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_module_call.h"
#include "core/var_slices.h"
#include "mem/allocator/foreign_allocator.h"
#include "ops/binary_op.h"
#include "ops/unary_op.h"
#include "ops/reduce_op.h"
#include "ops/ternary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/getitem_op.h"
#include "ops/backend_dispatch.h"
#include "runtime/backend.h"
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include "runtime/cuda_streams.h"
#ifdef IS_ACL
#include "acl_runtime.h"
namespace jittor { DECLARE_FLAG(int, acl_allow_hf32); }
#endif
#include "ops/composite/code_source.h"
#include <algorithm>
#include <cstdio>
#include <list>
#include <limits>
#include <map>
#include <unordered_map>
#include <mutex>

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());
#ifdef IS_ACL
bool ordinary_rocm_scatter(PyObject* x);
#endif
using namespace compat_fast_detail;

namespace {
PyObject* nop_autocast_order = nullptr;
uint64 nop_thread_id = 0;

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
inline bool eager_16f_autocast_clear() {
    if (amp_reg) return false;
    if (!nop_autocast_order) {
#if PY_VERSION_HEX >= 0x03090000
        return eager_tensor_type == nullptr;
#else
        return true;
#endif
    }
    return PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
        && PyList_GET_SIZE(nop_autocast_order) == 0;
}
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
inline int eager_common_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

inline bool relu_cuda_override_clear(bool& queried) {
    static uint64_t cached_epoch = UINT64_MAX;
    static bool cached_ok = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        queried = true;
        const bool ok = kernel_cuda_has_no_candidates("nn.relu");
        cached_ok = ok;
        cached_epoch = cur_epoch;
    }
    return cached_ok;
}

inline bool clamp_cuda_override_clear(bool& queried) {
    static uint64_t cached_epoch = UINT64_MAX;
    static bool cached_ok = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        queried = true;
        const bool ok = kernel_cuda_has_no_candidates("clamp.scalar");
        cached_ok = ok;
        cached_epoch = cur_epoch;
    }
    return cached_ok;
}

inline bool sigmoid_cuda_override_clear(bool& queried) {
    static uint64_t cached_epoch = UINT64_MAX;
    static bool cached_ok = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        queried = true;
        const bool ok = kernel_cuda_has_no_candidates("tensor.sigmoid");
        cached_ok = ok;
        cached_epoch = cur_epoch;
    }
    return cached_ok;
}

inline bool classify_cuda_override_clear(bool& queried) {
    static uint64_t cached_epoch = UINT64_MAX;
    static bool cached_ok = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        queried = true;
        const bool ok = kernel_backend_sole_named_candidate(
            "misc.classify", "cuda", "jittor.ops.numerical", "_classify_code");
        cached_ok = ok;
        cached_epoch = cur_epoch;
    }
    return cached_ok;
}
#endif
} // namespace

PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0, double p1, int flags) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (op_id < 0 || op_id > static_cast<int>(FastUnaryOp::Trigamma)) return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    const FastUnaryOp effective_op = static_cast<FastUnaryOp>(op_id);
    const NanoString pre_dt = xv->dtype();
    const bool allow_large_gelu =
        (effective_op == FastUnaryOp::Gelu || effective_op == FastUnaryOp::GeluTanh)
        && (pre_dt == ns_float16 || pre_dt == ns_bfloat16)
        && accelerator_backend_id() == BackendId::Cuda
        && runtime_flag_no_grad()
        && runtime_flag_cuda_kernel_math() == "strict";
    if (!allow_large_gelu && xv->num > kMaxEagerElementwiseNumel) return none();
    bool queried = false;
    if (effective_op == FastUnaryOp::Relu) {
        if (!relu_cuda_override_clear(queried)) return none();
    } else if (effective_op == FastUnaryOp::Clamp) {
        if (!clamp_cuda_override_clear(queried)) return none();
    } else if (effective_op == FastUnaryOp::Sigmoid) {
        if (!sigmoid_cuda_override_clear(queried)) return none();
    }
    if (queried) {
        // Revalidate after potentially reentrant Python candidate lookup
        // in case the input holder was rebound, mutated, or moved off CUDA.
        if (!can_eager_cuda_var(x, xv, dev_id)) return none();
        if (!allow_large_gelu && xv->num > kMaxEagerElementwiseNumel) return none();
    }
    const NanoString dt = xv->dtype();
    if (dt == ns_float32) {
        EagerCudaLaunchScope launch(dev_id);
        VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_id, xv->shape.size() == 0);
        cuda_fast_unary_f32(
            effective_op,
            static_cast<const float*>(xv->mem_ptr),
            static_cast<float*>(out->mem_ptr),
            xv->num, static_cast<float>(p0), static_cast<float>(p1), flags);
        return wrap_like(x, new VarHolder(std::move(out)));
    }
    if ((dt == ns_float16 || dt == ns_bfloat16)
            && eager_16f_autocast_clear()) {
        if (allow_large_gelu && xv->num >= (int64(1) << 20)) {
            // Non-blocking executor acquisition (matching py_fast_nvrtc_cublas.cc):
            // never releases the GIL on cross-thread contention, declining cleanly
            // to standard fallback if another thread holds executor entry.
            PrimaryCtxVerifiedScope primary_ctx_scope(dev_id);
            TryExecutorEntryScope try_entry;
            std::unique_ptr<ExecutorEntryScope> slow_entry;
            ScopedDeviceSwitchGuard device_guard;
            DirectLaunchScope launch_guard;
            LaunchErrorScope error_scope({BackendId::Cuda, dev_id});
            if (try_entry.owns && dev_id == current_device()
                    && backend_compute_stream_owned_here()) {
                launch_guard.begin_compute({BackendId::Cuda, dev_id}, false);
            } else {
                if (!try_entry.owns) {
                    slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
                    if (!slow_entry->entered) return none();
                }
                device_guard.switch_to(dev_id, current_device());
                launch_guard.begin_compute({BackendId::Cuda, dev_id}, true);
            }
            VarPtr out = alloc_cuda_var(xv->shape, dt, dev_id, xv->shape.size() == 0);
            cuda_fast_unary_16f(
                effective_op,
                xv->mem_ptr, out->mem_ptr,
                xv->num, static_cast<float>(p0), static_cast<float>(p1), flags,
                dt == ns_bfloat16 ? 1 : 0);
            launch_guard.complete();
            return wrap_like(x, new VarHolder(std::move(out)));
        }
        EagerCudaLaunchScope launch(dev_id);
        VarPtr out = alloc_cuda_var(xv->shape, dt, dev_id, xv->shape.size() == 0);
        cuda_fast_unary_16f(
            effective_op,
            xv->mem_ptr, out->mem_ptr,
            xv->num, static_cast<float>(p0), static_cast<float>(p1), flags,
            dt == ns_bfloat16 ? 1 : 0);
        return wrap_like(x, new VarHolder(std::move(out)));
    }
    return none();
#elif defined(IS_ACL)
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl)
        return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    if (!acl_eager_var_placement_ok(xv)) return none();
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return none();
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16()) return none();
    const bool keep_implicit = !xv->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) return none();
        out = alloc_cuda_var(xv->shape, dt, dev_id, xv->shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        if (!acl_eager_unary(xv, op_id, p0, p1, flags, out.ptr))
            return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)op_id; (void)p0; (void)p1; (void)flags;
    return none();
#endif
}

PyObject* cuda_eager_binary(PyObject* x, PyObject* y, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (op_id < 0 || op_id > static_cast<int>(FastBinaryOp::Remainder)) return none();
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    const NanoString dt = xv->dtype();
    if (dev_x != dev_y || yv->dtype() != dt || xv->shape != yv->shape) return none();
    if (dt == ns_float32) {
        EagerCudaLaunchScope launch(dev_x);
        VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_x, xv->shape.size() == 0);
        cuda_fast_binary_f32(
            static_cast<FastBinaryOp>(op_id),
            static_cast<const float*>(xv->mem_ptr),
            static_cast<const float*>(yv->mem_ptr),
            static_cast<float*>(out->mem_ptr),
            xv->num);
        return wrap_like(x, new VarHolder(std::move(out)));
    }
    if ((dt == ns_float16 || dt == ns_bfloat16) && eager_16f_autocast_clear()) {
        EagerCudaLaunchScope launch(dev_x);
        VarPtr out = alloc_cuda_var(xv->shape, dt, dev_x, xv->shape.size() == 0);
        cuda_fast_binary_16f(
            static_cast<FastBinaryOp>(op_id),
            xv->mem_ptr, yv->mem_ptr, out->mem_ptr,
            xv->num, dt == ns_bfloat16 ? 1 : 0);
        return wrap_like(x, new VarHolder(std::move(out)));
    }
    return none();
#elif defined(IS_ACL)
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return none();
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (dev_x != dev_y) return none();
    const NanoString dt = xv->dtype();
    if (yv->dtype() != dt || (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16))
        return none();
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16()) return none();
    if ((xv->placement.explicit_backend && xv->placement.device.backend != BackendId::Acl)
            || (yv->placement.explicit_backend && yv->placement.device.backend != BackendId::Acl))
        return none();
    NanoVector out_shape;
    if (xv->shape == yv->shape) {
        out_shape = xv->shape;
    } else {
        const size_t rx = xv->shape.size(), ry = yv->shape.size();
        const size_t nd = rx > ry ? rx : ry;
        if (nd > 8) return none();
        for (size_t i = 0; i < nd; ++i) {
            int64 dx = (i >= nd - rx) ? xv->shape[i - (nd - rx)] : 1;
            int64 dy = (i >= nd - ry) ? yv->shape[i - (nd - ry)] : 1;
            if (dx == dy) out_shape.push_back_check_overflow(dx);
            else if (dx == 1) out_shape.push_back_check_overflow(dy);
            else if (dy == 1) out_shape.push_back_check_overflow(dx);
            else return none();
        }
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_x, true);
        out = alloc_cuda_var(out_shape, dt, dev_x, out_shape.size() == 0);
        if (!acl_eager_binary(xv, yv, op_id, out.ptr))
            return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_bitwise(PyObject* x, PyObject* y, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (op_id < 0 || op_id > 9) return none();
    Var* xv = nullptr;
    int dev_x = -1;
    if (!can_eager_cuda_var(x, xv, dev_x)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    const NanoString dt = xv->dtype();
    const int dt_id = eager_common_dtype_id(dt);
    if (dt_id < 0) return none();
    const bool is_unary = (op_id == 5 || op_id == 9);
    if (is_unary) {
        if (y && y != Py_None) return none();
        if (op_id == 5 && dt_id < 3) return none();
        const NanoString out_dt = (op_id == 9) ? ns_bool : dt;
        EagerCudaLaunchScope launch(dev_x);
        VarPtr out = alloc_cuda_var(xv->shape, out_dt, dev_x, xv->shape.size() == 0);
        cuda_fast_bitwise(xv->mem_ptr, nullptr, out->mem_ptr, xv->num, op_id, dt_id);
        return wrap_like(x, new VarHolder(std::move(out)));
    }
    if (!y || y == Py_None) return none();
    Var* yv = nullptr;
    int dev_y = -1;
    if (!can_eager_cuda_var(y, yv, dev_y)) return none();
    if (dev_x != dev_y || yv->dtype() != dt || xv->shape != yv->shape) return none();
    if (op_id <= 2 && dt_id < 3) return none();
    if ((op_id == 3 || op_id == 4) && dt_id != 3 && dt_id != 4) return none();
    const NanoString out_dt = (op_id >= 6) ? ns_bool : dt;
    EagerCudaLaunchScope launch(dev_x);
    VarPtr out = alloc_cuda_var(xv->shape, out_dt, dev_x, xv->shape.size() == 0);
    cuda_fast_bitwise(xv->mem_ptr, yv->mem_ptr, out->mem_ptr, xv->num, op_id, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_predicate(PyObject* x, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (op_id < 0 || op_id > 2) return none();
    Var* xv = nullptr;
    int dev_x = -1;
    if (!can_eager_cuda_var(x, xv, dev_x)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    bool queried = false;
    if (!classify_cuda_override_clear(queried)) return none();
    if (queried) {
        if (!can_eager_cuda_var(x, xv, dev_x)) return none();
        if (xv->num > kMaxEagerElementwiseNumel) return none();
    }
    const int dt_id = eager_common_dtype_id(xv->dtype());
    if (dt_id < 0 || dt_id > 2) return none();
    EagerCudaLaunchScope launch(dev_x);
    VarPtr out = alloc_cuda_var(xv->shape, ns_bool, dev_x, xv->shape.size() == 0);
    cuda_fast_predicate(xv->mem_ptr, static_cast<uint8_t*>(out->mem_ptr), xv->num, op_id, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)op_id;
    return none();
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool can_eager_cuda_readonly_contiguous_var(
    Var* v, VarHolder* vh, int& dev_id, bool allow_empty
) {
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)
            || v->capture_owners)
        return false;
    if (!allow_empty && v->num <= 0) return false;
    if (v->num < 0) return false;
    if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cuda)
        return false;
    if (vh && vh->view) {
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (v->num == 0) {
        if (!v->is_finished() || !v->allocator || !v->allocator->is_cuda())
            return false;
        dev_id = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
        return dev_id >= 0 && dev_id == current_device();
    }
    if (!v->is_finished() || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
            || !v->is_contiguous())
        return false;
    dev_id = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
    return dev_id >= 0 && dev_id == current_device();
}
#endif

PyObject* cuda_eager_bool_reduce(PyObject* x, bool is_all) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return none();
    if (!is_plain_frontend_var(x) || has_blocking_torch_wrapper_state(x))
        return none();
    auto* xh = GET_RAW_PTR(VarHolder, x);
    Var* xv = xh->var;
    if (!xv || xv->is_meta || xv->flag(VarFlags::_execution_failed) || xv->capture_owners)
        return none();
    if (xv->dtype() != ns_bool) return none();
    if (xv->placement.explicit_backend && xv->placement.device.backend != BackendId::Cuda)
        return none();

    int mode = -1;
    int dt_id = 0;
    const void* src_ptr = nullptr;
    int64 n = xv->num;
    int dev_id = -1;

    if (n == 0) {
        if (!xv->is_finished()
                || !can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/true))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || !xv->is_finished() || xv->dtype() != ns_bool || xv->num != 0) return none();
            if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/true))
                return none();
        }
        EagerCudaLaunchScope launch(dev_id);
        VarPtr out = alloc_cuda_var(NanoVector(), ns_bool, dev_id, /*is_scalar=*/true);
        cuda_fast_bool_reduce_all_any(
            nullptr, static_cast<uint8_t*>(out->mem_ptr), nullptr, 0, 0, 0, is_all ? 1 : 0);
        return wrap_like(x, new VarHolder(std::move(out)));
    }

    if (xv->is_finished()) {
        if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/false))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || !xv->is_finished() || xv->dtype() != ns_bool || xv->num != n)
                return none();
            if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/false))
                return none();
        }
        mode = 0;
        src_ptr = xv->mem_ptr;
    } else {
        Op* prod = xv->input();
        auto* uop = dynamic_cast<UnaryOp*>(prod);
        if (!uop || uop->layout_value || op_has_control_deps(uop)
                || uop->_inputs.size() != 1 || !uop->x)
            return none();
        if (uop->ns == ns_isnan) mode = 1;
        else if (uop->ns == ns_isinf) mode = 2;
        else if (uop->ns == ns_isfinite) mode = 3;
        else return none();
        Var* sv = uop->x;
        if (sv->shape != xv->shape || sv->num != xv->num) return none();
        const int sdt = eager_common_dtype_id(sv->dtype());
        if (sdt < 0 || sdt > 2) return none();
        if (!can_eager_cuda_readonly_contiguous_var(sv, sv->holder, dev_id, /*allow_empty=*/false))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || xv->is_finished() || xv->input() != prod) return none();
            if (!can_eager_cuda_readonly_contiguous_var(sv, sv->holder, dev_id, /*allow_empty=*/false))
                return none();
        }
        dt_id = sdt;
        src_ptr = sv->mem_ptr;
    }

    EagerCudaLaunchScope launch(dev_id);
    Device dev{BackendId::Cuda, dev_id};
    VarPtr out = alloc_cuda_var(NanoVector(), ns_bool, dev_id, /*is_scalar=*/true);
    int32_t* scratch_ptr = nullptr;
    std::unique_ptr<Allocation> scratch_alloc;
    if (n > 4096) {
        scratch_alloc = std::make_unique<Allocation>(get_allocator(dev, true), sizeof(int32_t));
        if (!scratch_alloc->ptr) return none();
        scratch_ptr = static_cast<int32_t*>(scratch_alloc->ptr);
    }
    cuda_fast_bool_reduce_all_any(
        src_ptr, static_cast<uint8_t*>(out->mem_ptr), scratch_ptr,
        n, mode, dt_id, is_all ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)is_all;
    return none();
#endif
}

PyObject* cuda_eager_compare(PyObject* x, PyObject* y, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (op_id < 0 || op_id > 5) return none();
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    const NanoString dt = xv->dtype();
    const int dt_id = eager_common_dtype_id(dt);
    if (dt_id < 0 || dev_x != dev_y || yv->dtype() != dt || xv->shape != yv->shape) return none();
    EagerCudaLaunchScope launch(dev_x);
    VarPtr out = alloc_cuda_var(xv->shape, ns_bool, dev_x, xv->shape.size() == 0);
    cuda_fast_compare(xv->mem_ptr, yv->mem_ptr, static_cast<uint8_t*>(out->mem_ptr), xv->num, op_id, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    if (dim < 0) dim += nd;
    if (dim != nd - 1) return none();
    int64 width = xv->shape[nd - 1];
    int64 rows = xv->num / width;
    if (width < 2 || width > 2048 || rows < 8) return none();
    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    if (keepdim) out_shape.push_back(1);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_id, out_shape.size() == 0);
    cuda_fast_prod_lastdim_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr), rows, width);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim; (void)keepdim;
    return none();
#endif
}

bool can_replace_pending_var(PyObject* x, PyObject* ignore_consumer) {
    if (!runtime_flag_no_grad() || keep_graph == 1 || !is_var(x)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    if (residual->holder != holder || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || residual->num <= 0 || !residual->is_contiguous())
        return false;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    Op* allowed_op = nullptr;
    if (ignore_consumer && ignore_consumer != Py_None) {
        if (!is_var(ignore_consumer)) return false;
        auto* ig_h = GET_RAW_PTR(VarHolder, ignore_consumer);
        Var* ig = ig_h->var;
        Op* op = ig->input();
        if (!op || ig->is_finished() || ig->mem_ptr
                || ig_h->view || ig_h->views || ig_h->capture_record)
            return false;
        allowed_op = op;
    }
    int64 expected_refs = 1;
    for (Op* consumer : residual->outputs()) {
        if (consumer != allowed_op) return false;
        ++expected_refs;
    }
    if (residual->liveness.backward.count() != expected_refs) return false;
    return true;
}

bool replace_pending_var(PyObject* target, PyObject* replacement, PyObject* ignore_consumer) {
    if (!can_replace_pending_var(target, ignore_consumer) || !is_var(replacement)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, target);
    auto* rep_holder = GET_RAW_PTR(VarHolder, replacement);
    Var* residual = holder->var;
    Var* rep = rep_holder->var;
    if (rep_holder == holder || rep->holder != rep_holder || rep_holder->view
            || rep_holder->views || rep_holder->capture_record
            || rep->is_finished() || rep->mem_ptr || rep->share_src
            || rep->share_next || !rep->_outputs.empty()
            || rep->shape != residual->shape || rep->dtype() != residual->dtype()
            || rep->placement != residual->placement)
        return false;
    auto version = residual->peek_storage_version();
    if (version) rep->set_storage_version(move(version));
    holder->swap(rep_holder);
    return true;
}

bool can_replace_pending_var_training(PyObject* x) {
    if (runtime_flag_no_grad() || keep_graph == 1 || !is_var(x)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    if (residual->holder != holder || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || residual->num <= 0 || !residual->is_contiguous()
            || residual->is_stop_grad())
        return false;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    if (!residual->_outputs.empty()) return false;
    if (residual->liveness.backward.count() != 1) return false;
    return true;
}

bool replace_pending_var_training(PyObject* target, PyObject* replacement) {
    if (!can_replace_pending_var_training(target) || !is_var(replacement)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, target);
    auto* rep_holder = GET_RAW_PTR(VarHolder, replacement);
    Var* residual = holder->var;
    Var* rep = rep_holder->var;
    bool rep_is_tape = rep->input() && rep->input()->is_op(get_op_id("tape"));
    if (rep_holder == holder || rep->holder != rep_holder || rep_holder->view
            || rep_holder->views || rep_holder->capture_record
            || rep->is_finished() || rep->mem_ptr
            || (rep->share_src && !rep_is_tape)
            || rep->share_next || !rep->_outputs.empty()
            || rep->is_stop_grad() != residual->is_stop_grad()
            || rep->shape != residual->shape || rep->dtype() != residual->dtype()
            || rep->placement != residual->placement)
        return false;
    auto version = residual->peek_storage_version();
    if (version) {
        rep->set_storage_version(move(version));
        rebase_saved_storage_versions(rep);
    }
    holder->swap(rep_holder);
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {
inline int eager_fp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}
} // namespace
#endif

PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    const void* bp = nullptr;
    if (bias != Py_None) {
        Var* bv = nullptr;
        int dev_b = -1;
        if (!can_eager_cuda_var(bias, bv, dev_b) || dev_b != dev_id
                || bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != hidden)
            return none();
        bp = bv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    cuda_fast_layer_norm(xv->mem_ptr, wp, bp, out->mem_ptr, rows, hidden, static_cast<float>(eps), dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#elif defined(IS_ACL)
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    const NanoString dt = xv->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            || xv->shape.size() < 1 || xv->shape.size() > 8)
        return none();
    if (xv->placement.explicit_backend && xv->placement.device.backend != BackendId::Acl)
        return none();
    const int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    Var* wv = nullptr;
    if (weight != Py_None) {
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != dt || wv->shape.size() != 1 || wv->shape[0] != hidden
                || (wv->placement.explicit_backend && wv->placement.device.backend != BackendId::Acl))
            return none();
    }
    Var* bv = nullptr;
    if (bias != Py_None) {
        int dev_b = -1;
        if (!can_eager_cuda_var(bias, bv, dev_b) || dev_b != dev_id
                || bv->dtype() != dt || bv->shape.size() != 1 || bv->shape[0] != hidden
                || (bv->placement.explicit_backend && bv->placement.device.backend != BackendId::Acl))
            return none();
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(xv->shape, dt, dev_id, false);
        if (!acl_eager_layer_norm(xv, wv, bv, eps, out.ptr)) return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)weight; (void)bias; (void)eps;
    return none();
#endif
}

PyObject* cuda_eager_silu(PyObject* x) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, xv->shape.size() == 0);
    cuda_fast_silu(xv->mem_ptr, out->mem_ptr, xv->num, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#elif defined(IS_ACL)
    return cuda_eager_unary(x, static_cast<int>(FastUnaryOp::Silu));
#else
    (void)x;
    return none();
#endif
}

PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    if (bins <= 0 || !(max_val > min_val)) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({bins}, ns_float32, dev_id);
    cuda_fast_histc_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->num, bins, static_cast<float>(min_val), static_cast<float>(max_val));
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)bins; (void)min_val; (void)max_val;
    return none();
#endif
}

PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* cv = nullptr;
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_c = -1, dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(cond, cv, dev_c, false)
            || !can_eager_cuda_var(a, av, dev_a)
            || !can_eager_cuda_var(b, bv, dev_b))
        return none();
    if (dev_c != dev_a || dev_a != dev_b) return none();
    if (cv->dtype() != ns_bool && cv->dtype() != ns_uint8) return none();
    if (av->dtype() != bv->dtype()) return none();
    int eb = (int)av->dsize();
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    if (cv->shape != av->shape || av->shape != bv->shape) return none();
    EagerCudaStreamScope stream_scope(dev_a);
    VarPtr out = alloc_cuda_var(av->shape, av->dtype(), dev_a, av->shape.size() == 0);
    cuda_fast_where(
        static_cast<const uint8_t*>(cv->mem_ptr),
        av->mem_ptr, bv->mem_ptr, out->mem_ptr, av->num, eb);
    return wrap_like(a, new VarHolder(std::move(out)));
#elif defined(IS_ACL)
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return none();
    Var* cv = nullptr;
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_c = -1, dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(cond, cv, dev_c, false)
            || !can_eager_cuda_var(a, av, dev_a)
            || !can_eager_cuda_var(b, bv, dev_b))
        return none();
    if (dev_c != dev_a || dev_a != dev_b) return none();
    if (cv->dtype() != ns_bool || av->dtype() != bv->dtype()) return none();
    if (cv->shape != av->shape || av->shape != bv->shape) return none();
    if ((cv->placement.explicit_backend && cv->placement.device.backend != BackendId::Acl)
            || (av->placement.explicit_backend && av->placement.device.backend != BackendId::Acl)
            || (bv->placement.explicit_backend && bv->placement.device.backend != BackendId::Acl))
        return none();
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_a, true);
        out = alloc_cuda_var(av->shape, av->dtype(), dev_a, av->shape.size() == 0);
        if (!acl_eager_where(cv, av, bv, out.ptr))
            return none();
    }
    return wrap_like(a, new VarHolder(std::move(out)));
#else
    (void)cond; (void)a; (void)b;
    return none();
#endif
}

PyObject* cuda_eager_stack(PyObject* tensors, int dim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors))) return none();
    PyObjHolder seq(PySequence_Fast(tensors, "tensors"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n < 2 || n > 8) return none();
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    Var* first = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(items[0], first, dev_id)) return none();
    int eb = (int)first->dsize();
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    int nd = (int)first->shape.size();
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) return none();
    const void* ptrs[8];
    int64_t dim_bytes[8];
    ptrs[0] = first->mem_ptr;
    for (Py_ssize_t i = 1; i < n; ++i) {
        Var* vi = nullptr;
        int dev_i = -1;
        if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                || vi->dtype() != first->dtype() || vi->shape != first->shape)
            return none();
        ptrs[i] = vi->mem_ptr;
    }
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= first->shape[i];
    for (int i = d; i < nd; ++i) inner *= first->shape[i];
    int64_t chunk_bytes = inner * eb;
    for (Py_ssize_t i = 0; i < n; ++i) dim_bytes[i] = chunk_bytes;
    NanoVector out_shape;
    for (int i = 0; i < d; ++i) out_shape.push_back(first->shape[i]);
    out_shape.push_back((int64)n);
    for (int i = d; i < nd; ++i) out_shape.push_back(first->shape[i]);
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, first->dtype(), dev_id);
    cuda_fast_cat_n_contig(ptrs, dim_bytes, (int)n, out->mem_ptr, outer);
    return wrap_like(items[0], new VarHolder(std::move(out)));
#elif defined(IS_ACL)
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return none();
    if (!(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors))) return none();
    PyObjHolder seq(PySequence_Fast(tensors, "tensors"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n < 2 || n > 64) return none();
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    Var* first = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(items[0], first, dev_id)) return none();
    if (first->placement.explicit_backend && first->placement.device.backend != BackendId::Acl)
        return none();
    int nd = static_cast<int>(first->shape.size());
    if (nd == 0 || nd + 1 > 8) return none();
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) return none();
    std::vector<Var*> vars;
    vars.reserve(static_cast<size_t>(n));
    vars.push_back(first);
    for (Py_ssize_t i = 1; i < n; ++i) {
        Var* vi = nullptr;
        int dev_i = -1;
        if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                || vi->dtype() != first->dtype() || vi->shape != first->shape
                || (vi->placement.explicit_backend && vi->placement.device.backend != BackendId::Acl))
            return none();
        vars.push_back(vi);
    }
    NanoVector out_shape;
    for (int i = 0; i < d; ++i) out_shape.push_back(first->shape[i]);
    out_shape.push_back(static_cast<int64>(n));
    for (int i = d; i < nd; ++i) out_shape.push_back(first->shape[i]);
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(out_shape, first->dtype(), dev_id, false);
        if (!acl_eager_stack(vars, d, out.ptr)) return none();
    }
    return wrap_like(items[0], new VarHolder(std::move(out)));
#else
    (void)tensors; (void)dim;
    return none();
#endif
}

PyObject* cuda_eager_rms_norm(PyObject* x, PyObject* weight, double eps, bool round_before_weight) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* add_a = nullptr;
    Var* add_b = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) {
        if (keep_graph || graph_capture_active() || state_capture_active()
                || async_exec_inflight.load(std::memory_order_acquire) != 0
                || accelerator_backend_id() != BackendId::Cuda
                || !is_plain_frontend_var(x)
                || has_blocking_torch_wrapper_state(x))
            return none();
        auto* xh = GET_RAW_PTR(VarHolder, x);
        Var* pending = xh->var;
        if (!pending || pending->is_finished() || xh->view || xh->views
                || pending->share_next || !pending->_outputs.empty()
                || pending->flag(VarFlags::_kept)
                || pending->flag(VarFlags::_execution_failed))
            return none();
        const bool no_grad_mode = runtime_flag_no_grad();
        if (!no_grad_mode && (xh->get_requires_grad()
                || (!pending->is_stop_grad() && !pending->flag(VarFlags::_requires_grad_disabled))))
            return none();
        auto* bop = dynamic_cast<BinaryOp*>(pending->input());
        if (!bop || bop->ns != ns_add || bop->layout_value || !bop->x || !bop->y) return none();
        auto ready_input = [&](Var* v) -> bool {
            if (!v->mem_ptr || !v->is_finished() || v->flag(VarFlags::_execution_failed)
                    || !v->allocator || !v->allocator->is_cuda()
                    || !v->is_contiguous() || v->storage_offset_bytes != 0
                    || v->device_id < 0 || v->num <= 0)
                return false;
            if (!no_grad_mode && (v->autograd_alias
                    || (!v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled))))
                return false;
            return v->dtype() == pending->dtype() && v->shape == pending->shape;
        };
        if (!ready_input(bop->x) || !ready_input(bop->y) || bop->x->device_id != bop->y->device_id)
            return none();
        xv = pending;
        add_a = bop->x;
        add_b = bop->y;
        dev_id = add_a->device_id;
    }
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    if (add_a) {
        cuda_fast_add_rms_norm(
            add_a->mem_ptr, add_b->mem_ptr, wp, out->mem_ptr, rows, hidden, static_cast<float>(eps),
            dt_id, round_before_weight ? 1 : 0);
    } else {
        cuda_fast_rms_norm(
            xv->mem_ptr, wp, out->mem_ptr, rows, hidden, static_cast<float>(eps),
            dt_id, round_before_weight ? 1 : 0);
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#elif defined(IS_ACL)
    (void)round_before_weight;
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || weight == Py_None)
        return none();
    Var* xv = nullptr;
    Var* wv = nullptr;
    int dev_x = -1, dev_w = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(weight, wv, dev_w))
        return none();
    if (dev_x != dev_w) return none();
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || (dt == ns_bfloat16 && !acl_soc_supports_bfloat16()))
        return none();
    if ((xv->placement.explicit_backend && xv->placement.device.backend != BackendId::Acl)
            || (wv->placement.explicit_backend && wv->placement.device.backend != BackendId::Acl))
        return none();
    const size_t nd = xv->shape.size();
    if (nd < 1 || nd > 8 || wv->shape.size() != 1 || wv->shape[0] != xv->shape[nd - 1])
        return none();
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_x, true);
        out = alloc_cuda_var(xv->shape, dt, dev_x, false);
        if (!acl_eager_rms_norm(xv, wv, eps, out.ptr)) return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)weight; (void)eps; (void)round_before_weight;
    return none();
#endif
}

PyObject* cuda_eager_arange_i64(int64 start, int64 length, int64 step,
    PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || length < 0 || !PyType_Check(tensor_type))
        return none();
    if (dev_id < 0) dev_id = current_device();
    if (dev_id < 0) dev_id = 0;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({length}, ns_int64, dev_id);
    if (length > 0) {
        cuda_fast_arange_i64(static_cast<int64_t*>(out->mem_ptr), start, step, length);
    }
    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(tensor_type));
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)start; (void)length; (void)step; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
static PyObject* accelerator_fast_empty_args(PyObject* const* args, Py_ssize_t n,
    const char* dtype_name, PyObject* tensor_type, int dev_id, bool zero_fill = false,
    PyObject* size_type = nullptr) {
    const BackendId accel_backend = accelerator_backend_id();
    const bool rocm = accel_backend == BackendId::Rocm;
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda()
            || (rocm ? zero_fill : !is_fast_eager_accel_backend(accel_backend))
            || !dtype_name || !PyType_Check(tensor_type) || n <= 0)
        return none();
    NanoString dtype;
    if (strcmp(dtype_name, "float32") == 0) dtype = ns_float32;
    else if (strcmp(dtype_name, "float16") == 0) dtype = ns_float16;
    else if (strcmp(dtype_name, "bfloat16") == 0) dtype = ns_bfloat16;
    else if (strcmp(dtype_name, "float64") == 0) dtype = ns_float64;
    else if (strcmp(dtype_name, "int64") == 0) dtype = ns_int64;
    else if (strcmp(dtype_name, "int32") == 0) dtype = ns_int32;
    else if (strcmp(dtype_name, "int16") == 0) dtype = ns_int16;
    else if (strcmp(dtype_name, "int8") == 0) dtype = ns_int8;
    else if (strcmp(dtype_name, "uint8") == 0) dtype = ns_uint8;
    else if (strcmp(dtype_name, "bool") == 0) dtype = ns_bool;
    else return none();

    NanoVector shape;
    PyObject* const* dims = args;
    Py_ssize_t ndim = n;
    bool unpacked_seq = false;
    if (n == 1 && (PyList_CheckExact(args[0]) || PyTuple_CheckExact(args[0])
            || (rocm ? reinterpret_cast<PyObject*>(Py_TYPE(args[0])) == size_type
                     : PyTuple_Check(args[0])))) {
        ndim = Py_SIZE(args[0]);
        dims = PySequence_Fast_ITEMS(args[0]);
        unpacked_seq = true;
    }
    if (ndim < 0 || ndim > 10 || (ndim == 0 && (rocm || !unpacked_seq))) return none();
    int64 total = 1;
    for (Py_ssize_t i = 0; i < ndim; ++i) {
        int64 dim = 0;
        if (!exact_int(dims[i], dim) || dim < 0) {
            PyErr_Clear();
            return none();
        }
        if (dim > 0 && total > std::numeric_limits<int64>::max() / dim) return none();
        total *= dim;
        shape.push_back(dim);
    }
    if (total > std::numeric_limits<int64>::max() / static_cast<int64>(dtype.dsize()))
        return none();

    int cur_dev = current_device();
    if (cur_dev < 0) return none();
    if (dev_id < 0) dev_id = cur_dev;
    if (dev_id != cur_dev) return none();

    auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
    PyObjHolder result;
#if defined(IS_ROCM)
    if (!PyType_IsSubtype(type, &PyjtVarHolder.ht_type)) return none();
    // Same lazy EmptyOp, frontend and placement as the Python constructor.
    // Do not acquire a HIP stream or allocate from the eager factory wrapper.
    static auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
    PyTensorFrontendScope frontend(type);
    TensorPlacementScope placement(TensorPlacement(Device{accel_backend, dev_id}));
    auto value = make_empty(shape, dtype);
    if (!value->is_stop_grad()) value->set_flag(VarFlags::_requires_grad_disabled);
    result.obj = make_py_var_typed(type, std::move(value), true);
#else
    FastEagerCudaScope entry(dev_id, zero_fill);
    VarPtr out = alloc_cuda_var(shape, dtype, dev_id, ndim == 0);
    if (zero_fill && out->mem_ptr && out->size > 0) {
        StepTraceDirectOpScope trace("cuda_fast_zeros", dev_id, out->size);
#if defined(IS_CUDA) && !defined(IS_COREX)
        if (accel_backend == BackendId::Cuda) {
            cuda_fill_bytes(out->mem_ptr, Device{BackendId::Cuda, dev_id}, 0, out->size);
        }
#endif
#ifdef IS_ACL
        if (accel_backend == BackendId::Acl) {
            if (!acl_eager_memset_zero(out->mem_ptr, static_cast<size_t>(out->size), dev_id))
                return none();
        }
#endif
    }
    result.obj = make_py_var_typed(type, std::move(out), false);
#endif
    if (!result.obj) return nullptr;
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    if (PyObject_SetAttr(result.obj, k_ext_mutable, Py_True) < 0) return nullptr;
    return result.release();
}
#endif

PyObject* cuda_fast_empty(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    PyObject* arg = shape_obj;
    return accelerator_fast_empty_args(&arg, 1, dtype_name, tensor_type, dev_id, false);
#else
    (void)shape_obj; (void)dtype_name; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

PyObject* cuda_fast_zeros(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    PyObject* arg = shape_obj;
    return accelerator_fast_empty_args(&arg, 1, dtype_name, tensor_type, dev_id, true);
#else
    (void)shape_obj; (void)dtype_name; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

namespace {
#if PY_VERSION_HEX >= 0x03090000
PyObject* empty_kw_device = nullptr;
PyObject* empty_kw_dtype = nullptr;
PyObject* empty_kw_requires_grad = nullptr;
PyObject* empty_fresh_key = nullptr;
PyObject* empty_fimpls_key = nullptr;
PyObject* empty_name_key = nullptr;
PyObject* zeros_name_key = nullptr;
PyObject* empty_type_attr = nullptr;
PyObject* empty_index_attr = nullptr;

#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
inline bool exact_unicode_eq(PyObject* value, PyObject* interned_key) {
    if (value == interned_key) return true;
    if (!PyUnicode_CheckExact(value) || !interned_key) return false;
    int cmp = PyUnicode_Compare(value, interned_key);
    if (cmp == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return cmp == 0;
}
int parse_cuda_dev_c(PyObject* dev) {
    const bool is_acl = (accelerator_backend_id() == BackendId::Acl);
    static PyObject* k_cuda = PyUnicode_InternFromString("cuda");
    static PyObject* k_npu = PyUnicode_InternFromString("npu");
    static PyObject* k_acl = PyUnicode_InternFromString("acl");
    if (dev == k_cuda || (is_acl && (dev == k_npu || dev == k_acl))) return -1;
    if (PyUnicode_CheckExact(dev)) {
        Py_ssize_t length;
        const char* s = PyUnicode_AsUTF8AndSize(dev, &length);
        if (!s) { PyErr_Clear(); return -2; }
        if (memchr(s, '\0', length)) return -2;
        if (strcmp(s, "cuda") == 0 || (is_acl && (strcmp(s, "npu") == 0 || strcmp(s, "acl") == 0)))
            return -1;
        const char* p = nullptr;
        if (strncmp(s, "cuda:", 5) == 0) p = s + 5;
        else if (is_acl && strncmp(s, "npu:", 4) == 0) p = s + 4;
        else if (is_acl && strncmp(s, "acl:", 4) == 0) p = s + 4;
        if (p && *p != '\0') {
            char* end = nullptr;
            long v = strtol(p, &end, 10);
            if (end == s + length && v >= 0 && v < 1024) return static_cast<int>(v);
        }
        return -2;
    }
    PyObject* dev_type = PyObject_GetAttr(dev, empty_type_attr);
    if (!dev_type) { PyErr_Clear(); return -2; }
    bool is_cuda = exact_unicode_eq(dev_type, k_cuda)
        || (is_acl && (exact_unicode_eq(dev_type, k_npu) || exact_unicode_eq(dev_type, k_acl)));
    Py_DECREF(dev_type);
    if (!is_cuda) return -2;
    PyObject* idx = PyObject_GetAttr(dev, empty_index_attr);
    if (!idx) { PyErr_Clear(); return -1; }
    int res = -2;
    if (idx == Py_None) res = -1;
    else if (PyLong_CheckExact(idx)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
        if (!overflow && v >= 0 && v < 1024) res = static_cast<int>(v);
    }
    Py_DECREF(idx);
    return res;
}
#endif

PyObject* eager_alloc_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords, bool zero_fill) {
#ifndef IS_ROCM
    maybe_install_eager_mean();
#endif
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
    if (!torch_dispatch_mode_active && n >= 1 && keywords && (!zero_fill || accelerator_backend_id() != BackendId::Rocm)) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
        if (nkw >= 1 && nkw <= 3) {
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
            PyObject* factories_dict = PyTuple_GET_ITEM(state, 2);
            PyObject* orig_fresh = PyTuple_GET_ITEM(state, 3);
            PyObject* dtype_cache = PyTuple_GET_ITEM(state, 4);
            PyObject* default_impl = PyTuple_GET_ITEM(state, 5);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 6);
            PyObject* get_default_dtype = PyTuple_GET_ITEM(state, 7);
            bool fresh_ok = zero_fill || (PyDict_GetItem(factories_dict, empty_fresh_key) == orig_fresh);
            if (fresh_ok) {
                PyObject* dev = nullptr;
                PyObject* req_dtype = nullptr;
                bool ok = true;
                for (Py_ssize_t k = 0; k < nkw; ++k) {
                    PyObject* kw = PyTuple_GET_ITEM(keywords, k);
                    PyObject* val = args[n + k];
                    if (exact_unicode_eq(kw, empty_kw_device)) {
                        dev = val;
                    } else if (exact_unicode_eq(kw, empty_kw_dtype)) {
                        req_dtype = val;
                    } else if (exact_unicode_eq(kw, empty_kw_requires_grad)) {
                        if (val != Py_False) { ok = false; break; }
                    } else {
                        ok = false; break;
                    }
                }
#ifdef IS_ROCM
                // Custom device-like objects may expose live descriptors.
                // Let the ordinary resolver own those calls and diagnostics.
                // The ROCm continuation carries the live namespace dictionary,
                // ordinary getter, and exact frontend types/methods it inlines.
                const bool rocm_state = PyTuple_CheckExact(get_default_dtype)
                    && PyTuple_GET_SIZE(get_default_dtype) == 5;
                static auto* grad_key = PyUnicode_InternFromString("requires_grad_");
                ok = ok && dev && rocm_state && PyType_Check(tensor_type)
                    && _PyType_Lookup(reinterpret_cast<PyTypeObject*>(tensor_type), grad_key)
                        == PyTuple_GET_ITEM(get_default_dtype, 4)
                    && (PyUnicode_CheckExact(dev)
                        || reinterpret_cast<PyObject*>(Py_TYPE(dev)) == PyTuple_GET_ITEM(get_default_dtype, 2));
#endif
                if (ok && dev && dev != Py_None) {
                    int dev_id = parse_cuda_dev_c(dev);
                    if (dev_id >= -1) {
#ifndef IS_ROCM
                        PyObjHolder default_dt_owned;
#endif
                        if (!req_dtype || req_dtype == Py_None) {
#ifdef IS_ROCM
                            if (rocm_state) {
                                // The ordinary getter reads this live install state. A
                                // replaced getter belongs to the Python continuation.
                                static auto* getter_key = PyUnicode_InternFromString("get_default_dtype");
                                static auto* misc_key = PyUnicode_InternFromString("core_misc");
                                auto* root = PyTuple_GET_ITEM(get_default_dtype, 0);
                                if (PyDict_CheckExact(root)
                                        && PyDict_GetItem(root, getter_key) == PyTuple_GET_ITEM(get_default_dtype, 1)) {
                                    auto* misc = PyDict_GetItem(ctx_state, misc_key);
                                    if (misc && PyDict_CheckExact(misc))
                                        req_dtype = PyDict_GetItem(misc, empty_kw_dtype);
                                }
                            }
#else
                            if (get_default_dtype != Py_None) {
                                default_dt_owned.obj = PyObject_CallNoArgs(get_default_dtype);
                                if (!default_dt_owned.obj) return nullptr;
                                req_dtype = default_dt_owned.obj;
                            }
#endif
                        }
                        const char* dt_cstr = nullptr;
                        if (req_dtype && req_dtype != Py_None) {
                            if (PyUnicode_CheckExact(req_dtype)) {
                                Py_ssize_t length;
                                dt_cstr = PyUnicode_AsUTF8AndSize(req_dtype, &length);
                                if (!dt_cstr) return nullptr;
                                if (memchr(dt_cstr, '\0', length)) dt_cstr = nullptr;
                            } else {
                                PyObject* cached = PyDict_GetItem(dtype_cache, req_dtype);
                                if (cached && PyUnicode_CheckExact(cached))
                                    dt_cstr = PyUnicode_AsUTF8(cached);
                            }
                        }
                        if (dt_cstr) {
                            PyObject* fimpls = PyDict_GetItem(ctx_state, empty_fimpls_key);
                            PyObject* name_key = zero_fill ? zeros_name_key : empty_name_key;
                            PyObject* cur_impl_borrowed = nullptr;
                            PyObjHolder cur_impl_owned;
                            if (fimpls) {
                                if (PyDict_CheckExact(fimpls)) {
                                    cur_impl_borrowed = PyDict_GetItem(fimpls, name_key);
                                } else {
                                    cur_impl_owned.obj = PyObject_GetItem(fimpls, name_key);
                                    if (!cur_impl_owned.obj) PyErr_Clear();
                                    cur_impl_borrowed = cur_impl_owned.obj;
                                }
                            }
                            PyObject* expected_func = PyTuple_GET_ITEM(state, 8);
                            PyObject* expected_args = PyTuple_GET_ITEM(state, 9);
                            auto partial_unchanged = [&](PyObject* impl) -> bool {
                                if (expected_func == Py_None || expected_args == Py_None) return false;
                                static PyObject* k_func = PyUnicode_InternFromString("func");
                                static PyObject* k_args = PyUnicode_InternFromString("args");
                                static PyObject* k_kw = PyUnicode_InternFromString("keywords");
                                if (!k_func || !k_args || !k_kw) return false;
                                PyObjHolder cur_func;
                                cur_func.obj = PyObject_GetAttr(impl, k_func);
                                if (!cur_func.obj) { PyErr_Clear(); return false; }
                                if (cur_func.obj != expected_func) return false;
                                PyObjHolder cur_args;
                                cur_args.obj = PyObject_GetAttr(impl, k_args);
                                if (!cur_args.obj) { PyErr_Clear(); return false; }
                                if (cur_args.obj != expected_args) {
                                    if (!PyTuple_CheckExact(cur_args.obj)
                                            || PyTuple_GET_SIZE(cur_args.obj) != PyTuple_GET_SIZE(expected_args))
                                        return false;
                                    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected_args); ++i) {
                                        if (PyTuple_GET_ITEM(cur_args.obj, i) != PyTuple_GET_ITEM(expected_args, i))
                                            return false;
                                    }
                                }
                                PyObjHolder cur_kw;
                                cur_kw.obj = PyObject_GetAttr(impl, k_kw);
                                if (!cur_kw.obj) { PyErr_Clear(); return false; }
                                if (cur_kw.obj != Py_None
                                        && !(PyDict_CheckExact(cur_kw.obj) && PyDict_GET_SIZE(cur_kw.obj) == 0))
                                    return false;
                                return true;
                            };
                            if (cur_impl_borrowed == default_impl && partial_unchanged(cur_impl_borrowed)) {
                                try {
                                    GraphEntryScope entry{true};
                                    PyObject* size_type = nullptr;
#ifdef IS_ROCM
                                    size_type = PyTuple_GET_ITEM(get_default_dtype, 3);
#endif
                                    PyObject* res = accelerator_fast_empty_args(
                                        args, n, dt_cstr, tensor_type, dev_id, zero_fill, size_type);
                                    if (!res) return nullptr;
                                    if (res != Py_None) return res;
                                    Py_DECREF(res);
                                } catch (const std::exception& error) {
                                    if (!PyErr_Occurred())
                                        PyErr_SetString(python_error_class(error), error.what());
                                    return nullptr;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)state; (void)zero_fill;
#endif
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}

PyObject* eager_empty_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_alloc_call(state, args, n, keywords, false);
}

PyObject* eager_zeros_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_alloc_call(state, args, n, keywords, true);
}

void init_empty_interns() {
    if (!empty_kw_device) {
        empty_kw_device = PyUnicode_InternFromString("device");
        empty_kw_dtype = PyUnicode_InternFromString("dtype");
        empty_kw_requires_grad = PyUnicode_InternFromString("requires_grad");
        empty_fresh_key = PyUnicode_InternFromString("_fresh_cuda_empty");
        empty_fimpls_key = PyUnicode_InternFromString("factory_implementations");
        empty_name_key = PyUnicode_InternFromString("empty");
        zeros_name_key = PyUnicode_InternFromString("zeros");
        empty_type_attr = PyUnicode_InternFromString("type");
        empty_index_attr = PyUnicode_InternFromString("index");
    }
}
void snapshot_partial_metadata(PyObject* impl, PyObjHolder& out_func, PyObjHolder& out_args) {
    PyObjHolder f;
    f.obj = PyObject_GetAttrString(impl, "func");
    if (!f.obj) PyErr_Clear();
    PyObjHolder a;
    a.obj = PyObject_GetAttrString(impl, "args");
    if (!a.obj) PyErr_Clear();
    PyObjHolder kw;
    kw.obj = PyObject_GetAttrString(impl, "keywords");
    if (!kw.obj) PyErr_Clear();
    const bool empty_kw = kw.obj && (kw.obj == Py_None
        || (PyDict_CheckExact(kw.obj) && PyDict_GET_SIZE(kw.obj) == 0));
    if (f.obj && a.obj && PyTuple_CheckExact(a.obj) && empty_kw) {
        out_func.obj = f.release();
        out_args.obj = a.release();
    } else {
        Py_INCREF(Py_None);
        out_func.obj = Py_None;
        Py_INCREF(Py_None);
        out_args.obj = Py_None;
    }
}
#endif
} // namespace

PyObject* make_fast_empty(PyObject* fallback, PyObject* tensor_type,
    PyObject* factories_dict, PyObject* orig_fresh_empty,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype) {
#if PY_VERSION_HEX >= 0x03090000
    init_empty_interns();
    static PyMethodDef empty_method = {
        "empty", reinterpret_cast<PyCFunction>(eager_empty_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* def_dt = get_default_dtype ? get_default_dtype : Py_None;
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state;
    state.obj = PyTuple_Pack(10, fallback, tensor_type, factories_dict,
        orig_fresh_empty, dtype_cache, default_impl, ctx_state, def_dt,
        expected_func.obj, expected_args.obj);
    if (!state.obj) return nullptr;
    PyObjHolder owner;
    owner.obj = PyObject_GetAttrString(fallback, "__module__");
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&empty_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)factories_dict; (void)orig_fresh_empty;
    (void)dtype_cache; (void)default_impl; (void)ctx_state; (void)get_default_dtype;
    Py_INCREF(fallback);
    return fallback;
#endif
}

#if PY_VERSION_HEX >= 0x03090000
static PyObject* zeros_like_name_key = nullptr;
static PyObject* zeros_like_var_key = nullptr;
static PyObject* zeros_like_is_meta = nullptr;
static PyObject* zeros_like_torch_meta = nullptr;
static PyObject* zeros_like_torch_meta_data = nullptr;

inline void init_zeros_like_interns() {
    init_empty_interns();
    if (!zeros_like_name_key) {
        zeros_like_name_key = PyUnicode_InternFromString("zeros_like");
        zeros_like_var_key = PyUnicode_InternFromString("Var");
        zeros_like_is_meta = PyUnicode_InternFromString("_is_meta");
        zeros_like_torch_meta = PyUnicode_InternFromString("_jittor_torch_meta");
        zeros_like_torch_meta_data = PyUnicode_InternFromString("_jittor_torch_meta_data");
    }
}

static PyObject* eager_zeros_like_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), keywords);
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    if (n == 1 && !keywords) {
        const BackendId accel_backend = accelerator_backend_id();
        if (!keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && runtime_use_cuda()
                && is_fast_eager_accel_backend(accel_backend)) {
            PyObject* x = args[0];
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
            PyObject* ns_dict = PyTuple_GET_ITEM(state, 2);
            PyObject* default_impl = PyTuple_GET_ITEM(state, 3);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 4);
            PyObject* expected_func = PyTuple_GET_ITEM(state, 5);
            PyObject* expected_args = PyTuple_GET_ITEM(state, 6);
            if (reinterpret_cast<PyObject*>(Py_TYPE(x)) == tensor_type
                    && GET_INITED_FLAG(VarHolder, 1, x)
                    && PyDict_CheckExact(ns_dict)
                    && PyDict_GetItem(ns_dict, zeros_like_var_key) == tensor_type) {
                bool meta_blocked = false;
                PyObject** dict_ptr = _PyObject_GetDictPtr(x);
                if (dict_ptr && *dict_ptr && PyDict_CheckExact(*dict_ptr) && PyDict_GET_SIZE(*dict_ptr) > 0) {
                    PyObject* d = *dict_ptr;
                    auto truthy = [&](PyObject* k) -> bool {
                        PyObject* v = PyDict_GetItem(d, k);
                        return v != nullptr && v != Py_None && v != Py_False;
                    };
                    meta_blocked = truthy(zeros_like_is_meta) || truthy(zeros_like_torch_meta)
                        || truthy(zeros_like_torch_meta_data);
                }
                if (!meta_blocked && !has_blocking_torch_wrapper_state(x)) {
                    auto* vh = GET_RAW_PTR(VarHolder, x);
                    Var* xv = vh->var;
                    auto has_canonical_contiguous_strides = [](const Var* v) -> bool {
                        if (!v->is_contiguous()) return false;
                        if (v->storage_strides.size() == 0) return true;
                        const size_t nd = v->shape.size();
                        if (v->storage_strides.size() != nd) return false;
                        int64 expected = 1;
                        for (size_t i = nd; i-- > 0;) {
                            if (v->storage_strides[i] != expected) return false;
                            expected *= v->shape[i];
                        }
                        return true;
                    };
                    if (xv && !xv->is_meta && xv->num > 0
                            && has_canonical_contiguous_strides(xv)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == accel_backend) {
                        int dev_id = xv->device_id;
                        if (dev_id < 0) dev_id = xv->placement.device.index;
                        if (dev_id >= 0 && dev_id < 64) {
                            const NanoString dtype = xv->dtype();
                            const bool dt_ok = (dtype == ns_float32 || dtype == ns_float16
                                || dtype == ns_bfloat16 || dtype == ns_float64
                                || dtype == ns_int64 || dtype == ns_int32
                                || dtype == ns_int16 || dtype == ns_int8
                                || dtype == ns_uint8 || dtype == ns_bool);
                            if (dt_ok) {
                                PyObject* fimpls = PyDict_CheckExact(ctx_state)
                                    ? PyDict_GetItem(ctx_state, empty_fimpls_key) : nullptr;
                                PyObject* cur_impl = nullptr;
                                PyObjHolder cur_owned;
                                if (fimpls) {
                                    if (PyDict_CheckExact(fimpls)) {
                                        cur_impl = PyDict_GetItem(fimpls, zeros_like_name_key);
                                    } else {
                                        cur_owned.obj = PyObject_GetItem(fimpls, zeros_like_name_key);
                                        if (!cur_owned.obj) PyErr_Clear();
                                        cur_impl = cur_owned.obj;
                                    }
                                }
                                bool delegate_ok = (cur_impl == default_impl);
                                if (delegate_ok && expected_func != Py_None && expected_args != Py_None) {
                                    static PyObject* k_func = PyUnicode_InternFromString("func");
                                    static PyObject* k_args = PyUnicode_InternFromString("args");
                                    static PyObject* k_kw = PyUnicode_InternFromString("keywords");
                                    PyObjHolder cf(PyObject_GetAttr(cur_impl, k_func));
                                    PyObjHolder ca(PyObject_GetAttr(cur_impl, k_args));
                                    PyObjHolder ck(PyObject_GetAttr(cur_impl, k_kw));
                                    if (!cf.obj || !ca.obj || !ck.obj) {
                                        PyErr_Clear();
                                        delegate_ok = false;
                                    } else if (cf.obj != expected_func) {
                                        delegate_ok = false;
                                    } else if (ca.obj != expected_args) {
                                        if (!PyTuple_CheckExact(ca.obj)
                                                || PyTuple_GET_SIZE(ca.obj) != PyTuple_GET_SIZE(expected_args)) {
                                            delegate_ok = false;
                                        } else {
                                            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected_args); ++i) {
                                                if (PyTuple_GET_ITEM(ca.obj, i) != PyTuple_GET_ITEM(expected_args, i)) {
                                                    delegate_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (delegate_ok && ck.obj != Py_None
                                            && !(PyDict_CheckExact(ck.obj) && PyDict_GET_SIZE(ck.obj) == 0)) {
                                        delegate_ok = false;
                                    }
                                }
                                if (delegate_ok) {
                                    try {
                                        auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
                                        // Re-read holder var and copy shape by value after delegate checks;
                                        // acquire executor ownership non-blockingly so the GIL is never dropped.
                                        Var* xv_now = vh->var;
                                        int dev_now = (xv_now && xv_now->device_id >= 0)
                                            ? xv_now->device_id
                                            : (xv_now ? xv_now->placement.device.index : -1);
                                        if (xv_now && !xv_now->is_meta && xv_now->num > 0
                                                && has_canonical_contiguous_strides(xv_now)
                                                && xv_now->placement.explicit_backend
                                                && xv_now->placement.device.backend == accel_backend
                                                && xv_now->dtype() == dtype
                                                && dev_now == dev_id) {
                                            const NanoVector shape = xv_now->shape;
                                            const bool is_scalar = (shape.size() == 0);
                                            VarPtr out;
                                            bool launched = false;
                                            {
                                                struct TryZerosLikeScope {
                                                    PrimaryCtxVerifiedScope primary_ctx_scope;
                                                    TryExecutorEntryScope try_entry;
                                                    std::unique_ptr<ExecutorEntryScope> slow_entry;
                                                    ScopedDeviceSwitchGuard device_guard;
                                                    DirectLaunchScope launch_guard;
                                                    LaunchErrorScope error_scope;
                                                    bool acquired = false;
                                                    explicit TryZerosLikeScope(int d, BackendId b)
                                                        : primary_ctx_scope(
#if defined(IS_CUDA) && !defined(IS_COREX)
                                                              (b == BackendId::Cuda) ? d : -1
#else
                                                              -1
#endif
                                                          ),
                                                          error_scope({b, d}) {
                                                        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                                                                && backend_compute_stream_owned_here()))) {
                                                            launch_guard.begin_compute({b, d}, false);
                                                            acquired = true;
                                                            return;
                                                        }
                                                        if (!try_entry.owns) {
                                                            slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
                                                            if (!slow_entry->entered) {
                                                                slow_entry.reset();
                                                                return;
                                                            }
                                                        }
                                                        device_guard.switch_to(d, current_device());
                                                        launch_guard.begin_compute({b, d}, true);
                                                        acquired = true;
                                                    }
                                                };
                                                TryZerosLikeScope scope(dev_id, accel_backend);
                                                if (scope.acquired) {
                                                    out = alloc_cuda_var(shape, dtype, dev_id, is_scalar);
                                                    StepTraceDirectOpScope trace("cuda_fast_zeros", dev_id, out->size);
#if defined(IS_CUDA) && !defined(IS_COREX)
                                                    if (accel_backend == BackendId::Cuda) {
                                                        cuda_fill_bytes(out->mem_ptr, Device{BackendId::Cuda, dev_id}, 0, out->size);
                                                        scope.launch_guard.complete();
                                                        launched = true;
                                                    }
#endif
#ifdef IS_ACL
                                                    if (accel_backend == BackendId::Acl) {
                                                        if (acl_eager_memset_zero(out->mem_ptr, static_cast<size_t>(out->size), dev_id)) {
                                                            scope.launch_guard.complete();
                                                            launched = true;
                                                        }
                                                    }
#endif
                                                }
                                            }
                                            if (launched) {
                                                PyObjHolder result(make_py_var_typed(type, std::move(out), false));
                                                if (!result.obj) return nullptr;
                                                static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
                                                if (PyObject_SetAttr(result.obj, k_ext_mutable, Py_True) < 0) return nullptr;
                                                return result.release();
                                            }
                                        }
                                    } catch (const std::exception& error) {
                                        if (!PyErr_Occurred())
                                            PyErr_SetString(python_error_class(error), error.what());
                                        return nullptr;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)state;
#endif
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), keywords);
}
#endif

PyObject* make_fast_zeros_like(PyObject* fallback, PyObject* tensor_type,
    PyObject* namespace_dict, PyObject* default_impl, PyObject* ctx_state) {
#if PY_VERSION_HEX >= 0x03090000
    init_zeros_like_interns();
    static PyMethodDef zeros_like_method = {
        "zeros_like", reinterpret_cast<PyCFunction>(eager_zeros_like_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state(PyTuple_Pack(7, fallback, tensor_type, namespace_dict,
        default_impl, ctx_state, expected_func.obj, expected_args.obj));
    if (!state.obj) return nullptr;
    PyObjHolder owner(PyObject_GetAttrString(fallback, "__module__"));
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&zeros_like_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)namespace_dict; (void)default_impl; (void)ctx_state;
    Py_INCREF(fallback);
    return fallback;
#endif
}

PyObject* make_fast_zeros(PyObject* fallback, PyObject* tensor_type,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype) {
#if PY_VERSION_HEX >= 0x03090000
    init_empty_interns();
    static PyMethodDef zeros_method = {
        "zeros", reinterpret_cast<PyCFunction>(eager_zeros_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* def_dt = get_default_dtype ? get_default_dtype : Py_None;
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state;
    state.obj = PyTuple_Pack(10, fallback, tensor_type, Py_None,
        Py_None, dtype_cache, default_impl, ctx_state, def_dt,
        expected_func.obj, expected_args.obj);
    if (!state.obj) return nullptr;
    PyObjHolder owner;
    owner.obj = PyObject_GetAttrString(fallback, "__module__");
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&zeros_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)dtype_cache; (void)default_impl; (void)ctx_state; (void)get_default_dtype;
    Py_INCREF(fallback);
    return fallback;
#endif
}

namespace compat_fast_detail {

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
static inline bool f64_fits_f32(double v) {
    if (!std::isfinite(v) || v == 0.0) return true;
    float f = static_cast<float>(v);
    return std::isfinite(f) && f != 0.0f;
}

static inline int float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static inline bool var_holder_is_detached_or_no_grad(VarHolder* h, bool allow_disabled = true) {
    if (runtime_flag_no_grad()) return true;
    auto non_trainable = [allow_disabled](Var* v) {
        if (!v) return false;
        if (allow_disabled && v->autograd_alias && v->autograd_alias->inherit_requires_grad)
            v->refresh_alias_requires_grad();
        return v->is_stop_grad() || (allow_disabled && v->flag(VarFlags::_requires_grad_disabled));
    };
    if (!h || !non_trainable(h->var)) return false;
    if (h->view && h->view->base && h->view->base->var && !non_trainable(h->view->base->var))
        return false;
    return true;
}

struct MutableCudaDst {
    VarHolder* holder = nullptr;
    Var* var = nullptr;
    Var* root = nullptr;
    void* ptr = nullptr;
    Allocator* alloc = nullptr;
    size_t allocation = 0;
    int dev_id = -1;
};

// Uses shared jittor::is_pure_view_op / jittor::finished_view_op_blocks_inplace_write from core/op.h.

static bool resolve_cuda_mutable_dst(
    PyObject* dst_obj, MutableCudaDst& out,
    const Op* const* ignored_ops = nullptr, int n_ignored = 0
) {
    const BackendId accel_backend = accelerator_backend_id();
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_fast_eager_accel_backend(accel_backend)
            || !is_plain_frontend_var(dst_obj)
            || has_blocking_torch_wrapper_state(dst_obj, accel_backend == BackendId::Cuda))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    Var* dst = dst_holder->var;
    if (!dst || dst->num <= 0 || !dst->is_contiguous()
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed)
            || PREDICT_BRANCH_NOT_TAKEN(
                dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (!var_targets_accel(dst, accel_backend))
        return false;
    if (dst_holder->view && !dst_holder->storage_view_is_physical())
        return false;
    VarHolder* view_base = (dst_holder->view && dst_holder->view->base)
        ? dst_holder->view->base : dst_holder;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }

    Var* dst_root = nullptr;
    void* dst_ptr = nullptr;
    Allocator* dst_alloc = nullptr;
    size_t dst_allocation = 0;
    Op* allowed_base_out_op = nullptr;

    if (!dst->is_finished() && !dst->mem_ptr && dst->input()
            && dst->input()->is_op(op_ids::empty())
            && dst->_outputs.empty() && !dst->share_src && !dst->share_next
            && !dst->capture_owners && !dst_holder->view && !dst_holder->views) {
        dst_holder->sync(false, false);
        dst = dst_holder->var;
        if (!dst || dst->num <= 0 || !dst->is_contiguous()
                || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed))
            return false;
    }
    if (dst->mem_ptr && dst->is_finished()) {
        if (!dst->allocator || !dst->allocator->is_cuda()) return false;
        dst_root = dst;
        dst_ptr = dst->mem_ptr;
        dst_alloc = dst->allocator;
        dst_allocation = dst->allocation;
    } else if (!dst->is_finished() && dst->is_contiguous() && dst->share_src) {
        if (!dst->_outputs.empty() || dst->capture_owners) return false;
        static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
        static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
        Var* base = dst->share_src;
        if (!base->mem_ptr || !base->is_finished() || !base->allocator
                || !base->allocator->is_cuda() || !base->is_contiguous()
                || base->flag(VarFlags::_kept) || base->flag(VarFlags::_execution_failed))
            return false;
        Var* cur = dst;
        Op* last_op = nullptr;
        int hops = 0;
        while (cur && cur != base && !cur->is_finished()) {
            if (++hops > 16) return false;
            Op* op = cur->input();
            if (!op || op_has_control_deps(op) || op->_inputs.empty()
                    || !op->saved_storage_versions.empty())
                return false;
            if (!op->is_op(op_ids::getitem())
                    && !(has_op("reshape") && op->is_op(reshape_id))
                    && !(has_op("clone") && op->is_op(clone_id)))
                return false;
            if (cur != dst && !cur->_outputs.empty()) {
                for (Op* o : cur->_outputs)
                    if (o != last_op) return false;
            }
            last_op = op;
            cur = op->inputs().front();
        }
        if (cur != base) return false;
        if (dst->share_offset < 0
                || static_cast<size_t>(dst->share_offset) + static_cast<size_t>(dst->size)
                    > static_cast<size_t>(base->size))
            return false;
        dst_root = base;
        dst_ptr = static_cast<char*>(base->mem_ptr) + dst->share_offset;
        dst_alloc = base->allocator;
        dst_allocation = base->allocation;
        allowed_base_out_op = last_op;
    } else {
        return false;
    }

    const int dev_id = dst_root->device_id < 0
        ? allocation_device(dst_alloc).index : dst_root->device_id;
    if (dev_id < 0) return false;

    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    bool saw_saved_ver = false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto check_member = [&](Var* m) -> bool {
            if (!m) return true;
            bool overlaps = (m == dst || m == dst_root);
            if (!overlaps && m->mem_ptr && m->allocator == dst_alloc
                    && m->allocation == dst_allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return true;
            if (m->capture_owners) return false;
            if (m->input() && !m->input()->saved_storage_versions.empty()) {
                if (!(m->is_finished() && m->mem_ptr && m->input()->is_finished()))
                    return false;
                saw_saved_ver = true;
            }
            for (Op* out_op : m->_outputs) {
                if (m == dst_root && allowed_base_out_op && out_op == allowed_base_out_op)
                    continue;
                if (ignored_ops) {
                    bool skip = false;
                    for (int ii = 0; ii < n_ignored; ++ii) {
                        if (ignored_ops[ii] == out_op) { skip = true; break; }
                    }
                    if (skip) continue;
                }
                if (!finished_view_op_blocks_inplace_write(out_op, saw_saved_ver))
                    continue;
                return false;
            }
            return true;
        };
        if (!check_member(dst_root)) return false;
        if (dst_root->share_next) {
            for (Var* m = dst_root->share_next; m != dst_root; m = m->share_next) {
                if (!check_member(m)) return false;
            }
        }
    }
    if (saw_saved_ver && !saved_storage_readers({dst_root}).empty())
        return false;

    out.holder = dst_holder;
    out.var = dst;
    out.root = dst_root;
    out.ptr = dst_ptr;
    out.alloc = dst_alloc;
    out.allocation = dst_allocation;
    out.dev_id = dev_id;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (accel_backend == BackendId::Cuda) {
        cuda_assert_primary_context(dev_id);
    }
#endif
    return true;
}

static void note_cuda_mutable_span_written(
    const MutableCudaDst& d, const void* span_ptr, size_t span_bytes
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (d.alloc && d.alloc->is_cuda() && d.dev_id >= 0
            && accelerator_backend_id() == BackendId::Cuda) {
        cuda_assert_primary_context(d.dev_id);
    }
#endif
    // As in _copy_into, one write advances the destination token once.
    // Ordinary views already share it, while .data only shares the bytes.
    d.var->note_storage_mutation();
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(span_ptr);
    const uintptr_t dst_hi = dst_lo + span_bytes;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto version = d.var->peek_storage_version();
        auto invalidate_peer = [&](Var* m) {
            if (m == d.var) return;
            bool overlaps = (m == d.root);
            if (!overlaps && m->mem_ptr && m->allocator == d.alloc
                    && m->allocation == d.allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return;
            // A write through an independent counter invalidates cached
            // scalar reads without changing the peer's saved tensor version.
            auto peer = m->peek_storage_version();
            if (peer && peer != version)
                peer->externally_visible.store(true, std::memory_order_relaxed);
        };
        invalidate_peer(d.root);
        if (d.root->share_next) {
            for (Var* m = d.root->share_next; m != d.root; m = m->share_next)
                invalidate_peer(m);
        }
    }
    auto ver = d.holder->ensure_autograd_alias()->version;
    ++*ver;
    if (d.holder->view && d.holder->view->base) {
        auto bver = d.holder->view->base->ensure_autograd_alias()->version;
        if (bver != ver) ++*bver;
    }
}

static void note_cuda_mutable_dst_written(const MutableCudaDst& d) {
    note_cuda_mutable_span_written(d, d.ptr, static_cast<size_t>(d.var->size));
}

struct ReadyCudaSrc {
    const void* ptr = nullptr;
    Allocator* alloc = nullptr;
    size_t allocation = 0;
    NanoString dtype;
};

static bool resolve_cuda_readable_src(
    Var* src, const NanoVector& expected_shape, int expected_dev_id,
    bool allow_float_cast, ReadyCudaSrc& out, Var** pending_root_out = nullptr
) {
    if (!src || src->shape != expected_shape || src->flag(VarFlags::_execution_failed)) return false;
    if (src->placement.explicit_backend && src->placement.device.backend != accelerator_backend_id())
        return false;
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    Var* sv = src;
    int hops = 0;
    while (sv && !sv->is_finished()) {
        if (++hops > 16) return false;
        Op* op = sv->input();
        if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
        if ((has_op("clone") && op->is_op(clone_id))
                || (has_op("reshape") && op->is_op(reshape_id))) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num || prev->dtype() != sv->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        if (allow_float_cast && op->is_op(op_ids::unary())
                && op->ns == ns_cast && sv->dtype() == ns_float32) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num
                    || (prev->dtype() != ns_float16 && prev->dtype() != ns_bfloat16)
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || !sv->allocator->is_cuda() || !sv->is_contiguous())
            return false;
        const int src_dev = sv->device_id < 0
            ? allocation_device(sv->allocator).index : sv->device_id;
        if (src_dev != expected_dev_id) return false;
        out.ptr = sv->mem_ptr;
        out.alloc = sv->allocator;
        out.allocation = sv->allocation;
        out.dtype = sv->dtype();
        return true;
    }
    if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        Op* sop = sv->input();
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))
                    && !(has_op("clone") && sop->is_op(clone_id))))
            return false;
        Var* base = sv->share_src;
        if (base->mem_ptr && base->is_finished() && base->allocator
                && base->allocator->is_cuda() && base->is_contiguous()
                && !base->flag(VarFlags::_execution_failed)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base) {
                const int base_dev = base->device_id < 0
                    ? allocation_device(base->allocator).index : base->device_id;
                if (base_dev == expected_dev_id
                        && sv->share_offset >= 0
                        && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                            <= static_cast<size_t>(base->size)) {
                    out.ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                    out.alloc = base->allocator;
                    out.allocation = base->allocation;
                    out.dtype = sv->dtype();
                    return true;
                }
            }
        }
    }
    if (pending_root_out && !sv->is_finished() && sv->is_contiguous()
            && (!sv->placement.explicit_backend || sv->placement.device.backend == BackendId::Cuda)) {
        *pending_root_out = sv;
    }
    return false;
}
#endif

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
struct ReadyHostSrc {
    const void* ptr = nullptr;
    Var* owner_var = nullptr;
    NanoString dtype;
};

struct InflightH2DEntry {
    VarStoragePtr host_storage;
    BackendEvent done{};
    int dev_id = 0;
};

// Process-lifetime heap singleton (intentionally never destroyed during
// static teardown) so unconfirmed DMA source storages remain pinned even if
// shutdown stream synchronization fails or static teardown runs in arbitrary order.
struct H2DInflightState {
    std::mutex mutex;
    std::list<InflightH2DEntry> inflight;
    vector<vector<BackendEvent>> event_pool;
    vector<VarStoragePtr> retained_uncertain_storages;
};

static H2DInflightState& h2d_inflight_state() {
    static auto* st = new H2DInflightState();
    return *st;
}

static std::once_flag h2d_hooks_once;

static void retain_uncertain_h2d_storage(VarStoragePtr&& storage) noexcept {
    if (!storage) return;
    try {
        auto& st = h2d_inflight_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.retained_uncertain_storages.push_back(std::move(storage));
    } catch (...) {
        // Keep the host storage unrecycled if retention storage cannot grow
        // while an asynchronous transfer's completion state is uncertain.
        (void)storage.release_raw();
    }
}

static void drain_h2d_inflight(bool wait_all, bool ignore_errors = false) {
    const BackendId accel_backend = accelerator_backend_id();
    if (accel_backend != BackendId::Cuda && accel_backend != BackendId::Acl) return;
    const auto& ops = backend_ops(accel_backend);
    auto& st = h2d_inflight_state();
    std::list<InflightH2DEntry> finished;
    vector<BackendEvent> to_destroy;
    if (wait_all) {
        std::list<InflightH2DEntry> all_entries;
        vector<vector<BackendEvent>> pooled_events;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            // Both splice and vector::swap are noexcept and perform zero heap
            // allocation, so no OOM unwind can drop unsynchronized entries.
            all_entries.splice(all_entries.end(), st.inflight);
            pooled_events.swap(st.event_pool);
        }
        auto destroy_event_quiet = [&](BackendEvent& evt) noexcept {
            if (!ops.event_destroy) return;
            try {
                ops.event_destroy(evt);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "Async H2D shutdown event destroy failed: %s\n", error.what());
            } catch (...) {}
        };
        for (auto it = all_entries.begin(); it != all_entries.end(); ++it) {
            if (ops.event_synchronize) {
                if (ignore_errors) {
                    bool sync_ok = false;
                    try {
                        ops.event_synchronize(it->done);
                        sync_ok = true;
                    } catch (const std::exception& error) {
                        // Retain host storage FIRST (noexcept, zero throw) before
                        // non-throwing stderr diagnostic so OOM can never unwind
                        // `all_entries` and free unsynchronized DMA sources.
                        retain_uncertain_h2d_storage(std::move(it->host_storage));
                        std::fprintf(stderr, "Async H2D shutdown synchronize failed: %s\n", error.what());
                    } catch (...) {
                        retain_uncertain_h2d_storage(std::move(it->host_storage));
                        std::fprintf(stderr, "Async H2D shutdown synchronize failed: unknown error\n");
                    }
                    if (sync_ok) {
                        it->host_storage.reset();
                        destroy_event_quiet(it->done);
                    }
                } else {
                    try {
                        ops.event_synchronize(it->done);
                    } catch (...) {
                        // Retain all remaining unsynchronized buffers so host memory
                        // is not recycled while DMA completion is uncertain.
                        for (auto rem = it; rem != all_entries.end(); ++rem) {
                            retain_uncertain_h2d_storage(std::move(rem->host_storage));
                            destroy_event_quiet(rem->done);
                        }
                        for (auto& pool : pooled_events) {
                            for (auto& evt : pool) destroy_event_quiet(evt);
                        }
                        throw;
                    }
                    it->host_storage.reset();
                    if (ops.event_destroy) {
                        try {
                            ops.event_destroy(it->done);
                        } catch (...) {
                            for (auto rem = std::next(it); rem != all_entries.end(); ++rem) {
                                retain_uncertain_h2d_storage(std::move(rem->host_storage));
                                destroy_event_quiet(rem->done);
                            }
                            for (auto& pool : pooled_events) {
                                for (auto& evt : pool) destroy_event_quiet(evt);
                            }
                            throw;
                        }
                    }
                }
            } else {
                retain_uncertain_h2d_storage(std::move(it->host_storage));
            }
        }
        all_entries.clear();
        if (ops.event_destroy) {
            for (auto& pool : pooled_events) {
                for (auto& evt : pool) {
                    if (ignore_errors) {
                        destroy_event_quiet(evt);
                    } else {
                        ops.event_destroy(evt);
                    }
                }
            }
        }
        return;
    } else {
        std::lock_guard<std::mutex> lock(st.mutex);
        while (!st.inflight.empty()) {
            auto& front = st.inflight.front();
            if (!ops.event_query || !ops.event_query(front.done)) break;
            if (front.dev_id >= 0) {
                if ((int)st.event_pool.size() <= front.dev_id)
                    st.event_pool.resize(front.dev_id + 1);
                st.event_pool[front.dev_id].push_back(front.done);
            } else {
                to_destroy.push_back(front.done);
            }
            finished.splice(finished.end(), st.inflight, st.inflight.begin());
        }
    }
    // Release VarStorages and destroy events OUTSIDE h2d_inflight_mutex to avoid
    // any lock-order inversion with SFRLAllocator::mutex -> gc_all().
    finished.clear();
    if (ops.event_destroy) {
        for (auto& evt : to_destroy) {
            if (ignore_errors) {
                try {
                    ops.event_destroy(evt);
                } catch (const std::exception& error) {
                    LOGe << "Async H2D shutdown event destroy failed:" << error.what();
                } catch (...) {}
            } else {
                ops.event_destroy(evt);
            }
        }
    }
}

static void gc_drain_h2d_inflight() {
    drain_h2d_inflight(false, false);
}

static void cleanup_h2d_inflight() {
    drain_h2d_inflight(true, true);
}

struct PreparedH2DHold {
    std::list<InflightH2DEntry> node;
    BackendEvent evt{};
    int dev_id = -1;
    bool ready = false;

    ~PreparedH2DHold() {
        if (ready && !node.empty()) {
            const auto& ops = backend_ops(evt.device.backend);
            if (ops.event_destroy) {
                try {
                    ops.event_destroy(evt);
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "Async H2D rollback event destroy failed: %s\n", error.what());
                } catch (...) {}
            }
            node.clear();
        }
    }
};

static bool prepare_h2d_inflight(Device dev, const ReadyHostSrc& hsrc, PreparedH2DHold& out) {
    if (!hsrc.owner_var || !hsrc.ptr)
        return false;
    const auto& ops = backend_ops(dev.backend);
    if (!ops.event_create || !ops.event_record || !ops.event_query
            || !ops.event_synchronize || !ops.event_destroy)
        return false;

    std::call_once(h2d_hooks_once, []() {
        register_pinned_gc_hook(&gc_drain_h2d_inflight);
        register_cleanup_callback(&cleanup_h2d_inflight);
    });

    drain_h2d_inflight(false, false);

    // Backpressure if a burst of non-blocking transfers outpaces GPU completion.
    {
        auto& st = h2d_inflight_state();
        std::list<InflightH2DEntry> oldest;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            if (st.inflight.size() >= 256) {
                oldest.splice(oldest.end(), st.inflight, st.inflight.begin());
            }
        }
        if (!oldest.empty()) {
            try {
                ops.event_synchronize(oldest.front().done);
            } catch (...) {
                // Retain the host storage when wait status is uncertain.
                retain_uncertain_h2d_storage(std::move(oldest.front().host_storage));
                if (ops.event_destroy) {
                    try {
                        ops.event_destroy(oldest.front().done);
                    } catch (...) {}
                }
                throw;
            }
            int old_dev = oldest.front().dev_id;
            if (old_dev >= 0) {
                std::lock_guard<std::mutex> lock(st.mutex);
                if ((int)st.event_pool.size() <= old_dev)
                    st.event_pool.resize(old_dev + 1);
                st.event_pool[old_dev].push_back(oldest.front().done);
            } else if (ops.event_destroy) {
                ops.event_destroy(oldest.front().done);
            }
            // oldest.front().host_storage frees here outside mutex.
        }
    }

    VarStoragePtr held = pin_var_storage(hsrc.owner_var);
    if (!held)
        return false;

    BackendEvent evt{};
    bool got_pooled = false;
    {
        auto& st = h2d_inflight_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        if (dev.index >= 0 && dev.index < (int)st.event_pool.size()
                && !st.event_pool[dev.index].empty()) {
            evt = st.event_pool[dev.index].back();
            st.event_pool[dev.index].pop_back();
            got_pooled = true;
        }
    }
    if (!got_pooled) {
        evt = BackendEvent{dev, ops.event_create(dev.index, false)};
    }
    try {
        // Pre-allocate the list node BEFORE backend_copy_async so post-copy commit
        // is a noexcept splice with zero dynamic allocation.
        out.node.emplace_back(InflightH2DEntry{std::move(held), evt, dev.index});
    } catch (...) {
        ops.event_destroy(evt);
        throw;
    }
    out.evt = evt;
    out.dev_id = dev.index;
    out.ready = true;
    return true;
}

static void commit_h2d_inflight(PreparedH2DHold& hold) noexcept {
    auto& st = h2d_inflight_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.inflight.splice(st.inflight.end(), hold.node);
    hold.ready = false;
}

static bool resolve_host_readable_src(
    Var* src, const NanoVector& expected_shape, ReadyHostSrc& out, Var** pending_root_out = nullptr
) {
    if (!src || src->shape != expected_shape || src->flag(VarFlags::_execution_failed)) return false;
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cpu)
        return false;
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    Var* sv = src;
    int hops = 0;
    while (sv && !sv->is_finished()) {
        if (++hops > 16) return false;
        Op* op = sv->input();
        if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
        if ((has_op("clone") && op->is_op(clone_id))
                || (has_op("reshape") && op->is_op(reshape_id))) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num || prev->dtype() != sv->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || sv->allocator->is_cuda() || !sv->is_contiguous())
            return false;
        out.ptr = sv->mem_ptr;
        out.owner_var = sv;
        out.dtype = sv->dtype();
        return true;
    }
    if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        Op* sop = sv->input();
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))
                    && !(has_op("clone") && sop->is_op(clone_id))))
            return false;
        Var* base = sv->share_src;
        if (base->mem_ptr && base->is_finished() && base->allocator
                && !base->allocator->is_cuda() && base->is_contiguous()
                && !base->flag(VarFlags::_execution_failed)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base
                    && sv->share_offset >= 0
                    && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                        <= static_cast<size_t>(base->size)) {
                out.ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                out.owner_var = base;
                out.dtype = sv->dtype();
                return true;
            }
        }
    }
    if (pending_root_out && !sv->is_finished() && sv->is_contiguous()
            && sv->placement.explicit_backend && sv->placement.device.backend == BackendId::Cpu) {
        *pending_root_out = sv;
    }
    return false;
}

static bool resolve_cpu_mutable_dst(PyObject* dst_obj, MutableCudaDst& out) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || !is_plain_frontend_var(dst_obj) || has_blocking_torch_wrapper_state(dst_obj))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    Var* dst = dst_holder->var;
    if (!dst || dst->num <= 0 || !dst->is_contiguous()
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed)
            || PREDICT_BRANCH_NOT_TAKEN(
                dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != BackendId::Cpu)
        return false;
    if (dst_holder->view && !dst_holder->storage_view_is_physical()) return false;
    VarHolder* view_base = (dst_holder->view && dst_holder->view->base) ? dst_holder->view->base : dst_holder;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }
    Var* dst_root = nullptr;
    void* dst_ptr = nullptr;
    Allocator* dst_alloc = nullptr;
    size_t dst_allocation = 0;
    Op* allowed_base_out_op = nullptr;
    if (dst->mem_ptr && dst->is_finished()) {
        if (!dst->allocator || dst->allocator->is_cuda()) return false;
        dst_root = dst;
        dst_ptr = dst->mem_ptr;
        dst_alloc = dst->allocator;
        dst_allocation = dst->allocation;
    } else if (!dst->is_finished() && dst->share_src) {
        if (!dst->_outputs.empty() || dst->capture_owners) return false;
        static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
        static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
        Var* base = dst->share_src;
        if (!base->mem_ptr || !base->is_finished() || !base->allocator
                || base->allocator->is_cuda() || !base->is_contiguous()
                || base->flag(VarFlags::_kept) || base->flag(VarFlags::_execution_failed))
            return false;
        Var* cur = dst;
        Op* last_op = nullptr;
        int hops = 0;
        while (cur && cur != base && !cur->is_finished()) {
            if (++hops > 16) return false;
            Op* op = cur->input();
            if (!op || op_has_control_deps(op) || op->_inputs.empty()
                    || !op->saved_storage_versions.empty())
                return false;
            if (!op->is_op(op_ids::getitem())
                    && !(has_op("reshape") && op->is_op(reshape_id))
                    && !(has_op("clone") && op->is_op(clone_id)))
                return false;
            if (cur != dst && !cur->_outputs.empty()) {
                for (Op* o : cur->_outputs)
                    if (o != last_op) return false;
            }
            last_op = op;
            cur = op->inputs().front();
        }
        if (cur != base || dst->share_offset < 0
                || static_cast<size_t>(dst->share_offset) + static_cast<size_t>(dst->size)
                    > static_cast<size_t>(base->size))
            return false;
        dst_root = base;
        dst_ptr = static_cast<char*>(base->mem_ptr) + dst->share_offset;
        dst_alloc = base->allocator;
        dst_allocation = base->allocation;
        allowed_base_out_op = last_op;
    } else {
        return false;
    }
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto check_member = [&](Var* m) -> bool {
            if (!m) return true;
            bool overlaps = (m == dst || m == dst_root);
            if (!overlaps && m->mem_ptr && m->allocator == dst_alloc && m->allocation == dst_allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return true;
            if (m->capture_owners) return false;
            if (m->input() && !m->input()->saved_storage_versions.empty()) return false;
            for (Op* out_op : m->_outputs) {
                if (m == dst_root && allowed_base_out_op && out_op == allowed_base_out_op)
                    continue;
                return false;
            }
            return true;
        };
        if (!check_member(dst_root)) return false;
        if (dst_root->share_next) {
            for (Var* m = dst_root->share_next; m != dst_root; m = m->share_next) {
                if (!check_member(m)) return false;
            }
        }
    }
    out.holder = dst_holder;
    out.var = dst;
    out.root = dst_root;
    out.ptr = dst_ptr;
    out.alloc = dst_alloc;
    out.allocation = dst_allocation;
    out.dev_id = -1;
    return true;
}

static bool try_cpu_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj) {
    MutableCudaDst md;
    if (!resolve_cpu_mutable_dst(dst_obj, md)) return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    Var* src = src_holder->var;
    if (!src || md.var->shape != src->shape || md.var->dtype() != src->dtype())
        return false;
    ReadyHostSrc hsrc;
    Var* pending_host = nullptr;
    if (!resolve_host_readable_src(src, md.var->shape, hsrc, &pending_host)) {
        if (!pending_host) return false;
        VarHolder root_holder(pending_host);
        root_holder.sync(false, false);
        if (!resolve_cpu_mutable_dst(dst_obj, md)) return false;
        src = src_holder->var;
        if (!src || md.var->shape != src->shape || md.var->dtype() != src->dtype())
            return false;
        if (!resolve_host_readable_src(src, md.var->shape, hsrc, nullptr)) return false;
    }
    if (hsrc.dtype != md.var->dtype()) return false;
    const size_t copy_bytes = static_cast<size_t>(md.var->size);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(md.ptr);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(hsrc.ptr);
    if (dst_addr != src_addr
            && !(dst_addr + copy_bytes <= src_addr || src_addr + copy_bytes <= dst_addr)) {
        return false;
    }
    note_cuda_mutable_dst_written(md);
    if (dst_addr != src_addr) {
        std::memcpy(md.ptr, hsrc.ptr, copy_bytes);
    }
    return true;
}
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool try_cuda_fast_copy_cat_slice_elide(PyObject* dst_obj, PyObject* src_obj) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!is_plain_frontend_var(dst_obj) || !is_plain_frontend_var(src_obj)
            || has_blocking_torch_wrapper_state(dst_obj, true)
            || has_blocking_torch_wrapper_state(src_obj, true))
        return false;
    auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
    auto* sh = GET_RAW_PTR(VarHolder, src_obj);
    if (!dh || !dh->var || !sh || !sh->var) return false;
    if (!var_holder_is_detached_or_no_grad(dh) || !var_holder_is_detached_or_no_grad(sh))
        return false;
    Var* dst = dh->var;
    Var* src = sh->var;
    if (!dst->is_finished() || !dst->mem_ptr || !dst->allocator || !dst->allocator->is_cuda()
            || !dst->is_contiguous() || dst->num <= 0
            || dst->is_meta || dst->flag(VarFlags::_kept)
            || dst->flag(VarFlags::_execution_failed)
            || dst->capture_owners)
        return false;
    if (dh->view && !dh->storage_view_is_physical())
        return false;
    {
        VarHolder* view_base = (dh->view && dh->view->base) ? dh->view->base : dh;
        for (auto* record = view_base->views; record; record = record->next) {
            if (!record->owner->storage_view_is_physical()) return false;
        }
    }
    if (src->is_finished() || src->shape != dst->shape || src->dtype() != dst->dtype()
            || src->num != dst->num || src->is_meta
            || src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed))
        return false;
    if (dst->input() && !dst->input()->saved_storage_versions.empty())
        return false;

    static const bool has_reshape = has_op("reshape");
    static const bool has_clone = has_op("clone");
    static const bool has_fcatn = has_op("fast_cat_n");
    static const bool has_concat = has_op("concat");
    static const OpId reshape_id = has_reshape ? get_op_id("reshape") : OpId{};
    static const OpId clone_id = has_clone ? get_op_id("clone") : OpId{};
    static const OpId fcatn_id = has_fcatn ? get_op_id("fast_cat_n") : OpId{};
    static const OpId concat_id = has_concat ? get_op_id("concat") : OpId{};

    // Unwrap contiguous CloneOp / ReshapeOp hops on src to reach GetitemOp.
    Var* cur = src;
    for (int hops = 0; hops < 8 && cur && !cur->is_finished(); ++hops) {
        Op* op = cur->input();
        if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty())
            return false;
        if (((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id)))
                && !op->_inputs.empty()) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != dst->num || prev->dtype() != dst->dtype()
                    || !prev->is_contiguous())
                return false;
            cur = prev;
            continue;
        }
        break;
    }
    if (!cur || cur->is_finished()) return false;
    auto* gop = dynamic_cast<GetitemOp*>(cur->input());
    if (!gop || op_has_control_deps(gop) || !gop->saved_storage_versions.empty()
            || gop->pending_dynamic_infer || gop->pending_dynamic_inputs
            || gop->_inputs.size() != 1 || gop->_outputs.size() != 1
            || gop->vs.n != 1 || !gop->vs.slices[0].is_slice())
        return false;
    Var* cat_v = gop->inputs().front();
    if (!cat_v || cat_v->is_finished() || cat_v->shape.size() != 1
            || cat_v->dtype() != dst->dtype() || cat_v->num <= 0
            || cat_v->is_meta || cat_v->flag(VarFlags::_kept)
            || cat_v->flag(VarFlags::_execution_failed))
        return false;

    Slice sl = gop->vs.slices[0].slice;
    const int64 cat_len = cat_v->shape[0];
    if ((sl.mask & 4) == 0 && sl.step == 0) return false;
    sl.fill(cat_len);
    if (sl.step != 1 || sl.start < 0 || sl.stop < sl.start
            || (sl.stop - sl.start) != dst->num)
        return false;

    Op* cat_op = cat_v->input();
    if (!cat_op || op_has_control_deps(cat_op) || !cat_op->saved_storage_versions.empty())
        return false;
    if (!((has_fcatn && cat_op->is_op(fcatn_id))
            || (has_concat && cat_op->is_op(concat_id))))
        return false;

    // Verify every input of cat_op resolves purely to an already-finished valid
    // contiguous CUDA buffer (guaranteeing no pending side effects or execution
    // errors in the elided concat), and locate the exact slice matching dst.
    Var* matched_leaf = nullptr;
    int64 offset = 0;
    for (Var* iv : cat_op->inputs()) {
        if (!iv || iv->shape.size() != 1 || iv->num < 0 || iv->dtype() != dst->dtype()
                || iv->is_meta || iv->flag(VarFlags::_kept)
                || iv->flag(VarFlags::_execution_failed))
            return false;
        Var* iv_leaf = iv;
        for (int hops = 0; hops < 4 && iv_leaf && !iv_leaf->is_finished(); ++hops) {
            Op* op = iv_leaf->input();
            if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty()
                    || op->_inputs.empty())
                return false;
            if ((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id))) {
                Var* prev = op->inputs().front();
                if (!prev || prev->num != iv->num || prev->dtype() != dst->dtype()
                        || !prev->is_contiguous())
                    return false;
                iv_leaf = prev;
                continue;
            }
            return false;
        }
        if (!iv_leaf || !iv_leaf->is_finished() || !iv_leaf->is_contiguous()
                || (iv_leaf->num > 0 && (!iv_leaf->mem_ptr || !iv_leaf->allocator
                                         || !iv_leaf->allocator->is_cuda()))
                || iv_leaf->flag(VarFlags::_execution_failed))
            return false;
        if (offset == sl.start && iv->num == dst->num) {
            matched_leaf = iv_leaf;
        }
        offset += iv->num;
    }
    if (!matched_leaf || offset != cat_len) return false;

    // Exact self-copy: dst already holds the identical contiguous GPU storage as the slice.
    // Because zero bytes change, cat_v and its read-only slice/reshape/clone descendants
    // stay valid; any later mutation of dst will still see cat_op via saved_storage_readers.
    if (matched_leaf->mem_ptr != dst->mem_ptr
            || matched_leaf->allocator != dst->allocator
            || matched_leaf->allocation != dst->allocation
            || matched_leaf->num != dst->num
            || matched_leaf->dtype() != dst->dtype())
        return false;

    // Verify no capture_owners or saved_storage_versions on overlapping share-ring aliases,
    // and ensure every saved storage reader is strictly cat_v or a pure non-backward
    // slice/reshape/clone descendant of cat_v.
    vector<Var*> written_vars;
    written_vars.push_back(dst);
    if (dst->share_next) {
        const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst->mem_ptr);
        const uintptr_t d_hi = d_lo + static_cast<size_t>(dst->size);
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        for (Var* m = dst->share_next; m != dst; m = m->share_next) {
            if (!m) continue;
            bool overlaps = false;
            if (m->mem_ptr && m->allocator == dst->allocator && m->allocation == dst->allocation) {
                const uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                const size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                const uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= d_lo || d_hi <= m_lo);
            }
            if (!overlaps) continue;
            if (m->capture_owners || (m->input() && !m->input()->saved_storage_versions.empty()))
                return false;
            written_vars.push_back(m);
        }
    }
    auto readers = saved_storage_readers(written_vars);
    for (Var* r : readers) {
        if (!r || r->flag(VarFlags::_needed_by_backward)) return false;
        Var* probe = r;
        bool under_cat = (probe == cat_v);
        for (int hops = 0; !under_cat && hops < 8 && probe && !probe->is_finished(); ++hops) {
            Op* op = probe->input();
            if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty()
                    || op->_inputs.size() != 1)
                break;
            bool ok_op = false;
            if ((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id))) {
                ok_op = true;
            } else if (dynamic_cast<GetitemOp*>(op) != nullptr) {
                ok_op = true;
            }
            if (!ok_op) break;
            probe = op->inputs().front();
            if (probe == cat_v) under_cat = true;
        }
        if (!under_cat) return false;
    }

    dh->record_inplace_write();
    if (dst->share_next) {
        auto ver = dst->peek_storage_version();
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        for (Var* m = dst->share_next; m != dst; m = m->share_next) {
            if (!m) continue;
            auto peer = m->peek_storage_version();
            if (peer && peer != ver)
                peer->externally_visible.store(true, std::memory_order_relaxed);
        }
    }
    PyObject** dp = _PyObject_GetDictPtr(dst_obj);
    PyObject* dd = dp ? *dp : nullptr;
    if (dd && PyDict_CheckExact(dd)) {
        static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
        if (PyDict_GetItem(dd, k_widen) != nullptr) {
            PyDict_DelItem(dd, k_widen);
            PyErr_Clear();
        }
    }
    return true;
}
#endif

bool cuda_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj, bool non_blocking) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    const BackendId accel_backend = accelerator_backend_id();
    if (!is_plain_frontend_var(src_obj)
            || has_blocking_torch_wrapper_state(src_obj, accel_backend == BackendId::Cuda))
        return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    if (src_holder->var->is_meta
            || (is_var(dst_obj) && GET_RAW_PTR(VarHolder, dst_obj)->var->is_meta))
        return false;
    if (!var_holder_is_detached_or_no_grad(src_holder)) return false;
    if (!keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) != 0) {
        async_exec_wait();
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (try_cuda_fast_copy_cat_slice_elide(dst_obj, src_obj)) return true;
#endif
    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(dst_obj, dst)) {
        return try_cpu_fast_copy_impl(dst_obj, src_obj);
    }
    Var* src = src_holder->var;
    if (!src || src->shape != dst.var->shape) return false;
    const bool same_dtype = (dst.var->dtype() == src->dtype());
    const int dst_dt_id = float_dtype_id(dst.var->dtype());
    if (!same_dtype && (accel_backend != BackendId::Cuda || dst_dt_id < 0 || float_dtype_id(src->dtype()) < 0))
        return false;

    // Fast direct CPU->GPU H2D copy honoring the thread-local user CUDA stream
    // and non_blocking=True (critical for layerwise offload prefetch overlap).
    if (same_dtype) {
        ReadyHostSrc hsrc;
        Var* pending_host = nullptr;
        bool host_ok = resolve_host_readable_src(src, dst.var->shape, hsrc, &pending_host);
        if (!host_ok && pending_host) {
            VarHolder root_holder(pending_host);
            root_holder.sync(false, false);
            if (!resolve_cuda_mutable_dst(dst_obj, dst)) return false;
            src = src_holder->var;
            if (!src || src->shape != dst.var->shape) return false;
            host_ok = resolve_host_readable_src(src, dst.var->shape, hsrc, nullptr);
        }
        if (host_ok && hsrc.dtype == dst.var->dtype()) {
            Device dev{accel_backend, dst.dev_id};
#if defined(IS_CUDA) && !defined(IS_COREX)
            uint64 user_stream = (accel_backend == BackendId::Cuda)
                ? cuda_user_stream_get_current(dst.dev_id) : 0;
#else
            uint64 user_stream = 0;
#endif
            FastEagerCudaScope scope(dst.dev_id, user_stream == 0);
            BackendStream target_stream = user_stream
                ? BackendStream{dev, reinterpret_cast<void*>(user_stream)}
                : backend_stream(dev, BackendStreamKind::Compute);
            PreparedH2DHold hold;
            if (non_blocking && (accel_backend == BackendId::Cuda || accel_backend == BackendId::Acl)) {
                prepare_h2d_inflight(dev, hsrc, hold);
            }
            StepTraceDirectOpScope trace("cuda_fast_h2d_copy", dst.dev_id, dst.var->size);
            backend_copy_async(dst.ptr, dev, hsrc.ptr, Device{}, dst.var->size, target_stream);
            if (hold.ready) {
                try {
                    backend_ops(accel_backend).event_record(hold.evt, target_stream);
                } catch (...) {
                    try {
                        backend_ops(accel_backend).stream_synchronize(target_stream);
                    } catch (...) {
                        if (!hold.node.empty()) {
                            retain_uncertain_h2d_storage(std::move(hold.node.front().host_storage));
                        }
                    }
                    throw;
                }
                commit_h2d_inflight(hold);
            } else {
                backend_ops(accel_backend).stream_synchronize(target_stream);
            }
            note_cuda_mutable_dst_written(dst);
            return true;
        }
    }

    ReadyCudaSrc rsrc;
    Var* pending_root = nullptr;
    if (!resolve_cuda_readable_src(
            src, dst.var->shape, dst.dev_id, dst_dt_id >= 0, rsrc, &pending_root)) {
        if (!pending_root) return false;
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        src = src_holder->var;
        if (!src || src->shape != dst.var->shape) return false;
        if (!resolve_cuda_readable_src(
                src, dst.var->shape, dst.dev_id, dst_dt_id >= 0, rsrc, nullptr))
            return false;
    }
    const bool need_cast = (rsrc.dtype != dst.var->dtype());
    const int src_dt_id = need_cast ? float_dtype_id(rsrc.dtype) : dst_dt_id;
    if (need_cast && (dst_dt_id < 0 || src_dt_id < 0)) return false;

    const size_t src_bytes = static_cast<size_t>(dst.var->num) * rsrc.dtype.dsize();
    if (dst.ptr != rsrc.ptr) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto src_addr = reinterpret_cast<uintptr_t>(rsrc.ptr);
        if (!(dst_addr + static_cast<size_t>(dst.var->size) <= src_addr
                || src_addr + src_bytes <= dst_addr))
            return false;
    }
    if (need_cast && dst.ptr == rsrc.ptr) return false;

    if (!need_cast && dst.ptr == rsrc.ptr) {
        note_cuda_mutable_dst_written(dst);
        return true;
    }

    Device dev{accel_backend, dst.dev_id};
    if (!need_cast) {
        EagerCudaStreamScope stream_scope(dst.dev_id);
        note_cuda_mutable_dst_written(dst);
        StepTraceDirectOpScope trace("cuda_fast_copy", dst.dev_id, dst.var->size);
        backend_copy_async(dst.ptr, dev, rsrc.ptr, dev, dst.var->size,
                           backend_stream(dev, BackendStreamKind::Compute));
    } else {
#if defined(IS_CUDA) && !defined(IS_COREX)
        FastEagerCudaScope scope(dst.dev_id);
        note_cuda_mutable_dst_written(dst);
        StepTraceDirectOpScope trace("cuda_fast_cast_copy", dst.dev_id, dst.var->size);
        cuda_fast_cast_copy(dst.ptr, dst_dt_id, rsrc.ptr, src_dt_id, dst.var->num);
#else
        return false;
#endif
    }
    return true;
#else
    (void)dst_obj; (void)src_obj; (void)non_blocking;
    return false;
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool extract_scalar_array_op_double(ArrayOp* aop, double& out_val) {
    if (!aop || !aop->output || aop->output->num != 1 || !aop->host_value_known())
        return false;
    if (aop->has_python_float) {
        out_val = aop->python_float;
        return std::isfinite(out_val);
    }
    const NanoString dt = aop->output->dtype();
    if (dt == ns_float32) {
        const float* p = aop->ptr<float>();
        if (!p) return false;
        out_val = static_cast<double>(*p);
        return true;
    }
    if (dt == ns_float64) {
        const double* p = aop->ptr<double>();
        if (!p) return false;
        out_val = *p;
        return true;
    }
    if (dt == ns_int32) {
        const int32_t* p = aop->ptr<int32_t>();
        if (!p) return false;
        out_val = static_cast<double>(*p);
        return true;
    }
    if (dt == ns_int64) {
        const int64_t* p = aop->ptr<int64_t>();
        if (!p) return false;
        out_val = static_cast<double>(*p);
        return true;
    }
    return false;
}

static bool parse_single_element_basic_index(
    Var* dv, PyObject* slices_obj, NanoVector& expected_shape, int64_t& out_elem_offset
) {
    const int nd = static_cast<int>(dv->shape.size());
    if (nd <= 0 || nd > 8) return false;
    PyObject* single_arr[1] = {slices_obj};
    PyObject* const* parts = single_arr;
    Py_ssize_t nparts = 1;
    if (PyTuple_CheckExact(slices_obj)) {
        nparts = PyTuple_GET_SIZE(slices_obj);
        parts = PySequence_Fast_ITEMS(slices_obj);
    }
    int ellipsis_pos = -1;
    int explicit_dims = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            if (ellipsis_pos >= 0) return false;
            ellipsis_pos = static_cast<int>(i);
        } else if (PySlice_Check(item)) {
            ++explicit_dims;
        } else if (PyLong_CheckExact(item) && !PyBool_Check(item)) {
            ++explicit_dims;
        } else {
            return false;
        }
    }
    if (explicit_dims > nd) return false;
    const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;

    int64_t starts[8];
    int axis = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            for (int k = 0; k < fill_dims; ++k) {
                if (dv->shape[axis] != 1) return false;
                starts[axis] = 0;
                expected_shape.push_back(1);
                ++axis;
            }
            continue;
        }
        const int64_t dim_len = dv->shape[axis];
        if (PyLong_CheckExact(item)) {
            int64 idx = 0;
            if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) return false;
            starts[axis] = idx;
            ++axis;
        } else {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                    || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                    || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                return false;
            Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
            if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                     &s_start, &s_stop, &s_step, &s_len) < 0) {
                PyErr_Clear();
                return false;
            }
            if (s_step <= 0 || s_len != 1) return false;
            starts[axis] = static_cast<int64_t>(s_start);
            expected_shape.push_back(1);
            ++axis;
        }
    }
    while (axis < nd) {
        if (dv->shape[axis] != 1) return false;
        starts[axis] = 0;
        expected_shape.push_back(1);
        ++axis;
    }

    int64_t elem_off = 0;
    int64_t stride = 1;
    for (int d = nd - 1; d >= 0; --d) {
        elem_off += starts[d] * stride;
        stride *= dv->shape[d];
    }
    out_elem_offset = elem_off;
    return true;
}

// Eagerly evaluate a small pending 1-element floating-point arithmetic DAG
// (e.g. `scores[i] = (scores[i] - mean) / (std + eps)`) directly into an
// already-finished CUDA destination element, avoiding per-element graph syncs
// and view refreshes while preserving exact storage identity for all views.
static bool try_cuda_eager_scalar_expr_setitem(
    PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj, VarHolder* src_holder
) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(self_obj)
            || has_blocking_torch_wrapper_state(self_obj, true))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, self_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    Var* dv = dst_holder->var;
    Var* sv = src_holder->var;
    if (!dv || !sv || !dv->mem_ptr || !dv->is_finished() || sv->is_finished()
            || PREDICT_BRANCH_NOT_TAKEN(
                dv->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    // Only evaluate directly into `dst` without materializing `sv` when `sv`
    // cannot be observed after this statement returns. A retained Python RHS
    // (`rhs = x[0] + 1; x[0] = rhs`), another VarHolder sharing `sv`, or any
    // downstream graph consumer would otherwise observe overwritten `dst` bytes.
    if (Py_REFCNT(value_obj) != 1) return false;
    if (src_holder->var_holder_prev && src_holder->var_holder_next != src_holder)
        return false;
    if (!sv->_outputs.empty()) return false;
    if (!dv->allocator || !dv->allocator->is_cuda() || !dv->is_contiguous()
            || dv->num <= 0 || dv->flag(VarFlags::_kept)
            || dv->flag(VarFlags::_execution_failed))
        return false;
    const int dt_id = float_dtype_id(dv->dtype());
    if (dt_id < 0 || sv->dtype() != dv->dtype() || sv->num != 1
            || sv->is_meta || sv->flag(VarFlags::_kept)
            || sv->flag(VarFlags::_execution_failed))
        return false;
    NanoVector expected_shape;
    int64_t elem_off = 0;
    if (!parse_single_element_basic_index(dv, slices_obj, expected_shape, elem_off))
        return false;
    if (sv->shape != expected_shape) return false;

    const int dev_id = dv->device_id < 0
        ? allocation_device(dv->allocator).index : dv->device_id;
    if (dev_id < 0 || dev_id >= 64) return false;

    enum class ExprKind : uint8_t { LeafVar, Const, BinOp };
    struct ExprNode {
        ExprKind kind = ExprKind::LeafVar;
        Var* var = nullptr;
        VarHolder* holder = nullptr;
        double cval = 0.0;
        int op_code = -1; // 0=add, 1=sub, 2=mul, 3=div
        int lhs = -1;
        int rhs = -1;
    };

    static const bool has_reshape = has_op("reshape");
    static const bool has_broadcast = has_op("broadcast_to");
    static const bool has_clone = has_op("clone");
    static const OpId reshape_id = has_reshape ? get_op_id("reshape") : OpId{};
    static const OpId broadcast_id = has_broadcast ? get_op_id("broadcast_to") : OpId{};
    static const OpId clone_id = has_clone ? get_op_id("clone") : OpId{};

    constexpr int kMaxNodes = 16;
    struct DagBuilder {
        ExprNode nodes[kMaxNodes];
        int node_count = 0;
        const Op* expr_ops[32];
        int expr_op_count = 0;
        Var* internal_vars[32];
        int internal_count = 0;
        const NanoString dst_dtype;
        const int dev_id;

        DagBuilder(NanoString dtype, int device) : dst_dtype(dtype), dev_id(device) {}

        int push_node(const ExprNode& node) {
            if (node_count >= kMaxNodes) return -1;
            int idx = node_count++;
            nodes[idx] = node;
            return idx;
        }

        bool add_expr_op(const Op* op) {
            for (int i = 0; i < expr_op_count; ++i) {
                if (expr_ops[i] == op) return true;
            }
            if (expr_op_count >= 32) return false;
            expr_ops[expr_op_count++] = op;
            return true;
        }

        bool has_expr_op(const Op* op) const {
            for (int i = 0; i < expr_op_count; ++i) {
                if (expr_ops[i] == op) return true;
            }
            return false;
        }

        Var* unwrap_passthrough(Var* v, bool is_root) {
            int hops = 0;
            while (v && !v->is_finished() && ++hops <= 8) {
                Op* op = v->input();
                if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
                if ((has_clone && op->is_op(clone_id))
                        || (has_reshape && op->is_op(reshape_id))
                        || (has_broadcast && op->is_op(broadcast_id))) {
                    Var* prev = op->inputs().front();
                    if (!prev || prev->num != 1 || prev->dtype() != dst_dtype) return nullptr;
                    if (!is_root && v->holder != nullptr) return nullptr;
                    if (!is_root) {
                        if (internal_count >= 32) return nullptr;
                        internal_vars[internal_count++] = v;
                    }
                    if (!add_expr_op(op)) return nullptr;
                    v = prev;
                    is_root = false;
                    continue;
                }
                break;
            }
            return v;
        }

        int build(Var* v, int depth, bool is_root) {
            if (depth > 6 || node_count >= kMaxNodes || !v || v->num != 1) return -1;
            v = unwrap_passthrough(v, is_root);
            if (!v) return -1;
            if (v->is_finished()) {
                if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                        || v->dtype() != dst_dtype
                        || v->flag(VarFlags::_execution_failed))
                    return -1;
                const int d = v->device_id < 0
                    ? allocation_device(v->allocator).index : v->device_id;
                if (d != dev_id) return -1;
                return push_node(ExprNode{ExprKind::LeafVar, v, v->holder, 0.0, -1, -1, -1});
            }
            Op* op = v->input();
            if (!op || op_has_control_deps(op)) return -1;
            if ((is_root || v->holder == nullptr) && dynamic_cast<ArrayOp*>(op)) {
                auto* aop = static_cast<ArrayOp*>(op);
                double val = 0.0;
                if (!extract_scalar_array_op_double(aop, val) || !f64_fits_f32(val))
                    return -1;
                if (!is_root) {
                    if (internal_count >= 32) return -1;
                    internal_vars[internal_count++] = v;
                }
                if (!add_expr_op(op)) return -1;
                return push_node(ExprNode{ExprKind::Const, v, nullptr, val, -1, -1, -1});
            }
            if ((is_root || v->holder == nullptr) && dynamic_cast<BinaryOp*>(op)) {
                auto* bop = static_cast<BinaryOp*>(op);
                int code = -1;
                if (bop->ns == ns_add) code = 0;
                else if (bop->ns == ns_subtract) code = 1;
                else if (bop->ns == ns_multiply) code = 2;
                else if (bop->ns == ns_divide) code = 3;
                if (code >= 0 && !bop->layout_value && bop->x && bop->y
                        && bop->x->num == 1 && bop->y->num == 1
                        && v->dtype() == dst_dtype) {
                    if (!is_root) {
                        if (internal_count >= 32) return -1;
                        internal_vars[internal_count++] = v;
                    }
                    if (!add_expr_op(op)) return -1;
                    int li = build(bop->x, depth + 1, false);
                    if (li < 0) return -1;
                    int ri = build(bop->y, depth + 1, false);
                    if (ri < 0) return -1;
                    if (nodes[li].kind == ExprKind::Const) {
                        if (nodes[ri].kind == ExprKind::Const || (code != 0 && code != 2))
                            return -1;
                    }
                    return push_node(ExprNode{ExprKind::BinOp, v, nullptr, 0.0, code, li, ri});
                }
            }
            // Unfinished non-arithmetic leaf (e.g. pending group mean/std).
            if (v->dtype() != dst_dtype || v->is_meta
                    || (v->placement.explicit_backend
                        && v->placement.device.backend != BackendId::Cuda))
                return -1;
            return push_node(ExprNode{ExprKind::LeafVar, v, v->holder, 0.0, -1, -1, -1});
        }
    };

    DagBuilder dag(dv->dtype(), dev_id);
    const int root_idx = dag.build(sv, 0, true);
    if (root_idx < 0 || dag.nodes[root_idx].kind != ExprKind::BinOp) return false;
    for (int i = 0; i < dag.internal_count; ++i) {
        for (Op* consumer : dag.internal_vars[i]->_outputs) {
            if (!dag.has_expr_op(consumer)) return false;
        }
    }
    if (!sv->_outputs.empty()) return false;

    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(self_obj, dst, dag.expr_ops, dag.expr_op_count)) {
        auto readers = saved_storage_readers({dv});
        if (readers.empty()) return false;
        materialize_step_values(readers, false);
        dv = dst_holder->var;
        sv = src_holder->var;
        if (!dv || !sv || !dv->is_finished() || sv->is_finished()
                || elem_off >= dv->num || dv->dtype() != dag.dst_dtype)
            return false;
        if (!resolve_cuda_mutable_dst(self_obj, dst, dag.expr_ops, dag.expr_op_count))
            return false;
    }

    // Batch-sync any remaining unfinished held leaves (e.g. pending reductions
    // whose inputs were already materialized into separate buffers earlier).
    vector<VarHolder*> pending_leaves;
    for (int i = 0; i < dag.node_count; ++i) {
        auto& nd_item = dag.nodes[i];
        if (nd_item.kind != ExprKind::LeafVar) continue;
        Var* lv = nd_item.holder ? nd_item.holder->var : nd_item.var;
        if (!lv) return false;
        if (!lv->is_finished()) {
            if (!nd_item.holder) return false;
            pending_leaves.push_back(nd_item.holder);
        }
    }
    if (!pending_leaves.empty()) {
        sync(pending_leaves, false, false);
        dv = dst_holder->var;
        sv = src_holder->var;
        if (!dv || !sv || !dv->is_finished() || sv->is_finished()
                || elem_off >= dv->num || dv->dtype() != dag.dst_dtype)
            return false;
        if (!resolve_cuda_mutable_dst(self_obj, dst, dag.expr_ops, dag.expr_op_count))
            return false;
    }
    for (int i = 0; i < dag.node_count; ++i) {
        auto& nd_item = dag.nodes[i];
        if (nd_item.kind != ExprKind::LeafVar) continue;
        Var* lv = nd_item.holder ? nd_item.holder->var : nd_item.var;
        if (!lv || !lv->is_finished() || !lv->mem_ptr || !lv->allocator
                || !lv->allocator->is_cuda() || lv->dtype() != dv->dtype()
                || lv->flag(VarFlags::_execution_failed))
            return false;
        const int d = lv->device_id < 0
            ? allocation_device(lv->allocator).index : lv->device_id;
        if (d != dst.dev_id) return false;
        nd_item.var = lv;
    }

    const size_t eb = static_cast<size_t>(dv->dsize());
    void* dst_elem_ptr = static_cast<char*>(dst.ptr) + static_cast<size_t>(elem_off) * eb;
    Device dev{BackendId::Cuda, dst.dev_id};
    BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);

    FastEagerCudaScope scope(dst.dev_id, true);
    Allocation scratch(get_allocator(dev, true), 256);
    if (!scratch.ptr) return false;

    static constexpr FastBinaryOp kBinOps[4] = {
        FastBinaryOp::Add, FastBinaryOp::Sub, FastBinaryOp::Mul, FastBinaryOp::Div
    };
    static constexpr FastInplaceOp kIpOps[4] = {
        FastInplaceOp::Add, FastInplaceOp::Sub, FastInplaceOp::Mul, FastInplaceOp::Div
    };

    struct DagEval {
        const ExprNode* nodes;
        void* scratch_ptr;
        Device dev;
        BackendStream stream;
        size_t eb;
        int dt_id;
        int next_slot = 0;

        void* alloc_slot() {
            if (next_slot >= 16) return nullptr;
            return static_cast<char*>(scratch_ptr) + static_cast<size_t>(next_slot++) * 16;
        }

        void* eval(int idx, void* target_out) {
            const ExprNode& nd_item = nodes[idx];
            if (nd_item.kind == ExprKind::LeafVar) {
                return nd_item.var->mem_ptr;
            }
            int li = nd_item.lhs;
            int ri = nd_item.rhs;
            int code = nd_item.op_code;
            if (nodes[li].kind == ExprKind::Const) {
                std::swap(li, ri); // safe: validated commutative (Add or Mul)
            }
            if (nodes[ri].kind == ExprKind::Const) {
                void* lp = eval(li, nullptr);
                if (!lp) return nullptr;
                const bool lp_is_scratch = (lp >= scratch_ptr
                    && lp < static_cast<char*>(scratch_ptr) + 256);
                void* out_p = target_out ? target_out : (lp_is_scratch ? lp : alloc_slot());
                if (!out_p) return nullptr;
                if (out_p != lp) {
                    backend_copy_async(out_p, dev, lp, dev, eb, stream);
                }
                cuda_fast_inplace_scalar(kIpOps[code], out_p, nodes[ri].cval, 0, 1, dt_id);
                return out_p;
            }
            void* lp = eval(li, nullptr);
            if (!lp) return nullptr;
            void* rp = eval(ri, nullptr);
            if (!rp) return nullptr;
            const bool lp_is_scratch = (lp >= scratch_ptr
                && lp < static_cast<char*>(scratch_ptr) + 256);
            void* out_p = target_out ? target_out : (lp_is_scratch ? lp : alloc_slot());
            if (!out_p) return nullptr;
            if (dt_id == 0) {
                cuda_fast_binary_f32(
                    kBinOps[code],
                    static_cast<const float*>(lp),
                    static_cast<const float*>(rp),
                    static_cast<float*>(out_p), 1);
                return out_p;
            }
            if (out_p == rp) {
                out_p = alloc_slot();
                if (!out_p) return nullptr;
            }
            if (out_p != lp) {
                backend_copy_async(out_p, dev, lp, dev, eb, stream);
            }
            cuda_fast_inplace_tensor(kIpOps[code], out_p, rp, 1.0, 1, 1, dt_id);
            return out_p;
        }
    };

    DagEval ev{dag.nodes, scratch.ptr, dev, stream, eb, dt_id, 0};
    void* final_p = ev.eval(root_idx, dst_elem_ptr);
    if (!final_p) return false;
    if (final_p != dst_elem_ptr) {
        backend_copy_async(dst_elem_ptr, dev, final_p, dev, eb, stream);
    }
    note_cuda_mutable_span_written(dst, dst_elem_ptr, eb);
    return true;
}

static bool try_cuda_lazy_setitem_basic(
    PyObject* self_obj, PyObject* slices_obj, VarHolder* src_holder
) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!eager_tensor_type
            || Py_TYPE(self_obj) != reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        return false;
    if (has_blocking_torch_wrapper_state(self_obj)) return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, self_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    // Skip when views exist so assign() never triggers O(N^2) view refreshes.
    if (dst_holder->view || dst_holder->views) return false;
    Var* dv = dst_holder->var;
    Var* sv = src_holder->var;
    if (!dv || !sv || dv == sv || sv->is_finished()
            || PREDICT_BRANCH_NOT_TAKEN(
                dv->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (dv->share_src || dv->capture_owners || dv->is_meta
            || dv->flag(VarFlags::_kept) || dv->flag(VarFlags::_execution_failed)
            || dv->num <= 0 || !dv->is_contiguous() || !var_targets_cuda(dv))
        return false;
    if (sv->num <= 0 || !sv->is_contiguous() || sv->is_meta
            || sv->flag(VarFlags::_kept) || sv->flag(VarFlags::_execution_failed)
            || sv->dtype() != dv->dtype())
        return false;
    if (sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cuda)
        return false;
    const NanoString dt = dv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
            && dt != ns_float64 && dt != ns_int32 && dt != ns_int64)
        return false;
    const int nd = static_cast<int>(dv->shape.size());
    if (nd <= 0 || nd > 8) return false;
    if (dv->holder != dst_holder || dst_holder->var_holder_prev != dst_holder
            || dst_holder->var_holder_next != dst_holder)
        return false;
    int dev_id = dv->device_id;
    if (dv->mem_ptr) {
        if (!dv->allocator || !dv->allocator->is_cuda()) return false;
        if (dev_id < 0) dev_id = allocation_device(dv->allocator).index;
        if (dev_id < 0) return false;
        if (dv->allocator != get_allocator(Device{BackendId::Cuda, dev_id}, false))
            return false;
    }
    if (dev_id >= 0 && sv->device_id >= 0 && sv->device_id != dev_id) return false;

    if (dv->input() && !dv->input()->saved_storage_versions.empty()) return false;
    for (Op* r : dv->_outputs) {
        if (!r->saved_storage_versions.empty()) return false;
    }

    auto ver = dv->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;

    std::unordered_set<Var*> accounted;
    accounted.reserve(32);
    accounted.insert(dv);
    Var* chain = dv;
    int chain_hops = 0;
    while (chain && !chain->is_finished() && ++chain_hops <= 64) {
        Op* in_op = chain->input();
        if (!in_op || in_op->_inputs.empty()) break;
        Var* prev = in_op->inputs().front();
        if (!prev || prev->holder != nullptr || prev->capture_owners) break;
        accounted.insert(prev);
        for (Op* r : prev->_outputs) {
            for (Var* out_v : r->outputs()) {
                if (out_v && out_v->holder == nullptr && !out_v->capture_owners) {
                    accounted.insert(out_v);
                }
            }
        }
        chain = prev;
    }
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (dv->share_next) {
            for (Var* m = dv->share_next; m != dv; m = m->share_next) {
                if (accounted.count(m)) continue;
                if (m->holder != nullptr || m->capture_owners) return false;
                accounted.insert(m);
            }
        }
    }
    for (Op* r : dv->_outputs) {
        for (Var* out_v : r->outputs()) {
            if (out_v && out_v->holder == nullptr && !out_v->capture_owners) {
                accounted.insert(out_v);
            }
        }
    }
    if (ver) {
        long expected_ver_refs = 1;
        for (Var* u : accounted) {
            if (u->peek_storage_version() == ver) ++expected_ver_refs;
        }
        if (ver.use_count() != expected_ver_refs) return false;
    }
    if (dv->autograd_alias && dv->autograd_alias->version) {
        const auto& aver = dv->autograd_alias->version;
        long expected_aver_refs = 0;
        for (Var* u : accounted) {
            if (u->autograd_alias && u->autograd_alias->version == aver)
                ++expected_aver_refs;
        }
        if (aver.use_count() != expected_aver_refs) return false;
    }

    PyObject* single_arr[1] = {slices_obj};
    PyObject* const* parts = single_arr;
    Py_ssize_t nparts = 1;
    if (PyTuple_CheckExact(slices_obj)) {
        nparts = PyTuple_GET_SIZE(slices_obj);
        parts = PySequence_Fast_ITEMS(slices_obj);
    }
    int ellipsis_pos = -1;
    int explicit_dims = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            if (ellipsis_pos >= 0) return false;
            ellipsis_pos = static_cast<int>(i);
        } else if (PySlice_Check(item)) {
            ++explicit_dims;
        } else if (PyLong_CheckExact(item) && !PyBool_Check(item)) {
            ++explicit_dims;
        } else {
            return false;
        }
    }
    if (explicit_dims > nd) return false;
    const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;

    int64_t starts[8], lens[8], steps[8];
    bool is_int_axis[8];
    NanoVector expected_shape;
    int axis = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            for (int k = 0; k < fill_dims; ++k) {
                starts[axis] = 0;
                lens[axis] = dv->shape[axis];
                steps[axis] = 1;
                is_int_axis[axis] = false;
                expected_shape.push_back(dv->shape[axis]);
                ++axis;
            }
            continue;
        }
        const int64_t dim_len = dv->shape[axis];
        if (PyLong_CheckExact(item)) {
            int64 idx = 0;
            if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) return false;
            starts[axis] = idx;
            lens[axis] = 1;
            steps[axis] = 1;
            is_int_axis[axis] = true;
            ++axis;
        } else {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                    || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                    || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                return false;
            Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
            if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                     &s_start, &s_stop, &s_step, &s_len) < 0) {
                PyErr_Clear();
                return false;
            }
            if (s_step <= 0 || s_len <= 0) return false;
            starts[axis] = static_cast<int64_t>(s_start);
            lens[axis] = static_cast<int64_t>(s_len);
            steps[axis] = static_cast<int64_t>(s_step);
            is_int_axis[axis] = false;
            expected_shape.push_back(static_cast<int64>(s_len));
            ++axis;
        }
    }
    while (axis < nd) {
        starts[axis] = 0;
        lens[axis] = dv->shape[axis];
        steps[axis] = 1;
        is_int_axis[axis] = false;
        expected_shape.push_back(dv->shape[axis]);
        ++axis;
    }
    if (sv->shape != expected_shape) return false;

    VarSlices vs(nd);
    for (int d = 0; d < nd; ++d) {
        if (is_int_axis[d]) {
            vs.slices[d].set_int(starts[d]);
        } else {
            const int64 stop = starts[d] + (lens[d] - 1) * steps[d] + 1;
            vs.slices[d].slice = Slice{starts[d], stop, steps[d], 0};
        }
    }
    static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
    VarHolder updated(make_setitem(dv, std::move(vs), sv, ns_void));
    if (runtime_flag_no_grad() || (dv->is_stop_grad() && sv->is_stop_grad())) {
        updated.var->set_stop_grad();
    }
    dst_holder->assign(&updated);
    PyObject** dict_ptr = _PyObject_GetDictPtr(self_obj);
    PyObject* dst_dict = dict_ptr ? *dict_ptr : nullptr;
    if (dst_dict && PyDict_CheckExact(dst_dict)) {
        static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
        if (PyDict_GetItem(dst_dict, k_widen) != nullptr) {
            PyDict_DelItem(dst_dict, k_widen);
            PyErr_Clear();
        }
    }
    return true;
}
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool try_cuda_fast_setitem_scalar_fill(
    PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj
) {
    const bool is_bool = PyBool_Check(value_obj);
    const bool is_int = !is_bool && PyLong_CheckExact(value_obj);
    const bool is_float = PyFloat_CheckExact(value_obj);
    if (!is_bool && !is_int && !is_float) return false;

    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(self_obj, dst)) return false;
    Var* dv = dst.var;
    const int nd = static_cast<int>(dv->shape.size());
    if (nd < 0 || nd > 8 || dv->num <= 0) return false;

    int dt_id = -1;
    const NanoString dt = dv->dtype();
    if (dt == ns_float32) dt_id = 0;
    else if (dt == ns_float16) dt_id = 1;
    else if (dt == ns_bfloat16) dt_id = 2;
    else if (dt == ns_int32) dt_id = 3;
    else if (dt == ns_int64) dt_id = 4;
    else if (dt == ns_bool) dt_id = 5;
    else return false;

    double fill_val = 0.0;
    if (is_bool) {
        fill_val = (value_obj == Py_True) ? 1.0 : 0.0;
    } else if (is_int) {
        int overflow = 0;
        long long iv = PyLong_AsLongLongAndOverflow(value_obj, &overflow);
        if (overflow || (iv == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return false;
        }
        if (dt_id == 3) {
            if (iv < std::numeric_limits<int32_t>::min()
                    || iv > std::numeric_limits<int32_t>::max())
                return false;
            fill_val = static_cast<double>(iv);
        } else if (dt_id == 4) {
            constexpr long long kExactDoubleIntMax = (1LL << 53);
            if (iv < -kExactDoubleIntMax || iv > kExactDoubleIntMax)
                return false;
            fill_val = static_cast<double>(iv);
        } else if (dt_id == 5) {
            fill_val = (iv != 0) ? 1.0 : 0.0;
        } else {
            constexpr long long kExactDoubleIntMax = (1LL << 53);
            if (iv < -kExactDoubleIntMax || iv > kExactDoubleIntMax)
                return false;
            fill_val = static_cast<double>(iv);
        }
    } else {
        // Reject float -> integer/bool implicit fill here; let standard path enforce Torch rules.
        if (dt_id == 3 || dt_id == 4 || dt_id == 5) return false;
        fill_val = PyFloat_AS_DOUBLE(value_obj);
    }

    int64_t starts[8], lens[8], steps[8], dst_strides[8];
    int rank = 0;
    if (nd == 0) {
        if (slices_obj != Py_Ellipsis
                && !(PyTuple_CheckExact(slices_obj) && PyTuple_GET_SIZE(slices_obj) == 0))
            return false;
        rank = 1;
        dst_strides[0] = 1;
        starts[0] = 0;
        lens[0] = 1;
        steps[0] = 1;
    } else if (slices_obj == Py_Ellipsis) {
        rank = nd;
        int64_t st = 1;
        for (int i = nd - 1; i >= 0; --i) {
            dst_strides[i] = st;
            starts[i] = 0;
            lens[i] = dv->shape[i];
            steps[i] = 1;
            st *= dv->shape[i];
        }
    } else {
        PyObject* single_arr[1] = {slices_obj};
        PyObject* const* parts = single_arr;
        Py_ssize_t nparts = 1;
        if (PyTuple_CheckExact(slices_obj)) {
            nparts = PyTuple_GET_SIZE(slices_obj);
            parts = PySequence_Fast_ITEMS(slices_obj);
        }
        int ellipsis_pos = -1;
        int explicit_dims = 0;
        for (Py_ssize_t i = 0; i < nparts; ++i) {
            PyObject* item = parts[i];
            if (item == Py_Ellipsis) {
                if (ellipsis_pos >= 0) return false;
                ellipsis_pos = static_cast<int>(i);
            } else if (PySlice_Check(item) || (PyLong_CheckExact(item) && !PyBool_Check(item))) {
                ++explicit_dims;
            } else {
                return false;
            }
        }
        if (explicit_dims > nd) return false;
        const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;
        int axis = 0;
        for (Py_ssize_t i = 0; i < nparts; ++i) {
            PyObject* item = parts[i];
            if (item == Py_Ellipsis) {
                for (int k = 0; k < fill_dims; ++k) {
                    starts[axis] = 0;
                    lens[axis] = dv->shape[axis];
                    steps[axis] = 1;
                    ++axis;
                }
                continue;
            }
            const int64_t dim_len = dv->shape[axis];
            if (PyLong_CheckExact(item)) {
                int64 idx = 0;
                if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
                if (idx < 0) idx += dim_len;
                if (idx < 0 || idx >= dim_len) return false;
                starts[axis] = idx;
                lens[axis] = 1;
                steps[axis] = 1;
                ++axis;
            } else {
                auto* sl = reinterpret_cast<PySliceObject*>(item);
                if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                        || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                        || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                    return false;
                Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
                if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                         &s_start, &s_stop, &s_step, &s_len) < 0) {
                    PyErr_Clear();
                    return false;
                }
                if (s_step <= 0 || s_len <= 0) return false;
                starts[axis] = static_cast<int64_t>(s_start);
                lens[axis] = static_cast<int64_t>(s_len);
                steps[axis] = static_cast<int64_t>(s_step);
                ++axis;
            }
        }
        while (axis < nd) {
            starts[axis] = 0;
            lens[axis] = dv->shape[axis];
            steps[axis] = 1;
            ++axis;
        }
        rank = nd;
        int64_t st = 1;
        for (int i = nd - 1; i >= 0; --i) {
            dst_strides[i] = st;
            st *= dv->shape[i];
        }
    }

    int64_t write_elems = 1;
    for (int i = 0; i < rank; ++i) write_elems *= lens[i];
    if (write_elems <= 0) return false;

    FastEagerCudaScope scope(dst.dev_id, true);
    cuda_fast_slice_fill(dst.ptr, dst_strides, starts, lens, steps, rank, fill_val, dt_id);
    note_cuda_mutable_dst_written(dst);
    PyObject** dict_ptr = _PyObject_GetDictPtr(self_obj);
    PyObject* dst_dict = dict_ptr ? *dict_ptr : nullptr;
    if (dst_dict && PyDict_CheckExact(dst_dict)) {
        static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
        if (PyDict_GetItem(dst_dict, k_widen) != nullptr) {
            PyDict_DelItem(dst_dict, k_widen);
            PyErr_Clear();
        }
    }
    return true;
}
#endif

bool cuda_fast_setitem_basic_impl(PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!is_plain_frontend_var(value_obj)) {
        if (PyBool_Check(value_obj) || PyLong_CheckExact(value_obj) || PyFloat_CheckExact(value_obj)) {
            return try_cuda_fast_setitem_scalar_fill(self_obj, slices_obj, value_obj);
        }
        return false;
    }
    if (has_blocking_torch_wrapper_state(value_obj))
        return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, value_obj);
    if (!var_holder_is_detached_or_no_grad(src_holder)) return false;

    if (src_holder->var && !src_holder->var->is_finished()) {
        if (try_cuda_eager_scalar_expr_setitem(self_obj, slices_obj, value_obj, src_holder))
            return true;
        if (!src_holder->var->is_finished()
                && try_cuda_lazy_setitem_basic(self_obj, slices_obj, src_holder))
            return true;
    }

    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(self_obj, dst)) return false;
    Var* dv = dst.var;
    const int nd = static_cast<int>(dv->shape.size());
    const int eb = static_cast<int>(dv->dsize());
    if (nd <= 0 || nd > 8 || (eb != 1 && eb != 2 && eb != 4 && eb != 8))
        return false;

    Var* sv = src_holder->var;
    if (!sv || sv->dtype() != dv->dtype() || sv->num <= 0)
        return false;

    // Parse basic index spec: single int/slice/Ellipsis or tuple thereof (no None, no bool, step >= 1).
    PyObject* single_arr[1] = {slices_obj};
    PyObject* const* parts = single_arr;
    Py_ssize_t nparts = 1;
    if (PyTuple_CheckExact(slices_obj)) {
        nparts = PyTuple_GET_SIZE(slices_obj);
        parts = PySequence_Fast_ITEMS(slices_obj);
    }
    int ellipsis_pos = -1;
    int explicit_dims = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            if (ellipsis_pos >= 0) return false;
            ellipsis_pos = static_cast<int>(i);
        } else if (PySlice_Check(item)) {
            ++explicit_dims;
        } else if (PyLong_CheckExact(item) && !PyBool_Check(item)) {
            ++explicit_dims;
        } else {
            return false;
        }
    }
    if (explicit_dims > nd) return false;
    const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;

    int64_t starts[8], lens[8], steps[8], dst_strides[8];
    NanoVector expected_shape;
    int axis = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            for (int k = 0; k < fill_dims; ++k) {
                starts[axis] = 0;
                lens[axis] = dv->shape[axis];
                steps[axis] = 1;
                expected_shape.push_back(dv->shape[axis]);
                ++axis;
            }
            continue;
        }
        const int64_t dim_len = dv->shape[axis];
        if (PyLong_CheckExact(item)) {
            int64 idx = 0;
            if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) return false;
            starts[axis] = idx;
            lens[axis] = 1;
            steps[axis] = 1;
            ++axis;
        } else {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                    || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                    || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                return false;
            Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
            if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                     &s_start, &s_stop, &s_step, &s_len) < 0) {
                PyErr_Clear();
                return false;
            }
            if (s_step <= 0 || s_len <= 0) return false;
            starts[axis] = static_cast<int64_t>(s_start);
            lens[axis] = static_cast<int64_t>(s_len);
            steps[axis] = static_cast<int64_t>(s_step);
            expected_shape.push_back(static_cast<int64>(s_len));
            ++axis;
        }
    }
    while (axis < nd) {
        starts[axis] = 0;
        lens[axis] = dv->shape[axis];
        steps[axis] = 1;
        expected_shape.push_back(dv->shape[axis]);
        ++axis;
    }

    if (sv->shape != expected_shape) return false;

    ReadyCudaSrc rsrc;
    Var* pending_root = nullptr;
    if (!resolve_cuda_readable_src(sv, expected_shape, dst.dev_id, false, rsrc, &pending_root)) {
        if (!pending_root) return false;
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!resolve_cuda_mutable_dst(self_obj, dst)) return false;
        dv = dst.var;
        if (!resolve_cuda_readable_src(sv, expected_shape, dst.dev_id, false, rsrc, nullptr))
            return false;
    }
    if (rsrc.dtype != dv->dtype()) return false;
    // Decline self-aliasing writes (e.g. x[1:] = x[:-1]) to preserve exact overlap semantics.
    if (dst.alloc == rsrc.alloc && dst.allocation == rsrc.allocation)
        return false;

    int64_t st = 1;
    for (int d = nd - 1; d >= 0; --d) {
        dst_strides[d] = st;
        int64_t next_st = 0;
        if (__builtin_mul_overflow(st, static_cast<int64_t>(dv->shape[d]), &next_st))
            return false;
        st = next_st;
    }

    FastEagerCudaScope scope(dst.dev_id, true);
    note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_slice_write_nd", dst.dev_id, sv->size);
    cuda_fast_slice_write_nd(dst.ptr, rsrc.ptr, dst_strides, starts, lens, steps, nd, eb);
    return true;
#else
    (void)self_obj; (void)slices_obj; (void)value_obj;
    return false;
#endif
}

bool cuda_fast_inplace_arith_impl(
    PyObject* dst_obj, PyObject* other_obj,
    double alpha, bool alpha_is_int, int64_t alpha_i64, int op_code
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(dst_obj)
            || has_blocking_torch_wrapper_state(dst_obj))
        return false;

    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    Var* dst = dst_holder->var;
    if (dst && PREDICT_BRANCH_NOT_TAKEN(
            dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    const bool no_grad_now = runtime_flag_no_grad();
    if (!no_grad_now && (dst_holder->get_requires_grad() || !dst->is_stop_grad()))
        return false;
    if (!dst->mem_ptr || !dst->is_finished() || !dst->allocator
            || !dst->allocator->is_cuda() || !dst->is_contiguous()
            || dst->num <= 0
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed))
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != BackendId::Cuda)
        return false;
    if (dst_holder->view || dst_holder->views || dst->share_src
            || dst->capture_owners || !dst->_outputs.empty())
        return false;

    const NanoString dt = dst->dtype();
    int dtype_id = -1;
    if (dt == ns_float32) dtype_id = 0;
    else if (dt == ns_float16) dtype_id = 1;
    else if (dt == ns_bfloat16) dtype_id = 2;
    else if (dt == ns_int32 && op_code != 3) dtype_id = 3;
    else if (dt == ns_int64 && op_code != 3) dtype_id = 4;
    else return false;

    auto ver = dst->peek_storage_version();
    if (ver && (ver.use_count() > 2
            || ver->externally_visible.load(std::memory_order_relaxed)))
        return false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (dst->share_next) return false;
    }

    const int dev_id = dst->device_id < 0
        ? allocation_device(dst->allocator).index : dst->device_id;
    if (dev_id < 0) return false;

    static const char* kScalarTraceNames[4] = {
        "cuda_fast_inplace_add_scalar", "cuda_fast_inplace_sub_scalar",
        "cuda_fast_inplace_mul_scalar", "cuda_fast_inplace_div_scalar"
    };
    static const char* kTensorTraceNames[4] = {
        "cuda_fast_inplace_add", "cuda_fast_inplace_sub",
        "cuda_fast_inplace_mul", "cuda_fast_inplace_div"
    };
    const FastInplaceOp fop = static_cast<FastInplaceOp>(op_code);

    // Case 1: Python scalar operand (int or float, excluding bool)
    if (!PyBool_Check(other_obj) && (PyLong_CheckExact(other_obj) || PyFloat_CheckExact(other_obj))) {
        double val_d = 0.0;
        int64_t val_i64 = 0;
        if (dtype_id >= 3) {
            if (!PyLong_CheckExact(other_obj) || !alpha_is_int) return false;
            int ovf = 0;
            long long ov = PyLong_AsLongLongAndOverflow(other_obj, &ovf);
            if (ovf != 0 || PyErr_Occurred()) { PyErr_Clear(); return false; }
            if (op_code == 0 || op_code == 1) {
                __int128 prod = static_cast<__int128>(ov) * static_cast<__int128>(alpha_i64);
                if (prod < INT64_MIN || prod > INT64_MAX) return false;
                val_i64 = static_cast<int64_t>(prod);
            } else {
                val_i64 = static_cast<int64_t>(ov);
            }
            if (dtype_id == 3 && (val_i64 < INT32_MIN || val_i64 > INT32_MAX)) return false;
            val_d = static_cast<double>(val_i64);
        } else {
            double raw = PyFloat_CheckExact(other_obj)
                ? PyFloat_AS_DOUBLE(other_obj)
                : PyLong_AsDouble(other_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); return false; }
            val_d = (op_code == 0 || op_code == 1) ? (raw * alpha) : raw;
        }
        EagerCudaStreamScope stream_scope(dev_id);
        if (ver) dst->note_storage_mutation();
        ++*dst_holder->ensure_autograd_alias()->version;
        StepTraceDirectOpScope trace(kScalarTraceNames[op_code], dev_id, dst->size);
        cuda_fast_inplace_scalar(fop, dst->mem_ptr, val_d, val_i64, dst->num, dtype_id);
        return true;
    }

    // Case 2: Same-shape, same-dtype contiguous finished CUDA tensor operand
    if (is_plain_frontend_var(other_obj) && !has_blocking_torch_wrapper_state(other_obj, true)) {
        auto* src_holder = GET_RAW_PTR(VarHolder, other_obj);
        Var* src = src_holder->var;
        if (!no_grad_now && (src_holder->get_requires_grad() || !src->is_stop_grad()))
            return false;
        if (!src->mem_ptr || !src->is_finished() || !src->allocator
                || !src->allocator->is_cuda() || !src->is_contiguous()
                || src->dtype() != dt || src->shape != dst->shape
                || src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed))
            return false;
        if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
            return false;
        const int src_dev = src->device_id < 0
            ? allocation_device(src->allocator).index : src->device_id;
        if (src_dev != dev_id) return false;
        if (dtype_id >= 3 && !alpha_is_int) return false;
        if (dtype_id == 3 && (alpha_i64 < INT32_MIN || alpha_i64 > INT32_MAX)) return false;
        if (dst->mem_ptr != src->mem_ptr && dst->allocator == src->allocator
                && dst->allocation == src->allocation) {
            auto dst_addr = reinterpret_cast<uintptr_t>(dst->mem_ptr);
            auto src_addr = reinterpret_cast<uintptr_t>(src->mem_ptr);
            if (!(dst_addr + dst->size <= src_addr || src_addr + dst->size <= dst_addr))
                return false;
        }
        EagerCudaStreamScope stream_scope(dev_id);
        if (ver) dst->note_storage_mutation();
        ++*dst_holder->ensure_autograd_alias()->version;
        StepTraceDirectOpScope trace(kTensorTraceNames[op_code], dev_id, dst->size);
        cuda_fast_inplace_tensor(fop, dst->mem_ptr, src->mem_ptr, alpha, alpha_i64, dst->num, dtype_id);
        return true;
    }
    return false;
#else
    (void)dst_obj; (void)other_obj; (void)alpha; (void)alpha_is_int; (void)alpha_i64; (void)op_code;
    return false;
#endif
}
} // namespace compat_fast_detail

bool cuda_fast_copy(PyObject* dst_obj, PyObject* src_obj, bool non_blocking) {
    return cuda_fast_copy_impl(dst_obj, src_obj, non_blocking);
}

int64 total_node_id() {
    return total_node.load(std::memory_order_relaxed);
}

static bool has_unsupported_pin_strides(const NanoVector& shape, const NanoVector& strides) {
    if (strides.size() == 0) return false;
    if (shape.size() != strides.size()) return true;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (strides[i] < 0) return true;
        if (shape[i] > 1 && strides[i] == 0) return true;
    }
    return false;
}

static VarPtr alloc_pinned_host_var_impl(
    const NanoVector& shape, NanoString dtype, Allocator* alloc,
    const NanoVector* storage_strides = nullptr
) {
    VarPtr vp(shape, dtype);
    if (shape.size() == 0) vp->set_flag(VarFlags::_is_scalar, 1);
    if (storage_strides && storage_strides->size() > 0 && storage_strides->size() == shape.size()) {
        // Assign directly so explicit singleton strides (e.g. shape (2, 1, 3),
        // strides (3, 10, 1)) are preserved even when logically contiguous.
        vp->storage_strides = *storage_strides;
    }
    const int64 span_bytes = vp->storage_span_bytes();
    if (span_bytes > 0) {
        Allocation buf(alloc, static_cast<size_t>(span_bytes));
        adopt_var_allocation(vp.ptr, buf);
    }
    vp->placement = TensorPlacement(Device{BackendId::Cpu, 0});
    vp->device_id = 0;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

PyObject* empty_pinned_host(NanoVector shape, NanoString dtype, PyObject* tensor_type) {
    if (!PyType_Check(tensor_type) || dtype.dsize() == 0) Py_RETURN_NONE;
    int64 total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0) Py_RETURN_NONE;
        if (shape[i] > 0 && total > std::numeric_limits<int64>::max() / shape[i])
            Py_RETURN_NONE;
        total *= shape[i];
    }
    if (total <= 0 || total > std::numeric_limits<int64>::max() / static_cast<int64>(dtype.dsize()))
        Py_RETURN_NONE;
    Allocator* alloc = get_pinned_host_allocator();
    if (!alloc) Py_RETURN_NONE;
#if defined(IS_CUDA) && !defined(IS_COREX)
    compat_fast_detail::drain_h2d_inflight(false);
#endif
    VarPtr vp = alloc_pinned_host_var_impl(shape, dtype, alloc);
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(TensorPlacement(Device{BackendId::Cpu, 0}));
    return to_py_object<VarHolder*>(new VarHolder(std::move(vp)));
}

PyObject* pin_host_tensor(PyObject* src_obj, PyObject* tensor_type) {
    if (!is_var(src_obj) || !PyType_Check(tensor_type)
            || has_blocking_torch_wrapper_state(src_obj))
        Py_RETURN_NONE;
    Allocator* alloc = get_pinned_host_allocator();
    if (!alloc) Py_RETURN_NONE;
#if defined(IS_CUDA) && !defined(IS_COREX)
    compat_fast_detail::drain_h2d_inflight(false);
#endif
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) {
        async_exec_wait();
    }
    auto* sh = GET_RAW_PTR(VarHolder, src_obj);
    if (!sh->var || sh->var->flag(VarFlags::_execution_failed))
        Py_RETURN_NONE;
    if (sh->var->num > 0 && (!sh->var->is_finished() || !sh->var->mem_ptr)) {
        sh->sync(false, false);
    }
    Var* sv = sh->var;
    if (!sv || sv->flag(VarFlags::_execution_failed)) Py_RETURN_NONE;
    if (sv->size <= 0 || !sv->mem_ptr || !sv->allocator) Py_RETURN_NONE;
    if (has_unsupported_pin_strides(sv->shape, sv->storage_strides)) {
        Py_RETURN_NONE;
    }
    const int64 span_bytes = sv->storage_span_bytes();
    if (span_bytes <= 0) Py_RETURN_NONE;
#ifdef HAS_ACCELERATOR
    Device accel_dev{};
#endif
    const bool from_accel = sv->allocator->is_cuda();
    if (from_accel) {
#if !defined(HAS_ACCELERATOR)
        Py_RETURN_NONE;
#else
        // Derive accelerator backend from allocator metadata rather than
        // hardcoding BackendId::Cuda (non-CUDA pinned allocators are gated
        // separately in get_pinned_host_allocator()).
        accel_dev = allocation_device(sv->allocator);
        if (sv->device_id >= 0) accel_dev.index = sv->device_id;
        if (accel_dev.backend == BackendId::Cpu || accel_dev.index < 0) Py_RETURN_NONE;
#endif
    }
    VarPtr vp = alloc_pinned_host_var_impl(
        sv->shape, sv->dtype(), alloc,
        sv->storage_strides.size() == 0 ? nullptr : &sv->storage_strides);
    if (from_accel) {
#ifdef HAS_ACCELERATOR
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
        if (compat_fast_detail::is_fast_eager_accel_backend(accel_dev.backend)) {
            compat_fast_detail::FastEagerCudaScope scope(accel_dev.index, true);
            backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
        } else {
            backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
        }
#else
        backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
#endif
#endif
    } else {
        std::memcpy(vp->mem_ptr, sv->mem_ptr, static_cast<size_t>(span_bytes));
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(TensorPlacement(Device{BackendId::Cpu, 0}));
    return to_py_object<VarHolder*>(new VarHolder(std::move(vp)));
}

bool is_pinned_host_var(PyObject* var_obj) {
    if (!is_var(var_obj)) return false;
    auto* vh = GET_RAW_PTR(VarHolder, var_obj);
    Var* v = vh ? vh->var : nullptr;
    if (!v || v->num <= 0) return false;
    if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cpu)
        return false;
    auto resolves_to_pinned = [](Var* start) -> bool {
        Var* cur = start;
        int hops = 0;
        while (cur && !cur->mem_ptr && ++hops <= 32) {
            Var* next = atomic_load_acquire_ptr(&cur->share_src);
            if (!next) break;
            cur = next;
        }
        return cur && cur->mem_ptr && is_explicit_pinned_host_allocator(cur->allocator);
    };
    if (v->mem_ptr) {
        return is_explicit_pinned_host_allocator(v->allocator);
    }
    if (vh->is_view() && vh->view && vh->view->physical_storage
            && vh->view->base && vh->view->base->var
            && resolves_to_pinned(vh->view->base->var)) {
        return true;
    }
    return resolves_to_pinned(v);
}

#if defined(IS_ROCM) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000
bool compat_fast_detail::try_rocm_fresh_copy(PyObject* dst_obj, PyObject* src_obj) {
    auto* type = Py_TYPE(dst_obj);
    if (!runtime_flag_no_grad() || keep_graph || graph_capture_active()
            || state_capture_active() || accelerator_backend_id() != BackendId::Rocm
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || reinterpret_cast<PyObject*>(type) != eager_tensor_type || type != Py_TYPE(src_obj)
            || !GET_INITED_FLAG(VarHolder, 1, dst_obj) || !GET_INITED_FLAG(VarHolder, 1, src_obj))
        return false;
    auto* dst = GET_RAW_PTR(VarHolder, dst_obj);
    auto* src = GET_RAW_PTR(VarHolder, src_obj);
    auto* a = dst->var;
    auto* b = src->var;
    if (a->mem_ptr || a->is_finished() || a->num <= 0 || dst->view || dst->views
            || a->share_src || a->capture_owners || !a->_outputs.empty()
            || a->dtype() != b->dtype() || a->shape != b->shape
            || !a->placement.explicit_backend || a->placement.device.backend != BackendId::Rocm
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    auto* producer = a->input();
    if (!producer || !producer->is_op(op_ids::empty()) || !tracing_fn) return false;
    static auto* check_key = PyUnicode_InternFromString("_check_inplace_autograd");
    static auto* copy_key = PyUnicode_InternFromString("_copy_into");
    static auto* view_key = PyUnicode_InternFromString("_copy_view_into");
    static auto* meta_key = PyUnicode_InternFromString("_jittor_torch_meta");
    static auto* wrapper_key = PyUnicode_InternFromString("_torch_wrapper_meta");
    auto* native_type = &PyjtVarHolder.ht_type;
    auto has_attr = [](PyObject* obj, PyObject* key) {
        auto** dict = _PyObject_GetDictPtr(obj);
        return (dict && *dict && PyDict_GetItem(*dict, key)) || _PyType_Lookup(Py_TYPE(obj), key);
    };
    if (type->tp_getattro != PyObject_GenericGetAttr
            || has_attr(dst_obj, wrapper_key) || has_attr(dst_obj, meta_key)
            || has_attr(src_obj, wrapper_key) || has_attr(src_obj, meta_key))
        return false;
    auto** attrs = _PyObject_GetDictPtr(dst_obj);
    for (auto* key : {check_key, copy_key, view_key}) {
        auto* writer = _PyType_Lookup(native_type, key);
        if (!writer || Py_TYPE(writer) != &PyMethodDescr_Type
                || _PyType_Lookup(type, key) != writer
                || (attrs && *attrs && PyDict_GetItem(*attrs, key)))
            return false;
    }
    PyObjHolder tracing;
    tracing.obj = PyObject_CallNoArgs(tracing_fn);
    if (!tracing.obj) throw std::runtime_error("cannot query step tracing state");
    if (tracing.obj != Py_False) return false;

    // Exactly the usual storage writer (including disjointness and storage
    // versions). Resolve both roots together, not all pending holder sinks.
    PyTensorFrontendScope frontend(Py_TYPE(dst_obj));
    sync({dst, src}, false, false);
    if (!dst->var->mem_ptr || !src->var->mem_ptr) return false;
    if (!dst->copy_view_into(src)) dst->copy_into(src, false);
    return true;
}
#endif

bool cuda_fast_inplace_add(PyObject* dst_obj, PyObject* src_obj, double alpha) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!compat_fast_detail::f64_fits_f32(alpha)) return false;
    if (!is_plain_frontend_var(src_obj) || has_blocking_torch_wrapper_state(src_obj, true)) return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    if (!compat_fast_detail::var_holder_is_detached_or_no_grad(src_holder)) return false;
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dst_dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dst_dt_id < 0) return false;
    Var* src = src_holder->var;
    if (!src) return false;
    const bool bool_src = (dst_dt_id == 0 && src->dtype() == ns_bool && alpha == 1.0
        && (src->shape == dst.var->shape
            || (dst.var->num == 1 && src->shape.size() == 0 && src->num == 1)));
    if (!bool_src) {
        if (src->shape != dst.var->shape || compat_fast_detail::float_dtype_id(src->dtype()) < 0)
            return false;
        if (dst_dt_id != 0 && src->dtype() != dst.var->dtype())
            return false;
    }
    const NanoVector expected_src_shape = bool_src ? src->shape : dst.var->shape;
    const bool allow_float_cast = (dst_dt_id == 0 && !bool_src);

    compat_fast_detail::ReadyCudaSrc rsrc;
    bool bool_invert = false;
    bool resolved_src = false;
    if (bool_src && !src->is_finished()) {
        if (auto* uop = dynamic_cast<UnaryOp*>(src->input())) {
            if (uop->ns == ns_logical_not && !uop->layout_value
                    && !op_has_control_deps(uop) && uop->_inputs.size() == 1
                    && uop->x && uop->x->dtype() == ns_bool
                    && uop->x->shape == expected_src_shape
                    && uop->x->is_finished()) {
                if (compat_fast_detail::resolve_cuda_readable_src(
                        uop->x, expected_src_shape, dst.dev_id, false, rsrc, nullptr)) {
                    bool_invert = true;
                    resolved_src = true;
                }
            }
        }
    }
    Var* pending_root = nullptr;
    if (!resolved_src && !compat_fast_detail::resolve_cuda_readable_src(
            src, expected_src_shape, dst.dev_id, allow_float_cast, rsrc, &pending_root)) {
        if (!pending_root) return false;
        // Materialize only the unwrapped source tensor (skipping redundant
        // cast/detach/view/add ops and temporary buffers) and re-validate dst.
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        src = src_holder->var;
        if (!src) return false;
        if (bool_src && (src->dtype() != ns_bool || src->shape != expected_src_shape))
            return false;
        if (!compat_fast_detail::resolve_cuda_readable_src(
                src, expected_src_shape, dst.dev_id, allow_float_cast, rsrc, nullptr))
            return false;
    }
    int src_dt_id = -1;
    if (bool_src) {
        if (rsrc.dtype != ns_bool) return false;
        src_dt_id = bool_invert ? 4 : 3;
    } else {
        src_dt_id = compat_fast_detail::float_dtype_id(rsrc.dtype);
        if (src_dt_id < 0) return false;
        if (dst_dt_id != 0 && src_dt_id != dst_dt_id) return false;
    }

    const size_t src_bytes = static_cast<size_t>(dst.var->num) * rsrc.dtype.dsize();
    if (dst.alloc == rsrc.alloc && dst.allocation == rsrc.allocation) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto src_addr = reinterpret_cast<uintptr_t>(rsrc.ptr);
        const bool exact_same = (src_dt_id == dst_dt_id && dst.ptr == rsrc.ptr);
        if (!exact_same
                && !(dst_addr + static_cast<size_t>(dst.var->size) <= src_addr
                     || src_addr + src_bytes <= dst_addr))
            return false;
    }

    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_add", dst.dev_id, dst.var->size);
    if (dst_dt_id == 0) {
        cuda_fast_inplace_add_f32(
            static_cast<float*>(dst.ptr), rsrc.ptr, src_dt_id,
            static_cast<float>(alpha), dst.var->num);
    } else {
        cuda_fast_inplace_add_same16(
            dst.ptr, rsrc.ptr, dst_dt_id,
            static_cast<float>(alpha), dst.var->num);
    }
    return true;
#else
    (void)dst_obj; (void)src_obj; (void)alpha;
    return false;
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool try_cuda_eager_materialize_flat_cat(
    VarHolder* dh, VarHolder* owner_to_sync
) {
    if (!dh || !dh->var || keep_graph || graph_capture_active()
            || state_capture_active() || save_mem || profiler_enable
            || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    VarHolder* oh = owner_to_sync ? owner_to_sync : dh;
    if (!owner_to_sync && dh->var && !dh->var->is_finished()) {
        if (auto* dcop = dynamic_cast<CloneOp*>(dh->var->input())) {
            if (!dcop->_inputs.empty() && !op_has_control_deps(dcop)) {
                Var* cand = dcop->inputs().front();
                if (cand && !cand->is_finished() && cand->holder) {
                    oh = cand->holder;
                }
            }
        }
    }
    Var* ov = oh->var;
    if (!ov || ov->is_finished() || ov->shape.size() != 1 || ov->num <= 0
            || !ov->is_stop_grad()
            || ov->share_src || ov->share_next || ov->capture_owners
            || oh->view || oh->views
            || ov->flag(VarFlags::_kept) || ov->flag(VarFlags::_execution_failed))
        return false;
    static const bool has_fcatn = has_op("fast_cat_n");
    if (!has_fcatn) return false;
    static const OpId fcatn_id = get_op_id("fast_cat_n");
    Op* prod = ov->input();
    if (!prod || !prod->is_op(fcatn_id) || op_has_control_deps(prod)
            || !prod->saved_storage_versions.empty())
        return false;
    const int n_in = static_cast<int>(prod->_inputs.size());
    if (n_in < 2 || n_in > 64) return false;

    const NanoString dt = ov->dtype();
    const size_t elem_bytes = ov->dsize();
    if (elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return false;

    const void* ptrs[64];
    int64_t dim_bytes[64];
    int dev_id = -1;
    int64_t total = 0;
    int i = 0;
    for (Var* iv : prod->inputs()) {
        if (!iv || !iv->is_finished() || !iv->mem_ptr || !iv->allocator
                || !iv->allocator->is_cuda() || !iv->is_contiguous()
                || iv->dtype() != dt || iv->shape.size() != 1 || iv->num <= 0
                || iv->flag(VarFlags::_kept) || iv->flag(VarFlags::_execution_failed))
            return false;
        const int d = iv->device_id < 0
            ? allocation_device(iv->allocator).index : iv->device_id;
        if (d < 0 || d >= 64) return false;
        if (dev_id < 0) dev_id = d;
        else if (dev_id != d) return false;
        ptrs[i] = iv->mem_ptr;
        dim_bytes[i] = static_cast<int64_t>(iv->num) * static_cast<int64_t>(elem_bytes);
        total += iv->num;
        ++i;
    }
    if (dev_id < 0 || total != ov->num) return false;

    // Every consumer of `ov` must be a zero-copy CloneOp whose holder can be rebound.
    struct SibClone {
        VarHolder* holder;
        bool is_data_alias;
    };
    vector<SibClone> sibs;
    for (Op* out_op : ov->_outputs) {
        auto* cop = dynamic_cast<CloneOp*>(out_op);
        if (!cop || cop->_outputs.empty() || op_has_control_deps(cop)
                || !cop->saved_storage_versions.empty())
            return false;
        Var* cv = cop->outputs().front();
        if (!cv || cv->is_finished() || !cv->holder || !cv->_outputs.empty()
                || cv->capture_owners || cv->flag(VarFlags::_kept)
                || cv->flag(VarFlags::_execution_failed)
                || cv->holder->view || cv->holder->views
                || !cv->is_stop_grad()
                || cv->shape != ov->shape || cv->dtype() != dt)
            return false;
        sibs.push_back({cv->holder, cop->preserve_storage_version || cv->holder == dh});
    }
    if (oh == dh && !sibs.empty()) return false;

    auto saved_ver = ov->storage_version_token();
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(ov->shape, dt, dev_id);
        cuda_fast_cat_n_contig(ptrs, dim_bytes, n_in, out->mem_ptr, 1);
    }
    if (saved_ver) {
        out->set_storage_version(saved_ver);
    }
    VarHolder tmp_owner(std::move(out));
    oh->assign(&tmp_owner);
    for (const auto& sib : sibs) {
        if (sib.is_data_alias) {
            std::unique_ptr<VarHolder> alias(oh->storage_data_alias());
            sib.holder->assign(alias.get());
        } else {
            VarPtr vp(oh->var->shape, oh->var->dtype());
            vp->storage_strides = oh->var->storage_strides;
            if (!materialize_shared_storage_alias(
                    vp.ptr, oh->var, 0,
                    /*share_version=*/true, /*inherit_placement=*/true)) {
                return false;
            }
            vp->set_flag(VarFlags::_stop_fuse, 1);
            vp->set_stop_grad();
            vp->finish_pending_liveness();
            VarHolder tmp_sib(std::move(vp));
            sib.holder->assign(&tmp_sib);
        }
    }
    return true;
}

bool try_cuda_eager_eval_scalar_dag_to_var(Var* root, VarPtr& out_var) {
    if (!root || root->is_finished()) return false;
    if (keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (root->num != 1 || root->dtype() != ns_float32
            || root->is_meta || root->flag(VarFlags::_kept)
            || root->flag(VarFlags::_execution_failed))
        return false;
    if (root->placement.explicit_backend
            && root->placement.device.backend != BackendId::Cuda)
        return false;

    static const bool has_reshape = has_op("reshape");
    static const bool has_broadcast = has_op("broadcast_to");
    static const bool has_clone = has_op("clone");
    static const bool has_fcatn = has_op("fast_cat_n");
    static const bool has_concat = has_op("concat");
    static const OpId reshape_id = has_reshape ? get_op_id("reshape") : OpId{};
    static const OpId broadcast_id = has_broadcast ? get_op_id("broadcast_to") : OpId{};
    static const OpId clone_id = has_clone ? get_op_id("clone") : OpId{};
    static const OpId fcatn_id = has_fcatn ? get_op_id("fast_cat_n") : OpId{};
    static const OpId concat_id = has_concat ? get_op_id("concat") : OpId{};

    enum class SNodeKind : int {
        FinishedF32 = 0,
        ConstF32 = 1,
        BinaryF32 = 2,
        UnaryF32 = 3,
        L2NormToF32 = 4, // sum of squares (or sqrt thereof) of <=32 finished f32/f64 leaves
        TernaryF32 = 5,  // where(cond_bool, a_f32, b_f32)
        PredF32 = 6,     // isnan / isinf / isfinite on f32 -> bool (uint8)
        BoolBinary = 7,  // logical_and / logical_or / logical_xor on bool -> bool
        BoolUnary = 8,   // logical_not on bool -> bool
        FinishedBool = 9,
    };
    struct SNode {
        SNodeKind kind;
        const void* leaf_ptr;
        float cval;
        int op_code; // FastBinaryOp, FastUnaryOp, take_sqrt, pred_op, or bitwise_op
        int lhs;
        int rhs;
        int third;      // cond idx for TernaryF32
        int norm_count;
        int norm_start; // index into norm_ptrs / norm_dtypes
    };

    constexpr int kMaxNodes = 64;
    constexpr int kMaxNormLeaves = 64;
    struct Builder {
        SNode nodes[kMaxNodes];
        int node_count = 0;
        const void* norm_ptrs[kMaxNormLeaves];
        uint8_t norm_dtypes[kMaxNormLeaves];
        int norm_ptrs_count = 0;
        int dev_id = -1;
        std::unordered_map<const Var*, int> memo;

        int push(const SNode& nd) {
            if (node_count >= kMaxNodes) return -1;
            int idx = node_count++;
            nodes[idx] = nd;
            return idx;
        }

        bool check_finished_leaf(Var* v, uint8_t& out_dt_code) {
            if (!v || !v->is_finished() || !v->mem_ptr || !v->allocator
                    || !v->allocator->is_cuda() || v->num != 1
                    || v->flag(VarFlags::_execution_failed))
                return false;
            if (v->dtype() == ns_float32) out_dt_code = 0;
            else if (v->dtype() == ns_float64) out_dt_code = 3;
            else if (v->dtype() == ns_bool) out_dt_code = 5;
            else return false;
            const int d = v->device_id < 0
                ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        }

        Var* unwrap(Var* v) {
            for (int hops = 0; hops < 8 && v && !v->is_finished(); ++hops) {
                Op* op = v->input();
                if (!op || op_has_control_deps(op)) return nullptr;
                if (op->_inputs.empty()) break;
                if ((has_reshape && op->is_op(reshape_id))
                        || (has_broadcast && op->is_op(broadcast_id))
                        || (has_clone && op->is_op(clone_id))) {
                    Var* prev = op->inputs().front();
                    if (!prev || prev->num != 1 || prev->dtype() != v->dtype()) break;
                    v = prev;
                    continue;
                }
                break;
            }
            return v;
        }

        // Match ReduceOp(add) over BinaryOp(mul x==y or pow 2.0) over FastCatN/Concat
        // of finished f32 or f64 1-element CUDA leaves.
        // Output is always f32 (computed with f64 accumulation inside cuda_fast_multi_tensor_norm).
        int try_match_l2_sum_sq(Var* v, NanoString expect_dt, bool take_sqrt) {
            v = unwrap(v);
            if (!v || v->is_finished() || v->dtype() != expect_dt || v->num != 1) return -1;
            if (expect_dt != ns_float32 && expect_dt != ns_float64) return -1;
            auto* rop = dynamic_cast<ReduceOp*>(v->input());
            if (!rop || rop->ns != ns_add || op_has_control_deps(rop) || !rop->x)
                return -1;
            Var* rx = rop->x;
            if (rx->is_finished() || rx->dtype() != expect_dt || rx->num <= 0) return -1;
            auto* pop = dynamic_cast<BinaryOp*>(rx->input());
            if (!pop || op_has_control_deps(pop) || pop->layout_value || !pop->x || !pop->y)
                return -1;
            bool is_square = (pop->ns == ns_multiply && pop->x == pop->y);
            if (!is_square) {
                if (pop->ns != ns_pow) return -1;
                Var* exp_v = pop->y;
                for (int h = 0; h < 6 && exp_v && !exp_v->is_finished(); ++h) {
                    Op* eop = exp_v->input();
                    if (!eop || op_has_control_deps(eop) || eop->_inputs.empty()) break;
                    if ((has_broadcast && eop->is_op(broadcast_id))
                            || (has_reshape && eop->is_op(reshape_id))
                            || (has_clone && eop->is_op(clone_id))) {
                        exp_v = eop->inputs().front();
                        continue;
                    }
                    break;
                }
                if (!exp_v || exp_v->is_finished() || exp_v->num != 1) return -1;
                auto* exp_aop = dynamic_cast<ArrayOp*>(exp_v->input());
                double exp_val = 0.0;
                if (!exp_aop || !extract_scalar_array_op_double(exp_aop, exp_val)
                        || exp_val != 2.0)
                    return -1;
            }
            Var* cat_v = pop->x;
            if (cat_v->is_finished() || cat_v->dtype() != expect_dt) return -1;
            Op* cat_op = cat_v->input();
            if (!cat_op || op_has_control_deps(cat_op)) return -1;
            if (!((has_fcatn && cat_op->is_op(fcatn_id))
                    || (has_concat && cat_op->is_op(concat_id))))
                return -1;
            const int cnt = static_cast<int>(cat_op->_inputs.size());
            if (cnt <= 0 || cnt > 32 || norm_ptrs_count + cnt > kMaxNormLeaves) return -1;
            if (cat_v->num != cnt) return -1;
            const uint8_t want_code = (expect_dt == ns_float64) ? 3 : 0;
            const int start = norm_ptrs_count;
            for (Var* raw_in : cat_op->inputs()) {
                Var* lv = unwrap(raw_in);
                uint8_t dt_code = 255;
                if (!check_finished_leaf(lv, dt_code) || dt_code != want_code) {
                    norm_ptrs_count = start;
                    return -1;
                }
                norm_ptrs[norm_ptrs_count] = lv->mem_ptr;
                norm_dtypes[norm_ptrs_count] = dt_code;
                ++norm_ptrs_count;
            }
            return push(SNode{SNodeKind::L2NormToF32, nullptr, 0.0f,
                              take_sqrt ? 1 : 0, -1, -1, -1, cnt, start});
        }

        int build_bool(Var* v, int depth) {
            if (depth > 16 || node_count >= kMaxNodes || !v || v->num != 1) return -1;
            v = unwrap(v);
            if (!v || v->dtype() != ns_bool) return -1;
            auto it = memo.find(v);
            if (it != memo.end()) return it->second;
            int idx = -1;
            if (v->is_finished()) {
                uint8_t dt_code = 255;
                if (!check_finished_leaf(v, dt_code) || dt_code != 5) return -1;
                idx = push(SNode{SNodeKind::FinishedBool, v->mem_ptr, 0.0f, -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            Op* op = v->input();
            if (!op || op_has_control_deps(op)) return -1;
            if (auto* uop = dynamic_cast<UnaryOp*>(op)) {
                if (uop->layout_value || !uop->x || uop->x->num != 1) return -1;
                if (uop->ns == ns_isnan || uop->ns == ns_isinf || uop->ns == ns_isfinite) {
                    int xi = build_f32(uop->x, depth + 1);
                    if (xi < 0) return -1;
                    int pop = (uop->ns == ns_isnan) ? 0 : (uop->ns == ns_isinf ? 1 : 2);
                    idx = push(SNode{SNodeKind::PredF32, nullptr, 0.0f, pop, xi, -1, -1, 0, 0});
                    if (idx >= 0) memo.emplace(v, idx);
                    return idx;
                }
                if (uop->ns == ns_logical_not) {
                    int xi = build_bool(uop->x, depth + 1);
                    if (xi < 0) return -1;
                    idx = push(SNode{SNodeKind::BoolUnary, nullptr, 0.0f, 9, xi, -1, -1, 0, 0});
                    if (idx >= 0) memo.emplace(v, idx);
                    return idx;
                }
                return -1;
            }
            if (auto* bop = dynamic_cast<BinaryOp*>(op)) {
                if (bop->layout_value || !bop->x || !bop->y
                        || bop->x->num != 1 || bop->y->num != 1)
                    return -1;
                int bw_op = -1;
                if (bop->ns == ns_logical_and) bw_op = 6;
                else if (bop->ns == ns_logical_or) bw_op = 7;
                else if (bop->ns == ns_logical_xor) bw_op = 8;
                else return -1;
                int li = build_bool(bop->x, depth + 1);
                if (li < 0) return -1;
                int ri = build_bool(bop->y, depth + 1);
                if (ri < 0) return -1;
                idx = push(SNode{SNodeKind::BoolBinary, nullptr, 0.0f, bw_op, li, ri, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            return -1;
        }

        int build_f32(Var* v, int depth) {
            if (depth > 16 || node_count >= kMaxNodes || !v || v->num != 1) return -1;
            v = unwrap(v);
            if (!v || v->dtype() != ns_float32) return -1;
            auto it = memo.find(v);
            if (it != memo.end()) return it->second;
            int idx = -1;
            if (v->is_finished()) {
                uint8_t dt_code = 255;
                if (!check_finished_leaf(v, dt_code) || dt_code != 0) return -1;
                idx = push(SNode{SNodeKind::FinishedF32, v->mem_ptr, 0.0f, -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            Op* op = v->input();
            if (!op || op_has_control_deps(op)) return -1;
            if (auto* aop = dynamic_cast<ArrayOp*>(op)) {
                double val = 0.0;
                if (!extract_scalar_array_op_double(aop, val))
                    return -1;
                // v->dtype() is already ns_float32, so ArrayOp lowers the host constant
                // to static_cast<float>(val) (e.g. eps=1e-6).
                idx = push(SNode{SNodeKind::ConstF32, nullptr, static_cast<float>(val),
                                 -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* top = dynamic_cast<TernaryOp*>(op)) {
                if (!top->cond || !top->x || !top->y
                        || top->cond->num != 1 || top->x->num != 1 || top->y->num != 1)
                    return -1;
                int ci = build_bool(top->cond, depth + 1);
                if (ci < 0) return -1;
                int ai = build_f32(top->x, depth + 1);
                if (ai < 0) return -1;
                int bi = build_f32(top->y, depth + 1);
                if (bi < 0) return -1;
                idx = push(SNode{SNodeKind::TernaryF32, nullptr, 0.0f, -1, ai, bi, ci, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* bop = dynamic_cast<BinaryOp*>(op)) {
                if (bop->layout_value || !bop->x || !bop->y
                        || bop->x->num != 1 || bop->y->num != 1)
                    return -1;
                // Fused pow(sum_sq_f32, 0.5) -> L2NormToF32(take_sqrt=1)
                if (bop->ns == ns_pow) {
                    Var* ev = unwrap(bop->y);
                    if (ev && !ev->is_finished() && ev->num == 1) {
                        if (auto* eaop = dynamic_cast<ArrayOp*>(ev->input())) {
                            double eval = 0.0;
                            if (extract_scalar_array_op_double(eaop, eval) && eval == 0.5) {
                                int fused = try_match_l2_sum_sq(bop->x, ns_float32, true);
                                if (fused >= 0) {
                                    memo.emplace(v, fused);
                                    return fused;
                                }
                            }
                        }
                    }
                }
                FastBinaryOp fop;
                if (bop->ns == ns_add) fop = FastBinaryOp::Add;
                else if (bop->ns == ns_subtract) fop = FastBinaryOp::Sub;
                else if (bop->ns == ns_multiply) fop = FastBinaryOp::Mul;
                else if (bop->ns == ns_divide) fop = FastBinaryOp::Div;
                else if (bop->ns == ns_pow) fop = FastBinaryOp::Pow;
                else if (bop->ns == ns_minimum) fop = FastBinaryOp::Minimum;
                else if (bop->ns == ns_maximum) fop = FastBinaryOp::Maximum;
                else return -1;
                int li = build_f32(bop->x, depth + 1);
                if (li < 0) return -1;
                int ri = build_f32(bop->y, depth + 1);
                if (ri < 0) return -1;
                idx = push(SNode{SNodeKind::BinaryF32, nullptr, 0.0f,
                                 static_cast<int>(fop), li, ri, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* uop = dynamic_cast<UnaryOp*>(op)) {
                if (uop->layout_value || !uop->x || uop->x->num != 1) return -1;
                // Cast from f64 L2 sum-of-squares reduction to f32:
                // e.g. stack(f64_norms).pow(2.0).sum().float()
                if ((uop->ns == ns_cast || uop->ns == ns_float32) && uop->x->dtype() == ns_float64) {
                    int fused = try_match_l2_sum_sq(uop->x, ns_float64, false);
                    if (fused >= 0) {
                        memo.emplace(v, fused);
                        return fused;
                    }
                    return -1;
                }
                if (uop->ns == ns_sqrt) {
                    int fused = try_match_l2_sum_sq(uop->x, ns_float32, true);
                    if (fused >= 0) {
                        memo.emplace(v, fused);
                        return fused;
                    }
                }
                FastUnaryOp fop;
                if (uop->ns == ns_sqrt) fop = FastUnaryOp::Sqrt;
                else if (uop->ns == ns_abs) fop = FastUnaryOp::Abs;
                else if (uop->ns == ns_negative) fop = FastUnaryOp::Neg;
                else return -1;
                int xi = build_f32(uop->x, depth + 1);
                if (xi < 0) return -1;
                idx = push(SNode{SNodeKind::UnaryF32, nullptr, 0.0f,
                                 static_cast<int>(fop), xi, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (dynamic_cast<ReduceOp*>(op)) {
                idx = try_match_l2_sum_sq(v, ns_float32, false);
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            return -1;
        }
    };

    Builder b;
    const int root_idx = b.build_f32(root, 0);
    if (root_idx < 0 || b.dev_id < 0) return false;

    Device dev{BackendId::Cuda, b.dev_id};
    VarPtr out;
    {
        FastEagerCudaScope scope(b.dev_id, true);
        out = alloc_cuda_var(root->shape, ns_float32, b.dev_id, root->shape.size() == 0);
        // Scratch layout: first 64 * 16 = 1024 bytes for intermediate scalar slots,
        // remaining 512 * sizeof(double) = 4096 bytes for multi_tensor_norm partials.
        Allocation scratch(get_allocator(dev, true), 1024 + 512 * sizeof(double));
        if (!scratch.ptr) return false;
        char* slot_base = static_cast<char*>(scratch.ptr);
        void* norm_scratch = slot_base + 1024;
        int next_slot = 0;
        const void* eval_cache[kMaxNodes];
        for (int i = 0; i < b.node_count; ++i) eval_cache[i] = nullptr;

        auto alloc_slot = [&]() -> void* {
            if (next_slot >= 64) return nullptr;
            return slot_base + static_cast<size_t>(next_slot++) * 16;
        };

        auto eval_node = [&](auto&& self, int idx, void* target) -> const void* {
            if (!target && eval_cache[idx]) return eval_cache[idx];
            const SNode& nd = b.nodes[idx];
            const void* res = nullptr;
            if (nd.kind == SNodeKind::FinishedF32) {
                if (target) {
                    BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                    backend_copy_async(target, dev, nd.leaf_ptr, dev, sizeof(float), stream);
                    res = target;
                } else {
                    res = nd.leaf_ptr;
                }
            } else if (nd.kind == SNodeKind::FinishedBool) {
                if (target) {
                    BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                    backend_copy_async(target, dev, nd.leaf_ptr, dev, sizeof(uint8_t), stream);
                    res = target;
                } else {
                    res = nd.leaf_ptr;
                }
            } else if (nd.kind == SNodeKind::ConstF32) {
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                int64_t stride0 = 1, start0 = 0, len0 = 1, step0 = 1;
                cuda_fast_slice_fill(dst_p, &stride0, &start0, &len0, &step0, 1,
                                     static_cast<double>(nd.cval), 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::L2NormToF32) {
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                int64_t numels[32];
                for (int i = 0; i < nd.norm_count; ++i) numels[i] = 1;
                cuda_fast_multi_tensor_norm(
                    b.norm_ptrs + nd.norm_start, numels, b.norm_dtypes + nd.norm_start,
                    nd.norm_count, dst_p, norm_scratch, 0, nd.op_code, 2.0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::UnaryF32) {
                const float* xp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_unary_f32(
                    static_cast<FastUnaryOp>(nd.op_code), xp, dst_p, 1, 0.0f, 0.0f, 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::PredF32) {
                const float* xp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_predicate(xp, dst_p, 1, nd.op_code, 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::BoolUnary) {
                const uint8_t* xp = static_cast<const uint8_t*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_bitwise(xp, xp, dst_p, 1, nd.op_code, 5);
                res = dst_p;
            } else if (nd.kind == SNodeKind::BoolBinary) {
                const uint8_t* lp = static_cast<const uint8_t*>(self(self, nd.lhs, nullptr));
                const uint8_t* rp = static_cast<const uint8_t*>(self(self, nd.rhs, nullptr));
                if (!lp || !rp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_bitwise(lp, rp, dst_p, 1, nd.op_code, 5);
                res = dst_p;
            } else if (nd.kind == SNodeKind::TernaryF32) {
                const uint8_t* cp = static_cast<const uint8_t*>(self(self, nd.third, nullptr));
                const float* ap = static_cast<const float*>(self(self, nd.lhs, nullptr));
                const float* bp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                if (!cp || !ap || !bp) return nullptr;
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_where(cp, ap, bp, dst_p, 1, sizeof(float));
                res = dst_p;
            } else {
                // BinaryF32
                const SNode& lnd = b.nodes[nd.lhs];
                const SNode& rnd = b.nodes[nd.rhs];
                const auto fop = static_cast<FastBinaryOp>(nd.op_code);
                if (rnd.kind == SNodeKind::ConstF32 && (fop == FastBinaryOp::Add
                        || fop == FastBinaryOp::Sub || fop == FastBinaryOp::Mul
                        || fop == FastBinaryOp::Div)) {
                    const float* lp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                    if (!lp) return nullptr;
                    if ((fop == FastBinaryOp::Mul || fop == FastBinaryOp::Div) && rnd.cval == 1.0f) {
                        if (target) {
                            if (target != lp) {
                                BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                                backend_copy_async(target, dev, lp, dev, sizeof(float), stream);
                            }
                            res = target;
                        } else {
                            res = lp;
                        }
                    } else {
                        float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                        if (!dst_p) return nullptr;
                        if (dst_p != lp) {
                            BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                            backend_copy_async(dst_p, dev, lp, dev, sizeof(float), stream);
                        }
                        FastInplaceOp ip = (fop == FastBinaryOp::Add) ? FastInplaceOp::Add
                            : (fop == FastBinaryOp::Sub) ? FastInplaceOp::Sub
                            : (fop == FastBinaryOp::Mul) ? FastInplaceOp::Mul
                            : FastInplaceOp::Div;
                        cuda_fast_inplace_scalar(ip, dst_p, static_cast<double>(rnd.cval), 0, 1, 0);
                        res = dst_p;
                    }
                } else if (lnd.kind == SNodeKind::ConstF32 && (fop == FastBinaryOp::Add
                        || fop == FastBinaryOp::Mul)) {
                    const float* rp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                    if (!rp) return nullptr;
                    float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                    if (!dst_p) return nullptr;
                    if (dst_p != rp) {
                        BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                        backend_copy_async(dst_p, dev, rp, dev, sizeof(float), stream);
                    }
                    FastInplaceOp ip = (fop == FastBinaryOp::Add)
                        ? FastInplaceOp::Add : FastInplaceOp::Mul;
                    cuda_fast_inplace_scalar(ip, dst_p, static_cast<double>(lnd.cval), 0, 1, 0);
                    res = dst_p;
                } else {
                    const float* lp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                    const float* rp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                    if (!lp || !rp) return nullptr;
                    float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                    if (!dst_p) return nullptr;
                    cuda_fast_binary_f32(fop, lp, rp, dst_p, 1);
                    res = dst_p;
                }
            }
            if (!target && res) eval_cache[idx] = res;
            return res;
        };

        if (!eval_node(eval_node, root_idx, out->mem_ptr))
            return false;
    }
    out_var = std::move(out);
    return true;
}

static bool try_cuda_eager_eval_scalar_dag(VarHolder* sh) {
    if (!sh || !sh->var || sh->var->is_finished()) return false;
    Var* root = sh->var;
    if (!root->_outputs.empty() || root->share_src || root->share_next
            || root->capture_owners || sh->view || sh->views
            || !compat_fast_detail::var_holder_is_detached_or_no_grad(sh))
        return false;
    VarPtr out;
    if (!try_cuda_eager_eval_scalar_dag_to_var(root, out)) return false;
    auto saved_ver = root->storage_version_token();
    if (saved_ver) {
        out->set_storage_version(saved_ver);
    }
    VarHolder tmp_out(std::move(out));
    sh->assign(&tmp_out);
    return true;
}
#endif

bool cuda_fast_inplace_mul_scalar(PyObject* dst_obj, PyObject* scale_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (is_plain_frontend_var(dst_obj)
            && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0) {
        auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
        if (dh && dh->var && !dh->var->is_finished()
                && dh->var->_outputs.empty() && dh->var->num > 0
                && !dh->var->flag(VarFlags::_kept) && !dh->var->flag(VarFlags::_execution_failed)
                && var_targets_cuda(dh->var)
                && compat_fast_detail::float_dtype_id(dh->var->dtype()) >= 0
                && compat_fast_detail::var_holder_is_detached_or_no_grad(dh)) {
            bool can_materialize = !dh->var->share_src
                && !has_blocking_torch_wrapper_state(dst_obj, true);
            VarHolder* owner_to_sync = nullptr;
            if (!can_materialize) {
                PyObject** dict_ptr = _PyObject_GetDictPtr(dst_obj);
                if (dict_ptr && *dict_ptr) {
                    static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
                    static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
                    static PyObject* k_attr_data_path = PyUnicode_InternFromString("data_path");
                    static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
                    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
                    PyObject* d = *dict_ptr;
                    PyObject* meta = PyDict_GetItem(d, k_wrapper_meta);
                    PyObject* state = PyDict_GetItem(d, k_obj_state);
                    auto* cop = dynamic_cast<CloneOp*>(dh->var->input());
                    if ((!meta || meta == Py_None) && state && cop && !cop->_inputs.empty()) {
                        PyObjHolder owner(PyObject_GetAttr(state, k_attr_data_owner));
                        PyObjHolder path(PyObject_GetAttr(state, k_attr_data_path));
                        PyObjHolder force_cpu(PyObject_GetAttr(state, k_attr_force_cpu));
                        if (!owner.obj || !path.obj || !force_cpu.obj) {
                            PyErr_Clear();
                        } else if (owner.obj != Py_None && owner.obj != dst_obj
                                && is_plain_frontend_var(owner.obj)
                                && PyTuple_CheckExact(path.obj) && PyTuple_GET_SIZE(path.obj) == 0
                                && PyObject_IsTrue(force_cpu.obj) == 0) {
                            auto* oh = GET_RAW_PTR(VarHolder, owner.obj);
                            Var* ov = oh ? oh->var : nullptr;
                            if (ov && !ov->is_finished() && !oh->view && !oh->views
                                    && !ov->share_src && !ov->capture_owners
                                    && !ov->flag(VarFlags::_kept)
                                    && !ov->flag(VarFlags::_execution_failed)
                                    && ov->is_contiguous() && ov->num == dh->var->num
                                    && ov->shape == dh->var->shape
                                    && ov->dtype() == dh->var->dtype()
                                    && cop->inputs().front() == ov
                                    && (!dh->var->share_src || dh->var->share_src == ov)) {
                                can_materialize = true;
                                owner_to_sync = oh;
                            }
                        } else if (PyErr_Occurred()) {
                            PyErr_Clear();
                        }
                    }
                }
            }
            if (can_materialize) {
                VarHolder* pending_scale = nullptr;
                if (is_plain_frontend_var(scale_obj) && !has_blocking_torch_wrapper_state(scale_obj)) {
                    auto* sh0 = GET_RAW_PTR(VarHolder, scale_obj);
                    Var* sv0 = sh0 ? sh0->var : nullptr;
                    if (sv0 && !sv0->is_finished() && sv0->num == 1
                            && (sv0->dtype() == ns_float32 || sv0->dtype() == ns_float64)
                            && !sv0->flag(VarFlags::_execution_failed)
                            && (!sv0->placement.explicit_backend || sv0->placement.device.backend == BackendId::Cuda)
                            && compat_fast_detail::var_holder_is_detached_or_no_grad(sh0)) {
                        pending_scale = sh0;
                    }
                }
                if (pending_scale) {
                    if (try_cuda_eager_eval_scalar_dag(pending_scale)) {
                        pending_scale = nullptr;
                    }
                }
                if (try_cuda_eager_materialize_flat_cat(dh, owner_to_sync)) {
                    if (pending_scale && !pending_scale->var->is_finished()) {
                        pending_scale->sync(false, false);
                    }
                } else {
                vector<VarHolder*> to_sync;
                if (owner_to_sync) {
                    to_sync.push_back(owner_to_sync);
                    // Also finish any zero-copy CloneOp sibling aliases (such as
                    // `param.grad = flat_grad` detached clones) in the same batch
                    // so they share storage immediately without blocking inplace mul.
                    Var* ov = owner_to_sync->var;
                    for (Op* out_op : ov->_outputs) {
                        auto* sib_cop = dynamic_cast<CloneOp*>(out_op);
                        if (!sib_cop || sib_cop->_outputs.empty()) continue;
                        Var* cv = sib_cop->outputs().front();
                        if (cv && cv != dh->var && !cv->is_finished() && cv->holder
                                && cv->_outputs.empty() && !cv->capture_owners
                                && !cv->flag(VarFlags::_kept)) {
                            to_sync.push_back(cv->holder);
                        }
                    }
                }
                to_sync.push_back(dh);
                if (pending_scale) to_sync.push_back(pending_scale);
                sync(to_sync, false, false);
                }
            }
        }
    }
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dt_id < 0) return false;
    if ((PyFloat_Check(scale_obj) || (PyLong_Check(scale_obj) && !PyBool_Check(scale_obj)))) {
        double scale = PyFloat_AsDouble(scale_obj);
        if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        if (!compat_fast_detail::f64_fits_f32(scale)) return false;
        if (scale == 1.0) {
            compat_fast_detail::note_cuda_mutable_dst_written(dst);
            return true;
        }
        FastEagerCudaScope scope(dst.dev_id);
        compat_fast_detail::note_cuda_mutable_dst_written(dst);
        StepTraceDirectOpScope trace("cuda_fast_inplace_mul_scalar", dst.dev_id, dst.var->size);
        cuda_fast_inplace_mul_scalar(dst.ptr, dt_id, static_cast<float>(scale), dst.var->num);
        return true;
    }
    if (!is_plain_frontend_var(scale_obj) || has_blocking_torch_wrapper_state(scale_obj)) return false;
    auto* sh = GET_RAW_PTR(VarHolder, scale_obj);
    if (!compat_fast_detail::var_holder_is_detached_or_no_grad(sh)) return false;
    Var* sv = sh->var;
    const bool is_f32 = sv && sv->dtype() == ns_float32;
    const bool is_f64 = sv && sv->dtype() == ns_float64;
    if (!sv || sv->num != 1 || sv->shape.size() > dst.var->shape.size()
            || (!is_f32 && !is_f64)
            || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cuda)
        return false;
    if (!sv->is_finished()) {
        if (try_cuda_eager_eval_scalar_dag(sh)) {
            sv = sh->var;
        } else {
            sh->sync(false, false);
            sv = sh->var;
            if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        }
    }
    if (!sv->mem_ptr || !sv->is_finished() || !sv->allocator || !sv->allocator->is_cuda()
            || sv->flag(VarFlags::_execution_failed))
        return false;
    const int sdev = sv->device_id < 0 ? allocation_device(sv->allocator).index : sv->device_id;
    if (sdev != dst.dev_id) return false;
    if (dst.alloc == sv->allocator && dst.allocation == sv->allocation) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto s_addr = reinterpret_cast<uintptr_t>(sv->mem_ptr);
        if (!(dst_addr + static_cast<size_t>(dst.var->size) <= s_addr
                || s_addr + static_cast<size_t>(sv->size) <= dst_addr))
            return false;
    }
    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_mul_scalar", dst.dev_id, dst.var->size);
    if (is_f32) {
        cuda_fast_inplace_mul_scalar_ptr(
            dst.ptr, dt_id, static_cast<const float*>(sv->mem_ptr), dst.var->num);
    } else {
        cuda_fast_inplace_mul_scalar_ptr_f64(
            dst.ptr, dt_id, static_cast<const double*>(sv->mem_ptr), dst.var->num);
    }
    return true;
#else
    (void)dst_obj; (void)scale_obj;
    return false;
#endif
}

bool cuda_fast_inplace_div_scalar(PyObject* dst_obj, PyObject* divisor_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!(PyFloat_Check(divisor_obj) || (PyLong_Check(divisor_obj) && !PyBool_Check(divisor_obj))))
        return false;
    double divisor = PyFloat_AsDouble(divisor_obj);
    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
    if (!compat_fast_detail::f64_fits_f32(divisor)) return false;
    if (is_plain_frontend_var(dst_obj) && !has_blocking_torch_wrapper_state(dst_obj, true)) {
        auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
        if (dh && dh->var && !dh->var->is_finished() && !dh->var->share_src
                && dh->var->_outputs.empty() && dh->var->num > 0
                && !dh->var->flag(VarFlags::_kept) && !dh->var->flag(VarFlags::_execution_failed)
                && !keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && var_targets_cuda(dh->var)
                && compat_fast_detail::float_dtype_id(dh->var->dtype()) >= 0
                && compat_fast_detail::var_holder_is_detached_or_no_grad(dh)) {
            dh->sync(false, false);
        }
    }
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dt_id < 0) return false;
    if (divisor == 1.0) {
        compat_fast_detail::note_cuda_mutable_dst_written(dst);
        return true;
    }
    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_div_scalar", dst.dev_id, dst.var->size);
    cuda_fast_inplace_div_scalar(dst.ptr, dt_id, static_cast<float>(divisor), dst.var->num);
    return true;
#else
    (void)dst_obj; (void)divisor_obj;
    return false;
#endif
}

PyObject* cuda_fast_narrow(PyObject* self_obj, int64 dim, int64 start, int64 length) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(self_obj)
            || has_blocking_torch_wrapper_state(self_obj, true))
        return none();
    auto* self_holder = GET_RAW_PTR(VarHolder, self_obj);
    if (!var_holder_is_non_trainable_for_view(self_holder))
        return none();
    Var* src = self_holder->var;
    const int nd = src->shape.size();
    if (nd <= 0 || nd > 10 || !src->mem_ptr || !src->is_finished() || !src->allocator
            || !src->allocator->is_cuda() || !src->is_contiguous())
        return none();
    if (src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed)) return none();
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
        return none();
    if (dim < 0) dim += nd;
    if (dim != 0) return none();
    const int64 axis_len = src->shape[0];
    if (start < 0) start += axis_len;
    if (start < 0 || length <= 0 || start > axis_len || length > axis_len - start) return none();

    int64 row_elems = 1;
    for (int i = 1; i < nd; ++i) row_elems *= src->shape[i];
    if (row_elems <= 0) return none();
    const size_t elem_bytes = src->dsize();
    const size_t rel_bytes = static_cast<size_t>(start) * static_cast<size_t>(row_elems) * elem_bytes;
    NanoVector out_shape;
    out_shape.push_back(length);
    for (int i = 1; i < nd; ++i) out_shape.push_back(src->shape[i]);
    int64 stride_buf[10];
    int64 st = 1;
    for (int i = nd - 1; i >= 0; --i) {
        stride_buf[i] = st;
        st *= out_shape[i];
    }
    NanoVector out_strides;
    for (int i = 0; i < nd; ++i) out_strides.push_back(stride_buf[i]);

    VarPtr vp(out_shape, src->dtype());
    if (!materialize_shared_storage_alias(
            vp.ptr, src, static_cast<int64>(rel_bytes),
            /*share_version=*/true, /*inherit_placement=*/true))
        return none();
    PyTensorFrontendScope frontend_scope(self_obj, nullptr, 0, false);
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (autograd_policy.stop_outputs_when_inputs_stopped
            && (vp->dtype().is_float() || vp->dtype().is_complex())) {
        vp->flags.set(NodeFlags::_stop_grad, 0);
    } else {
        vp->set_stop_grad();
    }
    vp->finish_pending_liveness();

    PyTypeObject* wrap_type = Py_TYPE(self_obj);
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    PyObjHolder result(make_py_var_typed(wrap_type, std::move(vp), false));
    if (!result.obj) return nullptr;
    auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
    out_holder->attach_view(
        self_holder,
        VarViewStep(NanoVector(out_shape), NanoVector(out_strides),
                    start * row_elems, src->dtype()));
    return result.release();
#else
    (void)self_obj; (void)dim; (void)start; (void)length;
    return none();
#endif
}

namespace {
thread_local int64_t tl_nvtx_depth = 0;
#ifndef _WIN32
using NvtxPushFn = int (*)(const char*);
using NvtxPopFn = int (*)();
struct NvtxBindings {
    NvtxPushFn push = nullptr;
    NvtxPopFn pop = nullptr;
    NvtxBindings() {
        push = reinterpret_cast<NvtxPushFn>(dlsym(RTLD_DEFAULT, "nvtxRangePushA"));
        pop = reinterpret_cast<NvtxPopFn>(dlsym(RTLD_DEFAULT, "nvtxRangePop"));
    }
};
inline const NvtxBindings& get_nvtx_bindings() {
    static NvtxBindings bindings;
    return bindings;
}
#endif
} // namespace

int64 nvtx_range_push_fast(PyObject* msg_obj) {
    const char* msg = nullptr;
    PyObjHolder str_owned;
    if (PyUnicode_CheckExact(msg_obj)) {
        msg = PyUnicode_AsUTF8(msg_obj);
        if (!msg) return -1;
    } else {
        str_owned.assign(PyObject_Str(msg_obj));
        if (!str_owned.obj) return -1;
        msg = PyUnicode_AsUTF8(str_owned.obj);
        if (!msg) return -1;
    }
#ifndef _WIN32
    const auto& b = get_nvtx_bindings();
    if (b.push) b.push(msg);
#else
    (void)msg;
#endif
    return tl_nvtx_depth++;
}

int64 nvtx_range_pop_fast() {
    int64 depth = tl_nvtx_depth - 1;
    if (tl_nvtx_depth > 0) --tl_nvtx_depth;
#ifndef _WIN32
    const auto& b = get_nvtx_bindings();
    if (b.pop) b.pop();
#endif
    return depth;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {
Var* skip_pending_clones(Var* v) {
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    if (!has_op("clone")) return v;
    while (v && !v->is_finished()) {
        Op* op = v->input();
        if (!op || !op->is_op(clone_id) || op->_inputs.empty() || op_has_control_deps(op)) break;
        v = op->inputs().front();
    }
    return v;
}

bool unwrap_repeated_kv_heads(Var* tensor, VarPtr& out_src, int64& out_group) {
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    if (!has_op("reshape")) return false;
    tensor = skip_pending_clones(tensor);
    if (!tensor || tensor->is_finished()) return false;
    Op* r_op = tensor->input();
    if (!r_op || !r_op->is_op(reshape_id) || r_op->_inputs.empty() || op_has_control_deps(r_op)) return false;
    Var* expanded = skip_pending_clones(r_op->inputs().front());
    if (!expanded) return false;
    Op* e_op = expanded->is_finished() ? nullptr : expanded->input();
    if (e_op && e_op->is_op(op_ids::contiguous()) && !e_op->_inputs.empty() && !op_has_control_deps(e_op)) {
        expanded = skip_pending_clones(e_op->inputs().front());
        if (!expanded) return false;
        e_op = expanded->is_finished() ? nullptr : expanded->input();
    }
    if (expanded->is_finished()) {
        if (expanded->shape.size() != 5 || tensor->shape.size() != 4) return false;
        int64 b = expanded->shape[0], heads = expanded->shape[1], group = expanded->shape[2],
              length = expanded->shape[3], dim = expanded->shape[4];
        if (group <= 1 || tensor->shape[0] != b || tensor->shape[1] != heads * group
                || tensor->shape[2] != length || tensor->shape[3] != dim)
            return false;
        if (expanded->storage_strides.size() == 5 && expanded->storage_stride(2) == 0) {
            int64 s0 = expanded->storage_stride(0);
            int64 s1 = expanded->storage_stride(1);
            int64 s3 = expanded->storage_stride(3);
            int64 s4 = expanded->storage_stride(4);
            if (s0 >= 0 && s1 >= 0 && s3 >= 0 && s4 >= 0) {
                static auto make_sv = op_constructor<VarPtr, Var*, NanoVector, NanoVector, int64, int64>("strided_view");
                out_src = make_sv(expanded, {b, heads, length, dim}, {s0, s1, s3, s4}, 0, -1);
                out_group = group;
                return true;
            }
        }
        return false;
    }
    if (!e_op || !e_op->is_op(op_ids::broadcast_to()) || e_op->_inputs.empty() || op_has_control_deps(e_op)) return false;
    if (expanded->shape.size() != 5 || tensor->shape.size() != 4) return false;
    int64 b = expanded->shape[0], heads = expanded->shape[1], group = expanded->shape[2],
          length = expanded->shape[3], dim = expanded->shape[4];
    if (tensor->shape[0] != b || tensor->shape[1] != heads * group
            || tensor->shape[2] != length || tensor->shape[3] != dim)
        return false;
    Var* unsqueezed = skip_pending_clones(e_op->inputs().front());
    if (!unsqueezed || unsqueezed->shape.size() != 5
            || unsqueezed->shape[0] != b || unsqueezed->shape[1] != heads
            || unsqueezed->shape[2] != 1 || unsqueezed->shape[3] != length
            || unsqueezed->shape[4] != dim)
        return false;
    if (!unsqueezed->is_finished()) {
        Op* u_op = unsqueezed->input();
        if (u_op && u_op->is_op(op_ids::getitem()) && u_op->is_storage_view()
                && u_op->_inputs.size() == 1 && !op_has_control_deps(u_op)) {
            Var* src = skip_pending_clones(u_op->inputs().front());
            if (src && src->shape.size() == 4
                    && src->shape[0] == b && src->shape[1] == heads
                    && src->shape[2] == length && src->shape[3] == dim
                    && unsqueezed->storage_offset_bytes == src->storage_offset_bytes
                    && (b <= 1 || unsqueezed->storage_stride(0) == src->storage_stride(0))
                    && (heads <= 1 || unsqueezed->storage_stride(1) == src->storage_stride(1))
                    && (length <= 1 || unsqueezed->storage_stride(3) == src->storage_stride(2))
                    && (dim <= 1 || unsqueezed->storage_stride(4) == src->storage_stride(3))) {
                out_src = VarPtr(src);
                out_group = group;
                return true;
            }
        }
    }
    static auto make_reshape_sdpa = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    out_src = make_reshape_sdpa(unsqueezed, {b, heads, length, dim});
    out_group = group;
    return true;
}

inline bool sdpa_var_on_cuda(const Var* v) {
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Cuda;
    auto ambient = current_tensor_placement();
    if (ambient.explicit_backend)
        return ambient.device.backend == BackendId::Cuda;
    return runtime_use_cuda() != 0;
}
} // namespace
#endif

PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
    double dropout_p, bool is_causal, PyObject* scale_obj, bool enable_gqa,
    PyObject* default_impl) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!runtime_flag_no_grad() || dropout_p != 0.0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_var(q) || !is_var(k) || !is_var(v)
            || !has_op("sdpa_decode"))
        return none();
    static uint64_t sdpa_epoch = 0;
    static PyObject* sdpa_cached_impl = nullptr;
    static bool sdpa_sole_ok = false;
    uint64_t cur_epoch = kernel_registry_epoch();
    if (sdpa_epoch != cur_epoch || sdpa_cached_impl != default_impl) {
        sdpa_epoch = cur_epoch;
        sdpa_cached_impl = default_impl;
        sdpa_sole_ok = kernel_cuda_sole_candidate("nn.sdpa_decode", default_impl);
    }
    if (!sdpa_sole_ok) return none();
    Var* qv = GET_RAW_PTR(VarHolder, q)->var;
    Var* kv = GET_RAW_PTR(VarHolder, k)->var;
    Var* vv = GET_RAW_PTR(VarHolder, v)->var;
    if (qv->shape.size() != 4 || qv->shape[2] != 1
            || kv->shape.size() != 4 || vv->shape.size() != 4)
        return none();
    int64 B = qv->shape[0], Hq = qv->shape[1], D = qv->shape[3];
    int64 Hkv = kv->shape[1], S = kv->shape[2];
    if ((is_causal && S > 1) || B <= 0 || Hq <= 0 || Hkv <= 0 || S <= 0 || D <= 0 || D > 256)
        return none();
    if (kv->shape[0] != B || kv->shape[3] != D
            || vv->shape[0] != B || vv->shape[1] != Hkv
            || vv->shape[2] != S || vv->shape[3] != D)
        return none();
    NanoString dt = qv->dtype();
    if ((dt != ns_bfloat16 && dt != ns_float16 && dt != ns_float32)
            || kv->dtype() != dt || vv->dtype() != dt)
        return none();
    if (!sdpa_var_on_cuda(qv) || !sdpa_var_on_cuda(kv) || !sdpa_var_on_cuda(vv))
        return none();
    const int q_dev = qv->placement.explicit_backend ? qv->placement.device.index
        : (qv->device_id >= 0 ? qv->device_id : current_device());
    auto sdpa_dev_matches = [q_dev](const Var* u) -> bool {
        if (u->placement.explicit_backend) return u->placement.device.index == q_dev;
        return u->device_id < 0 || u->device_id == q_dev;
    };
    if (!sdpa_dev_matches(kv) || !sdpa_dev_matches(vv))
        return none();
    Var* mv = nullptr;
    if (attn_mask != Py_None) {
        if (!is_var(attn_mask)) return none();
        mv = GET_RAW_PTR(VarHolder, attn_mask)->var;
        NanoString mdt = mv->dtype();
        if (mdt != ns_bool && mdt != ns_float32 && mdt != ns_float16 && mdt != ns_bfloat16)
            return none();
        if (!sdpa_var_on_cuda(mv) || !sdpa_dev_matches(mv)) return none();
        int mnd = (int)mv->shape.size();
        if (mnd < 1 || mnd > 4) return none();
        int64 ms[4] = {1, 1, 1, 1};
        for (int i = 0; i < mnd; ++i) ms[4 - mnd + i] = mv->shape[i];
        if ((ms[0] != 1 && ms[0] != B) || (ms[1] != 1 && ms[1] != Hq)
                || ms[2] != 1 || (ms[3] != 1 && ms[3] != S))
            return none();
    }
    double eff_scale = 0.0;
    if (scale_obj != Py_None) {
        if (!(PyFloat_Check(scale_obj) || PyLong_Check(scale_obj))) return none();
        eff_scale = PyFloat_AsDouble(scale_obj);
        if (PyErr_Occurred() || eff_scale == 0.0) { PyErr_Clear(); return none(); }
    }
    TensorPlacement sdpa_place = qv->placement.explicit_backend
        ? qv->placement
        : TensorPlacement(Device{BackendId::Cuda, q_dev});
    TensorPlacementScope place_scope(sdpa_place);
    VarPtr unwrapped_k, unwrapped_v;
    if (Hkv != Hq) {
        if (!enable_gqa || (Hq % Hkv) != 0) return none();
    } else {
        int64 gk = 0, gv = 0;
        if (unwrap_repeated_kv_heads(kv, unwrapped_k, gk)
                && unwrap_repeated_kv_heads(vv, unwrapped_v, gv)
                && gk == gv && unwrapped_k->shape[1] > 0
                && (Hq % unwrapped_k->shape[1]) == 0) {
            kv = unwrapped_k.ptr;
            vv = unwrapped_v.ptr;
        }
    }
    static auto make_sdpa3 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("sdpa_decode");
    static auto make_sdpa4 = op_constructor<VarPtr, Var*, Var*, Var*, Var*, float64>("sdpa_decode");
    PyTensorFrontendScope scope(q, nullptr, 0, false);
    VarPtr out = mv ? make_sdpa4(qv, kv, vv, mv, eff_scale) : make_sdpa3(qv, kv, vv, eff_scale);
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)q; (void)k; (void)v; (void)attn_mask; (void)dropout_p;
    (void)is_causal; (void)scale_obj; (void)enable_gqa; (void)default_impl;
    return none();
#endif
}

PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                       PyObject* src_obj, double alpha) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire)
            || dim != 0
            || !is_var(x_obj) || !is_var(idx_obj) || !is_var(src_obj)
            || !fast_mean_nvrtc_available())
        Py_RETURN_NONE;
    VarHolder* xh = GET_RAW_PTR(VarHolder, x_obj);
    Var* x = xh->var;
    Var* idx = GET_RAW_PTR(VarHolder, idx_obj)->var;
    Var* src = GET_RAW_PTR(VarHolder, src_obj)->var;
    if (xh->view || xh->views || x->share_next || x->capture_owners || xh->get_requires_grad()
            || x->storage_offset_bytes != 0
            || x->flag(VarFlags::_kept) || x->flag(VarFlags::_execution_failed)
            || !x->_outputs.empty()
            || has_blocking_torch_wrapper_state(x_obj))
        Py_RETURN_NONE;
    if (x->dtype() != ns_float32 || src->dtype() != ns_float32
            || x->shape.size() != 2 || src->shape.size() != 2 || idx->shape.size() != 1)
        Py_RETURN_NONE;
    const NanoString idt = idx->dtype();
    if (idt != ns_int64 && idt != ns_int32) Py_RETURN_NONE;
    const int64 N = x->shape[0], C = x->shape[1], E = idx->shape[0];
    if (src->shape[0] != E || src->shape[1] != C) Py_RETURN_NONE;
    if (N <= 0 || C <= 0) Py_RETURN_NONE;
    const auto placement = x->placement;
    if (!placement.explicit_backend || placement.device.backend != BackendId::Cuda
            || placement.device.index != current_device()
            || placement.device.index < 0 || placement.device.index >= 64)
        Py_RETURN_NONE;
    const int dev_id = placement.device.index;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != placement) Py_RETURN_NONE;
    auto ready_cuda = [&](Var* v) -> Var* {
        Var* r = unwrap_ready_cuda_view(v);
        if (!r || r->flag(VarFlags::_kept) || r->flag(VarFlags::_execution_failed)
                || r->placement != placement || r->device_id != dev_id)
            return nullptr;
        return r;
    };
    if (E == 0) {
        if (idx->placement != placement || src->placement != placement) Py_RETURN_NONE;
        if ((idx->device_id >= 0 && idx->device_id != dev_id)
                || (src->device_id >= 0 && src->device_id != dev_id))
            Py_RETURN_NONE;
        if (!x->is_finished()) Py_RETURN_NONE;
        cuda_assert_primary_context(dev_id);
        xh->record_inplace_write();
        Py_INCREF(x_obj);
        return x_obj;
    }
    Var* idx_r = ready_cuda(idx);
    if (!idx_r) Py_RETURN_NONE;

    // Resolve src: either finished (E, C) or pending binary.multiply(val, scale_col).
    Var* val = nullptr;
    Var* scale = nullptr;
    if (Var* src_r = ready_cuda(src)) {
        val = src_r;
    } else if (!src->is_finished()) {
        static const auto clone_id = get_op_id("clone");
        static const auto reshape_id = get_op_id("reshape");
        Var* cur = src;
        if (cur->input() && cur->input()->is_op(clone_id)
                && cur->input()->_inputs.size() == 1 && !op_has_control_deps(cur->input()))
            cur = cur->input()->input(0);
        Op* mop = cur->is_finished() ? nullptr : cur->input();
        if (!mop || !mop->is_op(op_ids::binary()) || mop->ns != ns_multiply
                || mop->_inputs.size() != 2 || op_has_control_deps(mop))
            Py_RETURN_NONE;
        auto unwrap_scale = [&](Var* v) -> Var* {
            if (!v || v->dtype() != ns_float32
                    || v->shape.size() != 2 || v->shape[0] != E || v->shape[1] != C)
                return nullptr;
            // Peel at most 2 shape-preserving clone/reshape ops on (E, C).
            for (int hop = 0; hop < 2 && !v->is_finished(); ++hop) {
                Op* op = v->input();
                if (!op || op->_inputs.size() != 1 || op_has_control_deps(op)) return nullptr;
                if (op->is_op(op_ids::broadcast_to())) break;
                if (!op->is_op(clone_id) && !op->is_op(reshape_id)) return nullptr;
                Var* in0 = op->input(0);
                if (!in0 || in0->dtype() != ns_float32
                        || in0->shape.size() != 2 || in0->shape[0] != E || in0->shape[1] != C)
                    return nullptr;
                v = in0;
            }
            if (C == 1 && v->shape.size() == 2 && v->shape[0] == E && v->shape[1] == 1) {
                if (Var* r = ready_cuda(v)) return r;
            }
            if (v->is_finished()) return nullptr;
            Op* op = v->input();
            if (!op || !op->is_op(op_ids::broadcast_to())
                    || op->_inputs.size() != 1 || op_has_control_deps(op))
                return nullptr;
            auto* bop = static_cast<BroadcastToOp*>(op);
            // Require a row-scale broadcast: output axis 0 must not be broadcast
            // (when E > 1) and output axis 1 must be broadcast (when C > 1).
            if ((E > 1 && (bop->bcast_mask & 1u) != 0)
                    || (C > 1 && (bop->bcast_mask & 2u) == 0))
                return nullptr;
            Var* in_s = bop->input(0);
            if (!in_s || in_s->dtype() != ns_float32) return nullptr;
            const bool valid_row_shape =
                (in_s->shape.size() == 1 && in_s->shape[0] == E)
                || (in_s->shape.size() == 2 && in_s->shape[0] == E && in_s->shape[1] == 1);
            if (!valid_row_shape) return nullptr;
            return ready_cuda(in_s);
        };
        Var* l = mop->input(0);
        Var* r = mop->input(1);
        Var* sc = unwrap_scale(r);
        Var* vv = nullptr;
        if (sc) { vv = l; }
        else { sc = unwrap_scale(l); vv = r; }
        Var* vr = (sc && vv && vv->dtype() == ns_float32 && vv->shape.size() == 2
                && vv->shape[0] == E && vv->shape[1] == C) ? ready_cuda(vv) : nullptr;
        if (!vr) Py_RETURN_NONE;
        val = vr;
        scale = sc;
    } else {
        Py_RETURN_NONE;
    }

    // Check whether x is already finished or a pending zero-fill.
    bool x_pending_zero = false;
    if (x->is_finished() && !x->flag(VarFlags::_kept) && !x->flag(VarFlags::_execution_failed)
            && x->mem_ptr && x->allocator && x->allocator->is_cuda()
            && x->placement == placement && x->device_id == dev_id && x->is_contiguous()) {
        auto overlaps_x = [&](Var* other) -> bool {
            if (!other || !other->mem_ptr) return false;
            if (other == x || x->shares_allocation_with(other)) return true;
            if (other->allocator == x->allocator && other->allocation == x->allocation) return true;
            uintptr_t x_lo = reinterpret_cast<uintptr_t>(x->mem_ptr);
            uintptr_t x_hi = x_lo + static_cast<uintptr_t>(x->size);
            uintptr_t o_lo = reinterpret_cast<uintptr_t>(other->mem_ptr);
            uintptr_t o_hi = o_lo + static_cast<uintptr_t>(other->size);
            return x_lo < o_hi && o_lo < x_hi;
        };
        if (overlaps_x(val) || overlaps_x(scale) || overlaps_x(idx_r)) Py_RETURN_NONE;
        x_pending_zero = false;
    } else if (!x->is_finished()) {
        float cval = 1.0f;
        if (!extract_pending_host_f32(x, cval) || cval != 0.0f) Py_RETURN_NONE;
        x_pending_zero = true;
    } else {
        Py_RETURN_NONE;
    }

    VarPtr fresh_x;
    {
        TryExecutorEntryScope entry;
        if (!entry.owns) Py_RETURN_NONE;
        if (!x_pending_zero) {
            vector<Var*> targets{x};
            if (!saved_storage_readers(targets).empty()) Py_RETURN_NONE;
        }
        FastEagerCudaScope scope(dev_id, true);
        StepTraceDirectOpScope trace("cuda_fast_index_add", dev_id, x->size);
        float* dst_ptr = nullptr;
        if (x_pending_zero) {
            fresh_x = alloc_cuda_var(x->shape, ns_float32, dev_id, false);
            if (!fast_mean_nvrtc_memset_zero_async(
                    fresh_x->mem_ptr, static_cast<size_t>(fresh_x->num) * sizeof(float), dev_id)) {
                Py_RETURN_NONE;
            }
            dst_ptr = fresh_x->ptr<float>();
        } else {
            dst_ptr = x->ptr<float>();
        }
        const float alpha_f = static_cast<float>(alpha);
        const int has_scale = scale ? 1 : 0;
        const int has_alpha = (alpha_f != 1.0f) ? 1 : 0;
        const int idx_i32 = (idt == ns_int32) ? 1 : 0;
        bool ok = fast_mean_nvrtc_launch_index_add_dim0_f32(
            dst_ptr, idx_r->mem_ptr, val->ptr<float>(),
            scale ? scale->ptr<float>() : nullptr,
            E, N, C, alpha_f, has_scale, has_alpha, idx_i32, dev_id);
        if (!ok) Py_RETURN_NONE;
        if (fresh_x) fresh_x->finish_pending_liveness();
    }
    if (fresh_x) {
        VarHolder* tmp = new VarHolder(move(fresh_x));
        xh->assign(tmp);
        delete tmp;
    } else {
        xh->record_inplace_write();
    }
    Py_INCREF(x_obj);
    return x_obj;
#else
    (void)x_obj; (void)dim; (void)idx_obj; (void)src_obj; (void)alpha;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
                                        PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire)
            || !PyType_Check(tensor_type)
            || dev_id < 0 || dev_id >= 64 || dev_id != current_device())
        Py_RETURN_NONE;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Cuda || ambient.device.index != dev_id))
        Py_RETURN_NONE;
    struct PyBufferGuard {
        Py_buffer view{};
        bool active = false;
        ~PyBufferGuard() {
            if (active) PyBuffer_Release(&view);
        }
        void release() {
            if (active) {
                PyBuffer_Release(&view);
                active = false;
            }
        }
    } buf_guard;
    if (PyObject_GetBuffer(arr_obj, &buf_guard.view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    buf_guard.active = true;
    auto is_native_int64_format = [](const char* fmt) -> bool {
        if (!fmt || !fmt[0]) return false;
        const uint16_t probe = 1;
        const bool host_le = (*reinterpret_cast<const uint8_t*>(&probe) == 1);
        const char* p = fmt;
        if (*p == '@' || *p == '=') {
            ++p;
        } else if (*p == '<') {
            if (!host_le) return false;
            ++p;
        } else if (*p == '>' || *p == '!') {
            if (host_le) return false;
            ++p;
        }
        if (p[0] == 'q' && p[1] == '\0') return sizeof(long long) == 8;
        if (p[0] == 'l' && p[1] == '\0') return sizeof(long) == 8;
        return false;
    };
    if (buf_guard.view.ndim != 2 || !buf_guard.view.shape
            || buf_guard.view.shape[0] != 2 || buf_guard.view.itemsize != 8
            || !is_native_int64_format(buf_guard.view.format)) {
        Py_RETURN_NONE;
    }
    const int64 nnz = static_cast<int64>(buf_guard.view.shape[1]);
    constexpr uint64_t kMaxNnz = std::min<uint64_t>(
        static_cast<uint64_t>(std::numeric_limits<int64>::max()) / (2 * sizeof(int64)),
        static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / (2 * sizeof(int64)));
    if (nnz < 0 || static_cast<uint64_t>(nnz) > kMaxNnz) {
        Py_RETURN_NONE;
    }
    const size_t nbytes = static_cast<size_t>(2 * nnz) * sizeof(int64);
    if (buf_guard.view.len < 0 || static_cast<size_t>(buf_guard.view.len) != nbytes) {
        Py_RETURN_NONE;
    }
    PyObjHolder seq(PySequence_Fast(bounds_obj, "bounds"));
    if (!seq.obj) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    const Py_ssize_t n_bounds = PySequence_Fast_GET_SIZE(seq.obj);
    if (n_bounds < 2) {
        Py_RETURN_NONE;
    }
    const Py_ssize_t n_buckets = n_bounds - 1;
    std::vector<int64> bounds(static_cast<size_t>(n_bounds));
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    for (Py_ssize_t i = 0; i < n_bounds; ++i) {
        long long v = PyLong_AsLongLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        bounds[static_cast<size_t>(i)] = static_cast<int64>(v);
        if (v < 0 || v > nnz || (i > 0 && bounds[static_cast<size_t>(i)] < bounds[static_cast<size_t>(i - 1)])) {
            Py_RETURN_NONE;
        }
    }
    if (bounds[static_cast<size_t>(n_buckets)] != nnz) {
        Py_RETURN_NONE;
    }

    VarPtr packed;
    std::vector<VarPtr> r0s;
    std::vector<VarPtr> r1s;
    r0s.reserve(static_cast<size_t>(n_buckets));
    r1s.reserve(static_cast<size_t>(n_buckets));
    {
        TryExecutorEntryScope entry;
        if (!entry.owns) {
            Py_RETURN_NONE;
        }
        FastEagerCudaScope scope(dev_id, true);
        NanoVector pshape;
        pshape.push_back_check_overflow(2);
        pshape.push_back_check_overflow(nnz);
        packed = alloc_cuda_var(pshape, ns_int64, dev_id, false);
        Device dev{BackendId::Cuda, dev_id};
        if (nnz > 0) {
            StepTraceDirectOpScope trace(
                "cuda_upload_packed_slices", dev_id, static_cast<int64>(nbytes));
            // backend_copy(..., ordered=true) keeps pageable and <=64KB pinned
            // uploads async on the compute stream while synchronizing >64KB
            // pinned/registered host sources before returning, preventing
            // host buffer reuse/release races against in-flight H2D DMA.
            backend_copy(packed->mem_ptr, dev, buf_guard.view.buf, Device{}, nbytes, /*ordered=*/true);
        }
        auto make_slice = [&](int64 len, size_t byte_off) -> VarPtr {
            NanoVector sshape;
            sshape.push_back_check_overflow(len);
            VarPtr vp(sshape, ns_int64);
            vp->placement = TensorPlacement(dev);
            vp->device_id = dev_id;
            vp->set_flag(VarFlags::_stop_fuse, 1);
            vp->set_stop_grad();
            if (len > 0) {
                vp->share_with(packed.ptr, byte_off);
                vp->alloc(packed->allocator);
            } else {
                vp->alloc(packed->allocator);
            }
            vp->finish_pending_liveness();
            return vp;
        };
        for (Py_ssize_t bk = 0; bk < n_buckets; ++bk) {
            const int64 s = bounds[static_cast<size_t>(bk)];
            const int64 len = bounds[static_cast<size_t>(bk + 1)] - s;
            r0s.push_back(make_slice(len, static_cast<size_t>(s) * sizeof(int64)));
            r1s.push_back(make_slice(len, static_cast<size_t>(nnz + s) * sizeof(int64)));
        }
    }
    buf_guard.release();

    PyTypeObject* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    PyObjHolder packed_py(make_py_var_typed(ttype, move(packed), false));
    if (!packed_py.obj) return nullptr;
    PyObjHolder pairs_py(PyList_New(n_buckets));
    if (!pairs_py.obj) return nullptr;
    for (Py_ssize_t bk = 0; bk < n_buckets; ++bk) {
        PyObjHolder p0(make_py_var_typed(ttype, move(r0s[static_cast<size_t>(bk)]), false));
        PyObjHolder p1(make_py_var_typed(ttype, move(r1s[static_cast<size_t>(bk)]), false));
        if (!p0.obj || !p1.obj) return nullptr;
        PyObject* tup = PyTuple_New(2);
        if (!tup) return nullptr;
        PyTuple_SET_ITEM(tup, 0, p0.release());
        PyTuple_SET_ITEM(tup, 1, p1.release());
        PyList_SET_ITEM(pairs_py.obj, bk, tup);
    }
    PyObject* res = PyTuple_New(2);
    if (!res) return nullptr;
    PyTuple_SET_ITEM(res, 0, packed_py.release());
    PyTuple_SET_ITEM(res, 1, pairs_py.release());
    return res;
#else
    (void)arr_obj; (void)bounds_obj; (void)tensor_type; (void)dev_id;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_eager_scatter_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                     PyObject* src_obj, bool is_add) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    const BackendId accel_backend = accelerator_backend_id();
    if (amp_reg || keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_fast_eager_accel_backend(accel_backend))
        Py_RETURN_NONE;
    if (!is_plain_frontend_var(x_obj)) Py_RETURN_NONE;
    Var* idx = nullptr;
    Var* src = nullptr;
    int idx_dev = -1;
    int src_dev = -1;
    if (!can_eager_cuda_var(idx_obj, idx, idx_dev, false)
            || !can_eager_cuda_var(src_obj, src, src_dev, true)
            || idx_dev != src_dev || src_dev < 0 || src_dev >= 64)
        Py_RETURN_NONE;
#ifdef IS_ACL
    if (accel_backend == BackendId::Acl) {
        if (!ordinary_rocm_scatter(x_obj)) {
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_NONE;
        }
        if (!acl_eager_var_placement_ok(idx) || !acl_eager_var_placement_ok(src))
            Py_RETURN_NONE;
    } else
#endif
    if ((idx->placement.explicit_backend && idx->placement.device.backend != accel_backend)
            || (src->placement.explicit_backend && src->placement.device.backend != accel_backend))
        Py_RETURN_NONE;

    VarHolder* xh = GET_RAW_PTR(VarHolder, x_obj);
    Var* x = xh->var;
    if (!x || xh->view || xh->views || x->share_next || x->capture_owners
            || x->flag(VarFlags::_kept) || x->flag(VarFlags::_execution_failed)
            || PREDICT_BRANCH_NOT_TAKEN(
                x->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled())
            || !x->_outputs.empty())
        Py_RETURN_NONE;
    if (!runtime_flag_no_grad() && xh->get_requires_grad())
        Py_RETURN_NONE;
    if (has_blocking_torch_wrapper_state(x_obj)) Py_RETURN_NONE;

    const NanoString dt = x->dtype();
    if (dt != src->dtype()) Py_RETURN_NONE;
    int dtype_id = -1;
    if (dt == ns_float32) dtype_id = 0;
    else if (dt == ns_float16) dtype_id = 1;
    else if (dt == ns_bfloat16) dtype_id = 2;
    else if (dt == ns_int32) dtype_id = 3;
    else if (dt == ns_int64) dtype_id = 4;
    else if (dt == ns_bool) dtype_id = 5;
    if (dtype_id < 0 || (is_add && dtype_id > 3)) Py_RETURN_NONE;

    const NanoString idt = idx->dtype();
    if (idt != ns_int32 && idt != ns_int64) Py_RETURN_NONE;
    const int ndim = static_cast<int>(x->shape.size());
    if (ndim < 1 || static_cast<int>(idx->shape.size()) != ndim
            || idx->shape != src->shape || x->num <= 0)
        Py_RETURN_NONE;
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim || x->shape[dim] <= 0) Py_RETURN_NONE;
    for (int a = 0; a < ndim; ++a) {
        if (a != dim && idx->shape[a] != x->shape[a]) Py_RETURN_NONE;
    }

    if (accel_backend == BackendId::Acl && ndim > 8) Py_RETURN_NONE;
    if (x->placement.explicit_backend
            && (x->placement.device.backend != accel_backend
                || (x->placement.device.index >= 0 && x->placement.device.index != src_dev)))
        Py_RETURN_NONE;
    if (!x->placement.explicit_backend && !runtime_use_cuda())
        Py_RETURN_NONE;

    bool x_pending_zero = false;
    if (x->is_finished()) {
        if (!x->mem_ptr || !x->allocator || !x->allocator->is_cuda()
                || !x->is_contiguous() || x->storage_offset_bytes != 0)
            Py_RETURN_NONE;
#ifdef IS_ACL
        if (accel_backend == BackendId::Acl && !acl_eager_var_placement_ok(x))
            Py_RETURN_NONE;
#endif
        const int x_dev = x->device_id < 0
            ? allocation_device(x->allocator).index : x->device_id;
        if (x_dev != src_dev) Py_RETURN_NONE;
        if (x->mem_ptr == src->mem_ptr || x->mem_ptr == idx->mem_ptr
                || x->shares_allocation_with(src) || x->shares_allocation_with(idx))
            Py_RETURN_NONE;
    } else {
        if (x->device_id >= 0 && x->device_id != src_dev) Py_RETURN_NONE;
        float cval = 1.0f;
        if (!extract_pending_host_f32(x, cval) || cval != 0.0f) Py_RETURN_NONE;
        x_pending_zero = true;
    }

    VarPtr fresh_x;
    {
        FastEagerCudaScope scope(src_dev, true);
        if (!scope.try_entry.owns) {
            // Contended executor acquisition releases the GIL; decline the
            // eager shortcut conservatively instead of revalidating every check.
            Py_RETURN_NONE;
        }
        if (!x_pending_zero
                && (x->share_src
                    || live_foreign_allocations.load(std::memory_order_acquire) > 0)) {
            vector<Var*> targets{x};
            if (!saved_storage_readers(targets).empty()) Py_RETURN_NONE;
        }
        if (x_pending_zero) {
            fresh_x = alloc_cuda_var(x->shape, dt, src_dev, false);
            if (!x->placement.explicit_backend) fresh_x->placement = TensorPlacement{};
        }
        StepTraceDirectOpScope trace(
            is_add ? "cuda_fast_scatter_add" : "cuda_fast_scatter", src_dev, x->size);
#if defined(IS_CUDA) && !defined(IS_COREX)
        if (accel_backend == BackendId::Cuda) {
            int64_t outer = 1, inner = 1;
            for (int a = 0; a < ndim; ++a) {
                if (a < dim) outer *= x->shape[a];
                else if (a > dim) inner *= x->shape[a];
            }
            const void* base_ptr = x_pending_zero ? nullptr : x->mem_ptr;
            void* out_ptr = x_pending_zero ? fresh_x->mem_ptr : x->mem_ptr;
            cuda_fast_scatter(
                base_ptr, idx->mem_ptr, src->mem_ptr, out_ptr,
                x->size, outer, x->shape[dim], idx->shape[dim], inner,
                idt == ns_int64 ? 1 : 0, is_add ? 1 : 0, dtype_id, dim,
                device_index_fault());
        }
#elif defined(IS_ACL)
        if (accel_backend == BackendId::Acl) {
            Var* target_v = x_pending_zero ? fresh_x.ptr : x;
            if (!acl_eager_scatter_inplace(target_v, dim, idx, src, is_add, x_pending_zero))
                Py_RETURN_NONE;
        }
#endif
    }
    if (fresh_x) {
        VarHolder* tmp = new VarHolder(move(fresh_x));
        xh->assign(tmp);
        delete tmp;
    } else {
        xh->record_inplace_write();
    }
    Py_INCREF(x_obj);
    return x_obj;
#else
    (void)x_obj; (void)dim; (void)idx_obj; (void)src_obj; (void)is_add;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_gather_py(PyObject* x_obj, int64 dim, PyObject* idx_obj) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    Var* xv = nullptr;
    Var* iv = nullptr;
    int x_dev = -1, i_dev = -1;
    if (!can_eager_cuda_var(x_obj, xv, x_dev, true)
            || !can_eager_cuda_var(idx_obj, iv, i_dev, false)
            || x_dev != i_dev || x_dev < 0 || x_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(iv))
        Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend && !iv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8 || static_cast<int>(iv->shape.size()) != nd) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    for (int a = 0; a < nd; ++a) {
        if (a != d && iv->shape[a] > xv->shape[a]) Py_RETURN_NONE;
    }
    if (iv->dtype() != ns_int64 && iv->dtype() != ns_int32) Py_RETURN_NONE;
    VarPtr out;
    {
        FastEagerCudaScope scope(x_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(iv->shape, xv->dtype(), x_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_gather", x_dev, out->size);
        if (!acl_eager_gather(xv, static_cast<int>(d), iv, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)dim; (void)idx_obj;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_topk_py(PyObject* x_obj, int64 k, int64 dim, bool largest, bool sorted) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.topk", "acl", "jittor.backends.acl.kernels.tensor", "topk_acl",
            "topk_supported");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd || k <= 0 || k > xv->shape[d]) Py_RETURN_NONE;
    NanoVector out_shape;
    for (int i = 0; i < nd; ++i)
        out_shape.push_back(i == d ? k : xv->shape[i]);
    VarPtr out_v, out_i;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out_v = alloc_cuda_var(out_shape, xv->dtype(), dev_id, false);
        out_i = alloc_cuda_var(out_shape, ns_int64, dev_id, false);
        if (keep_implicit) {
            out_v->placement = TensorPlacement{};
            out_i->placement = TensorPlacement{};
        }
        StepTraceDirectOpScope trace("acl_eager_topk", dev_id, out_v->size);
        if (!acl_eager_topk(xv, static_cast<int64_t>(k), static_cast<int>(d),
                            largest, sorted, out_v.ptr, out_i.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    PyObjHolder v_py(wrap_like(x_obj, new VarHolder(std::move(out_v))));
    if (!v_py.obj) return nullptr;
    PyObjHolder i_py(wrap_like(x_obj, new VarHolder(std::move(out_i))));
    if (!i_py.obj) return nullptr;
    return PyTuple_Pack(2, v_py.obj, i_py.obj);
#else
    (void)x_obj; (void)k; (void)dim; (void)largest; (void)sorted;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_sort_py(PyObject* x_obj, int64 dim, bool descending, bool stable) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    VarPtr out_v, out_i;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out_v = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, false);
        out_i = alloc_cuda_var(xv->shape, ns_int64, dev_id, false);
        if (keep_implicit) {
            out_v->placement = TensorPlacement{};
            out_i->placement = TensorPlacement{};
        }
        StepTraceDirectOpScope trace("acl_eager_sort", dev_id, out_v->size);
        if (!acl_eager_sort(xv, static_cast<int>(d), descending, stable,
                            out_v.ptr, out_i.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    PyObjHolder v_py(wrap_like(x_obj, new VarHolder(std::move(out_v))));
    if (!v_py.obj) return nullptr;
    PyObjHolder i_py(wrap_like(x_obj, new VarHolder(std::move(out_i))));
    if (!i_py.obj) return nullptr;
    return PyTuple_Pack(2, v_py.obj, i_py.obj);
#else
    (void)x_obj; (void)dim; (void)descending; (void)stable;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_group_norm_py(PyObject* x_obj, int64 num_groups,
                                  PyObject* weight_obj, PyObject* bias_obj, double eps) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.group_norm", "acl", "jittor.backends.acl.kernels.normalization",
            "_group_norm_cuda_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    if (xv->shape.size() < 2 || xv->shape.size() > 8 || num_groups <= 0) Py_RETURN_NONE;
    const int64 C = xv->shape[1];
    if (C <= 0 || (C % num_groups) != 0) Py_RETURN_NONE;
    Var* wv = nullptr;
    if (weight_obj != Py_None) {
        if (PyFloat_CheckExact(weight_obj) || PyLong_CheckExact(weight_obj)) {
            double v = PyFloat_AsDouble(weight_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            if (v != 1.0) Py_RETURN_NONE;
        } else {
            int dev_w = -1;
            if (!can_eager_cuda_var(weight_obj, wv, dev_w, true) || dev_w != dev_id
                    || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != C
                    || !acl_eager_var_placement_ok(wv))
                Py_RETURN_NONE;
        }
    }
    Var* bv = nullptr;
    if (bias_obj != Py_None) {
        if (PyFloat_CheckExact(bias_obj) || PyLong_CheckExact(bias_obj)) {
            double v = PyFloat_AsDouble(bias_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            if (v != 0.0) Py_RETURN_NONE;
        } else {
            int dev_b = -1;
            if (!can_eager_cuda_var(bias_obj, bv, dev_b, true) || dev_b != dev_id
                    || bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != C
                    || !acl_eager_var_placement_ok(bv))
                Py_RETURN_NONE;
        }
    }
    const bool keep_implicit = !xv->placement.explicit_backend
        && (!wv || !wv->placement.explicit_backend)
        && (!bv || !bv->placement.explicit_backend);
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_group_norm", dev_id, out->size);
        if (!acl_eager_group_norm(xv, wv, bv, static_cast<int64_t>(num_groups), eps, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)num_groups; (void)weight_obj; (void)bias_obj; (void)eps;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_arg_reduce_py(PyObject* x_obj, int64 dim, bool keepdim, bool is_min) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.arg_reduce", "acl", "jittor.backends.acl.kernels.tensor", "arg_reduce_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    NanoVector out_shape;
    for (int i = 0; i < nd; ++i) {
        if (i == d) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(xv->shape[i]);
        }
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(out_shape, ns_int64, dev_id, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace(is_min ? "acl_eager_argmin" : "acl_eager_argmax",
                                     dev_id, out->size);
        if (!acl_eager_arg_reduce(xv, static_cast<int>(d), keepdim, is_min, out.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)dim; (void)keepdim; (void)is_min;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_sdpa_py(PyObject* q_obj, PyObject* k_obj, PyObject* v_obj,
                            double scale, bool is_causal) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.scaled_dot_product_attention", "acl",
            "jittor.backends.acl.kernels.ops.flashattention_op",
            "scaled_dot_product_attention_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* qv = nullptr;
    Var* kv = nullptr;
    Var* vv = nullptr;
    int q_dev = -1, k_dev = -1, v_dev = -1;
    if (!can_eager_cuda_var(q_obj, qv, q_dev, true)
            || !can_eager_cuda_var(k_obj, kv, k_dev, true)
            || !can_eager_cuda_var(v_obj, vv, v_dev, true)
            || q_dev != k_dev || q_dev != v_dev || q_dev < 0 || q_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(qv)
            || !acl_eager_var_placement_ok(kv)
            || !acl_eager_var_placement_ok(vv))
        Py_RETURN_NONE;
    const bool keep_implicit = !qv->placement.explicit_backend
        && !kv->placement.explicit_backend
        && !vv->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(q_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(qv->shape, qv->dtype(), q_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_sdpa", q_dev, out->size);
        if (!acl_eager_sdpa(qv, kv, vv, scale, is_causal, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(q_obj, new VarHolder(std::move(out)));
#else
    (void)q_obj; (void)k_obj; (void)v_obj; (void)scale; (void)is_causal;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_conv_transpose2d_py(
    PyObject* x_obj, PyObject* w_obj, PyObject* bias_obj,
    int64 sh, int64 sw, int64 ph, int64 pw, int64 oph, int64 opw,
    int64 dh, int64 dw, int64 groups, bool allow_hf32) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || amp_reg
            || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "conv_transpose2d", "acl",
            "jittor.backends.acl.kernels.neural", "conv_transpose2d_acl",
            "conv_transpose2d_supported");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole || !acl_dispatch_owners_unchanged()) Py_RETURN_NONE;
    if (!is_exact_canonical_frontend_var(x_obj) || !is_exact_canonical_frontend_var(w_obj))
        Py_RETURN_NONE;
    const bool has_bias = (bias_obj != nullptr && bias_obj != Py_None);
    if (has_bias && !is_exact_canonical_frontend_var(bias_obj))
        Py_RETURN_NONE;
    Var* xv = nullptr;
    Var* wv = nullptr;
    Var* bv = nullptr;
    int x_dev = -1, w_dev = -1, b_dev = -1;
    if (!can_eager_cuda_var(x_obj, xv, x_dev, true)
            || !can_eager_cuda_var(w_obj, wv, w_dev, true)
            || x_dev != w_dev || x_dev < 0 || x_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(wv))
        Py_RETURN_NONE;
    if (has_bias) {
        if (!can_eager_cuda_var(bias_obj, bv, b_dev, true)
                || b_dev != x_dev || !acl_eager_var_placement_ok(bv))
            Py_RETURN_NONE;
    }
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || (bv && bv->dtype() != dt)) Py_RETURN_NONE;
    if (dt != ns_float16 && dt != ns_float32
            && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
        Py_RETURN_NONE;
    if (dt == ns_float32 && !allow_hf32 && !acl_soc_supports_fp32_cube())
        Py_RETURN_NONE;
    const char* soc = acl_soc_name();
    if (!soc || (std::strncmp(soc, "Ascend910B", 10) != 0
            && std::strncmp(soc, "Ascend310P", 10) != 0))
        Py_RETURN_NONE;
    if (xv->shape.size() != 4 || wv->shape.size() != 4)
        Py_RETURN_NONE;
    const int64_t N = xv->shape[0], C = xv->shape[1], H = xv->shape[2], W = xv->shape[3];
    const int64_t wi = wv->shape[0], wo = wv->shape[1], kh = wv->shape[2], kw = wv->shape[3];
    int64_t oc = 0, oh = 0, ow = 0;
    if (!acl_conv_transpose2d_checked_geometry(
            N, C, H, W, wi, wo, kh, kw,
            sh, sw, ph, pw, oph, opw, dh, dw,
            groups, xv->dsize(), oc, oh, ow))
        Py_RETURN_NONE;
    if (bv && (bv->shape.size() != 1 || bv->shape[0] != oc)) Py_RETURN_NONE;

    NanoVector out_shape;
    out_shape.push_back_check_overflow(N);
    out_shape.push_back_check_overflow(oc);
    out_shape.push_back_check_overflow(oh);
    out_shape.push_back_check_overflow(ow);
    const bool keep_implicit = !xv->placement.explicit_backend
        && !wv->placement.explicit_backend
        && (!bv || !bv->placement.explicit_backend);
    VarPtr out;
    {
        FastEagerCudaScope scope(x_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(out_shape, xv->dtype(), x_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_conv_transpose2d", x_dev, out->size);
        if (!acl_eager_conv_transpose2d(
                xv, wv, bv, out.ptr,
                static_cast<int>(sh), static_cast<int>(sw),
                static_cast<int>(ph), static_cast<int>(pw),
                static_cast<int>(oph), static_cast<int>(opw),
                static_cast<int>(dh), static_cast<int>(dw),
                static_cast<int>(groups), allow_hf32))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)w_obj; (void)bias_obj;
    (void)sh; (void)sw; (void)ph; (void)pw; (void)oph; (void)opw;
    (void)dh; (void)dw; (void)groups; (void)allow_hf32;
    Py_RETURN_NONE;
#endif
}


PyObject* cuda_eager_clone(PyObject* x_obj, PyObject* result_type) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    const BackendId accel_backend = accelerator_backend_id();
    if (amp_reg || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_fast_eager_accel_backend(accel_backend)
            || !PyType_Check(result_type))
        Py_RETURN_NONE;
    PyObject** dict_ptr = _PyObject_GetDictPtr(x_obj);
    if (dict_ptr && *dict_ptr) {
        Py_ssize_t sz = PyDict_GET_SIZE(*dict_ptr);
        static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        if (sz > 1 || (sz == 1 && PyDict_GetItem(*dict_ptr, k_ext_mutable) == nullptr))
            Py_RETURN_NONE;
    }
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (xv->storage_offset_bytes != 0
            || xv->flag(VarFlags::_execution_failed)
            || xv->flag(VarFlags::_host_resident)
            || (!runtime_flag_no_grad() && GET_RAW_PTR(VarHolder, x_obj)->get_requires_grad()))
        Py_RETURN_NONE;
    if (xv->placement.explicit_backend && xv->placement.device.backend != accel_backend)
        Py_RETURN_NONE;
    VarPtr out;
    {
        Device dev{accel_backend, dev_id};
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, xv->shape.size() == 0);
        if (xv->size > 0) {
            StepTraceDirectOpScope trace("cuda_eager_clone", dev_id, xv->size);
            backend_copy_async(out->mem_ptr, dev, xv->mem_ptr, dev, xv->size,
                               backend_stream(dev, BackendStreamKind::Compute));
        }
    }
    return make_py_var_typed(reinterpret_cast<PyTypeObject*>(result_type), move(out), false);
#else
    (void)x_obj; (void)result_type;
    Py_RETURN_NONE;
#endif
}

// ============================================================================
// Direct METH_FASTCALL C++ NativeOperation.__call__ & torch.nn.functional ops
// ============================================================================
namespace {

inline bool is_plain_compat_var(PyObject* obj, PyObject* ttype, PyObject* ptype) {
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == reinterpret_cast<PyTypeObject*>(ttype)
        || (ptype && ptype != Py_None && tp == reinterpret_cast<PyTypeObject*>(ptype));
}

inline bool exact_int_arg(PyObject* obj, int64& out) {
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow) return false;
    out = static_cast<int64>(v);
    return true;
}

inline bool exact_double_arg(PyObject* obj, double& out) {
    if (PyFloat_CheckExact(obj)) {
        out = PyFloat_AS_DOUBLE(obj);
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        out = PyLong_AsDouble(obj);
        if (out == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return false; }
        return true;
    }
    return false;
}

// ---- NativeOperation.__call__ C++ fast dispatcher ----
PyObject* nop_fallback = nullptr;
PyObject* nop_tensor_type = nullptr;
PyObject* nop_param_type = nullptr;
PyObject* nop_cublas_matmul = nullptr;
PyObject* nop_cublas_bmm = nullptr;
PyObject* nop_native_ops = nullptr;
PyObject* nop_kind_key = nullptr;
PyObject* nop_opkey_key = nullptr;
PyObject* nop_fft_fast_key = nullptr;
PyObject* nop_kw_dim = nullptr;
PyObject* nop_kw_chunks = nullptr;
PyObject* nop_kw_split_size = nullptr;

inline void nop_replace_ref(PyObject*& slot, PyObject* val) {
    Py_XINCREF(val);
    Py_XDECREF(slot);
    slot = val;
}

// Kind codes assigned on NativeOperation instances in compat/torch/native_api.py:
//   1 = matmul, 2 = bmm, 3 = mul/multiply, 4 = sub/subtract,
//   5 = chunk, 6 = split, 7 = squeeze, 8 = unsqueeze,
//   9 = transpose, 10 = permute, 11 = reshape, 12 = gather,
//   100 + op_id = eager unary, 200 + op_id = eager binary

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline bool has_custom_op_dispatch_obj(PyObject* obj) {
    static PyObject* k_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_batched_slice = PyUnicode_InternFromString("_jt_batched_slice");
    PyObject** dp = _PyObject_GetDictPtr(obj);
    if (!dp || !*dp || PyDict_GET_SIZE(*dp) == 0) return false;
    return PyDict_GetItem(*dp, k_dispatch) != nullptr
        || PyDict_GetItem(*dp, k_batched_slice) != nullptr;
}

static inline bool native_op_delegate_matches(PyObject* key, PyObject* expected) {
    if (!expected || !nop_native_ops) return false;
    PyObject* table = nop_native_ops;
    if (PyDict_CheckExact(table)) {
        static PyObject* k_nto = PyUnicode_InternFromString("native_torch_operations");
        // nop_native_ops holds the live InstallContext.state dict so rebinding
        // delegates on an already-sealed namespace is observed immediately.
        PyObject* sub = PyDict_GetItem(table, k_nto);
        if (sub) table = sub;
    }
    if (PyDict_CheckExact(table))
        return PyDict_GetItem(table, key) == expected;
    if (Py_TYPE(table) == &PyDictProxy_Type) {
        PyObject* v = PyObject_GetItem(table, key);
        if (!v) {
            if (PyErr_ExceptionMatches(PyExc_KeyError)) PyErr_Clear();
            return false;
        }
        const bool ok = (v == expected);
        Py_DECREF(v);
        return ok;
    }
    return false;
}

// Pure C++ mirror of compat/torch/native_api.py::_ordinary_gather_context()
// plus advanced_indexing.py::gather._cuda_fast identity & solo-provider guards.
// Never holds borrowed Python references across reentrant Python callbacks:
// any cold-path refresh takes strong refs, runs the helper, and restarts
// verification from scratch with a bounded retry count.
static bool gather_fast_env_ready(bool& did_ensure) {
    did_ensure = false;
    static PyObject* k_mod_na = PyUnicode_InternFromString("jittor.compat.torch.native_api");
    static PyObject* k_mod_fe = PyUnicode_InternFromString("jittor.compat.torch.frontend");
    static PyObject* k_mod_ty = PyUnicode_InternFromString("jittor.compat.torch.types");
    static PyObject* k_mod_ai = PyUnicode_InternFromString("jittor.ops.advanced_indexing");
    static PyObject* k_tf = PyUnicode_InternFromString("tensor_frontend");
    static PyObject* k_gf = PyUnicode_InternFromString("_GATHER_FRONTEND");
    static PyObject* k_pr = PyUnicode_InternFromString("_placement_request");
    static PyObject* k_gp = PyUnicode_InternFromString("_GATHER_PLACEMENT");
    static PyObject* k_dd = PyUnicode_InternFromString("default_device");
    static PyObject* k_gdd = PyUnicode_InternFromString("_GATHER_DEFAULT_DEVICE");
    static PyObject* k_defdev = PyUnicode_InternFromString("_DEFAULT_DEVICE");
    static PyObject* k_adc = PyUnicode_InternFromString("_active_device_context");
    static PyObject* k_adc_fn = PyUnicode_InternFromString("active_device_context");
    static PyObject* k_ddc = PyUnicode_InternFromString("_DEFAULT_DEVICE_CONTEXT");
    static PyObject* k_stack = PyUnicode_InternFromString("stack");
    static PyObject* k_loaded = PyUnicode_InternFromString("_CUDA_INDEXING_LOADED");
    static PyObject* k_ensure = PyUnicode_InternFromString("_ensure_cuda_indexing");
    static PyObject* k_gather = PyUnicode_InternFromString("gather");
    static PyObject* k_cuda_fast = PyUnicode_InternFromString("_cuda_fast");
    static PyObject* k_gen = PyUnicode_InternFromString("generation");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");
    static PyObject* k_idim = PyUnicode_InternFromString("_indexing_dim");
    static PyObject* k_iidx = PyUnicode_InternFromString("_indexing_index");
    static PyObject* k_dt = PyUnicode_InternFromString("_jittor_dtype_name");
    static PyObject* k_cgc = PyUnicode_InternFromString("_CANONICAL_GATHER_CUDA");
    static PyObject* k_cgs = PyUnicode_InternFromString("_CANONICAL_GATHER_SUPPORTS");
    static PyObject* k_tg = PyUnicode_InternFromString("tensor.gather");

    bool refreshed_load = false;
    bool refreshed_gen = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        PyObject* mods = PyImport_GetModuleDict();
        if (!mods) return false;
        PyObject* m_na = PyDict_GetItem(mods, k_mod_na);
        PyObject* m_fe = PyDict_GetItem(mods, k_mod_fe);
        PyObject* m_ty = PyDict_GetItem(mods, k_mod_ty);
        PyObject* m_ai = PyDict_GetItem(mods, k_mod_ai);
        if (!m_na || !m_fe || !m_ty || !m_ai) return false;

        PyObject* d_na = PyModule_GetDict(m_na);
        PyObject* d_fe = PyModule_GetDict(m_fe);
        PyObject* d_ty = PyModule_GetDict(m_ty);
        PyObject* d_ai = PyModule_GetDict(m_ai);
        if (!d_na || !d_fe || !d_ty || !d_ai) return false;

        // 1. Verify _ordinary_gather_context() invariants
        PyObject* gf = PyDict_GetItem(d_na, k_gf);
        PyObject* gp = PyDict_GetItem(d_na, k_gp);
        PyObject* gdd = PyDict_GetItem(d_na, k_gdd);
        if (!gf || PyDict_GetItem(d_na, k_tf) != gf) return false;
        if (!gp || PyDict_GetItem(d_fe, k_pr) != gp) return false;
        if (!gdd || PyDict_GetItem(d_fe, k_dd) != gdd) return false;
        if (PyDict_GetItem(d_fe, k_defdev) != Py_None) return false;
        PyObject* fe_adc = PyDict_GetItem(d_fe, k_adc);
        PyObject* ty_adc = PyDict_GetItem(d_ty, k_adc_fn);
        if (fe_adc != Py_None && (!ty_adc || fe_adc != ty_adc)) return false;
        PyObject* ddc = PyDict_GetItem(d_ty, k_ddc);
        if (!ddc) return false;
        PyObject* stack = PyObject_GetAttr(ddc, k_stack);
        if (!stack) {
            if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                PyErr_Clear();
            } else {
                return false;
            }
        } else {
            bool non_empty = (stack != Py_None)
                && (!PyList_CheckExact(stack) || PyList_GET_SIZE(stack) != 0);
            Py_DECREF(stack);
            if (non_empty) return false;
        }

        // 2. Verify live native_torch_operations["gather"] is canonical advanced_indexing.gather
        PyObject* g_fn = PyDict_GetItem(d_ai, k_gather);
        if (!g_fn || !native_op_delegate_matches(k_gather, g_fn)) return false;

        // 3. Lazy-load CUDA indexing kernels once if not yet loaded, then restart fresh.
        if (PyDict_GetItem(d_ai, k_loaded) != Py_True) {
            if (refreshed_load) return false;
            PyObject* ensure_raw = PyDict_GetItem(d_ai, k_ensure);
            if (!ensure_raw) return false;
            Py_INCREF(ensure_raw);
            PyObjHolder ensure_hold(ensure_raw);
            refreshed_load = true;
            did_ensure = true;
            PyObject* r = PyObject_CallNoArgs(ensure_hold.obj);
            if (!r) return false;
            Py_DECREF(r);
            continue;
        }

        // 4. Verify gather._cuda_fast (12-tuple) and _GATHER_SOLO_STATE
        PyObject** g_dict_ptr = _PyObject_GetDictPtr(g_fn);
        PyObject* fast = (g_dict_ptr && *g_dict_ptr) ? PyDict_GetItem(*g_dict_ptr, k_cuda_fast) : nullptr;
        if (!fast || !PyTuple_CheckExact(fast) || PyTuple_GET_SIZE(fast) != 12) return false;
        PyObject* disp_mod = PyTuple_GET_ITEM(fast, 0);
        PyObject* solo_state = PyTuple_GET_ITEM(fast, 1);
        if (!PyModule_Check(disp_mod) || !PyList_CheckExact(solo_state) || PyList_GET_SIZE(solo_state) != 2)
            return false;
        PyObject* d_disp = PyModule_GetDict(disp_mod);
        if (!d_disp) return false;
        PyObject* gen_now = PyDict_GetItem(d_disp, k_gen);
        PyObject* gen_cached = PyList_GET_ITEM(solo_state, 0);
        if (!gen_now || !gen_cached || !PyLong_CheckExact(gen_now) || !PyLong_CheckExact(gen_cached))
            return false;
        const long long gen_now_v = PyLong_AsLongLong(gen_now);
        const long long gen_cached_v = PyLong_AsLongLong(gen_cached);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        if (gen_now_v != gen_cached_v) {
            if (refreshed_gen) return false;
            PyObject* obcp_raw = PyTuple_GET_ITEM(fast, 11);
            PyObject* cgc_raw = PyDict_GetItem(d_ai, k_cgc);
            PyObject* cgs_raw = PyDict_GetItem(d_ai, k_cgs);
            if (!obcp_raw || !cgc_raw || !cgs_raw) return false;
            Py_INCREF(obcp_raw);
            Py_INCREF(cgc_raw);
            Py_INCREF(cgs_raw);
            PyObjHolder obcp_hold(obcp_raw), cgc_hold(cgc_raw), cgs_hold(cgs_raw);
            refreshed_gen = true;
            did_ensure = true;
            PyObject* ob_args[3] = {k_tg, cgc_hold.obj, cgs_hold.obj};
            PyObject* ok_obj = PyObject_Vectorcall(obcp_hold.obj, ob_args, 3, nullptr);
            if (!ok_obj) {
                PyErr_Clear();
                return false;
            }
            const bool ok = (ok_obj == Py_True);
            Py_DECREF(ok_obj);
            if (!ok) return false;
            // Restart from scratch so all borrowed objects are re-fetched and revalidated.
            continue;
        }
        if (PyList_GET_ITEM(solo_state, 1) != Py_True) return false;
        PyObject* orig_try = PyTuple_GET_ITEM(fast, 2);
        if (PyDict_GetItem(d_ai, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_sel) != PyTuple_GET_ITEM(fast, 3)
                || PyDict_GetItem(d_disp, k_dc) != PyTuple_GET_ITEM(fast, 4)
                || PyDict_GetItem(d_ai, k_idim) != PyTuple_GET_ITEM(fast, 7)
                || PyDict_GetItem(d_ai, k_iidx) != PyTuple_GET_ITEM(fast, 8)
                || PyDict_GetItem(d_ai, k_dt) != PyTuple_GET_ITEM(fast, 9)
                || PyDict_GetItem(d_disp, k_cands) != PyTuple_GET_ITEM(fast, 5)) {
            return false;
        }
        PyObject* dc_fn = PyTuple_GET_ITEM(fast, 4);
        PyObject** dc_dict_ptr = _PyObject_GetDictPtr(dc_fn);
        if (!dc_dict_ptr || !*dc_dict_ptr
                || PyDict_GetItem(*dc_dict_ptr, k_bof) != PyTuple_GET_ITEM(fast, 6)) {
            return false;
        }
        return true;
    }
    return false;
}

static PyObject* fast_torch_gather_cuda(PyObject* x_obj, PyObject* dim_obj, PyObject* idx_obj) {
    if (!PyLong_CheckExact(dim_obj) || PyBool_Check(dim_obj)) return nullptr;
    if (!is_plain_compat_var(x_obj, nop_tensor_type, nop_param_type)
            || !is_plain_compat_var(idx_obj, nop_tensor_type, nop_param_type)
            || has_blocking_torch_wrapper_state(x_obj)
            || has_blocking_torch_wrapper_state(idx_obj)
            || has_custom_op_dispatch_obj(x_obj)
            || has_custom_op_dispatch_obj(idx_obj)) {
        return nullptr;
    }
    bool did_ensure = false;
    if (!gather_fast_env_ready(did_ensure)) return nullptr;
    if (did_ensure) {
        // Revalidate operands after reentrant cold-path import or refresh.
        if (!is_plain_compat_var(x_obj, nop_tensor_type, nop_param_type)
                || !is_plain_compat_var(idx_obj, nop_tensor_type, nop_param_type)
                || has_blocking_torch_wrapper_state(x_obj)
                || has_blocking_torch_wrapper_state(idx_obj)
                || has_custom_op_dispatch_obj(x_obj)
                || has_custom_op_dispatch_obj(idx_obj)) {
            return nullptr;
        }
    }
    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Gather);
    if (!entry.py_fn) return nullptr;
    GraphEntryScope graph_entry{true};
    Var* xv = GET_RAW_PTR(VarHolder, x_obj)->var;
    Var* iv = GET_RAW_PTR(VarHolder, idx_obj)->var;
    // Preserve pending log_softmax -> gather fusion when x is unfinished.
    if (!xv || !iv || xv->is_meta || iv->is_meta || !xv->is_finished()
            || !xv->placement.explicit_backend || xv->placement.device.backend != BackendId::Cuda
            || iv->placement != xv->placement || iv->device_id != xv->device_id) {
        return nullptr;
    }
    static PyObject* k_strict = PyLong_FromLong(16);  // FastGatherOp::strict_bounds
    static PyObject* k_shape3 = PyLong_FromLong(3);   // strict-gather fast path (direct + lazy fallback)
    PyObject* gargs[5] = {x_obj, idx_obj, dim_obj, k_strict, k_shape3};
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(nop_tensor_type));
    TensorPlacementScope place(xv->placement);
    return entry.py_fn(gargs, 5);
}

static bool sigmoid_python_bindings_canonical() {
    static PyObject* k_mod_jt = PyUnicode_InternFromString("jittor");
    static PyObject* k_mod_var = PyUnicode_InternFromString("jittor._core.var");
    static PyObject* k_mod_ai = PyUnicode_InternFromString("jittor.ops.advanced_indexing");
    static PyObject* k_mod_disp = PyUnicode_InternFromString("jittor._runtime.dispatch");
    static PyObject* k_mod_core = PyUnicode_InternFromString("jittor_core");
    static PyObject* k_ops = PyUnicode_InternFromString("ops");
    static PyObject* k_sigmoid = PyUnicode_InternFromString("sigmoid");
    static PyObject* k_try_priv = PyUnicode_InternFromString("_try_dispatch");
    static PyObject* k_native_sig = PyUnicode_InternFromString("_native_sigmoid");
    static PyObject* k_orig_try = PyUnicode_InternFromString("_ORIG_TRY_DISPATCH");
    static PyObject* k_orig_sel = PyUnicode_InternFromString("_ORIG_SELECT_KERNEL");
    static PyObject* k_orig_dc = PyUnicode_InternFromString("_ORIG_DISPATCH_CONTEXT");
    static PyObject* k_orig_cands = PyUnicode_InternFromString("_ORIG_CANDIDATES");
    static PyObject* k_orig_bof = PyUnicode_InternFromString("_ORIG_BACKEND_OF");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");

    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return false;
    PyObject* m_jt = PyDict_GetItem(mods, k_mod_jt);
    PyObject* m_var = PyDict_GetItem(mods, k_mod_var);
    PyObject* m_ai = PyDict_GetItem(mods, k_mod_ai);
    PyObject* m_disp = PyDict_GetItem(mods, k_mod_disp);
    PyObject* m_core = PyDict_GetItem(mods, k_mod_core);
    if (!m_jt || !m_var || !m_ai || !m_disp || !m_core) return false;

    PyObject* d_jt = PyModule_GetDict(m_jt);
    PyObject* d_var = PyModule_GetDict(m_var);
    PyObject* d_ai = PyModule_GetDict(m_ai);
    PyObject* d_disp = PyModule_GetDict(m_disp);
    PyObject* d_core = PyModule_GetDict(m_core);
    if (!d_jt || !d_var || !d_ai || !d_disp || !d_core) return false;

    // 1. Live delegate table matches canonical jittor._core.var.sigmoid
    PyObject* jt_sig = PyDict_GetItem(d_jt, k_sigmoid);
    PyObject* var_sig = PyDict_GetItem(d_var, k_sigmoid);
    if (!jt_sig || jt_sig != var_sig || !native_op_delegate_matches(k_sigmoid, jt_sig))
        return false;

    // 2. Live jittor._core.var._native_sigmoid matches immutable C++ jittor_core.ops.sigmoid
    PyObject* core_ops = PyDict_GetItem(d_core, k_ops);
    PyObject* d_ops = (core_ops && PyModule_Check(core_ops)) ? PyModule_GetDict(core_ops) : nullptr;
    PyObject* core_sig = d_ops ? PyDict_GetItem(d_ops, k_sigmoid) : nullptr;
    if (!core_sig || PyDict_GetItem(d_var, k_native_sig) != core_sig)
        return false;

    // 3. Live _try_dispatch & dispatch selector bindings match canonical originals
    PyObject* orig_try = PyDict_GetItem(d_ai, k_orig_try);
    PyObject* orig_sel = PyDict_GetItem(d_ai, k_orig_sel);
    PyObject* orig_dc = PyDict_GetItem(d_ai, k_orig_dc);
    PyObject* orig_cands = PyDict_GetItem(d_ai, k_orig_cands);
    PyObject* orig_bof = PyDict_GetItem(d_ai, k_orig_bof);
    if (!orig_try || !orig_sel || !orig_dc || !orig_cands || !orig_bof) return false;
    if (PyDict_GetItem(d_var, k_try_priv) != orig_try
            || PyDict_GetItem(d_disp, k_try) != orig_try
            || PyDict_GetItem(d_disp, k_sel) != orig_sel
            || PyDict_GetItem(d_disp, k_dc) != orig_dc
            || PyDict_GetItem(d_disp, k_cands) != orig_cands) {
        return false;
    }
    PyObject** dc_dict_ptr = _PyObject_GetDictPtr(orig_dc);
    if (!dc_dict_ptr || !*dc_dict_ptr || PyDict_GetItem(*dc_dict_ptr, k_bof) != orig_bof)
        return false;
    return true;
}

static PyObject* fast_torch_sigmoid_lazy_cuda(PyObject* x_obj) {
    if (has_blocking_torch_wrapper_state(x_obj) || has_custom_op_dispatch_obj(x_obj))
        return nullptr;
    if (!sigmoid_python_bindings_canonical()) return nullptr;
    bool queried = false;
    if (!sigmoid_cuda_override_clear(queried)) return nullptr;
    if (queried) {
        if (!is_plain_compat_var(x_obj, nop_tensor_type, nop_param_type)
                || has_blocking_torch_wrapper_state(x_obj)
                || has_custom_op_dispatch_obj(x_obj)
                || !sigmoid_python_bindings_canonical()) {
            return nullptr;
        }
    }
    GraphEntryScope entry{true};
    auto* xh = GET_RAW_PTR(VarHolder, x_obj);
    Var* xv = xh->var;
    if (!xv || xv->is_meta) return nullptr;
    const NanoString dt = xv->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || !xv->placement.explicit_backend
            || xv->placement.device.backend != BackendId::Cuda) {
        return nullptr;
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(nop_tensor_type));
    TensorPlacementScope place(xv->placement);
    static auto make_sig_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    return to_py_object<VarHolder*>(new VarHolder(make_sig_unary(xh->grad_input(), ns_sigmoid)));
}
#endif
PyObject* fast_native_op_call(PyObject* self, PyObject* const* args,
                              Py_ssize_t n, PyObject* kwnames) {
    try {
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    PyObject* kind_obj = (dict && nop_kind_key) ? PyDict_GetItem(dict, nop_kind_key) : nullptr;
    if (!torch_dispatch_mode_active && kind_obj && PyLong_CheckExact(kind_obj)) {
        const long kind = PyLong_AS_LONG(kind_obj);
        PyObject* res = nullptr;
            if (kind == 1 && n == 2 && !kwnames) {
                GraphEntryScope entry{true};
                res = fast_matmul_dispatch(args[0], args[1], false,
                    nop_tensor_type, nop_param_type, nop_autocast_order,
                    nop_thread_id, nop_cublas_matmul, nop_cublas_bmm);
            } else if (kind == 2 && n == 2 && !kwnames) {
                GraphEntryScope entry{true};
                res = fast_matmul_dispatch(args[0], args[1], true,
                    nop_tensor_type, nop_param_type, nop_autocast_order,
                    nop_thread_id, nop_cublas_matmul, nop_cublas_bmm);
            } else if (kind == 3 && n == 2 && !kwnames) {
                res = fast_binary_plain_op(args[0], args[1], 2,
                    nop_tensor_type, nop_param_type, nop_autocast_order, nop_thread_id);
            } else if (kind == 4 && n == 2 && !kwnames) {
                res = fast_binary_plain_op(args[0], args[1], 1,
                    nop_tensor_type, nop_param_type, nop_autocast_order, nop_thread_id);
            } else if (kind == 5 && n >= 1 && n <= 3) {
                PyObject* x_obj = args[0];
                bool has_chunks = (n >= 2);
                bool has_dim = (n >= 3);
                PyObject* chunks_obj = has_chunks ? args[1] : nullptr;
                PyObject* dim_obj = has_dim ? args[2] : nullptr;
                bool ok = true;
                if (kwnames) {
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == nop_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == nop_kw_chunks && !has_chunks) { has_chunks = true; chunks_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 chunks = 0, dim = 0;
                if (ok && chunks_obj && exact_int_arg(chunks_obj, chunks)
                        && (!dim_obj || exact_int_arg(dim_obj, dim))) {
                    GraphEntryScope entry{true};
                    res = fast_chunk_impl(x_obj, chunks, dim, nop_tensor_type, nop_param_type);
                }
            } else if (kind == 6 && n >= 1 && n <= 3) {
                PyObject* x_obj = args[0];
                bool has_sz = (n >= 2);
                bool has_dim = (n >= 3);
                PyObject* sz_obj = has_sz ? args[1] : nullptr;
                PyObject* dim_obj = has_dim ? args[2] : nullptr;
                bool ok = true;
                if (kwnames) {
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == nop_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == nop_kw_split_size && !has_sz) { has_sz = true; sz_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 dim = 0;
                if (ok && sz_obj && (!dim_obj || exact_int_arg(dim_obj, dim))) {
                    GraphEntryScope entry{true};
                    res = fast_split_impl(x_obj, sz_obj, dim, nop_tensor_type, nop_param_type);
                }
            } else if (kind == 7 && !kwnames && (n == 1 || n == 2)
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_squeeze_opt(args[0], n == 2 ? args[1] : Py_None);
            } else if (kind == 8 && !kwnames && n == 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                int64 d = 0;
                if (exact_int_arg(args[1], d)) {
                    GraphEntryScope entry{true};
                    res = fast_unsqueeze_int(args[0], d);
                }
            } else if (kind == 9 && !kwnames && n == 3
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                int64 d0 = 0, d1 = 0;
                if (exact_int_arg(args[1], d0) && exact_int_arg(args[2], d1)) {
                    GraphEntryScope entry{true};
                    res = fast_transpose_two_ints(args[0], d0, d1);
                }
            } else if (kind == 10 && !kwnames && n >= 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_permute_from_vec(args[0], args + 1, n - 1);
            } else if (kind == 11 && !kwnames && n >= 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_view_from_vec(args[0], args + 1, n - 1);
#if defined(IS_CUDA) && !defined(IS_COREX)
            } else if (kind == 12 && !kwnames && n == 3
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda) {
                res = fast_torch_gather_cuda(args[0], args[1], args[2]);
                if (PyErr_Occurred()) return nullptr;
            } else if ((kind == 13 || kind == 14) && n >= 1
                    && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda) {
                PyObject* fft_fn = nop_fft_fast_key ? PyDict_GetItem(dict, nop_fft_fast_key) : nullptr;
                if (fft_fn && fft_fn != Py_None) {
                    Py_INCREF(fft_fn);
                    PyObjHolder fft_fn_hold(fft_fn);
                    res = PyObject_Vectorcall(fft_fn_hold.obj, args, static_cast<size_t>(n), kwnames);
                    if (!res) return nullptr;
                    if (res == Py_None) {
                        Py_DECREF(res);
                        res = nullptr;
                    }
                }
#endif
            } else if (kind >= 100 && kind < 200 && !kwnames && n == 1
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && (accelerator_backend_id() == BackendId::Cuda
                        || (runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl))) {
                PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(kind - 100));
                if (!eager) return nullptr;
                if (eager != Py_None) return eager;
                Py_DECREF(eager);
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (kind == 100 + static_cast<long>(FastUnaryOp::Sigmoid)
                        && accelerator_backend_id() == BackendId::Cuda) {
                    res = fast_torch_sigmoid_lazy_cuda(args[0]);
                    if (PyErr_Occurred()) return nullptr;
                }
#endif
            } else if (kind >= 200 && kind < 300 && !kwnames && n == 2
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && is_plain_compat_var(args[1], nop_tensor_type, nop_param_type)
                    && (accelerator_backend_id() == BackendId::Cuda
                        || (runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl))) {
                PyObject* eager = cuda_eager_binary(args[0], args[1], static_cast<int>(kind - 200));
                if (!eager) return nullptr;
                if (eager != Py_None) return eager;
                Py_DECREF(eager);
            } else if (kind == 0 && !kwnames && (n == 1 || n == 2)
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && (n == 1 || is_plain_compat_var(args[1], nop_tensor_type, nop_param_type))) {
                PyObject* opkey = nop_opkey_key ? PyDict_GetItem(dict, nop_opkey_key) : nullptr;
                if (opkey && PyUnicode_CheckExact(opkey)) {
                    const char* kstr = PyUnicode_AsUTF8(opkey);
                    if (!kstr) return nullptr;
                    PyObject* eager = nullptr;
                    const char c0 = kstr[0];
                    if (n == 1) {
                        if (c0 == 'i') {
                            if (std::strcmp(kstr, "isnan") == 0) eager = cuda_eager_predicate(args[0], 0);
                            else if (std::strcmp(kstr, "isinf") == 0) eager = cuda_eager_predicate(args[0], 1);
                            else if (std::strcmp(kstr, "isfinite") == 0) eager = cuda_eager_predicate(args[0], 2);
                        } else if (c0 == 'b' && std::strcmp(kstr, "bitwise_not") == 0) {
                            eager = cuda_eager_bitwise(args[0], Py_None, 5);
                        } else if (c0 == 'l' && std::strcmp(kstr, "logical_not") == 0) {
                            eager = cuda_eager_bitwise(args[0], Py_None, 9);
                        }
                    } else {
                        if (c0 == 'b') {
                            if (std::strcmp(kstr, "bitwise_and") == 0) eager = cuda_eager_bitwise(args[0], args[1], 0);
                            else if (std::strcmp(kstr, "bitwise_or") == 0) eager = cuda_eager_bitwise(args[0], args[1], 1);
                            else if (std::strcmp(kstr, "bitwise_xor") == 0) eager = cuda_eager_bitwise(args[0], args[1], 2);
                        } else if (c0 == 'l') {
                            if (std::strcmp(kstr, "logical_and") == 0) eager = cuda_eager_bitwise(args[0], args[1], 6);
                            else if (std::strcmp(kstr, "logical_or") == 0) eager = cuda_eager_bitwise(args[0], args[1], 7);
                            else if (std::strcmp(kstr, "logical_xor") == 0) eager = cuda_eager_bitwise(args[0], args[1], 8);
                            else if (std::strcmp(kstr, "less") == 0) eager = cuda_eager_compare(args[0], args[1], 2);
                            else if (std::strcmp(kstr, "less_equal") == 0) eager = cuda_eager_compare(args[0], args[1], 3);
                        } else if (c0 == 'g') {
                            if (std::strcmp(kstr, "greater") == 0) eager = cuda_eager_compare(args[0], args[1], 4);
                            else if (std::strcmp(kstr, "greater_equal") == 0) eager = cuda_eager_compare(args[0], args[1], 5);
                        }
                    }
                    if (eager) {
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    } else if (PyErr_Occurred()) {
                        return nullptr;
                    }
                }
            }
        if (res || PyErr_Occurred()) return res;
    }

    Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
    PyObject* stack_buf[10];
    vector<PyObject*> heap_buf;
    PyObject** argv = stack_buf;
    if (total + 1 > 10) {
        heap_buf.resize(total + 1);
        argv = heap_buf.data();
    }
    argv[0] = self;
    for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
    return PyObject_Vectorcall(nop_fallback, argv, static_cast<size_t>(n + 1), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in NativeOperation call");
        return nullptr;
    }
}

// ---- Hot torch.nn.functional C++ METH_FASTCALL dispatchers ----
enum FuncOpKind {
    FOP_DROPOUT = 0,
    FOP_RELU = 1,
    FOP_SILU = 2,
    FOP_GELU = 3,
    FOP_SOFTMAX = 4,
    FOP_LOG_SOFTMAX = 5,
    FOP_RMS_NORM = 6,
    FOP_LAYER_NORM = 7,
    FOP_CONV2D = 8,
    FOP_CONV1D = 9,
    FOP_EMBEDDING = 10,
};

struct FuncKernelEpochCache {
    uint64_t epoch = 0;
    PyObject* extra = nullptr;
    bool ok = false;
    bool extra_flag = false;
};

static PyObject* fk_padding_idx = nullptr;
static PyObject* fk_max_norm = nullptr;
static PyObject* fk_norm_type = nullptr;
static PyObject* fk_scale_grad_by_freq = nullptr;
static PyObject* fk_sparse = nullptr;

inline bool parse_torch_fp_dtype(PyObject* dtype_obj, NanoString& out_dt) {
    static PyObject* cached_f32_obj = nullptr;
    static PyObject* cached_f16_obj = nullptr;
    static PyObject* cached_bf16_obj = nullptr;
    if (dtype_obj == cached_f32_obj && cached_f32_obj) { out_dt = ns_float32; return true; }
    if (dtype_obj == cached_f16_obj && cached_f16_obj) { out_dt = ns_float16; return true; }
    if (dtype_obj == cached_bf16_obj && cached_bf16_obj) { out_dt = ns_bfloat16; return true; }
    const char* name = nullptr;
    PyObjHolder s_hold;
    if (PyUnicode_CheckExact(dtype_obj)) {
        name = PyUnicode_AsUTF8(dtype_obj);
    } else {
        static PyObject* k_dtype_name = PyUnicode_InternFromString("name");
        PyObject* jt_dt = PyObject_GetAttr(dtype_obj, k_dtype_name);
        if (!jt_dt) {
            PyErr_Clear();
            return false;
        }
        s_hold.assign(jt_dt);
        if (PyUnicode_CheckExact(jt_dt))
            name = PyUnicode_AsUTF8(jt_dt);
    }
    if (!name) { PyErr_Clear(); return false; }
    if (std::strcmp(name, "float32") == 0) {
        out_dt = ns_float32;
        if (!cached_f32_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_f32_obj = dtype_obj;
        }
        return true;
    }
    if (std::strcmp(name, "float16") == 0) {
        out_dt = ns_float16;
        if (!cached_f16_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_f16_obj = dtype_obj;
        }
        return true;
    }
    if (std::strcmp(name, "bfloat16") == 0) {
        out_dt = ns_bfloat16;
        if (!cached_bf16_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_bf16_obj = dtype_obj;
        }
        return true;
    }
    return false;
}

static PyObject* fk_p = nullptr;
static PyObject* fk_is_train = nullptr;
static PyObject* fk_training = nullptr;
static PyObject* fk_inplace = nullptr;
static PyObject* fk_approximate = nullptr;
static PyObject* fk_dim = nullptr;
static PyObject* fk_dtype = nullptr;
static PyObject* fk_stacklevel = nullptr;
static PyObject* fk_weight = nullptr;
static PyObject* fk_bias = nullptr;
static PyObject* fk_eps = nullptr;
static PyObject* fk_stride = nullptr;
static PyObject* fk_padding = nullptr;
static PyObject* fk_dilation = nullptr;
static PyObject* fk_groups = nullptr;
static PyObject* fk_fuse_act = nullptr;

inline void ensure_func_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!fk_p)) {
        fk_p = PyUnicode_InternFromString("p");
        fk_is_train = PyUnicode_InternFromString("is_train");
        fk_training = PyUnicode_InternFromString("training");
        fk_inplace = PyUnicode_InternFromString("inplace");
        fk_approximate = PyUnicode_InternFromString("approximate");
        fk_dim = PyUnicode_InternFromString("dim");
        fk_dtype = PyUnicode_InternFromString("dtype");
        fk_stacklevel = PyUnicode_InternFromString("_stacklevel");
        fk_weight = PyUnicode_InternFromString("weight");
        fk_bias = PyUnicode_InternFromString("bias");
        fk_eps = PyUnicode_InternFromString("eps");
        fk_stride = PyUnicode_InternFromString("stride");
        fk_padding = PyUnicode_InternFromString("padding");
        fk_dilation = PyUnicode_InternFromString("dilation");
        fk_groups = PyUnicode_InternFromString("groups");
        fk_fuse_act = PyUnicode_InternFromString("_fuse_activation");
        fk_padding_idx = PyUnicode_InternFromString("padding_idx");
        fk_max_norm = PyUnicode_InternFromString("max_norm");
        fk_norm_type = PyUnicode_InternFromString("norm_type");
        fk_scale_grad_by_freq = PyUnicode_InternFromString("scale_grad_by_freq");
        fk_sparse = PyUnicode_InternFromString("sparse");
    }
}

inline bool has_activation_fusion_offer(PyObject* x, PyObject* residual_offers_dict) {
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->is_finished()) return false;
    PyObject** d = _PyObject_GetDictPtr(x);
    if (d && *d && PyDict_GET_SIZE(*d) > 0) {
        ensure_func_kw_interns();
        if (PyDict_GetItem(*d, fk_fuse_act) != nullptr) return true;
    }
    if (residual_offers_dict && PyDict_CheckExact(residual_offers_dict)
            && PyDict_GET_SIZE(residual_offers_dict) > 0) {
        Op* prod = xv->input();
        if (prod && ((prod->is_op(op_ids::binary()) && prod->ns == ns_add)
                     || prod->is_op(op_ids::transpose())))
            return true;
    }
    return false;
}

static std::map<int64, const string*> fast_sr_rms_sources;

inline bool parse_norm_1d_width(PyObject* shape_obj, int64& width) {
    if (exact_int_arg(shape_obj, width)) return width > 0;
    if (PyTuple_CheckExact(shape_obj) && PyTuple_GET_SIZE(shape_obj) == 1) {
        return exact_int_arg(PyTuple_GET_ITEM(shape_obj, 0), width) && width > 0;
    }
    if (PyList_CheckExact(shape_obj) && PyList_GET_SIZE(shape_obj) == 1) {
        return exact_int_arg(PyList_GET_ITEM(shape_obj, 0), width) && width > 0;
    }
    return false;
}

inline bool exact_int32_arg(PyObject* obj, int& out) {
    int64 v = 0;
    if (!exact_int_arg(obj, v)) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_int_pair(PyObject* obj, int& a, int& b) {
    int v = 0;
    if (exact_int32_arg(obj, v)) { a = b = v; return true; }
    if (PyTuple_CheckExact(obj) && PyTuple_GET_SIZE(obj) == 2) {
        int v0 = 0, v1 = 0;
        if (exact_int32_arg(PyTuple_GET_ITEM(obj, 0), v0)
                && exact_int32_arg(PyTuple_GET_ITEM(obj, 1), v1)) {
            a = v0; b = v1; return true;
        }
    } else if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) == 2) {
        int v0 = 0, v1 = 0;
        if (exact_int32_arg(PyList_GET_ITEM(obj, 0), v0)
                && exact_int32_arg(PyList_GET_ITEM(obj, 1), v1)) {
            a = v0; b = v1; return true;
        }
    }
    return false;
}

inline bool parse_int_single(PyObject* obj, int& a) {
    int v = 0;
    if (exact_int32_arg(obj, v)) { a = v; return true; }
    if (PyTuple_CheckExact(obj) && PyTuple_GET_SIZE(obj) == 1) {
        if (exact_int32_arg(PyTuple_GET_ITEM(obj, 0), v)) { a = v; return true; }
    } else if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) == 1) {
        if (exact_int32_arg(PyList_GET_ITEM(obj, 0), v)) { a = v; return true; }
    }
    return false;
}

template <int Kind>
PyObject* fast_functional_call(PyObject* state, PyObject* const* args,
                               Py_ssize_t n, PyObject* kwnames) {
    try {
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
    PyObject* ttype = PyTuple_GET_ITEM(state, 1);
    PyObject* ptype = PyTuple_GET_ITEM(state, 2);
    PyObject* ac = PyTuple_GET_ITEM(state, 3);
    uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
    PyObject* extra = PyTuple_GET_ITEM(state, 5);

    if (n >= 1 && is_plain_compat_var(args[0], ttype, ptype)
            && !has_blocking_torch_wrapper_state(args[0])) {
        {
            if (Kind == FOP_DROPOUT) {
                // Exact PyTorch signature: dropout(input, p=0.5, training=True, inplace=False)
                double p = 0.5;
                int training = 1;
                bool has_p = (n >= 2);
                bool has_training = (n >= 3);
                bool has_inplace = (n >= 4);
                bool ok = (n <= 4);
                if (ok && has_p) ok = exact_double_arg(args[1], p);
                if (ok && has_training) {
                    if (!PyBool_Check(args[2])) ok = false;
                    else training = (args[2] == Py_True) ? 1 : 0;
                }
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[3])) ok = false;
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_p && !has_p) {
                            has_p = true;
                            if (!exact_double_arg(v, p)) { ok = false; break; }
                        } else if (k == fk_training && !has_training) {
                            has_training = true;
                            if (!PyBool_Check(v)) { ok = false; break; }
                            training = (v == Py_True) ? 1 : 0;
                        } else if (k == fk_inplace && !has_inplace) {
                            has_inplace = true;
                            if (!PyBool_Check(v)) { ok = false; break; }
                        } else {
                            ok = false; break;
                        }
                    }
                }
                if (ok && p >= 0.0 && p <= 1.0 && (!training || p == 0.0)) {
                    Py_INCREF(args[0]);
                    return args[0];
                }
            } else if (Kind == FOP_RELU && !torch_dispatch_mode_active) {
                bool inplace = false;
                bool has_inplace = (n >= 2);
                // Leave unsupported dtypes to the functional error contract.
                const auto dtype = GET_RAW_PTR(VarHolder, args[0])->var->dtype();
                bool ok = n <= 2 && dtype != ns_bool && !dtype.is_complex();
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[1])) ok = false;
                    else inplace = (args[1] == Py_True);
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_inplace && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_inplace) {
                        if (!PyBool_Check(args[n])) ok = false;
                        else inplace = (args[n] == Py_True);
                    } else {
                        ok = false;
                    }
                }
#ifdef IS_ACL
                if (ok && !inplace && !amp_reg && runtime_flag_no_grad()
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], extra)) {
                    PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(FastUnaryOp::Relu));
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
#endif
                if (ok && !inplace && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], extra)
                        && !kernel_op_registered("nn.relu")) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    if ((runtime_flag_no_grad() || xv->is_stop_grad())
                            && xv->placement.explicit_backend
                            && (xv->placement.device.backend == BackendId::Cuda
                                || xv->placement.device.backend == BackendId::Cpu)) {
                        if (xv->placement.device.backend == BackendId::Cuda
                                && (xv->dtype() == ns_float32 || xv->dtype() == ns_float16
                                    || xv->dtype() == ns_bfloat16)) {
                            if (runtime_flag_no_grad() && !xv->is_finished()) {
                                PyObject* epilogue = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
                                    args[0], "relu", static_cast<int>(FastUnaryOp::Relu), ttype);
                                if (epilogue || PyErr_Occurred()) return epilogue;
                            }
                            PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(FastUnaryOp::Relu));
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                        GraphEntryScope entry{true};
                        static auto make_relu_u = op_constructor<VarPtr, Var*, NanoString>("unary");
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        return to_py_object<VarHolder*>(new VarHolder(make_relu_u(xh->grad_input(), ns_relu)));
                    }
                }
            } else if (Kind == FOP_SILU && !torch_dispatch_mode_active) {
                bool inplace = false;
                bool has_inplace = (n >= 2);
                bool ok = (n <= 2);
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[1])) ok = false;
                    else inplace = (args[1] == Py_True);
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_inplace && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_inplace) {
                        if (!PyBool_Check(args[n])) ok = false;
                        else inplace = (args[n] == Py_True);
                    } else {
                        ok = false;
                    }
                }
                PyObject* silu_offers = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                    ? PyTuple_GET_ITEM(extra, 0) : extra;
                PyObject* def_silu = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                    ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                static FuncKernelEpochCache silu_cache;
                const uint64_t cur_epoch = kernel_registry_epoch();
                if (silu_cache.epoch != cur_epoch || silu_cache.extra != def_silu) {
                    const bool ok_cand = kernel_cuda_has_no_candidates("nn.silu")
                        || (def_silu && def_silu != Py_None
                            && kernel_cuda_sole_candidate("nn.silu", def_silu));
                    silu_cache.ok = ok_cand;
                    silu_cache.extra = def_silu;
                    silu_cache.epoch = cur_epoch;
                }
                bool silu_override_ok = silu_cache.ok;
#ifdef IS_ACL
                if (ok && !inplace && !amp_reg && runtime_flag_no_grad()
                        && !graph_capture_active() && !state_capture_active()
                        && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], silu_offers)) {
                    static uint64_t acl_silu_epoch = 0;
                    static bool acl_silu_sole = false;
                    if (acl_silu_epoch != cur_epoch) {
                        acl_silu_sole = kernel_backend_sole_unconditional_named_candidate(
                            "nn.silu", "acl",
                            "jittor.backends.acl.kernels.neural", "_silu_acl");
                        acl_silu_epoch = cur_epoch;
                    }
                    if (acl_silu_sole && acl_dispatch_owners_unchanged()) {
                        PyObject* eager = cuda_eager_silu(args[0]);
                        if (!eager) return nullptr;
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    }
                }
#endif
                if (ok && !inplace && !amp_reg && !graph_capture_active()
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], silu_offers)
                        && silu_override_ok) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && xv->num > 0) {
                        if (!state_capture_active()) {
                            PyObject* eager = cuda_eager_silu(args[0]);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                        if ((!runtime_flag_no_grad() || !state_capture_active())
                                && has_op("fast_silu")) {
                            GraphEntryScope entry{true};
                            static auto make_fsilu = op_constructor<VarPtr, Var*>("fast_silu");
                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                            TensorPlacementScope place(xv->placement);
                            return to_py_object<VarHolder*>(new VarHolder(make_fsilu(xh->grad_input())));
                        }
                    }
                }
            } else if (Kind == FOP_GELU) {
                bool is_tanh = false;
                bool has_approx = (n >= 2);
                bool ok = (n <= 2);
                PyObject* approx_obj = has_approx ? args[1] : nullptr;
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_approx && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_approximate) {
                        approx_obj = args[n];
                    } else {
                        ok = false;
                    }
                }
                if (ok && approx_obj) {
                    if (PyUnicode_Check(approx_obj)) {
                        if (PyUnicode_CompareWithASCIIString(approx_obj, "none") == 0) is_tanh = false;
                        else if (PyUnicode_CompareWithASCIIString(approx_obj, "tanh") == 0) is_tanh = true;
                        else ok = false;
                    } else {
                        ok = false;
                    }
                }
                // `extra` is tuple(residual_offers_dict, default_gelu_train_impl_or_None, default_gelu_inf_impl_or_None)
                PyObject* res_offers = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                    ? PyTuple_GET_ITEM(extra, 0) : nullptr;
                PyObject* def_gelu_train = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                    ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                PyObject* def_gelu_inf = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 3)
                    ? PyTuple_GET_ITEM(extra, 2) : nullptr;
#ifdef IS_ACL
                if (ok && !amp_reg && runtime_flag_no_grad()
                        && !graph_capture_active() && !state_capture_active()
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], res_offers)) {
                    const int op_id = is_tanh ? static_cast<int>(FastUnaryOp::GeluTanh)
                                              : static_cast<int>(FastUnaryOp::Gelu);
                    PyObject* eager = cuda_eager_unary(args[0], op_id);
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
#endif
                if (ok && !amp_reg && !graph_capture_active()
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], res_offers)) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && xv->num > 0 && has_op("fast_unary_ext")
                            && kernel_cuda_has_no_candidates("nn.gelu")) {
                        // Respect any custom override on BOTH nn.gelu.training and nn.gelu.inference.
                        bool train_ok = kernel_cuda_has_no_candidates("nn.gelu.training")
                            || (def_gelu_train && def_gelu_train != Py_None
                                && kernel_cuda_sole_candidate("nn.gelu.training", def_gelu_train));
                        bool inf_override_ok = kernel_cuda_has_no_candidates("nn.gelu.inference")
                            || (def_gelu_inf && def_gelu_inf != Py_None
                                && kernel_cuda_sole_candidate("nn.gelu.inference", def_gelu_inf));
                        if (train_ok && inf_override_ok) {
                            if (is_tanh && runtime_flag_no_grad() && !xv->is_finished()) {
                                PyObject* epilogue = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
                                    args[0], "gelu_tanh", static_cast<int>(FastUnaryOp::GeluTanh), ttype);
                                if (epilogue || PyErr_Occurred()) return epilogue;
                            }
                            const int op_id = is_tanh ? static_cast<int>(FastUnaryOp::GeluTanh)
                                                      : static_cast<int>(FastUnaryOp::Gelu);
                            // Precompiled zero-JIT CUDA FastUnaryExtOp (exact FP32-opmath fwd & bwd!)
                            // Under no_grad, defer pending tensors (Linear -> GELU fusion). Under
                            // strict kernel math, gelu_inference_cuda -> _cuda_inference_gelu
                            // already launches cuda_fast_unary_16f eagerly for >=1M finished
                            // contiguous 16f inputs (both exact and tanh); dispatch it directly
                            // here to avoid Python dispatch overhead while keeping non-strict
                            // math on the lazy gelu_and_mul fusion path.
                            bool inf_gelu_ok = !runtime_flag_no_grad()
                                || (xv->is_finished() && xv->is_contiguous()
                                    && (dt == ns_float32 || xv->num < (int64(1) << 20)
                                        || runtime_flag_cuda_kernel_math() == "strict"));
                            if (inf_gelu_ok) {
                                if (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16) {
                                    PyObject* eager = cuda_eager_unary(args[0], op_id);
                                    if (!eager) return nullptr;
                                    if (eager != Py_None) return eager;
                                    Py_DECREF(eager);
                                }
                                GraphEntryScope entry{true};
                                static auto make_fue = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                TensorPlacementScope place(xv->placement);
                                return to_py_object<VarHolder*>(new VarHolder(make_fue(xh->grad_input(), op_id, 0.0, 0.0, 0)));
                            }
                        }
                    }
                }
            } else if (Kind == FOP_SOFTMAX || Kind == FOP_LOG_SOFTMAX) {
                bool has_dim = (n >= 2);
                bool has_stacklevel = (n >= 3);
                bool has_dtype = (n >= 4);
                PyObject* dim_obj = has_dim ? args[1] : nullptr;
                PyObject* dtype_obj = has_dtype ? args[3] : Py_None;
                bool ok = (n <= 4);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == fk_dtype && !has_dtype) { has_dtype = true; dtype_obj = v; }
                        else if (k == fk_stacklevel && !has_stacklevel) { has_stacklevel = true; }
                        else { ok = false; break; }
                    }
                }
                if (ok && !amp_reg
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    NanoString target_dt = dt;
                    bool dt_ok = true;
                    if (dtype_obj != Py_None) {
                        dt_ok = parse_torch_fp_dtype(dtype_obj, target_dt);
                    }
                    int nd = static_cast<int>(xv->shape.size());
                    int64 dim = -1;
                    bool dim_ok = false;
                    if (dt_ok) {
                        if (!dim_obj) {
                            if (Kind == FOP_SOFTMAX) {
                                dim = nd - 1;
                                dim_ok = (nd > 0);
                            } else {
                                dim = (nd == 0 || nd == 1 || nd == 3) ? 0 : 1;
                                dim_ok = (nd > 0);
                            }
                        } else if (dim_obj == Py_None) {
                            if (Kind == FOP_LOG_SOFTMAX) {
                                dim = (nd == 0 || nd == 1 || nd == 3) ? 0 : 1;
                                dim_ok = (nd > 0);
                            }
                        } else if (exact_int_arg(dim_obj, dim)) {
                            if (dim < 0) dim += nd;
                            dim_ok = (nd > 0 && dim >= 0 && dim < nd);
                        }
                    }
#ifdef IS_ACL
                    if (dt_ok && dim_ok && target_dt == dt
                            && runtime_flag_no_grad() && !save_mem && !profiler_enable
                            && !step_trace_active() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl
                            && (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && (dt != ns_bfloat16 || acl_soc_supports_bfloat16())) {
                        Var* av = nullptr;
                        int dev_id = -1;
                        if (can_eager_cuda_var(args[0], av, dev_id)
                                && (!av->placement.explicit_backend
                                    || av->placement.device.backend == BackendId::Acl)) {
                            VarPtr out;
                            bool launched = false;
                            {
                                FastEagerCudaScope scope(dev_id, true);
                                out = alloc_cuda_var(av->shape, dt, dev_id, false);
                                launched = acl_eager_softmax(
                                    av, static_cast<int>(dim), Kind == FOP_LOG_SOFTMAX, out.ptr);
                            }
                            if (launched) {
                                return wrap_like(args[0], new VarHolder(std::move(out)));
                            }
                        }
                    }
#endif
                    int64 sm_len = (dim_ok && nd > 0) ? xv->shape[nd - 1] : 0;
                    static const OpId sm_ternary_id = get_op_id("ternary");
                    bool sm_masked_gather = (Kind == FOP_SOFTMAX && nd == 4
                        && sm_len >= 16 && sm_len <= 2048 && target_dt == ns_float32
                        && target_dt == dt && !xv->is_finished()
                        && xv->input() && xv->input()->is_op(sm_ternary_id));
                    bool sm_short_attn = (Kind == FOP_SOFTMAX && runtime_flag_no_grad()
                        && !xv->is_finished() && (nd == 3 || nd == 4) && sm_len > 0
                        && ((nd == 4 && sm_len >= 16 && sm_len <= 64 && (xv->num / sm_len) >= 1024)
                            || sm_len >= 128));
                    static FuncKernelEpochCache sm_cache;
                    const uint64_t sm_epoch = kernel_registry_epoch();
                    if (sm_cache.epoch != sm_epoch || sm_cache.extra != extra) {
                        sm_cache.epoch = sm_epoch;
                        sm_cache.extra = extra;
                        sm_cache.ok = kernel_cuda_has_no_candidates("nn.softmax")
                            || (extra && extra != Py_None && kernel_cuda_sole_candidate("nn.softmax", extra));
                    }
                    bool sm_kernel_ok = sm_cache.ok;
                    if (dt_ok && dim_ok && dim == nd - 1 && xv->num > 0 && sm_len > 0
                            && Kind == FOP_SOFTMAX && sm_len <= 4096
                            && !sm_masked_gather && !sm_short_attn
                            && (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && (target_dt == ns_float32 || target_dt == ns_float16 || target_dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && has_op("fast_softmax")
                            && sm_kernel_ok) {
                        GraphEntryScope entry{true};
                        static auto make_fsm = op_constructor<VarPtr, Var*, int, bool>("fast_softmax");
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        Var* sm_in = xh->grad_input();
                        VarPtr casted;
                        if (target_dt != dt) {
                            static auto make_cast = op_constructor<VarPtr, Var*, NanoString>("unary");
                            casted = make_cast(sm_in, target_dt);
                            sm_in = casted.ptr;
                        }
                        return to_py_object<VarHolder*>(new VarHolder(
                            make_fsm(sm_in, static_cast<int>(dim), Kind == FOP_LOG_SOFTMAX)));
                    }
                }
            } else if (Kind == FOP_RMS_NORM) {
                // F.rms_norm(input, normalized_shape, weight=None, eps=None)
                PyObject* shape_obj = (n >= 2) ? args[1] : nullptr;
                bool has_weight = (n >= 3);
                bool has_eps = (n >= 4);
                PyObject* weight_obj = has_weight ? args[2] : Py_None;
                PyObject* eps_obj = has_eps ? args[3] : Py_None;
                bool ok = (n >= 2 && n <= 4);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_weight && !has_weight) { has_weight = true; weight_obj = v; }
                        else if (k == fk_eps && !has_eps) { has_eps = true; eps_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 width = 0;
                double eps = 1.1920929e-07;
                if (ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (eps_obj == Py_None || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
#ifdef IS_ACL
                    if (nd >= 1 && xv->shape[nd - 1] == width && weight_obj != Py_None
                            && runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl) {
                        Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                        if (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == width) {
                            PyObject* eager = cuda_eager_rms_norm(args[0], weight_obj, eps, false);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                    }
#endif
                    if (nd >= 1 && xv->shape[nd - 1] == width && runtime_flag_no_grad()
                            && var_targets_cuda(xv)) {
                        bool w_ok = (weight_obj == Py_None);
                        if (!w_ok) {
                            Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                            w_ok = (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == width);
                        }
                        PyObject* rms_sr_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                            ? PyTuple_GET_ITEM(extra, 0) : nullptr;
                        PyObject* rms_src_fn = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                            ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                        PyObject* rms_inf_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 3)
                            ? PyTuple_GET_ITEM(extra, 2) : nullptr;
                        PyObject* rms_wl_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 4)
                            ? PyTuple_GET_ITEM(extra, 3) : nullptr;
                        static FuncKernelEpochCache rms_cache;
                        static bool rms_wl_ok_cached = false;
                        static bool rms_sr_sole_cached = false;
                        const uint64_t rms_epoch = kernel_registry_epoch();
                        if (rms_cache.epoch != rms_epoch || rms_cache.extra != extra) {
                            rms_cache.epoch = rms_epoch;
                            rms_cache.extra = extra;
                            bool sr_def = kernel_cuda_has_no_candidates("nn.rms_norm.single_round.inference")
                                || (rms_sr_impl && rms_sr_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.single_round.inference", rms_sr_impl));
                            bool inf_def = kernel_cuda_has_no_candidates("nn.rms_norm.inference")
                                || (rms_inf_impl && rms_inf_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.inference", rms_inf_impl));
                            rms_wl_ok_cached = kernel_cuda_has_no_candidates("nn.rms_norm.weightless.inference")
                                || (rms_wl_impl && rms_wl_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.weightless.inference", rms_wl_impl));
                            rms_sr_sole_cached = rms_sr_impl && rms_sr_impl != Py_None
                                && kernel_cuda_sole_candidate("nn.rms_norm.single_round.inference", rms_sr_impl);
                            rms_cache.ok = sr_def && inf_def;
                        }
                        bool wl_default_ok = (weight_obj != Py_None) || rms_wl_ok_cached;
                        if (w_ok && rms_cache.ok && wl_default_ok) {
                            PyObject* eager = cuda_eager_rms_norm(args[0], weight_obj, eps, false);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                            // Pending or strided CUDA tensor under no_grad with weight
                            NanoString dt = xv->dtype();
                            if (weight_obj != Py_None && xv->num > 0
                                    && width <= 16384 && eps > 0.0
                                    && xv->placement.explicit_backend
                                    && xv->placement.device.backend == BackendId::Cuda) {
                                Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                                if (wv->placement == xv->placement
                                        && wv->device_id == xv->device_id) {
                                    bool sr_ok = rms_sr_sole_cached;
                                    if (dt == ns_float32 && has_op("fast_rms_norm")) {
                                        GraphEntryScope entry{true};
                                        static auto make_frms = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
                                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                        TensorPlacementScope place(xv->placement);
                                        return to_py_object<VarHolder*>(new VarHolder(make_frms(xv, wv, eps)));
                                    }
                                    if ((dt == ns_bfloat16 || dt == ns_float16)
                                            && (nd <= 3 || width > 256)
                                            && sr_ok) {
                                        // Leave short, unit-stride rows to nn.rms_norm.view.inference.
                                        // Its single-round kernel also handles packed projection offsets.
                                        const bool short_view = width <= 256 && width % 8 == 0
                                            && !xv->is_contiguous() && wv->is_contiguous()
                                            && xv->storage_strides.size() == xv->shape.size()
                                            && xv->storage_strides[nd - 1] == 1;
                                        if (!short_view && (!xv->is_contiguous() || !wv->is_contiguous())
                                                && has_op("fast_rms_norm")) {
                                            GraphEntryScope entry{true};
                                            static auto make_frms_sr = op_constructor<VarPtr, Var*, Var*, float64, bool>("fast_rms_norm");
                                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                            TensorPlacementScope place(xv->placement);
                                            return to_py_object<VarHolder*>(new VarHolder(make_frms_sr(xv, wv, eps, false)));
                                        }
                                        if (xv->is_contiguous() && wv->is_contiguous()
                                                && rms_src_fn && rms_src_fn != Py_None) {
                                            auto found = fast_sr_rms_sources.find(width);
                                            if (found == fast_sr_rms_sources.end()) {
                                                int64 threads = 32;
                                                while (threads < std::min<int64>(width, 1024)) threads *= 2;
                                                PyObjHolder src(PyObject_CallFunction(rms_src_fn, "LLLdO",
                                                    (long long)width, (long long)threads, (long long)(threads / 32),
                                                    eps, Py_False));
                                                if (!src.obj) { PyErr_Clear(); }
                                                else {
                                                    Py_ssize_t sz = 0;
                                                    const char* txt = PyUnicode_AsUTF8AndSize(src.obj, &sz);
                                                    if (txt) {
                                                        const auto& tok = code_source_token("", string(txt, sz));
                                                        found = fast_sr_rms_sources.emplace(width, &tok).first;
                                                    } else {
                                                        PyErr_Clear();
                                                    }
                                                }
                                            }
                                            if (found != fast_sr_rms_sources.end()) {
                                                GraphEntryScope entry{true};
                                                static auto make_pcode = op_constructor<VarPtr, NanoVector, NanoString,
                                                    vector<Var*>&&, const string*, DataMap&&, string&&>("code");
                                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                                TensorPlacementScope place(xv->placement);
                                                unique_ptr<VarHolder> out(new VarHolder(make_pcode(
                                                    xv->shape, dt, {xv, wv}, found->second,
                                                    DataMap{{"eps", eps}, {"_jt_rms_norm_rbw", 0.0}}, "")));
                                                out->stop_grad();
                                                return to_py_object<VarHolder*>(out.release());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_LAYER_NORM) {
                // F.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5)
                PyObject* shape_obj = (n >= 2) ? args[1] : nullptr;
                bool has_weight = (n >= 3);
                bool has_bias = (n >= 4);
                bool has_eps = (n >= 5);
                PyObject* weight_obj = has_weight ? args[2] : Py_None;
                PyObject* bias_obj = has_bias ? args[3] : Py_None;
                PyObject* eps_obj = has_eps ? args[4] : nullptr;
                bool ok = (n >= 2 && n <= 5);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_weight && !has_weight) { has_weight = true; weight_obj = v; }
                        else if (k == fk_bias && !has_bias) { has_bias = true; bias_obj = v; }
                        else if (k == fk_eps && !has_eps) { has_eps = true; eps_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 width = 0;
                double eps = 1e-5;
                static FuncKernelEpochCache ln_cache;
                const uint64_t ln_epoch = kernel_registry_epoch();
                if (ln_cache.epoch != ln_epoch || ln_cache.extra != extra) {
                    ln_cache.epoch = ln_epoch;
                    ln_cache.extra = extra;
                    ln_cache.ok = kernel_cuda_has_no_candidates("nn.layer_norm")
                        && (kernel_cuda_has_no_candidates("nn.layer_norm.inference")
                            || (extra && extra != Py_None
                                && kernel_cuda_sole_candidate("nn.layer_norm.inference", extra)));
                }
                bool ln_override_ok = ln_cache.ok;
#ifdef IS_ACL
                if (ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (!eps_obj || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && (bias_obj == Py_None || (is_plain_compat_var(bias_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(bias_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && runtime_flag_no_grad()
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
                    if (nd >= 1 && xv->shape[nd - 1] == width) {
                        PyObject* eager = cuda_eager_layer_norm(args[0], weight_obj, bias_obj, eps);
                        if (!eager) return nullptr;
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    }
                }
#endif
                if (ok && ln_override_ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (!eps_obj || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && (bias_obj == Py_None || (is_plain_compat_var(bias_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(bias_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && runtime_flag_no_grad()
                        && accelerator_backend_id() == BackendId::Cuda) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
                    if (nd >= 1 && xv->shape[nd - 1] == width && var_targets_cuda(xv)) {
                        bool wb_ok = true;
                        if (weight_obj != Py_None) {
                            Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                            if (wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != width
                                    || wv->placement != xv->placement || wv->device_id != xv->device_id)
                                wb_ok = false;
                        }
                        if (wb_ok && bias_obj != Py_None) {
                            Var* bv = GET_RAW_PTR(VarHolder, bias_obj)->var;
                            if (bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != width
                                    || bv->placement != xv->placement || bv->device_id != xv->device_id)
                                wb_ok = false;
                        }
                        if (wb_ok) {
                            PyObject* eager = cuda_eager_layer_norm(args[0], weight_obj, bias_obj, eps);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                            // Pending or strided CUDA tensor under no_grad -> precompiled FastLayerNormOp
                            NanoString dt = xv->dtype();
                            bool wb_place_ok = true;
                            if (weight_obj != Py_None) {
                                Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                                wb_place_ok = (wv->placement == xv->placement && wv->device_id == xv->device_id);
                            }
                            if (wb_place_ok && bias_obj != Py_None) {
                                Var* bv = GET_RAW_PTR(VarHolder, bias_obj)->var;
                                wb_place_ok = (bv->placement == xv->placement && bv->device_id == xv->device_id);
                            }
                            if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                                    && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                                    && wb_place_ok && xv->num > 0
                                    && has_op("fast_layer_norm")) {
                                GraphEntryScope entry{true};
                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                TensorPlacementScope place(xv->placement);
                                if (weight_obj == Py_None && bias_obj == Py_None) {
                                    static auto make_fln0 = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(make_fln0(xv, eps)));
                                } else if (weight_obj != Py_None && bias_obj == Py_None) {
                                    static auto make_fln1 = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(
                                        make_fln1(xv, GET_RAW_PTR(VarHolder, weight_obj)->var, eps)));
                                } else if (weight_obj != Py_None && bias_obj != Py_None) {
                                    static auto make_fln2 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(
                                        make_fln2(xv, GET_RAW_PTR(VarHolder, weight_obj)->var,
                                                  GET_RAW_PTR(VarHolder, bias_obj)->var, eps)));
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_CONV2D || Kind == FOP_CONV1D) {
                // F.conv2d / F.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
                PyObject* w_obj = (n >= 2) ? args[1] : nullptr;
                bool has_b = (n >= 3);
                bool has_stride = (n >= 4);
                bool has_pad = (n >= 5);
                bool has_dil = (n >= 6);
                bool has_grp = (n >= 7);
                PyObject* b_obj = has_b ? args[2] : Py_None;
                PyObject* stride_obj = has_stride ? args[3] : nullptr;
                PyObject* pad_obj = has_pad ? args[4] : nullptr;
                PyObject* dil_obj = has_dil ? args[5] : nullptr;
                PyObject* grp_obj = has_grp ? args[6] : nullptr;
                bool ok = (n >= 2 && n <= 7);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_bias && !has_b) { has_b = true; b_obj = v; }
                        else if (k == fk_stride && !has_stride) { has_stride = true; stride_obj = v; }
                        else if (k == fk_padding && !has_pad) { has_pad = true; pad_obj = v; }
                        else if (k == fk_dilation && !has_dil) { has_dil = true; dil_obj = v; }
                        else if (k == fk_groups && !has_grp) { has_grp = true; grp_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 groups = 1;
                if (ok && grp_obj && !exact_int_arg(grp_obj, groups)) ok = false;
                if (ok && groups == 1 && !amp_reg && !graph_capture_active() && keep_graph == 0
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && accelerator_backend_id() == BackendId::Cuda
                        && has_op("cudnn_conv")
                        && is_plain_compat_var(w_obj, ttype, ptype)
                        && !has_blocking_torch_wrapper_state(w_obj)
                        && (b_obj == Py_None || (is_plain_compat_var(b_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(b_obj)))
                        && extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2
                        && kernel_cuda_candidates_subset("conv2d",
                            PyTuple_GET_ITEM(extra, 0), PyTuple_GET_ITEM(extra, 1))
                        && (Kind == FOP_CONV2D
                            || kernel_cuda_has_no_candidates("conv1d_width")
                            || (PyTuple_GET_SIZE(extra) >= 3
                                && PyTuple_GET_ITEM(extra, 2) != Py_None
                                && kernel_cuda_sole_candidate("conv1d_width", PyTuple_GET_ITEM(extra, 2))))) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    auto* wh = GET_RAW_PTR(VarHolder, w_obj);
                    Var* xv = xh->var;
                    Var* wv = wh->var;
                    NanoString dt = xv->dtype();
                    const bool has_bias = (b_obj != Py_None);
                    VarHolder* bh = has_bias ? GET_RAW_PTR(VarHolder, b_obj) : nullptr;
                    Var* bv = bh ? bh->var : nullptr;
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && wv->dtype() == dt && (!has_bias || bv->dtype() == dt)
                            && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                            && xv->placement == wv->placement && xv->device_id == wv->device_id
                            && (!has_bias || (bv->placement == xv->placement && bv->device_id == xv->device_id))
                            && xv->is_contiguous() && wv->is_contiguous()
                            && (!has_bias || bv->is_contiguous())
                            && xv->num > 0 && wv->num > 0) {
                        static auto make_cudnn_conv_f = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                                       string, string, string>("cudnn_conv");
                        static auto make_bcast_f = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
                        static auto make_add_f = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
                        static auto make_reshape_f = op_constructor<VarPtr, Var*, NanoVector>("reshape");
                        if (Kind == FOP_CONV2D) {
                            int sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
                            bool p_ok = (!stride_obj || parse_int_pair(stride_obj, sh, sw))
                                && (!pad_obj || parse_int_pair(pad_obj, ph, pw))
                                && (!dil_obj || parse_int_pair(dil_obj, dh, dw));
                            if (p_ok && sh > 0 && sw > 0 && dh > 0 && dw > 0 && ph >= 0 && pw >= 0
                                    && xv->shape.size() == 4 && wv->shape.size() == 4
                                    && xv->shape[1] == wv->shape[1]
                                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))) {
                                int64 kh = wv->shape[2], kw = wv->shape[3];
                                int64 pad_h = xv->shape[2] + 2LL * ph;
                                int64 pad_w = xv->shape[3] + 2LL * pw;
                                int64 eff_kh = int64(dh) * (kh - 1) + 1;
                                int64 eff_kw = int64(dw) * (kw - 1) + 1;
                                int64 oh = (kh > 0 && pad_h >= eff_kh) ? ((pad_h - eff_kh) / sh + 1) : 0;
                                int64 ow = (kw > 0 && pad_w >= eff_kw) ? ((pad_w - eff_kw) / sw + 1) : 0;
                                bool is_1x1_n1 = (kh == 1 && kw == 1
                                    && sh == 1 && sw == 1 && ph == 0 && pw == 0
                                    && xv->shape[0] == 1 && oh * ow > 1);
                                bool is_pointwise_half = (dt != ns_float32
                                    && wv->shape[2] == 1 && wv->shape[3] == 1
                                    && sh == 1 && sw == 1 && ph == 0 && pw == 0);
                                // For small/medium NCHW dense conv2d (avoiding pointwise_pixel_cuda & large NHWC TensorCore epilogue fusion >512K elems)
                                if (oh > 0 && ow > 0 && !is_1x1_n1 && !is_pointwise_half
                                        && (dt == ns_float32 || !runtime_flag_no_grad()
                                            || xv->shape[0] * oh * ow * wv->shape[0] < (int64(1) << 19))) {
                                    GraphEntryScope entry{true};
                                    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                    TensorPlacementScope place(xv->placement);
                                    VarPtr y = make_cudnn_conv_f(xh->grad_input(), wh->grad_input(),
                                        sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
                                    if (has_bias) {
                                        NanoVector ysh = {xv->shape[0], wv->shape[0], oh, ow};
                                        VarPtr bb = make_bcast_f(bh->grad_input(), ysh, NanoVector{0, 2, 3});
                                        y = make_add_f(y.ptr, bb.ptr, ns_add);
                                    }
                                    return to_py_object<VarHolder*>(new VarHolder(move(y)));
                                }
                            }
                        } else {
                            // FOP_CONV1D: width geometry [N, C, 1, L] matching PyTorch & _conv1d_width
                            int s = 1, p = 0, d = 1;
                            bool p_ok = (!stride_obj || parse_int_single(stride_obj, s))
                                && (!pad_obj || parse_int_single(pad_obj, p))
                                && (!dil_obj || parse_int_single(dil_obj, d));
                            if (p_ok && s > 0 && d > 0 && p >= 0
                                    && xv->shape.size() == 3 && wv->shape.size() == 3
                                    && xv->shape[1] == wv->shape[1]
                                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))) {
                                int64 kl = wv->shape[2];
                                int64 pad_l = xv->shape[2] + 2LL * p;
                                int64 eff_kl = int64(d) * (kl - 1) + 1;
                                int64 ol = (kl > 0 && pad_l >= eff_kl) ? ((pad_l - eff_kl) / s + 1) : 0;
                                bool is_pw_half_1d = (dt != ns_float32 && wv->shape[2] == 1 && s == 1 && p == 0);
                                if (ol > 0 && !is_pw_half_1d
                                        && (dt == ns_float32 || !runtime_flag_no_grad()
                                            || xv->shape[0] * wv->shape[0] * ol < (int64(1) << 19))) {
                                    GraphEntryScope entry{true};
                                    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                    TensorPlacementScope place(xv->placement);
                                    NanoVector x4_sh = {xv->shape[0], xv->shape[1], 1, xv->shape[2]};
                                    NanoVector w4_sh = {wv->shape[0], wv->shape[1], 1, wv->shape[2]};
                                    VarPtr x4 = make_reshape_f(xh->grad_input(), x4_sh);
                                    VarPtr w4 = make_reshape_f(wh->grad_input(), w4_sh);
                                    VarPtr y4 = make_cudnn_conv_f(x4.ptr, w4.ptr,
                                        1, s, 0, p, 1, d, 1, "abcd", "oihw", "abcd");
                                    if (has_bias) {
                                        NanoVector y4_sh = {xv->shape[0], wv->shape[0], 1, ol};
                                        VarPtr bb = make_bcast_f(bh->grad_input(), y4_sh, NanoVector{0, 2, 3});
                                        y4 = make_add_f(y4.ptr, bb.ptr, ns_add);
                                    }
                                    NanoVector y3_sh = {xv->shape[0], wv->shape[0], ol};
                                    VarPtr y3 = make_reshape_f(y4.ptr, y3_sh);
                                    return to_py_object<VarHolder*>(new VarHolder(move(y3)));
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_EMBEDDING && !torch_dispatch_mode_active) {
                // The Python adapter translates active modes to ATen weight-first order.
                // F.embedding(input, weight, padding_idx=None, max_norm=None,
                //             norm_type=2.0, scale_grad_by_freq=False, sparse=False)
                PyObject* w_obj = (n >= 2) ? args[1] : nullptr;
                bool has_pad = (n >= 3), has_mn = (n >= 4), has_nt = (n >= 5);
                bool has_sg = (n >= 6), has_sp = (n >= 7);
                PyObject* pad_obj = has_pad ? args[2] : Py_None;
                PyObject* mn_obj = has_mn ? args[3] : Py_None;
                PyObject* sg_obj = has_sg ? args[5] : Py_False;
                PyObject* sp_obj = has_sp ? args[6] : Py_False;
                bool ok = (n >= 2 && n <= 7);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_padding_idx && !has_pad) { has_pad = true; pad_obj = v; }
                        else if (k == fk_max_norm && !has_mn) { has_mn = true; mn_obj = v; }
                        else if (k == fk_norm_type && !has_nt) { has_nt = true; }
                        else if (k == fk_scale_grad_by_freq && !has_sg) { has_sg = true; sg_obj = v; }
                        else if (k == fk_sparse && !has_sp) { has_sp = true; sp_obj = v; }
                        else { ok = false; break; }
                    }
                }
                static FuncKernelEpochCache emb_kcache;
                const uint64_t emb_epoch = kernel_registry_epoch();
                if (emb_kcache.epoch != emb_epoch) {
                    emb_kcache.epoch = emb_epoch;
                    emb_kcache.ok = kernel_cuda_has_no_candidates("nn.embedding");
                }
                if (ok && w_obj && pad_obj == Py_None && mn_obj == Py_None
                        && sg_obj == Py_False && sp_obj == Py_False
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && is_plain_compat_var(w_obj, ttype, ptype)
                        && !has_blocking_torch_wrapper_state(w_obj)
                        && emb_kcache.ok) {
                    auto* ih = GET_RAW_PTR(VarHolder, args[0]);
                    auto* wh = GET_RAW_PTR(VarHolder, w_obj);
                    Var* iv = ih->var;
                    Var* wv = wh->var;
                    const NanoString idt = iv->dtype();
                    const NanoString wdt = wv->dtype();
                    int dt_id = -1;
                    if (wdt == ns_float32) dt_id = 0;
                    else if (wdt == ns_float16) dt_id = 1;
                    else if (wdt == ns_bfloat16) dt_id = 2;
                    if (dt_id >= 0 && (idt == ns_int32 || idt == ns_int64)
                            && wv->shape.size() == 2 && wv->shape[0] > 0 && wv->shape[1] > 0
                            && iv->num > 0 && iv->shape.size() <= 9
                            && wv->placement.explicit_backend
                            && wv->placement.device.backend == BackendId::Cuda
                            && iv->placement == wv->placement && iv->device_id == wv->device_id
                            && accelerator_backend_id() == BackendId::Cuda) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                        Var* ev_i = nullptr;
                        Var* ev_w = nullptr;
                        int di = -1, dw = -1;
                        if (runtime_flag_no_grad()
                                && can_eager_cuda_var(args[0], ev_i, di, false)
                                && can_eager_cuda_var(w_obj, ev_w, dw, true)
                                && di == dw && di >= 0 && di < 64) {
                            NanoVector oshape = ev_i->shape;
                            oshape.push_back(ev_w->shape[1]);
                            VarPtr out;
                            {
                                FastEagerCudaScope scope(dw, true);
                                out = alloc_cuda_var(oshape, wdt, dw, false);
                                cuda_fast_embedding(
                                    ev_w->mem_ptr, ev_i->mem_ptr, out->mem_ptr, nullptr,
                                    ev_w->shape[0], ev_w->shape[1], ev_i->num,
                                    idt == ns_int64 ? 1 : 0,
                                    0, 0.0f, 2.0f, dt_id, device_index_fault());
                            }
                            return make_py_var_typed(
                                reinterpret_cast<PyTypeObject*>(ttype), std::move(out), false);
                        }
#endif
                        if (has_op("fast_embedding")) {
                            GraphEntryScope entry{true};
                            static auto make_femb = op_constructor<VarPtr, Var*, Var*, int64, bool, float, float>("fast_embedding");
                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                            TensorPlacementScope place(wv->placement);
                            return to_py_object<VarHolder*>(new VarHolder(
                                make_femb(wh->grad_input(), iv, -1, false, 0.0f, 2.0f)));
                        }
                    }
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in functional dispatch");
        return nullptr;
    }
}

} // namespace

void install_fast_native_ops(PyObject* native_op_cls, PyObject* tensor_type,
                             PyObject* param_type, PyObject* autocast_order,
                             PyObject* cublas_matmul_provider,
                             PyObject* cublas_bmm_provider,
                             PyObject* native_torch_ops) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(native_op_cls)) << "native_op_cls must be a type";
    if (!nop_kind_key) {
        nop_kind_key = PyUnicode_InternFromString("_fast_op_kind");
        nop_opkey_key = PyUnicode_InternFromString("_operation_key");
        nop_fft_fast_key = PyUnicode_InternFromString("_fast_fft_call");
        nop_kw_dim = PyUnicode_InternFromString("dim");
        nop_kw_chunks = PyUnicode_InternFromString("chunks");
        nop_kw_split_size = PyUnicode_InternFromString("split_size_or_sections");
    }
    nop_replace_ref(nop_tensor_type, tensor_type);
    nop_replace_ref(nop_param_type, param_type == Py_None ? nullptr : param_type);
    nop_replace_ref(nop_autocast_order, autocast_order);
    nop_replace_ref(nop_cublas_matmul, cublas_matmul_provider == Py_None ? nullptr : cublas_matmul_provider);
    nop_replace_ref(nop_cublas_bmm, cublas_bmm_provider == Py_None ? nullptr : cublas_bmm_provider);
    nop_replace_ref(nop_native_ops, (!native_torch_ops || native_torch_ops == Py_None) ? nullptr : native_torch_ops);
    nop_thread_id = PyThreadState_GetID(PyThreadState_Get());
    maybe_install_eager_mean();

    static PyMethodDef call_def = {
        "__call__",
        reinterpret_cast<PyCFunction>(fast_native_op_call),
        METH_FASTCALL | METH_KEYWORDS,
        "__call__($self, /, *args, **kwargs)\n--\n\nExecute native operation."
    };
    auto* cls = reinterpret_cast<PyTypeObject*>(native_op_cls);
    PyObject* existing = cls->tp_dict ? PyDict_GetItemString(cls->tp_dict, "__call__") : nullptr;
    if (existing && !(Py_TYPE(existing) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &call_def)) {
        nop_replace_ref(nop_fallback, existing);
        PyObjHolder descr(PyDescr_NewMethod(cls, &call_def));
        if (!descr.obj || PyObject_SetAttrString(native_op_cls, "__call__", descr.obj) < 0)
            return;
    }
#else
    (void)native_op_cls; (void)tensor_type; (void)param_type;
    (void)autocast_order; (void)cublas_matmul_provider; (void)cublas_bmm_provider;
    (void)native_torch_ops;
#endif
}

PyObject* make_fast_functional_dispatch(PyObject* name_obj, PyObject* fallback,
                                        PyObject* tensor_type, PyObject* param_type,
                                        PyObject* autocast_order, PyObject* extra) {
    if (!PyUnicode_Check(name_obj)) {
        PyErr_SetString(PyExc_TypeError, "name must be a str");
        return nullptr;
    }
    const char* name = PyUnicode_AsUTF8(name_obj);
    if (!name) return nullptr;

    static PyMethodDef defs[11] = {
        {"dropout",     reinterpret_cast<PyCFunction>(fast_functional_call<FOP_DROPOUT>),     METH_FASTCALL | METH_KEYWORDS,
         "dropout($self, /, input, p=0.5, training=True, inplace=False)\n--\n\nRandomly zeroes some elements of the input tensor during training."},
        {"relu",        reinterpret_cast<PyCFunction>(fast_functional_call<FOP_RELU>),        METH_FASTCALL | METH_KEYWORDS,
         "relu($self, /, input, inplace=False)\n--\n\nApplies the rectified linear unit function element-wise."},
        {"silu",        reinterpret_cast<PyCFunction>(fast_functional_call<FOP_SILU>),        METH_FASTCALL | METH_KEYWORDS,
         "silu($self, /, x, inplace=False)\n--\n\nApplies the Sigmoid Linear Unit (SiLU) function element-wise."},
        {"gelu",        reinterpret_cast<PyCFunction>(fast_functional_call<FOP_GELU>),        METH_FASTCALL | METH_KEYWORDS,
         "gelu($self, /, x, approximate='none')\n--\n\nApplies the Gaussian Error Linear Units function."},
        {"softmax",     reinterpret_cast<PyCFunction>(fast_functional_call<FOP_SOFTMAX>),     METH_FASTCALL | METH_KEYWORDS,
         "softmax($self, /, input, dim=-1, _stacklevel=3, dtype=None)\n--\n\nApplies a softmax function."},
        {"log_softmax", reinterpret_cast<PyCFunction>(fast_functional_call<FOP_LOG_SOFTMAX>), METH_FASTCALL | METH_KEYWORDS,
         "log_softmax($self, /, input, dim=None, _stacklevel=3, dtype=None)\n--\n\nApplies a softmax followed by a logarithm."},
        {"rms_norm",    reinterpret_cast<PyCFunction>(fast_functional_call<FOP_RMS_NORM>),    METH_FASTCALL | METH_KEYWORDS,
         "rms_norm($self, /, input, normalized_shape, weight=None, eps=None)\n--\n\nApplies Root Mean Square Layer Normalization."},
        {"layer_norm",  reinterpret_cast<PyCFunction>(fast_functional_call<FOP_LAYER_NORM>),  METH_FASTCALL | METH_KEYWORDS,
         "layer_norm($self, /, x, normalized_shape, weight=1, bias=0, eps=1e-05, elementwise_affine=True)\n--\n\nApplies Layer Normalization."},
        {"conv2d",      reinterpret_cast<PyCFunction>(fast_functional_call<FOP_CONV2D>),      METH_FASTCALL | METH_KEYWORDS,
         "conv2d($self, /, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)\n--\n\nApplies a 2D convolution."},
        {"conv1d",      reinterpret_cast<PyCFunction>(fast_functional_call<FOP_CONV1D>),      METH_FASTCALL | METH_KEYWORDS,
         "conv1d($self, /, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)\n--\n\nApplies a 1D convolution."},
        {"embedding",   reinterpret_cast<PyCFunction>(fast_functional_call<FOP_EMBEDDING>),   METH_FASTCALL | METH_KEYWORDS,
         "embedding($self, /, input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)\n--\n\nA simple lookup table that looks up embeddings in a fixed dictionary and size."},
    };
    int idx = -1;
    if (strcmp(name, "dropout") == 0) idx = FOP_DROPOUT;
    else if (strcmp(name, "relu") == 0) idx = FOP_RELU;
    else if (strcmp(name, "silu") == 0) idx = FOP_SILU;
    else if (strcmp(name, "gelu") == 0) idx = FOP_GELU;
    else if (strcmp(name, "softmax") == 0) idx = FOP_SOFTMAX;
    else if (strcmp(name, "log_softmax") == 0) idx = FOP_LOG_SOFTMAX;
    else if (strcmp(name, "rms_norm") == 0) idx = FOP_RMS_NORM;
    else if (strcmp(name, "layer_norm") == 0) idx = FOP_LAYER_NORM;
    else if (strcmp(name, "conv2d") == 0) idx = FOP_CONV2D;
    else if (strcmp(name, "conv1d") == 0) idx = FOP_CONV1D;
    else if (strcmp(name, "embedding") == 0) idx = FOP_EMBEDDING;
    if (idx < 0) {
        Py_INCREF(fallback);
        return fallback;
    }

    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder state(PyTuple_Pack(6, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj,
        extra ? extra : Py_None));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) { PyErr_Clear(); owner = Py_None; Py_INCREF(owner); }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&defs[idx], state.obj, owner_hold.obj);
}

namespace compat_fast_detail {
bool is_exact_canonical_frontend_var(PyObject* obj) {
    if (!obj) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    const bool canonical = (tp == &PyjtVarHolder.ht_type)
        || (eager_tensor_type && tp == reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        || (eager_param_type && tp == reinterpret_cast<PyTypeObject*>(eager_param_type));
    if (!canonical) return false;
    return GET_INITED_FLAG(VarHolder, 1, obj) != 0;
}
} // namespace compat_fast_detail
#ifdef IS_ACL
bool acl_eager_autocast_clear() {
    return eager_16f_autocast_clear();
}
bool acl_dispatch_owners_unchanged() {
    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return false;
    static PyObject* k_mod = PyUnicode_InternFromString("jittor._runtime.dispatch");
    PyObject* mod = PyDict_GetItem(mods, k_mod);
    if (!mod) return false;
    PyObject* md = PyModule_GetDict(mod);
    if (!md) return false;
    static PyObject* k_select = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_select_owner = PyUnicode_InternFromString("_NATIVE_SELECT_OWNER");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_dc_owner = PyUnicode_InternFromString("_NATIVE_DISPATCH_CONTEXT");
    static PyObject* k_td = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_td_owner = PyUnicode_InternFromString("_NATIVE_TRY_DISPATCH_OWNER");
    static PyObject* k_native_sel = PyUnicode_InternFromString("_NATIVE_SELECT");
    static PyObject* k_native_sel_fn = PyUnicode_InternFromString("_NATIVE_SELECT_FN");
    static PyObject* k_bo = PyUnicode_InternFromString("_backend_of");
    PyObject* sel = PyDict_GetItem(md, k_select);
    PyObject* sel_own = PyDict_GetItem(md, k_select_owner);
    PyObject* dc = PyDict_GetItem(md, k_dc);
    PyObject* dc_own = PyDict_GetItem(md, k_dc_owner);
    PyObject* td = PyDict_GetItem(md, k_td);
    PyObject* td_own = PyDict_GetItem(md, k_td_owner);
    PyObject* nsel = PyDict_GetItem(md, k_native_sel);
    PyObject* nsel_fn = PyDict_GetItem(md, k_native_sel_fn);
    if (!sel || !sel_own || sel != sel_own
            || !dc || !dc_own || dc != dc_own
            || !td || !td_own || td != td_own
            || nsel == Py_False)
        return false;
    if (nsel && nsel != Py_None && (!nsel_fn || nsel_fn == Py_None || nsel != nsel_fn))
        return false;
    PyObject* orig_bo = PyDict_GetItem(md, k_bo);
    PyObject** dc_dict_ptr = _PyObject_GetDictPtr(dc);
    if (orig_bo && dc_dict_ptr && *dc_dict_ptr) {
        PyObject* cur_bo = PyDict_GetItem(*dc_dict_ptr, k_bo);
        if (cur_bo != orig_bo) return false;
    }
    return true;
}
#else
bool acl_eager_autocast_clear() {
    return true;
}
bool acl_dispatch_owners_unchanged() {
    return true;
}
#endif

} // namespace jittor
