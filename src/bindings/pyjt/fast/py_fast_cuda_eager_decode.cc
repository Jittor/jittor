#include "bindings/pyjt/fast/py_fast_internal.h"
#include "mem/allocator/foreign_allocator.h"
#include "runtime/backend.h"
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include "runtime/cuda_streams.h"
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif

namespace jittor {
#ifdef IS_ACL
bool ordinary_rocm_scatter(PyObject* x);
#endif
using namespace compat_fast_detail;

PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0, double p1, int flags) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_unary(x, op_id, p0, p1, flags);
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
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
            && !(dt == ns_complex64 && op_id == static_cast<int>(FastUnaryOp::Neg))) return none();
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
    return cuda_decode_ops::cuda_eager_binary(x, y, op_id);
#elif defined(IS_ACL)
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return none();
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (dev_x != dev_y) return none();
    const bool paired = acl_eager_complex_binary(xv->dtype(), yv->dtype(), op_id);
    if (paired && (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(yv)
            || allocation_device(xv->allocator).index != dev_x
            || allocation_device(yv->allocator).index != dev_y)) return none();
    const NanoString dt = paired ? ns_complex64 : xv->dtype();
    if (!paired && (yv->dtype() != dt || (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)))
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
        if (!scope.try_entry.owns) return none();
        out = alloc_cuda_var(out_shape, dt, dev_x, out_shape.size() == 0);
        if (!xv->placement.explicit_backend && !yv->placement.explicit_backend)
            out->placement = TensorPlacement{};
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
    return cuda_decode_ops::cuda_eager_bitwise(x, y, op_id);
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_predicate(PyObject* x, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_predicate(x, op_id);
#else
    (void)x; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_bool_reduce(PyObject* x, bool is_all) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_bool_reduce(x, is_all);
#else
    (void)x; (void)is_all;
    return none();
#endif
}

PyObject* cuda_eager_compare(PyObject* x, PyObject* y, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_compare(x, y, op_id);
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_prod(x, dim, keepdim);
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

PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_layer_norm(x, weight, bias, eps);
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
    return cuda_decode_ops::cuda_eager_silu(x);
#elif defined(IS_ACL)
    return cuda_eager_unary(x, static_cast<int>(FastUnaryOp::Silu));
#else
    (void)x;
    return none();
#endif
}

PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_histc(x, bins, min_val, max_val);
#else
    (void)x; (void)bins; (void)min_val; (void)max_val;
    return none();
#endif
}
PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_eager_where(cond, a, b);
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
    if (!acl_eager_var_placement_ok(cv) || !acl_eager_var_placement_ok(av)
            || !acl_eager_var_placement_ok(bv))
        return none();
    if (av->dtype().is_complex() && (av->dtype() != ns_complex64
            || !acl_dispatch_owners_unchanged()
            || !kernel_backend_sole_unconditional_named_candidate(
                "tensor.where", "acl", "jittor.backends.acl.kernels.tensor", "where_acl")))
        return none();
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_a, true);
        if (!scope.try_entry.owns) return none();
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
    return cuda_decode_ops::cuda_eager_stack(tensors, dim);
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
    if (!acl_eager_var_placement_ok(first) || first->size > INT64_MAX / n)
        return none();
    if (first->dtype().is_complex() && (first->dtype() != ns_complex64
            || !acl_dispatch_owners_unchanged()))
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
                || !acl_eager_var_placement_ok(vi))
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
        if (!scope.try_entry.owns) return none();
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
    return cuda_decode_ops::cuda_eager_rms_norm(x, weight, eps, round_before_weight);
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
    return cuda_decode_ops::cuda_eager_arange_i64(start, length, step, tensor_type, dev_id);
#else
    (void)start; (void)length; (void)step; (void)tensor_type; (void)dev_id;
    return none();
#endif
}


bool cuda_fast_inplace_add(PyObject* dst_obj, PyObject* src_obj, double alpha) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_inplace_add(dst_obj, src_obj, alpha);
#else
    (void)dst_obj; (void)src_obj; (void)alpha;
    return false;
#endif
}

bool cuda_fast_inplace_mul_scalar(PyObject* dst_obj, PyObject* scale_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_inplace_mul_scalar(dst_obj, scale_obj);
#else
    (void)dst_obj; (void)scale_obj;
    return false;
#endif
}

bool cuda_fast_inplace_div_scalar(PyObject* dst_obj, PyObject* divisor_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_inplace_div_scalar(dst_obj, divisor_obj);
#else
    (void)dst_obj; (void)divisor_obj;
    return false;
#endif
}

PyObject* cuda_fast_narrow(PyObject* self_obj, int64 dim, int64 start, int64 length) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_narrow(self_obj, dim, start, length);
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

PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
                           double dropout_p, bool is_causal, PyObject* scale_obj,
                           bool enable_gqa, PyObject* default_impl) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::fast_sdpa_decode(
        q, k, v, attn_mask, dropout_p, is_causal, scale_obj, enable_gqa, default_impl);
#else
    (void)q; (void)k; (void)v; (void)attn_mask; (void)dropout_p;
    (void)is_causal; (void)scale_obj; (void)enable_gqa; (void)default_impl;
    return none();
#endif
}

PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                       PyObject* src_obj, double alpha) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    return cuda_decode_ops::cuda_eager_index_add_inplace(x_obj, dim, idx_obj, src_obj, alpha);
#else
    (void)x_obj; (void)dim; (void)idx_obj; (void)src_obj; (void)alpha;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
                                        PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    return cuda_decode_ops::cuda_upload_packed_slices_i64(arr_obj, bounds_obj, tensor_type, dev_id);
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
#ifdef IS_ACL
    // ACL transports overwrite as one word and accumulates two float lanes.
    const bool complex_scatter = accel_backend == BackendId::Acl && dt == ns_complex64;
#else
    constexpr bool complex_scatter = false;
#endif
    if (!complex_scatter && (dtype_id < 0 || (is_add && dtype_id > 3))) Py_RETURN_NONE;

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
#ifdef IS_ACL
        if (dt == ns_complex64) {
            if (!acl_pending_complex_zero(x)) Py_RETURN_NONE;
        } else
#endif
        {
            float cval = 1.0f;
            if (!extract_pending_host_f32(x, cval) || cval != 0.0f) Py_RETURN_NONE;
        }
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
            cuda_decode_ops::cuda_eager_scatter_launch(
                x, idx, src, fresh_x.ptr, dim, ndim, is_add, x_pending_zero,
                dtype_id, idt == ns_int64);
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
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (accel_backend == BackendId::Cuda) {
        VarPtr out = try_direct_dispatch_cuda_clone(xv);
        if (!out) Py_RETURN_NONE;
        return make_py_var_typed(reinterpret_cast<PyTypeObject*>(result_type), move(out), false);
    }
#endif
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


} // namespace jittor
