#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/executor.h"
#include "ops/composite/mapped_matmul_op.h"
#include "ops/composite/reshape_op.h"
#include "ops/unary_op.h"

#include "runtime/backend.h"
#ifdef IS_ACL
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "aclops/adamw_op_acl.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace jittor {
#ifdef IS_ACL
DECLARE_FLAG(int, acl_allow_hf32);
#endif
using namespace compat_fast_detail;

namespace {

#ifdef IS_ACL

static inline bool acl_holder_views_are_physical(VarHolder* h) noexcept {
    if (!h || (!h->view && !h->views)) return true;
    if (h->view && !h->storage_view_is_physical()) return false;
    VarHolder* base = (h->view && h->view->base) ? h->view->base : h;
    for (auto* record = base->views; record; record = record->next)
        if (!record->owner->storage_view_is_physical()) return false;
    return true;
}

static inline bool acl_is_pure_view_op(Op* op) {
    if (!op) return false;
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    return op->is_op(op_ids::getitem())
        || (has_op("reshape") && op->is_op(reshape_id))
        || (has_op("clone") && op->is_op(clone_id));
}

static inline bool acl_finished_view_op_blocks_inplace_write(Op* op, int depth = 0) {
    if (depth > 8 || !op || !op->is_finished() || !acl_is_pure_view_op(op)) return true;
    for (Var* ov : op->outputs()) {
        if (!ov) continue;
        if (!ov->is_finished() || ov->capture_owners || ov->flag(VarFlags::_kept)) return true;
        if (!ov->mem_ptr && (ov->holder || ov->flag(VarFlags::_needed_by_backward))) return true;
        for (Op* next_op : ov->_outputs)
            if (acl_finished_view_op_blocks_inplace_write(next_op, depth + 1)) return true;
    }
    return false;
}

static inline bool acl_var_outputs_block_inplace_write(Var* v) {
    for (Op* out_op : v->_outputs)
        if (acl_finished_view_op_blocks_inplace_write(out_op)) return true;
    return false;
}

static inline bool acl_var_input_blocks_inplace_write(Var* v) {
    if (!v->input() || v->input()->saved_storage_versions.empty()) return false;
    return !(v->is_finished() && v->mem_ptr && v->input()->is_finished()
             && acl_is_pure_view_op(v->input()));
}

static inline bool acl_check_var_self_writable_fast(Var* v) {
    if (v->capture_owners) return false;
    if (!v->_outputs.empty() && acl_var_outputs_block_inplace_write(v)) return false;
    if (v->input() && acl_var_input_blocks_inplace_write(v)) return false;
    return true;
}

static bool acl_eager_matmul_sole_ok(bool is_bmm) {
    if (!acl_dispatch_owners_unchanged()) return false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (is_bmm) {
        static uint64_t bmm_epoch = 0;
        static bool bmm_sole = false;
        if (bmm_epoch != cur_epoch) {
            bmm_sole = kernel_backend_sole_unconditional_named_candidate(
                "batched_matmul", "acl",
                "jittor.backends.acl.kernels.neural", "bmm_acl",
                "_matching_matmul_dtype", "jittor.backends.acl.kernels.install");
            bmm_epoch = cur_epoch;
        }
        return bmm_sole;
    }
    static uint64_t mm_epoch = 0;
    static bool mm_sole = false;
    if (mm_epoch != cur_epoch) {
        mm_sole = kernel_backend_sole_unconditional_named_candidate(
            "matmul", "acl",
            "jittor.backends.acl.kernels.neural", "matmul_acl",
            "_matching_matmul_dtype", "jittor.backends.acl.kernels.install");
        mm_epoch = cur_epoch;
    }
    return mm_sole;
}

static bool can_eager_acl_var_holder(VarHolder* vh, Var*& out_var, int& dev_id, bool check_grad) {
    if (!vh) return false;
    Var* v = vh->var;
    if (!v || v->flag(VarFlags::_execution_failed)) return false;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (check_grad && !runtime_flag_no_grad() && vh->get_requires_grad()) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda()) return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->device_id >= 64 || v->num <= 0) return false;
    if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Acl) return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}
#endif

} // namespace


PyObject* acl_eager_matmul_py(PyObject* a_obj, PyObject* b_obj,
                              bool trans_a, bool trans_b, bool allow_hf32) {
#ifdef IS_ACL
    if (amp_reg || save_mem || profiler_enable || step_trace_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        Py_RETURN_NONE;
    Var* a = nullptr;
    Var* b = nullptr;
    int a_dev = -1, b_dev = -1;
    if (!can_eager_cuda_var(a_obj, a, a_dev, true)
            || !can_eager_cuda_var(b_obj, b, b_dev, true)
            || a_dev != b_dev || a_dev < 0 || a_dev >= 64)
        Py_RETURN_NONE;
    if ((a->placement.explicit_backend && a->placement.device.backend != BackendId::Acl)
            || (b->placement.explicit_backend && b->placement.device.backend != BackendId::Acl))
        Py_RETURN_NONE;
    const NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) || b->dtype() != dt)
        Py_RETURN_NONE;
    const size_t rank = a->shape.size();
    if (rank < 2 || b->shape.size() != rank) Py_RETURN_NONE;
    NanoVector out_shape;
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (a->shape[i] != b->shape[i]) Py_RETURN_NONE;
        out_shape.push_back_check_overflow(a->shape[i]);
    }
    const int64_t M = trans_a ? a->shape[rank - 1] : a->shape[rank - 2];
    const int64_t Ka = trans_a ? a->shape[rank - 2] : a->shape[rank - 1];
    const int64_t Kb = trans_b ? b->shape[rank - 1] : b->shape[rank - 2];
    const int64_t N = trans_b ? b->shape[rank - 2] : b->shape[rank - 1];
    if (M <= 0 || N <= 0 || Ka <= 0 || Ka != Kb) Py_RETURN_NONE;
    out_shape.push_back_check_overflow(M);
    out_shape.push_back_check_overflow(N);

    VarPtr out;
    {
        FastEagerCudaScope scope(a_dev, true);
        out = alloc_cuda_var(out_shape, dt, a_dev, false);
        StepTraceDirectOpScope trace("acl_fast_matmul", a_dev, out->size);
        if (!acl_eager_matmul(a, b, out.ptr, trans_a, trans_b, allow_hf32 && acl_allow_hf32 != 0))
            Py_RETURN_NONE;
    }
    return wrap_like(a_obj, new VarHolder(std::move(out)));
#else
    (void)a_obj; (void)b_obj; (void)trans_a; (void)trans_b; (void)allow_hf32;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_matmul_fast(PyObject* a_obj, PyObject* b_obj,
                                bool is_bmm, PyObject* tensor_type) {
#ifdef IS_ACL
    if (amp_reg || save_mem || keep_graph || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        return nullptr;
    auto* left = GET_RAW_PTR(VarHolder, a_obj);
    auto* right = GET_RAW_PTR(VarHolder, b_obj);
    if (!left || !right || !left->var || !right->var) return nullptr;
    if (left->view) left->var->refresh_alias_requires_grad();
    if (right->view) right->var->refresh_alias_requires_grad();
    const bool ng = runtime_flag_no_grad();
    if (!ng && (left->get_requires_grad() || right->get_requires_grad())) {
        // A pending product needs a graph node even when its inputs already
        // have storage. Keep the same mapped op and gradient edges as matmul_acl.
        auto* a = left->var;
        auto* b = right->var;
        const auto ambient = frontend_placement_request();
        if (is_bmm || a->shape.size() != 2 || b->shape.size() != 2 ||
            a->shape[1] != b->shape[0] || a->num <= 0 || b->num <= 0 ||
            a->is_meta || b->is_meta || !a->is_contiguous() || !b->is_contiguous() ||
            left->is_last2_transpose_view() || right->is_last2_transpose_view() ||
            !a->placement.explicit_backend || a->placement.device.backend != BackendId::Acl ||
            a->placement != b->placement || a->device_id != b->device_id ||
            (ambient.explicit_backend && ambient != a->placement) ||
            !is_exact_canonical_frontend_var(a_obj) || !is_exact_canonical_frontend_var(b_obj) ||
            a->dtype() != b->dtype() ||
            (a->dtype() != ns_float16 && !(a->dtype() == ns_bfloat16 && acl_soc_supports_bfloat16())) ||
            !acl_eager_autocast_clear() || !acl_eager_matmul_sole_ok(false) ||
            !acl_matmul_runner_unchanged())
            return nullptr;
        static auto mapped = op_constructor<VarPtr, Var*, Var*, bool, bool, bool,
                                             vector<Var*>&&>("mapped_matmul");
        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
        TensorPlacementScope place(a->placement);
        ConcatAmpScope precision;
        auto* lhs = left->grad_input();
        auto* rhs = right->grad_input();
        return to_py_object<VarHolder*>(new VarHolder(
            mapped(lhs, rhs, false, false, (acl_allow_hf32 != 0), {})));
    }

    bool ta = false, tb = false;
    VarHolder* lhs_h = left;
    VarHolder* rhs_h = right;
    if (left->is_last2_transpose_view()) {
        if (!left->view || left->view->steps.size() != 1 || !left->view->base
                || !left->storage_view_is_physical() || left->var->storage_offset_bytes != 0)
            return nullptr;
        lhs_h = left->view->base;
        ta = true;
    }
    if (right->is_last2_transpose_view()) {
        if (!right->view || right->view->steps.size() != 1 || !right->view->base
                || !right->storage_view_is_physical() || right->var->storage_offset_bytes != 0)
            return nullptr;
        rhs_h = right->view->base;
        tb = true;
    }
    Var* a = nullptr;
    Var* b = nullptr;
    int a_dev = -1, b_dev = -1;
    if (!can_eager_acl_var_holder(lhs_h, a, a_dev, true)
            || !can_eager_acl_var_holder(rhs_h, b, b_dev, true)
            || a_dev != b_dev)
        return nullptr;
    if (ta) {
        const size_t r = a->shape.size();
        if (left->var->mem_ptr != a->mem_ptr || left->var->dtype() != a->dtype()
                || left->var->shape.size() != r || r < 2)
            return nullptr;
        for (size_t i = 0; i + 2 < r; ++i)
            if (left->var->shape[i] != a->shape[i]) return nullptr;
        if (left->var->shape[r - 2] != a->shape[r - 1]
                || left->var->shape[r - 1] != a->shape[r - 2])
            return nullptr;
    }
    if (tb) {
        const size_t r = b->shape.size();
        if (right->var->mem_ptr != b->mem_ptr || right->var->dtype() != b->dtype()
                || right->var->shape.size() != r || r < 2)
            return nullptr;
        for (size_t i = 0; i + 2 < r; ++i)
            if (right->var->shape[i] != b->shape[i]) return nullptr;
        if (right->var->shape[r - 2] != b->shape[r - 1]
                || right->var->shape[r - 1] != b->shape[r - 2])
            return nullptr;
    }

    if (!is_exact_canonical_frontend_var(a_obj) || !is_exact_canonical_frontend_var(b_obj))
        return nullptr;
    if (!acl_eager_var_placement_ok(a) || !acl_eager_var_placement_ok(b))
        return nullptr;
    const NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) || b->dtype() != dt)
        return nullptr;
    const size_t rank = a->shape.size();
    const size_t b_rank = b->shape.size();
    const bool nd_x_2d = (!is_bmm && rank >= 3 && b_rank == 2 && !ta);
    if (!nd_x_2d && b_rank != rank) return nullptr;
    if (is_bmm ? (rank != 3) : (rank < 2)) return nullptr;
    const bool use_batched_provider = (rank >= 3 && !nd_x_2d);
    if (!acl_eager_autocast_clear() || !acl_eager_matmul_sole_ok(use_batched_provider))
        return nullptr;

    NanoVector out_shape;
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (!nd_x_2d && a->shape[i] != b->shape[i]) return nullptr;
        out_shape.push_back_check_overflow(a->shape[i]);
    }
    const int64_t M = ta ? a->shape[rank - 1] : a->shape[rank - 2];
    const int64_t Ka = ta ? a->shape[rank - 2] : a->shape[rank - 1];
    const int64_t Kb = tb ? b->shape[b_rank - 1] : b->shape[b_rank - 2];
    const int64_t N = tb ? b->shape[b_rank - 2] : b->shape[b_rank - 1];
    if (M <= 0 || N <= 0 || Ka <= 0 || Ka != Kb) return nullptr;
    out_shape.push_back_check_overflow(M);
    out_shape.push_back_check_overflow(N);

    const bool allow_hf32 = dt == ns_float32 && acl_allow_hf32 != 0;
    const bool keep_implicit = !a->placement.explicit_backend && !b->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(a_dev, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(out_shape, dt, a_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_fast_matmul", a_dev, out->size);
        if (!acl_eager_matmul(a, b, out.ptr, ta, tb, allow_hf32))
            return nullptr;
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(keep_implicit ? TensorPlacement{} : a->placement);
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)a_obj; (void)b_obj; (void)is_bmm; (void)tensor_type;
    return nullptr;
#endif
}

PyObject* acl_eager_linear_dispatch(PyObject* x_obj, PyObject* w_obj,
                                    PyObject* bias_obj, bool allow_hf32) {
#ifdef IS_ACL
    if (!runtime_flag_no_grad() || !acl_eager_autocast_clear()
            || !acl_dispatch_owners_unchanged()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl
            || !is_exact_canonical_frontend_var(x_obj)
            || !is_exact_canonical_frontend_var(w_obj)
            || (bias_obj && bias_obj != Py_None && !is_exact_canonical_frontend_var(bias_obj)))
        return nullptr;
    Var* xv = nullptr;
    Var* wv = nullptr;
    Var* bv = nullptr;
    int x_dev = -1, w_dev = -1, b_dev = -1;
    if (!can_eager_cuda_var(x_obj, xv, x_dev, true)
            || !can_eager_cuda_var(w_obj, wv, w_dev, true)
            || x_dev != w_dev || x_dev < 0 || x_dev >= 64)
        return nullptr;
    if (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(wv))
        return nullptr;
    const bool has_bias = (bias_obj != nullptr && bias_obj != Py_None);
    if (has_bias) {
        if (!can_eager_cuda_var(bias_obj, bv, b_dev, true)
                || b_dev != x_dev || !acl_eager_var_placement_ok(bv))
            return nullptr;
    }
    const size_t xdim = xv->shape.size();
    if (xdim < 1 || wv->shape.size() != 2) return nullptr;
    const int64 out_f = wv->shape[0];
    const int64 in_f = wv->shape[1];
    if (out_f <= 0 || in_f <= 0 || xv->shape[xdim - 1] != in_f) return nullptr;
    if (bv && (bv->shape.size() != 1 || bv->shape[0] != out_f)) return nullptr;

    NanoVector out_shape;
    for (size_t i = 0; i + 1 < xdim; ++i)
        out_shape.push_back_check_overflow(xv->shape[i]);
    out_shape.push_back_check_overflow(out_f);

    const bool keep_implicit = !xv->placement.explicit_backend
        && !wv->placement.explicit_backend
        && (!bv || !bv->placement.explicit_backend);
    VarPtr out;
    {
        FastEagerCudaScope scope(x_dev, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(out_shape, xv->dtype(), x_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_linear", x_dev, out->size);
        if (!acl_eager_linear(xv, wv, bv, out.ptr, allow_hf32))
            return nullptr;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)w_obj; (void)bias_obj; (void)allow_hf32;
    return nullptr;
#endif
}


bool try_acl_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
                               double beta2, double weight_decay, double eps) {
#ifdef IS_ACL
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || !PyList_CheckExact(active_entries))
        return false;
    const Py_ssize_t n = PyList_GET_SIZE(active_entries);
    if (n <= 0) return false;

    struct Entry {
        VarHolder* ph;
        VarHolder* mh;
        VarHolder* vh;
        void* p;
        void* m;
        void* v;
        const void* g;
        int64_t numel;
        int64_t step;
        int dtype_id;
        VarHolder* ch;
        void* c_ptr;
        bool c_is_f64;
    };

    PyObjHolder entries_tuple(PyList_AsTuple(active_entries));
    if (!entries_tuple.obj) {
        PyErr_Clear();
        return false;
    }

    // Drain any in-flight async worker batch and submit pending backward/clip
    // ops (e.g. clip_grad_norm_ grad scaling) on the compute stream without
    // stalling the host on the device.
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        async_exec_wait();

    vector<Var*> to_sync;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return false;
        for (int k = 0; k < 4; ++k) {
            PyObject* obj = PyTuple_GET_ITEM(item, k);
            if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
            auto* h = GET_RAW_PTR(VarHolder, obj);
            Var* v = h->var;
            if (!v) return false;
            if (!v->is_finished()) to_sync.push_back(v);
        }
    }
    if (!to_sync.empty())
        runtime_executor().run_sync(std::move(to_sync), /*device_sync=*/false, /*weak_sync=*/false);

    vector<Entry> parsed;
    parsed.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n) * 4);
    std::unordered_set<const void*> written_ptrs;
    std::unordered_set<const void*> counter_ptrs;
    written_ptrs.reserve(static_cast<size_t>(n) * 4);
    vector<StorageVersionPtr> peer_versions;
    struct ByteSpan { uintptr_t lo, hi; };
    vector<ByteSpan> writable_spans, grad_spans;
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        PyObject* p_obj = PyTuple_GET_ITEM(item, 0);
        PyObject* m_obj = PyTuple_GET_ITEM(item, 1);
        PyObject* v_obj = PyTuple_GET_ITEM(item, 2);
        PyObject* g_obj = PyTuple_GET_ITEM(item, 3);
        PyObject* s_obj = PyTuple_GET_ITEM(item, 4);
        PyObject* c_obj = nullptr;
        if (PyTuple_CheckExact(s_obj) && PyTuple_GET_SIZE(s_obj) == 2) {
            c_obj = PyTuple_GET_ITEM(s_obj, 1);
            s_obj = PyTuple_GET_ITEM(s_obj, 0);
        }
        if (!PyLong_Check(s_obj) || PyBool_Check(s_obj)) return false;
        int overflow = 0;
        long long step_val = PyLong_AsLongLongAndOverflow(s_obj, &overflow);
        if (overflow || (step_val == -1 && PyErr_Occurred()) || step_val < 0
                || step_val == std::numeric_limits<int64_t>::max()) {
            PyErr_Clear();
            return false;
        }
        VarHolder* ch = nullptr;
        void* c_ptr = nullptr;
        bool c_is_f64 = false;
        if (c_obj) {
            if (!is_plain_frontend_var(c_obj) || has_blocking_torch_wrapper_state(c_obj)) return false;
            ch = GET_RAW_PTR(VarHolder, c_obj);
            Var* cv = ch->var;
            if (!cv || ch->get_requires_grad() || !acl_holder_views_are_physical(ch)
                    || !cv->is_finished() || cv->flag(VarFlags::_kept)
                    || cv->flag(VarFlags::_execution_failed) || cv->is_meta
                    || cv->num != 1 || !cv->is_contiguous() || !cv->mem_ptr
                    || !cv->allocator || cv->allocator->is_cuda()
                    || !acl_check_var_self_writable_fast(cv)) return false;
            if (cv->dtype() == ns_float32) c_is_f64 = false;
            else if (cv->dtype() == ns_float64) c_is_f64 = true;
            else return false;
            c_ptr = cv->mem_ptr;
        }
        auto* ph = GET_RAW_PTR(VarHolder, p_obj);
        auto* mh = GET_RAW_PTR(VarHolder, m_obj);
        auto* vh = GET_RAW_PTR(VarHolder, v_obj);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* pv = ph->var;
        Var* mv = mh->var;
        Var* vv = vh->var;
        Var* gv = gh->var;
        if (!pv || !mv || !vv || !gv) return false;
        if (!acl_holder_views_are_physical(ph) || !acl_holder_views_are_physical(mh)
                || !acl_holder_views_are_physical(vh))
            return false;
        if (has_blocking_torch_wrapper_state(p_obj)
                || has_blocking_torch_wrapper_state(m_obj)
                || has_blocking_torch_wrapper_state(v_obj))
            return false;
        const NanoString dt = pv->dtype();
        int dtype_id = -1;
        if (dt == ns_float32) dtype_id = 0;
        else if (dt == ns_float16) dtype_id = 1;
        else if (dt == ns_bfloat16) dtype_id = 2;
        else return false;
        if (mv->dtype() != dt || vv->dtype() != dt || gv->dtype() != dt) return false;
        if (pv->shape != mv->shape || pv->shape != vv->shape || pv->shape != gv->shape)
            return false;

        auto check_ready_writable = [&](Var* v) -> bool {
            if (v->is_meta || !v->is_finished() || v->flag(VarFlags::_kept)
                    || v->flag(VarFlags::_execution_failed)
                    || !v->is_contiguous() || v->storage_offset_bytes != 0
                    || (v->placement.explicit_backend
                        && v->placement.device.backend != BackendId::Acl)
                    || !acl_check_var_self_writable_fast(v))
                return false;
            if (v->num == 0) {
                if (!v->allocator) return true;
                if (!v->allocator->is_cuda()) return false;
            }
            if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda())
                return v->num == 0;
            const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        };
        if (!check_ready_writable(pv) || !check_ready_writable(mv) || !check_ready_writable(vv))
            return false;
        if (gv->is_meta || !gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed) || !gv->is_contiguous()
                || gv->storage_offset_bytes != 0
                || (gv->placement.explicit_backend
                    && gv->placement.device.backend != BackendId::Acl))
            return false;
        if (gv->num == 0) {
            if (gv->allocator && !gv->allocator->is_cuda()) return false;
        } else {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) return false;
            const int gd = gv->device_id < 0 ? allocation_device(gv->allocator).index
                                             : gv->device_id;
            if (gd < 0 || gd >= 64) return false;
            if (dev_id < 0) dev_id = gd;
            else if (dev_id != gd) return false;
        }
        if (pv->num > 0) {
            if (!written_ptrs.insert(pv->mem_ptr).second
                    || !written_ptrs.insert(mv->mem_ptr).second
                    || !written_ptrs.insert(vv->mem_ptr).second)
                return false;
            written_vars.push_back(pv);
            written_vars.push_back(mv);
            written_vars.push_back(vv);
        }
        if (c_ptr) {
            if (!counter_ptrs.insert(c_ptr).second) return false;
            written_vars.push_back(ch->var);
        }
        parsed.push_back(Entry{
            ph, mh, vh, pv->mem_ptr, mv->mem_ptr, vv->mem_ptr, gv->mem_ptr,
            pv->num, static_cast<int64_t>(step_val), dtype_id,
            ch, c_ptr, c_is_f64
        });
        if (pv->num > 0) {
            const uintptr_t p_lo = reinterpret_cast<uintptr_t>(pv->mem_ptr);
            const uintptr_t m_lo = reinterpret_cast<uintptr_t>(mv->mem_ptr);
            const uintptr_t v_lo = reinterpret_cast<uintptr_t>(vv->mem_ptr);
            const uintptr_t g_lo = reinterpret_cast<uintptr_t>(gv->mem_ptr);
            const uintptr_t end_add = static_cast<size_t>(pv->size);
            writable_spans.push_back({p_lo, p_lo + end_add});
            writable_spans.push_back({m_lo, m_lo + end_add});
            writable_spans.push_back({v_lo, v_lo + end_add});
            grad_spans.push_back({g_lo, g_lo + end_add});
        }
        if (c_ptr) {
            const uintptr_t c_lo = reinterpret_cast<uintptr_t>(c_ptr);
            const size_t c_bytes = c_is_f64 ? sizeof(double) : sizeof(float);
            writable_spans.push_back({c_lo, c_lo + c_bytes});
        }
    }

    // A physical share ring can contain retained aliases whose storage
    // versions must be invalidated with the optimizer write. Traverse each
    // ring once and include its overlapping peers in the saved-reader walk.
    {
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        const vector<Var*> ring_starts = written_vars;
        for (Var* start : ring_starts) {
            if (!start->share_next) continue;
            for (Var* peer = start->share_next; peer != start; peer = peer->share_next) {
                if (!peer->mem_ptr || peer->allocator != start->allocator
                        || peer->allocation != start->allocation)
                    continue;
                if (!acl_check_var_self_writable_fast(peer)) return false;
                if (std::find(written_vars.begin(), written_vars.end(), peer) == written_vars.end())
                    written_vars.push_back(peer);
                auto version = peer->peek_storage_version();
                if (version) peer_versions.push_back(std::move(version));
            }
        }
    }
    std::sort(writable_spans.begin(), writable_spans.end(),
              [](const ByteSpan& a, const ByteSpan& b) { return a.lo < b.lo; });
    for (size_t i = 1; i < writable_spans.size(); ++i)
        if (writable_spans[i - 1].hi > writable_spans[i].lo) return false;
    for (const auto& g : grad_spans) {
        auto it = std::lower_bound(writable_spans.begin(), writable_spans.end(), g.lo,
            [](const ByteSpan& span, uintptr_t value) { return span.hi <= value; });
        if (it != writable_spans.end() && it->lo < g.hi) return false;
    }
    for (const auto& e : parsed) {
        if (e.numel > 0 && written_ptrs.count(e.g)) return false;
    }
    if (dev_id < 0) {
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        for (const auto& e : parsed) {
            e.ph->record_inplace_write();
            e.mh->record_inplace_write();
            e.vh->record_inplace_write();
            if (e.ch && e.c_ptr) {
                const double next = static_cast<double>(e.step + 1);
                if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
                else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
                e.ch->record_inplace_write();
            }
        }
        for (const auto& version : peer_versions)
            if (version) version->externally_visible.store(true, std::memory_order_relaxed);
        return true;
    }

    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
        vector<size_t> entries;
    };
    vector<Bucket> buckets;
    for (size_t ei = 0; ei < parsed.size(); ++ei) {
        const auto& e = parsed[ei];
        if (e.numel <= 0) continue;
        Bucket* target = nullptr;
        for (auto& b : buckets) {
            if (b.step == e.step && b.dtype_id == e.dtype_id) {
                target = &b;
                break;
            }
        }
        if (!target) {
            buckets.push_back(Bucket{e.step, e.dtype_id, {}, {}, {}, {}, {}, {}});
            target = &buckets.back();
        }
        target->p.push_back(e.p);
        target->m.push_back(e.m);
        target->v.push_back(e.v);
        target->g.push_back(e.g);
        target->numels.push_back(e.numel);
        target->entries.push_back(ei);
    }

    {
        ExecutorEntryScope entry_scope;
        int prev_dev = current_device();
        bool switched_dev = (prev_dev != dev_id);
        if (switched_dev) set_current_device(dev_id);
        struct DevRestore {
            int prev; bool sw;
            ~DevRestore() { if (sw) { try { set_current_device(prev); } catch (...) {} } }
        } dev_restore{prev_dev, switched_dev};
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        bool any_mutated = false;
        vector<size_t> mutated_entries;
        auto commit_mutated_metadata = [&]() {
            for (size_t ei : mutated_entries) {
                auto& e = parsed[ei];
                e.ph->record_inplace_write();
                e.mh->record_inplace_write();
                e.vh->record_inplace_write();
                if (e.ch && e.c_ptr) {
                    const double next = static_cast<double>(e.step + 1);
                    if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
                    else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
                    e.ch->record_inplace_write();
                }
            }
        };
        auto invalidate_peer_versions = [&]() {
            for (const auto& version : peer_versions)
                if (version) version->externally_visible.store(true, std::memory_order_relaxed);
        };
        for (const auto& b : buckets) {
            // CANN aclnnApplyAdamWV2 treats step as 0-based (increments step -> 1 internally).
            if (!acl_fast_fused_adamw(
                    b.p.data(), b.m.data(), b.v.data(), b.g.data(),
                    b.numels.data(), static_cast<int>(b.p.size()),
                    b.dtype_id, static_cast<float>(b.step),
                    lr, beta1, beta2, weight_decay, eps)) {
                if (any_mutated) {
                    commit_mutated_metadata();
                    invalidate_peer_versions();
                    throw std::runtime_error(
                        "acl_fast_fused_adamw failed after mutating earlier parameter buckets");
                }
                return false;
            }
            any_mutated = true;
            mutated_entries.insert(mutated_entries.end(), b.entries.begin(), b.entries.end());
        }
    }
    for (const auto& e : parsed) {
        e.ph->record_inplace_write();
        e.mh->record_inplace_write();
        e.vh->record_inplace_write();
        if (e.ch && e.c_ptr) {
            const double next = static_cast<double>(e.step + 1);
            if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
            else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
            e.ch->record_inplace_write();
        }
    }
    for (const auto& version : peer_versions)
        if (version) version->externally_visible.store(true, std::memory_order_relaxed);
    return true;
#else
    (void)active_entries; (void)lr; (void)beta1; (void)beta2; (void)weight_decay; (void)eps;
    return false;
#endif
}

PyObject* try_acl_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                       double eps, PyObject* result_type) {
#ifdef IS_ACL
    if (amp_reg || keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || !std::isfinite(max_norm) || !PyList_CheckExact(grads_obj)
            || !PyType_Check(result_type))
        Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(grads_obj);
    if (n <= 0) Py_RETURN_NONE;

    PyObjHolder grads_tuple(PyList_AsTuple(grads_obj));
    if (!grads_tuple.obj) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        async_exec_wait();

    vector<Var*> to_sync;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj))
            Py_RETURN_NONE;
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv) Py_RETURN_NONE;
        if (!gv->is_finished()) to_sync.push_back(gv);
    }
    if (!to_sync.empty())
        runtime_executor().run_sync(std::move(to_sync), /*device_sync=*/false, /*weak_sync=*/false);

    const bool no_grad_mode = runtime_flag_no_grad();
    vector<VarHolder*> holders;
    holders.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n));
    vector<void*> mut_ptrs;
    vector<int64_t> numels;
    vector<uint8_t> dtypes;
    mut_ptrs.reserve(static_cast<size_t>(n));
    numels.reserve(static_cast<size_t>(n));
    dtypes.reserve(static_cast<size_t>(n));
    std::unordered_set<const void*> seen_ptrs;
    seen_ptrs.reserve(static_cast<size_t>(n) * 2);

    bool has_f32 = false, has_bf16 = false;
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || gh->view || gh->views) Py_RETURN_NONE;
        if (!no_grad_mode
                && (gh->get_requires_grad()
                    || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
            Py_RETURN_NONE;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous() || gv->storage_offset_bytes != 0
                || gv->share_next || gv->capture_owners || !gv->_outputs.empty())
            Py_RETURN_NONE;
        const NanoString dt = gv->dtype();
        uint8_t dt_id = 255;
        if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
        else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
        else Py_RETURN_NONE;

        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) Py_RETURN_NONE;
            const int d = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
            if (d < 0 || d >= 64) Py_RETURN_NONE;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) Py_RETURN_NONE;
            if (!seen_ptrs.insert(gv->mem_ptr).second) Py_RETURN_NONE;
            written_vars.push_back(gv);
        }
        holders.push_back(gh);
        mut_ptrs.push_back(gv->mem_ptr);
        numels.push_back(gv->num);
        dtypes.push_back(dt_id);
    }

    if (dev_id < 0) Py_RETURN_NONE;
    // out_kind: 0 = float32, 2 = uniform bfloat16.
    const int out_kind = (!has_f32 && has_bf16) ? 2 : 0;

    VarPtr total_norm;
    {
        ExecutorEntryScope entry_scope;
        int prev_dev = current_device();
        bool switched_dev = (prev_dev != dev_id);
        if (switched_dev) set_current_device(dev_id);
        struct DevRestore {
            int prev; bool sw;
            ~DevRestore() { if (sw) { try { set_current_device(prev); } catch (...) {} } }
        } dev_restore{prev_dev, switched_dev};

        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            Py_RETURN_NONE;

        VarPtr vp(NanoVector(), ns_float32);
        vp->set_flag(VarFlags::_is_scalar, 1);
        Device dev{BackendId::Acl, dev_id};
        Allocator* alloc = get_allocator(dev, false);
        Allocation buf(alloc, vp->size);
        adopt_var_allocation(vp.ptr, buf);
        vp->placement = TensorPlacement(dev);
        vp->device_id = dev_id;
        vp->set_flag(VarFlags::_stop_fuse, 1);
        vp->set_stop_grad();
        vp->finish_pending_liveness();
        total_norm = std::move(vp);

        int rc = acl_fast_clip_grad_norm(
            mut_ptrs.data(), numels.data(), dtypes.data(),
            static_cast<int>(mut_ptrs.size()),
            total_norm->mem_ptr, max_norm, eps);
        if (rc < 0) {
            throw std::runtime_error(
                "acl_fast_clip_grad_norm failed after mutating earlier gradient chunks");
        }
        if (rc == 0) {
            Py_RETURN_NONE;
        }
    }
    for (VarHolder* gh : holders) {
        gh->record_inplace_write();
    }
    PyObjHolder norm_py(make_py_var_typed(
        reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
    if (!norm_py.obj) return nullptr;
    PyObjHolder kind_py(PyLong_FromLong(out_kind));
    if (!kind_py.obj) return nullptr;
    return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
#else
    (void)grads_obj; (void)max_norm; (void)eps; (void)result_type;
    Py_RETURN_NONE;
#endif
}

int64 acl_adamw_graph_desc_count_py() {
#ifdef IS_ACL
    return acl_adamw_graph_desc_count();
#else
    return 0;
#endif
}

vector<int64> acl_conv_bn_launch_counts_py() {
#ifdef IS_ACL
    return {acl_bn_inference_count(), acl_conv_dx_skipped_count()};
#else
    return {0, 0};
#endif
}

vector<int64> acl_training_resize_launch_counts_py() {
#ifdef IS_ACL
    return {acl_fast_bn_backward_count(), acl_bilinear_double_count()};
#else
    return {0, 0};
#endif
}

vector<int64> acl_workspace_stats_py() {
#ifdef IS_ACL
    auto s = acl_workspace_stats();
    return {s.eager_bytes, s.capture_bytes, s.retired_bytes, s.retired_count};
#else
    return {0, 0, 0, 0};
#endif
}

PyObject* try_extract_acl_linear_ce_inputs(PyObject* logits_obj) {
#ifdef IS_ACL
    if (!logits_obj || !PyObject_TypeCheck(logits_obj, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* vh = GET_RAW_PTR(VarHolder, logits_obj);
    Var* v = vh ? vh->var : nullptr;
    if (!v || v->is_finished() || v->mem_ptr)
        Py_RETURN_NONE;
    if (v->shape.size() != 2)
        Py_RETURN_NONE;
    const int64 N = v->shape[0];
    const int64 V = v->shape[1];
    if (N < 1024 || V < 32768)
        Py_RETURN_NONE;

    Var* cur = v;
    for (int hop = 0; hop < 6; ++hop) {
        if (!cur || cur->is_finished() || cur->mem_ptr || cur->is_stop_grad() || cur->grad_hook)
            Py_RETURN_NONE;
        if (hop == 0 && !cur->_outputs.empty())
            Py_RETURN_NONE;
        if (hop > 0 && cur->_outputs.size() > 1)
            Py_RETURN_NONE;
        Op* op = cur->input();
        if (!op)
            Py_RETURN_NONE;
        if (auto* rop = dynamic_cast<ReshapeOp*>(op)) {
            if (!rop->x || rop->x->num != cur->num)
                Py_RETURN_NONE;
            cur = rop->x;
            continue;
        }
        if (auto* uop = dynamic_cast<UnaryOp*>(op)) {
            if (!uop->x || (uop->ns != ns_cast && !uop->ns.is_dtype()) || cur->dtype() != ns_float32)
                Py_RETURN_NONE;
            const NanoString xdt = uop->x->dtype();
            if (xdt != ns_bfloat16 && xdt != ns_float16 && xdt != ns_float32)
                Py_RETURN_NONE;
            cur = uop->x;
            continue;
        }
        if (auto* mm = dynamic_cast<MappedMatmulOp*>(op)) {
            if (!mm->bias.empty() || mm->trans_a || !mm->a || !mm->b || mm->constructed_no_grad)
                Py_RETURN_NONE;
            if (mm->a->dtype() == ns_float32 && mm->allow_reduced_precision != (acl_allow_hf32 != 0))
                Py_RETURN_NONE;
            if (mm->a->shape.size() != 2 || mm->b->shape.size() != 2)
                Py_RETURN_NONE;
            const int64 a0 = mm->a->shape[0];
            const int64 a1 = mm->a->shape[1];
            const int64 b_v = mm->trans_b ? mm->b->shape[0] : mm->b->shape[1];
            const int64 b_d = mm->trans_b ? mm->b->shape[1] : mm->b->shape[0];
            if (a0 != N || b_v != V || b_d != a1)
                Py_RETURN_NONE;
            const NanoString dt = mm->a->dtype();
            if (dt != mm->b->dtype())
                Py_RETURN_NONE;
            if (dt != ns_bfloat16 && dt != ns_float16 && dt != ns_float32)
                Py_RETURN_NONE;
            if (!mm->a->is_contiguous() || !mm->b->is_contiguous())
                Py_RETURN_NONE;
            PyObject* py_a = to_py_object<VarHolder*>(new VarHolder(mm->a));
            if (!py_a) return nullptr;
            PyObject* py_b = to_py_object<VarHolder*>(new VarHolder(mm->b));
            if (!py_b) { Py_DECREF(py_a); return nullptr; }
            PyObject* py_tb = PyBool_FromLong(mm->trans_b ? 1 : 0);
            PyObject* tup = PyTuple_New(3);
            if (!tup) { Py_DECREF(py_a); Py_DECREF(py_b); Py_DECREF(py_tb); return nullptr; }
            PyTuple_SET_ITEM(tup, 0, py_a);
            PyTuple_SET_ITEM(tup, 1, py_b);
            PyTuple_SET_ITEM(tup, 2, py_tb);
            return tup;
        }
        Py_RETURN_NONE;
    }
    Py_RETURN_NONE;
#else
    (void)logits_obj;
    Py_RETURN_NONE;
#endif
}

} // namespace jittor
