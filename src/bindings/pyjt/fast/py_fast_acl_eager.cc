#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/executor.h"
#include "runtime/backend.h"
#ifdef IS_ACL
#include "acl_runtime.h"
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
static bool effective_acl_allow_hf32() {
    return acl_allow_hf32 != 0;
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
        if (!acl_eager_matmul(a, b, out.ptr, trans_a, trans_b, allow_hf32))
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
    if (!ng && (left->get_requires_grad() || right->get_requires_grad()))
        return nullptr;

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

    const NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) || b->dtype() != dt)
        return nullptr;
    const size_t rank = a->shape.size();
    if (b->shape.size() != rank) return nullptr;
    if (is_bmm ? (rank != 3) : (rank < 2)) return nullptr;

    NanoVector out_shape;
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (a->shape[i] != b->shape[i]) return nullptr;
        out_shape.push_back_check_overflow(a->shape[i]);
    }
    const int64_t M = ta ? a->shape[rank - 1] : a->shape[rank - 2];
    const int64_t Ka = ta ? a->shape[rank - 2] : a->shape[rank - 1];
    const int64_t Kb = tb ? b->shape[rank - 1] : b->shape[rank - 2];
    const int64_t N = tb ? b->shape[rank - 2] : b->shape[rank - 1];
    if (M <= 0 || N <= 0 || Ka <= 0 || Ka != Kb) return nullptr;
    out_shape.push_back_check_overflow(M);
    out_shape.push_back_check_overflow(N);

    const bool allow_hf32 = (dt == ns_float32) ? effective_acl_allow_hf32() : false;
    VarPtr out;
    {
        FastEagerCudaScope scope(a_dev, true);
        out = alloc_cuda_var(out_shape, dt, a_dev, false);
        StepTraceDirectOpScope trace("acl_fast_matmul", a_dev, out->size);
        if (!acl_eager_matmul(a, b, out.ptr, ta, tb, allow_hf32))
            return nullptr;
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(a->placement);
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)a_obj; (void)b_obj; (void)is_bmm; (void)tensor_type;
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
    written_vars.reserve(static_cast<size_t>(n) * 3);
    std::unordered_set<const void*> written_ptrs;
    written_ptrs.reserve(static_cast<size_t>(n) * 4);
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        PyObject* p_obj = PyTuple_GET_ITEM(item, 0);
        PyObject* m_obj = PyTuple_GET_ITEM(item, 1);
        PyObject* v_obj = PyTuple_GET_ITEM(item, 2);
        PyObject* g_obj = PyTuple_GET_ITEM(item, 3);
        PyObject* s_obj = PyTuple_GET_ITEM(item, 4);
        if (!PyLong_Check(s_obj) || PyBool_Check(s_obj)) return false;
        int overflow = 0;
        long long step_val = PyLong_AsLongLongAndOverflow(s_obj, &overflow);
        if (overflow || (step_val == -1 && PyErr_Occurred()) || step_val < 0) {
            PyErr_Clear();
            return false;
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
        if (ph->view || mh->view || vh->view || ph->views || mh->views || vh->views)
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
            if (!v->is_finished() || v->flag(VarFlags::_kept)
                    || v->flag(VarFlags::_execution_failed)
                    || !v->is_contiguous() || v->storage_offset_bytes != 0
                    || v->share_next || v->capture_owners || !v->_outputs.empty())
                return false;
            if (v->num == 0) return true;
            if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()) return false;
            const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        };
        if (!check_ready_writable(pv) || !check_ready_writable(mv) || !check_ready_writable(vv))
            return false;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed) || !gv->is_contiguous())
            return false;
        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) return false;
            const int gd = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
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
        parsed.push_back(Entry{
            ph, mh, vh, pv->mem_ptr, mv->mem_ptr, vv->mem_ptr, gv->mem_ptr,
            pv->num, static_cast<int64_t>(step_val), dtype_id
        });
    }

    for (const auto& e : parsed) {
        if (e.numel > 0 && written_ptrs.count(e.g)) return false;
    }
    if (dev_id < 0) {
        for (const auto& e : parsed) {
            e.ph->record_inplace_write();
            e.mh->record_inplace_write();
            e.vh->record_inplace_write();
        }
        return true;
    }

    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
    };
    vector<Bucket> buckets;
    for (const auto& e : parsed) {
        if (e.numel <= 0) continue;
        Bucket* target = nullptr;
        for (auto& b : buckets) {
            if (b.step == e.step && b.dtype_id == e.dtype_id) {
                target = &b;
                break;
            }
        }
        if (!target) {
            buckets.push_back(Bucket{e.step, e.dtype_id, {}, {}, {}, {}, {}});
            target = &buckets.back();
        }
        target->p.push_back(e.p);
        target->m.push_back(e.m);
        target->v.push_back(e.v);
        target->g.push_back(e.g);
        target->numels.push_back(e.numel);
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
        for (const auto& b : buckets) {
            // CANN aclnnApplyAdamWV2 treats step as 0-based (increments step -> step + 1 internally).
            if (!acl_fast_fused_adamw(
                    b.p.data(), b.m.data(), b.v.data(), b.g.data(),
                    b.numels.data(), static_cast<int>(b.p.size()),
                    b.dtype_id, static_cast<float>(b.step),
                    lr, beta1, beta2, weight_decay, eps)) {
                if (any_mutated) {
                    throw std::runtime_error(
                        "acl_fast_fused_adamw failed after mutating earlier parameter buckets");
                }
                return false;
            }
            any_mutated = true;
        }
    }
    for (const auto& e : parsed) {
        e.ph->record_inplace_write();
        e.mh->record_inplace_write();
        e.vh->record_inplace_write();
    }
    return true;
#else
    (void)active_entries; (void)lr; (void)beta1; (void)beta2; (void)weight_decay; (void)eps;
    return false;
#endif
}

PyObject* try_cuda_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                        double eps, PyObject* result_type) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (amp_reg || keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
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

    const bool no_grad_mode = runtime_flag_no_grad();
    vector<VarHolder*> holders;
    holders.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n));
    vector<const void*> const_ptrs;
    vector<void*> mut_ptrs;
    vector<int64_t> numels;
    vector<uint8_t> dtypes;
    const_ptrs.reserve(static_cast<size_t>(n));
    mut_ptrs.reserve(static_cast<size_t>(n));
    numels.reserve(static_cast<size_t>(n));
    dtypes.reserve(static_cast<size_t>(n));
    std::unordered_set<const void*> seen_ptrs;
    seen_ptrs.reserve(static_cast<size_t>(n) * 2);

    bool has_f32 = false, has_f16 = false, has_bf16 = false, has_f64 = false;
    int dev_id = -1;
    int active = 0;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj)) Py_RETURN_NONE;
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
        else if (dt == ns_float16) { dt_id = 1; has_f16 = true; }
        else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
        else if (dt == ns_float64) { dt_id = 3; has_f64 = true; }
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
            ++active;
        }
        holders.push_back(gh);
        const_ptrs.push_back(gv->mem_ptr);
        mut_ptrs.push_back(gv->mem_ptr);
        numels.push_back(gv->num);
        dtypes.push_back(dt_id);
    }

    if (dev_id < 0) Py_RETURN_NONE;
    const bool out_is_f64 = has_f64;
    // out_kind: 0 = exact (f32 or f64), 1 = uniform f16, 2 = uniform bf16.
    const int out_kind = (!has_f64 && !has_f32 && has_f16 && !has_bf16) ? 1
        : ((!has_f64 && !has_f32 && !has_f16 && has_bf16) ? 2 : 0);

    VarPtr total_norm;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            Py_RETURN_NONE;
        total_norm = alloc_cuda_var(NanoVector(), out_is_f64 ? ns_float64 : ns_float32, dev_id, true);
        const int chunks = std::max(1, (active + 63) / 64);
        const size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
        Device dev{BackendId::Cuda, dev_id};
        Allocation scratch(get_allocator(dev, false), static_cast<size_t>(chunks) * 512 * elem_sz);
        cuda_fast_multi_tensor_l2_norm(
            const_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(const_ptrs.size()),
            total_norm->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, 1);
        cuda_fast_multi_tensor_clip_scale(
            mut_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(mut_ptrs.size()),
            total_norm->mem_ptr, out_is_f64 ? 3 : 0, max_norm, eps);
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
        vp->mem_ptr = buf.ptr;
        vp->allocator = buf.allocator;
        vp->allocation = buf.allocation;
        buf.ptr = nullptr;
        buf.allocator = nullptr;
        buf.allocation = 0;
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

} // namespace jittor
