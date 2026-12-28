#pragma once
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <limits>

#if defined(IS_ACL) || (defined(IS_CUDA) && !defined(IS_COREX))
namespace jittor {
namespace compat_fast_detail {

// Keep the Python snapshot alive until all launches and version updates finish.
// The backend owns synchronization, view admission and stream selection.
struct EagerAdamwBatch {
    EagerAdamwBatch() = default;
    EagerAdamwBatch(const EagerAdamwBatch&) = delete;
    EagerAdamwBatch& operator=(const EagerAdamwBatch&) = delete;

    struct Entry {
        VarHolder *param, *moment, *variance, *grad;
        int64_t step;
    };
    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
    };
    struct HostCounter {
        PyObject* obj;
        int64_t next;
        VarHolder* holder;
        void* ptr;
        bool is_f64;
    };

    PyObjHolder snapshot;
    vector<Entry> entries;
    vector<VarHolder*> pending_grads;
    vector<HostCounter> counters;
    vector<Var*> written_vars;
    vector<Bucket> buckets;
    int device = -1;

    bool read(PyObject* active_entries, BackendId backend) {
        if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
                || step_trace_active() || graph_capture_active() || state_capture_active()
                || !PyList_CheckExact(active_entries))
            return false;
        const Py_ssize_t n = PyList_GET_SIZE(active_entries);
        if (!n || n > std::numeric_limits<int>::max()) return false;
        snapshot.obj = PyList_AsTuple(active_entries);
        if (!snapshot.obj) {
            PyErr_Clear();
            return false;
        }
        entries.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyTuple_GET_ITEM(snapshot.obj, i);
            if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return false;
            VarHolder* holders[4];
            for (int j = 0; j < 4; ++j) {
                PyObject* obj = PyTuple_GET_ITEM(item, j);
                if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
                holders[j] = GET_RAW_PTR(VarHolder, obj);
                if (!holders[j]->var) return false;
            }
            PyObject* counter = nullptr;
            PyObject* number = PyTuple_GET_ITEM(item, 4);
            if (backend == BackendId::Cuda && PyTuple_CheckExact(number)) {
                if (PyTuple_GET_SIZE(number) != 2) return false;
                counter = PyTuple_GET_ITEM(number, 1);
                number = PyTuple_GET_ITEM(number, 0);
            }
            if (!PyLong_Check(number) || PyBool_Check(number)) return false;
            int overflow = 0;
            auto step = PyLong_AsLongLongAndOverflow(number, &overflow);
            // The bias correction advances this zero-based step by one.
            if (overflow || step < 0 || step == std::numeric_limits<int64_t>::max()) {
                PyErr_Clear();
                return false;
            }
            if (counter) counters.push_back({counter, step + 1, nullptr, nullptr, false});
            entries.push_back({holders[0], holders[1], holders[2], holders[3], step});
            Var* grad = holders[3]->var;
            if (backend == BackendId::Cuda && !grad->is_finished()) {
                if (grad->is_meta || grad->flag(VarFlags::_kept)
                        || grad->flag(VarFlags::_execution_failed) || !grad->is_contiguous()
                        || (grad->placement.explicit_backend
                            && grad->placement.device.backend != BackendId::Cuda))
                    return false;
                pending_grads.push_back(holders[3]);
            }
        }
        return true;
    }

    // Resolve all storage after the one pending-input submission. No row can
    // publish a write until the entire batch, including counters, is valid.
    template<class Writable>
    bool prepare(BackendId backend, Writable writable) {
        vector<Span> writes;
        writes.reserve(entries.size() * 3 + counters.size());
        written_vars.reserve(entries.size() * 3 + counters.size());
        for (auto& c : counters) {
            if (!is_plain_frontend_var(c.obj) || has_blocking_torch_wrapper_state(c.obj))
                return false;
            c.holder = GET_RAW_PTR(VarHolder, c.obj);
            Var* v = c.holder->var;
            if (!v || c.holder->get_requires_grad() || !ready(v) || v->num != 1
                    || !v->mem_ptr || !v->allocator || v->allocator->is_cuda()
                    || (v->dtype() != ns_float32 && v->dtype() != ns_float64)
                    || !writable(c.holder))
                return false;
            c.ptr = v->mem_ptr;
            c.is_f64 = v->dtype() == ns_float64;
            written_vars.push_back(v);
            writes.emplace_back(v);
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& row = entries[i];
            auto* p = row.param->var;
            auto* m = row.moment->var;
            auto* v = row.variance->var;
            auto* g = row.grad->var;
            if (!p || !m || !v || !g) return false;
            const int type = p->dtype() == ns_float32 ? 0 :
                p->dtype() == ns_float16 ? 1 : p->dtype() == ns_bfloat16 ? 2 : -1;
            if (type < 0) return false;
            PyObject* item = PyTuple_GET_ITEM(snapshot.obj, i);
            for (int j = 0; j < 3; ++j) {
                if (has_blocking_torch_wrapper_state(PyTuple_GET_ITEM(item, j))) return false;
            }
            for (auto* h : {row.param, row.moment, row.variance}) {
                auto* value = h->var;
                if (!on_device(value, p, backend) || !writable(h)) return false;
                if (value->num) {
                    writes.emplace_back(value);
                    written_vars.push_back(value);
                }
            }
            if (!on_device(g, p, backend)) return false;
            if (!p->num) continue;
            auto& b = bucket(row.step, type);
            b.p.push_back(p->mem_ptr);
            b.m.push_back(m->mem_ptr);
            b.v.push_back(v->mem_ptr);
            b.g.push_back(g->mem_ptr);
            b.numels.push_back(p->num);
        }
        std::sort(writes.begin(), writes.end(),
                  [](const Span& a, const Span& b) { return a.lo < b.lo; });
        for (size_t i = 1; i < writes.size(); ++i)
            if (writes[i - 1].hi > writes[i].lo) return false;
        for (const auto& row : entries) {
            if (!row.grad->var->num) continue;
            Span g(row.grad->var);
            auto it = std::lower_bound(writes.begin(), writes.end(), g.lo,
                [](const Span& s, uintptr_t x) { return s.hi <= x; });
            if (it != writes.end() && it->lo < g.hi) return false;
        }
        return true;
    }

    void record_writes() const {
        // Empty parameters still participate in an optimizer step.
        for (const auto& row : entries) {
            row.param->record_inplace_write();
            row.moment->record_inplace_write();
            row.variance->record_inplace_write();
        }
        for (const auto& c : counters) {
            if (c.is_f64) *static_cast<double*>(c.ptr) = static_cast<double>(c.next);
            else *static_cast<float*>(c.ptr) = static_cast<float>(static_cast<double>(c.next));
            c.holder->record_inplace_write();
            PyObject** dict = _PyObject_GetDictPtr(c.obj);
            if (dict && *dict && PyDict_CheckExact(*dict)
                    && PyDict_GetItemString(*dict, "_jt_widen_f64_src")
                    && PyDict_DelItemString(*dict, "_jt_widen_f64_src") < 0)
                PyErr_Clear();
        }
    }

private:
    struct Span {
        uintptr_t lo, hi;
        explicit Span(Var* v) : lo(reinterpret_cast<uintptr_t>(v->mem_ptr)), hi(lo + v->size) {}
    };

    static bool ready(Var* value) {
        return !value->is_meta && value->is_finished() && !value->flag(VarFlags::_kept)
            && !value->flag(VarFlags::_execution_failed) && value->is_contiguous();
    }

    bool on_device(Var* value, Var* param, BackendId backend) {
        if (value->dtype() != param->dtype() || value->shape != param->shape
                || !ready(value))
            return false;
        if (!value->num)
            return !value->placement.explicit_backend || value->placement.device.backend == backend;
        if (!value->mem_ptr || !value->allocator || !value->allocator->is_cuda()) return false;
        const int index = value->device_id < 0 ?
            allocation_device(value->allocator).index : value->device_id;
        if (index < 0 || index >= 64) return false;
        if (device < 0) device = index;
        return device == index;
    }

    Bucket& bucket(int64_t step, int dtype_id) {
        // Usually there is only one bucket. Preserve first-use launch order.
        for (auto& b : buckets)
            if (b.step == step && b.dtype_id == dtype_id) return b;
        buckets.push_back({step, dtype_id, {}, {}, {}, {}, {}});
        return buckets.back();
    }
};

} // namespace compat_fast_detail
} // namespace jittor
#endif
