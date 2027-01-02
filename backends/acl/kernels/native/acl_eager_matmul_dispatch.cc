// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// ACL eager matmul, linear, linear-CE pattern extraction, and telemetry hooks.
// Compiled only on ACL builds and registered into core backend_dispatch hooks.

#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/executor.h"
#include "ops/backend_dispatch.h"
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

PyObject* acl_eager_matmul_py_impl(PyObject* a_obj, PyObject* b_obj,
                                   bool trans_a, bool trans_b, bool allow_hf32) {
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
}

PyObject* acl_eager_matmul_fast_impl(PyObject* a_obj, PyObject* b_obj,
                                     bool is_bmm, PyObject* tensor_type) {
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
}

PyObject* acl_eager_linear_dispatch_impl(PyObject* x_obj, PyObject* w_obj,
                                         PyObject* bias_obj, bool allow_hf32) {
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
}

int64 acl_adamw_graph_desc_count_impl() {
    return acl_adamw_graph_desc_count();
}

vector<int64> acl_conv_bn_launch_counts_impl() {
    return {acl_bn_inference_count(), acl_conv_dx_skipped_count()};
}

vector<int64> acl_training_resize_launch_counts_impl() {
    return {acl_fast_bn_backward_count(), acl_bilinear_double_count()};
}

vector<int64> acl_workspace_stats_impl() {
    auto s = acl_workspace_stats();
    return {s.eager_bytes, s.capture_bytes, s.retired_bytes, s.retired_count};
}

PyObject* try_extract_acl_linear_ce_inputs_impl(PyObject* logits_obj) {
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
}

static const AclEagerMatmulHooks kAclEagerMatmulHooks = {
    acl_eager_matmul_py_impl,
    acl_eager_matmul_fast_impl,
    acl_eager_linear_dispatch_impl,
    acl_adamw_graph_desc_count_impl,
    acl_conv_bn_launch_counts_impl,
    acl_training_resize_launch_counts_impl,
    acl_workspace_stats_impl,
    try_extract_acl_linear_ce_inputs_impl,
};

struct AclEagerMatmulHooksRegistrar {
    AclEagerMatmulHooksRegistrar() {
        register_acl_eager_matmul_hooks(&kAclEagerMatmulHooks);
    }
} g_acl_eager_matmul_hooks_registrar;

#endif  // IS_ACL

} // namespace
} // namespace jittor
