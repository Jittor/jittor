// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "mem/allocator/foreign_allocator.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/getitem_op.h"
#include <algorithm>
#include <limits>

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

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

PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
                           double dropout_p, bool is_causal, PyObject* scale_obj,
                           bool enable_gqa, PyObject* default_impl) {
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
}

#ifndef _WIN32
PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                       PyObject* src_obj, double alpha) {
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
}

PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
                                        PyObject* tensor_type, int dev_id) {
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
}
#endif // !_WIN32

void cuda_eager_scatter_launch(
    const Var* x, const Var* idx, const Var* src, Var* fresh_x,
    int dim, int ndim, bool is_add, bool x_pending_zero,
    int dtype_id, bool idx_is_i64
) {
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
        idx_is_i64 ? 1 : 0, is_add ? 1 : 0, dtype_id, dim,
        device_index_fault());
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
