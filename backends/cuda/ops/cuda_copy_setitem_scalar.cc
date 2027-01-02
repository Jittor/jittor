// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "core/var_slices.h"
#include "ops/binary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/getitem_op.h"
#include <algorithm>
#include <limits>

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

bool extract_scalar_array_op_double(ArrayOp* aop, double& out_val) {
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

bool try_cuda_eager_scalar_expr_setitem(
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

bool try_cuda_fast_setitem_scalar_fill(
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

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
