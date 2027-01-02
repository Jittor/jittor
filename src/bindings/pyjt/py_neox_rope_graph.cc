// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/broadcast_to_op.h"
#include <map>
#include <mutex>
#include <tuple>

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_fallback_rope_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

Op* pending_producer(Var* var) {
    return var->is_finished() ? nullptr : var->input();
}

Var* without_clones(Var* var) {
    static const OpId clone = get_op_id("clone");
    static const OpId contiguous = get_op_id("contiguous");
    while (auto* op = pending_producer(var)) {
        if ((!op->is_op(clone) && !op->is_op(contiguous)) || op->_inputs.empty()) break;
        if (!runtime_flag_no_grad() && (op->is_stop_grad() || var->is_stop_grad())) break;
        Var* in = op->input(0);
        if (!in || in->shape != var->shape || in->dtype() != var->dtype()) break;
        var = in;
    }
    return var;
}

Var* rope_factor_source(Var* factor, Var* source) {
    static const OpId clone = get_op_id("clone");
    while (factor != source) {
        auto* op = pending_producer(factor);
        if (!op || op->_inputs.empty())
            break;
        if (op->is_op(clone)) {
            if (!runtime_flag_no_grad() && op->is_stop_grad()) break;
            factor = op->input(0);
            continue;
        }
        if (op->is_op(op_ids::broadcast_to())) {
            auto* bcast = static_cast<BroadcastToOp*>(op);
            Var* src = op->input(0);
            if (src->shape.size() > factor->shape.size())
                break;
            uint32 inserted = bcast->bcast_mask & ~bcast->keepdims_mask;
            uint32 pad = static_cast<uint32>(factor->shape.size() - src->shape.size());
            if ((inserted >> pad) != 0)
                break;
            factor = src;
            continue;
        }
        break;
    }
    return factor;
}

const NanoVector* transpose_axes(Op* op) {
    if (auto* transpose = dynamic_cast<TransposeOp*>(op)) return &transpose->axes;
    if (auto* transpose = dynamic_cast<FuseTransposeOp*>(op)) return &transpose->axes;
    return nullptr;
}

Var* before_matching_transpose(Var* value, const NanoVector& axes) {
    auto* op = pending_producer(value);
    const auto* inner_axes = transpose_axes(op);
    return inner_axes && nano_vector_content_eq(*inner_axes, axes) && !op->_inputs.empty()
        ? op->input(0) : nullptr;
}

// Compute the 4D-padded extents of a rotation factor, collapsing any
// finished stride-0 broadcast dimensions (created by Phase 1 eager storage
// views on `Broadcast(finished_cos)`) without allocating until CodeOp build.
bool compute_rope_factor_extents(Var* factor, const NanoVector& q_shape,
                                 int64 out_extents[4], bool& needs_collapse) {
    needs_collapse = false;
    if (!factor || q_shape.size() != 4) return false;
    const int rank = static_cast<int>(factor->shape.size());
    if (rank <= 0 || rank > 4) return false;
    const bool is_fin = factor->is_finished();
    const bool can_collapse = is_fin && factor->mem_ptr
        && factor->allocator && !factor->borrowed_storage
        && !factor->flag(VarFlags::_is_swapped) && factor->num > 0;
    for (int i = 0; i < 4; ++i) out_extents[i] = 1;
    const int pad = 4 - rank;
    for (int i = 0; i < rank; ++i) {
        int64 ext = factor->shape[i];
        if (ext <= 0) return false;
        // Validate broadcast compatibility of the factor's actual shape against
        // q_shape before collapsing any stride-0 broadcast dimension.
        if (ext != 1 && ext != q_shape[pad + i]) return false;
        if (is_fin) {
            const int64 st = factor->storage_stride(i);
            // Reject negative strides and expanded stride-0 last axes upfront
            // so recover_eager_transposed_factor can never shrink the head dim.
            if (st < 0) return false;
            if (pad + i == 3 && ext > 1 && st == 0) return false;
            if (pad + i < 3 && can_collapse && ext > 1 && st == 0) {
                ext = 1;
                needs_collapse = true;
            }
        }
        out_extents[pad + i] = ext;
    }
    return true;
}

} // namespace

namespace indexing_rope_detail {

// Phase 1 eager storage views materialize `Transpose(Broadcast(finished_factor))`
// into a finished strided Var (clearing its producer op). Given an involution
// `axes`, invert the permutation and collapse stride-0 broadcast dimensions via
// a zero-copy Phase 2 VarStorage alias to recover the un-transposed factor.
VarPtr recover_eager_transposed_factor(Var* transposed, const NanoVector& axes) {
    const int rank = static_cast<int>(axes.size());
    if (!transposed || !transposed->is_finished() || !transposed->mem_ptr
            || !transposed->allocator || transposed->borrowed_storage
            || transposed->flag(VarFlags::_is_swapped)
            || transposed->num <= 0 || rank <= 0 || rank > 10
            || static_cast<int>(transposed->shape.size()) != rank)
        return {};
    int64 out_shape_arr[10];
    int64 out_stride_arr[10];
    for (int i = 0; i < rank; ++i) {
        const int src_ax = static_cast<int>(axes[i]);
        int64 ext = transposed->shape[src_ax];
        int64 st = transposed->storage_stride(src_ax);
        if (ext <= 0 || st < 0) return {};
        if (ext > 1 && st == 0) ext = 1;
        out_shape_arr[i] = ext;
        out_stride_arr[i] = st;
    }
    // Canonicalize unit-extent strides so contiguous factors report is_contiguous().
    int64 running = 1;
    for (int i = rank - 1; i >= 0; --i) {
        if (out_shape_arr[i] == 1) {
            out_stride_arr[i] = running;
        } else {
            running = out_stride_arr[i] * out_shape_arr[i];
        }
    }
    NanoVector out_shape, out_strides;
    for (int i = 0; i < rank; ++i) {
        out_shape.push_back(out_shape_arr[i]);
        out_strides.push_back(out_stride_arr[i]);
    }
    VarPtr vp(out_shape, transposed->dtype());
    vp->set_storage_strides(out_strides);
    if (vp->storage_span_bytes() <= 0
            || !materialize_shared_storage_alias(
                vp.ptr, transposed, /*rel_offset_bytes=*/0,
                /*share_version=*/true, /*inherit_placement=*/true))
        return {};
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (transposed->is_stop_grad()) vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

bool matches_validated_rope_extents(Var* v, const int64 expected[4]) {
    if (!v) return false;
    const int r = static_cast<int>(v->shape.size());
    if (r <= 0 || r > 4) return false;
    const int pad = 4 - r;
    for (int i = 0; i < pad; ++i)
        if (expected[i] != 1) return false;
    for (int i = 0; i < r; ++i)
        if (v->shape[i] != expected[pad + i]) return false;
    return true;
}

VarPtr collapse_eager_broadcast_factor(Var* factor) {
    if (!factor) return {};
    const int rank = static_cast<int>(factor->shape.size());
    if (rank <= 0 || rank > 4) return {};
    NanoVector identity;
    for (int i = 0; i < rank; ++i) identity.push_back(i);
    return recover_eager_transposed_factor(factor, identity);
}

} // namespace indexing_rope_detail

namespace compat_fast_detail {

VarPtr matching_rotate_half_slices_owned(Var* upper_raw, Var* lower_raw, int64 dim,
                                         Var* neg_outer, Op* neg_op) {
    constexpr int rank = 4;
    if (!upper_raw || !lower_raw || dim != rank - 1
            || upper_raw->shape.size() != rank || lower_raw->shape.size() != rank
            || upper_raw->shape != lower_raw->shape)
        return nullptr;
    const auto half = upper_raw->shape[dim];
    if (half <= 0 || lower_raw->shape[dim] != half) return nullptr;
    Var* upper = without_clones(upper_raw);
    Var* lower = without_clones(lower_raw);
    Op* upper_slice = pending_producer(upper);
    Op* lower_slice = pending_producer(lower);
    auto grad_chain_broken = [&](Var* src) -> bool {
        if (runtime_flag_no_grad() || src->is_stop_grad())
            return false;
        return (neg_outer && neg_outer->is_stop_grad())
            || upper_raw->is_stop_grad() || lower_raw->is_stop_grad()
            || (neg_op && neg_op->is_stop_grad())
            || upper->is_stop_grad() || lower->is_stop_grad()
            || (upper_slice && upper_slice->is_stop_grad())
            || (lower_slice && lower_slice->is_stop_grad());
    };
    // Physical share-ring recovery is strictly limited to no_grad when no async
    // executor batch is mutating rings, and holds share_ring_mutex() while
    // validating and acquiring an owning VarPtr to the recovered source.
    if (!upper_slice && !lower_slice
            && runtime_flag_no_grad()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && upper->is_finished() && lower->is_finished()
            && upper->mem_ptr && lower->mem_ptr
            && upper->dtype() == lower->dtype()) {
        const int64 elem_bytes = lower->dsize();
        const int64 half_bytes = half * elem_bytes;
        if (elem_bytes > 0
                && upper->storage_offset_bytes == lower->storage_offset_bytes + static_cast<size_t>(half_bytes)
                && static_cast<const char*>(upper->mem_ptr)
                    == static_cast<const char*>(lower->mem_ptr) + half_bytes) {
            std::lock_guard<std::mutex> ring_lock(share_ring_mutex());
            if (upper->allocator && upper->allocator == lower->allocator
                    && upper->allocation == lower->allocation
                    && lower->share_next) {
                int hops = 0;
                for (Var* cand = lower->share_next; cand && cand != lower && hops < 32;
                        cand = cand->share_next, ++hops) {
                    if (!cand->is_finished() || !cand->mem_ptr
                            || cand->flag(VarFlags::_execution_failed)
                            || cand->dtype() != lower->dtype()
                            || cand->shape.size() != rank
                            || cand->shape[dim] != 2 * half
                            || cand->storage_stride(dim) != 1
                            || cand->storage_offset_bytes != lower->storage_offset_bytes
                            || cand->mem_ptr != lower->mem_ptr)
                        continue;
                    bool match = true;
                    for (int axis = 0; axis < rank; ++axis) {
                        if (axis != dim
                                && (cand->shape[axis] != upper_raw->shape[axis]
                                    || cand->shape[axis] != lower_raw->shape[axis])) {
                            match = false;
                            break;
                        }
                        const auto stride = cand->storage_stride(axis);
                        if (lower->storage_stride(axis) != stride
                                || upper->storage_stride(axis) != stride) {
                            match = false;
                            break;
                        }
                    }
                    if (match)
                        return VarPtr(cand);
                }
            }
        }
        return nullptr;
    }
    if (!upper_slice || !lower_slice || upper_slice->_inputs.empty() || lower_slice->_inputs.empty())
        return nullptr;
    if (upper_slice->is_op(op_ids::getitem()) && lower_slice->is_op(op_ids::getitem())) {
        Var* source = lower_slice->input(0);
        if (source != upper_slice->input(0) || source->shape.size() != rank
                || source->shape[dim] != 2 * half || source->storage_stride(dim) != 1)
            return nullptr;
        if (grad_chain_broken(source))
            return nullptr;
        for (int axis = 0; axis < rank; ++axis) {
            if (axis != dim && source->shape[axis] != upper_raw->shape[axis]) return nullptr;
            const auto stride = source->storage_stride(axis);
            if (lower->storage_stride(axis) != stride || upper->storage_stride(axis) != stride)
                return nullptr;
        }
        const auto offset = source->storage_offset_bytes;
        if (lower->storage_offset_bytes != offset
                || upper->storage_offset_bytes != offset + half * source->dsize())
            return nullptr;
        return source;
    }
    if (upper_slice->is_op(op_ids::code()) && lower_slice->is_op(op_ids::code())) {
        auto* upper_code = static_cast<CodeOp*>(upper_slice);
        auto* lower_code = static_cast<CodeOp*>(lower_slice);
        if (upper_code->backend != "acl" || lower_code->backend != "acl")
            return nullptr;
        static const OpId clone_id = get_op_id("clone");
        static const OpId contiguous_id = get_op_id("contiguous");
        auto unwrap_copy = [&](Var* v) -> Var* {
            while (auto* op = pending_producer(v)) {
                if ((!op->is_op(clone_id) && !op->is_op(contiguous_id)) || op->_inputs.empty())
                    break;
                if (!runtime_flag_no_grad() && op->is_stop_grad())
                    break;
                v = op->input(0);
            }
            return v;
        };
        Var* source = unwrap_copy(lower_code->input(0));
        if (source != unwrap_copy(upper_code->input(0)) || source->shape.size() != rank
                || source->shape[dim] != 2 * half)
            return nullptr;
        if (grad_chain_broken(source))
            return nullptr;
        if (!runtime_flag_no_grad() && !source->is_stop_grad()
                && (lower_code->input(0)->is_stop_grad() || upper_code->input(0)->is_stop_grad()))
            return nullptr;
        for (int axis = 0; axis < rank - 1; ++axis) {
            if (source->shape[axis] != upper_raw->shape[axis]) return nullptr;
        }
        auto check_acl_slice = [&](const DataMap& d, int64 last_begin, int64 last_end) -> bool {
            auto eq = [&](const char* k, double expected) -> bool {
                auto it = d.find(k);
                return it != d.end() && it->second == expected;
            };
            if (!eq("acl_payload.SliceV2_op.op.536c6963655632", 1.0)
                    || !eq("acl_payload.SliceV2_op.fields", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.0.name.61786573", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.0.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.1.name.626567696e73", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.1.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.2.name.656e6473", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.2.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.3.name.7374657073", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.3.length", 4.0))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.0.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.0.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.1.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.2.lo", 2.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.3.lo", 3.0))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.1.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.0.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.1.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.2.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.3.lo", double(last_begin)))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.2.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.0.lo", double(source->shape[0]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.1.lo", double(source->shape[1]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.2.lo", double(source->shape[2]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.3.lo", double(last_end)))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.3.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.0.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.1.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.2.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.3.lo", 1.0))
                return false;
            return true;
        };
        if (check_acl_slice(lower_code->effective_data(), 0, half)
                && check_acl_slice(upper_code->effective_data(), half, 2 * half))
            return source;
    }
    return nullptr;
}

VarPtr matching_rotate_half_source_owned(Var* negative, Var* positive, int64 dim) {
    constexpr int rank = 4;
    if (!negative || !positive || dim != rank - 1
            || negative->shape.size() != rank || positive->shape.size() != rank
            || negative->shape != positive->shape)
        return nullptr;
    Var* neg_var = without_clones(negative);
    Op* negation = pending_producer(neg_var);
    if (!negation || !negation->is_op(op_ids::unary()) || negation->ns != ns_negative
            || negation->inputs().size() != 1 || negation->input(0)->shape != negative->shape)
        return nullptr;
    return matching_rotate_half_slices_owned(negation->input(0), positive, dim, negative, negation);
}

} // namespace compat_fast_detail

PyObject* rotate_half_source(PyObject* negative, PyObject* positive, int64 dim) {
    if (PyObject_TypeCheck(negative, &PyjtVarHolder.ht_type)
            && PyObject_TypeCheck(positive, &PyjtVarHolder.ht_type)) {
        VarPtr source = matching_rotate_half_source_owned(
            GET_RAW_PTR(VarHolder, negative)->var,
            GET_RAW_PTR(VarHolder, positive)->var, dim);
        if (source) {
            PyTensorFrontendScope scope(positive);
            return to_py_object<VarHolder*>(new VarHolder(std::move(source)));
        }
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope_cosine(PyObject* product, PyObject* source) {
    if (!PyObject_TypeCheck(product, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* original = GET_RAW_PTR(VarHolder, source)->var;
    auto* prod_var = GET_RAW_PTR(VarHolder, product)->var;
    if (!runtime_flag_no_grad() && !original->is_stop_grad() && prod_var->is_stop_grad())
        Py_RETURN_NONE;
    auto* multiply = pending_producer(prod_var);
    const auto* outer_axes = transpose_axes(multiply);
    if (outer_axes) {
        const auto& axes = *outer_axes;
        const int rank = axes.size();
        if (!rank || multiply->_inputs.empty()) Py_RETURN_NONE;
        for (int i = 0; i < rank; ++i) {
            const auto axis = axes[i];
            if (axis < 0 || axis >= rank || axes[axis] != i) Py_RETURN_NONE;
        }
        multiply = pending_producer(multiply->input(0));
    }
    if (!multiply || !multiply->is_op(op_ids::binary()) || multiply->ns != ns_multiply
            || multiply->inputs().size() < 2)
        Py_RETURN_NONE;
    Var* left = multiply->input(0);
    Var* right = multiply->input(1);
    VarPtr recovered_other;
    if (outer_axes) {
        Var* l_src = before_matching_transpose(left, *outer_axes);
        Var* r_src = before_matching_transpose(right, *outer_axes);
        if (l_src && r_src) {
            left = l_src;
            right = r_src;
        } else if (l_src && right->is_finished()) {
            if (rope_factor_source(l_src, original) != original) Py_RETURN_NONE;
            recovered_other = indexing_rope_detail::recover_eager_transposed_factor(right, *outer_axes);
            if (!recovered_other) Py_RETURN_NONE;
            left = l_src;
            right = recovered_other.ptr;
        } else if (r_src && left->is_finished()) {
            if (rope_factor_source(r_src, original) != original) Py_RETURN_NONE;
            recovered_other = indexing_rope_detail::recover_eager_transposed_factor(left, *outer_axes);
            if (!recovered_other) Py_RETURN_NONE;
            left = recovered_other.ptr;
            right = r_src;
        } else {
            Py_RETURN_NONE;
        }
    }
    left = rope_factor_source(left, original);
    right = rope_factor_source(right, original);
    if (!runtime_flag_no_grad() && !original->is_stop_grad() && multiply->is_stop_grad())
        Py_RETURN_NONE;
    Var* other = left == original ? right : right == original ? left : nullptr;
    if (other) {
        if (!runtime_flag_no_grad() && !other->is_stop_grad()
                && (prod_var->is_stop_grad() || multiply->is_stop_grad()))
            Py_RETURN_NONE;
        PyTensorFrontendScope scope(product);
        return to_py_object<VarHolder*>(new VarHolder(other));
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope(PyObject* x, PyObject* cos, PyObject* sin, PyObject* source_fn) {
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(cos, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(sin, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    auto* cosine = GET_RAW_PTR(VarHolder, cos);
    auto* sine = GET_RAW_PTR(VarHolder, sin);
    if (!runtime_flag_no_grad() && (holder->get_requires_grad() || cosine->get_requires_grad()
                    || sine->get_requires_grad()))
        Py_RETURN_NONE;

    Var* value = holder->var;
    const auto shape = value->shape;
    const auto dtype = value->dtype();
    if (shape.size() != 4 || (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32))
        Py_RETURN_NONE;
    for (int axis = 0; axis < 4; ++axis)
        if (shape[axis] <= 0) Py_RETURN_NONE;
    const auto width = shape[3];
    if (width % 2) Py_RETURN_NONE;
    // There is no matching source to stop at: walk through all identity
    // clones and broadcasts to get the original, smaller rotation factors.
    auto* c = rope_factor_source(cosine->var, nullptr);
    auto* s = rope_factor_source(sine->var, nullptr);
    if (c->dtype() != dtype || s->dtype() != dtype
            || c->shape.size() == 0 || c->shape.size() > 4
            || s->shape.size() == 0 || s->shape.size() > 4)
        Py_RETURN_NONE;
    int64 c_ext[4] = {1, 1, 1, 1};
    int64 s_ext[4] = {1, 1, 1, 1};
    bool collapse_c = false;
    bool collapse_s = false;
    if (!compute_rope_factor_extents(c, shape, c_ext, collapse_c)
            || !compute_rope_factor_extents(s, shape, s_ext, collapse_s))
        Py_RETURN_NONE;
    int64 factors[4] = {1, 1, 1, 1};
    bool collapsed_match = true;
    for (int axis = 0; axis < 4; ++axis) {
        if (c_ext[axis] != s_ext[axis]
                || (c_ext[axis] != 1 && c_ext[axis] != shape[axis])) {
            collapsed_match = false;
            break;
        }
        factors[axis] = c_ext[axis];
    }
    if (!collapsed_match) {
        // Fall back to exact uncollapsed shapes when only one factor has
        // stride-0 dims while the other is materialized at full shape.
        if (c->shape.size() != s->shape.size()) Py_RETURN_NONE;
        collapse_c = false;
        collapse_s = false;
        for (int axis = 0; axis < 4; ++axis) factors[axis] = 1;
        const int padding = 4 - c->shape.size();
        for (int axis = 0; axis < c->shape.size(); ++axis) {
            const auto extent = c->shape[axis];
            if (extent != s->shape[axis] || (extent != 1 && extent != shape[padding + axis]))
                Py_RETURN_NONE;
            factors[padding + axis] = extent;
        }
    }
    if (factors[3] != width) Py_RETURN_NONE;

    auto matching_axes = [](const NanoVector& axes) {
        return axes.size() == 4 && axes[0] == 0 && axes[1] == 2 && axes[2] == 1 && axes[3] == 3;
    };
    Var* producer_source = nullptr;
    bool transpose_view = false;
    bool permute_storage = false;
    if (!value->is_contiguous()) {
        auto* op = pending_producer(value);
        const auto* axes = transpose_axes(op);
        transpose_view = matching_axes(holder->transpose_view_axes());
        if (axes && matching_axes(*axes) && op->input(0)->shape.size() == 4)
            producer_source = op->input(0);
        const auto heads = shape[1], length = shape[2];
        permute_storage = !value->storage_offset_bytes && value->storage_stride(3) == 1
            && (heads == 1 || value->storage_stride(1) == width)
            && (length == 1 || value->storage_stride(2) == heads * width)
            && (shape[0] == 1 || value->storage_stride(0) == length * heads * width);
        if (!transpose_view && !producer_source && !permute_storage
                && (value->is_finished() || axes || (op && op->is_op(op_ids::reindex()))))
            Py_RETURN_NONE;
    }
    if (!source_fn || source_fn == Py_None) Py_RETURN_TRUE;

    if (auto cuda_build = indexing_rope_hooks().rope.build_neox_rope) {
        return cuda_build(
            x, holder, value, producer_source, transpose_view, permute_storage,
            c, collapse_c, cosine->var, s, collapse_s, sine->var, factors, source_fn);
    }

    // Non-CUDA backend execution (ROCm CodeEntrySlot / generic CodeOp path).
    VarPtr c_owner;
    if (collapse_c) {
        c_owner = indexing_rope_detail::collapse_eager_broadcast_factor(c);
        if (!c_owner || !indexing_rope_detail::matches_validated_rope_extents(c_owner.ptr, factors))
            Py_RETURN_NONE;
        c = c_owner.ptr;
    } else if (c != cosine->var) {
        c_owner = VarPtr(c);
    }
    VarPtr s_owner;
    if (collapse_s) {
        s_owner = indexing_rope_detail::collapse_eager_broadcast_factor(s);
        if (!s_owner || !indexing_rope_detail::matches_validated_rope_extents(s_owner.ptr, factors))
            Py_RETURN_NONE;
        s = s_owner.ptr;
    } else if (s != sine->var) {
        s_owner = VarPtr(s);
    }
    const NanoVector swap_heads_sequence{0, 2, 1, 3};
    PyTensorFrontendScope scope(x);
    unique_ptr<VarHolder> dense;
    if (transpose_view)
        dense.reset(holder->transpose_view_source());
    else if (!producer_source && permute_storage)
        dense.reset(holder->storage_permute(swap_heads_sequence));
    VarPtr source(dense ? dense->var : producer_source ? producer_source : value);
    const bool seq_major = dense != nullptr || producer_source != nullptr;
    using SourceKey = std::tuple<int64, bool, bool, bool, bool, bool>;
    const SourceKey key{width, dtype == ns_float32, seq_major,
                        factors[0] > 1, factors[1] > 1, factors[2] > 1};
    static PyObject* source_owner = nullptr;
    static std::map<SourceKey, const string*> sources;
    if (!source_owner) {
        Py_INCREF(source_fn);
        source_owner = source_fn;
    }
    const bool cacheable = source_fn == source_owner;
    auto found = cacheable ? sources.find(key) : sources.end();
    const string* code;
    if (found != sources.end()) {
        code = found->second;
    } else {
        if (!c_owner.ptr) c_owner = VarPtr(c);
        if (!s_owner.ptr) s_owner = VarPtr(s);
        PyObjHolder text(PyObject_CallFunction(source_fn, "Liiiii",
            static_cast<long long>(width),
            dtype == ns_float32, seq_major,
            factors[0] > 1, factors[1] > 1, factors[2] > 1));
        if (!text.obj) return nullptr;
        Py_ssize_t size;
        const char* bytes = PyUnicode_AsUTF8AndSize(text.obj, &size);
        if (!bytes) return nullptr;
        code = &code_source_token("", string(bytes, size));
        if (cacheable) {
            if (sources.size() >= 256) sources.clear();
            sources.emplace(key, code);
        }
    }
    VarPtr result;
#ifdef IS_ROCM
    if (source->placement.explicit_backend && source->placement.device.backend == BackendId::Rocm
            && cacheable) {
        using EntryKey = std::tuple<const string*, uint32, int, int, int>;
        static std::map<EntryKey, std::shared_ptr<CodeEntrySlot>> entries;
        static auto make_cached_code = op_constructor<VarPtr, NanoVector, NanoString,
            vector<Var*>&&, const string*, const string*, CodeScalars&&, DataMap&&,
            string&&, std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&,
            vector<string>&&, string&&, std::shared_ptr<CodeGradCache>,
            std::shared_ptr<const DataMap>>("code");
        EntryKey abi{code, uint32(dtype), int(source->shape.size()),
                     int(c->shape.size()), int(s->shape.size())};
        auto entry = entries.find(abi);
        if (entry == entries.end()) {
            if (entries.size() >= 256) entries.clear();
            entry = entries.emplace(abi, std::make_shared<CodeEntrySlot>()).first;
        }
        result = make_cached_code(shape, dtype, {source.ptr, c, s}, nullptr, code,
            {}, {}, "", entry->second, {}, "", {}, "", nullptr, nullptr);
    } else
#endif
    result = make_fallback_rope_code(shape, dtype, {source.ptr, c, s}, code, {}, "");
    unique_ptr<VarHolder> out(new VarHolder(std::move(result)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

} // namespace jittor
