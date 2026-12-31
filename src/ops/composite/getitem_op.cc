// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <climits>
#include "core/var.h"
#include "core/grad.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/index_bounds.h"
#include "ops/reindex_op.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#ifndef JIT
#include "runtime/async_exec.h"
#include "utils/stack_vector.h"
#endif

namespace jittor {

#ifndef JIT


static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_contiguous = op_constructor<VarPtr, Var*>("contiguous");
static auto make_copy = op_constructor<VarPtr, Var*>("copy");
static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");

DECLARE_RUNTIME_FLAG(bool, no_grad);

bool GetitemOp::can_read_broadcast_indices(const Var* x, const VarSlices& slices) {
    if (!runtime_flag_no_grad() || construction_target_backend(x) != BackendId::Rocm) return false;
    const Var* index = nullptr;
    for (int i = 0; i < slices.n; ++i) {
        if (!slices.slices[i].is_var()) continue;
        if (index) return false;
        index = slices.slices[i].var;
    }
    if (!index || index->num <= 0 || !index->storage_strides.size()
            || (index->dtype() != ns_int32 && index->dtype() != ns_int64)) return false;
    int64 compact_stride = 1;
    bool broadcast = false;
    for (int d = int(index->shape.size()) - 1; d >= 0; --d) {
        const int64 extent = index->shape[d];
        if (extent == 1) continue;
        const int64 stride = index->storage_stride(d);
        if (stride == 0) {
            broadcast = true;
            continue;
        }
        if (stride != compact_stride) return false;
        compact_stride *= extent;
    }
    return broadcast;
}

// During retained step capture a small dense row read on ROCm can fuse with
// elementwise consumers via checked ReindexOp instead of materializing a copy.
static VarPtr try_checked_rows(Var* x, const VarSlices& slices) {
    if (!runtime_flag_no_grad() || !state_capture_active() || construction_target_backend(x) != BackendId::Rocm
            || slices.n != 1 || !slices.slices[0].is_var()
            || x->shape.size() < 2 || x->shape[0] <= 0 || x->num <= 0 || x->num > INT_MAX || !x->is_contiguous()
            || x->storage_offset_bytes || !x->mem_ptr || !x->is_finished()) return nullptr;
    Var* ids = slices.slices[0].var;
    if (ids->shape.size() != 1 || ids->num < 1024 || ids->num > INT_MAX
            || (ids->dtype() != ns_int32 && ids->dtype() != ns_int64)
            || !ids->is_contiguous() || construction_target_backend(ids) != BackendId::Rocm
            || ids->device_id != x->device_id) return nullptr;
    const int64 bytes = x->num / x->shape[0] * x->dsize();
    if (bytes <= 0 || bytes > 32 || bytes % x->dsize() || ids->num * bytes > INT_MAX) return nullptr;
    NanoVector out_shape;
    out_shape.push_back(ids->num);
    vector<string> indexes;
    indexes.emplace_back("@e0(i0)");
    for (size_t d = 1; d < x->shape.size(); ++d) {
        out_shape.push_back(x->shape[d]);
        indexes.emplace_back("i" + S(d));
    }
    VarPtr out = make_reindex(x, out_shape, move(indexes), 0, {}, {ids});
    auto* rop = static_cast<ReindexOp*>(out->input());
    rop->check_bounds = true;
    rop->wrap_neg = true;
    out->set_stop_grad();
    return out;
}

GetitemOp::GetitemOp(Var* x, VarSlices&& slices)
    : vs(move(slices)), raw_vs(vs) {
    auto result = try_checked_rows(x, vs);
    if (result.ptr) {
        forward(move(result));
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_has_gopt);
    set_flag(OpFlags::_manual_set_vnbb);
    for (int i=0; i<vs.n; i++)
        if (vs.slices[i].is_var())
            vs.slices[i].var->set_flag(VarFlags::_needed_by_backward);
    create_output(nullptr, x->dtype());
}

GetitemOp::GetitemOp(Var* x, VarSlices&& slices, int _) 
    : vs(move(slices)), raw_vs(vs) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_has_gopt);
    set_flag(OpFlags::_custom_flag);
    set_flag(OpFlags::_grads);
    set_flag(OpFlags::_manual_set_vnbb);
    for (int i=0; i<vs.n; i++)
        if (vs.slices[i].is_var())
            vs.slices[i].var->set_flag(VarFlags::_needed_by_backward);
    create_output(nullptr, x->dtype());
    auto out2 = create_output(nullptr, x->dtype());
    out2->share_with(x);
    ns.data = _;
}

void infer_index_slices(Var* in, VarSlices& vs, int& first_oid_of_var, int& var_dim,
    StackVector<>& __restrict__ i_to_vs, 
    StackVector<>& __restrict__ i_to_o,
    StackVector<>& __restrict__ out_shape
) {
    auto in_shape = in->shape;
    auto nin = in_shape.size();
    i_to_vs.n = i_to_o.n = nin;
    out_shape.n = 0;

    int vid = 0;
    first_oid_of_var = -1;
    var_dim = 0;
    // NumPy/PyTorch advanced indexing rule: when two tensor indices are
    // separated by any basic index (slice, int, ellipsis, or None), the
    // broadcast advanced dimensions are placed at the front (axis 0).
    int first_var_slice = -1, last_var_slice = -1;
    bool separated_var_slices = false;
    for (int k = 0; k < vs.n; k++) {
        if (vs.slices[k].is_var()) {
            var_dim = std::max(var_dim, vs.slices[k].var->shape.size());
            if (first_var_slice == -1) first_var_slice = k;
            last_var_slice = k;
        }
    }
    if (first_var_slice >= 0 && last_var_slice > first_var_slice) {
        for (int k = first_var_slice + 1; k < last_var_slice; k++) {
            if (!vs.slices[k].is_var()) {
                separated_var_slices = true;
                break;
            }
        }
    }
    if (separated_var_slices) {
        first_oid_of_var = 0;
        for (int j = 0; j < var_dim; j++)
            out_shape.push_back(1);
    }
    for (int i=0; i<nin; i++) {
        if (vid >= vs.n) {
            // i i i 
            // | | |
            // v v v --> overflow
            // s s
            i_to_vs[i] = -1;
            i_to_o[i] = out_shape.size();
            out_shape.push_back(in_shape[i]);
            continue;
        }
        auto& s = vs.slices[vid];
        if (s.is_var()) {
            // i --> s ---> o
            //       + ---> o
            // var maybe multiple dims
            if (first_oid_of_var == -1) {
                for (int i=0; i<vs.n; i++)
                    if (vs.slices[i].is_var())
                        var_dim = std::max(var_dim, vs.slices[i].var->shape.size());
                first_oid_of_var = out_shape.size();
                for (int j=0; j<var_dim; j++) {
                    out_shape.push_back(1);
                }
            }
            i_to_vs[i] = vid++;
            i_to_o[i] = -1;
            auto iv = s.var;
            auto iv_shape = iv->shape;
            auto niv = iv_shape.size();
            for (int j=0; j<niv; j++) {
                auto iv_shape_j = iv_shape[niv-j-1];
                auto& out_shape_j = out_shape[first_oid_of_var+var_dim-j-1];
                if (out_shape_j >= 0 && iv_shape_j >= 0) {
                    USER_CHECK(out_shape_j == iv_shape_j || out_shape_j == 1 || iv_shape_j == 1) << "Shape not match " >> out_shape_j >> "!="
                        >> iv_shape_j << "data shape:" << in_shape <<
                        "slice shape:" << iv_shape;
                    if (out_shape_j == 1)
                        out_shape_j = iv_shape_j;
                } else if (out_shape_j == 1) {
                    out_shape_j = iv_shape_j;
                } else if (iv_shape_j != 1) {
                    if (out_shape_j == 0 || iv_shape_j == 0)
                        out_shape_j = 0;
                    else
                        out_shape_j = -std::max(std::abs(out_shape_j), std::abs(iv_shape_j));
                }
            }
        } else
        if (s.is_ellipsis()) {
            auto remain_slice = vs.n-vid-1;
            for (int i=vid+1; i<vs.n; i++)
                if (vs.slices[i].is_none())
                    remain_slice--;
            auto remain_idims = nin-i;
            auto ellipsis_size = remain_idims - remain_slice;
            USER_INDEX_CHECK(ellipsis_size>=0) << "too many indices after the ellipsis for tensor of dimension" << nin;
            for (int j=0; j<ellipsis_size; j++) {
                i_to_vs[i+j] = -1;
                i_to_o[i+j] = out_shape.size();
                out_shape.push_back(in_shape[i+j]);
            }
            vid ++;
            i += ellipsis_size-1;
        } else
        if (s.is_none()) {
            i--;
            out_shape.push_back(1);
            vid++;
            continue;
        } else
        if (s.is_int()) {
            i_to_vs[i] = vid++;
            i_to_o[i] = -1;
            auto in_shape_i = in_shape[i];
            if (in_shape_i >= 0) {
                auto& v = s.slice.start;
                auto index = v;
                if (v<0) v += in_shape_i;
                USER_INDEX_CHECK(v>=0 && v<in_shape_i) << "index" << index
                    << "is out of bounds for dimension" << i << "with size" << in_shape_i;
            }
        } else 
        if (s.is_str()) {
            i_to_vs[i] = vid++;
            i_to_o[i] = -1;
        } else {
            // slice
            auto& slice = s.slice;
            auto in_shape_i = in_shape[i];
            auto out_shape_j = in_shape_i;
            if (slice.mask == 7) {
                // slice is a[::]
                // start, stop, step is not filled
                vid++;
                i_to_vs[i] = -1;
                i_to_o[i] = out_shape.size();
                out_shape.push_back(out_shape_j);
            } else {
                i_to_vs[i] = vid++;
                i_to_o[i] = out_shape.size();
                if (in_shape_i >= 0) {
                    slice.fill(in_shape_i);
                    if (slice.step > 0) {
                        if (slice.stop <= slice.start)
                            out_shape_j = 0;
                        else
                            out_shape_j = (slice.stop - slice.start - 1) / slice.step + 1;
                    } else {
                        if (slice.start <= slice.stop)
                            out_shape_j = 0;
                        else
                            out_shape_j = (slice.start - slice.stop - 1) / (-slice.step) + 1;
                    }
                }
                out_shape.push_back(out_shape_j);
            }
        }
    }
    if (first_oid_of_var >= 0) {
        bool nonempty_var_selection = true;
        for (int j = 0; j < var_dim; ++j)
            if (out_shape[first_oid_of_var + j] <= 0) nonempty_var_selection = false;
        if (nonempty_var_selection) {
            for (int i = 0; i < nin; ++i)
                if (i_to_vs[i] >= 0 && vs.slices[i_to_vs[i]].is_var())
                    USER_INDEX_CHECK(in_shape[i] != 0)
                        << "index is out of bounds for dimension" << i << "with size 0";
        }
    }
    while (vid < vs.n) {
        auto& s = vs.slices[vid++];
        if (s.is_none()) {
            out_shape.push_back(1);
        } else
            USER_INDEX_CHECK(s.is_ellipsis()) << "too many indices for tensor of dimension"
                << nin >> ": got" << vs << "for shape" << in->shape;
    }
}


void GetitemOp::infer_slices(StackVector<>& i_to_vs, StackVector<>& i_to_o,
                            StackVector<>& out_shape) {
    infer_index_slices(inputs().front(), vs, first_oid_of_var, var_dim,
                       i_to_vs, i_to_o, out_shape);
}

void GetitemOp::infer_shape() {
    if (raw_vs.n == vs.n) {
        for (int i = 0; i < vs.n; ++i)
            if (!vs.slices[i].is_var()) vs.slices[i] = raw_vs.slices[i];
    }
    auto in = inputs().front();
    auto out = outputs().front();
    auto in_shape = in->shape;
    auto nin = in_shape.size();

    StackVector<> i_to_vs(nin);
    StackVector<> i_to_o(nin);
    // shape return to use
    StackVector<> out_shape;
    infer_slices(i_to_vs, i_to_o, out_shape);
    bool known_shape = !in->has_dynamic_shape();
    bool known_layout = known_shape && !in->has_unresolved_storage_layout();
    bool has_dyn_var_slice = false;
    for (int i=0; i<vs.n && !has_dyn_var_slice; ++i) {
        if (vs.slices[i].is_var() && vs.slices[i].var->has_dynamic_shape())
            has_dyn_var_slice = true;
    }
    pending_dynamic_infer = !known_layout || has_dyn_var_slice;
    storage_view = outputs().size() == 1 && known_layout && !has_dyn_var_slice;
    vector<int64> storage_steps(out_shape.size(), 0);
    int64 storage_offset = 0;
    for (int i=0; i<nin && storage_view; ++i) {
        const int vid = i_to_vs[i], oid = i_to_o[i];
        if (vid < 0) {
            storage_steps[oid] = in->storage_stride(i);
        } else {
            const auto& slice = vs.slices[vid];
            if (slice.is_int()) storage_offset += slice.i * in->storage_stride(i);
            else if (slice.is_slice() && slice.slice.step > 0) {
                storage_offset += slice.slice.start * in->storage_stride(i);
                storage_steps[oid] = slice.slice.step * in->storage_stride(i);
            } else storage_view = false;
        }
    }
    
    if (storage_view) {
        // Assign PyTorch-compatible unsqueeze strides to inserted None axes:
        // stride = in->storage_stride(cur_dim) * in_shape[cur_dim] if cur_dim < nin else 1.
        int cur_dim = 0, out_idx = 0;
        for (int vid = 0; vid < vs.n; ++vid) {
            const auto& s = vs.slices[vid];
            if (s.is_none()) {
                if (out_idx < (int)storage_steps.size()) {
                    storage_steps[out_idx] = (cur_dim < nin)
                        ? (in->storage_stride(cur_dim) * in_shape[cur_dim])
                        : 1;
                }
                out_idx++;
            } else if (s.is_ellipsis()) {
                int remain_slice = vs.n - vid - 1;
                for (int k = vid + 1; k < vs.n; ++k)
                    if (vs.slices[k].is_none()) remain_slice--;
                int ell_sz = (nin - cur_dim) - remain_slice;
                if (ell_sz > 0) {
                    cur_dim += ell_sz;
                    out_idx += ell_sz;
                }
            } else if (s.is_int()) {
                cur_dim++;
            } else if (s.is_slice()) {
                cur_dim++;
                out_idx++;
            }
        }
    }

    // A strided view has to carry its strides, and the packed NanoVector holds
    // 64 bits: slicing dim 2 of a `[1, 3, 28, 288, 1024]` video tensor (what the
    // H3 VAE decodes into) needs 80, and the overflow check rejects that rather
    // than truncating. Falling back to a copy keeps the values and costs one
    // materialization; failing here made the decode impossible. It has to be
    // decided before the loop below, which reads it.
    if (storage_view && !NanoVector::fits(storage_steps)) storage_view = false;

    // this will cause save checkpoint failed.
    // if (out_shape.n == 0)
    //     out->set_flag(VarFlags::_is_scalar);
    // optimized shape (each dim is a loop var)
    StackVector<> o_shape;
    int fov = -1;
    if (first_oid_of_var == 0 && var_dim > 0) {
        fov = 0;
        for (int j = 0; j < var_dim; j++)
            o_shape.push_back(out_shape[j]);
    }
    for (int i=0; i<nin; i++) {
        auto& vid = i_to_vs[i];
        auto& oid = i_to_o[i];
        if (oid>=0) {
            auto os = out_shape[oid];
            // Consecutive implicit dims collapse into a single loop, which then
            // walks the *flattened* extent while the index expansion still uses
            // the group's first stride (`iid@d = i_loop`, `+ iid@d*istride@d`).
            // That is only the right address for a group whose members are
            // contiguous in memory, so a copy -- the case where the loop
            // actually runs -- has to keep its dims apart: `[1,3,16,64,128]`
            // sliced on dim 2 walked to roughly 1M elements of a 393216-element
            // tensor and faulted the context.
            if (storage_view && vid==-1 && i && i_to_vs[i-1]<0) {
                vid = -2;
                o_shape.back() *= os;
            } else
                o_shape.push_back(os);
            oid = o_shape.size()-1;
        } else {
            auto& s = vs.slices[vid];
            if (s.is_var() && fov == -1) {
                fov = o_shape.size();
                for (int i=0; i<var_dim; i++)
                    o_shape.push_back(out_shape[first_oid_of_var+i]);
            }
        }
    }
    first_oid_of_var = fov;

    out->set_shape(out_shape.to_nano_vector());
    if (storage_view) {
        out->set_storage_strides(storage_steps);
        auto old_token = out->peek_storage_version();
        out->share_with(in, storage_offset * in->dsize());
        if (!out->_outputs.empty() && out->peek_storage_version() != old_token)
            propagate_deferred_view_saved_versions(this, in, out, old_token);
    }
    if (!out_shape.size()) out->set_flag(VarFlags::_is_scalar);

    this->i_to_vs = i_to_vs.to_nano_vector();
    this->i_to_o = i_to_o.to_nano_vector();
    this->o_shape = o_shape.to_nano_vector();
    if (outputs().size() > 1) {
        auto out2 = output(1);
        out2->set_shape(in->shape);
        if (known_layout) {
            out2->storage_strides = in->storage_strides;
            auto old_tok2 = out2->peek_storage_version();
            out2->share_with(in);
            if (!out2->_outputs.empty() && out2->peek_storage_version() != old_tok2)
                propagate_deferred_view_saved_versions(this, in, out2, old_tok2);
        }
    }

    LOGV(999) << "\ni_to_vs:" << i_to_vs
        << "\ni_to_o:" << i_to_o
        << "\no_shape:" << o_shape;
}

// Neither native grad nor Torch grad consistently disables recording during
// first-order backward. Reindex's additive adjoint loses the sign of -0.
// Only bypass setitem for stopped values or an internal seed with no live
// differentiable source. Broadcast's second input only supplies the shape.
static bool slice_grad_is_first_order(Var* value) {
    if (runtime_flag_no_grad()) return true;
    while (!value->is_stop_grad()) {
        if (value->holder || value->grad_hook || value->is_finished()) return false;
        Op* producer = value->input();
        if (!producer) return false;
        if (producer->is_op(op_ids::array()))
            return value->flag(VarFlags::_is_constant) && !value->shape.size();
        if (producer->is_op(op_ids::broadcast_to())
                || (producer->is_op(op_ids::unary()) && producer->ns == ns_cast)) {
            value = producer->input(0);
        } else if (producer->is_op(op_ids::binary()) && producer->ns == ns_multiply
                && producer->input(0)->is_stop_grad()) {
            // Torch's detached grad_outputs times the implicit unit seed.
            value = producer->input(1);
        } else {
            return false;
        }
    }
    return true;
}

// Invert the forward basic slice before allocating a zero-filled accumulator.
// Use the uncollapsed axis map: infer_shape's loop map folds adjacent full
// axes and drops inserted singleton axes.
static VarPtr try_slice_grad_reindex(GetitemOp* op, Var* v, Var* out, Var* dout) {
    if (construction_target_backend(v) != BackendId::Cuda
            || construction_target_backend(dout) != BackendId::Cuda
            || v->device_id != dout->device_id || v->dtype() != dout->dtype() || !v->is_float()
            || v->num <= 0 || dout->num <= 0 || !v->shape.size() || !dout->shape.size()
            || op->needs_shape_reinfer() || v->has_unresolved_storage_layout()
            || dout->has_unresolved_storage_layout())
        return nullptr;

    // A memset plus a small scatter beats visiting every output element.
    // Strided seeds also save a dense copy. Round up without overflowing.
    const bool dense = dout->is_contiguous();
    const int divisor = dense ? 2 : 4;
    if (out->num < 1 + (v->num - 1) / divisor || !slice_grad_is_first_order(dout))
        return nullptr;

    for (int k = 0; k < op->raw_vs.n; ++k) {
        const auto& s = op->raw_vs.slices[k];
        if (s.is_slice()) {
            if (!(s.slice.mask & 4) && s.slice.step != 1) return nullptr;
        } else if (!s.is_int() && !s.is_none() && !s.is_ellipsis()) {
            return nullptr;
        }
    }

    VarSlices slices(op->raw_vs);
    StackVector<> slice_axis, out_axis, shape;
    int first_var, var_rank;
    infer_index_slices(v, slices, first_var, var_rank, slice_axis, out_axis, shape);
    if (shape.to_nano_vector() != dout->shape) return nullptr;

    // Each retained axis is a translation, each dropped axis is pinned to
    // one coordinate, and None axes stay at zero. Thus each dout element
    // has exactly one preimage, including in ReindexOp's additive adjoint.
    vector<string> indexes(shape.size(), "0"), overflow;
    bool inner_crop = false;
    int64 remaining = INT_MAX;
    for (int d = 0; d < slice_axis.size(); ++d) {
        const int k = slice_axis[d], j = out_axis[d];
        string coord = "i" + S(d);
        if (j < 0) {
            overflow.emplace_back(coord + "!=" + S(slices.slices[k].i));
            if (d) inner_crop = true;
            continue;
        }
        if (d && shape[j] != v->shape[d]) inner_crop = true;
        // Reindex computes the flat offset even for padded coordinates.
        // Bound those intermediate products for arbitrary strided views.
        if (dout->storage_strides.size() && v->shape[d] > 1) {
            const int64 stride = dout->storage_stride(j);
            if (stride > remaining / (v->shape[d] - 1)) return nullptr;
            remaining -= stride * (v->shape[d] - 1);
        }
        const int64 start = k < 0 ? 0 : slices.slices[k].slice.start;
        // Reindex checks the signed coordinate against dout's extent
        // before loading, so both ends pad with +0 without touching dout.
        indexes[j] = start ? "int64(" + coord + ")-" + S(start) : coord;
    }
    // A dense outer interval can already receive its producer directly
    // through setitem_inplace. Keep that path (including whole tensors).
    if (!inner_crop && dense) return nullptr;
    return make_reindex(dout, v->shape, move(indexes), 0, move(overflow), {});
}

static bool is_bijective_full_slice(const GetitemOp* op, const Var* v, const Var* out, const Var* dout) {
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return false;
    if (op->pending_dynamic_infer || op->needs_shape_reinfer() || op->_outputs.size() != 1)
        return false;
    if (!v || !out || !dout || v->has_dynamic_shape() || out->has_dynamic_shape()
            || dout->has_dynamic_shape())
        return false;
    const int nin = (int)v->shape.size();
    if (nin <= 0 || v->num <= 0 || out->num != v->num || dout->num != v->num
            || dout->shape != out->shape || (int)op->i_to_vs.size() != nin)
        return false;
    for (int k = 0; k < op->vs.n; ++k) {
        if (op->vs.slices[k].is_var() || op->vs.slices[k].is_str())
            return false;
    }
    for (int i = 0; i < nin; ++i) {
        const int vid = op->i_to_vs[i];
        if (vid < 0) continue;
        if (vid >= op->vs.n) return false;
        const auto& s = op->vs.slices[vid];
        if (s.is_int()) {
            if (v->shape[i] != 1) return false;
        } else if (s.is_slice()) {
            if (s.slice.mask == 7) continue;
            if (s.slice.step != 1 || s.slice.start != 0 || s.slice.stop != v->shape[i])
                return false;
        } else {
            return false;
        }
    }
    return true;
}

// `zeros` is a freshly created, unexposed `make_number(0, ...)` buffer owned
// solely by this gradient node. Sharing its storage with the `SetitemOp`
// output lets `SetitemOp` scatter directly into the zero-filled buffer
// (`op == ip`), skipping a duplicate full-size allocation and full-tensor copy.
static inline void try_share_fresh_zeros(Var* zeros, Var* gradient, Var* value) {
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return;
    if (zeros && gradient
            && !zeros->is_meta && !gradient->is_meta
            && zeros->num > 0 && !zeros->mem_ptr && !zeros->is_sharing()
            && zeros->is_contiguous()
            && !gradient->mem_ptr && !gradient->is_sharing()
            && !gradient->is_finished() && gradient->is_contiguous()
            && gradient->num == zeros->num && gradient->dtype() == zeros->dtype()
            && gradient->size == zeros->size && gradient->shape == zeros->shape
            && zeros != value && (!value || !zeros->shares_allocation_with(value)))
        gradient->share_with(zeros);
}

// Whether `dout` is an unshared, pending internal gradient owned solely by
// `grad()` for this output node. Returning a zero-alloc `make_reshape` alias
// is only safe when `dout` cannot be observed elsewhere (e.g. finished tensor,
// live Python holder from a hook or `grad_outputs`, established share ring,
// sibling fan-out consumer, or `out` itself being an active grad target/hook).
static inline bool has_external_grad_aliasing(const Var* var) {
    return !var || var->is_finished() || var->mem_ptr != nullptr
        || var->holder != nullptr || var->is_sharing()
        || var->share_prev != nullptr || var->share_next != nullptr
        || var->storage != nullptr || !var->_outputs.empty();
}

static inline bool is_exclusive_pending_grad(const Var* dout, Var* out) {
    if (!dout || dout->is_meta)
        return true;
    if (has_external_grad_aliasing(dout))
        return false;
    if (dout->liveness.backward.count() > 1)
        return false;
    if (out && (out->grad_hook
            || any_active_grad_target_ptrs({static_cast<int64>(reinterpret_cast<uintptr_t>(out))})))
        return false;
    return true;
}

VarPtr GetitemOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index)
        return nullptr;
    if (is_bijective_full_slice(this, v, out, dout)) {
        const bool dout_exclusive = is_exclusive_pending_grad(dout, out);
        VarPtr value = dout;
        if (value->dtype() != v->dtype()) value = make_unary(value, v->dtype());
        if (value->has_dynamic_shape() || value->has_unresolved_storage_layout() || !value->is_contiguous())
            value = make_contiguous(value);
        if (!value->is_meta && ((value.ptr == dout && !dout_exclusive)
                || has_external_grad_aliasing(value.ptr)))
            value = make_copy(value);
        return make_reshape(value, v->shape);
    }
    auto dx = try_slice_grad_reindex(this, v, out, dout);
    if (dx.ptr)
        return dx;
    auto zeros = make_number(0, v);
    for (int i=0; i<vs.n; i++)
        if (vs.slices[i].is_var()) {
            auto gradient = make_setitem(zeros, VarSlices(vs, true), dout, ns_add);
            try_share_fresh_zeros(zeros.ptr, gradient.ptr, dout);
            return gradient;
        }
    VarPtr value = dout;
    if (value->dtype() != zeros->dtype()) value = make_unary(value, zeros->dtype());
    auto gradient = make_setitem(zeros, VarSlices(vs, true), value, ns_void);
    try_share_fresh_zeros(zeros.ptr, gradient.ptr, value.ptr);
    return gradient;
}

VarPtr GetitemOp::grad_into(Var* acc, Var* dout) {
    VarPtr value = dout;
    if (value->dtype() != acc->dtype()) value = make_unary(value, acc->dtype());
    return make_setitem(acc, VarSlices(vs, true), value, ns_add);
}

void GetitemOp::grads(Var** dout, VarPtr* dins) {
    VarPtr x = dout[1];
    VarPtr y = dout[0];
    const bool fresh_zeros = !x;
    if (!x) {
        auto in = inputs().front();
        // Zero-initialize whenever allocating a fresh accumulator: earlier
        // split stages accumulate via ns_add when dout[1] is present, so
        // leaving uninitialized memory via make_empty would corrupt them.
        x = make_number(0, in);
    }
    if (!y) {
        y = make_number(0, outputs().front());
    }
    if (y->dtype() != x->dtype()) y = make_unary(y, x->dtype());
    dins[0] = make_setitem(x, VarSlices(vs, true), y, dout[1] ? ns_add : ns_void);
    if (fresh_zeros)
        try_share_fresh_zeros(x.ptr, dins[0].ptr, y.ptr);
}

bool GetitemOp::can_fast_cuda_gather() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (storage_view || outputs().size() != 1 || ns.get(GetitemOp::_inplace))
        return false;
    auto* in = inputs().front();
    auto* out = outputs().front();
    int nin = (int)in->shape.size();
    if (nin <= 0 || !in->is_contiguous() || in->shape[0] <= 0 || out->num <= 0)
        return false;
    if ((int)i_to_vs.size() != nin || i_to_vs[0] < 0 || i_to_o[0] != -1)
        return false;
    const auto& s0 = vs.slices[i_to_vs[0]];
    if (!s0.is_var()) return false;
    Var* idx = s0.var;
    if (!idx || !idx->is_contiguous() || idx->num <= 0) return false;
    if (idx->dtype() != ns_int32 && idx->dtype() != ns_int64) return false;
    if (first_oid_of_var != 0 || var_dim != (int)idx->shape.size()) return false;
    if ((int)out->shape.size() != var_dim + (nin - 1)) return false;
    for (int i = 1; i < nin; ++i) {
        if (i_to_vs[i] != -1 || i_to_o[i] < 0) return false;
    }
    return true;
#else
    return false;
#endif
}

void GetitemOp::run() {
    if (storage_view) return;
#if defined(IS_CUDA) && !defined(IS_COREX)
    auto* in = inputs().front();
    auto* out = outputs().front();
    if (out->num == 0) return;
    if (ns.get(GetitemOp::_inplace) && in->shares_allocation_with(out)) return;
    if (can_fast_cuda_gather()) {
        Var* idx = vs.slices[i_to_vs[0]].var;
        int64_t row_bytes = in->dsize();
        for (size_t i = 1; i < in->shape.size(); ++i) row_bytes *= in->shape[i];
        cuda_fast_gather_rows(
            in->mem_ptr, idx->mem_ptr, out->mem_ptr,
            in->shape[0], idx->num, row_bytes,
            idx->dtype() == ns_int64 ? 1 : 0,
            device_index_fault());
        return;
    }
#endif
}

// The two generated kernels consume the same axis map. Keep the key fields
// and their order identical, after any operation-specific prefix.
void append_index_slice_key(JK& jk, NanoString dtype, const VarSlices& slices,
                            int first_var_axis, int var_rank, const NanoVector& input_to_slice,
                            const NanoVector& input_to_output, const NanoVector& output_shape) {
    const int rank = input_to_slice.size();
    jk << "«Ti:" << dtype << "«IDIM=" << JK::hex(rank)
       << "«ODIM=" << JK::hex(output_shape.size());
    if (first_var_axis >= 0)
        jk << "«FOV=" << JK::hex(first_var_axis) << "«VD=" << JK::hex(var_rank);
    for (int i = 0; i < rank; ++i) {
        const auto iv = input_to_slice[i];
        const auto io = input_to_output[i];
        jk << "«IV" << JK::dec(i) << ':' << JK::sdec(iv);
        jk << "«IO" << JK::dec(i) << ':' << JK::sdec(io);
        if (iv < 0) continue;
        auto& v = slices.slices[iv];
        if (io >= 0) {
            ASSERT(v.is_slice());
            const auto step = v.slice.step;
            // Non-unit steps are runtime inputs to the generated kernel.
            jk << "«VS" << JK::dec(i) << ':' << JK::sdec(step >= -1 && step <= 1 ? step : 0);
        } else if (io == -1) {
            if (v.is_int()) {
                jk << "«VS" << JK::dec(i) << ":-1";
            } else if (v.is_str()) {
                jk << "«VS" << JK::dec(i) << ":-5";
                jk << "«VSS" << JK::dec(i) << ':' << v.get_str();
            } else {
                ASSERT(v.is_var());
                const auto& shape = v.var->shape;
                const int offset = var_rank - shape.size();
                uint mask = 0;
                for (int j = 0; j < shape.size(); ++j) {
                    const int axis = offset + j;
                    if (shape[j] == output_shape[first_var_axis + axis])
                        mask |= 1u << axis;
                }
                jk << "«VS" << JK::dec(i) << '=' << JK::hex(mask);
                jk << "«VST" << JK::dec(i) << ':' << v.var->dtype();
            }
        }
    }
}

void GetitemOp::jit_prepare(JK& jk) {
    if (execution_backend() == BackendId::Cuda && can_fast_cuda_gather())
        return;
    append_index_slice_key(jk, inputs().front()->dtype(), vs, first_oid_of_var, var_dim,
                           i_to_vs, i_to_o, o_shape);
}

#else // JIT

#pragma GCC diagnostic ignored "-Wunused-variable"

void GetitemOp::jit_run() {
    auto in = inputs().front();
    auto out = outputs().front();
    if (out->num == 0) return;
    if (ns.get(GetitemOp::_inplace) &&
        in->shares_allocation_with(out))
        return;

    @for(i, 0, ODIM, index_t oshape@i = o_shape[@i];)
    @if(ODIM>0,
        index_t ostride@{ODIM-1} = 1;
        @for(i, ODIM-2, -1, -1, index_t ostride@i = ostride@{i+1} * oshape@{i+1};)
    )
    Ti* op = out->ptr<Ti>();

    Ti* ip = in->ptr<Ti>();
    @for(i, 0, IDIM, index_t ishape@i = 
        @if(IV@i==-1,oshape@{IO@i},
        @if(IV@i==-2,1,in->shape[@i]));
    )
    @for(i, 0, IDIM, index_t istride@i = in->storage_stride(@i);)

    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i>=0, 
            index_t vstart@i = vs.slices[@{IV@i}].slice.start;
            index_t vstep@i = @if(VS@i==0,vs.slices[@{IV@i}].slice.step;,@{VS@i});
        )
    )
    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i<0, 
            @if(VS@i==-1,index_t vi@i = vs.slices[@{IV@i}].slice.start;);
        )
    )
    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i<0, 
            @if(VS@i>=0,
                VST@i* vp@i = vs.slices[IV@i].var->ptr<VST@i>();
                // Scalar index tensors have no strides and use vp[0] below.
                @if(VD>0,
                    index_t vs@i@@dim = vs.slices[IV@i].var->shape.size();
                    @for(j,0,VD,index_t vs@i@@s@j = @if((VS@i>>j)&1, vs.slices[IV@i].var->storage_stride(@j - (VD - vs@i@@dim)), 0);)
                )
            );
        )
    )
    
    

    // `oid` is the output's linear index, so every iteration writes its own
    // element and the nest collapses. The depth has to be a literal: a
    // `#pragma` line is not run through the template substitution (only the
    // `@if` around it is), and building it with `_Pragma` instead makes
    // KernelIR read it as a function definition and abort. The `JIT_cpu` guard
    // excludes host pragmas when a backend specializes this common body.
    // A gather does not vectorise either way, so the `if`
    // clause costs nothing here.
    @if(@is_def(JIT_cpu), IndexFault index_fault;, IndexFault* device_fault = device_index_fault();)
    @if(@is_def(JIT_cpu) && ODIM>0, index_t o_total = 1 @for(d, 0, ODIM, * oshape@d);)
    @if(@is_def(JIT_cpu) && ODIM==1, #pragma omp parallel for if(o_total >= 65536))
    @if(@is_def(JIT_cpu) && ODIM==2, #pragma omp parallel for collapse(2) if(o_total >= 65536))
    @if(@is_def(JIT_cpu) && ODIM==3, #pragma omp parallel for collapse(3) if(o_total >= 65536))
    @if(@is_def(JIT_cpu) && ODIM>=4, #pragma omp parallel for collapse(4) if(o_total >= 65536))
    @for(d, 0, ODIM, for (index_t i@d=0; i@d < oshape@d; i@d++)) {
        index_t oid = 0 @for(d, 0, ODIM, + i@d * ostride@d);
        @for(d, 0, IDIM, index_t iid@d = 
            @if(IV@d==-1, i@{IO@d},
            @if(IV@d==-2, 0,
            @if(IO@d!=-1, (i@{IO@d}*vstep@d+vstart@d),
            @if(VS@d==-1, vi@d,
            @if(VS@d==-5, VSS@d,
            @if(VS@d>=0,
                index_t(bounded_index(int64(vp@d[0 @for(j,0,VD,@if((VS@d>>j)&1, + i@{j+FOV} * vs@d@@s@j,))]), ishape@d, @d, @if(@is_def(JIT_cpu), &index_fault, device_fault)))
            , ??? ))))));
        )
        @for(d, 0, IDIM, if (iid@d < 0) iid@d += ishape@d;
        )
        auto iid = 0 @for(d, 0, IDIM,  + iid@d * istride@d);
        op[oid] = ip[iid];
    }
    // An index that arrived in a Var is the one kind the build-time checks never
    // saw, so the loop above clamped it and left the offender here. Raising
    // after the loop rather than inside it is not a compromise: the loop is an
    // OpenMP region on CPU and a kernel on CUDA, and neither can throw.
    //
    // Host only. The CUDA indexing pass takes `func->children.back()` to be the
    // loop nest, so a statement emitted after the loop is moved into the kernel
    // in the loop's place and rewritten as one (indexing_codegen.cc, which now
    // says so when it happens). The device does not need this: it records the
    // bad index in `device_fault` and traps there, in `index_bounds.h`.
    @if(@is_def(JIT_cpu),
    USER_INDEX_CHECK(!index_fault.bad()) << "index" << index_fault.index <<
        "is out of bounds for dimension" << index_fault.dim <<
        "with size" << index_fault.size;
    )
}
#endif // JIT

} // jittor
