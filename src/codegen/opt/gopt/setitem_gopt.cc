// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <cstring>
#include "core/var.h"
#include "mem/allocator/foreign_allocator.h"
#include "ops/composite/setitem_op.h"
#include "ops/composite/getitem_op.h"
#include "ops/reindex_op.h"
#include "ops/op_register.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"

namespace jittor {

DECLARE_FLAG(int, keep_graph);

static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");

// add dependency b -> a
static inline void add_dependency(Node* a, Node* b) {
    // check dependency is not exist
    for (auto na : a->inputs()) {
        if (na == b) return;
    }
    a->add_inputs({b});
    // set -1 mean this is a control dependency edge
    {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        a->_inputs.back().mark_control();
    }
}

// Whether `op` belongs to a graph someone keeps to run again.
static inline bool is_kept_op(Node* op) {
    for (auto* out : op->outputs())
        if (out->var()->flag(VarFlags::_kept)) return true;
    return false;
}

static void share_root_and_offset(Var* v, Var*& root, size_t& offset) {
    root = v;
    offset = 0;
    int guard = 0;
    while (root && root->share_src && guard++ < 512) {
        offset += root->share_offset;
        root = root->share_src;
    }
}

// Adopt `src`'s storage (and storage-version token) onto `dst`, preserving
// externally observed version identity (e.g. Python `ctx.saved_tensors` tuples
// and `externally_visible` `.data` flags) and rebasing saved storage-version
// snapshots for `dst` and any pending downstream `share_src` views.
// Returns false without modifying `dst` if `dst` already published a distinct
// storage-version token that cannot safely be transferred onto `src`.
static bool adopt_storage_and_rebase_versions(
        Op* op, Var* src, Var* dst, int64 offset = 0,
        bool allow_transfer_dst_token = false,
        bool preserve_src_saved_version = false) {
    auto old_token = dst->peek_storage_version();
    // If `dst` already experienced a logical in-place mutation before
    // materialization (nonzero mutation counter), decline storage adoption so
    // `dst` keeps its published token and saved-version checks preserve the
    // pre-materialization mismatch.
    if (old_token && old_token->value.load(std::memory_order_relaxed) != 0)
        return false;
    auto src_token = src->peek_storage_version();
    if (old_token && old_token != src_token) {
        if (!allow_transfer_dst_token || src_token || src->is_sharing())
            return false;
        // `src` is an exclusively owned, unshared buffer whose storage-version
        // token has never been observed; transfer `dst`'s already-published
        // zero-version token (preserving its `identity`, `value == 0`, and
        // `externally_visible` flag) onto `src` so pending views and Python
        // `ctx.saved_tensors` tuples keep the exact same version token across
        // storage adoption.
        src->set_storage_version(old_token);
        rebase_saved_storage_versions(src);
    }
    const uint64 old_version = old_token
        ? old_token->value.load(std::memory_order_relaxed) : 0;
    dst->share_with(src, offset);
    auto live_token = dst->storage_version_token();
    if (old_token && live_token && old_token != live_token
            && old_token->externally_visible.load(std::memory_order_relaxed)) {
        live_token->externally_visible.store(true, std::memory_order_relaxed);
    }
    if (preserve_src_saved_version) {
        if (live_token != old_token)
            propagate_deferred_view_saved_versions(op, src, dst, old_token);
        return true;
    }
    if (!live_token) return true;
    const uint64 live_version = live_token->value.load(std::memory_order_relaxed);
    auto update_op = [&](Op* consumer, int64 var_id) {
        if (!consumer) return;
        for (auto& saved : consumer->saved_storage_versions) {
            if (saved.original_id != var_id) continue;
            // Only fill entries that had no token yet or still match the
            // untouched provisional token replaced by `share_with()`.
            if (!saved.token
                    || (old_token && saved.token == old_token && saved.version == old_version)) {
                saved.token = live_token;
                saved.version = live_version;
            }
        }
    };
    update_op(dst->input(), dst->id);
    for (Op* consumer : dst->outputs())
        update_op(consumer, dst->id);
    bool has_pending_view = false;
    for (Op* consumer : dst->outputs()) {
        for (Var* co : consumer->outputs()) {
            if (co && co->share_src == dst) {
                has_pending_view = true;
                break;
            }
        }
        if (has_pending_view) break;
    }
    if (!has_pending_view)
        return true;
    unordered_set<Var*> visited;
    vector<Var*> stack;
    visited.insert(dst);
    stack.push_back(dst);
    while (!stack.empty()) {
        Var* cur = stack.back();
        stack.pop_back();
        if (cur != dst) {
            update_op(cur->input(), cur->id);
            for (Op* consumer : cur->outputs())
                update_op(consumer, cur->id);
        }
        for (Op* consumer : cur->outputs()) {
            for (Var* out : consumer->outputs()) {
                if (!out || out->share_src != cur) continue;
                auto out_tok = out->peek_storage_version();
                // Preserve aliases that own an independent storage-version token
                // (e.g. deferred `.data`).
                if (out_tok && (!old_token || out_tok != old_token))
                    continue;
                if (out_tok && out_tok != live_token
                        && out_tok->externally_visible.load(std::memory_order_relaxed)) {
                    live_token->externally_visible.store(true, std::memory_order_relaxed);
                }
                if (out_tok != live_token)
                    out->set_storage_version(live_token);
                if (visited.insert(out).second)
                    stack.push_back(out);
            }
        }
    }
    return true;
}

// Any live storage alias in the share ring or external VarStorage pin (such as
// `.data`, DLPack, FetchOp, or async storage copies) means reusing `input`'s
// allocation in place would silently mutate an aliased or exported buffer.
static bool has_shared_or_external_storage(Var* input, Op* writer) {
    // Externally owned zero-copy allocations (e.g. `from_dlpack(..., copy=False)`)
    // install `ForeignAllocator` with null `storage` and `share_next` while the
    // external producer still observes those bytes; never reuse them in place.
    if (input->is_finished() && input->allocator
            && dynamic_cast<ForeignAllocator*>(input->allocator))
        return true;
    const bool needs_lock =
        async_exec_inflight.load(std::memory_order_acquire) != 0
        || atomic_load_acquire_ptr(&input->share_next) != nullptr
        || atomic_load_acquire_ptr(&input->storage) != nullptr;
    if (!needs_lock) return false;
    std::lock_guard<std::mutex> lock(share_ring_mutex());
    uint32_t expected_refs = 1;
    if (input->share_next != nullptr) {
        // Outside step capture, any live alias in the share ring blocks reuse.
        // For step-capture state (`capture_owners > 0`), kept-graph writeback
        // aliases are adopted before replay and may be overwritten in place,
        // provided no non-kept alias, pending non-kept reader, or external
        // VarStorage pin exists.
        if (!input->capture_owners) return true;
        for (Var* alias = input->share_next; alias && alias != input; alias = alias->share_next) {
            if (!alias->flag(VarFlags::_kept)) return true;
            for (Op* reader : alias->outputs()) {
                if (reader == writer || reader->flag(OpFlags::_no_input_storage)) continue;
                for (Var* out : reader->outputs()) {
                    if (!out->is_finished() && out->liveness.pending.active()
                            && !out->flag(VarFlags::_kept))
                        return true;
                }
            }
            ++expected_refs;
        }
    }
    if (input->storage && input->storage->ref_count() > expected_refs) return true;
    return false;
}

static void setitem_inplace(SetitemOp* op) {
    // LOGir << "in setitem_inplace";
    auto input = op->inputs().front();
    // In a kept graph a finished base (including one produced by constant
    // folding) is not initialized again. Aliasing a reducing update to that
    // base would feed each replay the previous result instead of the original
    // values. ArrayOp staging is also single-use, even when its node is kept.
    if (keep_graph && op->op != ns_void && (input->is_finished()
            || (input->input() && input->input()->is_op(op_ids::array()))))
        return;
    // Reverse-BFS planning visits the tail of a chained slice-write sequence
    // (e.g. per-expert gradients writing slices 0..E-1 into one tensor) before
    // earlier links. Optimize earlier pending SetitemOps in the chain first so
    // disjoint-slice dependency lifting below sees them already inplaced.
    {
        vector<SetitemOp*> chain;
        for (Var* cur = input; cur && chain.size() < 256; ) {
            Op* cur_op = cur->input();
            if (!cur_op || !cur_op->is_op(op_ids::setitem())
                    || !cur_op->flag(OpFlags::_has_gopt)
                    || cur_op->flags.get(NodeFlags::_queued_for_free))
                break;
            auto* si = static_cast<SetitemOp*>(cur_op);
            chain.push_back(si);
            if (si->inputs().size() == 0) break;
            cur = si->inputs().front();
        }
        for (int ci = (int)chain.size() - 1; ci >= 0; --ci) {
            if (!chain[ci]->flag(OpFlags::_has_gopt)
                    || chain[ci]->flags.get(NodeFlags::_queued_for_free))
                continue;
            chain[ci]->set_flag(OpFlags::_has_gopt, 0);
            chain[ci]->graph_optimize();
        }
    }
    int owners = input->liveness.forward.count();
    int consumers = input->outputs().size();
    // State a step capture replays is owned by the capture's record too, and
    // read by its kept graph. Neither needs the bytes left as they are: before
    // the graph runs again the capture takes over whatever its holder holds
    // (`_adopt`), which after this write is this very buffer. Counting them
    // made every update outside the capture -- a KV cache reset and the
    // prompt's writes between two decode replays -- allocate a whole second
    // cache beside the one the capture keeps.
    if (input->capture_owners) {
        owners -= input->capture_owners;
        for (auto* consumer : input->outputs())
            if (consumer != op && is_kept_op(consumer)) consumers--;
    }
    auto input_op = input->input();
    if (!input->is_finished() && !input->holder && input_op
            && !input->flag(VarFlags::_kept)) {
        // `build_exec_plan` temporarily holds every pending Var in the batch
        // via `planning_hold` (+1 forward liveness), and a forward-live
        // non-stop-grad producer also propagates +1 forward liveness onto
        // `input`. When no external holder or VarPtr retains `input`, it is
        // safe to share its buffer in place (e.g. chained slice/split backward).
        int internal_owners = 1;
        if (!input_op->is_stop_grad() && input_op->liveness.forward.active())
            internal_owners += 1;
        if (owners == internal_owners)
            owners = 0;
    }
    // Finished inputs are not held by `planning_hold`, so any remaining owner
    // (after subtracting step-capture records) is a live external holder or
    // VarPtr that must not be mutated by an out-of-place SetitemOp.
    const int max_owners = input->is_finished() ? 0 : 1;
    if (!(consumers == 1 &&
        owners <= max_owners &&
        (op->op == ns_void || op->op == ns_add || op->op == ns_subtract))) {
        return;
    }
    if (input_op) {
        // Never overwrite through a storage view producer (e.g. GetitemOp slice
        // view or expanded BroadcastToOp).
        if (input_op->is_storage_view())
            return;
        const bool is_setitem_producer = input_op->is_op(op_ids::setitem());
        if (is_setitem_producer) {
            // Chained SetitemOps legitimately share storage with an exclusively
            // owned root (e.g. make_empty -> setitem -> setitem). Validate in
            // O(1) inductively (earlier SetitemOps in the chain were optimized
            // above) so arbitrarily long chains (400+ grad_into links) retain
            // single-buffer reuse without quadratic walks.
            Var* prev = atomic_load_acquire_ptr(&input->share_src);
            if (prev) {
                if (input_op->inputs().size() == 0 || prev != input_op->input(0))
                    return;
                if (!atomic_load_acquire_ptr(&prev->share_src)) {
                    if (prev->grad_hook)
                        return;
                    Op* prev_op = prev->input();
                    if (prev_op && prev_op->is_storage_view())
                        return;
                    if (has_shared_or_external_storage(prev, op))
                        return;
                } else {
                    Op* prev_op = prev->input();
                    if (!prev_op || !prev_op->is_op(op_ids::setitem())
                            || prev_op->flag(OpFlags::_has_gopt))
                        return;
                }
            }
        } else {
            if (input->is_sharing())
                return;
            // make sure input op will not use input
            bool known_safe = input_op->type() == OpType::broadcast
                || input_op->inputs().size() == 0;
            if (!known_safe) {
                // A single-output non-view producer owning its own contiguous
                // buffer (e.g. matmul or elementwise gradient accumulation feeding
                // embedding grad_into / scatter-add) can safely share storage with
                // this SetitemOp when no other consumer or backward edge reads it.
                if (input_op->outputs().size() != 1
                        || input_op->is_op(get_op_id("clone"))
                        || input_op->is_op(get_op_id("tape"))
                        || input->storage_offset_bytes != 0
                        || !input->is_contiguous()
                        || input->flag(VarFlags::_needed_by_backward)
                        || !input_op->saved_storage_versions.empty())
                    return;
            }
        }
    }
    auto output = op->outputs().front();
    // return if output is already shared, input is non-contiguous, or input has
    // a grad_hook (whose replacement gradient may alias `output` and falsely
    // trigger a saved-storage-version error if `input` and `output` share a token).
    if (output->allocator || output->is_sharing() || !input->is_contiguous()
            || input->grad_hook) return;
    if (has_shared_or_external_storage(input, op)) return;
    if (!adopt_storage_and_rebase_versions(op, input, output, 0, true, false)) return;
    if (op->has_const_val) return;
    
    auto data = op->input(1);
    // if setitem requires type conversion, don't inplace
    if (data->dtype() != input->dtype())
        return;
    // Computing the value straight into the region replaces what was there;
    // the setitem then writes nothing. That is the assignment, not an `add`
    // or `subtract` into the region (which a slice's gradient accumulating
    // into the running gradient is), so only the output may alias for those.
    if (op->op != ns_void)
        return;

    input_op = input->input();

    if (input_op && input_op->inputs().size() == 1) {
        input_op = input_op->inputs().front()->input();
    }
    if (input_op && input_op->inputs().size() == 1) {
        input_op = input_op->inputs().front()->input();
    }

    VarSlices vs = op->vs;
    // Direct-to-destination RHS aliasing shares `data` into `dep_input`'s
    // storage; only allow it for a genuinely disposable, unheld, single-consumer
    // non-view temporary so later chained writes cannot clobber a caller-retained
    // RHS or another consumer. `data_op->saved_storage_versions` may be non-empty
    // under Torch-style autograd (including backward ops such as `cublas_matmul`
    // feeding axis-0 disjoint slice gradients); because `data` is not
    // `_needed_by_backward`, redirecting its output storage and rebasing `data`'s
    // own entry via `rebase_saved_storage_versions(data)` below leaves all of
    // `data_op`'s saved input-version checks intact.
    if (!(data->is_finished() == 0 && data->outputs().size() == 1))
        return;
    if (data->allocator || data->is_sharing() || data->holder
            || data->grad_hook
            || data->peek_storage_version()
            || data->storage_offset_bytes != 0 || !data->is_contiguous()
            || data->flag(VarFlags::_kept)
            || data->flag(VarFlags::_needed_by_backward)
            || has_shared_or_external_storage(data, op))
        return;
    auto data_op = data->input();
    static OpId tape_id = get_op_id("tape");
    if (!data_op || data_op->flag(OpFlags::_custom_flag)
            || data_op->is_storage_view()
            || data_op->is_op(tape_id)
            || data_op->outputs().size() != 1)
        return;
    int data_internal = 1;
    if (!data_op->is_stop_grad() && data_op->liveness.forward.active())
        data_internal += 1;
    if (data->liveness.forward.count() > data_internal)
        return;

    // The value is computed straight into the region it is written to, and
    // the setitem itself then writes nothing -- so this is only right when the
    // value covers the region exactly. The region was miscounted three ways:
    // dimensions past the last slice were left out, an open-ended first slice
    // (`x[:, :]`) counted its unfilled stop of 0, and an ellipsis counted 1.
    // A scalar value then went into the first element and nothing else:
    // `x[2] = 0.0`, `x[:, :] = 0.0` and `x[...] = 0.0` on an executed x left
    // the rest of the region as it was.
    auto in_shape = input->shape;
    int64 inplace_size = 1;
    for (int i = vs.n; i < (int)in_shape.size(); i++)
        inplace_size *= in_shape[i];
    for (int i = vs.n - 1; i > 0; --i) {
        VarSlice s = vs.slices[i];
        if (!(s.is_slice())) return;
        Slice ss = s.slice;
        if (!(ss.start == 0 && (ss.mask&2) && ss.step == 1))
            return;
        inplace_size *= in_shape[i];
    }
    
    // No slices at all is the whole input -- `transpose_view_source` builds
    // one to alias its root, and the gradient of that is this setitem. The
    // first slice used to be read regardless, past the end of an empty array,
    // and whatever lay there decided the offset or failed Slice::fill.
    int64 size = 0;
    VarSlice s;
    if (vs.n == 0) {
        s.set_ellipsis();
    } else {
        s = vs.slices[0];
        if (!(s.is_int() || s.is_slice())) return;
    }
    if (s.is_int()) {
        if (s.i < 0 || s.i >= in_shape[0]) return;
        size = s.i * (input->size / in_shape[0]);
    } else if (s.is_slice()) {
        Slice ss = s.slice;
        // we also need to check the first dim is continuous
        if (((ss.mask & 4) ? 1 : ss.step) != 1 || in_shape[0] < 0)
            return;
        ss.fill(in_shape[0]);
        if (ss.start < 0 || ss.stop < ss.start || ss.stop > in_shape[0]) return;
        size = in_shape[0] == 0 ? 0 : ss.start * (input->size / in_shape[0]);
        inplace_size *= ss.stop - ss.start;
    }
    if (inplace_size != data->num) {
        // A value broadcast into the region does not cover it.
        return;
    }
    // Walk back past earlier inplace SetitemOps on the same root buffer whose
    // written byte ranges are strictly disjoint from [size, size + data->size).
    // That removes false serialization between disjoint slice producers (e.g.
    // per-expert weight gradients writing disjoint rows of a 3D grad tensor),
    // letting each producer run while its activations are still hot in L2.
    // `op` itself still takes `input` as input(0), so readers of the final
    // tensor still wait for every slice write.
    Var* dep_input = input;
    const size_t cur_lo = static_cast<size_t>(size);
    const size_t cur_hi = cur_lo + static_cast<size_t>(data->size);
    for (int hop = 0; hop < 256; ++hop) {
        Op* prev_op = dep_input->input();
        if (!prev_op || !prev_op->is_op(op_ids::setitem())) break;
        auto* prev_si = static_cast<SetitemOp*>(prev_op);
        if (prev_si->op != ns_void || prev_si->has_const_val
                || !prev_si->ns.get(GetitemOp::_inplace)
                || prev_si->inputs().size() < 2
                || prev_si->outputs().size() != 1
                || prev_si->outputs().front() != dep_input)
            break;
        Var* prev_in = prev_si->input(0);
        Var* prev_data = prev_si->input(1);
        if (!prev_in || !prev_data || prev_in == data
                || prev_in->size != input->size
                || prev_in->dtype() != input->dtype()
                || dep_input->share_src != prev_in
                || dep_input->share_offset != 0)
            break;
        Var *prev_in_root = nullptr, *prev_data_root = nullptr;
        size_t prev_in_off = 0, prev_data_off = 0;
        share_root_and_offset(prev_in, prev_in_root, prev_in_off);
        share_root_and_offset(prev_data, prev_data_root, prev_data_off);
        if (prev_data_root != prev_in_root || prev_data_off < prev_in_off) break;
        const size_t prev_lo = prev_data_off - prev_in_off;
        const size_t prev_hi = prev_lo + static_cast<size_t>(prev_data->size);
        if (!(cur_hi <= prev_lo || prev_hi <= cur_lo)) break;
        dep_input = prev_in;
    }
    add_dependency(data->input(), dep_input->node());
    data->share_with(dep_input, size);
    rebase_saved_storage_versions(data);
    op->ns.set(GetitemOp::_inplace);
    // LOGir << input->shape << input->dtype() << data->shape << data->dtype() << vs << data->input();
    // LOGir << output;
}

static void getitem_inplace(GetitemOp* op) {
    // LOGir << "in getitem_inplace";

    auto in = op->inputs().front();
    auto ou = op->outputs().front();

    // return if out is already inplaced or input cannot be aliased contiguously
    if (ou->allocator || ou->is_sharing() || !in->is_contiguous() || in->num < 0)
        return;

    VarSlices vs = op->vs;
    auto in_shape = in->shape;

    for (int i = vs.n - 1; i > 0; --i) {
        VarSlice s = vs.slices[i];
        if (!(s.is_slice())) return;
        Slice ss = s.slice;
        if (!(ss.start == 0 && (ss.mask&2) && ss.step == 1))
            return;
    }
    
    // An empty index (see setitem_inplace) aliases the whole input.
    int64 size = 0;
    VarSlice s;
    if (vs.n == 0)
        s.set_ellipsis();
    else
        s = vs.slices[0];
    if (s.is_var() || s.is_str()) return;
    if (s.is_int()) {
        if (in_shape.size() == 0 || in_shape[0] <= 0) return;
        int64 idx = s.i < 0 ? s.i + in_shape[0] : s.i;
        if (idx < 0 || idx >= in_shape[0]) return;
        size = idx * (in->size / in_shape[0]);
    } else if (s.is_slice()) {
        if (in_shape.size() == 0 || in_shape[0] < 0) return;
        Slice ss = s.slice;
        if (((ss.mask & 4) ? 1 : ss.step) != 1) return;
        ss.fill(in_shape[0]);
        size = in_shape[0] == 0 ? 0 : ss.start * (in->size / in_shape[0]);
    }
    ASSERT(size>=0 && size<=in->size);
    if (!adopt_storage_and_rebase_versions(op, in, ou, size, false, true)) return;
    op->ns.set(GetitemOp::_inplace);
    // LOGir << "pass getitem_inplace";
    // LOGir << "inplace getitem" << vs << in->shape << ou->shape;
}

static bool slice_bounds(const VarSlice& s, int64 dim_size, int64& start, int64& stop) {
    if (!s.is_slice() || dim_size < 0) return false;
    Slice ss = s.slice;
    if (ss.mask == 7) {
        start = 0;
        stop = dim_size;
        return true;
    }
    int64 step = (ss.mask & 4) ? 1 : ss.step;
    if (step != 1)
        return false;
    ss.fill(dim_size);
    start = ss.start;
    stop = ss.stop;
    return stop >= start;
}

static bool full_slice(const VarSlice& s, int64 dim_size) {
    int64 start, stop;
    return slice_bounds(s, dim_size, start, stop) && start == 0 && stop == dim_size;
}

static int64 slice_len(const VarSlice& s, int64 dim_size) {
    int64 start, stop;
    if (!slice_bounds(s, dim_size, start, stop))
        return -1;
    return std::max((int64)0, stop - start);
}

static void getitem_contiguous_inplace(GetitemOp* op) {
    auto in = op->inputs().front();
    auto ou = op->outputs().front();
    if (ou->allocator || ou->is_sharing() || !in->is_contiguous() || in->num < 0)
        return;

    VarSlices vs = op->vs;
    auto in_shape = in->shape;
    if (vs.n != (int)in_shape.size())
        return;

    int last_non_full = -1;
    int64 stride = 1;
    int64 offset_elems = 0;
    for (int i = (int)in_shape.size() - 1; i >= 0; --i) {
        auto& s = vs.slices[i];
        if (s.is_var() || s.is_str() || s.is_none() || s.is_ellipsis())
            return;
        if (s.is_int()) {
            int64 v = s.i;
            if (v < 0) v += in_shape[i];
            if (v < 0 || v >= in_shape[i])
                return;
            offset_elems += v * stride;
            if (in_shape[i] != 1 && last_non_full < 0)
                last_non_full = i;
        } else if (s.is_slice()) {
            int64 start, stop;
            if (!slice_bounds(s, in_shape[i], start, stop))
                return;
            offset_elems += start * stride;
            if (!(start == 0 && stop == in_shape[i]) && last_non_full < 0)
                last_non_full = i;
        } else {
            return;
        }
        stride *= in_shape[i];
    }

    if (last_non_full < 0) {
        if (!adopt_storage_and_rebase_versions(op, in, ou, offset_elems * in->dsize(), false, true)) return;
        op->ns.set(GetitemOp::_inplace);
        return;
    }

    for (int i = 0; i < last_non_full; ++i) {
        auto& s = vs.slices[i];
        if (s.is_int())
            continue;
        if (!s.is_slice())
            return;
        if (slice_len(s, in_shape[i]) != 1)
            return;
    }
    for (int i = last_non_full + 1; i < (int)in_shape.size(); ++i) {
        if (!full_slice(vs.slices[i], in_shape[i]))
            return;
    }

    int64 offset = offset_elems * in->dsize();
    ASSERT(offset>=0 && offset<=in->size);
    if (!adopt_storage_and_rebase_versions(op, in, ou, offset, false, true)) return;
    op->ns.set(GetitemOp::_inplace);
}

void SetitemOp::graph_optimize() {
    // LOGir << "hello graph_optimize";
    setitem_inplace(this);
}

static bool all_fusable_consumers(Var* v) {
    if (v->_outputs.empty()) return false;
    for (Op* c : v->outputs()) {
        if (c->is_finished() || c->flags.get(NodeFlags::_queued_for_free) || is_kept_op(c))
            return false;
        auto t = c->type();
        if (t != OpType::element && t != OpType::reduce && t != OpType::broadcast)
            return false;
    }
    return true;
}

static void getitem_to_fusable_reindex(GetitemOp* op) {
    // Only lower on CUDA (where ReindexOp::check_bounds enforces device-side
    // bounds checks): CPU getitem enforces exact host-side IndexError checks.
    if (op->execution_backend() != BackendId::Cuda)
        return;
    auto has_control_inputs = [](const Op* node) {
        for (const auto& e : node->_inputs)
            if (e.is_control()) return true;
        return false;
    };
    // Never discard autograd boundaries (stop_grad / detach, frozen
    // requires_grad edge snapshots, saved storage versions for in-place
    // checks) or explicit control dependencies.
    if (op->storage_view || op->outputs().size() != 1 || op->ns.get(GetitemOp::_inplace)
            || op->flag(OpFlags::_custom_flag) || is_kept_op(op)
            || op->is_stop_grad()
            || op->flag(OpFlags::_requires_grad_disabled)
            || !op->saved_storage_versions.empty()
            || has_control_inputs(op))
        return;
    Var* in = op->inputs().front();
    Var* out = op->outputs().front();
    // Rebuilding `ReindexOp(in, idx)` re-snapshots input edge flags; bail out
    // if `in` now carries a reversible freeze or unrecorded-view bit that `op`
    // did not observe at construction time.
    if (in->flag(VarFlags::_requires_grad_disabled)
            || in->flag(VarFlags::_unrecorded_view))
        return;
    int nin = (int)in->shape.size();
    if (nin <= 0 || nin > 5 || !in->is_contiguous() || in->shape[0] <= 0 || out->num <= 0)
        return;
    if ((int)op->i_to_vs.size() != nin || op->i_to_vs[0] < 0 || op->i_to_o[0] != -1)
        return;
    const auto& s0 = op->vs.slices[op->i_to_vs[0]];
    if (!s0.is_var()) return;
    Var* idx = s0.var;
    if (!idx || !idx->is_contiguous() || idx->num <= 0 || idx->shape.size() != 1)
        return;
    if (idx->dtype() != ns_int32 && idx->dtype() != ns_int64)
        return;
    if (idx->flag(VarFlags::_requires_grad_disabled)
            || idx->flag(VarFlags::_unrecorded_view))
        return;
    if (op->first_oid_of_var != 0 || op->var_dim != 1 || (int)out->shape.size() != nin)
        return;
    for (int i = 1; i < nin; ++i) {
        if (op->i_to_vs[i] != -1 || op->i_to_o[i] < 0) return;
    }
    if (out->is_finished() || out->is_sharing() || out->allocator || out->mem_ptr
            || out->holder || out->flag(VarFlags::_kept) || out->flags.get(NodeFlags::_fetch)
            || out->autograd_alias != nullptr || out->_outputs.empty())
        return;

    const bool out_stopped = out->is_stop_grad();
    const bool out_req_disabled = out->flag(VarFlags::_requires_grad_disabled) != 0;
    const bool out_first_order = out->flag(VarFlags::_first_order_only) != 0;
    const auto op_amp = op->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits);
    const auto op_backend = op->requested_backend();
    const auto op_precision = op->float32_precision;
    Var* target_var = nullptr;
    int target_lead = 1;
    SmallVector<Op*, 3> folded_reshapes;
    if (all_fusable_consumers(out)) {
        target_var = out;
        target_lead = 1;
    } else {
        static OpId reshape_id = get_op_id("reshape");
        static OpId clone_id = get_op_id("clone");
        Var* cur = out;
        for (int hop = 0; hop < 3; ++hop) {
            // Do not bypass an intermediate var that owns a tensor grad hook,
            // recorded gradient shape, unrecorded-view bit, or stop-fuse mark.
            if (cur->grad_hook || cur->recorded_gradient_shape
                    || cur->flag(VarFlags::_unrecorded_view)
                    || cur->flag(VarFlags::_stop_fuse))
                break;
            if (cur->_outputs.size() != 1) break;
            Op* rop = cur->outputs().front();
            // Do not fold across stopped ops (such as `detach()` which builds
            // `CloneOp(x, detached=true)` with stop_grad on the Op), disabled
            // edge snapshots, saved storage versions, or differing AMP/precision.
            if ((!rop->is_op(reshape_id) && !rop->is_op(clone_id)) || rop->outputs().size() != 1
                    || rop->is_finished() || is_kept_op(rop)
                    || rop->flags.get(NodeFlags::_queued_for_free)
                    || rop->is_stop_grad()
                    || rop->flag(OpFlags::_requires_grad_disabled)
                    || !rop->saved_storage_versions.empty()
                    || rop->requested_backend() != op_backend
                    || rop->float32_precision != op_precision
                    || rop->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits) != op_amp
                    || has_control_inputs(rop))
                break;
            Var* r = rop->outputs().front();
            if (r->is_finished() || r->allocator || r->mem_ptr || r->holder
                    || r->flag(VarFlags::_kept) || r->flags.get(NodeFlags::_fetch)
                    || r->share_src != cur || r->share_offset != 0 || r->share_next
                    || r->is_stop_grad() != out_stopped
                    || (r->flag(VarFlags::_requires_grad_disabled) != 0) != out_req_disabled
                    || (r->flag(VarFlags::_first_order_only) != 0) != out_first_order
                    || r->flag(VarFlags::_unrecorded_view)
                    || r->autograd_alias != nullptr)
                break;
            folded_reshapes.push_back(rop);
            cur = r;
            int nr = (int)cur->shape.size();
            int lead = nr - (nin - 1);
            if (lead < 1 || nr > 6) continue;
            bool shape_ok = true;
            for (int d = 1; d < nin; ++d) {
                if (cur->shape[lead + d - 1] != in->shape[d]) {
                    shape_ok = false;
                    break;
                }
            }
            if (!shape_ok) continue;
            int64 lead_prod = 1;
            for (int d = 0; d < lead; ++d) lead_prod *= cur->shape[d];
            if (lead_prod == idx->num && all_fusable_consumers(cur)) {
                target_var = cur;
                target_lead = lead;
                break;
            }
        }
    }
    if (!target_var) return;

    string flat = "i0";
    for (int d = 1; d < target_lead; ++d) {
        flat = "(" + flat + ")*yshape" + S(d) + "+i" + S(d);
    }
    vector<string> indexes;
    indexes.reserve(nin);
    indexes.push_back("@e0(" + flat + ")");
    for (int d = 1; d < nin; ++d) {
        indexes.push_back("i" + S(target_lead + d - 1));
    }

    VarPtr rv = make_reindex(in, target_var->shape, move(indexes), 0.0, {}, {idx});
    auto* rop_new = static_cast<ReindexOp*>(rv->input());
    rop_new->set_flag(OpFlags::_prefer_32, op_amp, OpFlags::_amp_nbits);
    rop_new->wrap_neg = true;
    rop_new->check_bounds = true;
    if (target_var != out) {
        target_var->share_src = nullptr;
        target_var->share_offset = 0;
        target_var->storage_offset_bytes = 0;
    }
    rop_new->y = target_var;
    target_var->set_inputs({rop_new});
    rv->release_inputs();
    rop_new->_outputs[0].index = 0;
    // Detach the replaced GetitemOp (and any folded ReshapeOps) from their inputs
    // so weak_sync cannot pull the dead gather back into the execution batch.
    for (int i = (int)folded_reshapes.size() - 1; i >= 0; --i) {
        folded_reshapes[i]->release_inputs();
    }
    op->release_inputs();
}

void GetitemOp::graph_optimize() {
    // This optimize is still WIP
    // LOGir << "hello getitem graph_optimize";
    // setitem_grad_opt(this);
    // (void)getitem_inplace;
    getitem_inplace(this);
    getitem_contiguous_inplace(this);
    getitem_to_fusable_reindex(this);
}

}
