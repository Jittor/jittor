#include "native_indexing_op_acl.h"
#include <limits>
#include "acl_jittor.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
#include "aclops/gather_scatter_op_acl.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/device_state.h"

namespace jittor {
namespace {

using acl_indexing::CopyPlan;
using acl_indexing::Selection;
using acl_indexing::SliceKind;
using acl_indexing::SliceSpec;

struct PreparedIndex {
    CopyPlan copies;
    bool skip_selection = false;
    bool skip_base = false;
};

string shape_of(const Var* value, std::vector<size_t>& shape) {
    if (!value->is_contiguous())
        return "ACL indexed-copy planner requires contiguous storage; use contiguous() before indexed copy";
    shape.clear();
    for (int axis = 0; axis < value->shape.size(); ++axis) {
        const auto size = value->shape[axis];
        if (size < 0) return "unresolved dynamic index dimension";
        shape.push_back(static_cast<size_t>(size));
    }
    size_t elements, bytes;
    if (!acl_indexing::product(shape, elements) ||
        !acl_indexing::multiply(elements, value->dtype().dsize(), bytes))
        return "tensor byte size overflow";
    if (value->num < 0 || value->size < 0 || elements != static_cast<size_t>(value->num) ||
        bytes != static_cast<size_t>(value->size)) return "inconsistent tensor size metadata";
    return {};
}

string selection_of(Var* input, const VarSlices& slices, Selection& selection) {
    std::vector<size_t> shape;
    auto reason = shape_of(input, shape);
    if (!reason.empty()) return reason;
    if (slices.n < 0 || (slices.n && !slices.slices)) return "invalid slice metadata";
    std::vector<SliceSpec> specs;
    specs.reserve(slices.n);
    for (int i = 0; i < slices.n; ++i) {
        const auto& slice = slices.slices[i];
        SliceSpec spec;
        if (slice.is_var()) spec.kind = SliceKind::Advanced;
        else if (slice.is_str()) spec.kind = SliceKind::Expression;
        else if (slice.is_none()) spec.kind = SliceKind::NewAxis;
        else if (slice.is_ellipsis()) spec.kind = SliceKind::Ellipsis;
        else if (slice.is_int()) {
            spec.kind = SliceKind::Integer;
            spec.start = slice.i;
        } else if (slice.is_slice()) {
            if (slice.slice.mask == 7) spec.kind = SliceKind::Full;
            else if (input->num == 0 && slice.slice.mask != 0) {
                // infer_slices intentionally leaves bounds unfilled on a
                // zero-size input axis. Its selection is empty for any step.
                if (!(slice.slice.mask & 4) && slice.slice.step <= 0)
                    return "zero or negative slice step is not implemented";
                spec.kind = SliceKind::Full;
            } else {
                if (slice.slice.mask != 0) return "slice metadata has not been normalized";
                spec.kind = SliceKind::Range;
                spec.start = slice.slice.start;
                spec.stop = slice.slice.stop;
                spec.step = slice.slice.step;
            }
        } else return "unknown slice variant";
        specs.push_back(spec);
    }
    return acl_indexing::make_selection(shape, specs, input->dtype().dsize(), selection);
}

uintptr_t address(const Var* value) {
    return reinterpret_cast<uintptr_t>(value->mem_ptr);
}

bool shared_full_storage(Var* left, Var* right) {
    return left->size == right->size && left->mem_ptr == right->mem_ptr &&
        left->shares_allocation_with(right);
}

string acl_storage(Var* value, int& device) {
    if (!value->size) return {};
    if (!value->mem_ptr || !value->allocator) return "indexing storage is not materialized";
    uintptr_t end;
    if (!acl_indexing::address_end(address(value), static_cast<size_t>(value->size), end))
        return "storage address range overflow";
    const auto location = allocation_device(value->allocator);
    if (location.backend != BackendId::Acl) return "native ACL indexing requires device-resident storage";
    if (device >= 0 && location.index != device) return "native ACL indexing requires one device";
    device = location.index;
    return {};
}

bool planned_share_info(const Var* v, const Var*& root, size_t& offset) {
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    offset = 0;
    int guard = 0;
    while (v && guard < 64) {
        Var* src = atomic_load_acquire_ptr(&v->share_src);
        if (!src) break;
        if (v->share_offset < 0) return false;
        const size_t step = static_cast<size_t>(v->share_offset);
        if (step > std::numeric_limits<size_t>::max() - offset) return false;
        offset += step;
        v = src;
        ++guard;
    }
    if (!v || atomic_load_acquire_ptr(&v->share_src) != nullptr) return false;
    if (v->storage_offset_bytes > std::numeric_limits<size_t>::max() - offset)
        return false;
    offset += v->storage_offset_bytes;
    root = v;
    return true;
}

bool same_planned_allocation(const Var* ra, const Var* rb) {
    return ra == rb || ra->shares_allocation_with(rb);
}

bool may_alias_pending(const Var* a, const Var* b) {
    if (!a || !b) return false;
    if (a == b || a->shares_allocation_with(b)) return true;
    const Var *ra = nullptr, *rb = nullptr;
    size_t oa = 0, ob = 0;
    if (!planned_share_info(a, ra, oa) || !planned_share_info(b, rb, ob)) return true;
    return same_planned_allocation(ra, rb);
}

bool planned_full_share(const Var* input, const Var* output) {
    const Var *ri = nullptr, *ro = nullptr;
    size_t oi = 0, oo = 0;
    return output->size == input->size
        && planned_share_info(input, ri, oi) && planned_share_info(output, ro, oo)
        && same_planned_allocation(ri, ro) && oi == oo;
}

string prepare_getitem(GetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->inputs().size() != 1 || op->outputs().size() == 0 || op->outputs().size() > 2)
        return "advanced or invalid getitem arity";
    auto* input = op->input(0);
    auto* output = op->output(0);
    if (input->dtype() != output->dtype()) return "getitem dtype mismatch";
    Selection selection;
    auto reason = selection_of(input, op->vs, selection);
    if (!reason.empty()) return reason;
    std::vector<size_t> shape;
    reason = shape_of(output, shape);
    if (!reason.empty()) return reason;
    reason = acl_indexing::make_get_plan(selection, shape, prepared.copies);
    if (!reason.empty()) return reason;
    if (!selection.elements && op->outputs().size() == 1) return {};
    int device = -1;
    if (!check_storage) {
        if (input->mem_ptr && input->allocator) {
            reason = acl_storage(input, device);
            if (!reason.empty()) return reason;
        }
        if (output->mem_ptr && output->allocator) {
            reason = acl_storage(output, device);
            if (!reason.empty()) return reason;
        }
        if (prepared.copies.elements) {
            const Var *ri = nullptr, *ro = nullptr;
            size_t oi = 0, oo = 0;
            const bool inplace_ok = op->ns.get(GetitemOp::_inplace)
                && planned_share_info(input, ri, oi) && planned_share_info(output, ro, oo)
                && same_planned_allocation(ri, ro)
                && acl_indexing::identical_mapping(prepared.copies, oi, oo);
            if (!inplace_ok && (output->share_src || output->share_next || may_alias_pending(input, output)))
                return "pending aliased getitem storage requires runtime address check";
        }
        if (op->outputs().size() == 2) {
            auto* original = op->output(1);
            reason = shape_of(original, shape);
            if (!reason.empty()) return reason;
            if (original->shape != input->shape || original->dtype() != input->dtype())
                return "getitem return_x metadata differs from its input";
            if (original->mem_ptr && original->allocator) {
                reason = acl_storage(original, device);
                if (!reason.empty()) return reason;
            }
            if (!planned_full_share(input, original)
                    && (original->share_src || original->share_next
                        || may_alias_pending(input, original) || may_alias_pending(output, original)))
                return "pending aliased getitem return_x storage requires runtime address check";
        }
        return {};
    }
    for (auto* value : {input, output}) {
        reason = acl_storage(value, device);
        if (!reason.empty()) return reason;
    }
    const auto& plan = prepared.copies;
    if (plan.elements) {
        prepared.skip_selection = op->ns.get(GetitemOp::_inplace) &&
            input->shares_allocation_with(output) &&
            acl_indexing::identical_mapping(plan, address(input), address(output));
        if (!prepared.skip_selection && acl_indexing::overlaps(
                address(input), 0, input->size,
                address(output), plan.target_offset, plan.target_end))
            return "overlapping getitem storage is not an exact shared view";
    }
    if (op->outputs().size() == 2) {
        auto* original = op->output(1);
        reason = shape_of(original, shape);
        if (!reason.empty()) return reason;
        if (original->shape != input->shape || original->dtype() != input->dtype())
            return "getitem return_x metadata differs from its input";
        reason = acl_storage(original, device);
        if (!reason.empty()) return reason;
        prepared.skip_base = shared_full_storage(input, original);
        if (!prepared.skip_base && input->size && acl_indexing::overlaps(
                address(input), 0, input->size, address(original), 0, original->size))
            return "overlapping getitem return_x storage";
        if (!prepared.skip_base && plan.elements && acl_indexing::overlaps(
                address(output), 0, output->size, address(original), 0, original->size))
            return "getitem outputs overlap without the original shared allocation";
    }
    return {};
}

string prepare_strided_grad_scatter_add(SetitemOp* op) {
    if (!op->acl_strided_grad_index || op->op != ns_add)
        return "ACL additive scatter requires proven gradient indices";
    if (op->inputs().size() != 3 || op->outputs().size() != 1)
        return "strided-gradient scatter requires base, value and index inputs";
    if (op->vs.n != 1 || !op->vs.slices[0].is_var() ||
        op->vs.slices[0].var != op->input(2) ||
        op->vs.slices[0].var != op->acl_strided_grad_index)
        return "strided-gradient scatter requires its proven dynamic index input";
    auto* base = op->input(0);
    auto* values = op->input(1);
    auto* index = op->input(2);
    auto* output = op->output(0);
    if (base != op->acl_strided_grad_base ||
        values != op->acl_strided_grad_values ||
        index != op->acl_strided_grad_index ||
        output != op->acl_strided_grad_output)
        return "strided-gradient scatter inputs changed after provenance was recorded";
    if (base->shape.size() != 1 || values->shape.size() != 1 ||
        index->shape.size() != 1 || output->shape != base->shape ||
        values->shape != index->shape || values->num != index->num)
        return "strided-gradient scatter requires matching one-dimensional tensors";
    if (base->dtype() != ns_float32 || values->dtype() != ns_float32 ||
        output->dtype() != ns_float32 || index->dtype() != ns_int64)
        return "strided-gradient scatter requires float32 data and int64 indices";
    for (auto* tensor : {base, values, index, output})
        if (!tensor->is_contiguous())
            return "strided-gradient scatter requires contiguous tensors";
    if (base->num <= 0 || index->num <= 0 || index->num != values->num)
        return "strided-gradient scatter requires nonempty consistent element counts";
    int device = -1;
    for (auto* tensor : {base, values, index, output}) {
        auto reason = acl_storage(tensor, device);
        if (!reason.empty()) return reason;
    }
    // Scatter Add reads the base, so require a fresh destination and prohibit
    // aliasing with any input. Strided views and batched constant slices
    // prove index bounds for this exact base before attaching the marker.
    for (auto* tensor : {base, values, index})
        if (output->shares_allocation_with(tensor))
            return "strided-gradient scatter output must not alias its inputs";
    if (base->num != output->num || op->acl_strided_grad_index_bound != base->num)
        return "strided-gradient scatter base/index bound differs";
    return {};
}

string prepare_setitem(SetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->op == ns_add && op->acl_strided_grad_index)
        return prepare_strided_grad_scatter_add(op);
    if (op->inputs().size() != 2 || op->outputs().size() != 1)
        return "advanced or invalid setitem arity";
    if (op->op != ns_void) return "native ACL setitem reduction is not implemented";
    auto* input = op->input(0);
    auto* value = op->input(1);
    auto* output = op->output(0);
    if (input->dtype() != output->dtype() || input->shape != output->shape)
        return "setitem output metadata differs from its input";
    Selection selection;
    auto reason = selection_of(input, op->vs, selection);
    if (!reason.empty()) return reason;
    if (selection.elements && value->dtype() != input->dtype())
        return "native ACL setitem requires an explicit value cast";
    std::vector<size_t> value_shape, output_shape;
    reason = shape_of(value, value_shape);
    if (!reason.empty()) return reason;
    reason = shape_of(output, output_shape);
    if (!reason.empty()) return reason;
    reason = acl_indexing::make_set_plan(selection, value_shape, prepared.copies);
    if (!reason.empty()) return reason;
    int device = -1;
    if (!check_storage) {
        for (auto* tensor : {input, value, output}) {
            if (tensor->mem_ptr && tensor->allocator) {
                reason = acl_storage(tensor, device);
                if (!reason.empty()) return reason;
            }
        }
        const bool full_share = planned_full_share(input, output);
        if (!full_share && (output->share_src || output->share_next || may_alias_pending(input, output)))
            return "pending aliased setitem output storage requires runtime address check";
        if (prepared.copies.elements) {
            const Var *ri = nullptr, *rv = nullptr;
            size_t oi = 0, ov = 0;
            const bool inplace_ok = op->ns.get(GetitemOp::_inplace)
                && planned_share_info(input, ri, oi) && planned_share_info(value, rv, ov)
                && same_planned_allocation(ri, rv)
                && acl_indexing::identical_mapping(prepared.copies, ov, oi);
            if (!inplace_ok && (may_alias_pending(value, input) || may_alias_pending(value, output)))
                return "pending aliased setitem value storage requires runtime address check";
        }
        return {};
    }
    for (auto* tensor : {input, output}) {
        reason = acl_storage(tensor, device);
        if (!reason.empty()) return reason;
    }
    prepared.skip_base = shared_full_storage(input, output);
    if (!prepared.skip_base && input->size && acl_indexing::overlaps(
            address(input), 0, input->size, address(output), 0, output->size))
        return "setitem base copy has overlapping storage";
    const auto& plan = prepared.copies;
    if (!plan.elements) return {};
    reason = acl_storage(value, device);
    if (!reason.empty()) return reason;
    prepared.skip_selection = op->ns.get(GetitemOp::_inplace) &&
        input->shares_allocation_with(value) &&
        acl_indexing::identical_mapping(plan, address(value), address(input));
    if (prepared.skip_selection) return {};
    const size_t target_begin = prepared.skip_base ? plan.target_offset : 0;
    const size_t target_end = prepared.skip_base ? plan.target_end : static_cast<size_t>(output->size);
    if (acl_indexing::overlaps(address(value), plan.source_offset, plan.source_end,
                               address(output), target_begin, target_end))
        return "setitem output would overwrite unread assignment values";
    return {};
}

void copy_region(Var* source, Var* target, size_t source_offset, size_t target_offset, size_t bytes) {
    if (!bytes) return;
    const auto device = allocation_device(target->allocator);
    // ACL producers and consumers use aclstream, not the CUDA-shaped default
    // stream used by the generic ordered-copy helper.
    backend_copy_async(static_cast<char*>(target->mem_ptr) + target_offset,
                       device, static_cast<const char*>(source->mem_ptr) + source_offset,
                       allocation_device(source->allocator), bytes,
                       BackendStream{device, reinterpret_cast<void*>(aclstream)});
}

void finish_copies(Var* output, bool copied) {
    if (copied && runtime_device_state().sync_run)
        backend_synchronize(allocation_device(output->allocator));
}

} // namespace

std::string acl_getitem_unsupported_reason(Op* op, bool check_storage) {
    PreparedIndex prepared;
    return prepare_getitem(static_cast<GetitemOp*>(op), prepared, check_storage);
}

bool acl_setitem_uses_scatter_add(Op* base) {
    auto* op = static_cast<SetitemOp*>(base);
    return op->acl_strided_grad_index && op->op == ns_add &&
        prepare_strided_grad_scatter_add(op).empty();
}

std::string acl_setitem_unsupported_reason(Op* op, bool check_storage) {
    PreparedIndex prepared;
    return prepare_setitem(static_cast<SetitemOp*>(op), prepared, check_storage);
}

void exec_native_acl_getitem(Op* base) {
    auto* op = static_cast<GetitemOp*>(base);
    PreparedIndex prepared;
    auto reason = prepare_getitem(op, prepared);
    USER_CHECK(reason.empty()) << "Unsupported native ACL getitem:" << reason;
    bool copied = false;
    if (!prepared.skip_selection)
        acl_indexing::for_each_copy(prepared.copies, [&](size_t source, size_t target, size_t bytes) {
            copy_region(op->input(0), op->output(0), source, target, bytes);
            copied = true;
        });
    if (op->outputs().size() == 2 && !prepared.skip_base && op->input(0)->size) {
        copy_region(op->input(0), op->output(1), 0, 0, op->input(0)->size);
        copied = true;
    }
    finish_copies(op->output(op->outputs().size() == 2 ? 1 : 0), copied);
}

void exec_native_acl_setitem(Op* base) {
    auto* op = static_cast<SetitemOp*>(base);
    PreparedIndex prepared;
    auto reason = prepare_setitem(op, prepared);
    USER_CHECK(reason.empty()) << "Unsupported native ACL setitem:" << reason;
    bool copied = false;
    if (!prepared.skip_base && op->input(0)->size) {
        copy_region(op->input(0), op->output(0), 0, 0, op->input(0)->size);
        copied = true;
    }
    if (!prepared.skip_selection)
        acl_indexing::for_each_copy(prepared.copies, [&](size_t source, size_t target, size_t bytes) {
            copy_region(op->input(1), op->output(0), source, target, bytes);
            copied = true;
        });
    finish_copies(op->output(0), copied);
}

} // namespace jittor
