#include "native_indexing_op_acl.h"
#include <limits>
#include <memory>
#include <utility>
#include "acl_workspace.h"
#include "aclops/utils.h"
#include "acl_jittor.h"
#include <aclnnop/aclnn_fill_scalar.h>
#include "aclops/acl_execution_runner.h"
#include "aclops/gather_scatter_op_acl.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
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
    Var* offsets = nullptr;
    bool skip_selection = false;
    bool skip_base = false;
    Selection update;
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

// A storage offset vector is produced only after the view span was
// checked. User-provided advanced indices (including negatives) still go
// through ordinary index normalization and bounds checks.
string prepare_offsets(Op* op, Var* offsets, bool accumulate,
                       PreparedIndex& prepared, bool check_storage) {
    const int index_slot = accumulate ? 2 : 1;
    if (!acl_indexing::has_operands(op->_inputs, index_slot + 1) || op->outputs().size() != 1 ||
        op->input(index_slot) != offsets)
        return "unexpected storage indexing operands";

    auto* base = op->input(0);
    auto* output = op->output(0);
    auto* values = accumulate ? op->input(1) : output;
    // Half and bfloat16 adjoints accumulate in FP32. Preserve the wider
    // accumulation required by large multiplicity counts on other paths.
    if (base->dtype() != ns_float32 || values->dtype() != ns_float32 ||
        output->dtype() != ns_float32 || offsets->dtype() != ns_int64)
        return "ACL storage indexing requires FP32 values and int64 offsets";
    if (base->shape.size() != 1 || !base->num || offsets->shape.size() != 1 ||
        !offsets->num || values->shape != offsets->shape ||
        (accumulate && output->shape != base->shape))
        return "inconsistent storage indexing shapes";

    int device = -1;
    std::vector<size_t> shape;
    for (auto* tensor : {base, offsets, values, output}) {
        auto reason = shape_of(tensor, shape);
        if (!reason.empty()) return reason;
        if (check_storage || (tensor->mem_ptr && tensor->allocator)) {
            reason = acl_storage(tensor, device);
            if (!reason.empty()) return reason;
        }
    }
    auto overlaps = [&](Var* input) {
        if (!check_storage) return may_alias_pending(input, output);
        return acl_indexing::overlaps(address(input), 0, input->size, address(output), 0, output->size);
    };
    if (overlaps(offsets) || (accumulate && overlaps(values)))
        return "storage index output aliases its offsets or updates";
    if (overlaps(base) && !(accumulate && (check_storage ?
            shared_full_storage(base, output) : planned_full_share(base, output))))
        return "unsupported storage index base overlap";
    prepared.offsets = offsets;
    return {};
}

template<class Runner>
void execute_offsets(Op* op, Var* offsets, Var* updates = nullptr) {
    AclExecutionRunner<Runner> runner;
    auto attr = std::make_unique<GatherAttr>();
    attr->dim = 0;
    runner.op_attr = std::move(attr);
    runner.jt_name = op->name();
    runner.add(op->input(0), true);
    runner.add(offsets, true);
    if (updates) runner.add(updates, true);
    runner.add(op->output(0), false);
    runner.run();
}

string prepare_getitem(GetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->vs.n == 1 && op->vs.slices[0].is_storage_offsets())
        return prepare_offsets(op, op->vs.slices[0].var, false, prepared, check_storage);
    if (!acl_indexing::has_operands(op->_inputs, 1) ||
        op->outputs().size() == 0 || op->outputs().size() > 2)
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

string prepare_setitem(SetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->op == ns_add && !op->has_const_val && op->vs.n == 1 &&
        op->vs.slices[0].is_storage_offsets())
        return prepare_offsets(op, op->vs.slices[0].var, true, prepared, check_storage);
    // Folded assignments have only a base tensor. A control edge at slot 1
    // is never a value, even when its shape happens to match the selection.
    const bool constant = op->has_const_val;
    if (!acl_indexing::has_operands(op->_inputs, constant ? 1 : 2) ||
        op->outputs().size() != 1)
        return "advanced or invalid setitem arity";
    if (op->op != ns_void && op->op != ns_add)
        return "unsupported native ACL setitem reduction";
    auto* input = op->input(0);
    if (constant && (op->op != ns_void || op->const_dtype != ns_float32 ||
                     input->dtype() != ns_float32))
        return "native ACL constant slice assignment requires an FP32 fill";
    auto* value = constant ? nullptr : op->input(1);
    auto* output = op->output(0);
    if (input->dtype() != output->dtype() || input->shape != output->shape)
        return "setitem output metadata differs from its input";
    Selection selection;
    auto reason = selection_of(input, op->vs, selection);
    if (!reason.empty()) return reason;
    if (selection.elements && value && value->dtype() != input->dtype())
        return "native ACL setitem requires an explicit value cast";
    std::vector<size_t> value_shape, output_shape;
    if (value) {
        reason = shape_of(value, value_shape);
        if (!reason.empty()) return reason;
    }
    reason = shape_of(output, output_shape);
    if (!reason.empty()) return reason;
    reason = acl_indexing::make_set_plan(selection, value_shape, prepared.copies);
    if (!reason.empty()) return reason;
    if ((constant || op->op == ns_add) && selection.elements) {
        const auto dtype = input->dtype();
        if (dtype != ns_float32 && dtype != ns_float16 &&
                !(dtype == ns_bfloat16 && acl_soc_supports_bfloat16()))
            return "unsupported native ACL slice addition dtype";
        if (selection.shape.size() > 8)
            return "ACL slice update requires at most eight dimensions";
        prepared.update = std::move(selection);
    }
    int device = -1;
    if (!check_storage) {
        for (auto* tensor : {input, value, output}) {
            if (tensor && tensor->mem_ptr && tensor->allocator) {
                reason = acl_storage(tensor, device);
                if (!reason.empty()) return reason;
            }
        }
        const bool full_share = planned_full_share(input, output);
        if (!full_share && (output->share_src || output->share_next || may_alias_pending(input, output)))
            return "pending aliased setitem output storage requires runtime address check";
        if (value && prepared.copies.elements) {
            const Var *ri = nullptr, *rv = nullptr;
            size_t oi = 0, ov = 0;
            const bool inplace_ok = op->op == ns_void && op->ns.get(GetitemOp::_inplace)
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
    if (!plan.elements || !value) return {};
    reason = acl_storage(value, device);
    if (!reason.empty()) return reason;
    prepared.skip_selection = op->op == ns_void && op->ns.get(GetitemOp::_inplace) &&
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

// Both fills and split backward can update a pitched selection. Keep
// descriptors alive until the shared runner has drained a failed stream.
class SliceUpdateRunner : public BaseOpRunner {
    Var *base, *output, *value;
    int64 bits;
    const Selection& selection;
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> target{nullptr, aclDestroyTensor};
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> rhs{nullptr, aclDestroyTensor};
    std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha{nullptr, aclDestroyScalar};

public:
    SliceUpdateRunner(SetitemOp* op, const PreparedIndex& plan)
        : BaseOpRunner(op->has_const_val ? "InplaceFillScalar" : "InplaceAdd"),
          base(plan.skip_base ? nullptr : op->input(0)), output(op->output(0)),
          value(op->has_const_val ? nullptr : op->input(1)),
          bits(op->has_const_val ? op->const_bits : 0), selection(plan.update) {}

    void setupInputDesc() override {}
    void setupOutputDesc() override {}
    void executeOp(AclOpRegistry::const_iterator& it) override;
};

void SliceUpdateRunner::executeOp(AclOpRegistry::const_iterator& /*it*/) {
    const auto dtype = get_dtype(output->dtype());
    std::vector<int64_t> shape(selection.shape.begin(), selection.shape.end());
    std::vector<int64_t> strides;
    for (size_t i = 0; i < shape.size(); ++i) {
        // Singleton axes do not advance the address, even for a huge step.
        strides.push_back(shape[i] == 1 ? 1 : selection.strides[i] / selection.element_bytes);
    }
    const int64_t storage = output->num;
    target.reset(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(),
        selection.offset / selection.element_bytes, ACL_FORMAT_ND, &storage, 1,
        output->mem_ptr));
    if (!value) {
        alpha.reset(aclCreateScalar(&bits, dtype));
        USER_CHECK(target && alpha) << "Cannot describe ACL slice fill";
        if (base) copy_region(base, output, 0, 0, base->size);
        auto status = aclnnInplaceFillScalarGetWorkspaceSize(target.get(), alpha.get(),
                                                            &workspaceSize, &executor);
        launch(status, aclnnInplaceFillScalar, true);
        return;
    }
    std::vector<int64_t> dims;
    for (int i = 0; i < value->shape.size(); ++i) dims.push_back(value->shape[i]);
    aclTensor* source = nullptr;
    const auto created = CreateAclTensor(dims, value->mem_ptr, value->size, dtype, &source);
    rhs.reset(source);
    float one = 1.0f;
    alpha.reset(aclCreateScalar(&one, ACL_FLOAT));
    USER_CHECK(created == ACL_SUCCESS && target && rhs && alpha)
        << "Cannot describe ACL slice addition";
    if (base) copy_region(base, output, 0, 0, base->size);
    auto status = aclnnInplaceAddGetWorkspaceSize(target.get(), rhs.get(), alpha.get(),
                                                 &workspaceSize, &executor);
    launch(status, aclnnInplaceAdd, true);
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

std::string acl_setitem_unsupported_reason(Op* op, bool check_storage) {
    PreparedIndex prepared;
    return prepare_setitem(static_cast<SetitemOp*>(op), prepared, check_storage);
}

void exec_native_acl_getitem(Op* base) {
    auto* op = static_cast<GetitemOp*>(base);
    PreparedIndex prepared;
    auto reason = prepare_getitem(op, prepared);
    USER_CHECK(reason.empty()) << "Unsupported native ACL getitem:" << reason;
    if (prepared.offsets)
        return execute_offsets<IndexSelectOpRunner>(op, prepared.offsets);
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
    if (prepared.offsets)
        return execute_offsets<IndexSelectBackwardOpRunner>(op, prepared.offsets, op->input(1));
    if (prepared.update.elements) {
        AclExecutionRunner<SliceUpdateRunner, false> runner(op, prepared);
        runner.run();
        return;
    }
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
