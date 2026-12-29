#include "native_indexing_op_acl.h"
#include <limits>
#include <memory>
#include "acl_jittor.h"
#include "aclnn/aclnn.h"
#include "aclops/base_op.h"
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
    bool skip_selection = false;
    bool skip_base = false;
    bool is_1d_index = false;
};

using ScopedAclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

bool acl_1d_index_dtype_ok(NanoString dt, bool accumulate) {
    if (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16
            || dt == ns_int32 || dt == ns_int64 || dt == ns_complex64)
        return true;
    if (!accumulate && (dt == ns_int16 || dt == ns_int8 || dt == ns_uint8 || dt == ns_bool))
        return true;
    return false;
}

ScopedAclTensor make_contiguous_acl_tensor(Var* v, bool as_complex_pair) {
    std::vector<int64_t> dims;
    dims.reserve(v->shape.size() + (as_complex_pair ? 1 : 0));
    for (int i = 0; i < v->shape.size(); ++i) dims.push_back(v->shape[i]);
    if (as_complex_pair) dims.push_back(2);
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * dims[i + 1];
    int64_t storage = std::max<int64_t>(1, as_complex_pair ? v->num * 2 : v->num);
    aclDataType dt = as_complex_pair ? ACL_FLOAT : get_dtype(v->dtype());
    ScopedAclTensor t(
        aclCreateTensor(dims.data(), dims.size(), dt, strides.data(), 0,
                        ACL_FORMAT_ND, &storage, 1, v->mem_ptr),
        aclDestroyTensor);
    USER_CHECK(t != nullptr) << "ACL native 1D indexing tensor descriptor creation failed";
    return t;
}

class NativeIndexGetRunner : public BaseOpRunner {
protected:
    void setupInputDesc() override { inputTensors.assign(in_.size(), nullptr); }
    void setupOutputDesc() override { outputTensors.assign(out_.size(), nullptr); }

    void executeOp(AclOpRegistry::const_iterator& it) override {
        const bool c64 = (in_[0]->dtype() == ns_complex64);
        auto x_t = make_contiguous_acl_tensor(in_[0], c64);
        auto idx_t = make_contiguous_acl_tensor(in_[1], false);
        auto out_t = make_contiguous_acl_tensor(out_[0], c64);
        aclTensor* idx_ptr = idx_t.get();
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> idx_list(
            aclCreateTensorList(&idx_ptr, 1), aclDestroyTensorList);
        USER_CHECK(idx_list != nullptr) << "ACL native 1D getitem index list creation failed";
        idx_t.release(); // Owned and destroyed by aclDestroyTensorList.
        ret = aclnnIndexGetWorkspaceSize(
            x_t.get(), idx_list.get(), out_t.get(), &workspaceSize, &executor);
        launch(ret, aclnnIndex, true);
    }

public:
    NativeIndexGetRunner() : BaseOpRunner("Index") {}
};

class NativeIndexPutRunner : public BaseOpRunner {
    bool accumulate_ = false;

protected:
    void setupInputDesc() override { inputTensors.assign(in_.size(), nullptr); }
    void setupOutputDesc() override { outputTensors.assign(out_.size(), nullptr); }

    void executeOp(AclOpRegistry::const_iterator& it) override {
        // in_: [0]=val, [1]=idx; out_: [0]=out (already initialized from base x).
        const bool c64 = (out_[0]->dtype() == ns_complex64);
        auto out_t = make_contiguous_acl_tensor(out_[0], c64);
        auto val_t = make_contiguous_acl_tensor(in_[0], c64);
        auto idx_t = make_contiguous_acl_tensor(in_[1], false);
        aclTensor* idx_ptr = idx_t.get();
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> idx_list(
            aclCreateTensorList(&idx_ptr, 1), aclDestroyTensorList);
        USER_CHECK(idx_list != nullptr) << "ACL native 1D setitem index list creation failed";
        idx_t.release(); // Owned and destroyed by aclDestroyTensorList.
        ret = aclnnIndexPutImplGetWorkspaceSize(
            out_t.get(), idx_list.get(), val_t.get(), accumulate_, true,
            &workspaceSize, &executor);
        launch(ret, aclnnIndexPutImpl, true);
    }

public:
    explicit NativeIndexPutRunner(bool accumulate)
        : BaseOpRunner("IndexPutImpl"), accumulate_(accumulate) {}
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

string prepare_1d_index_getitem(GetitemOp* op, PreparedIndex& prepared, bool check_storage) {
    auto* input = op->input(0);
    auto* index = op->input(1);
    auto* output = op->output(0);
    if (op->outputs().size() != 1 || op->vs.n != 1 || !op->vs.slices
            || !op->vs.slices[0].is_var() || op->vs.slices[0].var != index)
        return "advanced or invalid getitem arity";
    if (input->dtype() != output->dtype()) return "getitem dtype mismatch";
    if (!acl_1d_index_dtype_ok(input->dtype(), false))
        return "native ACL 1D getitem does not support dtype";
    if (index->shape.size() != 1 || (index->dtype() != ns_int32 && index->dtype() != ns_int64))
        return "advanced or invalid getitem arity";
    const int max_rank = (input->dtype() == ns_complex64) ? 7 : 8;
    if (input->shape.size() < 1 || input->shape.size() > max_rank)
        return "native ACL 1D getitem rank out of range";
    if (output->shape.size() != input->shape.size() || output->shape[0] != index->shape[0])
        return "native ACL 1D getitem output shape mismatch";
    for (int d = 1; d < input->shape.size(); ++d)
        if (output->shape[d] != input->shape[d])
            return "native ACL 1D getitem output shape mismatch";
    std::vector<size_t> tmp_shape;
    for (auto* v : {input, index, output}) {
        auto reason = shape_of(v, tmp_shape);
        if (!reason.empty()) return reason;
    }
    int device = -1;
    if (!check_storage) {
        for (auto* v : {input, index, output}) {
            if (v->mem_ptr && v->allocator) {
                auto reason = acl_storage(v, device);
                if (!reason.empty()) return reason;
            }
        }
        if (output->num && (output->share_src || output->share_next
                || may_alias_pending(input, output) || may_alias_pending(index, output)))
            return "pending aliased 1D getitem storage requires runtime address check";
        prepared.is_1d_index = true;
        return {};
    }
    for (auto* v : {input, index, output}) {
        auto reason = acl_storage(v, device);
        if (!reason.empty()) return reason;
    }
    if (output->size && input->size && acl_indexing::overlaps(
            address(input), 0, input->size, address(output), 0, output->size))
        return "overlapping 1D getitem storage";
    if (output->size && index->size && acl_indexing::overlaps(
            address(index), 0, index->size, address(output), 0, output->size))
        return "overlapping 1D getitem index storage";
    prepared.is_1d_index = true;
    return {};
}

string prepare_getitem(GetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->inputs().size() == 2)
        return prepare_1d_index_getitem(op, prepared, check_storage);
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

string prepare_1d_index_setitem(SetitemOp* op, PreparedIndex& prepared, bool check_storage) {
    if (op->has_const_val || op->outputs().size() != 1)
        return "advanced or invalid setitem arity";
    if (op->op != ns_void && op->op != ns_add)
        return "native ACL setitem reduction is not implemented";
    auto* input = op->input(0);
    auto* value = op->input(1);
    auto* index = op->input(2);
    auto* output = op->output(0);
    if (op->vs.n != 1 || !op->vs.slices || !op->vs.slices[0].is_var() || op->vs.slices[0].var != index)
        return "advanced or invalid setitem arity";
    if (input->dtype() != output->dtype() || input->shape != output->shape)
        return "setitem output metadata differs from its input";
    if (value->dtype() != input->dtype())
        return "native ACL setitem requires an explicit value cast";
    if (!acl_1d_index_dtype_ok(input->dtype(), op->op == ns_add))
        return "native ACL 1D setitem does not support dtype";
    if (index->shape.size() != 1 || (index->dtype() != ns_int32 && index->dtype() != ns_int64))
        return "advanced or invalid setitem arity";
    const int max_rank = (input->dtype() == ns_complex64) ? 7 : 8;
    if (input->shape.size() < 1 || input->shape.size() > max_rank)
        return "native ACL 1D setitem rank out of range";
    if (value->shape.size() != input->shape.size() || value->shape[0] != index->shape[0])
        return "native ACL 1D setitem value shape mismatch";
    for (int d = 1; d < input->shape.size(); ++d)
        if (value->shape[d] != input->shape[d])
            return "native ACL 1D setitem value shape mismatch";
    std::vector<size_t> tmp_shape;
    for (auto* v : {input, value, index, output}) {
        auto reason = shape_of(v, tmp_shape);
        if (!reason.empty()) return reason;
    }
    int device = -1;
    if (!check_storage) {
        for (auto* v : {input, value, index, output}) {
            if (v->mem_ptr && v->allocator) {
                auto reason = acl_storage(v, device);
                if (!reason.empty()) return reason;
            }
        }
        const bool full_share = planned_full_share(input, output);
        if (!full_share && (output->share_src || output->share_next || may_alias_pending(input, output)))
            return "pending aliased setitem output storage requires runtime address check";
        if (value->num && (may_alias_pending(value, input) || may_alias_pending(value, output)
                || may_alias_pending(index, output)))
            return "pending aliased setitem value storage requires runtime address check";
        prepared.is_1d_index = true;
        return {};
    }
    for (auto* v : {input, value, index, output}) {
        auto reason = acl_storage(v, device);
        if (!reason.empty()) return reason;
    }
    prepared.skip_base = shared_full_storage(input, output);
    if (!prepared.skip_base && input->size && acl_indexing::overlaps(
            address(input), 0, input->size, address(output), 0, output->size))
        return "setitem base copy has overlapping storage";
    if (value->size && output->size && acl_indexing::overlaps(
            address(value), 0, value->size, address(output), 0, output->size))
        return "setitem output would overwrite unread assignment values";
    if (index->size && output->size && acl_indexing::overlaps(
            address(index), 0, index->size, address(output), 0, output->size))
        return "setitem output overlaps index storage";
    prepared.is_1d_index = true;
    return {};
}

string prepare_setitem(SetitemOp* op, PreparedIndex& prepared, bool check_storage = true) {
    if (op->inputs().size() == 3)
        return prepare_1d_index_setitem(op, prepared, check_storage);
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

std::string acl_setitem_unsupported_reason(Op* op, bool check_storage) {
    PreparedIndex prepared;
    return prepare_setitem(static_cast<SetitemOp*>(op), prepared, check_storage);
}

void exec_native_acl_getitem(Op* base) {
    auto* op = static_cast<GetitemOp*>(base);
    PreparedIndex prepared;
    auto reason = prepare_getitem(op, prepared);
    USER_CHECK(reason.empty()) << "Unsupported native ACL getitem:" << reason;
    if (prepared.is_1d_index) {
        if (!op->output(0)->num) return;
        NativeIndexGetRunner runner;
        runner.jt_name = "getitem";
        runner.add(op->input(0), true);
        runner.add(op->input(1), true);
        runner.add(op->output(0), false);
        runner.run();
        return;
    }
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
    if (prepared.is_1d_index) {
        bool copied = false;
        if (!prepared.skip_base && op->input(0)->size) {
            copy_region(op->input(0), op->output(0), 0, 0, op->input(0)->size);
            copied = true;
        }
        if (!op->input(1)->num) {
            finish_copies(op->output(0), copied);
            return;
        }
        NativeIndexPutRunner runner(op->op == ns_add);
        runner.jt_name = "setitem";
        runner.add(op->input(1), true);
        runner.add(op->input(2), true);
        runner.add(op->output(0), false);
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
