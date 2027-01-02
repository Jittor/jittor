#include "native_indexing_op_acl.h"
#include <limits>
#include "acl_jittor.h"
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
    std::vector<int64_t> view_strides;
    bool skip_selection = false;
    bool skip_base = false;
    bool is_1d_index = false;
};

// Index and IndexPutImpl consume a list owning its descriptors. Keep the
// payloads in the scratch pool, with the component dimension left unindexed.
class NativeIndexRunner : public BaseOpRunner {
protected:
    using BaseOpRunner::BaseOpRunner;
    void setupInputDesc() override { inputTensors.assign(in_.size(), nullptr); }
    void setupOutputDesc() override { outputTensors.assign(out_.size(), nullptr); }

    void describe(Var* v, ScopedRecycledTensor& desc) {
        const bool pair = v->dtype() == ns_complex64;
        std::vector<int64_t> dims;
        for (int i = 0; i < v->shape.size(); ++i) dims.push_back(v->shape[i]);
        if (pair) dims.push_back(2);
        auto status = AcquireAclTensor(scratch->descriptors, dims, v->mem_ptr, v->size,
                                       pair ? ACL_FLOAT : get_dtype(v->dtype()), &desc.tensor);
        USER_CHECK(status == ACL_SUCCESS && desc.tensor) << "ACL index descriptor creation failed";
    }

    using IndexList = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;
    IndexList indices() {
        ScopedRecycledTensor index{&scratch->descriptors, nullptr};
        describe(in_[1], index);
        IndexList list(aclCreateTensorList(&index.tensor, 1), aclDestroyTensorList);
        USER_CHECK(list != nullptr) << "ACL native index list creation failed";
        index.tensor = nullptr;
        return list;
    }
};

class NativeIndexGetRunner : public NativeIndexRunner {
public:
    NativeIndexGetRunner() : NativeIndexRunner("Index") {}
    void executeOp(AclOpRegistry::const_iterator&) override {
        ScopedRecycledTensor x{&scratch->descriptors, nullptr}, out{&scratch->descriptors, nullptr};
        describe(in_[0], x);
        describe(out_[0], out);
        auto list = indices();
        ret = aclnnIndexGetWorkspaceSize(x.tensor, list.get(), out.tensor, &workspaceSize, &executor);
        launch(ret, aclnnIndex, true);
    }
};

class NativeIndexPutRunner : public NativeIndexRunner {
    bool accumulate;
public:
    explicit NativeIndexPutRunner(bool add) : NativeIndexRunner("IndexPutImpl"), accumulate(add) {}
    void executeOp(AclOpRegistry::const_iterator&) override {
        ScopedRecycledTensor values{&scratch->descriptors, nullptr}, out{&scratch->descriptors, nullptr};
        describe(in_[0], values);
        describe(out_[0], out);
        auto list = indices();
        // Keep bounds checking and negative-index normalization on device.
        ret = aclnnIndexPutImplGetWorkspaceSize(out.tensor, list.get(), values.tensor,
            accumulate, /*unsafe=*/false, &workspaceSize, &executor);
        launch(ret, aclnnIndexPutImpl, true);
    }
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

string prepare_vector_index(Var* input, Var* index, Var* output, Var* value,
                            const VarSlices& slices, bool accumulate,
                            PreparedIndex& prepared, bool check_storage) {
    if (slices.n != 1 || !slices.slices || !slices.slices[0].is_var()
            || slices.slices[0].var != index || index->shape.size() != 1
            || (index->dtype() != ns_int32 && index->dtype() != ns_int64))
        return "native ACL indexing requires one leading integer vector";
    const auto dt = input->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_int32 && dt != ns_int64
            && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16())
            && dt != ns_complex64
            && (accumulate || (dt != ns_int16 && dt != ns_int8
                               && dt != ns_uint8 && dt != ns_bool)))
        return "unsupported native ACL indexing dtype or reduction";
    if (dt != output->dtype() || (value && (value->dtype() != dt || input->shape != output->shape)))
        return "native ACL indexed assignment requires matching dtype and base shape";
    const int rank = input->shape.size();
    if (rank < 1 || rank > (dt == ns_complex64 ? 7 : 8))
        return "native ACL indexing rank out of range";
    if (!input->shape[0] && index->num)
        return "cannot index an empty axis";
    auto* selected = value ? value : output;
    if (selected->shape.size() != rank || selected->shape[0] != index->shape[0])
        return "native ACL indexed selection shape mismatch";
    for (int d = 1; d < rank; ++d)
        if (selected->shape[d] != input->shape[d])
            return "native ACL indexed selection tail mismatch";

    std::vector<size_t> shape;
    int device = -1;
    for (auto* v : {input, index, output, value}) {
        if (!v) continue;
        auto reason = shape_of(v, shape);
        if (!reason.empty()) return reason;
        if (!v->size || (!check_storage && !v->mem_ptr)) continue;
        reason = acl_storage(v, device);
        if (!reason.empty()) return reason;
        if (address(v) % v->dsize() || (v->storage_capacity_bytes >= 0 &&
                (v->size > v->storage_capacity_bytes ||
                 v->storage_offset_bytes > static_cast<size_t>(v->storage_capacity_bytes - v->size))))
            return "invalid native ACL indexing storage span";
        if (v->dtype() == ns_complex64 && !acl_complex_layout(v, v == output))
            return "invalid complex indexing layout";
    }
    prepared.skip_base = value && (check_storage ? shared_full_storage(input, output)
                                                 : planned_full_share(input, output));
    if (!check_storage && !prepared.skip_base && (output->share_src || output->share_next))
        return "pending aliased indexed output";
    for (auto* source : {input, index, value}) {
        if (!source || !source->size || !output->size || (source == input && prepared.skip_base
                && source != value && source != index)) continue;
        if ((!check_storage && may_alias_pending(source, output)) ||
                (source->mem_ptr && output->mem_ptr && acl_indexing::overlaps(
                    address(source), 0, source->size, address(output), 0, output->size)))
            return "indexed output overlaps a live input";
    }
    prepared.is_1d_index = true;
    return {};
}

string prepare_1d_index_getitem(GetitemOp* op, PreparedIndex& prepared, bool check_storage) {
    if (op->outputs().size() != 1) return "advanced getitem does not support return_x";
    return prepare_vector_index(op->input(0), op->input(1), op->output(0), nullptr,
                                op->vs, false, prepared, check_storage);
}

string prepare_1d_index_setitem(SetitemOp* op, PreparedIndex& prepared, bool check_storage) {
    if (op->has_const_val || op->outputs().size() != 1 || (op->op != ns_void && op->op != ns_add))
        return "unsupported advanced setitem arity or reduction";
    return prepare_vector_index(op->input(0), op->input(2), op->output(0), op->input(1),
                                op->vs, op->op == ns_add, prepared, check_storage);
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
    // make_set_plan has proved the byte interval in bounds. Keep the
    // uncollapsed strides only for exact, non-broadcast dense writes with
    // enough disjoint runs to amortize a kernel launch.
    const auto dtype = value->dtype();
    if (value_shape == selection.shape && value_shape.size() <= 8 &&
        (dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16) &&
        static_cast<size_t>(value->size) / plan.block_bytes >= 32) {
        for (auto stride : selection.strides) {
            if (!stride || stride > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
                return {};
        }
        for (auto stride : selection.strides)
            prepared.view_strides.push_back(stride / selection.element_bytes);
    }
    return {};
}

// The base (including a gradient's zero producer) is already ordered on
// aclstream. Write just the selected region, preserving every other element.
struct StridedSetitemCopy final : BaseOpRunner {
    const PreparedIndex& index;

    explicit StridedSetitemCopy(const PreparedIndex& index)
        : BaseOpRunner("InplaceCopy"), index(index) {}

    void setupOutputDesc() override {
        auto* dst = out_[0];
        const auto& shape = inputShapes[0];
        const int64_t storage = dst->num;
        outputTensors.resize(1, nullptr);
        outputTensors[0] = aclCreateTensor(
            shape.data(), shape.size(), get_dtype(dst->dtype()), index.view_strides.data(),
            index.copies.target_offset / dst->dsize(), ACL_FORMAT_ND, &storage, 1, dst->mem_ptr);
        USER_CHECK(outputTensors[0]) << "ACL setitem view creation failed";
    }

    void executeOp(AclOpRegistry::const_iterator&) override {
        ret = aclnnInplaceCopyGetWorkspaceSize(outputTensors[0], inputTensors[0],
                                               &workspaceSize, &executor);
        launch(ret, aclnnInplaceCopy, false);
    }
};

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
    bool copied = !prepared.skip_base && op->input(0)->size;
    if (copied) copy_region(op->input(0), op->output(0), 0, 0, op->input(0)->size);
    if (prepared.is_1d_index) {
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
    if (!prepared.view_strides.empty()) {
        StridedSetitemCopy runner(prepared);
        runner.add(op->input(1), true);
        runner.add(op->output(0), false);
        runner.run();
        copied = true;
    } else if (!prepared.skip_selection)
        acl_indexing::for_each_copy(prepared.copies, [&](size_t source, size_t target, size_t bytes) {
            copy_region(op->input(1), op->output(0), source, target, bytes);
            copied = true;
        });
    finish_copies(op->output(0), copied);
}

} // namespace jittor
