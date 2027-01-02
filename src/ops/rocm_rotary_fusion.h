#pragma once
#include <climits>
#include "core/var.h"
#include "ops/op_register.h"
#include "ops/composite/code_op.h"
#include "ops/composite/rope_code_token.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
#include "runtime/device.h"

namespace jittor {
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {

Op* pending_rotary_producer(Var* value, uint32 id, size_t arity) {
    if (value->is_finished() || value->flag(VarFlags::_kept) || value->mem_ptr || value->loop_options)
        return nullptr;
    auto* op = value->input();
    if (!op || !op->is_op(id) || op->_inputs.size() != arity) return nullptr;
    for (auto& edge : op->_inputs)
        if (edge.reverse().index < 0) return nullptr;
    // A pending write can be explicitly ordered after an old read. Do not
    // replace such reads with a new reader that lacks that control edge.
    for (auto& edge : value->_outputs)
        if (edge.index < 0) return nullptr;
    return op;
}

// Only rank-preserving, unit-step basic slices of the whole row are admitted.
// The normalized slice list may spell the leading full ranges as an ellipsis.
bool rotary_last_axis_slice(const VarSlices& indices, NanoVector shape,
                            int64 begin, int64 end) {
    if (indices.n <= 0 || !shape.size()) return false;
    size_t axis = 0;
    for (int i = 0; i < indices.n; ++i) {
        const auto& index = indices.slices[i];
        if (index.is_ellipsis()) {
            int trailing = indices.n - i - 1;
            if (axis + trailing > shape.size() || !trailing) return false;
            axis = shape.size() - trailing;
            continue;
        }
        if (axis >= shape.size() || !index.is_slice()) return false;
        Slice slice = index.slice;
        if (slice.mask & 4) slice.step = 1;
        if (slice.step != 1) return false;
        auto extent = shape[axis];
        slice.fill(extent);
        const bool last = axis + 1 == shape.size();
        if (slice.start != (last ? begin : 0) || slice.stop != (last ? end : extent))
            return false;
        ++axis;
    }
    return axis == shape.size();
}

bool rotary_input_slice(Var* part, Var* root, int64 begin, int64 end) {
    if (auto* contiguous = pending_rotary_producer(part, op_ids::contiguous(), 1)) {
        if (contiguous->input(0)->shape != part->shape || contiguous->input(0)->dtype() != part->dtype())
            return false;
        part = contiguous->input(0);
    }
    static const auto clone_id = get_op_id("clone");
    if (auto* clone = pending_rotary_producer(part, clone_id, 1)) {
        if (!clone->is_storage_view() || clone->input(0)->shape != part->shape) return false;
        part = clone->input(0);
    }
    auto* producer = pending_rotary_producer(part, op_ids::getitem(), 1);
    return producer && producer->is_storage_view() && producer->input(0) == root &&
        rotary_last_axis_slice(static_cast<GetitemOp*>(producer)->vs, root->shape, begin, end);
}

bool rotary_complementary_join(Var* rotated, Var* root) {
    auto width = root->shape[root->shape.size()-1];
    static const auto clone_id = get_op_id("clone");
    if (auto* clone = pending_rotary_producer(rotated, clone_id, 1)) {
        if (!clone->is_storage_view() || clone->input(0)->shape != rotated->shape ||
                clone->input(0)->dtype() != rotated->dtype()) return false;
        rotated = clone->input(0);
    }
    static const auto code_id = get_op_id("code");
    if (auto* code = pending_rotary_producer(rotated, code_id, 1)) {
        auto* code_op = static_cast<CodeOp*>(code);
        if (code_op->prepared_cuda_source
                && code_op->prepared_cuda_source == &rotate_half_code_token()
                && code->input(0) == root)
            return true;
    }
    auto* second = pending_rotary_producer(rotated, op_ids::setitem(), 2);
    if (!second) return false;
    auto* prefix_write = static_cast<SetitemOp*>(second);
    if (prefix_write->op != ns_void ||
        !rotary_last_axis_slice(prefix_write->vs, rotated->shape, width / 2, width) ||
        !rotary_input_slice(prefix_write->input(1), root, 0, width / 2)) return false;
    auto* first = pending_rotary_producer(prefix_write->input(0), op_ids::setitem(), 2);
    if (!first) return false;
    auto* suffix_write = static_cast<SetitemOp*>(first);
    if (suffix_write->op != ns_void ||
        !rotary_last_axis_slice(suffix_write->vs, rotated->shape, 0, width / 2) ||
        !pending_rotary_producer(suffix_write->input(0), op_ids::empty(), 0)) return false;
    auto* negative = pending_rotary_producer(suffix_write->input(1), op_ids::unary(), 1);
    return negative && negative->ns == ns_negative &&
        rotary_input_slice(negative->input(0), root, width / 2, width);
}

Var* rotary_table(Var* table, Var* shape_owner, NanoString dtype) {
    if (table->is_finished() || !table->input() ||
        !table->input()->is_op(op_ids::broadcast_to())) return nullptr;
    auto* expand = static_cast<BroadcastToOp*>(table->input());
    const size_t arity = expand->_inputs.size();
    if ((arity != 1 && arity != 2) ||
        !pending_rotary_producer(table, op_ids::broadcast_to(), arity) ||
        (arity == 2 && expand->input(1) != shape_owner) ||
        table->shape != shape_owner->shape) return nullptr;
    Var* source = expand->x;
    auto shape = shape_owner->shape;
    auto source_shape = source->shape;
    if (source->dtype() != dtype || !source->is_contiguous() || source->storage_offset_bytes ||
        !source_shape.size() || source_shape.size() > shape.size() || source->num <= 0 ||
        source_shape[source_shape.size()-1] != shape[shape.size()-1]) return nullptr;
    // The repeated period must be a contiguous suffix of the output. A
    // broadcast through a middle axis where a leading dimension varies does
    // not have that form.
    if (expand->needs_shape_reinfer() || shape.size() > 32 ||
        ((expand->bcast_mask >> (shape.size() - 1)) & 1u)) return nullptr;
    bool broadcasting = false;
    int xi = int(source_shape.size()) - 1;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
        if ((expand->bcast_mask >> i) & 1u) {
            if ((expand->keepdims_mask >> i) & 1u) {
                if (xi < 0 || source_shape[xi] != 1) return nullptr;
                --xi;
            }
            broadcasting |= shape[i] != 1;
        } else {
            if (xi < 0 || source_shape[xi] != shape[i]) return nullptr;
            if (broadcasting && source_shape[xi] != 1) return nullptr;
            --xi;
        }
    }
    if (xi != -1) return nullptr;
    return source;
}

bool is_interleaved_4d(const Var* v) {
    const auto shape = v->shape;
    return shape.size() == 4 && !v->storage_offset_bytes && v->storage_stride(3) == 1 &&
        v->storage_stride(1) == shape[3] &&
        v->storage_stride(2) == int64(shape[1]) * shape[3] &&
        v->storage_stride(0) == int64(shape[1]) * shape[2] * shape[3];
}

VarPtr try_rocm_rotary_mix(Var* lhs, Var* rhs) {
    if (!runtime_flag_no_grad() || amp_reg || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Rocm ||
        lhs->num < (1 << 17) || lhs->num > INT_MAX || lhs->shape != rhs->shape ||
        !rhs->is_contiguous() || !lhs->shape.size() ||
        lhs->shape[lhs->shape.size()-1] <= 0 || (lhs->shape[lhs->shape.size()-1] & 1)) return nullptr;
    auto dtype = lhs->dtype();
    if (dtype != rhs->dtype() || (dtype != ns_float16 && dtype != ns_bfloat16)) return nullptr;
    auto* second = pending_rotary_producer(rhs, op_ids::binary(), 2);
    if (!second || second->ns != ns_multiply) return nullptr;
    auto* rotated = second->input(0);

    Var* input = nullptr;
    Var* cosine_bcast = nullptr;
    if (lhs->is_contiguous()) {
        auto* first = pending_rotary_producer(lhs, op_ids::binary(), 2);
        if (!first || first->ns != ns_multiply) return nullptr;
        input = first->input(0);
        cosine_bcast = first->input(1);
    } else if (is_interleaved_4d(lhs)) {
        // Layout propagation rewrites `x * cosine` on a token-major [B,H,L,D]
        // view into `transpose(mul(transpose(x), transpose(bcast(cos))))`.
        auto* lhs_tr = pending_rotary_producer(lhs, op_ids::transpose(), 1);
        if (!lhs_tr || !lhs_tr->is_storage_view()) return nullptr;
        auto* first = pending_rotary_producer(lhs_tr->input(0), op_ids::binary(), 2);
        if (!first || first->ns != ns_multiply) return nullptr;
        auto* in_tr = pending_rotary_producer(first->input(0), op_ids::transpose(), 1);
        if (!in_tr || !in_tr->is_storage_view()) return nullptr;
        auto* cos_tr = pending_rotary_producer(first->input(1), op_ids::transpose(), 1);
        if (!cos_tr || !cos_tr->is_storage_view()) return nullptr;
        input = in_tr->input(0);
        cosine_bcast = cos_tr->input(0);
    } else {
        return nullptr;
    }
    // A common projected-head view is logically B,H,L,D over dense B,L,H,D
    // storage. Use its ordinary contiguous owner before the same paired
    // kernel, rather than recomputing strided offsets for every vector lane.
    const auto shape = input->shape;
    if (shape != lhs->shape || input->storage_offset_bytes || input->dtype() != dtype) return nullptr;
    const bool interleaved = is_interleaved_4d(input);
    bool root_ok = input->is_finished() && input->is_contiguous();
    if (!root_ok && interleaved) {
        // Keep the actual view as the input to contiguous_storage. Only admit
        // a pending transpose of a dense allocation (optionally wrapped by
        // the native frontend's storage-view clone), with no control edges on
        // that view chain. Other strided views keep their existing owner.
        static const auto clone_id = get_op_id("clone");
        Var* view = input;
        if (auto* clone = pending_rotary_producer(view, clone_id, 1)) {
            if (!clone->is_storage_view() || clone->input(0)->shape != shape ||
                clone->input(0)->dtype() != dtype) return nullptr;
            view = clone->input(0);
        }
        auto* transpose = pending_rotary_producer(view, op_ids::transpose(), 1);
        if (transpose && transpose->is_storage_view()) {
            auto* base = transpose->input(0);
            root_ok = base->is_contiguous() && !base->storage_offset_bytes &&
                base->dtype() == dtype && base->shape == NanoVector{shape[0],shape[2],shape[1],shape[3]};
            for (auto& edge : base->_outputs)
                if (edge.index < 0) root_ok = false;
        }
    }
    if (!root_ok || rotated->dtype() != dtype ||
        rotated->shape != lhs->shape || !rotary_complementary_join(rotated, input)) return nullptr;
    auto* cosine = rotary_table(cosine_bcast, input, dtype);
    auto* sine = rotary_table(second->input(1), rotated, dtype);
    if (!cosine || !sine) return nullptr;
    for (Var* var : {input, cosine, sine}) {
        if (!var->placement.explicit_backend || var->placement.device.backend != BackendId::Rocm ||
            var->device_id != current_device()) return nullptr;
    }
    const auto& ambient = current_tensor_placement();
    if (ambient.explicit_backend && (ambient.device.backend != BackendId::Rocm ||
                                     ambient.device.index != current_device())) return nullptr;
    static const string header = "#include <hip/hip_runtime.h>\n#include <algorithm>\n";
    static const string source = R"(
__global__ static void hip_rotary_multiply_add(const in0_type* x, const in1_type* a,
    const in2_type* b, out0_type* y, unsigned n, unsigned half,
    unsigned a_half, unsigned b_half) {
#pragma clang fp contract(off)
    for (unsigned i=blockDim.x*blockIdx.x+threadIdx.x; i<n; i+=blockDim.x*gridDim.x) {
        const unsigned column = half & (half-1) ? i % half : i & (half-1);
        const unsigned ta = a_half & (a_half-1) ? i % a_half : i & (a_half-1);
        const unsigned tb = b_half & (b_half-1) ? i % b_half : i & (b_half-1);
        const unsigned x0=2*i-column, x1=x0+half;
        const unsigned a0=2*ta-column, a1=a0+half;
        const unsigned b0=2*tb-column, b1=b0+half;
        if (std::is_same<out0_type, float16>::value) {
            const out0_type left = x[x0], right = x[x1];
            const out0_type negative = -right;
            const out0_type p0 = left * a[a0], p1 = right * a[a1];
            const out0_type q0 = negative * b[b0], q1 = left * b[b1];
            y[x0] = p0 + q0;
            y[x1] = p1 + q1;
        } else {
            const float left = x[x0], right = x[x1];
            const out0_type p0 = left * float(a[a0]), p1 = right * float(a[a1]);
            const out0_type q0 = (-right) * float(b[b0]), q1 = left * float(b[b1]);
            // Match the rounding at both BF16 multiply outputs before adding.
            y[x0] = float(p0) + float(q0);
            y[x1] = float(p1) + float(q1);
        }
    }
}
const unsigned n=out0->num/2, half=out0->shape[out0->shape.size()-1]/2;
hip_rotary_multiply_add<<<std::min(4096u, (n+255)/256),256>>>(in0_p,in1_p,in2_p,out0_p,
    n,half,in1->num/2,in2->num/2);
CHECK(hipGetLastError() == hipSuccess);
)";
    static auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&, string&&,
        vector<string>&&, string&&, string&&, vector<string>&&, string&&, DataMap&&, string&&>("code");
    auto dense_input = contiguous_storage(input);
    return make_code(input->shape, dtype, {dense_input.ptr, cosine, sine}, "", {}, "", string(source), {},
                     string(header), {}, "rocm");
}

} // namespace

} // namespace jittor
