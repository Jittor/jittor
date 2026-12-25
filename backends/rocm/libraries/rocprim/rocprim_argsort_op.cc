#include "rocprim_argsort_op.h"
#include "argsort.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/composite/argsort_op.h"
#include "ops/composite/index_op.h"
#include "ops/composite/op_capability.h"
#include "ops/op_register.h"
#include "runtime/graph_capture.h"
#include "runtime/tensor_placement.h"
#include <climits>
#include <cstring>

namespace jittor {
namespace {

bool is_last_axis_index(Var* idx, int rank) {
    if (!idx || rank <= 0) return false;
    Op* op = idx->input();
    if (!op || std::strcmp(op->name(), "index") != 0) return false;
    auto* index_op = static_cast<IndexOp*>(op);
    if (op->outputs().size() == 1) return index_op->dim == rank - 1;
    return index_op->dim == rank && index_op->x[rank - 1] == idx;
}

bool supported(Var* input, Var* input_indices, Var* offsets, bool, NanoString dtype,
               bool uniform_rows) {
    const auto key = input->dtype();
    return uniform_rows && input->shape.size() && input->num >= 0 && input->num < INT_MAX
        && (key == ns_float16 || key == ns_bfloat16 || key == ns_float32 ||
            key == ns_float64 || key == ns_int32 || key == ns_int64)
        && (dtype == ns_int32 || dtype == ns_int64)
        && input_indices->dtype() == dtype && offsets->dtype() == ns_int32;
}

RegisterOpCapability<vector<VarPtr>, Var*, Var*, Var*, bool, NanoString, bool> capability(
    BackendId::Rocm, OpCapability::SegmentedArgsort, "rocprim_argsort", supported,
    {"float16", "bfloat16", "float32", "float64", "int32", "int64"});

RocprimSortType sort_type(NanoString dtype) {
    if (dtype == ns_float16) return RocprimSortType::Float16;
    if (dtype == ns_bfloat16) return RocprimSortType::Bfloat16;
    if (dtype == ns_float32) return RocprimSortType::Float32;
    if (dtype == ns_float64) return RocprimSortType::Float64;
    if (dtype == ns_int32) return RocprimSortType::Int32;
    return RocprimSortType::Int64;
}

void check_sort(hipError_t status) {
    CHECK(status == hipSuccess) << "rocPRIM argsort: " << hipGetErrorString(status);
}

} // namespace

RocprimArgsortOp::RocprimArgsortOp(Var* input, Var* input_indices, Var* offsets,
                                 bool descending, NanoString dtype, bool uniform_rows)
    : x(input), input_indices(input_indices), offsets(offsets), indices(nullptr), values(nullptr),
      descending(descending) {
    USER_CHECK(supported(input, input_indices, offsets, descending, dtype, uniform_rows))
        << "rocPRIM argsort requires uniform rows and supported keys and indices";
    if (!x->is_contiguous() || !input_indices->is_contiguous() || !offsets->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr ic = input_indices->is_contiguous() ? VarPtr(input_indices) : contiguous_storage(input_indices);
        VarPtr oc = offsets->is_contiguous() ? VarPtr(offsets) : contiguous_storage(offsets);
        static auto make = op_constructor<vector<VarPtr>, Var*, Var*, Var*, bool, NanoString, bool>(
            "rocprim_argsort");
        auto res = make(xc.ptr, ic.ptr, oc.ptr, descending, dtype, uniform_rows);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    indices = create_output(nullptr, dtype);
    values = create_output(nullptr, x->dtype());
    standard_indices = is_last_axis_index(input_indices, int(x->shape.size()));
    if (standard_indices) {
        indices->set_flag(VarFlags::_needed_by_backward);
    } else {
        x->set_flag(VarFlags::_needed_by_backward);
        offsets->set_flag(VarFlags::_needed_by_backward);
    }
}

void RocprimArgsortOp::infer_shape() {
    USER_CHECK(input_indices->shape == x->shape) << "rocPRIM argsort index shape mismatch";
    int64 rows = 1;
    for (int axis = 0; axis + 1 < x->shape.size(); ++axis)
        rows *= x->shape[axis];
    USER_CHECK(offsets->shape.size() == 1 && offsets->num == rows + 1)
        << "rocPRIM argsort expected one offset per row plus the end offset";
    indices->set_shape(x->shape);
    values->set_shape(x->shape);
}

void RocprimArgsortOp::run() {
    if (!x->num) return;
    const int width = x->shape[x->shape.size() - 1];
    const int rows = x->num / width;
    const bool block_sort = width <= rocprim_block_sort_max_width;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(values->device_id));
    if (!block_sort) {
        if (graph_capture_active()) {
            // DTK 26.10 cannot recover its per-thread stream if rocPRIM's
            // segment partitioning invalidates capture with a host sync.
            graph_capture_refuse("rocprim_argsort wide rows require host sync", false);
            return;
        }
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check_sort(hipStreamIsCapturing(stream, &capture));
        USER_CHECK(capture == hipStreamCaptureStatusNone)
            << "rocPRIM wide-row argsort cannot run during HIP stream capture";
    }
    size_t workspace_bytes = 0;
    const auto type = sort_type(x->dtype());
    const bool index64 = indices->dtype() == ns_int64;
    if (block_sort) {
        check_sort(rocprim_argsort_rows(nullptr, workspace_bytes, nullptr, nullptr, nullptr, nullptr,
            x->mem_ptr, input_indices->mem_ptr, nullptr, rows, width,
            values->mem_ptr, indices->mem_ptr, type, index64, descending, stream));
        return;
    }
    auto& allocator = runtime_executor().temp_allocator;
    const size_t keys_bytes = size_t(x->num) * x->dtype().dsize();
    const size_t perm_bytes = size_t(x->num) * sizeof(unsigned int);
    Allocation packed(allocator, keys_bytes), sorted(allocator, keys_bytes);
    Allocation perm_in(allocator, perm_bytes), perm_out(allocator, perm_bytes);
    auto sort = [&](void* workspace) {
        check_sort(rocprim_argsort_rows(workspace, workspace_bytes, packed.ptr, sorted.ptr,
            static_cast<unsigned int*>(perm_in.ptr), static_cast<unsigned int*>(perm_out.ptr),
            x->mem_ptr, input_indices->mem_ptr, offsets->ptr<int>(), rows, width,
            values->mem_ptr, indices->mem_ptr, type, index64, descending, stream));
    };
    sort(nullptr);
    Allocation workspace(allocator, std::max(size_t(1), workspace_bytes));
    sort(workspace.ptr);
}

VarPtr RocprimArgsortOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index || out != values) return nullptr;
    const int last_dim = int(v->shape.size()) - 1;
    if (standard_indices)
        return ArgsortOp::get_grad(out, dout, v, v_index, last_dim, indices);
    TensorPlacementScope placement(v->placement.explicit_backend
        ? v->placement : current_tensor_placement());
    static auto make_index = op_constructor<VarPtr, NanoVector, int64, NanoString>("index");
    static auto make_sort = op_constructor<vector<VarPtr>, Var*, Var*, Var*, bool, NanoString, bool>(
        "rocprim_argsort");
    VarPtr idx = make_index(v->shape, last_dim, ns_int32);
    auto sorted = make_sort(v, idx.ptr, offsets, descending, ns_int32, true);
    return ArgsortOp::get_grad(out, dout, v, v_index, last_dim, sorted[0].ptr);
}

} // namespace jittor
