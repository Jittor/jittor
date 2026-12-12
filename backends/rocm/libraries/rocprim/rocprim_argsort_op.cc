#include "rocprim_argsort_op.h"
#include "argsort.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/composite/argsort_op.h"
#include "ops/composite/op_capability.h"
#include "runtime/graph_capture.h"
#include <climits>

namespace jittor {
namespace {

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
    : x(input), input_indices(input_indices), offsets(offsets), descending(descending) {
    USER_CHECK(supported(input, input_indices, offsets, descending, dtype, uniform_rows))
        << "rocPRIM argsort requires uniform rows and supported keys and indices";
    USER_CHECK(x->is_contiguous() && input_indices->is_contiguous() && offsets->is_contiguous())
        << "rocPRIM argsort requires contiguous inputs";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    indices = create_output(nullptr, dtype);
    values = create_output(nullptr, x->dtype());
    indices->set_flag(VarFlags::_needed_by_backward);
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
        check_sort(rocprim_argsort_rows(nullptr, workspace_bytes, nullptr, nullptr,
            x->mem_ptr, input_indices->mem_ptr, nullptr, rows, width,
            values->mem_ptr, indices->mem_ptr, type, index64, descending, stream));
        return;
    }
    auto& allocator = runtime_executor().temp_allocator;
    const size_t keys_bytes = size_t(x->num) * x->dtype().dsize();
    Allocation packed(allocator, keys_bytes), sorted(allocator, keys_bytes);
    auto sort = [&](void* workspace) {
        check_sort(rocprim_argsort_rows(workspace, workspace_bytes, packed.ptr, sorted.ptr,
            x->mem_ptr, input_indices->mem_ptr, offsets->ptr<int>(), rows, width,
            values->mem_ptr, indices->mem_ptr, type, index64, descending, stream));
    };
    sort(nullptr);
    Allocation workspace(allocator, std::max(size_t(1), workspace_bytes));
    sort(workspace.ptr);
}

VarPtr RocprimArgsortOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return ArgsortOp::get_grad(out, dout, v, v_index, int(v->shape.size()) - 1, indices);
}

} // namespace jittor
