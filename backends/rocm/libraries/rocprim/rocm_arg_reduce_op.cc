#ifdef IS_ROCM
#include "rocm_arg_reduce_op.h"
#include "arg_reduce.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/composite/arg_reduce_op.h"
#include "ops/composite/op_capability.h"
#include "ops/op_register.h"
#include "runtime/tensor_placement.h"
#include <climits>

namespace jittor {
namespace {
bool supported(Var* input, Var*, NanoString, bool) {
    return input->dtype() == ns_float32 || input->dtype() == ns_float64
        || input->dtype() == ns_int32 || input->dtype() == ns_int64;
}
RegisterOpCapability<vector<VarPtr>, Var*, Var*, NanoString, bool> capability(
    BackendId::Rocm, OpCapability::SegmentedArgReduce, "rocm_arg_reduce", supported,
    {"float32", "float64", "int32", "int64"});
} // namespace

RocmArgReduceOp::RocmArgReduceOp(Var* input, Var* offsets, NanoString operation, bool keepdims)
    : x(input), offsets(offsets), indices(nullptr), values(nullptr),
      operation(operation), keepdims(keepdims) {
    USER_CHECK(supported(input, offsets, operation, keepdims)) << "Unsupported ROCm arg-reduction dtype";
    USER_CHECK(operation == ns_maximum || operation == ns_minimum) << "Expected argmax or argmin";
    USER_CHECK(input->num <= INT_MAX && offsets->dtype() == ns_int32)
        << "ROCm arg-reduction requires int32 segment offsets";
    if (!x->is_contiguous() || !offsets->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr oc = offsets->is_contiguous() ? VarPtr(offsets) : contiguous_storage(offsets);
        static auto make = op_constructor<vector<VarPtr>, Var*, Var*, NanoString, bool>("rocm_arg_reduce");
        auto res = make(xc.ptr, oc.ptr, operation, keepdims);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    indices = create_output(nullptr, ns_int32);
    values = create_output(nullptr, x->dtype());
    indices->set_flag(VarFlags::_needed_by_backward);
    offsets->set_flag(VarFlags::_needed_by_backward);
}

void RocmArgReduceOp::infer_shape() {
    USER_CHECK(x->shape.size() && x->shape[x->shape.size() - 1] > 0) << "Cannot arg-reduce an empty axis";
    NanoVector shape;
    int64 rows = 1;
    for (int i = 0; i + 1 < x->shape.size(); ++i) {
        shape.push_back(x->shape[i]);
        rows *= x->shape[i];
    }
    USER_CHECK(offsets->shape.size() == 1 && offsets->num == rows + 1)
        << "ROCm arg-reduction segment count does not match input";
    if (keepdims) shape.push_back(1);
    indices->set_shape(shape);
    values->set_shape(shape);
    if (!shape.size()) {
        indices->set_flag(VarFlags::_is_scalar);
        values->set_flag(VarFlags::_is_scalar);
    }
}

void RocmArgReduceOp::run() {
    const auto dtype = x->dtype() == ns_float32 ? RocprimScanType::Float32
        : x->dtype() == ns_float64 ? RocprimScanType::Float64
        : x->dtype() == ns_int32 ? RocprimScanType::Int32 : RocprimScanType::Int64;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(values->device_id));
    const int rows = int(values->num), width = int(x->shape[x->shape.size() - 1]);
    const int tiles = rocm_arg_reduce_tiles(rows, width);
    auto scratch = tiles > 1
        ? runtime_executor().alloc_temp(size_t(rows) * tiles * (x->dsize() + sizeof(int)))
        : Allocation();
    auto status = rocm_arg_reduce(x->mem_ptr, x->num, offsets->ptr<int>(), rows, width,
        values->mem_ptr, indices->ptr<int>(), dtype, operation == ns_minimum, stream, tiles, scratch.ptr);
    CHECK(status == hipSuccess) << "ROCm arg-reduction: " << hipGetErrorString(status);
}

VarPtr RocmArgReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index || out != values) return nullptr;
    TensorPlacementScope placement(v->placement.explicit_backend
        ? v->placement : current_tensor_placement());
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_reindex_reduce = op_constructor<
        VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>(
        "reindex_reduce");
    const int64 rows = values->num;
    VarPtr df = dout->dtype() == v->dtype() ? VarPtr(dout) : make_unary(dout, v->dtype());
    VarPtr flat_dout = make_reshape(df.ptr, NanoVector{rows});
    VarPtr flat_indices = make_reshape(indices, NanoVector{rows});
    VarPtr flat_dx = make_reindex_reduce(
        flat_dout.ptr, ns_add, NanoVector{v->num},
        vector<string>{"int64(@e1(i0))+int64(@e0(i0))"},
        vector<string>{"@e0(i0)<0"},
        vector<Var*>{flat_indices.ptr, offsets});
    return make_reshape(flat_dx.ptr, v->shape);
}
} // namespace jittor
#endif // IS_ROCM
