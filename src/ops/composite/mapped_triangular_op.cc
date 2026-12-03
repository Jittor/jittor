#include "ops/composite/mapped_triangular_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_triangular = op_constructor<VarPtr, Var*, int64, bool>("mapped_triangular");

MappedTriangularOp::MappedTriangularOp(Var* input, int64 diagonal, bool upper)
    : input(input), diagonal(diagonal), upper(upper) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    result = create_output(nullptr, input->dtype());
}

void MappedTriangularOp::infer_shape() {
    USER_CHECK(input->shape.size() >= 2) << "triangular input must be at least a matrix";
    result->set_shape(input->shape);
}

VarPtr MappedTriangularOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return make_mapped_triangular(dout, diagonal, upper);
}

void MappedTriangularOp::run() {
    USER_ERROR << "mapped_triangular requires a mapped accelerator implementation";
}

} // namespace jittor
