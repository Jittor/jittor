#include "ops/composite/mapped_cross_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_cross = op_constructor<VarPtr, Var*, Var*, int>("mapped_cross");

MappedCrossOp::MappedCrossOp(Var* a, Var* b, int axis)
    : a(a), b(b), axis(axis) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(a->dtype() == b->dtype()) << "cross requires matching dtypes";
    result = create_output(nullptr, a->dtype());
}

void MappedCrossOp::infer_shape() {
    USER_CHECK(a->shape == b->shape && axis >= 0 && axis < int(a->shape.size()) &&
               a->shape[axis] == 3) << "invalid cross geometry";
    result->set_shape(a->shape);
}

VarPtr MappedCrossOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return v_index == 0 ? make_mapped_cross(b, dout, axis) : make_mapped_cross(dout, a, axis);
}

void MappedCrossOp::run() {
    USER_ERROR << "mapped_cross requires a mapped accelerator implementation";
}

} // namespace jittor
