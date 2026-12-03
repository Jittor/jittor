#include "ops/composite/mapped_atan2_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

MappedAtan2Op::MappedAtan2Op(Var* y, Var* x)
    : y(y), x(x) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(y->dtype() == x->dtype() && x->dtype().is_float()) << "atan2 requires matching floating dtypes";
    result = create_output(nullptr, y->dtype());
}

void MappedAtan2Op::infer_shape() {
    USER_CHECK(y->shape == x->shape) << "broadcast atan2 operands before dispatch";
    result->set_shape(x->shape);
}

VarPtr MappedAtan2Op::grad(Var* out, Var* dout, Var* v, int v_index) {
    static auto binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto number = op_constructor<VarPtr, float, Var*>("number");
    auto norm = binary(binary(x, x, ns_multiply), binary(y, y, ns_multiply), ns_add);
    auto inverse = binary(number(1, norm), norm, ns_divide);
    auto scaled = v_index == 0 ? binary(dout, x, ns_multiply) : binary(dout, unary(y, ns_negative), ns_multiply);
    return binary(scaled, inverse, ns_multiply);
}

void MappedAtan2Op::run() {
    USER_ERROR << "mapped_atan2 requires a mapped accelerator implementation";
}

} // namespace jittor
