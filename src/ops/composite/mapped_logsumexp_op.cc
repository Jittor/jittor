#include "ops/composite/mapped_logsumexp_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

MappedLogsumexpOp::MappedLogsumexpOp(Var* input, NanoVector axes)
    : input(input), axes(axes) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(input->dtype().is_float()) << "logsumexp requires floating input";
    result = create_output(nullptr, input->dtype());
}

void MappedLogsumexpOp::infer_shape() {
    NanoVector shape;
    vector<bool> reduced(input->shape.size(), false);
    for (auto axis : axes) {
        USER_CHECK(axis >= 0 && axis < int(input->shape.size()) && !reduced[axis])
            << "invalid or repeated logsumexp dimension";
        reduced[axis] = true;
    }
    for (int i = 0; i < int(input->shape.size()); ++i)
        shape.push_back(reduced[i] ? 1 : input->shape[i]);
    result->set_shape(shape);
}

VarPtr MappedLogsumexpOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    static auto binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    auto weight = unary(binary(input, out, ns_subtract), ns_exp);
    auto grad = binary(dout, weight, ns_multiply);
    return grad->dtype() == input->dtype() ? move(grad) : unary(grad, input->dtype());
}

void MappedLogsumexpOp::run() {
    USER_ERROR << "mapped_logsumexp requires a mapped accelerator implementation";
}

} // namespace jittor
