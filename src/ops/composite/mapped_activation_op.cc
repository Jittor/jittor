#include "ops/composite/mapped_activation_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_activation = op_constructor<VarPtr, vector<Var*>&&, string, int, bool>("mapped_activation");

MappedActivationOp::MappedActivationOp(vector<Var*>&& tensors, string kind, int option, bool backward)
    : kind(kind), option(option), backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(kind == "gelu" || kind == "relu" || kind == "softmax") << "unknown mapped activation";
    USER_CHECK(tensors.size() == (backward ? 2u : 1u)) << "invalid activation arity";
    USER_CHECK(kind != "gelu" || option == 0 || option == 1) << "invalid GELU approximation";
    results.push_back(create_output(nullptr, tensors[0]->dtype()));
}

void MappedActivationOp::infer_shape() {
    const auto& shape = operands[0]->shape;
    const int rank = shape.size();
    USER_CHECK(kind != "softmax" || (option >= -std::max(rank, 1) && option < std::max(rank, 1)))
        << "softmax dimension out of range";
    USER_CHECK(!backward || operands[1]->shape == shape) << "activation gradient shape mismatch";
    results[0]->set_shape(shape);
}

VarPtr MappedActivationOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    USER_CHECK(!backward) << "mapped_activation does not implement second derivatives";
    return make_mapped_activation({dout, kind == "softmax" ? out : v}, string(kind), option, true);
}

void MappedActivationOp::run() {
    USER_ERROR << "mapped_activation requires a mapped accelerator implementation";
}

} // namespace jittor
