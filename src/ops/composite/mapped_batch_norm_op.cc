#include "ops/composite/mapped_batch_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_batch_norm = op_constructor<vector<VarPtr>, vector<Var*>&&, bool, float64, float64, bool>("mapped_batch_norm");

MappedBatchNormOp::MappedBatchNormOp(vector<Var*>&& tensors, bool training, float64 momentum, float64 eps, bool backward)
    : training(training), momentum(momentum), eps(eps), backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    USER_CHECK(tensors.size() == (backward ? 7u : 5u)) << "invalid BatchNorm arity";
    results.push_back(create_output(nullptr, tensors[backward ? 1 : 0]->dtype()));
    for (int i = 0; i < 2; ++i)
        results.push_back(create_output(nullptr, tensors[backward ? 2 : 1]->dtype()));
}

void MappedBatchNormOp::infer_shape() {
    auto* x = operands[backward ? 1 : 0];
    USER_CHECK(x->shape.size() >= 2) << "BatchNorm requires a channel dimension";
    NanoVector channels{x->shape[1]};
    for (int i = backward ? 2 : 1; i < (backward ? 7 : 5); ++i)
        USER_CHECK(operands[i]->shape == channels) << "BatchNorm channel shape mismatch";
    USER_CHECK(!backward || operands[0]->shape == x->shape) << "BatchNorm gradient shape mismatch";
    results[0]->set_shape(x->shape);
    results[1]->set_shape(channels);
    results[2]->set_shape(channels);
}

void MappedBatchNormOp::grads(Var** douts, VarPtr* dins) {
    USER_CHECK(!backward) << "mapped_batch_norm does not implement second derivatives";
    if (!douts[0]) return;
    auto grad = make_mapped_batch_norm({douts[0], operands[0], operands[1], operands[3], operands[4], results[1], results[2]},
                                     training, momentum, eps, true);
    for (int i = 0; i < 3; ++i) dins[i] = move(grad[i]);
}

void MappedBatchNormOp::run() {
    USER_ERROR << "mapped_batch_norm requires a mapped accelerator implementation";
}

} // namespace jittor
