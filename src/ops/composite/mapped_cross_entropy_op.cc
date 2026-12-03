#include "ops/composite/mapped_cross_entropy_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_cross_entropy = op_constructor<vector<VarPtr>, vector<Var*>&&, bool>("mapped_cross_entropy");

MappedCrossEntropyOp::MappedCrossEntropyOp(vector<Var*>&& tensors, bool backward)
    : backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    USER_CHECK(tensors.size() == (backward ? 3u : 2u)) << "invalid cross entropy arity";
    for (int i = 0; i < (backward ? 1 : 4); ++i) results.push_back(create_output(nullptr, tensors[backward ? 1 : 0]->dtype()));
}

void MappedCrossEntropyOp::infer_shape() {
    const auto& logits = operands[backward ? 1 : 0]->shape;
    USER_CHECK(logits.size() == 2) << "cross entropy expects a logits matrix";
    NanoVector rows{logits[0]};
    USER_CHECK(operands[backward ? 2 : 1]->shape == rows) << "cross entropy label shape mismatch";
    if (backward) {
        USER_CHECK(operands[0]->shape == rows) << "cross entropy gradient shape mismatch";
        results[0]->set_shape(logits);
    } else {
        for (int i = 0; i < 4; ++i) results[i]->set_shape(i == 1 ? logits : rows);
    }
}

void MappedCrossEntropyOp::grads(Var** douts, VarPtr* dins) {
    USER_CHECK(!backward) << "mapped_cross_entropy does not implement second derivatives";
    if (!douts[0]) return;
    auto grad = make_mapped_cross_entropy({douts[0], results[1], operands[1]}, true);
    dins[0] = move(grad[0]);
}

void MappedCrossEntropyOp::run() {
    USER_ERROR << "mapped_cross_entropy requires a mapped accelerator implementation";
}

} // namespace jittor
