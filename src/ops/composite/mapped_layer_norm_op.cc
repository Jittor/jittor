#include "ops/composite/mapped_layer_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_layer_norm = op_constructor<vector<VarPtr>, vector<Var*>&&, NanoVector, float64, bool>("mapped_layer_norm");

MappedLayerNormOp::MappedLayerNormOp(vector<Var*>&& tensors, NanoVector normalized_shape, float64 eps, bool backward)
    : normalized_shape(normalized_shape), eps(eps), backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    USER_CHECK(tensors.size() == (backward ? 6u : 3u)) << "invalid LayerNorm arity";
    if (backward) {
        for (int i : {1, 4, 5}) results.push_back(create_output(nullptr, tensors[i]->dtype()));
    } else {
        results.push_back(create_output(nullptr, tensors[0]->dtype()));
        for (int i = 0; i < 2; ++i) results.push_back(create_output(nullptr, tensors[0]->dtype()));
    }
}

void MappedLayerNormOp::infer_shape() {
    auto* x = operands[backward ? 1 : 0];
    const int leading = int(x->shape.size()) - int(normalized_shape.size());
    USER_CHECK(normalized_shape.size() && leading >= 0) << "invalid LayerNorm normalized shape";
    USER_CHECK(operands[backward ? 4 : 1]->shape == normalized_shape &&
               operands[backward ? 5 : 2]->shape == normalized_shape) << "LayerNorm affine shape mismatch";
    NanoVector stats;
    for (int i = 0; i < x->shape.size(); ++i) {
        USER_CHECK(i < leading || x->shape[i] == normalized_shape[i-leading]) << "LayerNorm input shape mismatch";
        stats.push_back_check_overflow(i < leading ? x->shape[i] : 1);
    }
    USER_CHECK(!backward || (operands[0]->shape == x->shape && operands[2]->shape == stats && operands[3]->shape == stats))
        << "LayerNorm saved tensor shape mismatch";
    results[0]->set_shape(x->shape);
    results[1]->set_shape(backward ? normalized_shape : stats);
    results[2]->set_shape(backward ? normalized_shape : stats);
}

void MappedLayerNormOp::grads(Var** douts, VarPtr* dins) {
    USER_CHECK(!backward) << "mapped_layer_norm does not implement second derivatives";
    if (!douts[0]) return;
    auto grad = make_mapped_layer_norm({douts[0], operands[0], results[1], results[2], operands[1], operands[2]},
                                     normalized_shape, eps, true);
    for (int i = 0; i < 3; ++i) dins[i] = move(grad[i]);
}

void MappedLayerNormOp::run() {
    USER_ERROR << "mapped_layer_norm requires a mapped accelerator implementation";
}

} // namespace jittor
