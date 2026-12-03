#include "ops/composite/mapped_convolution_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_convolution = op_constructor<vector<VarPtr>, vector<Var*>&&, NanoVector, NanoVector, NanoVector, int, bool, bool>("mapped_convolution");

MappedConvolutionOp::MappedConvolutionOp(vector<Var*>&& tensors, NanoVector stride, NanoVector padding, NanoVector dilation, int groups, bool hf32, bool backward)
    : stride(stride), padding(padding), dilation(dilation), groups(groups), hf32(hf32), backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    const size_t first = backward ? 1 : 0;
    USER_CHECK(tensors.size() == first + 2 || tensors.size() == first + 3) << "invalid convolution arity";
    if (backward) {
        for (size_t i = first; i < tensors.size(); ++i) results.push_back(create_output(nullptr, tensors[i]->dtype()));
    } else {
        results.push_back(create_output(nullptr, tensors[0]->dtype()));
    }
}

void MappedConvolutionOp::infer_shape() {
    int first = backward ? 1 : 0;
    const auto& x = operands[first]->shape;
    const auto& w = operands[first+1]->shape;
    const int rank = x.size();
    USER_CHECK((rank == 4 || rank == 5) && w.size() == rank) << "invalid convolution ranks";
    USER_CHECK(groups > 0 && w[0] % groups == 0 && x[1] % groups == 0 && w[1] == x[1] / groups)
        << "convolution channel mismatch";
    USER_CHECK(stride.size() == rank-2 && padding.size() == rank-2 && dilation.size() == rank-2)
        << "convolution spatial parameter rank mismatch";
    NanoVector y{x[0], w[0]};
    for (int i = 0; i < rank-2; ++i) {
        USER_CHECK(stride[i] > 0 && dilation[i] > 0 && padding[i] >= 0 && w[i+2] > 0)
            << "invalid convolution geometry";
        const __int128 span = (__int128)x[i+2] + 2 * (__int128)padding[i]
                              - (__int128)dilation[i] * (w[i+2]-1) - 1;
        USER_CHECK(span >= 0 && span / stride[i] < INT64_MAX) << "invalid convolution output extent";
        y.push_back_check_overflow(int64(span / stride[i] + 1));
    }
    USER_CHECK(operands.size() == first+2 || operands[first+2]->shape == NanoVector{w[0]})
        << "convolution bias shape mismatch";
    if (backward) {
        USER_CHECK(operands[0]->shape == y) << "convolution gradient shape mismatch";
        for (int i = 0; i < results.size(); ++i) results[i]->set_shape(operands[i+1]->shape);
    } else results[0]->set_shape(y);
}

void MappedConvolutionOp::grads(Var** douts, VarPtr* dins) {
    USER_CHECK(!backward) << "mapped_convolution does not implement second derivatives";
    if (!douts[0]) return;
    vector<Var*> grad_inputs{douts[0], operands[0], operands[1]};
    if (operands.size() == 3) grad_inputs.push_back(operands[2]);
    auto grad = make_mapped_convolution(move(grad_inputs), stride, padding, dilation, groups, hf32, true);
    for (size_t i = 0; i < grad.size(); ++i) dins[i] = move(grad[i]);
}

void MappedConvolutionOp::run() {
    USER_ERROR << "mapped_convolution requires a mapped accelerator implementation";
}

} // namespace jittor
