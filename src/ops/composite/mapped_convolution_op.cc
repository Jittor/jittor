#include "ops/composite/mapped_convolution_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_convolution = op_constructor<vector<VarPtr>, vector<Var*>&&, NanoVector, NanoVector, NanoVector, int, bool, bool, NanoVector>("mapped_convolution");

MappedConvolutionOp::MappedConvolutionOp(vector<Var*>&& tensors, NanoVector stride, NanoVector padding, NanoVector dilation, int groups, bool hf32, bool backward, NanoVector output_padding)
    : stride(stride), padding(padding), dilation(dilation), output_padding(output_padding), groups(groups), hf32(hf32), backward(backward), operands(tensors) {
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
    const bool transposed = output_padding.size() != 0;
    USER_CHECK(!transposed || (rank == 4 && output_padding.size() == rank - 2))
        << "transpose convolution requires two output padding dimensions";
    USER_CHECK(groups > 0 && w[0] % groups == 0 && (transposed
            ? x[1] == w[0] : (x[1] % groups == 0 && w[1] == x[1] / groups)))
        << "convolution channel mismatch";
    USER_CHECK(stride.size() == rank-2 && padding.size() == rank-2 && dilation.size() == rank-2)
        << "convolution spatial parameter rank mismatch";
    const __int128 channels = transposed ? (__int128)w[1] * groups : w[0];
    USER_CHECK(channels <= INT64_MAX) << "convolution channel overflow";
    NanoVector y{x[0]};
    y.push_back_check_overflow(int64(channels));
    for (int i = 0; i < rank-2; ++i) {
        USER_CHECK(stride[i] > 0 && dilation[i] > 0 && padding[i] >= 0 && w[i+2] > 0)
            << "invalid convolution geometry";
        if (transposed) {
            USER_CHECK(output_padding[i] >= 0 && output_padding[i] < std::max(stride[i], dilation[i]))
                << "invalid transpose convolution output padding";
            const __int128 size = (__int128)(x[i+2]-1) * stride[i] - 2 * (__int128)padding[i]
                + (__int128)dilation[i] * (w[i+2]-1) + output_padding[i] + 1;
            USER_CHECK(size > 0 && size <= INT64_MAX) << "invalid transpose convolution output extent";
            y.push_back_check_overflow(int64(size));
            continue;
        }
        const __int128 span = (__int128)x[i+2] + 2 * (__int128)padding[i]
                              - (__int128)dilation[i] * (w[i+2]-1) - 1;
        USER_CHECK(span >= 0 && span / stride[i] < INT64_MAX) << "invalid convolution output extent";
        y.push_back_check_overflow(int64(span / stride[i] + 1));
    }
    USER_CHECK(operands.size() == first+2 || operands[first+2]->shape == NanoVector{y[1]})
        << "convolution bias shape mismatch";
    if (backward) {
        USER_CHECK(operands[0]->shape == y) << "convolution gradient shape mismatch";
        for (int i = 0; i < results.size(); ++i) results[i]->set_shape(operands[i+1]->shape);
    } else results[0]->set_shape(y);
}

void MappedConvolutionOp::grads(Var** douts, VarPtr* dins) {
    if (backward) {
        USER_CHECK(output_padding.size()) << "mapped_convolution does not implement second derivatives";
        // The adjoint is bilinear in the cotangent and each opposite operand.
        auto conv = [&](Var* x, Var* w) {
            return make_mapped_convolution({x, w}, stride, padding, dilation, groups, hf32, false, output_padding);
        };
        auto adjoint = [&](Var* x, Var* w) {
            return make_mapped_convolution({operands[0], x, w}, stride, padding, dilation, groups, hf32, true, output_padding);
        };
        static auto add = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
        if (douts[0]) {
            dins[0] = move(conv(douts[0], operands[2])[0]);
            dins[2] = move(adjoint(douts[0], operands[2])[1]);
        }
        if (douts[1]) {
            auto term = conv(operands[1], douts[1]);
            dins[0] = dins[0] ? add(dins[0], term[0], ns_add) : move(term[0]);
            dins[1] = move(adjoint(operands[1], douts[1])[0]);
        }
        if (results.size() == 3 && douts[2]) {
            static auto broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
            auto term = broadcast(douts[2], operands[0]->shape, {0, 2, 3});
            dins[0] = dins[0] ? add(dins[0], term, ns_add) : move(term);
        }
        return;
    }
    if (!douts[0]) return;
    vector<Var*> grad_inputs{douts[0], operands[0], operands[1]};
    if (operands.size() == 3) grad_inputs.push_back(operands[2]);
    auto grad = make_mapped_convolution(move(grad_inputs), stride, padding, dilation, groups, hf32, true, output_padding);
    for (size_t i = 0; i < grad.size(); ++i) dins[i] = move(grad[i]);
}

void MappedConvolutionOp::run() {
    USER_ERROR << "mapped_convolution requires a mapped accelerator implementation";
}

} // namespace jittor
