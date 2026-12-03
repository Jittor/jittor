#include "ops/composite/mapped_activation_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_activation = op_constructor<VarPtr, vector<Var*>&&, string, int, bool, double, double>("mapped_activation");

MappedActivationOp::MappedActivationOp(vector<Var*>&& tensors, string kind, int option, bool backward, double first, double second)
    : kind(kind), option(option), backward(backward), first(first), second(second), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(kind == "gelu" || kind == "relu" || kind == "softmax" ||
               kind == "log_softmax" || kind == "silu" || kind == "hardswish" ||
               kind == "hardsigmoid" || kind == "hardtanh") << "unknown mapped activation";
    const size_t arity = !backward ? 1 : kind == "hardtanh" ? 4 : 2;
    USER_CHECK(tensors.size() == arity) << "invalid activation arity";
    USER_CHECK(kind != "gelu" || option == 0 || option == 1) << "invalid GELU approximation";
    results.push_back(create_output(nullptr, tensors[0]->dtype()));
}

void MappedActivationOp::infer_shape() {
    const auto& shape = operands[0]->shape;
    const int rank = shape.size();
    USER_CHECK((kind != "softmax" && kind != "log_softmax") || (option >= -std::max(rank, 1) && option < std::max(rank, 1)))
        << "softmax dimension out of range";
    USER_CHECK(!backward || operands[1]->shape == shape) << "activation gradient shape mismatch";
    if (kind == "hardtanh" && backward)
        USER_CHECK(operands[2]->dtype() == ns_bool && operands[2]->shape == shape &&
                   operands[3]->dtype() == operands[0]->dtype() && operands[3]->shape == shape)
            << "invalid hardtanh mask or zero";
    results[0]->set_shape(shape);
}

VarPtr MappedActivationOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    const bool normalized = kind == "softmax" || kind == "log_softmax";
    static auto unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto number = op_constructor<VarPtr, float, Var*>("number");
    static auto select = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    if (!backward) {
        if (kind == "hardtanh") {
            // Torch writes +0 in the saturated branch even for a NaN or
            // infinite cotangent. Multiplication by a zero slope cannot do so.
            auto x = unary(v, ns_float32);
            auto saturated = binary(binary(x, number(first, x), ns_less_equal),
                                    binary(x, number(second, x), ns_greater_equal), ns_logical_or);
            // Keep the input edge on the adjoint so a second derivative
            // returns an explicit zero even under missing_grad_error.
            return make_mapped_activation({dout, v, saturated, number(0, dout)},
                                          string(kind), option, true, first, second);
        }
        if (kind == "hardsigmoid" && v->dtype() != ns_float32) {
            auto grad = make_mapped_activation({unary(dout, ns_float32), unary(v, ns_float32)},
                                               string(kind), option, true, first, second);
            return unary(grad, v->dtype());
        }
        auto grad = make_mapped_activation({dout, normalized ? out : v}, string(kind), option, true, first, second);
        if (kind == "hardswish")
            return select(binary(v, number(-3, v), ns_less_equal), number(0, dout), grad);
        return grad;
    }
    USER_CHECK(kind != "softmax" && kind != "relu" && kind != "gelu")
        << "mapped_activation does not implement this second derivative";
    Var* g = operands[0];
    Var* x = operands[1];
    if (kind == "hardtanh") {
        if (v_index == 1) return number(0, x);
        if (v_index != 0) return nullptr;
        return make_mapped_activation({dout, x, operands[2], number(0, dout)},
                                      string(kind), option, true, first, second);
    }
    if (kind == "log_softmax") {
        auto probability = unary(x, ns_exp);
        auto weighted = binary(dout, probability, ns_multiply);
        if (v_index == 0)
            return binary(dout, reduce(weighted, ns_add, {option}, true), ns_subtract);
        return binary(unary(weighted, ns_negative), reduce(g, ns_add, {option}, true), ns_multiply);
    }
    if (kind == "silu") {
        // Differentiate g * s * (1 + x * (1-s)) in its original order.
        // Factoring the Hessian changes signed zeros and narrow rounding.
        auto s = unary(unary(unary(x, ns_float32), ns_sigmoid), x->dtype());
        auto complement = binary(number(1, x), s, ns_subtract);
        auto factor = binary(binary(x, complement, ns_multiply), number(1, x), ns_add);
        auto df = binary(dout, factor, ns_multiply);
        if (v_index == 0) return binary(df, s, ns_multiply);
        auto ds = binary(dout, binary(g, s, ns_multiply), ns_multiply);
        auto upstream = binary(unary(binary(ds, x, ns_multiply), ns_negative),
                               binary(df, g, ns_multiply), ns_add);
        // SigmoidBackward uses FP32 opmath, including for a narrow saved s.
        auto wide_s = unary(s, ns_float32);
        auto scaled = binary(unary(upstream, ns_float32),
                             binary(number(1, wide_s), wide_s, ns_subtract), ns_multiply);
        auto sigmoid_grad = unary(binary(scaled, wide_s, ns_multiply), x->dtype());
        return binary(binary(ds, complement, ns_multiply), sigmoid_grad, ns_add);
    }
    if (v_index == 0)
        return make_mapped_activation({dout, x}, string(kind), option, true, first, second);
    auto zero = number(0, x);
    if (kind == "hardsigmoid") return zero;
    auto gg = binary(dout, g, ns_multiply);
    auto inner = binary(binary(x, number(-3, x), ns_greater), binary(x, number(3, x), ns_less), ns_logical_and);
    return select(inner, binary(gg, number(3, x), ns_divide), zero);
}

void MappedActivationOp::run() {
    USER_ERROR << "mapped_activation requires a mapped accelerator implementation";
}

} // namespace jittor
