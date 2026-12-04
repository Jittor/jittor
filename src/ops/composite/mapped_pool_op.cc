#include "ops/composite/mapped_pool_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_pool = op_constructor<vector<VarPtr>, vector<Var*>&&, NanoVector, NanoVector, NanoVector, NanoVector, bool, bool, bool, bool, bool>("mapped_pool");

MappedPoolOp::MappedPoolOp(vector<Var*>&& tensors, NanoVector kernel, NanoVector stride, NanoVector padding, NanoVector output_shape, bool maximum, bool ceil_mode, bool include_pad, bool backward, bool indexed_values)
    : kernel(kernel), stride(stride), padding(padding), output_shape(output_shape), maximum(maximum), ceil_mode(ceil_mode), include_pad(include_pad), backward(backward), indexed_values(indexed_values), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    USER_CHECK(!indexed_values || maximum) << "indexed values require max pooling";
    USER_CHECK(tensors.size() == (backward ? (maximum ? 3u : 2u) : gather_only() ? 2u : 1u)) << "invalid pooling arity";
    USER_CHECK((kernel.size() == 2 || ((!maximum || indexed_values) && kernel.size() == 3)) &&
               stride.size() == kernel.size() && padding.size() == kernel.size())
        << "invalid pooling geometry";
    results.push_back(create_output(nullptr, tensors[backward ? 1 : 0]->dtype()));
    if (maximum && !backward && !gather_only()) results.push_back(create_output(nullptr, ns_int32));
}

void MappedPoolOp::infer_shape() {
    auto* x = operands[backward ? 1 : 0];
    USER_CHECK(x->shape.size() == kernel.size() + 2 && output_shape.size() == x->shape.size() &&
               x->shape[0] == output_shape[0] && x->shape[1] == output_shape[1])
        << "invalid pooling shapes";
    if (backward) {
        USER_CHECK(operands[0]->shape == output_shape && (!maximum ||
                   (operands[2]->shape == output_shape && operands[2]->dtype() == ns_int32)))
            << "invalid pooling gradient or indices";
        results[0]->set_shape(x->shape);
    } else {
        results[0]->set_shape(output_shape);
        if (gather_only()) {
            USER_CHECK(operands[1]->shape == output_shape && operands[1]->dtype() == ns_int32)
                << "invalid max pooling winner indices";
        } else if (maximum) results[1]->set_shape(output_shape);
    }
}

void MappedPoolOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    if (backward) {
        USER_CHECK(!maximum || indexed_values) << "mapped max pooling does not implement second derivatives";
        static auto contiguous = op_constructor<VarPtr, Var*>("contiguous");
        VarPtr dense;
        if (maximum && !douts[0]->is_contiguous()) dense = contiguous(douts[0]);
        vector<Var*> inputs{dense ? dense.ptr : douts[0]};
        if (maximum) inputs.push_back(operands[2]);
        auto pooled = make_mapped_pool(move(inputs), kernel, stride, padding, output_shape, maximum,
                                       ceil_mode, include_pad, false, indexed_values);
        dins[0] = move(pooled[0]);
        return;
    }
    // The CANN max-pool gradient with int32 indices accepts FP32 operands.
    // Indices already select the winners. Accumulate overlapping windows in
    // FP32 and round once when returning the input gradient.
    const auto dtype = operands[0]->dtype();
    const bool widen = maximum && (dtype == ns_float16 || dtype == ns_bfloat16);
    static auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr wide_input, wide_grad;
    if (widen) {
        wide_input = cast(operands[0], ns_float32);
        wide_grad = cast(douts[0], ns_float32);
    }
    vector<Var*> grad_inputs{widen ? wide_grad.ptr : douts[0], widen ? wide_input.ptr : operands[0]};
    if (maximum) grad_inputs.push_back(gather_only() ? operands[1] : results[1]);
    auto grad = make_mapped_pool(move(grad_inputs), kernel, stride, padding, output_shape,
                                 maximum, ceil_mode, include_pad, true, indexed_values);
    dins[0] = widen ? cast(grad[0], dtype) : move(grad[0]);
}

void MappedPoolOp::run() {
    USER_ERROR << "mapped_pool requires a mapped accelerator implementation";
}

} // namespace jittor
