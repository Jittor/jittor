#include "ops/composite/mapped_pad_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_pad = op_constructor<VarPtr, vector<Var*>&&, NanoVector, string, double, bool, int64>("mapped_pad");

MappedPadOp::MappedPadOp(vector<Var*>&& tensors, NanoVector widths, string mode, double value, bool backward, int64 integer_value)
    : operands(tensors), widths(widths), mode(mode), value(value), integer_value(integer_value), backward(backward) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(mode == "constant" || mode == "reflect" || mode == "replicate") << "invalid padding mode";
    USER_CHECK(tensors.size() == (backward ? 2u : 1u)) << "invalid padding arity";
    result = create_output(nullptr, tensors[0]->dtype());
}

void MappedPadOp::infer_shape() {
    auto* input = operands.back();
    const int rank = input->shape.size(), pairs = widths.size() / 2;
    USER_CHECK(widths.size() % 2 == 0 && pairs <= rank) << "invalid pad widths";
    if (mode != "constant")
        USER_CHECK(pairs >= 1 && pairs <= 3 && (rank == pairs + 1 || rank == pairs + 2))
            << "invalid spatial pad dimensions";
    NanoVector shape;
    for (int axis = 0; axis < rank; ++axis) {
        auto size = input->shape[axis];
        int pair = rank - axis - 1;
        if (pair < pairs) {
            auto left = widths[2 * pair], right = widths[2 * pair + 1];
            USER_CHECK(mode != "reflect" || (left < size && right < size))
                << "reflection width must be smaller than its input dimension";
            size += left + right;
            USER_CHECK(size >= 0) << "negative padded size";
        }
        shape.push_back(size);
    }
    USER_CHECK(!backward || (operands[0]->shape == shape && operands[0]->dtype() == input->dtype()))
        << "invalid pad gradient";
    result->set_shape(backward ? input->shape : shape);
}

VarPtr MappedPadOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // Padding is linear in its input. Its adjoint's derivative w.r.t. the
    // cotangent is padding with zero fill; the saved input supplies only shape.
    if (backward)
        return v_index == 0 ? make_mapped_pad({dout}, widths, string(mode), 0., false, 0) : VarPtr();
    if (mode == "constant") {
        NanoVector reverse;
        for (auto width : widths) reverse.push_back(-width);
        return make_mapped_pad({dout}, reverse, string(mode), 0., false, 0);
    }
    return make_mapped_pad({dout, v}, widths, string(mode), 0., true, 0);
}

void MappedPadOp::run() {
    USER_ERROR << "mapped_pad requires a mapped accelerator implementation";
}

} // namespace jittor
