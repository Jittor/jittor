#include "ops/composite/mapped_embedding_op.h"
#include "core/var.h"
#include "ops/op_register.h"

namespace jittor {

static auto make_mapped_embedding = op_constructor<VarPtr, vector<Var*>&&, int64, int64, bool, bool>("mapped_embedding");

MappedEmbeddingOp::MappedEmbeddingOp(vector<Var*>&& tensors, int64 num_embeddings, int64 padding_idx, bool scale_grad_by_freq, bool backward)
    : num_embeddings(num_embeddings), padding_idx(padding_idx), scale_grad_by_freq(scale_grad_by_freq), backward(backward), operands(tensors) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(tensors.size() == 2) << "embedding requires two inputs";
    results.push_back(create_output(nullptr, tensors[0]->dtype()));
}

void MappedEmbeddingOp::infer_shape() {
    const auto& table = operands[0]->shape;
    const auto& indices = operands[1]->shape;
    USER_CHECK(operands[1]->dtype() == ns_int32 || operands[1]->dtype() == ns_int64) << "embedding requires integer indices";
    if (backward) {
        USER_CHECK(table.size() == indices.size()+1 && num_embeddings >= 0) << "invalid embedding gradient";
        for (int i = 0; i < indices.size(); ++i)
            USER_CHECK(table[i] == indices[i]) << "embedding gradient shape mismatch";
        results[0]->set_shape({num_embeddings, table.at(-1)});
    } else {
        USER_CHECK(table.size() == 2 && table[0] == num_embeddings) << "invalid embedding table";
        NanoVector shape = indices;
        shape.push_back_check_overflow(table[1]);
        results[0]->set_shape(shape);
    }
}

VarPtr MappedEmbeddingOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    USER_CHECK(!backward) << "mapped_embedding does not implement second derivatives";
    if (v_index != 0) return nullptr;
    return make_mapped_embedding({dout, operands[1]}, num_embeddings, padding_idx, scale_grad_by_freq, true);
}

void MappedEmbeddingOp::run() {
    USER_ERROR << "mapped_embedding requires a mapped accelerator implementation";
}

} // namespace jittor
