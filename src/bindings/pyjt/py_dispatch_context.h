#pragma once
#include "runtime/dispatch_context.h"
#include "core/var_holder.h"

namespace jittor {

// @pyjt(dispatch_context)
inline DispatchContext dispatch_context(const vector<VarHolder*>& inputs) {
    return query_dispatch_context(convert(inputs));
}

// Cheap proof for optimizer buffers in one placement. Scoped implicit inputs
// still need individual dispatch queries, and Python handles pending host copies.
// @pyjt(_matching_optimizer_layout)
inline bool matching_optimizer_layout(VarHolder* a, VarHolder* b, bool check_dtype) {
    const Var *x = a->var, *y = b->var;
    return x->shape == y->shape && (!check_dtype || x->dtype() == y->dtype())
        && x->device_id == y->device_id && x->placement == y->placement
        && (x->placement.explicit_backend || !current_tensor_placement().explicit_backend);
}

// Geometry accepted by the dense FP32 linear epilogue. The provider still
// owns SoC and precision admission and the registry chooses the implementation.
// @pyjt(_dense_fp32_linear_layout)
inline bool dense_fp32_linear_layout(VarHolder* input, VarHolder* weight, VarHolder* bias) {
    auto *x = input->var, *w = weight->var, *b = bias->var;
    const auto rank = x->shape.size();
    return rank >= 1 && w->shape.size() == 2 && b->shape.size() == 1
        && (x->num > 0 || x->shape[rank-1] == 0) && w->shape[0] > 0 && x->shape[rank-1] == w->shape[1]
        && b->shape[0] == w->shape[0] && x->dtype() == ns_float32
        && w->dtype() == ns_float32 && b->dtype() == ns_float32
        && x->is_contiguous() && w->is_contiguous() && b->is_contiguous();
}

// Inspect each triple in order before constructing a mutating op. The Python
// entry point preserves its ValueError/TypeError contract, while dense groups
// need no per-Var Python shape, dtype or storage calls.
// @pyjt(_fused_sgd_layout)
inline const char* fused_sgd_layout(const vector<VarHolder*>& parameters,
                                    const vector<VarHolder*>& velocities,
                                    const vector<VarHolder*>& gradients) {
    if (parameters.empty() || velocities.size() != parameters.size() ||
        gradients.size() != parameters.size()) return "count";
    bool dense = true;
    for (size_t i = 0; i < parameters.size(); ++i) {
        auto *p = parameters[i]->var, *v = velocities[i]->var, *g = gradients[i]->var;
        if (p->shape != v->shape || p->shape != g->shape) return "shape";
        if (p->dtype() != v->dtype() || p->dtype() != g->dtype()) return "dtype";
        if (p->dtype() != ns_float32) return "precision";
        dense &= p->is_contiguous() && v->is_contiguous() && g->is_contiguous();
    }
    return dense ? "dense" : "strided";
}

} // namespace jittor
