// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/ternary_op.h"
#include "ops/unary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/layout_propagation.h"
#include "ops/op_register.h"

namespace jittor {

bool current_grad_create_graph();
Op* backward_grad_fn(Var*);
static inline bool direct_backward_leaf(Var* v) {
    return !backward_grad_fn(v)
        && !(v->flag(VarFlags::_had_backward_producer) && !v->is_stop_grad()
             && !v->flag(VarFlags::_requires_grad_disabled));
}
static inline bool grad_seed_requires_grad(Var* v) {
    if (!v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled)) return false;
    if (v->autograd_alias && v->autograd_alias->requires_grad()) return true;
    if (!v->input() && !v->flag(VarFlags::_explicit_requires_grad)) return false;
    if (!v->input()) return false;
    for (auto& edge : v->input()->_inputs) {
        if (edge.reverse().index >= 0 && grad_seed_requires_grad(edge.node->var())) return true;
    }
    return false;
}
static inline bool nondiff_leaf_branch(Var* v) {
    if (direct_backward_leaf(v)) return true;
    if (v->input() && v->input()->is_op(op_ids::unary())) {
        auto* op = static_cast<UnaryOp*>(v->input());
        return op->ns == ns_negative && direct_backward_leaf(op->x);
    }
    return false;
}

// Kernel template: ternary_op.jit.cc
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_broadcast = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
static auto make_broadcast_shape = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");

namespace {
thread_local bool in_ternary_dynamic_broadcast = false;
struct TernaryDynamicBroadcastScope {
    bool prev;
    TernaryDynamicBroadcastScope() : prev(in_ternary_dynamic_broadcast) {
        in_ternary_dynamic_broadcast = true;
    }
    ~TernaryDynamicBroadcastScope() {
        in_ternary_dynamic_broadcast = prev;
    }
};
} // namespace

static bool has_known_shape(const Var* v) {
    if (v->num < 0) return false;
    for (size_t i = 0; i < v->shape.size(); ++i) {
        if (v->shape[i] < 0) return false;
    }
    return true;
}

TernaryOp::TernaryOp(Var* cond, Var* x, Var* y) : cond(cond), x(x), y(y) {
    if (has_known_shape(cond) && has_known_shape(x) && has_known_shape(y)) {
        if (!nano_vector_content_eq(cond->shape, x->shape) || !nano_vector_content_eq(cond->shape, y->shape)) {
            auto cdim = cond->shape.size();
            auto xdim = x->shape.size();
            auto ydim = y->shape.size();
            size_t zdim = std::max(cdim, std::max(xdim, ydim));
            NanoVector bshape;
            for (size_t i = 0; i < zdim; ++i) {
                size_t ri = zdim - 1 - i;
                int64 cs = ri < cdim ? cond->shape[cdim - 1 - ri] : 1;
                int64 xs = ri < xdim ? x->shape[xdim - 1 - ri] : 1;
                int64 ys = ri < ydim ? y->shape[ydim - 1 - ri] : 1;
                int64 out = 1;
                if (cs != 1) out = cs;
                if (xs != 1) {
                    USER_SHAPE_CHECK(out == 1 || out == xs)
                        << "Shape not match" << x->shape << y->shape << cond->shape;
                    out = xs;
                }
                if (ys != 1) {
                    USER_SHAPE_CHECK(out == 1 || out == ys)
                        << "Shape not match" << x->shape << y->shape << cond->shape;
                    out = ys;
                }
                bshape.push_back(out);
            }
            VarPtr cc, xx, yy;
            if (!nano_vector_content_eq(cond->shape, bshape)) cc = make_broadcast_shape(cond, bshape, NanoVector()), cond = cc;
            if (!nano_vector_content_eq(x->shape, bshape)) xx = make_broadcast_shape(x, bshape, NanoVector()), x = xx;
            if (!nano_vector_content_eq(y->shape, bshape)) yy = make_broadcast_shape(y, bshape, NanoVector()), y = yy;
            forward(make_ternary(cond, x, y));
            return;
        }
    } else if (!in_ternary_dynamic_broadcast) {
        // Keep dynamic dependencies even when unresolved placeholder shapes
        // look identical (e.g., two (-3,) vars resolving to (1,) and (3,)).
        // BroadcastToOp defers strict mismatch checks until resolution and
        // re-infers its broadcast masks from explicit axes.
        VarPtr cc1 = make_broadcast(cond, x, NanoVector());
        VarPtr cc = make_broadcast(cc1, y, NanoVector());
        VarPtr xx = make_broadcast(x, cc, NanoVector());
        VarPtr yy = make_broadcast(y, cc, NanoVector());
        TernaryDynamicBroadcastScope scope;
        forward(make_ternary(cc, xx, yy));
        return;
    }
    {
        NanoVector axes;
        vector<VarPtr> sources;
        if (storage_layout_operands({cond, x, y}, axes, sources)) {
            StorageLayoutRewriteScope rewrite_scope;
            forward(storage_view_transpose(
                make_ternary(sources[0], sources[1], sources[2]), axes));
            return;
        }
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::element);
    set_flag(OpFlags::_manual_set_vnbb);
    cond->set_flag(VarFlags::_needed_by_backward);
    if (x->dtype() == y->dtype()) {
        z = create_output(nullptr, x->dtype());
    } else {
        z = create_output(nullptr, dtype_infer(x->ns, y->ns, x->flag(VarFlags::_is_scalar), y->flag(VarFlags::_is_scalar)));
    }
}

VarPtr TernaryOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index==0) return nullptr;
    VarPtr grad = dout;
    if (grad->dtype() != v->dtype())
        grad = make_unary(grad, v->dtype());
    auto zeros = make_number(0, v);
    VarPtr result = v_index==1
        ? make_ternary(cond, grad, zeros)
        : make_ternary(cond, zeros, grad);
    if (current_grad_create_graph() && !grad_seed_requires_grad(dout))
        result->set_stop_grad();
    return result;
}

void TernaryOp::infer_shape() {
    auto xdim = x->shape.size();
    auto ydim = y->shape.size();
    auto cdim = cond->shape.size();
    USER_CHECK(xdim==ydim && cdim==ydim) << "Number of dims should be the same.";
    NanoVector zshape;
    for (size_t i=0; i<xdim; i++) {
        auto xshape = x->shape[i];
        auto yshape = y->shape[i];
        auto cshape = cond->shape[i];
        auto shape = std::min(xshape, std::min(yshape, cshape));
        auto shape2 = std::max(xshape, std::max(yshape, cshape));
        zshape.push_back(shape2);
        USER_CHECK(shape==shape2) << "Shape not match" << x->shape << y->shape << cond->shape;
    }
    z->set_shape(zshape);
}

void TernaryOp::jit_prepare(JK& jk) {
    // Per operand, not one flag for all three: a strided condition used to put
    // the full unflattening on the two value operands as well, which are
    // usually the contiguous ones.
    bool cs = !cond->is_contiguous(), xs = !x->is_contiguous(), ys = !y->is_contiguous();
    uint cmask = cs ? cond->stride_pattern() : 0;
    uint xmask = xs ? x->stride_pattern() : 0;
    uint ymask = ys ? y->stride_pattern() : 0;
    jk << "«Tc:" << cond->dtype();
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << y->dtype();
    jk << "«Tz:" << z->dtype();
    jk << "«DIM=" << JK::hex(z->shape.size());
    jk << "«CSTRIDED=" << JK::hex(cs);
    jk << "«XSTRIDED=" << JK::hex(xs);
    jk << "«YSTRIDED=" << JK::hex(ys);
    // All four unconditionally: the template reads a per-operand mask from
    // inside the shared chain's `@if(TSMASK...)`, which a contiguous operand
    // still reaches, so leaving its mask out of the key would leave the
    // template with an undefined name rather than a zero.
    jk << "«CSMASK=" << JK::hex(cmask);
    jk << "«XSMASK=" << JK::hex(xmask);
    jk << "«YSMASK=" << JK::hex(ymask);
    // The axes any strided operand actually moves. One shared remainder chain
    // serves all three, so an axis none of them moves costs nothing.
    jk << "«TSMASK=" << JK::hex(cmask | xmask | ymask);
}



} // jittor
