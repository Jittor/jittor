// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/elementwise/fast_silu_op.h"
#include "core/var.h"
#include "core/grad.h"
#include "core/graph.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastSiluOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static int fast_silu_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastSiluOp::FastSiluOp(Var* x) : x(x), y(nullptr), dout(nullptr), out(nullptr), dy(nullptr), bwd_mode(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        forward(ctor(xc.ptr));
        return;
    }
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    // Match the ready-input path for frozen tensors. A temporarily disabled
    // leaf still follows the edge snapshot rules in Op::init.
    if (x->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !x->flag(VarFlags::_requires_grad_disabled)) {
        x->set_flag(VarFlags::_needed_by_backward);
    }
}

FastSiluOp::FastSiluOp(Var* x, Var* y) : x(x), y(y), dout(nullptr), out(nullptr), dy(nullptr), bwd_mode(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    USER_CHECK(x->dtype() == y->dtype()) << "fast_silu fused mul dtype mismatch";
    if (!x->is_contiguous() || !y->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_silu");
        forward(ctor(xc ? xc.ptr : x, yc ? yc.ptr : y));
        return;
    }
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (x->is_stop_grad() && y->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(y))) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(x)) {
            y->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

FastSiluOp::FastSiluOp(Var* x, Var* dout, int bwd_mode)
    : x(x), y(bwd_mode == 4 ? dout : nullptr), dout(bwd_mode == 4 ? nullptr : dout),
      out(nullptr), dy(nullptr), bwd_mode(bwd_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    USER_CHECK(bwd_mode == 1 || bwd_mode == 3 || bwd_mode == 4)
        << "fast_silu invalid 2-input mode";
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    if (bwd_mode == 4) {
        // Mode 4 preserves the rounded SiLU boundary of two public ops.
        // The explicit two-input FastSiluOp still uses FP32 intermediates.
        USER_CHECK(x->dtype() == y->dtype()) << "fast_silu fused mul dtype mismatch";
        if (!x->is_contiguous() || !y->is_contiguous()) {
            VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
            VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
            static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
            forward(ctor(xc ? xc.ptr : x, yc ? yc.ptr : y, bwd_mode));
            return;
        }
        set_flag(OpFlags::_cuda, 1);
        set_flag(OpFlags::_cpu, 0);
        set_flag(OpFlags::_manual_set_vnbb);
        out = create_output(nullptr, x->dtype());
        if (runtime_flag_no_grad() || (x->is_stop_grad() && y->is_stop_grad())) {
            out->set_stop_grad();
        } else {
            set_flag(OpFlags::_grads);
            x->set_flag(VarFlags::_needed_by_backward);
            if (!x->is_stop_grad()) y->set_flag(VarFlags::_needed_by_backward);
        }
        return;
    }
    int ddt = fast_silu_dtype_id(dout->dtype());
    USER_CHECK(ddt == dt || ddt == 0) << "fast_silu bwd dout dtype mismatch";
    if (!x->is_contiguous() || !dout->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr dc = dout->is_contiguous() ? VarPtr() : contiguous_storage(dout);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
        forward(ctor(xc ? xc.ptr : x, dc ? dc.ptr : dout, bwd_mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (x->is_stop_grad() && dout->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(dout))) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(x)) {
            dout->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

FastSiluOp::FastSiluOp(Var* x, Var* dout, Var* y, int bwd_mode)
    : x(x), y(y), dout(dout), out(nullptr), dy(nullptr), bwd_mode(bwd_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    USER_CHECK(bwd_mode == 2) << "fast_silu invalid 3-input bwd_mode";
    USER_CHECK(x->dtype() == y->dtype()) << "fast_silu fused mul dtype mismatch";
    int dt = fast_silu_dtype_id(x->dtype());
    int ddt = fast_silu_dtype_id(dout->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    USER_CHECK(ddt == dt || ddt == 0) << "fast_silu bwd dout dtype mismatch";
    if (!x->is_contiguous() || !dout->is_contiguous() || !y->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr dc = dout->is_contiguous() ? VarPtr() : contiguous_storage(dout);
        VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int>("fast_silu");
        forward(ctor(xc ? xc.ptr : x, dc ? dc.ptr : dout, yc ? yc.ptr : y, bwd_mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (x->is_stop_grad() && dout->is_stop_grad() && y->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(dout) && grad_off(y))) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(x) || !grad_off(y)) {
            dout->set_flag(VarFlags::_needed_by_backward);
        }
        if (!grad_off(x) || !grad_off(dout)) {
            y->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

// This private view represents the SiLU node of an unobservable temporary.
// No activation buffer is allocated. Its single consumer reads the gate and
// computes rounded SiLU and multiply in the same kernel.
FastSiluOp::FastSiluOp(Var* x, int mode) : FastSiluOp(x) {
    USER_CHECK((mode == kSiluEdge || mode == kMaterializeSilu) && x->is_contiguous())
        << "invalid internal SiLU mode";
    bwd_mode = mode;
}

FastSiluOp::FastSiluOp(Var* left, Var* right, bool reversed)
    : FastSiluOp(reversed ? right : left, reversed ? left : right, 4) {
    this->reversed = reversed;
    ns = ns_multiply;
}

bool FastSiluOp::saves_input_for_backward(int index) const {
    auto active = [](Var* v) {
        return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
    };
    const bool dx = active(x), du = active(y), dg = active(dout);
    if (bwd_mode == kDualGrad || bwd_mode == kMaterializeSilu) return false;
    if (!dout) {
        if (index == int(reversed)) return dx || du;
        return index == int(!reversed) && y && dx;
    }
    // Backward modes take (x, dout[, up]). A derivative with respect to
    // a factor only needs the other factors and the original gate.
    if (index == 0) return dx || dg || du;
    if (index == 1) return dx || du;
    return index == 2 && y && (dx || dg);
}

// Internal first-order backward only. During create_graph we build the
// separate differentiable operations below instead.
FastSiluOp::FastSiluOp(Var* x, Var* y, Var* dout)
    : x(x), y(y), dout(dout), out(nullptr), dy(nullptr), bwd_mode(kDualGrad) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda && !current_grad_create_graph())
        << "rounded SwiGLU dual backward requires first-order CUDA gradients";
    USER_CHECK(x->dtype() == y->dtype() && x->dtype() == dout->dtype()
            && fast_silu_dtype_id(x->dtype()) >= 0)
        << "rounded SwiGLU backward dtype mismatch";
    USER_CHECK(x->is_contiguous() && y->is_contiguous() && dout->is_contiguous())
        << "rounded SwiGLU backward requires contiguous inputs";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    dy = create_output(nullptr, y->dtype());
    out->set_stop_grad();
    dy->set_stop_grad();
}

void FastSiluOp::grads(Var** douts, VarPtr* dins) {
    Var* g = douts[0];
    if (!g) return;
    const int gate_slot = reversed ? 1 : 0;
    const int up_slot = 1 - gate_slot;
    Var* x = input(gate_slot);
    Var* y = input(up_slot);
    auto needed = [&](Var* value) {
        return !value->is_stop_grad() && !is_requires_grad_disabled_edge(value, this)
            && grad_input_reachable(value);
    };
    const bool need_x = needed(x);
    const bool need_y = needed(y);
    // Node hooks may be registered after forward. They must see and be able
    // to replace d_silu before the SiLU derivative is applied.
    // A higher-order materialization can also feed d_silu. Accumulate
    // all contributions at the activation before taking its derivative.
    if (!current_grad_create_graph() && need_x && need_y && x->_outputs.size() == 1
            && g->is_contiguous()
            && g->shape == x->shape && g->dtype() == x->dtype()
            && !autograd_node_hooks_active_count.load(std::memory_order_relaxed)) {
        static auto both = op_constructor<vector<VarPtr>, Var*, Var*, Var*>("fast_silu");
        auto grads = both(x, y, g);
        if (ns == ns_multiply) mark_precomputed_grad(x, grads[0].ptr);
        dins[gate_slot] = move(grads[0]);
        dins[up_slot] = move(grads[1]);
        return;
    }
    static auto mul = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto silu = op_constructor<VarPtr, Var*>("fast_silu");
    static auto silu_grad = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
    auto product = [&](Var* other) {
        auto v = mul(other, g, ns_multiply);
        if (v->dtype() != x->dtype()) v = cast(v.ptr, x->dtype());
        return v;
    };
    if (need_x) {
        auto ds = product(y);
        dins[gate_slot] = ns == ns_multiply ? move(ds) : silu_grad(x, ds.ptr, 1);
    }
    if (need_y) {
        // Reconstruct the activation value from the private edge's gate
        // storage. Keep that edge in the graph so its original node hooks
        // and SiLU derivative run when a mixed derivative traverses it.
        static auto materialize = op_constructor<VarPtr, Var*, int>("fast_silu");
        auto s = ns == ns_multiply && current_grad_create_graph()
            ? materialize(x, kMaterializeSilu) : silu(x);
        dins[up_slot] = product(s.ptr);
    }
}

VarPtr FastSiluOp::grad(Var* out_v, Var* g, Var* v, int v_index) {
    (void)v;
    // UnpackSavedOpGuard replaces the graph slots, not the execution
    // pointers cached by FastSiluOp. Read the live operands for this VJP.
    Var* x = input(0);
    const bool fused_forward = bwd_mode == 0 && _inputs.size() > 1 && !_inputs[1].is_control();
    Var* y = bwd_mode == 2 ? input(2) : (fused_forward ? input(1) : nullptr);
    Var* dout = bwd_mode >= 1 && bwd_mode <= 3 ? input(1) : nullptr;
    VarPtr saved_x, saved_y, saved_dout;
    if (has_packed_saved_tensors() && current_grad_create_graph()) {
        static auto reconnect = op_constructor<VarPtr, Var*, Var*>("clone");
        auto restore = [](Var*& value, Var* original, VarPtr& hold) {
            if (value && value != original && !original->is_stop_grad()
                    && !original->flag(VarFlags::_requires_grad_disabled)) {
                hold = reconnect(value, original);
                value = hold.ptr;
            }
        };
        restore(x, this->x, saved_x);
        restore(y, this->y, saved_y);
        restore(dout, this->dout, saved_dout);
    }
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");

    // Materialization changes physical representation only. The logical
    // activation is its input, whose derivative must execute exactly once.
    if (bwd_mode == kMaterializeSilu) return g;
    if (bwd_mode == kSiluEdge) {
        if (is_precomputed_grad(out_v, g)) return g;
        static auto silu_grad = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
        return silu_grad(x, g, 1);
    }
    USER_CHECK(bwd_mode < 4) << "unexpected rounded SwiGLU gradient mode";
    if (bwd_mode == 0) {
        static auto make_bwd2 = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
        static auto make_bwd3 = op_constructor<VarPtr, Var*, Var*, Var*, int>("fast_silu");
        VarPtr g_bcast, g_cast;
        Var* gp = g;
        if (gp->shape != x->shape) {
            g_bcast = make_broadcast(gp, x->shape, NanoVector());
            gp = g_bcast.ptr;
        }
        int dt = fast_silu_dtype_id(x->dtype());
        int gdt = fast_silu_dtype_id(gp->dtype());
        if (gdt != dt && !(dt > 0 && gdt == 0)) {
            g_cast = make_unary(gp, dt > 0 ? ns_float32 : x->dtype());
            gp = g_cast.ptr;
        }
        if (!y) {
            return make_bwd2(x, gp, 1);
        }
        if (v_index == 1) {
            return make_bwd2(x, gp, 3);
        }
        return make_bwd3(x, gp, y, 2);
    }

    // Higher-order (create_graph=True) derivatives for backward modes 1..3
    // using standard differentiable ops in FP32 opmath.
    auto to_f32 = [&](Var* t, VarPtr& hold) -> Var* {
        if (t->dtype() == ns_float32) return t;
        hold = make_unary(t, ns_float32);
        return hold.ptr;
    };
    VarPtr xf_hold, df_hold, yf_hold, gf_hold;
    Var* xf = to_f32(x, xf_hold);
    Var* gf = to_f32(g, gf_hold);

    VarPtr sig = make_unary(xf, ns_sigmoid);

    auto make_dsilu_raw = [&]() -> VarPtr {
        VarPtr one = make_number(1.0f, xf);
        VarPtr oms = make_binary(one.ptr, sig.ptr, ns_subtract);
        VarPtr x_oms = make_binary(xf, oms.ptr, ns_multiply);
        VarPtr inner = make_binary(one.ptr, x_oms.ptr, ns_add);
        return make_binary(sig.ptr, inner.ptr, ns_multiply);
    };
    auto make_dsilu = [&]() -> VarPtr {
        VarPtr zero = make_number(0.0f, xf);
        VarPtr neg88 = make_number(-88.0f, xf);
        VarPtr under = make_binary(xf, neg88.ptr, ns_less);
        return make_ternary(under.ptr, zero.ptr, make_dsilu_raw().ptr);
    };
    auto make_d2silu = [&]() -> VarPtr {
        VarPtr one = make_number(1.0f, xf);
        VarPtr zero = make_number(0.0f, xf);
        VarPtr two = make_number(2.0f, xf);
        VarPtr neg88 = make_number(-88.0f, xf);
        VarPtr under = make_binary(xf, neg88.ptr, ns_less);
        VarPtr oms = make_binary(one.ptr, sig.ptr, ns_subtract);
        VarPtr two_sig = make_binary(two.ptr, sig.ptr, ns_multiply);
        VarPtr one_m_2s = make_binary(one.ptr, two_sig.ptr, ns_subtract);
        VarPtr inner = make_binary(two.ptr, make_binary(xf, one_m_2s.ptr, ns_multiply).ptr, ns_add);
        VarPtr sig_oms = make_binary(sig.ptr, oms.ptr, ns_multiply);
        VarPtr raw = make_binary(sig_oms.ptr, inner.ptr, ns_multiply);
        return make_ternary(under.ptr, zero.ptr, raw.ptr);
    };
    auto finish = [&](VarPtr res, NanoString target_dt) -> VarPtr {
        return (res->dtype() == target_dt) ? res : make_unary(res.ptr, target_dt);
    };

    if (bwd_mode == 1) {
        // out = dout * dsilu(x); inputs: (0: x, 1: dout)
        if (v_index == 0) {
            Var* df = to_f32(dout, df_hold);
            VarPtr scale = make_binary(gf, df, ns_multiply);
            return finish(make_binary(scale.ptr, make_d2silu().ptr, ns_multiply), x->dtype());
        }
        return finish(make_binary(gf, make_dsilu().ptr, ns_multiply), dout->dtype());
    }
    if (bwd_mode == 2) {
        // out = (dout * y) * dsilu(x); inputs: (0: x, 1: dout, 2: y)
        // Preserve parent chain-rule associativity:
        //   v_index == 0: (g * (dout * y)) * d2silu(x)
        //   v_index == 1: (g * dsilu(x)) * y
        //   v_index == 2: (g * dsilu(x)) * dout
        if (v_index == 0) {
            Var* df = to_f32(dout, df_hold);
            Var* yf = to_f32(y, yf_hold);
            VarPtr dy_scale = make_binary(df, yf, ns_multiply);
            VarPtr g_scale = make_binary(gf, dy_scale.ptr, ns_multiply);
            return finish(make_binary(g_scale.ptr, make_d2silu().ptr, ns_multiply), x->dtype());
        }
        VarPtr g_dsilu = make_binary(gf, make_dsilu().ptr, ns_multiply);
        if (v_index == 1) {
            Var* yf = to_f32(y, yf_hold);
            return finish(make_binary(g_dsilu.ptr, yf, ns_multiply), dout->dtype());
        }
        Var* df = to_f32(dout, df_hold);
        return finish(make_binary(g_dsilu.ptr, df, ns_multiply), y->dtype());
    }
    // bwd_mode == 3: unmasked out = dout * (x * sigmoid(x)); inputs: (0: x, 1: dout)
    if (v_index == 0) {
        Var* df = to_f32(dout, df_hold);
        VarPtr scale = make_binary(gf, df, ns_multiply);
        return finish(make_binary(scale.ptr, make_dsilu_raw().ptr, ns_multiply), x->dtype());
    }
    VarPtr s = make_binary(xf, sig.ptr, ns_multiply);
    return finish(make_binary(gf, s.ptr, ns_multiply), dout->dtype());
}

void FastSiluOp::infer_shape() {
    if (y) USER_CHECK(x->shape == y->shape) << "fast_silu fused mul shape mismatch";
    if (dout) USER_CHECK(x->shape == dout->shape) << "fast_silu bwd shape mismatch";
    out->set_shape(x->shape);
    if (bwd_mode == kSiluEdge) out->share_with(x);
    if (dy) dy->set_shape(x->shape);
}

void FastSiluOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num || bwd_mode == kSiluEdge) return;
    int dt = fast_silu_dtype_id(x->dtype());
    if (bwd_mode == kDualGrad) {
        cuda_fast_swiglu_grad(x->mem_ptr, y->mem_ptr, dout->mem_ptr,
            out->mem_ptr, dy->mem_ptr, out->num, dt);
    } else if (bwd_mode == 4) {
        cuda_fast_silu_mul(x->mem_ptr, y->mem_ptr, out->mem_ptr, out->num, dt, 1);
    } else if (bwd_mode != 0 && bwd_mode != kMaterializeSilu) {
        int ddt = fast_silu_dtype_id(dout->dtype());
        cuda_fast_silu_grad(
            x->mem_ptr, dout->mem_ptr, y ? y->mem_ptr : nullptr,
            out->mem_ptr, out->num, dt, ddt, bwd_mode);
    } else if (y) {
        cuda_fast_silu_mul(x->mem_ptr, y->mem_ptr, out->mem_ptr, out->num, dt, 0);
    } else {
        cuda_fast_silu(x->mem_ptr, out->mem_ptr, out->num, dt);
    }
#else
    USER_ERROR << "fast_silu requires CUDA";
#endif
}

} // namespace jittor
