// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <limits>
#include "core/var.h"
#include "ops/reindex_reduce_op.h"
#include "ops/op_register.h"
#include "ops/composite/index_bounds.h"
#ifndef JIT
#include "ops/reindex_op.h"
#include "ops/unary_op.h"
#include "runtime/backend.h"
#endif

namespace jittor {

#ifndef JIT
EXTERN_LIB int amp_reg;
DECLARE_RUNTIME_FLAG(bool, no_grad);
static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");
static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_broadcast_to_var = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");


ReindexReduceOp::ReindexReduceOp(Var* y, NanoString op, NanoVector shape, vector<string>&& indexes, vector<string>&& overflow_conditions, vector<Var*>&& extras)
    : y(y), shape(shape), indexes(move(indexes)), overflow_conditions(move(overflow_conditions)), extras(extras) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::reduce);
    if (op.get(NanoString::_no_need_back_in))
        set_flag(OpFlags::_manual_set_vnbb);
    ns = op;
    USER_CHECK(ns.is_binary() || ns == ns_void)
        << "reindex_reduce requires a binary reduction or void, got" << ns;
    const auto& policy = backend_ops(construction_target_backend(y)).execution;
    const bool widen_f32 = !policy.native_low_precision_reduction && !(amp_reg & 32)
        && (y->dtype() == ns_float16 || y->dtype() == ns_bfloat16);
    if (ns == ns_mean) {
        NanoString out_dt = (y->dtype() == ns_bool)
            ? ns_float32
            : reduce_dtype_infer(ns_mean, y->ns, policy.preserve_reduction_dtype);
        NanoString count_dt = (out_dt == ns_float64 || out_dt == ns_complex128)
            ? ns_float64
            : ns_float32;
        NanoString acc_dt = widen_f32 ? ns_float32 : out_dt;
        VarPtr y_in = (y->dtype() == acc_dt) ? VarPtr(y) : make_unary(y, acc_dt);
        VarPtr sum = make_reindex_reduce(
            y_in, ns_add, this->shape, clone(this->indexes),
            clone(this->overflow_conditions), clone(this->extras));
        VarPtr one;
        if (count_dt == ns_float64) {
            double one_val = 1.0;
            one = make_array(&one_val, {}, ns_float64);
        } else {
            float one_val = 1.0f;
            one = make_array(&one_val, {}, ns_float32);
        }
        one->device_id = y->device_id;
        if (y->placement.explicit_backend) one->placement = y->placement;
        one->set_stop_grad();
        VarPtr ones = make_broadcast_to_var(one, y, NanoVector());
        ones->set_stop_grad();
        VarPtr count = make_reindex_reduce(
            ones, ns_add, this->shape, clone(this->indexes),
            clone(this->overflow_conditions), clone(this->extras));
        count->set_stop_grad();
        VarPtr one_c = make_number(1.0f, count);
        one_c->set_stop_grad();
        VarPtr safe_count = make_binary(count, one_c, ns_maximum);
        safe_count->set_stop_grad();
        VarPtr res = make_binary(sum, safe_count, ns_divide);
        if (res->dtype() != out_dt) res = make_unary(res, out_dt);
        forward(res);
        return;
    }
    if (ns == ns_add && widen_f32) {
        widen_add_f32 = true;
        set_flag(OpFlags::_has_gopt);
    }
    x = create_output(nullptr, y->dtype());
    for (auto e : this->extras) {
        if (e->shape != y->shape) {
            e->set_flag(VarFlags::_stop_fuse);
        }
        if (op.get(NanoString::_no_need_back_in))
            e->set_flag(VarFlags::_needed_by_backward);
    }
}

void ReindexReduceOp::graph_optimize() {
    if (!widen_add_f32 || ns != ns_add) return;
    widen_add_f32 = false;
    if (!y || !x || x->is_finished()
            || (y->dtype() != ns_float16 && y->dtype() != ns_bfloat16))
        return;
    for (const auto& edge : _inputs)
        if (edge.is_control()) return;
    const bool was_stopped = is_stop_grad() || x->is_stop_grad();
    const auto op_amp = flag(OpFlags::_prefer_32, OpFlags::_amp_nbits);
    struct ScopedNoGrad {
        bool& flag;
        bool prev;
        ScopedNoGrad(bool target) : flag(runtime_flag_no_grad()), prev(flag) {
            flag = target;
        }
        ~ScopedNoGrad() { flag = prev; }
    } no_grad_guard(was_stopped);

    VarPtr y_f32 = make_unary(y, ns_float32);
    auto* cast_in_op = static_cast<UnaryOp*>(y_f32->input());
    cast_in_op->set_flag(OpFlags::_prefer_32, op_amp, OpFlags::_amp_nbits);

    VarPtr acc = make_reindex_reduce(
        y_f32, ns, shape, clone(indexes), clone(overflow_conditions), clone(extras));
    auto* rrop = static_cast<ReindexReduceOp*>(acc->input());
    rrop->set_flag(OpFlags::_prefer_32, op_amp, OpFlags::_amp_nbits);
    rrop->wrap_neg = wrap_neg;
    rrop->check_bounds = check_bounds;

    VarPtr out_cast = make_unary(acc, x->dtype());
    auto* cast_out_op = static_cast<UnaryOp*>(out_cast->input());
    cast_out_op->set_flag(OpFlags::_prefer_32, op_amp, OpFlags::_amp_nbits);

    cast_out_op->y = x;
    x->set_inputs({cast_out_op});
    out_cast->release_inputs();
    cast_out_op->_outputs[0].index = 0;

    if (!saved_storage_versions.empty()) {
        for (const auto& sv : saved_storage_versions)
            rrop->saved_storage_versions.push_back(sv);
        saved_storage_versions.clear();
    }
    release_inputs();
}

VarPtr ReindexReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // Do not have grad to extras input
    if (v_index) return nullptr;
    auto mk_reindex = [&](Var* src) {
        VarPtr r = make_reindex(src, v->shape, clone(indexes), 0, clone(overflow_conditions), clone(extras));
        auto* rop = static_cast<ReindexOp*>(r->input());
        if (wrap_neg) rop->wrap_neg = true;
        if (check_bounds) rop->check_bounds = true;
        return r;
    };
    auto mk_rr = [&](Var* src, NanoString rr_op) {
        VarPtr r = make_reindex_reduce(src, rr_op, shape, clone(indexes), clone(overflow_conditions), clone(extras));
        auto* rop = static_cast<ReindexReduceOp*>(r->input());
        if (wrap_neg) rop->wrap_neg = true;
        if (check_bounds) rop->check_bounds = true;
        return r;
    };
    if (ns == ns_add)
        return mk_reindex(dout);
    if (ns == ns_multiply) {
        VarPtr zeros = make_number(0, v);
        VarPtr ones = make_number(1, v);
        VarPtr is_zero = make_binary(v, zeros, ns_equal);
        VarPtr safe_v = make_ternary(is_zero, ones, v);
        VarPtr nz_prod = mk_reindex(mk_rr(safe_v, ns_multiply));
        VarPtr other_product = make_binary(nz_prod, safe_v, ns_divide);

        // Count zeros among the *other* factors in each bin. A zero contributes
        // 1 + v so the same sum also carries its derivative, without another
        // reduction. Subtracting the local contribution excludes self-terms.
        VarPtr hit = make_ternary(is_zero, make_binary(ones, v, ns_add), zeros);
        VarPtr count = mk_reindex(mk_rr(hit, ns_add));
        VarPtr other_zeros = make_binary(count, hit, ns_subtract);

        // With one other zero, subtracting 1 recovers that factor (value
        // zero, slope one). Two or more leave no first or second derivative.
        VarPtr no_zero = make_binary(other_zeros, zeros, ns_equal);
        VarPtr single = make_binary(other_zeros, ones, ns_equal);
        VarPtr factor = make_binary(other_zeros, ones, ns_subtract);
        VarPtr one_zero = make_binary(other_product, factor, ns_multiply);
        // An overflowing nonzero product can make 0 * inf NaN. Only keep
        // the differentiable zero when it actually evaluates to zero.
        VarPtr valid = make_binary(single, make_binary(one_zero, zeros, ns_equal), ns_logical_and);
        VarPtr other = make_ternary(no_zero, other_product, make_ternary(valid, one_zero, zeros));
        if (v->dtype().is_complex())
            other = make_unary(other, ns_conj);
        return make_binary(mk_reindex(dout), other, ns_multiply);
    }
    if (ns == ns_maximum || ns == ns_minimum) {
        VarPtr zeros = make_number(0, v);
        VarPtr a = mk_reindex(out);
        VarPtr cond = make_binary(v, a, ns_equal);
        // Split upstream gradient evenly across tied winners in each output
        // bin, matching ReduceOp::grad. Keep float64 precision for float64 inputs.
        NanoString acc_dtype = (v->dtype() == ns_float64) ? ns_float64 : ns_float32;
        VarPtr hit_dtype_f = make_unary(cond, acc_dtype);
        VarPtr hit_count = mk_rr(hit_dtype_f, ns_add);
        VarPtr hits_b = mk_reindex(hit_count);
        VarPtr safe_hits = make_ternary(
            make_binary(hits_b, make_number(0, hits_b), ns_greater),
            hits_b, make_number(1, hits_b));
        VarPtr dv = mk_reindex(dout);
        VarPtr split_dv = (v->dtype() == ns_float64)
            ? make_binary(dv, safe_hits, ns_divide)
            : make_unary(
                make_binary(make_unary(dv, ns_float32), safe_hits, ns_divide),
                v->dtype());
        return make_ternary(cond, split_dv, zeros);
    }
    return nullptr;
}

void ReindexReduceOp::infer_shape() {
    USER_CHECKop(shape.size(),==,indexes.size()) << "Number of shape and indexes should be the same.";
    USER_CHECK(shape.size()) << "Number of shape should greater than 0.";
    for (auto v : shape)
        USER_CHECKop(v,>=,0u) << "Shape should greater than 0.";
    x->set_shape(shape);
    CHECKop(x->size,>=,0u);
    CHECKop(y->size,>=,0u);
}

void ReindexReduceOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype()
        << "«OP:" << ns
        << "«YDIM=" << JK::hex(y->shape.size())
        << "«XDIM=" << JK::hex(x->shape.size());
    for (uint i=0; i<indexes.size(); i++)
        jk << "«INDEX" << JK::dec(i) << ':' << indexes[i];
    jk << "«OSIZE=" << JK::hex(overflow_conditions.size());
    for (uint i=0; i<overflow_conditions.size(); i++)
        jk << "«OFD" << JK::dec(i) << ':' << overflow_conditions[i];
    jk << "«ESIZE=" << JK::hex(extras.size());
    for (uint i=0; i<extras.size(); i++) {
        jk << "«EDIM" << JK::dec(i) << '=' << JK::hex(extras[i]->shape.size());
        jk << "«Te" << JK::dec(i) << ':' << extras[i]->dtype();
    }
    if (wrap_neg) jk << "«WRAP_NEG=1";
    if (check_bounds) jk << "«CHECK_BOUNDS=1";
}

#else // JIT
void ReindexReduceOp::jit_run() {
    auto* __restrict__ yp = y->ptr<Tx>();
    @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda), jittor::IndexFault* device_fault = jittor::device_index_fault();)
    // define extra
    @for(i, 0, ESIZE,
        auto* __restrict__ extras@i@@p = extras[@i]->ptr<Te@i>();
        @for(j, 0, EDIM@i, index_t extras@i@@shape@j = extras[@i]->shape[@j];)
        @for(j, 0, EDIM@i, index_t extras@i@@stride@j = extras[@i]->storage_stride(@j);)
    )
    auto* __restrict__ xp = x->ptr<Tx>();
    // define x shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)
    // define x stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)
    // define y shape
    @for(i, 0, YDIM, index_t yshape@i = y->shape[@i];)
    // define y stride
    @for(i, 0, YDIM, index_t ystride@i = y->storage_stride(@i);)
    // init

    @if(@strcmp(@OP, void)==0,, 
    @for(d, 0, XDIM, for (index_t i@d=0; i@d < xshape@d; i@d++)) {
        auto xid = index_t(0) @for(d, 0, XDIM, + i@d * xstride@d);
        xp[xid] = @expand_op(init_@OP, @Tx);
    }
    ) // end @if
    
    // generate d-for loop
    @for(d, 0, YDIM, for (index_t i@d=0; i@d < yshape@d; i@d++)) {
        auto yid = index_t(0) @for(d, 0, YDIM, + i@d * ystride@d);
        @for(d, 0, XDIM, int64 xid_raw@d = int64(@expand_macro(INDEX@d));)
        @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda),
            @for(d, 0, XDIM, index_t xid@d = index_t(jittor::bounded_index(xid_raw@d, int64(xshape@d), @d, device_fault));)
        ,
            @if(@is_def(WRAP_NEG), @for(d, 0, XDIM, if (xid_raw@d < 0) xid_raw@d += int64(xshape@d);))
            @for(d, 0, XDIM, index_t xid@d = index_t(xid_raw@d);)
        )
        auto xid = index_t(0) @for(d, 0, XDIM, + xid@d * xstride@d);
        @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda) && OSIZE==0,
            xp[xid] = @expand_op(@OP, @Tx, xp[xid], @Tx, yp[yid], @Tx);
        ,
            bool check_overflow = 0 @for(d, 0, XDIM, || xid_raw@d<0 || xid_raw@d>=int64(xshape@d)) @for(d, 0, OSIZE, || (@expand_macro(OFD@d)));
            if (!check_overflow)
                xp[xid] = @expand_op(@OP, @Tx, xp[xid], @Tx, yp[yid], @Tx);
        )
    }
}
#endif // JIT

} // jittor
