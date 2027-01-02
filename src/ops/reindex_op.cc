// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "core/var.h"
#include "ops/reindex_op.h"
#include "ops/op_register.h"
#include "ops/composite/index_bounds.h"
#ifndef JIT
#include "ops/reindex_reduce_op.h"
#endif

namespace jittor {

bool current_grad_create_graph();

#ifndef JIT
static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");
static auto make_reindex_reduce_params = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&, vector<int64>&&>("reindex_reduce");
static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");
static auto make_reindex_params = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&, vector<int64>&&>("reindex");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    
ReindexOp::ReindexOp(Var* x, NanoVector shape, vector<string>&& indexes, float64 overflow_value, vector<string>&& overflow_conditions, vector<Var*>&& extras)
    : x(x), 
      shape(shape), 
      indexes(move(indexes)), 
      overflow_conditions(move(overflow_conditions)), 
      overflow_value(overflow_value),
      extras(extras) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::broadcast);
    set_flag(OpFlags::_manual_set_vnbb);
    for (auto& v : extras) v->set_flag(VarFlags::_needed_by_backward);
    y = create_output(nullptr, x->dtype());
}

ReindexOp::ReindexOp(Var* x, NanoVector shape, vector<string>&& indexes, float64 overflow_value, vector<string>&& overflow_conditions, vector<Var*>&& extras, vector<int64>&& params)
    : x(x),
      shape(shape),
      indexes(move(indexes)),
      overflow_conditions(move(overflow_conditions)),
      overflow_value(overflow_value),
      extras(extras),
      params(move(params)) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::broadcast);
    set_flag(OpFlags::_manual_set_vnbb);
    for (auto& v : this->extras) v->set_flag(VarFlags::_needed_by_backward);
    y = create_output(nullptr, x->dtype());
}

ReindexOp::ReindexOp(Var* x, NanoVector shape, vector<string>&& indexes, vector<int64>&& params, float64 overflow_value, vector<string>&& overflow_conditions, vector<Var*>&& extras)
    : ReindexOp(x, shape, move(indexes), overflow_value, move(overflow_conditions), move(extras), move(params)) {}

int64 ReindexOp::get_param(Op* op, int i) {
    auto* self = static_cast<ReindexOp*>(op);
    ASSERT(i >= 0 && (size_t)i < self->params.size())
        << "ReindexOp param index out of range:" << i << "vs" << self->params.size();
    return self->params[i];
}

ReindexOp::ReindexOp(Var* x, vector<Var*>&& indexes, float64 overflow_value, vector<string>&& overflow_conditions) 
    : x(x), overflow_conditions(move(overflow_conditions)), overflow_value(overflow_value) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::broadcast);
    y = create_output(nullptr, x->dtype());
    USER_CHECKop(indexes.size(),==,x->shape.size()) << "reindex_var needs one index tensor per input dimension";
    USER_CHECK(!indexes.empty()) << "reindex_var requires at least one index tensor to determine the output shape";
    auto& shape = indexes[0]->shape;
    // "(i0,i1,...)": the argument list of every @e{i}(...) below.
    string args = "(";
    for (uint i=0; i<shape.size(); i++) {
        if (i) args += ',';
        args += 'i';
        args += S(i);
    }
    args += ')';
    this->indexes.reserve(indexes.size());
    for (uint i=0; i<indexes.size(); i++) {
        auto& ns = indexes[i]->shape;
        USER_CHECKop(ns.size(),==,shape.size()) << "reindex_var index tensor ranks must match";
        for (uint j=0; j<ns.size(); j++)
            USER_CHECKop(ns[j],==,shape[j]) << "reindex_var index tensor shapes must match";
        this->indexes.emplace_back("@e"+S(i)+args);
    }
    // TODO: fix it, we can't move indexes now,
    //     because we need it to add_inputs outside
    // extras = move(indexes);
    extras = indexes;
    for (uint i = 0; i < indexes.size(); ++i) {
        indexes[i]->set_flag(VarFlags::_force_fuse);
        indexes[i]->set_flag(VarFlags::_needed_by_backward);
    }
}

VarPtr ReindexOp::duplicate() {
    VarPtr out = params.empty()
        ? make_reindex(x, shape, clone(indexes), overflow_value, clone(overflow_conditions), clone(extras))
        : make_reindex_params(x, shape, clone(indexes), overflow_value, clone(overflow_conditions), clone(extras), clone(params));
    auto* rop = static_cast<ReindexOp*>(out->input());
    if (wrap_neg) rop->wrap_neg = true;
    if (check_bounds) rop->check_bounds = true;
    return out;
}

VarPtr ReindexOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // Do not have grad to extras input
    if (v_index) return nullptr;
    VarPtr g = params.empty()
        ? make_reindex_reduce(dout, ns_add, x->shape, clone(indexes), clone(overflow_conditions), move(extras))
        : make_reindex_reduce_params(dout, ns_add, x->shape, clone(indexes), clone(overflow_conditions), move(extras), clone(params));
    auto* rrop = static_cast<ReindexReduceOp*>(g->input());
    if (current_grad_create_graph()) {
        auto never = make_binary(x, x, ns_less);
        g = make_ternary(never, x, g);
    }
    if (wrap_neg) rrop->wrap_neg = true;
    if (check_bounds) rrop->check_bounds = true;
    return g;
}

void ReindexOp::infer_shape() {
    USER_CHECKop(x->shape.size(),==,indexes.size()) << "Number of x's shape and indexes should be the same.";
    if (shape.size())
        y->set_shape(shape);
    else {
        USER_CHECK(extras.size()) << "Reindex without explicit shape requires an overflow extras tensor.";
        y->set_shape(extras[0]->shape);
    }
    USER_CHECK(y->shape.size()) << "Number of shape should greater than 0.";
}

void ReindexOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype()
        << "«XDIM=" << JK::hex(x->shape.size())
        << "«YDIM=" << JK::hex(y->shape.size())
        << "«OVERFLOW:" << overflow_value;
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
    if (!params.empty()) {
        jk << "«PSIZE=" << JK::hex(params.size());
        for (uint i=0; i<params.size(); i++)
            jk << "«p" << JK::dec(i) << ":rp" << JK::dec(i) << "_value";
    }
    if (check_bounds) {
        uint64_t in_bounds = 0;
        if (execution_backend() == BackendId::Rocm) {
            // A bare output coordinate already lies in [0, output extent).
            // Encode the proof in the JIT key: other calls with the same
            // index expression can have a larger output extent.
            for (uint d = 0; d < indexes.size(); ++d) {
                for (uint a = 0; a < y->shape.size(); ++a) {
                    if (indexes[d] == "i" + S(a) && y->shape[a] >= 0
                            && y->shape[a] <= x->shape[d]) {
                        in_bounds |= uint64_t(1) << d;
                        break;
                    }
                }
            }
        }
        jk << "«CHECK_BOUNDS=1«IN_BOUNDS=" << JK::hex(in_bounds);
    }
}

#else // JIT
void ReindexOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda), jittor::IndexFault* device_fault = jittor::device_index_fault();)
    // define extra
    @for(i, 0, ESIZE,
        auto* __restrict__ extras@i@@p = extras[@i]->ptr<Te@i>();
        @for(j, 0, EDIM@i, index_t extras@i@@shape@j = extras[@i]->shape[@j];)
        @for(j, 0, EDIM@i, index_t extras@i@@stride@j = extras[@i]->storage_stride(@j);)
    )
    @if(@is_def(PSIZE),
        @for(i, 0, PSIZE, int64 rp@i@@_value = jittor::ReindexOp::get_param(y->input(), @i);)
    )
    auto* __restrict__ yp = y->ptr<Tx>();
    // define y shape
    @for(i, 0, YDIM, index_t yshape@i = y->shape[@i];)
    // define y stride
    index_t ystride@{YDIM-1} = 1;
    @for(i, YDIM-2, -1, -1, auto ystride@i = ystride@{i+1} * yshape@{i+1};)
    // define x shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)
    // define x stride
    @for(i, 0, XDIM, index_t xstride@i = x->storage_stride(@i);)
    // generate d-for loop
    @for(d, 0, YDIM, for (index_t i@d=0; i@d < yshape@d; i@d++)) {
        auto yid = index_t(0) @for(d, 0, YDIM, + i@d * ystride@d);
        @for(d, 0, XDIM, int64 xid_raw@d = int64(@expand_macro(INDEX@d));)
        @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda),
            @for(d, 0, XDIM,
                @if(IN_BOUNDS>>d&1,
                    index_t xid@d = index_t(xid_raw@d);
                ,
                    index_t xid@d = index_t(jittor::bounded_index(xid_raw@d, int64(xshape@d), @d, device_fault));
                )
            )
        ,
            @if(@is_def(WRAP_NEG), @for(d, 0, XDIM, if (xid_raw@d < 0) xid_raw@d += int64(xshape@d);))
            @for(d, 0, XDIM, index_t xid@d = index_t(xid_raw@d);)
        )
        auto xid = index_t(0) @for(d, 0, XDIM, + xid@d * xstride@d);
        @if(@is_def(CHECK_BOUNDS) && @is_def(JIT_cuda) && OSIZE==0,
            yp[yid] = xp[xid];
        ,
            bool check_overflow = 0 @for(d, 0, XDIM, || xid_raw@d<0 || xid_raw@d>=int64(xshape@d)) @for(d, 0, OSIZE, || (@expand_macro(OFD@d)));
            yp[yid] = check_overflow ? Tx(@OVERFLOW) : xp[xid];
        )
    }
}
#endif // JIT

} // jittor
