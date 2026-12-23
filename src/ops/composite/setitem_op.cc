// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <cstring>
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/composite/setitem_op.h"
#include "ops/composite/index_bounds.h"
#include "ops/composite/getitem_op.h"
#ifndef JIT
#include "ops/composite/array_op.h"
#include "ops/op_register.h"
#endif

namespace jittor {

#ifndef JIT

static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
static auto make_getitem2 = op_constructor<vector<VarPtr>, Var*, VarSlices&&, int>("getitem");
static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
static auto make_setitem_const = op_constructor<VarPtr, Var*, VarSlices&&, int64, NanoString, NanoString>("setitem");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");

static bool extract_pending_scalar_const(Var* y, int64& bits_out, NanoString& dtype_out) {
    if (!y || y->is_finished() || !y->is_stop_grad() || y->shape.size() != 0 || y->num != 1)
        return false;
    NanoString dt = y->dtype();
    int dsize = dt.dsize();
    if (dsize <= 0 || dsize > 8) return false;
    static OpId clone_id = get_op_id("clone");
    Var* cur = y;
    Op* prod = cur->input();
    while (prod && (prod->is_op(clone_id) || prod->is_op(op_ids::broadcast_to()))
            && prod->_inputs.size() == 1) {
        cur = prod->input(0);
        if (!cur || cur->is_finished() || !cur->is_stop_grad() || cur->num != 1
                || cur->dtype() != dt)
            return false;
        prod = cur->input();
    }
    if (!prod || !prod->is_op(op_ids::array())) return false;
    auto* arr = static_cast<ArrayOp*>(prod);
    if (!arr->host_value_known()) return false;
    uint64_t raw = 0;
    std::memcpy(&raw, arr->ptr<char>(), dsize);
    bits_out = static_cast<int64>(raw);
    dtype_out = dt;
    return true;
}

bool SetitemOp::needs_concrete_shapes_for_grad() const {
    if (has_const_val || _inputs.size() < 2) return false;
    const Var* val = _inputs[1].node->var();
    if (!val || val->is_stop_grad()) return false;
    if (pending_dynamic_infer || pending_dynamic_inputs || val->has_dynamic_shape())
        return true;
    if (!_outputs.empty()) {
        const Var* out = _outputs.front().node->var();
        if (out && out->has_dynamic_shape()) return true;
    }
    return false;
}

static VarPtr sum_setitem_value_gradient(Var* gradient, Var* value) {
    NanoVector axes;
    int extra = int(gradient->shape.size()) - int(value->shape.size());
    for (int i=0; i<int(gradient->shape.size()); ++i)
        if (i < extra || (value->shape[i-extra] == 1 && gradient->shape[i] != 1))
            axes.push_back(i);
    VarPtr result = gradient;
    if (axes.size()) result = make_reduce(result, ns_add, axes, true);
    return make_reshape(result, value->shape);
}

// Per dimension of `shape`, the [begin, end) a slice list of ints and
// unit-step slices selects; false for anything else (a var, an ellipsis, a
// new axis, a stride).
static bool basic_ranges(const VarSlices& vs, const NanoVector& shape,
                         vector<int64>& begin, vector<int64>& end) {
    int n = shape.size();
    if (vs.n > n) return false;
    begin.assign(n, 0);
    end.resize(n);
    for (int i=0; i<n; i++) end[i] = shape[i];
    for (int i=0; i<vs.n; i++) {
        const auto& s = vs.slices[i];
        int64 size = shape[i];
        if (s.is_int()) {
            int64 v = s.i < 0 ? s.i + size : s.i;
            if (v < 0 || v >= size) return false;
            begin[i] = v;
            end[i] = v + 1;
        } else if (s.is_slice()) {
            const auto& sl = s.slice;
            if (!(sl.mask & 4) && sl.step != 1) return false;
            int64 b = (sl.mask & 1) ? 0 : sl.start, e = (sl.mask & 2) ? size : sl.stop;
            if (b < 0) b += size;
            if (e < 0) e += size;
            b = std::max<int64>(0, std::min(b, size));
            e = std::max<int64>(0, std::min(e, size));
            begin[i] = b;
            end[i] = std::max(b, e);
        } else {
            return false;
        }
    }
    return true;
}

// What `x` read through `vs` reads, followed back through the pending
// setitems that write a region `vs` does not touch: those leave the read
// region as their source had it. A concatenation is a chain of setitems, so
// the gradient of each piece but the last was read through the zero-filled
// copies the later pieces' backwards make (`grad` below, v_index 0) -- a
// full copy of the concatenation's gradient each, 0.9 ms of a DDPM UNet
// step. Read from the gradient itself, the slice is a view and the copies
// are never run. Only pending ones: a setitem already run may have let its
// source go.
static Var* skip_disjoint_setitems(Var* x, const VarSlices& vs) {
    vector<int64> b1, e1, b2, e2;
    while (true) {
        Op* op = x->input();
        if (!op || x->is_finished() || !op->is_op(op_ids::setitem())) break;
        auto* s = static_cast<SetitemOp*>(op);
        if (s->op != ns_void) break;
        if (!basic_ranges(vs, x->shape, b1, e1) || !basic_ranges(s->vs, x->shape, b2, e2)) break;
        bool disjoint = false;
        for (uint d=0; d<b1.size(); d++)
            if (e1[d] <= b2[d] || e2[d] <= b1[d]) { disjoint = true; break; }
        if (!disjoint) break;
        x = s->inputs().front();
    }
    return x;
}

SetitemOp::SetitemOp(Var* x, VarSlices&& slices, int64 const_bits, NanoString const_dtype, NanoString op)
    : vs(move(slices)), raw_vs(vs), op(op), has_const_val(true), const_dtype(const_dtype),
      acl_strided_grad_base(nullptr), acl_strided_grad_values(nullptr),
      acl_strided_grad_index(nullptr), acl_strided_grad_output(nullptr),
      const_bits(const_bits) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_has_gopt);
    if (op.get(NanoString::_no_need_back_in)) {
        set_flag(OpFlags::_manual_set_vnbb);
        for (int i=0; i<vs.n; i++)
            if (vs.slices[i].is_var())
                vs.slices[i].var->set_flag(VarFlags::_needed_by_backward);
    }
    ASSERT(op == ns_void || op.is_binary());
    create_output(nullptr, x->dtype());
}

SetitemOp::SetitemOp(Var* x, VarSlices&& slices, Var* y, NanoString op)
    : vs(move(slices)), op(op),
      acl_strided_grad_base(nullptr), acl_strided_grad_values(nullptr),
      acl_strided_grad_index(nullptr), acl_strided_grad_output(nullptr) {
    USER_CHECK(op == ns_void || op.is_binary()) << "setitem requires void or a binary operation, got" << op;
    if (!flag(OpFlags::_custom_flag)
            && (op == ns_void || op == ns_add || op == ns_subtract)) {
        int64 cbits = 0;
        NanoString cdt;
        if (extract_pending_scalar_const(y, cbits, cdt)) {
            forward(make_setitem_const(x, move(vs), cbits, cdt, op));
            return;
        }
    }
    raw_vs = vs;
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_has_gopt);
    if (op.get(NanoString::_no_need_back_in)) {
        set_flag(OpFlags::_manual_set_vnbb);
        for (int i=0; i<vs.n; i++)
            if (vs.slices[i].is_var())
                vs.slices[i].var->set_flag(VarFlags::_needed_by_backward);
    }
    create_output(nullptr, x->dtype());
    if (flag(OpFlags::_custom_flag)) {
        set_flag(OpFlags::_grads);
    }
}

void mark_acl_gradient_scatter(Var* base, Var* values, Var* index, Var* result, int64 bound) {
    auto* producer = result->input();
    if (!producer || !producer->is_op(op_ids::setitem()) ||
        producer->inputs().size() != 3 || producer->outputs().size() != 1 ||
        producer->outputs().front() != result || base->num != bound)
        return;
    auto* op = static_cast<SetitemOp*>(producer);
    if (op->op != ns_add || op->has_const_val || op->vs.n != 1 ||
        !op->vs.slices[0].is_var() || op->vs.slices[0].var != index ||
        op->input(0) != base || op->input(1) != values || op->input(2) != index)
        return;
    op->acl_strided_grad_base = base;
    op->acl_strided_grad_values = values;
    op->acl_strided_grad_index = index;
    op->acl_strided_grad_output = result;
    op->acl_strided_grad_index_bound = bound;
    // Scatter reads its base. Keep the functional result and prevent
    // Setitem's optimizer from aliasing this output to the base.
    op->set_flag(OpFlags::_has_gopt, 0);
}

void SetitemOp::infer_shape() {
    if (raw_vs.n == vs.n) {
        for (int i = 0; i < vs.n; ++i)
            if (!vs.slices[i].is_var()) vs.slices[i] = raw_vs.slices[i];
    }
    auto in = inputs().front();
    auto out = outputs().front();
    auto in_shape = in->shape;
    auto nin = in_shape.size();

    StackVector<> i_to_vs(nin);
    StackVector<> i_to_o(nin);
    // shape return to use
    StackVector<> out_shape;
    infer_index_slices(in, vs, first_oid_of_var, var_dim, i_to_vs, i_to_o, out_shape);
    // get broadcast mask of set value
    bool has_dyn = var_has_dynamic_shape(in);
    for (int i = 0; i < vs.n && !has_dyn; ++i)
        if (vs.slices[i].is_var() && var_has_dynamic_shape(vs.slices[i].var))
            has_dyn = true;
    int bmask = 0;
    int bmask2 = 0;
    if (!has_const_val) {
        auto data = input(1);
        if (var_has_dynamic_shape(data)) has_dyn = true;
        auto data_shape = data->shape;
        auto data_dim = data_shape.size();

        USER_CHECKop(data_dim,<=,out_shape.size()) << "Data dimension not match";
        for (int i=0; i<data_dim; i++) {
            int j = i - data_dim + out_shape.size();
            if (!(data_shape[i]==1 && out_shape[j]>=0)) {
                USER_CHECK(data_shape[i]<0 || out_shape[j]<0 || data_shape[i]==out_shape[j])
                    << "cannot assign a value of shape" << data_shape
                    << "to a slice of shape" << out_shape;
                bmask |= (int)(1u<<j);
            }
        }
    }
    pending_dynamic_infer = has_dyn;

    // optimized shape (each dim is a loop var)
    StackVector<> o_shape;
    int fov = -1;
    if (first_oid_of_var == 0 && var_dim > 0) {
        fov = 0;
        for (int j = 0; j < var_dim; j++) {
            o_shape.push_back(out_shape[j]);
            bmask2 |= ((bmask >> j) & 1) << (o_shape.size() - 1);
        }
    }
    for (int i=0; i<nin; i++) {
        auto& vid = i_to_vs[i];
        auto& oid = i_to_o[i];
        if (oid>=0) {
            auto os = out_shape[oid];
            if (vid==-1 && i && i_to_vs[i-1]<0 
                && ((bmask>>oid)&1) == ((bmask>>(oid-1))&1)) 
                // same broadcast condition with prev dim
            {
                vid = -2;
                o_shape.back() *= os;
            } else {
                o_shape.push_back(os);
                // fix bmask2 offset
                bmask2 |= ((bmask>>oid)&1) << (o_shape.size()-1);
            }
            oid = o_shape.size()-1;
        } else {
            auto& s = vs.slices[vid];
            if (s.is_var() && fov == -1) {
                fov = o_shape.size();
                for (int i=0; i<var_dim; i++) {
                    o_shape.push_back(out_shape[first_oid_of_var+i]);
                    // fix bmask2 offset
                    bmask2 |= ((bmask>>(first_oid_of_var+i))&1) << (o_shape.size()-1);
                }
            }
        }
    }
    first_oid_of_var = fov;
    this->bmask = bmask2;

    out->set_shape(in_shape);

    this->i_to_vs = i_to_vs.to_nano_vector();
    this->i_to_o = i_to_o.to_nano_vector();
    this->o_shape = o_shape.to_nano_vector();

    LOGvvvv << "\ni_to_vs:" << i_to_vs
        << "\ni_to_o:" << i_to_o
        << "\no_shape:" << o_shape;
}

void SetitemOp::grads(Var** dout, VarPtr* dins) {
    if (!dout[0]) return;
    auto outs = make_getitem2(dout[0], VarSlices(vs, true), 0);
    dins[0] = move(outs[1]);
    dins[1] = sum_setitem_value_gradient(outs[0], input(1));
}

// The value side of a setitem takes its cotangent from the slice, so it has the
// slice's shape -- but the value itself may have been broadcast into that slice
// and needs its gradient summed back to its own shape. That is what
// `sum_setitem_value_gradient` does. It was applied to `ns_void` only, which
// left every reducing form (`+=`, `-=`, `*=`, `/=`, and `jt.scatter(...,
// reduce=...)`) returning a slice-shaped gradient for a broadcast value; the
// engine then aborts in grad.cc with `dvar->num == var->num`.
VarPtr SetitemOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index >= 2 || (has_const_val && v_index >= 1))
        return nullptr;
    if (op == ns_void) {
        if (v_index == 0) {
            VarPtr zero;
            if (dout->is_meta) {
                zero = make_meta_empty_var({}, dout->dtype());
                zero->set_stop_grad();
            } else {
                float32 number = 0;
                zero = make_array(&number, {}, ns_float32);
                if (zero->dtype() != dout->dtype()) zero = make_unary(zero, dout->dtype());
            }
            return make_setitem(dout, VarSlices(vs, true), zero, ns_void);
        } else {
            return sum_setitem_value_gradient(
                make_getitem(skip_disjoint_setitems(dout, vs), VarSlices(vs, true)), v);
        }
    }
    if (op == ns_add) {
        if (v_index == 0) {
            return dout;
        } else {
            return sum_setitem_value_gradient(
                make_getitem(dout, VarSlices(vs, true)), v);
        }
    }
    if (op == ns_subtract) {
        if (v_index == 0) {
            return dout;
        } else {
            return sum_setitem_value_gradient(
                make_unary(make_getitem(dout, VarSlices(vs, true)), ns_negative), v);
        }
    }
    if (op == ns_multiply) {
        if (v_index == 0) {
            return make_setitem(dout, VarSlices(vs, true), input(1), ns_multiply);
        } else {
            return sum_setitem_value_gradient(make_binary(
                make_getitem(inputs().front(), VarSlices(vs, true)),
                make_getitem(dout, VarSlices(vs, true)), ns_multiply), v);
        }
    }
    if (op == ns_divide) {
        if (v_index == 0) {
            return make_setitem(dout, VarSlices(vs, true), input(1), ns_divide);
        } else {
            // dy = -dz*x / y^2
            auto dout2 = make_getitem(dout, VarSlices(vs, true));
            auto x = make_getitem(inputs().front(), VarSlices(vs, true));
            auto y = v;
            auto ndz = make_unary(dout2, ns_negative);
            auto ndzx = make_binary(ndz, x, ns_multiply);
            auto y2 = make_binary(y, y, ns_multiply);
            return sum_setitem_value_gradient(
                make_binary(ndzx, y2, ns_divide), v);
        }
    }
    USER_ERROR << "Setitem grad of op" << op << "is not supported yet";
    return nullptr;
}

void SetitemOp::jit_prepare(JK& jk) {
    for (int i=0; i<o_shape.size(); i++)
        if (o_shape[i]<0) {
            // because output shape is inferd, check in
            // executor not work
            // reinfer shape if o_shape has vary shape
            infer_shape();
            break;
        }
    jk << "«OP:" << op
        << "«Td:" << (has_const_val ? const_dtype : input(1)->dtype())
        << "«BMASK=" << JK::hex((uint)bmask);
    if (has_const_val) jk << "«CONST_VAL=1";
    // TODO: merge code
    auto in = inputs().front();
    int idim = i_to_vs.size();
    jk << "«Ti:" << in->dtype();
    jk << "«IDIM=" << JK::hex(i_to_vs.size());
    jk << "«ODIM=" << JK::hex(o_shape.size());
    if (first_oid_of_var>=0) {
        jk << "«FOV=" << JK::hex(first_oid_of_var);
        jk << "«VD=" << JK::hex(var_dim);
    }
    for (int i=0; i<idim; i++) {
        auto iv = i_to_vs[i];
        auto io = i_to_o[i];
        jk << "«IV" << JK::dec(i) << ':' << JK::sdec(iv);
        jk << "«IO" << JK::dec(i) << ':' << JK::sdec(io);
        if (iv < 0) continue;
        auto& v = vs.slices[iv];
        if (io==-1) {
            if (v.is_int()) {
                jk << "«VS" << JK::dec(i) << ":-1";
            } else
            if (v.is_str()) {
                jk << "«VS" << JK::dec(i) << ":-5";
                jk << "«VSS" << JK::dec(i) << ":" << v.get_str();
            } else {
                ASSERT(v.is_var());
                auto var = v.var;
                auto vshape = var->shape;
                auto vdim = vshape.size();
                int vsmask = 0;
                for (int j=0; j<vdim; j++) {
                    int k = first_oid_of_var+j+var_dim-vdim;
                    if (vshape[j] == o_shape[k])
                        vsmask |= (int)(1u<<(j+var_dim-vdim));
                }
                jk << "«VS" << JK::dec(i) << '=' << JK::hex((uint)vsmask);
                jk << "«VST" << JK::dec(i) << ':' << var->dtype();
            }
        } else
        if (io>=0) {
            ASSERT(v.is_slice());
            jk << "«VS" << JK::dec(i) << ':';
            if (std::abs(v.slice.step) <= 1)
                jk << JK::sdec(v.slice.step);
            else
                jk << '0';
        }
    }
}

#else // JIT

#pragma GCC diagnostic ignored "-Wunused-variable"

void SetitemOp::jit_run() {
    auto in = inputs().front();
    @if(@is_def(CONST_VAL), , auto data = input(1);)
    auto out = outputs().front();
    if (out->num == 0) return;

    @for(i, 0, ODIM, index_t oshape@i = o_shape[@i];)
    @if(ODIM>0,
        index_t ostride@{ODIM-1} = 1;
        @for(i, ODIM-2, -1, -1, index_t ostride@i = ostride@{i+1} * oshape@{i+1};)
    )
    Ti* op = out->ptr<Ti>();

    Ti* ip = in->ptr<Ti>();
    @for(i, 0, IDIM, index_t ishape@i = 
        @if(IV@i==-1,oshape@{IO@i},
        @if(IV@i==-2,1,in->shape[@i]));
    )
    @if(IDIM>0,
        index_t istride@{IDIM-1} = 1;
        @for(i, IDIM-2, -1, -1, index_t istride@i = istride@{i+1} * ishape@{i+1};)
    )
    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i>=0, 
            index_t vstart@i = vs.slices[@{IV@i}].slice.start;
            index_t vstep@i = @if(VS@i==0,vs.slices[@{IV@i}].slice.step;,@{VS@i});
        )
    )
    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i<0, 
            @if(VS@i==-1,index_t vi@i = vs.slices[@{IV@i}].slice.start;);
        )
    )
    
    @for(i, 0, IDIM, 
        @if(IV@i>=0 && IO@i<0, 
            @if(VS@i>=0,
                VST@i* vp@i = vs.slices[IV@i].var->ptr<VST@i>();
                // Scalar index tensors use vp[0] and have no strides.
                @if(VD>0,
                    index_t vs@i@@dim = vs.slices[IV@i].var->shape.size();
                    @for(j,0,VD,index_t vs@i@@s@j = @if((VS@i>>j)&1, vs.slices[IV@i].var->storage_stride(@j - (VD - vs@i@@dim)), 0);)
                )
            );
        )
    )

    @if(@is_def(CONST_VAL),
        Td dval = const_scalar<Td>();
    ,
        Td* dp = data->ptr<Td>();
        @if(ODIM>0,
            index_t dstride@{ODIM-1} = 1;
            @for(i, ODIM-2, -1, -1, index_t dstride@i = dstride@{i+1} * @if((BMASK>>(i+1))&1,oshape@{i+1},1);)
        )
    )
    #ifdef JIT_cpu
    if (op != ip)
        std::memcpy(op, ip, out->size);
    #else
    @expand_macro(indexing_backend_copy)
    #endif

    @if(@is_def(CONST_VAL), ,
    if (ns.get(GetitemOp::_inplace) &&
        // array op may move the data allocation, double check
        // affect test_contrib.pu 
        in->shares_allocation_with(data))
        return;
    )

    // This is a scatter, so unlike getitem the nest cannot simply be collapsed:
    // two output positions may address the same target element and the write is
    // "last one wins". But that only matters *across* the loop that gets
    // threaded. Every target index `iid@d` depends on exactly one output loop,
    // `i@{IO@d}`, and through it injectively (a direct index or an affine
    // slice). So if some dimension maps to output loop 0, distinct `i0` reach
    // distinct target elements and threading that one loop alone is safe --
    // whatever the other dimensions do, including a var index. If no dimension
    // maps to it, every `i0` writes the same place and it must stay serial.
    // Compile-time decidable, hence a constant the compiler folds away.
    @if(@is_def(JIT_cpu), IndexFault index_fault;, IndexFault* device_fault = device_index_fault();)
    @if(@is_def(JIT_cpu) && ODIM>0,
        bool jt_outer_is_injective = false;
        @for(d, 0, IDIM, @if(IO@d==0, jt_outer_is_injective = true;))
        index_t jt_o_total = 1 @for(d, 0, ODIM, * oshape@d);
    )
    @if(@is_def(JIT_cpu) && ODIM>0, #pragma omp parallel for if(jt_outer_is_injective && jt_o_total >= 65536))
    @for(d, 0, ODIM, for (index_t i@d=0; i@d < oshape@d; i@d++)) {
        @if(@is_def(CONST_VAL), ,
        index_t did = 0 @for(d, 0, ODIM, @if((BMASK>>d)&1,+ i@d * dstride@d));
        )
        @for(d, 0, IDIM, index_t iid@d = 
            @if(IV@d==-1, i@{IO@d},
            @if(IV@d==-2, 0,
            @if(IO@d!=-1, (i@{IO@d}*vstep@d+vstart@d),
            @if(VS@d==-1, vi@d,
            @if(VS@d==-5, VSS@d,
            @if(VS@d>=0,
                index_t(bounded_index(int64(vp@d[0 @for(j,0,VD,@if((VS@d>>j)&1, + i@{j+FOV} * vs@d@@s@j,))]), ishape@d, @d, @if(@is_def(JIT_cpu), &index_fault, device_fault)))
            , ??? ))))));
        )
        // Normalize negative var/list (advanced) indices into the target, mirroring
        // the getitem kernel (getitem_op.cc). Without this, the gradient of e.g.
        // x[..., [-2], :] (falcon multi-query _split_heads uses negative advanced
        // indices) scatters to a negative row -> out of the target buffer: the
        // indexed rows receive no grad and stray writes corrupt memory. Negative
        // *int* indices are already host-normalized in infer_slices; only var/list
        // negative indices reach this kernel. No-op when iid>=0, so positive/slice/
        // int/bool paths are unchanged.
        @for(d, 0, IDIM, if (iid@d < 0) iid@d += ishape@d;
        )
        auto iid = 0 @for(d, 0, IDIM,  + iid@d * istride@d);

        @if(@is_def(JIT_cpu),
            @if(@strcmp(@OP,void)==0,
                op[iid] = (Ti)@if(@is_def(CONST_VAL), dval, dp[did]),
                op[iid] = @expand_op(@OP, @Ti, op[iid], @Ti, @if(@is_def(CONST_VAL), dval, dp[did]), @Td)
            );
        ,
            @expand_macro(indexing_backend_update)
        )
    }
    // An index that arrived in a Var is the one kind the build-time checks never
    // saw, so the loop above clamped it and left the offender here. Raising
    // after the loop rather than inside it is not a compromise: the loop is an
    // OpenMP region on CPU and a kernel on CUDA, and neither can throw.
    //
    // Host only. The CUDA indexing pass takes `func->children.back()` to be the
    // loop nest, so a statement emitted after the loop is moved into the kernel
    // in the loop's place and rewritten as one (indexing_codegen.cc, which now
    // says so when it happens). The device does not need this: it records the
    // bad index in `device_fault` and traps there, in `index_bounds.h`.
    @if(@is_def(JIT_cpu),
    USER_INDEX_CHECK(!index_fault.bad()) << "index" << index_fault.index <<
        "is out of bounds for dimension" << index_fault.dim <<
        "with size" << index_fault.size;
    )
}
#endif // JIT

} // jittor
