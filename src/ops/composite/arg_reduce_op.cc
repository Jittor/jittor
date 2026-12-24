// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <climits>
#include "core/var.h"
#include "ops/composite/arg_reduce_op.h"
#include <vector>
#include "core/executor.h"
#include "runtime/device.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"

namespace jittor {

#ifndef JIT

#ifdef HAS_ACCELERATOR
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
#endif

static auto make_index = op_constructor<VarPtr, NanoVector, int64, NanoString>("index");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

ArgReduceOp::ArgReduceOp(Var* x, NanoString op, int dim, bool keepdims)
    : x(x), op(op), dim(dim), keepdims(keepdims) {
    if  (this->dim == -1)
        this->dim = x->shape.size() - 1;
    dim = this->dim;
    #ifdef HAS_ACCELERATOR
    const auto backend = construction_target_backend(x);
    if (backend != BackendId::Cpu) {
        if (has_op_capability(backend, OpCapability::SegmentedArgReduce)) {
            int dims = x->shape.size();
            bool fits_int32_offsets = (dims > 0 && dim >= 0 && dim < dims);
            int64 m = 1;
            int64 n = 0;
            if (fits_int32_offsets) {
                n = x->shape[dim];
                if (n < 0 || n > INT_MAX) {
                    fits_int32_offsets = false;
                } else {
                    for (int i = 0; i < dims; ++i) {
                        if (i == dim) continue;
                        int64 d = x->shape[i];
                        if (d < 0 || (d > 0 && m > (INT_MAX - 1) / d)) {
                            fits_int32_offsets = false;
                            break;
                        }
                        m *= d;
                    }
                    if (fits_int32_offsets && m > INT_MAX - 1)
                        fits_int32_offsets = false;
                    if (fits_int32_offsets && m > 0 && n > INT_MAX / m)
                        fits_int32_offsets = false;
                }
            }
            if (fits_int32_offsets) {
                bool need_transpose = (dim != dims - 1);
                VarPtr tranpose1;
                if (need_transpose) {
                    vector<int64> axes;
                    axes.reserve(dims);
                    for (int i = 0; i < dims; ++i)
                        if (i != dim)
                            axes.push_back(i);
                    axes.push_back(dim);
                    tranpose1 = make_transpose(x, axes);
                } else {
                    tranpose1 = x;
                }

                int m32 = static_cast<int>(m);
                int n32 = static_cast<int>(n);
                auto one = make_array(&n32, {}, ns_int32);
                auto offsets1 = make_index({m32 + 1}, 0, ns_int32);
                auto offsets = make_binary(one, offsets1, ns_multiply);
                auto segmented_reduce = find_op_capability<std::vector<VarPtr>, Var*, Var*, NanoString, bool>(
                    backend, OpCapability::SegmentedArgReduce, tranpose1, offsets, op, keepdims);
                if (segmented_reduce) {
                    auto var = segmented_reduce(tranpose1, offsets, op, keepdims);
                    if (keepdims && need_transpose) {
                        vector<int64> axes2;
                        axes2.reserve(dims);
                        for (int i = 0; i < dims; ++i) {
                            if (i == dim) axes2.push_back(dims - 1);
                            if (i < dims - 1) axes2.push_back(i);
                        }
                        auto tranpose2_0 = make_transpose(var[0], axes2);
                        auto tranpose2_1 = make_transpose(var[1], axes2);
                        forward(tranpose2_0);
                        forward(tranpose2_1);
                    } else {
                        auto tranpose2_0 = var[0];
                        auto tranpose2_1 = var[1];
                        forward(tranpose2_0);
                        forward(tranpose2_1);
                    }
                    return;
                }
            }
        }
    }
    #endif
    y = create_output(nullptr, ns_int32);
    y_key = create_output(nullptr, x->dtype());
    #ifdef IS_ACL
    if (x->dtype() == ns_float32 || x->dtype() == ns_float16
            || x->dtype() == ns_bfloat16 || x->dtype() == ns_int64)
        set_flag(OpFlags::_cuda);
    #endif
    set_flag(OpFlags::_manual_set_vnbb);
    y->set_flag(VarFlags::_needed_by_backward);
}
VarPtr ArgReduceOp::get_grad(Var* out, Var* dout, Var* v, int v_index, int dim, Var* y) {
    // Do not have grad to extras input
    if (v_index) return nullptr;
    vector<int64> shape;
    shape.reserve(v->shape.size());
    for (int i = 0; i < v->shape.size(); ++i)
        if (i == dim) {
            shape.push_back(1);
        } else {
            shape.push_back(v->shape[i]);
        }
    auto reshape1 = make_reshape(dout, NanoVector(shape));
    auto reshapey = make_reshape(y, shape);

    vector<VarPtr> indexes;
    vector<Var*> indexes_;
    vector<string> indexes__;
    // auto& shape = v->shape;
    for (int i = 0; i < shape.size(); ++i) {
        if (i == dim) {
            indexes.push_back(reshapey);
        } else {
            indexes.push_back(make_index(shape, i, ns_int32));
        }
        indexes_.push_back(indexes.back());
    }

    // "(i0,i1,...)": the argument list of every @e{i}(...) below.
    string args = "(";
    for (uint i=0; i<shape.size(); i++) {
        if (i) args += ',';
        args += 'i';
        args += S(i);
    }
    args += ')';
    indexes__.reserve(indexes.size());
    for (uint i=0; i<indexes.size(); i++) {
        indexes__.emplace_back("@e"+S(i)+args);
    }
    
    return make_reindex_reduce(reshape1, ns_add, v->shape, move(indexes__), {}, move(indexes_));
}

VarPtr ArgReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return get_grad(out, dout, v, v_index, dim, y);
}

void ArgReduceOp::infer_shape() {
    USER_INDEX_CHECKop(dim,>=,0) << "Invalid dim for arg_reduce op '" >> op.to_cstring()
        >> "': dim out of range, expected dim in [" >> -(int)x->shape.size()
        >> ", " >> (int)x->shape.size()-1 >> "] for input with shape" << x->shape >> ".";
    USER_INDEX_CHECKop(dim,<,(int)x->shape.size()) << "Invalid dim for arg_reduce op '" >> op.to_cstring()
        >> "': dim out of range, expected dim in [" >> -(int)x->shape.size()
        >> ", " >> (int)x->shape.size()-1 >> "] for input with shape" << x->shape >> ".";
    USER_CHECK(x->shape[dim] <= INT_MAX)
        << "arg_reduce reduction dimension exceeds int32 index range: got " << x->shape[dim];
    NanoVector shape;
    for (int i = 0; i < x->shape.size(); ++i) {
        if (i == dim) {
            if (keepdims)
                shape.push_back(1);
        } else {
            shape.push_back(x->shape[i]);
        }
    }
    y->set_shape(shape);
    y_key->set_shape(shape);
    if (shape.size() == 0) {
        y->set_flag(VarFlags::_is_scalar);
        y_key->set_flag(VarFlags::_is_scalar);
    }
}

void ArgReduceOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << y->dtype();
    jk << "«XDIM=" << JK::hex(x->shape.size());
    jk << "«YDIM=" << JK::hex(y->shape.size());
    jk << "«KEEPDIMS:" << (keepdims ? '1' : '0');
    jk << "«DIM=" << JK::hex(dim);
    jk << "«CMP:" << (op==ns_minimum ? "<" : ">");
}

#else // JIT
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-variable"
void ArgReduceOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    // define x shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)
    // define x stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)

    // define y shape
    @for(i, 0, YDIM, index_t yshape@i = y->shape[@i];)
    // define y stride
    // YDIM is the *output* rank, and it is 0 for the commonest call there is:
    // argmax/argmin over a 1-D input without keepdims. The templates below all
    // degenerate correctly there -- the @for loops expand to nothing and no yid
    // term references a stride -- but this line spelled ystride@{-1}, which is
    // not a name, and the kernel failed to compile. Guard it the same way.
    @if(YDIM>0, index_t ystride@{YDIM-1} = 1;)
    @for(i, YDIM-2, -1, -1, auto ystride@i = ystride@{i+1} * yshape@{i+1};)

    auto* __restrict__ yp = y->ptr<Ty>();
    auto* __restrict__ y_keyp = y_key->ptr<Tx>();

    @for(d, 0, DIM, for (index_t i@d=0; i@d < xshape@d; i@d++))
    @for(d, DIM+1, XDIM, for (index_t i@d=0; i@d < xshape@d; i@d++)) {
        index_t yid = 0@for(d, 0, DIM, + i@d * ystride@d);
        @if(KEEPDIMS, yid += 0 @for(d, DIM + 1, XDIM, + i@d * ystride@d), yid += 0 @for(d, DIM + 1, XDIM, + i@d * ystride@{d-1}));

        index_t x0id = 0@for(d, 0, DIM, + i@d * xstride@d);
        x0id += 0 @for(d, DIM + 1, XDIM, + i@d * xstride@d);

        if (xshape@DIM > 0) {
            Tx best_v = xp[x0id];
            index_t best_i = 0;
            for (index_t i@DIM=1; i@DIM < xshape@DIM; i@DIM++){
                index_t xid = 0 @for(d, 0, XDIM, + i@d * xstride@d);
                Tx v = xp[xid];
                if ((v != v && best_v == best_v) || (v@CMP@@best_v)) {
                    best_v = v;
                    best_i = i@DIM;
                }
            }
            y_keyp[yid] = best_v;
            yp[yid] = best_i;
        } else {
            y_keyp[yid] = Tx(0);
            yp[yid] = 0;
        }
    }
}
#endif // JIT

} // jittor
