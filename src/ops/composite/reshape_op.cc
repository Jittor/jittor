// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/composite/array_op.h"
#include "ops/op_register.h"
#include "ops/composite/reshape_op.h"

namespace jittor {

static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_contiguous = op_constructor<VarPtr, Var*>("contiguous");

ReshapeOp::ReshapeOp(Var* x, NanoVector shape) : x(x), shape(shape) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
}

static bool reshape_strides_compatible(const Var* x, const NanoVector& yshape) {
    if (x->is_contiguous() || x->num == 0 || x->shape.size() == 0) return true;
    int vd = int(yshape.size()) - 1;
    int64 chunk_stride = x->storage_stride(x->shape.size() - 1);
    int64 old_count = 1, new_count = 1;
    for (int d = int(x->shape.size()) - 1; d >= 0; --d) {
        old_count *= x->shape[d];
        if (d && (x->shape[d - 1] == 1 || x->storage_stride(d - 1) == old_count * chunk_stride))
            continue;
        while (vd >= 0 && (new_count < old_count || yshape[vd] == 1)) {
            new_count *= yshape[vd--];
        }
        if (new_count != old_count) return false;
        if (d) chunk_stride = x->storage_stride(d - 1);
        old_count = new_count = 1;
    }
    return vd == -1;
}

VarPtr ReshapeOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // The cotangent can arrive as a view over shared storage -- a reduction's
    // backward hands back a stride-0 expand or a concat/stack backward hands
    // back a strided slice. Reuse the view directly whenever `infer_shape` can
    // compute exact strides for `x->shape` (e.g. squeezing/unsqueezing size-1
    // axes of strided stack gradients), and materialize only when incompatible.
    if (!dout->is_contiguous() && dout->num > 0 && x->num > 0
            && dout->shape.size() > 0 && reshape_strides_compatible(dout, x->shape))
        return make_reshape(dout, x->shape);
    return make_reshape(make_contiguous(dout), x->shape);
}

void ReshapeOp::infer_shape() {
    size_t uncertain_dim = 0;
    int64_t y_items = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0) {
            ++uncertain_dim;
        } else
            y_items *= shape[i];
    }
    USER_SHAPE_CHECK(uncertain_dim <= 1) << "reshape: at most one -1 dimension is allowed, but got "
        >> uncertain_dim << "in target shape" << shape >> ".";
    input_layout_unresolved = x->has_unresolved_storage_layout();
    if (x->has_dynamic_shape() || input_layout_unresolved) {
        pending_dynamic_infer = true;
        NanoVector yshape;
        int64_t x_abs = std::abs(x->num);
        int64_t dyn_bound = std::max<int64_t>(1, y_items > 0 ? (x_abs + y_items - 1) / y_items : x_abs);
        for (auto a : shape) {
            if (a < 0) {
                yshape.push_back((!x->has_dynamic_shape() && y_items > 0 && x_abs % y_items == 0)
                    ? (x_abs / y_items) : -dyn_bound);
            } else {
                yshape.push_back(a);
            }
        }
        y->set_shape(yshape);
        y->share_with(x);
        return;
    }
    pending_dynamic_infer = false;
    int64_t x_items = x->num;
    auto yshape = shape;
    if (uncertain_dim == 0) {
        USER_SHAPE_CHECKop(x_items,==,y_items) << "shape" << shape << "is invalid for input of shape"
            << x->shape >> ", size" << x_items << "(target size" << y_items >> ")";
    } else {
        if (x_items == 0) {
            uncertain_dim = 0;
        } else {
            USER_SHAPE_CHECK(y_items != 0 && x_items % y_items == 0) << "shape" << shape
                << "is invalid for input of shape" << x->shape >> ", size" << x_items;
            uncertain_dim = x_items / y_items;
        }        
        yshape.clear();
        for (auto a : shape)
            yshape.push_back(a<0 ? uncertain_dim : a);
    }
    y->set_shape(yshape);
    if (!x->is_contiguous() && x->num) {
        vector<int64> strides(yshape.size());
        int vd = int(yshape.size())-1;
        int64 chunk_stride = x->storage_stride(x->shape.size()-1);
        int64 old_count = 1, new_count = 1;
        for (int d=int(x->shape.size())-1; d>=0; --d) {
            old_count *= x->shape[d];
            if (d && (x->shape[d-1] == 1 || x->storage_stride(d-1) == old_count*chunk_stride))
                continue;
            while (vd>=0 && (new_count<old_count || yshape[vd] == 1)) {
                strides[vd] = new_count*chunk_stride;
                new_count *= yshape[vd--];
            }
            USER_SHAPE_CHECK(new_count == old_count)
                << "view shape" << yshape << "is incompatible with input shape" << x->shape
                << "and storage strides; call contiguous() first";
            if (d) chunk_stride = x->storage_stride(d-1);
            old_count = new_count = 1;
        }
        USER_SHAPE_CHECK(vd == -1) << "view shape" << yshape
            << "is incompatible with input shape" << x->shape
            << "and storage strides; call contiguous() first";
        y->set_storage_strides(strides);
    }
    auto old_token = y->peek_storage_version();
    y->share_with(x);
    if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
        propagate_deferred_view_saved_versions(this, x, y, old_token);
}

JT_DEFINE_NODE_POOL(ReshapeOp)

} // jittor
