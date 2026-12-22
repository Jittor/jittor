// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <algorithm>
#include "core/var.h"
#include "ops/broadcast_to_op.h"
#include "ops/op_register.h"

namespace jittor {

// Kernel template: broadcast_to_op.jit.cc
static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
static auto make_broadcast = op_constructor<VarPtr, Var*, Var*, uint, uint>("broadcast_to");
static auto make_broadcast2 = op_constructor<VarPtr, Var*, NanoVector, uint, uint>("broadcast_to");
    
static inline bool broadcast_shape_known(const Var* v) noexcept {
    return !v->has_dynamic_shape();
}

BroadcastToOp::BroadcastToOp(Var* x, Var* y, NanoVector dims) : x(x), y(y) {
    auto count = dims.size();
    // forward x if don't need broadcast
    if (broadcast_shape_known(x) && broadcast_shape_known(y) && !count && !need_broadcast(x, y->shape)) {
        forward(x);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    set_type(OpType::broadcast);
    z = create_output(NanoVector(), x->dtype());
    if (x->is_stop_grad()) z->set_stop_grad();
    bcast_mask = 0;
    keepdims_mask = 0;
    auto ydim = std::max(x->shape.size(), y->shape.size()-count)+count;
    for (auto dim : dims) {
        auto raw_dim = dim;
        if (dim<0) dim += ydim;
        USER_INDEX_CHECK(dim>=0 && dim<ydim) << "Broadcast dim " >> raw_dim
            << "is out of range for target rank " >> ydim << "(valid range: ["
            >> -(int64)ydim >> ", " >> ((int64)ydim - 1) >> "], requested dims: " >> dims >> ").";
        bcast_mask |= 1u << dim; 
    }
    explicit_bcast_mask = bcast_mask;
    explicit_keepdims_mask = keepdims_mask;
}

BroadcastToOp::BroadcastToOp(Var* x, Var* y, uint dims_mask, uint keepdims_mask) : x(x), y(y) {
    auto count = __builtin_popcount(dims_mask);
    // forward x if don't need broadcast
    if (broadcast_shape_known(x) && broadcast_shape_known(y) && !count && !need_broadcast(x, y->shape)) {
        forward(x);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    set_type(OpType::broadcast);
    z = create_output(NanoVector(), x->dtype());
    if (x->is_stop_grad()) z->set_stop_grad();
    bcast_mask = dims_mask;
    this->keepdims_mask = keepdims_mask;
    explicit_bcast_mask = bcast_mask;
    explicit_keepdims_mask = this->keepdims_mask;
}

BroadcastToOp::BroadcastToOp(Var* x, NanoVector shape, uint dims_mask, uint keepdims_mask) : x(x), y(nullptr), shape(shape) {
    auto count = __builtin_popcount(dims_mask);
    if (!count) {
        forward(x);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    set_type(OpType::broadcast);
    z = create_output(NanoVector(), x->dtype());
    if (x->is_stop_grad()) z->set_stop_grad();
    bcast_mask = dims_mask;
    this->keepdims_mask = keepdims_mask;
    explicit_bcast_mask = bcast_mask;
    explicit_keepdims_mask = this->keepdims_mask;
}

BroadcastToOp::BroadcastToOp(Var* x, NanoVector shape, NanoVector dims) : x(x), y(nullptr), shape(shape) {
    auto count = dims.size();
    // forward x if don't need broadcast
    if (broadcast_shape_known(x) && !count && !need_broadcast(x, shape)) {
        forward(x);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    set_type(OpType::broadcast);
    USER_VALUE_CHECKop(shape.size(),>,0u) << "Number of shape should greater than 0 for broadcast_to (got empty shape).";
    for (size_t i = 0; i < shape.size(); ++i) {
        auto v = shape[i];
        USER_VALUE_CHECKop(v,>=,0) << "Broadcast target shape dimensions must be non-negative, got "
            >> v << "at dim " >> i << "in shape" << shape >> ".";
    }
    z = create_output(nullptr, x->dtype());
    if (x->is_stop_grad()) z->set_stop_grad();
    bcast_mask = 0;
    keepdims_mask = 0;
    auto ydim = std::max(x->shape.size(), shape.size()-count)+count;
    for (auto dim : dims) {
        auto raw_dim = dim;
        if (dim<0) dim += ydim;
        USER_INDEX_CHECK(dim>=0 && dim<ydim) << "Broadcast dim " >> raw_dim
            << "is out of range for target rank " >> ydim << "(valid range: ["
            >> -(int64)ydim >> ", " >> ((int64)ydim - 1) >> "], requested dims: " >> dims >> ").";
        bcast_mask |= 1u << dim;
    }
    explicit_bcast_mask = bcast_mask;
    explicit_keepdims_mask = keepdims_mask;
}

bool BroadcastToOp::need_broadcast(const Var* x, const NanoVector& shape) {
    if (x->shape.size() < shape.size()) return true;
    for (uint i=shape.size()-1, j=x->shape.size()-1; i<shape.size(); i--,j--)
        if ((x->shape[j] != shape[i] && shape[i] != 1)) return true;
    return false;
}

VarPtr BroadcastToOp::duplicate() {
    if (y)
        return make_broadcast(x, y, bcast_mask, keepdims_mask);
    else
        return make_broadcast2(x, shape, bcast_mask, keepdims_mask);
}

bool BroadcastToOp::needs_concrete_shapes_for_grad() const {
    if (!x || x->is_stop_grad()) return false;
    if (!pending_dynamic_infer && !pending_dynamic_inputs
            && !x->has_dynamic_shape() && !(y && y->has_dynamic_shape()))
        return false;
    const NanoVector& yshapes = y ? y->shape : shape;
    for (size_t i = 0; i < yshapes.size(); ++i) {
        // Any target axis not statically 1 (including dynamic <0, 0, or >1)
        // can turn an unresolved x axis into a singleton broadcast or mismatch.
        if (yshapes[i] != 1) return true;
    }
    return false;
}

VarPtr BroadcastToOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index==1) return nullptr;
    if (bcast_mask==0) return dout;
    VarPtr dv = make_reduce(dout, ns_add, bcast_mask, keepdims_mask);
    return dv;
}

void BroadcastToOp::infer_shape() {
    bcast_mask = explicit_bcast_mask;
    keepdims_mask = explicit_keepdims_mask;
    bool dynamic_infer = !broadcast_shape_known(x)
        || x->has_unresolved_storage_layout()
        || (y && !broadcast_shape_known(y));
    pending_dynamic_infer = true;
    if (y && broadcast_shape_known(y)) {
        // shape of y is already solved, we can remove deps
        LOGvvvv << "Remove broadcast y deps" << y;
        shape = y->shape;
        set_inputs({x});
        y = nullptr;
    }
    auto yshapes = y ? y->shape : shape;
    auto xdim = x->shape.size();
    auto ydim = yshapes.size();
    auto count = __builtin_popcount(bcast_mask&~keepdims_mask);
    auto zdim = std::max(uint64(xdim), uint64(ydim-count)) + count;
    
    #ifdef _WIN32
    int64 zz[NanoVector::max_tensor_rank];
    #else
    int64 zz[zdim];
    #endif
    for (int i=zdim-1, xi = xdim-1, yi = ydim-1; i>=0; i--) {
        bool bx = xi>=0;
        bool by = yi>=0;
        auto xshape = bx ? x->shape[xi] : 1;
        auto yshape = by ? yshapes[yi] : 1;
        if (bcast_mask>>i&1) {
            yi--;
            if (keepdims_mask>>i&1) xi--;
            zz[i] = yshape;
            continue;
        }
        int64 zs;
        if (xshape >= 0 && yshape >= 0) {
            auto mask = ((xshape==1 && (yshape!=1 || !bx))&1) << i;
            bcast_mask |= mask;
            if (bx) keepdims_mask |= mask;
            if ((xshape == 1 || yshape == 1) && (xshape != yshape)) {
                zs = xshape * yshape;
            } else {
                USER_SHAPE_CHECKop(xshape,==,yshape) << "Shape not match in broadcast_to at output dim " >> i
                    >> ": cannot broadcast x" << x->shape << "to" << yshapes
                    << "(conflicting sizes " >> xshape >> " vs " >> yshape >> ").";
                zs = xshape;
            }
        } else {
            // Unresolved dynamic placeholder dimension (< 0): defer strict
            // equality checks until dynamic producers resolve, keeping a
            // negative placeholder bound unless the axis is statically empty.
            if (xshape == 1 && !bx) {
                bcast_mask |= 1u << i;
                zs = yshape;
            } else if (xshape == 1) {
                bcast_mask |= 1u << i;
                keepdims_mask |= 1u << i;
                zs = yshape;
            } else if (yshape == 1) {
                zs = xshape;
            } else if (xshape == 0 || yshape == 0) {
                zs = 0;
            } else {
                int64 ax = xshape < 0 ? -xshape : xshape;
                int64 ay = yshape < 0 ? -yshape : yshape;
                zs = -std::max(ax, ay);
            }
        }
        zz[i] = zs;
        xi--, yi--;
    }

    NanoVector zshape;
    for (int i=0; i<zdim; i++) zshape.push_back(zz[i]);
    z->set_shape(zshape);
    pending_dynamic_infer = dynamic_infer;
    // A one-element source is the one case the storage descriptor loses on.
    //
    // Describing an expand as strides over shared storage is what keeps a real
    // broadcast from materializing, and it is worth the op becoming
    // `OpType::other`. But `count_fuse` refuses every edge touching an
    // `OpType::other` op before it ever looks at `_force_fuse`, and a scalar
    // constant reaches its consumer as array -> expand -> op. So describing
    // *that* expand as a view cuts the fusion `ArrayOp` sets `_force_fuse` to
    // ask for: the constant stops being a kernel argument, gets a
    // `kernel<<<1,1>>>` of its own to store four bytes, and is then read back
    // once per element. Measured on a transformer training step: 130 of 370
    // kernel launches were one-element constants.
    //
    // There is nothing to save by sharing four bytes, so a one-element source
    // keeps the computed form, whose output the fuser folds into the consumer
    // (`var_fused = 3` for a broadcast producer) instead of materializing.
    expand_is_view = !pending_dynamic_infer
        && broadcast_shape_known(x)
        && !x->has_unresolved_storage_layout()
        && broadcast_shape_known(z)
        && x->num != 1;
    if (expand_is_view) {
        vector<int64> strides(zdim);
        for (int i=int(zdim)-1, xi=int(xdim)-1; i>=0; --i) {
            if (bcast_mask>>i&1) {
                strides[i] = 0;
                if (keepdims_mask>>i&1) --xi;
            } else {
                strides[i] = x->storage_stride(xi--);
            }
        }
        z->set_storage_strides(strides);
        auto old_token = z->peek_storage_version();
        z->share_with(x);
        if (!z->_outputs.empty() && z->peek_storage_version() != old_token)
            propagate_deferred_view_saved_versions(this, x, z, old_token);
        set_type(OpType::other);
    } else {
        set_type(OpType::broadcast);
    }
    z->set_flag(VarFlags::_is_scalar, x->flag(VarFlags::_is_scalar));
    // Placement only: a broadcast of a constant is still a constant with no
    // data anywhere. Promotion deliberately does not look at this bit.
    z->set_flag(VarFlags::_is_constant, x->flag(VarFlags::_is_constant));
    LOGvvv << "Broadcast x(" >> x >> ") shape" << yshapes << "-> z(" >> z >> ")"; 
}

void BroadcastToOp::jit_prepare(JK& jk) {
    // A view is a storage descriptor: alloc() attaches the shared storage, and
    // there is no elementwise kernel and no logical-footprint allocation. The
    // one-element form does generate code, and needs its key.
    if (!expand_is_view)
        jk << "«Tx:" << x->dtype()
            << "«DIM=" << JK::hex(z->shape.size())
            << "«BCAST=" << JK::hex(bcast_mask);
}

void BroadcastToOp::run() {
    // Only the view form reaches here without a kernel; the computed form has
    // a jit key and runs jit_run.
    CHECK(expand_is_view) << "Computed expand reached the storage-view path";
    CHECK(z->mem_ptr == x->mem_ptr) << "Expanded storage was not shared";
}

JT_DEFINE_NODE_POOL(BroadcastToOp)

} // jittor
