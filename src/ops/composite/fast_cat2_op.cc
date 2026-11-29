// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_cat2_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_FLAG(bool, no_grad);

static VarPtr make_fast_cat2_self(Var* a, Var* b, int dim, bool neg_a) {
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
    return ctor(a, b, dim, neg_a);
}

static Var* unwrap_pending_float_neg(Var* x) {
    if (!x || x->is_finished() || !x->dtype().is_float()) return nullptr;
    Op* p = x->input();
    if (!p || !p->is_op(op_ids::unary()) || p->ns != ns_negative || p->_inputs.empty())
        return nullptr;
    Var* src = p->input(0);
    if (!src || src->dtype() != x->dtype() || src->shape != x->shape) return nullptr;
    int dsize = src->dtype().dsize();
    if (dsize != 2 && dsize != 4 && dsize != 8) return nullptr;
    if (!src->is_contiguous() && (int)src->shape.size() > 4) return nullptr;
    return src;
}

FastCat2Op::FastCat2Op(Var* a, Var* b, int dim, bool neg_a)
    : a(a), b(b), out(nullptr), dim(dim), neg_a(neg_a) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat2 requires CUDA";
    USER_CHECK(a->dtype() == b->dtype()) << "fast_cat2 requires matching dtypes";
    int dsize = a->dtype().dsize();
    USER_CHECK(dsize == 1 || dsize == 2 || dsize == 4 || dsize == 8)
        << "fast_cat2 unsupported dtype size " << dsize;
    if (!neg_a && no_grad) {
        if (Var* src = unwrap_pending_float_neg(a)) {
            forward(make_fast_cat2_self(src, b, dim, true));
            return;
        }
    }
    int nd = (int)a->shape.size();
    if ((!a->is_contiguous() || !b->is_contiguous()) && nd > 4) {
        VarPtr ac = a->is_contiguous() ? VarPtr() : contiguous_storage(a);
        VarPtr bc = b->is_contiguous() ? VarPtr() : contiguous_storage(b);
        forward(make_fast_cat2_self(ac ? ac.ptr : a, bc ? bc.ptr : b, dim, neg_a));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, a->dtype());
}

VarPtr FastCat2Op::grad(Var* out, Var* dout, Var* v, int v_index) {
    static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    int nd = (int)out->shape.size();
    int64 offset = v_index == 0 ? 0 : a->shape[dim];
    VarSlices slices(nd);
    for (int d = 0; d < nd; ++d) {
        auto& s = slices.slices[d].slice;
        if (d == dim) {
            s.start = offset;
            s.stop = offset + v->shape[dim];
            s.step = 1;
            s.mask = 4;
        } else {
            s.start = 0;
            s.stop = 0;
            s.step = 1;
            s.mask = 7;
        }
    }
    VarPtr g = make_getitem(dout, move(slices));
    if (v_index == 0 && neg_a) g = make_unary(g, ns_negative);
    return g;
}

void FastCat2Op::infer_shape() {
    int nd = (int)a->shape.size();
    USER_CHECK(nd > 0 && (int)b->shape.size() == nd)
        << "fast_cat2 requires matching non-zero ranks";
    int d = dim < 0 ? dim + nd : dim;
    USER_CHECK(d >= 0 && d < nd) << "fast_cat2 dim out of range: " << dim;
    dim = d;
    NanoVector shape;
    for (int i = 0; i < nd; ++i) {
        if (i == d) {
            shape.push_back_check_overflow(a->shape[i] + b->shape[i]);
        } else {
            USER_CHECK(a->shape[i] == b->shape[i])
                << "fast_cat2 shape mismatch at axis " << i << ": " << a->shape << " vs " << b->shape;
            shape.push_back_check_overflow(a->shape[i]);
        }
    }
    out->set_shape(shape);
}

static void fill_strides_4d(const Var* x, int nd, int64_t out_s[4]) {
    int pad = 4 - nd;
    for (int i = 0; i < pad; ++i) out_s[i] = 0;
    if ((int)x->storage_strides.size() == nd) {
        for (int i = 0; i < nd; ++i) out_s[pad + i] = x->storage_strides[i];
    } else {
        int64_t s = 1;
        for (int i = nd - 1; i >= 0; --i) {
            out_s[pad + i] = s;
            s *= x->shape[i];
        }
    }
}

void FastCat2Op::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int nd = (int)out->shape.size();
    int dsize = out->dtype().dsize();
    const void* a_ptr = a->mem_ptr;
    const void* b_ptr = b->mem_ptr;
    if (a->is_contiguous() && b->is_contiguous()) {
        int64_t outer = 1, inner = dsize;
        for (int i = 0; i < dim; ++i) outer *= out->shape[i];
        for (int i = dim + 1; i < nd; ++i) inner *= out->shape[i];
        cuda_fast_cat2_contig(
            a_ptr, b_ptr, out->mem_ptr, outer, a->shape[dim] * inner, b->shape[dim] * inner,
            neg_a ? dsize : 0);
        return;
    }
    int pad = 4 - nd;
    int64_t dims4[4] = {1, 1, 1, 1};
    for (int i = 0; i < nd; ++i) dims4[pad + i] = out->shape[i];
    int64_t sa[4], sb[4];
    fill_strides_4d(a, nd, sa);
    fill_strides_4d(b, nd, sb);
    cuda_fast_cat2_strided4d(
        a_ptr, b_ptr, out->mem_ptr,
        dims4[0], dims4[1], dims4[2], dims4[3],
        pad + dim, a->shape[dim],
        sa[0], sa[1], sa[2], sa[3],
        sb[0], sb[1], sb[2], sb[3],
        dsize, neg_a ? 1 : 0);
#else
    USER_ERROR << "fast_cat2 requires CUDA";
#endif
}

} // namespace jittor
