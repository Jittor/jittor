// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#include "ops/indexing/fast_cat2_op.h"
#include "ops/composite/array_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "ops/backend_dispatch.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/profiler/profiler.h"
#include <cstring>

namespace jittor {

JT_DEFINE_NODE_POOL(FastCat2Op)

static bool query_fast_cat2_neg_a_dim(const Op* op, int dim) {
    static const OpId fast_cat2_id = get_op_id("fast_cat2");
    if (!op || !op->is_op(fast_cat2_id)) return false;
    const auto* fc = static_cast<const FastCat2Op*>(op);
    if (!fc->neg_a || fc->fill_side != 0 || !fc->a || !fc->b) return false;
    const int nd = static_cast<int>(fc->a->shape.size());
    const int norm_dim = fc->dim < 0 ? fc->dim + nd : fc->dim;
    return norm_dim == dim;
}

static const bool k_reg_fast_cat2_neg_a_dim_query = []() {
    register_fast_cat2_neg_a_dim_query(&query_fast_cat2_neg_a_dim);
    return true;
}();

DECLARE_RUNTIME_FLAG(bool, no_grad);

static VarPtr make_fast_cat2_self(Var* a, Var* b, int dim, bool neg_a) {
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
    return ctor(a, b, dim, neg_a);
}

static VarPtr make_fast_cat2_const(Var* x, int dim, int64 fill_len, int64 fill_bits, bool fill_first) {
    static auto ctor = op_constructor<VarPtr, Var*, int, int64, int64, bool>("fast_cat2");
    return ctor(x, dim, fill_len, fill_bits, fill_first);
}

static bool extract_pending_const_fill(Var* x, int64& bits_out) {
    if (!x || x->is_finished() || !x->is_stop_grad()) return false;
    static OpId clone_id = get_op_id("clone");
    Op* op = x->input();
    while (op && op->is_op(clone_id) && op->_inputs.size() == 1) {
        x = op->input(0);
        if (!x || x->is_finished() || !x->is_stop_grad()) return false;
        op = x->input();
    }
    if (!op || !op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) return false;
    Var* src = op->input(0);
    if (!src || src->num != 1 || src->is_finished() || src->dtype() != x->dtype()) return false;
    Op* arr_op = src->input();
    if (!arr_op || !arr_op->is_op(op_ids::array())) return false;
    auto* arr = static_cast<ArrayOp*>(arr_op);
    if (!arr->host_value_known()) return false;
    int dsize = x->dtype().dsize();
    if (dsize != 1 && dsize != 2 && dsize != 4 && dsize != 8) return false;
    uint64_t raw = 0;
    std::memcpy(&raw, arr->ptr<char>(), dsize);
    bits_out = static_cast<int64>(raw);
    return true;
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

FastCat2Op::FastCat2Op(Var* x, int dim, int64 fill_len, int64 fill_bits, bool fill_first)
    : a(x), b(nullptr), out(nullptr), dim(dim), neg_a(false),
      fill_side(fill_first ? 1 : 2), fill_len(fill_len), fill_bits(fill_bits) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat2 requires CUDA";
    int dsize = x->dtype().dsize();
    USER_CHECK(dsize == 1 || dsize == 2 || dsize == 4 || dsize == 8)
        << "fast_cat2 unsupported dtype size " << dsize;
    USER_CHECK(fill_len >= 0) << "fast_cat2 fill_len must be non-negative: " << fill_len;
    int nd = (int)x->shape.size();
    if (!x->is_contiguous() && nd > 4) {
        VarPtr xc = contiguous_storage(x);
        forward(make_fast_cat2_const(xc.ptr, dim, fill_len, fill_bits, fill_first));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

FastCat2Op::FastCat2Op(Var* a, Var* b, int dim, bool neg_a)
    : a(a), b(b), out(nullptr), dim(dim), neg_a(neg_a),
      fill_side(0), fill_len(0), fill_bits(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat2 requires CUDA";
    USER_CHECK(a->dtype() == b->dtype()) << "fast_cat2 requires matching dtypes";
    int dsize = a->dtype().dsize();
    USER_CHECK(dsize == 1 || dsize == 2 || dsize == 4 || dsize == 8)
        << "fast_cat2 unsupported dtype size " << dsize;
    int nd = (int)a->shape.size();
    if (!neg_a && nd > 0 && (int)b->shape.size() == nd) {
        int d = dim < 0 ? dim + nd : dim;
        if (d >= 0 && d < nd) {
            bool shapes_ok = true;
            for (int i = 0; i < nd; ++i) {
                if (i != d && a->shape[i] != b->shape[i]) { shapes_ok = false; break; }
            }
            if (shapes_ok) {
                int64 fbits = 0;
                if (extract_pending_const_fill(a, fbits)) {
                    forward(make_fast_cat2_const(b, d, a->shape[d], fbits, true));
                    return;
                }
                if (extract_pending_const_fill(b, fbits)) {
                    forward(make_fast_cat2_const(a, d, b->shape[d], fbits, false));
                    return;
                }
            }
        }
    }
    if (!neg_a && runtime_flag_no_grad()) {
        if (Var* src = unwrap_pending_float_neg(a)) {
            forward(make_fast_cat2_self(src, b, dim, true));
            return;
        }
    }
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
    int64 offset = 0;
    if (fill_side != 0) {
        offset = (fill_side == 1) ? fill_len : 0;
    } else {
        offset = v_index == 0 ? 0 : a->shape[dim];
    }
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
    if (fill_side == 0 && v_index == 0 && neg_a) g = make_unary(g, ns_negative);
    return g;
}

void FastCat2Op::infer_shape() {
    int nd = (int)a->shape.size();
    if (fill_side != 0) {
        USER_CHECK(nd > 0) << "fast_cat2 requires non-zero rank";
        int d = dim < 0 ? dim + nd : dim;
        USER_CHECK(d >= 0 && d < nd) << "fast_cat2 dim out of range: " << dim;
        dim = d;
        NanoVector shape;
        USER_CHECK(fill_len >= 0 && a->shape[d] <= std::numeric_limits<int64>::max() - fill_len)
            << "fast_cat2 output dimension overflow";
        int64 total = 1;
        for (int i = 0; i < nd; ++i) {
            int64 dim_sz = (i == d) ? (a->shape[i] + fill_len) : a->shape[i];
            if (dim_sz > 0 && total > 0) {
                USER_CHECK(total <= std::numeric_limits<int64>::max() / dim_sz)
                    << "fast_cat2 output element count overflow";
                total *= dim_sz;
            } else {
                total = 0;
            }
            shape.push_back_check_overflow(dim_sz);
        }
        const int64 eb = static_cast<int64>(a->dtype().dsize());
        USER_CHECK(total == 0 || total <= std::numeric_limits<int64>::max() / eb)
            << "fast_cat2 output byte size overflow";
        out->set_shape(shape);
        return;
    }
    USER_CHECK(nd > 0 && (int)b->shape.size() == nd)
        << "fast_cat2 requires matching non-zero ranks";
    int d = dim < 0 ? dim + nd : dim;
    USER_CHECK(d >= 0 && d < nd) << "fast_cat2 dim out of range: " << dim;
    dim = d;
    NanoVector shape;
    int64 total = 1;
    for (int i = 0; i < nd; ++i) {
        int64 dim_sz = 0;
        if (i == d) {
            USER_CHECK(a->shape[i] <= std::numeric_limits<int64>::max() - b->shape[i])
                << "fast_cat2 output dimension overflow";
            dim_sz = a->shape[i] + b->shape[i];
        } else {
            USER_CHECK(a->shape[i] == b->shape[i])
                << "fast_cat2 shape mismatch at axis " << i << ": " << a->shape << " vs " << b->shape;
            dim_sz = a->shape[i];
        }
        if (dim_sz > 0 && total > 0) {
            USER_CHECK(total <= std::numeric_limits<int64>::max() / dim_sz)
                << "fast_cat2 output element count overflow";
            total *= dim_sz;
        } else {
            total = 0;
        }
        shape.push_back_check_overflow(dim_sz);
    }
    const int64 eb = static_cast<int64>(a->dtype().dsize());
    USER_CHECK(total == 0 || total <= std::numeric_limits<int64>::max() / eb)
        << "fast_cat2 output byte size overflow";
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
    run_profiled_native(this);
}

void FastCat2Op::run_kernel() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int nd = (int)out->shape.size();
    int dsize = out->dtype().dsize();
    if (fill_side != 0) {
        if (a->is_contiguous()) {
            int64_t outer = 1, inner = 1;
            for (int i = 0; i < dim; ++i) outer *= out->shape[i];
            for (int i = dim + 1; i < nd; ++i) inner *= out->shape[i];
            int64_t x_dim = a->shape[dim];
            cuda_fast_cat2_const(
                a->mem_ptr, out->mem_ptr,
                1, outer, out->shape[dim], inner,
                2, fill_len, fill_side == 1 ? 1 : 0,
                0, x_dim * inner, inner, 1,
                dsize, static_cast<uint64_t>(fill_bits));
            return;
        }
        int pad = 4 - nd;
        int64_t dims4[4] = {1, 1, 1, 1};
        for (int i = 0; i < nd; ++i) dims4[pad + i] = out->shape[i];
        int64_t sx[4];
        fill_strides_4d(a, nd, sx);
        cuda_fast_cat2_const(
            a->mem_ptr, out->mem_ptr,
            dims4[0], dims4[1], dims4[2], dims4[3],
            pad + dim, fill_len, fill_side == 1 ? 1 : 0,
            sx[0], sx[1], sx[2], sx[3],
            dsize, static_cast<uint64_t>(fill_bits));
        return;
    }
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
