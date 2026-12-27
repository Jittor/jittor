// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#include "ops/indexing/fast_cat_n_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastCatNOp)

static VarPtr make_fast_cat_n_self(vector<Var*>&& tensors, int dim) {
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");
    return ctor(move(tensors), dim);
}

bool fast_cat_n_row_stride_bytes(const Var* v, int dim, int64_t& row_stride_bytes) {
    int nd = (int)v->shape.size();
    if (nd <= 0 || dim < 0 || dim >= nd) return false;
    int64_t dsize = v->dtype().dsize();
    if (v->is_contiguous()) {
        int64_t row_elems = 1;
        for (int i = dim; i < nd; ++i) row_elems *= v->shape[i];
        row_stride_bytes = row_elems * dsize;
        return true;
    }
    if ((int)v->storage_strides.size() != nd) return false;
    // Axes [dim .. nd-1] must be packed contiguously within each outer row.
    int64_t expected = 1;
    for (int i = nd - 1; i >= dim; --i) {
        int64_t sz = v->shape[i];
        if (sz > 1 && v->storage_strides[i] != expected) return false;
        expected *= sz;
    }
    // Axes [0 .. dim-1] must advance with a single non-negative row stride.
    int64_t outer_stride = 0;
    int64_t expected_outer = 0;
    bool have_outer = false;
    for (int i = dim - 1; i >= 0; --i) {
        int64_t sz = v->shape[i];
        if (sz <= 1) continue;
        int64_t st = v->storage_strides[i];
        if (st < 0) return false;
        if (!have_outer) {
            outer_stride = st;
            expected_outer = st * sz;
            have_outer = true;
        } else {
            if (st != expected_outer) return false;
            expected_outer *= sz;
        }
    }
    row_stride_bytes = outer_stride * dsize;
    return true;
}

FastCatNOp::FastCatNOp(vector<Var*>&& tensors, int dim)
    : tensors(tensors), out(nullptr), dim(dim) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat_n requires CUDA";
    USER_CHECK(this->tensors.size() >= 2 && this->tensors.size() <= 32)
        << "fast_cat_n supports 2..32 inputs, got " << this->tensors.size();
    auto dtype = this->tensors[0]->dtype();
    for (auto* v : this->tensors) {
        USER_CHECK(v->dtype() == dtype) << "fast_cat_n requires matching dtypes";
    }
    int nd = (int)this->tensors[0]->shape.size();
    int d = dim < 0 ? dim + nd : dim;
    if (nd > 0 && d >= 0 && d < nd) {
        bool need_contig = false;
        for (auto* v : this->tensors) {
            int64_t rs = 0;
            if ((int)v->shape.size() == nd && !fast_cat_n_row_stride_bytes(v, d, rs)) {
                need_contig = true;
                break;
            }
        }
        if (need_contig) {
            vector<VarPtr> held;
            vector<Var*> raw;
            held.reserve(this->tensors.size());
            raw.reserve(this->tensors.size());
            for (auto* v : this->tensors) {
                int64_t rs = 0;
                if (fast_cat_n_row_stride_bytes(v, d, rs)) {
                    raw.push_back(v);
                } else {
                    held.push_back(contiguous_storage(v));
                    raw.push_back(held.back().ptr);
                }
            }
            forward(make_fast_cat_n_self(move(raw), dim));
            return;
        }
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, dtype);
}

VarPtr FastCatNOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    int nd = (int)out->shape.size();
    int64 offset = 0;
    for (int i = 0; i < v_index; ++i) offset += tensors[i]->shape[dim];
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
    return make_getitem(dout, move(slices));
}

void FastCatNOp::infer_shape() {
    const auto& first = tensors[0]->shape;
    int nd = (int)first.size();
    USER_CHECK(nd > 0) << "fast_cat_n requires non-zero rank";
    int d = dim < 0 ? dim + nd : dim;
    USER_CHECK(d >= 0 && d < nd) << "fast_cat_n dim out of range: " << dim;
    dim = d;
    int64 extent = 0;
    for (auto* v : tensors) {
        USER_CHECK((int)v->shape.size() == nd) << "fast_cat_n rank mismatch";
        for (int i = 0; i < nd; ++i) {
            USER_CHECK(i == d || v->shape[i] == first[i])
                << "fast_cat_n shape mismatch at axis " << i;
        }
        USER_CHECK(extent <= std::numeric_limits<int64>::max() - v->shape[d])
            << "fast_cat_n output dimension overflow";
        extent += v->shape[d];
    }
    NanoVector shape;
    int64 total = 1;
    for (int i = 0; i < nd; ++i) {
        int64 dim_sz = (i == d) ? extent : first[i];
        if (dim_sz > 0 && total > 0) {
            USER_CHECK(total <= std::numeric_limits<int64>::max() / dim_sz)
                << "fast_cat_n output element count overflow";
            total *= dim_sz;
        } else {
            total = 0;
        }
        shape.push_back_check_overflow(dim_sz);
    }
    const int64 eb = static_cast<int64>(tensors[0]->dtype().dsize());
    USER_CHECK(total == 0 || total <= std::numeric_limits<int64>::max() / eb)
        << "fast_cat_n output byte size overflow";
    out->set_shape(shape);
}

void FastCatNOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int nd = (int)out->shape.size();
    int64_t outer = 1, inner = out->dtype().dsize();
    for (int i = 0; i < dim; ++i) outer *= out->shape[i];
    for (int i = dim + 1; i < nd; ++i) inner *= out->shape[i];
    const void* ptrs[32];
    int64_t dim_bytes[32];
    int64_t src_row_strides[32];
    int n = (int)tensors.size();
    for (int i = 0; i < n; ++i) {
        ptrs[i] = tensors[i]->mem_ptr;
        dim_bytes[i] = tensors[i]->shape[dim] * inner;
        int64_t rs = dim_bytes[i];
        if (!tensors[i]->is_contiguous()) {
            USER_CHECK(fast_cat_n_row_stride_bytes(tensors[i], dim, rs))
                << "fast_cat_n unsupported strided layout";
        }
        src_row_strides[i] = rs;
    }
    cuda_fast_cat_n_contig(ptrs, dim_bytes, n, out->mem_ptr, outer, src_row_strides);
#else
    USER_ERROR << "fast_cat_n requires CUDA";
#endif
}

} // namespace jittor
