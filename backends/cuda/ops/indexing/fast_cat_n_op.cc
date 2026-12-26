// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_cat_n_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastCatNOp)

static VarPtr make_fast_cat_n_self(vector<Var*>&& tensors, int dim, bool is_stack) {
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, int, bool>("fast_cat_n");
    return ctor(move(tensors), dim, is_stack);
}

static bool fast_cat_n_row_stride_bytes_impl(
    const Var* v, int dim, bool is_stack, int64_t& row_stride_bytes
) {
    int nd = (int)v->shape.size();
    if (!is_stack) {
        if (nd <= 0 || dim < 0 || dim >= nd) return false;
    } else {
        if (dim < 0 || dim > nd) return false;
    }
    int64_t dsize = v->dtype().dsize();
    if (is_stack && nd == 0) {
        row_stride_bytes = dsize;
        return true;
    }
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

bool fast_cat_n_row_stride_bytes(const Var* v, int dim, int64_t& row_stride_bytes) {
    return fast_cat_n_row_stride_bytes_impl(v, dim, false, row_stride_bytes);
}

FastCatNOp::FastCatNOp(vector<Var*>&& tensors, int dim)
    : FastCatNOp(move(tensors), dim, false) {}

FastCatNOp::FastCatNOp(vector<Var*>&& tensors, int dim, bool is_stack)
    : tensors(tensors), out(nullptr), dim(dim), is_stack(is_stack) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat_n requires CUDA";
    USER_CHECK(this->tensors.size() >= 2)
        << "fast_cat_n supports >= 2 inputs, got " << this->tensors.size();
    auto dtype = this->tensors[0]->dtype();
    for (auto* v : this->tensors) {
        USER_CHECK(v->dtype() == dtype) << "fast_cat_n requires matching dtypes";
    }
    int nd = (int)this->tensors[0]->shape.size();
    int out_nd = is_stack ? (nd + 1) : nd;
    int d = dim < 0 ? dim + out_nd : dim;
    if (out_nd > 0 && d >= 0 && d < out_nd) {
        bool need_contig = false;
        for (auto* v : this->tensors) {
            int64_t rs = 0;
            if ((int)v->shape.size() == nd && !fast_cat_n_row_stride_bytes_impl(v, d, is_stack, rs)) {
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
                if (fast_cat_n_row_stride_bytes_impl(v, d, is_stack, rs)) {
                    raw.push_back(v);
                } else {
                    held.push_back(contiguous_storage(v));
                    raw.push_back(held.back().ptr);
                }
            }
            forward(make_fast_cat_n_self(move(raw), dim, is_stack));
            return;
        }
    }
    // For large fan-in (> 32) non-fusible concat/stack over pending inputs
    // (e.g. recurrent per-step outputs), mark pending inputs stop_fuse so the
    // upstream recurrence fuses cleanly into multi-step kernels instead of
    // fragmenting across the 512-way fan-in boundary.
    if (this->tensors.size() > 32) {
        for (auto* v : this->tensors) {
            if (!v->is_finished()) v->set_flag(VarFlags::_stop_fuse, 1);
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
    VarSlices slices(nd);
    if (is_stack) {
        static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        for (int d = 0; d < nd; ++d) {
            auto& s = slices.slices[d].slice;
            if (d == dim) {
                s.start = v_index;
                s.stop = v_index + 1;
                s.step = 1;
                s.mask = 4;
            } else {
                s.start = 0;
                s.stop = 0;
                s.step = 1;
                s.mask = 7;
            }
        }
        VarPtr sliced = make_getitem(dout, move(slices));
        return make_reshape(sliced.ptr, v->shape);
    }
    int64 offset = 0;
    if (tensors.size() > 32) {
        if (grad_offsets.size() != tensors.size()) {
            grad_offsets.resize(tensors.size());
            int64 acc = 0;
            for (size_t i = 0; i < tensors.size(); ++i) {
                grad_offsets[i] = acc;
                acc += tensors[i]->shape[dim];
            }
        }
        offset = grad_offsets[v_index];
    } else {
        for (int i = 0; i < v_index; ++i) offset += tensors[i]->shape[dim];
    }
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
    if (is_stack) {
        int out_nd = nd + 1;
        int d = dim < 0 ? dim + out_nd : dim;
        USER_CHECK(d >= 0 && d < out_nd) << "fast_cat_n stack dim out of range: " << dim;
        dim = d;
        for (auto* v : tensors) {
            USER_CHECK((int)v->shape.size() == nd) << "fast_cat_n stack rank mismatch";
            for (int i = 0; i < nd; ++i) {
                USER_CHECK(v->shape[i] == first[i])
                    << "fast_cat_n stack shape mismatch at axis " << i;
            }
        }
        NanoVector shape;
        for (int i = 0; i < d; ++i) shape.push_back_check_overflow(first[i]);
        shape.push_back_check_overflow(static_cast<int64>(tensors.size()));
        for (int i = d; i < nd; ++i) shape.push_back_check_overflow(first[i]);
        out->set_shape(shape);
        return;
    }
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
        extent += v->shape[d];
    }
    NanoVector shape;
    for (int i = 0; i < nd; ++i)
        shape.push_back_check_overflow(i == d ? extent : first[i]);
    out->set_shape(shape);
}

void FastCatNOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int nd = (int)out->shape.size();
    int64_t outer = 1, inner = out->dtype().dsize();
    for (int i = 0; i < dim; ++i) outer *= out->shape[i];
    for (int i = dim + 1; i < nd; ++i) inner *= out->shape[i];
    int n = (int)tensors.size();
    const void* stack_ptrs[32];
    int64_t stack_dim_bytes[32];
    int64_t stack_row_strides[32];
    vector<const void*> heap_ptrs;
    vector<int64_t> heap_dim_bytes;
    vector<int64_t> heap_row_strides;
    const void** ptrs = stack_ptrs;
    int64_t* dim_bytes = stack_dim_bytes;
    int64_t* src_row_strides = stack_row_strides;
    if (n > 32) {
        heap_ptrs.resize(static_cast<size_t>(n));
        heap_dim_bytes.resize(static_cast<size_t>(n));
        heap_row_strides.resize(static_cast<size_t>(n));
        ptrs = heap_ptrs.data();
        dim_bytes = heap_dim_bytes.data();
        src_row_strides = heap_row_strides.data();
    }
    for (int i = 0; i < n; ++i) {
        ptrs[i] = tensors[i]->mem_ptr;
        dim_bytes[i] = is_stack ? inner : (tensors[i]->shape[dim] * inner);
        int64_t rs = dim_bytes[i];
        if (!tensors[i]->is_contiguous()) {
            USER_CHECK(fast_cat_n_row_stride_bytes_impl(tensors[i], dim, is_stack, rs))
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
