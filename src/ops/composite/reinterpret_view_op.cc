// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/op_register.h"
#include "ops/composite/reinterpret_view_op.h"

namespace jittor {

static auto make_reinterpret_view = op_constructor<VarPtr, Var*, NanoVector, NanoString>("reinterpret_view");

ReinterpretViewOp::ReinterpretViewOp(Var* x, NanoVector shape, NanoString dtype)
    : x(x), shape(shape), dtype(dtype) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    USER_CHECK(dtype.is_dtype()) << "reinterpret_view expects dtype, got" << dtype;
    y = create_output(nullptr, dtype);
}

VarPtr ReinterpretViewOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    bool is_complex_pair =
        (x->dtype() == ns_complex64 && dtype == ns_float32) ||
        (x->dtype() == ns_float32 && dtype == ns_complex64) ||
        (x->dtype() == ns_complex128 && dtype == ns_float64) ||
        (x->dtype() == ns_float64 && dtype == ns_complex128);
    if (!is_complex_pair)
        return nullptr;
    auto dense = contiguous_storage(dout);
    return make_reinterpret_view(dense.ptr, x->shape, x->dtype());
}

void ReinterpretViewOp::infer_shape() {
    int64 known_items = 1;
    int infer_dim = -1;
    NanoVector yshape = shape;
    for (uint i=0; i<shape.size(); i++) {
        if (shape[i] < 0) {
            USER_CHECK(infer_dim < 0) << "reinterpret_view allows at most one -1 dimension";
            infer_dim = i;
        } else {
            known_items *= shape[i];
        }
    }

    auto build_yshape = [&](int64 inferred_val) {
        NanoVector rebuilt;
        for (uint i=0; i<shape.size(); i++)
            rebuilt.push_back(int(i) == infer_dim ? inferred_val : shape[i]);
        return rebuilt;
    };

    if (x->has_dynamic_shape()) {
        int64 x_abs_bytes = std::abs(x->num) * x->dsize();
        int64 ydsize = dtype.dsize();
        CHECK(ydsize > 0);
        if (infer_dim >= 0) {
            int64 denom = known_items * ydsize;
            int64 bound = std::max<int64>(
                1, denom > 0 ? (x_abs_bytes + denom - 1) / denom : x_abs_bytes);
            yshape = build_yshape(-bound);
        }
        y->set_shape(yshape);
        y->share_with(x);
        return;
    }

    CHECK(x->num >= 0) << "reinterpret_view requires known input size";
    int64 x_bytes = x->num * x->dsize();
    int64 ydsize = dtype.dsize();
    CHECK(ydsize > 0);
    if (infer_dim >= 0) {
        USER_CHECK(known_items > 0 && x_bytes % (known_items * ydsize) == 0)
            << "reinterpret_view cannot infer shape" << shape << "for byte size" << x_bytes;
        yshape = build_yshape(x_bytes / (known_items * ydsize));
    }
    y->set_shape(yshape);
    USER_CHECKop(y->size,==,x_bytes)
        << "reinterpret_view byte size mismatch, input" << x->shape << x->dtype()
        << "target" << yshape << dtype;
    if (x->has_unresolved_storage_layout()) {
        y->share_with(x);
        return;
    }
    USER_CHECK(x->current_storage_offset_bytes() % ydsize == 0)
        << "reinterpret_view requires an aligned storage offset";
    if (x->dtype() == ns_complex64) {
        USER_CHECK(dtype == ns_float32 && yshape.size() && yshape[yshape.size()-1] == 2)
            << "complex64 -> float32 reinterpret_view requires target shape [..., 2]";
    } else if (x->dtype() == ns_complex128) {
        USER_CHECK(dtype == ns_float64 && yshape.size() && yshape[yshape.size()-1] == 2)
            << "complex128 -> float64 reinterpret_view requires target shape [..., 2]";
    } else if (dtype == ns_complex64) {
        USER_CHECK(x->dtype() == ns_float32 && x->shape.size() && x->shape[x->shape.size()-1] == 2)
            << "float32 -> complex64 reinterpret_view requires input shape [..., 2]";
    } else if (dtype == ns_complex128) {
        USER_CHECK(x->dtype() == ns_float64 && x->shape.size() && x->shape[x->shape.size()-1] == 2)
            << "float64 -> complex128 reinterpret_view requires input shape [..., 2]";
    }
    // A complex pair view splits or merges the trailing component axis while
    // preserving the byte addresses of all preceding axes.
    const auto prefix_rank = std::min(x->shape.size(), yshape.size());
    bool matching_prefix = true;
    for (uint i=0; i<prefix_rank; ++i)
        matching_prefix &= x->shape[i] == yshape[i];
    const bool split_pair = x->dtype().is_complex() && matching_prefix
        && yshape.size() == x->shape.size() + 1;
    const bool merge_pair = dtype.is_complex() && matching_prefix
        && x->shape.size() == yshape.size() + 1;

    // Equal-rank dtype views change the last dimension and the units of its
    // preceding strides. Arbitrary reshape still requires dense storage.
    bool dtype_view_shape = yshape.size() == x->shape.size();
    if (dtype_view_shape && yshape.size()) {
        for (uint i=0; i+1<yshape.size(); ++i)
            dtype_view_shape &= yshape[i] == x->shape[i];
        uint last = yshape.size()-1;
        dtype_view_shape &= yshape[last] * ydsize == x->shape[last] * x->dsize();
    }
    if (split_pair || merge_pair) {
        if (merge_pair) {
            USER_CHECK(x->storage_stride(prefix_rank) == 1)
                << "reinterpret_view requires complex pair component stride 1";
        }
        vector<int64> strides(yshape.size(), 1);
        for (uint i=0; i<prefix_rank; ++i) {
            int64 byte_stride = x->storage_stride(i) * x->dsize();
            USER_CHECK(byte_stride % ydsize == 0)
                << "reinterpret_view requires storage strides divisible by target element size";
            strides[i] = byte_stride / ydsize;
        }
        y->set_storage_strides(strides);
    } else if (dtype_view_shape) {
        const bool changes_itemsize = x->dsize() != ydsize;
        if (changes_itemsize) {
            USER_CHECK(x->shape.size() && x->storage_stride(x->shape.size()-1) == 1)
                << "reinterpret_view requires last stride 1 when changing element size";
        }
        vector<int64> strides(yshape.size());
        for (uint i=0; i<yshape.size(); ++i) {
            if (changes_itemsize && i+1 == yshape.size()) {
                strides[i] = 1;
            } else {
                int64 byte_stride = x->storage_stride(i) * x->dsize();
                USER_CHECK(byte_stride % ydsize == 0)
                    << "reinterpret_view requires storage strides divisible by target element size";
                strides[i] = byte_stride / ydsize;
            }
        }
        y->set_storage_strides(strides);
    } else {
        USER_CHECK(x->is_contiguous())
            << "reinterpret_view cannot reshape non-contiguous storage; call contiguous() explicitly";
    }
    auto old_token = y->peek_storage_version();
    y->share_with(x);
    if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
        propagate_deferred_view_saved_versions(this, x, y, old_token);
}

} // jittor
