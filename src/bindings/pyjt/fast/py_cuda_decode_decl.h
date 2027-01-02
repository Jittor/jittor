// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include <cmath>
#include <cstdint>
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
namespace compat_fast_detail {

inline bool f64_fits_f32(double v) {
    if (!std::isfinite(v) || v == 0.0) return true;
    float f = static_cast<float>(v);
    return std::isfinite(f) && f != 0.0f;
}

inline int float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

inline bool var_holder_is_detached_or_no_grad(VarHolder* h, bool allow_disabled = true) {
    if (runtime_flag_no_grad()) return true;
    auto non_trainable = [allow_disabled](Var* v) {
        if (!v) return false;
        if (allow_disabled && v->autograd_alias && v->autograd_alias->inherit_requires_grad)
            v->refresh_alias_requires_grad();
        return v->is_stop_grad() || (allow_disabled && v->flag(VarFlags::_requires_grad_disabled));
    };
    if (!h || !non_trainable(h->var)) return false;
    if (h->view && h->view->base && h->view->base->var && !non_trainable(h->view->base->var))
        return false;
    return true;
}

struct MutableCudaDst {
    VarHolder* holder = nullptr;
    Var* var = nullptr;
    Var* root = nullptr;
    void* ptr = nullptr;
    Allocator* alloc = nullptr;
    size_t allocation = 0;
    int dev_id = -1;
};

struct ReadyCudaSrc {
    const void* ptr = nullptr;
    Allocator* alloc = nullptr;
    size_t allocation = 0;
    NanoString dtype;
};

bool resolve_cuda_mutable_dst(
    PyObject* dst_obj, MutableCudaDst& out,
    const Op* const* ignored_ops = nullptr, int n_ignored = 0);
void note_cuda_mutable_span_written(
    const MutableCudaDst& dst, const void* write_ptr, size_t write_bytes);
inline void note_cuda_mutable_dst_written(const MutableCudaDst& dst) {
    note_cuda_mutable_span_written(dst, dst.ptr, static_cast<size_t>(dst.var->size));
}
bool resolve_cuda_readable_src(
    Var* src, const NanoVector& expected_shape, int expected_dev_id,
    bool allow_float_cast, ReadyCudaSrc& out, Var** pending_root_out);

} // namespace compat_fast_detail

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace cuda_decode_ops {

template <int Tag, typename Fn>
inline bool cached_cuda_override_check(bool& queried, Fn&& check) {
    static uint64_t cached_epoch = UINT64_MAX;
    static bool cached_ok = false;
    const uint64_t cur_epoch = jittor::kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        queried = true;
        cached_ok = check();
        cached_epoch = cur_epoch;
    }
    return cached_ok;
}
inline bool relu_cuda_override_clear(bool& q) {
    return cached_cuda_override_check<0>(q, []() { return jittor::kernel_cuda_has_no_candidates("nn.relu"); });
}
inline bool clamp_cuda_override_clear(bool& q) {
    return cached_cuda_override_check<1>(q, []() { return jittor::kernel_cuda_has_no_candidates("clamp.scalar"); });
}
inline bool sigmoid_cuda_override_clear(bool& q) {
    return cached_cuda_override_check<2>(q, []() { return jittor::kernel_cuda_has_no_candidates("tensor.sigmoid"); });
}
inline bool classify_cuda_override_clear(bool& q) {
    return cached_cuda_override_check<3>(q, []() {
        return jittor::kernel_backend_sole_named_candidate(
            "misc.classify", "cuda", "jittor.ops.numerical", "_classify_code");
    });
}

PyObject* cuda_eager_bool_reduce(PyObject* x, bool is_all);
PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim);
PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps);
PyObject* cuda_eager_silu(PyObject* x);
PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val);
PyObject* cuda_eager_stack(PyObject* tensors, int dim);
PyObject* cuda_eager_rms_norm(PyObject* x, PyObject* weight, double eps, bool round_before_weight);
PyObject* cuda_eager_arange_i64(int64 start, int64 length, int64 step, PyObject* tensor_type, int dev_id);
bool try_cuda_fast_copy_cat_slice_elide(PyObject* dst_obj, PyObject* src_obj);
void cuda_fast_cast_copy_launch(const compat_fast_detail::MutableCudaDst& dst,
                                int dst_dt_id, const void* src_ptr, int src_dt_id);
bool cuda_fast_setitem_basic(PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj);
bool cuda_fast_inplace_arith(PyObject* dst_obj, PyObject* other_obj,
                             double alpha, bool alpha_is_int, int64_t alpha_i64, int op_code);
bool cuda_fast_inplace_add(PyObject* dst_obj, PyObject* src_obj, double alpha);
bool cuda_fast_inplace_mul_scalar(PyObject* dst_obj, PyObject* scale_obj);
bool cuda_fast_inplace_div_scalar(PyObject* dst_obj, PyObject* divisor_obj);
PyObject* cuda_fast_narrow(PyObject* self_obj, int64 dim, int64 start, int64 length);
PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
                           double dropout_p, bool is_causal, PyObject* scale_obj,
                           bool enable_gqa, PyObject* default_impl);
#ifndef _WIN32
PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                       PyObject* src_obj, double alpha);
PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
                                        PyObject* tensor_type, int dev_id);
#endif
void cuda_eager_scatter_launch(
    const Var* x, const Var* idx, const Var* src, Var* fresh_x,
    int dim, int ndim, bool is_add, bool x_pending_zero, int dtype_id, bool idx_is_i64);

} // namespace cuda_decode_ops
#endif // defined(IS_CUDA) && !defined(IS_COREX)

} // namespace jittor
#endif // (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
