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
#include <limits>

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

bool eager_16f_autocast_clear();
void drain_h2d_inflight(bool wait_all, bool ignore_errors = false);
#ifdef IS_ACL
inline bool checked_acl_conv_transpose2d_geometry(
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t wi, int64_t wo, int64_t kh, int64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw,
    int64_t oph, int64_t opw, int64_t dh, int64_t dw,
    int64_t groups, int64_t dsize,
    int64_t& out_oc, int64_t& out_oh, int64_t& out_ow) {
    constexpr int64_t kMaxI32 = std::numeric_limits<int>::max();
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0
            || wi <= 0 || wo <= 0 || kh <= 0 || kw <= 0 || dsize <= 0)
        return false;
    if (groups <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0
            || ph < 0 || pw < 0 || oph < 0 || opw < 0)
        return false;
    if (groups > kMaxI32 || sh > kMaxI32 || sw > kMaxI32 || dh > kMaxI32 || dw > kMaxI32
            || ph > kMaxI32 || pw > kMaxI32 || oph > kMaxI32 || opw > kMaxI32)
        return false;
    if (oph >= std::max(sh, dh) || opw >= std::max(sw, dw))
        return false;
    if (C != wi || (C % groups) != 0)
        return false;
    const __int128 oc128 = static_cast<__int128>(wo) * static_cast<__int128>(groups);
    const __int128 oh128 = static_cast<__int128>(H - 1) * static_cast<__int128>(sh)
        - static_cast<__int128>(2) * static_cast<__int128>(ph)
        + static_cast<__int128>(dh) * static_cast<__int128>(kh - 1)
        + static_cast<__int128>(oph) + 1;
    const __int128 ow128 = static_cast<__int128>(W - 1) * static_cast<__int128>(sw)
        - static_cast<__int128>(2) * static_cast<__int128>(pw)
        + static_cast<__int128>(dw) * static_cast<__int128>(kw - 1)
        + static_cast<__int128>(opw) + 1;
    if (oc128 <= 0 || oh128 <= 0 || ow128 <= 0
            || oc128 > kMaxI64 || oh128 > kMaxI64 || ow128 > kMaxI64)
        return false;
    const int64_t oc = static_cast<int64_t>(oc128);
    const int64_t oh = static_cast<int64_t>(oh128);
    const int64_t ow = static_cast<int64_t>(ow128);
    const int64_t max_numel = kMaxI64 / dsize;
    if (N > max_numel) return false;
    if (oc > max_numel / N) return false;
    const int64_t n_oc = N * oc;
    if (oh > max_numel / n_oc) return false;
    const int64_t n_oc_oh = n_oc * oh;
    if (ow > max_numel / n_oc_oh) return false;
    out_oc = oc;
    out_oh = oh;
    out_ow = ow;
    return true;
}
#endif // IS_ACL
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

// Elementwise / bitwise / predicate / compare / where / gather / sigmoid / embedding CUDA eager ops
// (backends/cuda/ops/cuda_decode_elem_ops.cc)
PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0, double p1, int flags);
PyObject* cuda_eager_binary(PyObject* x, PyObject* y, int op_id);
PyObject* cuda_eager_bitwise(PyObject* x, PyObject* y, int op_id);
PyObject* cuda_eager_predicate(PyObject* x, int op_id);
PyObject* cuda_eager_compare(PyObject* x, PyObject* y, int op_id);
PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b);
PyObject* fast_torch_gather_cuda(PyObject* x_obj, PyObject* dim_obj, PyObject* idx_obj,
                                 PyObject* tensor_type, PyObject* param_type,
                                 PyObject* native_ops);
PyObject* fast_torch_sigmoid_lazy_cuda(PyObject* x_obj, PyObject* tensor_type,
                                       PyObject* param_type, PyObject* native_ops);
PyObject* cuda_eager_embedding_launch(PyObject* idx_obj, PyObject* weight_obj,
                                      NanoString wdt, NanoString idt, int dt_id,
                                      PyObject* tensor_type);

} // namespace cuda_decode_ops
#endif // defined(IS_CUDA) && !defined(IS_COREX)

#ifdef IS_ACL
bool acl_pending_complex_zero(Var* x);
EXTERN_LIB bool acl_eager_memset_zero(void* ptr, size_t size, int dev_id);
EXTERN_LIB bool acl_eager_unary(
    Var* x, int op_id, double p0, double p1, int flags, Var* out);
EXTERN_LIB bool acl_eager_complex_binary(NanoString a, NanoString b, int op_id);
EXTERN_LIB bool acl_eager_binary(Var* a, Var* b, int op_id, Var* out);
EXTERN_LIB bool acl_eager_softmax(Var* x, int dim, bool is_log, Var* out);
EXTERN_LIB bool acl_eager_where(Var* cond, Var* a, Var* b, Var* out);
EXTERN_LIB bool acl_eager_stack(const std::vector<Var*>& inputs, int dim, Var* out);
EXTERN_LIB bool acl_eager_layer_norm(Var* x, Var* weight, Var* bias, double eps, Var* out);
EXTERN_LIB bool acl_eager_rms_norm(Var* x, Var* weight, double eps, Var* out);
EXTERN_LIB bool acl_eager_scatter_inplace(
    Var* dst, int dim, Var* idx, Var* src, bool is_add, bool zero_first);
EXTERN_LIB bool acl_eager_gather(Var* x, int dim, Var* idx, Var* out);
EXTERN_LIB bool acl_eager_topk(
    Var* x, int64_t k, int dim, bool largest, bool sorted, Var* out_vals, Var* out_idxs);
EXTERN_LIB bool acl_eager_sort(
    Var* x, int dim, bool descending, bool stable, Var* out_vals, Var* out_idxs);
EXTERN_LIB bool acl_eager_group_norm(
    Var* x, Var* weight, Var* bias, int64_t num_groups, double eps, Var* out);
EXTERN_LIB bool acl_eager_arg_reduce(
    Var* x, int dim, bool keepdim, bool is_min, Var* out);
EXTERN_LIB bool acl_eager_sdpa(
    Var* q, Var* k, Var* v, double scale, bool is_causal, Var* out);
bool acl_eager_conv_transpose2d(
    Var* x, Var* w, Var* bias, Var* out,
    int sh, int sw, int ph, int pw, int oph, int opw, int dh, int dw,
    int groups, bool allow_hf32);
EXTERN_LIB bool acl_soc_supports_bfloat16();
const char* acl_soc_name();
bool acl_soc_supports_fp32_cube();
#endif // IS_ACL

} // namespace jittor
#endif // (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
