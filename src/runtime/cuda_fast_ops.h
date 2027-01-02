// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <climits>
#include <cstdint>
#include "core/common.h"
#include "runtime/cuda_fast_ops/segmented.h"
#include "runtime/cuda_fast_ops/tuple_reduce.h"

namespace jittor {

struct IndexFault;

static constexpr int kFastOpMaxDims = 8;

struct FastStridedLayout {
    int ndim;
    int64_t shape[kFastOpMaxDims];
    int64_t stride[kFastOpMaxDims];
};

inline bool fast_checked_mul_nonneg_i64(int64_t a, int64_t b, int64_t& out) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > INT64_MAX / b) return false;
    out = a * b;
    return true;
}

template <typename VarT>
inline bool build_fast_outer_layout(
    const VarT* v, int dim, FastStridedLayout& out_layout, int64_t& inner_stride
) {
    out_layout.ndim = 0;
    int ndim = static_cast<int>(v->shape.size());
    if (dim < 0 || dim >= ndim) return false;
    bool any_zero = false;
    for (int i = 0; i < ndim; ++i) {
        if (v->shape[i] < 0) return false;
        if (v->shape[i] == 0) any_zero = true;
    }
    if (any_zero) {
        inner_stride = 1;
        return true;
    }
    int64_t width = v->shape[dim];
    int64_t is = (width <= 1) ? 1 : v->storage_stride(dim);
    if (is < 0) return false;
    inner_stride = is;
    for (int i = 0; i < dim; ++i) {
        int64_t sz = v->shape[i];
        if (sz <= 1) continue;
        int64_t st = v->storage_stride(i);
        if (st < 0) return false;
        if (out_layout.ndim > 0) {
            int prev = out_layout.ndim - 1;
            int64_t expected_prev = 0;
            int64_t merged_shape = 0;
            if (fast_checked_mul_nonneg_i64(st, sz, expected_prev)
                    && out_layout.stride[prev] == expected_prev
                    && fast_checked_mul_nonneg_i64(out_layout.shape[prev], sz, merged_shape)) {
                out_layout.shape[prev] = merged_shape;
                out_layout.stride[prev] = st;
                continue;
            }
        }
        if (out_layout.ndim >= kFastOpMaxDims) return false;
        out_layout.shape[out_layout.ndim] = sz;
        out_layout.stride[out_layout.ndim] = st;
        out_layout.ndim++;
    }
    return true;
}

template <typename VarT>
inline bool fast_param_1d_layout_ok(const VarT* p, int64_t& p_stride) {
    if (!p || p->is_contiguous()) {
        p_stride = 1;
        return true;
    }
    if (p->shape.size() != 1 || p->shape[0] < 0) return false;
    if (p->shape[0] <= 1) {
        p_stride = 1;
        return true;
    }
    int64_t st = p->storage_stride(0);
    if (st < 0) return false;
    p_stride = st;
    return true;
}

enum class FastUnaryOp : int {
    Exp = 0,
    Log = 1,
    Log1p = 2,
    Log2 = 3,
    Exp2 = 4,
    Expm1 = 5,
    Sqrt = 6,
    Rsqrt = 7,
    Reciprocal = 8,
    Abs = 9,
    Neg = 10,
    Sin = 11,
    Cos = 12,
    Tan = 13,
    Tanh = 14,
    Sigmoid = 15,
    Relu = 16,
    Erf = 17,
    Floor = 18,
    Ceil = 19,
    Round = 20,
    Trunc = 21,
    Sign = 22,
    Deg2Rad = 23,
    Rad2Deg = 24,
    Lgamma = 25,
    Digamma = 26,
    Clamp = 27,        // p0=min (or -inf if has_min==0), p1=max (or +inf)
    Hardswish = 28,
    Hardsigmoid = 29,
    Hardtanh = 30,     // p0=min_val, p1=max_val
    Elu = 31,          // p0=alpha
    Celu = 32,         // p0=alpha
    Selu = 33,
    Softplus = 34,     // p0=beta, p1=threshold
    Mish = 35,
    Logsigmoid = 36,
    Gelu = 37,
    Silu = 38,
    LeakyRelu = 39,    // p0=negative_slope
    GeluTanh = 40,
    Asin = 41,
    Acos = 42,
    Atan = 43,
    Sinh = 44,
    Cosh = 45,
    Asinh = 46,
    Acosh = 47,
    Atanh = 48,
    Erfinv = 49,
    Tanhshrink = 50,
    Square = 51,
    Softsign = 52,
    Trigamma = 53,
};

enum class FastBinaryOp : int {
    Pow = 0,
    Atan2 = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    Maximum = 6,
    Minimum = 7,
    Hypot = 8,
    LogAddExp = 9,
    FloorDiv = 10,
    Fmod = 11,
    Remainder = 12,
    GeluTanhBackward = 13,
};

enum class FastInplaceOp : int {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
};

#if defined(IS_CUDA) && !defined(IS_COREX)

EXTERN_LIB bool cuda_fast_row_product_f32(
    const float* input, const float* weight, float* output,
    int64_t inner, int64_t columns, int64_t batches = 1);

EXTERN_LIB bool cuda_fast_row_product_f32_supports(
    const float* input, const float* weight, int64_t inner, int64_t columns);

EXTERN_LIB void cuda_fast_cat_pair(
    const void* left, const void* right, void* output, int bytes,
    unsigned left_width, unsigned right_width, unsigned count);

EXTERN_LIB void cuda_fast_layer_norm_f32(
    const float* input, const float* weight, const float* bias, float* output,
    int64_t rows, int width, double eps);

EXTERN_LIB void cuda_fast_unary_f32(
    FastUnaryOp op, const float* x, float* y, int64_t n,
    float p0, float p1, int flags);

EXTERN_LIB void cuda_fast_binary_f32(
    FastBinaryOp op, const float* x, const float* y, float* z, int64_t n);

EXTERN_LIB void cuda_fast_cast_copy(
    void* dst, int dst_dtype_id, const void* src, int src_dtype_id, int64_t n);

EXTERN_LIB void cuda_fast_inplace_add_f32(
    float* dst, const void* src, int src_dtype_id, float alpha, int64_t n);

EXTERN_LIB void cuda_fast_inplace_add_same16(
    void* dst, const void* src, int dtype_id, float alpha, int64_t n);

EXTERN_LIB void cuda_fast_inplace_mul_scalar(
    void* dst, int dtype_id, float scale, int64_t n);

EXTERN_LIB void cuda_fast_inplace_mul_scalar_ptr(
    void* dst, int dtype_id, const float* scale_ptr, int64_t n);

EXTERN_LIB void cuda_fast_inplace_mul_scalar_ptr_f64(
    void* dst, int dtype_id, const double* scale_ptr, int64_t n);

EXTERN_LIB void cuda_fast_inplace_div_scalar(
    void* dst, int dtype_id, float divisor, int64_t n);

EXTERN_LIB void cuda_fast_var_std_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width,
    float correction, int take_sqrt);

EXTERN_LIB void cuda_fast_sum_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width);

EXTERN_LIB void cuda_fast_var_std_welford_f32(
    const float* x, float* out, int64_t rows, int64_t width,
    double correction, int take_sqrt);

// dtype_id: 0=float32, 1=float16, 2=bfloat16
EXTERN_LIB void cuda_fast_var_std_welford_typed(
    const void* x, void* out, int64_t rows, int64_t width,
    double correction, int take_sqrt, int dtype_id);

// op_code: 0=add, 1=sub(x-s), 2=rsub(s-x), 3=mul, 4=div(x/s), 5=rdiv(s/x), 6=s*(1/x).
EXTERN_LIB void cuda_fast_binary_scalar_f32(
    int op_code, const float* x, float scalar, float* out, int64_t n);

EXTERN_LIB void cuda_fast_prod_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width);

EXTERN_LIB void cuda_fast_arg_reduce_lastdim_f32(
    const float* x, float* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min);

EXTERN_LIB void cuda_fast_scan_f32(
    const float* x, float* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod);

EXTERN_LIB void cuda_fast_cross_entropy_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, IndexFault* fault);

EXTERN_LIB void cuda_fast_nll_loss_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, IndexFault* fault);

EXTERN_LIB void cuda_fast_bce_with_logits_f32(
    const float* x, const float* target, float* out, float* part_buf,
    int64_t n, int n_blocks, int red_mode);

EXTERN_LIB void cuda_fast_adaptive_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW);

EXTERN_LIB void cuda_fast_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad);

EXTERN_LIB void cuda_fast_avg_pool3d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad);

EXTERN_LIB void cuda_fast_grid_sample_2d_f32(
    const float* x, const float* grid, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners);

EXTERN_LIB void cuda_fast_resize_bilinear_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align_corners, int tf_mode);

EXTERN_LIB void cuda_fast_affine_grid_4d_f32(
    const float* theta, float* out,
    int64_t N, int64_t H, int64_t W, int align_corners);

EXTERN_LIB void cuda_fast_triu_tril_f32(
    const float* x, float* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower);

EXTERN_LIB void cuda_fast_trace_f32(
    const float* x, float* out, int64_t size, int64_t stride);

EXTERN_LIB void cuda_fast_gemv_16f(
    const void* a, const void* b, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream);

EXTERN_LIB void cuda_fast_gemv_16f_bias(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream);

EXTERN_LIB void cuda_fast_gemv_f32(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K, void* stream);

EXTERN_LIB void cuda_fast_sdpa_decode(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int dtype_id, int mask_dtype_id, float scale);

EXTERN_LIB void cuda_fast_cat2_contig(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t a_bytes, int64_t b_bytes,
    int neg_a_elem_bytes);

EXTERN_LIB void cuda_fast_cat2_strided4d(
    const void* a, const void* b, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sa0, int64_t sa1, int64_t sa2, int64_t sa3,
    int64_t sb0, int64_t sb1, int64_t sb2, int64_t sb3,
    int elem_bytes, int neg_a);

EXTERN_LIB void cuda_fast_cat2_const(
    const void* x, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t fill_len, int fill_first,
    int64_t sx0, int64_t sx1, int64_t sx2, int64_t sx3,
    int elem_bytes, uint64_t fill_bits);

EXTERN_LIB void cuda_fast_cat_n_contig(
    const void* const* ptrs, const int64_t* dim_bytes, int n,
    void* out, int64_t outer, const int64_t* src_row_strides = nullptr);

EXTERN_LIB void cuda_fast_gather_rows(
    const void* src, const void* indices, void* dst,
    int64_t num_in_rows, int64_t num_idx, int64_t row_bytes,
    int idx_is_i64, IndexFault* fault);

EXTERN_LIB void cuda_fast_layer_norm(
    const void* x, const void* weight, const void* bias, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id);

EXTERN_LIB void cuda_fast_layer_norm_strided(
    const void* x, const void* weight, const void* bias, void* y,
    FastStridedLayout outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride, int64_t b_stride,
    float eps, int dtype_id);

EXTERN_LIB void cuda_fast_rms_norm(
    const void* x, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight = 1);

EXTERN_LIB void cuda_fast_rms_norm_strided(
    const void* x, const void* weight, void* y,
    FastStridedLayout outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride,
    float eps, int dtype_id,
    int round_before_weight = 1);

EXTERN_LIB void cuda_fast_add_rms_norm(
    const void* a, const void* b, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight = 1);

EXTERN_LIB void cuda_fast_silu(
    const void* x, void* y, int64_t n, int dtype_id);

EXTERN_LIB void cuda_fast_cumminmax_f32(
    const float* x, float* vals, int64_t* idxs,
    int64_t outer, int64_t dim_size, int64_t inner, int is_min);

EXTERN_LIB void cuda_fast_histc_f32(
    const float* x, float* out,
    int64_t n, int64_t bins, float min_val, float max_val);

EXTERN_LIB void cuda_fast_cross_f32(
    const float* a, const float* b, float* out,
    int64_t outer, int64_t inner);

EXTERN_LIB void cuda_fast_dot_f32(
    const float* a, const float* b, float* out, float* part_buf,
    int64_t n, int n_blocks);

EXTERN_LIB void cuda_fast_dot_16f(
    const void* a, const void* b, void* out, float* part_buf,
    int64_t n, int n_blocks, int is_bf16);

EXTERN_LIB void cuda_fast_where(
    const uint8_t* cond, const void* a, const void* b, void* out,
    int64_t n, int elem_bytes);

EXTERN_LIB void cuda_fast_arange_i64(
    int64_t* out, int64_t start, int64_t step, int64_t n);

// dtype_id: 0=f32, 1=f16, 2=bf16, 3=i32, 4=i64, 5=bool
EXTERN_LIB void cuda_fast_slice_fill(
    void* dst, const int64_t* dst_strides, const int64_t* starts,
    const int64_t* lens, const int64_t* steps, int rank,
    double fill_val, int dtype_id);

// Write contiguous `src` into a positive-step strided slice of `dst` (rank <= 8,
// elem_bytes in {1, 2, 4, 8}) on the active CUDA compute stream.
EXTERN_LIB void cuda_fast_slice_write_nd(
    void* dst, const void* src,
    const int64_t* dst_strides, const int64_t* starts,
    const int64_t* lens, const int64_t* steps,
    int rank, int elem_bytes);

// Materialize a non-negative-stride view (including stride-0 expanded dims,
// rank <= 8, elem_bytes in {1, 2, 4, 8}) into dense `dst` on the active stream.
EXTERN_LIB void cuda_fast_strided_to_dense(
    void* dst, const void* src,
    const int64_t* shape, const int64_t* src_strides,
    int rank, int elem_bytes);

// Fused SwiGLU: out[i] = silu(x[i]) * y[i] with FP32 opmath (dtype_id: 0=f32, 1=f16, 2=bf16)
EXTERN_LIB void cuda_fast_silu_mul(
    const void* x, const void* y, void* out, int64_t n, int dtype_id, int round_silu = 0);

// Precompiled FP32 tiny-dim matmul/bmm fast paths (avoids cuBLAS launch/tile overhead on K<=4 / N<=4 / 3x3)
EXTERN_LIB void cuda_fast_tiny_matmul_f32(
    const float* a, const float* b, float* c,
    int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream);

EXTERN_LIB void cuda_fast_tiny_bmm_f32(
    const float* a, const float* b, float* c,
    int64_t batch, int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream);

// Compare: op 0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge; dtype_id: 0=f32,1=f16,2=bf16,3=i32,4=i64,5=bool
EXTERN_LIB void cuda_fast_compare(
    const void* a, const void* b, uint8_t* out, int64_t n, int op, int dtype_id);

EXTERN_LIB void cuda_fast_compare_scalar(
    const void* x, double scalar, uint8_t* out, int64_t n, int op, int dtype_id);

// Multi-dtype (FP16 / BF16 / Int / Bool) elementwise & reduction/scan kernels
EXTERN_LIB void cuda_fast_unary_16f(
    FastUnaryOp op, const void* x, void* y, int64_t n,
    float p0, float p1, int flags, int is_bf16);

EXTERN_LIB void cuda_fast_binary_16f(
    FastBinaryOp op, const void* x, const void* y, void* z,
    int64_t n, int is_bf16);

// Bitwise & Logical:
// op: 0=bit_and, 1=bit_or, 2=bit_xor, 3=lshift, 4=rshift, 5=bit_not,
//     6=log_and, 7=log_or, 8=log_xor, 9=log_not
// dtype_id: 0=f32, 1=f16, 2=bf16, 3=i32, 4=i64, 5=bool
EXTERN_LIB void cuda_fast_bitwise(
    const void* a, const void* b, void* out, int64_t n, int op, int dtype_id);

// Predicate: op 0=isnan, 1=isinf, 2=isfinite; dtype_id: 0=f32, 1=f16, 2=bf16
EXTERN_LIB void cuda_fast_predicate(
    const void* x, uint8_t* out, int64_t n, int op, int dtype_id);

EXTERN_LIB void cuda_fast_glu(
    const void* x, void* out, int64_t outer, int64_t half, int64_t inner, int dtype_id);

EXTERN_LIB void cuda_fast_prelu(
    const void* x, const void* w, void* out,
    int64_t n, int64_t C, int64_t inner, int per_channel, int dtype_id);

// Last-dim reductions:
// op: 0=sum, 1=mean, 2=amax, 3=amin, 4=logsumexp, 5=any, 6=all, 7=count_nonzero
// dtype_id: 0=f32, 1=f16, 2=bf16, 3=i32, 4=i64, 5=bool
EXTERN_LIB void cuda_fast_reduce_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, int op, int dtype_id, int out_i64);
EXTERN_LIB size_t cuda_fast_reduce_full_scratch_bytes(int64_t n);
EXTERN_LIB void cuda_fast_reduce_full_fp(
    const void* x, void* out, void* scratch,
    int64_t n, int op, int dtype_id, int out_f32);

// Full-tensor boolean all/any reduction (optionally fusing isnan/isinf/isfinite).
// mode: 0=bool(uint8), 1=isnan, 2=isinf, 3=isfinite; dtype_id: 0=f32, 1=f16, 2=bf16 (when mode>0).
EXTERN_LIB void cuda_fast_bool_reduce_all_any(
    const void* x, uint8_t* out_bool, int32_t* scratch, int64_t n,
    int mode, int dtype_id, int is_all);

// Non-last-dim contiguous block reduction: op 0=sum, 1=mean, 2=amax, 3=amin; dtype_id 0=f32,1=f16,2=bf16
EXTERN_LIB void cuda_fast_reduce_strided(
    const void* x, void* out, int64_t outer, int64_t dim_size, int64_t inner,
    int op, int dtype_id);

EXTERN_LIB void cuda_fast_var_std_lastdim_16f(
    const void* x, void* out, int64_t rows, int64_t width,
    float correction, int take_sqrt, int is_bf16);

EXTERN_LIB void cuda_fast_prod_lastdim_16f(
    const void* x, void* out, int64_t rows, int64_t width, int is_bf16);

EXTERN_LIB void cuda_fast_prod_lastdim_int(
    const void* x, void* out, int64_t rows, int64_t width, int is_i64);

EXTERN_LIB void cuda_fast_arg_reduce_lastdim_16f(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min, int is_bf16);

EXTERN_LIB void cuda_fast_arg_reduce_lastdim_int(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min, int is_i64);

EXTERN_LIB void cuda_fast_scan_16f(
    const void* x, void* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod, int is_bf16);

// Zero-safe O(D) exact cumprod backward (FP32/FP16/BF16, FP32 opmath).
// `pref_buf` has `outer * dim_size * inner` floats (or nullptr for f32).
EXTERN_LIB void cuda_fast_cumprod_bwd(
    const void* x, const void* dy, void* dx, float* pref_buf,
    int64_t outer, int64_t dim_size, int64_t inner, int dtype_id);

EXTERN_LIB void cuda_fast_cumminmax_16f(
    const void* x, void* vals, int64_t* idxs,
    int64_t outer, int64_t dim_size, int64_t inner, int is_min, int is_bf16);

EXTERN_LIB void cuda_fast_norm_p2_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, int dtype_id);

EXTERN_LIB void cuda_fast_normalize_p2_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, float eps, int dtype_id);

EXTERN_LIB void cuda_fast_cosine_similarity(
    const void* x1, const void* x2, void* out,
    int64_t outer, int64_t dim_sz, int64_t inner, float eps, int dtype_id);

EXTERN_LIB void cuda_fast_count_nonzero(
    const void* x, int64_t* out, int64_t n, int dtype_id);

EXTERN_LIB void cuda_fast_count_nonzero_dim(
    const void* x, int64_t* out,
    int64_t outer, int64_t dim_sz, int64_t inner, int dtype_id);

// Last-dim softmax & log_softmax forward and backward (dtype_id: 0=f32, 1=f16, 2=bf16)
EXTERN_LIB void cuda_fast_softmax(
    const void* x, void* y, int64_t rows, int64_t width, int is_log, int dtype_id);

EXTERN_LIB void cuda_fast_softmax_bwd(
    const void* y, const void* dy, void* dx,
    int64_t rows, int64_t width, int is_log, int dtype_id);

EXTERN_LIB void cuda_fast_softmax_strided(
    const void* x, void* y,
    const FastStridedLayout& outer_layout, int64_t rows, int64_t width,
    int64_t inner_stride, int is_log, int dtype_id);

EXTERN_LIB void cuda_fast_softmax_bwd_strided(
    const void* y, const void* dy, void* dx,
    int outer_ndim, const int64_t* outer_shape,
    const int64_t* y_outer_strides, int64_t y_inner_stride,
    const int64_t* dy_outer_strides, int64_t dy_inner_stride,
    int64_t rows, int64_t width, int is_log, int dtype_id);

// Pointwise losses:
// loss_kind: 0=smooth_l1(beta), 1=huber(delta), 2=bce, 3=mse, 4=l1,
//            5=kl_div(log_target=0), 6=kl_div(log_target=1), 7=bce_with_logits
// red_mode: 0=none, 1=sum, 2=mean, 3=batchmean
EXTERN_LIB void cuda_fast_pointwise_loss(
    const void* x, const void* target, void* out, float* part_buf,
    int64_t n, int n_blocks, int loss_kind, float param, int red_mode,
    int dtype_id, int64_t batch_div = 1);

EXTERN_LIB void cuda_fast_cross_entropy_t(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, int dtype_id, IndexFault* fault);

EXTERN_LIB void cuda_fast_nll_loss_t(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, int dtype_id, IndexFault* fault);

// Register optional library path for lazy dlopen (kind: 0=cublas, 1=cudnn, 2=cusolver)
EXTERN_LIB void cuda_fast_set_lib_path(int kind, const char* path);

// Native CUDA batched FP32 linalg (shared-memory fast path + lazy cuSOLVER fallback,
// zero CuPy dependency). Return 1 on success, -1 on singular/non-SPD, 0 if unsupported.
EXTERN_LIB int cuda_fast_solve_batched_f32(
    int dev_id, const float* A, const float* B, float* X,
    int64_t batch, int64_t N, int64_t K);

EXTERN_LIB int cuda_fast_inv_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N);

EXTERN_LIB int cuda_fast_det_slogdet_batched_f32(
    int dev_id, const float* A, float* out_det, float* out_sign, float* out_logabs,
    int64_t batch, int64_t N);

EXTERN_LIB int cuda_fast_cholesky_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N);

// mode_id: 0 = reduced, 1 = complete, 2 = r-only (Q may be nullptr)
EXTERN_LIB int cuda_fast_qr_batched_f32(
    int dev_id, const float* A, float* Q, float* R,
    int64_t batch, int64_t M, int64_t N, int mode_id);

// Reduced SVD: U[batch, M, K], S[batch, K], Vh[batch, K, N] with K = min(M, N)
EXTERN_LIB int cuda_fast_svd_batched_f32(
    int dev_id, const float* A, float* U, float* S, float* Vh,
    int64_t batch, int64_t M, int64_t N);

// Async device-to-device memcpy on cudaStreamPerThread
EXTERN_LIB void cuda_fast_memcpy_d2d(void* dst, const void* src, size_t bytes);

// ---- Stage C: Ordering/CUB, Indexing/Embedding/Shape, Vision/Pool/Pad (fwd + bwd) ----

// mode: 0=topk, 1=kthvalue, 2=median, 3=sort, 4=argsort (width <= 8192, dtype_id: 0=f32,1=f16,2=bf16)
EXTERN_LIB void cuda_fast_topk_select_lastdim(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int64_t k, int largest, int mode, int dtype_id);

EXTERN_LIB int64_t cuda_fast_unique_1d(
    int dev_id, const void* x, void* out_buf, int64_t n, int dtype_id);

EXTERN_LIB int64_t cuda_fast_nonzero(
    int dev_id, const void* x, int64_t* out_coords,
    int ndim, const int64_t* shape, int64_t n, int dtype_id);

EXTERN_LIB int64_t cuda_fast_masked_select_flat(
    int dev_id, const void* x, const uint8_t* mask, void* out_buf,
    int64_t n, int elem_bytes);

EXTERN_LIB int64_t cuda_fast_masked_select_flat(
    int dev_id, const void* x, const uint8_t* mask, void* out_buf,
    int64_t n, int elem_bytes, int64_t row_bcast_len);

EXTERN_LIB void cuda_fast_searchsorted(
    const void* sorted, const void* values, void* out,
    int64_t batches, int64_t sorted_len, int64_t vals_per_batch, int64_t batch_stride,
    int right, int out_i32, int dtype_id);

EXTERN_LIB void cuda_fast_embedding(
    void* weight, const void* indices, void* out, uint8_t* used_buf,
    int64_t V, int64_t D, int64_t n_idx, int idx_is_i64,
    int has_max_norm, float max_norm, float norm_type, int dtype_id, IndexFault* fault);

EXTERN_LIB void cuda_fast_gather(
    const void* x, const void* idx, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int elem_bytes, int dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_scatter(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, int dtype_id, int dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_scatter(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, int dtype_id, int dim, IndexFault* fault,
    bool strict_bounds);

EXTERN_LIB void cuda_fast_scatter_scalar(
    const void* x, const void* idx, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, double scalar_val, int dtype_id,
    int dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_index_add(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, double alpha, int dtype_id, int dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_index_select(
    const void* x, const void* idx, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, int elem_bytes, int dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_take(
    const void* x, const void* idx, void* out,
    int64_t x_num, int64_t idx_num, int idx_is_i64, int elem_bytes,
    IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_gather_strided(
    const void* x, const void* idx, void* out,
    int ndim, int dim, const int64_t* out_shape,
    const int64_t* x_strides, const int64_t* idx_strides,
    int64_t x_dim, int idx_is_i64, int elem_bytes,
    int orig_dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_index_select_strided(
    const void* x, const void* idx, void* out,
    int ndim, int dim, const int64_t* out_shape,
    const int64_t* x_strides, int64_t idx_stride,
    int64_t x_dim, int idx_is_i64, int elem_bytes,
    int orig_dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_take_strided(
    const void* x, const void* idx, void* out,
    const FastStridedLayout& x_layout, int x_is_contig, int64_t x_num,
    const FastStridedLayout& idx_layout, int idx_is_contig, int64_t idx_num,
    int idx_is_i64, int elem_bytes, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_scatter_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    const int64_t* idx_strides, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, int is_add, int dtype_id,
    int orig_dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_scatter_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    const int64_t* idx_strides, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, int is_add, int dtype_id,
    int orig_dim, IndexFault* fault, float* fp32_acc);

EXTERN_LIB void cuda_fast_scatter_scalar_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* idx_shape, const int64_t* out_strides,
    const int64_t* idx_strides,
    int64_t x_dim, int idx_is_i64, int is_add, double scalar_val, int dtype_id,
    int orig_dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_index_add_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    int64_t idx_stride, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, double alpha, int dtype_id,
    int orig_dim = 0, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_masked_fill(
    const void* x, const uint8_t* mask, void* out,
    int64_t n, double fill_val, int dtype_id);

EXTERN_LIB void cuda_fast_flip_1d(
    const void* x, void* out,
    int64_t outer, int64_t dim_size, int64_t inner, int elem_bytes);

EXTERN_LIB void cuda_fast_roll_1d(
    const void* x, void* out,
    int64_t outer, int64_t dim_size, int64_t inner, int64_t shift, int elem_bytes);

EXTERN_LIB void cuda_fast_triu_tril_16f(
    const void* x, void* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower);

EXTERN_LIB void cuda_fast_trace_t(
    const void* x, void* out, int64_t size, int64_t stride, int dtype_id);

EXTERN_LIB void cuda_fast_diag_1d_to_2d(
    const void* v, void* out, int64_t n, int64_t diag, int elem_bytes);

EXTERN_LIB void cuda_fast_diagonal_last2(
    const void* x, void* out,
    int64_t batch, int64_t rows, int64_t cols, int64_t offset, int64_t diag_len, int elem_bytes);

EXTERN_LIB void cuda_fast_repeat_nd(
    const void* src, void* dst, int ndim,
    const int64_t* in_shape, const int64_t* out_shape, int64_t total, int elem_bytes);

EXTERN_LIB void cuda_fast_outer(
    const void* a, const void* b, void* out, int64_t m, int64_t n, int dtype_id);

EXTERN_LIB void cuda_fast_kron_2d(
    const void* a, const void* b, void* out,
    int64_t ah, int64_t aw, int64_t bh, int64_t bw, int dtype_id);

EXTERN_LIB void cuda_fast_mv(
    const void* mat, const void* vec, void* out,
    int64_t M, int64_t K, int dtype_id);

EXTERN_LIB void cuda_fast_cross_16f(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t inner, int is_bf16);

EXTERN_LIB void cuda_fast_affine_grid_4d_16f(
    const void* theta, void* out,
    int64_t N, int64_t H, int64_t W, int align_corners, int is_bf16);

EXTERN_LIB void cuda_fast_adaptive_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int is_bf16);

EXTERN_LIB void cuda_fast_adaptive_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int dtype_id);

EXTERN_LIB void cuda_fast_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int is_bf16);

EXTERN_LIB void cuda_fast_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int dtype_id);

EXTERN_LIB void cuda_fast_avg_pool3d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad, int is_bf16);

EXTERN_LIB void cuda_fast_avg_pool3d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad, int dtype_id);

EXTERN_LIB void cuda_fast_max_pool2d_t(
    const void* x, void* y, int64_t* idx_out,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int dtype_id);

EXTERN_LIB void cuda_fast_max_pool3d_t(
    const void* x, void* y, int64_t* idx_out,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int dtype_id);

EXTERN_LIB void cuda_fast_max_pool_bwd(
    const void* dy, const int64_t* idx, void* dx,
    int64_t NC, int64_t in_spatial, int64_t out_spatial, int dtype_id);

EXTERN_LIB void cuda_fast_grid_sample_2d_t(
    const void* x, const void* grid, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners, int dtype_id);

EXTERN_LIB void cuda_fast_grid_sample_2d_bwd(
    const void* x, const void* grid, const void* dy,
    void* dx, void* dgrid,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners, int dtype_id);

EXTERN_LIB void cuda_fast_resize_2d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id);

EXTERN_LIB void cuda_fast_resize_2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id);

EXTERN_LIB void cuda_fast_pad_4d(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb,
    int mode, double fill_val, int dtype_id);

EXTERN_LIB void cuda_fast_pad_4d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb,
    int mode, int dtype_id);

// ---- P1: Fused online cross_entropy (fwd + bwd), multi-tensor L2 norm & clip-scale,
//      and direct stream-ordered inplace scalar/tensor arithmetic ----

// Fused online cross_entropy forward:
// saved_buf: nullptr (inference) or [3*N + 1] float32 buffer storing
//   [row_max(N), row_logsum(N), row_weight(N), total_weight(1)].
// temp_losses / temp_weights: nullptr when red_mode == 0; else [N] float32 scratch
//   (temp_weights may alias saved_buf + 2*N when saved_buf != nullptr).
EXTERN_LIB void cuda_fast_cross_entropy_fused_fwd(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out,
    float* saved_buf, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, int dtype_id, int out_f32, IndexFault* fault);

// Fused 1-pass cross_entropy backward reading x + [3*N + 1] saved_buf directly
// (zero (N, C) log_softmax or d_log_p intermediate buffers).
EXTERN_LIB void cuda_fast_cross_entropy_fused_bwd(
    const void* x, const void* target, int target_is_i64,
    const float* saved_buf, const void* dout, int dout_dtype_id,
    void* dx, int64_t N, int64_t C, int red_mode, int dtype_id);

// Multi-tensor norm across contiguous CUDA tensors. The default is L2.
// take_sqrt only applies to L2 (shard reduction needs the sum of squares).
// (dtype_ids per tensor: 0=f32, 1=f16, 2=bf16, 3=f64).
// scratch_partials: at least (((count + 63) / 64) * 512) doubles (or floats if !out_is_f64).
EXTERN_LIB void cuda_fast_multi_tensor_norm(
    const void* const* ptrs, const int64_t* numels, const uint8_t* dtype_ids, int count,
    void* out, void* scratch_partials, int out_is_f64, int take_sqrt, double order);

// Multi-tensor in-place clip-scale: scales every tensor in-place by
// clip_coef = min(max_norm / (total_norm + eps), 1.0) with GPU early-exit when coef >= 1.
// norm_dtype_id: 0=f32, 1=f16, 2=bf16, 3=f64.
EXTERN_LIB void cuda_fast_multi_tensor_clip_scale(
    void* const* ptrs, const int64_t* numels, const uint8_t* dtype_ids, int count,
    const void* total_norm_ptr, int norm_dtype_id, double max_norm, double eps);

// Direct stream-ordered in-place scalar & tensor arithmetic
// (dtype_id: 0=f32, 1=f16, 2=bf16, 3=i32, 4=i64).
EXTERN_LIB void cuda_fast_inplace_scalar(
    FastInplaceOp op, void* dst, double val, int64_t val_i64, int64_t n, int dtype_id);

EXTERN_LIB void cuda_fast_inplace_tensor(
    FastInplaceOp op, void* dst, const void* src, double alpha, int64_t alpha_i64,
    int64_t n, int dtype_id);

// Direct precompiled multi-tensor in-place CUDA AdamW update
// (dtype_id: 0=f32, 1=f16, 2=bf16; step_val >= 1.0).
EXTERN_LIB void cuda_fast_fused_adamw(
    void* const* params, void* const* moments, void* const* variances,
    const void* const* grads, const int64_t* numels, int count,
    int dtype_id, double step_val, double lr, double beta1, double beta2,
    double weight_decay, double eps, bool torch_foreach, bool scalar_recip=false);

// Internal test hooks:
// - simulate `cudaEventRecord` failure in `FastOpsScratch`
// - count vectorized `uint4` launches in `cuda_fast_slice_write_nd`
EXTERN_LIB void cuda_fast_ops_test_set_fail_scratch_event_record(int fail_mode);
EXTERN_LIB int cuda_fast_ops_test_scratch_fallback_count();
EXTERN_LIB int cuda_fast_ops_test_scratch_wait_event_count();
EXTERN_LIB uint64_t cuda_fast_ops_test_slice_write_vec16_count();


#include "runtime/cuda_fast_ops/elementwise.h"
#include "runtime/cuda_fast_ops/nn.h"
#include "runtime/cuda_fast_ops/optim.h"
#include "runtime/cuda_fast_ops/reduce_scan.h"
#include "runtime/cuda_fast_ops/sorting.h"
#include "runtime/cuda_fast_ops/indexing.h"
#include "runtime/cuda_fast_ops/vision.h"
#include "runtime/cuda_fast_ops/linalg.h"

#endif

} // namespace jittor
