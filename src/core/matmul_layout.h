// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include "core/var.h"

namespace jittor {

// Logical GEMM dimensions derived strictly from operand shapes and original
// logical transpose flags (never from physical storage orientation).
struct GemmProblem {
    bool valid = false;
    int64 rows = 0;     // N: output rows
    int64 inner = 0;    // M / K: contracted dimension
    int64 columns = 0;  // K / N: output columns
    int64 batches = 1;  // Total batch product (1 for 2D / flattened GEMM)
};

enum class MatmulBatchLayout : uint8_t {
    Single = 0,       // batches <= 1 (no inter-batch stepping needed)
    Uniform = 1,      // All non-unit batch axes collapse to one affine batch_stride >= 0
    TwoAxis = 2,      // Rank-4 with two independent non-negative batch strides
    Unsupported = 3,  // Non-uniform higher-rank batch layout
};

// Physical layout of one GEMM/BMM operand relative to its logical shape and
// logical transpose flag `trans`.
//
// Invariant:
//   * Logical shape, M/N/K/batches, and autograd formulas use original `trans`.
//   * BLAS/cuBLAS op flags use `effective_transpose = trans ^ column_major`.
//   * Leading dimension `ld` is always >= 1 for non-empty matrices and follows
//     the row-major / column-major convention expected by BLAS/cuBLAS.
struct MatmulOperandLayout {
    bool valid = false;
    bool dynamic_shape = false;
    bool column_major = false;
    bool effective_transpose = false;
    bool matrix_tight = false;  // Individual 2D matrix has no row/col padding
    bool batch_packed = false;  // Matrices are tightly packed end-to-end across batches
    int64 ld = 1;
    MatmulBatchLayout batch_layout = MatmulBatchLayout::Single;
    int64 batch_stride = 0;
    int64 outer_stride = 0;
    int64 inner_stride = 0;
};

namespace matmul_layout_detail {

inline bool has_dynamic_extent(const NanoVector& shape) noexcept {
    for (uint i = 0; i < shape.size(); ++i)
        if (shape[i] < 0) return true;
    return false;
}

inline bool checked_mul_i64(int64 a, int64 b, int64& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > INT64_MAX / b) return false;
    out = a * b;
    return true;
}

inline bool checked_product_range(
        const NanoVector& shape, uint begin, uint end, int64& out) noexcept {
    if (begin > end || end > shape.size()) return false;
    bool any_zero = false;
    for (uint i = begin; i < end; ++i) {
        if (shape[i] < 0) return false;
        if (shape[i] == 0) any_zero = true;
    }
    if (any_zero) {
        out = 0;
        return true;
    }
    int64 acc = 1;
    for (uint i = begin; i < end; ++i) {
        if (!checked_mul_i64(acc, shape[i], acc)) return false;
    }
    out = acc;
    return true;
}

inline bool checked_flatten_2d(
        const NanoVector& shape, int64& rows, int64& cols) noexcept {
    if (shape.size() < 2) return false;
    const uint last = static_cast<uint>(shape.size()) - 1;
    if (shape[last] < 0) return false;
    if (!checked_product_range(shape, 0, last, rows)) return false;
    cols = shape[last];
    return true;
}

// Flatten leading axes `0 .. rank-2` while preserving Jittor's negative-extent
// dynamic-shape encoding and checking magnitude overflow across all axes.
inline bool checked_flatten_2d_allow_dynamic(
        const NanoVector& shape, int64& rows, int64& cols) noexcept {
    if (shape.size() < 2) return false;
    const uint last = static_cast<uint>(shape.size()) - 1;
    if (shape[last] == INT64_MIN) return false;
    bool any_neg = false;
    bool any_zero = false;
    for (uint i = 0; i < last; ++i) {
        if (shape[i] == INT64_MIN) return false;
        if (shape[i] < 0) any_neg = true;
        if (shape[i] == 0) any_zero = true;
    }
    if (any_zero) {
        rows = 0;
        cols = shape[last];
        return true;
    }
    int64 mag = 1;
    for (uint i = 0; i < last; ++i) {
        const int64 ext = shape[i] < 0 ? -shape[i] : shape[i];
        if (!checked_mul_i64(mag, ext, mag)) return false;
    }
    rows = any_neg ? -mag : mag;
    cols = shape[last];
    return true;
}

// Validate that total element count and total byte size of `shape` (using
// magnitudes for negative dynamic bounds) fit in signed int64 without overflow.
inline bool checked_output_size_ok(const NanoVector& shape, size_t dsize) noexcept {
    bool any_zero = false;
    for (uint i = 0; i < shape.size(); ++i) {
        if (shape[i] == INT64_MIN) return false;
        if (shape[i] == 0) any_zero = true;
    }
    if (any_zero) return true;
    int64 total = 1;
    for (uint i = 0; i < shape.size(); ++i) {
        const int64 ext = shape[i] < 0 ? -shape[i] : shape[i];
        if (!checked_mul_i64(total, ext, total)) return false;
    }
    if (dsize > 0) {
        if (dsize > static_cast<size_t>(INT64_MAX)) return false;
        int64 bytes = 0;
        if (!checked_mul_i64(total, static_cast<int64>(dsize), bytes)) return false;
    }
    return true;
}

} // namespace matmul_layout_detail

inline GemmProblem make_gemm_problem_2d_or_flat(
        const Var* a, const Var* b, bool trans_a, bool trans_b) noexcept {
    GemmProblem p;
    if (!a || !b) return p;
    int64 a_rows = 0, a_cols = 0, b_rows = 0, b_cols = 0;
    if (!matmul_layout_detail::checked_flatten_2d(a->shape, a_rows, a_cols)
            || !matmul_layout_detail::checked_flatten_2d(b->shape, b_rows, b_cols))
        return p;
    p.rows = trans_a ? a_cols : a_rows;
    p.inner = trans_a ? a_rows : a_cols;
    p.columns = trans_b ? b_rows : b_cols;
    p.batches = 1;
    p.valid = true;
    return p;
}

inline GemmProblem make_gemm_problem_batched(
        const Var* a, const Var* b, bool trans_a, bool trans_b) noexcept {
    GemmProblem p;
    if (!a || !b || a->shape.size() < 3 || a->shape.size() != b->shape.size())
        return p;
    if (matmul_layout_detail::has_dynamic_extent(a->shape)
            || matmul_layout_detail::has_dynamic_extent(b->shape))
        return p;
    const uint rank = static_cast<uint>(a->shape.size());
    int64 batches = 1;
    if (!matmul_layout_detail::checked_product_range(a->shape, 0, rank - 2, batches))
        return p;
    const int64 a_rows = a->shape[rank - 2];
    const int64 a_cols = a->shape[rank - 1];
    const int64 b_rows = b->shape[rank - 2];
    const int64 b_cols = b->shape[rank - 1];
    p.rows = trans_a ? a_cols : a_rows;
    p.inner = trans_a ? a_rows : a_cols;
    p.columns = trans_b ? b_rows : b_cols;
    p.batches = batches;
    p.valid = true;
    return p;
}

inline MatmulOperandLayout classify_matrix_2d(
        int64 rows, int64 cols, int64 s0, int64 s1, bool trans) noexcept {
    MatmulOperandLayout out;
    if (rows < 0 || cols < 0) {
        out.dynamic_shape = true;
        return out;
    }
    if (rows == 0 || cols == 0) {
        out.valid = true;
        out.column_major = false;
        out.effective_transpose = trans;
        out.matrix_tight = true;
        out.batch_packed = true;
        out.ld = 1;
        out.batch_layout = MatmulBatchLayout::Single;
        return out;
    }
    if (s0 < 0 || s1 < 0) return out;

    const bool row_ok = (cols == 1 || s1 == 1) && (rows == 1 || s0 >= cols);
    const bool col_ok = (rows == 1 || s0 == 1) && (cols == 1 || s1 >= rows);
    // Prefer row-major whenever both interpretations hold (which only occurs
    // for R==1 or C==1, where row-major is always tight) to preserve dense
    // fast-path orientation.
    if (row_ok) {
        out.valid = true;
        out.column_major = false;
        out.effective_transpose = trans;
        out.ld = (rows == 1) ? std::max<int64>(1, cols) : s0;
        out.matrix_tight = (rows == 1 || out.ld == cols);
        out.batch_packed = out.matrix_tight;
        out.batch_layout = MatmulBatchLayout::Single;
        return out;
    }
    if (col_ok) {
        out.valid = true;
        out.column_major = true;
        out.effective_transpose = !trans;
        out.ld = (cols == 1) ? std::max<int64>(1, rows) : s1;
        out.matrix_tight = (cols == 1 || out.ld == rows);
        out.batch_packed = out.matrix_tight;
        out.batch_layout = MatmulBatchLayout::Single;
        return out;
    }
    return out;
}

// Classify a 2D or flattened rank>2 operand for 2D GEMM (`CublasMatmulOp`,
// `BlasMatmulOp`). For rank>2, leading axes `0..rank-2` must form one affine
// sequence of rows with row stride `ld >= cols` (no inter-batch gaps).
inline MatmulOperandLayout classify_matmul_2d_or_flat(const Var* v, bool trans) noexcept {
    MatmulOperandLayout out;
    if (!v || v->shape.size() < 2) return out;
    if (matmul_layout_detail::has_dynamic_extent(v->shape)) {
        out.dynamic_shape = true;
        return out;
    }
    const uint rank = static_cast<uint>(v->shape.size());
    for (uint i = 0; i < rank; ++i) {
        if (v->shape[i] == 0) {
            out.valid = true;
            out.column_major = false;
            out.effective_transpose = trans;
            out.matrix_tight = true;
            out.batch_packed = true;
            out.ld = 1;
            out.batch_layout = MatmulBatchLayout::Single;
            return out;
        }
    }
    if (rank == 2) {
        return classify_matrix_2d(
            v->shape[0], v->shape[1], v->storage_stride(0), v->storage_stride(1), trans);
    }
    const int64 cols = v->shape[rank - 1];
    if (v->is_contiguous()) {
        out.valid = true;
        out.column_major = false;
        out.effective_transpose = trans;
        out.matrix_tight = true;
        out.batch_packed = true;
        out.ld = std::max<int64>(1, cols);
        out.batch_layout = MatmulBatchLayout::Single;
        return out;
    }
    const int64 s_last = v->storage_stride(rank - 1);
    if (s_last < 0 || (cols > 1 && s_last != 1)) return out;

    int innermost_nonunit = -1;
    for (int i = static_cast<int>(rank) - 2; i >= 0; --i) {
        if (v->shape[i] > 1) {
            innermost_nonunit = i;
            break;
        }
    }
    if (innermost_nonunit < 0) {
        // Total flattened rows == 1: any leading strides are unused.
        out.valid = true;
        out.column_major = false;
        out.effective_transpose = trans;
        out.matrix_tight = true;
        out.batch_packed = true;
        out.ld = std::max<int64>(1, cols);
        out.batch_layout = MatmulBatchLayout::Single;
        return out;
    }
    const int64 ld = v->storage_stride(innermost_nonunit);
    if (ld < cols || ld < 1) return out;

    int64 expected = ld;
    for (int i = innermost_nonunit; i >= 0; --i) {
        const int64 extent = v->shape[i];
        if (extent == 1) continue;
        if (v->storage_stride(i) != expected) return out;
        if (i > 0 && !matmul_layout_detail::checked_mul_i64(expected, extent, expected))
            return out;
    }
    out.valid = true;
    out.column_major = false;
    out.effective_transpose = trans;
    out.ld = ld;
    out.matrix_tight = (ld == cols);
    out.batch_packed = out.matrix_tight;
    out.batch_layout = MatmulBatchLayout::Single;
    return out;
}

// Classify a rank >= 3 operand for batched GEMM (`CublasBatchedMatmulOp`,
// `BlasBatchedMatmulOp`).
inline MatmulOperandLayout classify_matmul_batched(const Var* v, bool trans) noexcept {
    MatmulOperandLayout out;
    if (!v || v->shape.size() < 3) return out;
    if (matmul_layout_detail::has_dynamic_extent(v->shape)) {
        out.dynamic_shape = true;
        return out;
    }
    const uint rank = static_cast<uint>(v->shape.size());
    for (uint i = 0; i < rank; ++i) {
        if (v->shape[i] == 0) {
            out.valid = true;
            out.column_major = false;
            out.effective_transpose = trans;
            out.matrix_tight = true;
            out.batch_packed = true;
            out.ld = 1;
            out.batch_layout = MatmulBatchLayout::Single;
            return out;
        }
    }
    const int64 mat_rows = v->shape[rank - 2];
    const int64 mat_cols = v->shape[rank - 1];
    out = classify_matrix_2d(
        mat_rows, mat_cols,
        v->storage_stride(rank - 2), v->storage_stride(rank - 1), trans);
    if (!out.valid) return out;

    int64 batches = 1;
    int innermost_batch = -1;
    for (int i = static_cast<int>(rank) - 3; i >= 0; --i) {
        const int64 ext = v->shape[i];
        if (ext > 1) {
            if (v->storage_stride(i) < 0) {
                out.valid = false;
                out.batch_layout = MatmulBatchLayout::Unsupported;
                return out;
            }
            if (innermost_batch < 0) innermost_batch = i;
            if (!matmul_layout_detail::checked_mul_i64(batches, ext, batches)) {
                out.valid = false;
                out.batch_layout = MatmulBatchLayout::Unsupported;
                return out;
            }
        }
    }
    if (batches <= 1) {
        out.batch_layout = MatmulBatchLayout::Single;
        out.batch_stride = 0;
        out.batch_packed = out.matrix_tight;
        return out;
    }

    // Test whether all non-unit batch axes collapse to one uniform stride.
    const int64 bs = v->storage_stride(innermost_batch);
    bool uniform = true;
    if (bs == 0) {
        for (int i = innermost_batch - 1; i >= 0; --i) {
            if (v->shape[i] > 1 && v->storage_stride(i) != 0) {
                uniform = false;
                break;
            }
        }
    } else {
        int64 expected = bs;
        for (int i = innermost_batch; i >= 0; --i) {
            const int64 ext = v->shape[i];
            if (ext == 1) continue;
            if (v->storage_stride(i) != expected) {
                uniform = false;
                break;
            }
            if (i > 0 && !matmul_layout_detail::checked_mul_i64(expected, ext, expected)) {
                uniform = false;
                break;
            }
        }
    }
    if (uniform) {
        out.batch_layout = MatmulBatchLayout::Uniform;
        out.batch_stride = bs;
        int64 mat_elems = 0;
        out.batch_packed = out.matrix_tight
            && matmul_layout_detail::checked_mul_i64(mat_rows, mat_cols, mat_elems)
            && (bs == mat_elems);
        return out;
    }

    // Two-axis non-uniform batch layout (rank == 4, e.g. sequence-major or
    // partially broadcast 4D attention `[B, H, S, D]`).
    if (rank == 4 && v->storage_stride(0) >= 0 && v->storage_stride(1) >= 0) {
        out.batch_layout = MatmulBatchLayout::TwoAxis;
        out.outer_stride = v->storage_stride(0);
        out.inner_stride = v->storage_stride(1);
        out.batch_packed = false;
        return out;
    }

    out.valid = false;
    out.batch_layout = MatmulBatchLayout::Unsupported;
    return out;
}

} // namespace jittor
