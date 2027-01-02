// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Overflow-checked workspace byte helpers and backend capability query for
// native CUDA batched FP32 linalg. Included by linalg.cu inside namespace jittor
// after g_cusolver is declared.
#pragma once

namespace {

static inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > (SIZE_MAX / a)) return false;
    out = a * b;
    return true;
}

static inline bool checked_align256_size(size_t n, size_t& out) {
    if (n > SIZE_MAX - 255u) return false;
    out = (n + 255u) & ~size_t(255u);
    return true;
}

static inline bool checked_add_size(size_t a, size_t b, size_t& out) {
    if (a > SIZE_MAX - b) return false;
    out = a + b;
    return true;
}

static inline bool checked_buf_bytes(size_t elems, size_t elem_size, size_t& out) {
    size_t raw = 0;
    return checked_mul_size(elems, elem_size, raw) && checked_align256_size(raw, out);
}

static inline bool checked_sum_sizes(std::initializer_list<size_t> parts, size_t& total) {
    total = 0;
    for (size_t s : parts) {
        if (!checked_add_size(total, s, total)) return false;
    }
    return true;
}

} // anonymous namespace

bool cuda_fast_linalg_supported(
    int dev_id, int mode, int64_t batch, int64_t M, int64_t N, int64_t K, int arg
) {
    if (dev_id < 0 || dev_id >= 16) return false;
    if (batch <= 0 || M <= 0 || N <= 0) return false;
    if (batch > 2147483647LL || M > 2147483647LL || N > 2147483647LL) return false;
    switch (mode) {
        case 0: { // solve
            if (M != N || K <= 0 || K > 2147483647LL) return false;
            if (N <= 128 && K <= 128 && batch <= 65535) {
                size_t smem = static_cast<size_t>(N * (N + 1) + N * K) * sizeof(float);
                if (smem <= 48000) return true;
            }
            return g_cusolver.ensure_loaded();
        }
        case 1: { // inv
            if (M != N) return false;
            if (N <= 76 && batch <= 65535) {
                size_t smem = static_cast<size_t>(N * (N + 1) + N * N) * sizeof(float);
                if (smem <= 48000) return true;
            }
            return g_cusolver.ensure_loaded();
        }
        case 2:   // det
        case 3:   // slogdet
        case 4: { // cholesky
            if (M != N) return false;
            if (N <= 108 && batch <= 65535) {
                size_t smem = static_cast<size_t>(N * (N + 1)) * sizeof(float);
                if (smem <= 48000) return true;
            }
            return g_cusolver.ensure_loaded();
        }
        case 5: { // qr
            if (arg < 0 || arg > 2) return false;
            int64_t k_dim = (M < N) ? M : N;
            int64_t q_cols = (arg == 1) ? M : k_dim;
            if (M <= 76 && N <= 76 && batch <= 65535) {
                size_t smem_floats = static_cast<size_t>(
                    M * (N + 1) + k_dim + (arg == 2 ? 0 : M * (q_cols + 1)));
                if (smem_floats * sizeof(float) <= 48000) return true;
            }
            return g_cusolver.ensure_loaded();
        }
        case 6: { // svd
            if (M > INT64_MAX / N) return false;
            int64_t mat_elems = M * N;
            if (batch > INT64_MAX / mat_elems) return false;
            // Jacobi SVD may still fall back to cuSOLVER on non-convergent inputs.
            return g_cusolver.ensure_loaded();
        }
        default:
            return false;
    }
}
