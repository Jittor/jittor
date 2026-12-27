// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// Indexing and shape precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

// Exact scratch workspace layout required by cuda_fast_embedding(..., has_max_norm=1).
// Layout: [0..255] u32 count, [256..256+align256(bitset)] bitset, [row_list_offset..total_bytes] unique row IDs.
// Rejects min(V, n_idx) > INT32_MAX so uint32_t unique counter and warp grid-stride loops cannot wrap.
struct EmbeddingRenormLayout {
    size_t bitset_bytes = 0;
    size_t row_list_offset = 0;
    size_t total_bytes = 0;
};

static inline bool cuda_fast_embedding_renorm_layout(
    int64_t V, int64_t n_idx, EmbeddingRenormLayout& out
) {
    out = EmbeddingRenormLayout{};
    if (V <= 0 || n_idx <= 0) return true;
    const int64_t max_u_i64 = (V < n_idx) ? V : n_idx;
    if (max_u_i64 > 0x7fffffffLL) return false;
    const uint64_t uv = static_cast<uint64_t>(V);
    const uint64_t bitset_words = (uv / 32u) + ((uv % 32u) ? 1u : 0u);
    const uint64_t max_sz = static_cast<uint64_t>(~static_cast<size_t>(0));
    if (bitset_words > max_sz / sizeof(uint32_t)) return false;
    const uint64_t bitset_bytes = bitset_words * sizeof(uint32_t);
    if (bitset_bytes > max_sz - 255u) return false;
    const uint64_t aligned_bitset = (bitset_bytes + 255u) & ~uint64_t(255u);
    if (aligned_bitset > max_sz - 256u) return false;
    const uint64_t header = 256u + aligned_bitset;
    const uint64_t max_u = static_cast<uint64_t>(max_u_i64);
    const uint64_t row_elem = (V <= 0x7fffffffLL) ? sizeof(uint32_t) : sizeof(int64_t);
    if (max_u > (max_sz - header) / row_elem) return false;
    out.bitset_bytes = static_cast<size_t>(bitset_bytes);
    out.row_list_offset = static_cast<size_t>(header);
    out.total_bytes = static_cast<size_t>(header + max_u * row_elem);
    return true;
}
EXTERN_LIB void cuda_fast_triu_tril_u32(
    const void* x, void* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower);

EXTERN_LIB void cuda_fast_gather_fancy2d(
    const void* x, const void* idx0, const void* idx1, void* out,
    int64_t d0, int64_t d1, int64_t n_idx, int64_t inner,
    int idx0_is_i64, int idx1_is_i64, int elem_bytes, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_flatten_fancy2d_idx(
    const void* idx0, const void* idx1, int64_t* out_flat,
    int64_t dim0, int64_t dim1, int64_t n_idx,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
);
