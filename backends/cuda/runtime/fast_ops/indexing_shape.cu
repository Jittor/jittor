// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA kernels for embedding, indexing (gather/scatter/index_add/
// index_select/take/masked_fill), shape/structure (flip/roll/triu_tril_16f/
// trace/diag/diagonal/repeat_nd), and pairwise linalg (outer/kron/mv/cross_16f).
// Compiled without <cub> or <thrust> for fast parallel nvcc builds.

#include "common.cuh"

namespace jittor {
using namespace fast_ops_detail;

namespace {

static inline uint16_t host_f32_to_fp16_bits_idx(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline uint16_t host_f32_to_bf16_bits_idx(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

template <int DTYPE>
__device__ __forceinline__ void atomic_add_elem(void* base, int64_t idx, float delta) {
    if constexpr (DTYPE == 0) {
        atomicAdd(static_cast<float*>(base) + idx, delta);
    } else if constexpr (DTYPE == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        atomicAdd(static_cast<__half*>(base) + idx, __float2half(delta));
#else
        uintptr_t addr = reinterpret_cast<uintptr_t>(static_cast<uint16_t*>(base) + idx);
        unsigned int* aligned = reinterpret_cast<unsigned int*>(addr & ~uintptr_t(3));
        unsigned int shift = static_cast<unsigned int>((addr & 2u) << 3);
        unsigned int old = *aligned, assumed;
        do {
            assumed = old;
            uint16_t hbits = static_cast<uint16_t>((assumed >> shift) & 0xffffu);
            float val = fp16_bits_to_f32(hbits) + delta;
            uint16_t nbits = f32_to_fp16_bits(val);
            unsigned int next = (assumed & ~(0xffffu << shift)) | (static_cast<unsigned int>(nbits) << shift);
            old = atomicCAS(aligned, assumed, next);
        } while (assumed != old);
#endif
    } else if constexpr (DTYPE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        atomicAdd(static_cast<__nv_bfloat16*>(base) + idx, __float2bfloat16(delta));
#else
        uintptr_t addr = reinterpret_cast<uintptr_t>(static_cast<uint16_t*>(base) + idx);
        unsigned int* aligned = reinterpret_cast<unsigned int*>(addr & ~uintptr_t(3));
        unsigned int shift = static_cast<unsigned int>((addr & 2u) << 3);
        unsigned int old = *aligned, assumed;
        do {
            assumed = old;
            uint16_t bbits = static_cast<uint16_t>((assumed >> shift) & 0xffffu);
            float val = bf16_bits_to_f32(bbits) + delta;
            uint16_t nbits = f32_to_bf16_bits(val);
            unsigned int next = (assumed & ~(0xffffu << shift)) | (static_cast<unsigned int>(nbits) << shift);
            old = atomicCAS(aligned, assumed, next);
        } while (assumed != old);
#endif
    } else if constexpr (DTYPE == 3) {
        atomicAdd(static_cast<int*>(base) + idx, static_cast<int>(delta));
    }
}

// ---- Embedding (+ optional max_norm renorm) ----
template <typename IdxT>
__global__ void k_emb_mark_used(
    const IdxT* __restrict__ idx, uint8_t* __restrict__ used,
    int64_t n_idx, int64_t V
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_idx;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r = static_cast<int64_t>(idx[i]);
        if (r >= 0 && r < V) used[r] = 1u;
    }
}

template <int DTYPE>
__global__ void k_emb_renorm_warp(
    void* __restrict__ weight, const uint8_t* __restrict__ used,
    int64_t V, int64_t D, float max_norm, float norm_type
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < V; row += total_w) {
        if (!used[row]) continue;
        const int64_t base = row * D;
        float acc = 0.0f;
        if (norm_type == 2.0f) {
            for (int64_t c = lane; c < D; c += 32) {
                float v = load_elem_f32<DTYPE>(weight, base + c);
                acc += v * v;
            }
            acc = warp_allsum_f32(acc);
            float norm = ::sqrtf(acc);
            if (norm > max_norm) {
                float scale = max_norm / (norm + 1e-7f);
                for (int64_t c = lane; c < D; c += 32) {
                    store_elem_f32<DTYPE>(weight, base + c, load_elem_f32<DTYPE>(weight, base + c) * scale);
                }
            }
        } else {
            for (int64_t c = lane; c < D; c += 32) {
                float v = ::fabsf(load_elem_f32<DTYPE>(weight, base + c));
                acc += (norm_type == 1.0f) ? v : ::powf(v, norm_type);
            }
            acc = warp_allsum_f32(acc);
            float norm = (norm_type == 1.0f) ? acc : ::powf(acc, 1.0f / norm_type);
            if (norm > max_norm) {
                float scale = max_norm / (norm + 1e-7f);
                for (int64_t c = lane; c < D; c += 32) {
                    store_elem_f32<DTYPE>(weight, base + c, load_elem_f32<DTYPE>(weight, base + c) * scale);
                }
            }
        }
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_emb_gather(
    const ElemT* __restrict__ weight, const IdxT* __restrict__ idx,
    ElemT* __restrict__ out, int64_t V, int64_t D, int64_t n_idx, IndexFault* fault
) {
    const int64_t total = n_idx * D;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t row = pos / D;
        int64_t col = pos - row * D;
        int64_t r = static_cast<int64_t>(idx[row]);
        if (r < 0 || r >= V) {
            if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                fault->index = r;
                fault->size = V;
                __threadfence_system();
                fault->dim = 0;
                __threadfence_system();
            }
            __trap();
            return;
        }
        out[pos] = weight[r * D + col];
    }
}

template <typename IdxT>
__global__ void k_emb_gather_vec16(
    const int4* __restrict__ weight, const IdxT* __restrict__ idx,
    int4* __restrict__ out, int64_t V, int64_t D16, int64_t n_idx, IndexFault* fault
) {
    const int64_t total = n_idx * D16;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t row = pos / D16;
        int64_t col = pos - row * D16;
        int64_t r = static_cast<int64_t>(idx[row]);
        if (r < 0 || r >= V) {
            if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                fault->index = r;
                fault->size = V;
                __threadfence_system();
                fault->dim = 0;
                __threadfence_system();
            }
            __trap();
            return;
        }
        out[pos] = weight[r * D16 + col];
    }
}

// ---- Indexing: gather, scatter, scatter_add, index_add, index_select, take, masked_fill ----
__device__ __forceinline__ int64_t fast_bounded_index(
    int64_t v, int64_t size, int dim, IndexFault* fault
) {
    int64_t w = v < 0 ? v + size : v;
    if (w < 0 || w >= size) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = v;
            fault->size = size;
            __threadfence_system();
            fault->dim = dim;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n", (long long)v, dim, (long long)size);
        }
        __trap();
        return 0;
    }
    return w;
}

template <typename ElemT, typename IdxT>
__global__ void k_gather_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault
) {
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * idx_di;
    if (inner == 1) {
        for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             pos < total;
             pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            int64_t o = pos / idx_dim;
            int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
            out[pos] = xp[o * x_dim + ti];
        }
        return;
    }
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / idx_di;
        int64_t rem = pos - o * idx_di;
        int64_t inn = rem % inner;
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        out[pos] = xp[o * x_di + ti * inner + inn];
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_scatter_assign_t(
    const IdxT* __restrict__ idxp, const ElemT* __restrict__ srcp, ElemT* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault
) {
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * idx_di;
    if (inner == 1) {
        for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             pos < total;
             pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            int64_t o = pos / idx_dim;
            int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
            out[o * x_dim + ti] = srcp[pos];
        }
        return;
    }
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / idx_di;
        int64_t rem = pos - o * idx_di;
        int64_t inn = rem % inner;
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        out[o * x_di + ti * inner + inn] = srcp[pos];
    }
}

template <int DTYPE, typename IdxT>
__global__ void k_scatter_add_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault
) {
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * idx_di;
    if (inner == 1) {
        for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             pos < total;
             pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            int64_t o = pos / idx_dim;
            int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
            const int64_t dst_idx = o * x_dim + ti;
            if constexpr (DTYPE == 3) {
                int32_t v = static_cast<const int32_t*>(srcp)[pos];
                atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(v));
            } else {
                float v = load_elem_f32<DTYPE>(srcp, pos);
                atomic_add_elem<DTYPE>(out, dst_idx, v);
            }
        }
        return;
    }
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / idx_di;
        int64_t rem = pos - o * idx_di;
        int64_t inn = rem % inner;
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        const int64_t dst_idx = o * x_di + ti * inner + inn;
        if constexpr (DTYPE == 3) {
            int32_t v = static_cast<const int32_t*>(srcp)[pos];
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(v));
        } else {
            float v = load_elem_f32<DTYPE>(srcp, pos);
            atomic_add_elem<DTYPE>(out, dst_idx, v);
        }
    }
}

template <int DTYPE, typename IdxT>
__global__ void k_index_add_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner, double alpha,
    int dim, IndexFault* fault
) {
    const int64_t src_di = idx_len * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * src_di;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / src_di;
        int64_t rem = pos - o * src_di;
        int64_t k = rem / inner;
        int64_t inn = rem - k * inner;
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[k]), x_dim, dim, fault);
        const int64_t dst_idx = o * x_di + ti * inner + inn;
        if constexpr (DTYPE == 3) {
            int32_t sv = static_cast<const int32_t*>(srcp)[pos];
            int32_t v = (alpha == 1.0)
                ? sv
                : static_cast<int32_t>(static_cast<double>(sv) * alpha);
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(v));
        } else {
            float v = load_elem_f32<DTYPE>(srcp, pos) * static_cast<float>(alpha);
            atomic_add_elem<DTYPE>(out, dst_idx, v);
        }
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_index_select_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int dim, IndexFault* fault
) {
    const int64_t out_di = idx_len * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * out_di;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / out_di;
        int64_t rem = pos - o * out_di;
        int64_t k = rem / inner;
        int64_t inn = rem - k * inner;
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[k]), x_dim, dim, fault);
        out[pos] = xp[o * x_di + ti * inner + inn];
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_take_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    int64_t x_num, int64_t idx_num, IndexFault* fault
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < idx_num;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[i]), x_num, 0, fault);
        out[i] = xp[ti];
    }
}

template <typename T>
__global__ void k_masked_fill_t(
    const T* __restrict__ xp, const uint8_t* __restrict__ mask, T* __restrict__ out,
    int64_t n, T fill_val
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = mask[i] ? fill_val : xp[i];
    }
}

// ---- Flip, Roll, Triu/Tril 16f, Trace, Diag, Diagonal, Repeat ----
template <typename T>
__global__ void k_flip_1d_t(
    const T* __restrict__ xp, T* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t di = dim_size * inner;
    const int64_t total = outer * di;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / di;
        int64_t rem = pos - o * di;
        int64_t d = rem / inner;
        int64_t inn = rem - d * inner;
        out[pos] = xp[o * di + (dim_size - 1 - d) * inner + inn];
    }
}

template <typename T>
__global__ void k_roll_1d_t(
    const T* __restrict__ xp, T* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner, int64_t norm_shift
) {
    const int64_t di = dim_size * inner;
    const int64_t total = outer * di;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = pos / di;
        int64_t rem = pos - o * di;
        int64_t d = rem / inner;
        int64_t inn = rem - d * inner;
        int64_t src_d = d - norm_shift;
        if (src_d < 0) src_d += dim_size;
        out[pos] = xp[o * di + src_d * inner + inn];
    }
}

__global__ void k_triu_tril_u16(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    int64_t mat = rows * cols;
    int64_t total = batch * mat;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx % mat;
        int64_t r = rem / cols;
        int64_t c = rem - r * cols;
        bool keep = is_lower ? (c <= r + diagonal) : (c >= r + diagonal);
        yp[idx] = keep ? xp[idx] : static_cast<uint16_t>(0);
    }
}

template <int DTYPE>
__global__ void k_trace_t(
    const void* __restrict__ xp, void* __restrict__ out, int64_t size, int64_t stride
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int64_t i = tid; i < size; i += 256) acc += load_elem_f32<DTYPE>(xp, i * stride);
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) store_elem_f32<DTYPE>(out, 0, v);
    }
}

template <typename T>
__global__ void k_diag_1d_to_2d_t(
    const T* __restrict__ v, T* __restrict__ out, int64_t n, int64_t out_n, int64_t row_off, int64_t col_off
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[(i + row_off) * out_n + (i + col_off)] = v[i];
    }
}

template <typename T>
__global__ void k_diagonal_last2_t(
    const T* __restrict__ xp, T* __restrict__ out,
    int64_t batch, int64_t rows, int64_t cols, int64_t row_off, int64_t col_off, int64_t diag_len
) {
    const int64_t rc = rows * cols;
    const int64_t total = batch * diag_len;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t b = pos / diag_len;
        int64_t i = pos - b * diag_len;
        out[pos] = xp[b * rc + (i + row_off) * cols + (i + col_off)];
    }
}

struct RepeatParams {
    int64_t in_shape[6];
    int64_t in_stride[6];
    int64_t out_shape[6];
    int ndim;
};

template <typename T>
__global__ void k_repeat_3d(
    const T* __restrict__ src, T* __restrict__ dst,
    int64_t i0_n, int64_t i1_n, int64_t i2_n,
    int64_t o0_n, int64_t o1_n, int64_t o2_n
) {
    const int64_t o2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t o1 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (o2 >= o2_n || o1 >= o1_n) return;
    const int64_t s2 = (o2_n == i2_n) ? o2 : (o2 % i2_n);
    const int64_t s1 = (o1_n == i1_n) ? o1 : (o1 % i1_n);
    const int64_t in_12 = i1_n * i2_n;
    const int64_t out_12 = o1_n * o2_n;
    const int64_t in_off = s1 * i2_n + s2;
    const int64_t out_off = o1 * o2_n + o2;
    for (int64_t o0 = blockIdx.z; o0 < o0_n; o0 += gridDim.z) {
        int64_t s0 = (o0_n == i0_n) ? o0 : (o0 % i0_n);
        dst[o0 * out_12 + out_off] = src[s0 * in_12 + in_off];
    }
}

template <typename T>
__global__ void k_repeat_nd(const T* __restrict__ src, T* __restrict__ dst, RepeatParams p, int64_t total) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx;
        int64_t off = 0;
        #pragma unroll
        for (int d = 5; d >= 0; --d) {
            if (d < p.ndim) {
                int64_t os = p.out_shape[d];
                int64_t q = rem / os;
                int64_t c = rem - q * os;
                rem = q;
                int64_t is = p.in_shape[d];
                if (c >= is) c %= is;
                off += c * p.in_stride[d];
            }
        }
        dst[idx] = src[off];
    }
}

template <typename T>
static void dispatch_repeat_nd_t(
    const T* src, T* dst, int ndim,
    const int64_t* in_shape, const int64_t* out_shape, int64_t total
) {
    if (total <= 0) return;
    if (ndim == 3) {
        dim3 block(32, 8);
        dim3 grid(
            static_cast<unsigned>((out_shape[2] + 31) / 32),
            static_cast<unsigned>((out_shape[1] + 7) / 8),
            static_cast<unsigned>(std::min<int64_t>(out_shape[0], 65535)));
        k_repeat_3d<T><<<grid, block, 0, cudaStreamPerThread>>>(
            src, dst, in_shape[0], in_shape[1], in_shape[2], out_shape[0], out_shape[1], out_shape[2]);
        return;
    }
    RepeatParams p{};
    p.ndim = ndim;
    int64_t st = 1;
    for (int d = ndim - 1; d >= 0; --d) {
        p.in_shape[d] = in_shape[d];
        p.out_shape[d] = out_shape[d];
        p.in_stride[d] = st;
        st *= in_shape[d];
    }
    k_repeat_nd<T><<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(src, dst, p, total);
}

// ---- Outer, Kron2D (128-bit shared-memory vec4/vec8), MV, Cross 16f ----
template <int DTYPE>
__global__ void k_outer_t(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t m, int64_t n
) {
    const int64_t total = m * n;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t i = pos / n;
        int64_t j = pos - i * n;
        store_elem_f32<DTYPE>(out, pos, load_elem_f32<DTYPE>(a, i) * load_elem_f32<DTYPE>(b, j));
    }
}

__global__ __launch_bounds__(256) void k_kron_2d_row_f32_vec4(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int64_t ah, int64_t aw, int64_t bh, int64_t bw, int bw4_shift
) {
    __shared__ float s_a[512];
    __shared__ float s_b[512];
    const int64_t r = blockIdx.x;
    const int64_t ar = r / bh;
    const int64_t br = r - ar * bh;
    const float* arow = a + ar * aw;
    const float* brow = b + br * bw;
    for (int i = threadIdx.x; i < aw; i += blockDim.x) s_a[i] = arow[i];
    for (int i = threadIdx.x; i < bw; i += blockDim.x) s_b[i] = brow[i];
    __syncthreads();
    const int64_t bw4 = bw >> 2;
    const int64_t ow4 = aw * bw4;
    const float4* sb4 = reinterpret_cast<const float4*>(s_b);
    float4* orow = reinterpret_cast<float4*>(out + r * (aw * bw));
    for (int64_t i = threadIdx.x; i < ow4; i += blockDim.x) {
        int64_t ac = (bw4_shift >= 0) ? (i >> bw4_shift) : (i / bw4);
        int64_t bc4 = (bw4_shift >= 0) ? (i & (bw4 - 1)) : (i - ac * bw4);
        float va = s_a[ac];
        float4 vb = sb4[bc4];
        orow[i] = make_float4(va * vb.x, va * vb.y, va * vb.z, va * vb.w);
    }
}

template <bool IS_BF16>
__global__ __launch_bounds__(256) void k_kron_2d_row_16f_vec8(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
    int64_t ah, int64_t aw, int64_t bh, int64_t bw, int bw8_shift
) {
    __shared__ float s_a[512];
    __shared__ float s_b[512];
    const int64_t r = blockIdx.x;
    const int64_t ar = r / bh;
    const int64_t br = r - ar * bh;
    const int64_t abase = ar * aw;
    const int64_t bbase = br * bw;
    for (int i = threadIdx.x; i < aw; i += blockDim.x) s_a[i] = load_elem_f32<IS_BF16 ? 2 : 1>(a, abase + i);
    for (int i = threadIdx.x; i < bw; i += blockDim.x) s_b[i] = load_elem_f32<IS_BF16 ? 2 : 1>(b, bbase + i);
    __syncthreads();
    const int64_t bw8 = bw >> 3;
    const int64_t ow8 = aw * bw8;
    uint4* orow = reinterpret_cast<uint4*>(out + r * (aw * bw));
    for (int64_t i = threadIdx.x; i < ow8; i += blockDim.x) {
        int64_t ac = (bw8_shift >= 0) ? (i >> bw8_shift) : (i / bw8);
        int64_t bc = ((bw8_shift >= 0) ? (i & (bw8 - 1)) : (i - ac * bw8)) << 3;
        float va = s_a[ac];
        uint4 res;
        res.x = pack_pair_16f<IS_BF16>(va * s_b[bc + 0], va * s_b[bc + 1]);
        res.y = pack_pair_16f<IS_BF16>(va * s_b[bc + 2], va * s_b[bc + 3]);
        res.z = pack_pair_16f<IS_BF16>(va * s_b[bc + 4], va * s_b[bc + 5]);
        res.w = pack_pair_16f<IS_BF16>(va * s_b[bc + 6], va * s_b[bc + 7]);
        orow[i] = res;
    }
}

template <int DTYPE>
__global__ void k_kron_2d_fallback(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t ah, int64_t aw, int64_t bh, int64_t bw
) {
    const int64_t oh = ah * bh;
    const int64_t ow = aw * bw;
    const int64_t total = oh * ow;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r = pos / ow;
        int64_t c = pos - r * ow;
        int64_t ar = r / bh, br = r - ar * bh;
        int64_t ac = c / bw, bc = c - ac * bw;
        float va = load_elem_f32<DTYPE>(a, ar * aw + ac);
        float vb = load_elem_f32<DTYPE>(b, br * bw + bc);
        store_elem_f32<DTYPE>(out, pos, va * vb);
    }
}

template <int DTYPE>
__global__ void k_mv_warp_t(
    const void* __restrict__ mat, const void* __restrict__ vec, void* __restrict__ out,
    int64_t M, int64_t K
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * wpb + wid; r < M; r += total_w) {
        const int64_t base = r * K;
        float acc = 0.0f;
        for (int64_t k = lane; k < K; k += 32) {
            acc = ::fmaf(load_elem_f32<DTYPE>(mat, base + k), load_elem_f32<DTYPE>(vec, k), acc);
        }
        acc = warp_allsum_f32(acc);
        if (lane == 0) store_elem_f32<DTYPE>(out, r, acc);
    }
}

template <int DTYPE>
__global__ void k_cross_inner1_t(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out, int64_t outer
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < outer;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t base = i * 3;
        float a0 = load_elem_f32<DTYPE>(a, base), a1 = load_elem_f32<DTYPE>(a, base + 1), a2 = load_elem_f32<DTYPE>(a, base + 2);
        float b0 = load_elem_f32<DTYPE>(b, base), b1 = load_elem_f32<DTYPE>(b, base + 1), b2 = load_elem_f32<DTYPE>(b, base + 2);
        store_elem_f32<DTYPE>(out, base,     a1 * b2 - a2 * b1);
        store_elem_f32<DTYPE>(out, base + 1, a2 * b0 - a0 * b2);
        store_elem_f32<DTYPE>(out, base + 2, a0 * b1 - a1 * b0);
    }
}

template <int DTYPE>
__global__ void k_cross_strided_t(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t outer, int64_t inner
) {
    int64_t total = outer * inner;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / inner;
        int64_t ii = idx - o * inner;
        int64_t base = o * 3 * inner + ii;
        float a0 = load_elem_f32<DTYPE>(a, base), a1 = load_elem_f32<DTYPE>(a, base + inner), a2 = load_elem_f32<DTYPE>(a, base + 2 * inner);
        float b0 = load_elem_f32<DTYPE>(b, base), b1 = load_elem_f32<DTYPE>(b, base + inner), b2 = load_elem_f32<DTYPE>(b, base + 2 * inner);
        store_elem_f32<DTYPE>(out, base,             a1 * b2 - a2 * b1);
        store_elem_f32<DTYPE>(out, base + inner,     a2 * b0 - a0 * b2);
        store_elem_f32<DTYPE>(out, base + 2 * inner, a0 * b1 - a1 * b0);
    }
}

} // anonymous namespace

void cuda_fast_embedding(
    void* weight, const void* indices, void* out, uint8_t* used_buf,
    int64_t V, int64_t D, int64_t n_idx, int idx_is_i64,
    int has_max_norm, float max_norm, float norm_type, int dtype_id, IndexFault* fault
) {
    if (V <= 0 || D <= 0 || n_idx <= 0) return;
    if (has_max_norm && used_buf) {
        checkCudaErrors(cudaMemsetAsync(used_buf, 0, static_cast<size_t>(V), cudaStreamPerThread));
        if (idx_is_i64) k_emb_mark_used<int64_t><<<grid_blocks(n_idx), 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(indices), used_buf, n_idx, V);
        else            k_emb_mark_used<int32_t><<<grid_blocks(n_idx), 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(indices), used_buf, n_idx, V);
        int rblocks = static_cast<int>(std::min<int64_t>((V + 7) / 8, 65535));
        if (rblocks < 1) rblocks = 1;
        if (dtype_id == 0)      k_emb_renorm_warp<0><<<rblocks, 256, 0, cudaStreamPerThread>>>(weight, used_buf, V, D, max_norm, norm_type);
        else if (dtype_id == 1) k_emb_renorm_warp<1><<<rblocks, 256, 0, cudaStreamPerThread>>>(weight, used_buf, V, D, max_norm, norm_type);
        else if (dtype_id == 2) k_emb_renorm_warp<2><<<rblocks, 256, 0, cudaStreamPerThread>>>(weight, used_buf, V, D, max_norm, norm_type);
    }
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    int64_t row_bytes = D * elem_bytes;
    if ((row_bytes & 15) == 0 && is_aligned16(weight) && is_aligned16(out)) {
        int64_t D16 = row_bytes >> 4;
        int blocks = grid_blocks(n_idx * D16);
        if (idx_is_i64) k_emb_gather_vec16<int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int4*>(weight), static_cast<const int64_t*>(indices), static_cast<int4*>(out), V, D16, n_idx, fault);
        else            k_emb_gather_vec16<int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int4*>(weight), static_cast<const int32_t*>(indices), static_cast<int4*>(out), V, D16, n_idx, fault);
    } else if (elem_bytes == 4) {
        int blocks = grid_blocks(n_idx * D);
        if (idx_is_i64) k_emb_gather<uint32_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(weight), static_cast<const int64_t*>(indices), static_cast<uint32_t*>(out), V, D, n_idx, fault);
        else            k_emb_gather<uint32_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(weight), static_cast<const int32_t*>(indices), static_cast<uint32_t*>(out), V, D, n_idx, fault);
    } else {
        int blocks = grid_blocks(n_idx * D);
        if (idx_is_i64) k_emb_gather<uint16_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(weight), static_cast<const int64_t*>(indices), static_cast<uint16_t*>(out), V, D, n_idx, fault);
        else            k_emb_gather<uint16_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(weight), static_cast<const int32_t*>(indices), static_cast<uint16_t*>(out), V, D, n_idx, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_gather(
    const void* x, const void* idx, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int elem_bytes, int dim, IndexFault* fault
) {
    int64_t total = outer * idx_dim * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_gather_t<uint32_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        else            k_gather_t<uint32_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_gather_t<uint16_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        else            k_gather_t<uint16_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_gather_t<uint64_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        else            k_gather_t<uint64_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_gather_t<uint8_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        else            k_gather_t<uint8_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scatter(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, int dtype_id, int dim, IndexFault* fault
) {
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x != out) {
                checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), cudaStreamPerThread));
        }
    }
    int64_t total = outer * idx_dim * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (!is_add) {
        int eb = (dtype_id == 0 || dtype_id == 3) ? 4 : ((dtype_id == 1 || dtype_id == 2) ? 2 : ((dtype_id == 4) ? 8 : 1));
        if (eb == 4) {
            if (idx_is_i64) k_scatter_assign_t<uint32_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), static_cast<const uint32_t*>(src), static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_t<uint32_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), static_cast<const uint32_t*>(src), static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (eb == 2) {
            if (idx_is_i64) k_scatter_assign_t<uint16_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), static_cast<const uint16_t*>(src), static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_t<uint16_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), static_cast<const uint16_t*>(src), static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (eb == 8) {
            if (idx_is_i64) k_scatter_assign_t<uint64_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), static_cast<const uint64_t*>(src), static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_t<uint64_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), static_cast<const uint64_t*>(src), static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else {
            if (idx_is_i64) k_scatter_assign_t<uint8_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), static_cast<const uint8_t*>(src), static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_t<uint8_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), static_cast<const uint8_t*>(src), static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        }
    } else {
        if (dtype_id == 0) {
            if (idx_is_i64) k_scatter_add_t<0, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_add_t<0, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 1) {
            if (idx_is_i64) k_scatter_add_t<1, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_add_t<1, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 2) {
            if (idx_is_i64) k_scatter_add_t<2, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_add_t<2, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 3) {
            if (idx_is_i64) k_scatter_add_t<3, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_add_t<3, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_index_add(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, double alpha, int dtype_id, int dim, IndexFault* fault
) {
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x != out) {
                checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), cudaStreamPerThread));
        }
    }
    int64_t total = outer * idx_len * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (dtype_id == 0) {
        if (idx_is_i64) k_index_add_t<0, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
        else            k_index_add_t<0, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
    } else if (dtype_id == 1) {
        if (idx_is_i64) k_index_add_t<1, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
        else            k_index_add_t<1, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
    } else if (dtype_id == 2) {
        if (idx_is_i64) k_index_add_t<2, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
        else            k_index_add_t<2, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
    } else if (dtype_id == 3) {
        if (idx_is_i64) k_index_add_t<3, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
        else            k_index_add_t<3, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_index_select(
    const void* x, const void* idx, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, int elem_bytes, int dim, IndexFault* fault
) {
    int64_t total = outer * idx_len * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_index_select_t<uint32_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
        else            k_index_select_t<uint32_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_index_select_t<uint16_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
        else            k_index_select_t<uint16_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_index_select_t<uint64_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
        else            k_index_select_t<uint64_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_index_select_t<uint8_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
        else            k_index_select_t<uint8_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), outer, x_dim, idx_len, inner, dim, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_take(
    const void* x, const void* idx, void* out,
    int64_t x_num, int64_t idx_num, int idx_is_i64, int elem_bytes,
    IndexFault* fault
) {
    if (idx_num <= 0) return;
    int blocks = grid_blocks(idx_num);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_take_t<uint32_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint32_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_take_t<uint16_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint16_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_take_t<uint64_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint64_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_take_t<uint8_t, int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint8_t, int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), x_num, idx_num, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_masked_fill(
    const void* x, const uint8_t* mask, void* out,
    int64_t n, double fill_val, int dtype_id
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n);
    switch (dtype_id) {
        case 0: k_masked_fill_t<float><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const float*>(x), mask, static_cast<float*>(out), n, static_cast<float>(fill_val)); break;
        case 1: k_masked_fill_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out), n, host_f32_to_fp16_bits_idx(static_cast<float>(fill_val))); break;
        case 2: k_masked_fill_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out), n, host_f32_to_bf16_bits_idx(static_cast<float>(fill_val))); break;
        case 3: k_masked_fill_t<int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int32_t*>(x), mask, static_cast<int32_t*>(out), n, static_cast<int32_t>(fill_val)); break;
        case 4: k_masked_fill_t<int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const int64_t*>(x), mask, static_cast<int64_t*>(out), n, static_cast<int64_t>(fill_val)); break;
        case 5: k_masked_fill_t<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), mask, static_cast<uint8_t*>(out), n, fill_val != 0.0 ? 1u : 0u); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_flip_1d(
    const void* x, void* out,
    int64_t outer, int64_t dim_size, int64_t inner, int elem_bytes
) {
    int64_t total = outer * dim_size * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4)      k_flip_1d_t<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), outer, dim_size, inner);
    else if (elem_bytes == 2) k_flip_1d_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, dim_size, inner);
    else if (elem_bytes == 8) k_flip_1d_t<uint64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), outer, dim_size, inner);
    else if (elem_bytes == 1) k_flip_1d_t<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), outer, dim_size, inner);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_roll_1d(
    const void* x, void* out,
    int64_t outer, int64_t dim_size, int64_t inner, int64_t shift, int elem_bytes
) {
    int64_t total = outer * dim_size * inner;
    if (total <= 0 || dim_size <= 0) return;
    int64_t ns = ((shift % dim_size) + dim_size) % dim_size;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4)      k_roll_1d_t<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), outer, dim_size, inner, ns);
    else if (elem_bytes == 2) k_roll_1d_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, dim_size, inner, ns);
    else if (elem_bytes == 8) k_roll_1d_t<uint64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), outer, dim_size, inner, ns);
    else if (elem_bytes == 1) k_roll_1d_t<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), outer, dim_size, inner, ns);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_triu_tril_16f(
    const void* x, void* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    int64_t total = batch * rows * cols;
    if (total <= 0) return;
    k_triu_tril_u16<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
        static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), batch, rows, cols, diagonal, is_lower);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_trace_t(
    const void* x, void* out, int64_t size, int64_t stride, int dtype_id
) {
    if (size <= 0) return;
    if (dtype_id == 0) k_trace_t<0><<<1, 256, 0, cudaStreamPerThread>>>(x, out, size, stride);
    else if (dtype_id == 1) k_trace_t<1><<<1, 256, 0, cudaStreamPerThread>>>(x, out, size, stride);
    else if (dtype_id == 2) k_trace_t<2><<<1, 256, 0, cudaStreamPerThread>>>(x, out, size, stride);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_diag_1d_to_2d(
    const void* v, void* out, int64_t n, int64_t diag, int elem_bytes
) {
    int64_t abs_d = diag >= 0 ? diag : -diag;
    int64_t out_n = n + abs_d;
    if (out_n <= 0) return;
    checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(out_n * out_n * elem_bytes), cudaStreamPerThread));
    if (n <= 0) return;
    int64_t row_off = diag < 0 ? abs_d : 0;
    int64_t col_off = diag > 0 ? abs_d : 0;
    int blocks = grid_blocks(n);
    if (elem_bytes == 4)      k_diag_1d_to_2d_t<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(v), static_cast<uint32_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 2) k_diag_1d_to_2d_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(v), static_cast<uint16_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 8) k_diag_1d_to_2d_t<uint64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(v), static_cast<uint64_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 1) k_diag_1d_to_2d_t<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(v), static_cast<uint8_t*>(out), n, out_n, row_off, col_off);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_diagonal_last2(
    const void* x, void* out,
    int64_t batch, int64_t rows, int64_t cols, int64_t offset, int64_t diag_len, int elem_bytes
) {
    int64_t total = batch * diag_len;
    if (total <= 0) return;
    int64_t row_off = offset < 0 ? -offset : 0;
    int64_t col_off = offset > 0 ? offset : 0;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4)      k_diagonal_last2_t<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 2) k_diagonal_last2_t<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 8) k_diagonal_last2_t<uint64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 1) k_diagonal_last2_t<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_repeat_nd(
    const void* src, void* dst, int ndim,
    const int64_t* in_shape, const int64_t* out_shape, int64_t total, int elem_bytes
) {
    if (total <= 0 || ndim <= 0 || ndim > 6) return;
    if (elem_bytes == 4)      dispatch_repeat_nd_t<uint32_t>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), ndim, in_shape, out_shape, total);
    else if (elem_bytes == 2) dispatch_repeat_nd_t<uint16_t>(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), ndim, in_shape, out_shape, total);
    else if (elem_bytes == 8) dispatch_repeat_nd_t<uint64_t>(static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), ndim, in_shape, out_shape, total);
    else if (elem_bytes == 1) dispatch_repeat_nd_t<uint8_t>(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), ndim, in_shape, out_shape, total);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_outer(
    const void* a, const void* b, void* out, int64_t m, int64_t n, int dtype_id
) {
    int64_t total = m * n;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (dtype_id == 0)      k_outer_t<0><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, m, n);
    else if (dtype_id == 1) k_outer_t<1><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, m, n);
    else if (dtype_id == 2) k_outer_t<2><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, m, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_kron_2d(
    const void* a, const void* b, void* out,
    int64_t ah, int64_t aw, int64_t bh, int64_t bw, int dtype_id
) {
    int64_t total = ah * aw * bh * bw;
    if (total <= 0) return;
    int64_t oh = ah * bh;
    if (aw <= 512 && bw <= 512 && oh <= 65535) {
        if (dtype_id == 0 && (bw & 3) == 0 && is_aligned16(out)) {
            int64_t bw4 = bw >> 2;
            int bw4_shift = -1;
            if (bw4 > 0 && (bw4 & (bw4 - 1)) == 0) {
                bw4_shift = 0;
                int64_t t = bw4;
                while (t > 1) { t >>= 1; ++bw4_shift; }
            }
            int64_t ow4 = aw * bw4;
            int threads = static_cast<int>(std::min<int64_t>(std::max<int64_t>((ow4 + 31) & ~31LL, 32), 256));
            k_kron_2d_row_f32_vec4<<<static_cast<unsigned>(oh), threads, 0, cudaStreamPerThread>>>(
                static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out),
                ah, aw, bh, bw, bw4_shift);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if ((dtype_id == 1 || dtype_id == 2) && (bw & 7) == 0 && is_aligned16(out)) {
            int64_t bw8 = bw >> 3;
            int bw8_shift = -1;
            if (bw8 > 0 && (bw8 & (bw8 - 1)) == 0) {
                bw8_shift = 0;
                int64_t t = bw8;
                while (t > 1) { t >>= 1; ++bw8_shift; }
            }
            int64_t ow8 = aw * bw8;
            int threads = static_cast<int>(std::min<int64_t>(std::max<int64_t>((ow8 + 31) & ~31LL, 32), 256));
            if (dtype_id == 2)
                k_kron_2d_row_16f_vec8<true><<<static_cast<unsigned>(oh), threads, 0, cudaStreamPerThread>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out),
                    ah, aw, bh, bw, bw8_shift);
            else
                k_kron_2d_row_16f_vec8<false><<<static_cast<unsigned>(oh), threads, 0, cudaStreamPerThread>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out),
                    ah, aw, bh, bw, bw8_shift);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    int blocks = grid_blocks(total);
    if (dtype_id == 0)      k_kron_2d_fallback<0><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, ah, aw, bh, bw);
    else if (dtype_id == 1) k_kron_2d_fallback<1><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, ah, aw, bh, bw);
    else if (dtype_id == 2) k_kron_2d_fallback<2><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, ah, aw, bh, bw);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_mv(
    const void* mat, const void* vec, void* out,
    int64_t M, int64_t K, int dtype_id
) {
    if (M <= 0 || K <= 0) return;
    int blocks = static_cast<int>(std::min<int64_t>((M + 7) / 8, 65535));
    if (blocks < 1) blocks = 1;
    if (dtype_id == 0)      k_mv_warp_t<0><<<blocks, 256, 0, cudaStreamPerThread>>>(mat, vec, out, M, K);
    else if (dtype_id == 1) k_mv_warp_t<1><<<blocks, 256, 0, cudaStreamPerThread>>>(mat, vec, out, M, K);
    else if (dtype_id == 2) k_mv_warp_t<2><<<blocks, 256, 0, cudaStreamPerThread>>>(mat, vec, out, M, K);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_16f(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t inner, int is_bf16
) {
    if (outer <= 0 || inner <= 0) return;
    if (inner == 1) {
        if (is_bf16) k_cross_inner1_t<2><<<grid_blocks(outer), 256, 0, cudaStreamPerThread>>>(a, b, out, outer);
        else         k_cross_inner1_t<1><<<grid_blocks(outer), 256, 0, cudaStreamPerThread>>>(a, b, out, outer);
    } else {
        int blocks = grid_blocks(outer * inner);
        if (is_bf16) k_cross_strided_t<2><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, outer, inner);
        else         k_cross_strided_t<1><<<blocks, 256, 0, cudaStreamPerThread>>>(a, b, out, outer, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
