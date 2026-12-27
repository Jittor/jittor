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

__device__ __forceinline__ unsigned int atomic_load_relaxed_u32(const unsigned int* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && (defined(__LP64__) || defined(_WIN64))
    unsigned int val;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
#else
    // Pre-sm_70 lacks PTX ld.relaxed.gpu; seeding CAS with 0u avoids ordinary
    // concurrent loads (data-race-free under the CUDA memory model) and succeeds
    // in a single CAS on zero-initialized gradient buffers.
    (void)addr;
    return 0u;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ unsigned short atomic_load_relaxed_u16(const unsigned short* addr) {
#if defined(__LP64__) || defined(_WIN64)
    unsigned short val;
    asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(val) : "l"(addr));
    return val;
#else
    (void)addr;
    return 0u;
#endif
}
#endif

template <int DTYPE>
__device__ __forceinline__ float round_to_16f(float x) {
    if constexpr (DTYPE == 2) return bf16_bits_to_f32(f32_to_bf16_bits(x));
    else return fp16_bits_to_f32(f32_to_fp16_bits(x));
}

// Adds an FP32-accumulated scalar delta into a single 16-bit lane in FP32
// before narrowing, using native 16-bit atomicCAS on sm_70+ so odd-sized
// 16-bit tensors never perform out-of-bounds 32-bit accesses.
template <int DTYPE>
__device__ __forceinline__ void atomic_add_scalar_16f_f32cas(void* base, int64_t idx, float delta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned short* addr = static_cast<unsigned short*>(base) + idx;
    unsigned short old = atomic_load_relaxed_u16(addr), assumed;
    do {
        assumed = old;
        float oval = (DTYPE == 2) ? bf16_bits_to_f32(assumed) : fp16_bits_to_f32(assumed);
        unsigned short next = (DTYPE == 2) ? f32_to_bf16_bits(oval + delta) : f32_to_fp16_bits(oval + delta);
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
#else
    uintptr_t byte_addr = reinterpret_cast<uintptr_t>(static_cast<uint16_t*>(base) + idx);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(byte_addr & ~uintptr_t(3));
    unsigned int shift = static_cast<unsigned int>((byte_addr & 2u) << 3);
    unsigned int old = atomic_load_relaxed_u32(aligned), assumed;
    do {
        assumed = old;
        uint16_t obits = static_cast<uint16_t>((assumed >> shift) & 0xffffu);
        float oval = (DTYPE == 2) ? bf16_bits_to_f32(obits) : fp16_bits_to_f32(obits);
        uint16_t nbits = (DTYPE == 2) ? f32_to_bf16_bits(oval + delta) : f32_to_fp16_bits(oval + delta);
        unsigned int next = (assumed & ~(0xffffu << shift)) | (static_cast<unsigned int>(nbits) << shift);
        old = atomicCAS(aligned, assumed, next);
    } while (assumed != old);
#endif
}

template <int DTYPE, bool CHECK_RANGE = true>
__device__ __forceinline__ void atomic_add_elem(void* base, int64_t idx, float delta) {
    if constexpr (DTYPE == 0) {
        atomicAdd(static_cast<float*>(base) + idx, delta);
    } else if constexpr (DTYPE == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (CHECK_RANGE) {
            uint16_t hbits = f32_to_fp16_bits(delta);
            if (isfinite(delta) && fp16_bits_to_f32(hbits) != delta) {
                atomic_add_scalar_16f_f32cas<1>(base, idx, delta);
                return;
            }
            __half h;
            memcpy(&h, &hbits, sizeof(h));
            atomicAdd(static_cast<__half*>(base) + idx, h);
        } else {
            atomicAdd(static_cast<__half*>(base) + idx, __float2half(delta));
        }
#else
        atomic_add_scalar_16f_f32cas<1>(base, idx, delta);
#endif
    } else if constexpr (DTYPE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (CHECK_RANGE) {
            if (isfinite(delta) && ((__float_as_uint(delta) & 0xffffu) != 0u)) {
                atomic_add_scalar_16f_f32cas<2>(base, idx, delta);
                return;
            }
        }
        atomicAdd(static_cast<__nv_bfloat16*>(base) + idx, __float2bfloat16(delta));
#else
        atomic_add_scalar_16f_f32cas<2>(base, idx, delta);
#endif
    } else if constexpr (DTYPE == 3) {
        atomicAdd(static_cast<int*>(base) + idx, static_cast<int>(delta));
    }
}

// ---- Embedding (+ O(V/32 + n_idx + n_unique * D) bitset-compacted vectorized max_norm renorm) ----
template <typename IdxT>
__global__ __launch_bounds__(256) void k_emb_validate_bounds(
    const IdxT* __restrict__ idx, int64_t n_idx, int64_t V, IndexFault* fault
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_idx;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r = static_cast<int64_t>(idx[i]);
        if (r < 0 || r >= V) {
            if (fault) {
                if (atomicCAS(&fault->claimed, 0, 1) == 0) {
                    fault->index = r;
                    fault->size = V;
                    __threadfence_system();
                    fault->dim = 0;
                    __threadfence_system();
                }
            } else {
                printf("index %lld is out of bounds for dimension 0 with size %lld\n",
                       (long long)r, (long long)V);
            }
            __trap();
            return;
        }
    }
}

template <typename IdxT, typename UniqueRowT>
__global__ __launch_bounds__(256) void k_emb_validate_and_collect_unique(
    const IdxT* __restrict__ idx,
    uint32_t* __restrict__ n_unique,
    uint32_t* __restrict__ bitset,
    UniqueRowT* __restrict__ unique_rows,
    int64_t n_idx, int64_t V, IndexFault* fault
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_idx;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r = static_cast<int64_t>(idx[i]);
        if (r < 0 || r >= V) {
            if (fault) {
                if (atomicCAS(&fault->claimed, 0, 1) == 0) {
                    fault->index = r;
                    fault->size = V;
                    __threadfence_system();
                    fault->dim = 0;
                    __threadfence_system();
                }
            } else {
                printf("index %lld is out of bounds for dimension 0 with size %lld\n",
                       (long long)r, (long long)V);
            }
            __trap();
            return;
        }
        uint64_t ur = static_cast<uint64_t>(r);
        uint32_t bit = 1u << (ur & 31u);
        uint32_t old = atomicOr(&bitset[ur >> 5], bit);
        if ((old & bit) == 0u) {
            uint32_t pos = atomicAdd(n_unique, 1u);
            unique_rows[pos] = static_cast<UniqueRowT>(r);
        }
    }
}

__device__ __forceinline__ float emb_norm_accum_val(float v, float norm_type, int norm_mode) {
    // norm_mode: 0 -> L2, 1 -> L1, 2 -> L0, 3 -> +inf, 4 -> -inf, 5 -> general p
    if (norm_mode == 0) return v * v;
    if (norm_mode == 1) return ::fabsf(v);
    if (norm_mode == 2) return (v != 0.0f) ? 1.0f : 0.0f;
    if (norm_mode == 3 || norm_mode == 4) return ::fabsf(v);
    return ::powf(::fabsf(v), norm_type);
}

__device__ __forceinline__ float emb_norm_finalize(float acc, float norm_type, int norm_mode) {
    if (norm_mode == 0) {
        acc = warp_allsum_f32(acc);
        return ::sqrtf(acc);
    }
    if (norm_mode == 1 || norm_mode == 2) {
        return warp_allsum_f32(acc);
    }
    if (norm_mode == 3) {
        return warp_allmax_nan_f32(acc);
    }
    if (norm_mode == 4) {
        return warp_allmin_nan_f32(acc);
    }
    acc = warp_allsum_f32(acc);
    return ::powf(acc, 1.0f / norm_type);
}

// Fast 1-pass register-cached vectorized renorm for aligned D <= 512 (1 load + 1 store per row).
template <int DTYPE, typename UniqueRowT>
__global__ __launch_bounds__(256) void k_emb_renorm_unique_vec16(
    void* __restrict__ weight,
    const uint32_t* __restrict__ n_unique_ptr,
    const UniqueRowT* __restrict__ unique_rows,
    int64_t D, float max_norm, float norm_type, int norm_mode
) {
    const uint32_t total_u = *n_unique_ptr;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const uint32_t total_w = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(wpb);
    const uint32_t start_w = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(wpb) + static_cast<uint32_t>(wid);

    if constexpr (DTYPE == 0) {
        const int64_t D4 = D >> 2;
        float4* w4 = static_cast<float4*>(weight);
        for (uint32_t u = start_w; u < total_u; u += total_w) {
            int64_t row = static_cast<int64_t>(unique_rows[u]);
            float4* rptr = w4 + row * D4;
            float4 buf[4];
            float acc = (norm_mode == 4) ? CUDART_INF_F : 0.0f;
            int n_load = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int64_t c4 = lane + (j << 5);
                if (c4 < D4) {
                    float4 v4 = rptr[c4];
                    buf[j] = v4;
                    ++n_load;
                    float a0 = emb_norm_accum_val(v4.x, norm_type, norm_mode);
                    float a1 = emb_norm_accum_val(v4.y, norm_type, norm_mode);
                    float a2 = emb_norm_accum_val(v4.z, norm_type, norm_mode);
                    float a3 = emb_norm_accum_val(v4.w, norm_type, norm_mode);
                    if (norm_mode == 3) {
                        acc = (isnan(acc) || isnan(a0)) ? CUDART_NAN_F : fmaxf(acc, a0);
                        acc = (isnan(acc) || isnan(a1)) ? CUDART_NAN_F : fmaxf(acc, a1);
                        acc = (isnan(acc) || isnan(a2)) ? CUDART_NAN_F : fmaxf(acc, a2);
                        acc = (isnan(acc) || isnan(a3)) ? CUDART_NAN_F : fmaxf(acc, a3);
                    } else if (norm_mode == 4) {
                        acc = (isnan(acc) || isnan(a0)) ? CUDART_NAN_F : fminf(acc, a0);
                        acc = (isnan(acc) || isnan(a1)) ? CUDART_NAN_F : fminf(acc, a1);
                        acc = (isnan(acc) || isnan(a2)) ? CUDART_NAN_F : fminf(acc, a2);
                        acc = (isnan(acc) || isnan(a3)) ? CUDART_NAN_F : fminf(acc, a3);
                    } else {
                        acc += a0 + a1 + a2 + a3;
                    }
                }
            }
            float norm = emb_norm_finalize(acc, norm_type, norm_mode);
            if (norm > max_norm) {
                float scale = max_norm / fmaxf(norm, 1e-7f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < n_load) {
                        float4 v4 = buf[j];
                        v4.x *= scale;
                        v4.y *= scale;
                        v4.z *= scale;
                        v4.w *= scale;
                        rptr[lane + (j << 5)] = v4;
                    }
                }
            }
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const int64_t D8 = D >> 3;
        uint4* w8 = static_cast<uint4*>(weight);
        for (uint32_t u = start_w; u < total_u; u += total_w) {
            int64_t row = static_cast<int64_t>(unique_rows[u]);
            uint4* rptr = w8 + row * D8;
            float fbuf[2][8];
            float acc = (norm_mode == 4) ? CUDART_INF_F : 0.0f;
            int n_load = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int64_t c8 = lane + (j << 5);
                if (c8 < D8) {
                    uint4 raw = rptr[c8];
                    unpack_pair_16f<IS_BF16>(raw.x, fbuf[j][0], fbuf[j][1]);
                    unpack_pair_16f<IS_BF16>(raw.y, fbuf[j][2], fbuf[j][3]);
                    unpack_pair_16f<IS_BF16>(raw.z, fbuf[j][4], fbuf[j][5]);
                    unpack_pair_16f<IS_BF16>(raw.w, fbuf[j][6], fbuf[j][7]);
                    ++n_load;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float av = emb_norm_accum_val(fbuf[j][k], norm_type, norm_mode);
                        if (norm_mode == 3) {
                            acc = (isnan(acc) || isnan(av)) ? CUDART_NAN_F : fmaxf(acc, av);
                        } else if (norm_mode == 4) {
                            acc = (isnan(acc) || isnan(av)) ? CUDART_NAN_F : fminf(acc, av);
                        } else {
                            acc += av;
                        }
                    }
                }
            }
            float norm = emb_norm_finalize(acc, norm_type, norm_mode);
            if (norm > max_norm) {
                float scale = max_norm / fmaxf(norm, 1e-7f);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (j < n_load) {
                        uint4 out_v;
                        out_v.x = pack_pair_16f<IS_BF16>(fbuf[j][0] * scale, fbuf[j][1] * scale);
                        out_v.y = pack_pair_16f<IS_BF16>(fbuf[j][2] * scale, fbuf[j][3] * scale);
                        out_v.z = pack_pair_16f<IS_BF16>(fbuf[j][4] * scale, fbuf[j][5] * scale);
                        out_v.w = pack_pair_16f<IS_BF16>(fbuf[j][6] * scale, fbuf[j][7] * scale);
                        rptr[lane + (j << 5)] = out_v;
                    }
                }
            }
        }
    }
}

template <int DTYPE, typename UniqueRowT>
__global__ __launch_bounds__(256) void k_emb_renorm_unique_general(
    void* __restrict__ weight,
    const uint32_t* __restrict__ n_unique_ptr,
    const UniqueRowT* __restrict__ unique_rows,
    int64_t D, float max_norm, float norm_type, int norm_mode
) {
    const uint32_t total_u = *n_unique_ptr;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const uint32_t total_w = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(wpb);
    const uint32_t start_w = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(wpb) + static_cast<uint32_t>(wid);

    for (uint32_t u = start_w; u < total_u; u += total_w) {
        int64_t row = static_cast<int64_t>(unique_rows[u]);
        const int64_t base = row * D;
        float acc = (norm_mode == 4) ? CUDART_INF_F : 0.0f;
        for (int64_t c = lane; c < D; c += 32) {
            float v = load_elem_f32<DTYPE>(weight, base + c);
            float av = emb_norm_accum_val(v, norm_type, norm_mode);
            if (norm_mode == 3) {
                acc = (isnan(acc) || isnan(av)) ? CUDART_NAN_F : fmaxf(acc, av);
            } else if (norm_mode == 4) {
                acc = (isnan(acc) || isnan(av)) ? CUDART_NAN_F : fminf(acc, av);
            } else {
                acc += av;
            }
        }
        float norm = emb_norm_finalize(acc, norm_type, norm_mode);
        if (norm > max_norm) {
            float scale = max_norm / fmaxf(norm, 1e-7f);
            for (int64_t c = lane; c < D; c += 32) {
                store_elem_f32<DTYPE>(weight, base + c, load_elem_f32<DTYPE>(weight, base + c) * scale);
            }
        }
    }
}

template <typename ElemT, typename IdxT>
__global__ __launch_bounds__(256) void k_emb_gather(
    const ElemT* __restrict__ weight, const IdxT* __restrict__ idx,
    ElemT* __restrict__ out, int64_t V, int64_t D, int64_t n_idx,
    FastDivmod d_dm, int use_u32, IndexFault* fault
) {
    const int64_t total = n_idx * D;
    if (use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
             pos < tot32;
             pos += gridDim.x * blockDim.x) {
            uint32_t col = 0u;
            uint32_t row = fast_divmod_u32(pos, d_dm, col);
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
            out[pos] = weight[r * D + static_cast<int64_t>(col)];
        }
        return;
    }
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
__global__ __launch_bounds__(256) void k_emb_gather_vec16(
    const int4* __restrict__ weight, const IdxT* __restrict__ idx,
    int4* __restrict__ out, int64_t V, int64_t D16, int64_t n_idx,
    FastDivmod d16_dm, int use_u32, IndexFault* fault
) {
    const int64_t total = n_idx * D16;
    if (use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
             pos < tot32;
             pos += gridDim.x * blockDim.x) {
            uint32_t col = 0u;
            uint32_t row = fast_divmod_u32(pos, d16_dm, col);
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
            out[pos] = weight[r * D16 + static_cast<int64_t>(col)];
        }
        return;
    }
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
// With a mapped record, one thread publishes the fault for the host. Keep
// variadic device printf (24 bytes of stack per thread) in the fallback only.
template <bool Mapped = false>
__device__ __forceinline__ int64_t fast_bounded_index(
    int64_t v, int64_t size, int dim, IndexFault* fault
) {
    // Negative `dim` encodes strict non-negative [0, size) checking (Torch semantics)
    // where the logical reporting dimension is `~dim` (>= 0).
    const bool no_wrap = (dim < 0);
    const int report_dim = no_wrap ? ~dim : dim;
    int64_t w = (!no_wrap && v < 0) ? (v + size) : v;
    if (w < 0 || w >= size) {
        if (fault) {
            // Elect one lane per faulting warp so intra-warp threads never spin
            // against each other; losing warps perform a bounded best-effort wait
            // for fault->dim publication so the host usually gets full diagnostics,
            // while bounds enforcement via __trap() remains unconditional.
            const unsigned mask = __activemask();
            const int leader = __ffs(mask) - 1;
            if ((static_cast<int>(threadIdx.x) & 31) == leader) {
                if (atomicCAS(&fault->claimed, 0, 1) == 0) {
                    fault->index = v;
                    fault->size = size;
                    __threadfence_system();
                    atomicExch(&fault->dim, report_dim);
                    __threadfence_system();
                } else {
                    for (int spin = 0; spin < 4096; ++spin) {
                        if (atomicAdd(&fault->dim, 0) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        __nanosleep(64);
#endif
                    }
                }
            }
            __syncwarp(mask);
        } else if (!Mapped) {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n", (long long)v, report_dim, (long long)size);
        }
        __trap();
        return 0;
    }
    return w;
}

// make_fast_divmod supports non-powers of two through INT32_MAX, and 2^31.
static inline bool can_divmod(int64_t n) {
    return n > 0 && n <= (1LL << 31);
}

// Every row starts at this alignment, including after a storage offset.
static inline int row_pack_bytes(const void* x, const void* out, int64_t inner, int eb) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(x) |
                           reinterpret_cast<uintptr_t>(out) | (uint64_t(inner) * eb);
    if (!(mask & 15)) return 16;
    if (!(mask & 7)) return 8;
    if (!(mask & 3)) return 4;
    return eb;
}

template <typename Pack, typename Idx>
__global__ void k_select_rows(
    const Pack* __restrict__ x, const Idx* __restrict__ idx, Pack* __restrict__ out,
    uint32_t count, uint32_t size, FastDivmod width, FastDivmod length,
    int dim, IndexFault* fault
) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        uint32_t col, k;
        const uint32_t row = fast_divmod_u32(i, width, col);
        const uint32_t outer = fast_divmod_u32(row, length, k);
        const uint32_t src = fast_bounded_index<true>(idx[k], size, dim, fault);
        out[i] = x[(outer * size + src) * width.d + col];
    }
}

template <typename T, int N>
struct alignas(sizeof(T) * N > 16 ? 16 : sizeof(T) * N) GatherPack {
    T lane[N];
};

// Each index is independent. Only combine the index loads and output store.
// For last-axis gathers a pack spans adjacent indices in the same outer row.
template <typename T, typename Idx, int N>
__global__ void k_gather_rows(
    const T* __restrict__ x, const GatherPack<Idx, N>* __restrict__ idx,
    GatherPack<T, N>* __restrict__ out, uint32_t count, uint32_t size,
    FastDivmod row, FastDivmod width, int dim, IndexFault* fault
) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const auto indices = idx[i];
        uint32_t rem, col = 0;
        const uint32_t outer = fast_divmod_u32(i, row, rem);
        // A zero width denotes the last-axis case.
        if (width.d) fast_divmod_u32(rem, width, col);
        const uint32_t inner = width.d ? width.d * N : 1;
        GatherPack<T, N> values;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const uint32_t src = fast_bounded_index<true>(indices.lane[j], size, dim, fault);
            values.lane[j] = x[(outer * size + src) * inner + (width.d ? col * N + j : 0)];
        }
        out[i] = values;
    }
}

template <typename T, typename Idx, int N>
static bool try_gather_rows(
    const void* x, const void* idx, void* out, uint32_t total, uint32_t size,
    uint32_t row, uint32_t inner, int dim, IndexFault* fault
) {
    const uint32_t span = inner == 1 ? row : inner;
    if (span % N || reinterpret_cast<uintptr_t>(idx) % alignof(GatherPack<Idx, N>) ||
        reinterpret_cast<uintptr_t>(out) % alignof(GatherPack<T, N>)) return false;
    k_gather_rows<T, Idx, N><<<grid_blocks(total / N), 256, 0, fast_ops_stream()>>>(
        static_cast<const T*>(x), static_cast<const GatherPack<Idx, N>*>(idx),
        static_cast<GatherPack<T, N>*>(out), total / N, size, make_fast_divmod(row / N),
        inner == 1 ? FastDivmod{} : make_fast_divmod(inner / N), dim, fault);
    return true;
}

template <typename Idx>
static bool dispatch_rows(
    const void* x, const void* idx, void* out, int64_t total, int64_t size,
    int64_t length, int64_t inner, int eb, int dim, IndexFault* fault, bool select
) {
    // Both the source and destination element offsets must fit before packing.
    if (!fault || total > UINT32_MAX || size <= 0 || size > UINT32_MAX / (total / length))
        return false;
    if (select) {
        const int bytes = row_pack_bytes(x, out, inner, eb);
        const int lanes = bytes / eb;
        if (!can_divmod(inner / lanes) || !can_divmod(length)) return false;
        const auto width = make_fast_divmod(inner / lanes);
        const auto len = make_fast_divmod(length);
        const uint32_t count = total / lanes;
        auto launch = [&](auto pack) {
            using Pack = decltype(pack);
            k_select_rows<<<grid_blocks(count), 256, 0, fast_ops_stream()>>>(
                static_cast<const Pack*>(x), static_cast<const Idx*>(idx),
                static_cast<Pack*>(out), count, uint32_t(size), width, len, dim, fault);
        };
        if (bytes == 16) launch(uint4{});
        else if (bytes == 8) launch(uint64_t{});
        else if (bytes == 4) launch(uint32_t{});
        else if (bytes == 2) launch(uint16_t{});
        else launch(uint8_t{});
    } else {
        if (!can_divmod(length * inner)) return false;
        auto launch = [&](auto elem) {
            using T = decltype(elem);
            const uint32_t row = length * inner;
            // For wide 32-bit rows, use pairs to keep more independent
            // source reads in flight. Last-axis packs still use four lanes.
            constexpr int wide = sizeof(T) == 8 ? 2 : 4;
            constexpr int narrow = sizeof(T) < 4 ? 4 : 2;
            if (wide != narrow && inner <= wide &&
                try_gather_rows<T, Idx, wide>(x, idx, out, total, size, row, inner, dim, fault)) return;
            if (try_gather_rows<T, Idx, narrow>(x, idx, out, total, size, row, inner, dim, fault)) return;
            try_gather_rows<T, Idx, 1>(x, idx, out, total, size, row, inner, dim, fault);
        };
        if (eb == 8) launch(uint64_t{});
        else if (eb == 4) launch(uint32_t{});
        else if (eb == 2) launch(uint16_t{});
        else launch(uint8_t{});
    }
    return true;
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

template <typename ElemT, typename IdxT>
__global__ void k_scatter_assign_scalar_t(
    const IdxT* __restrict__ idxp, ElemT fill_val, ElemT* __restrict__ out,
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
            out[o * x_dim + ti] = fill_val;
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
        out[o * x_di + ti * inner + inn] = fill_val;
    }
}

template <int DTYPE, typename IdxT, bool CHECK_SKIP = false>
__global__ void k_scatter_add_scalar_t(
    const IdxT* __restrict__ idxp, float fval, int32_t ival, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault, int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * idx_di;
    const float add_f = (DTYPE == 1 || DTYPE == 2) ? round_to_16f<DTYPE>(fval) : fval;
    if (inner == 1) {
        for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             pos < total;
             pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            int64_t o = pos / idx_dim;
            int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
            const int64_t dst_idx = o * x_dim + ti;
            if constexpr (CHECK_SKIP) {
                if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
            }
            if constexpr (DTYPE == 3) {
                atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(ival));
            } else {
                atomic_add_elem<DTYPE>(out, dst_idx, add_f);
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
        if constexpr (CHECK_SKIP) {
            if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        }
        if constexpr (DTYPE == 3) {
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(ival));
        } else {
            atomic_add_elem<DTYPE>(out, dst_idx, add_f);
        }
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_add_scalar_16f_edge_t(
    const IdxT* __restrict__ idxp, float fval, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int64_t skip_lo, int64_t skip_hi
) {
    __shared__ unsigned s_cnt_lo[8];
    __shared__ unsigned s_cnt_hi[8];
    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;
    const float add_f = round_to_16f<DTYPE>(fval);
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t o_lo = do_lo ? (skip_lo / x_di) : 0;
    const int64_t rem_lo = do_lo ? (skip_lo - o_lo * x_di) : 0;
    const int64_t ti_lo = do_lo ? (rem_lo / inner) : -1;
    const int64_t base_lo = o_lo * idx_di + (do_lo ? (rem_lo - ti_lo * inner) : 0);
    const int64_t o_hi = do_hi ? (skip_hi / x_di) : 0;
    const int64_t rem_hi = do_hi ? (skip_hi - o_hi * x_di) : 0;
    const int64_t ti_hi = do_hi ? (rem_hi / inner) : -1;
    const int64_t base_hi = o_hi * idx_di + (do_hi ? (rem_hi - ti_hi * inner) : 0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    unsigned local_lo = 0, local_hi = 0;
    for (int64_t k = tid; k < idx_dim; k += 256) {
        if (do_lo) {
            int64_t ti = static_cast<int64_t>(idxp[base_lo + k * inner]);
            if (ti < 0) ti += x_dim;
            if (ti == ti_lo) ++local_lo;
        }
        if (do_hi) {
            int64_t ti = static_cast<int64_t>(idxp[base_hi + k * inner]);
            if (ti < 0) ti += x_dim;
            if (ti == ti_hi) ++local_hi;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        local_lo += __shfl_down_sync(0xffffffffu, local_lo, d);
        local_hi += __shfl_down_sync(0xffffffffu, local_hi, d);
    }
    if (lane == 0) {
        s_cnt_lo[wid] = local_lo;
        s_cnt_hi[wid] = local_hi;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned tot_lo = 0, tot_hi = 0;
        for (int w = 0; w < 8; ++w) {
            tot_lo += s_cnt_lo[w];
            tot_hi += s_cnt_hi[w];
        }
        if (do_lo && tot_lo > 0) {
            float cur = load_elem_f32<DTYPE>(out, skip_lo);
            for (unsigned i = 0; i < tot_lo; ++i) cur = round_to_16f<DTYPE>(cur + add_f);
            store_elem_f32<DTYPE>(out, skip_lo, cur);
        }
        if (do_hi && tot_hi > 0) {
            float cur = load_elem_f32<DTYPE>(out, skip_hi);
            for (unsigned i = 0; i < tot_hi; ++i) cur = round_to_16f<DTYPE>(cur + add_f);
            store_elem_f32<DTYPE>(out, skip_hi, cur);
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


// Adds FP32-accumulated deltas (a0, a1) directly into an aligned 16-bit pair
// in FP32 before narrowing, avoiding intermediate FP16/BF16 overflow and
// catastrophic cancellation when merging duplicate contributions.
template <int DTYPE>
__device__ __forceinline__ void atomic_add_pair_16f_f32cas(void* base, int64_t pair_idx, float a0, float a1) {
    unsigned int* addr = static_cast<unsigned int*>(base) + pair_idx;
    unsigned int old = atomic_load_relaxed_u32(addr), assumed;
    do {
        assumed = old;
        float o0, o1;
        unpack_pair_16f<DTYPE == 2>(assumed, o0, o1);
        unsigned int next = pack_pair_16f<DTYPE == 2>(o0 + a0, o1 + a1);
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
}

template <int DTYPE>
__device__ __forceinline__ void atomic_add_pair_16f(void* base, int64_t pair_idx, float a0, float a1) {
    if constexpr (DTYPE == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t h0 = f32_to_fp16_bits(a0);
        uint16_t h1 = f32_to_fp16_bits(a1);
        if ((isfinite(a0) && fp16_bits_to_f32(h0) != a0) ||
            (isfinite(a1) && fp16_bits_to_f32(h1) != a1)) {
            atomic_add_pair_16f_f32cas<1>(base, pair_idx, a0, a1);
        } else {
            uint32_t packed = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            __half2 h2;
            memcpy(&h2, &packed, sizeof(h2));
            atomicAdd(static_cast<__half2*>(base) + pair_idx, h2);
        }
#else
        atomic_add_pair_16f_f32cas<1>(base, pair_idx, a0, a1);
#endif
    } else if constexpr (DTYPE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if ((isfinite(a0) && ((__float_as_uint(a0) & 0xffffu) != 0u)) ||
            (isfinite(a1) && ((__float_as_uint(a1) & 0xffffu) != 0u))) {
            atomic_add_pair_16f_f32cas<2>(base, pair_idx, a0, a1);
        } else {
            uint32_t packed = pack_pair_16f<true>(a0, a1);
            __nv_bfloat162 b2;
            memcpy(&b2, &packed, sizeof(b2));
            atomicAdd(static_cast<__nv_bfloat162*>(base) + pair_idx, b2);
        }
#else
        atomic_add_pair_16f_f32cas<2>(base, pair_idx, a0, a1);
#endif
    }
}

template <int DTYPE>
__device__ __forceinline__ void atomic_add_raw_pair_16f(void* base, int64_t didx, uint32_t pair) {
    if constexpr (DTYPE == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __half2 h2;
        memcpy(&h2, &pair, sizeof(h2));
        atomicAdd(static_cast<__half2*>(base) + didx, h2);
#else
        float f0, f1;
        unpack_pair_16f<false>(pair, f0, f1);
        atomic_add_pair_16f_f32cas<1>(base, didx, f0, f1);
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 b2;
        memcpy(&b2, &pair, sizeof(b2));
        atomicAdd(static_cast<__nv_bfloat162*>(base) + didx, b2);
#else
        float f0, f1;
        unpack_pair_16f<true>(pair, f0, f1);
        atomic_add_pair_16f_f32cas<2>(base, didx, f0, f1);
#endif
    }
}

// Chunk-local duplicate-aggregating FP16/BF16 index_add kernel (inner >= 64, idx_len >= 16).
// Each CTA processes one (o, chunk) of r_chunk <= 128 rows across 64 column lanes (VEC2=true
// handles 128 elements/tile via 32-bit packed loads and atomics; VEC2=false handles scalar
// or unaligned/odd-sized outputs with CHECK_BOUNDARY skipping edge slots handled by
// k_index_add_16f_edge_t). A 512-entry shared hash probe triggers bitonic sort + run-length
// FP32 accumulation whenever >= 5 rows in the chunk map to the same hash bucket, reducing
// per-target atomic contention and narrow-precision rounding error locally within each
// r_chunk-row chunk (not across chunks). Non-finite chunk subtotals fall back per-lane to
// element-by-element atomic adds so finite cancellation results never regress to +/-Inf.
template <int DTYPE, typename IdxT, bool VEC2, bool CHECK_BOUNDARY = false>
__global__ __launch_bounds__(256, 4) void k_index_add_chunk_agg_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    float alpha_f, int r_chunk, int dim, IndexFault* fault,
    int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    static_assert(!CHECK_BOUNDARY || !VEC2, "CHECK_BOUNDARY requires scalar VEC2=false");
    __shared__ uint32_t s_orig_ti[128];
    __shared__ uint32_t s_ti[128];
    __shared__ uint16_t s_row[128];
    __shared__ uint16_t s_run_start[129];
    union Scratch {
        int hash[512];
        struct {
            float c0[4][64];
            float c1[4][64];
        } red;
    };
    __shared__ Scratch smem;
    __shared__ int s_warp_cnt[4];
    __shared__ int s_hot_dup;
    __shared__ int s_n_runs;

    const int tid = threadIdx.x;
    const int lane_r = tid >> 6;
    const int c_off = tid & 63;
    const int64_t vec_cols = VEC2 ? (inner >> 1) : inner;
    const int64_t n_chunks = (idx_len + r_chunk - 1) / r_chunk;
    const int64_t total_work = outer * n_chunks;
    const bool has_alpha = (alpha_f != 1.0f);

    for (int64_t work = blockIdx.y; work < total_work; work += gridDim.y) {
        const int64_t o = work / n_chunks;
        const int64_t chunk = work - o * n_chunks;
        const int64_t r0 = chunk * r_chunk;
        const int cnt = static_cast<int>(
            (idx_len - r0 < r_chunk) ? (idx_len - r0) : static_cast<int64_t>(r_chunk));
        const int64_t dst_outer_base = o * x_dim * vec_cols;

        if (tid < cnt) {
            const int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[r0 + tid]), x_dim, dim, fault);
            s_orig_ti[tid] = static_cast<uint32_t>(ti);
        }
        smem.hash[tid] = 0;
        smem.hash[tid + 256] = 0;
        if (tid == 0) s_hot_dup = 0;
        __syncthreads();

        if (tid < cnt) {
            const uint32_t h = (s_orig_ti[tid] * 2654435761u) >> 23;
            if (atomicAdd(&smem.hash[h], 1) == 4) {
                atomicExch(&s_hot_dup, 1);
            }
        }
        __syncthreads();

        const int hot_dup = s_hot_dup;
        int n_runs = 0;
        if (hot_dup && cnt >= 2) {
            int sort_n = 1;
            while (sort_n < cnt) sort_n <<= 1;
            if (tid < sort_n) {
                if (tid < cnt) {
                    s_ti[tid] = s_orig_ti[tid];
                    s_row[tid] = static_cast<uint16_t>(tid);
                } else {
                    s_ti[tid] = 0xffffffffu;
                    s_row[tid] = 0xffffu;
                }
            }
            __syncthreads();

            const int half = sort_n >> 1;
            for (int k = 2; k <= sort_n; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    if (tid < half) {
                        const int mask = j - 1;
                        const int lo = ((tid & ~mask) << 1) + (tid & mask);
                        const int hi = lo + j;
                        const uint32_t a = s_ti[lo];
                        const uint32_t b = s_ti[hi];
                        const uint16_t ra = s_row[lo];
                        const uint16_t rb = s_row[hi];
                        const bool asc = ((lo & k) == 0);
                        const bool swap = (a != b) ? (asc ? (a > b) : (a < b))
                                                   : (asc ? (ra > rb) : (ra < rb));
                        if (swap) {
                            s_ti[lo] = b;
                            s_ti[hi] = a;
                            s_row[lo] = rb;
                            s_row[hi] = ra;
                        }
                    }
                    __syncthreads();
                }
            }

            if (tid < 128) {
                const int w = tid >> 5;
                const int lane = tid & 31;
                const bool is_start = (tid < cnt) && (tid == 0 || s_ti[tid] != s_ti[tid - 1]);
                const unsigned m = __ballot_sync(0xffffffffu, is_start);
                if (lane == 0) s_warp_cnt[w] = __popc(m);
            }
            __syncthreads();
            if (tid < 128) {
                const int w = tid >> 5;
                const int lane = tid & 31;
                const bool is_start = (tid < cnt) && (tid == 0 || s_ti[tid] != s_ti[tid - 1]);
                const unsigned m = __ballot_sync(0xffffffffu, is_start);
                if (is_start) {
                    int off = 0;
                    if (w > 0) off += s_warp_cnt[0];
                    if (w > 1) off += s_warp_cnt[1];
                    if (w > 2) off += s_warp_cnt[2];
                    off += __popc(m & ((1u << lane) - 1u));
                    s_run_start[off] = static_cast<uint16_t>(tid);
                }
            }
            if (tid == 0) {
                const int nr = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
                s_n_runs = nr;
                s_run_start[nr] = static_cast<uint16_t>(cnt);
            }
            __syncthreads();
            n_runs = s_n_runs;
        }

        const int64_t src_chunk_base = (o * idx_len + r0) * vec_cols;

        for (int64_t col_base = static_cast<int64_t>(blockIdx.x) * 64;
             col_base < vec_cols;
             col_base += static_cast<int64_t>(gridDim.x) * 64) {
            const int64_t col = col_base + c_off;
            const bool col_valid = (col < vec_cols);
            const int64_t src_col = src_chunk_base + col;
            const int64_t dst_col = dst_outer_base + col;

            if (!hot_dup || n_runs == 0) {
                if (col_valid) {
                    #pragma unroll 1
                    for (int i = lane_r; i < cnt; i += 4) {
                        const uint32_t ti = s_orig_ti[i];
                        const int64_t sidx = src_col + static_cast<int64_t>(i) * vec_cols;
                        const int64_t didx = dst_col + static_cast<int64_t>(ti) * vec_cols;
                        if constexpr (VEC2) {
                            uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                            if (has_alpha) {
                                float f0, f1;
                                unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                atomic_add_pair_16f<DTYPE>(out, didx, f0 * alpha_f, f1 * alpha_f);
                            } else {
                                atomic_add_raw_pair_16f<DTYPE>(out, didx, pair);
                            }
                        } else {
                            if constexpr (CHECK_BOUNDARY) {
                                if (didx == skip_lo || didx == skip_hi) continue;
                            }
                            float v = load_elem_f32<DTYPE>(srcp, sidx);
                            if (has_alpha) {
                                atomic_add_elem<DTYPE, true>(out, didx, v * alpha_f);
                            } else {
                                atomic_add_elem<DTYPE, false>(out, didx, v);
                            }
                        }
                    }
                }
            } else if (CHECK_BOUNDARY || n_runs >= 4) {
                if (col_valid) {
                    #pragma unroll 1
                    for (int r = lane_r; r < n_runs; r += 4) {
                        const int rs = static_cast<int>(s_run_start[r]);
                        const uint32_t ti = s_ti[rs];
                        const int re = static_cast<int>(s_run_start[r + 1]);
                        const int64_t didx = dst_col + static_cast<int64_t>(ti) * vec_cols;
                        if constexpr (VEC2) {
                            if (re - rs == 1) {
                                const int64_t sidx = src_col + static_cast<int64_t>(s_row[rs]) * vec_cols;
                                uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                if (has_alpha) {
                                    float f0, f1;
                                    unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                    atomic_add_pair_16f<DTYPE>(out, didx, f0 * alpha_f, f1 * alpha_f);
                                } else {
                                    atomic_add_raw_pair_16f<DTYPE>(out, didx, pair);
                                }
                            } else {
                                float acc0 = 0.0f, acc1 = 0.0f;
                                #pragma unroll 1
                                for (int i = rs; i < re; ++i) {
                                    const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                    uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                    float f0, f1;
                                    unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                    if (has_alpha) { f0 = __fmul_rn(f0, alpha_f); f1 = __fmul_rn(f1, alpha_f); }
                                    acc0 = __fadd_rn(acc0, f0);
                                    acc1 = __fadd_rn(acc1, f1);
                                }
                                if (isfinite(acc0) && isfinite(acc1)) {
                                    atomic_add_pair_16f_f32cas<DTYPE>(out, didx, acc0, acc1);
                                } else {
                                    if (isfinite(acc0)) {
                                        atomic_add_scalar_16f_f32cas<DTYPE>(out, didx * 2, acc0);
                                    } else {
                                        #pragma unroll 1
                                        for (int i = rs; i < re; ++i) {
                                            const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                            uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                            float f0, f1;
                                            unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                            if (has_alpha) f0 *= alpha_f;
                                            atomic_add_elem<DTYPE>(out, didx * 2, f0);
                                        }
                                    }
                                    if (isfinite(acc1)) {
                                        atomic_add_scalar_16f_f32cas<DTYPE>(out, didx * 2 + 1, acc1);
                                    } else {
                                        #pragma unroll 1
                                        for (int i = rs; i < re; ++i) {
                                            const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                            uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                            float f0, f1;
                                            unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                            if (has_alpha) f1 *= alpha_f;
                                            atomic_add_elem<DTYPE>(out, didx * 2 + 1, f1);
                                        }
                                    }
                                }
                            }
                        } else {
                            if constexpr (CHECK_BOUNDARY) {
                                if (didx == skip_lo || didx == skip_hi) continue;
                            }
                            if (re - rs == 1) {
                                const int64_t sidx = src_col + static_cast<int64_t>(s_row[rs]) * vec_cols;
                                float v = load_elem_f32<DTYPE>(srcp, sidx);
                                if (has_alpha) {
                                    atomic_add_elem<DTYPE, true>(out, didx, v * alpha_f);
                                } else {
                                    atomic_add_elem<DTYPE, false>(out, didx, v);
                                }
                            } else {
                                float acc = 0.0f;
                                #pragma unroll 1
                                for (int i = rs; i < re; ++i) {
                                    const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                    float v = load_elem_f32<DTYPE>(srcp, sidx);
                                    if (has_alpha) v = __fmul_rn(v, alpha_f);
                                    acc = __fadd_rn(acc, v);
                                }
                                if (isfinite(acc)) {
                                    atomic_add_scalar_16f_f32cas<DTYPE>(out, didx, acc);
                                } else {
                                    #pragma unroll 1
                                    for (int i = rs; i < re; ++i) {
                                        const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                        float v = load_elem_f32<DTYPE>(srcp, sidx);
                                        if (has_alpha) v *= alpha_f;
                                        atomic_add_elem<DTYPE>(out, didx, v);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int r = 0; r < n_runs; ++r) {
                    const int rs = static_cast<int>(s_run_start[r]);
                    const uint32_t ti = s_ti[rs];
                    const int re = static_cast<int>(s_run_start[r + 1]);
                    const int64_t didx = dst_col + static_cast<int64_t>(ti) * vec_cols;
                    if constexpr (VEC2) {
                        float acc0 = 0.0f, acc1 = 0.0f;
                        if (col_valid) {
                            #pragma unroll 1
                            for (int i = rs + lane_r; i < re; i += 4) {
                                const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                float f0, f1;
                                unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                if (has_alpha) { f0 = __fmul_rn(f0, alpha_f); f1 = __fmul_rn(f1, alpha_f); }
                                acc0 = __fadd_rn(acc0, f0);
                                acc1 = __fadd_rn(acc1, f1);
                            }
                        }
                        smem.red.c0[lane_r][c_off] = acc0;
                        smem.red.c1[lane_r][c_off] = acc1;
                        __syncthreads();
                        if (lane_r == 0 && col_valid) {
                            const float s0 = smem.red.c0[0][c_off] + smem.red.c0[1][c_off]
                                           + smem.red.c0[2][c_off] + smem.red.c0[3][c_off];
                            const float s1 = smem.red.c1[0][c_off] + smem.red.c1[1][c_off]
                                           + smem.red.c1[2][c_off] + smem.red.c1[3][c_off];
                            if (re - rs == 1) {
                                atomic_add_pair_16f<DTYPE>(out, didx, s0, s1);
                            } else if (isfinite(s0) && isfinite(s1)) {
                                atomic_add_pair_16f_f32cas<DTYPE>(out, didx, s0, s1);
                            } else {
                                if (isfinite(s0)) {
                                    atomic_add_scalar_16f_f32cas<DTYPE>(out, didx * 2, s0);
                                } else {
                                    #pragma unroll 1
                                    for (int i = rs; i < re; ++i) {
                                        const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                        uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                        float f0, f1;
                                        unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                        if (has_alpha) f0 *= alpha_f;
                                        atomic_add_elem<DTYPE>(out, didx * 2, f0);
                                    }
                                }
                                if (isfinite(s1)) {
                                    atomic_add_scalar_16f_f32cas<DTYPE>(out, didx * 2 + 1, s1);
                                } else {
                                    #pragma unroll 1
                                    for (int i = rs; i < re; ++i) {
                                        const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                        uint32_t pair = static_cast<const uint32_t*>(srcp)[sidx];
                                        float f0, f1;
                                        unpack_pair_16f<DTYPE == 2>(pair, f0, f1);
                                        if (has_alpha) f1 *= alpha_f;
                                        atomic_add_elem<DTYPE>(out, didx * 2 + 1, f1);
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    } else {
                        const bool write_valid = col_valid && (!CHECK_BOUNDARY || (didx != skip_lo && didx != skip_hi));
                        float acc = 0.0f;
                        if (write_valid) {
                            #pragma unroll 1
                            for (int i = rs + lane_r; i < re; i += 4) {
                                const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                float v = load_elem_f32<DTYPE>(srcp, sidx);
                                if (has_alpha) v = __fmul_rn(v, alpha_f);
                                acc = __fadd_rn(acc, v);
                            }
                        }
                        smem.red.c0[lane_r][c_off] = acc;
                        __syncthreads();
                        if (lane_r == 0 && write_valid) {
                            const float s0 = smem.red.c0[0][c_off] + smem.red.c0[1][c_off]
                                           + smem.red.c0[2][c_off] + smem.red.c0[3][c_off];
                            if (re - rs == 1) {
                                atomic_add_elem<DTYPE>(out, didx, s0);
                            } else if (isfinite(s0)) {
                                atomic_add_scalar_16f_f32cas<DTYPE>(out, didx, s0);
                            } else {
                                #pragma unroll 1
                                for (int i = rs; i < re; ++i) {
                                    const int64_t sidx = src_col + static_cast<int64_t>(s_row[i]) * vec_cols;
                                    float v = load_elem_f32<DTYPE>(srcp, sidx);
                                    if (has_alpha) v *= alpha_f;
                                    atomic_add_elem<DTYPE>(out, didx, v);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }

        if (work + static_cast<int64_t>(gridDim.y) < total_work) {
            __syncthreads();
        }
    }
}

// FastDivmod + printf-free mapped-fault scatter/scatter_add/index_add kernels.
template <typename ElemT, typename IdxT, int N>
__global__ __launch_bounds__(256) void k_scatter_assign_lastdim_vec_t(
    const GatherPack<IdxT, N>* __restrict__ idxp,
    const GatherPack<ElemT, N>* __restrict__ srcp,
    ElemT* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim_n,
    int dim, IndexFault* fault
) {
    const int64_t col_n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col_n >= idx_dim_n) return;
    for (int64_t o = static_cast<int64_t>(blockIdx.y); o < outer; o += static_cast<int64_t>(gridDim.y)) {
        const int64_t p = o * idx_dim_n + col_n;
        const auto ids = idxp[p];
        const auto vals = srcp[p];
        ElemT* dst_row = out + o * x_dim;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const int64_t ti = fast_bounded_index<true>(static_cast<int64_t>(ids.lane[j]), x_dim, dim, fault);
            dst_row[ti] = vals.lane[j];
        }
    }
}

template <int DTYPE, typename IdxT, int N, bool CHECK_BOUNDARY = false>
__global__ __launch_bounds__(256) void k_scatter_add_lastdim_vec_t(
    const GatherPack<IdxT, N>* __restrict__ idxp,
    const void* __restrict__ srcp,
    void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim_n,
    int dim, IndexFault* fault,
    int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    const int64_t col_n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col_n >= idx_dim_n) return;
    using RawT = typename std::conditional<DTYPE == 0, float,
                 typename std::conditional<DTYPE == 3, int32_t, uint16_t>::type>::type;
    const auto* src_v = static_cast<const GatherPack<RawT, N>*>(srcp);
    for (int64_t o = static_cast<int64_t>(blockIdx.y); o < outer; o += static_cast<int64_t>(gridDim.y)) {
        const int64_t p = o * idx_dim_n + col_n;
        const auto ids = idxp[p];
        const auto raw = src_v[p];
        const int64_t base = o * x_dim;
        int64_t tis[N];
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            tis[j] = fast_bounded_index<true>(static_cast<int64_t>(ids.lane[j]), x_dim, dim, fault);
        }
        if constexpr (DTYPE == 3) {
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                atomicAdd(static_cast<int*>(out) + base + tis[j], static_cast<int>(raw.lane[j]));
            }
        } else if constexpr (DTYPE == 0) {
            // FP32 atomics have native L2 coalescing; emit individually to avoid
            // intermediate subtotal overflow/cancellation across matching lanes.
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                atomicAdd(static_cast<float*>(out) + base + tis[j], raw.lane[j]);
            }
        } else {
            float vals[N];
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                if constexpr (DTYPE == 1) vals[j] = fp16_bits_to_f32(raw.lane[j]);
                else vals[j] = bf16_bits_to_f32(raw.lane[j]);
            }
            if constexpr (CHECK_BOUNDARY) {
                // Boundary-split launches disable pack-local FP32 merging while retaining
                // vectorized loads so interior elements and k_scatter_add_16f_edge_t obey
                // identical per-element narrow rounding semantics.
                #pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int64_t dst_idx = base + tis[j];
                    if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
                    atomic_add_elem<DTYPE, false>(out, dst_idx, vals[j]);
                }
            } else {
                // Combine any matching targets within a pack in FP32 registers and
                // apply merged updates via FP32-CAS (falling back to per-lane updates
                // if the FP32 subtotal itself overflows).
                unsigned done_mask = 0u;
                #pragma unroll
                for (int j = 0; j < N; ++j) {
                    if (done_mask & (1u << j)) continue;
                    const int64_t ti = tis[j];
                    float acc = vals[j];
                    int count = 1;
                    #pragma unroll
                    for (int k = j + 1; k < N; ++k) {
                        if (!(done_mask & (1u << k)) && tis[k] == ti) {
                            acc += vals[k];
                            ++count;
                            done_mask |= (1u << k);
                        }
                    }
                    if (count == 1) {
                        atomic_add_elem<DTYPE, false>(out, base + ti, acc);
                    } else if (isfinite(acc)) {
                        atomic_add_scalar_16f_f32cas<DTYPE>(out, base + ti, acc);
                    } else {
                        atomic_add_elem<DTYPE, false>(out, base + ti, vals[j]);
                        #pragma unroll
                        for (int k = j + 1; k < N; ++k) {
                            if (tis[k] == ti) {
                                atomic_add_elem<DTYPE, false>(out, base + ti, vals[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename ElemT, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_assign_fast_t(
    const IdxT* __restrict__ idxp, const ElemT* __restrict__ srcp, ElemT* __restrict__ out,
    uint32_t total, uint32_t x_dim, FastDivmod idx_di_dm, FastDivmod inner_dm,
    int dim, IndexFault* fault
) {
    const uint32_t inner = inner_dm.d;
    const int64_t x_di = static_cast<int64_t>(x_dim) * static_cast<int64_t>(inner);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t pos64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos64 < static_cast<uint64_t>(total);
         pos64 += stride) {
        const uint32_t pos = static_cast<uint32_t>(pos64);
        uint32_t rem = 0, inn = 0;
        const uint32_t o = fast_divmod_u32(pos, idx_di_dm, rem);
        if (inner > 1) fast_divmod_u32(rem, inner_dm, inn);
        const int64_t ti = fast_bounded_index<true>(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        const int64_t dst_idx = static_cast<int64_t>(o) * x_di + ti * static_cast<int64_t>(inner) + inn;
        out[dst_idx] = srcp[pos];
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_add_fast_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    uint32_t total, uint32_t x_dim, FastDivmod idx_di_dm, FastDivmod inner_dm,
    int dim, IndexFault* fault
) {
    const uint32_t inner = inner_dm.d;
    const int64_t x_di = static_cast<int64_t>(x_dim) * static_cast<int64_t>(inner);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t pos64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos64 < static_cast<uint64_t>(total);
         pos64 += stride) {
        const uint32_t pos = static_cast<uint32_t>(pos64);
        uint32_t rem = 0, inn = 0;
        const uint32_t o = fast_divmod_u32(pos, idx_di_dm, rem);
        if (inner > 1) fast_divmod_u32(rem, inner_dm, inn);
        const int64_t ti = fast_bounded_index<true>(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        const int64_t dst_idx = static_cast<int64_t>(o) * x_di + ti * static_cast<int64_t>(inner) + inn;
        if constexpr (DTYPE == 3) {
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(static_cast<const int32_t*>(srcp)[pos]));
        } else {
            atomic_add_elem<DTYPE>(out, dst_idx, load_elem_f32<DTYPE>(srcp, pos));
        }
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_index_add_fast_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    uint32_t total, uint32_t x_dim, FastDivmod src_di_dm, FastDivmod inner_dm,
    double alpha, int dim, IndexFault* fault
) {
    const uint32_t inner = inner_dm.d;
    const int64_t x_di = static_cast<int64_t>(x_dim) * static_cast<int64_t>(inner);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t pos64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos64 < static_cast<uint64_t>(total);
         pos64 += stride) {
        const uint32_t pos = static_cast<uint32_t>(pos64);
        uint32_t rem = 0, inn = 0;
        const uint32_t o = fast_divmod_u32(pos, src_di_dm, rem);
        const uint32_t k = (inner > 1) ? fast_divmod_u32(rem, inner_dm, inn) : rem;
        const int64_t ti = fast_bounded_index<true>(static_cast<int64_t>(idxp[k]), x_dim, dim, fault);
        const int64_t dst_idx = static_cast<int64_t>(o) * x_di + ti * static_cast<int64_t>(inner) + inn;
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

// Returns true iff every 16-bit element in [out, out + 2 * total_out_elems)
// has its enclosing 4-byte aligned word strictly inside the allocation.
// When false, skip_lo (0) and/or skip_hi (total_out_elems - 1) identify the
// 1-2 boundary elements handled via exact 16-bit load/store reduction so
// 32-bit aligned atomicCAS never touches bytes outside [out, out + 2*N),
// regardless of compiled PTX architecture (sm_52..sm_90) or allocator padding.
static inline bool is_16f_32bit_cas_in_bounds(
    const void* out, int64_t total_out_elems, int64_t& skip_lo, int64_t& skip_hi
) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(out);
    const uintptr_t b = a + static_cast<uintptr_t>(total_out_elems) * 2u;
    skip_lo = ((a & 3u) != 0 && total_out_elems > 0) ? 0 : -1;
    skip_hi = ((b & 3u) != 0 && total_out_elems > 0) ? (total_out_elems - 1) : -1;
    return skip_lo < 0 && skip_hi < 0;
}

template <int DTYPE, typename IdxT>
__global__ void k_scatter_add_16f_interior_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int64_t skip_lo, int64_t skip_hi, int dim, IndexFault* fault
) {
    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * idx_di;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t o = pos / idx_di;
        const int64_t rem = pos - o * idx_di;
        const int64_t inn = (inner == 1) ? 0 : (rem % inner);
        const int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[pos]), x_dim, dim, fault);
        const int64_t dst_idx = o * x_di + ti * inner + inn;
        if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        atomic_add_elem<DTYPE>(out, dst_idx, load_elem_f32<DTYPE>(srcp, pos));
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_add_16f_edge_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int64_t skip_lo, int64_t skip_hi
) {
    __shared__ float s_val_lo[256];
    __shared__ float s_val_hi[256];
    __shared__ unsigned s_wmask_lo[8];
    __shared__ unsigned s_wmask_hi[8];

    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;

    const int64_t idx_di = idx_dim * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t o_lo = do_lo ? (skip_lo / x_di) : 0;
    const int64_t rem_lo = do_lo ? (skip_lo - o_lo * x_di) : 0;
    const int64_t ti_lo = do_lo ? (rem_lo / inner) : -1;
    const int64_t inn_lo = do_lo ? (rem_lo - ti_lo * inner) : 0;
    const int64_t base_lo = o_lo * idx_di + inn_lo;

    const int64_t o_hi = do_hi ? (skip_hi / x_di) : 0;
    const int64_t rem_hi = do_hi ? (skip_hi - o_hi * x_di) : 0;
    const int64_t ti_hi = do_hi ? (rem_hi / inner) : -1;
    const int64_t inn_hi = do_hi ? (rem_hi - ti_hi * inner) : 0;
    const int64_t base_hi = o_hi * idx_di + inn_hi;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float cur_lo = 0.0f, cur_hi = 0.0f;
    bool touched_lo = false, touched_hi = false;

    for (int64_t k0 = 0; k0 < idx_dim; k0 += 256) {
        const int64_t k = k0 + tid;
        bool h_lo = false, h_hi = false;
        if (k < idx_dim) {
            if (do_lo) {
                const int64_t pos = base_lo + k * inner;
                int64_t ti = static_cast<int64_t>(idxp[pos]);
                if (ti < 0) ti += x_dim;
                if (ti == ti_lo) {
                    s_val_lo[tid] = load_elem_f32<DTYPE>(srcp, pos);
                    h_lo = true;
                }
            }
            if (do_hi) {
                const int64_t pos = base_hi + k * inner;
                int64_t ti = static_cast<int64_t>(idxp[pos]);
                if (ti < 0) ti += x_dim;
                if (ti == ti_hi) {
                    s_val_hi[tid] = load_elem_f32<DTYPE>(srcp, pos);
                    h_hi = true;
                }
            }
        }
        const unsigned m_lo = __ballot_sync(0xffffffffu, h_lo);
        const unsigned m_hi = __ballot_sync(0xffffffffu, h_hi);
        if (lane == 0) {
            s_wmask_lo[wid] = m_lo;
            s_wmask_hi[wid] = m_hi;
        }
        __syncthreads();
        if (tid == 0) {
            if (do_lo) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_lo[w];
                    while (m) {
                        if (!touched_lo) { cur_lo = load_elem_f32<DTYPE>(out, skip_lo); touched_lo = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_lo = round_to_16f<DTYPE>(cur_lo + s_val_lo[(w << 5) + ln]);
                    }
                }
            }
            if (do_hi) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_hi[w];
                    while (m) {
                        if (!touched_hi) { cur_hi = load_elem_f32<DTYPE>(out, skip_hi); touched_hi = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_hi = round_to_16f<DTYPE>(cur_hi + s_val_hi[(w << 5) + ln]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (touched_lo) store_elem_f32<DTYPE>(out, skip_lo, cur_lo);
        if (touched_hi) store_elem_f32<DTYPE>(out, skip_hi, cur_hi);
    }
}

template <int DTYPE, typename IdxT>
__global__ void k_index_add_16f_interior_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner, double alpha,
    int64_t skip_lo, int64_t skip_hi, int dim, IndexFault* fault
) {
    const int64_t src_di = idx_len * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t total = outer * src_di;
    const float alpha_f = static_cast<float>(alpha);
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t o = pos / src_di;
        const int64_t rem = pos - o * src_di;
        const int64_t k = rem / inner;
        const int64_t inn = rem - k * inner;
        const int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[k]), x_dim, dim, fault);
        const int64_t dst_idx = o * x_di + ti * inner + inn;
        if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        atomic_add_elem<DTYPE>(out, dst_idx, load_elem_f32<DTYPE>(srcp, pos) * alpha_f);
    }
}

// Boundary-slot complement for FP16/BF16 contiguous index_add when the output
// buffer has an odd element count or 2-byte misalignment. Mirrors the local
// accumulation policy of its paired interior kernel:
//   - r_chunk > 0: paired with k_index_add_chunk_agg_t<..., CHECK_BOUNDARY=true>
//     (identical r_chunk tiles, 512-slot hash probe == 4, identical ascending-row
//     left-to-right FP32 reduction when hot_dup && n_hits >= 2, identical isfinite
//     check, and ascending-row per-element narrow replay otherwise). Across
//     multiple chunks, independent block atomics on interior lanes may still
//     commit in arbitrary block order.
//   - r_chunk == 0: paired with k_index_add_16f_interior_t (per-element narrow
//     accumulation matching interior atomic_add_elem<DTYPE>).
template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256, 1) void k_index_add_16f_edge_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner, float alpha_f,
    int64_t skip_lo, int64_t skip_hi, int r_chunk = 0
) {
    __shared__ int s_hash[512];
    __shared__ float s_val_lo[256];
    __shared__ float s_val_hi[256];
    __shared__ unsigned s_wmask_lo[8];
    __shared__ unsigned s_wmask_hi[8];
    __shared__ int s_hot_dup;

    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;

    const int64_t src_di = idx_len * inner;
    const int64_t x_di = x_dim * inner;
    const int64_t o_lo = do_lo ? (skip_lo / x_di) : 0;
    const int64_t rem_lo = do_lo ? (skip_lo - o_lo * x_di) : 0;
    const int64_t ti_lo = do_lo ? (rem_lo / inner) : -1;
    const int64_t inn_lo = do_lo ? (rem_lo - ti_lo * inner) : 0;

    const int64_t o_hi = do_hi ? (skip_hi / x_di) : 0;
    const int64_t rem_hi = do_hi ? (skip_hi - o_hi * x_di) : 0;
    const int64_t ti_hi = do_hi ? (rem_hi / inner) : -1;
    const int64_t inn_hi = do_hi ? (rem_hi - ti_hi * inner) : 0;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool has_alpha = (alpha_f != 1.0f);
    float cur_lo = 0.0f, cur_hi = 0.0f;
    bool touched_lo = false, touched_hi = false;

    if (r_chunk > 0) {
        for (int64_t r0 = 0; r0 < idx_len; r0 += r_chunk) {
            const int cnt = static_cast<int>(
                (idx_len - r0 < r_chunk) ? (idx_len - r0) : static_cast<int64_t>(r_chunk));
            s_hash[tid] = 0;
            s_hash[tid + 256] = 0;
            if (tid == 0) s_hot_dup = 0;
            __syncthreads();

            bool h_lo = false, h_hi = false;
            if (tid < cnt) {
                int64_t ti = static_cast<int64_t>(idxp[r0 + tid]);
                if (ti < 0) ti += x_dim;
                if (ti >= 0 && ti < x_dim) {
                    const uint32_t h = (static_cast<uint32_t>(ti) * 2654435761u) >> 23;
                    if (atomicAdd(&s_hash[h], 1) == 4) {
                        atomicExch(&s_hot_dup, 1);
                    }
                    if (do_lo && ti == ti_lo) {
                        float v = load_elem_f32<DTYPE>(srcp, o_lo * src_di + (r0 + tid) * inner + inn_lo);
                        s_val_lo[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_lo = true;
                    }
                    if (do_hi && ti == ti_hi) {
                        float v = load_elem_f32<DTYPE>(srcp, o_hi * src_di + (r0 + tid) * inner + inn_hi);
                        s_val_hi[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_hi = true;
                    }
                }
            }
            if (tid < 128) {
                const unsigned m_lo = __ballot_sync(0xffffffffu, h_lo);
                const unsigned m_hi = __ballot_sync(0xffffffffu, h_hi);
                if (lane == 0) {
                    s_wmask_lo[wid] = m_lo;
                    s_wmask_hi[wid] = m_hi;
                }
            }
            __syncthreads();

            if (tid == 0) {
                const int hot_dup = s_hot_dup;
                auto apply_chunk = [&](float& cur, bool& touched, int64_t target,
                                       const unsigned* wmask, const float* s_val) {
                    const int n_hits = __popc(wmask[0]) + __popc(wmask[1])
                                     + __popc(wmask[2]) + __popc(wmask[3]);
                    if (n_hits == 0) return;
                    if (!touched) { cur = load_elem_f32<DTYPE>(out, target); touched = true; }
                    if (hot_dup && n_hits >= 2) {
                        float csum = 0.0f;
                        for (int w = 0; w < 4; ++w) {
                            unsigned m = wmask[w];
                            while (m) {
                                int ln = __ffs(m) - 1;
                                m &= m - 1;
                                csum = __fadd_rn(csum, s_val[(w << 5) + ln]);
                            }
                        }
                        if (isfinite(csum)) {
                            cur = round_to_16f<DTYPE>(cur + csum);
                            return;
                        }
                    }
                    for (int w = 0; w < 4; ++w) {
                        unsigned m = wmask[w];
                        while (m) {
                            int ln = __ffs(m) - 1;
                            m &= m - 1;
                            cur = round_to_16f<DTYPE>(cur + s_val[(w << 5) + ln]);
                        }
                    }
                };
                if (do_lo) apply_chunk(cur_lo, touched_lo, skip_lo, s_wmask_lo, s_val_lo);
                if (do_hi) apply_chunk(cur_hi, touched_hi, skip_hi, s_wmask_hi, s_val_hi);
            }
            __syncthreads();
        }
    } else {
        for (int64_t r0 = 0; r0 < idx_len; r0 += 256) {
            const int64_t k = r0 + tid;
            bool h_lo = false, h_hi = false;
            if (k < idx_len) {
                int64_t ti = static_cast<int64_t>(idxp[k]);
                if (ti < 0) ti += x_dim;
                if (ti >= 0 && ti < x_dim) {
                    if (do_lo && ti == ti_lo) {
                        float v = load_elem_f32<DTYPE>(srcp, o_lo * src_di + k * inner + inn_lo);
                        s_val_lo[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_lo = true;
                    }
                    if (do_hi && ti == ti_hi) {
                        float v = load_elem_f32<DTYPE>(srcp, o_hi * src_di + k * inner + inn_hi);
                        s_val_hi[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_hi = true;
                    }
                }
            }
            const unsigned m_lo = __ballot_sync(0xffffffffu, h_lo);
            const unsigned m_hi = __ballot_sync(0xffffffffu, h_hi);
            if (lane == 0) {
                s_wmask_lo[wid] = m_lo;
                s_wmask_hi[wid] = m_hi;
            }
            __syncthreads();
            if (tid == 0) {
                if (do_lo) {
                    for (int w = 0; w < 8; ++w) {
                        unsigned m = s_wmask_lo[w];
                        while (m) {
                            if (!touched_lo) { cur_lo = load_elem_f32<DTYPE>(out, skip_lo); touched_lo = true; }
                            int ln = __ffs(m) - 1;
                            m &= m - 1;
                            cur_lo = round_to_16f<DTYPE>(cur_lo + s_val_lo[(w << 5) + ln]);
                        }
                    }
                }
                if (do_hi) {
                    for (int w = 0; w < 8; ++w) {
                        unsigned m = s_wmask_hi[w];
                        while (m) {
                            if (!touched_hi) { cur_hi = load_elem_f32<DTYPE>(out, skip_hi); touched_hi = true; }
                            int ln = __ffs(m) - 1;
                            m &= m - 1;
                            cur_hi = round_to_16f<DTYPE>(cur_hi + s_val_hi[(w << 5) + ln]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if (touched_lo) store_elem_f32<DTYPE>(out, skip_lo, cur_lo);
        if (touched_hi) store_elem_f32<DTYPE>(out, skip_hi, cur_hi);
    }
}

static inline unsigned pick_lastdim_threads(int64_t idx_dim_n) {
    if (idx_dim_n <= 64) return 64u;
    if (idx_dim_n <= 128) return 128u;
    return 256u;
}

template <typename ElemT, typename IdxT>
static bool try_scatter_assign_fast(
    const void* idx, const void* src, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault
) {
    if (!fault) return false;
    const int64_t total = outer * idx_dim * inner;
    if (inner == 1 && outer > 0 && idx_dim > 0) {
        constexpr int wide = (sizeof(ElemT) == 8) ? 2 : 4;
        auto launch_vec = [&](auto n_tag) -> bool {
            constexpr int N = decltype(n_tag)::value;
            if ((idx_dim % N) != 0) return false;
            if ((reinterpret_cast<uintptr_t>(idx) % alignof(GatherPack<IdxT, N>)) != 0 ||
                (reinterpret_cast<uintptr_t>(src) % alignof(GatherPack<ElemT, N>)) != 0) {
                return false;
            }
            const int64_t idx_dim_n = idx_dim / N;
            const unsigned threads = pick_lastdim_threads(idx_dim_n);
            const int64_t gx64 = (idx_dim_n + threads - 1) / threads;
            if (gx64 > 65535) return false;
            const unsigned gy = static_cast<unsigned>(std::min<int64_t>(outer, 65535));
            k_scatter_assign_lastdim_vec_t<ElemT, IdxT, N><<<dim3(static_cast<unsigned>(gx64), gy), threads, 0, fast_ops_stream()>>>(
                static_cast<const GatherPack<IdxT, N>*>(idx),
                static_cast<const GatherPack<ElemT, N>*>(src),
                static_cast<ElemT*>(out), outer, x_dim, idx_dim_n, dim, fault);
            return true;
        };
        if (idx_dim >= wide * 128 && launch_vec(std::integral_constant<int, wide>{})) return true;
        if (idx_dim >= 128 && launch_vec(std::integral_constant<int, 1>{})) return true;
    }
    if (total <= UINT32_MAX && x_dim > 0 && x_dim <= UINT32_MAX / std::max<int64_t>(inner, 1)
            && can_divmod(idx_dim * inner) && can_divmod(inner)) {
        k_scatter_assign_fast_t<ElemT, IdxT><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
            static_cast<const IdxT*>(idx), static_cast<const ElemT*>(src), static_cast<ElemT*>(out),
            static_cast<uint32_t>(total), static_cast<uint32_t>(x_dim),
            make_fast_divmod(static_cast<uint32_t>(idx_dim * inner)),
            make_fast_divmod(static_cast<uint32_t>(inner)), dim, fault);
        return true;
    }
    return false;
}

template <int DTYPE, typename IdxT>
static bool try_scatter_add_fast(
    const void* idx, const void* src, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int dim, IndexFault* fault
) {
    if (!fault) return false;
    const int64_t total = outer * idx_dim * inner;
    int64_t skip_lo = -1, skip_hi = -1;
    bool in_bounds = true;
    if constexpr (DTYPE == 1 || DTYPE == 2) {
        in_bounds = is_16f_32bit_cas_in_bounds(out, outer * x_dim * inner, skip_lo, skip_hi);
    }
    if (inner == 1 && outer > 0 && idx_dim > 0) {
        using RawT = typename std::conditional<DTYPE == 0, float,
                     typename std::conditional<DTYPE == 3, int32_t, uint16_t>::type>::type;
        auto launch_vec = [&](auto n_tag) -> bool {
            constexpr int N = decltype(n_tag)::value;
            if ((idx_dim % N) != 0) return false;
            if ((reinterpret_cast<uintptr_t>(idx) % alignof(GatherPack<IdxT, N>)) != 0 ||
                (reinterpret_cast<uintptr_t>(src) % alignof(GatherPack<RawT, N>)) != 0) {
                return false;
            }
            const int64_t idx_dim_n = idx_dim / N;
            const unsigned threads = pick_lastdim_threads(idx_dim_n);
            const int64_t gx64 = (idx_dim_n + threads - 1) / threads;
            if (gx64 > 65535) return false;
            const unsigned gy = static_cast<unsigned>(std::min<int64_t>(outer, 65535));
            if constexpr (DTYPE == 1 || DTYPE == 2) {
                if (!in_bounds) {
                    k_scatter_add_lastdim_vec_t<DTYPE, IdxT, N, true><<<dim3(static_cast<unsigned>(gx64), gy), threads, 0, fast_ops_stream()>>>(
                        static_cast<const GatherPack<IdxT, N>*>(idx), src, out,
                        outer, x_dim, idx_dim_n, dim, fault, skip_lo, skip_hi);
                    k_scatter_add_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                        static_cast<const IdxT*>(idx), src, out,
                        outer, x_dim, idx_dim, inner, skip_lo, skip_hi);
                    return true;
                }
            }
            k_scatter_add_lastdim_vec_t<DTYPE, IdxT, N, false><<<dim3(static_cast<unsigned>(gx64), gy), threads, 0, fast_ops_stream()>>>(
                static_cast<const GatherPack<IdxT, N>*>(idx), src, out,
                outer, x_dim, idx_dim_n, dim, fault);
            return true;
        };
        if (idx_dim >= 128 && launch_vec(std::integral_constant<int, 4>{})) return true;
        if (idx_dim >= 32 && launch_vec(std::integral_constant<int, 1>{})) return true;
    }
    if constexpr (DTYPE == 1 || DTYPE == 2) {
        if (!in_bounds) return false;
    }
    if (total <= UINT32_MAX && x_dim > 0 && x_dim <= UINT32_MAX / std::max<int64_t>(inner, 1)
            && can_divmod(idx_dim * inner) && can_divmod(inner)) {
        k_scatter_add_fast_t<DTYPE, IdxT><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
            static_cast<const IdxT*>(idx), src, out,
            static_cast<uint32_t>(total), static_cast<uint32_t>(x_dim),
            make_fast_divmod(static_cast<uint32_t>(idx_dim * inner)),
            make_fast_divmod(static_cast<uint32_t>(inner)), dim, fault);
        return true;
    }
    return false;
}

template <int DTYPE, typename IdxT>
static void dispatch_index_add_typed(
    const void* idx, const void* src, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    double alpha, int dim, IndexFault* fault
) {
    // Only FP16/BF16 suffer narrow-atomic serialization on duplicate indices;
    // FP32 has hardware L2 coalescing and stays on the zero-overhead fast path.
    if constexpr (DTYPE == 1 || DTYPE == 2) {
        int64_t skip_lo = -1, skip_hi = -1;
        const bool in_bounds = is_16f_32bit_cas_in_bounds(out, outer * x_dim * inner, skip_lo, skip_hi);
        // Gate chunk-aggregated 64-col-lane kernel to inner >= 64 so narrow tensors
        // stay on the full-occupancy flattened fast path with zero regression.
        if (fault && idx_len >= 16 && inner >= 64 && x_dim > 0 && x_dim <= INT32_MAX) {
            const bool use_vec2 = in_bounds && ((inner & 1) == 0)
                && ((reinterpret_cast<uintptr_t>(src) & 3u) == 0)
                && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0);
            const int64_t vec_cols = use_vec2 ? (inner >> 1) : inner;
            const int64_t gx64 = (vec_cols + 63) >> 6;
            const unsigned gx = static_cast<unsigned>(std::min<int64_t>(gx64, 65535));
            int r_chunk = 128;
            if (outer * ((idx_len + 127) / 128) * gx64 < 256) r_chunk = 64;
            if (outer * ((idx_len + 63) / 64) * gx64 < 256) r_chunk = 32;
            if (outer * ((idx_len + 31) / 32) * gx64 < 128) r_chunk = 16;
            const int64_t n_chunks = (idx_len + r_chunk - 1) / r_chunk;
            const unsigned gy = static_cast<unsigned>(std::min<int64_t>(outer * n_chunks, 65535));
            dim3 grid(gx, gy);
            const float alpha_f = static_cast<float>(alpha);
            if (use_vec2) {
                k_index_add_chunk_agg_t<DTYPE, IdxT, true, false><<<grid, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out,
                    outer, x_dim, idx_len, inner, alpha_f, r_chunk, dim, fault);
            } else if (in_bounds) {
                k_index_add_chunk_agg_t<DTYPE, IdxT, false, false><<<grid, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out,
                    outer, x_dim, idx_len, inner, alpha_f, r_chunk, dim, fault);
            } else {
                k_index_add_chunk_agg_t<DTYPE, IdxT, false, true><<<grid, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out,
                    outer, x_dim, idx_len, inner, alpha_f, r_chunk, dim, fault, skip_lo, skip_hi);
                k_index_add_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out,
                    outer, x_dim, idx_len, inner, alpha_f, skip_lo, skip_hi, r_chunk);
            }
            return;
        }
        if (!in_bounds) {
            const int64_t total = outer * idx_len * inner;
            k_index_add_16f_interior_t<DTYPE, IdxT><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
                static_cast<const IdxT*>(idx), src, out,
                outer, x_dim, idx_len, inner, alpha, skip_lo, skip_hi, dim, fault);
            k_index_add_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                static_cast<const IdxT*>(idx), src, out,
                outer, x_dim, idx_len, inner, static_cast<float>(alpha), skip_lo, skip_hi, 0);
            return;
        }
    }
    const int64_t total = outer * idx_len * inner;
    if (fault && total <= UINT32_MAX && x_dim > 0 && x_dim <= UINT32_MAX / std::max<int64_t>(inner, 1)
            && can_divmod(idx_len * inner) && can_divmod(inner)) {
        k_index_add_fast_t<DTYPE, IdxT><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
            static_cast<const IdxT*>(idx), src, out,
            static_cast<uint32_t>(total), static_cast<uint32_t>(x_dim),
            make_fast_divmod(static_cast<uint32_t>(idx_len * inner)),
            make_fast_divmod(static_cast<uint32_t>(inner)), alpha, dim, fault);
        return;
    }
    int blocks = grid_blocks(total);
    k_index_add_t<DTYPE, IdxT><<<blocks, 256, 0, fast_ops_stream()>>>(
        static_cast<const IdxT*>(idx), src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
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


// ---- Strided Indexing Kernels (gather, index_select, take, scatter, scatter_add, index_add, strided copy) ----

struct FastGatherDesc {
    int ndim;
    int dim;
    int use_u32;
    FastDivmod dm[kFastOpMaxDims];
    int64_t out_shape[kFastOpMaxDims];
    int64_t x_stride[kFastOpMaxDims];
    int64_t idx_stride[kFastOpMaxDims];
};

static inline FastGatherDesc make_gather_desc(
    int ndim, int dim, const int64_t* out_shape,
    const int64_t* x_strides, const int64_t* idx_strides,
    int64_t& total_out
) {
    FastGatherDesc desc{};
    desc.ndim = ndim;
    desc.dim = dim;
    int64_t total = (ndim > 0) ? 1 : 0;
    bool u32_ok = true;
    for (int i = 0; i < ndim; ++i) {
        desc.out_shape[i] = out_shape[i];
        desc.x_stride[i] = x_strides[i];
        desc.idx_stride[i] = idx_strides ? idx_strides[i] : 0;
        if (out_shape[i] <= 0) {
            total = 0;
            u32_ok = false;
        } else {
            if (total > 0 && out_shape[i] > (0x7fffffffffffffffLL / total)) {
                u32_ok = false;
            }
            total *= out_shape[i];
            if (out_shape[i] > 0x7fffffffLL) u32_ok = false;
        }
    }
    if (total > 0xffffffffLL) u32_ok = false;
    desc.use_u32 = u32_ok ? 1 : 0;
    if (u32_ok) {
        for (int i = 0; i < ndim; ++i) {
            desc.dm[i] = make_fast_divmod(static_cast<uint32_t>(out_shape[i]));
        }
    }
    total_out = total;
    return desc;
}

struct FastScatterDesc {
    int ndim;
    int dim;
    int use_u32;
    FastDivmod dm[kFastOpMaxDims];
    int64_t src_shape[kFastOpMaxDims];
    int64_t out_stride[kFastOpMaxDims];
    int64_t idx_stride[kFastOpMaxDims];
    int64_t src_stride[kFastOpMaxDims];
};

static inline FastScatterDesc make_scatter_desc(
    int ndim, int dim, const int64_t* src_shape,
    const int64_t* out_strides, const int64_t* idx_strides, const int64_t* src_strides,
    int64_t& total_out
) {
    FastScatterDesc desc{};
    desc.ndim = ndim;
    desc.dim = dim;
    int64_t total = (ndim > 0) ? 1 : 0;
    bool u32_ok = true;
    for (int i = 0; i < ndim; ++i) {
        desc.src_shape[i] = src_shape[i];
        desc.out_stride[i] = out_strides[i];
        desc.idx_stride[i] = idx_strides ? idx_strides[i] : 0;
        desc.src_stride[i] = src_strides ? src_strides[i] : 0;
        if (src_shape[i] <= 0) {
            total = 0;
            u32_ok = false;
        } else {
            if (total > 0 && src_shape[i] > (0x7fffffffffffffffLL / total)) {
                u32_ok = false;
            }
            total *= src_shape[i];
            if (src_shape[i] > 0x7fffffffLL) u32_ok = false;
        }
    }
    if (total > 0xffffffffLL) u32_ok = false;
    desc.use_u32 = u32_ok ? 1 : 0;
    if (u32_ok) {
        for (int i = 0; i < ndim; ++i) {
            desc.dm[i] = make_fast_divmod(static_cast<uint32_t>(src_shape[i]));
        }
    }
    total_out = total;
    return desc;
}

template <typename ElemT>
__global__ void k_strided_copy_to_contig_t(
    const ElemT* __restrict__ src, ElemT* __restrict__ dst,
    FastStridedDesc desc, int64_t total
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[pos] = src[strided_offset(pos, desc)];
    }
}

static void launch_strided_copy_to_contig(
    const void* src, void* dst, const FastStridedLayout& layout, int64_t total_elems, int elem_bytes
) {
    if (total_elems <= 0) return;
    // Vectorize 128-bit uint4 copies when innermost dim is contiguous and 16B-aligned.
    if (layout.ndim >= 1 && layout.stride[layout.ndim - 1] == 1
            && elem_bytes > 0 && (16 % elem_bytes) == 0
            && is_aligned16(src) && is_aligned16(dst)) {
        int vec = 16 / elem_bytes;
        int last = layout.ndim - 1;
        bool ok = (layout.shape[last] % vec == 0);
        for (int i = 0; ok && i < last; ++i) {
            if ((layout.stride[i] % vec) != 0) ok = false;
        }
        if (ok) {
            FastStridedLayout vl = layout;
            vl.shape[last] /= vec;
            for (int i = 0; i < last; ++i) vl.stride[i] /= vec;
            int64_t total_v = total_elems / vec;
            FastStridedDesc desc = make_strided_desc(vl, total_v);
            int blocks = grid_blocks(total_v);
            k_strided_copy_to_contig_t<uint4><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(src), static_cast<uint4*>(dst), desc, total_v);
            return;
        }
    }
    FastStridedDesc desc = make_strided_desc(layout, total_elems);
    int blocks = grid_blocks(total_elems);
    if (elem_bytes == 4) {
        k_strided_copy_to_contig_t<uint32_t><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), desc, total_elems);
    } else if (elem_bytes == 2) {
        k_strided_copy_to_contig_t<uint16_t><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), desc, total_elems);
    } else if (elem_bytes == 8) {
        k_strided_copy_to_contig_t<uint64_t><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), desc, total_elems);
    } else {
        k_strided_copy_to_contig_t<uint8_t><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), desc, total_elems);
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_gather_strided_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    FastGatherDesc desc, int64_t x_dim, int64_t total, int orig_dim, IndexFault* fault
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t x_off = 0;
        int64_t idx_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                if (d != desc.dim) x_off += static_cast<int64_t>(c) * desc.x_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            if (0 != desc.dim) x_off += static_cast<int64_t>(rem) * desc.x_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.out_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                if (d != desc.dim) x_off += c * desc.x_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            if (0 != desc.dim) x_off += rem * desc.x_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_dim, orig_dim, fault);
        out[pos] = xp[x_off + ti * desc.x_stride[desc.dim]];
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_index_select_strided_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    FastGatherDesc desc, int64_t idx_stride, int64_t x_dim, int64_t total,
    int orig_dim, IndexFault* fault
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t x_off = 0;
        int64_t c_dim = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                if (d == desc.dim) c_dim = static_cast<int64_t>(c);
                else x_off += static_cast<int64_t>(c) * desc.x_stride[d];
            }
            if (0 == desc.dim) c_dim = static_cast<int64_t>(rem);
            else x_off += static_cast<int64_t>(rem) * desc.x_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.out_shape[d];
                int64_t c = rem % s;
                rem /= s;
                if (d == desc.dim) c_dim = c;
                else x_off += c * desc.x_stride[d];
            }
            if (0 == desc.dim) c_dim = rem;
            else x_off += rem * desc.x_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[c_dim * idx_stride]), x_dim, orig_dim, fault);
        out[pos] = xp[x_off + ti * desc.x_stride[desc.dim]];
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_take_strided_t(
    const ElemT* __restrict__ xp, const IdxT* __restrict__ idxp, ElemT* __restrict__ out,
    FastStridedDesc x_desc, int x_is_contig, int64_t x_num,
    FastStridedDesc idx_desc, int idx_is_contig, int64_t idx_num,
    IndexFault* fault
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < idx_num;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t idx_off = idx_is_contig ? i : strided_offset(i, idx_desc);
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_num, 0, fault);
        int64_t x_off = x_is_contig ? ti : strided_offset(ti, x_desc);
        out[i] = xp[x_off];
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_scatter_assign_strided_t(
    const IdxT* __restrict__ idxp, const ElemT* __restrict__ srcp, ElemT* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total, int orig_dim, IndexFault* fault
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t out_base = 0;
        int64_t idx_off = 0;
        int64_t src_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                src_off += static_cast<int64_t>(c) * desc.src_stride[d];
                if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            src_off += static_cast<int64_t>(rem) * desc.src_stride[0];
            if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                src_off += c * desc.src_stride[d];
                if (d != desc.dim) out_base += c * desc.out_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            src_off += rem * desc.src_stride[0];
            if (0 != desc.dim) out_base += rem * desc.out_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_dim, orig_dim, fault);
        out[out_base + ti * desc.out_stride[desc.dim]] = srcp[src_off];
    }
}

template <int DTYPE, typename IdxT, bool CHECK_BOUNDARY = false, int OUT_DTYPE = DTYPE>
__global__ void k_scatter_add_strided_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total, int orig_dim, IndexFault* fault,
    int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t out_base = 0;
        int64_t idx_off = 0;
        int64_t src_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                src_off += static_cast<int64_t>(c) * desc.src_stride[d];
                if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            src_off += static_cast<int64_t>(rem) * desc.src_stride[0];
            if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                src_off += c * desc.src_stride[d];
                if (d != desc.dim) out_base += c * desc.out_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            src_off += rem * desc.src_stride[0];
            if (0 != desc.dim) out_base += rem * desc.out_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_dim, orig_dim, fault);
        int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
        if constexpr (CHECK_BOUNDARY) {
            if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        }
        if constexpr (DTYPE == 3) {
            int32_t v = static_cast<const int32_t*>(srcp)[src_off];
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(v));
        } else {
            float v = load_elem_f32<DTYPE>(srcp, src_off);
            atomic_add_elem<OUT_DTYPE>(out, dst_idx, v);
        }
    }
}

// Uniquely decomposes a flat output element index `target` into coordinates for
// contiguous row-major output strides so strided edge kernels scan only the
// O(src_shape[dim]) elements sharing all non-scatter coordinates. Returns false
// for non-canonical output strides so callers fall back to a full scan.
__device__ __forceinline__ bool try_decompose_strided_edge_target(
    int64_t target, const FastScatterDesc& desc, int64_t x_dim,
    bool& in_src_range, int64_t& ti_target, int64_t& idx_base, int64_t& src_base
) {
    if (desc.ndim <= 0 || desc.out_stride[desc.ndim - 1] != 1) return false;
    for (int d = 0; d < desc.ndim - 1; ++d) {
        if (desc.out_stride[d + 1] <= 0 || desc.out_stride[d] < desc.out_stride[d + 1]) return false;
        if ((desc.out_stride[d] % desc.out_stride[d + 1]) != 0) return false;
    }
    if (desc.ndim > 1 && desc.out_stride[0] == desc.out_stride[1]) {
        const int64_t sz0 = (desc.dim == 0) ? x_dim : desc.src_shape[0];
        const int64_t sz1 = (desc.dim == 1) ? x_dim : desc.src_shape[1];
        if (sz0 == 1 && sz1 > 1) return false;
    }
    int64_t rem = target;
    idx_base = 0;
    src_base = 0;
    ti_target = -1;
    in_src_range = true;
    for (int d = 0; d < desc.ndim; ++d) {
        const int64_t st = desc.out_stride[d];
        const int64_t c = rem / st;
        rem -= c * st;
        if (d > 0) {
            const int64_t dim_extent = desc.out_stride[d - 1] / st;
            if (c >= dim_extent) return false;
        }
        if (d == desc.dim) {
            if (c >= x_dim) { in_src_range = false; return true; }
            ti_target = c;
        } else {
            if (c >= desc.src_shape[d]) { in_src_range = false; return true; }
            idx_base += c * desc.idx_stride[d];
            src_base += c * desc.src_stride[d];
        }
    }
    return (rem == 0);
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_add_strided_16f_edge_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total,
    int64_t skip_lo, int64_t skip_hi
) {
    __shared__ float s_val_lo[256];
    __shared__ float s_val_hi[256];
    __shared__ unsigned s_wmask_lo[8];
    __shared__ unsigned s_wmask_hi[8];

    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;

    bool in_lo = false, in_hi = false;
    int64_t ti_lo = -1, idx_base_lo = 0, src_base_lo = 0;
    int64_t ti_hi = -1, idx_base_hi = 0, src_base_hi = 0;
    const bool fast_lo = !do_lo || try_decompose_strided_edge_target(skip_lo, desc, x_dim, in_lo, ti_lo, idx_base_lo, src_base_lo);
    const bool fast_hi = !do_hi || try_decompose_strided_edge_target(skip_hi, desc, x_dim, in_hi, ti_hi, idx_base_hi, src_base_hi);
    const bool use_fast = fast_lo && fast_hi;
    const int64_t dim_len = desc.src_shape[desc.dim];
    const int64_t idx_dim_st = desc.idx_stride[desc.dim];
    const int64_t src_dim_st = desc.src_stride[desc.dim];

    auto decode_pos = [&](int64_t pos, int64_t& idx_off, int64_t& src_off, int64_t& out_base) {
        out_base = 0;
        idx_off = 0;
        src_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                src_off += static_cast<int64_t>(c) * desc.src_stride[d];
                if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            src_off += static_cast<int64_t>(rem) * desc.src_stride[0];
            if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                src_off += c * desc.src_stride[d];
                if (d != desc.dim) out_base += c * desc.out_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            src_off += rem * desc.src_stride[0];
            if (0 != desc.dim) out_base += rem * desc.out_stride[0];
        }
    };

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float cur_lo = 0.0f, cur_hi = 0.0f;
    bool touched_lo = false, touched_hi = false;

    const int64_t n_elems = use_fast ? dim_len : total;
    for (int64_t p0 = 0; p0 < n_elems; p0 += 256) {
        const int64_t p = p0 + tid;
        bool h_lo = false, h_hi = false;
        if (p < n_elems) {
            if (use_fast) {
                if (do_lo && in_lo) {
                    int64_t ti = static_cast<int64_t>(idxp[idx_base_lo + p * idx_dim_st]);
                    if (ti < 0) ti += x_dim;
                    if (ti == ti_lo) {
                        s_val_lo[tid] = load_elem_f32<DTYPE>(srcp, src_base_lo + p * src_dim_st);
                        h_lo = true;
                    }
                }
                if (do_hi && in_hi) {
                    int64_t ti = static_cast<int64_t>(idxp[idx_base_hi + p * idx_dim_st]);
                    if (ti < 0) ti += x_dim;
                    if (ti == ti_hi) {
                        s_val_hi[tid] = load_elem_f32<DTYPE>(srcp, src_base_hi + p * src_dim_st);
                        h_hi = true;
                    }
                }
            } else {
                int64_t idx_off, src_off, out_base;
                decode_pos(p, idx_off, src_off, out_base);
                int64_t ti = static_cast<int64_t>(idxp[idx_off]);
                if (ti < 0) ti += x_dim;
                if (ti >= 0 && ti < x_dim) {
                    const int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
                    if (do_lo && dst_idx == skip_lo) {
                        s_val_lo[tid] = load_elem_f32<DTYPE>(srcp, src_off);
                        h_lo = true;
                    }
                    if (do_hi && dst_idx == skip_hi) {
                        s_val_hi[tid] = load_elem_f32<DTYPE>(srcp, src_off);
                        h_hi = true;
                    }
                }
            }
        }
        const unsigned m_lo = __ballot_sync(0xffffffffu, h_lo);
        const unsigned m_hi = __ballot_sync(0xffffffffu, h_hi);
        if (lane == 0) {
            s_wmask_lo[wid] = m_lo;
            s_wmask_hi[wid] = m_hi;
        }
        __syncthreads();
        if (tid == 0) {
            if (do_lo) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_lo[w];
                    while (m) {
                        if (!touched_lo) { cur_lo = load_elem_f32<DTYPE>(out, skip_lo); touched_lo = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_lo = round_to_16f<DTYPE>(cur_lo + s_val_lo[(w << 5) + ln]);
                    }
                }
            }
            if (do_hi) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_hi[w];
                    while (m) {
                        if (!touched_hi) { cur_hi = load_elem_f32<DTYPE>(out, skip_hi); touched_hi = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_hi = round_to_16f<DTYPE>(cur_hi + s_val_hi[(w << 5) + ln]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (touched_lo) store_elem_f32<DTYPE>(out, skip_lo, cur_lo);
        if (touched_hi) store_elem_f32<DTYPE>(out, skip_hi, cur_hi);
    }
}

template <typename ElemT, typename IdxT>
__global__ void k_scatter_assign_scalar_strided_t(
    const IdxT* __restrict__ idxp, ElemT fill_val, ElemT* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total, int orig_dim, IndexFault* fault
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t out_base = 0;
        int64_t idx_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                if (d != desc.dim) out_base += c * desc.out_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            if (0 != desc.dim) out_base += rem * desc.out_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_dim, orig_dim, fault);
        out[out_base + ti * desc.out_stride[desc.dim]] = fill_val;
    }
}

template <int DTYPE, typename IdxT, bool CHECK_SKIP = false>
__global__ void k_scatter_add_scalar_strided_t(
    const IdxT* __restrict__ idxp, float fval, int32_t ival, void* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total, int orig_dim, IndexFault* fault,
    int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    const float add_f = (DTYPE == 1 || DTYPE == 2) ? round_to_16f<DTYPE>(fval) : fval;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t out_base = 0;
        int64_t idx_off = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
            if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                idx_off += c * desc.idx_stride[d];
                if (d != desc.dim) out_base += c * desc.out_stride[d];
            }
            idx_off += rem * desc.idx_stride[0];
            if (0 != desc.dim) out_base += rem * desc.out_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[idx_off]), x_dim, orig_dim, fault);
        int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
        if constexpr (CHECK_SKIP) {
            if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        }
        if constexpr (DTYPE == 3) {
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(ival));
        } else {
            atomic_add_elem<DTYPE>(out, dst_idx, add_f);
        }
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_scatter_add_scalar_strided_16f_edge_t(
    const IdxT* __restrict__ idxp, float fval, void* __restrict__ out,
    FastScatterDesc desc, int64_t x_dim, int64_t total,
    int64_t skip_lo, int64_t skip_hi
) {
    __shared__ unsigned s_cnt_lo[8];
    __shared__ unsigned s_cnt_hi[8];
    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;
    const float add_f = round_to_16f<DTYPE>(fval);
    bool in_lo = false, in_hi = false;
    int64_t ti_lo = -1, idx_base_lo = 0, src_base_lo = 0;
    int64_t ti_hi = -1, idx_base_hi = 0, src_base_hi = 0;
    const bool fast_lo = !do_lo || try_decompose_strided_edge_target(skip_lo, desc, x_dim, in_lo, ti_lo, idx_base_lo, src_base_lo);
    const bool fast_hi = !do_hi || try_decompose_strided_edge_target(skip_hi, desc, x_dim, in_hi, ti_hi, idx_base_hi, src_base_hi);
    const bool use_fast = fast_lo && fast_hi;
    const int64_t dim_len = desc.src_shape[desc.dim];
    const int64_t idx_dim_st = desc.idx_stride[desc.dim];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    unsigned local_lo = 0, local_hi = 0;
    const int64_t n_elems = use_fast ? dim_len : total;
    for (int64_t p = tid; p < n_elems; p += 256) {
        if (use_fast) {
            if (do_lo && in_lo) {
                int64_t ti = static_cast<int64_t>(idxp[idx_base_lo + p * idx_dim_st]);
                if (ti < 0) ti += x_dim;
                if (ti == ti_lo) ++local_lo;
            }
            if (do_hi && in_hi) {
                int64_t ti = static_cast<int64_t>(idxp[idx_base_hi + p * idx_dim_st]);
                if (ti < 0) ti += x_dim;
                if (ti == ti_hi) ++local_hi;
            }
        } else {
            int64_t out_base = 0, idx_off = 0;
            if (desc.use_u32) {
                uint32_t rem = static_cast<uint32_t>(p);
                for (int d = desc.ndim - 1; d > 0; --d) {
                    uint32_t c;
                    rem = fast_divmod_u32(rem, desc.dm[d], c);
                    idx_off += static_cast<int64_t>(c) * desc.idx_stride[d];
                    if (d != desc.dim) out_base += static_cast<int64_t>(c) * desc.out_stride[d];
                }
                idx_off += static_cast<int64_t>(rem) * desc.idx_stride[0];
                if (0 != desc.dim) out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
            } else {
                int64_t rem = p;
                for (int d = desc.ndim - 1; d > 0; --d) {
                    int64_t s = desc.src_shape[d];
                    int64_t c = rem % s;
                    rem /= s;
                    idx_off += c * desc.idx_stride[d];
                    if (d != desc.dim) out_base += c * desc.out_stride[d];
                }
                idx_off += rem * desc.idx_stride[0];
                if (0 != desc.dim) out_base += rem * desc.out_stride[0];
            }
            int64_t ti = static_cast<int64_t>(idxp[idx_off]);
            if (ti < 0) ti += x_dim;
            int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
            if (do_lo && dst_idx == skip_lo) ++local_lo;
            if (do_hi && dst_idx == skip_hi) ++local_hi;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        local_lo += __shfl_down_sync(0xffffffffu, local_lo, d);
        local_hi += __shfl_down_sync(0xffffffffu, local_hi, d);
    }
    if (lane == 0) {
        s_cnt_lo[wid] = local_lo;
        s_cnt_hi[wid] = local_hi;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned tot_lo = 0, tot_hi = 0;
        for (int w = 0; w < 8; ++w) {
            tot_lo += s_cnt_lo[w];
            tot_hi += s_cnt_hi[w];
        }
        if (do_lo && tot_lo > 0) {
            float cur = load_elem_f32<DTYPE>(out, skip_lo);
            for (unsigned i = 0; i < tot_lo; ++i) cur = round_to_16f<DTYPE>(cur + add_f);
            store_elem_f32<DTYPE>(out, skip_lo, cur);
        }
        if (do_hi && tot_hi > 0) {
            float cur = load_elem_f32<DTYPE>(out, skip_hi);
            for (unsigned i = 0; i < tot_hi; ++i) cur = round_to_16f<DTYPE>(cur + add_f);
            store_elem_f32<DTYPE>(out, skip_hi, cur);
        }
    }
}

template <int DTYPE, typename IdxT, bool CHECK_BOUNDARY = false>
__global__ void k_index_add_strided_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    FastScatterDesc desc, int64_t idx_stride, int64_t x_dim, int64_t total,
    double alpha, int orig_dim, IndexFault* fault,
    int64_t skip_lo = -1, int64_t skip_hi = -1
) {
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t out_base = 0;
        int64_t src_off = 0;
        int64_t c_dim = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                src_off += static_cast<int64_t>(c) * desc.src_stride[d];
                if (d == desc.dim) c_dim = static_cast<int64_t>(c);
                else out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            src_off += static_cast<int64_t>(rem) * desc.src_stride[0];
            if (0 == desc.dim) c_dim = static_cast<int64_t>(rem);
            else out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                src_off += c * desc.src_stride[d];
                if (d == desc.dim) c_dim = c;
                else out_base += c * desc.out_stride[d];
            }
            src_off += rem * desc.src_stride[0];
            if (0 == desc.dim) c_dim = rem;
            else out_base += rem * desc.out_stride[0];
        }
        int64_t ti = fast_bounded_index(static_cast<int64_t>(idxp[c_dim * idx_stride]), x_dim, orig_dim, fault);
        int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
        if constexpr (CHECK_BOUNDARY) {
            if (dst_idx == skip_lo || dst_idx == skip_hi) continue;
        }
        if constexpr (DTYPE == 3) {
            int32_t sv = static_cast<const int32_t*>(srcp)[src_off];
            int32_t v = (alpha == 1.0)
                ? sv
                : static_cast<int32_t>(static_cast<double>(sv) * alpha);
            atomicAdd(static_cast<int*>(out) + dst_idx, static_cast<int>(v));
        } else {
            float v = load_elem_f32<DTYPE>(srcp, src_off) * static_cast<float>(alpha);
            atomic_add_elem<DTYPE>(out, dst_idx, v);
        }
    }
}

template <int DTYPE, typename IdxT>
__global__ __launch_bounds__(256) void k_index_add_strided_16f_edge_t(
    const IdxT* __restrict__ idxp, const void* __restrict__ srcp, void* __restrict__ out,
    FastScatterDesc desc, int64_t idx_stride, int64_t x_dim, int64_t total,
    float alpha_f, int64_t skip_lo, int64_t skip_hi
) {
    __shared__ float s_val_lo[256];
    __shared__ float s_val_hi[256];
    __shared__ unsigned s_wmask_lo[8];
    __shared__ unsigned s_wmask_hi[8];

    const bool do_lo = (skip_lo >= 0);
    const bool do_hi = (skip_hi >= 0 && skip_hi != skip_lo);
    if (!do_lo && !do_hi) return;

    bool in_lo = false, in_hi = false;
    int64_t ti_lo = -1, dummy_ib_lo = 0, src_base_lo = 0;
    int64_t ti_hi = -1, dummy_ib_hi = 0, src_base_hi = 0;
    const bool fast_lo = !do_lo || try_decompose_strided_edge_target(skip_lo, desc, x_dim, in_lo, ti_lo, dummy_ib_lo, src_base_lo);
    const bool fast_hi = !do_hi || try_decompose_strided_edge_target(skip_hi, desc, x_dim, in_hi, ti_hi, dummy_ib_hi, src_base_hi);
    const bool use_fast = fast_lo && fast_hi;
    const int64_t dim_len = desc.src_shape[desc.dim];
    const int64_t src_dim_st = desc.src_stride[desc.dim];

    auto decode_pos = [&](int64_t pos, int64_t& c_dim, int64_t& src_off, int64_t& out_base) {
        out_base = 0;
        src_off = 0;
        c_dim = 0;
        if (desc.use_u32) {
            uint32_t rem = static_cast<uint32_t>(pos);
            for (int d = desc.ndim - 1; d > 0; --d) {
                uint32_t c;
                rem = fast_divmod_u32(rem, desc.dm[d], c);
                src_off += static_cast<int64_t>(c) * desc.src_stride[d];
                if (d == desc.dim) c_dim = static_cast<int64_t>(c);
                else out_base += static_cast<int64_t>(c) * desc.out_stride[d];
            }
            src_off += static_cast<int64_t>(rem) * desc.src_stride[0];
            if (0 == desc.dim) c_dim = static_cast<int64_t>(rem);
            else out_base += static_cast<int64_t>(rem) * desc.out_stride[0];
        } else {
            int64_t rem = pos;
            for (int d = desc.ndim - 1; d > 0; --d) {
                int64_t s = desc.src_shape[d];
                int64_t c = rem % s;
                rem /= s;
                src_off += c * desc.src_stride[d];
                if (d == desc.dim) c_dim = c;
                else out_base += c * desc.out_stride[d];
            }
            src_off += rem * desc.src_stride[0];
            if (0 == desc.dim) c_dim = rem;
            else out_base += rem * desc.out_stride[0];
        }
    };

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool has_alpha = (alpha_f != 1.0f);
    float cur_lo = 0.0f, cur_hi = 0.0f;
    bool touched_lo = false, touched_hi = false;

    const int64_t n_elems = use_fast ? dim_len : total;
    for (int64_t p0 = 0; p0 < n_elems; p0 += 256) {
        const int64_t p = p0 + tid;
        bool h_lo = false, h_hi = false;
        if (p < n_elems) {
            if (use_fast) {
                int64_t ti = static_cast<int64_t>(idxp[p * idx_stride]);
                if (ti < 0) ti += x_dim;
                if (ti >= 0 && ti < x_dim) {
                    if (do_lo && in_lo && ti == ti_lo) {
                        float v = load_elem_f32<DTYPE>(srcp, src_base_lo + p * src_dim_st);
                        s_val_lo[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_lo = true;
                    }
                    if (do_hi && in_hi && ti == ti_hi) {
                        float v = load_elem_f32<DTYPE>(srcp, src_base_hi + p * src_dim_st);
                        s_val_hi[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_hi = true;
                    }
                }
            } else {
                int64_t c_dim, src_off, out_base;
                decode_pos(p, c_dim, src_off, out_base);
                int64_t ti = static_cast<int64_t>(idxp[c_dim * idx_stride]);
                if (ti < 0) ti += x_dim;
                if (ti >= 0 && ti < x_dim) {
                    const int64_t dst_idx = out_base + ti * desc.out_stride[desc.dim];
                    if (do_lo && dst_idx == skip_lo) {
                        float v = load_elem_f32<DTYPE>(srcp, src_off);
                        s_val_lo[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_lo = true;
                    }
                    if (do_hi && dst_idx == skip_hi) {
                        float v = load_elem_f32<DTYPE>(srcp, src_off);
                        s_val_hi[tid] = has_alpha ? __fmul_rn(v, alpha_f) : v;
                        h_hi = true;
                    }
                }
            }
        }
        const unsigned m_lo = __ballot_sync(0xffffffffu, h_lo);
        const unsigned m_hi = __ballot_sync(0xffffffffu, h_hi);
        if (lane == 0) {
            s_wmask_lo[wid] = m_lo;
            s_wmask_hi[wid] = m_hi;
        }
        __syncthreads();
        if (tid == 0) {
            if (do_lo) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_lo[w];
                    while (m) {
                        if (!touched_lo) { cur_lo = load_elem_f32<DTYPE>(out, skip_lo); touched_lo = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_lo = round_to_16f<DTYPE>(cur_lo + s_val_lo[(w << 5) + ln]);
                    }
                }
            }
            if (do_hi) {
                for (int w = 0; w < 8; ++w) {
                    unsigned m = s_wmask_hi[w];
                    while (m) {
                        if (!touched_hi) { cur_hi = load_elem_f32<DTYPE>(out, skip_hi); touched_hi = true; }
                        int ln = __ffs(m) - 1;
                        m &= m - 1;
                        cur_hi = round_to_16f<DTYPE>(cur_hi + s_val_hi[(w << 5) + ln]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (touched_lo) store_elem_f32<DTYPE>(out, skip_lo, cur_lo);
        if (touched_hi) store_elem_f32<DTYPE>(out, skip_hi, cur_hi);
    }
}

// ---- Flip, Roll, Triu/Tril 16f, Trace, Diag, Diagonal, Repeat ----
template <typename T>
__global__ __launch_bounds__(256) void k_flip_1d_lastdim_t(
    const T* __restrict__ xp, T* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t tiles_per_row
) {
    __shared__ T s_tile[256];
    const int tid = threadIdx.x;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const int64_t row_off = o * dim_size;
        for (int64_t tile = blockIdx.x; tile < tiles_per_row; tile += gridDim.x) {
            const int64_t col = tile << 8;
            const int64_t rem = dim_size - col;
            const int tile_len = static_cast<int>(rem < 256 ? rem : 256);
            const int64_t src_start = dim_size - col - static_cast<int64_t>(tile_len);
            if (tid < tile_len) s_tile[tid] = xp[row_off + src_start + tid];
            __syncthreads();
            if (tid < tile_len) out[row_off + col + tid] = s_tile[tile_len - 1 - tid];
            __syncthreads();
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void k_flip_1d_u32_t(
    const T* __restrict__ xp, T* __restrict__ out,
    uint32_t total, uint32_t di, uint32_t dim_size, uint32_t inner,
    FastDivmod di_dm, FastDivmod inner_dm
) {
    const uint32_t dm1 = dim_size - 1u;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < total;
         pos += gridDim.x * blockDim.x) {
        uint32_t rem = 0u, inn = 0u;
        uint32_t o = fast_divmod_u32(pos, di_dm, rem);
        uint32_t d = fast_divmod_u32(rem, inner_dm, inn);
        out[pos] = xp[o * di + (dm1 - d) * inner + inn];
    }
}

template <typename T>
__global__ __launch_bounds__(256, 1) void k_flip_1d_t(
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
__global__ __launch_bounds__(256) void k_roll_1d_lastdim_t(
    const T* __restrict__ xp, T* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t norm_shift, int64_t tiles_per_row
) {
    const int tid = threadIdx.x;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const int64_t row_off = o * dim_size;
        for (int64_t tile = blockIdx.x; tile < tiles_per_row; tile += gridDim.x) {
            const int64_t d = (tile << 8) + tid;
            if (d < dim_size) {
                int64_t src_d = d - norm_shift;
                if (src_d < 0) src_d += dim_size;
                out[row_off + d] = xp[row_off + src_d];
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void k_roll_1d_u32_t(
    const T* __restrict__ xp, T* __restrict__ out,
    uint32_t total, uint32_t di, uint32_t dim_size, uint32_t inner, uint32_t norm_shift,
    FastDivmod di_dm, FastDivmod inner_dm
) {
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < total;
         pos += gridDim.x * blockDim.x) {
        uint32_t rem = 0u, inn = 0u;
        uint32_t o = fast_divmod_u32(pos, di_dm, rem);
        uint32_t d = fast_divmod_u32(rem, inner_dm, inn);
        uint32_t src_d = (d >= norm_shift) ? (d - norm_shift) : (d + dim_size - norm_shift);
        out[pos] = xp[o * di + src_d * inner + inn];
    }
}

template <typename T>
__global__ __launch_bounds__(256, 1) void k_roll_1d_t(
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

__global__ __launch_bounds__(256) void k_triu_tril_u16_vec8(
    const uint4* __restrict__ xp, uint4* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols8, int64_t diagonal, int is_lower
) {
    const int64_t mat8 = rows * cols8;
    for (int64_t b = blockIdx.z; b < batch; b += gridDim.z) {
        const int64_t b_off = b * mat8;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t row_off = b_off + r * cols8;
            const int64_t bound = r + diagonal;
            for (int64_t c8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 c8 < cols8;
                 c8 += static_cast<int64_t>(gridDim.x) * blockDim.x) {
                const int64_t c0 = c8 << 3;
                if (is_lower) {
                    if (c0 + 7 <= bound) {
                        yp[row_off + c8] = xp[row_off + c8];
                    } else if (c0 > bound) {
                        yp[row_off + c8] = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        uint4 v = xp[row_off + c8];
                        uint16_t* lane = reinterpret_cast<uint16_t*>(&v);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (c0 + k > bound) lane[k] = 0u;
                        }
                        yp[row_off + c8] = v;
                    }
                } else {
                    if (c0 >= bound) {
                        yp[row_off + c8] = xp[row_off + c8];
                    } else if (c0 + 7 < bound) {
                        yp[row_off + c8] = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        uint4 v = xp[row_off + c8];
                        uint16_t* lane = reinterpret_cast<uint16_t*>(&v);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (c0 + k < bound) lane[k] = 0u;
                        }
                        yp[row_off + c8] = v;
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_triu_tril_u16(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    const int64_t mat = rows * cols;
    for (int64_t b = blockIdx.z; b < batch; b += gridDim.z) {
        const int64_t b_off = b * mat;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t row_off = b_off + r * cols;
            const int64_t bound = r + diagonal;
            for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 c < cols;
                 c += static_cast<int64_t>(gridDim.x) * blockDim.x) {
                bool keep = is_lower ? (c <= bound) : (c >= bound);
                yp[row_off + c] = keep ? xp[row_off + c] : static_cast<uint16_t>(0);
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_triu_tril_u32_vec4(
    const uint4* __restrict__ xp, uint4* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols4, int64_t diagonal, int is_lower
) {
    const int64_t mat4 = rows * cols4;
    for (int64_t b = blockIdx.z; b < batch; b += gridDim.z) {
        const int64_t b_off = b * mat4;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t row_off = b_off + r * cols4;
            const int64_t bound = r + diagonal;
            for (int64_t c4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 c4 < cols4;
                 c4 += static_cast<int64_t>(gridDim.x) * blockDim.x) {
                const int64_t c0 = c4 << 2;
                if (is_lower) {
                    if (c0 + 3 <= bound) {
                        yp[row_off + c4] = xp[row_off + c4];
                    } else if (c0 > bound) {
                        yp[row_off + c4] = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        uint4 v = xp[row_off + c4];
                        if (c0 + 0 > bound) v.x = 0u;
                        if (c0 + 1 > bound) v.y = 0u;
                        if (c0 + 2 > bound) v.z = 0u;
                        if (c0 + 3 > bound) v.w = 0u;
                        yp[row_off + c4] = v;
                    }
                } else {
                    if (c0 >= bound) {
                        yp[row_off + c4] = xp[row_off + c4];
                    } else if (c0 + 3 < bound) {
                        yp[row_off + c4] = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        uint4 v = xp[row_off + c4];
                        if (c0 + 0 < bound) v.x = 0u;
                        if (c0 + 1 < bound) v.y = 0u;
                        if (c0 + 2 < bound) v.z = 0u;
                        if (c0 + 3 < bound) v.w = 0u;
                        yp[row_off + c4] = v;
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_triu_tril_u32(
    const uint32_t* __restrict__ xp, uint32_t* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    const int64_t mat = rows * cols;
    for (int64_t b = blockIdx.z; b < batch; b += gridDim.z) {
        const int64_t b_off = b * mat;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t row_off = b_off + r * cols;
            const int64_t bound = r + diagonal;
            for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 c < cols;
                 c += static_cast<int64_t>(gridDim.x) * blockDim.x) {
                bool keep = is_lower ? (c <= bound) : (c >= bound);
                yp[row_off + c] = keep ? xp[row_off + c] : 0u;
            }
        }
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

struct SlabLayout {
    FastDivmod input[6], output[6];
    uint32_t stride[6];
    int rank;
};

template <typename Pack>
__global__ void k_repeat_slabs(
    const Pack* __restrict__ src, Pack* __restrict__ dst, SlabLayout p, uint32_t count
) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        uint32_t rem = i, off = 0;
        #pragma unroll
        for (int d = 5; d >= 0; --d) {
            if (d < p.rank) {
                uint32_t col = rem;
                if (d) rem = fast_divmod_u32(rem, p.output[d], col);
                if (p.input[d].d != p.output[d].d)
                    fast_divmod_u32(col, p.input[d], col);
                off += col * p.stride[d];
            }
        }
        dst[i] = src[off];
    }
}

static bool try_repeat_slabs(
    const void* src, void* dst, int ndim, const int64_t* in_shape,
    const int64_t* out_shape, int64_t total, int eb
) {
    if (total > UINT32_MAX) return false;
    int64_t in[6], out[6];
    int last = 0;
    in[0] = out[0] = 1;
    for (int d = 0; d < ndim; ++d) {
        // A repeated inner axis resets the source before the next outer
        // coordinate. Only a singleton outer input can merge across that reset.
        if (in_shape[d] != out_shape[d] && in[last] != 1) {
            ++last;
            in[last] = out[last] = 1;
        }
        in[last] *= in_shape[d];
        out[last] *= out_shape[d];
    }
    // Even when the last axis repeats, every copy starts on a tile boundary.
    const int bytes = row_pack_bytes(src, dst, in[last], eb);
    if (bytes < 4) return false;
    const int lanes = bytes / eb;
    in[last] /= lanes;
    out[last] /= lanes;

    SlabLayout p{};
    p.rank = last + 1;
    uint32_t stride = 1;
    for (int d = last; d >= 0; --d) {
        if (!can_divmod(in[d]) || !can_divmod(out[d])) return false;
        p.input[d] = make_fast_divmod(in[d]);
        p.output[d] = make_fast_divmod(out[d]);
        p.stride[d] = stride;
        stride *= in[d];
    }
    const uint32_t count = total / lanes;
    auto launch = [&](auto pack) {
        using Pack = decltype(pack);
        k_repeat_slabs<<<grid_blocks(count), 256, 0, fast_ops_stream()>>>(
            static_cast<const Pack*>(src), static_cast<Pack*>(dst), p, count);
    };
    if (bytes == 16) launch(uint4{});
    else if (bytes == 8) launch(uint64_t{});
    else launch(uint32_t{});
    return true;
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
    if (ndim == 3 && total <= UINT32_MAX && out_shape[1] <= 65535 * 8) {
        dim3 block(32, 8);
        dim3 grid(
            static_cast<unsigned>((out_shape[2] + 31) / 32),
            static_cast<unsigned>((out_shape[1] + 7) / 8),
            static_cast<unsigned>(std::min<int64_t>(out_shape[0], 65535)));
        k_repeat_3d<T><<<grid, block, 0, fast_ops_stream()>>>(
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
    k_repeat_nd<T><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(src, dst, p, total);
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
__global__ __launch_bounds__(256) void k_cross_inner1_t(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out, int64_t outer
) {
    __shared__ uint16_t sa[768];
    __shared__ uint16_t sb[768];
    const auto* ap = static_cast<const uint16_t*>(a);
    const auto* bp = static_cast<const uint16_t*>(b);
    auto* op = static_cast<uint16_t*>(out);
    const int tid = threadIdx.x;
    const int64_t n_tiles = (outer + 255) >> 8;
    for (int64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int64_t vec_base = tile << 8;
        const int64_t rem_vec = outer - vec_base;
        const int n_vec = static_cast<int>(rem_vec < 256 ? rem_vec : 256);
        const int n_elem = n_vec * 3;
        const int64_t elem_base = vec_base * 3;
        for (int j = tid; j < n_elem; j += 256) {
            sa[j] = ap[elem_base + j];
            sb[j] = bp[elem_base + j];
        }
        __syncthreads();
        if (tid < n_vec) {
            const int t3 = tid * 3;
            float a0 = (DTYPE == 2) ? bf16_bits_to_f32(sa[t3])     : fp16_bits_to_f32(sa[t3]);
            float a1 = (DTYPE == 2) ? bf16_bits_to_f32(sa[t3 + 1]) : fp16_bits_to_f32(sa[t3 + 1]);
            float a2 = (DTYPE == 2) ? bf16_bits_to_f32(sa[t3 + 2]) : fp16_bits_to_f32(sa[t3 + 2]);
            float b0 = (DTYPE == 2) ? bf16_bits_to_f32(sb[t3])     : fp16_bits_to_f32(sb[t3]);
            float b1 = (DTYPE == 2) ? bf16_bits_to_f32(sb[t3 + 1]) : fp16_bits_to_f32(sb[t3 + 1]);
            float b2 = (DTYPE == 2) ? bf16_bits_to_f32(sb[t3 + 2]) : fp16_bits_to_f32(sb[t3 + 2]);
            float r0 = a1 * b2 - a2 * b1;
            float r1 = a2 * b0 - a0 * b2;
            float r2 = a0 * b1 - a1 * b0;
            sa[t3]     = (DTYPE == 2) ? f32_to_bf16_bits(r0) : f32_to_fp16_bits(r0);
            sa[t3 + 1] = (DTYPE == 2) ? f32_to_bf16_bits(r1) : f32_to_fp16_bits(r1);
            sa[t3 + 2] = (DTYPE == 2) ? f32_to_bf16_bits(r2) : f32_to_fp16_bits(r2);
        }
        __syncthreads();
        for (int j = tid; j < n_elem; j += 256) {
            op[elem_base + j] = sa[j];
        }
        __syncthreads();
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_cross_strided_t(
    const void* __restrict__ a, const void* __restrict__ b, void* __restrict__ out,
    int64_t outer, int64_t inner, FastDivmod inner_dm, int use_u32
) {
    const int64_t total = outer * inner;
    if (use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < tot32;
             idx += gridDim.x * blockDim.x) {
            uint32_t ii = 0u;
            uint32_t o = fast_divmod_u32(idx, inner_dm, ii);
            int64_t base = static_cast<int64_t>(o) * 3 * inner + static_cast<int64_t>(ii);
            float a0 = load_elem_f32<DTYPE>(a, base), a1 = load_elem_f32<DTYPE>(a, base + inner), a2 = load_elem_f32<DTYPE>(a, base + 2 * inner);
            float b0 = load_elem_f32<DTYPE>(b, base), b1 = load_elem_f32<DTYPE>(b, base + inner), b2 = load_elem_f32<DTYPE>(b, base + 2 * inner);
            store_elem_f32<DTYPE>(out, base,             a1 * b2 - a2 * b1);
            store_elem_f32<DTYPE>(out, base + inner,     a2 * b0 - a0 * b2);
            store_elem_f32<DTYPE>(out, base + 2 * inner, a0 * b1 - a1 * b0);
        }
        return;
    }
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

// ---- Generalized N-D Fancy 2D Gather: out[k, ...] = x[idx0[k], idx1[k], ...] ----
__device__ __forceinline__ int64_t load_fancy_idx(const void* p, int64_t k, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(p)[k]
                  : static_cast<int64_t>(static_cast<const int32_t*>(p)[k]);
}

template <typename T, bool HasFault>
__global__ __launch_bounds__(256) void k_gather_fancy2d_inner1_t(
    const T* __restrict__ x,
    const void* __restrict__ idx0, const void* __restrict__ idx1,
    T* __restrict__ out,
    int64_t dim0, int64_t dim1, int64_t n_idx,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
) {
    for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < n_idx;
         k += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r0 = fast_bounded_index<HasFault>(load_fancy_idx(idx0, k, idx0_is_i64), dim0, 0, fault);
        int64_t r1 = fast_bounded_index<HasFault>(load_fancy_idx(idx1, k, idx1_is_i64), dim1, 1, fault);
        out[k] = x[r0 * dim1 + r1];
    }
}

template <typename T, bool HasFault>
__global__ __launch_bounds__(256) void k_gather_fancy2d_u32_t(
    const T* __restrict__ x,
    const void* __restrict__ idx0, const void* __restrict__ idx1,
    T* __restrict__ out,
    int64_t dim0, int64_t dim1, uint32_t total, uint32_t inner, FastDivmod inner_dm,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
) {
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < total;
         pos += gridDim.x * blockDim.x) {
        uint32_t c = 0u;
        uint32_t k = fast_divmod_u32(pos, inner_dm, c);
        int64_t r0 = fast_bounded_index<HasFault>(load_fancy_idx(idx0, static_cast<int64_t>(k), idx0_is_i64), dim0, 0, fault);
        int64_t r1 = fast_bounded_index<HasFault>(load_fancy_idx(idx1, static_cast<int64_t>(k), idx1_is_i64), dim1, 1, fault);
        out[pos] = x[(r0 * dim1 + r1) * static_cast<int64_t>(inner) + static_cast<int64_t>(c)];
    }
}

template <typename T, bool HasFault>
__global__ __launch_bounds__(256, 1) void k_gather_fancy2d_i64_t(
    const T* __restrict__ x,
    const void* __restrict__ idx0, const void* __restrict__ idx1,
    T* __restrict__ out,
    int64_t dim0, int64_t dim1, int64_t n_idx, int64_t inner,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
) {
    const int64_t total = n_idx * inner;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t k = pos / inner;
        int64_t c = pos - k * inner;
        int64_t r0 = fast_bounded_index<HasFault>(load_fancy_idx(idx0, k, idx0_is_i64), dim0, 0, fault);
        int64_t r1 = fast_bounded_index<HasFault>(load_fancy_idx(idx1, k, idx1_is_i64), dim1, 1, fault);
        out[pos] = x[(r0 * dim1 + r1) * inner + c];
    }
}

template <bool HasFault>
__global__ __launch_bounds__(256) void k_flatten_fancy2d_idx(
    const void* __restrict__ idx0, const void* __restrict__ idx1,
    int64_t* __restrict__ out_flat,
    int64_t dim0, int64_t dim1, int64_t n_idx,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
) {
    for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < n_idx;
         k += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r0 = fast_bounded_index<HasFault>(load_fancy_idx(idx0, k, idx0_is_i64), dim0, 0, fault);
        int64_t r1 = fast_bounded_index<HasFault>(load_fancy_idx(idx1, k, idx1_is_i64), dim1, 1, fault);
        if (out_flat) out_flat[k] = r0 * dim1 + r1;
    }
}

} // anonymous namespace

void cuda_fast_embedding(
    void* weight, const void* indices, void* out, uint8_t* used_buf,
    int64_t V, int64_t D, int64_t n_idx, int idx_is_i64,
    int has_max_norm, float max_norm, float norm_type, int dtype_id, IndexFault* fault
) {
    if (n_idx <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    if (D <= 0 || V <= 0) {
        if (idx_is_i64) {
            k_emb_validate_bounds<int64_t><<<grid_blocks(n_idx), 256, 0, stream>>>(
                static_cast<const int64_t*>(indices), n_idx, V, fault);
        } else {
            k_emb_validate_bounds<int32_t><<<grid_blocks(n_idx), 256, 0, stream>>>(
                static_cast<const int32_t*>(indices), n_idx, V, fault);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    int64_t row_bytes = D * elem_bytes;

    if (has_max_norm && used_buf) {
        int norm_mode = 5;
        if (norm_type == 2.0f) norm_mode = 0;
        else if (norm_type == 1.0f) norm_mode = 1;
        else if (norm_type == 0.0f) norm_mode = 2;
        else if (std::isinf(norm_type)) norm_mode = (norm_type > 0.0f) ? 3 : 4;

        EmbeddingRenormLayout layout;
        if (!cuda_fast_embedding_renorm_layout(V, n_idx, layout)) return;
        uint32_t* d_n_unique = reinterpret_cast<uint32_t*>(used_buf);
        uint32_t* d_bitset = reinterpret_cast<uint32_t*>(used_buf + 256u);
        void* d_unique_rows = used_buf + layout.row_list_offset;

        checkCudaErrors(cudaMemsetAsync(used_buf, 0, 256u + layout.bitset_bytes, stream));

        int64_t max_u = std::min<int64_t>(V, n_idx);
        int rblocks = static_cast<int>(std::min<int64_t>((max_u + 7) / 8, 65535));
        if (rblocks < 1) rblocks = 1;
        bool vec16_ok = (D <= 512 && (row_bytes & 15) == 0 && is_aligned16(weight));

        auto launch_renorm = [&](auto row_tag) {
            using RowT = decltype(row_tag);
            RowT* urows = static_cast<RowT*>(d_unique_rows);
            if (idx_is_i64) {
                k_emb_validate_and_collect_unique<int64_t, RowT><<<grid_blocks(n_idx), 256, 0, stream>>>(
                    static_cast<const int64_t*>(indices), d_n_unique, d_bitset, urows, n_idx, V, fault);
            } else {
                k_emb_validate_and_collect_unique<int32_t, RowT><<<grid_blocks(n_idx), 256, 0, stream>>>(
                    static_cast<const int32_t*>(indices), d_n_unique, d_bitset, urows, n_idx, V, fault);
            }
            if (vec16_ok) {
                if (dtype_id == 0)      k_emb_renorm_unique_vec16<0, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
                else if (dtype_id == 1) k_emb_renorm_unique_vec16<1, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
                else if (dtype_id == 2) k_emb_renorm_unique_vec16<2, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
            } else {
                if (dtype_id == 0)      k_emb_renorm_unique_general<0, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
                else if (dtype_id == 1) k_emb_renorm_unique_general<1, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
                else if (dtype_id == 2) k_emb_renorm_unique_general<2, RowT><<<rblocks, 256, 0, stream>>>(weight, d_n_unique, urows, D, max_norm, norm_type, norm_mode);
            }
        };
        if (V <= 0x7fffffffLL) launch_renorm(uint32_t{});
        else                   launch_renorm(int64_t{});
    }

    if (out != nullptr) {
        if ((row_bytes & 15) == 0 && is_aligned16(weight) && is_aligned16(out)) {
            int64_t D16 = row_bytes >> 4;
            int64_t total = n_idx * D16;
            int blocks = grid_blocks(total);
            bool fast_u32 = (total <= 0x7fffffffLL && D16 >= 1 && D16 <= 0x7fffffffLL);
            FastDivmod dm = fast_u32 ? make_fast_divmod(static_cast<uint32_t>(D16)) : FastDivmod{1u, 0u, 0u};
            if (idx_is_i64) k_emb_gather_vec16<int64_t><<<blocks, 256, 0, stream>>>(static_cast<const int4*>(weight), static_cast<const int64_t*>(indices), static_cast<int4*>(out), V, D16, n_idx, dm, fast_u32 ? 1 : 0, fault);
            else            k_emb_gather_vec16<int32_t><<<blocks, 256, 0, stream>>>(static_cast<const int4*>(weight), static_cast<const int32_t*>(indices), static_cast<int4*>(out), V, D16, n_idx, dm, fast_u32 ? 1 : 0, fault);
        } else {
            int64_t total = n_idx * D;
            int blocks = grid_blocks(total);
            bool fast_u32 = (total <= 0x7fffffffLL && D >= 1 && D <= 0x7fffffffLL);
            FastDivmod dm = fast_u32 ? make_fast_divmod(static_cast<uint32_t>(D)) : FastDivmod{1u, 0u, 0u};
            if (elem_bytes == 4) {
                if (idx_is_i64) k_emb_gather<uint32_t, int64_t><<<blocks, 256, 0, stream>>>(static_cast<const uint32_t*>(weight), static_cast<const int64_t*>(indices), static_cast<uint32_t*>(out), V, D, n_idx, dm, fast_u32 ? 1 : 0, fault);
                else            k_emb_gather<uint32_t, int32_t><<<blocks, 256, 0, stream>>>(static_cast<const uint32_t*>(weight), static_cast<const int32_t*>(indices), static_cast<uint32_t*>(out), V, D, n_idx, dm, fast_u32 ? 1 : 0, fault);
            } else {
                if (idx_is_i64) k_emb_gather<uint16_t, int64_t><<<blocks, 256, 0, stream>>>(static_cast<const uint16_t*>(weight), static_cast<const int64_t*>(indices), static_cast<uint16_t*>(out), V, D, n_idx, dm, fast_u32 ? 1 : 0, fault);
                else            k_emb_gather<uint16_t, int32_t><<<blocks, 256, 0, stream>>>(static_cast<const uint16_t*>(weight), static_cast<const int32_t*>(indices), static_cast<uint16_t*>(out), V, D, n_idx, dm, fast_u32 ? 1 : 0, fault);
            }
        }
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
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    auto launch = [&](auto index) {
        using Idx = decltype(index);
        if (dispatch_rows<Idx>(x, idx, out, total, x_dim, idx_dim, inner, elem_bytes,
                               dim, fault, false)) return;
        auto fallback = [&](auto elem) {
            using T = decltype(elem);
            k_gather_t<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
                static_cast<const T*>(x), static_cast<const Idx*>(idx), static_cast<T*>(out),
                outer, x_dim, idx_dim, inner, dim, fault);
        };
        if (elem_bytes == 8) fallback(uint64_t{});
        else if (elem_bytes == 4) fallback(uint32_t{});
        else if (elem_bytes == 2) fallback(uint16_t{});
        else fallback(uint8_t{});
    };
    if (idx_is_i64) launch(int64_t{});
    else launch(int32_t{});
    checkCudaErrors(cudaGetLastError());
}

// The eager Torch entry uses strict bounds. Lazy callers pass the frontend policy explicitly.
void cuda_fast_scatter(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, int dtype_id, int dim, IndexFault* fault) {
    cuda_fast_scatter(x, idx, src, out, x_bytes, outer, x_dim, idx_dim, inner,
                      idx_is_i64, is_add, dtype_id, dim, fault, true);
}

void cuda_fast_scatter(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, int dtype_id, int dim, IndexFault* fault, bool strict_bounds
) {
    if (strict_bounds) dim = ~dim;
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x != out) {
                checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = outer * idx_dim * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (!is_add) {
        int eb = (dtype_id == 0 || dtype_id == 3) ? 4 : ((dtype_id == 1 || dtype_id == 2) ? 2 : ((dtype_id == 4) ? 8 : 1));
        auto run_assign = [&](auto elem_tag) {
            using ElemT = decltype(elem_tag);
            if (idx_is_i64) {
                if (!try_scatter_assign_fast<ElemT, int64_t>(idx, src, out, outer, x_dim, idx_dim, inner, dim, fault))
                    k_scatter_assign_t<ElemT, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), static_cast<const ElemT*>(src), static_cast<ElemT*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            } else {
                if (!try_scatter_assign_fast<ElemT, int32_t>(idx, src, out, outer, x_dim, idx_dim, inner, dim, fault))
                    k_scatter_assign_t<ElemT, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), static_cast<const ElemT*>(src), static_cast<ElemT*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            }
        };
        if (eb == 4) run_assign(uint32_t{});
        else if (eb == 2) run_assign(uint16_t{});
        else if (eb == 8) run_assign(uint64_t{});
        else run_assign(uint8_t{});
    } else {
        auto run_add = [&](auto dt_tag) {
            constexpr int DTYPE = decltype(dt_tag)::value;
            auto launch_typed = [&](auto idx_tag) {
                using IdxT = decltype(idx_tag);
                if (try_scatter_add_fast<DTYPE, IdxT>(idx, src, out, outer, x_dim, idx_dim, inner, dim, fault)) {
                    return;
                }
                if constexpr (DTYPE == 1 || DTYPE == 2) {
                    int64_t skip_lo = -1, skip_hi = -1;
                    if (!is_16f_32bit_cas_in_bounds(out, outer * x_dim * inner, skip_lo, skip_hi)) {
                        k_scatter_add_16f_interior_t<DTYPE, IdxT><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), src, out,
                            outer, x_dim, idx_dim, inner, skip_lo, skip_hi, dim, fault);
                        k_scatter_add_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), src, out,
                            outer, x_dim, idx_dim, inner, skip_lo, skip_hi);
                        return;
                    }
                }
                k_scatter_add_t<DTYPE, IdxT><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out, outer, x_dim, idx_dim, inner, dim, fault);
            };
            if (idx_is_i64) launch_typed(int64_t{});
            else            launch_typed(int32_t{});
        };
        if (dtype_id == 0)      run_add(std::integral_constant<int, 0>{});
        else if (dtype_id == 1) run_add(std::integral_constant<int, 1>{});
        else if (dtype_id == 2) run_add(std::integral_constant<int, 2>{});
        else if (dtype_id == 3) run_add(std::integral_constant<int, 3>{});
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scatter_scalar(
    const void* x, const void* idx, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_dim, int64_t inner,
    int idx_is_i64, int is_add, double scalar_val, int dtype_id,
    int dim, IndexFault* fault
) {
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x != out) {
                checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = outer * idx_dim * inner;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (!is_add) {
        if (dtype_id == 0) {
            float fv = static_cast<float>(scalar_val);
            uint32_t bits = 0; memcpy(&bits, &fv, sizeof(bits));
            if (idx_is_i64) k_scatter_assign_scalar_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 1) {
            uint16_t bits = host_f32_to_fp16_bits_idx(static_cast<float>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 2) {
            uint16_t bits = host_f32_to_bf16_bits_idx(static_cast<float>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint16_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 3) {
            int32_t iv = static_cast<int32_t>(scalar_val);
            uint32_t bits = static_cast<uint32_t>(iv);
            if (idx_is_i64) k_scatter_assign_scalar_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint32_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else if (dtype_id == 4) {
            int64_t iv = static_cast<int64_t>(scalar_val);
            uint64_t bits = static_cast<uint64_t>(iv);
            if (idx_is_i64) k_scatter_assign_scalar_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint64_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        } else {
            uint8_t bits = (scalar_val != 0.0) ? 1u : 0u;
            if (idx_is_i64) k_scatter_assign_scalar_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
            else            k_scatter_assign_scalar_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint8_t*>(out), outer, x_dim, idx_dim, inner, dim, fault);
        }
    } else {
        float fv = static_cast<float>(scalar_val);
        int32_t iv = (dtype_id == 3) ? static_cast<int32_t>(scalar_val) : 0;
        auto run_add = [&](auto dt_tag) {
            constexpr int DTYPE = decltype(dt_tag)::value;
            auto launch_idx = [&](auto idx_tag) {
                using IdxT = decltype(idx_tag);
                if constexpr (DTYPE == 1 || DTYPE == 2) {
                    int64_t skip_lo = -1, skip_hi = -1;
                    if (!is_16f_32bit_cas_in_bounds(out, outer * x_dim * inner, skip_lo, skip_hi)) {
                        k_scatter_add_scalar_t<DTYPE, IdxT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), fv, iv, out,
                            outer, x_dim, idx_dim, inner, dim, fault, skip_lo, skip_hi);
                        k_scatter_add_scalar_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), fv, out,
                            outer, x_dim, idx_dim, inner, skip_lo, skip_hi);
                        return;
                    }
                }
                k_scatter_add_scalar_t<DTYPE, IdxT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), fv, iv, out,
                    outer, x_dim, idx_dim, inner, dim, fault);
            };
            if (idx_is_i64) launch_idx(int64_t{});
            else            launch_idx(int32_t{});
        };
        if (dtype_id == 0)      run_add(std::integral_constant<int, 0>{});
        else if (dtype_id == 1) run_add(std::integral_constant<int, 1>{});
        else if (dtype_id == 2) run_add(std::integral_constant<int, 2>{});
        else if (dtype_id == 3) run_add(std::integral_constant<int, 3>{});
    }
    checkCudaErrors(cudaGetLastError());
}

template <bool WIDEN>
__global__ void k_index_add_convert(const void* x, float* acc, void* out, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if constexpr (WIDEN) acc[i] = x ? load_elem_f32<1>(x, i) : 0.0f;
        else store_elem_f32<1>(out, i, acc[i]);
    }
}

void cuda_fast_index_add(
    const void* x, const void* idx, const void* src, void* out,
    int64_t x_bytes, int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, double alpha, int dtype_id, int dim, IndexFault* fault
) {
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x != out) {
                checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = outer * idx_len * inner;
    if (total <= 0) return;
    auto run_ia = [&](auto dt_tag) {
        constexpr int DTYPE = decltype(dt_tag)::value;
        if (idx_is_i64) dispatch_index_add_typed<DTYPE, int64_t>(idx, src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
        else            dispatch_index_add_typed<DTYPE, int32_t>(idx, src, out, outer, x_dim, idx_len, inner, alpha, dim, fault);
    };
    if (dtype_id == 0)      run_ia(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) run_ia(std::integral_constant<int, 1>{});
    else if (dtype_id == 2) run_ia(std::integral_constant<int, 2>{});
    else if (dtype_id == 3) run_ia(std::integral_constant<int, 3>{});
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_index_select(
    const void* x, const void* idx, void* out,
    int64_t outer, int64_t x_dim, int64_t idx_len, int64_t inner,
    int idx_is_i64, int elem_bytes, int dim, IndexFault* fault
) {
    int64_t total = outer * idx_len * inner;
    if (total <= 0) return;
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    auto launch = [&](auto index) {
        using Idx = decltype(index);
        if (dispatch_rows<Idx>(x, idx, out, total, x_dim, idx_len, inner, elem_bytes,
                               dim, fault, true)) return;
        auto fallback = [&](auto elem) {
            using T = decltype(elem);
            k_index_select_t<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
                static_cast<const T*>(x), static_cast<const Idx*>(idx), static_cast<T*>(out),
                outer, x_dim, idx_len, inner, dim, fault);
        };
        if (elem_bytes == 8) fallback(uint64_t{});
        else if (elem_bytes == 4) fallback(uint32_t{});
        else if (elem_bytes == 2) fallback(uint16_t{});
        else fallback(uint8_t{});
    };
    if (idx_is_i64) launch(int64_t{});
    else launch(int32_t{});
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
        if (idx_is_i64) k_take_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_take_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_take_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), x_num, idx_num, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_take_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), x_num, idx_num, fault);
        else            k_take_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), x_num, idx_num, fault);
    }
    checkCudaErrors(cudaGetLastError());
}


void cuda_fast_gather_strided(
    const void* x, const void* idx, void* out,
    int ndim, int dim, const int64_t* out_shape,
    const int64_t* x_strides, const int64_t* idx_strides,
    int64_t x_dim, int idx_is_i64, int elem_bytes,
    int orig_dim, IndexFault* fault
) {
    // Fast path: 1D index broadcast across all non-dim axes with contiguous x -> cuda_fast_index_select
    if (ndim >= 1 && dim >= 0 && dim < ndim && x_dim > 0 && out_shape[dim] > 0 && (out_shape[dim] <= 1 || idx_strides[dim] == 1)) {
        bool idx_1d = true;
        bool x_contig = true;
        int64_t expected_st = 1;
        int64_t outer = 1, inner = 1;
        for (int d = ndim - 1; d >= 0; --d) {
            if (d != dim && idx_strides[d] != 0) {
                idx_1d = false;
                break;
            }
            if (d == dim) {
                if (x_dim > 1 && x_strides[d] != expected_st) {
                    x_contig = false;
                    break;
                }
                expected_st *= x_dim;
            } else {
                int64_t sz = out_shape[d];
                if (sz > 1 && x_strides[d] != expected_st) {
                    x_contig = false;
                    break;
                }
                expected_st *= sz;
                if (d > dim) inner *= sz;
                else outer *= sz;
            }
        }
        if (idx_1d && x_contig) {
            cuda_fast_index_select(
                x, idx, out, outer, x_dim, out_shape[dim], inner,
                idx_is_i64, elem_bytes, orig_dim, fault);
            return;
        }
    }
    int64_t total = 0;
    FastGatherDesc desc = make_gather_desc(ndim, dim, out_shape, x_strides, idx_strides, total);
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_gather_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
        else            k_gather_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_gather_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
        else            k_gather_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_gather_strided_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
        else            k_gather_strided_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_gather_strided_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
        else            k_gather_strided_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_index_select_strided(
    const void* x, const void* idx, void* out,
    int ndim, int dim, const int64_t* out_shape,
    const int64_t* x_strides, int64_t idx_stride,
    int64_t x_dim, int idx_is_i64, int elem_bytes,
    int orig_dim, IndexFault* fault
) {
    int64_t total = 0;
    FastGatherDesc desc = make_gather_desc(ndim, dim, out_shape, x_strides, nullptr, total);
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_index_select_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
        else            k_index_select_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_index_select_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
        else            k_index_select_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_index_select_strided_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
        else            k_index_select_strided_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_index_select_strided_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
        else            k_index_select_strided_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), desc, idx_stride, x_dim, total, orig_dim, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_take_strided(
    const void* x, const void* idx, void* out,
    const FastStridedLayout& x_layout, int x_is_contig, int64_t x_num,
    const FastStridedLayout& idx_layout, int idx_is_contig, int64_t idx_num,
    int idx_is_i64, int elem_bytes, IndexFault* fault
) {
    if (idx_num <= 0) return;
    FastStridedDesc xd{};
    FastStridedDesc id{};
    if (!x_is_contig) xd = make_strided_desc(x_layout, x_num);
    if (!idx_is_contig) id = make_strided_desc(idx_layout, idx_num);
    int blocks = grid_blocks(idx_num);
    if (elem_bytes == 4) {
        if (idx_is_i64) k_take_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint32_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
        else            k_take_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint32_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
    } else if (elem_bytes == 2) {
        if (idx_is_i64) k_take_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint16_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
        else            k_take_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint16_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
    } else if (elem_bytes == 8) {
        if (idx_is_i64) k_take_strided_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint64_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
        else            k_take_strided_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint64_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
    } else if (elem_bytes == 1) {
        if (idx_is_i64) k_take_strided_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int64_t*>(idx), static_cast<uint8_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
        else            k_take_strided_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<const int32_t*>(idx), static_cast<uint8_t*>(out), xd, x_is_contig, x_num, id, idx_is_contig, idx_num, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scatter_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    const int64_t* idx_strides, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, int is_add, int dtype_id,
    int orig_dim, IndexFault* fault) {
    cuda_fast_scatter_strided(x, x_layout, x_is_contig, idx, src, out, x_bytes, ndim, dim,
                              src_shape, out_strides, idx_strides, src_strides, x_dim,
                              idx_is_i64, is_add, dtype_id, orig_dim, fault, nullptr);
}

void cuda_fast_scatter_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    const int64_t* idx_strides, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, int is_add, int dtype_id,
    int orig_dim, IndexFault* fault, float* fp32_acc
) {
    int eb = (dtype_id == 0 || dtype_id == 3) ? 4 : ((dtype_id == 1 || dtype_id == 2) ? 2 : ((dtype_id == 4) ? 8 : 1));
    if (x_bytes > 0 && !(fp32_acc && x_is_contig)) {
        if (x != nullptr) {
            if (x_is_contig) {
                if (x != out) {
                    checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
                }
            } else {
                launch_strided_copy_to_contig(x, out, *x_layout, x_bytes / eb, eb);
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = 0;
    FastScatterDesc desc = make_scatter_desc(ndim, dim, src_shape, out_strides, idx_strides, src_strides, total);
    if (total <= 0) {
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int blocks = grid_blocks(total);
    if (fp32_acc) {
        // Keep the accumulator wide across all source rows. A half-precision
        // subtotal per block could overflow even when the final sum is zero.
        const int64_t n = x_bytes / sizeof(__half);
        auto stream = fast_ops_stream();
        k_index_add_convert<true><<<grid_blocks(n), 256, 0, stream>>>(
            x_is_contig ? x : out, fp32_acc, out, n);
        if (idx_is_i64)
            k_scatter_add_strided_t<1, int64_t, false, 0><<<blocks, 256, 0, stream>>>(
                static_cast<const int64_t*>(idx), src, fp32_acc, desc, x_dim, total, orig_dim, fault);
        else
            k_scatter_add_strided_t<1, int32_t, false, 0><<<blocks, 256, 0, stream>>>(
                static_cast<const int32_t*>(idx), src, fp32_acc, desc, x_dim, total, orig_dim, fault);
        k_index_add_convert<false><<<grid_blocks(n), 256, 0, stream>>>(nullptr, fp32_acc, out, n);
    } else if (!is_add) {
        if (eb == 4) {
            if (idx_is_i64) k_scatter_assign_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), static_cast<const uint32_t*>(src), static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), static_cast<const uint32_t*>(src), static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (eb == 2) {
            if (idx_is_i64) k_scatter_assign_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), static_cast<const uint16_t*>(src), static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), static_cast<const uint16_t*>(src), static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (eb == 8) {
            if (idx_is_i64) k_scatter_assign_strided_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), static_cast<const uint64_t*>(src), static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_strided_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), static_cast<const uint64_t*>(src), static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else {
            if (idx_is_i64) k_scatter_assign_strided_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), static_cast<const uint8_t*>(src), static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_strided_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), static_cast<const uint8_t*>(src), static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
        }
    } else {
        auto launch_scatter_add_strided = [&](auto dt_tag) {
            constexpr int DTYPE = decltype(dt_tag)::value;
            auto launch_idx = [&](auto idx_tag) {
                using IdxT = decltype(idx_tag);
                if constexpr (DTYPE == 1 || DTYPE == 2) {
                    int64_t skip_lo = -1, skip_hi = -1;
                    if (!is_16f_32bit_cas_in_bounds(out, x_bytes / 2, skip_lo, skip_hi)) {
                        k_scatter_add_strided_t<DTYPE, IdxT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), src, out, desc, x_dim, total, orig_dim, fault, skip_lo, skip_hi);
                        k_scatter_add_strided_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), src, out, desc, x_dim, total, skip_lo, skip_hi);
                        return;
                    }
                }
                k_scatter_add_strided_t<DTYPE, IdxT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), src, out, desc, x_dim, total, orig_dim, fault);
            };
            if (idx_is_i64) launch_idx(int64_t{});
            else            launch_idx(int32_t{});
        };
        if (dtype_id == 0)      launch_scatter_add_strided(std::integral_constant<int, 0>{});
        else if (dtype_id == 1) launch_scatter_add_strided(std::integral_constant<int, 1>{});
        else if (dtype_id == 2) launch_scatter_add_strided(std::integral_constant<int, 2>{});
        else if (dtype_id == 3) launch_scatter_add_strided(std::integral_constant<int, 3>{});
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scatter_scalar_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* idx_shape, const int64_t* out_strides,
    const int64_t* idx_strides,
    int64_t x_dim, int idx_is_i64, int is_add, double scalar_val, int dtype_id,
    int orig_dim, IndexFault* fault
) {
    int eb = (dtype_id == 0 || dtype_id == 3) ? 4 : ((dtype_id == 1 || dtype_id == 2) ? 2 : ((dtype_id == 4) ? 8 : 1));
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x_is_contig) {
                if (x != out) {
                    checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
                }
            } else {
                launch_strided_copy_to_contig(x, out, *x_layout, x_bytes / eb, eb);
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = 0;
    FastScatterDesc desc = make_scatter_desc(ndim, dim, idx_shape, out_strides, idx_strides, nullptr, total);
    if (total <= 0) {
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int blocks = grid_blocks(total);
    if (!is_add) {
        if (dtype_id == 0) {
            float fv = static_cast<float>(scalar_val);
            uint32_t bits = 0; memcpy(&bits, &fv, sizeof(bits));
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (dtype_id == 1) {
            uint16_t bits = host_f32_to_fp16_bits_idx(static_cast<float>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (dtype_id == 2) {
            uint16_t bits = host_f32_to_bf16_bits_idx(static_cast<float>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint16_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint16_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint16_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (dtype_id == 3) {
            uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint32_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else if (dtype_id == 4) {
            uint64_t bits = static_cast<uint64_t>(static_cast<int64_t>(scalar_val));
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint64_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint64_t*>(out), desc, x_dim, total, orig_dim, fault);
        } else {
            uint8_t bits = (scalar_val != 0.0) ? 1u : 0u;
            if (idx_is_i64) k_scatter_assign_scalar_strided_t<uint8_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(idx), bits, static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
            else            k_scatter_assign_scalar_strided_t<uint8_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(idx), bits, static_cast<uint8_t*>(out), desc, x_dim, total, orig_dim, fault);
        }
    } else {
        float fv = static_cast<float>(scalar_val);
        int32_t iv = (dtype_id == 3) ? static_cast<int32_t>(scalar_val) : 0;
        auto run_add = [&](auto dt_tag) {
            constexpr int DTYPE = decltype(dt_tag)::value;
            auto launch_idx = [&](auto idx_tag) {
                using IdxT = decltype(idx_tag);
                if constexpr (DTYPE == 1 || DTYPE == 2) {
                    int64_t skip_lo = -1, skip_hi = -1;
                    if (!is_16f_32bit_cas_in_bounds(out, x_bytes / 2, skip_lo, skip_hi)) {
                        k_scatter_add_scalar_strided_t<DTYPE, IdxT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), fv, iv, out,
                            desc, x_dim, total, orig_dim, fault, skip_lo, skip_hi);
                        k_scatter_add_scalar_strided_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                            static_cast<const IdxT*>(idx), fv, out,
                            desc, x_dim, total, skip_lo, skip_hi);
                        return;
                    }
                }
                k_scatter_add_scalar_strided_t<DTYPE, IdxT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const IdxT*>(idx), fv, iv, out,
                    desc, x_dim, total, orig_dim, fault);
            };
            if (idx_is_i64) launch_idx(int64_t{});
            else            launch_idx(int32_t{});
        };
        if (dtype_id == 0)      run_add(std::integral_constant<int, 0>{});
        else if (dtype_id == 1) run_add(std::integral_constant<int, 1>{});
        else if (dtype_id == 2) run_add(std::integral_constant<int, 2>{});
        else if (dtype_id == 3) run_add(std::integral_constant<int, 3>{});
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_index_add_strided(
    const void* x, const FastStridedLayout* x_layout, int x_is_contig,
    const void* idx, const void* src, void* out,
    int64_t x_bytes, int ndim, int dim,
    const int64_t* src_shape, const int64_t* out_strides,
    int64_t idx_stride, const int64_t* src_strides,
    int64_t x_dim, int idx_is_i64, double alpha, int dtype_id,
    int orig_dim, IndexFault* fault
) {
    int eb = (dtype_id == 0 || dtype_id == 3) ? 4 : ((dtype_id == 1 || dtype_id == 2) ? 2 : ((dtype_id == 4) ? 8 : 1));
    if (x_bytes > 0) {
        if (x != nullptr) {
            if (x_is_contig) {
                if (x != out) {
                    checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(x_bytes), cudaMemcpyDeviceToDevice, fast_ops_stream()));
                }
            } else {
                launch_strided_copy_to_contig(x, out, *x_layout, x_bytes / eb, eb);
            }
        } else {
            checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(x_bytes), fast_ops_stream()));
        }
    }
    int64_t total = 0;
    FastScatterDesc desc = make_scatter_desc(ndim, dim, src_shape, out_strides, nullptr, src_strides, total);
    if (total <= 0) {
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int blocks = grid_blocks(total);
    auto launch_index_add_strided = [&](auto dt_tag) {
        constexpr int DTYPE = decltype(dt_tag)::value;
        auto launch_idx = [&](auto idx_tag) {
            using IdxT = decltype(idx_tag);
            if constexpr (DTYPE == 1 || DTYPE == 2) {
                int64_t skip_lo = -1, skip_hi = -1;
                if (!is_16f_32bit_cas_in_bounds(out, x_bytes / 2, skip_lo, skip_hi)) {
                    k_index_add_strided_t<DTYPE, IdxT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const IdxT*>(idx), src, out, desc, idx_stride, x_dim, total, alpha, orig_dim, fault, skip_lo, skip_hi);
                    k_index_add_strided_16f_edge_t<DTYPE, IdxT><<<1, 256, 0, fast_ops_stream()>>>(
                        static_cast<const IdxT*>(idx), src, out, desc, idx_stride, x_dim, total, static_cast<float>(alpha), skip_lo, skip_hi);
                    return;
                }
            }
            k_index_add_strided_t<DTYPE, IdxT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const IdxT*>(idx), src, out, desc, idx_stride, x_dim, total, alpha, orig_dim, fault);
        };
        if (idx_is_i64) launch_idx(int64_t{});
        else            launch_idx(int32_t{});
    };
    if (dtype_id == 0)      launch_index_add_strided(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) launch_index_add_strided(std::integral_constant<int, 1>{});
    else if (dtype_id == 2) launch_index_add_strided(std::integral_constant<int, 2>{});
    else if (dtype_id == 3) launch_index_add_strided(std::integral_constant<int, 3>{});
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_masked_fill(
    const void* x, const uint8_t* mask, void* out,
    int64_t n, double fill_val, int dtype_id
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n);
    switch (dtype_id) {
        case 0: k_masked_fill_t<float><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const float*>(x), mask, static_cast<float*>(out), n, static_cast<float>(fill_val)); break;
        case 1: k_masked_fill_t<uint16_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out), n, host_f32_to_fp16_bits_idx(static_cast<float>(fill_val))); break;
        case 2: k_masked_fill_t<uint16_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out), n, host_f32_to_bf16_bits_idx(static_cast<float>(fill_val))); break;
        case 3: k_masked_fill_t<int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), mask, static_cast<int32_t*>(out), n, static_cast<int32_t>(fill_val)); break;
        case 4: k_masked_fill_t<int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), mask, static_cast<int64_t*>(out), n, static_cast<int64_t>(fill_val)); break;
        case 5: k_masked_fill_t<uint8_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), mask, static_cast<uint8_t*>(out), n, fill_val != 0.0 ? 1u : 0u); break;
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
    cudaStream_t stream = fast_ops_stream();
    if (inner == 1) {
        int64_t tiles = (dim_size + 255) >> 8;
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>(tiles, 65535)),
            static_cast<unsigned>(std::min<int64_t>(outer, 65535)));
        if (elem_bytes == 4)      k_flip_1d_lastdim_t<uint32_t><<<grid, 256, 0, stream>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), outer, dim_size, tiles);
        else if (elem_bytes == 2) k_flip_1d_lastdim_t<uint16_t><<<grid, 256, 0, stream>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, dim_size, tiles);
        else if (elem_bytes == 8) k_flip_1d_lastdim_t<uint64_t><<<grid, 256, 0, stream>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), outer, dim_size, tiles);
        else if (elem_bytes == 1) k_flip_1d_lastdim_t<uint8_t><<<grid, 256, 0, stream>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), outer, dim_size, tiles);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    auto launch_nd = [&](auto tag, const void* xp, void* op, int64_t inn) {
        using T = decltype(tag);
        int64_t di = dim_size * inn;
        int64_t tot = outer * di;
        int blocks = grid_blocks(tot);
        bool u32 = (tot <= 0x7fffffffLL && di >= 1 && di <= 0x7fffffffLL && inn >= 1 && inn <= 0x7fffffffLL);
        if (u32) {
            FastDivmod di_dm = make_fast_divmod(static_cast<uint32_t>(di));
            FastDivmod in_dm = make_fast_divmod(static_cast<uint32_t>(inn));
            k_flip_1d_u32_t<T><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(xp), static_cast<T*>(op),
                static_cast<uint32_t>(tot), static_cast<uint32_t>(di),
                static_cast<uint32_t>(dim_size), static_cast<uint32_t>(inn), di_dm, in_dm);
        } else {
            k_flip_1d_t<T><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(xp), static_cast<T*>(op), outer, dim_size, inn);
        }
    };
    int64_t inner_bytes = inner * elem_bytes;
    if ((inner_bytes & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
        launch_nd(int4{}, x, out, inner_bytes >> 4);
    } else if (elem_bytes == 4) {
        launch_nd(uint32_t{}, x, out, inner);
    } else if (elem_bytes == 2) {
        launch_nd(uint16_t{}, x, out, inner);
    } else if (elem_bytes == 8) {
        launch_nd(uint64_t{}, x, out, inner);
    } else if (elem_bytes == 1) {
        launch_nd(uint8_t{}, x, out, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_roll_1d(
    const void* x, void* out,
    int64_t outer, int64_t dim_size, int64_t inner, int64_t shift, int elem_bytes
) {
    int64_t total = outer * dim_size * inner;
    if (total <= 0 || dim_size <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    int64_t ns = ((shift % dim_size) + dim_size) % dim_size;
    if (ns == 0) {
        if (x != out) {
            checkCudaErrors(cudaMemcpyAsync(out, x, static_cast<size_t>(total * elem_bytes), cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (inner == 1) {
        int64_t tiles = (dim_size + 255) >> 8;
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>(tiles, 65535)),
            static_cast<unsigned>(std::min<int64_t>(outer, 65535)));
        if (elem_bytes == 4)      k_roll_1d_lastdim_t<uint32_t><<<grid, 256, 0, stream>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), outer, dim_size, ns, tiles);
        else if (elem_bytes == 2) k_roll_1d_lastdim_t<uint16_t><<<grid, 256, 0, stream>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, dim_size, ns, tiles);
        else if (elem_bytes == 8) k_roll_1d_lastdim_t<uint64_t><<<grid, 256, 0, stream>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), outer, dim_size, ns, tiles);
        else if (elem_bytes == 1) k_roll_1d_lastdim_t<uint8_t><<<grid, 256, 0, stream>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), outer, dim_size, ns, tiles);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    auto launch_nd = [&](auto tag, const void* xp, void* op, int64_t inn) {
        using T = decltype(tag);
        int64_t di = dim_size * inn;
        int64_t tot = outer * di;
        int blocks = grid_blocks(tot);
        bool u32 = (tot <= 0x7fffffffLL && di >= 1 && di <= 0x7fffffffLL && inn >= 1 && inn <= 0x7fffffffLL);
        if (u32) {
            FastDivmod di_dm = make_fast_divmod(static_cast<uint32_t>(di));
            FastDivmod in_dm = make_fast_divmod(static_cast<uint32_t>(inn));
            k_roll_1d_u32_t<T><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(xp), static_cast<T*>(op),
                static_cast<uint32_t>(tot), static_cast<uint32_t>(di),
                static_cast<uint32_t>(dim_size), static_cast<uint32_t>(inn),
                static_cast<uint32_t>(ns), di_dm, in_dm);
        } else {
            k_roll_1d_t<T><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(xp), static_cast<T*>(op), outer, dim_size, inn, ns);
        }
    };
    int64_t inner_bytes = inner * elem_bytes;
    if ((inner_bytes & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
        launch_nd(int4{}, x, out, inner_bytes >> 4);
    } else if (elem_bytes == 4) {
        launch_nd(uint32_t{}, x, out, inner);
    } else if (elem_bytes == 2) {
        launch_nd(uint16_t{}, x, out, inner);
    } else if (elem_bytes == 8) {
        launch_nd(uint64_t{}, x, out, inner);
    } else if (elem_bytes == 1) {
        launch_nd(uint8_t{}, x, out, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_triu_tril_16f(
    const void* x, void* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    if (batch <= 0 || rows <= 0 || cols <= 0) return;
    if (diagonal > cols) diagonal = cols;
    else if (diagonal < -rows) diagonal = -rows;
    cudaStream_t stream = fast_ops_stream();
    if ((cols & 7) == 0 && is_aligned16(x) && is_aligned16(y)) {
        int64_t cols8 = cols >> 3;
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>((cols8 + 255) >> 8, 65535)),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)),
            static_cast<unsigned>(std::min<int64_t>(batch, 65535)));
        k_triu_tril_u16_vec8<<<grid, 256, 0, stream>>>(
            static_cast<const uint4*>(x), static_cast<uint4*>(y), batch, rows, cols8, diagonal, is_lower);
    } else {
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>((cols + 255) >> 8, 65535)),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)),
            static_cast<unsigned>(std::min<int64_t>(batch, 65535)));
        k_triu_tril_u16<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), batch, rows, cols, diagonal, is_lower);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_triu_tril_u32(
    const void* x, void* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    if (batch <= 0 || rows <= 0 || cols <= 0) return;
    if (diagonal > cols) diagonal = cols;
    else if (diagonal < -rows) diagonal = -rows;
    cudaStream_t stream = fast_ops_stream();
    if ((cols & 3) == 0 && is_aligned16(x) && is_aligned16(y)) {
        int64_t cols4 = cols >> 2;
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>((cols4 + 255) / 256, 65535)),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)),
            static_cast<unsigned>(std::min<int64_t>(batch, 65535))
        );
        k_triu_tril_u32_vec4<<<grid, 256, 0, stream>>>(
            static_cast<const uint4*>(x), static_cast<uint4*>(y), batch, rows, cols4, diagonal, is_lower);
    } else {
        dim3 grid(
            static_cast<unsigned>(std::min<int64_t>((cols + 255) / 256, 65535)),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)),
            static_cast<unsigned>(std::min<int64_t>(batch, 65535))
        );
        k_triu_tril_u32<<<grid, 256, 0, stream>>>(
            static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), batch, rows, cols, diagonal, is_lower);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_trace_t(
    const void* x, void* out, int64_t size, int64_t stride, int dtype_id
) {
    if (size <= 0) return;
    if (dtype_id == 0) k_trace_t<0><<<1, 256, 0, fast_ops_stream()>>>(x, out, size, stride);
    else if (dtype_id == 1) k_trace_t<1><<<1, 256, 0, fast_ops_stream()>>>(x, out, size, stride);
    else if (dtype_id == 2) k_trace_t<2><<<1, 256, 0, fast_ops_stream()>>>(x, out, size, stride);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_diag_1d_to_2d(
    const void* v, void* out, int64_t n, int64_t diag, int elem_bytes
) {
    if (diag == std::numeric_limits<int64_t>::min()) return;
    int64_t abs_d = diag >= 0 ? diag : -diag;
    int64_t out_n = n + abs_d;
    if (out_n <= 0) return;
    checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(out_n) * static_cast<size_t>(out_n) * static_cast<size_t>(elem_bytes), fast_ops_stream()));
    if (n <= 0) return;
    int64_t row_off = diag < 0 ? abs_d : 0;
    int64_t col_off = diag > 0 ? abs_d : 0;
    int blocks = grid_blocks(n);
    if (elem_bytes == 4)      k_diag_1d_to_2d_t<uint32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(v), static_cast<uint32_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 2) k_diag_1d_to_2d_t<uint16_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(v), static_cast<uint16_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 8) k_diag_1d_to_2d_t<uint64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(v), static_cast<uint64_t*>(out), n, out_n, row_off, col_off);
    else if (elem_bytes == 1) k_diag_1d_to_2d_t<uint8_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(v), static_cast<uint8_t*>(out), n, out_n, row_off, col_off);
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
    if (elem_bytes == 4)      k_diagonal_last2_t<uint32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint32_t*>(x), static_cast<uint32_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 2) k_diagonal_last2_t<uint16_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 8) k_diagonal_last2_t<uint64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint64_t*>(x), static_cast<uint64_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    else if (elem_bytes == 1) k_diagonal_last2_t<uint8_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const uint8_t*>(x), static_cast<uint8_t*>(out), batch, rows, cols, row_off, col_off, diag_len);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_repeat_nd(
    const void* src, void* dst, int ndim,
    const int64_t* in_shape, const int64_t* out_shape, int64_t total, int elem_bytes
) {
    if (total <= 0 || ndim <= 0 || ndim > 6) return;
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    if (try_repeat_slabs(src, dst, ndim, in_shape, out_shape, total, elem_bytes)) {
        checkCudaErrors(cudaGetLastError());
        return;
    }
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
    if (dtype_id == 0)      k_outer_t<0><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, m, n);
    else if (dtype_id == 1) k_outer_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, m, n);
    else if (dtype_id == 2) k_outer_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, m, n);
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
            k_kron_2d_row_f32_vec4<<<static_cast<unsigned>(oh), threads, 0, fast_ops_stream()>>>(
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
                k_kron_2d_row_16f_vec8<true><<<static_cast<unsigned>(oh), threads, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out),
                    ah, aw, bh, bw, bw8_shift);
            else
                k_kron_2d_row_16f_vec8<false><<<static_cast<unsigned>(oh), threads, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out),
                    ah, aw, bh, bw, bw8_shift);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    int blocks = grid_blocks(total);
    if (dtype_id == 0)      k_kron_2d_fallback<0><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, ah, aw, bh, bw);
    else if (dtype_id == 1) k_kron_2d_fallback<1><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, ah, aw, bh, bw);
    else if (dtype_id == 2) k_kron_2d_fallback<2><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, ah, aw, bh, bw);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_mv(
    const void* mat, const void* vec, void* out,
    int64_t M, int64_t K, int dtype_id
) {
    if (M <= 0 || K <= 0) return;
    int blocks = static_cast<int>(std::min<int64_t>((M + 7) / 8, 65535));
    if (blocks < 1) blocks = 1;
    if (dtype_id == 0)      k_mv_warp_t<0><<<blocks, 256, 0, fast_ops_stream()>>>(mat, vec, out, M, K);
    else if (dtype_id == 1) k_mv_warp_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(mat, vec, out, M, K);
    else if (dtype_id == 2) k_mv_warp_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(mat, vec, out, M, K);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_16f(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t inner, int is_bf16
) {
    if (outer <= 0 || inner <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    if (inner == 1) {
        int blocks = grid_blocks(outer);
        if (is_bf16) k_cross_inner1_t<2><<<blocks, 256, 0, stream>>>(a, b, out, outer);
        else         k_cross_inner1_t<1><<<blocks, 256, 0, stream>>>(a, b, out, outer);
    } else {
        int64_t total = outer * inner;
        int blocks = grid_blocks(total);
        bool u32 = (total <= 0x7fffffffLL && inner >= 1 && inner <= 0x7fffffffLL);
        FastDivmod dm = u32 ? make_fast_divmod(static_cast<uint32_t>(inner)) : FastDivmod{1u, 0u, 0u};
        if (is_bf16) k_cross_strided_t<2><<<blocks, 256, 0, stream>>>(a, b, out, outer, inner, dm, u32 ? 1 : 0);
        else         k_cross_strided_t<1><<<blocks, 256, 0, stream>>>(a, b, out, outer, inner, dm, u32 ? 1 : 0);
    }
    checkCudaErrors(cudaGetLastError());
}


void cuda_fast_gather_fancy2d(
    const void* x, const void* idx0, const void* idx1, void* out,
    int64_t dim0, int64_t dim1, int64_t n_idx, int64_t inner,
    int idx0_is_i64, int idx1_is_i64, int elem_bytes, IndexFault* fault
) {
    int64_t total = n_idx * inner;
    if (total <= 0) return;
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    cudaStream_t stream = fast_ops_stream();
    auto run_with_fault = [&](auto has_fault_tag) {
        constexpr bool HF = decltype(has_fault_tag)::value;
        auto launch = [&](auto tag, int64_t inn) {
            using T = decltype(tag);
            if (inn == 1) {
                k_gather_fancy2d_inner1_t<T, HF><<<grid_blocks(n_idx), 256, 0, stream>>>(
                    static_cast<const T*>(x), idx0, idx1, static_cast<T*>(out),
                    dim0, dim1, n_idx, idx0_is_i64, idx1_is_i64, fault);
                return;
            }
            int64_t tot = n_idx * inn;
            int blocks = grid_blocks(tot);
            if (tot <= 0x7fffffffLL && inn >= 1 && inn <= 0x7fffffffLL) {
                FastDivmod dm = make_fast_divmod(static_cast<uint32_t>(inn));
                k_gather_fancy2d_u32_t<T, HF><<<blocks, 256, 0, stream>>>(
                    static_cast<const T*>(x), idx0, idx1, static_cast<T*>(out),
                    dim0, dim1, static_cast<uint32_t>(tot), static_cast<uint32_t>(inn), dm,
                    idx0_is_i64, idx1_is_i64, fault);
            } else {
                k_gather_fancy2d_i64_t<T, HF><<<blocks, 256, 0, stream>>>(
                    static_cast<const T*>(x), idx0, idx1, static_cast<T*>(out),
                    dim0, dim1, n_idx, inn, idx0_is_i64, idx1_is_i64, fault);
            }
        };
        int64_t inner_bytes = inner * elem_bytes;
        if ((inner_bytes & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
            launch(int4{}, inner_bytes >> 4);
        } else if (elem_bytes == 4) {
            launch(uint32_t{}, inner);
        } else if (elem_bytes == 2) {
            launch(uint16_t{}, inner);
        } else if (elem_bytes == 8) {
            launch(uint64_t{}, inner);
        } else {
            launch(uint8_t{}, inner);
        }
    };
    if (fault) run_with_fault(std::true_type{});
    else       run_with_fault(std::false_type{});
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_flatten_fancy2d_idx(
    const void* idx0, const void* idx1, int64_t* out_flat,
    int64_t dim0, int64_t dim1, int64_t n_idx,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
) {
    if (n_idx <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    int blocks = grid_blocks(n_idx);
    if (fault) {
        k_flatten_fancy2d_idx<true><<<blocks, 256, 0, stream>>>(
            idx0, idx1, out_flat, dim0, dim1, n_idx, idx0_is_i64, idx1_is_i64, fault);
    } else {
        k_flatten_fancy2d_idx<false><<<blocks, 256, 0, stream>>>(
            idx0, idx1, out_flat, dim0, dim1, n_idx, idx0_is_i64, idx1_is_i64, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
