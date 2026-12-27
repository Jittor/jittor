// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA forward & backward kernels for pooling (avg_pool2d/3d,
// adaptive_avg_pool2d, max_pool2d/3d), vision (grid_sample_2d, resize_2d,
// affine_grid_4d), and 4D padding (constant/replicate/reflect/circular).
// FP32 forward avg_pool/grid_sample/resize_bilinear/affine_grid already live
// in elementwise_f32.cu; this file adds 16f forwards, multi-dtype max_pool/
// resize/grid_sample/pad, and unified multi-dtype backward kernels.

#include "common.cuh"

namespace jittor {
using namespace fast_ops_detail;

namespace {

static inline uint16_t host_f32_to_fp16_bits_vp(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline uint16_t host_f32_to_bf16_bits_vp(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

template <int DTYPE>
struct VpAcc {
    using type = float;
};
template <>
struct VpAcc<3> {
    using type = double;
};

template <int DTYPE>
__device__ __forceinline__ typename VpAcc<DTYPE>::type load_vp(const void* base, int64_t idx) {
    if constexpr (DTYPE == 3) {
        return static_cast<const double*>(base)[idx];
    } else {
        return load_elem_f32<DTYPE>(base, idx);
    }
}

template <int DTYPE>
__device__ __forceinline__ void store_vp(void* base, int64_t idx, typename VpAcc<DTYPE>::type val) {
    if constexpr (DTYPE == 3) {
        static_cast<double*>(base)[idx] = val;
    } else {
        store_elem_f32<DTYPE>(base, idx, val);
    }
}

template <int DTYPE>
__device__ __forceinline__ void atomic_add_vp(void* base, int64_t idx, typename VpAcc<DTYPE>::type delta) {
    if (delta == static_cast<typename VpAcc<DTYPE>::type>(0)) return;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
        atomicAdd(static_cast<double*>(base) + idx, delta);
#else
        unsigned long long* addr = reinterpret_cast<unsigned long long*>(static_cast<double*>(base) + idx);
        unsigned long long old = *addr, assumed;
        do {
            assumed = old;
            double next_val = __longlong_as_double(static_cast<long long>(assumed)) + delta;
            old = atomicCAS(addr, assumed, static_cast<unsigned long long>(__double_as_longlong(next_val)));
        } while (assumed != old);
#endif
    }
}

// ---- Affine Grid 4D (16f) ----
template <int DTYPE>
__global__ void k_affine_grid_4d_t(
    const void* __restrict__ theta, void* __restrict__ out,
    int64_t N, int64_t H, int64_t W, int align_corners
) {
    const int64_t HW = H * W;
    const int64_t total = N * HW;
    const float sx = (W > 1) ? (2.0f / static_cast<float>(W - 1)) : 0.0f;
    const float sy = (H > 1) ? (2.0f / static_cast<float>(H - 1)) : 0.0f;
    const float fx = align_corners ? 1.0f : (static_cast<float>(W - 1) / static_cast<float>(W));
    const float fy = align_corners ? 1.0f : (static_cast<float>(H - 1) / static_cast<float>(H));
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t n = idx / HW;
        int64_t rem = idx - n * HW;
        int64_t h = rem / W;
        int64_t w = rem - h * W;
        float x = (W > 1) ? ((static_cast<float>(w) * sx - 1.0f) * fx) : 0.0f;
        float y = (H > 1) ? ((static_cast<float>(h) * sy - 1.0f) * fy) : 0.0f;
        int64_t tb = n * 6;
        float ox = load_elem_f32<DTYPE>(theta, tb + 0) * x + load_elem_f32<DTYPE>(theta, tb + 1) * y + load_elem_f32<DTYPE>(theta, tb + 2);
        float oy = load_elem_f32<DTYPE>(theta, tb + 3) * x + load_elem_f32<DTYPE>(theta, tb + 4) * y + load_elem_f32<DTYPE>(theta, tb + 5);
        store_elem_f32<DTYPE>(out, idx * 2, ox);
        store_elem_f32<DTYPE>(out, idx * 2 + 1, oy);
    }
}

// ---- AvgPool 2D / 3D / AdaptiveAvgPool 2D (16f forward + multi-dtype zero-atomic backward) ----
template <int DTYPE, int GROUP_SIZE, bool USE_F64_ACC>
__global__ __launch_bounds__(256) void k_global_aap2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t HW
) {
    using AccT = typename std::conditional<USE_F64_ACC || (DTYPE == 3), double, float>::type;
    constexpr int GROUPS_PER_BLK = 256 / GROUP_SIZE;
    const int tid = static_cast<int>(threadIdx.x);
    const int group_in_blk = tid / GROUP_SIZE;
    const int lane = tid - group_in_blk * GROUP_SIZE;
    const int64_t stride_nc = static_cast<int64_t>(gridDim.x) * GROUPS_PER_BLK;
    const AccT inv_hw = static_cast<AccT>(1) / static_cast<AccT>(HW);

    __shared__ AccT smem[8];

    for (int64_t nc = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_BLK + group_in_blk;
         nc < NC;
         nc += stride_nc) {
        const int64_t base = nc * HW;
        AccT sum = static_cast<AccT>(0);
        for (int64_t i = lane; i < HW; i += GROUP_SIZE) {
            if constexpr (USE_F64_ACC && DTYPE != 3) {
                sum += static_cast<double>(load_vp<DTYPE>(xp, base + i));
            } else {
                sum += static_cast<AccT>(load_vp<DTYPE>(xp, base + i));
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if constexpr (GROUP_SIZE == 32) {
            if (lane == 0) {
                if constexpr (DTYPE == 3) store_vp<3>(yp, nc, sum * inv_hw);
                else store_vp<DTYPE>(yp, nc, static_cast<float>(sum * inv_hw));
            }
        } else {
            const int warp_id = tid >> 5;
            const int wlane = tid & 31;
            if (wlane == 0) smem[warp_id] = sum;
            __syncthreads();
            if (warp_id == 0) {
                AccT bsum = (wlane < 8) ? smem[wlane] : static_cast<AccT>(0);
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    bsum += __shfl_down_sync(0xffffffffu, bsum, offset);
                }
                if (wlane == 0) {
                    if constexpr (DTYPE == 3) store_vp<3>(yp, nc, bsum * inv_hw);
                    else store_vp<DTYPE>(yp, nc, static_cast<float>(bsum * inv_hw));
                }
            }
            __syncthreads();
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_aap2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t h0 = (oh * H) / oH, h1 = ((oh + 1) * H + oH - 1) / oH;
        const int64_t dh = h1 - h0;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t w0 = (ow * W) / oW, w1 = ((ow + 1) * W + oW - 1) / oW;
            const AccT inv = static_cast<AccT>(1) / (static_cast<AccT>(dh) * static_cast<AccT>(w1 - w0));
            const int64_t o_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t pbase = nc * HW;
                AccT sum = static_cast<AccT>(0);
                for (int64_t ih = h0; ih < h1; ++ih) {
                    const int64_t ro = pbase + ih * W;
                    for (int64_t iw = w0; iw < w1; ++iw) sum += load_vp<DTYPE>(xp, ro + iw);
                }
                store_vp<DTYPE>(yp, nc * oHW + o_off, sum * inv);
            }
        }
    }
}

// Register-only NHWC vector unpack/accumulate/pack helpers (zero local-memory spills).
template <int DTYPE, typename VecT, int VEC, typename AccT>
__device__ __forceinline__ void nhwc_accum_vec(AccT (&sum)[VEC], VecT v) {
    if constexpr (DTYPE == 0 && VEC == 4) {
        sum[0] += __uint_as_float(v.x); sum[1] += __uint_as_float(v.y);
        sum[2] += __uint_as_float(v.z); sum[3] += __uint_as_float(v.w);
    } else if constexpr (DTYPE == 0 && VEC == 2) {
        sum[0] += __uint_as_float(v.x); sum[1] += __uint_as_float(v.y);
    } else if constexpr ((DTYPE == 1 || DTYPE == 2) && VEC == 8) {
        constexpr bool IS_BF16 = (DTYPE == 2);
        float a, b;
        unpack_pair_16f<IS_BF16>(v.x, a, b); sum[0] += a; sum[1] += b;
        unpack_pair_16f<IS_BF16>(v.y, a, b); sum[2] += a; sum[3] += b;
        unpack_pair_16f<IS_BF16>(v.z, a, b); sum[4] += a; sum[5] += b;
        unpack_pair_16f<IS_BF16>(v.w, a, b); sum[6] += a; sum[7] += b;
    } else if constexpr ((DTYPE == 1 || DTYPE == 2) && VEC == 4) {
        constexpr bool IS_BF16 = (DTYPE == 2);
        float a, b;
        unpack_pair_16f<IS_BF16>(v.x, a, b); sum[0] += a; sum[1] += b;
        unpack_pair_16f<IS_BF16>(v.y, a, b); sum[2] += a; sum[3] += b;
    } else if constexpr (DTYPE == 3 && VEC == 2) {
        sum[0] += __hiloint2double(static_cast<int>(v.y), static_cast<int>(v.x));
        sum[1] += __hiloint2double(static_cast<int>(v.w), static_cast<int>(v.z));
    } else if constexpr (DTYPE == 1 && VEC == 1) {
        sum[0] += fp16_bits_to_f32(v);
    } else if constexpr (DTYPE == 2 && VEC == 1) {
        sum[0] += bf16_bits_to_f32(v);
    } else {
        sum[0] += v;
    }
}

template <int DTYPE, typename VecT, int VEC, typename AccT>
__device__ __forceinline__ VecT nhwc_pack_vec(const AccT (&sum)[VEC], AccT inv) {
    if constexpr (DTYPE == 0 && VEC == 4) {
        return make_uint4(
            __float_as_uint(sum[0] * inv), __float_as_uint(sum[1] * inv),
            __float_as_uint(sum[2] * inv), __float_as_uint(sum[3] * inv));
    } else if constexpr (DTYPE == 0 && VEC == 2) {
        return make_uint2(__float_as_uint(sum[0] * inv), __float_as_uint(sum[1] * inv));
    } else if constexpr ((DTYPE == 1 || DTYPE == 2) && VEC == 8) {
        auto to16 = [](float x) -> uint16_t {
            if constexpr (DTYPE == 2) return f32_to_bf16_bits(x);
            else return f32_to_fp16_bits(x);
        };
        return make_uint4(
            static_cast<unsigned int>(to16(sum[0] * inv)) | (static_cast<unsigned int>(to16(sum[1] * inv)) << 16),
            static_cast<unsigned int>(to16(sum[2] * inv)) | (static_cast<unsigned int>(to16(sum[3] * inv)) << 16),
            static_cast<unsigned int>(to16(sum[4] * inv)) | (static_cast<unsigned int>(to16(sum[5] * inv)) << 16),
            static_cast<unsigned int>(to16(sum[6] * inv)) | (static_cast<unsigned int>(to16(sum[7] * inv)) << 16));
    } else if constexpr ((DTYPE == 1 || DTYPE == 2) && VEC == 4) {
        auto to16 = [](float x) -> uint16_t {
            if constexpr (DTYPE == 2) return f32_to_bf16_bits(x);
            else return f32_to_fp16_bits(x);
        };
        return make_uint2(
            static_cast<unsigned int>(to16(sum[0] * inv)) | (static_cast<unsigned int>(to16(sum[1] * inv)) << 16),
            static_cast<unsigned int>(to16(sum[2] * inv)) | (static_cast<unsigned int>(to16(sum[3] * inv)) << 16));
    } else if constexpr (DTYPE == 3 && VEC == 2) {
        double d0 = sum[0] * inv, d1 = sum[1] * inv;
        return make_uint4(
            static_cast<unsigned int>(__double2loint(d0)), static_cast<unsigned int>(__double2hiint(d0)),
            static_cast<unsigned int>(__double2loint(d1)), static_cast<unsigned int>(__double2hiint(d1)));
    } else if constexpr (DTYPE == 1 && VEC == 1) {
        return f32_to_fp16_bits(sum[0] * inv);
    } else if constexpr (DTYPE == 2 && VEC == 1) {
        return f32_to_bf16_bits(sum[0] * inv);
    } else {
        return sum[0] * inv;
    }
}

template <int DTYPE, typename VecT, int VEC>
__global__ __launch_bounds__(256, 2) void k_aap2d_nhwc_t(
    const VecT* __restrict__ xp, VecT* __restrict__ yp,
    int64_t N, int H, int W, int oH, int oW, int Cvec
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t total = N * oHW * static_cast<int64_t>(Cvec);
    const int64_t in_row_stride = static_cast<int64_t>(W) * Cvec;
    const int64_t in_batch_stride = static_cast<int64_t>(H) * in_row_stride;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t pix = idx / Cvec;
        const int cv = static_cast<int>(idx - pix * Cvec);
        const int64_t n = pix / oHW;
        const int64_t rem = pix - n * oHW;
        const int oh = static_cast<int>(rem / oW);
        const int ow = static_cast<int>(rem - static_cast<int64_t>(oh) * oW);

        const int h0 = static_cast<int>((static_cast<int64_t>(oh) * H) / oH);
        const int h1 = static_cast<int>((static_cast<int64_t>(oh + 1) * H + oH - 1) / oH);
        const int w0 = static_cast<int>((static_cast<int64_t>(ow) * W) / oW);
        const int w1 = static_cast<int>((static_cast<int64_t>(ow + 1) * W + oW - 1) / oW);

        AccT sum[VEC];
        #pragma unroll
        for (int k = 0; k < VEC; ++k) sum[k] = static_cast<AccT>(0);

        const VecT* base = xp + n * in_batch_stride + cv;
        for (int ih = h0; ih < h1; ++ih) {
            const VecT* row = base + static_cast<int64_t>(ih) * in_row_stride;
            for (int iw = w0; iw < w1; ++iw) {
                const VecT v = __ldg(&row[static_cast<int64_t>(iw) * Cvec]);
                nhwc_accum_vec<DTYPE, VecT, VEC>(sum, v);
            }
        }
        const int64_t area = static_cast<int64_t>(h1 - h0) * static_cast<int64_t>(w1 - w0);
        const AccT inv = static_cast<AccT>(1) / static_cast<AccT>(area);
        yp[idx] = nhwc_pack_vec<DTYPE, VecT, VEC>(sum, inv);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_aap2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; ih < H; ih += sy) {
        const int64_t oh0 = (ih * oH) / H;
        const int64_t oh1_raw = ((ih + 1) * oH - 1) / H;
        const int64_t oh1 = (oh1_raw < oH - 1) ? oh1_raw : (oH - 1);
        for (int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; iw < W; iw += sx) {
            const int64_t ow0 = (iw * oW) / W;
            const int64_t ow1_raw = ((iw + 1) * oW - 1) / W;
            const int64_t ow1 = (ow1_raw < oW - 1) ? ow1_raw : (oW - 1);
            const int64_t in_off = ih * W + iw;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t obase = nc * oHW;
                AccT acc = static_cast<AccT>(0);
                for (int64_t oh = oh0; oh <= oh1; ++oh) {
                    const int64_t h0 = (oh * H) / oH, h1 = ((oh + 1) * H + oH - 1) / oH;
                    if (ih < h0 || ih >= h1) continue;
                    const int64_t dh = h1 - h0;
                    for (int64_t ow = ow0; ow <= ow1; ++ow) {
                        const int64_t w0 = (ow * W) / oW, w1 = ((ow + 1) * W + oW - 1) / oW;
                        if (iw < w0 || iw >= w1) continue;
                        const AccT inv = static_cast<AccT>(1) / (static_cast<AccT>(dh) * static_cast<AccT>(w1 - w0));
                        acc += load_vp<DTYPE>(dyp, obase + oh * oW + ow) * inv;
                    }
                }
                store_vp<DTYPE>(dxp, nc * HW + in_off, acc);
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool2d_2x2s2_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t HW = H * W, oHW = oH * oW;
    constexpr uintptr_t kAlignMask = (DTYPE == 0) ? 7u : 3u;
    const bool aligned2 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(xp) & kAlignMask) == 0);
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t ih = oh << 1;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t iw = ow << 1;
            const int64_t in_off = ih * W + iw;
            const int64_t out_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t p0 = nc * HW + in_off;
                const int64_t p1 = p0 + W;
                float a0, a1, b0, b1;
                if constexpr (DTYPE == 0) {
                    const float* xf = static_cast<const float*>(xp);
                    if (aligned2) {
                        float2 r0 = *reinterpret_cast<const float2*>(xf + p0);
                        float2 r1 = *reinterpret_cast<const float2*>(xf + p1);
                        a0 = r0.x; a1 = r0.y; b0 = r1.x; b1 = r1.y;
                    } else {
                        a0 = xf[p0]; a1 = xf[p0 + 1]; b0 = xf[p1]; b1 = xf[p1 + 1];
                    }
                } else {
                    constexpr bool IS_BF16 = (DTYPE == 2);
                    const uint16_t* x16 = static_cast<const uint16_t*>(xp);
                    if (aligned2) {
                        unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p0), a0, a1);
                        unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p1), b0, b1);
                    } else {
                        a0 = load_elem_f32<DTYPE>(xp, p0); a1 = load_elem_f32<DTYPE>(xp, p0 + 1);
                        b0 = load_elem_f32<DTYPE>(xp, p1); b1 = load_elem_f32<DTYPE>(xp, p1 + 1);
                    }
                }
                store_elem_f32<DTYPE>(yp, nc * oHW + out_off, (a0 + a1 + b0 + b1) * 0.25f);
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_avgpool2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int count_pad
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t hs = oh * sH - pH;
        const int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t h1 = hs + kH < H ? hs + kH : H;
        int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
        if (dh < 1) dh = 1;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t ws = ow * sW - pW;
            const int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
            const int64_t w0 = ws > 0 ? ws : 0;
            const int64_t w1 = ws + kW < W ? ws + kW : W;
            int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
            if (dw < 1) dw = 1;
            const AccT inv_area = static_cast<AccT>(1) / (static_cast<AccT>(dh) * static_cast<AccT>(dw));
            const int64_t out_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t pbase = nc * HW;
                AccT sum = static_cast<AccT>(0);
                for (int64_t ih = h0; ih < h1; ++ih) {
                    const int64_t ro = pbase + ih * W;
                    for (int64_t iw = w0; iw < w1; ++iw) sum += load_vp<DTYPE>(xp, ro + iw);
                }
                store_vp<DTYPE>(yp, nc * oHW + out_off, sum * inv_area);
            }
        }
    }
}

__device__ __forceinline__ int64_t avg_win_len64(int64_t start, int64_t k, int64_t dim, int64_t pad, int count_pad) {
    if (count_pad) {
        const int64_t end_p = (start + k < dim + pad) ? (start + k) : (dim + pad);
        const int64_t d = end_p - start;
        return d < 1 ? 1 : d;
    }
    const int64_t s0 = start > 0 ? start : 0;
    const int64_t s1 = (start + k < dim) ? (start + k) : dim;
    const int64_t d = s1 - s0;
    return d < 1 ? 1 : d;
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_avgpool2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int H, int W, int oH, int oW,
    int kH, int kW, int sH, int sW, int pH, int pW, int count_pad
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; ih < H; ih += sy) {
        const int64_t ih_p = ih + pH;
        const int64_t ph_s = (ih_p < kH) ? 0 : ((ih_p - kH) / sH + 1);
        const int64_t ph_e_raw = ih_p / sH + 1;
        const int64_t ph_e = (ph_e_raw < oH) ? ph_e_raw : oH;
        for (int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; iw < W; iw += sx) {
            const int64_t iw_p = iw + pW;
            const int64_t pw_s = (iw_p < kW) ? 0 : ((iw_p - kW) / sW + 1);
            const int64_t pw_e_raw = iw_p / sW + 1;
            const int64_t pw_e = (pw_e_raw < oW) ? pw_e_raw : oW;
            const int64_t in_off = ih * W + iw;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t obase = nc * oHW;
                AccT acc = static_cast<AccT>(0);
                for (int64_t oh = ph_s; oh < ph_e; ++oh) {
                    const AccT dh_f = static_cast<AccT>(avg_win_len64(oh * sH - pH, kH, H, pH, count_pad));
                    const int64_t orow = obase + oh * oW;
                    for (int64_t ow = pw_s; ow < pw_e; ++ow) {
                        const AccT dw_f = static_cast<AccT>(avg_win_len64(ow * sW - pW, kW, W, pW, count_pad));
                        acc += load_vp<DTYPE>(dyp, orow + ow) / (dh_f * dw_f);
                    }
                }
                store_vp<DTYPE>(dxp, nc * HW + in_off, acc);
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_avgpool3d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int D, int H, int W,
    int oD, int oH, int oW,
    int kD, int kH, int kW,
    int sD, int sH, int sW,
    int pD, int pH, int pW, int count_pad
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t DHW = static_cast<int64_t>(D) * HW;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t oDHW = static_cast<int64_t>(oD) * oHW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gz = static_cast<int64_t>(gridDim.z);
    const int64_t step_nc = gz / oD;
    const int64_t step_od = gz - step_nc * oD;
    const int64_t init_nc = static_cast<int64_t>(blockIdx.z) / oD;
    const int64_t init_od = static_cast<int64_t>(blockIdx.z) - init_nc * oD;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t hs = oh * sH - pH;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t h1 = (hs + kH < H) ? (hs + kH) : H;
        const AccT dh_f = static_cast<AccT>(avg_win_len64(hs, kH, H, pH, count_pad));
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t ws = ow * sW - pW;
            const int64_t w0 = ws > 0 ? ws : 0;
            const int64_t w1 = (ws + kW < W) ? (ws + kW) : W;
            const AccT dhdw_f = dh_f * static_cast<AccT>(avg_win_len64(ws, kW, W, pW, count_pad));
            const int64_t o_hw_off = oh * oW + ow;
            int64_t nc = init_nc;
            int64_t od = init_od;
            while (nc < NC) {
                const int64_t ds = od * sD - pD;
                const int64_t d0 = ds > 0 ? ds : 0;
                const int64_t d1 = (ds + kD < D) ? (ds + kD) : D;
                const AccT dd_f = static_cast<AccT>(avg_win_len64(ds, kD, D, pD, count_pad));
                const int64_t vbase = nc * DHW;
                AccT sum = static_cast<AccT>(0);
                for (int64_t id = d0; id < d1; ++id) {
                    const int64_t dof = vbase + id * HW;
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const int64_t ro = dof + ih * W;
                        for (int64_t iw = w0; iw < w1; ++iw) sum += load_vp<DTYPE>(xp, ro + iw);
                    }
                }
                store_vp<DTYPE>(yp, nc * oDHW + od * oHW + o_hw_off, sum / (dd_f * dhdw_f));
                nc += step_nc;
                od += step_od;
                if (od >= oD) { od -= oD; ++nc; }
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256, 2) void k_avgpool3d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int D, int H, int W,
    int oD, int oH, int oW,
    int kD, int kH, int kW,
    int sD, int sH, int sW,
    int pD, int pH, int pW, int count_pad
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t DHW = static_cast<int64_t>(D) * HW;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t oDHW = static_cast<int64_t>(oD) * oHW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gz = static_cast<int64_t>(gridDim.z);
    const int64_t step_nc = gz / D;
    const int64_t step_id = gz - step_nc * D;
    const int64_t init_nc = static_cast<int64_t>(blockIdx.z) / D;
    const int64_t init_id = static_cast<int64_t>(blockIdx.z) - init_nc * D;
    for (int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; ih < H; ih += sy) {
        const int64_t ih_p = ih + pH;
        const int64_t ph_s = (ih_p < kH) ? 0 : ((ih_p - kH) / sH + 1);
        const int64_t ph_e_raw = ih_p / sH + 1;
        const int64_t ph_e = (ph_e_raw < oH) ? ph_e_raw : oH;
        for (int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; iw < W; iw += sx) {
            const int64_t iw_p = iw + pW;
            const int64_t pw_s = (iw_p < kW) ? 0 : ((iw_p - kW) / sW + 1);
            const int64_t pw_e_raw = iw_p / sW + 1;
            const int64_t pw_e = (pw_e_raw < oW) ? pw_e_raw : oW;
            const int64_t hw_off = ih * W + iw;
            int64_t nc = init_nc;
            int64_t id = init_id;
            while (nc < NC) {
                const int64_t id_p = id + pD;
                const int64_t pd_s = (id_p < kD) ? 0 : ((id_p - kD) / sD + 1);
                const int64_t pd_e_raw = id_p / sD + 1;
                const int64_t pd_e = (pd_e_raw < oD) ? pd_e_raw : oD;
                const int64_t obase = nc * oDHW;
                AccT acc = static_cast<AccT>(0);
                for (int64_t od = pd_s; od < pd_e; ++od) {
                    const AccT dd_f = static_cast<AccT>(avg_win_len64(od * sD - pD, kD, D, pD, count_pad));
                    const int64_t od_off = obase + od * oHW;
                    for (int64_t oh = ph_s; oh < ph_e; ++oh) {
                        const AccT dddh_f = dd_f * static_cast<AccT>(avg_win_len64(oh * sH - pH, kH, H, pH, count_pad));
                        const int64_t orow = od_off + oh * oW;
                        for (int64_t ow = pw_s; ow < pw_e; ++ow) {
                            const AccT dw_f = static_cast<AccT>(avg_win_len64(ow * sW - pW, kW, W, pW, count_pad));
                            acc += load_vp<DTYPE>(dyp, orow + ow) / (dddh_f * dw_f);
                        }
                    }
                }
                store_vp<DTYPE>(dxp, nc * DHW + id * HW + hw_off, acc);
                nc += step_nc;
                id += step_id;
                if (id >= D) { id -= D; ++nc; }
            }
        }
    }
}

// ---- MaxPool 2D / 3D (forward with optional exact indices + unified scatter-add backward) ----
__device__ __forceinline__ float max2_nan_vp(float a, float b) {
    return (isnan(b) || b > a) ? b : a;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_maxpool2d_2x2s2_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t HW = H * W, oHW = oH * oW;
    constexpr uintptr_t kAlignMask = (DTYPE == 0) ? 7u : 3u;
    const bool aligned2 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(xp) & kAlignMask) == 0);
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t ih = oh << 1;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t iw = ow << 1;
            const int64_t in_off = ih * W + iw;
            const int64_t out_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t p0 = nc * HW + in_off;
                const int64_t p1 = p0 + W;
                float a0, a1, b0, b1;
                if constexpr (DTYPE == 0) {
                    const float* xf = static_cast<const float*>(xp);
                    if (aligned2) {
                        float2 r0 = *reinterpret_cast<const float2*>(xf + p0);
                        float2 r1 = *reinterpret_cast<const float2*>(xf + p1);
                        a0 = r0.x; a1 = r0.y; b0 = r1.x; b1 = r1.y;
                    } else {
                        a0 = xf[p0]; a1 = xf[p0 + 1]; b0 = xf[p1]; b1 = xf[p1 + 1];
                    }
                } else {
                    constexpr bool IS_BF16 = (DTYPE == 2);
                    const uint16_t* x16 = static_cast<const uint16_t*>(xp);
                    if (aligned2) {
                        unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p0), a0, a1);
                        unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p1), b0, b1);
                    } else {
                        a0 = load_elem_f32<DTYPE>(xp, p0); a1 = load_elem_f32<DTYPE>(xp, p0 + 1);
                        b0 = load_elem_f32<DTYPE>(xp, p1); b1 = load_elem_f32<DTYPE>(xp, p1 + 1);
                    }
                }
                float best = max2_nan_vp(max2_nan_vp(a0, a1), max2_nan_vp(b0, b1));
                store_elem_f32<DTYPE>(yp, nc * oHW + out_off, best);
            }
        }
    }
}

template <int DTYPE, bool WRITE_IDX>
__global__ __launch_bounds__(256, 2) void k_maxpool2d_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t* __restrict__ idxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t oHW = oH * oW, HW = H * W;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t hs = oh * sH - pH;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t h1 = hs + kH < H ? hs + kH : H;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t ws = ow * sW - pW;
            const int64_t w0 = ws > 0 ? ws : 0;
            const int64_t w1 = ws + kW < W ? ws + kW : W;
            const int64_t out_hw = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t pbase = nc * HW;
                AccT best = (DTYPE == 3) ? static_cast<AccT>(-CUDART_INF) : static_cast<AccT>(-CUDART_INF_F);
                int64_t best_idx = h0 * W + w0;
                bool has = false;
                for (int64_t ih = h0; ih < h1; ++ih) {
                    const int64_t ro = ih * W;
                    for (int64_t iw = w0; iw < w1; ++iw) {
                        AccT v = load_vp<DTYPE>(xp, pbase + ro + iw);
                        if (!has || (!isnan(best) && (isnan(v) || v > best))) {
                            best = v;
                            best_idx = ro + iw;
                            has = true;
                        }
                    }
                }
                const int64_t out_pos = nc * oHW + out_hw;
                store_vp<DTYPE>(yp, out_pos, best);
                if constexpr (WRITE_IDX) idxp[out_pos] = best_idx;
            }
        }
    }
}

template <int DTYPE, bool WRITE_IDX>
__global__ __launch_bounds__(256, 2) void k_maxpool3d_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t* __restrict__ idxp,
    int64_t NC, int D, int H, int W,
    int oD, int oH, int oW,
    int kD, int kH, int kW,
    int sD, int sH, int sW,
    int pD, int pH, int pW
) {
    using AccT = typename VpAcc<DTYPE>::type;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t oDHW = static_cast<int64_t>(oD) * oHW;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t DHW = static_cast<int64_t>(D) * HW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gz = static_cast<int64_t>(gridDim.z);
    const int64_t step_nc = gz / oD;
    const int64_t step_od = gz - step_nc * oD;
    const int64_t init_nc = static_cast<int64_t>(blockIdx.z) / oD;
    const int64_t init_od = static_cast<int64_t>(blockIdx.z) - init_nc * oD;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        const int64_t hs = oh * sH - pH;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t h1 = (hs + kH < H) ? (hs + kH) : H;
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            const int64_t ws = ow * sW - pW;
            const int64_t w0 = ws > 0 ? ws : 0;
            const int64_t w1 = (ws + kW < W) ? (ws + kW) : W;
            const int64_t o_hw_off = oh * oW + ow;
            int64_t nc = init_nc;
            int64_t od = init_od;
            while (nc < NC) {
                const int64_t ds = od * sD - pD;
                const int64_t d0 = ds > 0 ? ds : 0;
                const int64_t d1 = (ds + kD < D) ? (ds + kD) : D;
                const int64_t vbase = nc * DHW;
                AccT best = (DTYPE == 3) ? static_cast<AccT>(-CUDART_INF) : static_cast<AccT>(-CUDART_INF_F);
                int64_t best_idx = d0 * HW + h0 * W + w0;
                bool has = false;
                for (int64_t id = d0; id < d1; ++id) {
                    const int64_t dof = id * HW;
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const int64_t ro = dof + ih * W;
                        for (int64_t iw = w0; iw < w1; ++iw) {
                            AccT v = load_vp<DTYPE>(xp, vbase + ro + iw);
                            if (!has || (!isnan(best) && (isnan(v) || v > best))) {
                                best = v;
                                best_idx = ro + iw;
                                has = true;
                            }
                        }
                    }
                }
                const int64_t out_pos = nc * oDHW + od * oHW + o_hw_off;
                store_vp<DTYPE>(yp, out_pos, best);
                if constexpr (WRITE_IDX) idxp[out_pos] = best_idx;
                nc += step_nc;
                od += step_od;
                if (od >= oD) { od -= oD; ++nc; }
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_maxpool_bwd_scatter(
    const void* __restrict__ dyp, const int64_t* __restrict__ idxp, void* __restrict__ dxp,
    int64_t NC, int64_t in_spatial, int64_t out_spatial
) {
    const int64_t total = NC * out_spatial;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t nc = pos / out_spatial;
        int64_t sp = idxp[pos];
        if (sp >= 0 && sp < in_spatial) {
            atomic_add_vp<DTYPE>(dxp, nc * in_spatial + sp, load_vp<DTYPE>(dyp, pos));
        }
    }
}

// ---- Grid Sample 2D (forward + exact backward for both dx and dgrid) ----
__device__ __forceinline__ float gs_coord_grad_f32(
    float c, int64_t sz, int pad, int align, float& d_ix_dc
) {
    float mult = align ? (0.5f * static_cast<float>(sz - 1)) : (0.5f * static_cast<float>(sz));
    float u = align ? (((c + 1.0f) * 0.5f) * static_cast<float>(sz - 1))
                    : (((c + 1.0f) * static_cast<float>(sz) - 1.0f) * 0.5f);
    if (pad == 0) {
        d_ix_dc = mult;
        return u;
    }
    if (pad == 1) {
        if (u <= 0.0f) { d_ix_dc = 0.0f; return 0.0f; }
        if (u >= static_cast<float>(sz - 1)) { d_ix_dc = 0.0f; return static_cast<float>(sz - 1); }
        d_ix_dc = mult;
        return u;
    }
    // pad == 2: reflection
    float tlo = align ? 0.0f : -1.0f;
    float thi = align ? static_cast<float>(2 * (sz - 1)) : static_cast<float>(2 * sz - 1);
    if (tlo == thi) {
        d_ix_dc = 0.0f;
        return 0.0f;
    }
    float m = tlo * 0.5f;
    float span = (thi - tlo) * 0.5f;
    float diff = u - m;
    float a = ::fabsf(diff);
    float ex = ::fmodf(a, span);
    int64_t fl = static_cast<int64_t>(::floorf(a / span));
    float v;
    float sgn = (diff < 0.0f) ? -1.0f : 1.0f;
    float dv_du;
    if ((fl & 1LL) == 0) {
        v = ex + m;
        dv_du = sgn;
    } else {
        v = span - ex + m;
        dv_du = -sgn;
    }
    if (v <= 0.0f) { d_ix_dc = 0.0f; return 0.0f; }
    if (v >= static_cast<float>(sz - 1)) { d_ix_dc = 0.0f; return static_cast<float>(sz - 1); }
    d_ix_dc = mult * dv_du;
    return v;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_grid_sample_2d_nchw_fast(
    const void* __restrict__ xp, const void* __restrict__ gp, void* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int pad, int align
) {
    constexpr int CH_TILE = 8;
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * CH_TILE;
    const int64_t c_end = (c0 + CH_TILE < C) ? (c0 + CH_TILE) : C;
    const int64_t c_cnt = c_end - c0;
    if (c_cnt <= 0) return;

    for (int64_t n = blockIdx.z; n < N; n += gridDim.z) {
        const int64_t grid_n = n * oHW;
        const int64_t x_nc0 = (n * C + c0) * HW;
        const int64_t y_nc0 = (n * C + c0) * oHW;
        for (int64_t hw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             hw < oHW;
             hw += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            int64_t go = (grid_n + hw) * 2;
            float dummy;
            float ix = gs_coord_grad_f32(load_elem_f32<DTYPE>(gp, go), W, pad, align, dummy);
            float iy = gs_coord_grad_f32(load_elem_f32<DTYPE>(gp, go + 1), H, pad, align, dummy);
            int64_t y_off = y_nc0 + hw;
            if (mode == 1) {
                int64_t ixn = static_cast<int64_t>(::rintf(ix));
                int64_t iyn = static_cast<int64_t>(::rintf(iy));
                if (ixn >= 0 && ixn < W && iyn >= 0 && iyn < H) {
                    int64_t x_off = x_nc0 + iyn * W + ixn;
                    for (int64_t dc = 0; dc < c_cnt; ++dc) {
                        store_elem_f32<DTYPE>(yp, y_off + dc * oHW, load_elem_f32<DTYPE>(xp, x_off + dc * HW));
                    }
                } else {
                    for (int64_t dc = 0; dc < c_cnt; ++dc) {
                        store_elem_f32<DTYPE>(yp, y_off + dc * oHW, 0.0f);
                    }
                }
            } else {
                int64_t ix0 = static_cast<int64_t>(::floorf(ix));
                int64_t iy0 = static_cast<int64_t>(::floorf(iy));
                int64_t ix1 = ix0 + 1, iy1 = iy0 + 1;
                float dx = ix - static_cast<float>(ix0);
                float dy = iy - static_cast<float>(iy0);
                float dnx = static_cast<float>(ix1) - ix;
                float dny = static_cast<float>(iy1) - iy;
                float w00 = dnx * dny, w10 = dnx * dy, w01 = dx * dny, w11 = dx * dy;
                bool ok_y0 = (iy0 >= 0 && iy0 < H), ok_y1 = (iy1 >= 0 && iy1 < H);
                bool ok_x0 = (ix0 >= 0 && ix0 < W), ok_x1 = (ix1 >= 0 && ix1 < W);
                bool b00 = ok_y0 && ok_x0, b10 = ok_y1 && ok_x0, b01 = ok_y0 && ok_x1, b11 = ok_y1 && ok_x1;
                int64_t p00 = x_nc0 + iy0 * W + ix0;
                int64_t p10 = x_nc0 + iy1 * W + ix0;
                int64_t p01 = x_nc0 + iy0 * W + ix1;
                int64_t p11 = x_nc0 + iy1 * W + ix1;
                for (int64_t dc = 0; dc < c_cnt; ++dc) {
                    int64_t c_off = dc * HW;
                    float val = 0.0f;
                    if (b00) val += load_elem_f32<DTYPE>(xp, p00 + c_off) * w00;
                    if (b10) val += load_elem_f32<DTYPE>(xp, p10 + c_off) * w10;
                    if (b01) val += load_elem_f32<DTYPE>(xp, p01 + c_off) * w01;
                    if (b11) val += load_elem_f32<DTYPE>(xp, p11 + c_off) * w11;
                    store_elem_f32<DTYPE>(yp, y_off + dc * oHW, val);
                }
            }
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_grid_sample_2d_bwd_t(
    const void* __restrict__ xp, const void* __restrict__ gp, const void* __restrict__ dyp,
    void* __restrict__ dxp, void* __restrict__ dgp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int pad, int align
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total_nhw = N * oHW;
    for (int64_t nhw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         nhw < total_nhw;
         nhw += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t n = nhw / oHW;
        int64_t hw = nhw - n * oHW;
        int64_t go = nhw * 2;
        float dix_dc, diy_dc;
        float ix = gs_coord_grad_f32(load_elem_f32<DTYPE>(gp, go), W, pad, align, dix_dc);
        float iy = gs_coord_grad_f32(load_elem_f32<DTYPE>(gp, go + 1), H, pad, align, diy_dc);
        if (mode == 1) {
            if (dxp) {
                int64_t ixn = static_cast<int64_t>(::rintf(ix));
                int64_t iyn = static_cast<int64_t>(::rintf(iy));
                if (ixn >= 0 && ixn < W && iyn >= 0 && iyn < H) {
                    int64_t x_sp = iyn * W + ixn;
                    for (int64_t c = 0; c < C; ++c) {
                        int64_t nc = n * C + c;
                        float g = load_elem_f32<DTYPE>(dyp, nc * oHW + hw);
                        atomic_add_vp<DTYPE>(dxp, nc * HW + x_sp, g);
                    }
                }
            }
            if (dgp) {
                store_elem_f32<DTYPE>(dgp, go, 0.0f);
                store_elem_f32<DTYPE>(dgp, go + 1, 0.0f);
            }
        } else {
            int64_t ix0 = static_cast<int64_t>(::floorf(ix));
            int64_t iy0 = static_cast<int64_t>(::floorf(iy));
            int64_t ix1 = ix0 + 1, iy1 = iy0 + 1;
            float dx = ix - static_cast<float>(ix0);
            float dy = iy - static_cast<float>(iy0);
            float dnx = static_cast<float>(ix1) - ix;
            float dny = static_cast<float>(iy1) - iy;
            float w00 = dnx * dny, w10 = dnx * dy, w01 = dx * dny, w11 = dx * dy;
            bool ok_y0 = (iy0 >= 0 && iy0 < H), ok_y1 = (iy1 >= 0 && iy1 < H);
            bool ok_x0 = (ix0 >= 0 && ix0 < W), ok_x1 = (ix1 >= 0 && ix1 < W);
            bool b00 = ok_y0 && ok_x0, b10 = ok_y1 && ok_x0, b01 = ok_y0 && ok_x1, b11 = ok_y1 && ok_x1;
            float gix = 0.0f, giy = 0.0f;
            for (int64_t c = 0; c < C; ++c) {
                int64_t nc = n * C + c;
                float g = load_elem_f32<DTYPE>(dyp, nc * oHW + hw);
                int64_t xb = nc * HW;
                if (dxp) {
                    if (b00) atomic_add_vp<DTYPE>(dxp, xb + iy0 * W + ix0, g * w00);
                    if (b10) atomic_add_vp<DTYPE>(dxp, xb + iy1 * W + ix0, g * w10);
                    if (b01) atomic_add_vp<DTYPE>(dxp, xb + iy0 * W + ix1, g * w01);
                    if (b11) atomic_add_vp<DTYPE>(dxp, xb + iy1 * W + ix1, g * w11);
                }
                if (dgp) {
                    float v00 = b00 ? load_elem_f32<DTYPE>(xp, xb + iy0 * W + ix0) : 0.0f;
                    float v10 = b10 ? load_elem_f32<DTYPE>(xp, xb + iy1 * W + ix0) : 0.0f;
                    float v01 = b01 ? load_elem_f32<DTYPE>(xp, xb + iy0 * W + ix1) : 0.0f;
                    float v11 = b11 ? load_elem_f32<DTYPE>(xp, xb + iy1 * W + ix1) : 0.0f;
                    gix += g * ((v01 - v00) * dny + (v11 - v10) * dy);
                    giy += g * ((v10 - v00) * dnx + (v11 - v01) * dx);
                }
            }
            if (dgp) {
                store_elem_f32<DTYPE>(dgp, go, gix * dix_dc);
                store_elem_f32<DTYPE>(dgp, go + 1, giy * diy_dc);
            }
        }
    }
}

// ---- Resize 2D (forward + exact backward) ----
static inline dim3 resize_grid(int64_t cols, int64_t rows, int64_t NC, dim3 block) {
    return dim3(static_cast<unsigned>(std::min<int64_t>((cols - 1) / block.x + 1, 65535)),
                static_cast<unsigned>(std::min<int64_t>((rows - 1) / block.y + 1, 65535)),
                static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
}

// One column is a vector tile in the specialized forwards, a pixel otherwise.
template <bool STRIDE = true, typename Visit>
__device__ __forceinline__ void resize_spatial_tiles(int64_t cols, int64_t rows, Visit visit) {
    const int64_t x = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t y = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if constexpr (!STRIDE) {
        if (x < cols && y < rows) visit(x, y);
    } else {
        for (int64_t col = x; col < cols; col += static_cast<int64_t>(gridDim.x) * blockDim.x)
            for (int64_t row = y; row < rows; row += static_cast<int64_t>(gridDim.y) * blockDim.y)
                visit(col, row);
    }
}

__global__ __launch_bounds__(256) void k_resize_nearest_2x_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow4_n = W >> 1;
    resize_spatial_tiles(ow4_n, H, [&](int64_t ow4, int64_t ih) {
        const int64_t HW = H * W;
        const int64_t oW = W << 1;
        const int64_t oHW = (H << 1) * oW;
        for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
            float2 v = reinterpret_cast<const float2*>(xp + nc * HW + ih * W)[ow4];
            float4 o = make_float4(v.x, v.x, v.y, v.y);
            reinterpret_cast<float4*>(yp + nc * oHW + (ih << 1) * oW)[ow4] = o;
            reinterpret_cast<float4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow4] = o;
        }
    });
}

__global__ __launch_bounds__(256) void k_resize_nearest_2x_16f(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow8_n = W >> 2;
    resize_spatial_tiles(ow8_n, H, [&](int64_t ow8, int64_t ih) {
        const int64_t HW = H * W;
        const int64_t oW = W << 1;
        const int64_t oHW = (H << 1) * oW;
        auto dup2 = [](uint32_t pair) -> uint2 {
            uint32_t lo = pair & 0xffffu;
            uint32_t hi = pair >> 16;
            return make_uint2(lo | (lo << 16), hi | (hi << 16));
        };
        for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
            uint2 v = reinterpret_cast<const uint2*>(xp + nc * HW + ih * W)[ow8];
            uint2 a = dup2(v.x), b = dup2(v.y);
            uint4 o = make_uint4(a.x, a.y, b.x, b.y);
            reinterpret_cast<uint4*>(yp + nc * oHW + (ih << 1) * oW)[ow8] = o;
            reinterpret_cast<uint4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow8] = o;
        }
    });
}

// Exact 2x uses sparse interpolation in both directions. Only positive
// weights propagate NaN or signed infinities (opposite signs produce NaN).
// In particular, select the boundary sample directly to avoid 0 * Inf.
__global__ __launch_bounds__(256) void k_resize_bilinear_2x_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow4_n = W >> 1;
    resize_spatial_tiles(ow4_n, H, [&](int64_t ow4, int64_t ih) {
        const int64_t HW = H * W;
        const int64_t oW = W << 1;
        const int64_t oHW = (H << 1) * oW;
        const int64_t ih_up = (ih > 0) ? (ih - 1) : 0;
        const int64_t ih_dn = (ih + 1 < H) ? (ih + 1) : (H - 1);
        const int64_t iw0 = ow4 << 1;
        const bool has_left = (ow4 > 0);
        const bool has_right = (ow4 + 1 < ow4_n);
        for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
            const float* base = xp + nc * HW;
            const float* r_up = base + ih_up * W;
            const float* r_mid = base + ih * W;
            const float* r_dn = base + ih_dn * W;
            float2 u2 = reinterpret_cast<const float2*>(r_up)[ow4];
            float2 m2 = reinterpret_cast<const float2*>(r_mid)[ow4];
            float2 d2 = reinterpret_cast<const float2*>(r_dn)[ow4];
            float ul = has_left ? r_up[iw0 - 1] : u2.x;
            float ml = has_left ? r_mid[iw0 - 1] : m2.x;
            float dl = has_left ? r_dn[iw0 - 1] : d2.x;
            float ur = has_right ? r_up[iw0 + 2] : u2.y;
            float mr = has_right ? r_mid[iw0 + 2] : m2.y;
            float dr = has_right ? r_dn[iw0 + 2] : d2.y;

            float t0 = ih == 0 ? ml : 0.75f * ml + 0.25f * ul;
            float t1 = ih == 0 ? m2.x : 0.75f * m2.x + 0.25f * u2.x;
            float t2 = ih == 0 ? m2.y : 0.75f * m2.y + 0.25f * u2.y;
            float t3 = ih == 0 ? mr : 0.75f * mr + 0.25f * ur;
            float4 ot = make_float4(
                has_left ? (t0 * 0.25f + t1 * 0.75f) : t1,
                t1 * 0.75f + t2 * 0.25f,
                t1 * 0.25f + t2 * 0.75f,
                has_right ? (t2 * 0.75f + t3 * 0.25f) : t2);
            reinterpret_cast<float4*>(yp + nc * oHW + (ih << 1) * oW)[ow4] = ot;

            float b0 = ih == H - 1 ? ml : 0.25f * dl + 0.75f * ml;
            float b1 = ih == H - 1 ? m2.x : 0.25f * d2.x + 0.75f * m2.x;
            float b2 = ih == H - 1 ? m2.y : 0.25f * d2.y + 0.75f * m2.y;
            float b3 = ih == H - 1 ? mr : 0.25f * dr + 0.75f * mr;
            float4 ob = make_float4(
                has_left ? (b0 * 0.25f + b1 * 0.75f) : b1,
                b1 * 0.75f + b2 * 0.25f,
                b1 * 0.25f + b2 * 0.75f,
                has_right ? (b2 * 0.75f + b3 * 0.25f) : b2);
            reinterpret_cast<float4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow4] = ob;
        }
    });
}

template <bool IS_BF16>
__device__ __forceinline__ float load16_f32(uint16_t bits) {
    return IS_BF16 ? bf16_bits_to_f32(bits) : fp16_bits_to_f32(bits);
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t pack2_16f(float a, float b) {
    uint32_t lo = IS_BF16 ? f32_to_bf16_bits(a) : f32_to_fp16_bits(a);
    uint32_t hi = IS_BF16 ? f32_to_bf16_bits(b) : f32_to_fp16_bits(b);
    return lo | (hi << 16);
}

template <bool IS_BF16>
__global__ __launch_bounds__(256) void k_resize_bilinear_2x_16f(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow8_n = W >> 2;
    resize_spatial_tiles(ow8_n, H, [&](int64_t ow8, int64_t ih) {
        const int64_t HW = H * W;
        const int64_t oW = W << 1;
        const int64_t oHW = (H << 1) * oW;
        const int64_t ih_up = (ih > 0) ? (ih - 1) : 0;
        const int64_t ih_dn = (ih + 1 < H) ? (ih + 1) : (H - 1);
        const int64_t iw0 = ow8 << 2;
        const bool has_left = (ow8 > 0);
        const bool has_right = (ow8 + 1 < ow8_n);
        auto load_row6 = [&](const uint16_t* r, float out[6]) {
            uint2 v = reinterpret_cast<const uint2*>(r)[ow8];
            uint16_t b0 = static_cast<uint16_t>(v.x & 0xffffu);
            uint16_t b1 = static_cast<uint16_t>(v.x >> 16);
            uint16_t b2 = static_cast<uint16_t>(v.y & 0xffffu);
            uint16_t b3 = static_cast<uint16_t>(v.y >> 16);
            out[0] = load16_f32<IS_BF16>(has_left ? r[iw0 - 1] : b0);
            out[1] = load16_f32<IS_BF16>(b0);
            out[2] = load16_f32<IS_BF16>(b1);
            out[3] = load16_f32<IS_BF16>(b2);
            out[4] = load16_f32<IS_BF16>(b3);
            out[5] = load16_f32<IS_BF16>(has_right ? r[iw0 + 4] : b3);
        };
        auto horiz_pack = [&](const float t[6]) -> uint4 {
            float o0 = has_left ? (t[0] * 0.25f + t[1] * 0.75f) : t[1];
            float o1 = t[1] * 0.75f + t[2] * 0.25f;
            float o2 = t[1] * 0.25f + t[2] * 0.75f;
            float o3 = t[2] * 0.75f + t[3] * 0.25f;
            float o4 = t[2] * 0.25f + t[3] * 0.75f;
            float o5 = t[3] * 0.75f + t[4] * 0.25f;
            float o6 = t[3] * 0.25f + t[4] * 0.75f;
            float o7 = has_right ? (t[4] * 0.75f + t[5] * 0.25f) : t[4];
            return make_uint4(
                pack2_16f<IS_BF16>(o0, o1),
                pack2_16f<IS_BF16>(o2, o3),
                pack2_16f<IS_BF16>(o4, o5),
                pack2_16f<IS_BF16>(o6, o7));
        };
        for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
            const uint16_t* base = xp + nc * HW;
            float up[6], mid[6], dn[6], top[6], bot[6];
            load_row6(base + ih_up * W, up);
            load_row6(base + ih * W, mid);
            load_row6(base + ih_dn * W, dn);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                top[c] = ih == 0 ? mid[c] : 0.75f * mid[c] + 0.25f * up[c];
                bot[c] = ih == H - 1 ? mid[c] : 0.25f * dn[c] + 0.75f * mid[c];
            }
            reinterpret_cast<uint4*>(yp + nc * oHW + (ih << 1) * oW)[ow8] = horiz_pack(top);
            reinterpret_cast<uint4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow8] = horiz_pack(bot);
        }
    });
}

// Shared by forward and generic scatter (including a single doubled axis).
// For 2x, multiplying by size before dividing loses low bits even at 2049.
struct ResizeAxis {
    int64_t lo, hi;
    float frac;
};

__device__ __forceinline__ ResizeAxis resize_axis(
    int64_t o, int64_t size, int64_t out, int align, int tf_mode
) {
    if (!align && size == out / 2 && !(out & 1)) {
        const int64_t i = o / 2;
        if (o == 0 || o == out - 1) return {i, i, 0.0f};
        if (tf_mode) return {i, i + (o & 1), (o & 1) ? 0.5f : 0.0f};
        return (o & 1) ? ResizeAxis{i, i + 1, 0.25f} : ResizeAxis{i - 1, i, 0.75f};
    }
    float x;
    if (align) {
        x = (static_cast<float>(o) * static_cast<float>(size - 1)) / static_cast<float>(out > 1 ? out - 1 : 1);
    } else {
        x = tf_mode ? (static_cast<float>(o) * static_cast<float>(size)) / static_cast<float>(out)
                    : ((static_cast<float>(o) + 0.5f) * static_cast<float>(size)) / static_cast<float>(out) - 0.5f;
        if (out > size) x = fminf(fmaxf(x, 0.0f), static_cast<float>(size - 1));
    }
    int64_t lo = static_cast<int64_t>(::floorf(x)), hi = lo + 1;
    const float frac = x - static_cast<float>(lo);
    if (lo < 0) lo = 0; else if (lo >= size) lo = size - 1;
    if (hi < 0) hi = 0; else if (hi >= size) hi = size - 1;
    return {lo, hi, frac};
}

template <int DTYPE, int MODE, bool EXACT_2X = false, bool STRIDE = false>
__global__ __launch_bounds__(256) void k_resize_2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align, int tf_mode
) {
    resize_spatial_tiles<STRIDE>(oW, oH, [&](int64_t ow, int64_t oh) {
        const int64_t oHW = oH * oW, HW = H * W;
        if constexpr (MODE == 1) {
            int64_t ih = (oh * H) / oH;
            int64_t iw = (ow * W) / oW;
            if (ih >= H) ih = H - 1;
            if (iw >= W) iw = W - 1;
            int64_t src_off = ih * W + iw;
            int64_t dst_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                if constexpr (DTYPE == 0)
                    static_cast<float*>(yp)[nc * oHW + dst_off] = static_cast<const float*>(xp)[nc * HW + src_off];
                else
                    static_cast<uint16_t*>(yp)[nc * oHW + dst_off] = static_cast<const uint16_t*>(xp)[nc * HW + src_off];
            }
        } else if constexpr (MODE == 2) {
            int64_t ih = ((2LL * oh + 1LL) * H) / (2LL * oH);
            int64_t iw = ((2LL * ow + 1LL) * W) / (2LL * oW);
            if (ih >= H) ih = H - 1;
            if (iw >= W) iw = W - 1;
            int64_t src_off = ih * W + iw;
            int64_t dst_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                if constexpr (DTYPE == 0)
                    static_cast<float*>(yp)[nc * oHW + dst_off] = static_cast<const float*>(xp)[nc * HW + src_off];
                else
                    static_cast<uint16_t*>(yp)[nc * oHW + dst_off] = static_cast<const uint16_t*>(xp)[nc * HW + src_off];
            }
        } else if constexpr (EXACT_2X) {
            const ResizeAxis h = resize_axis(oh, H, oH, 0, tf_mode);
            const ResizeAxis w = resize_axis(ow, W, oW, 0, tf_mode);
            const int64_t dst_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                auto column = [&](int64_t col) {
                    const int64_t base = nc * HW + col;
                    const float a = load_elem_f32<DTYPE>(xp, base + h.lo * W);
                    if (h.frac == 0.0f) return a;
                    return h.frac * load_elem_f32<DTYPE>(xp, base + h.hi * W) + (1.0f - h.frac) * a;
                };
                const float a = column(w.lo);
                const float y = w.frac == 0.0f ? a : a * (1.0f - w.frac) + column(w.hi) * w.frac;
                store_elem_f32<DTYPE>(yp, nc * oHW + dst_off, y);
            }
        } else {
            float x, y;
            if (align) {
                x = (static_cast<float>(oh) * static_cast<float>(H - 1)) / static_cast<float>(oH > 1 ? oH - 1 : 1);
                y = (static_cast<float>(ow) * static_cast<float>(W - 1)) / static_cast<float>(oW > 1 ? oW - 1 : 1);
            } else if (tf_mode) {
                x = (static_cast<float>(oh) * static_cast<float>(H)) / static_cast<float>(oH);
                y = (static_cast<float>(ow) * static_cast<float>(W)) / static_cast<float>(oW);
                if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > static_cast<float>(H - 1)) x = static_cast<float>(H - 1); }
                if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > static_cast<float>(W - 1)) y = static_cast<float>(W - 1); }
            } else {
                x = ((static_cast<float>(oh) + 0.5f) * static_cast<float>(H)) / static_cast<float>(oH) - 0.5f;
                y = ((static_cast<float>(ow) + 0.5f) * static_cast<float>(W)) / static_cast<float>(oW) - 0.5f;
                if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > static_cast<float>(H - 1)) x = static_cast<float>(H - 1); }
                if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > static_cast<float>(W - 1)) y = static_cast<float>(W - 1); }
            }
            int64_t fx = static_cast<int64_t>(::floorf(x)), fy = static_cast<int64_t>(::floorf(y));
            int64_t cx = fx + 1, cy = fy + 1;
            float dx = x - static_cast<float>(fx), dy = y - static_cast<float>(fy);
            float dnx = 1.0f - dx, dny = 1.0f - dy;
            if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
            if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
            if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
            if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;
            const int64_t dst_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                int64_t pbase = nc * HW;
                float ab = dx * load_elem_f32<DTYPE>(xp, pbase + cx * W + fy)
                         + dnx * load_elem_f32<DTYPE>(xp, pbase + fx * W + fy);
                float cd = dx * load_elem_f32<DTYPE>(xp, pbase + cx * W + cy)
                         + dnx * load_elem_f32<DTYPE>(xp, pbase + fx * W + cy);
                store_elem_f32<DTYPE>(yp, nc * oHW + dst_off, ab * dny + cd * dy);
            }
        }
    });
}

// Only called for supported, nonzero taps. Offsets are relative to 2*i.
template <bool TF>
__device__ __forceinline__ double resize_2x_weight(int offset, int64_t i, int64_t size) {
    if (offset == 0) return TF || i == 0 ? 1.0 : 0.75;
    if (offset == 1) return i == size - 1 ? 1.0 : (TF ? 0.5 : 0.75);
    return TF ? 0.5 : 0.25;
}

// Even a fully weighted FP32 row can overflow before another row cancels
// it. Revisit only nonfinite pixels in double (at most 16 * FLT_MAX).
// Bounded support avoids evaluating zero times a nonfinite gradient.
template <int DTYPE, bool TF>
__device__ __noinline__ float resize_2x_bwd_wide(
    const void* dy, int64_t src, int64_t ih, int64_t iw, int64_t H, int64_t W
) {
    const int last_h = TF || ih == H - 1 ? 1 : 2;
    const int last_w = TF || iw == W - 1 ? 1 : 2;
    double sum = 0.0;
    #pragma unroll 1
    for (int r = ih == 0 ? 0 : -1; r <= last_h; ++r) {
        const double wy = resize_2x_weight<TF>(r, ih, H);
        #pragma unroll 1
        for (int c = iw == 0 ? 0 : -1; c <= last_w; ++c) {
            const double wx = resize_2x_weight<TF>(c, iw, W);
            sum += (wy * wx) * load_elem_f32<DTYPE>(dy, src + r * (2 * W) + c);
        }
    }
    return static_cast<float>(sum);
}

// Transpose of clamped 2x bilinear sampling. For input i the half-pixel
// stencil starts at 2*i-1 with weights (1,3,3,1)/4. At either end the
// missing tap folds into its adjacent center. TF uses (1,2,1)/2 instead:
// omit the first missing tap and give the final odd output full weight.
template <int DTYPE, bool TF, int K>
__global__ __launch_bounds__(256) void k_resize_bilinear_2x_bwd(
    const void* __restrict__ dy, void* __restrict__ dx,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t first_w = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * K;
    const int64_t first_h = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int64_t oW = 2 * W;
    for (int64_t iw = first_w; iw < W; iw += static_cast<int64_t>(gridDim.x) * blockDim.x * K) {
        const bool left = iw > 0, right = iw + K < W;
        for (int64_t ih = first_h; ih < H; ih += static_cast<int64_t>(gridDim.y) * blockDim.y) {
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                const int64_t dst = (nc * H + ih) * W + iw;
                const int64_t src = (nc * H + ih) * 2 * oW + 2 * iw;
                float acc[K] = {};
                auto add_row = [&](int64_t off, float wy) {
                    // One aligned 16-byte center per vector thread. Only the
                    // outer halo samples need scalar reads from adjacent tiles.
                    float v[2 * K + 2];
                    if constexpr (K == 1) {
                        v[1] = load_elem_f32<DTYPE>(dy, off);
                        v[2] = load_elem_f32<DTYPE>(dy, off + 1);
                    } else if constexpr (DTYPE == 0) {
                        float4 p = reinterpret_cast<const float4*>(dy)[off / 4];
                        v[1] = p.x; v[2] = p.y; v[3] = p.z; v[4] = p.w;
                    } else {
                        uint4 p = reinterpret_cast<const uint4*>(dy)[off / 8];
                        unpack_pair_16f<DTYPE == 2>(p.x, v[1], v[2]);
                        unpack_pair_16f<DTYPE == 2>(p.y, v[3], v[4]);
                        unpack_pair_16f<DTYPE == 2>(p.z, v[5], v[6]);
                        unpack_pair_16f<DTYPE == 2>(p.w, v[7], v[8]);
                    }
                    v[0] = left ? load_elem_f32<DTYPE>(dy, off - 1) : 0.0f;
                    if constexpr (!TF)
                        v[2 * K + 1] = right ? load_elem_f32<DTYPE>(dy, off + 2 * K) : 0.0f;
                    #pragma unroll
                    for (int j = 0; j < K; ++j) {
                        const float* p = v + 2 * j;
                        const bool last = j == K - 1 && !right;
                        // Apply the full 2D weight before adding. An unscaled
                        // row can overflow even when its contribution is finite.
                        if constexpr (TF) {
                            const float side = 0.5f * wy;
                            acc[j] += side * p[0] + wy * p[1] + (last ? wy : side) * p[2];
                        } else {
                            const float outer = 0.25f * wy, inner = 0.75f * wy;
                            const float wa = (j == 0 && !left) ? wy : inner;
                            const float wb = last ? wy : inner;
                            acc[j] += outer * p[0] + wa * p[1] + wb * p[2] + outer * p[3];
                        }
                    }
                };
                if (ih > 0) add_row(src - oW, TF ? 0.5f : 0.25f);
                add_row(src, (TF || ih == 0) ? 1.0f : 0.75f);
                add_row(src + oW, ih == H - 1 ? 1.0f : (TF ? 0.5f : 0.75f));
                if (!TF && ih + 1 < H) add_row(src + 2 * oW, 0.25f);

                // Finite FP16 samples cannot overflow a float accumulator.
                if constexpr (DTYPE != 1) {
                    bool nonfinite = false;
                    #pragma unroll
                    for (int j = 0; j < K; ++j) nonfinite |= !::isfinite(acc[j]);
                    if (__builtin_expect(nonfinite, 0)) {
                        #pragma unroll
                        for (int j = 0; j < K; ++j) {
                            if (!::isfinite(acc[j]))
                                acc[j] = resize_2x_bwd_wide<DTYPE, TF>(dy, src + 2 * j, ih, iw + j, H, W);
                        }
                    }
                }

                if constexpr (K == 1) {
                    store_elem_f32<DTYPE>(dx, dst, acc[0]);
                } else if constexpr (DTYPE == 0) {
                    reinterpret_cast<float2*>(dx)[dst / 2] = make_float2(acc[0], acc[1]);
                } else {
                    reinterpret_cast<uint2*>(dx)[dst / 4] = make_uint2(
                        pack_pair_16f<DTYPE == 2>(acc[0], acc[1]),
                        pack_pair_16f<DTYPE == 2>(acc[2], acc[3]));
                }
            }
        }
    }
}

template <int DTYPE, int K>
static void launch_resize_bilinear_2x_bwd(
    const void* dy, void* dx, int64_t NC, int64_t H, int64_t W, int tf_mode
) {
    const int64_t tiles = W / K;
    const unsigned bx = tiles <= 8 ? 8u : (tiles <= 16 ? 16u : 32u);
    const unsigned by = 256u / bx;
    dim3 block(bx, by);
    const dim3 grid = resize_grid(tiles, H, NC, block);
    if (tf_mode)
        k_resize_bilinear_2x_bwd<DTYPE, true, K><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W);
    else
        k_resize_bilinear_2x_bwd<DTYPE, false, K><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W);
}

template <int DTYPE>
static void resize_bilinear_2x_bwd(
    const void* dy, void* dx, int64_t NC, int64_t H, int64_t W, int tf_mode
) {
    // W divisible by K keeps every dy row (2*W elements) 16-byte aligned
    // and every dx row 8-byte aligned. Views may have an offset base.
    constexpr int K = DTYPE == 0 ? 2 : 4;
    if (W % K == 0 && is_aligned16(dy) && (reinterpret_cast<uintptr_t>(dx) & 7u) == 0)
        launch_resize_bilinear_2x_bwd<DTYPE, K>(dy, dx, NC, H, W, tf_mode);
    else
        launch_resize_bilinear_2x_bwd<DTYPE, 1>(dy, dx, NC, H, W, tf_mode);
}

template <int DTYPE, int MODE, bool EXACT_2X = false, bool STRIDE = false>
__global__ __launch_bounds__(256) void k_resize_2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align, int tf_mode
) {
    resize_spatial_tiles<STRIDE>(oW, oH, [&](int64_t ow, int64_t oh) {
        const int64_t oHW = oH * oW, HW = H * W;
        const int64_t out_off = oh * oW + ow;
        if constexpr (MODE == 1 || MODE == 2) {
            int64_t ih = (MODE == 1) ? ((oh * H) / oH) : (((2LL * oh + 1LL) * H) / (2LL * oH));
            int64_t iw = (MODE == 1) ? ((ow * W) / oW) : (((2LL * ow + 1LL) * W) / (2LL * oW));
            if (ih >= H) ih = H - 1;
            if (iw >= W) iw = W - 1;
            int64_t src_off = ih * W + iw;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                float g = load_elem_f32<DTYPE>(dyp, nc * oHW + out_off);
                atomic_add_vp<DTYPE>(dxp, nc * HW + src_off, g);
            }
        } else if constexpr (EXACT_2X) {
            const ResizeAxis h = resize_axis(oh, H, oH, 0, tf_mode);
            const ResizeAxis w = resize_axis(ow, W, oW, 0, tf_mode);
            const float dh = 1.0f - h.frac, dw = 1.0f - w.frac;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                float g = load_elem_f32<DTYPE>(dyp, nc * oHW + out_off);
                int64_t pbase = nc * HW;
                atomic_add_vp<DTYPE>(dxp, pbase + h.lo * W + w.lo, g * dh * dw);
                if (h.frac != 0.0f)
                    atomic_add_vp<DTYPE>(dxp, pbase + h.hi * W + w.lo, g * h.frac * dw);
                if (w.frac != 0.0f) {
                    atomic_add_vp<DTYPE>(dxp, pbase + h.lo * W + w.hi, g * dh * w.frac);
                    if (h.frac != 0.0f)
                        atomic_add_vp<DTYPE>(dxp, pbase + h.hi * W + w.hi, g * h.frac * w.frac);
                }
            }
        } else {
            float x, y;
            if (align) {
                x = (static_cast<float>(oh) * static_cast<float>(H - 1)) / static_cast<float>(oH > 1 ? oH - 1 : 1);
                y = (static_cast<float>(ow) * static_cast<float>(W - 1)) / static_cast<float>(oW > 1 ? oW - 1 : 1);
            } else if (tf_mode) {
                x = (static_cast<float>(oh) * static_cast<float>(H)) / static_cast<float>(oH);
                y = (static_cast<float>(ow) * static_cast<float>(W)) / static_cast<float>(oW);
                if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > static_cast<float>(H - 1)) x = static_cast<float>(H - 1); }
                if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > static_cast<float>(W - 1)) y = static_cast<float>(W - 1); }
            } else {
                x = ((static_cast<float>(oh) + 0.5f) * static_cast<float>(H)) / static_cast<float>(oH) - 0.5f;
                y = ((static_cast<float>(ow) + 0.5f) * static_cast<float>(W)) / static_cast<float>(oW) - 0.5f;
                if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > static_cast<float>(H - 1)) x = static_cast<float>(H - 1); }
                if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > static_cast<float>(W - 1)) y = static_cast<float>(W - 1); }
            }
            int64_t fx = static_cast<int64_t>(::floorf(x)), fy = static_cast<int64_t>(::floorf(y));
            int64_t cx = fx + 1, cy = fy + 1;
            float dx_w = x - static_cast<float>(fx), dy_w = y - static_cast<float>(fy);
            float dnx = 1.0f - dx_w, dny = 1.0f - dy_w;
            if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
            if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
            if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
            if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                float g = load_elem_f32<DTYPE>(dyp, nc * oHW + out_off);
                int64_t pbase = nc * HW;
                atomic_add_vp<DTYPE>(dxp, pbase + fx * W + fy, g * dnx * dny);
                atomic_add_vp<DTYPE>(dxp, pbase + cx * W + fy, g * dx_w * dny);
                atomic_add_vp<DTYPE>(dxp, pbase + fx * W + cy, g * dnx * dy_w);
                atomic_add_vp<DTYPE>(dxp, pbase + cx * W + cy, g * dx_w * dy_w);
            }
        }
    });
}

// ---- Pad 3D/4D/5D (forward + zero-atomic gather backward for constant/replicate/reflect/circular) ----
template <int DTYPE>
struct PadAcc { using type = float; };
template <>
struct PadAcc<3> { using type = double; };

template <int DTYPE>
__device__ __forceinline__ typename PadAcc<DTYPE>::type pad_load_acc(const void* base, int64_t idx) {
    if constexpr (DTYPE == 3) return static_cast<const double*>(base)[idx];
    else return load_elem_f32<DTYPE>(base, idx);
}

template <int DTYPE>
__device__ __forceinline__ void pad_store_acc(void* base, int64_t idx, typename PadAcc<DTYPE>::type val) {
    if constexpr (DTYPE == 3) static_cast<double*>(base)[idx] = val;
    else store_elem_f32<DTYPE>(base, idx, val);
}

static inline void make_pad2d_grid(int64_t oW, int64_t oH, int64_t NC, dim3& block, dim3& grid) {
    if (oH == 1) {
        block = dim3(256, 1);
    } else if (oW <= 16) {
        block = dim3(16, 16);
    } else {
        block = dim3(32, 8);
    }
    grid = dim3(
        static_cast<unsigned>(std::min<int64_t>((oW + block.x - 1) / block.x, 65535)),
        static_cast<unsigned>(std::min<int64_t>((oH + block.y - 1) / block.y, 65535)),
        static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
}

template <int MODE>
__device__ __forceinline__ int pad_map_coord(int o, int p0, int L, bool& oob) {
    int c = o - p0;
    if constexpr (MODE == 0) {
        if (c < 0 || c >= L) { oob = true; return 0; }
        return c;
    } else if constexpr (MODE == 1) {
        if (c < 0) return 0;
        if (c >= L) return L - 1;
        return c;
    } else if constexpr (MODE == 2) {
        if (c < 0) return -c;
        if (c >= L) return static_cast<int>(2LL * static_cast<int64_t>(L - 1) - static_cast<int64_t>(c));
        return c;
    } else {
        if (c < 0) return c + L;
        if (c >= L) return c - L;
        return c;
    }
}

template <int MODE>
__device__ __forceinline__ void pad_bwd_indices_3(int i, int L, int p0, int p1, int& c0, int& c1, int& c2) {
    c0 = i + p0;
    c1 = -1;
    c2 = -1;
    if constexpr (MODE == 2) {
        if (i >= 1 && i <= p0) c1 = p0 - i;
        if (i < L - 1 && (L - 1 - i) <= p1) {
            c2 = static_cast<int>(static_cast<int64_t>(p0) + 2LL * static_cast<int64_t>(L - 1) - static_cast<int64_t>(i));
        }
    } else if constexpr (MODE == 3) {
        const int64_t p0i = static_cast<int64_t>(p0) + static_cast<int64_t>(i);
        if (p0i >= L) c1 = static_cast<int>(p0i - L);
        if (i < p1) c2 = static_cast<int>(p0i + L);
    }
}

template <typename T, int MODE>
__global__ __launch_bounds__(256) void k_pad_4d_t(
    const T* __restrict__ xp, T* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t pl, int64_t pt, T fill_val
) {
    const int64_t HW = H * W;
    const int64_t oHW = oH * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh < oH; oh += sy) {
        bool oob_h = false;
        int64_t ih = oh - pt;
        if constexpr (MODE == 0) {
            oob_h = (ih < 0 || ih >= H);
        } else if constexpr (MODE == 1) {
            if (ih < 0) ih = 0; else if (ih >= H) ih = H - 1;
        } else if constexpr (MODE == 2) {
            if (ih < 0) ih = -ih;
            else if (ih >= H) ih = 2 * (H - 1) - ih;
        } else {
            if (ih < 0) ih += H; else if (ih >= H) ih -= H;
        }
        for (int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow < oW; ow += sx) {
            bool oob = oob_h;
            int64_t iw = ow - pl;
            if constexpr (MODE == 0) {
                if (iw < 0 || iw >= W) oob = true;
            } else if constexpr (MODE == 1) {
                if (iw < 0) iw = 0; else if (iw >= W) iw = W - 1;
            } else if constexpr (MODE == 2) {
                if (iw < 0) iw = -iw;
                else if (iw >= W) iw = 2 * (W - 1) - iw;
            } else {
                if (iw < 0) iw += W; else if (iw >= W) iw -= W;
            }
            const int64_t in_off = ih * W + iw;
            const int64_t out_off = oh * oW + ow;
            for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                yp[nc * oHW + out_off] = oob ? fill_val : xp[nc * HW + in_off];
            }
        }
    }
}

template <typename T>
static void dispatch_pad_4d_t(
    const T* x, T* y, int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int mode, T fill_val
) {
    int64_t NC = N * C;
    int64_t oH = H + pt + pb;
    int64_t oW = W + pl + pr;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block, grid;
    make_pad2d_grid(oW, oH, NC, block, grid);
    if (mode == 0)      k_pad_4d_t<T, 0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else if (mode == 1) k_pad_4d_t<T, 1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else if (mode == 2) k_pad_4d_t<T, 2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else                k_pad_4d_t<T, 3><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
}

template <int DTYPE, int MODE>
__global__ __launch_bounds__(256, 2) void k_pad_4d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int H, int W, int oH, int oW,
    int pl, int pr, int pt, int pb
) {
    using AccT = typename PadAcc<DTYPE>::type;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t ih64 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; ih64 < H; ih64 += sy) {
        const int ih = static_cast<int>(ih64);
        for (int64_t iw64 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; iw64 < W; iw64 += sx) {
            const int iw = static_cast<int>(iw64);
            const int64_t in_off = ih64 * W + iw64;
            if constexpr (MODE == 0) {
                const int64_t out_off = static_cast<int64_t>(ih + pt) * oW + (iw + pl);
                for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                    pad_store_acc<DTYPE>(dxp, nc * HW + in_off, pad_load_acc<DTYPE>(dyp, nc * oHW + out_off));
                }
            } else if constexpr (MODE == 1) {
                const int h_lo = (ih == 0) ? 0 : (ih + pt);
                const int h_hi = (ih == H - 1) ? oH : (ih + pt + 1);
                const int w_lo = (iw == 0) ? 0 : (iw + pl);
                const int w_hi = (iw == W - 1) ? oW : (iw + pl + 1);
                for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                    const int64_t obase = nc * oHW;
                    AccT acc = static_cast<AccT>(0);
                    for (int oh = h_lo; oh < h_hi; ++oh) {
                        const int64_t row = obase + static_cast<int64_t>(oh) * oW;
                        for (int ow = w_lo; ow < w_hi; ++ow) {
                            acc += pad_load_acc<DTYPE>(dyp, row + ow);
                        }
                    }
                    pad_store_acc<DTYPE>(dxp, nc * HW + in_off, acc);
                }
            } else {
                int h0, h1, h2, w0, w1, w2;
                pad_bwd_indices_3<MODE>(ih, H, pt, pb, h0, h1, h2);
                pad_bwd_indices_3<MODE>(iw, W, pl, pr, w0, w1, w2);
                for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
                    const int64_t obase = nc * oHW;
                    AccT acc = static_cast<AccT>(0);
                    auto add_row = [&](int oh) {
                        const int64_t row = obase + static_cast<int64_t>(oh) * oW;
                        acc += pad_load_acc<DTYPE>(dyp, row + w0);
                        if (w1 >= 0) acc += pad_load_acc<DTYPE>(dyp, row + w1);
                        if (w2 >= 0) acc += pad_load_acc<DTYPE>(dyp, row + w2);
                    };
                    add_row(h0);
                    if (h1 >= 0) add_row(h1);
                    if (h2 >= 0) add_row(h2);
                    pad_store_acc<DTYPE>(dxp, nc * HW + in_off, acc);
                }
            }
        }
    }
}

template <typename T, int MODE>
__global__ __launch_bounds__(256, 2) void k_pad_5d_t(
    const T* __restrict__ xp, T* __restrict__ yp,
    int64_t NC, int D, int H, int W,
    int oD, int oH, int oW,
    int pl, int pt, int pd0, T fill_val
) {
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t DHW = static_cast<int64_t>(D) * HW;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t oDHW = static_cast<int64_t>(oD) * oHW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gz = static_cast<int64_t>(gridDim.z);
    const int64_t step_nc = gz / oD;
    const int64_t step_od = gz - step_nc * oD;
    const int64_t init_nc = static_cast<int64_t>(blockIdx.z) / oD;
    const int64_t init_od = static_cast<int64_t>(blockIdx.z) - init_nc * oD;
    for (int64_t oh64 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; oh64 < oH; oh64 += sy) {
        bool oob_h = false;
        const int ih = pad_map_coord<MODE>(static_cast<int>(oh64), pt, H, oob_h);
        for (int64_t ow64 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; ow64 < oW; ow64 += sx) {
            bool oob_hw = oob_h;
            const int iw = pad_map_coord<MODE>(static_cast<int>(ow64), pl, W, oob_hw);
            const int64_t in_hw_off = static_cast<int64_t>(ih) * W + iw;
            const int64_t out_hw_off = oh64 * oW + ow64;
            int64_t nc = init_nc;
            int64_t od = init_od;
            while (nc < NC) {
                bool oob = oob_hw;
                const int id = pad_map_coord<MODE>(static_cast<int>(od), pd0, D, oob);
                const int64_t out_pos = nc * oDHW + od * oHW + out_hw_off;
                yp[out_pos] = oob ? fill_val : xp[nc * DHW + static_cast<int64_t>(id) * HW + in_hw_off];
                nc += step_nc;
                od += step_od;
                if (od >= oD) { od -= oD; ++nc; }
            }
        }
    }
}

template <typename T>
static void dispatch_pad_5d_t(
    const T* x, T* y, int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int64_t pd0, int64_t pd1,
    int mode, T fill_val
) {
    int64_t NC = N * C;
    int64_t oD = D + pd0 + pd1;
    int64_t oH = H + pt + pb;
    int64_t oW = W + pl + pr;
    if (NC <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned>(std::min<int64_t>((oW + 15) / 16, 65535)),
        static_cast<unsigned>(std::min<int64_t>((oH + 15) / 16, 65535)),
        static_cast<unsigned>(std::min<int64_t>(NC * oD, 65535)));
    int iD = static_cast<int>(D), iH = static_cast<int>(H), iW = static_cast<int>(W);
    int ioD = static_cast<int>(oD), ioH = static_cast<int>(oH), ioW = static_cast<int>(oW);
    int ipl = static_cast<int>(pl), ipt = static_cast<int>(pt), ipd0 = static_cast<int>(pd0);
    if (mode == 0)      k_pad_5d_t<T, 0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipt, ipd0, fill_val);
    else if (mode == 1) k_pad_5d_t<T, 1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipt, ipd0, fill_val);
    else if (mode == 2) k_pad_5d_t<T, 2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipt, ipd0, fill_val);
    else                k_pad_5d_t<T, 3><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipt, ipd0, fill_val);
}

template <int DTYPE, int MODE>
__global__ __launch_bounds__(256, 2) void k_pad_5d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int D, int H, int W, int oD, int oH, int oW,
    int pl, int pr, int pt, int pb, int pd0, int pd1
) {
    using AccT = typename PadAcc<DTYPE>::type;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t DHW = static_cast<int64_t>(D) * HW;
    const int64_t oHW = static_cast<int64_t>(oH) * oW;
    const int64_t oDHW = static_cast<int64_t>(oD) * oHW;
    const int64_t sy = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t sx = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gz = static_cast<int64_t>(gridDim.z);
    const int64_t step_nc = gz / D;
    const int64_t step_id = gz - step_nc * D;
    const int64_t init_nc = static_cast<int64_t>(blockIdx.z) / D;
    const int64_t init_id = static_cast<int64_t>(blockIdx.z) - init_nc * D;
    for (int64_t ih64 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; ih64 < H; ih64 += sy) {
        const int ih = static_cast<int>(ih64);
        for (int64_t iw64 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; iw64 < W; iw64 += sx) {
            const int iw = static_cast<int>(iw64);
            const int64_t in_hw_off = ih64 * W + iw64;
            int64_t nc = init_nc;
            int64_t id = init_id;
            if constexpr (MODE == 0) {
                const int64_t out_hw_off = static_cast<int64_t>(ih + pt) * oW + (iw + pl);
                while (nc < NC) {
                    const int64_t out_pos = nc * oDHW + (id + pd0) * oHW + out_hw_off;
                    pad_store_acc<DTYPE>(dxp, nc * DHW + id * HW + in_hw_off, pad_load_acc<DTYPE>(dyp, out_pos));
                    nc += step_nc; id += step_id;
                    if (id >= D) { id -= D; ++nc; }
                }
            } else if constexpr (MODE == 1) {
                const int h_lo = (ih == 0) ? 0 : (ih + pt);
                const int h_hi = (ih == H - 1) ? oH : (ih + pt + 1);
                const int w_lo = (iw == 0) ? 0 : (iw + pl);
                const int w_hi = (iw == W - 1) ? oW : (iw + pl + 1);
                while (nc < NC) {
                    const int id32 = static_cast<int>(id);
                    const int d_lo = (id32 == 0) ? 0 : (id32 + pd0);
                    const int d_hi = (id32 == D - 1) ? oD : (id32 + pd0 + 1);
                    const int64_t obase = nc * oDHW;
                    AccT acc = static_cast<AccT>(0);
                    for (int od = d_lo; od < d_hi; ++od) {
                        const int64_t dplane = obase + static_cast<int64_t>(od) * oHW;
                        for (int oh = h_lo; oh < h_hi; ++oh) {
                            const int64_t row = dplane + static_cast<int64_t>(oh) * oW;
                            for (int ow = w_lo; ow < w_hi; ++ow) {
                                acc += pad_load_acc<DTYPE>(dyp, row + ow);
                            }
                        }
                    }
                    pad_store_acc<DTYPE>(dxp, nc * DHW + id * HW + in_hw_off, acc);
                    nc += step_nc; id += step_id;
                    if (id >= D) { id -= D; ++nc; }
                }
            } else {
                int h0, h1, h2, w0, w1, w2;
                pad_bwd_indices_3<MODE>(ih, H, pt, pb, h0, h1, h2);
                pad_bwd_indices_3<MODE>(iw, W, pl, pr, w0, w1, w2);
                while (nc < NC) {
                    int d0, d1, d2;
                    pad_bwd_indices_3<MODE>(static_cast<int>(id), D, pd0, pd1, d0, d1, d2);
                    const int64_t obase = nc * oDHW;
                    AccT acc = static_cast<AccT>(0);
                    auto add_plane = [&](int od) {
                        const int64_t dplane = obase + static_cast<int64_t>(od) * oHW;
                        auto add_row = [&](int oh) {
                            const int64_t row = dplane + static_cast<int64_t>(oh) * oW;
                            acc += pad_load_acc<DTYPE>(dyp, row + w0);
                            if (w1 >= 0) acc += pad_load_acc<DTYPE>(dyp, row + w1);
                            if (w2 >= 0) acc += pad_load_acc<DTYPE>(dyp, row + w2);
                        };
                        add_row(h0);
                        if (h1 >= 0) add_row(h1);
                        if (h2 >= 0) add_row(h2);
                    };
                    add_plane(d0);
                    if (d1 >= 0) add_plane(d1);
                    if (d2 >= 0) add_plane(d2);
                    pad_store_acc<DTYPE>(dxp, nc * DHW + id * HW + in_hw_off, acc);
                    nc += step_nc; id += step_id;
                    if (id >= D) { id -= D; ++nc; }
                }
            }
        }
    }
}

} // anonymous namespace

void cuda_fast_affine_grid_4d_16f(
    const void* theta, void* out,
    int64_t N, int64_t H, int64_t W, int align_corners, int is_bf16
) {
    int64_t total = N * H * W;
    if (total <= 0) return;
    if (is_bf16) k_affine_grid_4d_t<2><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(theta, out, N, H, W, align_corners);
    else         k_affine_grid_4d_t<1><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(theta, out, N, H, W, align_corners);
    checkCudaErrors(cudaGetLastError());
}

static inline void make_pool2d_grid(int64_t NC, int64_t oH, int64_t oW, dim3& block, dim3& grid) {
    unsigned bx, by;
    if (oH == 1) {
        bx = 256u;
        by = 1u;
    } else {
        bx = (oW <= 8) ? 8u : ((oW <= 16) ? 16u : 32u);
        by = 256u / bx;
    }
    block = dim3(bx, by);
    grid = dim3(static_cast<unsigned>(std::min<int64_t>((oW + bx - 1) / bx, 65535)),
                static_cast<unsigned>(std::min<int64_t>((oH + by - 1) / by, 65535)),
                static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
}

void cuda_fast_adaptive_avg_pool2d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    const int64_t HW = H * W;
    if (oH == 1 && oW == 1 && HW >= 32) {
        cudaStream_t stream = fast_ops_stream();
        if (dtype_id == 3) {
            if (HW < 4096 && NC >= 128) {
                k_global_aap2d_t<3, 32, true><<<grid_blocks(NC, 8), 256, 0, stream>>>(x, y, NC, HW);
            } else {
                k_global_aap2d_t<3, 256, true><<<grid_blocks(NC, 1), 256, 0, stream>>>(x, y, NC, HW);
            }
        } else if (HW >= (1LL << 22)) {
            int blks = grid_blocks(NC, 1);
            if (dtype_id == 0)      k_global_aap2d_t<0, 256, true><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 1) k_global_aap2d_t<1, 256, true><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 2) k_global_aap2d_t<2, 256, true><<<blks, 256, 0, stream>>>(x, y, NC, HW);
        } else if (HW < 4096 && NC >= 128) {
            int blks = grid_blocks(NC, 8);
            if (dtype_id == 0)      k_global_aap2d_t<0, 32, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 1) k_global_aap2d_t<1, 32, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 2) k_global_aap2d_t<2, 32, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
        } else {
            int blks = grid_blocks(NC, 1);
            if (dtype_id == 0)      k_global_aap2d_t<0, 256, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 1) k_global_aap2d_t<1, 256, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
            else if (dtype_id == 2) k_global_aap2d_t<2, 256, false><<<blks, 256, 0, stream>>>(x, y, NC, HW);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    dim3 block, grid;
    make_pool2d_grid(NC, oH, oW, block, grid);
    if (dtype_id == 0)      k_aap2d_t<0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    else if (dtype_id == 1) k_aap2d_t<1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    else if (dtype_id == 2) k_aap2d_t<2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    else if (dtype_id == 3) k_aap2d_t<3><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int is_bf16
) {
    cuda_fast_adaptive_avg_pool2d_t(x, y, N, C, H, W, oH, oW, is_bf16 ? 2 : 1);
}

template <int DTYPE, typename ScalarT>
static inline void launch_aap2d_nhwc(
    const void* x, void* y,
    int64_t N, int64_t H, int64_t W, int64_t C, int64_t oH, int64_t oW
) {
    constexpr int elem_bytes = static_cast<int>(sizeof(ScalarT));
    constexpr int vec16 = 16 / elem_bytes;
    constexpr int vec8 = 8 / elem_bytes;
    const size_t row_bytes = static_cast<size_t>(C) * elem_bytes;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y);
    cudaStream_t stream = fast_ops_stream();
    if ((row_bytes & 15u) == 0 && (ptr_bits & 15u) == 0) {
        const int64_t Cvec = C / vec16;
        const int64_t total = N * oH * oW * Cvec;
        if (total > 0) {
            k_aap2d_nhwc_t<DTYPE, uint4, vec16><<<grid_blocks(total), 256, 0, stream>>>(
                static_cast<const uint4*>(x), static_cast<uint4*>(y), N, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(Cvec));
        }
    } else if constexpr (vec8 > 1) {
        if ((row_bytes & 7u) == 0 && (ptr_bits & 7u) == 0) {
            const int64_t Cvec = C / vec8;
            const int64_t total = N * oH * oW * Cvec;
            if (total > 0) {
                k_aap2d_nhwc_t<DTYPE, uint2, vec8><<<grid_blocks(total), 256, 0, stream>>>(
                    static_cast<const uint2*>(x), static_cast<uint2*>(y), N, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(Cvec));
            }
        } else {
            const int64_t total = N * oH * oW * C;
            if (total > 0) {
                k_aap2d_nhwc_t<DTYPE, ScalarT, 1><<<grid_blocks(total), 256, 0, stream>>>(
                    static_cast<const ScalarT*>(x), static_cast<ScalarT*>(y), N, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(C));
            }
        }
    } else {
        const int64_t total = N * oH * oW * C;
        if (total > 0) {
            k_aap2d_nhwc_t<DTYPE, ScalarT, 1><<<grid_blocks(total), 256, 0, stream>>>(
                static_cast<const ScalarT*>(x), static_cast<ScalarT*>(y), N, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(C));
        }
    }
}

void cuda_fast_adaptive_avg_pool2d_nhwc_t(
    const void* x, void* y,
    int64_t N, int64_t H, int64_t W, int64_t C, int64_t oH, int64_t oW, int dtype_id
) {
    if (N <= 0 || C <= 0 || oH <= 0 || oW <= 0) return;
    if (dtype_id == 0)      launch_aap2d_nhwc<0, float>(x, y, N, H, W, C, oH, oW);
    else if (dtype_id == 1) launch_aap2d_nhwc<1, uint16_t>(x, y, N, H, W, C, oH, oW);
    else if (dtype_id == 2) launch_aap2d_nhwc<2, uint16_t>(x, y, N, H, W, C, oH, oW);
    else if (dtype_id == 3) launch_aap2d_nhwc<3, double>(x, y, N, H, W, C, oH, oW);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || H <= 0 || W <= 0) return;
    if (oH <= 0 || oW <= 0) {
        int elem_bytes = (dtype_id == 3) ? 8 : ((dtype_id == 0) ? 4 : 2);
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * H * W * elem_bytes), fast_ops_stream()));
        return;
    }
    dim3 block, grid;
    make_pool2d_grid(NC, H, W, block, grid);
    if (dtype_id == 0)      k_aap2d_bwd_t<0><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW);
    else if (dtype_id == 1) k_aap2d_bwd_t<1><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW);
    else if (dtype_id == 2) k_aap2d_bwd_t<2><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW);
    else if (dtype_id == 3) k_aap2d_bwd_t<3><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool2d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block, grid;
    make_pool2d_grid(NC, oH, oW, block, grid);
    if (dtype_id != 3 && kH == 2 && kW == 2 && sH == 2 && sW == 2 && pH == 0 && pW == 0 && (oH * 2 <= H) && (oW * 2 <= W)) {
        if (dtype_id == 0)      k_avgpool2d_2x2s2_t<0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 1) k_avgpool2d_2x2s2_t<1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 2) k_avgpool2d_2x2s2_t<2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    } else {
        if (dtype_id == 0)      k_avgpool2d_t<0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
        else if (dtype_id == 1) k_avgpool2d_t<1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
        else if (dtype_id == 2) k_avgpool2d_t<2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
        else if (dtype_id == 3) k_avgpool2d_t<3><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int is_bf16
) {
    cuda_fast_avg_pool2d_t(x, y, N, C, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad, is_bf16 ? 2 : 1);
}

void cuda_fast_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || H <= 0 || W <= 0) return;
    if (oH <= 0 || oW <= 0) {
        int elem_bytes = (dtype_id == 3) ? 8 : ((dtype_id == 0) ? 4 : 2);
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * H * W * elem_bytes), fast_ops_stream()));
        return;
    }
    dim3 block, grid;
    make_pool2d_grid(NC, H, W, block, grid);
    if (dtype_id == 0)      k_avgpool2d_bwd_t<0><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 1) k_avgpool2d_bwd_t<1><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 2) k_avgpool2d_bwd_t<2><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 3) k_avgpool2d_bwd_t<3><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(H), static_cast<int>(W), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool3d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((oW + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>((oH + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>(NC * oD, 65535)));
    if (dtype_id == 0)      k_avgpool3d_t<0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 1) k_avgpool3d_t<1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 2) k_avgpool3d_t<2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 3) k_avgpool3d_t<3><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool3d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad, int is_bf16
) {
    cuda_fast_avg_pool3d_t(x, y, N, C, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad, is_bf16 ? 2 : 1);
}

void cuda_fast_avg_pool3d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || D <= 0 || H <= 0 || W <= 0) return;
    if (oD <= 0 || oH <= 0 || oW <= 0) {
        int elem_bytes = (dtype_id == 3) ? 8 : ((dtype_id == 0) ? 4 : 2);
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * D * H * W * elem_bytes), fast_ops_stream()));
        return;
    }
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((W + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>((H + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>(NC * D, 65535)));
    if (dtype_id == 0)      k_avgpool3d_bwd_t<0><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 1) k_avgpool3d_bwd_t<1><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 2) k_avgpool3d_bwd_t<2><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    else if (dtype_id == 3) k_avgpool3d_bwd_t<3><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW), count_pad);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_max_pool2d_t(
    const void* x, void* y, int64_t* idx_out,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block, grid;
    make_pool2d_grid(NC, oH, oW, block, grid);
    if (dtype_id != 3 && idx_out == nullptr && kH == 2 && kW == 2 && sH == 2 && sW == 2 && pH == 0 && pW == 0 && (oH * 2 <= H) && (oW * 2 <= W)) {
        if (dtype_id == 0)      k_maxpool2d_2x2s2_t<0><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 1) k_maxpool2d_2x2s2_t<1><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 2) k_maxpool2d_2x2s2_t<2><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW);
    } else if (idx_out != nullptr) {
        if (dtype_id == 0)      k_maxpool2d_t<0, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 1) k_maxpool2d_t<1, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 2) k_maxpool2d_t<2, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 3) k_maxpool2d_t<3, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
    } else {
        if (dtype_id == 0)      k_maxpool2d_t<0, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 1) k_maxpool2d_t<1, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 2) k_maxpool2d_t<2, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 3) k_maxpool2d_t<3, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_max_pool3d_t(
    const void* x, void* y, int64_t* idx_out,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((oW + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>((oH + 15) / 16, 65535)),
              static_cast<unsigned>(std::min<int64_t>(NC * oD, 65535)));
    if (idx_out != nullptr) {
        if (dtype_id == 0)      k_maxpool3d_t<0, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 1) k_maxpool3d_t<1, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 2) k_maxpool3d_t<2, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 3) k_maxpool3d_t<3, true><<<grid, block, 0, fast_ops_stream()>>>(x, y, idx_out, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
    } else {
        if (dtype_id == 0)      k_maxpool3d_t<0, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 1) k_maxpool3d_t<1, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 2) k_maxpool3d_t<2, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
        else if (dtype_id == 3) k_maxpool3d_t<3, false><<<grid, block, 0, fast_ops_stream()>>>(x, y, nullptr, NC, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), static_cast<int>(oD), static_cast<int>(oH), static_cast<int>(oW), static_cast<int>(kD), static_cast<int>(kH), static_cast<int>(kW), static_cast<int>(sD), static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(pD), static_cast<int>(pH), static_cast<int>(pW));
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_max_pool_bwd(
    const void* dy, const int64_t* idx, void* dx,
    int64_t NC, int64_t in_spatial, int64_t out_spatial, int dtype_id
) {
    int elem_bytes = (dtype_id == 3) ? 8 : ((dtype_id == 0) ? 4 : 2);
    if (NC * in_spatial > 0) {
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * in_spatial * elem_bytes), fast_ops_stream()));
    }
    int64_t total = NC * out_spatial;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (dtype_id == 0)      k_maxpool_bwd_scatter<0><<<blocks, 256, 0, fast_ops_stream()>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    else if (dtype_id == 1) k_maxpool_bwd_scatter<1><<<blocks, 256, 0, fast_ops_stream()>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    else if (dtype_id == 2) k_maxpool_bwd_scatter<2><<<blocks, 256, 0, fast_ops_stream()>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    else if (dtype_id == 3) k_maxpool_bwd_scatter<3><<<blocks, 256, 0, fast_ops_stream()>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_grid_sample_2d_t(
    const void* x, const void* grid, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners, int dtype_id
) {
    int64_t oHW = oH * oW;
    int64_t total = N * C * oHW;
    if (total <= 0) return;
    int64_t c_tiles = (C + 7) >> 3;
    dim3 block(256);
    dim3 gdim(
        static_cast<unsigned>(std::min<int64_t>((oHW + 255) >> 8, 65535)),
        static_cast<unsigned>(std::min<int64_t>(c_tiles, 65535)),
        static_cast<unsigned>(std::min<int64_t>(N, 65535)));
    if (dtype_id == 0)      k_grid_sample_2d_nchw_fast<0><<<gdim, block, 0, fast_ops_stream()>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 1) k_grid_sample_2d_nchw_fast<1><<<gdim, block, 0, fast_ops_stream()>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 2) k_grid_sample_2d_nchw_fast<2><<<gdim, block, 0, fast_ops_stream()>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_grid_sample_2d_bwd(
    const void* x, const void* grid, const void* dy,
    void* dx, void* dgrid,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners, int dtype_id
) {
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    if (dx && N * C * H * W > 0) {
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(N * C * H * W * elem_bytes), fast_ops_stream()));
    }
    int64_t total_nhw = N * oH * oW;
    if (total_nhw <= 0) return;
    int blocks = grid_blocks(total_nhw);
    if (dtype_id == 0)      k_grid_sample_2d_bwd_t<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 1) k_grid_sample_2d_bwd_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 2) k_grid_sample_2d_bwd_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    checkCudaErrors(cudaGetLastError());
}

// Keep all flat offsets and byte counts representable before launching.
// An empty output still needs a zeroed input gradient on the scatter path.
static inline int64_t checked_resize_nc(
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int dtype_id
) {
    CHECK(dtype_id >= 0 && dtype_id <= 2) << "Invalid resize dtype_id" << dtype_id;
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return 0;
    CHECK(N <= INT64_MAX / C) << "Resize batch/channel product overflow";
    const int64_t NC = N * C;
    const int64_t max_elems = std::min<uint64_t>(SIZE_MAX, INT64_MAX) / (dtype_id == 0 ? 4 : 2);
    CHECK(NC <= max_elems / H / W) << "Resize input byte count overflow";
    if (oH > 0 && oW > 0) {
        CHECK(NC <= max_elems / oH / oW) << "Resize output byte count overflow";
    }
    return NC;
}

static inline void checked_nearest_coords(int64_t H, int64_t W, int64_t oH, int64_t oW, int mode) {
    if (mode != 0) {
        // Generic nearest / nearest-exact multiply o (or 2*o + 1) by the input size.
        const int64_t limit = INT64_MAX / (mode == 1 ? 1 : 2);
        CHECK(H <= limit / oH && W <= limit / oW) << "Resize coordinate overflow";
    }
}

static inline bool resize_axis_is_2x(int64_t size, int64_t out) {
    return out % 2 == 0 && out / 2 == size;
}

static inline bool resize_is_2x(int64_t H, int64_t W, int64_t oH, int64_t oW) {
    return resize_axis_is_2x(H, oH) && resize_axis_is_2x(W, oW);
}

template <bool STRIDE>
static void launch_resize_2d_generic(
    const void* x, void* y, int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id, bool exact_2x_axis, dim3 grid, dim3 block
) {
    if (dtype_id == 0) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_t<0, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_t<0, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_t<0, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<0, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 1) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_t<1, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_t<1, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_t<1, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<1, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 2) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_t<2, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_t<2, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_t<2, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<2, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    }
}

template <bool STRIDE>
static void launch_resize_2d_bwd_generic(
    const void* dy, void* dx, int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id, bool exact_2x_axis, dim3 grid, dim3 block
) {
    if (dtype_id == 0) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_bwd_t<0, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_bwd_t<0, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_bwd_t<0, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<0, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 1) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_bwd_t<1, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_bwd_t<1, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_bwd_t<1, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<1, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 2) {
        if (mode == 0) {
            if (exact_2x_axis) k_resize_2d_bwd_t<2, 0, true, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, 0, tf_mode);
            else               k_resize_2d_bwd_t<2, 0, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        }
        else if (mode == 1) k_resize_2d_bwd_t<2, 1, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<2, 2, false, STRIDE><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    }
}

void cuda_fast_resize_2d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id
) {
    const int64_t NC = checked_resize_nc(N, C, H, W, oH, oW, dtype_id);
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    if (mode == 0 && !align_corners && !tf_mode && resize_is_2x(H, W, oH, oW)
            && is_aligned16(x) && is_aligned16(y)) {
        if (dtype_id == 0 && W >= 2 && (W & 1) == 0) {
            int64_t ow4_n = W >> 1;
            unsigned bx = (ow4_n <= 8) ? 8u : ((ow4_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            const dim3 grid = resize_grid(ow4_n, H, NC, block);
            k_resize_bilinear_2x_f32<<<grid, block, 0, fast_ops_stream()>>>(
                static_cast<const float*>(x), static_cast<float*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if ((dtype_id == 1 || dtype_id == 2) && W >= 4 && (W & 3) == 0) {
            int64_t ow8_n = W >> 2;
            unsigned bx = (ow8_n <= 8) ? 8u : ((ow8_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            const dim3 grid = resize_grid(ow8_n, H, NC, block);
            if (dtype_id == 1) {
                k_resize_bilinear_2x_16f<false><<<grid, block, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            } else {
                k_resize_bilinear_2x_16f<true><<<grid, block, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    if ((mode == 1 || mode == 2) && resize_is_2x(H, W, oH, oW) && is_aligned16(x) && is_aligned16(y)) {
        if (dtype_id == 0 && (W & 1) == 0) {
            int64_t ow4_n = W >> 1;
            unsigned bx = (ow4_n <= 8) ? 8u : ((ow4_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            const dim3 grid = resize_grid(ow4_n, H, NC, block);
            k_resize_nearest_2x_f32<<<grid, block, 0, fast_ops_stream()>>>(
                static_cast<const float*>(x), static_cast<float*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if ((dtype_id == 1 || dtype_id == 2) && (W & 3) == 0) {
            int64_t ow8_n = W >> 2;
            unsigned bx = (ow8_n <= 8) ? 8u : ((ow8_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            const dim3 grid = resize_grid(ow8_n, H, NC, block);
            k_resize_nearest_2x_16f<<<grid, block, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    checked_nearest_coords(H, W, oH, oW, mode);
    const bool exact_2x_axis = (mode == 0 && !align_corners
        && (resize_axis_is_2x(H, oH) || resize_axis_is_2x(W, oW)));
    dim3 block(32, 8);
    const dim3 grid = resize_grid(oW, oH, NC, block);
    if (oW > 65535LL * 32 || oH > 65535LL * 8)
        launch_resize_2d_generic<true>(x, y, NC, H, W, oH, oW, mode, align_corners, tf_mode, dtype_id, exact_2x_axis, grid, block);
    else
        launch_resize_2d_generic<false>(x, y, NC, H, W, oH, oW, mode, align_corners, tf_mode, dtype_id, exact_2x_axis, grid, block);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_resize_2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id
) {
    const int64_t NC = checked_resize_nc(N, C, H, W, oH, oW, dtype_id);
    if (NC == 0) return;
    if (mode == 0 && !align_corners && resize_is_2x(H, W, oH, oW)) {
        if (dtype_id == 0)      resize_bilinear_2x_bwd<0>(dy, dx, NC, H, W, tf_mode);
        else if (dtype_id == 1) resize_bilinear_2x_bwd<1>(dy, dx, NC, H, W, tf_mode);
        else                    resize_bilinear_2x_bwd<2>(dy, dx, NC, H, W, tf_mode);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * H * W * elem_bytes), fast_ops_stream()));
    if (oH <= 0 || oW <= 0) return;
    checked_nearest_coords(H, W, oH, oW, mode);
    const bool exact_2x_axis = (mode == 0 && !align_corners
        && (resize_axis_is_2x(H, oH) || resize_axis_is_2x(W, oW)));
    dim3 block(32, 8);
    const dim3 grid = resize_grid(oW, oH, NC, block);
    if (oW > 65535LL * 32 || oH > 65535LL * 8)
        launch_resize_2d_bwd_generic<true>(dy, dx, NC, H, W, oH, oW, mode, align_corners, tf_mode, dtype_id, exact_2x_axis, grid, block);
    else
        launch_resize_2d_bwd_generic<false>(dy, dx, NC, H, W, oH, oW, mode, align_corners, tf_mode, dtype_id, exact_2x_axis, grid, block);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_pad_4d(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb,
    int mode, double fill_val, int dtype_id
) {
    switch (dtype_id) {
        case 0: dispatch_pad_4d_t<float>(static_cast<const float*>(x), static_cast<float*>(y), N, C, H, W, pl, pr, pt, pb, mode, static_cast<float>(fill_val)); break;
        case 1: dispatch_pad_4d_t<uint16_t>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), N, C, H, W, pl, pr, pt, pb, mode, host_f32_to_fp16_bits_vp(static_cast<float>(fill_val))); break;
        case 2: dispatch_pad_4d_t<uint16_t>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), N, C, H, W, pl, pr, pt, pb, mode, host_f32_to_bf16_bits_vp(static_cast<float>(fill_val))); break;
        case 3: dispatch_pad_4d_t<int32_t>(static_cast<const int32_t*>(x), static_cast<int32_t*>(y), N, C, H, W, pl, pr, pt, pb, mode, static_cast<int32_t>(fill_val)); break;
        case 4: dispatch_pad_4d_t<int64_t>(static_cast<const int64_t*>(x), static_cast<int64_t*>(y), N, C, H, W, pl, pr, pt, pb, mode, static_cast<int64_t>(fill_val)); break;
        case 5: dispatch_pad_4d_t<double>(static_cast<const double*>(x), static_cast<double*>(y), N, C, H, W, pl, pr, pt, pb, mode, fill_val); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_pad_4d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb,
    int mode, int dtype_id
) {
    int64_t NC = N * C;
    int64_t oH = H + pt + pb;
    int64_t oW = W + pl + pr;
    if (NC <= 0 || H <= 0 || W <= 0) return;
    dim3 block, grid;
    make_pad2d_grid(W, H, NC, block, grid);
    int iH = static_cast<int>(H), iW = static_cast<int>(W);
    int ioH = static_cast<int>(oH), ioW = static_cast<int>(oW);
    int ipl = static_cast<int>(pl), ipr = static_cast<int>(pr);
    int ipt = static_cast<int>(pt), ipb = static_cast<int>(pb);
    auto launch = [&](auto tag) {
        constexpr int DT = decltype(tag)::value;
        if (mode == 0)      k_pad_4d_bwd_t<DT, 0><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iH, iW, ioH, ioW, ipl, ipr, ipt, ipb);
        else if (mode == 1) k_pad_4d_bwd_t<DT, 1><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iH, iW, ioH, ioW, ipl, ipr, ipt, ipb);
        else if (mode == 2) k_pad_4d_bwd_t<DT, 2><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iH, iW, ioH, ioW, ipl, ipr, ipt, ipb);
        else                k_pad_4d_bwd_t<DT, 3><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iH, iW, ioH, ioW, ipl, ipr, ipt, ipb);
    };
    if (dtype_id == 0)      launch(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) launch(std::integral_constant<int, 1>{});
    else if (dtype_id == 2) launch(std::integral_constant<int, 2>{});
    else if (dtype_id == 3) launch(std::integral_constant<int, 3>{});
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_pad_5d(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int64_t pd0, int64_t pd1,
    int mode, double fill_val, int dtype_id
) {
    switch (dtype_id) {
        case 0: dispatch_pad_5d_t<float>(static_cast<const float*>(x), static_cast<float*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, static_cast<float>(fill_val)); break;
        case 1: dispatch_pad_5d_t<uint16_t>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, host_f32_to_fp16_bits_vp(static_cast<float>(fill_val))); break;
        case 2: dispatch_pad_5d_t<uint16_t>(static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, host_f32_to_bf16_bits_vp(static_cast<float>(fill_val))); break;
        case 3: dispatch_pad_5d_t<int32_t>(static_cast<const int32_t*>(x), static_cast<int32_t*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, static_cast<int32_t>(fill_val)); break;
        case 4: dispatch_pad_5d_t<int64_t>(static_cast<const int64_t*>(x), static_cast<int64_t*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, static_cast<int64_t>(fill_val)); break;
        case 5: dispatch_pad_5d_t<double>(static_cast<const double*>(x), static_cast<double*>(y), N, C, D, H, W, pl, pr, pt, pb, pd0, pd1, mode, fill_val); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_pad_5d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int64_t pd0, int64_t pd1,
    int mode, int dtype_id
) {
    int64_t NC = N * C;
    int64_t oD = D + pd0 + pd1;
    int64_t oH = H + pt + pb;
    int64_t oW = W + pl + pr;
    if (NC <= 0 || D <= 0 || H <= 0 || W <= 0) return;
    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned>(std::min<int64_t>((W + 15) / 16, 65535)),
        static_cast<unsigned>(std::min<int64_t>((H + 15) / 16, 65535)),
        static_cast<unsigned>(std::min<int64_t>(NC * D, 65535)));
    int iD = static_cast<int>(D), iH = static_cast<int>(H), iW = static_cast<int>(W);
    int ioD = static_cast<int>(oD), ioH = static_cast<int>(oH), ioW = static_cast<int>(oW);
    int ipl = static_cast<int>(pl), ipr = static_cast<int>(pr);
    int ipt = static_cast<int>(pt), ipb = static_cast<int>(pb);
    int ipd0 = static_cast<int>(pd0), ipd1 = static_cast<int>(pd1);
    auto launch = [&](auto tag) {
        constexpr int DT = decltype(tag)::value;
        if (mode == 0)      k_pad_5d_bwd_t<DT, 0><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipr, ipt, ipb, ipd0, ipd1);
        else if (mode == 1) k_pad_5d_bwd_t<DT, 1><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipr, ipt, ipb, ipd0, ipd1);
        else if (mode == 2) k_pad_5d_bwd_t<DT, 2><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipr, ipt, ipb, ipd0, ipd1);
        else                k_pad_5d_bwd_t<DT, 3><<<grid, block, 0, fast_ops_stream()>>>(dy, dx, NC, iD, iH, iW, ioD, ioH, ioW, ipl, ipr, ipt, ipb, ipd0, ipd1);
    };
    if (dtype_id == 0)      launch(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) launch(std::integral_constant<int, 1>{});
    else if (dtype_id == 2) launch(std::integral_constant<int, 2>{});
    else if (dtype_id == 3) launch(std::integral_constant<int, 3>{});
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
