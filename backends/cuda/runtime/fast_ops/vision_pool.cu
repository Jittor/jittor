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
__device__ __forceinline__ void atomic_add_vp(void* base, int64_t idx, float delta) {
    if (delta == 0.0f) return;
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
template <int DTYPE>
__global__ __launch_bounds__(256) void k_aap2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t h0 = (oh * H) / oH, h1 = ((oh + 1) * H + oH - 1) / oH;
    const int64_t w0 = (ow * W) / oW, w1 = ((ow + 1) * W + oW - 1) / oW;
    const float inv_area = 1.0f / static_cast<float>((h1 - h0) * (w1 - w0));
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t pbase = nc * HW;
        float sum = 0.0f;
        for (int64_t ih = h0; ih < h1; ++ih) {
            int64_t ro = pbase + ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) sum += load_elem_f32<DTYPE>(xp, ro + iw);
        }
        store_elem_f32<DTYPE>(yp, nc * oHW + oh * oW + ow, sum * inv_area);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_aap2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (iw >= W || ih >= H) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t oh0 = (ih * oH) / H;
    const int64_t oh1_raw = ((ih + 1) * oH - 1) / H;
    const int64_t oh1 = (oh1_raw < oH - 1) ? oh1_raw : (oH - 1);
    const int64_t ow0 = (iw * oW) / W;
    const int64_t ow1_raw = ((iw + 1) * oW - 1) / W;
    const int64_t ow1 = (ow1_raw < oW - 1) ? ow1_raw : (oW - 1);
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t obase = nc * oHW;
        float acc = 0.0f;
        for (int64_t oh = oh0; oh <= oh1; ++oh) {
            int64_t h0 = (oh * H) / oH, h1 = ((oh + 1) * H + oH - 1) / oH;
            if (ih < h0 || ih >= h1) continue;
            int64_t dh = h1 - h0;
            for (int64_t ow = ow0; ow <= ow1; ++ow) {
                int64_t w0 = (ow * W) / oW, w1 = ((ow + 1) * W + oW - 1) / oW;
                if (iw < w0 || iw >= w1) continue;
                float inv = 1.0f / static_cast<float>(dh * (w1 - w0));
                acc += load_elem_f32<DTYPE>(dyp, obase + oh * oW + ow) * inv;
            }
        }
        store_elem_f32<DTYPE>(dxp, nc * HW + ih * W + iw, acc);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool2d_2x2s2_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t ih = oh << 1, iw = ow << 1;
    constexpr bool IS_BF16 = (DTYPE == 2);
    const bool aligned2 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0);
    const uint16_t* x16 = static_cast<const uint16_t*>(xp);
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t p0 = nc * HW + ih * W + iw;
        int64_t p1 = p0 + W;
        float a0, a1, b0, b1;
        if (aligned2) {
            unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p0), a0, a1);
            unpack_pair_16f<IS_BF16>(*reinterpret_cast<const uint32_t*>(x16 + p1), b0, b1);
        } else {
            a0 = load_elem_f32<DTYPE>(xp, p0); a1 = load_elem_f32<DTYPE>(xp, p0 + 1);
            b0 = load_elem_f32<DTYPE>(xp, p1); b1 = load_elem_f32<DTYPE>(xp, p1 + 1);
        }
        store_elem_f32<DTYPE>(yp, nc * oHW + oh * oW + ow, (a0 + a1 + b0 + b1) * 0.25f);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t hs = oh * sH - pH, ws = ow * sW - pW;
    const int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
    const int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
    const int64_t h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
    const int64_t h1 = hs + kH < H ? hs + kH : H, w1 = ws + kW < W ? ws + kW : W;
    int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
    int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
    if (dh < 1) dh = 1;
    if (dw < 1) dw = 1;
    const float inv_area = 1.0f / static_cast<float>(dh * dw);
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t pbase = nc * HW;
        float sum = 0.0f;
        for (int64_t ih = h0; ih < h1; ++ih) {
            int64_t ro = pbase + ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) sum += load_elem_f32<DTYPE>(xp, ro + iw);
        }
        store_elem_f32<DTYPE>(yp, nc * oHW + oh * oW + ow, sum * inv_area);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (iw >= W || ih >= H) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t ph_s = (ih + pH < kH) ? 0 : ((ih + pH - kH) / sH + 1);
    const int64_t ph_e_raw = (ih + pH) / sH + 1;
    const int64_t ph_e = (ph_e_raw < oH) ? ph_e_raw : oH;
    const int64_t pw_s = (iw + pW < kW) ? 0 : ((iw + pW - kW) / sW + 1);
    const int64_t pw_e_raw = (iw + pW) / sW + 1;
    const int64_t pw_e = (pw_e_raw < oW) ? pw_e_raw : oW;
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t obase = nc * oHW;
        float acc = 0.0f;
        for (int64_t oh = ph_s; oh < ph_e; ++oh) {
            int64_t hs = oh * sH - pH;
            int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
            int64_t h0 = hs > 0 ? hs : 0;
            int64_t h1 = hs + kH < H ? hs + kH : H;
            int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
            if (dh < 1) dh = 1;
            for (int64_t ow = pw_s; ow < pw_e; ++ow) {
                int64_t ws = ow * sW - pW;
                int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
                int64_t w0 = ws > 0 ? ws : 0;
                int64_t w1 = ws + kW < W ? ws + kW : W;
                int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
                if (dw < 1) dw = 1;
                acc += load_elem_f32<DTYPE>(dyp, obase + oh * oW + ow) / static_cast<float>(dh * dw);
            }
        }
        store_elem_f32<DTYPE>(dxp, nc * HW + ih * W + iw, acc);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool3d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t HW = H * W, DHW = D * HW;
    const int64_t oHW = oH * oW, oDHW = oD * oHW;
    const int64_t hs = oh * sH - pH, ws = ow * sW - pW;
    const int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
    const int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
    const int64_t h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
    const int64_t h1 = hs + kH < H ? hs + kH : H, w1 = ws + kW < W ? ws + kW : W;
    int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
    int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
    if (dh < 1) dh = 1;
    if (dw < 1) dw = 1;
    const int64_t total_z = NC * oD;
    for (int64_t bz = blockIdx.z; bz < total_z; bz += gridDim.z) {
        const int64_t nc = bz / oD;
        const int64_t od = bz - nc * oD;
        const int64_t ds = od * sD - pD;
        const int64_t de_p = ds + kD < D + pD ? ds + kD : D + pD;
        const int64_t d0 = ds > 0 ? ds : 0;
        const int64_t d1 = ds + kD < D ? ds + kD : D;
        int64_t dd = count_pad ? (de_p - ds) : (d1 - d0);
        if (dd < 1) dd = 1;
        int64_t vbase = nc * DHW;
        float sum = 0.0f;
        for (int64_t id = d0; id < d1; ++id) {
            int64_t dof = vbase + id * HW;
            for (int64_t ih = h0; ih < h1; ++ih) {
                int64_t ro = dof + ih * W;
                for (int64_t iw = w0; iw < w1; ++iw) sum += load_elem_f32<DTYPE>(xp, ro + iw);
            }
        }
        store_elem_f32<DTYPE>(yp, nc * oDHW + od * oHW + oh * oW + ow, sum / static_cast<float>(dd * dh * dw));
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_avgpool3d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t iw = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (iw >= W || ih >= H) return;
    const int64_t HW = H * W, DHW = D * HW;
    const int64_t oHW = oH * oW, oDHW = oD * oHW;
    const int64_t ph_s = (ih + pH < kH) ? 0 : ((ih + pH - kH) / sH + 1);
    const int64_t ph_e_raw = (ih + pH) / sH + 1;
    const int64_t ph_e = (ph_e_raw < oH) ? ph_e_raw : oH;
    const int64_t pw_s = (iw + pW < kW) ? 0 : ((iw + pW - kW) / sW + 1);
    const int64_t pw_e_raw = (iw + pW) / sW + 1;
    const int64_t pw_e = (pw_e_raw < oW) ? pw_e_raw : oW;
    const int64_t total_z = NC * D;
    for (int64_t bz = blockIdx.z; bz < total_z; bz += gridDim.z) {
        const int64_t nc = bz / D;
        const int64_t id = bz - nc * D;
        const int64_t pd_s = (id + pD < kD) ? 0 : ((id + pD - kD) / sD + 1);
        const int64_t pd_e_raw = (id + pD) / sD + 1;
        const int64_t pd_e = (pd_e_raw < oD) ? pd_e_raw : oD;
        const int64_t obase = nc * oDHW;
        float acc = 0.0f;
        for (int64_t od = pd_s; od < pd_e; ++od) {
            int64_t ds = od * sD - pD;
            int64_t de_p = ds + kD < D + pD ? ds + kD : D + pD;
            int64_t d0 = ds > 0 ? ds : 0, d1 = ds + kD < D ? ds + kD : D;
            int64_t dd = count_pad ? (de_p - ds) : (d1 - d0);
            if (dd < 1) dd = 1;
            for (int64_t oh = ph_s; oh < ph_e; ++oh) {
                int64_t hs = oh * sH - pH;
                int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
                int64_t h0 = hs > 0 ? hs : 0, h1 = hs + kH < H ? hs + kH : H;
                int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
                if (dh < 1) dh = 1;
                for (int64_t ow = pw_s; ow < pw_e; ++ow) {
                    int64_t ws = ow * sW - pW;
                    int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
                    int64_t w0 = ws > 0 ? ws : 0, w1 = ws + kW < W ? ws + kW : W;
                    int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
                    if (dw < 1) dw = 1;
                    acc += load_elem_f32<DTYPE>(dyp, obase + od * oHW + oh * oW + ow) / static_cast<float>(dd * dh * dw);
                }
            }
        }
        store_elem_f32<DTYPE>(dxp, nc * DHW + id * HW + ih * W + iw, acc);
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
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t HW = H * W, oHW = oH * oW;
    const int64_t ih = oh << 1, iw = ow << 1;
    constexpr uintptr_t kAlignMask = (DTYPE == 0) ? 7u : 3u;
    const bool aligned2 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(xp) & kAlignMask) == 0);
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t p0 = nc * HW + ih * W + iw;
        int64_t p1 = p0 + W;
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
        store_elem_f32<DTYPE>(yp, nc * oHW + oh * oW + ow, best);
    }
}

template <int DTYPE, bool WRITE_IDX>
__global__ __launch_bounds__(256) void k_maxpool2d_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t* __restrict__ idxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t oHW = oH * oW, HW = H * W;
    const int64_t hs = oh * sH - pH, ws = ow * sW - pW;
    const int64_t h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
    const int64_t h1 = hs + kH < H ? hs + kH : H;
    const int64_t w1 = ws + kW < W ? ws + kW : W;
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        int64_t pbase = nc * HW;
        float best = -CUDART_INF_F;
        int64_t best_idx = h0 * W + w0;
        bool has = false;
        for (int64_t ih = h0; ih < h1; ++ih) {
            int64_t ro = ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) {
                float v = load_elem_f32<DTYPE>(xp, pbase + ro + iw);
                if (!has || (!isnan(best) && (isnan(v) || v > best))) {
                    best = v;
                    best_idx = ro + iw;
                    has = true;
                }
            }
        }
        int64_t out_pos = nc * oHW + oh * oW + ow;
        store_elem_f32<DTYPE>(yp, out_pos, best);
        if constexpr (WRITE_IDX) idxp[out_pos] = best_idx;
    }
}

template <int DTYPE, bool WRITE_IDX>
__global__ __launch_bounds__(256) void k_maxpool3d_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t* __restrict__ idxp,
    int64_t NC, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    const int64_t oHW = oH * oW, oDHW = oD * oHW;
    const int64_t HW = H * W, DHW = D * HW;
    const int64_t hs = oh * sH - pH, ws = ow * sW - pW;
    const int64_t h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
    const int64_t h1 = hs + kH < H ? hs + kH : H;
    const int64_t w1 = ws + kW < W ? ws + kW : W;
    const int64_t total_z = NC * oD;
    for (int64_t bz = blockIdx.z; bz < total_z; bz += gridDim.z) {
        const int64_t nc = bz / oD;
        const int64_t od = bz - nc * oD;
        const int64_t ds = od * sD - pD;
        const int64_t d0 = ds > 0 ? ds : 0;
        const int64_t d1 = ds + kD < D ? ds + kD : D;
        int64_t vbase = nc * DHW;
        float best = -CUDART_INF_F;
        int64_t best_idx = d0 * HW + h0 * W + w0;
        bool has = false;
        for (int64_t id = d0; id < d1; ++id) {
            int64_t dof = id * HW;
            for (int64_t ih = h0; ih < h1; ++ih) {
                int64_t ro = dof + ih * W;
                for (int64_t iw = w0; iw < w1; ++iw) {
                    float v = load_elem_f32<DTYPE>(xp, vbase + ro + iw);
                    if (!has || (!isnan(best) && (isnan(v) || v > best))) {
                        best = v;
                        best_idx = ro + iw;
                        has = true;
                    }
                }
            }
        }
        int64_t out_pos = nc * oDHW + od * oHW + oh * oW + ow;
        store_elem_f32<DTYPE>(yp, out_pos, best);
        if constexpr (WRITE_IDX) idxp[out_pos] = best_idx;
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
            atomic_add_vp<DTYPE>(dxp, nc * in_spatial + sp, load_elem_f32<DTYPE>(dyp, pos));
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
__global__ __launch_bounds__(256) void k_resize_nearest_2x_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow4_n = W >> 1;
    const int64_t ow4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow4 >= ow4_n || ih >= H) return;
    const int64_t HW = H * W;
    const int64_t oW = W << 1;
    const int64_t oHW = (H << 1) * oW;
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        float2 v = reinterpret_cast<const float2*>(xp + nc * HW + ih * W)[ow4];
        float4 o = make_float4(v.x, v.x, v.y, v.y);
        reinterpret_cast<float4*>(yp + nc * oHW + (ih << 1) * oW)[ow4] = o;
        reinterpret_cast<float4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow4] = o;
    }
}

__global__ __launch_bounds__(256) void k_resize_nearest_2x_16f(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow8_n = W >> 2;
    const int64_t ow8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow8 >= ow8_n || ih >= H) return;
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
}

__global__ __launch_bounds__(256) void k_resize_bilinear_2x_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t ow4_n = W >> 1;
    const int64_t ow4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow4 >= ow4_n || ih >= H) return;
    const int64_t HW = H * W;
    const int64_t oW = W << 1;
    const int64_t oHW = (H << 1) * oW;
    const int64_t ih_up = (ih > 0) ? (ih - 1) : 0;
    const int64_t ih_dn = (ih + 1 < H) ? (ih + 1) : (H - 1);
    const float w_self_top = (ih == 0) ? 1.0f : 0.75f;
    const float w_up = (ih == 0) ? 0.0f : 0.25f;
    const float w_self_bot = (ih == H - 1) ? 1.0f : 0.75f;
    const float w_dn = (ih == H - 1) ? 0.0f : 0.25f;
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

        float t0 = w_self_top * ml + w_up * ul;
        float t1 = w_self_top * m2.x + w_up * u2.x;
        float t2 = w_self_top * m2.y + w_up * u2.y;
        float t3 = w_self_top * mr + w_up * ur;
        float4 ot = make_float4(
            has_left ? (t0 * 0.25f + t1 * 0.75f) : t1,
            t1 * 0.75f + t2 * 0.25f,
            t1 * 0.25f + t2 * 0.75f,
            has_right ? (t2 * 0.75f + t3 * 0.25f) : t2);
        reinterpret_cast<float4*>(yp + nc * oHW + (ih << 1) * oW)[ow4] = ot;

        float b0 = w_dn * dl + w_self_bot * ml;
        float b1 = w_dn * d2.x + w_self_bot * m2.x;
        float b2 = w_dn * d2.y + w_self_bot * m2.y;
        float b3 = w_dn * dr + w_self_bot * mr;
        float4 ob = make_float4(
            has_left ? (b0 * 0.25f + b1 * 0.75f) : b1,
            b1 * 0.75f + b2 * 0.25f,
            b1 * 0.25f + b2 * 0.75f,
            has_right ? (b2 * 0.75f + b3 * 0.25f) : b2);
        reinterpret_cast<float4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow4] = ob;
    }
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
    const int64_t ow8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ih = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow8 >= ow8_n || ih >= H) return;
    const int64_t HW = H * W;
    const int64_t oW = W << 1;
    const int64_t oHW = (H << 1) * oW;
    const int64_t ih_up = (ih > 0) ? (ih - 1) : 0;
    const int64_t ih_dn = (ih + 1 < H) ? (ih + 1) : (H - 1);
    const float w_self_top = (ih == 0) ? 1.0f : 0.75f;
    const float w_up = (ih == 0) ? 0.0f : 0.25f;
    const float w_self_bot = (ih == H - 1) ? 1.0f : 0.75f;
    const float w_dn = (ih == H - 1) ? 0.0f : 0.25f;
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
            top[c] = w_self_top * mid[c] + w_up * up[c];
            bot[c] = w_dn * dn[c] + w_self_bot * mid[c];
        }
        reinterpret_cast<uint4*>(yp + nc * oHW + (ih << 1) * oW)[ow8] = horiz_pack(top);
        reinterpret_cast<uint4*>(yp + nc * oHW + ((ih << 1) + 1) * oW)[ow8] = horiz_pack(bot);
    }
}

template <int DTYPE, int MODE>
__global__ __launch_bounds__(256) void k_resize_2d_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align, int tf_mode
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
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
}

template <int DTYPE, int MODE>
__global__ __launch_bounds__(256) void k_resize_2d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align, int tf_mode
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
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
}

// ---- Pad 4D (forward + exact backward for constant/replicate/reflect/circular) ----
template <typename T, int MODE>
__global__ void k_pad_4d_t(
    const T* __restrict__ xp, T* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t pl, int64_t pt, T fill_val
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    int64_t ih = oh - pt;
    int64_t iw = ow - pl;
    bool oob = false;
    if constexpr (MODE == 0) {
        oob = (ih < 0 || ih >= H || iw < 0 || iw >= W);
    } else if constexpr (MODE == 1) {
        if (ih < 0) ih = 0; else if (ih >= H) ih = H - 1;
        if (iw < 0) iw = 0; else if (iw >= W) iw = W - 1;
    } else if constexpr (MODE == 2) {
        if (ih < 0) ih = -ih;
        else if (ih >= H) ih = 2 * (H - 1) - ih;
        if (iw < 0) iw = -iw;
        else if (iw >= W) iw = 2 * (W - 1) - iw;
    } else {
        if (ih < 0) ih += H; else if (ih >= H) ih -= H;
        if (iw < 0) iw += W; else if (iw >= W) iw -= W;
    }
    const int64_t HW = H * W;
    const int64_t oHW = oH * oW;
    const int64_t in_off = ih * W + iw;
    const int64_t out_off = oh * oW + ow;
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        yp[nc * oHW + out_off] = oob ? fill_val : xp[nc * HW + in_off];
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
    dim3 block(32, 8);
    dim3 grid(
        static_cast<unsigned>((oW + 31) / 32),
        static_cast<unsigned>((oH + 7) / 8),
        static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (mode == 0)      k_pad_4d_t<T, 0><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else if (mode == 1) k_pad_4d_t<T, 1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else if (mode == 2) k_pad_4d_t<T, 2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
    else                k_pad_4d_t<T, 3><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, pl, pt, fill_val);
}

template <int DTYPE, int MODE>
__global__ __launch_bounds__(256) void k_pad_4d_bwd_t(
    const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t pl, int64_t pt
) {
    const int64_t ow = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oh = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ow >= oW || oh >= oH) return;
    int64_t ih = oh - pt;
    int64_t iw = ow - pl;
    if constexpr (MODE == 0) {
        if (ih < 0 || ih >= H || iw < 0 || iw >= W) return;
    } else if constexpr (MODE == 1) {
        if (ih < 0) ih = 0; else if (ih >= H) ih = H - 1;
        if (iw < 0) iw = 0; else if (iw >= W) iw = W - 1;
    } else if constexpr (MODE == 2) {
        if (ih < 0) ih = -ih;
        else if (ih >= H) ih = 2 * (H - 1) - ih;
        if (iw < 0) iw = -iw;
        else if (iw >= W) iw = 2 * (W - 1) - iw;
    } else {
        if (ih < 0) ih += H; else if (ih >= H) ih -= H;
        if (iw < 0) iw += W; else if (iw >= W) iw -= W;
    }
    const int64_t HW = H * W;
    const int64_t oHW = oH * oW;
    const int64_t in_off = ih * W + iw;
    const int64_t out_off = oh * oW + ow;
    for (int64_t nc = blockIdx.z; nc < NC; nc += gridDim.z) {
        float g = load_elem_f32<DTYPE>(dyp, nc * oHW + out_off);
        atomic_add_vp<DTYPE>(dxp, nc * HW + in_off, g);
    }
}

} // anonymous namespace

void cuda_fast_affine_grid_4d_16f(
    const void* theta, void* out,
    int64_t N, int64_t H, int64_t W, int align_corners, int is_bf16
) {
    int64_t total = N * H * W;
    if (total <= 0) return;
    if (is_bf16) k_affine_grid_4d_t<2><<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(theta, out, N, H, W, align_corners);
    else         k_affine_grid_4d_t<1><<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(theta, out, N, H, W, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int is_bf16
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((oW + 15) / 16),
              static_cast<unsigned>((oH + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (is_bf16) k_aap2d_t<2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
    else         k_aap2d_t<1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || H <= 0 || W <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((W + 15) / 16),
              static_cast<unsigned>((H + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (dtype_id == 0)      k_aap2d_bwd_t<0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW);
    else if (dtype_id == 1) k_aap2d_bwd_t<1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW);
    else if (dtype_id == 2) k_aap2d_bwd_t<2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool2d_16f(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int is_bf16
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    unsigned bx = (oW <= 8) ? 8u : ((oW <= 16) ? 16u : 32u);
    unsigned by = 256u / bx;
    dim3 block(bx, by);
    dim3 grid(static_cast<unsigned>((oW + bx - 1) / bx),
              static_cast<unsigned>((oH + by - 1) / by),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (kH == 2 && kW == 2 && sH == 2 && sW == 2 && pH == 0 && pW == 0 && (oH * 2 <= H) && (oW * 2 <= W)) {
        if (is_bf16) k_avgpool2d_2x2s2_t<2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
        else         k_avgpool2d_2x2s2_t<1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
    } else {
        if (is_bf16) k_avgpool2d_t<2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
        else         k_avgpool2d_t<1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || H <= 0 || W <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((W + 15) / 16),
              static_cast<unsigned>((H + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (dtype_id == 0)      k_avgpool2d_bwd_t<0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
    else if (dtype_id == 1) k_avgpool2d_bwd_t<1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
    else if (dtype_id == 2) k_avgpool2d_bwd_t<2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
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
    int64_t NC = N * C;
    if (NC <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((oW + 15) / 16),
              static_cast<unsigned>((oH + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC * oD, 65535)));
    if (is_bf16) k_avgpool3d_t<2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    else         k_avgpool3d_t<1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    checkCudaErrors(cudaGetLastError());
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
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((W + 15) / 16),
              static_cast<unsigned>((H + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC * D, 65535)));
    if (dtype_id == 0)      k_avgpool3d_bwd_t<0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    else if (dtype_id == 1) k_avgpool3d_bwd_t<1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    else if (dtype_id == 2) k_avgpool3d_bwd_t<2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_max_pool2d_t(
    const void* x, void* y, int64_t* idx_out,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    unsigned bx = (oW <= 8) ? 8u : ((oW <= 16) ? 16u : 32u);
    unsigned by = 256u / bx;
    dim3 block(bx, by);
    dim3 grid(static_cast<unsigned>((oW + bx - 1) / bx),
              static_cast<unsigned>((oH + by - 1) / by),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (idx_out == nullptr && kH == 2 && kW == 2 && sH == 2 && sW == 2 && pH == 0 && pW == 0 && (oH * 2 <= H) && (oW * 2 <= W)) {
        if (dtype_id == 0)      k_maxpool2d_2x2s2_t<0><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 1) k_maxpool2d_2x2s2_t<1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
        else if (dtype_id == 2) k_maxpool2d_2x2s2_t<2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW);
    } else if (idx_out != nullptr) {
        if (dtype_id == 0)      k_maxpool2d_t<0, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 1) k_maxpool2d_t<1, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 2) k_maxpool2d_t<2, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
    } else {
        if (dtype_id == 0)      k_maxpool2d_t<0, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 1) k_maxpool2d_t<1, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
        else if (dtype_id == 2) k_maxpool2d_t<2, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, H, W, oH, oW, kH, kW, sH, sW, pH, pW);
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
    dim3 grid(static_cast<unsigned>((oW + 15) / 16),
              static_cast<unsigned>((oH + 15) / 16),
              static_cast<unsigned>(std::min<int64_t>(NC * oD, 65535)));
    if (idx_out != nullptr) {
        if (dtype_id == 0)      k_maxpool3d_t<0, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
        else if (dtype_id == 1) k_maxpool3d_t<1, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
        else if (dtype_id == 2) k_maxpool3d_t<2, true><<<grid, block, 0, cudaStreamPerThread>>>(x, y, idx_out, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
    } else {
        if (dtype_id == 0)      k_maxpool3d_t<0, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
        else if (dtype_id == 1) k_maxpool3d_t<1, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
        else if (dtype_id == 2) k_maxpool3d_t<2, false><<<grid, block, 0, cudaStreamPerThread>>>(x, y, nullptr, NC, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_max_pool_bwd(
    const void* dy, const int64_t* idx, void* dx,
    int64_t NC, int64_t in_spatial, int64_t out_spatial, int dtype_id
) {
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    if (NC * in_spatial > 0) {
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * in_spatial * elem_bytes), cudaStreamPerThread));
    }
    int64_t total = NC * out_spatial;
    if (total <= 0) return;
    int blocks = grid_blocks(total);
    if (dtype_id == 0)      k_maxpool_bwd_scatter<0><<<blocks, 256, 0, cudaStreamPerThread>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    else if (dtype_id == 1) k_maxpool_bwd_scatter<1><<<blocks, 256, 0, cudaStreamPerThread>>>(dy, idx, dx, NC, in_spatial, out_spatial);
    else if (dtype_id == 2) k_maxpool_bwd_scatter<2><<<blocks, 256, 0, cudaStreamPerThread>>>(dy, idx, dx, NC, in_spatial, out_spatial);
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
    if (dtype_id == 0)      k_grid_sample_2d_nchw_fast<0><<<gdim, block, 0, cudaStreamPerThread>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 1) k_grid_sample_2d_nchw_fast<1><<<gdim, block, 0, cudaStreamPerThread>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 2) k_grid_sample_2d_nchw_fast<2><<<gdim, block, 0, cudaStreamPerThread>>>(x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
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
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(N * C * H * W * elem_bytes), cudaStreamPerThread));
    }
    int64_t total_nhw = N * oH * oW;
    if (total_nhw <= 0) return;
    int blocks = grid_blocks(total_nhw);
    if (dtype_id == 0)      k_grid_sample_2d_bwd_t<0><<<blocks, 256, 0, cudaStreamPerThread>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 1) k_grid_sample_2d_bwd_t<1><<<blocks, 256, 0, cudaStreamPerThread>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    else if (dtype_id == 2) k_grid_sample_2d_bwd_t<2><<<blocks, 256, 0, cudaStreamPerThread>>>(x, grid, dy, dx, dgrid, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_resize_2d_t(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id
) {
    int64_t NC = N * C;
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    if (mode == 0 && !align_corners && !tf_mode && oH == H * 2 && oW == W * 2
            && is_aligned16(x) && is_aligned16(y)) {
        if (dtype_id == 0 && W >= 2 && (W & 1) == 0) {
            int64_t ow4_n = W >> 1;
            unsigned bx = (ow4_n <= 8) ? 8u : ((ow4_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            dim3 grid(static_cast<unsigned>((ow4_n + bx - 1) / bx),
                      static_cast<unsigned>((H + by - 1) / by),
                      static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
            k_resize_bilinear_2x_f32<<<grid, block, 0, cudaStreamPerThread>>>(
                static_cast<const float*>(x), static_cast<float*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if ((dtype_id == 1 || dtype_id == 2) && W >= 4 && (W & 3) == 0) {
            int64_t ow8_n = W >> 2;
            unsigned bx = (ow8_n <= 8) ? 8u : ((ow8_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            dim3 grid(static_cast<unsigned>((ow8_n + bx - 1) / bx),
                      static_cast<unsigned>((H + by - 1) / by),
                      static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
            if (dtype_id == 1) {
                k_resize_bilinear_2x_16f<false><<<grid, block, 0, cudaStreamPerThread>>>(
                    static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            } else {
                k_resize_bilinear_2x_16f<true><<<grid, block, 0, cudaStreamPerThread>>>(
                    static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    if ((mode == 1 || mode == 2) && oH == H * 2 && oW == W * 2 && is_aligned16(x) && is_aligned16(y)) {
        if (dtype_id == 0 && (W & 1) == 0) {
            int64_t ow4_n = W >> 1;
            unsigned bx = (ow4_n <= 8) ? 8u : ((ow4_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            dim3 grid(static_cast<unsigned>((ow4_n + bx - 1) / bx),
                      static_cast<unsigned>((H + by - 1) / by),
                      static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
            k_resize_nearest_2x_f32<<<grid, block, 0, cudaStreamPerThread>>>(
                static_cast<const float*>(x), static_cast<float*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if ((dtype_id == 1 || dtype_id == 2) && (W & 3) == 0) {
            int64_t ow8_n = W >> 2;
            unsigned bx = (ow8_n <= 8) ? 8u : ((ow8_n <= 16) ? 16u : 32u);
            unsigned by = 256u / bx;
            dim3 block(bx, by);
            dim3 grid(static_cast<unsigned>((ow8_n + bx - 1) / bx),
                      static_cast<unsigned>((H + by - 1) / by),
                      static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
            k_resize_nearest_2x_16f<<<grid, block, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), NC, H, W);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>((oW + 31) / 32),
              static_cast<unsigned>((oH + 7) / 8),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (dtype_id == 0) {
        if (mode == 0)      k_resize_2d_t<0, 0><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_t<0, 1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<0, 2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 1) {
        if (mode == 0)      k_resize_2d_t<1, 0><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_t<1, 1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<1, 2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 2) {
        if (mode == 0)      k_resize_2d_t<2, 0><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_t<2, 1><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_t<2, 2><<<grid, block, 0, cudaStreamPerThread>>>(x, y, NC, H, W, oH, oW, align_corners, tf_mode);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_resize_2d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int align_corners, int tf_mode, int dtype_id
) {
    int64_t NC = N * C;
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    if (NC * H * W > 0) {
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * H * W * elem_bytes), cudaStreamPerThread));
    }
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>((oW + 31) / 32),
              static_cast<unsigned>((oH + 7) / 8),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (dtype_id == 0) {
        if (mode == 0)      k_resize_2d_bwd_t<0, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_bwd_t<0, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<0, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 1) {
        if (mode == 0)      k_resize_2d_bwd_t<1, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_bwd_t<1, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<1, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    } else if (dtype_id == 2) {
        if (mode == 0)      k_resize_2d_bwd_t<2, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else if (mode == 1) k_resize_2d_bwd_t<2, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
        else                k_resize_2d_bwd_t<2, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, align_corners, tf_mode);
    }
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
    int elem_bytes = (dtype_id == 0) ? 4 : 2;
    if (NC * H * W > 0) {
        checkCudaErrors(cudaMemsetAsync(dx, 0, static_cast<size_t>(NC * H * W * elem_bytes), cudaStreamPerThread));
    }
    if (NC <= 0 || oH <= 0 || oW <= 0) return;
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>((oW + 31) / 32),
              static_cast<unsigned>((oH + 7) / 8),
              static_cast<unsigned>(std::min<int64_t>(NC, 65535)));
    if (dtype_id == 0) {
        if (mode == 0)      k_pad_4d_bwd_t<0, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 1) k_pad_4d_bwd_t<0, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 2) k_pad_4d_bwd_t<0, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else                k_pad_4d_bwd_t<0, 3><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
    } else if (dtype_id == 1) {
        if (mode == 0)      k_pad_4d_bwd_t<1, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 1) k_pad_4d_bwd_t<1, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 2) k_pad_4d_bwd_t<1, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else                k_pad_4d_bwd_t<1, 3><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
    } else if (dtype_id == 2) {
        if (mode == 0)      k_pad_4d_bwd_t<2, 0><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 1) k_pad_4d_bwd_t<2, 1><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else if (mode == 2) k_pad_4d_bwd_t<2, 2><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
        else                k_pad_4d_bwd_t<2, 3><<<grid, block, 0, cudaStreamPerThread>>>(dy, dx, NC, H, W, oH, oW, pl, pt);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
