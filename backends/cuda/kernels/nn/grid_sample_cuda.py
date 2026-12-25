"""Fused CUDA kernels for 2-D grid_sample (bilinear and nearest)."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op, register_kernel

_BACKEND_GRID_SAMPLE = backend_op("grid_sample")
_BACKEND_AFFINE_GRID = backend_op("affine_grid")


_GRID_SAMPLE_CUDA_HEADER = r"""
#include <cmath>
#include <type/fp16_compute.h>

__device__ __forceinline__ float _jt_gs_floor(float x) { return ::floorf(x); }
__device__ __forceinline__ double _jt_gs_floor(double x) { return ::floor(x); }
__device__ __forceinline__ float _jt_gs_rint(float x) { return ::rintf(x); }
__device__ __forceinline__ double _jt_gs_rint(double x) { return ::rint(x); }
__device__ __forceinline__ float _jt_gs_fabs(float x) { return ::fabsf(x); }
__device__ __forceinline__ double _jt_gs_fabs(double x) { return ::fabs(x); }
__device__ __forceinline__ float _jt_gs_fmod(float a, float b) { return ::fmodf(a, b); }
__device__ __forceinline__ double _jt_gs_fmod(double a, double b) { return ::fmod(a, b); }

template <typename T>
__device__ __forceinline__ T _jt_gs_ldg(const T* p) { return *p; }
template <>
__device__ __forceinline__ float _jt_gs_ldg<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ double _jt_gs_ldg<double>(const double* p) { return __ldg(p); }

template <typename T, typename AccT>
__device__ __forceinline__ void _jt_gs_load_xy(const T* gp, int64_t pt, AccT& gx, AccT& gy) {
    gx = (AccT)gp[pt * 2];
    gy = (AccT)gp[pt * 2 + 1];
}
template <>
__device__ __forceinline__ void _jt_gs_load_xy<float, float>(const float* gp, int64_t pt, float& gx, float& gy) {
    float2 v = __ldg(reinterpret_cast<const float2*>(gp) + pt);
    gx = v.x;
    gy = v.y;
}

template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_unnormalize(AccT coord, int64_t size, int align_corners) {
    if (align_corners) {
        return ((coord + (AccT)1) * (AccT)0.5) * (AccT)(size - 1);
    }
    return ((coord + (AccT)1) * (AccT)size - (AccT)1) * (AccT)0.5;
}

template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_unnormalize_with_grad(
    AccT coord, int64_t size, int align_corners, AccT& grad_mult
) {
    if (align_corners) {
        grad_mult = (AccT)0.5 * (AccT)(size - 1);
        return ((coord + (AccT)1) * (AccT)0.5) * (AccT)(size - 1);
    }
    grad_mult = (AccT)0.5 * (AccT)size;
    return ((coord + (AccT)1) * (AccT)size - (AccT)1) * (AccT)0.5;
}

template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_clip(AccT x, int64_t size, AccT& grad_mult) {
    AccT hi = (AccT)(size - 1);
    if (x <= (AccT)0) { grad_mult = (AccT)0; return (AccT)0; }
    if (x >= hi) { grad_mult = (AccT)0; return hi; }
    grad_mult = (AccT)1;
    return x;
}

template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_reflect(
    AccT x, AccT twice_low, AccT twice_high, AccT& grad_mult
) {
    if (twice_low == twice_high) {
        grad_mult = (AccT)0;
        return (AccT)0;
    }
    AccT m = twice_low * (AccT)0.5;
    AccT span = (twice_high - twice_low) * (AccT)0.5;
    AccT diff = x - m;
    AccT sign = diff < (AccT)0 ? (AccT)(-1) : (AccT)1;
    AccT a = _jt_gs_fabs(diff);
    AccT extra = _jt_gs_fmod(a, span);
    int64_t flips = (int64_t)_jt_gs_floor(a / span);
    if ((flips & 1LL) == 0) {
        grad_mult = sign;
        return extra + m;
    }
    grad_mult = -sign;
    return span - extra + m;
}

// padding_mode: 0 = zeros, 1 = border, 2 = reflection
template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_compute_coord(
    AccT coord, int64_t size, int padding_mode, int align_corners
) {
    AccT c = _jt_gs_unnormalize(coord, size, align_corners);
    AccT dummy;
    if (padding_mode == 1) {
        c = _jt_gs_clip(c, size, dummy);
    } else if (padding_mode == 2) {
        if (align_corners) {
            c = _jt_gs_reflect(c, (AccT)0, (AccT)(2 * (size - 1)), dummy);
        } else {
            c = _jt_gs_reflect(c, (AccT)(-1), (AccT)(2 * size - 1), dummy);
        }
        c = _jt_gs_clip(c, size, dummy);
    }
    return c;
}

template <typename AccT>
__device__ __forceinline__ AccT _jt_gs_compute_coord_with_grad(
    AccT coord, int64_t size, int padding_mode, int align_corners, AccT& grad_mult
) {
    AccT gm_un = (AccT)1;
    AccT c = _jt_gs_unnormalize_with_grad(coord, size, align_corners, gm_un);
    AccT gm_pad = (AccT)1;
    if (padding_mode == 1) {
        c = _jt_gs_clip(c, size, gm_pad);
    } else if (padding_mode == 2) {
        AccT gm_ref = (AccT)1;
        AccT gm_clip = (AccT)1;
        if (align_corners) {
            c = _jt_gs_reflect(c, (AccT)0, (AccT)(2 * (size - 1)), gm_ref);
        } else {
            c = _jt_gs_reflect(c, (AccT)(-1), (AccT)(2 * size - 1), gm_ref);
        }
        c = _jt_gs_clip(c, size, gm_clip);
        gm_pad = gm_ref * gm_clip;
    }
    grad_mult = gm_un * gm_pad;
    return c;
}

// mode: 0 = bilinear, 1 = nearest
template <typename T, typename AccT>
__global__ void _jt_grid_sample_2d_fwd_k(
    const T* __restrict__ xp,
    const T* __restrict__ gp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oHW;
        const int64_t hw = idx - nc * oHW;
        const int64_t n = nc / C;

        const int64_t g_off = (n * oHW + hw) * 2;
        AccT ix = _jt_gs_compute_coord((AccT)gp[g_off], W, padding_mode, align_corners);
        AccT iy = _jt_gs_compute_coord((AccT)gp[g_off + 1], H, padding_mode, align_corners);

        const T* plane = xp + nc * HW;
        if (mode == 1) {
            int64_t ix_n = (int64_t)_jt_gs_rint(ix);
            int64_t iy_n = (int64_t)_jt_gs_rint(iy);
            if (ix_n >= 0 && ix_n < W && iy_n >= 0 && iy_n < H) {
                yp[idx] = plane[iy_n * W + ix_n];
            } else {
                yp[idx] = (T)0;
            }
        } else {
            int64_t ix_nw = (int64_t)_jt_gs_floor(ix);
            int64_t iy_nw = (int64_t)_jt_gs_floor(iy);
            int64_t ix_ne = ix_nw + 1;
            int64_t iy_sw = iy_nw + 1;

            AccT dx = ix - (AccT)ix_nw;
            AccT dy = iy - (AccT)iy_nw;
            AccT dnx = (AccT)ix_ne - ix;
            AccT dny = (AccT)iy_sw - iy;

            AccT val = (AccT)0;
            if (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W)
                val += (AccT)plane[iy_nw * W + ix_nw] * dnx * dny;
            if (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W)
                val += (AccT)plane[iy_sw * W + ix_nw] * dnx * dy;
            if (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W)
                val += (AccT)plane[iy_nw * W + ix_ne] * dx * dny;
            if (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W)
                val += (AccT)plane[iy_sw * W + ix_ne] * dx * dy;
            yp[idx] = (T)val;
        }
    }
}

template <typename T, typename AccT>
__global__ void _jt_grid_sample_2d_fwd_pts_k(
    const T* __restrict__ xp,
    const T* __restrict__ gp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners
) {
    // 1 thread per spatial point (n, oh, ow), looping over channels C so grid
    // loads, coordinate unnormalization, boundary padding, and bilinear weights
    // are computed once instead of C times.
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total_pts = N * oHW;
    for (int64_t pt = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         pt < total_pts;
         pt += (int64_t)gridDim.x * blockDim.x) {
        const int64_t n = pt / oHW;
        const int64_t hw = pt - n * oHW;
        const int64_t g_off = pt * 2;

        AccT ix = _jt_gs_compute_coord((AccT)gp[g_off], W, padding_mode, align_corners);
        AccT iy = _jt_gs_compute_coord((AccT)gp[g_off + 1], H, padding_mode, align_corners);

        const int64_t base_nc = n * C;
        if (mode == 1) {
            int64_t ix_n = (int64_t)_jt_gs_rint(ix);
            int64_t iy_n = (int64_t)_jt_gs_rint(iy);
            if (ix_n >= 0 && ix_n < W && iy_n >= 0 && iy_n < H) {
                const int64_t pix = iy_n * W + ix_n;
                for (int64_t c = 0; c < C; ++c) {
                    const int64_t nc = base_nc + c;
                    yp[nc * oHW + hw] = xp[nc * HW + pix];
                }
            } else {
                for (int64_t c = 0; c < C; ++c) {
                    yp[(base_nc + c) * oHW + hw] = (T)0;
                }
            }
        } else {
            int64_t ix_nw = (int64_t)_jt_gs_floor(ix);
            int64_t iy_nw = (int64_t)_jt_gs_floor(iy);
            int64_t ix_ne = ix_nw + 1;
            int64_t iy_sw = iy_nw + 1;

            AccT dx = ix - (AccT)ix_nw;
            AccT dy = iy - (AccT)iy_nw;
            AccT dnx = (AccT)ix_ne - ix;
            AccT dny = (AccT)iy_sw - iy;

            const bool nw_ok = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
            const bool sw_ok = (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W);
            const bool ne_ok = (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W);
            const bool se_ok = (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W);

            const AccT w_nw = dnx * dny;
            const AccT w_sw = dnx * dy;
            const AccT w_ne = dx * dny;
            const AccT w_se = dx * dy;

            const int64_t off_nw = iy_nw * W + ix_nw;
            const int64_t off_sw = iy_sw * W + ix_nw;
            const int64_t off_ne = iy_nw * W + ix_ne;
            const int64_t off_se = iy_sw * W + ix_ne;

            for (int64_t c = 0; c < C; ++c) {
                const int64_t nc = base_nc + c;
                const T* plane = xp + nc * HW;
                AccT val = (AccT)0;
                if (nw_ok) val += (AccT)plane[off_nw] * w_nw;
                if (sw_ok) val += (AccT)plane[off_sw] * w_sw;
                if (ne_ok) val += (AccT)plane[off_ne] * w_ne;
                if (se_ok) val += (AccT)plane[off_se] * w_se;
                yp[nc * oHW + hw] = (T)val;
            }
        }
    }
}

template <typename T, typename AccT>
__global__ void _jt_grid_sample_2d_fwd_fast_k(
    const T* __restrict__ xp,
    const T* __restrict__ gp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t c_chunk,
    int padding_mode, int align_corners
) {
    // 1 thread per spatial point (n, hw) along blockIdx.x, zero shared memory,
    // zero __syncthreads(), zero 64-bit div (blockIdx.z = n). blockIdx.y splits
    // channels only when spatial parallelism alone cannot fill the SMs.
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t c0 = (int64_t)blockIdx.y * c_chunk;
    if (c0 >= C) return;
    const int64_t c1 = (c0 + c_chunk < C) ? (c0 + c_chunk) : C;
    for (int64_t n = blockIdx.z; n < N; n += gridDim.z) {
        const int64_t base_nc = n * C + c0;
        const int64_t g_base = n * oHW;
        for (int64_t hw = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             hw < oHW;
             hw += (int64_t)gridDim.x * blockDim.x) {
            AccT gx, gy;
            _jt_gs_load_xy<T, AccT>(gp, g_base + hw, gx, gy);
            AccT ix = _jt_gs_compute_coord(gx, W, padding_mode, align_corners);
            AccT iy = _jt_gs_compute_coord(gy, H, padding_mode, align_corners);
            const int64_t ix_nw = (int64_t)_jt_gs_floor(ix);
            const int64_t iy_nw = (int64_t)_jt_gs_floor(iy);
            const int64_t ix_ne = ix_nw + 1;
            const int64_t iy_sw = iy_nw + 1;
            const AccT dx = ix - (AccT)ix_nw;
            const AccT dy = iy - (AccT)iy_nw;
            const AccT dnx = (AccT)ix_ne - ix;
            const AccT dny = (AccT)iy_sw - iy;
            const AccT w_nw = dnx * dny;
            const AccT w_sw = dnx * dy;
            const AccT w_ne = dx * dny;
            const AccT w_se = dx * dy;
            const T* plane = xp + base_nc * HW;
            T* outp = yp + base_nc * oHW + hw;
            const bool all_ok = (iy_nw >= 0 && iy_sw < H && ix_nw >= 0 && ix_ne < W);
            if (all_ok) {
                const int64_t o_nw = iy_nw * W + ix_nw;
                const int64_t o_sw = o_nw + W;
                const int64_t HW2 = HW * 2;
                const int64_t HW3 = HW * 3;
                const int64_t HW4 = HW * 4;
                const int64_t oHW2 = oHW * 2;
                const int64_t oHW3 = oHW * 3;
                const int64_t oHW4 = oHW * 4;
                int64_t c = c0;
                for (; c + 3 < c1; c += 4) {
                    const T* p0 = plane;
                    const T* p1 = plane + HW;
                    const T* p2 = plane + HW2;
                    const T* p3 = plane + HW3;
                    AccT v0 = (AccT)_jt_gs_ldg(p0 + o_nw) * w_nw
                            + (AccT)_jt_gs_ldg(p0 + o_sw) * w_sw
                            + (AccT)_jt_gs_ldg(p0 + o_nw + 1) * w_ne
                            + (AccT)_jt_gs_ldg(p0 + o_sw + 1) * w_se;
                    AccT v1 = (AccT)_jt_gs_ldg(p1 + o_nw) * w_nw
                            + (AccT)_jt_gs_ldg(p1 + o_sw) * w_sw
                            + (AccT)_jt_gs_ldg(p1 + o_nw + 1) * w_ne
                            + (AccT)_jt_gs_ldg(p1 + o_sw + 1) * w_se;
                    AccT v2 = (AccT)_jt_gs_ldg(p2 + o_nw) * w_nw
                            + (AccT)_jt_gs_ldg(p2 + o_sw) * w_sw
                            + (AccT)_jt_gs_ldg(p2 + o_nw + 1) * w_ne
                            + (AccT)_jt_gs_ldg(p2 + o_sw + 1) * w_se;
                    AccT v3 = (AccT)_jt_gs_ldg(p3 + o_nw) * w_nw
                            + (AccT)_jt_gs_ldg(p3 + o_sw) * w_sw
                            + (AccT)_jt_gs_ldg(p3 + o_nw + 1) * w_ne
                            + (AccT)_jt_gs_ldg(p3 + o_sw + 1) * w_se;
                    outp[0] = (T)v0;
                    outp[oHW] = (T)v1;
                    outp[oHW2] = (T)v2;
                    outp[oHW3] = (T)v3;
                    plane += HW4;
                    outp += oHW4;
                }
                for (; c < c1; ++c) {
                    AccT v = (AccT)_jt_gs_ldg(plane + o_nw) * w_nw
                           + (AccT)_jt_gs_ldg(plane + o_sw) * w_sw
                           + (AccT)_jt_gs_ldg(plane + o_nw + 1) * w_ne
                           + (AccT)_jt_gs_ldg(plane + o_sw + 1) * w_se;
                    *outp = (T)v;
                    plane += HW;
                    outp += oHW;
                }
            } else {
                const bool nw_ok = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
                const bool sw_ok = (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W);
                const bool ne_ok = (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W);
                const bool se_ok = (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W);
                const int64_t o_nw = iy_nw * W + ix_nw;
                const int64_t o_sw = iy_sw * W + ix_nw;
                const int64_t o_ne = iy_nw * W + ix_ne;
                const int64_t o_se = iy_sw * W + ix_ne;
                for (int64_t c = c0; c < c1; ++c) {
                    AccT v = (AccT)0;
                    if (nw_ok) v += (AccT)_jt_gs_ldg(plane + o_nw) * w_nw;
                    if (sw_ok) v += (AccT)_jt_gs_ldg(plane + o_sw) * w_sw;
                    if (ne_ok) v += (AccT)_jt_gs_ldg(plane + o_ne) * w_ne;
                    if (se_ok) v += (AccT)_jt_gs_ldg(plane + o_se) * w_se;
                    *outp = (T)v;
                    plane += HW;
                    outp += oHW;
                }
            }
        }
    }
}

template <typename T, typename AccT>
__global__ void _jt_grid_sample_2d_bwd_k(
    const T* __restrict__ xp,
    const T* __restrict__ gp,
    const T* __restrict__ dop,
    AccT* __restrict__ dxp,
    T* __restrict__ dgp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners
) {
    // 1 thread per (n, hw) with blockIdx.y = n (zero 64-bit div), loops across
    // channels C with hoisted offsets/weights/interior check so dgrid needs zero
    // atomics and dX accumulates cleanly via atomicAdd.
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
        const int64_t base_nc = n * C;
        const int64_t g_base = n * oHW;
        for (int64_t hw = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             hw < oHW;
             hw += (int64_t)gridDim.x * blockDim.x) {
            const int64_t pt = g_base + hw;
            const int64_t g_off = pt * 2;
            AccT gx, gy;
            _jt_gs_load_xy<T, AccT>(gp, pt, gx, gy);

            AccT gix_mult = (AccT)1, giy_mult = (AccT)1;
            AccT ix = _jt_gs_compute_coord_with_grad(gx, W, padding_mode, align_corners, gix_mult);
            AccT iy = _jt_gs_compute_coord_with_grad(gy, H, padding_mode, align_corners, giy_mult);

            if (mode == 1) {
                int64_t ix_n = (int64_t)_jt_gs_rint(ix);
                int64_t iy_n = (int64_t)_jt_gs_rint(iy);
                if (ix_n >= 0 && ix_n < W && iy_n >= 0 && iy_n < H) {
                    const int64_t pix = iy_n * W + ix_n;
                    const T* dop_p = dop + base_nc * oHW + hw;
                    AccT* dxplane = dxp + base_nc * HW + pix;
                    for (int64_t c = 0; c < C; ++c) {
                        atomicAdd(dxplane, (AccT)_jt_gs_ldg(dop_p));
                        dop_p += oHW;
                        dxplane += HW;
                    }
                }
                dgp[g_off] = (T)0;
                dgp[g_off + 1] = (T)0;
            } else {
                const int64_t ix_nw = (int64_t)_jt_gs_floor(ix);
                const int64_t iy_nw = (int64_t)_jt_gs_floor(iy);
                const int64_t ix_ne = ix_nw + 1;
                const int64_t iy_sw = iy_nw + 1;

                const AccT dx = ix - (AccT)ix_nw;
                const AccT dy = iy - (AccT)iy_nw;
                const AccT dnx = (AccT)ix_ne - ix;
                const AccT dny = (AccT)iy_sw - iy;
                const AccT w_nw = dnx * dny;
                const AccT w_sw = dnx * dy;
                const AccT w_ne = dx * dny;
                const AccT w_se = dx * dy;

                const T* xplane = xp + base_nc * HW;
                AccT* dxplane = dxp + base_nc * HW;
                const T* dop_p = dop + base_nc * oHW + hw;
                AccT gix = (AccT)0;
                AccT giy = (AccT)0;
                const bool all_ok = (iy_nw >= 0 && iy_sw < H && ix_nw >= 0 && ix_ne < W);
                if (all_ok) {
                    const int64_t o_nw = iy_nw * W + ix_nw;
                    const int64_t o_sw = o_nw + W;
                    for (int64_t c = 0; c < C; ++c) {
                        const AccT g_out = (AccT)_jt_gs_ldg(dop_p);
                        const AccT v_nw = (AccT)_jt_gs_ldg(xplane + o_nw);
                        const AccT v_sw = (AccT)_jt_gs_ldg(xplane + o_sw);
                        const AccT v_ne = (AccT)_jt_gs_ldg(xplane + o_nw + 1);
                        const AccT v_se = (AccT)_jt_gs_ldg(xplane + o_sw + 1);
                        atomicAdd(dxplane + o_nw, g_out * w_nw);
                        atomicAdd(dxplane + o_sw, g_out * w_sw);
                        atomicAdd(dxplane + o_nw + 1, g_out * w_ne);
                        atomicAdd(dxplane + o_sw + 1, g_out * w_se);
                        gix += ((v_ne - v_nw) * dny + (v_se - v_sw) * dy) * g_out;
                        giy += ((v_sw - v_nw) * dnx + (v_se - v_ne) * dx) * g_out;
                        xplane += HW;
                        dxplane += HW;
                        dop_p += oHW;
                    }
                } else {
                    const bool nw_ok = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
                    const bool sw_ok = (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W);
                    const bool ne_ok = (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W);
                    const bool se_ok = (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W);
                    const int64_t o_nw = iy_nw * W + ix_nw;
                    const int64_t o_sw = iy_sw * W + ix_nw;
                    const int64_t o_ne = iy_nw * W + ix_ne;
                    const int64_t o_se = iy_sw * W + ix_ne;
                    for (int64_t c = 0; c < C; ++c) {
                        const AccT g_out = (AccT)_jt_gs_ldg(dop_p);
                        if (nw_ok) {
                            const AccT v = (AccT)_jt_gs_ldg(xplane + o_nw);
                            atomicAdd(dxplane + o_nw, g_out * w_nw);
                            gix -= v * dny * g_out;
                            giy -= v * dnx * g_out;
                        }
                        if (sw_ok) {
                            const AccT v = (AccT)_jt_gs_ldg(xplane + o_sw);
                            atomicAdd(dxplane + o_sw, g_out * w_sw);
                            gix -= v * dy * g_out;
                            giy += v * dnx * g_out;
                        }
                        if (ne_ok) {
                            const AccT v = (AccT)_jt_gs_ldg(xplane + o_ne);
                            atomicAdd(dxplane + o_ne, g_out * w_ne);
                            gix += v * dny * g_out;
                            giy -= v * dx * g_out;
                        }
                        if (se_ok) {
                            const AccT v = (AccT)_jt_gs_ldg(xplane + o_se);
                            atomicAdd(dxplane + o_se, g_out * w_se);
                            gix += v * dy * g_out;
                            giy += v * dx * g_out;
                        }
                        xplane += HW;
                        dxplane += HW;
                        dop_p += oHW;
                    }
                }
                dgp[g_off] = (T)(gix * gix_mult);
                dgp[g_off + 1] = (T)(giy * giy_mult);
            }
        }
    }
}

template <typename T>
__global__ void _jt_grid_sample_2d_bwd_smem_k(
    const T* __restrict__ xp,
    const T* __restrict__ gp,
    const T* __restrict__ dop,
    float* __restrict__ dxp,
    T* __restrict__ dgp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int padding_mode, int align_corners
) {
    // Shared-memory dx accumulation for small/medium feature planes (H*W <= 4096)
    // sampled by many grid points (e.g. HexPlane/Triplane/K-Planes): collapses
    // up to 256x global atomicAdd contention per channel into fast block-local
    // shared-memory atomics + one non-zero global flush per block.
    extern __shared__ float s_dx[];
    const int tid = threadIdx.x;
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t tile_stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t num_tiles = (oHW + tile_stride - 1) / tile_stride;
    for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
        const int64_t base_nc = n * C;
        const int64_t g_base = n * oHW;
        for (int64_t tile = 0; tile < num_tiles; ++tile) {
            const int64_t hw = tile * tile_stride + (int64_t)blockIdx.x * blockDim.x + tid;
            const bool active = hw < oHW;
            float gix_mult = 1.0f, giy_mult = 1.0f;
            float dx = 0.0f, dy = 0.0f, dnx = 0.0f, dny = 0.0f;
            float w_nw = 0.0f, w_sw = 0.0f, w_ne = 0.0f, w_se = 0.0f;
            int o_nw = 0, o_sw = 0, o_ne = 0, o_se = 0;
            bool all_ok = false, nw_ok = false, sw_ok = false, ne_ok = false, se_ok = false;
            int64_t g_off = 0;
            if (active) {
                const int64_t pt = g_base + hw;
                g_off = pt * 2;
                float gx, gy;
                _jt_gs_load_xy<T, float>(gp, pt, gx, gy);
                float ix = _jt_gs_compute_coord_with_grad(gx, W, padding_mode, align_corners, gix_mult);
                float iy = _jt_gs_compute_coord_with_grad(gy, H, padding_mode, align_corners, giy_mult);
                const int64_t ix_nw = (int64_t)_jt_gs_floor(ix);
                const int64_t iy_nw = (int64_t)_jt_gs_floor(iy);
                const int64_t ix_ne = ix_nw + 1;
                const int64_t iy_sw = iy_nw + 1;
                dx = ix - (float)ix_nw;
                dy = iy - (float)iy_nw;
                dnx = (float)ix_ne - ix;
                dny = (float)iy_sw - iy;
                w_nw = dnx * dny;
                w_sw = dnx * dy;
                w_ne = dx * dny;
                w_se = dx * dy;
                all_ok = (iy_nw >= 0 && iy_sw < H && ix_nw >= 0 && ix_ne < W);
                if (all_ok) {
                    o_nw = (int)(iy_nw * W + ix_nw);
                    o_sw = o_nw + (int)W;
                } else {
                    nw_ok = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
                    sw_ok = (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W);
                    ne_ok = (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W);
                    se_ok = (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W);
                    o_nw = (int)(iy_nw * W + ix_nw);
                    o_sw = (int)(iy_sw * W + ix_nw);
                    o_ne = (int)(iy_nw * W + ix_ne);
                    o_se = (int)(iy_sw * W + ix_ne);
                }
            }
            float gix = 0.0f, giy = 0.0f;
            const T* xplane = xp + base_nc * HW;
            float* dxplane = dxp + base_nc * HW;
            const T* dop_p = dop + base_nc * oHW + hw;
            for (int64_t c = 0; c < C; ++c) {
                for (int i = tid; i < (int)HW; i += blockDim.x) s_dx[i] = 0.0f;
                __syncthreads();
                if (active) {
                    const float g_out = (float)_jt_gs_ldg(dop_p);
                    if (all_ok) {
                        const float v_nw = (float)_jt_gs_ldg(xplane + o_nw);
                        const float v_sw = (float)_jt_gs_ldg(xplane + o_sw);
                        const float v_ne = (float)_jt_gs_ldg(xplane + o_nw + 1);
                        const float v_se = (float)_jt_gs_ldg(xplane + o_sw + 1);
                        atomicAdd(s_dx + o_nw, g_out * w_nw);
                        atomicAdd(s_dx + o_sw, g_out * w_sw);
                        atomicAdd(s_dx + o_nw + 1, g_out * w_ne);
                        atomicAdd(s_dx + o_sw + 1, g_out * w_se);
                        gix += ((v_ne - v_nw) * dny + (v_se - v_sw) * dy) * g_out;
                        giy += ((v_sw - v_nw) * dnx + (v_se - v_ne) * dx) * g_out;
                    } else {
                        if (nw_ok) {
                            const float v = (float)_jt_gs_ldg(xplane + o_nw);
                            atomicAdd(s_dx + o_nw, g_out * w_nw);
                            gix -= v * dny * g_out;
                            giy -= v * dnx * g_out;
                        }
                        if (sw_ok) {
                            const float v = (float)_jt_gs_ldg(xplane + o_sw);
                            atomicAdd(s_dx + o_sw, g_out * w_sw);
                            gix -= v * dy * g_out;
                            giy += v * dnx * g_out;
                        }
                        if (ne_ok) {
                            const float v = (float)_jt_gs_ldg(xplane + o_ne);
                            atomicAdd(s_dx + o_ne, g_out * w_ne);
                            gix += v * dny * g_out;
                            giy -= v * dx * g_out;
                        }
                        if (se_ok) {
                            const float v = (float)_jt_gs_ldg(xplane + o_se);
                            atomicAdd(s_dx + o_se, g_out * w_se);
                            gix += v * dy * g_out;
                            giy += v * dx * g_out;
                        }
                    }
                }
                __syncthreads();
                for (int i = tid; i < (int)HW; i += blockDim.x) {
                    const float acc = s_dx[i];
                    if (acc != 0.0f) atomicAdd(dxplane + i, acc);
                }
                __syncthreads();
                xplane += HW;
                dxplane += HW;
                dop_p += oHW;
            }
            if (active) {
                dgp[g_off] = (T)(gix * gix_mult);
                dgp[g_off + 1] = (T)(giy * giy_mult);
            }
        }
    }
}
template <typename T, typename AccT>
__global__ void _jt_affine_grid_4d_fwd_k(
    const T* __restrict__ theta,
    T* __restrict__ out,
    int64_t N, int64_t H, int64_t W,
    int align_corners
) {
    const int64_t HW = H * W;
    const int64_t total = N * HW;
    const AccT sx = (W > 1) ? ((AccT)2 / (AccT)(W - 1)) : (AccT)0;
    const AccT sy = (H > 1) ? ((AccT)2 / (AccT)(H - 1)) : (AccT)0;
    const AccT fx = align_corners ? (AccT)1 : ((AccT)(W - 1) / (AccT)W);
    const AccT fy = align_corners ? (AccT)1 : ((AccT)(H - 1) / (AccT)H);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t n = idx / HW;
        const int64_t rem = idx - n * HW;
        const int64_t h = rem / W;
        const int64_t w = rem - h * W;

        const AccT x = (W > 1) ? (((AccT)w * sx - (AccT)1) * fx) : (AccT)0;
        const AccT y = (H > 1) ? (((AccT)h * sy - (AccT)1) * fy) : (AccT)0;

        const T* th = theta + n * 6;
        out[idx * 2]     = (T)((AccT)th[0] * x + (AccT)th[1] * y + (AccT)th[2]);
        out[idx * 2 + 1] = (T)((AccT)th[3] * x + (AccT)th[4] * y + (AccT)th[5]);
    }
}

template <typename T, typename AccT>
__global__ void _jt_affine_grid_4d_bwd_k(
    const T* __restrict__ dgrid,
    T* __restrict__ dtheta,
    int64_t N, int64_t H, int64_t W,
    int align_corners
) {
    // 1 block of 256 threads per batch element n: reduces 6 scalars per sample
    const int64_t HW = H * W;
    const AccT sx = (W > 1) ? ((AccT)2 / (AccT)(W - 1)) : (AccT)0;
    const AccT sy = (H > 1) ? ((AccT)2 / (AccT)(H - 1)) : (AccT)0;
    const AccT fx = align_corners ? (AccT)1 : ((AccT)(W - 1) / (AccT)W);
    const AccT fy = align_corners ? (AccT)1 : ((AccT)(H - 1) / (AccT)H);
    __shared__ AccT s[6][8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t n = blockIdx.x; n < N; n += gridDim.x) {
        AccT a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
        const T* dg = dgrid + n * HW * 2;
        for (int64_t rem = tid; rem < HW; rem += 256) {
            const int64_t h = rem / W;
            const int64_t w = rem - h * W;
            const AccT x = (W > 1) ? (((AccT)w * sx - (AccT)1) * fx) : (AccT)0;
            const AccT y = (H > 1) ? (((AccT)h * sy - (AccT)1) * fy) : (AccT)0;
            const AccT gx = (AccT)dg[rem * 2];
            const AccT gy = (AccT)dg[rem * 2 + 1];
            a0 += gx * x; a1 += gx * y; a2 += gx;
            a3 += gy * x; a4 += gy * y; a5 += gy;
        }
        AccT vals[6] = {a0, a1, a2, a3, a4, a5};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                vals[k] += __shfl_down_sync(0xffffffffu, vals[k], d);
            if (lane == 0) s[k][wid] = vals[k];
        }
        __syncthreads();
        if (wid == 0) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                AccT v = (lane < 8) ? s[k][lane] : (AccT)0;
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, d);
                if (lane == 0) dtheta[n * 6 + k] = (T)v;
            }
        }
        __syncthreads();
    }
}
"""


_MODE_MAP = {"bilinear": 0, "nearest": 1}
_PAD_MAP = {"zeros": 0, "border": 1, "reflection": 2}


def _grid_sample_2d_fwd_code(x, grid, mode_id, pad_id, align_corners):
    acc_t = "double" if _dtype_name(x.dtype) == "float64" else "float"
    n, c, _, _ = x.shape
    oh, ow = grid.shape[1], grid.shape[2]
    return jt.code(
        [n, c, oh, ow],
        x.dtype,
        [x, grid],
        cuda_header=_GRID_SAMPLE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[2];
        const int64_t oW = (int64_t)out0->shape[3];
        const int64_t oHW = oH * oW;
        const int64_t total_pts = N * oHW;
        const int64_t total = total_pts * C;
        if (total > 0) {{
            constexpr int threads = 256;
            const int mode_v = (int)data["mode"];
            const int pad_v = (int)data["pad"];
            const int align_v = (int)data["align"];
            if (mode_v == 0 && C >= 4 && oHW >= 32) {{
                const int64_t raw_gx = (oHW + threads - 1) / threads;
                const int64_t spatial_blocks = N * raw_gx;
                int64_t c_tiles = 1;
                if (spatial_blocks < 128 && C >= 16) {{
                    const int64_t want = (128 + spatial_blocks - 1) / spatial_blocks;
                    const int64_t max_t = (C + 7) >> 3;
                    c_tiles = want < max_t ? want : max_t;
                    if (c_tiles > 65535) c_tiles = 65535;
                }}
                const int64_t c_chunk = (C + c_tiles - 1) / c_tiles;
                const dim3 f_blocks(
                    (unsigned)(raw_gx > 65535 ? 65535 : raw_gx),
                    (unsigned)c_tiles,
                    (unsigned)(N > 65535 ? 65535 : N));
                _jt_grid_sample_2d_fwd_fast_k<in0_type, {acc_t}><<<f_blocks, threads>>>(
                    in0_p, in1_p, out0_p, N, C, H, W, oH, oW, c_chunk, pad_v, align_v
                );
            }} else if (C >= 4 && total_pts >= 1024) {{
                const int64_t raw_blocks = (total_pts + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_grid_sample_2d_fwd_pts_k<in0_type, {acc_t}><<<blocks, threads>>>(
                    in0_p, in1_p, out0_p, N, C, H, W, oH, oW, mode_v, pad_v, align_v
                );
            }} else {{
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_grid_sample_2d_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                    in0_p, in1_p, out0_p, N, C, H, W, oH, oW, mode_v, pad_v, align_v
                );
            }}
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "mode": float(mode_id),
            "pad": float(pad_id),
            "align": float(1 if align_corners else 0),
        },
    )


def _grid_sample_2d_bwd_code(x, grid, dout, mode_id, pad_id, align_corners):
    dname = _dtype_name(x.dtype)
    acc_t = "double" if dname == "float64" else "float"
    acc_dtype = "float64" if dname == "float64" else "float32"
    if acc_t == "float":
        dispatch_src = f"""
            if (mode_i == 0 && HW > 0 && HW <= 4096 && oHW >= HW * 2 && oHW >= 1024) {{
                const int64_t raw_gx = (oHW + threads - 1) / threads;
                const int64_t gx = raw_gx > 64 ? 64 : raw_gx;
                const dim3 smem_blocks((unsigned)gx, (unsigned)(N > 65535 ? 65535 : N));
                _jt_grid_sample_2d_bwd_smem_k<in0_type><<<smem_blocks, threads, (size_t)HW * sizeof(float)>>>(
                    in0_p, in1_p, in2_p, out0_p, out1_p, N, C, H, W, oH, oW, pad_i, align_i
                );
            }} else {{
                const int64_t raw_gx = (oHW + threads - 1) / threads;
                const dim3 b_blocks(
                    (unsigned)(raw_gx > 65535 ? 65535 : raw_gx),
                    (unsigned)(N > 65535 ? 65535 : N));
                _jt_grid_sample_2d_bwd_k<in0_type, {acc_t}><<<b_blocks, threads>>>(
                    in0_p, in1_p, in2_p, out0_p, out1_p, N, C, H, W, oH, oW,
                    mode_i, pad_i, align_i
                );
            }}"""
    else:
        dispatch_src = f"""
            const int64_t raw_gx = (oHW + threads - 1) / threads;
            const dim3 b_blocks(
                (unsigned)(raw_gx > 65535 ? 65535 : raw_gx),
                (unsigned)(N > 65535 ? 65535 : N));
            _jt_grid_sample_2d_bwd_k<in0_type, {acc_t}><<<b_blocks, threads>>>(
                in0_p, in1_p, in2_p, out0_p, out1_p, N, C, H, W, oH, oW,
                mode_i, pad_i, align_i
            );"""
    dx_acc, dgrid = jt.code(
        [list(x.shape), list(grid.shape)],
        [acc_dtype, grid.dtype],
        [x, grid, dout],
        cuda_header=_GRID_SAMPLE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)in1->shape[1];
        const int64_t oW = (int64_t)in1->shape[2];
        cudaMemsetAsync(out0_p, 0, out0->size);
        const int64_t oHW = oH * oW;
        const int64_t HW = H * W;
        if (N > 0 && oHW > 0 && C > 0) {{
            constexpr int threads = 256;
            const int mode_i = (int)data["mode"];
            const int pad_i = (int)data["pad"];
            const int align_i = (int)data["align"];
            {dispatch_src}
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "mode": float(mode_id),
            "pad": float(pad_id),
            "align": float(1 if align_corners else 0),
        },
    )
    dx = dx_acc.cast(x.dtype) if acc_dtype != dname else dx_acc
    return dx, dgrid


class _GridSample2dCuda(jt.Function):
    def __init__(self, mode_id, pad_id, align_corners):
        self.mode_id = mode_id
        self.pad_id = pad_id
        self.align_corners = align_corners

    def execute(self, x, grid):
        xc = x.contiguous()
        gc = grid.contiguous()
        self.saved = (xc, gc)
        return _grid_sample_2d_fwd_code(xc, gc, self.mode_id, self.pad_id, self.align_corners)

    def grad(self, dout):
        if dout is None:
            return None, None
        xc, gc = self.saved
        with device_scope_like(dout):
            return _grid_sample_2d_bwd_code(
                xc, gc, dout.contiguous(), self.mode_id, self.pad_id, self.align_corners
            )


def _supports_grid_sample_2d(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    if input.ndim != 4 or grid.ndim != 4 or grid.shape[-1] != 2:
        return False
    if input.dtype != grid.dtype or input.shape[0] != grid.shape[0]:
        return False
    if input.numel() == 0 or grid.numel() == 0:
        return False
    dname = _dtype_name(input.dtype)
    if dname not in ("float32", "float64", "float16", "bfloat16"):
        return False
    return mode in _MODE_MAP and padding_mode in _PAD_MAP


def _grid_sample_cuda(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    mode_id = _MODE_MAP[mode]
    pad_id = _PAD_MAP[padding_mode]
    dname = _dtype_name(input.dtype)
    with device_scope_like(input):
        if (jt.flags.no_grad and dname == "float32"
                and _supports_capture_bilinear(input, grid, mode, padding_mode, align_corners)):
            return _grid_sample_capture_bilinear(input, grid, mode, padding_mode, align_corners)
        res = _BACKEND_GRID_SAMPLE(input, grid, mode_id, pad_id, bool(align_corners))
        if res is not None:
            return res
        if jt.flags.no_grad:
            return _grid_sample_2d_fwd_code(
                input.contiguous(), grid.contiguous(), mode_id, pad_id, bool(align_corners)
            )
        return _GridSample2dCuda(mode_id, pad_id, bool(align_corners))(input, grid)


def _affine_grid_4d_fwd_code(theta, n, h, w, align_corners):
    acc_t = "double" if _dtype_name(theta.dtype) == "float64" else "float"
    return jt.code(
        [n, h, w, 2],
        theta.dtype,
        [theta],
        cuda_header=_GRID_SAMPLE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)out0->shape[0];
        const int64_t H = (int64_t)out0->shape[1];
        const int64_t W = (int64_t)out0->shape[2];
        const int64_t total = N * H * W;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_affine_grid_4d_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, H, W, (int)data["align"]);
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={"align": float(1 if align_corners else 0)},
    )


def _affine_grid_4d_bwd_code(dgrid, align_corners):
    acc_t = "double" if _dtype_name(dgrid.dtype) == "float64" else "float"
    n = int(dgrid.shape[0])
    return jt.code(
        [n, 2, 3],
        dgrid.dtype,
        [dgrid],
        cuda_header=_GRID_SAMPLE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t H = (int64_t)in0->shape[1];
        const int64_t W = (int64_t)in0->shape[2];
        if (N > 0 && H > 0 && W > 0) {{
            const int blocks = (int)(N > 65535 ? 65535 : N);
            _jt_affine_grid_4d_bwd_k<in0_type, {acc_t}><<<blocks, 256>>>(
                in0_p, out0_p, N, H, W, (int)data["align"]);
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={"align": float(1 if align_corners else 0)},
    )


class _AffineGrid4dCuda(jt.Function):
    def __init__(self, n, h, w, align_corners):
        self.n = n
        self.h = h
        self.w = w
        self.align_corners = align_corners

    def execute(self, theta):
        return _affine_grid_4d_fwd_code(theta.contiguous(), self.n, self.h, self.w, self.align_corners)

    def grad(self, dgrid):
        if dgrid is None:
            return None
        with device_scope_like(dgrid):
            return _affine_grid_4d_bwd_code(dgrid.contiguous(), self.align_corners)


def _affine_grid_4d_cuda(theta, N, C, H, W, align_corners):
    dname = _dtype_name(theta.dtype)
    if int(theta.shape[0]) == int(N):
        res = _BACKEND_AFFINE_GRID(theta, int(H), int(W), bool(align_corners))
        if res is not None:
            return res
    if dname not in ("float32", "float64"):
        return None
    with device_scope_like(theta):
        if jt.flags.no_grad:
            return _affine_grid_4d_fwd_code(theta.contiguous(), int(N), int(H), int(W), bool(align_corners))
        return _AffineGrid4dCuda(int(N), int(H), int(W), bool(align_corners))(theta)


register_kernel("nn.grid_sample", "cuda", _grid_sample_cuda, supports=_supports_grid_sample_2d)
register_kernel("nn.affine_grid_4d", "cuda", _affine_grid_4d_cuda)


from functools import lru_cache
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import dispatch_context
from jittor._core.dtypes import dtype_name

def _supports_capture_bilinear(input, grid, mode, padding_mode, align_corners):
    return (mode == "bilinear" and padding_mode == "zeros"
            and type(align_corners) is bool
            and input.ndim == grid.ndim == 4
            and input.shape[0] == grid.shape[0] and grid.shape[-1] == 2
            and 1 <= int(grid.shape[2]) <= 8
            and all(size > 0 for size in input.shape)
            and all(size > 0 for size in grid.shape)
            and not _output_requires_grad(input, grid))


_HEADER = r"""
__device__ static inline float zero_padded_pixel(
        const float* image, int64_t y, int64_t x, int64_t height, int64_t width) {
    return x >= 0 && x < width && y >= 0 && y < height
        ? image[y * width + x] : 0.0f;
}

template<bool align_corners>
__device__ static inline float grid_coordinate(float coord, int64_t size) {
    if (align_corners) return ((coord + 1.0f) / 2.0f) * float(size - 1);
    return ((coord + 1.0f) * float(size) - 1.0f) / 2.0f;
}

template<bool align_corners>
__device__ static inline float sample_bilinear(
        const float* image, const float* location, int64_t height, int64_t width) {
    const float x = grid_coordinate<align_corners>(location[0], width);
    const float y = grid_coordinate<align_corners>(location[1], height);
    float value = 0.0f;
    if (!isfinite(x) || !isfinite(y)) {
        value = NAN;
    } else if (x >= -1.0f && x < float(width) && y >= -1.0f && y < float(height)) {
        const int64_t left = int64_t(floorf(x)), top = int64_t(floorf(y));
        const int64_t right = left + 1, bottom = top + 1;
        const float dx = x - float(left), dy = y - float(top);
        const float dnx = float(right) - x, dny = float(bottom) - y;
        value = zero_padded_pixel(image, top, left, height, width) * dnx * dny
              + zero_padded_pixel(image, bottom, left, height, width) * dnx * dy
              + zero_padded_pixel(image, top, right, height, width) * dx * dny
              + zero_padded_pixel(image, bottom, right, height, width) * dx * dy;
    }
    return value;
}

template<bool align_corners>
__global__ static void bilinear_grid_sample(
        const float* input, const float* grid, float* output,
        int64_t channels, int64_t height, int64_t width, int64_t points,
        int64_t rows) {
    const int64_t first_point = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t point_stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const float* image = input + row * height * width;
        const float* locations = grid + (row / channels) * points * 2;
        for (int64_t point = first_point; point < points; point += point_stride) {
            const float value = sample_bilinear<align_corners>(
                image, locations + point * 2, height, width);
            output[row * points + point] = value;
        }
    }
}

template<bool align_corners>
__global__ static void bilinear_grid_sample_pts(
        const float* __restrict__ input, const float* __restrict__ grid,
        float* __restrict__ output,
        int64_t batches, int64_t channels, int64_t height, int64_t width,
        int64_t points, int64_t c_chunk) {
    const int64_t hw = height * width;
    const int64_t c0 = int64_t(blockIdx.y) * c_chunk;
    if (c0 >= channels) return;
    const int64_t c1 = (c0 + c_chunk < channels) ? (c0 + c_chunk) : channels;
    const float2* __restrict__ grid2 = reinterpret_cast<const float2*>(grid);
    for (int64_t n = blockIdx.z; n < batches; n += gridDim.z) {
        const int64_t base_nc = n * channels + c0;
        const int64_t g_base = n * points;
        for (int64_t point = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             point < points;
             point += int64_t(gridDim.x) * blockDim.x) {
            const float2 loc = __ldg(grid2 + g_base + point);
            const float x = grid_coordinate<align_corners>(loc.x, width);
            const float y = grid_coordinate<align_corners>(loc.y, height);
            float* outp = output + base_nc * points + point;
            if (!isfinite(x) || !isfinite(y)) {
                for (int64_t c = c0; c < c1; ++c) {
                    *outp = NAN;
                    outp += points;
                }
            } else if (x >= -1.0f && x < float(width) && y >= -1.0f && y < float(height)) {
                const int64_t left = int64_t(floorf(x)), top = int64_t(floorf(y));
                const int64_t right = left + 1, bottom = top + 1;
                const float dx = x - float(left), dy = y - float(top);
                const float dnx = float(right) - x, dny = float(bottom) - y;
                const float w_nw = dnx * dny, w_sw = dnx * dy, w_ne = dx * dny, w_se = dx * dy;
                const float* image = input + base_nc * hw;
                const bool all_ok = (top >= 0 && bottom < height && left >= 0 && right < width);
                if (all_ok) {
                    const int64_t o_nw = top * width + left;
                    const int64_t o_sw = o_nw + width;
                    const int64_t hw2 = hw * 2, hw3 = hw * 3, hw4 = hw * 4;
                    const int64_t p2 = points * 2, p3 = points * 3, p4 = points * 4;
                    int64_t c = c0;
                    for (; c + 3 < c1; c += 4) {
                        const float* i0 = image;
                        const float* i1 = image + hw;
                        const float* i2 = image + hw2;
                        const float* i3 = image + hw3;
                        outp[0]  = __ldg(i0 + o_nw) * w_nw + __ldg(i0 + o_sw) * w_sw
                                 + __ldg(i0 + o_nw + 1) * w_ne + __ldg(i0 + o_sw + 1) * w_se;
                        outp[points] = __ldg(i1 + o_nw) * w_nw + __ldg(i1 + o_sw) * w_sw
                                     + __ldg(i1 + o_nw + 1) * w_ne + __ldg(i1 + o_sw + 1) * w_se;
                        outp[p2] = __ldg(i2 + o_nw) * w_nw + __ldg(i2 + o_sw) * w_sw
                                 + __ldg(i2 + o_nw + 1) * w_ne + __ldg(i2 + o_sw + 1) * w_se;
                        outp[p3] = __ldg(i3 + o_nw) * w_nw + __ldg(i3 + o_sw) * w_sw
                                 + __ldg(i3 + o_nw + 1) * w_ne + __ldg(i3 + o_sw + 1) * w_se;
                        image += hw4;
                        outp += p4;
                    }
                    for (; c < c1; ++c) {
                        *outp = __ldg(image + o_nw) * w_nw + __ldg(image + o_sw) * w_sw
                              + __ldg(image + o_nw + 1) * w_ne + __ldg(image + o_sw + 1) * w_se;
                        image += hw;
                        outp += points;
                    }
                } else {
                    const bool nw_ok = (top >= 0 && top < height && left >= 0 && left < width);
                    const bool sw_ok = (bottom >= 0 && bottom < height && left >= 0 && left < width);
                    const bool ne_ok = (top >= 0 && top < height && right >= 0 && right < width);
                    const bool se_ok = (bottom >= 0 && bottom < height && right >= 0 && right < width);
                    const int64_t off_nw = top * width + left;
                    const int64_t off_sw = bottom * width + left;
                    const int64_t off_ne = top * width + right;
                    const int64_t off_se = bottom * width + right;
                    for (int64_t c = c0; c < c1; ++c) {
                        float val = 0.0f;
                        if (nw_ok) val += __ldg(image + off_nw) * w_nw;
                        if (sw_ok) val += __ldg(image + off_sw) * w_sw;
                        if (ne_ok) val += __ldg(image + off_ne) * w_ne;
                        if (se_ok) val += __ldg(image + off_se) * w_se;
                        *outp = val;
                        image += hw;
                        outp += points;
                    }
                }
            } else {
                for (int64_t c = c0; c < c1; ++c) {
                    *outp = 0.0f;
                    outp += points;
                }
            }
        }
    }
}
"""

_LAUNCH = r"""
    const int64_t points = int64_t(out0_shape2) * out0_shape3;
    if (in0_shape1 >= 4 && points >= 32) {
        const int threads = 256;
        const int64_t raw_gx = (points + threads - 1) / threads;
        const int64_t spatial_blocks = int64_t(out0_shape0) * raw_gx;
        int64_t c_tiles = 1;
        if (spatial_blocks < 128 && in0_shape1 >= 16) {
            const int64_t want = (128 + spatial_blocks - 1) / spatial_blocks;
            const int64_t max_t = (in0_shape1 + 7) >> 3;
            c_tiles = want < max_t ? want : max_t;
            if (c_tiles > 65535) c_tiles = 65535;
        }
        const int64_t c_chunk = (in0_shape1 + c_tiles - 1) / c_tiles;
        const dim3 f_blocks(
            (unsigned)(raw_gx > 65535 ? 65535 : raw_gx),
            (unsigned)c_tiles,
            (unsigned)(out0_shape0 > 65535 ? 65535 : out0_shape0));
        bilinear_grid_sample_pts<ALIGN_CORNERS><<<f_blocks, threads>>>(
            in0_p, in1_p, out0_p, out0_shape0, in0_shape1, in0_shape2, in0_shape3, points, c_chunk);
    } else {
        const int threads = 128;
        const int64_t rows = int64_t(out0_shape0) * out0_shape1;
        const dim3 blocks(std::min<int64_t>((points + threads - 1) / threads, 65535),
                          std::min<int64_t>(rows, 65535));
        bilinear_grid_sample<ALIGN_CORNERS><<<blocks, threads>>>(
            in0_p, in1_p, out0_p, in0_shape1, in0_shape2, in0_shape3, points, rows);
    }
    CHECK(0 == cudaGetLastError());
"""

_SOURCES = tuple(_LAUNCH.replace("ALIGN_CORNERS", align) for align in ("false", "true"))


def _grid_sample_capture_bilinear(input, grid, mode, padding_mode, align_corners):
    output_shape = (input.shape[0], input.shape[1], grid.shape[1], grid.shape[2])
    return jt.code(output_shape, input.dtype, [input.contiguous(), grid.contiguous()],
                   cuda_header=_HEADER, cuda_src=_SOURCES[bool(align_corners)], backend="cuda")

def _dense_input(value, op):
    """Skip dense, size-preserving copies and reshapes while the graph is pending."""
    for _ in range(8):
        if op(value):
            return value
        if value._producer_name() not in ("reshape", "clone") or not value._storage_is_contiguous():
            return None
        inputs = value._inputs()
        if (len(inputs) != 1 or not inputs[0]._storage_is_contiguous()
                or inputs[0].numel() != value.numel()):
            return None
        value = inputs[0]
    return None


def _stacked_samples(value, shape):
    from jittor.backends.cuda.kernels.misc.tensor_ops import _stack_sources

    batches, channels, queries, samples = shape
    # Shape metadata alone cannot identify CodeOp. Compare its launch
    # program before reading the inputs as a stack or as a bilinear sampler.
    stacked = _dense_input(value, lambda t: (
        t.ndim == 5 and tuple(t.shape[:3]) == (batches, channels, queries)
        and t.shape[-2] * t.shape[-1] == samples))
    if stacked is None:
        return None
    levels, points = stacked.shape[-2:]
    if not 2 <= levels <= 4 or not 1 <= points <= 8:
        return None
    stack_src, _ = _stack_sources(levels, None)
    same_code = jt.core._pending_cuda_code_is
    same_data = jt.core._pending_cuda_code_data_eq
    stack = _dense_input(stacked, lambda t: (
        (same_code(t, stack_src, "") and same_data(t, "suffix", int(points)))
        or (t._producer_name() == "fast_cat_n"
            and tuple(t.shape) == (batches, channels, queries, levels, points)
            and len(t._inputs()) == levels)
    ))
    if stack is None:
        return None
    inputs = []
    alignments = []
    for packed in stack._inputs():
        sampled = _dense_input(packed, lambda t: tuple(t.shape) == (batches, channels, queries, points))
        if sampled is None:
            return None
        sample = _dense_input(sampled, lambda t: any(same_code(t, src, _HEADER) for src in _SOURCES))
        if sample is None:
            return None
        operands = sample._inputs()
        if len(operands) != 2:
            return None
        image, grid = operands
        inputs.extend((image, grid))
        alignments.append(same_code(sample, _SOURCES[1], _HEADER))
    if len(alignments) != levels:
        return None
    return inputs, (points, tuple(alignments))


@lru_cache(maxsize=32)
def _reduction_source(points, alignments):
    arguments = []
    parameters = []
    terms = []
    for level, align in enumerate(alignments):
        src = 1 + 2 * level
        arguments.extend((f"in{src}_p", f"in{src + 1}_p",
                          f"in{src}_shape2", f"in{src}_shape3"))
        parameters.append(f"const float* image{level}, const float* grid{level}, "
                          f"int64_t height{level}, int64_t width{level}")
        terms.append(f"""
        const float* plane{level} = image{level} + row * height{level} * width{level};
        const float* sample{level} = grid{level} + (batch * queries + query) * {points * 2};
        #pragma unroll
        for (int p = 0; p < {points}; ++p) {{
            const float sampled = sample_bilinear<{str(align).lower()}>(
                plane{level}, sample{level} + p * 2, height{level}, width{level});
            sum += __fmul_rn(sampled, query_weights[{level * points} + p]);
        }}
        """)
    header = _HEADER + f"""
    __global__ static void reduce_bilinear_grids(
        const float* weights, float* out, int channels, int queries,
        int64_t rows, {', '.join(parameters)}) {{
        const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = int64_t(gridDim.x) * blockDim.x;
        for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {{
            const int64_t batch = row / channels;
            for (int64_t query = first; query < queries; query += stride) {{
                const float* query_weights = weights + (batch * queries + query) * {points * len(alignments)};
                float sum = 0.0f;
                {''.join(terms)}
                out[row * queries + query] = sum;
            }}
        }}
    }}
    """
    source = f"""
    const int threads = 128;
    const int64_t rows = int64_t(out0_shape0) * out0_shape1;
    const dim3 blocks(std::min<int64_t>((int64_t(out0_shape2) + threads - 1) / threads, 65535),
                      std::min<int64_t>(rows, 65535));
    reduce_bilinear_grids<<<blocks, threads>>>(in0_p, out0_p, out0_shape1, out0_shape2,
                                              rows, {', '.join(arguments)});
    CHECK(0 == cudaGetLastError());
    """
    return header, source


@lru_cache(maxsize=32)
def _tiled_reduction_source(points, alignments):
    arguments, parameters, setup, terms = [], [], [], []
    for level, align in enumerate(alignments):
        src = 1 + 2 * level
        arguments.extend((f"in{src}_p", f"in{src + 1}_p",
                          f"in{src}_shape2", f"in{src}_shape3"))
        parameters.append(f"const float* image{level}, const float* grid{level}, "
                          f"int height{level}, int width{level}")
        setup.append(f"""
        for (int p = threadIdx.y; p < {points}; p += blockDim.y) {{
            const float* location = grid{level} + (item * {points} + p) * 2;
            taps[{level * points} + p][lane] = make_tap<{str(align).lower()}>(
                location, height{level}, width{level});
        }}
        """)
        terms.append(f"""
        const float* plane{level} = image{level} + row * height{level} * width{level};
        #pragma unroll
        for (int p = 0; p < {points}; ++p) {{
            float value = apply_tap(plane{level}, taps[{level * points} + p][lane]);
            sum += __fmul_rn(value, query_weights[{level * points} + p]);
        }}
        """)
    header = _HEADER + r"""
    struct BilinearTap {
        int nw, sw, ne, se;
        float dx, dy, dnx, dny;
    };

    __device__ static inline int pixel_offset(int y, int x, int height, int width) {
        return x >= 0 && x < width && y >= 0 && y < height ? y * width + x : -1;
    }

    template<bool align_corners>
    __device__ static inline BilinearTap make_tap(const float* grid, int height, int width) {
        float x = grid_coordinate<align_corners>(grid[0], width);
        float y = grid_coordinate<align_corners>(grid[1], height);
        if (!isfinite(x) || !isfinite(y)) return {-2, -1, -1, -1, 0, 0, 0, 0};
        if (x < -1.0f || x >= float(width) || y < -1.0f || y >= float(height))
            return {-1, -1, -1, -1, 0, 0, 0, 0};
        int left = int(floorf(x)), top = int(floorf(y));
        int right = left + 1, bottom = top + 1;
        return {pixel_offset(top, left, height, width), pixel_offset(bottom, left, height, width),
                pixel_offset(top, right, height, width), pixel_offset(bottom, right, height, width),
                x - float(left), y - float(top), float(right) - x, float(bottom) - y};
    }

    __device__ static inline float apply_tap(const float* plane, const BilinearTap& tap) {
        if (tap.nw == -2) return NAN;
        float nw = tap.nw < 0 ? 0.0f : plane[tap.nw];
        float sw = tap.sw < 0 ? 0.0f : plane[tap.sw];
        float ne = tap.ne < 0 ? 0.0f : plane[tap.ne];
        float se = tap.se < 0 ? 0.0f : plane[tap.se];
        return nw * tap.dnx * tap.dny + sw * tap.dnx * tap.dy
             + ne * tap.dx * tap.dny + se * tap.dx * tap.dy;
    }
    """ + f"""
    __global__ static void reduce_bilinear_grids_tiled(
        const float* weights, float* out, int channels, int queries, {', '.join(parameters)}) {{
        // A warp writes one output channel over 32 queries. Four such warps
        // share their grid coordinates and neighbor indices.
        __shared__ BilinearTap taps[{points * len(alignments)}][32];
        int lane = threadIdx.x;
        int query = blockIdx.x * 32 + lane;
        int channel = blockIdx.y * blockDim.y + threadIdx.y;
        int64_t item = int64_t(blockIdx.z) * queries + query;
        if (query < queries) {{
            {''.join(setup)}
        }}
        __syncthreads();
        if (query >= queries || channel >= channels) return;
        int64_t row = int64_t(blockIdx.z) * channels + channel;
        const float* query_weights = weights + item * {points * len(alignments)};
        float sum = 0.0f;
        {''.join(terms)}
        out[row * queries + query] = sum;
    }}
    """
    source = f"""
    const dim3 threads(32, 4);
    const dim3 blocks((int64_t(out0_shape2) + threads.x - 1) / threads.x,
                      (out0_shape1 + threads.y - 1) / threads.y, out0_shape0);
    reduce_bilinear_grids_tiled<<<blocks, threads>>>(in0_p, out0_p, out0_shape1, out0_shape2,
                                                    {', '.join(arguments)});
    CHECK(0 == cudaGetLastError());
    """
    return header, source


def try_reduce_sampled_grids(product):
    """Weighted last-axis sum over stacked bilinear grids with shared channel weights."""
    if (product.ndim != 4 or not jt.flags.no_grad or jt.flags.amp_reg
            or not jt.flags.use_cuda or not 2 <= product.shape[-1] <= 32
            or product.numel() < 4096 or product._producer_op() != "binary.multiply"
            or dtype_name(product.dtype) != "float32"):
        return None
    if dispatch_context(product).backend != "cuda":
        return None
    pair = product._inputs()
    if len(pair) != 2:
        return None
    shape = tuple(product.shape)
    for sampled, weights in (pair, pair[::-1]):
        if (tuple(weights.shape) != shape or weights._storage_strides()[1] != 0
                or weights.dtype != product.dtype):
            continue
        result = _stacked_samples(sampled, shape)
        if result is not None:
            inputs, geometry = result
            batches, channels, queries, _samples = shape
            tiled = (batches <= 65535 and 16 <= channels <= 4 * 65535
                     and 128 <= queries < 1 << 31
                     and all(int(t.shape[-2]) * int(t.shape[-1]) < 1 << 31 for t in inputs[::2]))
            generate = _tiled_reduction_source if tiled else _reduction_source
            header, source = generate(*geometry)
            return jt.code(shape[:-1], product.dtype, [weights[:, 0], *inputs],
                           cuda_header=header, cuda_src=source, backend="cuda")
    return None
