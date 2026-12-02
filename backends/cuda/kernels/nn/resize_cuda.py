"""Fused CUDA kernel for 2-D bilinear resize / interpolate."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import register_kernel


_RESIZE_CUDA_HEADER = r"""
#include <cmath>
#include <type/fp16_compute.h>

__device__ __forceinline__ float _jt_rs_floor(float x) { return ::floorf(x); }
__device__ __forceinline__ double _jt_rs_floor(double x) { return ::floor(x); }

template <typename AccT>
__device__ __forceinline__ AccT _jt_rs_coord(
    int64_t idx, int64_t in_size, int64_t out_size, int align_corners, int tf_mode
) {
    AccT c;
    if (align_corners) {
        int64_t denom = out_size > 1 ? (out_size - 1) : 1;
        c = ((AccT)idx * (AccT)(in_size - 1)) / (AccT)denom;
    } else if (tf_mode) {
        c = ((AccT)idx * (AccT)in_size) / (AccT)out_size;
        if (out_size > in_size) {
            if (c < (AccT)0) c = (AccT)0;
            if (c > (AccT)(in_size - 1)) c = (AccT)(in_size - 1);
        }
    } else {
        c = (((AccT)idx + (AccT)0.5) * (AccT)in_size) / (AccT)out_size - (AccT)0.5;
        if (out_size > in_size) {
            if (c < (AccT)0) c = (AccT)0;
            if (c > (AccT)(in_size - 1)) c = (AccT)(in_size - 1);
        }
    }
    return c;
}

template <typename T, typename AccT>
__global__ void _jt_resize_bilinear_fwd_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int align_corners, int tf_mode
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oHW;
        const int64_t rem = idx - nc * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
        AccT y = _jt_rs_coord<AccT>(ow, W, oW, align_corners, tf_mode);

        int64_t fx = (int64_t)_jt_rs_floor(x);
        int64_t fy = (int64_t)_jt_rs_floor(y);
        int64_t cx = fx + 1;
        int64_t cy = fy + 1;
        AccT dx = x - (AccT)fx;
        AccT dy = y - (AccT)fy;
        AccT dnx = (AccT)1 - dx;
        AccT dny = (AccT)1 - dy;

        if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
        if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;

        const T* plane = xp + nc * HW;
        AccT a = (AccT)plane[fx * W + fy];
        AccT b = (AccT)plane[cx * W + fy];
        AccT c = (AccT)plane[fx * W + cy];
        AccT d = (AccT)plane[cx * W + cy];
        AccT ab = dx * b + dnx * a;
        AccT cd = dx * d + dnx * c;
        yp[idx] = (T)(ab * dny + cd * dy);
    }
}

template <typename T, typename VecT, typename AccT, int VEC>
__global__ void _jt_resize_bilinear_nchw_vec_k(
    const T* __restrict__ xp,
    VecT* __restrict__ yp,
    int H, int W,
    int oH, int oW, int oWvec,
    int align_corners, int tf_mode
) {
    const int owv = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int oh = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    const int64_t nc = (int64_t)blockIdx.z;
    if (owv >= oWvec || oh >= oH) return;

    const AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
    int fx = (int)_jt_rs_floor(x);
    int cx = fx + 1;
    const AccT dx = x - (AccT)fx;
    const AccT dnx = (AccT)1 - dx;
    if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
    if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;

    const T* plane = xp + nc * (int64_t)H * (int64_t)W;
    const T* r0 = plane + (int64_t)fx * (int64_t)W;
    const T* r1 = plane + (int64_t)cx * (int64_t)W;

    AccT scale_w, offset_w;
    if (align_corners) {
        scale_w = (oW > 1) ? ((AccT)(W - 1) / (AccT)(oW - 1)) : (AccT)0;
        offset_w = (AccT)0;
    } else if (tf_mode) {
        scale_w = (AccT)W / (AccT)oW;
        offset_w = (AccT)0;
    } else {
        scale_w = (AccT)W / (AccT)oW;
        offset_w = (AccT)0.5 * scale_w - (AccT)0.5;
    }
    const bool clamp_w = (!align_corners) && (oW > W);
    const AccT max_w = (AccT)(W - 1);

    VecT vout;
    T* po = reinterpret_cast<T*>(&vout);
    const int ow0 = owv * VEC;
    int prev_fy = -2, prev_cy = -2;
    AccT ab = (AccT)0, cd = (AccT)0;
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        AccT y;
        if (sizeof(T) == 2) {
            y = (AccT)(ow0 + k) * scale_w + offset_w;
            if (clamp_w) {
                if (y < (AccT)0) y = (AccT)0;
                if (y > max_w) y = max_w;
            }
        } else {
            y = _jt_rs_coord<AccT>(ow0 + k, W, oW, align_corners, tf_mode);
        }
        int fy = (int)_jt_rs_floor(y);
        const AccT dy = y - (AccT)fy;
        const AccT dny = (AccT)1 - dy;
        int cy = fy + 1;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;
        if (fy != prev_fy || cy != prev_cy) {
            if (fy == prev_cy) {
                ab = cd;
                if (cy != prev_cy) {
                    AccT c = (AccT)__ldg(&r0[cy]);
                    AccT d = (AccT)__ldg(&r1[cy]);
                    cd = dx * d + dnx * c;
                }
            } else {
                AccT a = (AccT)__ldg(&r0[fy]);
                AccT b = (AccT)__ldg(&r1[fy]);
                ab = dx * b + dnx * a;
                if (cy == fy) {
                    cd = ab;
                } else {
                    AccT c = (AccT)__ldg(&r0[cy]);
                    AccT d = (AccT)__ldg(&r1[cy]);
                    cd = dx * d + dnx * c;
                }
            }
            prev_fy = fy;
            prev_cy = cy;
        }
        po[k] = (T)(ab * dny + cd * dy);
    }
    yp[(nc * (int64_t)oH + (int64_t)oh) * (int64_t)oWvec + (int64_t)owv] = vout;
}

template <typename T, typename VecT, typename AccT, int VEC>
__global__ void _jt_resize_bilinear_nhwc_3d_k(
    const VecT* __restrict__ xp,
    VecT* __restrict__ yp,
    int64_t H, int64_t W,
    int64_t oH, int64_t oW, int64_t Cvec,
    int align_corners, int tf_mode
) {
    const int64_t oh = (int64_t)blockIdx.y;
    const int64_t n = (int64_t)blockIdx.z;
    const int64_t row_vecs = oW * Cvec;
    const int64_t in_row_stride = W * Cvec;
    const int64_t in_batch_offset = n * H * in_row_stride;
    const int64_t out_row_offset = (n * oH + oh) * row_vecs;

    AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
    int64_t fx = (int64_t)_jt_rs_floor(x);
    int64_t cx = fx + 1;
    AccT dx = x - (AccT)fx;
    AccT dnx = (AccT)1 - dx;
    if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
    if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;

    const VecT* r0 = xp + in_batch_offset + fx * in_row_stride;
    const VecT* r1 = xp + in_batch_offset + cx * in_row_stride;
    VecT* yrow = yp + out_row_offset;

    const bool use_u32 = (row_vecs <= 0x7fffffffLL);
    const uint32_t u_cvec = (uint32_t)Cvec;
    AccT scale_w, offset_w;
    if (align_corners) {
        scale_w = (oW > 1) ? ((AccT)(W - 1) / (AccT)(oW - 1)) : (AccT)0;
        offset_w = (AccT)0;
    } else if (tf_mode) {
        scale_w = (AccT)W / (AccT)oW;
        offset_w = (AccT)0;
    } else {
        scale_w = (AccT)W / (AccT)oW;
        offset_w = (AccT)0.5 * scale_w - (AccT)0.5;
    }
    const bool clamp_w = (!align_corners) && (oW > W);
    const AccT max_w = (AccT)(W - 1);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < row_vecs;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t ow, cv;
        if (use_u32) {
            uint32_t u = (uint32_t)idx;
            uint32_t u_ow = u / u_cvec;
            ow = (int64_t)u_ow;
            cv = (int64_t)(u - u_ow * u_cvec);
        } else {
            ow = idx / Cvec;
            cv = idx - ow * Cvec;
        }

        AccT y;
        if (sizeof(T) == 2) {
            y = (AccT)ow * scale_w + offset_w;
            if (clamp_w) {
                if (y < (AccT)0) y = (AccT)0;
                if (y > max_w) y = max_w;
            }
        } else {
            y = _jt_rs_coord<AccT>(ow, W, oW, align_corners, tf_mode);
        }
        int64_t fy = (int64_t)_jt_rs_floor(y);
        int64_t cy = fy + 1;
        AccT dy = y - (AccT)fy;
        AccT dny = (AccT)1 - dy;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;

        const int64_t fy_off = fy * Cvec + cv;
        const int64_t cy_off = cy * Cvec + cv;
        const VecT va = __ldg(&r0[fy_off]);
        const VecT vb = __ldg(&r1[fy_off]);
        const VecT vc = __ldg(&r0[cy_off]);
        const VecT vd = __ldg(&r1[cy_off]);

        const T* pa = reinterpret_cast<const T*>(&va);
        const T* pb = reinterpret_cast<const T*>(&vb);
        const T* pc = reinterpret_cast<const T*>(&vc);
        const T* pd = reinterpret_cast<const T*>(&vd);

        VecT vout;
        T* po = reinterpret_cast<T*>(&vout);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            AccT a = (AccT)pa[k];
            AccT b = (AccT)pb[k];
            AccT c = (AccT)pc[k];
            AccT d = (AccT)pd[k];
            AccT ab = dx * b + dnx * a;
            AccT cd = dx * d + dnx * c;
            po[k] = (T)(ab * dny + cd * dy);
        }
        yrow[idx] = vout;
    }
}

template <typename T, typename AccT>
__global__ void _jt_resize_bilinear_nhwc_warp4_k(
    const uint32_t* __restrict__ xp,
    uint32_t* __restrict__ yp,
    int64_t H, int64_t W,
    int64_t oH, int64_t oW, int64_t C2,
    int align_corners, int tf_mode
) {
    const int64_t oh = (int64_t)blockIdx.y;
    const int64_t n = (int64_t)blockIdx.z;
    const int64_t ow0 = (int64_t)blockIdx.x * 4;
    const int tid = (int)threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int64_t ow = ow0 + w;

    const int64_t in_row_stride = W * C2;
    const int64_t in_batch_offset = n * H * in_row_stride;
    const int64_t out_row_offset = (n * oH + oh) * oW * C2;

    AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
    int64_t fx = (int64_t)_jt_rs_floor(x);
    int64_t cx = fx + 1;
    AccT dx = x - (AccT)fx;
    AccT dnx = (AccT)1 - dx;
    if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
    if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;

    const uint32_t* r0 = xp + in_batch_offset + fx * in_row_stride;
    const uint32_t* r1 = xp + in_batch_offset + cx * in_row_stride;
    uint32_t* yrow = yp + out_row_offset;

    __shared__ uint32_t smem[4 * 256];
    const bool use_smem = (ow0 + 4 <= oW) && (C2 <= 256)
        && ((((size_t)(yrow + ow0 * C2)) & 15u) == 0);

    if (ow < oW) {
        AccT y = _jt_rs_coord<AccT>(ow, W, oW, align_corners, tf_mode);
        int64_t fy = (int64_t)_jt_rs_floor(y);
        int64_t cy = fy + 1;
        AccT dy = y - (AccT)fy;
        AccT dny = (AccT)1 - dy;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;

        const uint32_t* a_ptr = r0 + fy * C2;
        const uint32_t* b_ptr = r1 + fy * C2;
        const uint32_t* c_ptr = r0 + cy * C2;
        const uint32_t* d_ptr = r1 + cy * C2;
        uint32_t* dst = use_smem ? (smem + w * C2) : (yrow + ow * C2);

        for (int64_t i = lane; i < C2; i += 32) {
            const uint32_t va = __ldg(&a_ptr[i]);
            const uint32_t vb = __ldg(&b_ptr[i]);
            const uint32_t vc = __ldg(&c_ptr[i]);
            const uint32_t vd = __ldg(&d_ptr[i]);
            const T* pa = reinterpret_cast<const T*>(&va);
            const T* pb = reinterpret_cast<const T*>(&vb);
            const T* pc = reinterpret_cast<const T*>(&vc);
            const T* pd = reinterpret_cast<const T*>(&vd);
            uint32_t vout;
            T* po = reinterpret_cast<T*>(&vout);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                AccT a = (AccT)pa[k];
                AccT b = (AccT)pb[k];
                AccT c = (AccT)pc[k];
                AccT d = (AccT)pd[k];
                AccT ab = dx * b + dnx * a;
                AccT cd = dx * d + dnx * c;
                po[k] = (T)(ab * dny + cd * dy);
            }
            dst[i] = vout;
        }
    }

    if (use_smem) {
        __syncthreads();
        uint4* out_u4 = reinterpret_cast<uint4*>(yrow + ow0 * C2);
        const uint4* smem_u4 = reinterpret_cast<const uint4*>(smem);
        for (int64_t i = tid; i < C2; i += 128) {
            out_u4[i] = smem_u4[i];
        }
    }
}

template <typename T, typename VecT, typename AccT, int VEC>
__global__ void _jt_resize_bilinear_nhwc_vec_k(
    const VecT* __restrict__ xp,
    VecT* __restrict__ yp,
    int64_t N, int64_t H, int64_t W,
    int64_t oH, int64_t oW, int64_t Cvec,
    int align_corners, int tf_mode
) {
    const int64_t total = N * oH * oW * Cvec;
    const int64_t in_row_stride = W * Cvec;
    const int64_t in_batch_stride = H * in_row_stride;
    const bool use_u32 = (total <= 0x7fffffffLL);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t n, oh, ow, cv;
        if (use_u32) {
            uint32_t u = (uint32_t)idx;
            uint32_t u_cvec = (uint32_t)Cvec;
            uint32_t u_ow = (uint32_t)oW;
            uint32_t u_oh = (uint32_t)oH;
            uint32_t pix = u / u_cvec;
            cv = (int64_t)(u - pix * u_cvec);
            uint32_t row = pix / u_ow;
            ow = (int64_t)(pix - row * u_ow);
            uint32_t un = row / u_oh;
            n = (int64_t)un;
            oh = (int64_t)(row - un * u_oh);
        } else {
            int64_t pix = idx / Cvec;
            cv = idx - pix * Cvec;
            int64_t row = pix / oW;
            ow = pix - row * oW;
            n = row / oH;
            oh = row - n * oH;
        }

        AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
        AccT y = _jt_rs_coord<AccT>(ow, W, oW, align_corners, tf_mode);

        int64_t fx = (int64_t)_jt_rs_floor(x);
        int64_t fy = (int64_t)_jt_rs_floor(y);
        int64_t cx = fx + 1;
        int64_t cy = fy + 1;
        AccT dx = x - (AccT)fx;
        AccT dy = y - (AccT)fy;
        AccT dnx = (AccT)1 - dx;
        AccT dny = (AccT)1 - dy;

        if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
        if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;

        const VecT* base = xp + n * in_batch_stride + cv;
        const VecT* r0 = base + fx * in_row_stride;
        const VecT* r1 = base + cx * in_row_stride;
        const VecT va = r0[fy * Cvec];
        const VecT vb = r1[fy * Cvec];
        const VecT vc = r0[cy * Cvec];
        const VecT vd = r1[cy * Cvec];

        const T* pa = reinterpret_cast<const T*>(&va);
        const T* pb = reinterpret_cast<const T*>(&vb);
        const T* pc = reinterpret_cast<const T*>(&vc);
        const T* pd = reinterpret_cast<const T*>(&vd);

        VecT vout;
        T* po = reinterpret_cast<T*>(&vout);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            AccT a = (AccT)pa[k];
            AccT b = (AccT)pb[k];
            AccT c = (AccT)pc[k];
            AccT d = (AccT)pd[k];
            AccT ab = dx * b + dnx * a;
            AccT cd = dx * d + dnx * c;
            po[k] = (T)(ab * dny + cd * dy);
        }
        yp[idx] = vout;
    }
}

template <typename T, typename AccT>
__global__ void _jt_resize_bilinear_bwd_k(
    const T* __restrict__ dop,
    AccT* __restrict__ dxp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int align_corners, int tf_mode
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oHW;
        const int64_t rem = idx - nc * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        AccT x = _jt_rs_coord<AccT>(oh, H, oH, align_corners, tf_mode);
        AccT y = _jt_rs_coord<AccT>(ow, W, oW, align_corners, tf_mode);

        int64_t fx = (int64_t)_jt_rs_floor(x);
        int64_t fy = (int64_t)_jt_rs_floor(y);
        int64_t cx = fx + 1;
        int64_t cy = fy + 1;
        AccT dx = x - (AccT)fx;
        AccT dy = y - (AccT)fy;
        AccT dnx = (AccT)1 - dx;
        AccT dny = (AccT)1 - dy;

        if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
        if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;

        AccT g = (AccT)dop[idx];
        AccT* dxplane = dxp + nc * HW;
        atomicAdd(&dxplane[fx * W + fy], g * dnx * dny);
        atomicAdd(&dxplane[cx * W + fy], g * dx * dny);
        atomicAdd(&dxplane[fx * W + cy], g * dnx * dy);
        atomicAdd(&dxplane[cx * W + cy], g * dx * dy);
    }
}

template <typename VecT>
__global__ void _jt_nearest2x_nhwc_vec_k(
    const VecT* __restrict__ xp,
    VecT* __restrict__ yp,
    int64_t N, int64_t H, int64_t W, int64_t Cvec
) {
    const int64_t row_vecs = W * Cvec;
    const int64_t out_row_vecs = 2 * row_vecs;
    const int64_t total = N * H * row_vecs;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nh = idx / row_vecs;
        const int64_t rem = idx - nh * row_vecs;
        const int64_t w = rem / Cvec;
        const int64_t cv = rem - w * Cvec;
        const VecT v = xp[idx];
        const int64_t out_row0 = (nh * 2) * out_row_vecs + (w * 2) * Cvec + cv;
        const int64_t out_row1 = out_row0 + out_row_vecs;
        yp[out_row0] = v;
        yp[out_row0 + Cvec] = v;
        yp[out_row1] = v;
        yp[out_row1 + Cvec] = v;
    }
}

template <typename T>
__global__ void _jt_nearest2x_nchw_fwd_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t total = NC * H * W;
    const int64_t oW = W * 2;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nch = idx / W;
        const int64_t w = idx - nch * W;
        const T v = xp[idx];
        const int64_t base0 = (nch * 2) * oW + w * 2;
        const int64_t base1 = base0 + oW;
        yp[base0] = v;
        yp[base0 + 1] = v;
        yp[base1] = v;
        yp[base1 + 1] = v;
    }
}

__global__ void _jt_nearest2x_nchw_fwd_f32x4_k(
    const float4* __restrict__ xp,
    float4* __restrict__ yp,
    int64_t NC, int64_t H, int64_t W4
) {
    const int64_t total = NC * H * W4;
    const int64_t oW4 = W4 * 2;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nch = idx / W4;
        const int64_t w4 = idx - nch * W4;
        const float4 v = xp[idx];
        const float4 lo = make_float4(v.x, v.x, v.y, v.y);
        const float4 hi = make_float4(v.z, v.z, v.w, v.w);
        const int64_t base0 = (nch * 2) * oW4 + w4 * 2;
        const int64_t base1 = base0 + oW4;
        yp[base0] = lo;
        yp[base0 + 1] = hi;
        yp[base1] = lo;
        yp[base1 + 1] = hi;
    }
}

template <typename T>
__global__ void _jt_nearest2x_nchw_bwd_k(
    const T* __restrict__ dop,
    T* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W
) {
    const int64_t total = NC * H * W;
    const int64_t oW = W * 2;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nch = idx / W;
        const int64_t w = idx - nch * W;
        const int64_t base0 = (nch * 2) * oW + w * 2;
        const int64_t base1 = base0 + oW;
        float s = (float)dop[base0] + (float)dop[base0 + 1]
                + (float)dop[base1] + (float)dop[base1 + 1];
        dxp[idx] = (T)s;
    }
}

__global__ void _jt_nearest2x_nchw_bwd_f32x4_k(
    const float4* __restrict__ dop,
    float4* __restrict__ dxp,
    int64_t NC, int64_t H, int64_t W4
) {
    const int64_t total = NC * H * W4;
    const int64_t oW4 = W4 * 2;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nch = idx / W4;
        const int64_t w4 = idx - nch * W4;
        const int64_t base0 = (nch * 2) * oW4 + w4 * 2;
        const int64_t base1 = base0 + oW4;
        const float4 a0 = dop[base0], a1 = dop[base0 + 1];
        const float4 b0 = dop[base1], b1 = dop[base1 + 1];
        dxp[idx] = make_float4(
            (a0.x + a0.y) + (b0.x + b0.y),
            (a0.z + a0.w) + (b0.z + b0.w),
            (a1.x + a1.y) + (b1.x + b1.y),
            (a1.z + a1.w) + (b1.z + b1.w));
    }
}
"""


def _resize_bilinear_nhwc_fwd_code(source, out_h, out_w, align_corners, tf_mode):
    dname = _dtype_name(source.dtype)
    acc_t = "double" if dname == "float64" else "float"
    elem_bytes = 2 if dname in ("float16", "bfloat16") else (4 if dname == "float32" else 8)
    vec16 = 16 // elem_bytes
    vec8 = 8 // elem_bytes
    n, _, _, c = (int(v) for v in source.shape)

    def _launch_branch(vec_t, vec_n, ptr_cast, cvec_expr):
        if ptr_cast:
            in_arg = f"reinterpret_cast<const {vec_t}*>(in0_p)"
            out_arg = f"reinterpret_cast<{vec_t}*>(out0_p)"
        else:
            in_arg = "in0_p"
            out_arg = "out0_p"
        return f"""
            const int64_t Cvec = {cvec_expr};
            const int64_t row_vecs = oW * Cvec;
            if (N > 0 && oH > 0 && row_vecs > 0) {{
                if (oH <= 65535 && N <= 65535) {{
                    const int64_t raw_bx = (row_vecs + threads - 1) / threads;
                    const unsigned bx = (unsigned)(raw_bx > 65535 ? 65535 : raw_bx);
                    _jt_resize_bilinear_nhwc_3d_k<in0_type, {vec_t}, {acc_t}, {vec_n}>
                        <<<dim3(bx, (unsigned)oH, (unsigned)N), threads>>>(
                            {in_arg}, {out_arg},
                            H, W, oH, oW, Cvec,
                            (int)data["align"], (int)data["tf_mode"]
                        );
                }} else {{
                    const int64_t total = N * oH * row_vecs;
                    const int64_t raw_blocks = (total + threads - 1) / threads;
                    const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                    _jt_resize_bilinear_nhwc_vec_k<in0_type, {vec_t}, {acc_t}, {vec_n}>
                        <<<blocks, threads>>>(
                            {in_arg}, {out_arg},
                            N, H, W, oH, oW, Cvec,
                            (int)data["align"], (int)data["tf_mode"]
                        );
                }}
                CHECK(0 == cudaGetLastError());
            }}"""

    vec8_branch = ""
    if vec8 > 1:
        vec8_branch = (
            "\n        } else if ((row_bytes & 7u) == 0 && (ptr_bits & 7u) == 0) {"
            + _launch_branch("uint2", vec8, True, f"C / {vec8}")
        )
    vec2_branch = ""
    if elem_bytes == 2:
        vec2_branch = (
            """
        } else if ((row_bytes & 3u) == 0 && (ptr_bits & 3u) == 0) {
            const int64_t C2 = C >> 1;
            if (N > 0 && oH > 0 && oW > 0 && C2 > 0) {
                if (oH <= 65535 && N <= 65535 && C2 >= 8 && oW >= 4 && ((oW + 3) / 4) <= 65535) {
                    const unsigned bx = (unsigned)((oW + 3) / 4);
                    _jt_resize_bilinear_nhwc_warp4_k<in0_type, """ + acc_t + """>
                        <<<dim3(bx, (unsigned)oH, (unsigned)N), 128>>>(
                            reinterpret_cast<const uint32_t*>(in0_p),
                            reinterpret_cast<uint32_t*>(out0_p),
                            H, W, oH, oW, C2,
                            (int)data["align"], (int)data["tf_mode"]
                        );
                    CHECK(0 == cudaGetLastError());
                } else {""" + _launch_branch("uint32_t", 2, True, "C >> 1") + """
                }
            }"""
        )
    return jt.code(
        [n, out_h, out_w, c],
        source.dtype,
        [source],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t H = (int64_t)in0->shape[1];
        const int64_t W = (int64_t)in0->shape[2];
        const int64_t C = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[1];
        const int64_t oW = (int64_t)out0->shape[2];
        const size_t row_bytes = (size_t)C * sizeof(in0_type);
        const size_t ptr_bits = (size_t)in0_p | (size_t)out0_p;
        constexpr int threads = 256;
        if ((row_bytes & 15u) == 0 && (ptr_bits & 15u) == 0) {{{_launch_branch("uint4", vec16, True, f"C / {vec16}")}{vec8_branch}{vec2_branch}
        }} else {{{_launch_branch("in0_type", 1, False, "C")}
        }}
        """,
        data={
            "align": float(1 if align_corners else 0),
            "tf_mode": float(1 if tf_mode else 0),
        },
    )


def _resize_bilinear_fwd_code(x, out_h, out_w, align_corners, tf_mode):
    dname = _dtype_name(x.dtype)
    acc_t = "double" if dname == "float64" else "float"
    elem_bytes = 2 if dname in ("float16", "bfloat16") else (4 if dname == "float32" else 8)
    vec16 = 16 // elem_bytes
    n, c, _, _ = x.shape
    return jt.code(
        [n, c, out_h, out_w],
        x.dtype,
        [x],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[2];
        const int64_t oW = (int64_t)out0->shape[3];
        const int64_t NC = N * C;
        const int64_t total = NC * oH * oW;
        if (total > 0) {{
            const size_t row_bytes = (size_t)oW * sizeof(in0_type);
            if ({vec16} > 1 && oH <= 65535 && NC <= 65535
                    && (row_bytes & 15u) == 0 && (((size_t)out0_p) & 15u) == 0) {{
                const int64_t oWvec = oW / {vec16};
                const int tx = (oWvec <= 32) ? 32
                    : ((oWvec <= 64) ? 64 : ((oWvec <= 128) ? 128 : 256));
                const int ty = 256 / tx;
                const unsigned bx = (unsigned)((oWvec + tx - 1) / tx);
                const unsigned by = (unsigned)((oH + ty - 1) / ty);
                _jt_resize_bilinear_nchw_vec_k<in0_type, uint4, {acc_t}, {vec16}>
                    <<<dim3(bx, by, (unsigned)NC), dim3((unsigned)tx, (unsigned)ty)>>>(
                        in0_p, reinterpret_cast<uint4*>(out0_p),
                        (int)H, (int)W, (int)oH, (int)oW, (int)oWvec,
                        (int)data["align"], (int)data["tf_mode"]
                    );
                CHECK(0 == cudaGetLastError());
            }} else {{
                constexpr int threads = 256;
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_resize_bilinear_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                    in0_p, out0_p, N, C, H, W, oH, oW,
                    (int)data["align"], (int)data["tf_mode"]
                );
                CHECK(0 == cudaGetLastError());
            }}
        }}
        """,
        data={
            "align": float(1 if align_corners else 0),
            "tf_mode": float(1 if tf_mode else 0),
        },
    )


def _resize_bilinear_bwd_code(dout, in_shape, align_corners, tf_mode):
    dname = _dtype_name(dout.dtype)
    acc_t = "double" if dname == "float64" else "float"
    acc_dtype = "float64" if dname == "float64" else "float32"
    dx_acc = jt.code(
        list(in_shape),
        acc_dtype,
        [dout],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)out0->shape[0];
        const int64_t C = (int64_t)out0->shape[1];
        const int64_t H = (int64_t)out0->shape[2];
        const int64_t W = (int64_t)out0->shape[3];
        const int64_t oH = (int64_t)in0->shape[2];
        const int64_t oW = (int64_t)in0->shape[3];
        cudaMemsetAsync(out0_p, 0, out0->size);
        const int64_t total = N * C * oH * oW;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_resize_bilinear_bwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, C, H, W, oH, oW,
                (int)data["align"], (int)data["tf_mode"]
            );
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "align": float(1 if align_corners else 0),
            "tf_mode": float(1 if tf_mode else 0),
        },
    )
    return dx_acc.cast(dout.dtype) if acc_dtype != dname else dx_acc


class _ResizeBilinear2dCuda(jt.Function):
    def __init__(self, out_h, out_w, align_corners, tf_mode, mode="bilinear"):
        self.out_h = out_h
        self.out_w = out_w
        self.align_corners = align_corners
        self.tf_mode = tf_mode
        self.mode = mode

    def execute(self, x):
        self.in_shape = tuple(int(v) for v in x.shape)
        if self.mode == "nearest":
            return _nearest2x_nchw_fwd_code(x.contiguous())
        return _resize_bilinear_fwd_code(
            x.contiguous(), self.out_h, self.out_w, self.align_corners, self.tf_mode
        )

    def grad(self, dout):
        if dout is None:
            return None
        with device_scope_like(dout):
            if self.mode == "nearest":
                return _nearest2x_nchw_bwd_code(dout.contiguous(), self.in_shape)
            return _resize_bilinear_bwd_code(
                dout.contiguous(), self.in_shape, self.align_corners, self.tf_mode
            )


def _nearest2x_nhwc_fwd_code(source):
    n, h, w, c = (int(v) for v in source.shape)
    return jt.code(
        [n, h * 2, w * 2, c],
        source.dtype,
        [source],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src="""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t H = (int64_t)in0->shape[1];
        const int64_t W = (int64_t)in0->shape[2];
        const int64_t C = (int64_t)in0->shape[3];
        const size_t elem_bytes = sizeof(in0_type);
        const size_t row_bytes = (size_t)C * elem_bytes;
        constexpr int threads = 256;
        if ((row_bytes & 15u) == 0 && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
            const int64_t Cvec = (int64_t)(row_bytes / 16u);
            const int64_t total = N * H * W * Cvec;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nhwc_vec_k<uint4><<<blocks, threads>>>(
                    reinterpret_cast<const uint4*>(in0_p),
                    reinterpret_cast<uint4*>(out0_p), N, H, W, Cvec);
                CHECK(0 == cudaGetLastError());
            }
        } else {
            const int64_t total = N * H * W * C;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nhwc_vec_k<in0_type><<<blocks, threads>>>(
                    in0_p, out0_p, N, H, W, C);
                CHECK(0 == cudaGetLastError());
            }
        }
        """,
    )


def _nearest2x_nchw_fwd_code(x):
    n, c, h, w = (int(v) for v in x.shape)
    return jt.code(
        [n, c, h * 2, w * 2],
        x.dtype,
        [x],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src="""
        const int64_t NC = (int64_t)in0->shape[0] * (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        constexpr int threads = 256;
        if (sizeof(in0_type) == 4 && (W & 3) == 0
                && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
            const int64_t W4 = W >> 2;
            const int64_t total = NC * H * W4;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nchw_fwd_f32x4_k<<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p),
                    reinterpret_cast<float4*>(out0_p), NC, H, W4);
                CHECK(0 == cudaGetLastError());
            }
        } else {
            const int64_t total = NC * H * W;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nchw_fwd_k<in0_type><<<blocks, threads>>>(
                    in0_p, out0_p, NC, H, W);
                CHECK(0 == cudaGetLastError());
            }
        }
        """,
    )


def _nearest2x_nchw_bwd_code(dout, in_shape):
    return jt.code(
        list(in_shape),
        dout.dtype,
        [dout],
        cuda_header=_RESIZE_CUDA_HEADER,
        cuda_src="""
        const int64_t NC = (int64_t)out0->shape[0] * (int64_t)out0->shape[1];
        const int64_t H = (int64_t)out0->shape[2];
        const int64_t W = (int64_t)out0->shape[3];
        constexpr int threads = 256;
        if (sizeof(in0_type) == 4 && (W & 3) == 0
                && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
            const int64_t W4 = W >> 2;
            const int64_t total = NC * H * W4;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nchw_bwd_f32x4_k<<<blocks, threads>>>(
                    reinterpret_cast<const float4*>(in0_p),
                    reinterpret_cast<float4*>(out0_p), NC, H, W4);
                CHECK(0 == cudaGetLastError());
            }
        } else {
            const int64_t total = NC * H * W;
            if (total > 0) {
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_nearest2x_nchw_bwd_k<in0_type><<<blocks, threads>>>(
                    in0_p, out0_p, NC, H, W);
                CHECK(0 == cudaGetLastError());
            }
        }
        """,
    )


def _resize_bilinear_cuda(img, size, mode="nearest", align_corners=False, tf_mode=False):
    if (mode == "bicubic" and img.ndim == 4 and _dtype_name(img.dtype) == "float32"
            and _supports_bicubic(img, size, mode, align_corners, tf_mode)):
        return _resize_bicubic_cuda(img, size, mode, align_corners, tf_mode)
    dname = _dtype_name(img.dtype)
    if (img.ndim == 4 and mode in ("bilinear", "nearest", "nearest-exact")
            and not (mode == "nearest" and align_corners)
            and dname in ("float32", "float16", "bfloat16")
            and not getattr(jt.core, "has_rocm", False)
            and not getattr(jt.core, "has_acl", False)):
        from jittor.nn.functional._layout import (
            channels_last_source, channels_last_view, records_no_grad,
        )
        out_h, out_w = int(size[0]), int(size[1])
        in_h, in_w = int(img.shape[2]), int(img.shape[3])
        if records_no_grad(img) and channels_last_source(img) is not None:
            if mode == "nearest" and in_h > 0 and in_w > 0 and out_h == in_h * 2 and out_w == in_w * 2:
                with device_scope_like(img):
                    return channels_last_view(_nearest2x_nhwc_fwd_code(channels_last_source(img)))
            if mode != "bilinear":
                return None
        else:
            fast_rs = getattr(jt.core.ops, "fast_resize", None)
            if fast_rs is not None:
                _rm = 0 if mode == "bilinear" else (1 if mode == "nearest" else 2)
                return fast_rs(img, out_h, out_w, _rm, bool(align_corners), bool(tf_mode))
    if mode != "bilinear" or img.ndim != 4:
        return None
    if dname not in ("float32", "float64", "float16", "bfloat16"):
        return None
    from jittor.nn.functional._layout import (
        channels_last_source, channels_last_view, records_no_grad,
    )
    out_h, out_w = int(size[0]), int(size[1])
    with device_scope_like(img):
        if records_no_grad(img):
            source = channels_last_source(img)
            if source is not None:
                return channels_last_view(
                    _resize_bilinear_nhwc_fwd_code(
                        source, out_h, out_w, bool(align_corners), bool(tf_mode)
                    )
                ).stop_grad()
        if jt.flags.no_grad:
            return _resize_bilinear_fwd_code(
                img.contiguous(), out_h, out_w, bool(align_corners), bool(tf_mode)
            )
        return _ResizeBilinear2dCuda(out_h, out_w, bool(align_corners), bool(tf_mode))(img)


register_kernel("nn.resize", "cuda", _resize_bilinear_cuda)


import math
from jittor._core.flags import _output_requires_grad, flags

_BICUBIC_HEADER = r"""
struct CubicTaps {
    int indices[4];
    float weights[4];
};

__device__ static inline float cubic_inner(float x) {
    float square = x * x;
    return 1.25f * (square * x) - 2.25f * square + 1.0f;
}

__device__ static inline float cubic_outer(float x) {
    float square = x * x;
    return -0.75f * (square * x) + 3.75f * square - 6.0f * x + 3.0f;
}

__device__ static inline CubicTaps cubic_taps(
        int output_index, int input_size, int output_size, bool align_corners) {
    const float pos = align_corners
        ? float(output_index) * (input_size - 1) / max(1, output_size - 1)
        : (float(output_index) + 0.5f) * input_size / output_size - 0.5f;
    const int start = int(floorf(pos));
    const float fraction = pos - start;
    CubicTaps taps;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        taps.indices[k] = min(max(start + k - 1, 0), input_size - 1);
    taps.weights[0] = cubic_outer(fraction + 1.0f);
    taps.weights[1] = cubic_inner(fraction);
    taps.weights[2] = cubic_inner(1.0f - fraction);
    taps.weights[3] = cubic_outer(2.0f - fraction);
    return taps;
}

__device__ static inline float cubic_sum(float a, float b, float c, float d,
                                         const CubicTaps& taps) {
    return a * taps.weights[0] + b * taps.weights[1] +
        c * taps.weights[2] + d * taps.weights[3];
}

__global__ static void bicubic_resize_width(const float* input, float* workspace,
                                            uint32_t count, uint32_t w, uint32_t W,
                                            bool align_corners) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const uint32_t row = i / W;
        CubicTaps taps = cubic_taps(i - row * W, w, W, align_corners);
        const float* src = input + row * w;
        workspace[i] = cubic_sum(src[taps.indices[0]], src[taps.indices[1]],
                                  src[taps.indices[2]], src[taps.indices[3]], taps);
    }
}

template<class Pack>
__global__ static void bicubic_resize_height(const Pack* workspace, Pack* output,
                                             uint32_t count, uint32_t h, uint32_t H,
                                             uint32_t width, bool align_corners) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const uint32_t row = i / width;
        const uint32_t plane = row / H;
        CubicTaps taps = cubic_taps(row - plane * H, h, H, align_corners);
        const Pack* src = workspace + plane * h * width + (i - row * width);
        const Pack a = src[taps.indices[0] * width];
        const Pack b = src[taps.indices[1] * width];
        const Pack c = src[taps.indices[2] * width];
        const Pack d = src[taps.indices[3] * width];
        Pack result;
        #pragma unroll
        for (int lane = 0; lane < sizeof(Pack) / sizeof(float); ++lane) {
            reinterpret_cast<float*>(&result)[lane] = cubic_sum(
                reinterpret_cast<const float*>(&a)[lane], reinterpret_cast<const float*>(&b)[lane],
                reinterpret_cast<const float*>(&c)[lane], reinterpret_cast<const float*>(&d)[lane],
                taps);
        }
        output[i] = result;
    }
}
"""

_BICUBIC_SOURCE = r"""
constexpr uint32_t threads = 256;
constexpr uint32_t max_blocks = 4096;
const uint32_t workspace_size = out1->num;
const uint32_t output_size = out0->num;
const uint32_t width = out0_shape3;
const bool align_corners = data["align_corners"];
const auto horizontal_blocks = std::min((workspace_size - 1) / threads + 1, max_blocks);
bicubic_resize_width<<<horizontal_blocks, threads>>>(
    in0_p, out1_p, workspace_size, in0_shape3, width, align_corners);
if (width % 4 == 0 && (((size_t)out0_p | (size_t)out1_p) & 15) == 0) {
    const auto blocks = std::min((output_size / 4 - 1) / threads + 1, max_blocks);
    bicubic_resize_height<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(out1_p), reinterpret_cast<float4*>(out0_p),
        output_size / 4, in0_shape2, out0_shape2, width / 4, align_corners);
} else {
    const auto blocks = std::min((output_size - 1) / threads + 1, max_blocks);
    bicubic_resize_height<<<blocks, threads>>>(
        out1_p, out0_p, output_size, in0_shape2, out0_shape2, width, align_corners);
}
"""


def _supports_bicubic(img, size, mode, align_corners, tf_mode):
    if (mode != "bicubic" or flags.amp_reg or _output_requires_grad(img)
            or not img._storage_is_contiguous()):
        return False
    n, c, h, w = img.shape
    H, W = size
    # Keep the intermediate at most output-sized and the indices in 32 bits.
    return (H >= h and 65536 <= n * c * H * W < (1 << 31)
            and math.prod((n, c, h, w)) < (1 << 31))


def _resize_bicubic_cuda(img, size, mode, align_corners, tf_mode):
    import jittor as jt

    n, c, h, _ = img.shape
    H, W = size
    result, _ = jt.code([[n, c, H, W], [n, c, h, W]], [img.dtype, img.dtype], [img],
                        cuda_header=_BICUBIC_HEADER, cuda_src=_BICUBIC_SOURCE,
                        data={"align_corners": float(align_corners)}, backend="cuda")
    return result.stop_grad()
