"""Fused CUDA kernels for adaptive_avg_pool2d, avg_pool2d, and avg_pool3d."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op, register_kernel

_BACKEND_AVG_POOL = backend_op("avg_pool")


_POOL_CUDA_HEADER = r"""
#include <type/fp16_compute.h>

template <typename T, typename AccT>
__global__ void _jt_aap2d_fwd_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW
) {
    const int64_t oHW = oH * oW;
    const int64_t total = N * C * oHW;
    const int64_t HW = H * W;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oHW;
        const int64_t rem = idx - nc * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        const int64_t h0 = (oh * H) / oH;
        const int64_t h1 = ((oh + 1) * H + oH - 1) / oH;
        const int64_t w0 = (ow * W) / oW;
        const int64_t w1 = ((ow + 1) * W + oW - 1) / oW;

        const T* plane = xp + nc * HW;
        AccT sum = (AccT)0;
        for (int64_t ih = h0; ih < h1; ++ih) {
            const int64_t row_off = ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) {
                sum += (AccT)plane[row_off + iw];
            }
        }
        const AccT cnt = (AccT)((h1 - h0) * (w1 - w0));
        yp[idx] = (T)(sum / cnt);
    }
}

template <typename T, typename VecT, typename AccT, int VEC>
__global__ void _jt_aap2d_nhwc_fwd_k(
    const VecT* __restrict__ xp,
    VecT* __restrict__ yp,
    int64_t N, int64_t H, int64_t W,
    int64_t oH, int64_t oW, int64_t Cvec
) {
    const int64_t oHW = oH * oW;
    const int64_t total = N * oHW * Cvec;
    const int64_t in_row_stride = W * Cvec;
    const int64_t in_batch_stride = H * in_row_stride;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t pix = idx / Cvec;
        const int64_t cv = idx - pix * Cvec;
        const int64_t n = pix / oHW;
        const int64_t rem = pix - n * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        const int64_t h0 = (oh * H) / oH;
        const int64_t h1 = ((oh + 1) * H + oH - 1) / oH;
        const int64_t w0 = (ow * W) / oW;
        const int64_t w1 = ((ow + 1) * W + oW - 1) / oW;

        AccT sum[VEC];
        #pragma unroll
        for (int k = 0; k < VEC; ++k) sum[k] = (AccT)0;

        const VecT* base = xp + n * in_batch_stride + cv;
        for (int64_t ih = h0; ih < h1; ++ih) {
            const VecT* row = base + ih * in_row_stride;
            for (int64_t iw = w0; iw < w1; ++iw) {
                const VecT v = __ldg(&row[iw * Cvec]);
                const T* pv = reinterpret_cast<const T*>(&v);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    sum[k] += (AccT)pv[k];
                }
            }
        }
        const AccT inv = (AccT)1 / (AccT)((h1 - h0) * (w1 - w0));
        VecT vout;
        T* po = reinterpret_cast<T*>(&vout);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            po[k] = (T)(sum[k] * inv);
        }
        yp[idx] = vout;
    }
}

template <typename T, typename AccT>
__global__ void _jt_aap2d_bwd_k(
    const T* __restrict__ gp,
    T* __restrict__ dxp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW
) {
    const int64_t HW = H * W;
    const int64_t total = N * C * HW;
    const int64_t oHW = oH * oW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / HW;
        const int64_t rem = idx - nc * HW;
        const int64_t ih = rem / W;
        const int64_t iw = rem - ih * W;

        const int64_t oh0 = (ih * oH) / H;
        const int64_t oh1 = ((ih + 1) * oH - 1) / H + 1;
        const int64_t ow0 = (iw * oW) / W;
        const int64_t ow1 = ((iw + 1) * oW - 1) / W + 1;

        const T* gplane = gp + nc * oHW;
        AccT acc = (AccT)0;
        for (int64_t oh = oh0; oh < oh1; ++oh) {
            const int64_t kh = ((oh + 1) * H + oH - 1) / oH - (oh * H) / oH;
            const int64_t grow = oh * oW;
            for (int64_t ow = ow0; ow < ow1; ++ow) {
                const int64_t kw = ((ow + 1) * W + oW - 1) / oW - (ow * W) / oW;
                acc += (AccT)gplane[grow + ow] / (AccT)(kh * kw);
            }
        }
        dxp[idx] = (T)acc;
    }
}

template <typename T, typename AccT>
__global__ void _jt_avgpool2d_fwd_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad
) {
    const int64_t oHW = oH * oW;
    const int64_t total = N * C * oHW;
    const int64_t HW = H * W;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oHW;
        const int64_t rem = idx - nc * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        const int64_t hs = oh * sH - pH;
        const int64_t ws = ow * sW - pW;
        const int64_t he_pad = hs + kH < H + pH ? hs + kH : H + pH;
        const int64_t we_pad = ws + kW < W + pW ? ws + kW : W + pW;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t w0 = ws > 0 ? ws : 0;
        const int64_t h1 = hs + kH < H ? hs + kH : H;
        const int64_t w1 = ws + kW < W ? ws + kW : W;

        const T* plane = xp + nc * HW;
        AccT sum = (AccT)0;
        for (int64_t ih = h0; ih < h1; ++ih) {
            const int64_t row_off = ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) {
                sum += (AccT)plane[row_off + iw];
            }
        }
        int64_t dh = count_pad ? (he_pad - hs) : (h1 - h0);
        int64_t dw = count_pad ? (we_pad - ws) : (w1 - w0);
        if (dh < 1) dh = 1;
        if (dw < 1) dw = 1;
        yp[idx] = (T)(sum / (AccT)(dh * dw));
    }
}

template <typename T, typename AccT>
__global__ void _jt_avgpool2d_bwd_k(
    const T* __restrict__ gp,
    T* __restrict__ dxp,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad
) {
    const int64_t HW = H * W;
    const int64_t total = N * C * HW;
    const int64_t oHW = oH * oW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / HW;
        const int64_t rem = idx - nc * HW;
        const int64_t ih = rem / W;
        const int64_t iw = rem - ih * W;

        const int64_t oh_start = (ih + pH < kH) ? 0 : ((ih + pH - kH) / sH + 1);
        int64_t oh_end = (ih + pH) / sH + 1;
        if (oh_end > oH) oh_end = oH;
        const int64_t ow_start = (iw + pW < kW) ? 0 : ((iw + pW - kW) / sW + 1);
        int64_t ow_end = (iw + pW) / sW + 1;
        if (ow_end > oW) ow_end = oW;

        const T* gplane = gp + nc * oHW;
        AccT acc = (AccT)0;
        for (int64_t oh = oh_start; oh < oh_end; ++oh) {
            const int64_t hs = oh * sH - pH;
            const int64_t he_pad = hs + kH < H + pH ? hs + kH : H + pH;
            const int64_t h0 = hs > 0 ? hs : 0;
            const int64_t h1 = hs + kH < H ? hs + kH : H;
            int64_t dh = count_pad ? (he_pad - hs) : (h1 - h0);
            if (dh < 1) dh = 1;
            const int64_t grow = oh * oW;
            for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                const int64_t ws = ow * sW - pW;
                const int64_t we_pad = ws + kW < W + pW ? ws + kW : W + pW;
                const int64_t w0 = ws > 0 ? ws : 0;
                const int64_t w1 = ws + kW < W ? ws + kW : W;
                int64_t dw = count_pad ? (we_pad - ws) : (w1 - w0);
                if (dw < 1) dw = 1;
                acc += (AccT)gplane[grow + ow] / (AccT)(dh * dw);
            }
        }
        dxp[idx] = (T)acc;
    }
}

template <typename T, typename AccT>
__global__ void _jt_avgpool3d_fwd_k(
    const T* __restrict__ xp,
    T* __restrict__ yp,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t oHW = oH * oW;
    const int64_t oDHW = oD * oHW;
    const int64_t total = N * C * oDHW;
    const int64_t HW = H * W;
    const int64_t DHW = D * HW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / oDHW;
        int64_t rem = idx - nc * oDHW;
        const int64_t od = rem / oHW;
        rem -= od * oHW;
        const int64_t oh = rem / oW;
        const int64_t ow = rem - oh * oW;

        const int64_t ds = od * sD - pD;
        const int64_t hs = oh * sH - pH;
        const int64_t ws = ow * sW - pW;
        const int64_t de_pad = ds + kD < D + pD ? ds + kD : D + pD;
        const int64_t he_pad = hs + kH < H + pH ? hs + kH : H + pH;
        const int64_t we_pad = ws + kW < W + pW ? ws + kW : W + pW;
        const int64_t d0 = ds > 0 ? ds : 0;
        const int64_t h0 = hs > 0 ? hs : 0;
        const int64_t w0 = ws > 0 ? ws : 0;
        const int64_t d1 = ds + kD < D ? ds + kD : D;
        const int64_t h1 = hs + kH < H ? hs + kH : H;
        const int64_t w1 = ws + kW < W ? ws + kW : W;

        const T* vol = xp + nc * DHW;
        AccT sum = (AccT)0;
        for (int64_t id = d0; id < d1; ++id) {
            const int64_t d_off = id * HW;
            for (int64_t ih = h0; ih < h1; ++ih) {
                const int64_t row_off = d_off + ih * W;
                for (int64_t iw = w0; iw < w1; ++iw) {
                    sum += (AccT)vol[row_off + iw];
                }
            }
        }
        int64_t dd = count_pad ? (de_pad - ds) : (d1 - d0);
        int64_t dh = count_pad ? (he_pad - hs) : (h1 - h0);
        int64_t dw = count_pad ? (we_pad - ws) : (w1 - w0);
        if (dd < 1) dd = 1;
        if (dh < 1) dh = 1;
        if (dw < 1) dw = 1;
        yp[idx] = (T)(sum / (AccT)(dd * dh * dw));
    }
}

template <typename T, typename AccT>
__global__ void _jt_avgpool3d_bwd_k(
    const T* __restrict__ gp,
    T* __restrict__ dxp,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t HW = H * W;
    const int64_t DHW = D * HW;
    const int64_t total = N * C * DHW;
    const int64_t oHW = oH * oW;
    const int64_t oDHW = oD * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t nc = idx / DHW;
        int64_t rem = idx - nc * DHW;
        const int64_t id = rem / HW;
        rem -= id * HW;
        const int64_t ih = rem / W;
        const int64_t iw = rem - ih * W;

        const int64_t od0 = (id + pD < kD) ? 0 : ((id + pD - kD) / sD + 1);
        int64_t od1 = (id + pD) / sD + 1;
        if (od1 > oD) od1 = oD;
        const int64_t oh0 = (ih + pH < kH) ? 0 : ((ih + pH - kH) / sH + 1);
        int64_t oh1 = (ih + pH) / sH + 1;
        if (oh1 > oH) oh1 = oH;
        const int64_t ow0 = (iw + pW < kW) ? 0 : ((iw + pW - kW) / sW + 1);
        int64_t ow1 = (iw + pW) / sW + 1;
        if (ow1 > oW) ow1 = oW;

        const T* gvol = gp + nc * oDHW;
        AccT acc = (AccT)0;
        for (int64_t od = od0; od < od1; ++od) {
            const int64_t ds = od * sD - pD;
            const int64_t de_pad = ds + kD < D + pD ? ds + kD : D + pD;
            const int64_t d0 = ds > 0 ? ds : 0;
            const int64_t d1 = ds + kD < D ? ds + kD : D;
            int64_t dd = count_pad ? (de_pad - ds) : (d1 - d0);
            if (dd < 1) dd = 1;
            const int64_t gd_off = od * oHW;
            for (int64_t oh = oh0; oh < oh1; ++oh) {
                const int64_t hs = oh * sH - pH;
                const int64_t he_pad = hs + kH < H + pH ? hs + kH : H + pH;
                const int64_t h0 = hs > 0 ? hs : 0;
                const int64_t h1 = hs + kH < H ? hs + kH : H;
                int64_t dh = count_pad ? (he_pad - hs) : (h1 - h0);
                if (dh < 1) dh = 1;
                const int64_t gh_off = gd_off + oh * oW;
                for (int64_t ow = ow0; ow < ow1; ++ow) {
                    const int64_t ws = ow * sW - pW;
                    const int64_t we_pad = ws + kW < W + pW ? ws + kW : W + pW;
                    const int64_t w0 = ws > 0 ? ws : 0;
                    const int64_t w1 = ws + kW < W ? ws + kW : W;
                    int64_t dw = count_pad ? (we_pad - ws) : (w1 - w0);
                    if (dw < 1) dw = 1;
                    acc += (AccT)gvol[gh_off + ow] / (AccT)(dd * dh * dw);
                }
            }
        }
        dxp[idx] = (T)acc;
    }
}
"""


def _adaptive_avg_pool2d_fwd_code(x, out_h, out_w):
    acc_t = "double" if _dtype_name(x.dtype) == "float64" else "float"
    n, c, _, _ = x.shape
    return jt.code(
        [n, c, out_h, out_w],
        x.dtype,
        [x],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[2];
        const int64_t oW = (int64_t)out0->shape[3];
        const int64_t total = N * C * oH * oW;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_aap2d_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(in0_p, out0_p, N, C, H, W, oH, oW);
            CHECK(0 == cudaGetLastError());
        }}
        """,
    )


def _adaptive_avg_pool2d_bwd_code(dout, in_shape):
    acc_t = "double" if _dtype_name(dout.dtype) == "float64" else "float"
    return jt.code(
        list(in_shape),
        dout.dtype,
        [dout],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)out0->shape[0];
        const int64_t C = (int64_t)out0->shape[1];
        const int64_t H = (int64_t)out0->shape[2];
        const int64_t W = (int64_t)out0->shape[3];
        const int64_t oH = (int64_t)in0->shape[2];
        const int64_t oW = (int64_t)in0->shape[3];
        const int64_t total = N * C * H * W;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_aap2d_bwd_k<in0_type, {acc_t}><<<blocks, threads>>>(in0_p, out0_p, N, C, H, W, oH, oW);
            CHECK(0 == cudaGetLastError());
        }}
        """,
    )


class _AdaptiveAvgPool2dBwdCuda(jt.Function):
    def __init__(self, in_shape, out_h, out_w):
        self.in_shape = in_shape
        self.out_h = out_h
        self.out_w = out_w

    def execute(self, dout):
        return _adaptive_avg_pool2d_bwd_code(dout.contiguous(), self.in_shape)

    def grad(self, ddx):
        if ddx is None:
            return None
        with device_scope_like(ddx):
            return _AdaptiveAvgPool2dCuda(self.out_h, self.out_w)(ddx)


class _AdaptiveAvgPool2dCuda(jt.Function):
    def __init__(self, out_h, out_w):
        self.out_h = out_h
        self.out_w = out_w

    def execute(self, x):
        self.in_shape = tuple(x.shape)
        return _adaptive_avg_pool2d_fwd_code(x.contiguous(), self.out_h, self.out_w)

    def grad(self, dout):
        if dout is None:
            return None
        with device_scope_like(dout):
            if jt.flags.no_grad:
                return _adaptive_avg_pool2d_bwd_code(dout.contiguous(), self.in_shape)
            return _AdaptiveAvgPool2dBwdCuda(self.in_shape, self.out_h, self.out_w)(dout)


def _adaptive_avg_pool2d_nhwc_fwd_code(source, out_h, out_w):
    dname = _dtype_name(source.dtype)
    acc_t = "double" if dname == "float64" else "float"
    elem_bytes = 2 if dname in ("float16", "bfloat16") else (4 if dname == "float32" else 8)
    vec16 = 16 // elem_bytes
    vec8 = 8 // elem_bytes
    n, _, _, c = (int(v) for v in source.shape)

    def _branch(vec_t, vec_n, cast_ptr, cvec_expr):
        in_arg = f"reinterpret_cast<const {vec_t}*>(in0_p)" if cast_ptr else "in0_p"
        out_arg = f"reinterpret_cast<{vec_t}*>(out0_p)" if cast_ptr else "out0_p"
        return f"""
            const int64_t Cvec = {cvec_expr};
            const int64_t total = N * oH * oW * Cvec;
            if (total > 0) {{
                constexpr int threads = 256;
                const int64_t raw_blocks = (total + threads - 1) / threads;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                _jt_aap2d_nhwc_fwd_k<in0_type, {vec_t}, {acc_t}, {vec_n}><<<blocks, threads>>>(
                    {in_arg}, {out_arg}, N, H, W, oH, oW, Cvec
                );
                CHECK(0 == cudaGetLastError());
            }}"""

    vec8_branch = ""
    if vec8 > 1:
        vec8_branch = (
            "\n        } else if ((row_bytes & 7u) == 0 && (ptr_bits & 7u) == 0) {"
            + _branch("uint2", vec8, True, f"C / {vec8}")
        )
    return jt.code(
        [n, out_h, out_w, c],
        source.dtype,
        [source],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t H = (int64_t)in0->shape[1];
        const int64_t W = (int64_t)in0->shape[2];
        const int64_t C = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[1];
        const int64_t oW = (int64_t)out0->shape[2];
        const size_t row_bytes = (size_t)C * sizeof(in0_type);
        const size_t ptr_bits = (size_t)in0_p | (size_t)out0_p;
        if ((row_bytes & 15u) == 0 && (ptr_bits & 15u) == 0) {{{_branch("uint4", vec16, True, f"C / {vec16}")}{vec8_branch}
        }} else {{{_branch("in0_type", 1, False, "C")}
        }}
        """,
    )


def _adaptive_avg_pool2d_cuda(input, output_size):
    dname = _dtype_name(input.dtype)
    if dname not in ("float32", "float64", "float16", "bfloat16"):
        return None
    out_h, out_w = int(output_size[0]), int(output_size[1])
    from jittor.nn.functional._layout import (
        channels_last_source, channels_last_view, records_no_grad,
    )
    if (out_h != 1 or out_w != 1) and records_no_grad(input):
        source = channels_last_source(input)
        if source is not None:
            with device_scope_like(input):
                return channels_last_view(
                    _adaptive_avg_pool2d_nhwc_fwd_code(source, out_h, out_w)
                ).stop_grad()
    res = _BACKEND_AVG_POOL(input, [], [], [], [out_h, out_w], True, 2)
    if res is not None:
        return res
    if out_h == 1 and out_w == 1:
        return None
    with device_scope_like(input):
        if jt.flags.no_grad:
            return _adaptive_avg_pool2d_fwd_code(input.contiguous(), out_h, out_w)
        return _AdaptiveAvgPool2dCuda(out_h, out_w)(input)


def _avg_pool2d_fwd_code(x, out_h, out_w, kh, kw, sh, sw, ph, pw, count_include_pad):
    acc_t = "double" if _dtype_name(x.dtype) == "float64" else "float"
    n, c, _, _ = x.shape
    return jt.code(
        [n, c, out_h, out_w],
        x.dtype,
        [x],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t H = (int64_t)in0->shape[2];
        const int64_t W = (int64_t)in0->shape[3];
        const int64_t oH = (int64_t)out0->shape[2];
        const int64_t oW = (int64_t)out0->shape[3];
        const int64_t total = N * C * oH * oW;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_avgpool2d_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, C, H, W, oH, oW,
                (int64_t)data["kH"], (int64_t)data["kW"],
                (int64_t)data["sH"], (int64_t)data["sW"],
                (int64_t)data["pH"], (int64_t)data["pW"],
                (int)data["count_pad"]
            );
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "kH": float(kh), "kW": float(kw),
            "sH": float(sh), "sW": float(sw),
            "pH": float(ph), "pW": float(pw),
            "count_pad": float(1 if count_include_pad else 0),
        },
    )


def _avg_pool2d_bwd_code(dout, in_shape, kh, kw, sh, sw, ph, pw, count_include_pad):
    acc_t = "double" if _dtype_name(dout.dtype) == "float64" else "float"
    return jt.code(
        list(in_shape),
        dout.dtype,
        [dout],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)out0->shape[0];
        const int64_t C = (int64_t)out0->shape[1];
        const int64_t H = (int64_t)out0->shape[2];
        const int64_t W = (int64_t)out0->shape[3];
        const int64_t oH = (int64_t)in0->shape[2];
        const int64_t oW = (int64_t)in0->shape[3];
        const int64_t total = N * C * H * W;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_avgpool2d_bwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, C, H, W, oH, oW,
                (int64_t)data["kH"], (int64_t)data["kW"],
                (int64_t)data["sH"], (int64_t)data["sW"],
                (int64_t)data["pH"], (int64_t)data["pW"],
                (int)data["count_pad"]
            );
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "kH": float(kh), "kW": float(kw),
            "sH": float(sh), "sW": float(sw),
            "pH": float(ph), "pW": float(pw),
            "count_pad": float(1 if count_include_pad else 0),
        },
    )


class _AvgPool2dBwdCuda(jt.Function):
    def __init__(self, in_shape, params):
        self.in_shape = in_shape
        self.params = params

    def execute(self, dout):
        _, _, kh, kw, sh, sw, ph, pw, count_pad = self.params
        return _avg_pool2d_bwd_code(dout.contiguous(), self.in_shape, kh, kw, sh, sw, ph, pw, count_pad)

    def grad(self, ddx):
        if ddx is None:
            return None
        with device_scope_like(ddx):
            return _AvgPool2dCuda(*self.params)(ddx)


class _AvgPool2dCuda(jt.Function):
    def __init__(self, out_h, out_w, kh, kw, sh, sw, ph, pw, count_include_pad):
        self.params = (out_h, out_w, kh, kw, sh, sw, ph, pw, count_include_pad)

    def execute(self, x):
        self.in_shape = tuple(x.shape)
        return _avg_pool2d_fwd_code(x.contiguous(), *self.params)

    def grad(self, dout):
        if dout is None:
            return None
        _, _, kh, kw, sh, sw, ph, pw, count_pad = self.params
        with device_scope_like(dout):
            if jt.flags.no_grad:
                return _avg_pool2d_bwd_code(dout.contiguous(), self.in_shape, kh, kw, sh, sw, ph, pw, count_pad)
            return _AvgPool2dBwdCuda(self.in_shape, self.params)(dout)


def _avg_pool2d_cuda(x, kernel, strides, pads, dilation, return_indices, ceil_mode, count_include_pad, op):
    if op != "mean" or return_indices or dilation is not None:
        return None
    dname = _dtype_name(x.dtype)
    if dname not in ("float32", "float64", "float16", "bfloat16"):
        return None
    from jittor.nn.functional.pooling.average import _pool_output_size
    out_h = _pool_output_size(int(x.shape[2]), kernel[0], strides[0], pads[0], ceil_mode)
    out_w = _pool_output_size(int(x.shape[3]), kernel[1], strides[1], pads[1], ceil_mode)
    res = _BACKEND_AVG_POOL(
        x, list(kernel), list(strides), list(pads),
        [out_h, out_w], bool(count_include_pad), 0,
    )
    if res is not None:
        return res
    with device_scope_like(x):
        if jt.flags.no_grad:
            return _avg_pool2d_fwd_code(
                x.contiguous(), out_h, out_w,
                kernel[0], kernel[1], strides[0], strides[1], pads[0], pads[1], count_include_pad
            )
        return _AvgPool2dCuda(
            out_h, out_w, kernel[0], kernel[1], strides[0], strides[1], pads[0], pads[1], count_include_pad
        )(x)


def _avg_pool3d_fwd_code(x, out_d, out_h, out_w, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_include_pad):
    acc_t = "double" if _dtype_name(x.dtype) == "float64" else "float"
    n, c, _, _, _ = x.shape
    return jt.code(
        [n, c, out_d, out_h, out_w],
        x.dtype,
        [x],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)in0->shape[0];
        const int64_t C = (int64_t)in0->shape[1];
        const int64_t D = (int64_t)in0->shape[2];
        const int64_t H = (int64_t)in0->shape[3];
        const int64_t W = (int64_t)in0->shape[4];
        const int64_t oD = (int64_t)out0->shape[2];
        const int64_t oH = (int64_t)out0->shape[3];
        const int64_t oW = (int64_t)out0->shape[4];
        const int64_t total = N * C * oD * oH * oW;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_avgpool3d_fwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, C, D, H, W, oD, oH, oW,
                (int64_t)data["kD"], (int64_t)data["kH"], (int64_t)data["kW"],
                (int64_t)data["sD"], (int64_t)data["sH"], (int64_t)data["sW"],
                (int64_t)data["pD"], (int64_t)data["pH"], (int64_t)data["pW"],
                (int)data["count_pad"]
            );
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "kD": float(kd), "kH": float(kh), "kW": float(kw),
            "sD": float(sd), "sH": float(sh), "sW": float(sw),
            "pD": float(pd), "pH": float(ph), "pW": float(pw),
            "count_pad": float(1 if count_include_pad else 0),
        },
    )


def _avg_pool3d_bwd_code(dout, in_shape, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_include_pad):
    acc_t = "double" if _dtype_name(dout.dtype) == "float64" else "float"
    return jt.code(
        list(in_shape),
        dout.dtype,
        [dout],
        cuda_header=_POOL_CUDA_HEADER,
        cuda_src=f"""
        const int64_t N = (int64_t)out0->shape[0];
        const int64_t C = (int64_t)out0->shape[1];
        const int64_t D = (int64_t)out0->shape[2];
        const int64_t H = (int64_t)out0->shape[3];
        const int64_t W = (int64_t)out0->shape[4];
        const int64_t oD = (int64_t)in0->shape[2];
        const int64_t oH = (int64_t)in0->shape[3];
        const int64_t oW = (int64_t)in0->shape[4];
        const int64_t total = N * C * D * H * W;
        if (total > 0) {{
            constexpr int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            _jt_avgpool3d_bwd_k<in0_type, {acc_t}><<<blocks, threads>>>(
                in0_p, out0_p, N, C, D, H, W, oD, oH, oW,
                (int64_t)data["kD"], (int64_t)data["kH"], (int64_t)data["kW"],
                (int64_t)data["sD"], (int64_t)data["sH"], (int64_t)data["sW"],
                (int64_t)data["pD"], (int64_t)data["pH"], (int64_t)data["pW"],
                (int)data["count_pad"]
            );
            CHECK(0 == cudaGetLastError());
        }}
        """,
        data={
            "kD": float(kd), "kH": float(kh), "kW": float(kw),
            "sD": float(sd), "sH": float(sh), "sW": float(sw),
            "pD": float(pd), "pH": float(ph), "pW": float(pw),
            "count_pad": float(1 if count_include_pad else 0),
        },
    )


class _AvgPool3dBwdCuda(jt.Function):
    def __init__(self, in_shape, params):
        self.in_shape = in_shape
        self.params = params

    def execute(self, dout):
        _, _, _, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_pad = self.params
        return _avg_pool3d_bwd_code(
            dout.contiguous(), self.in_shape, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_pad
        )

    def grad(self, ddx):
        if ddx is None:
            return None
        with device_scope_like(ddx):
            return _AvgPool3dCuda(*self.params)(ddx)


class _AvgPool3dCuda(jt.Function):
    def __init__(self, out_d, out_h, out_w, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_include_pad):
        self.params = (out_d, out_h, out_w, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_include_pad)

    def execute(self, x):
        self.in_shape = tuple(x.shape)
        return _avg_pool3d_fwd_code(x.contiguous(), *self.params)

    def grad(self, dout):
        if dout is None:
            return None
        _, _, _, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_pad = self.params
        with device_scope_like(dout):
            if jt.flags.no_grad:
                return _avg_pool3d_bwd_code(
                    dout.contiguous(), self.in_shape, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_pad
                )
            return _AvgPool3dBwdCuda(self.in_shape, self.params)(dout)


def _avg_pool3d_cuda(x, kernel, strides, pads, ceil_mode, count_include_pad):
    dname = _dtype_name(x.dtype)
    if dname not in ("float32", "float64", "float16", "bfloat16"):
        return None
    from jittor.nn.functional.pooling.average import _pool_output_size
    out_d = _pool_output_size(int(x.shape[2]), kernel[0], strides[0], pads[0], ceil_mode)
    out_h = _pool_output_size(int(x.shape[3]), kernel[1], strides[1], pads[1], ceil_mode)
    out_w = _pool_output_size(int(x.shape[4]), kernel[2], strides[2], pads[2], ceil_mode)
    res = _BACKEND_AVG_POOL(
        x, list(kernel), list(strides), list(pads),
        [out_d, out_h, out_w], bool(count_include_pad), 1,
    )
    if res is not None:
        return res
    with device_scope_like(x):
        if jt.flags.no_grad:
            return _avg_pool3d_fwd_code(
                x.contiguous(), out_d, out_h, out_w,
                kernel[0], kernel[1], kernel[2],
                strides[0], strides[1], strides[2],
                pads[0], pads[1], pads[2], count_include_pad,
            )
        return _AvgPool3dCuda(
            out_d, out_h, out_w,
            kernel[0], kernel[1], kernel[2],
            strides[0], strides[1], strides[2],
            pads[0], pads[1], pads[2], count_include_pad,
        )(x)


register_kernel("nn.adaptive_avg_pool2d", "cuda", _adaptive_avg_pool2d_cuda)
register_kernel("nn.pool2d", "cuda", _avg_pool2d_cuda)
register_kernel("nn.avg_pool3d", "cuda", _avg_pool3d_cuda)
