"""CUDA training fast path for :func:`jittor.nn.layer_norm`."""

from functools import lru_cache
import math
import sys

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import dispatch_context, optional_kernel
from .higher_order import requested_by_torch_autograd


#: Rows at most this wide, when there are at least this many of them, go a
#: warp each in the forward and the input gradient; see `_warp_kernels`.
_WARP_ROW_LIMIT = 1024
_WARP_ROWS_MIN = 16

#: Blocks of the fused backward: each warp walks rows and leaves a partial row
#: of each parameter gradient. 128 matches sm_89 SM count while halving partial
#: buffer traffic compared to 256.
_FUSED_BLOCKS = 128


def _warp_warps_per_block(rows, hidden, backward):
    if rows <= 64:
        return 1
    if rows <= 256:
        return 2
    if backward and hidden > 512:
        return 4
    if rows < 1024:
        return 4
    return 8


def _warp_kernels(hidden, backward, wpb=8):
    """The forward and the fused backward with a warp per row.

    A block per row is mostly idle at these widths and pays its barriers for
    nothing. Here a lane keeps its values of the row in registers, both
    reductions are shuffles, and aligned float32 widths move float4 vectors so
    each tensor is read once.
    """
    per = -(-hidden // 32)
    vec4_n = hidden // 4
    vec4_per = -(-vec4_n // 32) if vec4_n > 0 else 1
    vec8_n = hidden // 8
    vec8_per = -(-vec8_n // 32) if vec8_n > 0 else 1
    threads = wpb * 32
    allsum = """
    __device__ __forceinline__ float jt_ln_allsum(float v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }
    """
    forward = f"""
    __global__ static void layer_norm_forward_warp(
            const in0_type* __restrict__ x, const in1_type* __restrict__ weight,
            const in2_type* __restrict__ bias, out0_type* __restrict__ y,
            out1_type* __restrict__ mean, out2_type* __restrict__ rstd,
            long long rows, float eps) {{
        long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const in0_type* xr = x + row * {hidden}LL;
        out0_type* yr = y + row * {hidden}LL;
        if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && ({hidden} % 4 == 0)
                && ((((size_t)x | (size_t)y) & 15u) == 0)) {{
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            float4* y4 = reinterpret_cast<float4*>(yr);
            bool wb_vec = (sizeof(in1_type) == 4 && sizeof(in2_type) == 4)
                          && ((((size_t)weight | (size_t)bias) & 15u) == 0);
            const float4* w4 = wb_vec ? reinterpret_cast<const float4*>(weight) : nullptr;
            const float4* b4 = wb_vec ? reinterpret_cast<const float4*>(bias) : nullptr;
            float4 cache[{vec4_per}];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 val = x4[v];
                    cache[i] = val;
                    sum += val.x + val.y + val.z + val.w;
                }}
            }}
            float m = jt_ln_allsum(sum) / {hidden}.0f;
            float sum_d = 0.0f;
            float var = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float dx = cache[i].x - m;
                    float dy = cache[i].y - m;
                    float dz = cache[i].z - m;
                    float dw = cache[i].w - m;
                    sum_d += dx + dy + dz + dw;
                    var += dx * dx + dy * dy + dz * dz + dw * dw;
                }}
            }}
            float dm = jt_ln_allsum(sum_d) / {hidden}.0f;
            m += dm;
            float v_mean = jt_ln_allsum(var) / {hidden}.0f - dm * dm;
            float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
            if (lane == 0) {{
                mean[row] = out1_type(m);
                rstd[row] = out2_type(r);
            }}
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 val = cache[i];
                    float4 wv, bv;
                    if (wb_vec) {{
                        wv = w4[v];
                        bv = b4[v];
                    }} else {{
                        int d = v * 4;
                        wv = make_float4(static_cast<float>(weight[d]),
                                         static_cast<float>(weight[d + 1]),
                                         static_cast<float>(weight[d + 2]),
                                         static_cast<float>(weight[d + 3]));
                        bv = make_float4(static_cast<float>(bias[d]),
                                         static_cast<float>(bias[d + 1]),
                                         static_cast<float>(bias[d + 2]),
                                         static_cast<float>(bias[d + 3]));
                    }}
                    float4 outv;
                    outv.x = (val.x - m) * r * wv.x + bv.x;
                    outv.y = (val.y - m) * r * wv.y + bv.y;
                    outv.z = (val.z - m) * r * wv.z + bv.z;
                    outv.w = (val.w - m) * r * wv.w + bv.w;
                    y4[v] = outv;
                }}
            }}
            return;
        }}
        if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && ({hidden} % 8 == 0)
                && ((((size_t)x | (size_t)y) & 15u) == 0)) {{
            constexpr int kV8 = {hidden} / 8;
            constexpr int kV8Per = (kV8 + 31) / 32;
            const uint4* x8 = reinterpret_cast<const uint4*>(xr);
            uint4* y8 = reinterpret_cast<uint4*>(yr);
            uint4 cache8[kV8Per > 0 ? kV8Per : 1];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < kV8Per; i++) {{
                int v = lane + i * 32;
                if (v < kV8) {{
                    uint4 raw = x8[v];
                    cache8[i] = raw;
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) sum += static_cast<float>(vp[k]);
                }}
            }}
            float m = jt_ln_allsum(sum) / {hidden}.0f;
            float sum_d = 0.0f, var = 0.0f;
            #pragma unroll
            for (int i = 0; i < kV8Per; i++) {{
                int v = lane + i * 32;
                if (v < kV8) {{
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&cache8[i]);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {{
                        float d = static_cast<float>(vp[k]) - m;
                        sum_d += d;
                        var += d * d;
                    }}
                }}
            }}
            float dm = jt_ln_allsum(sum_d) / {hidden}.0f;
            m += dm;
            float v_mean = jt_ln_allsum(var) / {hidden}.0f - dm * dm;
            float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
            if (lane == 0) {{
                mean[row] = out1_type(m);
                rstd[row] = out2_type(r);
            }}
            #pragma unroll
            for (int i = 0; i < kV8Per; i++) {{
                int v = lane + i * 32;
                if (v < kV8) {{
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&cache8[i]);
                    int base_d = v * 8;
                    out0_type out_arr[8];
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {{
                        out_arr[k] = out0_type(
                            (static_cast<float>(vp[k]) - m) * r
                            * static_cast<float>(weight[base_d + k])
                            + static_cast<float>(bias[base_d + k]));
                    }}
                    y8[v] = *reinterpret_cast<const uint4*>(out_arr);
                }}
            }}
            return;
        }}
        float cache[{per}];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            cache[i] = j < {hidden} ? static_cast<float>(xr[j]) : 0.0f;
            sum += cache[i];
        }}
        float m = jt_ln_allsum(sum) / {hidden}.0f;
        float sum_d = 0.0f;
        float var = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            float d = cache[i] - m;
            if (lane + i * 32 < {hidden}) {{
                sum_d += d;
                var += d * d;
            }}
        }}
        float dm = jt_ln_allsum(sum_d) / {hidden}.0f;
        m += dm;
        float v_mean = jt_ln_allsum(var) / {hidden}.0f - dm * dm;
        float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
        if (lane == 0) {{
            mean[row] = out1_type(m);
            rstd[row] = out2_type(r);
        }}
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden})
                yr[j] = out0_type((cache[i] - m) * r * static_cast<float>(weight[j])
                                  + static_cast<float>(bias[j]));
        }}
    }}
    """
    # The backward, fused: each warp takes rows `gridDim.x * wpb` apart and
    # keeps its lanes' share of parameter gradients in registers. Weight lives
    # in shared memory rather than per-thread registers so wide rows (e.g. 768)
    # stay at much higher occupancy. (No comments inside the source: `jt.code`
    # lifts the kernels out by their text.)
    backward_x = f"""
    __global__ static void layer_norm_backward_fused_vec4(
            const in3_type* __restrict__ grad_y, const in0_type* __restrict__ x,
            const in4_type* __restrict__ mean, const in5_type* __restrict__ rstd,
            const in1_type* __restrict__ weight, out0_type* __restrict__ grad_x,
            float* __restrict__ partial, long long rows) {{
        __shared__ __align__(16) float fold[{wpb}][{hidden}];
        __shared__ __align__(16) float sw[{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int j = threadIdx.x; j < {hidden}; j += {threads})
            sw[j] = static_cast<float>(weight[j]);
        __syncthreads();
        float4 acc_w[{vec4_per}], acc_b[{vec4_per}];
        #pragma unroll
        for (int i = 0; i < {vec4_per}; i++) {{
            acc_w[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc_b[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }}
        const float4* sw4 = reinterpret_cast<const float4*>(sw);
        for (long long row = (long long)blockIdx.x * {wpb} + warp; row < rows;
             row += (long long)gridDim.x * {wpb}) {{
            const float4* gr4 = reinterpret_cast<const float4*>(grad_y + row * {hidden}LL);
            const float4* xr4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
            float4* dr4 = reinterpret_cast<float4*>(grad_x + row * {hidden}LL);
            float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
            float4 gv[{vec4_per}], xhat[{vec4_per}];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 dy = gr4[v];
                    float4 xv = xr4[v];
                    float4 wv = sw4[v];
                    float4 xh = make_float4((xv.x - m) * r, (xv.y - m) * r,
                                            (xv.z - m) * r, (xv.w - m) * r);
                    float4 g = make_float4(dy.x * wv.x, dy.y * wv.y,
                                           dy.z * wv.z, dy.w * wv.w);
                    gv[i] = g;
                    xhat[i] = xh;
                    sum_g += g.x + g.y + g.z + g.w;
                    sum_gx += g.x * xh.x + g.y * xh.y + g.z * xh.z + g.w * xh.w;
                    acc_w[i].x += dy.x * xh.x;
                    acc_w[i].y += dy.y * xh.y;
                    acc_w[i].z += dy.z * xh.z;
                    acc_w[i].w += dy.w * xh.w;
                    acc_b[i].x += dy.x;
                    acc_b[i].y += dy.y;
                    acc_b[i].z += dy.z;
                    acc_b[i].w += dy.w;
                }}
            }}
            float mean_g = jt_ln_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_ln_allsum(sum_gx) / {hidden}.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 outv;
                    outv.x = r * (gv[i].x - mean_g - xhat[i].x * mean_gx);
                    outv.y = r * (gv[i].y - mean_g - xhat[i].y * mean_gx);
                    outv.z = r * (gv[i].z - mean_g - xhat[i].z * mean_gx);
                    outv.w = r * (gv[i].w - mean_g - xhat[i].w * mean_gx);
                    dr4[v] = outv;
                }}
            }}
        }}
        float4* f4 = reinterpret_cast<float4*>(fold[warp]);
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) f4[v] = pass ? acc_b[i] : acc_w[i];
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < {wpb}; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void layer_norm_backward_fused_vec8(
            const in3_type* __restrict__ grad_y, const in0_type* __restrict__ x,
            const in4_type* __restrict__ mean, const in5_type* __restrict__ rstd,
            const in1_type* __restrict__ weight, out0_type* __restrict__ grad_x,
            float* __restrict__ partial, long long rows) {{
        __shared__ float fold[{wpb}][{hidden}];
        __shared__ float sw[{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int j = threadIdx.x; j < {hidden}; j += {threads})
            sw[j] = static_cast<float>(weight[j]);
        __syncthreads();
        float acc_w[{vec8_per}][8], acc_b[{vec8_per}][8];
        #pragma unroll
        for (int i = 0; i < {vec8_per}; i++) {{
            #pragma unroll
            for (int k = 0; k < 8; k++) acc_w[i][k] = acc_b[i][k] = 0.0f;
        }}
        for (long long row = (long long)blockIdx.x * {wpb} + warp; row < rows;
             row += (long long)gridDim.x * {wpb}) {{
            const uint4* gr8 = reinterpret_cast<const uint4*>(grad_y + row * {hidden}LL);
            const uint4* xr8 = reinterpret_cast<const uint4*>(x + row * {hidden}LL);
            uint4* dr8 = reinterpret_cast<uint4*>(grad_x + row * {hidden}LL);
            float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
            float gv[{vec8_per}][8], xhat[{vec8_per}][8];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec8_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec8_n}) {{
                    uint4 rdy = gr8[v], rx = xr8[v];
                    const in3_type* dyp = reinterpret_cast<const in3_type*>(&rdy);
                    const in0_type* xp = reinterpret_cast<const in0_type*>(&rx);
                    int base_d = v * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {{
                        float dy = static_cast<float>(dyp[k]);
                        float xh = (static_cast<float>(xp[k]) - m) * r;
                        float g = dy * sw[base_d + k];
                        gv[i][k] = g;
                        xhat[i][k] = xh;
                        sum_g += g;
                        sum_gx += g * xh;
                        acc_w[i][k] += dy * xh;
                        acc_b[i][k] += dy;
                    }}
                }}
            }}
            float mean_g = jt_ln_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_ln_allsum(sum_gx) / {hidden}.0f;
            #pragma unroll
            for (int i = 0; i < {vec8_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec8_n}) {{
                    out0_type out8[8];
                    #pragma unroll
                    for (int k = 0; k < 8; k++)
                        out8[k] = out0_type(r * (gv[i][k] - mean_g - xhat[i][k] * mean_gx));
                    dr8[v] = *reinterpret_cast<const uint4*>(out8);
                }}
            }}
        }}
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {vec8_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec8_n}) {{
                    int base_d = v * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; k++)
                        fold[warp][base_d + k] = pass ? acc_b[i][k] : acc_w[i][k];
                }}
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < {wpb}; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void layer_norm_backward_fused(
            const in3_type* __restrict__ grad_y, const in0_type* __restrict__ x,
            const in4_type* __restrict__ mean, const in5_type* __restrict__ rstd,
            const in1_type* __restrict__ weight, out0_type* __restrict__ grad_x,
            float* __restrict__ partial, long long rows) {{
        __shared__ float fold[{wpb}][{hidden}];
        __shared__ float sw[{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int j = threadIdx.x; j < {hidden}; j += {threads})
            sw[j] = static_cast<float>(weight[j]);
        __syncthreads();
        float acc_w[{per}], acc_b[{per}];
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            acc_w[i] = acc_b[i] = 0.0f;
        }}
        for (long long row = (long long)blockIdx.x * {wpb} + warp; row < rows;
             row += (long long)gridDim.x * {wpb}) {{
            const in3_type* gr = grad_y + row * {hidden}LL;
            const in0_type* xr = x + row * {hidden}LL;
            float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
            float gv[{per}], xhat[{per}];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                bool in = j < {hidden};
                float dy = in ? static_cast<float>(gr[j]) : 0.0f;
                float xh = in ? (static_cast<float>(xr[j]) - m) * r : 0.0f;
                float g = in ? dy * sw[j] : 0.0f;
                gv[i] = g;
                xhat[i] = xh;
                sum_g += g;
                sum_gx += g * xh;
                acc_w[i] += dy * xh;
                acc_b[i] += dy;
            }}
            float mean_g = jt_ln_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_ln_allsum(sum_gx) / {hidden}.0f;
            out0_type* dr = grad_x + row * {hidden}LL;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden})
                    dr[j] = out0_type(r * (gv[i] - mean_g - xhat[i] * mean_gx));
            }}
        }}
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) fold[warp][j] = pass ? acc_b[i] : acc_w[i];
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < {wpb}; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void layer_norm_backward_finish(
            const float* __restrict__ partial, out1_type* __restrict__ grad_weight,
            out2_type* __restrict__ grad_bias, int parts) {{
        __shared__ float fold[2][8][33];
        int channel = blockIdx.x * 32 + threadIdx.x;
        float tw = 0.0f, tb = 0.0f;
        if (channel < {hidden}) {{
            for (int p = threadIdx.y; p < parts; p += 8) {{
                tw += partial[(long long)p * {hidden} + channel];
                tb += partial[(long long)(parts + p) * {hidden} + channel];
            }}
        }}
        fold[0][threadIdx.y][threadIdx.x] = tw;
        fold[1][threadIdx.y][threadIdx.x] = tb;
        __syncthreads();
        if (threadIdx.y || channel >= {hidden}) return;
        tw = tb = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {{
            tw += fold[0][k][threadIdx.x];
            tb += fold[1][k][threadIdx.x];
        }}
        grad_weight[channel] = out1_type(tw);
        grad_bias[channel] = out2_type(tb);
    }}
    """
    return allsum + (backward_x if backward else forward)


@lru_cache(maxsize=256)
def _layer_norm_cuda_sources(hidden, warp, blocks, fwd_wpb=8, bwd_wpb=8):
    """Cache immutable programs; each call still builds fresh operators.

    CodeOp's grouped VJP receives x, weight, bias, dout, mean and rstd.
    Its native gradient construction avoids Python Function callbacks
    and tape nodes without retaining an execution graph or a backward result.
    """
    if warp:
        header = '#include "core/executor.h"'
        forward = _warp_kernels(hidden, False, fwd_wpb) + f"""
        float eps = static_cast<float>(data["eps"]);
        long long rows = in0->num / {hidden};
        layer_norm_forward_warp<<<(unsigned)((rows + {fwd_wpb - 1}) / {fwd_wpb}), {fwd_wpb * 32}>>>(
            in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, rows, eps);
        CHECK(0 == cudaGetLastError());
        """
        backward = _warp_kernels(hidden, True, bwd_wpb) + f"""
        auto scratch = runtime_executor().alloc_temp(sizeof(float) * {2 * blocks * hidden});
        float* partial = static_cast<float*>(scratch.ptr);
        long long rows = in3->num / {hidden};
        if (sizeof(in3_type) == 4 && sizeof(in0_type) == 4 && sizeof(out0_type) == 4
                && ({hidden} % 4 == 0)
                && ((((size_t)in3_p | (size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
            layer_norm_backward_fused_vec4<<<{blocks}, {bwd_wpb * 32}>>>(
                in3_p, in0_p, in4_p, in5_p, in1_p, out0_p, partial, rows);
        }} else if (sizeof(in3_type) == 2 && sizeof(in0_type) == 2 && sizeof(out0_type) == 2
                && ({hidden} % 8 == 0)
                && ((((size_t)in3_p | (size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {{
            layer_norm_backward_fused_vec8<<<{blocks}, {bwd_wpb * 32}>>>(
                in3_p, in0_p, in4_p, in5_p, in1_p, out0_p, partial, rows);
        }} else {{
            layer_norm_backward_fused<<<{blocks}, {bwd_wpb * 32}>>>(
                in3_p, in0_p, in4_p, in5_p, in1_p, out0_p, partial, rows);
        }}
        layer_norm_backward_finish<<<{-(-hidden // 32)}, dim3(32, 8)>>>(
            partial, out1_p, out2_p, {blocks});
        CHECK(0 == cudaGetLastError());
        """
        # Scratch is owned by this backward invocation, through the same
        # allocator as other native kernels, rather than a saved output.
        return header, forward, backward

    threads = 32
    while threads < min(hidden, 256):
        threads *= 2
    tile_x = 32
    tile_y = 32 if hidden >= 32 else 8
    header = f"#include <{library_resource('cub', 'home')}cub/cub.cuh>"
    forward = f"""
    __global__ static void layer_norm_forward(
            const in0_type* x, const in1_type* weight,
            const in2_type* bias, out0_type* y,
            out1_type* mean, out2_type* rstd, int rows, float eps) {{
        typedef cub::BlockReduce<float, {threads}> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ float mean_shared;
        __shared__ float rstd_shared;
        int row = blockIdx.x;
        if (row >= rows) return;
        long long base = (long long)row * {hidden};
        constexpr int kPer = ({hidden} + {threads} - 1) / {threads};
        constexpr bool kCache = kPer <= 8;
        float cache[kCache ? kPer : 1];
        float local = 0.0f;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                cache[i] = static_cast<float>(x[base + j]);
                local += cache[i];
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x)
                local += static_cast<float>(x[base + j]);
        }}
        float reduced = BlockReduce(storage).Sum(local);
        if (threadIdx.x == 0) {{
            mean_shared = reduced / {hidden}.0f;
            mean[row] = out1_type(mean_shared);
        }}
        __syncthreads();

        float row_mean = mean_shared;
        local = 0.0f;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                float delta = cache[i] - row_mean;
                local += delta * delta;
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float delta = static_cast<float>(x[base + j]) - row_mean;
                local += delta * delta;
            }}
        }}
        __syncthreads();
        reduced = BlockReduce(storage).Sum(local);
        if (threadIdx.x == 0) {{
            rstd_shared = rsqrtf(
                reduced / {hidden}.0f + eps);
            rstd[row] = out2_type(rstd_shared);
        }}
        __syncthreads();

        float row_rstd = rstd_shared;
        int wi = 0;
        for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++wi) {{
            float xv = kCache ? cache[wi]
                              : static_cast<float>(x[base + j]);
            float normalized = (xv - row_mean) * row_rstd;
            y[base + j] = out0_type(
                normalized * static_cast<float>(weight[j])
                + static_cast<float>(bias[j]));
        }}
    }}
    float eps = static_cast<float>(data["eps"]);
    int rows = in0->num / {hidden};
    layer_norm_forward<<<rows, {threads}>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, rows, eps);
    CHECK(0 == cudaGetLastError());
    """
    backward = f"""
    __global__ static void layer_norm_backward_x(
            const in3_type* grad_y, const in0_type* x,
            const in4_type* mean, const in5_type* rstd,
            const in1_type* weight, out0_type* grad_x,
            int rows) {{
        typedef cub::BlockReduce<float, {threads}> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ float mean_g_shared;
        __shared__ float mean_gx_shared;
        int row = blockIdx.x;
        if (row >= rows) return;
        long long base = (long long)row * {hidden};
        float row_mean = static_cast<float>(mean[row]);
        float row_rstd = static_cast<float>(rstd[row]);
        constexpr int kPer = ({hidden} + {threads} - 1) / {threads};
        constexpr bool kCache = kPer <= 8;
        float g_cache[kCache ? kPer : 1];
        float xhat_cache[kCache ? kPer : 1];
        float local_g = 0.0f;
        float local_gx = 0.0f;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                g_cache[i] = g;
                xhat_cache[i] = xhat;
                local_g += g;
                local_gx += g * xhat;
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                local_g += g;
                local_gx += g * xhat;
            }}
        }}
        float reduced_g = BlockReduce(storage).Sum(local_g);
        if (threadIdx.x == 0)
            mean_g_shared = reduced_g / {hidden}.0f;
        __syncthreads();
        float reduced_gx = BlockReduce(storage).Sum(local_gx);
        if (threadIdx.x == 0)
            mean_gx_shared = reduced_gx / {hidden}.0f;
        __syncthreads();

        float mean_g = mean_g_shared;
        float mean_gx = mean_gx_shared;
        if (kCache) {{
            int wi = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++wi) {{
                grad_x[base + j] = out0_type(row_rstd * (
                    g_cache[wi] - mean_g - xhat_cache[wi] * mean_gx));
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                grad_x[base + j] = out0_type(row_rstd * (
                    g - mean_g - xhat * mean_gx));
            }}
        }}
    }}

    __global__ static void layer_norm_backward_affine(
            const in3_type* grad_y, const in0_type* x,
            const in4_type* mean, const in5_type* rstd,
            out1_type* grad_weight, out2_type* grad_bias,
            int rows) {{
        __shared__ float shared_weight[{tile_y}][{tile_x}];
        __shared__ float shared_bias[{tile_y}][{tile_x}];
        int channel = blockIdx.x * {tile_x} + threadIdx.x;
        float local_weight = 0.0f;
        float local_bias = 0.0f;
        if (channel < {hidden}) {{
            for (int row = threadIdx.y; row < rows;
                 row += {tile_y}) {{
                long long index = (long long)row * {hidden} + channel;
                float g = static_cast<float>(grad_y[index]);
                float normalized =
                    (static_cast<float>(x[index])
                     - static_cast<float>(mean[row]))
                    * static_cast<float>(rstd[row]);
                local_weight += g * normalized;
                local_bias += g;
            }}
        }}
        shared_weight[threadIdx.y][threadIdx.x] = local_weight;
        shared_bias[threadIdx.y][threadIdx.x] = local_bias;
        __syncthreads();
        for (int stride = {tile_y} / 2; stride > 0; stride >>= 1) {{
            if (threadIdx.y < stride) {{
                shared_weight[threadIdx.y][threadIdx.x] +=
                    shared_weight[threadIdx.y + stride][threadIdx.x];
                shared_bias[threadIdx.y][threadIdx.x] +=
                    shared_bias[threadIdx.y + stride][threadIdx.x];
            }}
            __syncthreads();
        }}
        if (threadIdx.y == 0 && channel < {hidden}) {{
            grad_weight[channel] =
                out1_type(shared_weight[0][threadIdx.x]);
            grad_bias[channel] =
                out2_type(shared_bias[0][threadIdx.x]);
        }}
    }}

    int rows = in3->num / {hidden};
    layer_norm_backward_x<<<rows, {threads}>>>(
        in3_p, in0_p, in4_p, in5_p, in1_p, out0_p, rows);
    layer_norm_backward_affine
        <<<({hidden} + {tile_x} - 1) / {tile_x},
           dim3({tile_x}, {tile_y})>>>(
        in3_p, in0_p, in4_p, in5_p, out1_p, out2_p, rows);
    CHECK(0 == cudaGetLastError());
    """
    return header, forward, backward


def _supports_layer_norm_training(x, normalized_shape, weight, bias, eps):
    if not (
        _output_requires_grad(x, weight, bias)
        and isinstance(weight, jt.Var)
        and isinstance(bias, jt.Var)
    ):
        return False
    dtype = x.dtype
    if dtype != weight.dtype or dtype != bias.dtype:
        return False
    if len(normalized_shape) != 1:
        return False
    shape = x.shape
    if not len(shape):
        return False
    hidden = shape[-1]
    if (normalized_shape[0] != hidden
            or weight.numel() != hidden
            or bias.numel() != hidden):
        return False
    for size in shape:
        if size <= 0:
            return False
    eps = float(eps)
    return eps > 0.0 and math.isfinite(eps)


@lru_cache(maxsize=256)
def _add_layer_norm_fwd_sources(hidden, warp, fwd_wpb=8):
    if warp:
        per = -(-hidden // 32)
        vec4_n = hidden // 4
        vec4_per = -(-vec4_n // 32) if vec4_n > 0 else 1
        header = '#include "core/executor.h"'
        src = f"""
        __device__ __forceinline__ float jt_aln_allsum(float v) {{
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            return v;
        }}
        __global__ static void add_layer_norm_forward_warp(
                const in0_type* __restrict__ a, const in1_type* __restrict__ b,
                const in2_type* __restrict__ weight, const in3_type* __restrict__ bias,
                out0_type* __restrict__ y, out1_type* __restrict__ s_out,
                out2_type* __restrict__ mean, out3_type* __restrict__ rstd,
                long long rows, float eps) {{
            long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            int lane = threadIdx.x & 31;
            if (row >= rows) return;
            const in0_type* ar = a + row * {hidden}LL;
            const in1_type* br = b + row * {hidden}LL;
            out0_type* yr = y + row * {hidden}LL;
            out1_type* sr = s_out + row * {hidden}LL;
            if (sizeof(in0_type) == 4 && sizeof(in1_type) == 4
                    && sizeof(out0_type) == 4 && sizeof(out1_type) == 4 && ({hidden} % 4 == 0)
                    && ((((size_t)a | (size_t)b | (size_t)y | (size_t)s_out) & 15u) == 0)) {{
                const float4* a4 = reinterpret_cast<const float4*>(ar);
                const float4* b4 = reinterpret_cast<const float4*>(br);
                float4* y4 = reinterpret_cast<float4*>(yr);
                float4* s4 = reinterpret_cast<float4*>(sr);
                bool wb_vec = (sizeof(in2_type) == 4 && sizeof(in3_type) == 4)
                              && ((((size_t)weight | (size_t)bias) & 15u) == 0);
                const float4* w4 = wb_vec ? reinterpret_cast<const float4*>(weight) : nullptr;
                const float4* bi4 = wb_vec ? reinterpret_cast<const float4*>(bias) : nullptr;
                float4 cache[{vec4_per}];
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) {{
                        float4 av = a4[v];
                        float4 bv = b4[v];
                        float4 sv = make_float4(av.x + bv.x, av.y + bv.y,
                                                av.z + bv.z, av.w + bv.w);
                        s4[v] = sv;
                        cache[i] = sv;
                        sum += sv.x + sv.y + sv.z + sv.w;
                    }}
                }}
                float m = jt_aln_allsum(sum) / {hidden}.0f;
                float sum_d = 0.0f, var = 0.0f;
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) {{
                        float dx = cache[i].x - m;
                        float dy = cache[i].y - m;
                        float dz = cache[i].z - m;
                        float dw = cache[i].w - m;
                        sum_d += dx + dy + dz + dw;
                        var += dx * dx + dy * dy + dz * dz + dw * dw;
                    }}
                }}
                float dm = jt_aln_allsum(sum_d) / {hidden}.0f;
                m += dm;
                float v_mean = jt_aln_allsum(var) / {hidden}.0f - dm * dm;
                float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
                if (lane == 0) {{
                    mean[row] = out2_type(m);
                    rstd[row] = out3_type(r);
                }}
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) {{
                        float4 val = cache[i];
                        float4 wv, biv;
                        if (wb_vec) {{
                            wv = w4[v];
                            biv = bi4[v];
                        }} else {{
                            int d = v * 4;
                            wv = make_float4(static_cast<float>(weight[d]),
                                             static_cast<float>(weight[d + 1]),
                                             static_cast<float>(weight[d + 2]),
                                             static_cast<float>(weight[d + 3]));
                            biv = make_float4(static_cast<float>(bias[d]),
                                              static_cast<float>(bias[d + 1]),
                                              static_cast<float>(bias[d + 2]),
                                              static_cast<float>(bias[d + 3]));
                        }}
                        float4 outv;
                        outv.x = (val.x - m) * r * wv.x + biv.x;
                        outv.y = (val.y - m) * r * wv.y + biv.y;
                        outv.z = (val.z - m) * r * wv.z + biv.z;
                        outv.w = (val.w - m) * r * wv.w + biv.w;
                        y4[v] = outv;
                    }}
                }}
                return;
            }}
            if (sizeof(in0_type) == 2 && sizeof(in1_type) == 2
                    && sizeof(out0_type) == 2 && sizeof(out1_type) == 2 && ({hidden} % 8 == 0)
                    && ((((size_t)a | (size_t)b | (size_t)y | (size_t)s_out) & 15u) == 0)) {{
                constexpr int kV8 = {hidden} / 8;
                constexpr int kV8Per = (kV8 + 31) / 32;
                const uint4* a8 = reinterpret_cast<const uint4*>(ar);
                const uint4* b8 = reinterpret_cast<const uint4*>(br);
                uint4* y8 = reinterpret_cast<uint4*>(yr);
                uint4* s8 = reinterpret_cast<uint4*>(sr);
                uint4 cache8[kV8Per > 0 ? kV8Per : 1];
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kV8Per; i++) {{
                    int v = lane + i * 32;
                    if (v < kV8) {{
                        uint4 ra = a8[v], rb = b8[v];
                        const in0_type* ap = reinterpret_cast<const in0_type*>(&ra);
                        const in1_type* bp = reinterpret_cast<const in1_type*>(&rb);
                        out1_type sv[8];
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {{
                            sv[k] = out1_type(static_cast<float>(ap[k]) + static_cast<float>(bp[k]));
                            sum += static_cast<float>(sv[k]);
                        }}
                        uint4 packed = *reinterpret_cast<const uint4*>(sv);
                        s8[v] = packed;
                        cache8[i] = packed;
                    }}
                }}
                float m = jt_aln_allsum(sum) / {hidden}.0f;
                float sum_d = 0.0f, var = 0.0f;
                #pragma unroll
                for (int i = 0; i < kV8Per; i++) {{
                    int v = lane + i * 32;
                    if (v < kV8) {{
                        const out1_type* vp = reinterpret_cast<const out1_type*>(&cache8[i]);
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {{
                            float d = static_cast<float>(vp[k]) - m;
                            sum_d += d;
                            var += d * d;
                        }}
                    }}
                }}
                float dm = jt_aln_allsum(sum_d) / {hidden}.0f;
                m += dm;
                float v_mean = jt_aln_allsum(var) / {hidden}.0f - dm * dm;
                float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
                if (lane == 0) {{
                    mean[row] = out2_type(m);
                    rstd[row] = out3_type(r);
                }}
                #pragma unroll
                for (int i = 0; i < kV8Per; i++) {{
                    int v = lane + i * 32;
                    if (v < kV8) {{
                        const out1_type* vp = reinterpret_cast<const out1_type*>(&cache8[i]);
                        int base_d = v * 8;
                        out0_type out_arr[8];
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {{
                            out_arr[k] = out0_type(
                                (static_cast<float>(vp[k]) - m) * r
                                * static_cast<float>(weight[base_d + k])
                                + static_cast<float>(bias[base_d + k]));
                        }}
                        y8[v] = *reinterpret_cast<const uint4*>(out_arr);
                    }}
                }}
                return;
            }}
            float cache[{per}];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) {{
                    out1_type sv = out1_type(static_cast<float>(ar[j]) + static_cast<float>(br[j]));
                    sr[j] = sv;
                    float fv = static_cast<float>(sv);
                    cache[i] = fv;
                    sum += fv;
                }} else {{
                    cache[i] = 0.0f;
                }}
            }}
            float m = jt_aln_allsum(sum) / {hidden}.0f;
            float sum_d = 0.0f, var = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                float d = cache[i] - m;
                if (lane + i * 32 < {hidden}) {{
                    sum_d += d;
                    var += d * d;
                }}
            }}
            float dm = jt_aln_allsum(sum_d) / {hidden}.0f;
            m += dm;
            float v_mean = jt_aln_allsum(var) / {hidden}.0f - dm * dm;
            float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
            if (lane == 0) {{
                mean[row] = out2_type(m);
                rstd[row] = out3_type(r);
            }}
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden})
                    yr[j] = out0_type((cache[i] - m) * r * static_cast<float>(weight[j])
                                      + static_cast<float>(bias[j]));
            }}
        }}
        float eps = static_cast<float>(data["eps"]);
        long long rows = in0->num / {hidden};
        add_layer_norm_forward_warp<<<(unsigned)((rows + {fwd_wpb - 1}) / {fwd_wpb}), {fwd_wpb * 32}>>>(
            in0_p, in1_p, in2_p, in3_p, out0_p, out1_p, out2_p, out3_p, rows, eps);
        CHECK(0 == cudaGetLastError());
        """
        return header, src

    threads = 32
    while threads < min(hidden, 256):
        threads *= 2
    header = f"#include <{library_resource('cub', 'home')}cub/cub.cuh>"
    src = f"""
    __global__ static void add_layer_norm_forward_block(
            const in0_type* __restrict__ a, const in1_type* __restrict__ b,
            const in2_type* __restrict__ weight, const in3_type* __restrict__ bias,
            out0_type* __restrict__ y, out1_type* __restrict__ s_out,
            out2_type* __restrict__ mean, out3_type* __restrict__ rstd,
            int rows, float eps) {{
        typedef cub::BlockReduce<float, {threads}> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ float mean_shared;
        __shared__ float rstd_shared;
        int row = blockIdx.x;
        if (row >= rows) return;
        long long base = (long long)row * {hidden};
        constexpr int kPer = ({hidden} + {threads} - 1) / {threads};
        constexpr bool kCache = kPer <= 8;
        float cache[kCache ? kPer : 1];
        float local = 0.0f;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                out1_type sv = out1_type(static_cast<float>(a[base + j])
                                         + static_cast<float>(b[base + j]));
                s_out[base + j] = sv;
                cache[i] = static_cast<float>(sv);
                local += cache[i];
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                out1_type sv = out1_type(static_cast<float>(a[base + j])
                                         + static_cast<float>(b[base + j]));
                s_out[base + j] = sv;
                local += static_cast<float>(sv);
            }}
        }}
        float total = BlockReduce(storage).Sum(local);
        if (threadIdx.x == 0) mean_shared = total / {hidden}.0f;
        __syncthreads();
        float row_mean = mean_shared;
        float local_var = 0.0f;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                float diff = cache[i] - row_mean;
                local_var += diff * diff;
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float diff = static_cast<float>(s_out[base + j]) - row_mean;
                local_var += diff * diff;
            }}
        }}
        float var_sum = BlockReduce(storage).Sum(local_var);
        if (threadIdx.x == 0) {{
            float rstd_val = rsqrtf(var_sum / {hidden}.0f + eps);
            mean[row] = out2_type(row_mean);
            rstd[row] = out3_type(rstd_val);
            rstd_shared = rstd_val;
        }}
        __syncthreads();
        float row_rstd = rstd_shared;
        if (kCache) {{
            int i = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                y[base + j] = out0_type(
                    (cache[i] - row_mean) * row_rstd
                    * static_cast<float>(weight[j])
                    + static_cast<float>(bias[j]));
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float normalized = (static_cast<float>(s_out[base + j]) - row_mean) * row_rstd;
                y[base + j] = out0_type(
                    normalized * static_cast<float>(weight[j])
                    + static_cast<float>(bias[j]));
            }}
        }}
    }}
    float eps = static_cast<float>(data["eps"]);
    int rows = in0->num / {hidden};
    add_layer_norm_forward_block<<<rows, {threads}>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, out1_p, out2_p, out3_p, rows, eps);
    CHECK(0 == cudaGetLastError());
    """
    return header, src


@lru_cache(maxsize=256)
def _add_layer_norm_bwd_sources(
        hidden, warp, blocks, bwd_wpb, has_grad_s, split_ab=False, native_abi=False):
    if native_abi:
        gy_t, gy_p, gy_v = "in1_type", "in1_p", "in1"
        if has_grad_s:
            gs_t, gs_p = "in2_type", "in2_p"
            s_t, m_t, r_t, w_t = "in3_type", "in4_type", "in5_type", "in0_type"
            s_p, m_p, r_p, w_p = "in3_p", "in4_p", "in5_p", "in0_p"
        else:
            gs_t, gs_p = "", ""
            s_t, m_t, r_t, w_t = "in2_type", "in3_type", "in4_type", "in0_type"
            s_p, m_p, r_p, w_p = "in2_p", "in3_p", "in4_p", "in0_p"
    else:
        gy_t, gy_p, gy_v = "in0_type", "in0_p", "in0"
        if has_grad_s:
            gs_t, gs_p = "in1_type", "in1_p"
            s_t, m_t, r_t, w_t = "in2_type", "in3_type", "in4_type", "in5_type"
            s_p, m_p, r_p, w_p = "in2_p", "in3_p", "in4_p", "in5_p"
        else:
            gs_t, gs_p = "", ""
            s_t, m_t, r_t, w_t = "in1_type", "in2_type", "in3_type", "in4_type"
            s_p, m_p, r_p, w_p = "in1_p", "in2_p", "in3_p", "in4_p"

    if has_grad_s:
        gs_param = f"const {gs_t}* __restrict__ grad_s, "
        gs_arg = f"{gs_p}, "
        gs_align = f" | (size_t){gs_p}"
        gs_t_check = f" && sizeof({gs_t}) == 4"
        gs_t2_check = f" && sizeof({gs_t}) == 2"
    else:
        gs_param = ""
        gs_arg = ""
        gs_align = ""
        gs_t_check = ""
        gs_t2_check = ""

    if split_ab and native_abi:
        gb_t, gb_p = "out1_type", "out1_p"
        gw_t, gw_p = "out2_type", "out2_p"
        gbias_t, gbias_p = "out3_type", "out3_p"
    else:
        gb_t, gb_p = "out3_type", "out3_p"
        gw_t, gw_p = "out1_type", "out1_p"
        gbias_t, gbias_p = "out2_type", "out2_p"

    if split_ab:
        gb_param = f"{gb_t}* __restrict__ grad_b, "
        gb_arg = f"{gb_p}, "
        gb_ptr = f"{gb_t}* drb = grad_b + row * {hidden}LL;"
        gb_write = f"drb[j] = {gb_t}(dxv);"
        gb_block_write = f"grad_b[base + j] = {gb_t}(dxv);"
    else:
        gb_param = ""
        gb_arg = ""
        gb_ptr = ""
        gb_write = ""
        gb_block_write = ""

    if warp:
        per = -(-hidden // 32)
        vec4_n = hidden // 4
        vec4_per = -(-vec4_n // 32) if vec4_n > 0 else 1
        vec8_n = hidden // 8
        vec8_per = -(-vec8_n // 32) if vec8_n > 0 else 1
        threads = bwd_wpb * 32
        gs_vec4_ptr = f"const float4* gsr4 = reinterpret_cast<const float4*>(grad_s + row * {hidden}LL);" if has_grad_s else ""
        gs_vec4_add = """
                    float4 gsv = gsr4[v];
                    outv.x += gsv.x; outv.y += gsv.y; outv.z += gsv.z; outv.w += gsv.w;
        """ if has_grad_s else ""
        gs_vec8_ptr = f"const uint4* gsr8 = reinterpret_cast<const uint4*>(grad_s + row * {hidden}LL);" if has_grad_s else ""
        gs_vec8_load = f"uint4 rgs = gsr8[v]; const {gs_t}* gsp = reinterpret_cast<const {gs_t}*>(&rgs);" if has_grad_s else ""
        gs_vec8_add = " + static_cast<float>(gsp[k])" if has_grad_s else ""
        gs_scalar_ptr = f"const {gs_t}* gsr = grad_s + row * {hidden}LL;" if has_grad_s else ""
        gs_scalar_add = " + static_cast<float>(gsr[j])" if has_grad_s else ""
        header = '#include "core/executor.h"'
        src = f"""
        __device__ __forceinline__ float jt_alnb_allsum(float v) {{
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            return v;
        }}
        __global__ static void add_ln_backward_fused_vec4(
                const {gy_t}* __restrict__ grad_y, {gs_param}
                const {s_t}* __restrict__ x, const {m_t}* __restrict__ mean,
                const {r_t}* __restrict__ rstd, const {w_t}* __restrict__ weight,
                out0_type* __restrict__ grad_x, float* __restrict__ partial, long long rows) {{
            __shared__ __align__(16) float fold[{bwd_wpb}][{hidden}];
            __shared__ __align__(16) float sw[{hidden}];
            int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            for (int j = threadIdx.x; j < {hidden}; j += {threads})
                sw[j] = static_cast<float>(weight[j]);
            __syncthreads();
            float4 acc_w[{vec4_per}], acc_b[{vec4_per}];
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                acc_w[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                acc_b[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }}
            const float4* sw4 = reinterpret_cast<const float4*>(sw);
            for (long long row = (long long)blockIdx.x * {bwd_wpb} + warp; row < rows;
                 row += (long long)gridDim.x * {bwd_wpb}) {{
                const float4* gr4 = reinterpret_cast<const float4*>(grad_y + row * {hidden}LL);
                const float4* xr4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
                {gs_vec4_ptr}
                float4* dr4 = reinterpret_cast<float4*>(grad_x + row * {hidden}LL);
                float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
                float4 gv[{vec4_per}], xhat[{vec4_per}];
                float sum_g = 0.0f, sum_gx = 0.0f;
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) {{
                        float4 dy = gr4[v];
                        float4 xv = xr4[v];
                        float4 wv = sw4[v];
                        float4 xh = make_float4((xv.x - m) * r, (xv.y - m) * r,
                                                (xv.z - m) * r, (xv.w - m) * r);
                        float4 g = make_float4(dy.x * wv.x, dy.y * wv.y,
                                               dy.z * wv.z, dy.w * wv.w);
                        gv[i] = g;
                        xhat[i] = xh;
                        sum_g += g.x + g.y + g.z + g.w;
                        sum_gx += g.x * xh.x + g.y * xh.y + g.z * xh.z + g.w * xh.w;
                        acc_w[i].x += dy.x * xh.x;
                        acc_w[i].y += dy.y * xh.y;
                        acc_w[i].z += dy.z * xh.z;
                        acc_w[i].w += dy.w * xh.w;
                        acc_b[i].x += dy.x;
                        acc_b[i].y += dy.y;
                        acc_b[i].z += dy.z;
                        acc_b[i].w += dy.w;
                    }}
                }}
                float mean_g = jt_alnb_allsum(sum_g) / {hidden}.0f;
                float mean_gx = jt_alnb_allsum(sum_gx) / {hidden}.0f;
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) {{
                        float4 outv;
                        outv.x = r * (gv[i].x - mean_g - xhat[i].x * mean_gx);
                        outv.y = r * (gv[i].y - mean_g - xhat[i].y * mean_gx);
                        outv.z = r * (gv[i].z - mean_g - xhat[i].z * mean_gx);
                        outv.w = r * (gv[i].w - mean_g - xhat[i].w * mean_gx);
                        {gs_vec4_add}
                        dr4[v] = outv;
                    }}
                }}
            }}
            float4* f4 = reinterpret_cast<float4*>(fold[warp]);
            #pragma unroll
            for (int pass = 0; pass < 2; pass++) {{
                #pragma unroll
                for (int i = 0; i < {vec4_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec4_n}) f4[v] = pass ? acc_b[i] : acc_w[i];
                }}
                __syncthreads();
                for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                    float t = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < {bwd_wpb}; k++) t += fold[k][j];
                    partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
                }}
                __syncthreads();
            }}
        }}
        __global__ static void add_ln_backward_fused_vec8(
                const {gy_t}* __restrict__ grad_y, {gs_param}
                const {s_t}* __restrict__ x, const {m_t}* __restrict__ mean,
                const {r_t}* __restrict__ rstd, const {w_t}* __restrict__ weight,
                out0_type* __restrict__ grad_x, float* __restrict__ partial, long long rows) {{
            __shared__ float fold[{bwd_wpb}][{hidden}];
            __shared__ float sw[{hidden}];
            int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            for (int j = threadIdx.x; j < {hidden}; j += {threads})
                sw[j] = static_cast<float>(weight[j]);
            __syncthreads();
            float acc_w[{vec8_per}][8], acc_b[{vec8_per}][8];
            #pragma unroll
            for (int i = 0; i < {vec8_per}; i++) {{
                #pragma unroll
                for (int k = 0; k < 8; k++) acc_w[i][k] = acc_b[i][k] = 0.0f;
            }}
            for (long long row = (long long)blockIdx.x * {bwd_wpb} + warp; row < rows;
                 row += (long long)gridDim.x * {bwd_wpb}) {{
                const uint4* gr8 = reinterpret_cast<const uint4*>(grad_y + row * {hidden}LL);
                const uint4* xr8 = reinterpret_cast<const uint4*>(x + row * {hidden}LL);
                {gs_vec8_ptr}
                uint4* dr8 = reinterpret_cast<uint4*>(grad_x + row * {hidden}LL);
                float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
                float gv[{vec8_per}][8], xhat[{vec8_per}][8];
                float sum_g = 0.0f, sum_gx = 0.0f;
                #pragma unroll
                for (int i = 0; i < {vec8_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec8_n}) {{
                        uint4 rdy = gr8[v], rx = xr8[v];
                        const {gy_t}* dyp = reinterpret_cast<const {gy_t}*>(&rdy);
                        const {s_t}* xp = reinterpret_cast<const {s_t}*>(&rx);
                        int base_d = v * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {{
                            float dy = static_cast<float>(dyp[k]);
                            float xh = (static_cast<float>(xp[k]) - m) * r;
                            float g = dy * sw[base_d + k];
                            gv[i][k] = g;
                            xhat[i][k] = xh;
                            sum_g += g;
                            sum_gx += g * xh;
                            acc_w[i][k] += dy * xh;
                            acc_b[i][k] += dy;
                        }}
                    }}
                }}
                float mean_g = jt_alnb_allsum(sum_g) / {hidden}.0f;
                float mean_gx = jt_alnb_allsum(sum_gx) / {hidden}.0f;
                #pragma unroll
                for (int i = 0; i < {vec8_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec8_n}) {{
                        {gs_vec8_load}
                        out0_type out8[8];
                        #pragma unroll
                        for (int k = 0; k < 8; k++)
                            out8[k] = out0_type(r * (gv[i][k] - mean_g - xhat[i][k] * mean_gx){gs_vec8_add});
                        dr8[v] = *reinterpret_cast<const uint4*>(out8);
                    }}
                }}
            }}
            #pragma unroll
            for (int pass = 0; pass < 2; pass++) {{
                #pragma unroll
                for (int i = 0; i < {vec8_per}; i++) {{
                    int v = lane + i * 32;
                    if (v < {vec8_n}) {{
                        int base_d = v * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; k++)
                            fold[warp][base_d + k] = pass ? acc_b[i][k] : acc_w[i][k];
                    }}
                }}
                __syncthreads();
                for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                    float t = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < {bwd_wpb}; k++) t += fold[k][j];
                    partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
                }}
                __syncthreads();
            }}
        }}
        __global__ static void add_ln_backward_fused(
                const {gy_t}* __restrict__ grad_y, {gs_param}
                const {s_t}* __restrict__ x, const {m_t}* __restrict__ mean,
                const {r_t}* __restrict__ rstd, const {w_t}* __restrict__ weight,
                out0_type* __restrict__ grad_x, {gb_param}float* __restrict__ partial, long long rows) {{
            __shared__ float fold[{bwd_wpb}][{hidden}];
            __shared__ float sw[{hidden}];
            int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            for (int j = threadIdx.x; j < {hidden}; j += {threads})
                sw[j] = static_cast<float>(weight[j]);
            __syncthreads();
            float acc_w[{per}], acc_b[{per}];
            #pragma unroll
            for (int i = 0; i < {per}; i++) acc_w[i] = acc_b[i] = 0.0f;
            for (long long row = (long long)blockIdx.x * {bwd_wpb} + warp; row < rows;
                 row += (long long)gridDim.x * {bwd_wpb}) {{
                const {gy_t}* gr = grad_y + row * {hidden}LL;
                const {s_t}* xr = x + row * {hidden}LL;
                {gs_scalar_ptr}
                float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
                float gv[{per}], xhat[{per}];
                float sum_g = 0.0f, sum_gx = 0.0f;
                #pragma unroll
                for (int i = 0; i < {per}; i++) {{
                    int j = lane + i * 32;
                    bool in = j < {hidden};
                    float dy = in ? static_cast<float>(gr[j]) : 0.0f;
                    float xh = in ? (static_cast<float>(xr[j]) - m) * r : 0.0f;
                    float g = in ? dy * sw[j] : 0.0f;
                    gv[i] = g;
                    xhat[i] = xh;
                    sum_g += g;
                    sum_gx += g * xh;
                    acc_w[i] += dy * xh;
                    acc_b[i] += dy;
                }}
                float mean_g = jt_alnb_allsum(sum_g) / {hidden}.0f;
                float mean_gx = jt_alnb_allsum(sum_gx) / {hidden}.0f;
                out0_type* dr = grad_x + row * {hidden}LL;
                {gb_ptr}
                #pragma unroll
                for (int i = 0; i < {per}; i++) {{
                    int j = lane + i * 32;
                    if (j < {hidden}) {{
                        float dxv = r * (gv[i] - mean_g - xhat[i] * mean_gx){gs_scalar_add};
                        dr[j] = out0_type(dxv);
                        {gb_write}
                    }}
                }}
            }}
            #pragma unroll
            for (int pass = 0; pass < 2; pass++) {{
                #pragma unroll
                for (int i = 0; i < {per}; i++) {{
                    int j = lane + i * 32;
                    if (j < {hidden}) fold[warp][j] = pass ? acc_b[i] : acc_w[i];
                }}
                __syncthreads();
                for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                    float t = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < {bwd_wpb}; k++) t += fold[k][j];
                    partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
                }}
                __syncthreads();
            }}
        }}
        __global__ static void add_ln_backward_finish(
                const float* __restrict__ partial, {gw_t}* __restrict__ grad_weight,
                {gbias_t}* __restrict__ grad_bias, int parts) {{
            __shared__ float fold[2][8][33];
            int channel = blockIdx.x * 32 + threadIdx.x;
            float tw = 0.0f, tb = 0.0f;
            if (channel < {hidden}) {{
                for (int p = threadIdx.y; p < parts; p += 8) {{
                    tw += partial[(long long)p * {hidden} + channel];
                    tb += partial[(long long)(parts + p) * {hidden} + channel];
                }}
            }}
            fold[0][threadIdx.y][threadIdx.x] = tw;
            fold[1][threadIdx.y][threadIdx.x] = tb;
            __syncthreads();
            if (threadIdx.y || channel >= {hidden}) return;
            tw = tb = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {{
                tw += fold[0][k][threadIdx.x];
                tb += fold[1][k][threadIdx.x];
            }}
            grad_weight[channel] = {gw_t}(tw);
            grad_bias[channel] = {gbias_t}(tb);
        }}
        auto scratch = runtime_executor().alloc_temp(sizeof(float) * {2 * blocks * hidden});
        float* partial = static_cast<float*>(scratch.ptr);
        long long rows = {gy_v}->num / {hidden};
        if ({0 if split_ab else 1} && sizeof({gy_t}) == 4 && sizeof({s_t}) == 4 && sizeof(out0_type) == 4{gs_t_check}
                && ({hidden} % 4 == 0)
                && ((((size_t){gy_p} | (size_t){s_p} | (size_t)out0_p{gs_align}) & 15u) == 0)) {{
            add_ln_backward_fused_vec4<<<{blocks}, {threads}>>>(
                {gy_p}, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, out0_p, partial, rows);
        }} else if ({0 if split_ab else 1} && sizeof({gy_t}) == 2 && sizeof({s_t}) == 2 && sizeof(out0_type) == 2{gs_t2_check}
                && ({hidden} % 8 == 0)
                && ((((size_t){gy_p} | (size_t){s_p} | (size_t)out0_p{gs_align}) & 15u) == 0)) {{
            add_ln_backward_fused_vec8<<<{blocks}, {threads}>>>(
                {gy_p}, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, out0_p, partial, rows);
        }} else {{
            add_ln_backward_fused<<<{blocks}, {threads}>>>(
                {gy_p}, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, out0_p, {gb_arg}partial, rows);
        }}
        add_ln_backward_finish<<<{-(-hidden // 32)}, dim3(32, 8)>>>(
            partial, {gw_p}, {gbias_p}, {blocks});
        CHECK(0 == cudaGetLastError());
        """
        return header, src

    threads = 32
    while threads < min(hidden, 256):
        threads *= 2
    tile_x = 32
    tile_y = 32 if hidden >= 32 else 8
    gs_block_add = " + static_cast<float>(grad_s[base + j])" if has_grad_s else ""
    header = f"#include <{library_resource('cub', 'home')}cub/cub.cuh>"
    src = f"""
    __global__ static void add_ln_block_bwd_x(
            const {gy_t}* __restrict__ grad_y, {gs_param}
            const {s_t}* __restrict__ x, const {m_t}* __restrict__ mean,
            const {r_t}* __restrict__ rstd, const {w_t}* __restrict__ weight,
            out0_type* __restrict__ grad_x, {gb_param}int rows) {{
        typedef cub::BlockReduce<float, {threads}> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ float sum_g_shared;
        __shared__ float sum_gx_shared;
        int row = blockIdx.x;
        if (row >= rows) return;
        long long base = (long long)row * {hidden};
        float row_mean = static_cast<float>(mean[row]);
        float row_rstd = static_cast<float>(rstd[row]);
        constexpr int kPer = ({hidden} + {threads} - 1) / {threads};
        constexpr bool kCache = kPer <= 8;
        float xhat_cache[kCache ? kPer : 1];
        float g_cache[kCache ? kPer : 1];
        float local_g = 0.0f, local_gx = 0.0f;
        if (kCache) {{
            int wi = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++wi) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                xhat_cache[wi] = xhat;
                g_cache[wi] = g;
                local_g += g;
                local_gx += g * xhat;
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                local_g += g;
                local_gx += g * xhat;
            }}
        }}
        float sum_g = BlockReduce(storage).Sum(local_g);
        if (threadIdx.x == 0) sum_g_shared = sum_g / {hidden}.0f;
        __syncthreads();
        float sum_gx = BlockReduce(storage).Sum(local_gx);
        if (threadIdx.x == 0) sum_gx_shared = sum_gx / {hidden}.0f;
        __syncthreads();
        float mean_g = sum_g_shared, mean_gx = sum_gx_shared;
        if (kCache) {{
            int wi = 0;
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++wi) {{
                float dxv = row_rstd * (g_cache[wi] - mean_g - xhat_cache[wi] * mean_gx){gs_block_add};
                grad_x[base + j] = out0_type(dxv);
                {gb_block_write}
            }}
        }} else {{
            for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                float xhat = (static_cast<float>(x[base + j]) - row_mean) * row_rstd;
                float g = static_cast<float>(grad_y[base + j]) * static_cast<float>(weight[j]);
                float dxv = row_rstd * (g - mean_g - xhat * mean_gx){gs_block_add};
                grad_x[base + j] = out0_type(dxv);
                {gb_block_write}
            }}
        }}
    }}
    __global__ static void add_ln_block_bwd_affine(
            const {gy_t}* __restrict__ grad_y, const {s_t}* __restrict__ x,
            const {m_t}* __restrict__ mean, const {r_t}* __restrict__ rstd,
            {gw_t}* __restrict__ grad_weight, {gbias_t}* __restrict__ grad_bias,
            int rows) {{
        __shared__ float shared_weight[{tile_y}][{tile_x}];
        __shared__ float shared_bias[{tile_y}][{tile_x}];
        int channel = blockIdx.x * {tile_x} + threadIdx.x;
        float local_weight = 0.0f, local_bias = 0.0f;
        if (channel < {hidden}) {{
            for (int row = threadIdx.y; row < rows; row += {tile_y}) {{
                long long index = (long long)row * {hidden} + channel;
                float g = static_cast<float>(grad_y[index]);
                float normalized = (static_cast<float>(x[index])
                                    - static_cast<float>(mean[row]))
                                   * static_cast<float>(rstd[row]);
                local_weight += g * normalized;
                local_bias += g;
            }}
        }}
        shared_weight[threadIdx.y][threadIdx.x] = local_weight;
        shared_bias[threadIdx.y][threadIdx.x] = local_bias;
        __syncthreads();
        for (int stride = {tile_y} / 2; stride > 0; stride >>= 1) {{
            if (threadIdx.y < stride) {{
                shared_weight[threadIdx.y][threadIdx.x] += shared_weight[threadIdx.y + stride][threadIdx.x];
                shared_bias[threadIdx.y][threadIdx.x] += shared_bias[threadIdx.y + stride][threadIdx.x];
            }}
            __syncthreads();
        }}
        if (threadIdx.y == 0 && channel < {hidden}) {{
            grad_weight[channel] = {gw_t}(shared_weight[0][threadIdx.x]);
            grad_bias[channel] = {gbias_t}(shared_bias[0][threadIdx.x]);
        }}
    }}
    int rows = {gy_v}->num / {hidden};
    add_ln_block_bwd_x<<<rows, {threads}>>>(
        {gy_p}, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, out0_p, {gb_arg}rows);
    add_ln_block_bwd_affine<<<({hidden} + {tile_x} - 1) / {tile_x}, dim3({tile_x}, {tile_y})>>>(
        {gy_p}, {s_p}, {m_p}, {r_p}, {gw_p}, {gbias_p}, rows);
    CHECK(0 == cudaGetLastError());
    """
    return header, src


@lru_cache(maxsize=256)
def _add_layer_norm_native_code_sources(hidden, warp, blocks, fwd_wpb, bwd_wpb, split_ab):
    header, fwd_src = _add_layer_norm_fwd_sources(hidden, warp, fwd_wpb)
    _, bwd_no_gs = _add_layer_norm_bwd_sources(
        hidden, warp, blocks, bwd_wpb, False, split_ab, native_abi=True)
    _, bwd_with_gs = _add_layer_norm_bwd_sources(
        hidden, warp, blocks, bwd_wpb, True, split_ab, native_abi=True)
    return header, fwd_src, bwd_no_gs, bwd_with_gs


@lru_cache(maxsize=64)
def _add_dropout_layer_norm_fwd_sources(hidden, fwd_wpb):
    vec4_n = hidden // 4
    vec4_per = -(-vec4_n // 32)
    per = -(-hidden // 32)
    header = "#include <stdint.h>"
    src = f"""
    __device__ __forceinline__ float jt_adln_allsum(float v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __global__ static void add_dropout_ln_fwd_warp(
            const float* __restrict__ a, const float* __restrict__ b,
            const float* __restrict__ weight, const float* __restrict__ bias,
            const in4_type* __restrict__ mask,
            float* __restrict__ y, float* __restrict__ s_out,
            float* __restrict__ mean, float* __restrict__ rstd,
            long long rows, float eps, float inv_keep) {{
        long long row = (long long)blockIdx.x * {fwd_wpb} + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const float* ar = a + row * {hidden}LL;
        const float* br = b + row * {hidden}LL;
        const in4_type* mr = mask + row * {hidden}LL;
        float* yr = y + row * {hidden}LL;
        float* sr = s_out + row * {hidden}LL;
        if (({hidden} % 4 == 0)
                && ((((size_t)a | (size_t)b | (size_t)y | (size_t)s_out | (size_t)weight | (size_t)bias) & 15u) == 0)
                && (((size_t)mask & 3u) == 0)) {{
            const float4* a4 = reinterpret_cast<const float4*>(ar);
            const float4* b4 = reinterpret_cast<const float4*>(br);
            const uchar4* m4 = reinterpret_cast<const uchar4*>(mr);
            const float4* w4 = reinterpret_cast<const float4*>(weight);
            const float4* bi4 = reinterpret_cast<const float4*>(bias);
            float4* y4 = reinterpret_cast<float4*>(yr);
            float4* s4 = reinterpret_cast<float4*>(sr);
            float4 cache[{vec4_per}];
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 av = a4[v];
                    float4 bv = b4[v];
                    uchar4 mv = m4[v];
                    float4 sv = make_float4(
                        av.x * (static_cast<float>(mv.x) * inv_keep) + bv.x,
                        av.y * (static_cast<float>(mv.y) * inv_keep) + bv.y,
                        av.z * (static_cast<float>(mv.z) * inv_keep) + bv.z,
                        av.w * (static_cast<float>(mv.w) * inv_keep) + bv.w);
                    s4[v] = sv;
                    cache[i] = sv;
                    sum += sv.x + sv.y + sv.z + sv.w;
                }}
            }}
            float m = jt_adln_allsum(sum) / {hidden}.0f;
            float sum_d = 0.0f, var = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float dx = cache[i].x - m, dy = cache[i].y - m;
                    float dz = cache[i].z - m, dw = cache[i].w - m;
                    sum_d += dx + dy + dz + dw;
                    var += dx * dx + dy * dy + dz * dz + dw * dw;
                }}
            }}
            float dm = jt_adln_allsum(sum_d) / {hidden}.0f;
            m += dm;
            float v_mean = jt_adln_allsum(var) / {hidden}.0f - dm * dm;
            float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
            if (lane == 0) {{ mean[row] = m; rstd[row] = r; }}
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 val = cache[i];
                    float4 wv = w4[v], biv = bi4[v];
                    y4[v] = make_float4(
                        (val.x - m) * r * wv.x + biv.x,
                        (val.y - m) * r * wv.y + biv.y,
                        (val.z - m) * r * wv.z + biv.z,
                        (val.w - m) * r * wv.w + biv.w);
                }}
            }}
            return;
        }}
        float cache[{per}];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden}) {{
                float sv = ar[j] * (static_cast<float>(mr[j]) * inv_keep) + br[j];
                sr[j] = sv;
                cache[i] = sv;
                sum += sv;
            }} else {{
                cache[i] = 0.0f;
            }}
        }}
        float m = jt_adln_allsum(sum) / {hidden}.0f;
        float sum_d = 0.0f, var = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden}) {{
                float d = cache[i] - m;
                sum_d += d;
                var += d * d;
            }}
        }}
        float dm = jt_adln_allsum(sum_d) / {hidden}.0f;
        m += dm;
        float v_mean = jt_adln_allsum(var) / {hidden}.0f - dm * dm;
        float r = rsqrtf((v_mean > 0.0f ? v_mean : 0.0f) + eps);
        if (lane == 0) {{ mean[row] = m; rstd[row] = r; }}
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden}) yr[j] = (cache[i] - m) * r * weight[j] + bias[j];
        }}
    }}
    float eps = static_cast<float>(data["eps"]);
    float inv_keep = static_cast<float>(data["inv_keep"]);
    long long rows = in0->num / {hidden};
    add_dropout_ln_fwd_warp<<<(unsigned)((rows + {fwd_wpb - 1}) / {fwd_wpb}), {fwd_wpb * 32}>>>(
        in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p, out3_p, rows, eps, inv_keep);
    CHECK(0 == cudaGetLastError());
    """
    return header, src


@lru_cache(maxsize=64)
def _add_dropout_layer_norm_bwd_sources(hidden, blocks, bwd_wpb, has_grad_s):
    vec4_n = hidden // 4
    vec4_per = -(-vec4_n // 32)
    per = -(-hidden // 32)
    threads = bwd_wpb * 32
    if has_grad_s:
        s_p, m_p, r_p, w_p, dm_p, dm_t = "in2_p", "in3_p", "in4_p", "in5_p", "in6_p", "in6_type"
        gs_param = "const float* __restrict__ grad_s, "
        gs_arg = "in1_p, "
        gs_v4_ptr = f"const float4* gsr4 = reinterpret_cast<const float4*>(grad_s + row * {hidden}LL);"
        gs_v4_add = "float4 gsv = gsr4[v]; outv.x += gsv.x; outv.y += gsv.y; outv.z += gsv.z; outv.w += gsv.w;"
        gs_sc_ptr = f"const float* gsr = grad_s + row * {hidden}LL;"
        gs_sc_add = " + gsr[j]"
        gs_al = " | (size_t)in1_p"
    else:
        s_p, m_p, r_p, w_p, dm_p, dm_t = "in1_p", "in2_p", "in3_p", "in4_p", "in5_p", "in5_type"
        gs_param = ""
        gs_arg = ""
        gs_v4_ptr = ""
        gs_v4_add = ""
        gs_sc_ptr = ""
        gs_sc_add = ""
        gs_al = ""
    header = '#include "core/executor.h"\n#include <stdint.h>'
    src = f"""
    __device__ __forceinline__ float jt_adlnb_allsum(float v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __global__ static void add_dropout_ln_bwd_fused_vec4(
            const float* __restrict__ grad_y, {gs_param}
            const float* __restrict__ x, const float* __restrict__ mean,
            const float* __restrict__ rstd, const float* __restrict__ weight,
            const {dm_t}* __restrict__ mask,
            float* __restrict__ grad_a, float* __restrict__ grad_b,
            float* __restrict__ partial, long long rows, float inv_keep) {{
        __shared__ __align__(16) float fold[{bwd_wpb}][{hidden}];
        __shared__ __align__(16) float sw[{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int j = threadIdx.x; j < {hidden}; j += {threads}) sw[j] = weight[j];
        __syncthreads();
        float4 acc_w[{vec4_per}], acc_b[{vec4_per}];
        #pragma unroll
        for (int i = 0; i < {vec4_per}; i++) {{
            acc_w[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc_b[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }}
        const float4* sw4 = reinterpret_cast<const float4*>(sw);
        for (long long row = (long long)blockIdx.x * {bwd_wpb} + warp; row < rows;
             row += (long long)gridDim.x * {bwd_wpb}) {{
            const float4* gr4 = reinterpret_cast<const float4*>(grad_y + row * {hidden}LL);
            const float4* xr4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
            const uchar4* mr4 = reinterpret_cast<const uchar4*>(mask + row * {hidden}LL);
            {gs_v4_ptr}
            float4* da4 = reinterpret_cast<float4*>(grad_a + row * {hidden}LL);
            float4* db4 = reinterpret_cast<float4*>(grad_b + row * {hidden}LL);
            float m = mean[row], r = rstd[row];
            float4 gv[{vec4_per}], xhat[{vec4_per}];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 dy = gr4[v], xv = xr4[v], wv = sw4[v];
                    float4 xh = make_float4((xv.x - m) * r, (xv.y - m) * r,
                                            (xv.z - m) * r, (xv.w - m) * r);
                    float4 g = make_float4(dy.x * wv.x, dy.y * wv.y,
                                           dy.z * wv.z, dy.w * wv.w);
                    gv[i] = g;
                    xhat[i] = xh;
                    sum_g += g.x + g.y + g.z + g.w;
                    sum_gx += g.x * xh.x + g.y * xh.y + g.z * xh.z + g.w * xh.w;
                    acc_w[i].x += dy.x * xh.x; acc_w[i].y += dy.y * xh.y;
                    acc_w[i].z += dy.z * xh.z; acc_w[i].w += dy.w * xh.w;
                    acc_b[i].x += dy.x; acc_b[i].y += dy.y;
                    acc_b[i].z += dy.z; acc_b[i].w += dy.w;
                }}
            }}
            float mean_g = jt_adlnb_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_adlnb_allsum(sum_gx) / {hidden}.0f;
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) {{
                    float4 outv = make_float4(
                        r * (gv[i].x - mean_g - xhat[i].x * mean_gx),
                        r * (gv[i].y - mean_g - xhat[i].y * mean_gx),
                        r * (gv[i].z - mean_g - xhat[i].z * mean_gx),
                        r * (gv[i].w - mean_g - xhat[i].w * mean_gx));
                    {gs_v4_add}
                    db4[v] = outv;
                    uchar4 mv = mr4[v];
                    da4[v] = make_float4(
                        outv.x * (static_cast<float>(mv.x) * inv_keep),
                        outv.y * (static_cast<float>(mv.y) * inv_keep),
                        outv.z * (static_cast<float>(mv.z) * inv_keep),
                        outv.w * (static_cast<float>(mv.w) * inv_keep));
                }}
            }}
        }}
        float4* f4 = reinterpret_cast<float4*>(fold[warp]);
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {vec4_per}; i++) {{
                int v = lane + i * 32;
                if (v < {vec4_n}) f4[v] = pass ? acc_b[i] : acc_w[i];
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < {bwd_wpb}; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void add_dropout_ln_bwd_fused_scalar(
            const float* __restrict__ grad_y, {gs_param}
            const float* __restrict__ x, const float* __restrict__ mean,
            const float* __restrict__ rstd, const float* __restrict__ weight,
            const {dm_t}* __restrict__ mask,
            float* __restrict__ grad_a, float* __restrict__ grad_b,
            float* __restrict__ partial, long long rows, float inv_keep) {{
        __shared__ float fold[{bwd_wpb}][{hidden}];
        __shared__ float sw[{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int j = threadIdx.x; j < {hidden}; j += {threads}) sw[j] = weight[j];
        __syncthreads();
        float acc_w[{per}], acc_b[{per}];
        #pragma unroll
        for (int i = 0; i < {per}; i++) acc_w[i] = acc_b[i] = 0.0f;
        for (long long row = (long long)blockIdx.x * {bwd_wpb} + warp; row < rows;
             row += (long long)gridDim.x * {bwd_wpb}) {{
            const float* gr = grad_y + row * {hidden}LL;
            const float* xr = x + row * {hidden}LL;
            const {dm_t}* mr = mask + row * {hidden}LL;
            {gs_sc_ptr}
            float* da = grad_a + row * {hidden}LL;
            float* db = grad_b + row * {hidden}LL;
            float m = mean[row], r = rstd[row];
            float gv[{per}], xhat[{per}];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) {{
                    float dy = gr[j];
                    float xh = (xr[j] - m) * r;
                    float g = dy * sw[j];
                    gv[i] = g; xhat[i] = xh;
                    sum_g += g; sum_gx += g * xh;
                    acc_w[i] += dy * xh; acc_b[i] += dy;
                }}
            }}
            float mean_g = jt_adlnb_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_adlnb_allsum(sum_gx) / {hidden}.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) {{
                    float dxv = r * (gv[i] - mean_g - xhat[i] * mean_gx){gs_sc_add};
                    db[j] = dxv;
                    da[j] = dxv * (static_cast<float>(mr[j]) * inv_keep);
                }}
            }}
        }}
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) fold[warp][j] = pass ? acc_b[i] : acc_w[i];
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += {threads}) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < {bwd_wpb}; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void add_dropout_ln_bwd_finish(
            const float* __restrict__ partial, float* __restrict__ grad_w,
            float* __restrict__ grad_b, int blocks) {{
        __shared__ float sw[8][32], sb[8][32];
        int ch = blockIdx.x * 32 + threadIdx.x;
        float tw = 0.0f, tb = 0.0f;
        if (ch < {hidden}) {{
            for (int b = threadIdx.y; b < blocks; b += 8) {{
                tw += partial[(long long)b * {hidden} + ch];
                tb += partial[(long long)(blocks + b) * {hidden} + ch];
            }}
        }}
        sw[threadIdx.y][threadIdx.x] = tw;
        sb[threadIdx.y][threadIdx.x] = tb;
        __syncthreads();
        for (int s = 4; s > 0; s >>= 1) {{
            if (threadIdx.y < s) {{
                sw[threadIdx.y][threadIdx.x] += sw[threadIdx.y + s][threadIdx.x];
                sb[threadIdx.y][threadIdx.x] += sb[threadIdx.y + s][threadIdx.x];
            }}
            __syncthreads();
        }}
        if (threadIdx.y == 0 && ch < {hidden}) {{
            grad_w[ch] = sw[0][threadIdx.x];
            grad_b[ch] = sb[0][threadIdx.x];
        }}
    }}
    auto scratch = runtime_executor().alloc_temp(sizeof(float) * {2 * blocks * hidden});
    float* partial = static_cast<float*>(scratch.ptr);
    long long rows = in0->num / {hidden};
    float inv_keep = static_cast<float>(data["inv_keep"]);
    if (({hidden} % 4 == 0)
            && ((((size_t)in0_p | (size_t){s_p} | (size_t)out0_p | (size_t)out3_p{gs_al}) & 15u) == 0)
            && (((size_t){dm_p} & 3u) == 0)) {{
        add_dropout_ln_bwd_fused_vec4<<<{blocks}, {threads}>>>(
            in0_p, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, {dm_p}, out0_p, out3_p, partial, rows, inv_keep);
    }} else {{
        add_dropout_ln_bwd_fused_scalar<<<{blocks}, {threads}>>>(
            in0_p, {gs_arg}{s_p}, {m_p}, {r_p}, {w_p}, {dm_p}, out0_p, out3_p, partial, rows, inv_keep);
    }}
    add_dropout_ln_bwd_finish<<<{-(-hidden // 32)}, dim3(32, 8)>>>(
        partial, out1_p, out2_p, {blocks});
    CHECK(0 == cudaGetLastError());
    """
    return header, src


def _has_retained_or_hook(v):
    if (getattr(v, "_backward_hooks", None)
            or getattr(v, "_jittor_gradient_hooks", None)
            or getattr(v, "_retains_grad", False)
            or getattr(v, "retains_grad", False)
            or getattr(v, "_torch_retains_grad", False)):
        return True
    return _is_ptr_retained(v.var_ptr)


def _match_dropout_mul_f32(var, shape, device_id):
    """Match ``src * (mask.cast('float32') * inv_keep).stop_grad()`` emitted by F.dropout."""
    if (var.is_finished or var._producer_op() != "binary.multiply"
            or var.is_backward_leaf or _has_retained_or_hook(var)):
        return None
    ins = var._inputs()
    if len(ins) != 2:
        return None
    for idx_ks in (1, 0):
        ks = ins[idx_ks]
        src = ins[1 - idx_ks]
        if (ks.is_finished or not ks.is_stop_grad()
                or ks._producer_op() != "binary.multiply"
                or _jittor_dtype_name(ks.dtype) != "float32"):
            continue
        if (src.shape != shape or _jittor_dtype_name(src.dtype) != "float32"
                or src.placement_backend != 1 or src.device_id != device_id
                or not src._storage_is_contiguous()):
            continue
        k_ins = ks._inputs()
        if len(k_ins) != 2:
            continue
        for c_i in (0, 1):
            cast_v = k_ins[c_i]
            sc_v = k_ins[1 - c_i]
            if (cast_v.is_finished or cast_v._producer_op() != "unary.cast"
                    or _jittor_dtype_name(cast_v.dtype) != "float32"):
                continue
            sc_cur = sc_v
            for _ in range(4):
                if not sc_cur.is_finished and sc_cur._producer_op() in ("broadcast_to", "reshape", "clone"):
                    s_in = sc_cur._inputs()
                    if len(s_in) == 1:
                        sc_cur = s_in[0]
                        continue
                break
            inv_keep = jt.core._pending_host_scalar(sc_cur)
            if inv_keep is None:
                continue
            inv_keep = float(inv_keep)
            if not (inv_keep > 0.0 and math.isfinite(inv_keep)):
                continue
            m_ins = cast_v._inputs()
            if len(m_ins) != 1:
                continue
            mask = m_ins[0]
            if (mask.shape == shape
                    and _jittor_dtype_name(mask.dtype) in ("bool", "uint8")
                    and mask.placement_backend == 1 and mask.device_id == device_id
                    and mask._storage_is_contiguous()
                    and mask.is_stop_grad()):
                return src, mask, inv_keep
    return None


def _is_ptr_retained(ptr):
    mod = sys.modules.get("jittor.compat.torch.tensor_state")
    if mod is None:
        return False
    try:
        retained = mod.get_tensor_state(jt).retained
        if retained:
            for tensor in retained.values():
                if tensor.var_ptr == ptr:
                    return True
    except (AttributeError, ReferenceError, RuntimeError):
        pass
    return False


@lru_cache(maxsize=256)
def _add_layer_norm_training_cls(hidden, a_dtype, b_dtype, s_dtype, out_dtype, param_dtype, eps):
    split_ab = a_dtype != b_dtype
    # Both jt.code entry points copy the scalar data into a native map.
    data_eps = {"eps": eps}

    class AddLayerNormTrainingCUDA(jt.Function):
        def __init__(self, inv_keep=0.0, dropout_out_ptr=None, *, checked_rows=None):
            super().__init__()
            self._inv_keep = float(inv_keep)
            self._dropout_out_ptr = dropout_out_ptr
            self._checked_rows = checked_rows

        def execute(self, a, b, weight, bias, drop_mask=None, dropout_out=None):
            # Only the fused matcher has already checked every input's layout.
            rows = self._checked_rows
            if rows is None:
                if not a._storage_is_contiguous():
                    a = a.contiguous()
                if not b._storage_is_contiguous():
                    b = b.contiguous()
                if not weight._storage_is_contiguous():
                    weight = weight.contiguous()
                if not bias._storage_is_contiguous():
                    bias = bias.contiguous()
                if drop_mask is not None and not drop_mask._storage_is_contiguous():
                    drop_mask = drop_mask.contiguous()
                rows = a.numel() // hidden
            shape = a.shape
            self.warp = hidden <= _WARP_ROW_LIMIT and rows >= _WARP_ROWS_MIN
            fwd_wpb = _warp_warps_per_block(rows, hidden, False) if self.warp else 8
            if drop_mask is not None:
                header, fwd_src = _add_dropout_layer_norm_fwd_sources(hidden, fwd_wpb)
                y, s_out, mean, rstd = jt.code(
                    [shape, shape, (rows,), (rows,)],
                    ["float32", "float32", "float32", "float32"],
                    [a, b, weight, bias, drop_mask],
                    cuda_header=header,
                    cuda_src=fwd_src,
                    data={"eps": eps, "inv_keep": self._inv_keep},
                )
                # Do NOT save dropout_out VarHolder so weak_sync never materializes it.
                self.saved = (s_out, mean, rstd, weight, drop_mask)
                return y, s_out
            header, fwd_src = _add_layer_norm_fwd_sources(hidden, self.warp, fwd_wpb)
            y, s_out, mean, rstd = jt.code(
                [shape, shape, (rows,), (rows,)],
                [out_dtype, s_dtype, "float32", "float32"],
                [a, b, weight, bias],
                cuda_header=header,
                cuda_src=fwd_src,
                data=data_eps,
            )
            self.saved = (s_out, mean, rstd, weight, None)
            return y, s_out

        def grad(self, grad_y, grad_s):
            s_out, mean, rstd, weight, drop_mask = self.saved
            has_dropout_out = self._dropout_out_ptr is not None
            if grad_y is None and grad_s is None:
                if drop_mask is not None:
                    return (None, None, None, None, None, None) if has_dropout_out else (None, None, None, None, None)
                return (None, None, None, None)
            bypass_observed = (
                drop_mask is not None and has_dropout_out
                and (jt.core._any_active_grad_target_ptrs([self._dropout_out_ptr])
                     or _is_ptr_retained(self._dropout_out_ptr))
            )
            if grad_y is None:
                if drop_mask is not None:
                    gs = grad_s if _jittor_dtype_name(grad_s.dtype) == "float32" else grad_s.cast("float32")
                    if bypass_observed:
                        return None, gs, None, None, None, gs
                    ga = gs * (drop_mask.cast("float32") * self._inv_keep)
                    if has_dropout_out:
                        return ga, gs, None, None, None, None
                    return ga, gs, None, None, None
                gs_dtype = _jittor_dtype_name(grad_s.dtype)
                ga = grad_s if gs_dtype == a_dtype else grad_s.cast(a_dtype)
                gb = ga if not split_ab else (
                    grad_s if gs_dtype == b_dtype else grad_s.cast(b_dtype)
                )
                return ga, gb, None, None
            dy_dtype = grad_y.dtype
            if ((out_dtype != s_dtype or dy_dtype != s_out.dtype)
                    and _jittor_dtype_name(dy_dtype) != out_dtype):
                grad_y = grad_y.cast(out_dtype)
            if not grad_y._storage_is_contiguous():
                grad_y = grad_y.contiguous()
            rows = mean.shape[0]
            bwd_wpb = _warp_warps_per_block(rows, hidden, True) if self.warp else 8
            blocks = min(_FUSED_BLOCKS, -(-rows // bwd_wpb)) if self.warp else 0
            has_gs = grad_s is not None
            if drop_mask is not None:
                if has_gs:
                    if _jittor_dtype_name(grad_s.dtype) != "float32":
                        grad_s = grad_s.cast("float32")
                    if not grad_s._storage_is_contiguous():
                        grad_s = grad_s.contiguous()
                if bypass_observed:
                    inputs_ln = [grad_y, grad_s, s_out, mean, rstd, weight] if has_gs else [grad_y, s_out, mean, rstd, weight]
                    header, bwd_src = _add_layer_norm_bwd_sources(
                        hidden, self.warp, blocks, bwd_wpb, has_gs, False)
                    grad_ab, grad_w, grad_bias = jt.code(
                        [s_out.shape, weight.shape, weight.shape],
                        ["float32", "float32", "float32"],
                        inputs_ln,
                        cuda_header=header,
                        cuda_src=bwd_src,
                    )
                    return None, grad_ab, grad_w, grad_bias, None, grad_ab
                inputs = (
                    [grad_y, grad_s, s_out, mean, rstd, weight, drop_mask]
                    if has_gs else
                    [grad_y, s_out, mean, rstd, weight, drop_mask]
                )
                header, bwd_src = _add_dropout_layer_norm_bwd_sources(
                    hidden, blocks, bwd_wpb, has_gs)
                grad_a, grad_w, grad_bias, grad_b = jt.code(
                    [s_out.shape, weight.shape, weight.shape, s_out.shape],
                    ["float32", "float32", "float32", "float32"],
                    inputs,
                    cuda_header=header,
                    cuda_src=bwd_src,
                    data={"inv_keep": self._inv_keep},
                )
                if has_dropout_out:
                    return grad_a, grad_b, grad_w, grad_bias, None, None
                return grad_a, grad_b, grad_w, grad_bias, None
            if has_gs:
                if _jittor_dtype_name(grad_s.dtype) != s_dtype:
                    grad_s = grad_s.cast(s_dtype)
                if not grad_s._storage_is_contiguous():
                    grad_s = grad_s.contiguous()
                inputs = [grad_y, grad_s, s_out, mean, rstd, weight]
            else:
                inputs = [grad_y, s_out, mean, rstd, weight]
            header, bwd_src = _add_layer_norm_bwd_sources(
                hidden, self.warp, blocks, bwd_wpb, has_gs, split_ab)
            if split_ab:
                grad_a, grad_w, grad_bias, grad_b = jt.code(
                    [s_out.shape, weight.shape, weight.shape, s_out.shape],
                    [a_dtype, param_dtype, param_dtype, b_dtype],
                    inputs,
                    cuda_header=header,
                    cuda_src=bwd_src,
                )
                return grad_a, grad_b, grad_w, grad_bias
            grad_ab, grad_w, grad_bias = jt.code(
                [s_out.shape, weight.shape, weight.shape],
                [a_dtype, param_dtype, param_dtype],
                inputs,
                cuda_header=header,
                cuda_src=bwd_src,
            )
            return grad_ab, grad_ab, grad_w, grad_bias

    return AddLayerNormTrainingCUDA


def _try_fused_add_layer_norm_cuda(x, weight, bias, eps, *, out_dtype=None):
    if requested_by_torch_autograd():
        return None
    if jt.flags.no_grad or jt.flags.amp_reg:
        return None
    if (x._producer_op() != "binary.add" or not jt.core._can_replace_pending_var_training(x)
            or getattr(x, "_backward_hooks", None)):
        return None
    numel = x.numel()
    if numel < 16384 and jt.flags.keep_graph != 2:
        return None
    # The normal training entry also serves legacy backends. Only explicit,
    # co-located CUDA placements make the second dispatch query redundant.
    dev_id = x.device_id
    if not (x.placement_backend == weight.placement_backend == bias.placement_backend == 1
            and dev_id >= 0 and dev_id == weight.device_id == bias.device_id):
        if dispatch_context(x, weight, bias).backend != "cuda":
            return None
    ins = x._inputs()
    if len(ins) != 2:
        return None
    a, b = ins
    shape = x.shape
    if (a.shape != shape or b.shape != shape
            or not a._storage_is_contiguous() or not b._storage_is_contiguous()
            or not weight._storage_is_contiguous() or not bias._storage_is_contiguous()
            or (a.is_stop_grad() and b.is_stop_grad())):
        return None
    dtype = x.dtype
    s_dtype = _jittor_dtype_name(dtype)
    if s_dtype not in ("float32", "bfloat16", "float16"):
        return None
    ad, bd, wd, bias_dt = a.dtype, b.dtype, weight.dtype, bias.dtype
    if ad == bd == wd == bias_dt == dtype:
        a_dtype = b_dtype = param_dtype = s_dtype
    else:
        a_dtype = _jittor_dtype_name(ad)
        b_dtype = _jittor_dtype_name(bd)
        param_dtype = _jittor_dtype_name(wd)
        if (a_dtype not in ("float32", "bfloat16", "float16")
                or b_dtype not in ("float32", "bfloat16", "float16")
                or _jittor_dtype_name(bias_dt) != param_dtype):
            return None
    hidden = shape[-1]
    rows = numel // hidden
    eff_out = out_dtype or s_dtype
    # Fuse upstream F.dropout (src * (mask.cast(f32) * inv_keep)) into Add+LayerNorm.
    if (a_dtype == "float32" and b_dtype == "float32" and s_dtype == "float32"
            and eff_out == "float32" and param_dtype == "float32"
            and hidden <= _WARP_ROW_LIMIT and (hidden & 3) == 0
            and rows >= _WARP_ROWS_MIN):
        for branch, residual in ((a, b), (b, a)):
            dm = _match_dropout_mul_f32(branch, shape, dev_id)
            if dm is not None:
                src, mask, inv_keep = dm
                cls = _add_layer_norm_training_cls(
                    hidden, a_dtype, b_dtype, s_dtype, eff_out, param_dtype, float(eps))
                fn = cls(inv_keep, int(branch.var_ptr), checked_rows=rows)
                y, s_new = fn._run_call(src, residual, weight, bias, mask, branch)
                return y if jt.core._replace_pending_var_training(x, s_new) else None
    # Native C++ CodeOp multi-output backward avoids Python Function/tape overhead.
    warp = hidden <= _WARP_ROW_LIMIT and rows >= _WARP_ROWS_MIN
    fwd_wpb = _warp_warps_per_block(rows, hidden, False) if warp else 8
    bwd_wpb = _warp_warps_per_block(rows, hidden, True) if warp else 8
    blocks = min(_FUSED_BLOCKS, -(-rows // bwd_wpb)) if warp else 0
    split_ab = a_dtype != b_dtype
    header, fwd_src, bwd_no_gs, bwd_with_gs = _add_layer_norm_native_code_sources(
        hidden, warp, blocks, fwd_wpb, bwd_wpb, split_ab)
    code_data = {
        "eps": float(eps),
        "multi_grad": 1,
        "multi_grad_output": 0,
        "multi_grad_aux_output": 1,
        "multi_grad_aux_only_passthrough_mask": 0b0011,
        "multi_grad_input_count": 4,
        "multi_grad_read_inputs_mask": 0b0100,
        "multi_grad_read_outputs_mask": 0b1110,
        "multi_grad_normalize_douts": 1,
    }
    if not split_ab:
        code_data["multi_grad_share_out0_to_in1"] = 1
    y, s_new, _, _ = jt.code(
        [shape, shape, (rows,), (rows,)],
        [eff_out, s_dtype, "float32", "float32"],
        [a, b, weight, bias],
        cuda_header=header,
        cuda_src=fwd_src,
        cuda_grad_src=[bwd_no_gs, bwd_with_gs],
        data=code_data,
    )
    if jt.core._replace_pending_var_training(x, s_new):
        return y
    return None


def _supports_add_layer_norm_amp(x, normalized_shape, weight, bias, eps):
    if not (
        _output_requires_grad(x, weight, bias)
        and isinstance(weight, jt.Var)
        and isinstance(bias, jt.Var)
        and len(normalized_shape) == 1
    ):
        return False
    in_dt = _jittor_dtype_name(x.dtype)
    if in_dt not in ("float16", "bfloat16"):
        return False
    if _jittor_dtype_name(weight.dtype) != "float32" or _jittor_dtype_name(bias.dtype) != "float32":
        return False
    shape = x.shape
    if not len(shape):
        return False
    hidden = shape[-1]
    if normalized_shape[0] != hidden or weight.numel() != hidden or bias.numel() != hidden:
        return False
    for size in shape:
        if size <= 0:
            return False
    eps_v = float(eps)
    return eps_v > 0.0 and math.isfinite(eps_v)


@optional_kernel("nn.add_layer_norm.amp_training", "cuda",
                 supports=_supports_add_layer_norm_amp)
def _add_layer_norm_amp_cuda(x, normalized_shape, weight, bias, eps):
    return _try_fused_add_layer_norm_cuda(x, weight, bias, eps, out_dtype="float32")


class LayerNormTrainingCUDA(jt.Function):
    def __init__(self, shape, rows, hidden, header, forward, backward, eps):
        self._shape = shape
        self._rows = rows
        self._hidden = hidden
        self._header = header
        self._forward = forward
        self._backward = backward
        self._eps = eps

    def _run_call(self, *inputs):
        self._saved_inputs = tuple(
            jt.ops.reshape(value, value.shape) if isinstance(value, jt.Var) else value
            for value in inputs
        )
        return super()._run_call(*inputs)

    def execute(self, x_in, weight_in, bias_in, eps_in):
        y, mean, rstd = jt.code(
            [self._shape, (self._rows,), (self._rows,)],
            [x_in.dtype, "float32", "float32"],
            [x_in, weight_in, bias_in],
            cuda_header=self._header,
            cuda_src=self._forward,
            data={"eps": float(eps_in)},
        )
        self.saved = (*self._saved_inputs, mean, rstd)
        return y

    def grad(self, grad_y):
        x_in, weight_in, bias_in, _eps_in, mean, rstd = self.saved
        if requested_by_torch_autograd():
            # Recompute row statistics through differentiable primitives for
            # the retained graph. The ordinary path below still launches the
            # fused backward source unchanged.
            xr = x_in.reshape((self._rows, self._hidden))
            gr = grad_y.reshape((self._rows, self._hidden))
            row_mean = jt.mean(xr, dim=1, keepdims=True)
            row_rstd = jt.rsqrt(
                jt.mean((xr - row_mean) * (xr - row_mean), dim=1, keepdims=True) + self._eps
            )
            xhat = (xr - row_mean) * row_rstd
            weighted = gr * weight_in.reshape((1, self._hidden))
            mean_g = jt.mean(weighted, dim=1, keepdims=True)
            mean_gx = jt.mean(weighted * xhat, dim=1, keepdims=True)
            dx = (row_rstd * (weighted - mean_g - xhat * mean_gx)).reshape(self._shape)
            dw = (gr * xhat).sum(0).reshape(weight_in.shape)
            db = gr.sum(0).reshape(bias_in.shape)
            return dx, dw, db, None
        if grad_y.dtype != x_in.dtype:
            grad_y = grad_y.cast(x_in.dtype)
        if not grad_y._storage_is_contiguous():
            grad_y = grad_y.contiguous()
        outputs = jt.code(
            [self._shape, weight_in.shape, bias_in.shape],
            [x_in.dtype, weight_in.dtype, bias_in.dtype],
            [x_in, weight_in, bias_in, grad_y, mean, rstd],
            cuda_header=self._header,
            cuda_src=self._backward,
        )
        return outputs[0], outputs[1], outputs[2], None


@optional_kernel("nn.layer_norm.training", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32", "bfloat16", "float16"),
                 supports=_supports_layer_norm_training)
def _layer_norm_cuda(x, normalized_shape, weight, bias, eps):
    fused = _try_fused_add_layer_norm_cuda(x, weight, bias, eps)
    if fused is not None:
        return fused
    shape = x.shape
    hidden = int(shape[-1])
    rows = int(x.numel()) // hidden
    warp = hidden <= _WARP_ROW_LIMIT and rows >= _WARP_ROWS_MIN
    fwd_wpb = _warp_warps_per_block(rows, hidden, False) if warp else 8
    bwd_wpb = _warp_warps_per_block(rows, hidden, True) if warp else 8
    blocks = min(_FUSED_BLOCKS, -(-rows // bwd_wpb)) if warp else 0
    header, forward, backward = _layer_norm_cuda_sources(
        hidden, warp, blocks, fwd_wpb, bwd_wpb)
    eps_f = float(eps)
    return LayerNormTrainingCUDA(
        shape, rows, hidden, header, forward, backward, eps_f
    )._run_call(x, weight, bias, eps_f)
