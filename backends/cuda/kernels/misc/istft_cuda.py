"""Lock-free output-centric CUDA overlap-add for inverse STFT.

Fuses window multiplication, overlap-add accumulation over the ``ceil(n_fft / hop)``
frames covering each output sample, and squared-window envelope normalization into
a single gather pass directly into ``[batch, out_len]`` with zero ``atomicAdd``
contention, zero intermediate full-length buffers, and zero host synchronization
(CUDA-graph capture safe).

Uses 128-bit ``float4`` vectorized kernels whenever ``n_fft``, ``hop``, ``start``,
and ``out_len`` are multiples of 4 and buffers are 16-byte aligned (covering all
standard power-of-two Audio VAE / STFT configurations), with an exact scalar
fallback for arbitrary unaligned parameters.
"""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.dispatch import optional_kernel

_HEADER = r"""
#include <stdint.h>

__global__ static void jt_istft_ola_fwd_real_v4_k(
        const float* __restrict__ frames,
        const float* __restrict__ window,
        float* __restrict__ out,
        int64_t B, int64_t F, int64_t N4,
        int64_t H4, int64_t start4, int64_t out_len4) {
    const int64_t stride_b_in4 = F * N4;
    const float4* win4 = reinterpret_cast<const float4*>(window);
    for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
        const float4* fb4 = reinterpret_cast<const float4*>(frames) + b * stride_b_in4;
        float4* ob4 = reinterpret_cast<float4*>(out) + b * out_len4;
        for (int64_t q_out = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             q_out < out_len4;
             q_out += (int64_t)gridDim.x * blockDim.x) {
            const int64_t q = start4 + q_out;
            int64_t f_min = (q < N4) ? 0 : (q - N4 + H4) / H4;
            int64_t f_max = q / H4;
            if (f_max >= F) f_max = F - 1;
            float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            for (int64_t f = f_min; f <= f_max; ++f) {
                const int64_t k4 = q - f * H4;
                const float4 w = win4[k4];
                const float4 x = fb4[f * N4 + k4];
                n0 += x.x * w.x; n1 += x.y * w.y; n2 += x.z * w.z; n3 += x.w * w.w;
                e0 += w.x * w.x; e1 += w.y * w.y; e2 += w.z * w.z; e3 += w.w * w.w;
            }
            ob4[q_out] = make_float4(n0 / e0, n1 / e1, n2 / e2, n3 / e3);
        }
    }
}

__global__ static void jt_istft_ola_fwd_real_k(
        const float* __restrict__ frames,
        const float* __restrict__ window,
        float* __restrict__ out,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len) {
    const int64_t stride_b_in = F * N;
    for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
        const float* fb = frames + b * stride_b_in;
        float* ob = out + b * out_len;
        for (int64_t t_out = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             t_out < out_len;
             t_out += (int64_t)gridDim.x * blockDim.x) {
            const int64_t t = start + t_out;
            int64_t f_min = (t < N) ? 0 : (t - N + H) / H;
            int64_t f_max = t / H;
            if (f_max >= F) f_max = F - 1;
            float num = 0.0f;
            float env = 0.0f;
            for (int64_t f = f_min; f <= f_max; ++f) {
                const int64_t k = t - f * H;
                const float w = window[k];
                num += fb[f * N + k] * w;
                env += w * w;
            }
            ob[t_out] = num / env;
        }
    }
}

__global__ static void jt_istft_ola_fwd_complex_k(
        const float* __restrict__ frames,
        const float* __restrict__ window,
        float* __restrict__ out,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len) {
    const int64_t stride_b_in = F * N * 2;
    for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
        const float* fb = frames + b * stride_b_in;
        float* ob = out + b * out_len * 2;
        for (int64_t t_out = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             t_out < out_len;
             t_out += (int64_t)gridDim.x * blockDim.x) {
            const int64_t t = start + t_out;
            int64_t f_min = (t < N) ? 0 : (t - N + H) / H;
            int64_t f_max = t / H;
            if (f_max >= F) f_max = F - 1;
            float num_r = 0.0f;
            float num_i = 0.0f;
            float env = 0.0f;
            for (int64_t f = f_min; f <= f_max; ++f) {
                const int64_t k = t - f * H;
                const float w = window[k];
                const int64_t off = (f * N + k) * 2;
                num_r += fb[off] * w;
                num_i += fb[off + 1] * w;
                env += w * w;
            }
            ob[t_out * 2] = num_r / env;
            ob[t_out * 2 + 1] = num_i / env;
        }
    }
}

__global__ static void jt_istft_ola_inv_env_k(
        const float* __restrict__ window,
        float* __restrict__ inv_env_out,
        int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len) {
    for (int64_t t_out = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         t_out < out_len;
         t_out += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = start + t_out;
        int64_t f_min = (t < N) ? 0 : (t - N + H) / H;
        int64_t f_max = t / H;
        if (f_max >= F) f_max = F - 1;
        float env = 0.0f;
        for (int64_t f = f_min; f <= f_max; ++f) {
            const float w = window[t - f * H];
            env += w * w;
        }
        inv_env_out[t_out] = 1.0f / env;
    }
}

__global__ static void jt_istft_ola_bwd_frames_only_real_v4_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ window,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        int64_t B, int64_t F, int64_t N4,
        int64_t H4, int64_t start4, int64_t out_len4) {
    const float4* go4 = reinterpret_cast<const float4*>(grad_out);
    const float4* win4 = reinterpret_cast<const float4*>(window);
    const float4* ie4 = reinterpret_cast<const float4*>(inv_env);
    float4* gf4 = reinterpret_cast<float4*>(grad_frames);
    const int64_t slice_end4 = start4 + out_len4;
    const int64_t total4 = B * F * N4;
    const int64_t FN4 = F * N4;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total4;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t b = idx / FN4;
        const int64_t rem = idx - b * FN4;
        const int64_t f = rem / N4;
        const int64_t k4 = rem - f * N4;
        const int64_t q = f * H4 + k4;
        if (q >= start4 && q < slice_end4) {
            const int64_t q_out = q - start4;
            const float4 g = go4[b * out_len4 + q_out];
            const float4 ie = ie4[q_out];
            const float4 w = win4[k4];
            gf4[idx] = make_float4(g.x * ie.x * w.x, g.y * ie.y * w.y,
                                   g.z * ie.z * w.z, g.w * ie.w * w.w);
        } else {
            gf4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

__global__ static void jt_istft_ola_bwd_frames_only_real_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ window,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len) {
    const int64_t slice_end = start + out_len;
    const int64_t total = B * F * N;
    const int64_t FN = F * N;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t b = idx / FN;
        const int64_t rem = idx - b * FN;
        const int64_t f = rem / N;
        const int64_t k = rem - f * N;
        const int64_t t = f * H + k;
        if (t >= start && t < slice_end) {
            const int64_t t_out = t - start;
            grad_frames[idx] = grad_out[b * out_len + t_out] * inv_env[t_out] * window[k];
        } else {
            grad_frames[idx] = 0.0f;
        }
    }
}

__global__ static void jt_istft_ola_bwd_frames_only_complex_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ window,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len) {
    const int64_t slice_end = start + out_len;
    const int64_t total = B * F * N;
    const int64_t FN = F * N;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t b = idx / FN;
        const int64_t rem = idx - b * FN;
        const int64_t f = rem / N;
        const int64_t k = rem - f * N;
        const int64_t t = f * H + k;
        const int64_t xoff = idx * 2;
        if (t >= start && t < slice_end) {
            const int64_t t_out = t - start;
            const float scale = inv_env[t_out] * window[k];
            const int64_t yoff = (b * out_len + t_out) * 2;
            grad_frames[xoff] = grad_out[yoff] * scale;
            grad_frames[xoff + 1] = grad_out[yoff + 1] * scale;
        } else {
            grad_frames[xoff] = 0.0f;
            grad_frames[xoff + 1] = 0.0f;
        }
    }
}

__global__ static void jt_istft_ola_bwd_fused_real_v4_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ frames,
        const float* __restrict__ window,
        const float* __restrict__ out,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        float* __restrict__ win_partial,
        int64_t B, int64_t F, int64_t N4,
        int64_t H4, int64_t start4, int64_t out_len4,
        int64_t n_segs) {
    __shared__ float4 smem[4][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t k4 = (int64_t)blockIdx.x * 32 + tx;
    const int64_t seg = blockIdx.y;
    const int64_t BF = B * F;
    const int64_t per_seg = (BF + n_segs - 1) / n_segs;
    const int64_t bf_begin = seg * per_seg;
    int64_t bf_end = bf_begin + per_seg;
    if (bf_end > BF) bf_end = BF;
    const int64_t slice_end4 = start4 + out_len4;
    const float4* __restrict__ go4 = reinterpret_cast<const float4*>(grad_out);
    const float4* __restrict__ fr4 = reinterpret_cast<const float4*>(frames);
    const float4* __restrict__ win4 = reinterpret_cast<const float4*>(window);
    const float4* __restrict__ out4 = reinterpret_cast<const float4*>(out);
    const float4* __restrict__ ie4 = reinterpret_cast<const float4*>(inv_env);
    float4* __restrict__ gf4 = reinterpret_cast<float4*>(grad_frames);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int64_t bf0 = bf_begin + ty;
    if (k4 < N4 && bf0 < bf_end) {
        const float4 w = __ldg(win4 + k4);
        const float twx = 2.0f * w.x, twy = 2.0f * w.y, twz = 2.0f * w.z, tww = 2.0f * w.w;
        int64_t b = bf0 / F;
        int64_t f = bf0 - b * F;
        for (int64_t bf = bf0; bf < bf_end; bf += 4) {
            const int64_t q = f * H4 + k4;
            const int64_t xoff = bf * N4 + k4;
            if (q >= start4 && q < slice_end4) {
                const int64_t q_out = q - start4;
                const int64_t yoff = b * out_len4 + q_out;
                const float4 g = __ldg(go4 + yoff);
                const float4 ie = __ldg(ie4 + q_out);
                const float4 x = __ldg(fr4 + xoff);
                const float4 y = __ldg(out4 + yoff);
                const float ge0 = g.x * ie.x, ge1 = g.y * ie.y, ge2 = g.z * ie.z, ge3 = g.w * ie.w;
                gf4[xoff] = make_float4(ge0 * w.x, ge1 * w.y, ge2 * w.z, ge3 * w.w);
                acc.x += ge0 * (x.x - twx * y.x);
                acc.y += ge1 * (x.y - twy * y.y);
                acc.z += ge2 * (x.z - twz * y.z);
                acc.w += ge3 * (x.w - tww * y.w);
            } else {
                gf4[xoff] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            f += 4;
            while (f >= F) { f -= F; ++b; }
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && k4 < N4) {
        float4 v0 = smem[0][tx], v1 = smem[1][tx], v2 = smem[2][tx], v3 = smem[3][tx];
        reinterpret_cast<float4*>(win_partial)[seg * N4 + k4] = make_float4(
            v0.x + v1.x + v2.x + v3.x,
            v0.y + v1.y + v2.y + v3.y,
            v0.z + v1.z + v2.z + v3.z,
            v0.w + v1.w + v2.w + v3.w);
    }
}

__global__ static void jt_istft_ola_bwd_fused_real_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ frames,
        const float* __restrict__ window,
        const float* __restrict__ out,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        float* __restrict__ win_partial,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len,
        int64_t n_segs) {
    __shared__ float smem[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t k = (int64_t)blockIdx.x * 32 + tx;
    const int64_t seg = blockIdx.y;
    const int64_t BF = B * F;
    const int64_t per_seg = (BF + n_segs - 1) / n_segs;
    const int64_t bf_begin = seg * per_seg;
    int64_t bf_end = bf_begin + per_seg;
    if (bf_end > BF) bf_end = BF;
    const int64_t slice_end = start + out_len;
    float acc = 0.0f;
    const int64_t bf0 = bf_begin + ty;
    if (k < N && bf0 < bf_end) {
        const float wk = window[k];
        const float two_wk = 2.0f * wk;
        int64_t b = bf0 / F;
        int64_t f = bf0 - b * F;
        for (int64_t bf = bf0; bf < bf_end; bf += 8) {
            const int64_t t = f * H + k;
            const int64_t xoff = bf * N + k;
            if (t >= start && t < slice_end) {
                const int64_t t_out = t - start;
                const int64_t yoff = b * out_len + t_out;
                const float ge = grad_out[yoff] * inv_env[t_out];
                grad_frames[xoff] = ge * wk;
                acc += ge * (frames[xoff] - two_wk * out[yoff]);
            } else {
                grad_frames[xoff] = 0.0f;
            }
            f += 8;
            while (f >= F) { f -= F; ++b; }
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && k < N) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) sum += smem[r][tx];
        win_partial[seg * N + k] = sum;
    }
}

__global__ static void jt_istft_ola_bwd_fused_complex_k(
        const float* __restrict__ grad_out,
        const float* __restrict__ frames,
        const float* __restrict__ window,
        const float* __restrict__ out,
        const float* __restrict__ inv_env,
        float* __restrict__ grad_frames,
        float* __restrict__ win_partial,
        int64_t B, int64_t F, int64_t N,
        int64_t H, int64_t start, int64_t out_len,
        int64_t n_segs) {
    __shared__ float smem[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t k = (int64_t)blockIdx.x * 32 + tx;
    const int64_t seg = blockIdx.y;
    const int64_t BF = B * F;
    const int64_t per_seg = (BF + n_segs - 1) / n_segs;
    const int64_t bf_begin = seg * per_seg;
    int64_t bf_end = bf_begin + per_seg;
    if (bf_end > BF) bf_end = BF;
    const int64_t slice_end = start + out_len;
    float acc = 0.0f;
    const int64_t bf0 = bf_begin + ty;
    if (k < N && bf0 < bf_end) {
        const float wk = window[k];
        const float two_wk = 2.0f * wk;
        int64_t b = bf0 / F;
        int64_t f = bf0 - b * F;
        for (int64_t bf = bf0; bf < bf_end; bf += 8) {
            const int64_t t = f * H + k;
            const int64_t xoff = (bf * N + k) * 2;
            if (t >= start && t < slice_end) {
                const int64_t t_out = t - start;
                const int64_t yoff = (b * out_len + t_out) * 2;
                const float ie = inv_env[t_out];
                const float ge_r = grad_out[yoff] * ie;
                const float ge_i = grad_out[yoff + 1] * ie;
                grad_frames[xoff] = ge_r * wk;
                grad_frames[xoff + 1] = ge_i * wk;
                acc += ge_r * (frames[xoff] - two_wk * out[yoff])
                     + ge_i * (frames[xoff + 1] - two_wk * out[yoff + 1]);
            } else {
                grad_frames[xoff] = 0.0f;
                grad_frames[xoff + 1] = 0.0f;
            }
            f += 8;
            while (f >= F) { f -= F; ++b; }
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && k < N) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) sum += smem[r][tx];
        win_partial[seg * N + k] = sum;
    }
}

__global__ static void jt_istft_ola_bwd_win_finish_k(
        const float* __restrict__ win_partial,
        float* __restrict__ grad_window,
        int64_t N, int64_t n_segs) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;
    float sum = 0.0f;
    for (int64_t s = 0; s < n_segs; ++s) {
        sum += win_partial[s * N + k];
    }
    grad_window[k] = sum;
}
"""

_FWD_REAL_SRC = r"""
    int64_t B = in0_shape0;
    int64_t F = in0_shape1;
    int64_t N = in0_shape2;
    int64_t out_len = out0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    if (B <= 0 || out_len <= 0) return;
    unsigned gy = (unsigned)(B > 65535 ? 65535 : B);
    bool can_v4 = ((N & 3) == 0) && ((H & 3) == 0) && ((start & 3) == 0) && ((out_len & 3) == 0)
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15) == 0);
    if (can_v4) {
        int64_t out_len4 = out_len >> 2;
        unsigned gx = (unsigned)((out_len4 + 255) / 256);
        if (gx > 65535u) gx = 65535u;
        jt_istft_ola_fwd_real_v4_k<<<dim3(gx, gy), 256>>>(
            in0_p, in1_p, out0_p, B, F, N >> 2, H >> 2, start >> 2, out_len4);
    } else {
        unsigned gx = (unsigned)((out_len + 255) / 256);
        if (gx > 65535u) gx = 65535u;
        jt_istft_ola_fwd_real_k<<<dim3(gx, gy), 256>>>(
            in0_p, in1_p, out0_p, B, F, N, H, start, out_len);
    }
    CHECK(0 == cudaGetLastError());
"""

_FWD_COMPLEX_SRC = r"""
    int64_t B = in0_shape0;
    int64_t F = in0_shape1;
    int64_t N = in0_shape2;
    int64_t out_len = out0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    if (B <= 0 || out_len <= 0) return;
    unsigned gx = (unsigned)((out_len + 255) / 256);
    if (gx > 65535u) gx = 65535u;
    unsigned gy = (unsigned)(B > 65535 ? 65535 : B);
    jt_istft_ola_fwd_complex_k<<<dim3(gx, gy), 256>>>(
        in0_p, in1_p, out0_p, B, F, N, H, start, out_len);
    CHECK(0 == cudaGetLastError());
"""

_BWD_REAL_SRC = r"""
    int64_t B = in1_shape0;
    int64_t F = in1_shape1;
    int64_t N = in1_shape2;
    int64_t out_len = in0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    int64_t n_segs = out3_shape0;
    if (B <= 0 || F <= 0 || N <= 0 || out_len <= 0) return;
    unsigned gx_env = (unsigned)((out_len + 255) / 256);
    if (gx_env > 65535u) gx_env = 65535u;
    jt_istft_ola_inv_env_k<<<gx_env, 256>>>(
        in2_p, out2_p, F, N, H, start, out_len);
    bool can_v4 = ((N & 3) == 0) && ((H & 3) == 0) && ((start & 3) == 0) && ((out_len & 3) == 0)
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)in2_p | (size_t)in3_p
              | (size_t)out0_p | (size_t)out2_p | (size_t)out3_p) & 15) == 0);
    if (can_v4) {
        int64_t N4 = N >> 2;
        unsigned gx_w = (unsigned)((N4 + 31) / 32);
        jt_istft_ola_bwd_fused_real_v4_k<<<dim3(gx_w, (unsigned)n_segs), dim3(32, 4)>>>(
            in0_p, in1_p, in2_p, in3_p, out2_p, out0_p, out3_p,
            B, F, N4, H >> 2, start >> 2, out_len >> 2, n_segs);
    } else {
        unsigned gx_w = (unsigned)((N + 31) / 32);
        jt_istft_ola_bwd_fused_real_k<<<dim3(gx_w, (unsigned)n_segs), dim3(32, 8)>>>(
            in0_p, in1_p, in2_p, in3_p, out2_p, out0_p, out3_p,
            B, F, N, H, start, out_len, n_segs);
    }
    unsigned gx_fin = (unsigned)((N + 255) / 256);
    jt_istft_ola_bwd_win_finish_k<<<gx_fin, 256>>>(
        out3_p, out1_p, N, n_segs);
    CHECK(0 == cudaGetLastError());
"""

_BWD_COMPLEX_SRC = r"""
    int64_t B = in1_shape0;
    int64_t F = in1_shape1;
    int64_t N = in1_shape2;
    int64_t out_len = in0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    int64_t n_segs = out3_shape0;
    if (B <= 0 || F <= 0 || N <= 0 || out_len <= 0) return;
    unsigned gx_env = (unsigned)((out_len + 255) / 256);
    if (gx_env > 65535u) gx_env = 65535u;
    jt_istft_ola_inv_env_k<<<gx_env, 256>>>(
        in2_p, out2_p, F, N, H, start, out_len);
    unsigned gx_w = (unsigned)((N + 31) / 32);
    jt_istft_ola_bwd_fused_complex_k<<<dim3(gx_w, (unsigned)n_segs), dim3(32, 8)>>>(
        in0_p, in1_p, in2_p, in3_p, out2_p, out0_p, out3_p,
        B, F, N, H, start, out_len, n_segs);
    unsigned gx_fin = (unsigned)((N + 255) / 256);
    jt_istft_ola_bwd_win_finish_k<<<gx_fin, 256>>>(
        out3_p, out1_p, N, n_segs);
    CHECK(0 == cudaGetLastError());
"""

_BWD_FRAMES_ONLY_REAL_SRC = r"""
    int64_t B = out0_shape0;
    int64_t F = out0_shape1;
    int64_t N = out0_shape2;
    int64_t out_len = in0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    if (B <= 0 || F <= 0 || N <= 0 || out_len <= 0) return;
    unsigned gx_env = (unsigned)((out_len + 255) / 256);
    if (gx_env > 65535u) gx_env = 65535u;
    jt_istft_ola_inv_env_k<<<gx_env, 256>>>(
        in1_p, out1_p, F, N, H, start, out_len);
    bool can_v4 = ((N & 3) == 0) && ((H & 3) == 0) && ((start & 3) == 0) && ((out_len & 3) == 0)
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p | (size_t)out1_p) & 15) == 0);
    if (can_v4) {
        int64_t total4 = B * F * (N >> 2);
        unsigned gx = (unsigned)((total4 + 255) / 256);
        if (gx > 65535u) gx = 65535u;
        jt_istft_ola_bwd_frames_only_real_v4_k<<<gx, 256>>>(
            in0_p, in1_p, out1_p, out0_p, B, F, N >> 2, H >> 2, start >> 2, out_len >> 2);
    } else {
        int64_t total = B * F * N;
        unsigned gx = (unsigned)((total + 255) / 256);
        if (gx > 65535u) gx = 65535u;
        jt_istft_ola_bwd_frames_only_real_k<<<gx, 256>>>(
            in0_p, in1_p, out1_p, out0_p, B, F, N, H, start, out_len);
    }
    CHECK(0 == cudaGetLastError());
"""

_BWD_FRAMES_ONLY_COMPLEX_SRC = r"""
    int64_t B = out0_shape0;
    int64_t F = out0_shape1;
    int64_t N = out0_shape2;
    int64_t out_len = in0_shape1;
    int64_t H = (int64_t)data["hop"];
    int64_t start = (int64_t)data["start"];
    if (B <= 0 || F <= 0 || N <= 0 || out_len <= 0) return;
    unsigned gx_env = (unsigned)((out_len + 255) / 256);
    if (gx_env > 65535u) gx_env = 65535u;
    jt_istft_ola_inv_env_k<<<gx_env, 256>>>(
        in1_p, out1_p, F, N, H, start, out_len);
    int64_t total = B * F * N;
    unsigned gx = (unsigned)((total + 255) / 256);
    if (gx > 65535u) gx = 65535u;
    jt_istft_ola_bwd_frames_only_complex_k<<<gx, 256>>>(
        in0_p, in1_p, out1_p, out0_p, B, F, N, H, start, out_len);
    CHECK(0 == cudaGetLastError());
"""


def _istft_ola_double_backward(
    grad_out, frames, window, frames_shape, hop, start, out_len, is_complex,
    gg_frames, gg_window, want_go, want_frames, want_window,
):
    """Exact second-order VJP for ISTFT overlap-add backward.

    Only invoked on second-order differentiation; first-order forward and
    backward execute on the fast CUDA kernels.
    """
    if gg_frames is None and gg_window is None:
        return None, None, None

    batch = int(frames_shape[0])
    n_frames = int(frames_shape[1])
    n_fft = int(frames_shape[2])
    expected_len = n_fft + hop * (n_frames - 1)
    slice_end = start + out_len

    go_p = grad_out.detach().float32()
    fr_p = frames.detach().float32() if frames is not None else None
    w_p = window.detach().float32()

    dep_go = (gg_frames is not None) or (gg_window is not None)
    dep_fr = (frames is not None) and (gg_window is not None)
    dep_w = (gg_frames is not None) or (gg_window is not None)

    targets = []
    target_slots = []
    if want_go and dep_go:
        go_p = go_p.start_grad()
        targets.append(go_p)
        target_slots.append(0)
    if want_frames and dep_fr:
        fr_p = fr_p.start_grad()
        targets.append(fr_p)
        target_slots.append(1)
    if want_window and dep_w:
        w_p = w_p.start_grad()
        targets.append(w_p)
        target_slots.append(2)
    if not targets:
        return None, None, None

    win_sq = (w_p * w_p).reshape((1, n_fft)).broadcast([n_frames, n_fft])
    env_full = win_sq.reindex_reduce("add", [expected_len], [f"i0*{hop}+i1"])
    env = env_full[start:slice_end]
    inv_env = jt.where(env > 1e-11, 1.0 / jt.maximum(env, 1e-11), jt.zeros_like(env))

    if is_complex:
        inv_view = inv_env.reshape((1, out_len, 1))
        w_view = w_p.reshape((1, 1, n_fft, 1))
        ge = go_p * inv_view
        ge_full = ge.reindex(
            [batch, expected_len, 2],
            ["i0", f"i1-{start}", "i2"],
            overflow_conditions=[f"i1<{start}", f"i1>={slice_end}"],
            overflow_value=0.0,
        )
        ge_frames = ge_full.reindex([batch, n_frames, n_fft, 2], ["i0", f"i1*{hop}+i2", "i3"])
    else:
        inv_view = inv_env.reshape((1, out_len))
        w_view = w_p.reshape((1, 1, n_fft))
        ge = go_p * inv_view
        ge_full = ge.reindex(
            [batch, expected_len],
            ["i0", f"i1-{start}"],
            overflow_conditions=[f"i1<{start}", f"i1>={slice_end}"],
            overflow_value=0.0,
        )
        ge_frames = ge_full.reindex([batch, n_frames, n_fft], ["i0", f"i1*{hop}+i2"])

    loss = None
    if gg_frames is not None:
        grad_frames_ref = ge_frames * w_view
        term = (grad_frames_ref * gg_frames.float32()).sum()
        loss = term if loss is None else (loss + term)

    if gg_window is not None and fr_p is not None:
        wf = fr_p * w_view
        if is_complex:
            ola = wf.reindex_reduce(
                "add", [batch, expected_len, 2], ["i0", f"i1*{hop}+i2", "i3"]
            )[:, start:slice_end, :]
            y_ref = ola * inv_view
            y_full = y_ref.reindex(
                [batch, expected_len, 2],
                ["i0", f"i1-{start}", "i2"],
                overflow_conditions=[f"i1<{start}", f"i1>={slice_end}"],
                overflow_value=0.0,
            )
            y_frames = y_full.reindex([batch, n_frames, n_fft, 2], ["i0", f"i1*{hop}+i2", "i3"])
            grad_win_ref = (ge_frames * (fr_p - (2.0 * w_view) * y_frames)).sum(dims=[0, 1, 3])
        else:
            ola = wf.reindex_reduce(
                "add", [batch, expected_len], ["i0", f"i1*{hop}+i2"]
            )[:, start:slice_end]
            y_ref = ola * inv_view
            y_full = y_ref.reindex(
                [batch, expected_len],
                ["i0", f"i1-{start}"],
                overflow_conditions=[f"i1<{start}", f"i1>={slice_end}"],
                overflow_value=0.0,
            )
            y_frames = y_full.reindex([batch, n_frames, n_fft], ["i0", f"i1*{hop}+i2"])
            grad_win_ref = (ge_frames * (fr_p - (2.0 * w_view) * y_frames)).sum(dims=[0, 1])
        term = (grad_win_ref * gg_window.float32()).sum()
        loss = term if loss is None else (loss + term)

    if loss is None:
        return None, None, None

    raw_grads = jt.grad(loss, targets)
    res = [None, None, None]
    for slot, g in zip(target_slots, raw_grads):
        res[slot] = g
    return res[0], res[1], res[2]


class _IstftOverlapAddCudaBwdFramesOnly(jt.Function):
    def execute(self, grad_out, window, frames_shape, hop, start, out_len, is_complex):
        grad_frames, _inv_env = jt.code(
            [frames_shape, (out_len,)],
            ["float32", "float32"],
            [grad_out, window],
            cuda_header=_HEADER,
            cuda_src=_BWD_FRAMES_ONLY_COMPLEX_SRC if is_complex else _BWD_FRAMES_ONLY_REAL_SRC,
            data={"hop": hop, "start": start},
        )
        self.saved = (grad_out, window, frames_shape, hop, start, out_len, is_complex)
        return grad_frames

    def grad(self, gg_frames):
        grad_out, window, frames_shape, hop, start, out_len, is_complex = self.saved
        if gg_frames is None:
            return None, None, None, None, None, None, None
        want_go = self.input_mask[0] >= 0
        want_w = self.input_mask[1] >= 0
        if want_go and not want_w:
            d_go = _IstftOverlapAddCuda.apply(
                gg_frames.float32(), window, hop, start, out_len, is_complex
            )
            return d_go, None, None, None, None, None, None
        d_go, _, d_w = _istft_ola_double_backward(
            grad_out, None, window, frames_shape, hop, start, out_len, is_complex,
            gg_frames, None, want_go, False, want_w,
        )
        return d_go, d_w, None, None, None, None, None


class _IstftOverlapAddCudaBwd(jt.Function):
    def execute(self, grad_out, frames, window, out, frames_shape, hop, start, out_len, is_complex):
        batch = int(frames_shape[0])
        n_frames = int(frames_shape[1])
        n_fft = int(frames_shape[2])
        win_segs = min(128, max(1, (batch * n_frames + 31) // 32))
        grad_frames, grad_window, _inv_env, _partial = jt.code(
            [frames_shape, window.shape, (out_len,), (win_segs, n_fft)],
            ["float32", "float32", "float32", "float32"],
            [grad_out, frames, window, out],
            cuda_header=_HEADER,
            cuda_src=_BWD_COMPLEX_SRC if is_complex else _BWD_REAL_SRC,
            data={"hop": hop, "start": start},
        )
        self.saved = (grad_out, frames, window, frames_shape, hop, start, out_len, is_complex)
        return grad_frames, grad_window

    def grad(self, gg_frames, gg_window):
        grad_out, frames, window, frames_shape, hop, start, out_len, is_complex = self.saved
        d_go, d_fr, d_w = _istft_ola_double_backward(
            grad_out, frames, window, frames_shape, hop, start, out_len, is_complex,
            gg_frames, gg_window,
            self.input_mask[0] >= 0, self.input_mask[1] >= 0, self.input_mask[2] >= 0,
        )
        return d_go, d_fr, d_w, None, None, None, None, None, None


class _IstftOverlapAddCuda(jt.Function):
    def execute(self, frames, window, hop, start, out_len, is_complex):
        batch = int(frames.shape[0])
        out_shape = (batch, int(out_len), 2) if is_complex else (batch, int(out_len))
        out = jt.code(
            out_shape,
            "float32",
            [frames, window],
            cuda_header=_HEADER,
            cuda_src=_FWD_COMPLEX_SRC if is_complex else _FWD_REAL_SRC,
            data={"hop": int(hop), "start": int(start)},
        )
        need_win_grad = not window.is_stop_grad()
        if need_win_grad:
            self.saved = (frames, window, out, tuple(frames.shape), int(hop), int(start), int(out_len), bool(is_complex), True)
        else:
            self.saved = (None, window, None, tuple(frames.shape), int(hop), int(start), int(out_len), bool(is_complex), False)
        return out

    def grad(self, grad_out):
        frames, window, out, frames_shape, hop, start, out_len, is_complex, need_win_grad = self.saved
        if _dtype_name(grad_out.dtype) != "float32":
            grad_out = grad_out.float32()
        if not need_win_grad or self.input_mask[1] < 0:
            grad_frames = _IstftOverlapAddCudaBwdFramesOnly.apply(
                grad_out, window, frames_shape, hop, start, out_len, is_complex
            )
            return grad_frames, None, None, None, None, None
        grad_frames, grad_window = _IstftOverlapAddCudaBwd.apply(
            grad_out, frames, window, out.detach(), frames_shape, hop, start, out_len, is_complex
        )
        return grad_frames, grad_window, None, None, None, None


def _supports_istft_overlap_add(frames, window, hop, start, out_len, is_complex):
    if not (isinstance(frames, jt.Var) and isinstance(window, jt.Var)):
        return False
    expected_ndim = 4 if is_complex else 3
    if frames.ndim != expected_ndim or window.ndim != 1:
        return False
    if is_complex and int(frames.shape[3]) != 2:
        return False
    batch, n_frames, n_fft = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    if batch <= 0 or n_frames <= 0 or n_fft <= 0 or int(window.shape[0]) != n_fft:
        return False
    if int(hop) <= 0 or int(start) < 0 or int(out_len) <= 0:
        return False
    return True


@optional_kernel(
    "fft.istft_overlap_add",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=("float32",),
    supports=_supports_istft_overlap_add,
)
def _istft_overlap_add_cuda(frames, window, hop, start, out_len, is_complex):
    return _IstftOverlapAddCuda.apply(frames, window, hop, start, out_len, is_complex)


__all__ = ["_istft_overlap_add_cuda"]
