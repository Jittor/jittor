"""Winograd F(4x4, 3x3) NHWC CUDA convolution with fused epilogue for FP16/BF16 inference.

Reduces 3x3 stride-1 dilation-1 convolution FLOPs by 4x compared to implicit
GEMM by transforming 6x6 NHWC input tiles into 36 frequency planes, executing
one FP32-accumulated batched Tensor Core GEMM (``[36, P, C_in] @ [36, C_out, C_in]^T``),
and fusing the inverse transform with eval BatchNorm scale/bias, residual add,
and activation (ReLU/SiLU/GELU/Sigmoid) in FP32 accumulation.

Uses the balanced Cook-Toom point set ``{0, 1/2, -1/2, 2, -2, inf}`` with
power-of-two row balancing so every row of ``B^T`` and ``G`` has unit-order
L2 norm (avoiding FP16 dynamic-range overflow/underflow).
"""

import functools

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like


_WINO4_CACHE_KEY = "_jt_wino4_filter_u"

_ACTS = {"": 0, "relu": 1, "silu": 2, "gelu_tanh": 3, "sigmoid": 4}

_WINO4_CUDA_HEADER = r"""
#include <cmath>
#include <cstdint>
#include <type/fp16_compute.h>

// Balanced Winograd F(4x4, 3x3) over {0, 1/2, -1/2, 2, -2, inf}:
//   B_T_b: power-of-two coefficients, row L2 norms in [1.09, 1.15]
//   G_b  : power-of-two coefficients, row L2 norms in [1.00, 1.15]
//   A_T_b: exact inverse with diagonal weights {4, 32/15, 32/15, 4/15, 4/15, 4}
__device__ __forceinline__ void _jt_wino4_bt_1d(const float d[6], float o[6]) {
    o[0] = 0.25f * (d[0] - 4.25f * d[2] + d[4]);
    o[1] =  0.5f * d[1] + d[2] - 0.125f * d[3] - 0.25f * d[4];
    o[2] = -0.5f * d[1] + d[2] + 0.125f * d[3] - 0.25f * d[4];
    o[3] = -0.25f * d[1] - 0.125f * d[2] + d[3] + 0.5f * d[4];
    o[4] =  0.25f * d[1] - 0.125f * d[2] - d[3] + 0.5f * d[4];
    o[5] = 0.25f * (d[1] - 4.25f * d[3] + d[5]);
}

__device__ __forceinline__ void _jt_wino4_g_1d(const float g[3], float u[6]) {
    const float g0 = g[0], g1 = g[1], g2 = g[2];
    const float a = g0 + 0.25f * g2;
    const float b = 0.5f * g1;
    const float c = 0.25f * g0 + g2;
    u[0] = g0;
    u[1] = a + b;
    u[2] = a - b;
    u[3] = c + b;
    u[4] = c - b;
    u[5] = g2;
}

__device__ __forceinline__ void _jt_wino4_at_1d(const float m[6], float o[4]) {
    const float c0 = 4.0f * m[0];
    const float s12 = (32.0f / 15.0f) * (m[1] + m[2]);
    const float d12 = (32.0f / 15.0f) * (m[1] - m[2]);
    const float s34 = (4.0f / 15.0f) * (m[3] + m[4]);
    const float d34 = (4.0f / 15.0f) * (m[3] - m[4]);
    const float c5 = 4.0f * m[5];
    o[0] = c0 + s12 + s34;
    o[1] = 0.5f * d12 + 2.0f * d34;
    o[2] = 0.25f * s12 + 4.0f * s34;
    o[3] = 0.125f * d12 + 8.0f * d34 + c5;
}

__device__ __forceinline__ float _jt_wino4_act(float v, int act_id) {
    if (act_id == 1) return v > 0.0f ? v : 0.0f;
    if (act_id == 2) return v / (1.0f + expf(-v));
    if (act_id == 3) {
        constexpr float kAlpha = 0.7978845608028654f;
        float inner = kAlpha * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    if (act_id == 4) return 1.0f / (1.0f + expf(-v));
    return v;
}

// Transform OHWI filter [Cout, 3, 3, Cin] -> U [36, Cout, Cin] (Cin contiguous, vec2)
template <typename T>
__global__ void _jt_wino4_filter_ohwi_vec2_k(
    const uint32_t* __restrict__ wp,
    uint32_t* __restrict__ up,
    int Cout, int C2
) {
    const int c2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int k = (int)blockIdx.y;
    if (c2 >= C2 || k >= Cout) return;
    const uint32_t* wbase = wp + ((int64_t)k * 9) * C2 + c2;
    const int64_t alpha_stride = (int64_t)Cout * C2;

    float h0[3][6], h1[3][6];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float g0[3], g1[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            uint32_t raw = __ldg(&wbase[(int64_t)(r * 3 + c) * C2]);
            const T* p2 = reinterpret_cast<const T*>(&raw);
            g0[c] = static_cast<float>(p2[0]);
            g1[c] = static_cast<float>(p2[1]);
        }
        _jt_wino4_g_1d(g0, h0[r]);
        _jt_wino4_g_1d(g1, h1[r]);
    }

    uint32_t* ubase = up + (int64_t)k * C2 + c2;
    #pragma unroll
    for (int col = 0; col < 6; ++col) {
        float col0[3], col1[3], out0[6], out1[6];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            col0[r] = h0[r][col];
            col1[r] = h1[r][col];
        }
        _jt_wino4_g_1d(col0, out0);
        _jt_wino4_g_1d(col1, out1);
        #pragma unroll
        for (int row = 0; row < 6; ++row) {
            uint32_t packed;
            T* op = reinterpret_cast<T*>(&packed);
            op[0] = static_cast<T>(out0[row]);
            op[1] = static_cast<T>(out1[row]);
            ubase[(int64_t)(row * 6 + col) * alpha_stride] = packed;
        }
    }
}

// Transform NHWC input [N, H, W, Cin] -> V [36, P, Cin] (Cin contiguous, vec2)
template <typename T>
__global__ void _jt_wino4_in_nhwc_vec2_k(
    const uint32_t* __restrict__ xp,
    uint32_t* __restrict__ vp,
    int N, int H, int W, int C2,
    int pad_h, int pad_w, int tiles_h, int tiles_w
) {
    const int c2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int p = (int)blockIdx.y;
    const int P = N * tiles_h * tiles_w;
    if (c2 >= C2 || p >= P) return;
    const int tw = p % tiles_w;
    const int tmp = p / tiles_w;
    const int th = tmp % tiles_h;
    const int n = tmp / tiles_h;
    const int h0 = th * 4 - pad_h;
    const int w0 = tw * 4 - pad_w;
    const uint32_t* xbase = xp + ((int64_t)n * H * W) * C2 + c2;
    const int64_t row_stride = (int64_t)W * C2;
    const int64_t alpha_stride = (int64_t)P * C2;

    float h0_buf[6][6];
    float h1_buf[6][6];
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        const int ih = h0 + r;
        float d0[6], d1[6];
        if ((unsigned)ih < (unsigned)H) {
            const uint32_t* xrow = xbase + (int64_t)ih * row_stride;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                const int iw = w0 + c;
                if ((unsigned)iw < (unsigned)W) {
                    const uint32_t raw = __ldg(&xrow[(int64_t)iw * C2]);
                    const T* p2 = reinterpret_cast<const T*>(&raw);
                    d0[c] = static_cast<float>(p2[0]);
                    d1[c] = static_cast<float>(p2[1]);
                } else {
                    d0[c] = 0.0f;
                    d1[c] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                d0[c] = 0.0f;
                d1[c] = 0.0f;
            }
        }
        _jt_wino4_bt_1d(d0, h0_buf[r]);
        _jt_wino4_bt_1d(d1, h1_buf[r]);
    }

    uint32_t* vbase = vp + (int64_t)p * C2 + c2;
    #pragma unroll
    for (int col = 0; col < 6; ++col) {
        float col0[6], col1[6], out0[6], out1[6];
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            col0[r] = h0_buf[r][col];
            col1[r] = h1_buf[r][col];
        }
        _jt_wino4_bt_1d(col0, out0);
        _jt_wino4_bt_1d(col1, out1);
        #pragma unroll
        for (int row = 0; row < 6; ++row) {
            uint32_t packed;
            T* op = reinterpret_cast<T*>(&packed);
            op[0] = static_cast<T>(out0[row]);
            op[1] = static_cast<T>(out1[row]);
            vbase[(int64_t)(row * 6 + col) * alpha_stride] = packed;
        }
    }
}

// Inverse transform M [36, P, Cout] -> NHWC Y [N, oH, oW, Cout] + fused epilogue
template <typename T, typename ParamT, bool HAS_SCALE, bool HAS_BIAS, bool HAS_RESIDUAL, int ACT_ID>
__global__ void _jt_wino4_out_nhwc_vec2_k(
    const uint32_t* __restrict__ mp,
    const ParamT* __restrict__ scale_p,
    const ParamT* __restrict__ bias_p,
    const uint32_t* __restrict__ res_p,
    uint32_t* __restrict__ yp,
    int N, int oH, int oW, int C2,
    int tiles_h, int tiles_w
) {
    const int c2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int p = (int)blockIdx.y;
    const int P = N * tiles_h * tiles_w;
    if (c2 >= C2 || p >= P) return;
    const int tw = p % tiles_w;
    const int tmp = p / tiles_w;
    const int th = tmp % tiles_h;
    const int n = tmp / tiles_h;
    const int64_t alpha_stride = (int64_t)P * C2;
    const uint32_t* mbase = mp + (int64_t)p * C2 + c2;

    float h0[6][4], h1[6][4];
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        float m0[6], m1[6];
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            const uint32_t raw = __ldg(&mbase[(int64_t)(r * 6 + c) * alpha_stride]);
            const T* p2 = reinterpret_cast<const T*>(&raw);
            m0[c] = static_cast<float>(p2[0]);
            m1[c] = static_cast<float>(p2[1]);
        }
        _jt_wino4_at_1d(m0, h0[r]);
        _jt_wino4_at_1d(m1, h1[r]);
    }

    float sc0 = 1.0f, sc1 = 1.0f, bi0 = 0.0f, bi1 = 0.0f;
    if (HAS_SCALE) {
        sc0 = static_cast<float>(__ldg(&scale_p[2 * c2 + 0]));
        sc1 = static_cast<float>(__ldg(&scale_p[2 * c2 + 1]));
    }
    if (HAS_BIAS) {
        bi0 = static_cast<float>(__ldg(&bias_p[2 * c2 + 0]));
        bi1 = static_cast<float>(__ldg(&bias_p[2 * c2 + 1]));
    }

    const int64_t batch_off = ((int64_t)n * oH * oW) * C2 + c2;
    uint32_t* ybase = yp + batch_off;
    const uint32_t* rbase = HAS_RESIDUAL ? (res_p + batch_off) : nullptr;
    const int64_t row_stride = (int64_t)oW * C2;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int iw = tw * 4 + c;
        if (iw >= oW) continue;
        float col0[6], col1[6], out0[4], out1[4];
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            col0[r] = h0[r][c];
            col1[r] = h1[r][c];
        }
        _jt_wino4_at_1d(col0, out0);
        _jt_wino4_at_1d(col1, out1);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ih = th * 4 + r;
            if (ih >= oH) continue;
            float v0 = out0[r];
            float v1 = out1[r];
            if (HAS_SCALE) {
                v0 *= sc0;
                v1 *= sc1;
            }
            if (HAS_BIAS) {
                v0 += bi0;
                v1 += bi1;
            }
            const int64_t off = (int64_t)ih * row_stride + (int64_t)iw * C2;
            if (HAS_RESIDUAL) {
                const uint32_t rraw = __ldg(&rbase[off]);
                const T* rp = reinterpret_cast<const T*>(&rraw);
                v0 += static_cast<float>(rp[0]);
                v1 += static_cast<float>(rp[1]);
            }
            if (ACT_ID != 0) {
                v0 = _jt_wino4_act(v0, ACT_ID);
                v1 = _jt_wino4_act(v1, ACT_ID);
            }
            uint32_t packed;
            T* op = reinterpret_cast<T*>(&packed);
            op[0] = static_cast<T>(v0);
            op[1] = static_cast<T>(v1);
            ybase[off] = packed;
        }
    }
}
"""


def _transform_filter_u(filter_):
    """Transform OHWI [cout, 3, 3, cin] filter to [36, cout, cin], cached on static finished weights."""
    cout, _, _, cin = (int(v) for v in filter_.shape)
    from jittor._runtime import step_capture
    state = getattr(filter_, "__dict__", None)
    if state is not None and not step_capture.tracing() and not jt.flags.keep_graph:
        cached = state.get(_WINO4_CACHE_KEY)
        if (cached is not None and cached[0] == filter_.var_ptr
                and cached[1] == filter_._saved_storage_version()):
            return cached[2]

    with device_scope_like(filter_):
        u = jt.code(
            [36, cout, cin],
            filter_.dtype,
            [filter_],
            cuda_header=_WINO4_CUDA_HEADER,
            cuda_src="""
            const int Cout = (int)in0->shape[0];
            const int C2 = (int)in0->shape[3] >> 1;
            if (Cout > 0 && C2 > 0) {
                constexpr int threads = 128;
                const int bx = (C2 + threads - 1) / threads;
                _jt_wino4_filter_ohwi_vec2_k<in0_type><<<dim3(bx, Cout), threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p),
                    reinterpret_cast<uint32_t*>(out0_p),
                    Cout, C2
                );
                CHECK(0 == cudaGetLastError());
            }
            """,
        ).stop_grad()

    from jittor.autograd.checkpoint import _rematerializing
    from jittor._runtime import step_capture
    if (state is not None and filter_.is_finished
            and not step_capture.tracing() and not jt.flags.keep_graph
            and not _rematerializing.get()):
        jt.sync([u], False, False)
        state[_WINO4_CACHE_KEY] = (filter_.var_ptr, filter_._saved_storage_version(), u)
    return u


@functools.lru_cache(maxsize=64)
def _out_launch_src(has_scale, has_bias, has_residual, act_id, param_is_fp32):
    hs = "true" if has_scale else "false"
    hb = "true" if has_bias else "false"
    hr = "true" if has_residual else "false"
    param_t = "float" if param_is_fp32 else "in0_type"
    idx = 1
    if has_scale:
        sc_expr = f"in{idx}_p"
        idx += 1
    else:
        sc_expr = f"static_cast<const {param_t}*>(nullptr)"
    if has_bias:
        bi_expr = f"in{idx}_p"
        idx += 1
    else:
        bi_expr = f"static_cast<const {param_t}*>(nullptr)"
    if has_residual:
        res_expr = f"reinterpret_cast<const uint32_t*>(in{idx}_p)"
        idx += 1
    else:
        res_expr = "static_cast<const uint32_t*>(nullptr)"

    return f"""
    const int N = (int)out0->shape[0];
    const int oH = (int)out0->shape[1];
    const int oW = (int)out0->shape[2];
    const int C2 = (int)out0->shape[3] >> 1;
    const int tiles_h = (oH + 3) >> 2;
    const int tiles_w = (oW + 3) >> 2;
    const int P = N * tiles_h * tiles_w;
    if (P > 0 && C2 > 0) {{
        constexpr int threads = 128;
        const int bx = (C2 + threads - 1) / threads;
        _jt_wino4_out_nhwc_vec2_k<in0_type, {param_t}, {hs}, {hb}, {hr}, {act_id}>
            <<<dim3(bx, P), threads>>>(
                reinterpret_cast<const uint32_t*>(in0_p),
                {sc_expr},
                {bi_expr},
                {res_expr},
                reinterpret_cast<uint32_t*>(out0_p),
                N, oH, oW, C2, tiles_h, tiles_w
            );
        CHECK(0 == cudaGetLastError());
    }}
    """


def try_winograd_f43_conv2d(
    x, filter_, *, x_nchw, w_oihw, stride, padding, dilation,
    scale=None, bias=None, residual=None, act="",
):
    """Run FP16/BF16 NHWC 3x3 stride-1 conv2d (+ epilogue) via Winograd F(4x4, 3x3).

    Returns ``(channels_last_view(y_storage), y_storage)`` or ``None``.
    """
    if (not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg
            or jt.core.backend_deterministic_algorithms_enabled()):
        return None
    if x_nchw or w_oihw:
        return None
    dtype_name = _dtype_name(x.dtype)
    if dtype_name not in ("float16", "bfloat16") or _dtype_name(filter_.dtype) != dtype_name:
        return None
    act_id = _ACTS.get(act)
    if act_id is None:
        return None
    if not x._storage_is_contiguous() or not filter_._storage_is_contiguous():
        return None
    if x._storage_offset() != 0 or filter_._storage_offset() != 0:
        return None

    n, h, w, cin = (int(v) for v in x.shape)
    cout, kh, kw, w_cin = (int(v) for v in filter_.shape)
    if w_cin != cin or kh != 3 or kw != 3:
        return None
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    if sh != 1 or sw != 1 or dh != 1 or dw != 1 or ph < 0 or pw < 0 or ph > 2 or pw > 2:
        return None

    oh = h + 2 * ph - 2
    ow = w + 2 * pw - 2
    if oh < 32 or ow < 32 or cin < 256 or cout < 256:
        return None
    if (cin & 7) != 0 or (cout & 7) != 0:
        return None

    tiles_h = (oh + 3) // 4
    tiles_w = (ow + 3) // 4
    p_tiles = n * tiles_h * tiles_w
    if p_tiles < 64 or p_tiles > 65535:
        return None
    macs = n * oh * ow * cout * cin * 9
    if macs < 2_000_000_000:
        return None

    # Cap temporary + filter-transform memory to 512 MB.
    workspace_bytes = 36 * 2 * (p_tiles * cin + p_tiles * cout + cout * cin)
    if workspace_bytes > (512 << 20):
        return None

    # Validate optional epilogue tensors.
    param_dtypes = set()
    out_inputs = []
    has_scale = scale is not None
    has_bias = bias is not None
    has_residual = residual is not None
    if has_scale:
        if not isinstance(scale, jt.Var) or tuple(int(s) for s in scale.shape) != (cout,):
            return None
        scale = scale.contiguous()
        param_dtypes.add(_dtype_name(scale.dtype))
        out_inputs.append(scale)
    if has_bias:
        if not isinstance(bias, jt.Var) or tuple(int(s) for s in bias.shape) != (cout,):
            return None
        bias = bias.contiguous()
        param_dtypes.add(_dtype_name(bias.dtype))
        out_inputs.append(bias)
    param_is_fp32 = False
    if param_dtypes:
        if len(param_dtypes) > 1:
            return None
        pdt = next(iter(param_dtypes))
        if pdt == "float32":
            param_is_fp32 = True
        elif pdt != dtype_name:
            return None
    if has_residual:
        if (not isinstance(residual, jt.Var)
                or _dtype_name(residual.dtype) != dtype_name
                or tuple(int(s) for s in residual.shape) != (n, oh, ow, cout)
                or not residual._storage_is_contiguous()
                or residual._storage_offset() != 0):
            return None
        out_inputs.append(residual)

    with device_scope_like(x):
        u_filt = _transform_filter_u(filter_)
        v_in = jt.code(
            [36, p_tiles, cin],
            x.dtype,
            [x],
            cuda_header=_WINO4_CUDA_HEADER,
            cuda_src="""
            const int N = (int)in0->shape[0];
            const int H = (int)in0->shape[1];
            const int W = (int)in0->shape[2];
            const int C2 = (int)in0->shape[3] >> 1;
            const int pad_h = (int)data["ph"];
            const int pad_w = (int)data["pw"];
            const int tiles_h = (int)data["th"];
            const int tiles_w = (int)data["tw"];
            const int P = N * tiles_h * tiles_w;
            if (P > 0 && C2 > 0) {
                constexpr int threads = 128;
                const int bx = (C2 + threads - 1) / threads;
                _jt_wino4_in_nhwc_vec2_k<in0_type><<<dim3(bx, P), threads>>>(
                    reinterpret_cast<const uint32_t*>(in0_p),
                    reinterpret_cast<uint32_t*>(out0_p),
                    N, H, W, C2, pad_h, pad_w, tiles_h, tiles_w
                );
                CHECK(0 == cudaGetLastError());
            }
            """,
            data={"ph": float(ph), "pw": float(pw), "th": float(tiles_h), "tw": float(tiles_w)},
        ).stop_grad()

        # Batched Tensor Core GEMM (FP32 accumulate): [36, P, cin] @ [36, cin, cout] -> [36, P, cout]
        m_out = jt.nn.bmm(v_in, u_filt.transpose(0, 2, 1)).stop_grad()

        y_storage = jt.code(
            [n, oh, ow, cout],
            x.dtype,
            [m_out] + out_inputs,
            cuda_header=_WINO4_CUDA_HEADER,
            cuda_src=_out_launch_src(has_scale, has_bias, has_residual, act_id, param_is_fp32),
        ).stop_grad()

    from jittor.nn.functional._layout import channels_last_view
    return channels_last_view(y_storage), y_storage
