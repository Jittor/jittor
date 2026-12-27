"""CUDA fast path for 4-D group normalization, float32 and half precision.

For NCHW tensors with enough (sample, group) rows or moderate group sizes, the
forward pass runs as a single fused CUDA kernel (register-cached single-read
when a group fits in registers, or L1/L2 two-pass otherwise) using CUB-free
warp-shuffle Welford reductions with a common per-row reference. When rows are
few and groups are very large (e.g. batch 1-2 with giant spatial planes), NCHW
falls back to segmented per-(group, segment) statistics and an elementwise
apply kernel. Channels-last (NHWC) tensors stay NHWC via dedicated kernels.
"""

from functools import lru_cache
import math

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.flags import _stop_grad_outputs
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import backend_op, optional_kernel

_BACKEND_GROUP_NORM = backend_op('group_norm')
from jittor.nn.functional._layout import channels_last_source, channels_last_view, records_no_grad
from jittor.nn.functional.activation import offer_activation

from .batch_norm_training_cuda import (
    _PAIR, _THREADS, _WELFORD, _elementwise, _launch, _nhwc_reduction, _per_channel, _segments,
)


_GN_HALF_PACK_HELPERS = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float2 jt_gn_u32_to_f2_fp16(unsigned int u) {
    return __half22float2(__halves2half2(
        __ushort_as_half((unsigned short)(u & 0xffffu)),
        __ushort_as_half((unsigned short)(u >> 16))));
}
__device__ __forceinline__ unsigned int jt_gn_f2_to_u32_fp16(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return (unsigned int)__half_as_ushort(__low2half(h))
        | ((unsigned int)__half_as_ushort(__high2half(h)) << 16);
}
__device__ __forceinline__ float2 jt_gn_u32_to_f2_bf16(unsigned int u) {
    return __bfloat1622float2(__halves2bfloat162(
        __ushort_as_bfloat16((unsigned short)(u & 0xffffu)),
        __ushort_as_bfloat16((unsigned short)(u >> 16))));
}
__device__ __forceinline__ unsigned int jt_gn_f2_to_u32_bf16(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return (unsigned int)__bfloat16_as_ushort(__low2bfloat16(h))
        | ((unsigned int)__bfloat16_as_ushort(__high2bfloat16(h)) << 16);
}
template <typename T>
__device__ __forceinline__ float2 jt_gn_u32_to_f2(const T*, unsigned int) {
    return make_float2(0.0f, 0.0f);
}
__device__ __forceinline__ float2 jt_gn_u32_to_f2(const jittor::float16*, unsigned int u) {
    return jt_gn_u32_to_f2_fp16(u);
}
__device__ __forceinline__ float2 jt_gn_u32_to_f2(const jittor::bfloat16*, unsigned int u) {
    return jt_gn_u32_to_f2_bf16(u);
}
template <typename T>
__device__ __forceinline__ unsigned int jt_gn_f2_to_u32(const T*, float, float) {
    return 0u;
}
__device__ __forceinline__ unsigned int jt_gn_f2_to_u32(const jittor::float16*, float a, float b) {
    return jt_gn_f2_to_u32_fp16(a, b);
}
__device__ __forceinline__ unsigned int jt_gn_f2_to_u32(const jittor::bfloat16*, float a, float b) {
    return jt_gn_f2_to_u32_bf16(a, b);
}
"""


def _header():
    return (
        f"#include <{library_resource('cub', 'home')}cub/cub.cuh>\n"
        + _WELFORD + _PAIR + _GN_HALF_PACK_HELPERS
    )


@lru_cache(maxsize=1)
def _header_nchw():
    return _WELFORD + _PAIR + _GN_HALF_PACK_HELPERS + """
__device__ __forceinline__ float jt_gn_median3_finite(float a, float b, float c) {
    float fa = isfinite(a) ? a : 0.0f;
    float fb = isfinite(b) ? b : 0.0f;
    float fc = isfinite(c) ? c : 0.0f;
    return fmaxf(fminf(fa, fb), fminf(fmaxf(fa, fb), fc));
}
__device__ __forceinline__ JtBnWelford jt_gn_welford_combine(
        const JtBnWelford& a, const JtBnWelford& b) {
    if (b.n == 0.0f) return a;
    if (a.n == 0.0f) return b;
    float n = a.n + b.n;
    float delta = b.mean - a.mean;
    float wb = b.n / n;
    return {n, a.mean + delta * wb, a.m2 + b.m2 + delta * delta * a.n * wb};
}
template <int WIDTH>
__device__ __forceinline__ JtBnWelford jt_gn_warp_welford(JtBnWelford val) {
    #pragma unroll
    for (int offset = WIDTH >> 1; offset > 0; offset >>= 1) {
        JtBnWelford other{
            __shfl_down_sync(0xffffffffu, val.n, offset),
            __shfl_down_sync(0xffffffffu, val.mean, offset),
            __shfl_down_sync(0xffffffffu, val.m2, offset)
        };
        val = jt_gn_welford_combine(val, other);
    }
    return val;
}
template <int BLOCK_THREADS>
__device__ __forceinline__ JtBnWelford jt_gn_block_welford_total(JtBnWelford val) {
    constexpr int WARPS = BLOCK_THREADS >> 5;
    const int lane = threadIdx.x & 31;
    val = jt_gn_warp_welford<32>(val);
    if constexpr (WARPS == 1) {
        return val;
    } else {
        __shared__ float s_n[WARPS];
        __shared__ float s_m[WARPS];
        __shared__ float s_m2[WARPS];
        const int wid = threadIdx.x >> 5;
        if (lane == 0) {
            s_n[wid] = val.n;
            s_m[wid] = val.mean;
            s_m2[wid] = val.m2;
        }
        __syncthreads();
        JtBnWelford agg{0.0f, 0.0f, 0.0f};
        if (wid == 0) {
            agg = (lane < WARPS)
                ? JtBnWelford{s_n[lane], s_m[lane], s_m2[lane]}
                : JtBnWelford{0.0f, 0.0f, 0.0f};
            agg = jt_gn_warp_welford<WARPS>(agg);
        }
        return agg;
    }
}
template <int BLOCK_THREADS>
__device__ __forceinline__ void jt_gn_block_welford_mr(
        JtBnWelford val, float eps, float& out_mean, float& out_rstd) {
    constexpr int WARPS = BLOCK_THREADS >> 5;
    const int lane = threadIdx.x & 31;
    val = jt_gn_warp_welford<32>(val);
    if constexpr (WARPS == 1) {
        if (lane == 0) {
            val.m2 = rsqrtf(val.m2 / val.n + eps);
        }
        out_mean = __shfl_sync(0xffffffffu, val.mean, 0);
        out_rstd = __shfl_sync(0xffffffffu, val.m2, 0);
    } else {
        __shared__ float s_n[WARPS];
        __shared__ float s_m[WARPS];
        __shared__ float s_m2[WARPS];
        const int wid = threadIdx.x >> 5;
        if (lane == 0) {
            s_n[wid] = val.n;
            s_m[wid] = val.mean;
            s_m2[wid] = val.m2;
        }
        __syncthreads();
        if (wid == 0) {
            JtBnWelford agg = (lane < WARPS)
                ? JtBnWelford{s_n[lane], s_m[lane], s_m2[lane]}
                : JtBnWelford{0.0f, 0.0f, 0.0f};
            agg = jt_gn_warp_welford<WARPS>(agg);
            if (lane == 0) {
                s_m[0] = agg.mean;
                s_m2[0] = rsqrtf(agg.m2 / agg.n + eps);
            }
        }
        __syncthreads();
        out_mean = s_m[0];
        out_rstd = s_m2[0];
    }
}
"""


_ACTIVATIONS = {
    "": ("return z;", "return gs;"),
    "silu": ("return z / (1.0f + __expf(-z));",
             "float s = 1.0f / (1.0f + __expf(-z)); return gs * s * (1.0f + z * (1.0f - s));"),
}


def _group_norm_double_backward(
    grad_y, x, weight, bias, batch, channels, spatial, num_groups, eps, act,
    weight_val, bias_val, gg_x, gg_w, gg_b, input_mask, nhwc=False,
):
    """Exact second-order VJP for GroupNorm (+ optional SiLU) backward.

    Only invoked when a caller differentiates through the first-order backward;
    first-order forward and backward remain on the fast CUDA kernels.
    """
    has_weight = weight_val is None
    has_bias = bias_val is None
    if gg_x is None and gg_w is None and gg_b is None:
        return (None, None, None, None, None, None)

    cpg = channels // num_groups
    go_in = grad_y.permute(0, 3, 1, 2) if nhwc else grad_y
    x_in = x.permute(0, 3, 1, 2) if nhwc else x
    gg_x_in = gg_x.permute(0, 3, 1, 2) if (nhwc and gg_x is not None) else gg_x

    go_p = go_in.detach().float32()
    x_p = x_in.detach().float32()
    w_p = weight.detach().float32() if has_weight else None
    b_p = bias.detach().float32() if has_bias else None

    dep_go = True
    dep_x = (gg_x is not None) or (gg_w is not None) or (act != "" and gg_b is not None)
    dep_w = has_weight and ((gg_x is not None) or (act != "" and (gg_w is not None or gg_b is not None)))
    dep_b = has_bias and (act != "")

    targets = []
    target_slots = []
    if dep_go and input_mask[0] >= 0:
        go_p = go_p.start_grad()
        targets.append(go_p)
        target_slots.append(0)
    if dep_x and input_mask[1] >= 0:
        x_p = x_p.start_grad()
        targets.append(x_p)
        target_slots.append(1)
    if dep_w and input_mask[2] >= 0:
        w_p = w_p.start_grad()
        targets.append(w_p)
        target_slots.append(2)
    if dep_b and input_mask[3] >= 0:
        b_p = b_p.start_grad()
        targets.append(b_p)
        target_slots.append(3)
    if not targets:
        return (None, None, None, None, None, None)

    x_g = x_p.reshape((batch, num_groups, cpg, spatial))
    ref = x_g[:, :, :1, :1].detach()
    shifted = x_g - ref
    dx = shifted - shifted.mean(dims=[2, 3], keepdims=True)
    var = (dx * dx).mean(dims=[2, 3], keepdims=True)
    rstd = jt.rsqrt(var + float(eps))
    xhat = dx * rstd
    w_g = w_p.reshape((1, num_groups, cpg, 1)) if has_weight else float(weight_val)
    b_g = b_p.reshape((1, num_groups, cpg, 1)) if has_bias else float(bias_val)
    go_g = go_p.reshape((batch, num_groups, cpg, spatial))
    if act == "silu":
        z = xhat * w_g + b_g
        sig = jt.sigmoid(z)
        dz = go_g * (sig * (1.0 + z * (1.0 - sig)))
    else:
        dz = go_g

    loss = None
    if gg_x_in is not None:
        g_hat = dz * w_g
        mean_g = g_hat.mean(dims=[2, 3], keepdims=True)
        mean_gx = (g_hat * xhat).mean(dims=[2, 3], keepdims=True)
        gx_g = rstd * (g_hat - mean_g - xhat * mean_gx)
        term = (gx_g * gg_x_in.float32().reshape((batch, num_groups, cpg, spatial))).sum()
        loss = term if loss is None else (loss + term)
    if has_weight and gg_w is not None:
        gw_f = (dz * xhat).sum(dims=[0, 3]).reshape((channels,))
        term = (gw_f * gg_w.float32().reshape((channels,))).sum()
        loss = term if loss is None else (loss + term)
    if has_bias and gg_b is not None:
        gb_f = dz.sum(dims=[0, 3]).reshape((channels,))
        term = (gb_f * gg_b.float32().reshape((channels,))).sum()
        loss = term if loss is None else (loss + term)

    if loss is None:
        return (None, None, None, None, None, None)

    raw_grads = jt.grad(loss, targets)
    out = [None, None, None, None, None, None]
    orig_inputs = (grad_y, x, weight, bias)
    for slot, g in zip(target_slots, raw_grads):
        if nhwc and slot in (0, 1):
            g = g.permute(0, 2, 3, 1)
        orig = orig_inputs[slot]
        if g.dtype != orig.dtype:
            g = g.cast(orig.dtype)
        out[slot] = g
    return tuple(out)


def _nchw_single_pass_plan(rows, group_size, vector):
    """Select single-launch fused NCHW schedule or fall back to multi-segment."""
    row_segments, per_row_segment = _segments(rows, group_size)
    if vector > 1 and per_row_segment % vector != 0:
        per_row_segment += vector - (per_row_segment % vector)
        row_segments = max(1, -(-group_size // per_row_segment))
    use_single = (
        row_segments == 1
        or (rows >= 32 and group_size <= 65536)
        or (rows >= 16 and group_size <= 16384)
    )
    if not use_single:
        return None, row_segments, per_row_segment
    vec_items = group_size // vector
    if vec_items <= 32:
        fused_threads = 32
    elif vec_items <= 64:
        fused_threads = 64
    elif vec_items <= 128:
        fused_threads = 128
    elif vec_items <= 512:
        fused_threads = 256
    else:
        fused_threads = 512
    vec_per_thread = (vec_items + fused_threads - 1) // fused_threads
    vec_reg_limit = 8 if vector == 8 else 6
    use_reg_cache = (vector > 1) and (vec_per_thread <= vec_reg_limit)
    scalar_per_thread = (group_size + fused_threads - 1) // fused_threads
    use_scalar_reg_cache = scalar_per_thread <= 16
    return (
        fused_threads, vec_items, vec_per_thread, use_reg_cache,
        scalar_per_thread, use_scalar_reg_cache,
    ), row_segments, per_row_segment


def _build_nchw_fused_fwd(
    batch, channels, spatial, num_groups, eps, vector, act, dtype,
    weight_val, bias_val, save_stats, plan,
):
    """Emit a single-launch fused NCHW GroupNorm forward kernel (no CUB, no partial buffer)."""
    (fused_threads, vec_items, vec_per_thread, use_reg_cache,
     scalar_per_thread, use_scalar_reg_cache) = plan
    has_weight = weight_val is None
    has_bias = bias_val is None
    cpg = channels // num_groups
    group_size = cpg * spatial
    rows = batch * num_groups
    grid_blocks = max(1, min(rows, 65535))
    forward_act, grad_act = _ACTIVATIONS[act]
    header = _header_nchw() + f"""
    __device__ __forceinline__ float jt_gn_act(float z) {{ {forward_act} }}
    __device__ __forceinline__ float jt_gn_act_grad(float gs, float z) {{ {grad_act} }}
    """

    fwd_w_idx = 1 if has_weight else -1
    fwd_b_idx = (2 if has_weight else 1) if has_bias else -1
    params = ["const in0_type* __restrict__ x"]
    call_args = ["in0_p"]
    if has_weight:
        params.append(f"const in{fwd_w_idx}_type* __restrict__ weight")
        call_args.append(f"in{fwd_w_idx}_p")
    if has_bias:
        params.append(f"const in{fwd_b_idx}_type* __restrict__ bias")
        call_args.append(f"in{fwd_b_idx}_p")
    params.append("out0_type* __restrict__ y")
    call_args.append("out0_p")
    if save_stats:
        params.extend(["float* __restrict__ mean", "float* __restrict__ rstd"])
        call_args.extend(["out1_p", "out2_p"])
    sig = ", ".join(params)
    call = ", ".join(call_args)

    lb = "__launch_bounds__(512, 2)" if fused_threads == 512 else f"__launch_bounds__({fused_threads})"
    w_const = f"static_cast<float>({float(weight_val):.9g})" if not has_weight else ""
    b_const = f"static_cast<float>({float(bias_val):.9g})" if not has_bias else ""
    save_mr = (
        f"if (threadIdx.x == 0) {{ mean[row] = ref; mean[(long long)row + {rows}LL] = m_off; rstd[row] = r; }}"
        if save_stats else ""
    )

    has_affine = has_weight or has_bias
    if rows > grid_blocks:
        row_loop_open = f"for (long long row = (long long)blockIdx.x; row < {rows}LL; row += (long long)gridDim.x) {{"
        row_loop_close = "}"
        row_end_sync = (
            f"if (row + (long long)gridDim.x < {rows}LL) __syncthreads();"
            if fused_threads >= 64
            else ""
        )
        c_base_decl = f"const int c_base = (int)(row % {num_groups}LL) * {cpg};" if has_affine else ""
    else:
        row_loop_open = "const int row = blockIdx.x;"
        row_loop_close = ""
        row_end_sync = ""
        c_base_decl = f"const int c_base = (row % {num_groups}) * {cpg};" if has_affine else ""

    lc_s_decl = f"int lc = idx / {spatial};" if has_affine else ""
    lc_v_decl = f"int lc = idx / {spatial // vector};" if (has_affine and vector > 1) else ""
    u2f = "jt_gn_u32_to_f2_fp16" if dtype == "float16" else "jt_gn_u32_to_f2_bf16"
    f2u = "jt_gn_f2_to_u32_fp16" if dtype == "float16" else "jt_gn_f2_to_u32_bf16"
    mid_idx = group_size // 2
    last_idx = group_size - 1
    ref_init = (
        f"float ref = jt_gn_median3_finite(\n"
        f"                static_cast<float>(x[base]),\n"
        f"                static_cast<float>(x[base + {mid_idx}LL]),\n"
        f"                static_cast<float>(x[base + {last_idx}LL]));"
    )
    recenter_sync = "__syncthreads();" if fused_threads >= 64 else ""

    use_smem_wb_scalar = use_scalar_reg_cache and has_affine and fused_threads >= 64 and cpg <= 256
    smem_decl_s = ""
    smem_load_s = ""
    if use_smem_wb_scalar:
        if has_weight:
            smem_decl_s += f"__shared__ float s_w[{cpg}];\n"
            smem_load_s += f"for (int lc = threadIdx.x; lc < {cpg}; lc += {fused_threads}) s_w[lc] = static_cast<float>(weight[c_base + lc]);\n"
        if has_bias:
            smem_decl_s += f"__shared__ float s_b[{cpg}];\n"
            smem_load_s += f"for (int lc = threadIdx.x; lc < {cpg}; lc += {fused_threads}) s_b[lc] = static_cast<float>(bias[c_base + lc]);\n"
    w_s_expr = ("s_w[lc]" if use_smem_wb_scalar else "static_cast<float>(weight[c_base + lc])") if has_weight else w_const
    b_s_expr = ("s_b[lc]" if use_smem_wb_scalar else "static_cast<float>(bias[c_base + lc])") if has_bias else b_const

    if use_scalar_reg_cache:
        scalar_body = f"""
        {smem_decl_s}
        {row_loop_open}
            {c_base_decl}
            const long long base = (long long)row * {group_size}LL;
            {smem_load_s}
            {ref_init}
            float cache[{scalar_per_thread}];
            #pragma unroll
            for (int k = 0; k < {scalar_per_thread}; ++k) {{
                int idx = threadIdx.x + k * {fused_threads};
                if (idx < {group_size}) {{
                    cache[k] = static_cast<float>(x[base + idx]);
                }}
            }}
            float m_off, r;
            for (int _pass = 0; _pass < 2; ++_pass) {{
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                #pragma unroll
                for (int k = 0; k < {scalar_per_thread}; ++k) {{
                    int idx = threadIdx.x + k * {fused_threads};
                    if (idx < {group_size}) {{
                        float d = cache[k] - ref;
                        local.n += 1.0f;
                        float _delta = d - local.mean;
                        local.mean += _delta / local.n;
                        local.m2 += _delta * (d - local.mean);
                    }}
                }}
                jt_gn_block_welford_mr<{fused_threads}>(local, static_cast<float>({eps:.9g}), m_off, r);
                if (_pass == 0 && fabsf(m_off) * r > 1.0f && isfinite(m_off) && isfinite(ref + m_off)) {{
                    ref += m_off;
                    {recenter_sync}
                }} else {{
                    break;
                }}
            }}
            {save_mr}
            #pragma unroll
            for (int k = 0; k < {scalar_per_thread}; ++k) {{
                int idx = threadIdx.x + k * {fused_threads};
                if (idx < {group_size}) {{
                    {lc_s_decl}
                    float w = {w_s_expr};
                    float b = {b_s_expr};
                    y[base + idx] = out0_type(jt_gn_act(fmaf(((cache[k] - ref) - m_off) * r, w, b)));
                }}
            }}
            {row_end_sync}
        {row_loop_close}
        """
    else:
        w_sc_loop = "static_cast<float>(weight[c_base + lc])" if has_weight else w_const
        b_sc_loop = "static_cast<float>(bias[c_base + lc])" if has_bias else b_const
        if spatial >= fused_threads:
            scalar_apply_2p = f"""
            for (int lc = 0; lc < {cpg}; ++lc) {{
                float w = {w_sc_loop};
                float b = {b_sc_loop};
                const long long c_off = base + (long long)lc * {spatial}LL;
                for (int j = threadIdx.x; j < {spatial}; j += {fused_threads}) {{
                    float d = static_cast<float>(x[c_off + j]) - ref;
                    y[c_off + j] = out0_type(jt_gn_act(fmaf((d - m_off) * r, w, b)));
                }}
            }}
            """
        else:
            lc_s_flat = (
                "int lc = idx;" if (has_affine and spatial == 1)
                else (f"int lc = idx / {spatial};" if has_affine else "")
            )
            scalar_apply_2p = f"""
            for (int idx = threadIdx.x; idx < {group_size}; idx += {fused_threads}) {{
                {lc_s_flat}
                float w = {w_sc_loop};
                float b = {b_sc_loop};
                float d = static_cast<float>(x[base + idx]) - ref;
                y[base + idx] = out0_type(jt_gn_act(fmaf((d - m_off) * r, w, b)));
            }}
            """
        scalar_body = f"""
        {row_loop_open}
            {c_base_decl}
            const long long base = (long long)row * {group_size}LL;
            {ref_init}
            float m_off, r;
            for (int _pass = 0; _pass < 2; ++_pass) {{
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                int idx = threadIdx.x;
                for (; (long long)idx + {3 * fused_threads}LL < {group_size}LL; idx += {4 * fused_threads}) {{
                    float _d0 = static_cast<float>(x[base + idx]) - ref;
                    float _d1 = static_cast<float>(x[base + idx + {fused_threads}]) - ref;
                    float _d2 = static_cast<float>(x[base + idx + {2 * fused_threads}]) - ref;
                    float _d3 = static_cast<float>(x[base + idx + {3 * fused_threads}]) - ref;
                    float _bm = 0.25f * ((_d0 + _d1) + (_d2 + _d3));
                    float _e0 = _d0 - _bm, _e1 = _d1 - _bm, _e2 = _d2 - _bm, _e3 = _d3 - _bm;
                    float _bm2 = (_e0 * _e0 + _e1 * _e1) + (_e2 * _e2 + _e3 * _e3);
                    local = jt_gn_welford_combine(local, JtBnWelford{{4.0f, _bm, _bm2}});
                }}
                for (; idx < {group_size}; idx += {fused_threads}) {{
                    float d = static_cast<float>(x[base + idx]) - ref;
                    local.n += 1.0f;
                    float _delta = d - local.mean;
                    local.mean += _delta / local.n;
                    local.m2 += _delta * (d - local.mean);
                }}
                jt_gn_block_welford_mr<{fused_threads}>(local, static_cast<float>({eps:.9g}), m_off, r);
                if (_pass == 0 && fabsf(m_off) * r > 1.0f && isfinite(m_off) && isfinite(ref + m_off)) {{
                    ref += m_off;
                    {recenter_sync}
                }} else {{
                    break;
                }}
            }}
            {save_mr}
            {scalar_apply_2p}
            {row_end_sync}
        {row_loop_close}
        """

    k_scalar = f"""
    __global__ {lb} static void group_norm_fused_scalar({sig}) {{
        {scalar_body}
    }}
    """
    if vector == 1:
        launch = f"group_norm_fused_scalar<<<{grid_blocks}, {fused_threads}>>>({call});\nCHECK(0 == cudaGetLastError());"
        return header, k_scalar + launch

    plane_v = spatial // vector
    vec_t = "uint4" if vector == 8 else "float4"
    use_smem_wb = use_reg_cache and has_affine and fused_threads >= 64 and cpg <= 256
    smem_decl_v = ""
    smem_load_v = ""
    if use_smem_wb:
        if has_weight:
            smem_decl_v += f"__shared__ float s_w[{cpg}];\n"
            smem_load_v += f"for (int lc = threadIdx.x; lc < {cpg}; lc += {fused_threads}) s_w[lc] = static_cast<float>(weight[c_base + lc]);\n"
        if has_bias:
            smem_decl_v += f"__shared__ float s_b[{cpg}];\n"
            smem_load_v += f"for (int lc = threadIdx.x; lc < {cpg}; lc += {fused_threads}) s_b[lc] = static_cast<float>(bias[c_base + lc]);\n"
    w_v_expr = ("s_w[lc]" if use_smem_wb else "static_cast<float>(weight[c_base + lc])") if has_weight else w_const
    b_v_expr = ("s_b[lc]" if use_smem_wb else "static_cast<float>(bias[c_base + lc])") if has_bias else b_const

    if vector == 8:
        vec_accum = f"""
            {{
                float2 _p0 = {u2f}(raw.x), _p1 = {u2f}(raw.y);
                float _d0 = _p0.x - ref, _d1 = _p0.y - ref, _d2 = _p1.x - ref, _d3 = _p1.y - ref;
                float _bm = 0.25f * ((_d0 + _d1) + (_d2 + _d3));
                float _e0 = _d0 - _bm, _e1 = _d1 - _bm, _e2 = _d2 - _bm, _e3 = _d3 - _bm;
                float _bm2 = (_e0 * _e0 + _e1 * _e1) + (_e2 * _e2 + _e3 * _e3);
                local = jt_gn_welford_combine(local, JtBnWelford{{4.0f, _bm, _bm2}});
                _p0 = {u2f}(raw.z); _p1 = {u2f}(raw.w);
                _d0 = _p0.x - ref; _d1 = _p0.y - ref; _d2 = _p1.x - ref; _d3 = _p1.y - ref;
                _bm = 0.25f * ((_d0 + _d1) + (_d2 + _d3));
                _e0 = _d0 - _bm; _e1 = _d1 - _bm; _e2 = _d2 - _bm; _e3 = _d3 - _bm;
                _bm2 = (_e0 * _e0 + _e1 * _e1) + (_e2 * _e2 + _e3 * _e3);
                local = jt_gn_welford_combine(local, JtBnWelford{{4.0f, _bm, _bm2}});
            }}
        """
        vec_apply = f"""
            uint4 out_raw;
            {{
                float2 _p = {u2f}(raw.x);
                out_raw.x = {f2u}(jt_gn_act(fmaf(((_p.x - ref) - m_off) * r, w, b)), jt_gn_act(fmaf(((_p.y - ref) - m_off) * r, w, b)));
                _p = {u2f}(raw.y);
                out_raw.y = {f2u}(jt_gn_act(fmaf(((_p.x - ref) - m_off) * r, w, b)), jt_gn_act(fmaf(((_p.y - ref) - m_off) * r, w, b)));
                _p = {u2f}(raw.z);
                out_raw.z = {f2u}(jt_gn_act(fmaf(((_p.x - ref) - m_off) * r, w, b)), jt_gn_act(fmaf(((_p.y - ref) - m_off) * r, w, b)));
                _p = {u2f}(raw.w);
                out_raw.w = {f2u}(jt_gn_act(fmaf(((_p.x - ref) - m_off) * r, w, b)), jt_gn_act(fmaf(((_p.y - ref) - m_off) * r, w, b)));
            }}
        """
    else:
        vec_accum = """
            {
                float _d0 = raw.x - ref, _d1 = raw.y - ref, _d2 = raw.z - ref, _d3 = raw.w - ref;
                float _bm = 0.25f * ((_d0 + _d1) + (_d2 + _d3));
                float _e0 = _d0 - _bm, _e1 = _d1 - _bm, _e2 = _d2 - _bm, _e3 = _d3 - _bm;
                float _bm2 = (_e0 * _e0 + _e1 * _e1) + (_e2 * _e2 + _e3 * _e3);
                local = jt_gn_welford_combine(local, JtBnWelford{4.0f, _bm, _bm2});
            }
        """
        vec_apply = """
            float4 out_raw = make_float4(
                jt_gn_act(fmaf(((raw.x - ref) - m_off) * r, w, b)),
                jt_gn_act(fmaf(((raw.y - ref) - m_off) * r, w, b)),
                jt_gn_act(fmaf(((raw.z - ref) - m_off) * r, w, b)),
                jt_gn_act(fmaf(((raw.w - ref) - m_off) * r, w, b)));
        """

    if use_reg_cache:
        exact_div = (vec_items == vec_per_thread * fused_threads)
        guard_open = "" if exact_div else f"if (idx < {vec_items}) {{"
        guard_close = "" if exact_div else "}"
        vec_body = f"""
        {smem_decl_v}
        {row_loop_open}
            {c_base_decl}
            const long long base = (long long)row * {group_size}LL;
            const {vec_t}* __restrict__ xg = reinterpret_cast<const {vec_t}*>(x + base);
            {vec_t}* __restrict__ yg = reinterpret_cast<{vec_t}*>(y + base);
            {smem_load_v}
            {ref_init}
            {vec_t} cache[{vec_per_thread}];
            #pragma unroll
            for (int k = 0; k < {vec_per_thread}; ++k) {{
                int idx = threadIdx.x + k * {fused_threads};
                {guard_open}
                    cache[k] = xg[idx];
                {guard_close}
            }}
            float m_off, r;
            for (int _pass = 0; _pass < 2; ++_pass) {{
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                #pragma unroll
                for (int k = 0; k < {vec_per_thread}; ++k) {{
                    {"" if exact_div else f"int idx = threadIdx.x + k * {fused_threads};"}
                    {guard_open}
                        {vec_t} raw = cache[k];
                        {vec_accum}
                    {guard_close}
                }}
                jt_gn_block_welford_mr<{fused_threads}>(local, static_cast<float>({eps:.9g}), m_off, r);
                if (_pass == 0 && fabsf(m_off) * r > 1.0f && isfinite(m_off) && isfinite(ref + m_off)) {{
                    ref += m_off;
                    {recenter_sync}
                }} else {{
                    break;
                }}
            }}
            {save_mr}
            #pragma unroll
            for (int k = 0; k < {vec_per_thread}; ++k) {{
                int idx = threadIdx.x + k * {fused_threads};
                {guard_open}
                    {lc_v_decl}
                    float w = {w_v_expr};
                    float b = {b_v_expr};
                    {vec_t} raw = cache[k];
                    {vec_apply}
                    yg[idx] = out_raw;
                {guard_close}
            }}
            {row_end_sync}
        {row_loop_close}
        """
    else:
        w_vc_loop = "static_cast<float>(weight[c_base + lc])" if has_weight else w_const
        b_vc_loop = "static_cast<float>(bias[c_base + lc])" if has_bias else b_const
        if plane_v >= fused_threads:
            vec_apply_2p = f"""
            for (int lc = 0; lc < {cpg}; ++lc) {{
                float w = {w_vc_loop};
                float b = {b_vc_loop};
                const {vec_t}* __restrict__ xc = xg + (long long)lc * {plane_v}LL;
                {vec_t}* __restrict__ yc = yg + (long long)lc * {plane_v}LL;
                for (int j = threadIdx.x; j < {plane_v}; j += {fused_threads}) {{
                    {vec_t} raw = xc[j];
                    {vec_apply}
                    yc[j] = out_raw;
                }}
            }}
            """
        else:
            lc_v_flat = (
                "int lc = idx;" if (has_affine and plane_v == 1)
                else (f"int lc = idx / {plane_v};" if has_affine else "")
            )
            vec_apply_2p = f"""
            for (int idx = threadIdx.x; idx < {vec_items}; idx += {fused_threads}) {{
                {lc_v_flat}
                float w = {w_vc_loop};
                float b = {b_vc_loop};
                {vec_t} raw = xg[idx];
                {vec_apply}
                yg[idx] = out_raw;
            }}
            """
        vec_body = f"""
        {row_loop_open}
            {c_base_decl}
            const long long base = (long long)row * {group_size}LL;
            const {vec_t}* __restrict__ xg = reinterpret_cast<const {vec_t}*>(x + base);
            {vec_t}* __restrict__ yg = reinterpret_cast<{vec_t}*>(y + base);
            {ref_init}
            float m_off, r;
            for (int _pass = 0; _pass < 2; ++_pass) {{
                JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                for (int idx = threadIdx.x; idx < {vec_items}; idx += {fused_threads}) {{
                    {vec_t} raw = xg[idx];
                    {vec_accum}
                }}
                jt_gn_block_welford_mr<{fused_threads}>(local, static_cast<float>({eps:.9g}), m_off, r);
                if (_pass == 0 && fabsf(m_off) * r > 1.0f && isfinite(m_off) && isfinite(ref + m_off)) {{
                    ref += m_off;
                    {recenter_sync}
                }} else {{
                    break;
                }}
            }}
            {save_mr}
            {vec_apply_2p}
            {row_end_sync}
        {row_loop_close}
        """

    k_vec = f"""
    __global__ {lb} static void group_norm_fused_vec({sig}) {{
        {vec_body}
    }}
    """
    launch = (
        f"if ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)\n"
        f"    group_norm_fused_vec<<<{grid_blocks}, {fused_threads}>>>({call});\n"
        f"else\n"
        f"    group_norm_fused_scalar<<<{grid_blocks}, {fused_threads}>>>({call});\n"
        f"CHECK(0 == cudaGetLastError());"
    )
    return header, k_scalar + k_vec + launch


@lru_cache(maxsize=256)
def _group_norm_infer_spec(
    batch, channels, spatial, num_groups, eps, vector, act, dtype,
    weight_val, bias_val,
):
    """Cached forward-only CUDA code specification for no-grad NCHW GroupNorm."""
    cpg = channels // num_groups
    group_size = cpg * spatial
    rows = batch * num_groups
    plan, _, _ = _nchw_single_pass_plan(rows, group_size, vector)
    if plan is not None:
        header, fwd_src = _build_nchw_fused_fwd(
            batch, channels, spatial, num_groups, eps, vector, act, dtype,
            weight_val, bias_val, save_stats=False, plan=plan,
        )
        return True, header, fwd_src
    return False, None, None


def _group_norm_cuda_cls(
    shape, num_groups, eps, vector=1, act="", dtype="float32",
    weight_val=None, bias_val=None,
):
    batch = int(shape[0])
    channels = int(shape[1])
    spatial = math.prod(int(d) for d in shape[2:]) if len(shape) > 2 else 1
    return _group_norm_cuda_cls_by_dims(
        batch, channels, spatial, int(num_groups), float(eps),
        vector, act, dtype, weight_val, bias_val,
    )


@lru_cache(maxsize=128)
def _group_norm_cuda_cls_by_dims(
    batch, channels, spatial, num_groups, eps, vector=1, act="", dtype="float32",
    weight_val=None, bias_val=None,
):
    has_weight = weight_val is None
    has_bias = bias_val is None
    channels_per_group = channels // num_groups
    group_size = channels_per_group * spatial
    rows = batch * num_groups
    total = rows * group_size
    single_plan, row_segments, per_row_segment = _nchw_single_pass_plan(
        rows, group_size, vector,
    )
    use_single_pass = single_plan is not None
    row_parts = row_segments * rows
    # The backward reads x and the gradient once for its sums, a plane -- one
    # channel of one sample -- or a chunk of one a block: every sum it needs
    # is a per-plane sum of dy' and dy' * xhat (dy' the gradient through the
    # activation), weighted by the channel's weight for the per-group ones.
    planes = batch * channels
    target_chunks = max(1, -(-1024 // max(planes, 1)))
    per_chunk = max(256, min(4096, -(-spatial // target_chunks)))
    per_chunk = ((per_chunk + 7) // 8) * 8
    chunks = max(1, -(-spatial // per_chunk))
    plane_parts = chunks * planes
    if dtype in ("float16", "bfloat16") and spatial % 8 == 0:
        plane_vector = 8
        bwd_vector = 8
    elif dtype == "float32" and spatial % 4 == 0:
        plane_vector = 4
        bwd_vector = 4
    else:
        plane_vector = 1
        bwd_vector = 1
    forward_act, grad_act = _ACTIVATIONS[act]
    # The activation, and its gradient from the normalized value, which the
    # backward recomputes from x rather than store: xhat * w + b.
    header = _header_nchw() + f"""
    __device__ __forceinline__ float jt_gn_act(float z) {{ {forward_act} }}
    __device__ __forceinline__ float jt_gn_act_grad(float gs, float z) {{ {grad_act} }}
    __device__ unsigned int jt_gn_nchw_done[{rows}];
    """

    # Build input/output slot bindings cleanly for optional weight/bias.
    # Forward inputs: in0=x, [weight], [bias]
    fwd_w_idx = 1 if has_weight else -1
    fwd_b_idx = (2 if has_weight else 1) if has_bias else -1
    fwd_apply_params = ["const in0_type* x"]
    fwd_apply_args = ["in0_p"]
    if has_weight:
        fwd_apply_params.append(f"const in{fwd_w_idx}_type* weight")
        fwd_apply_args.append(f"in{fwd_w_idx}_p")
    if has_bias:
        fwd_apply_params.append(f"const in{fwd_b_idx}_type* bias")
        fwd_apply_args.append(f"in{fwd_b_idx}_p")
    fwd_apply_params.extend(["const float* mean", "const float* rstd", "out0_type* y"])
    fwd_apply_args.extend(["out1_p", "out2_p", "out0_p"])
    fwd_apply_sig = ", ".join(fwd_apply_params)
    fwd_apply_call = ", ".join(fwd_apply_args)

    w_expr = "static_cast<float>(weight[channel])" if has_weight else f"static_cast<float>({float(weight_val):.9g})"
    b_expr = "static_cast<float>(bias[channel])" if has_bias else f"static_cast<float>({float(bias_val):.9g})"
    w_c_expr = "static_cast<float>(weight[c])" if has_weight else f"static_cast<float>({float(weight_val):.9g})"

    # Backward inputs: in0=grad_y, in1=x, in2=mean, in3=rstd, [weight], [bias]
    bwd_w_idx = 4 if has_weight else -1
    bwd_b_idx = (5 if has_weight else 4) if has_bias else -1
    # Backward outputs: out0=grad_x, [grad_weight], [grad_bias], partial, coef
    bwd_gw_idx = 1 if has_weight else -1
    bwd_gb_idx = (2 if has_weight else 1) if has_bias else -1
    bwd_partial_idx = 1 + int(has_weight) + int(has_bias)
    bwd_coef_idx = bwd_partial_idx + 1

    def _grid_blocks(items):
        return max(1, min(-(-items // _THREADS), 65535 * 8))

    def _idx_type(items, blocks):
        # Grid-stride `i += stride` must not overflow signed 32-bit int.
        return "int" if (items + blocks * _THREADS) < (1 << 31) else "long long"

    # For an item i of the tensor: its (sample, group) row and its channel.
    def _locate(width):
        items = total // width
        idx_t = _idx_type(items, _grid_blocks(items))
        sfx = "LL" if idx_t == "long long" else ""
        gplane = group_size // width
        return f"""
        {idx_t} row = i / {gplane}{sfx};
        int channel = c;
        """

    def body(width, text):
        return _locate(width) + text

    apply_scalar = body(1, f"""
        float m = static_cast<float>(mean[row]);
        float r = static_cast<float>(rstd[row]);
        float w = {w_expr};
        float b = {b_expr};
        float xhat = (static_cast<float>(x[i]) - m) * r;
        y[i] = out0_type(jt_gn_act(xhat * w + b));
    """)
    u2f = "jt_gn_u32_to_f2_fp16" if dtype == "float16" else "jt_gn_u32_to_f2_bf16"
    f2u = "jt_gn_f2_to_u32_fp16" if dtype == "float16" else "jt_gn_f2_to_u32_bf16"
    if vector == 8:
        vec_t = "uint4"
        vec_bytes = 16
        apply_vec = body(8, f"""
        float m = mean[row], r = rstd[row], w = {w_expr}, b = {b_expr};
        uint4 raw = reinterpret_cast<const uint4*>(x)[i];
        float2 p0 = {u2f}(raw.x), p1 = {u2f}(raw.y), p2 = {u2f}(raw.z), p3 = {u2f}(raw.w);
        uint4 out_raw;
        out_raw.x = {f2u}(jt_gn_act(((p0.x - m) * r) * w + b), jt_gn_act(((p0.y - m) * r) * w + b));
        out_raw.y = {f2u}(jt_gn_act(((p1.x - m) * r) * w + b), jt_gn_act(((p1.y - m) * r) * w + b));
        out_raw.z = {f2u}(jt_gn_act(((p2.x - m) * r) * w + b), jt_gn_act(((p2.y - m) * r) * w + b));
        out_raw.w = {f2u}(jt_gn_act(((p3.x - m) * r) * w + b), jt_gn_act(((p3.y - m) * r) * w + b));
        reinterpret_cast<uint4*>(y)[i] = out_raw;
        """)
    else:
        vec_t = "float4"
        vec_bytes = 16
        apply_vec = body(4, f"""
        float m = mean[row], r = rstd[row], w = {w_expr}, b = {b_expr};
        float4 v = reinterpret_cast<const float4*>(x)[i];
        reinterpret_cast<float4*>(y)[i] = make_float4(
            jt_gn_act(((v.x - m) * r) * w + b), jt_gn_act(((v.y - m) * r) * w + b),
            jt_gn_act(((v.z - m) * r) * w + b), jt_gn_act(((v.w - m) * r) * w + b));
        """)

    if use_single_pass:
        bwd_center_decl = (
            f"float ref = mean[row], center = mean[(long long)row + {rows}LL];"
        )
        def _bwd_xhat(expr):
            return f"((({expr}) - ref) - center) * r"
        def _bwd_pre(h_expr):
            return f"fmaf({h_expr}, w, shift)"
    else:
        bwd_center_decl = "float center = mean[row];"
        def _bwd_xhat(expr):
            return f"(({expr}) - center) * r"
        def _bwd_pre(h_expr):
            return f"{h_expr} * w + shift"

    grad_scalar = body(1, f"""
        float r = rstd[row], w = {w_expr};
        float shift = {b_expr};
        {bwd_center_decl}
        float xhat = {_bwd_xhat("static_cast<float>(x[i])")};
        float g = jt_gn_act_grad(static_cast<float>(grad_y[i]),
                                 {_bwd_pre("xhat")}) * w;
        grad_x[i] = out0_type(r * (g - coef[row] - xhat * coef[{rows} + row]));
    """)
    if bwd_vector == 8:
        grad_vec = body(8, f"""
        float r = rstd[row], w = {w_expr};
        float shift = {b_expr};
        {bwd_center_decl}
        float mg = coef[row], mgx = coef[{rows} + row];
        uint4 raw_dy = reinterpret_cast<const uint4*>(grad_y)[i];
        uint4 raw_x = reinterpret_cast<const uint4*>(x)[i];
        float2 g0 = {u2f}(raw_dy.x), g1 = {u2f}(raw_dy.y), g2 = {u2f}(raw_dy.z), g3 = {u2f}(raw_dy.w);
        float2 x0 = {u2f}(raw_x.x), x1 = {u2f}(raw_x.y), x2 = {u2f}(raw_x.z), x3 = {u2f}(raw_x.w);
        float h0 = {_bwd_xhat("x0.x")}, h1 = {_bwd_xhat("x0.y")};
        float h2 = {_bwd_xhat("x1.x")}, h3 = {_bwd_xhat("x1.y")};
        float h4 = {_bwd_xhat("x2.x")}, h5 = {_bwd_xhat("x2.y")};
        float h6 = {_bwd_xhat("x3.x")}, h7 = {_bwd_xhat("x3.y")};
        uint4 out_raw;
        out_raw.x = {f2u}(
            r * (jt_gn_act_grad(g0.x, {_bwd_pre("h0")}) * w - mg - h0 * mgx),
            r * (jt_gn_act_grad(g0.y, {_bwd_pre("h1")}) * w - mg - h1 * mgx));
        out_raw.y = {f2u}(
            r * (jt_gn_act_grad(g1.x, {_bwd_pre("h2")}) * w - mg - h2 * mgx),
            r * (jt_gn_act_grad(g1.y, {_bwd_pre("h3")}) * w - mg - h3 * mgx));
        out_raw.z = {f2u}(
            r * (jt_gn_act_grad(g2.x, {_bwd_pre("h4")}) * w - mg - h4 * mgx),
            r * (jt_gn_act_grad(g2.y, {_bwd_pre("h5")}) * w - mg - h5 * mgx));
        out_raw.w = {f2u}(
            r * (jt_gn_act_grad(g3.x, {_bwd_pre("h6")}) * w - mg - h6 * mgx),
            r * (jt_gn_act_grad(g3.y, {_bwd_pre("h7")}) * w - mg - h7 * mgx));
        reinterpret_cast<uint4*>(grad_x)[i] = out_raw;
        """)
    else:
        grad_vec = body(4, f"""
        float r = rstd[row], w = {w_expr};
        float shift = {b_expr};
        {bwd_center_decl}
        float mg = coef[row], mgx = coef[{rows} + row];
        float4 dy = reinterpret_cast<const float4*>(grad_y)[i];
        float4 v = reinterpret_cast<const float4*>(x)[i];
        float hx = {_bwd_xhat("v.x")}, hy = {_bwd_xhat("v.y")};
        float hz = {_bwd_xhat("v.z")}, hw = {_bwd_xhat("v.w")};
        float4 out;
        out.x = r * (jt_gn_act_grad(dy.x, {_bwd_pre("hx")}) * w - mg - hx * mgx);
        out.y = r * (jt_gn_act_grad(dy.y, {_bwd_pre("hy")}) * w - mg - hy * mgx);
        out.z = r * (jt_gn_act_grad(dy.z, {_bwd_pre("hz")}) * w - mg - hz * mgx);
        out.w = r * (jt_gn_act_grad(dy.w, {_bwd_pre("hw")}) * w - mg - hw * mgx);
        reinterpret_cast<float4*>(grad_x)[i] = out;
        """)

    def _finish_row_block(is_single_seg):
        if is_single_seg:
            return f"""
                    if (threadIdx.x == 0) {{
                        mean[row] = total.mean;
                        rstd[row] = rsqrtf(total.m2 / total.n + static_cast<float>({eps:.9g}));
                    }}
            """
        return f"""
                    __shared__ bool last;
                    if (threadIdx.x == 0) {{
                        int slot = blockIdx.y * {rows} + row;
                        partial[slot] = total.n;
                        partial[{row_parts} + slot] = total.mean;
                        partial[{2 * row_parts} + slot] = total.m2;
                        __threadfence();
                        last = atomicAdd(&jt_gn_nchw_done[row], 1u) == {row_segments - 1}u;
                    }}
                    __syncthreads();
                    if (!last || threadIdx.x >= 32) return;
                    __threadfence();
                    JtBnWelford agg{{0.0f, 0.0f, 0.0f}};
                    for (int s = threadIdx.x; s < {row_segments}; s += 32) {{
                        int slot = s * {rows} + row;
                        JtBnWelford part{{__ldcg(partial + slot), __ldcg(partial + {row_parts} + slot),
                                          __ldcg(partial + {2 * row_parts} + slot)}};
                        agg = JtBnWelfordSum()(agg, part);
                    }}
                    for (int offset = 16; offset > 0; offset >>= 1) {{
                        JtBnWelford other{{__shfl_down_sync(0xffffffffu, agg.n, offset),
                                           __shfl_down_sync(0xffffffffu, agg.mean, offset),
                                           __shfl_down_sync(0xffffffffu, agg.m2, offset)}};
                        agg = JtBnWelfordSum()(agg, other);
                    }}
                    if (threadIdx.x == 0) {{
                        mean[row] = agg.mean;
                        rstd[row] = rsqrtf(agg.m2 / agg.n + static_cast<float>({eps:.9g}));
                        jt_gn_nchw_done[row] = 0u;
                    }}
        """

    stats_finish = _finish_row_block(row_segments == 1)
    if vector > 1:
        if vector == 8:
            vec_stats_step = f"""
                        uint4 raw = xv[j];
                        float2 p0 = {u2f}(raw.x), p1 = {u2f}(raw.y), p2 = {u2f}(raw.z), p3 = {u2f}(raw.w);
                        if (cnt == 0) ref = p0.x;
                        float d0 = p0.x - ref, d1 = p0.y - ref, d2 = p1.x - ref, d3 = p1.y - ref;
                        float d4 = p2.x - ref, d5 = p2.y - ref, d6 = p3.x - ref, d7 = p3.y - ref;
                        s1 += (d0 + d1) + (d2 + d3) + (d4 + d5) + (d6 + d7);
                        s2 += (d0*d0 + d1*d1) + (d2*d2 + d3*d3) + (d4*d4 + d5*d5) + (d6*d6 + d7*d7);
            """
        else:
            vec_stats_step = """
                        float4 v = xv[j];
                        if (cnt == 0) ref = v.x;
                        float d0 = v.x - ref, d1 = v.y - ref, d2 = v.z - ref, d3 = v.w - ref;
                        s1 += (d0 + d1) + (d2 + d3);
                        s2 += (d0*d0 + d1*d1) + (d2*d2 + d3*d3);
            """
        vec_stats_loop = f"""
                    const {vec_t}* xv = reinterpret_cast<const {vec_t}*>(x + base);
                    long long vb = begin / {vector}, ve = end / {vector};
                    float ref = 0.0f, s1 = 0.0f, s2 = 0.0f;
                    int cnt = 0;
                    for (long long j = vb + threadIdx.x; j < ve; j += {_THREADS}) {{
                        {vec_stats_step}
                        cnt += {vector};
                    }}
                    if (cnt > 0) {{
                        float inv = 1.0f / (float)cnt;
                        local = {{(float)cnt, ref + s1 * inv, fmaxf(0.0f, s2 - s1 * s1 * inv)}};
                    }}
        """
        stats_body = f"""
                    if ((((size_t)(x + base)) & {vec_bytes - 1}) == 0 && (begin % {vector} == 0) && (end % {vector} == 0)) {{
                        {vec_stats_loop}
                    }} else {{
                        float ref = 0.0f, s1 = 0.0f, s2 = 0.0f;
                        int cnt = 0;
                        for (long long j = begin + threadIdx.x; j < end; j += {_THREADS}) {{
                            float value = static_cast<float>(x[base + j]);
                            if (cnt == 0) ref = value;
                            float d = value - ref;
                            s1 += d;
                            s2 += d * d;
                            cnt += 1;
                        }}
                        if (cnt > 0) {{
                            float inv = 1.0f / (float)cnt;
                            local = {{(float)cnt, ref + s1 * inv, fmaxf(0.0f, s2 - s1 * s1 * inv)}};
                        }}
                    }}
        """
    else:
        stats_body = f"""
                    float ref = 0.0f, s1 = 0.0f, s2 = 0.0f;
                    int cnt = 0;
                    for (long long j = begin + threadIdx.x; j < end; j += {_THREADS}) {{
                        float value = static_cast<float>(x[base + j]);
                        if (cnt == 0) ref = value;
                        float d = value - ref;
                        s1 += d;
                        s2 += d * d;
                        cnt += 1;
                    }}
                    if (cnt > 0) {{
                        float inv = 1.0f / (float)cnt;
                        local = {{(float)cnt, ref + s1 * inv, fmaxf(0.0f, s2 - s1 * s1 * inv)}};
                    }}
        """

    def _nchw_apply_kernels():
        items_s = total
        b_s = _grid_blocks(items_s)
        idx_s = _idx_type(items_s, b_s)
        sfx_s = "LL" if idx_s == "long long" else ""
        k_scalar = f"""
        __global__ static void group_norm_apply({fwd_apply_sig}) {{
            {idx_s} stride = ({idx_s})gridDim.x * blockDim.x;
            for ({idx_s} i = ({idx_s})blockIdx.x * blockDim.x + threadIdx.x;
                    i < {items_s}{sfx_s}; i += stride) {{
                int c = (int)((i / {spatial}{sfx_s}) % {channels});
                {apply_scalar}
            }}
        }}
        """
        if vector == 1:
            return k_scalar, f"group_norm_apply<<<{b_s}, {_THREADS}>>>({fwd_apply_call});"
        items_v = total // vector
        b_v = _grid_blocks(items_v)
        idx_v = _idx_type(items_v, b_v)
        sfx_v = "LL" if idx_v == "long long" else ""
        plane_v = spatial // vector
        k_vec = f"""
        __global__ static void group_norm_apply_vec({fwd_apply_sig}) {{
            {idx_v} stride = ({idx_v})gridDim.x * blockDim.x;
            for ({idx_v} i = ({idx_v})blockIdx.x * blockDim.x + threadIdx.x;
                    i < {items_v}{sfx_v}; i += stride) {{
                int c = (int)((i / {plane_v}{sfx_v}) % {channels});
                {apply_vec}
            }}
        }}
        """
        launch_str = (
            f"if ((((size_t)in0_p | (size_t)out0_p) & {vec_bytes - 1}) == 0) "
            f"group_norm_apply_vec<<<{b_v}, {_THREADS}>>>({fwd_apply_call});\n"
            f"else group_norm_apply<<<{b_s}, {_THREADS}>>>({fwd_apply_call});"
        )
        return k_scalar + k_vec, launch_str

    def _nchw_bwd_apply_kernels():
        bwd_params = [
            "const in0_type* grad_y", "const in1_type* x",
            "const float* mean", "const float* rstd",
        ]
        bwd_call = ["in0_p", "in1_p", "in2_p", "in3_p"]
        if has_weight:
            bwd_params.append(f"const in{bwd_w_idx}_type* weight")
            bwd_call.append(f"in{bwd_w_idx}_p")
        if has_bias:
            bwd_params.append(f"const in{bwd_b_idx}_type* bias")
            bwd_call.append(f"in{bwd_b_idx}_p")
        bwd_params.extend(["const float* coef", "out0_type* grad_x"])
        bwd_call.extend([f"out{bwd_coef_idx}_p", "out0_p"])
        sig = ", ".join(bwd_params)
        call = ", ".join(bwd_call)

        items_s = total
        b_s = _grid_blocks(items_s)
        idx_s = _idx_type(items_s, b_s)
        sfx_s = "LL" if idx_s == "long long" else ""
        k_scalar = f"""
        __global__ static void group_norm_backward_apply({sig}) {{
            {idx_s} stride = ({idx_s})gridDim.x * blockDim.x;
            for ({idx_s} i = ({idx_s})blockIdx.x * blockDim.x + threadIdx.x;
                    i < {items_s}{sfx_s}; i += stride) {{
                int c = (int)((i / {spatial}{sfx_s}) % {channels});
                {grad_scalar}
            }}
        }}
        """
        if bwd_vector == 1:
            return k_scalar, f"group_norm_backward_apply<<<{b_s}, {_THREADS}>>>({call});"
        items_v = total // bwd_vector
        b_v = _grid_blocks(items_v)
        idx_v = _idx_type(items_v, b_v)
        sfx_v = "LL" if idx_v == "long long" else ""
        plane_v = spatial // bwd_vector
        k_vec = f"""
        __global__ static void group_norm_backward_apply_vec({sig}) {{
            {idx_v} stride = ({idx_v})gridDim.x * blockDim.x;
            for ({idx_v} i = ({idx_v})blockIdx.x * blockDim.x + threadIdx.x;
                    i < {items_v}{sfx_v}; i += stride) {{
                int c = (int)((i / {plane_v}{sfx_v}) % {channels});
                {grad_vec}
            }}
        }}
        """
        launch_str = (
            f"if ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15) == 0) "
            f"group_norm_backward_apply_vec<<<{b_v}, {_THREADS}>>>({call});\n"
            f"else group_norm_backward_apply<<<{b_s}, {_THREADS}>>>({call});"
        )
        return k_scalar + k_vec, launch_str

    apply_kernels_src, apply_launch_src = _nchw_apply_kernels()
    bwd_apply_kernels_src, bwd_apply_launch_src = _nchw_bwd_apply_kernels()

    # Plane-sums kernel signature & vectorized body
    ps_params = [
        "const in0_type* grad_y", "const in1_type* x",
        "const float* mean", "const float* rstd",
    ]
    ps_call = ["in0_p", "in1_p", "in2_p", "in3_p"]
    if has_weight:
        ps_params.append(f"const in{bwd_w_idx}_type* weight")
        ps_call.append(f"in{bwd_w_idx}_p")
    if has_bias:
        ps_params.append(f"const in{bwd_b_idx}_type* bias")
        ps_call.append(f"in{bwd_b_idx}_p")
    ps_params.append("float* partial")
    ps_call.append(f"out{bwd_partial_idx}_p")
    ps_sig = ", ".join(ps_params)
    ps_call_str = ", ".join(ps_call)

    if plane_vector == 8:
        plane_sums_loop = f"""
                    if ((((size_t)(grad_y + base) | (size_t)(x + base)) & 15) == 0) {{
                        const uint4* g8 = reinterpret_cast<const uint4*>(grad_y + base);
                        const uint4* x8 = reinterpret_cast<const uint4*>(x + base);
                        for (long long j = begin / 8 + lane; j < end / 8; j += 32) {{
                            uint4 gv = g8[j], xv = x8[j];
                            float2 g0 = {u2f}(gv.x), g1 = {u2f}(gv.y), g2 = {u2f}(gv.z), g3 = {u2f}(gv.w);
                            float2 x0 = {u2f}(xv.x), x1 = {u2f}(xv.y), x2 = {u2f}(xv.z), x3 = {u2f}(xv.w);
                            float h0 = {_bwd_xhat("x0.x")}, h1 = {_bwd_xhat("x0.y")};
                            float h2 = {_bwd_xhat("x1.x")}, h3 = {_bwd_xhat("x1.y")};
                            float h4 = {_bwd_xhat("x2.x")}, h5 = {_bwd_xhat("x2.y")};
                            float h6 = {_bwd_xhat("x3.x")}, h7 = {_bwd_xhat("x3.y")};
                            float d0 = jt_gn_act_grad(g0.x, {_bwd_pre("h0")});
                            float d1 = jt_gn_act_grad(g0.y, {_bwd_pre("h1")});
                            float d2 = jt_gn_act_grad(g1.x, {_bwd_pre("h2")});
                            float d3 = jt_gn_act_grad(g1.y, {_bwd_pre("h3")});
                            float d4 = jt_gn_act_grad(g2.x, {_bwd_pre("h4")});
                            float d5 = jt_gn_act_grad(g2.y, {_bwd_pre("h5")});
                            float d6 = jt_gn_act_grad(g3.x, {_bwd_pre("h6")});
                            float d7 = jt_gn_act_grad(g3.y, {_bwd_pre("h7")});
                            a += ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
                            b += ((d0 * h0 + d1 * h1) + (d2 * h2 + d3 * h3))
                               + ((d4 * h4 + d5 * h5) + (d6 * h6 + d7 * h7));
                        }}
                    }} else {{
                        for (long long j = begin + lane; j < end; j += 32) {{
                            float xhat = {_bwd_xhat("static_cast<float>(x[base + j])")};
                            float dy = jt_gn_act_grad(static_cast<float>(grad_y[base + j]),
                                                      {_bwd_pre("xhat")});
                            a += dy;
                            b += dy * xhat;
                        }}
                    }}
        """
    elif plane_vector == 4:
        plane_sums_loop = f"""
                    if ((((size_t)(grad_y + base) | (size_t)(x + base)) & 15) == 0) {{
                        const float4* g4 = reinterpret_cast<const float4*>(grad_y + base);
                        const float4* x4 = reinterpret_cast<const float4*>(x + base);
                        for (long long j = begin / 4 + lane; j < end / 4; j += 32) {{
                            float4 gv = g4[j], xv = x4[j];
                            float h0 = {_bwd_xhat("xv.x")}, h1 = {_bwd_xhat("xv.y")};
                            float h2 = {_bwd_xhat("xv.z")}, h3 = {_bwd_xhat("xv.w")};
                            float d0 = jt_gn_act_grad(gv.x, {_bwd_pre("h0")});
                            float d1 = jt_gn_act_grad(gv.y, {_bwd_pre("h1")});
                            float d2 = jt_gn_act_grad(gv.z, {_bwd_pre("h2")});
                            float d3 = jt_gn_act_grad(gv.w, {_bwd_pre("h3")});
                            a += (d0 + d1) + (d2 + d3);
                            b += (d0 * h0 + d1 * h1) + (d2 * h2 + d3 * h3);
                        }}
                    }} else {{
                        for (long long j = begin + lane; j < end; j += 32) {{
                            float xhat = {_bwd_xhat("static_cast<float>(x[base + j])")};
                            float dy = jt_gn_act_grad(static_cast<float>(grad_y[base + j]),
                                                      {_bwd_pre("xhat")});
                            a += dy;
                            b += dy * xhat;
                        }}
                    }}
        """
    else:
        plane_sums_loop = f"""
                    for (long long j = begin + lane; j < end; j += 32) {{
                        float xhat = {_bwd_xhat("static_cast<float>(x[base + j])")};
                        float dy = jt_gn_act_grad(static_cast<float>(grad_y[base + j]),
                                                  {_bwd_pre("xhat")});
                        a += dy;
                        b += dy * xhat;
                    }}
        """

    # Finish kernel signature & body
    fin_params = ["const float* partial"]
    fin_call = [f"out{bwd_partial_idx}_p"]
    if has_weight:
        fin_params.append(f"const in{bwd_w_idx}_type* weight")
        fin_call.append(f"in{bwd_w_idx}_p")
        fin_params.append(f"out{bwd_gw_idx}_type* grad_weight")
        fin_call.append(f"out{bwd_gw_idx}_p")
    if has_bias:
        fin_params.append(f"out{bwd_gb_idx}_type* grad_bias")
        fin_call.append(f"out{bwd_gb_idx}_p")
    fin_params.append("float* coef")
    fin_call.append(f"out{bwd_coef_idx}_p")
    fin_sig = ", ".join(fin_params)
    fin_call_str = ", ".join(fin_call)

    if has_weight or has_bias:
        write_gw = f"grad_weight[i] = out{bwd_gw_idx}_type(gw);" if has_weight else ""
        write_gb = f"grad_bias[i] = out{bwd_gb_idx}_type(gb);" if has_bias else ""
        fin_wb_block = f"""
                    if (i < {channels}) {{
                        float gw = 0.0f, gb = 0.0f;
                        for (int n = 0; n < {batch}; n++)
                            for (int k = 0; k < {chunks}; k++) {{
                                int slot = k * {planes} + n * {channels} + i;
                                gb += partial[slot];
                                gw += partial[{plane_parts} + slot];
                            }}
                        {write_gw}
                        {write_gb}
                    }}
        """
    else:
        fin_wb_block = ""

    # Formatted once per class, not on every call: 4.4 of the 18.9 us an
    # apply took (a DDPM UNet calls one 65 times a step).
    if use_single_pass:
        fwd_header, forward_src = _build_nchw_fused_fwd(
            batch, channels, spatial, num_groups, eps, vector, act, dtype,
            weight_val, bias_val, save_stats=True, plan=single_plan,
        )
    else:
        fwd_header = header
        forward_src = f"""
                __global__ static void group_norm_statistics(
                        const in0_type* x, float* partial, float* mean, float* rstd) {{
                    int row = blockIdx.x;
                    long long begin = (long long)blockIdx.y * {per_row_segment}LL;
                    long long end = begin + {per_row_segment}LL;
                    if (end > {group_size}LL) end = {group_size}LL;
                    const long long base = (long long)row * {group_size}LL;
                    JtBnWelford local{{0.0f, 0.0f, 0.0f}};
                    {stats_body}
                    JtBnWelford total = jt_gn_block_welford_total<{_THREADS}>(local);
                    {stats_finish}
                }}
                {apply_kernels_src}
                group_norm_statistics<<<dim3({rows}, {row_segments}), {_THREADS}>>>(
                    in0_p, out3_p, out1_p, out2_p);
                {apply_launch_src}
                CHECK(0 == cudaGetLastError());
                """
    backward_src = f"""
                __global__ static void group_norm_backward_plane_sums({ps_sig}) {{
                    // A warp per (plane, chunk): a deep layer's plane is 64
                    // elements, which left a block of 256 threads idle but 16.
                    int item = blockIdx.x * {_THREADS // 32} + threadIdx.x / 32;
                    if (item >= {plane_parts}) return;
                    int lane = threadIdx.x % 32;
                    int plane = item % {planes}, chunk = item / {planes};
                    int channel = plane % {channels};
                    int row = (plane / {channels}) * {num_groups} + channel / {channels_per_group};
                    {bwd_center_decl}
                    float r = rstd[row];
                    float w = {w_expr};
                    float shift = {b_expr};
                    long long base = (long long)plane * {spatial}LL;
                    long long begin = (long long)chunk * {per_chunk}LL;
                    long long end = begin + {per_chunk}LL;
                    if (end > {spatial}LL) end = {spatial}LL;
                    float a = 0.0f, b = 0.0f;
                    {plane_sums_loop}
                    for (int offset = 16; offset > 0; offset >>= 1) {{
                        a += __shfl_down_sync(0xffffffffu, a, offset);
                        b += __shfl_down_sync(0xffffffffu, b, offset);
                    }}
                    if (lane == 0) {{
                        partial[item] = a;
                        partial[{plane_parts} + item] = b;
                    }}
                }}
                __global__ static void group_norm_backward_finish({fin_sig}) {{
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    {fin_wb_block}
                    if (i < {rows}) {{
                        int n = i / {num_groups}, first = (i % {num_groups}) * {channels_per_group};
                        float g = 0.0f, gx = 0.0f;
                        for (int c = first; c < first + {channels_per_group}; c++) {{
                            float w = {w_c_expr};
                            for (int k = 0; k < {chunks}; k++) {{
                                int slot = k * {planes} + n * {channels} + c;
                                g += w * partial[slot];
                                gx += w * partial[{plane_parts} + slot];
                            }}
                        }}
                        coef[i] = g / {group_size}.0f;
                        coef[{rows} + i] = gx / {group_size}.0f;
                    }}
                }}
                {bwd_apply_kernels_src}
                group_norm_backward_plane_sums<<<{-(-plane_parts // (_THREADS // 32))}, {_THREADS}>>>(
                    {ps_call_str});
                group_norm_backward_finish<<<{_per_channel(max(rows, channels) if (has_weight or has_bias) else rows)}>>>(
                    {fin_call_str});
                {bwd_apply_launch_src}
                CHECK(0 == cudaGetLastError());
                """

    class GroupNormCUDABwd(jt.Function):
        def execute(self, grad_y, x, weight, bias, mean, rstd):
            bwd_inputs = [grad_y, x, mean, rstd]
            out_shapes = [grad_y.shape]
            out_dtypes = [grad_y.dtype]
            if has_weight:
                bwd_inputs.append(weight)
                out_shapes.append(weight.shape)
                out_dtypes.append(weight.dtype)
            if has_bias:
                bwd_inputs.append(bias)
                out_shapes.append(bias.shape)
                out_dtypes.append(bias.dtype)
            out_shapes.extend([(2 * plane_parts,), (2 * rows,)])
            out_dtypes.extend(["float32", "float32"])
            outs = jt.code(
                out_shapes,
                out_dtypes,
                bwd_inputs,
                cuda_header=header,
                cuda_src=backward_src,
            )
            self.saved = grad_y, x, weight, bias
            n_active = 1 + int(has_weight) + int(has_bias)
            if n_active == 1:
                return outs[0]
            return tuple(outs[:n_active])

        def grad(self, *gg_outs):
            grad_y, x, weight, bias = self.saved
            gg_x = gg_outs[0]
            idx = 1
            gg_w = gg_outs[idx] if has_weight else None
            if has_weight:
                idx += 1
            gg_b = gg_outs[idx] if has_bias else None
            return _group_norm_double_backward(
                grad_y, x, weight, bias, batch, channels, spatial, num_groups,
                eps, act, weight_val, bias_val, gg_x, gg_w, gg_b, self.input_mask,
                nhwc=False,
            )

    class GroupNormCUDA(jt.Function):
        def execute(self, x, weight, bias):
            # Only the two per-group statistics are carried to the backward,
            # as torch's native_group_norm does; the backward recomputes xhat
            # from x reading the same bytes a stored copy would.
            fwd_inputs = [x]
            if has_weight:
                fwd_inputs.append(weight)
            if has_bias:
                fwd_inputs.append(bias)
            if use_single_pass:
                y, mean, rstd = jt.code(
                    [x.shape, (2 * rows,), (rows,)],
                    [x.dtype, "float32", "float32"],
                    fwd_inputs,
                    cuda_header=fwd_header,
                    cuda_src=forward_src,
                )
            else:
                y, mean, rstd, _ = jt.code(
                    [x.shape, (rows,), (rows,), (3 * row_parts,)],
                    [x.dtype, "float32", "float32", "float32"],
                    fwd_inputs,
                    cuda_header=fwd_header,
                    cuda_src=forward_src,
                )
            self.saved = x, mean, rstd, weight, bias
            return y

        def grad(self, grad_y):
            # One pass for the sums, `group_norm_backward_plane_sums`; then
            # per channel its weight and bias gradients, over samples and
            # chunks, and per (sample, group) row the two means the input
            # gradient needs -- its channels' plane sums weighted by the
            # channel's weight (`group_norm_backward_finish`).
            x, mean, rstd, weight, bias = self.saved
            if _dtype_name(grad_y.dtype) != dtype:
                grad_y = grad_y.cast(dtype)
            res = GroupNormCUDABwd.apply(
                grad_y, x, weight, bias, mean.detach(), rstd.detach(),
            )
            n_active = 1 + int(has_weight) + int(has_bias)
            if n_active == 1:
                return res, None, None
            grad_x = res[0]
            idx = 1
            grad_weight = res[idx] if has_weight else None
            if has_weight:
                idx += 1
            grad_bias = res[idx] if has_bias else None
            return grad_x, grad_weight, grad_bias

    return GroupNormCUDA

def _nhwc_vec_plan(batch, spatial, channels, num_groups, elem_bytes):
    """Choose coalesced 128-bit vector plan for NHWC GroupNorm, or None."""
    cpg = channels // num_groups
    if elem_bytes not in (2, 4):
        return None
    candidates = (8, 4) if elem_bytes == 2 else (4,)
    for vec in candidates:
        if channels % vec != 0:
            continue
        lanes = channels // vec
        if not all(((tx * vec + vec - 1) // cpg) - ((tx * vec) // cpg) <= 1 for tx in range(lanes)):
            continue
        # Pick divisor `gpt` of `num_groups` so `tile_c = gpt * cpg` is divisible by `vec`
        # and `tile_lanes = tile_c // vec` fits well in a 256-thread block.
        best_gpt = None
        for gpt in range(num_groups, 0, -1):
            if num_groups % gpt != 0:
                continue
            tile_c = gpt * cpg
            if tile_c % vec != 0:
                continue
            tl = tile_c // vec
            if 1 <= tl <= 32:
                best_gpt = gpt
                break
        if best_gpt is None:
            for gpt in range(1, num_groups + 1):
                if num_groups % gpt != 0:
                    continue
                tile_c = gpt * cpg
                if tile_c % vec != 0:
                    continue
                tl = tile_c // vec
                if tl <= 64:
                    best_gpt = gpt
                    break
        if best_gpt is None:
            continue
        tile_c = best_gpt * cpg
        tile_lanes = tile_c // vec
        ty_dim = max(1, _THREADS // tile_lanes)
        block_threads = tile_lanes * ty_dim
        if block_threads < best_gpt:
            continue
        tiles = num_groups // best_gpt
        wanted = -(-512 // max(1, batch * tiles))
        most = max(1, spatial // max(1, ty_dim * 4))
        segments = max(1, min(wanted, most, 256))
        per_segment = -(-spatial // segments)
        segments = max(1, -(-spatial // per_segment))
        vec_bytes = vec * elem_bytes
        vec_t = "uint4" if vec_bytes == 16 else "uint2"
        return (vec, vec_bytes, vec_t, best_gpt, tile_c, tile_lanes, ty_dim,
                block_threads, tiles, segments, per_segment)
    return None


def _emit_nhwc_vec_kernels(suffix, elem_bytes, plan, batch, spatial, channels,
                           num_groups, channels_per_group, group_size, rows,
                           row_parts, eps):
    """Emit vectorized NHWC statistics + apply kernels for 2-byte or 4-byte types."""
    (vec, vec_bytes, vec_t, gpt, tile_c, tile_lanes, ty_dim,
     block_threads, tiles, segments, per_segment) = plan
    same_group = (channels_per_group % vec == 0)
    inv_group_size = 1.0 / float(group_size)

    if elem_bytes == 2 and vec == 8:
        unpack_stats = f"""
            uint4 raw = *reinterpret_cast<const uint4*>(x + sample_base + (long long)p * {channels});
            float2 p0 = jt_gn_u32_to_f2(x, raw.x), p1 = jt_gn_u32_to_f2(x, raw.y);
            float2 p2 = jt_gn_u32_to_f2(x, raw.z), p3 = jt_gn_u32_to_f2(x, raw.w);
            float v0 = p0.x, v1 = p0.y, v2 = p1.x, v3 = p1.y;
            float v4 = p2.x, v5 = p2.y, v6 = p3.x, v7 = p3.y;
        """
        apply_step = f"""
            uint4 in_raw = *reinterpret_cast<const uint4*>(x + off);
            float2 p0 = jt_gn_u32_to_f2(x, in_raw.x), p1 = jt_gn_u32_to_f2(x, in_raw.y);
            float2 p2 = jt_gn_u32_to_f2(x, in_raw.z), p3 = jt_gn_u32_to_f2(x, in_raw.w);
            uint4 out_raw;
            out_raw.x = jt_gn_f2_to_u32(y, jt_gn_act(((p0.x - M0) * R0) * W0 + B0), jt_gn_act(((p0.y - M1) * R1) * W1 + B1));
            out_raw.y = jt_gn_f2_to_u32(y, jt_gn_act(((p1.x - M2) * R2) * W2 + B2), jt_gn_act(((p1.y - M3) * R3) * W3 + B3));
            out_raw.z = jt_gn_f2_to_u32(y, jt_gn_act(((p2.x - M4) * R4) * W4 + B4), jt_gn_act(((p2.y - M5) * R5) * W5 + B5));
            out_raw.w = jt_gn_f2_to_u32(y, jt_gn_act(((p3.x - M6) * R6) * W6 + B6), jt_gn_act(((p3.y - M7) * R7) * W7 + B7));
            *reinterpret_cast<uint4*>(y + off) = out_raw;
        """
        kb_init = "\n".join(
            f"        float M{k} = mean[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"R{k} = rstd[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"W{k} = static_cast<float>(weight[c0 + {k}]), B{k} = static_cast<float>(bias[c0 + {k}]);"
            for k in range(8)
        )
    elif elem_bytes == 2 and vec == 4:
        unpack_stats = f"""
            uint2 raw = *reinterpret_cast<const uint2*>(x + sample_base + (long long)p * {channels});
            float2 p0 = jt_gn_u32_to_f2(x, raw.x), p1 = jt_gn_u32_to_f2(x, raw.y);
            float v0 = p0.x, v1 = p0.y, v2 = p1.x, v3 = p1.y;
        """
        apply_step = f"""
            uint2 in_raw = *reinterpret_cast<const uint2*>(x + off);
            float2 p0 = jt_gn_u32_to_f2(x, in_raw.x), p1 = jt_gn_u32_to_f2(x, in_raw.y);
            uint2 out_raw;
            out_raw.x = jt_gn_f2_to_u32(y, jt_gn_act(((p0.x - M0) * R0) * W0 + B0), jt_gn_act(((p0.y - M1) * R1) * W1 + B1));
            out_raw.y = jt_gn_f2_to_u32(y, jt_gn_act(((p1.x - M2) * R2) * W2 + B2), jt_gn_act(((p1.y - M3) * R3) * W3 + B3));
            *reinterpret_cast<uint2*>(y + off) = out_raw;
        """
        kb_init = "\n".join(
            f"        float M{k} = mean[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"R{k} = rstd[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"W{k} = static_cast<float>(weight[c0 + {k}]), B{k} = static_cast<float>(bias[c0 + {k}]);"
            for k in range(4)
        )
    else:
        unpack_stats = f"""
            float4 raw = *reinterpret_cast<const float4*>(x + sample_base + (long long)p * {channels});
            float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        """
        apply_step = """
            float4 in_raw = *reinterpret_cast<const float4*>(x + off);
            *reinterpret_cast<float4*>(y + off) = make_float4(
                jt_gn_act(((in_raw.x - M0) * R0) * W0 + B0), jt_gn_act(((in_raw.y - M1) * R1) * W1 + B1),
                jt_gn_act(((in_raw.z - M2) * R2) * W2 + B2), jt_gn_act(((in_raw.w - M3) * R3) * W3 + B3));
        """
        kb_init = "\n".join(
            f"        float M{k} = mean[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"R{k} = rstd[sample * {num_groups} + (c0 + {k}) / {channels_per_group}], "
            f"W{k} = static_cast<float>(weight[c0 + {k}]), B{k} = static_cast<float>(bias[c0 + {k}]);"
            for k in range(4)
        )

    if same_group:
        lanes_per_group = channels_per_group // vec
        if vec == 8:
            accum_inner = """
            float d0 = v0 - ref0, d1 = v1 - ref0, d2 = v2 - ref0, d3 = v3 - ref0;
            float d4 = v4 - ref0, d5 = v5 - ref0, d6 = v6 - ref0, d7 = v7 - ref0;
            s1_0 += (d0 + d1) + (d2 + d3) + (d4 + d5) + (d6 + d7);
            s2_0 += (d0*d0 + d1*d1) + (d2*d2 + d3*d3) + (d4*d4 + d5*d5) + (d6*d6 + d7*d7);
            """
        else:
            accum_inner = """
            float d0 = v0 - ref0, d1 = v1 - ref0, d2 = v2 - ref0, d3 = v3 - ref0;
            s1_0 += (d0 + d1) + (d2 + d3);
            s2_0 += (d0*d0 + d1*d1) + (d2*d2 + d3*d3);
            """
        smem_decl = f"""
        __shared__ float s_ref[{gpt}];
        __shared__ float s_t1[{block_threads}];
        __shared__ float s_t2[{block_threads}];"""
        accum_body = f"""
        const int g_lo = (tx * {vec}) / {channels_per_group};
        const float ref0 = s_ref[g_lo];
        float s1_0 = 0.0f, s2_0 = 0.0f;
        for (int p = p_begin + ty; p < p_end; p += {ty_dim}) {{
            {unpack_stats}
            {accum_inner}
        }}
        s_t1[tid] = s1_0;
        s_t2[tid] = s2_0;
        """
        reduce_group = f"""
            float g1 = 0.0f, g2 = 0.0f;
            for (int y_i = 0; y_i < {ty_dim}; ++y_i) {{
                const int row_base = y_i * {tile_lanes} + lg * {lanes_per_group};
                #pragma unroll
                for (int x_i = 0; x_i < {lanes_per_group}; ++x_i) {{
                    g1 += s_t1[row_base + x_i];
                    g2 += s_t2[row_base + x_i];
                }}
            }}"""
    else:
        vs = ", ".join(f"v{k}" for k in range(vec))
        smem_decl = f"""
        __shared__ float s_ref[{gpt}];
        __shared__ float s_t1_0[{block_threads}];
        __shared__ float s_t2_0[{block_threads}];
        __shared__ float s_t1_1[{block_threads}];
        __shared__ float s_t2_1[{block_threads}];"""
        accum_body = f"""
        const int g_lo = (tx * {vec}) / {channels_per_group};
        const int raw_split = (g_lo + 1) * {channels_per_group} - tx * {vec};
        const int split = raw_split < {vec} ? raw_split : {vec};
        const int g_hi = (split < {vec}) ? (g_lo + 1) : g_lo;
        const float ref0 = s_ref[g_lo];
        const float ref1 = s_ref[g_hi];
        float s1_0 = 0.0f, s2_0 = 0.0f;
        float s1_1 = 0.0f, s2_1 = 0.0f;
        for (int p = p_begin + ty; p < p_end; p += {ty_dim}) {{
            {unpack_stats}
            float vv[{vec}] = {{{vs}}};
            #pragma unroll
            for (int k = 0; k < {vec}; k++) {{
                if (k < split) {{
                    float d = vv[k] - ref0;
                    s1_0 += d;
                    s2_0 += d * d;
                }} else {{
                    float d = vv[k] - ref1;
                    s1_1 += d;
                    s2_1 += d * d;
                }}
            }}
        }}
        s_t1_0[tid] = s1_0;
        s_t2_0[tid] = s2_0;
        s_t1_1[tid] = s1_1;
        s_t2_1[tid] = s2_1;
        """
        reduce_group = f"""
            const int tx_lo = (lg * {channels_per_group}) / {vec};
            const int tx_hi = ((lg + 1) * {channels_per_group} - 1) / {vec};
            float g1 = 0.0f, g2 = 0.0f;
            for (int y_i = 0; y_i < {ty_dim}; ++y_i) {{
                const int row_base = y_i * {tile_lanes};
                for (int x_i = tx_lo; x_i <= tx_hi; ++x_i) {{
                    if ((x_i * {vec}) / {channels_per_group} == lg) {{
                        g1 += s_t1_0[row_base + x_i];
                        g2 += s_t2_0[row_base + x_i];
                    }} else {{
                        g1 += s_t1_1[row_base + x_i];
                        g2 += s_t2_1[row_base + x_i];
                    }}
                }}
            }}"""

    if segments == 1:
        finish_group = f"""
            {reduce_group}
            float md = g1 * {inv_group_size:.9g}f;
            float var = fmaxf(0.0f, g2 * {inv_group_size:.9g}f - md * md);
            mean[row] = s_ref[lg] + md;
            rstd[row] = rsqrtf(var + static_cast<float>({eps:.9g}));
        """
    else:
        finish_group = f"""
            {reduce_group}
            int pslot = seg * {rows} + row;
            partial[pslot] = g1;
            partial[{row_parts} + pslot] = g2;
            __threadfence();
            if (atomicAdd(&jt_gn_nhwc_done[row], 1u) == {segments - 1}u) {{
                __threadfence();
                float tot1 = 0.0f, tot2 = 0.0f;
                for (int s = 0; s < {segments}; s++) {{
                    int sslot = s * {rows} + row;
                    tot1 += __ldcg(partial + sslot);
                    tot2 += __ldcg(partial + {row_parts} + sslot);
                }}
                float md = tot1 * {inv_group_size:.9g}f;
                float var = fmaxf(0.0f, tot2 * {inv_group_size:.9g}f - md * md);
                mean[row] = s_ref[lg] + md;
                rstd[row] = rsqrtf(var + static_cast<float>({eps:.9g}));
                jt_gn_nhwc_done[row] = 0u;
            }}
        """

    apply_blocks_y = max(1, min(-(-spatial // ty_dim), max(1, 2048 // max(1, batch * tiles))))
    if segments == 1:
        kb_fused = "\n".join(
            f"        float M{k} = s_mean[(tx * {vec} + {k}) / {channels_per_group}], "
            f"R{k} = s_rstd[(tx * {vec} + {k}) / {channels_per_group}], "
            f"W{k} = static_cast<float>(weight[c0 + {k}]), B{k} = static_cast<float>(bias[c0 + {k}]);"
            for k in range(vec)
        )
        kernels = f"""
    __global__ static void group_norm_nhwc_fused_{suffix}(
            const in0_type* __restrict__ x, const in1_type* __restrict__ weight,
            const in2_type* __restrict__ bias, float* __restrict__ mean,
            float* __restrict__ rstd, out0_type* __restrict__ y) {{{smem_decl}
        __shared__ float s_mean[{gpt}];
        __shared__ float s_rstd[{gpt}];
        const int tid = threadIdx.x;
        const int tile = blockIdx.x;
        const int sample = blockIdx.z;
        if (tid < {gpt}) {{
            s_ref[tid] = static_cast<float>(x[(long long)sample * {spatial} * {channels}
                + (long long)tile * {tile_c} + tid * {channels_per_group}]);
        }}
        __syncthreads();
        const int tx = tid % {tile_lanes};
        const int ty = tid / {tile_lanes};
        const int p_begin = 0;
        const int p_end = {spatial};
        const long long sample_base = (long long)sample * {spatial} * {channels}
            + (long long)tile * {tile_c} + tx * {vec};
        {accum_body}
        __syncthreads();
        if (tid < {gpt}) {{
            const int lg = tid;
            const int row = sample * {num_groups} + tile * {gpt} + lg;
            {reduce_group}
            float md = g1 * {inv_group_size:.9g}f;
            float var = fmaxf(0.0f, g2 * {inv_group_size:.9g}f - md * md);
            float m_val = s_ref[lg] + md;
            float r_val = rsqrtf(var + static_cast<float>({eps:.9g}));
            s_mean[lg] = m_val;
            s_rstd[lg] = r_val;
            mean[row] = m_val;
            rstd[row] = r_val;
        }}
        __syncthreads();
        const int c0 = tile * {tile_c} + tx * {vec};
{kb_fused}
        for (int p = ty; p < {spatial}; p += {ty_dim}) {{
            const long long off = sample_base + (long long)p * {channels};
            {apply_step}
        }}
    }}
    """
        launch = f"""
        group_norm_nhwc_fused_{suffix}<<<dim3({tiles}, 1, {batch}), {block_threads}>>>(
            in0_p, in1_p, in2_p, out1_p, out2_p, out0_p);
    """
        return kernels, launch, vec_bytes

    kernels = f"""
    __global__ static void group_norm_nhwc_statistics_{suffix}(
            const in0_type* __restrict__ x, float* __restrict__ partial,
            float* __restrict__ mean, float* __restrict__ rstd) {{{smem_decl}
        const int tid = threadIdx.x;
        const int tile = blockIdx.x;
        const int seg = blockIdx.y;
        const int sample = blockIdx.z;
        if (tid < {gpt}) {{
            s_ref[tid] = static_cast<float>(x[(long long)sample * {spatial} * {channels}
                + (long long)tile * {tile_c} + tid * {channels_per_group}]);
        }}
        __syncthreads();
        const int tx = tid % {tile_lanes};
        const int ty = tid / {tile_lanes};
        const int p_begin = seg * {per_segment};
        int p_end = p_begin + {per_segment};
        if (p_end > {spatial}) p_end = {spatial};
        const long long sample_base = (long long)sample * {spatial} * {channels}
            + (long long)tile * {tile_c} + tx * {vec};
        {accum_body}
        __syncthreads();
        if (tid < {gpt}) {{
            const int lg = tid;
            const int row = sample * {num_groups} + tile * {gpt} + lg;
            {finish_group}
        }}
    }}
    __global__ static void group_norm_nhwc_apply_{suffix}(
            const in0_type* __restrict__ x, const in1_type* __restrict__ weight,
            const in2_type* __restrict__ bias, const float* __restrict__ mean,
            const float* __restrict__ rstd, out0_type* __restrict__ y) {{
        const int tid = threadIdx.x;
        const int tx = tid % {tile_lanes};
        const int ty = tid / {tile_lanes};
        const int tile = blockIdx.x;
        const int sample = blockIdx.z;
        const int c0 = tile * {tile_c} + tx * {vec};
{kb_init}
        const long long base = (long long)sample * {spatial} * {channels} + c0;
        const long long stride = (long long)gridDim.y * {ty_dim};
        for (long long p = (long long)blockIdx.y * {ty_dim} + ty; p < {spatial}LL; p += stride) {{
            const long long off = base + (long long)p * {channels};
            {apply_step}
        }}
    }}
    """
    launch = f"""
        group_norm_nhwc_statistics_{suffix}<<<dim3({tiles}, {segments}, {batch}), {block_threads}>>>(
            in0_p, out3_p, out1_p, out2_p);
        group_norm_nhwc_apply_{suffix}<<<dim3({tiles}, {apply_blocks_y}, {batch}), {block_threads}>>>(
            in0_p, in1_p, in2_p, out1_p, out2_p, out0_p);
    """
    return kernels, launch, vec_bytes


@lru_cache(maxsize=128)
def _group_norm_nhwc_source(shape, num_groups, eps, act=""):
    """Forward-only group norm over dense NHWC memory.

    What a channels-last activation -- an NCHW view of NHWC storage, which a
    half-precision convolution hands out when nothing records a gradient --
    is normalized with, in place: a group is ``C / G`` consecutive channels at
    every spatial position rather than one contiguous run, and the output is
    written in the same order so the layout carries on to the next
    convolution.

    Note: C++ fast module dispatch (`py_module_call.cc`) invokes this function
    with 4 arguments `(shape, num_groups, eps, act)` independent of dtype, so
    vectorized half/bf16 vs float32 dispatch MUST be resolved via C++ type
    overloads (`sizeof(in0_type)`) inside the generated CUDA source.
    """
    batch, height, width, channels = shape
    spatial = height * width
    channels_per_group = channels // num_groups
    group_size = channels_per_group * spatial
    rows = batch * num_groups
    total = rows * group_size
    row_segments, per_row_segment = _segments(rows, group_size)
    plan2 = _nhwc_vec_plan(batch, spatial, channels, num_groups, 2)
    plan4 = _nhwc_vec_plan(batch, spatial, channels, num_groups, 4)
    max_segments = max(
        row_segments,
        plan2[9] if plan2 is not None else 1,
        plan4[9] if plan4 is not None else 1,
    )
    row_parts = max_segments * rows
    header = _header() + f"""
    __device__ __forceinline__ float jt_gn_act(float z) {{ {_ACTIVATIONS[act][0]} }}
    // Per row, how many of its segments have stored their partial. The last
    // one finishes the row and puts its count back to zero, so the next call
    // -- a replay of a captured step too -- finds it zero. One module per
    // shape, and one stream: no two calls of this kernel overlap.
    __device__ unsigned int jt_gn_nhwc_done[{rows}];
    """
    scalar_kernels = f"""
    __global__ static void group_norm_nhwc_statistics(
            const in0_type* x, float* partial, float* mean, float* rstd) {{
        typedef cub::BlockReduce<JtBnWelford, {_THREADS}> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        int row = blockIdx.x;
        int sample = row / {num_groups}, group = row % {num_groups};
        long long begin = (long long)blockIdx.y * {per_row_segment};
        long long end = begin + {per_row_segment};
        if (end > {group_size}) end = {group_size};
        const long long base = (long long)sample * {spatial} * {channels}
            + group * {channels_per_group};
        JtBnWelford local{{0.0f, 0.0f, 0.0f}};
        for (long long j = begin + threadIdx.x; j < end; j += {_THREADS}) {{
            long long position = j / {channels_per_group};
            int inner = (int)(j - position * {channels_per_group});
            float value = static_cast<float>(x[base + position * {channels} + inner]);
            local.n += 1.0f;
            float delta = value - local.mean;
            local.mean += delta * __frcp_rn(local.n);
            local.m2 += delta * (value - local.mean);
        }}
        JtBnWelford sum = BlockReduce(storage).Reduce(local, JtBnWelfordSum());
        // The row's last segment to store its partial finishes the row: a
        // kernel of its own cost 3.5 us a call of an SD1.5 sampling step's
        // 49, launch and all, for 64 rows of arithmetic.
        __shared__ bool last;
        if (threadIdx.x == 0) {{
            int slot = blockIdx.y * {rows} + row;
            partial[slot] = sum.n;
            partial[{row_parts} + slot] = sum.mean;
            partial[{2 * row_parts} + slot] = sum.m2;
            __threadfence();
            last = atomicAdd(&jt_gn_nhwc_done[row], 1u) == {row_segments - 1}u;
        }}
        __syncthreads();
        if (!last || threadIdx.x >= 32) return;
        __threadfence();
        JtBnWelford total{{0.0f, 0.0f, 0.0f}};
        for (int s = threadIdx.x; s < {row_segments}; s += 32) {{
            int slot = s * {rows} + row;
            JtBnWelford part{{__ldcg(partial + slot), __ldcg(partial + {row_parts} + slot),
                              __ldcg(partial + {2 * row_parts} + slot)}};
            total = JtBnWelfordSum()(total, part);
        }}
        for (int offset = 16; offset > 0; offset >>= 1) {{
            JtBnWelford other{{__shfl_down_sync(0xffffffffu, total.n, offset),
                               __shfl_down_sync(0xffffffffu, total.mean, offset),
                               __shfl_down_sync(0xffffffffu, total.m2, offset)}};
            total = JtBnWelfordSum()(total, other);
        }}
        if (threadIdx.x == 0) {{
            mean[row] = total.mean;
            rstd[row] = rsqrtf(total.m2 / total.n + static_cast<float>({eps:.9g}));
            jt_gn_nhwc_done[row] = 0u;
        }}
    }}
    __global__ static void group_norm_nhwc_apply(
            const in0_type* x, const in1_type* weight, const in2_type* bias,
            const float* mean, const float* rstd, out0_type* y) {{
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                i < {total}LL; i += stride) {{
            int channel = (int)(i % {channels});
            long long row = (i / ((long long){spatial} * {channels})) * {num_groups}
                + channel / {channels_per_group};
            float xhat = (static_cast<float>(x[i]) - mean[row]) * rstd[row];
            y[i] = out0_type(jt_gn_act(xhat * static_cast<float>(weight[channel]) + static_cast<float>(bias[channel])));
        }}
    }}
    """
    extra_kernels = ""
    branches = []
    if plan2 is not None:
        k2, l2, vb2 = _emit_nhwc_vec_kernels(
            "vec2", 2, plan2, batch, spatial, channels, num_groups,
            channels_per_group, group_size, rows, row_parts, eps)
        extra_kernels += k2
        branches.append(
            f"if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && "
            f"((((size_t)in0_p | (size_t)out0_p) & {vb2 - 1}) == 0)) {{{l2}}}"
        )
    if plan4 is not None:
        k4, l4, vb4 = _emit_nhwc_vec_kernels(
            "vec4", 4, plan4, batch, spatial, channels, num_groups,
            channels_per_group, group_size, rows, row_parts, eps)
        extra_kernels += k4
        branches.append(
            f"if (sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && "
            f"((((size_t)in0_p | (size_t)out0_p) & {vb4 - 1}) == 0)) {{{l4}}}"
        )
    scalar_launch = f"""{{
        group_norm_nhwc_statistics<<<dim3({rows}, {row_segments}), {_THREADS}>>>(
            in0_p, out3_p, out1_p, out2_p);
        group_norm_nhwc_apply<<<{max(1, min(-(-total // _THREADS), 65535 * 8))}, {_THREADS}>>>(
            in0_p, in1_p, in2_p, out1_p, out2_p, out0_p);
    }}"""
    dispatch = (" else ".join(branches) + " else " + scalar_launch) if branches else scalar_launch
    source = scalar_kernels + extra_kernels + dispatch + "\n    CHECK(0 == cudaGetLastError());\n"
    return header, source, rows, 3 * row_parts


def _group_norm_nhwc(x, num_groups, weight, bias, eps):
    """Group norm of a channels-last view that records no gradient, or None."""
    if not records_no_grad(x, weight, bias):
        return None
    source = channels_last_source(x)
    if source is None:
        return None
    shape = tuple(int(size) for size in source.shape)

    def build(act):
        header, cuda_src, rows, parts = _group_norm_nhwc_source(
            shape, int(num_groups), float(eps), act)
        y, _, _, _ = jt.code(
            [source.shape, (rows,), (rows,), (parts,)],
            [source.dtype, "float32", "float32", "float32"],
            [source, weight, bias], cuda_header=header, cuda_src=cuda_src)
        return channels_last_view(y)
    y = build("")
    # As in `_group_norm_cuda`: `silu(y)` takes the activation into the pass.
    offer_activation(y, lambda act: build(act) if act in _ACTIVATIONS else None)
    return y


def _nhwc_sample_blocks(batch, spatial, channels):
    """Launch shape of a per-sample NHWC reduction: lanes over float4s of
    channels, threads over positions, (segments of positions, samples) on the
    grid's y and z."""
    lanes = channels // 4
    tx = min(lanes, 32)
    ty = _THREADS // tx
    tiles = -(-lanes // tx)
    segments = max(1, min(-(-1024 // (tiles * batch)), spatial // (ty * 8)))
    per_segment = -(-spatial // segments)
    return tx, ty, tiles, segments, per_segment


@lru_cache(maxsize=128)
def _group_norm_nhwc_backward_source(shape, num_groups, act=""):
    """The backward of `_group_norm_nhwc_source`'s normalization, over the
    same dense NHWC storage: per (sample, channel) the sums of dz and
    dz * xhat over the positions, dz the gradient through the activation;
    from them per channel the weight and bias gradients and per (sample,
    group) the two means the input gradient needs; then that gradient,
    elementwise. The NCHW backward's arithmetic, walked the NHWC way: a
    warp reads 512 contiguous bytes of one position's channels."""
    batch, height, width, channels = shape
    spatial = height * width
    cpg = channels // num_groups
    rows = batch * num_groups
    group_size = cpg * spatial
    total = batch * spatial * channels
    tx, ty, tiles, segments, per_segment = _nhwc_sample_blocks(batch, spatial, channels)
    parts = segments * batch * channels
    grad_act = _ACTIVATIONS[act][1]
    header = _header() + f"""
    #define CHANNELS {channels}
    __device__ __forceinline__ float jt_gn_act_grad(float gs, float z) {{ {grad_act} }}
    """
    sums = _nhwc_reduction(
        "group_norm_nhwc_backward_sums",
        "const in0_type* grad_y_, const in1_type* x_, const float* mean, const float* rstd, "
        "const in4_type* weight, const in5_type* bias, float* partial",
        ("a", "b"), f"""
            const long long sample_base = (long long)blockIdx.z * {spatial} * (CHANNELS / 4);
            const float4* grad_y = (const float4*)grad_y_ + sample_base;
            const float4* x = (const float4*)x_ + sample_base;
            float center[4], rs[4], w[4], shift[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {{
                int c = lane * 4 + k;
                int row = blockIdx.z * {num_groups} + c / {cpg};
                center[k] = mean[row];
                rs[k] = rstd[row];
                w[k] = static_cast<float>(weight[c]);
                shift[k] = static_cast<float>(bias[c]);
            }}
        """, """
            float4 g4 = grad_y[item], v4 = x[item];
            float g[4] = {g4.x, g4.y, g4.z, g4.w}, v[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float xhat = (v[k] - center[k]) * rs[k];
                float d = jt_gn_act_grad(g[k], xhat * w[k] + shift[k]);
                a[k] += d;
                b[k] += d * xhat;
            }
        """, f"""
            for (int k = 0; k < 4; k++) {{
                int slot = (blockIdx.y * {batch} + blockIdx.z) * CHANNELS + lane * 4 + k;
                partial[slot] = a[k];
                partial[{parts} + slot] = b[k];
            }}
        """, tx, ty, tiles, per_segment, spatial)
    assert "a[k] = shared[0 + k][ty + span][tx]" in sums
    sums = sums.replace(
        """for (int k = 0; k < 4; k++) a[k] = shared[0 + k][ty + span][tx];
for (int k = 0; k < 4; k++) b[k] = shared[4 + k][ty + span][tx];""",
        """for (int k = 0; k < 4; k++) {
                    shared[0 + k][ty][tx] += shared[0 + k][ty + span][tx];
                    shared[4 + k][ty][tx] += shared[4 + k][ty + span][tx];
                }""")
    return header, sums, (tx, ty, tiles, segments, parts, rows, group_size, total, spatial, cpg)


@lru_cache(maxsize=128)
def _group_norm_nhwc_training_cls(shape, num_groups, eps, act=""):
    """Training group norm over dense NHWC storage `x` [N, H, W, C]: what a
    channels-last convolution hands out in training, normalized and handed
    on in the same layout. See `_group_norm_nhwc_backward_source`."""
    batch, height, width, channels = shape
    assert channels % 4 == 0, channels
    fwd_header, fwd_src, rows, fwd_parts = _group_norm_nhwc_source(shape, num_groups, eps, act)
    header, sums, dims = _group_norm_nhwc_backward_source(shape, num_groups, act)
    tx, ty, tiles, segments, parts, rows, group_size, total, spatial, cpg = dims
    elementwise_blocks = max(1, min(-(-(total // 4) // _THREADS), 65535 * 8))

    nhwc_bwd_src = f"""
                {sums}
                __global__ static void group_norm_nhwc_backward_finish(
                        const float* partial, const in4_type* weight,
                        out1_type* grad_weight, out2_type* grad_bias, float* coef) {{
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    if (i < CHANNELS) {{
                        float gw = 0.0f, gb = 0.0f;
                        for (int s = 0; s < {segments * batch}; s++) {{
                            gb += partial[s * CHANNELS + i];
                            gw += partial[{parts} + s * CHANNELS + i];
                        }}
                        grad_weight[i] = out1_type(gw);
                        grad_bias[i] = out2_type(gb);
                    }}
                    if (i < {rows}) {{
                        int n = i / {num_groups}, first = (i % {num_groups}) * {cpg};
                        float g = 0.0f, gx = 0.0f;
                        for (int c = first; c < first + {cpg}; c++) {{
                            float w = static_cast<float>(weight[c]);
                            for (int s = 0; s < {segments}; s++) {{
                                int slot = (s * {batch} + n) * CHANNELS + c;
                                g += w * partial[slot];
                                gx += w * partial[{parts} + slot];
                            }}
                        }}
                        coef[i] = g / {group_size}.0f;
                        coef[{rows} + i] = gx / {group_size}.0f;
                    }}
                }}
                __global__ static void group_norm_nhwc_backward_apply(
                        const in0_type* grad_y, const in1_type* x, const float* mean,
                        const float* rstd, const in4_type* weight, const in5_type* bias,
                        const float* coef, out0_type* grad_x) {{
                    long long stride = (long long)gridDim.x * blockDim.x;
                    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                            i < {total // 4}LL; i += stride) {{
                        int lane = (int)(i % (CHANNELS / 4));
                        int n = (int)(i / ({spatial}LL * (CHANNELS / 4)));
                        float4 dy = reinterpret_cast<const float4*>(grad_y)[i];
                        float4 v = reinterpret_cast<const float4*>(x)[i];
                        float g[4] = {{dy.x, dy.y, dy.z, dy.w}}, xv[4] = {{v.x, v.y, v.z, v.w}};
                        float out[4];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) {{
                            int c = lane * 4 + k;
                            int row = n * {num_groups} + c / {cpg};
                            float r = rstd[row], w = static_cast<float>(weight[c]);
                            float xhat = (xv[k] - mean[row]) * r;
                            float d = jt_gn_act_grad(g[k], xhat * w + static_cast<float>(bias[c])) * w;
                            out[k] = r * (d - coef[row] - xhat * coef[{rows} + row]);
                        }}
                        reinterpret_cast<float4*>(grad_x)[i] = make_float4(out[0], out[1], out[2], out[3]);
                    }}
                }}
                group_norm_nhwc_backward_sums<<<dim3({tiles}, {segments}, {batch}), {tx * ty}>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out3_p);
                group_norm_nhwc_backward_finish<<<{_per_channel(max(rows, channels))}>>>(
                    out3_p, in4_p, out1_p, out2_p, out4_p);
                group_norm_nhwc_backward_apply<<<{elementwise_blocks}, {_THREADS}>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out4_p, out0_p);
                CHECK(0 == cudaGetLastError());
                """

    class GroupNormNHWCBwd(jt.Function):
        def execute(self, grad_y, x, weight, bias, mean, rstd):
            grad_x, grad_weight, grad_bias, _, _ = jt.code(
                [grad_y.shape, weight.shape, weight.shape, (2 * parts,), (2 * rows,)],
                [grad_y.dtype, weight.dtype, weight.dtype, "float32", "float32"],
                [grad_y, x, mean, rstd, weight, bias],
                cuda_header=header,
                cuda_src=nhwc_bwd_src,
            )
            self.saved = grad_y, x, weight, bias
            return grad_x, grad_weight, grad_bias

        def grad(self, gg_x, gg_w, gg_b):
            grad_y, x, weight, bias = self.saved
            return _group_norm_double_backward(
                grad_y, x, weight, bias, batch, channels, spatial, num_groups,
                eps, act, None, None, gg_x, gg_w, gg_b, self.input_mask,
                nhwc=True,
            )

    class GroupNormNHWC(jt.Function):
        def execute(self, x, weight, bias):
            y, mean, rstd, _ = jt.code(
                [x.shape, (rows,), (rows,), (fwd_parts,)],
                [x.dtype, "float32", "float32", "float32"],
                [x, weight, bias], cuda_header=fwd_header, cuda_src=fwd_src)
            self.saved = x, mean, rstd, weight, bias
            return y

        def grad(self, grad_y):
            x, mean, rstd, weight, bias = self.saved
            if not grad_y._storage_is_contiguous() or grad_y._storage_offset():
                grad_y = grad_y.clone()
            return GroupNormNHWCBwd.apply(
                grad_y, x, weight, bias, mean.detach(), rstd.detach(),
            )

    return GroupNormNHWC


def _group_norm_nhwc_training(source, num_groups, weight, bias, eps):
    """`_group_norm_cuda` for an NCHW view of dense NHWC storage that records
    a gradient: normalized as it lies and handed on the same way, so a
    channels-last convolution chain stays channels-last."""
    shape = tuple(int(size) for size in source.shape)
    if shape[3] % 4 or _dtype_name(source.dtype) != "float32":
        return None
    key = (shape, int(num_groups), float(eps))
    y = channels_last_view(_group_norm_nhwc_training_cls(*key).apply(source, weight, bias))

    def fuse_activation(act):
        if act not in _ACTIVATIONS:
            return None
        return channels_last_view(
            _group_norm_nhwc_training_cls(*key, act).apply(source, weight, bias))
    offer_activation(y, fuse_activation)
    return y


def _valid_affine_param(param, channels):
    if param is None:
        return True
    if isinstance(param, jt.Var):
        return int(param.numel()) == channels
    if isinstance(param, bool):
        return False
    return isinstance(param, (int, float)) and math.isfinite(float(param))


def _supports_group_norm(x, num_groups, weight, bias, eps):
    shape = tuple(int(size) for size in x.shape)
    if len(shape) < 2 or any(size <= 0 for size in shape):
        return False
    channels = shape[1]
    num_groups = int(num_groups)
    if (
        num_groups <= 0
        or channels % num_groups
        or not _valid_affine_param(weight, channels)
        or not _valid_affine_param(bias, channels)
        or not math.isfinite(float(eps))
        or float(eps) <= 0.0
    ):
        return False
    return True


@optional_kernel("nn.group_norm", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32", "float16", "bfloat16"),
                 supports=_supports_group_norm)
def _group_norm_cuda(x, num_groups, weight, bias, eps):
    shape = tuple(int(size) for size in x.shape)
    if (
        len(shape) == 4
        and isinstance(weight, jt.Var)
        and isinstance(bias, jt.Var)
        and not x._storage_is_contiguous()
    ):
        # A channels-last activation stays channels-last; the kernels below
        # would have it copied dense first, undoing the layout for the next
        # convolution as well.
        nhwc = _group_norm_nhwc(x, num_groups, weight, bias, eps)
        if nhwc is not None:
            return nhwc
        source = channels_last_source(x)
        if source is not None:
            nhwc = _group_norm_nhwc_training(source, num_groups, weight, bias, eps)
            if nhwc is not None:
                return nhwc
    if not jt.flags.amp_reg:
        fast = _BACKEND_GROUP_NORM(x, int(num_groups), weight, bias, float(eps), 0)
        if fast is not None:
            if not fast.is_finished:
                snap_vars = tuple(v for v in (x, weight, bias) if isinstance(v, jt.Var))
                snap_stamps = tuple((v.id, v._saved_storage_version()) for v in snap_vars)
                snap_dtype = _dtype_name(x.dtype)
                _act_map = {"silu": 1}
                def _fuse_act(act):
                    act_id = _act_map.get(act)
                    if act_id is None:
                        return None
                    if tuple((v.id, v._saved_storage_version()) for v in snap_vars) != snap_stamps:
                        return None
                    if tuple(int(s) for s in x.shape) != shape or _dtype_name(x.dtype) != snap_dtype:
                        return None
                    return _BACKEND_GROUP_NORM(x, int(num_groups), weight, bias, float(eps), act_id)
                offer_activation(fast, _fuse_act)
            return fast
    batch, channels = shape[0], shape[1]
    spatial = math.prod(shape[2:]) if len(shape) > 2 else 1
    num_groups = int(num_groups)
    dtype = _dtype_name(x.dtype)
    if dtype in ("float16", "bfloat16") and spatial % 8 == 0:
        vector = 8
    elif dtype == "float32" and spatial % 4 == 0:
        vector = 4
    else:
        vector = 1
    weight_val = None if isinstance(weight, jt.Var) else (1.0 if weight is None else float(weight))
    bias_val = None if isinstance(bias, jt.Var) else (0.0 if bias is None else float(bias))
    eps_f = float(eps)
    snap_vars = tuple(v for v in (x, weight, bias) if isinstance(v, jt.Var))
    snap_stamps = tuple((v.id, v._saved_storage_version()) for v in snap_vars)
    if records_no_grad(x, weight, bias):
        is_single, inf_header, inf_src = _group_norm_infer_spec(
            batch, channels, spatial, num_groups, eps_f, vector, "", dtype,
            weight_val, bias_val,
        )
        if is_single:
            fwd_inputs = [x]
            if weight_val is None:
                fwd_inputs.append(weight)
            if bias_val is None:
                fwd_inputs.append(bias)
            y = _stop_grad_outputs(jt.code(
                shape, dtype, fwd_inputs,
                cuda_header=inf_header, cuda_src=inf_src,
            ))

            def fuse_activation_infer(act):
                if act not in _ACTIVATIONS:
                    return None
                if tuple((v.id, v._saved_storage_version()) for v in snap_vars) != snap_stamps:
                    return None
                if tuple(int(s) for s in x.shape) != shape or _dtype_name(x.dtype) != dtype:
                    return None
                ok, f_header, f_src = _group_norm_infer_spec(
                    batch, channels, spatial, num_groups, eps_f, vector, act, dtype,
                    weight_val, bias_val,
                )
                if not ok:
                    return None
                return _stop_grad_outputs(jt.code(
                    shape, dtype, fwd_inputs,
                    cuda_header=f_header, cuda_src=f_src,
                ))
            offer_activation(y, fuse_activation_infer)
            return y
    cls = _group_norm_cuda_cls(
        shape, num_groups, eps_f, vector, "", dtype,
        weight_val, bias_val,
    )
    y = cls.apply(x, weight, bias)

    def fuse_activation(act):
        # `silu(y)` asks for this while y is still unexecuted: the same group
        # norm with the activation applied in its last pass, and its gradient
        # taken inside the backward's. y itself stays a graph node nobody
        # runs unless something else reads it.
        if act not in _ACTIVATIONS:
            return None
        if tuple((v.id, v._saved_storage_version()) for v in snap_vars) != snap_stamps:
            return None
        if tuple(int(s) for s in x.shape) != shape or _dtype_name(x.dtype) != dtype:
            return None
        fused = _group_norm_cuda_cls(
            shape, num_groups, eps_f, vector, act, dtype,
            weight_val, bias_val,
        )
        return fused.apply(x, weight, bias)
    offer_activation(y, fuse_activation)
    return y


__all__ = ["_group_norm_cuda"]
