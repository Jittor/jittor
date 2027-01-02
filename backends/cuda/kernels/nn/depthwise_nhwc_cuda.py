# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms in LICENSE.txt.
"""FP32/FP16/BF16 width-tiled depthwise stencils over dense channels-last storage, without gradients."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad


_DW_KHWC = "_jt_dw_khwc"


def _is_khwc_storage(weight):
    if weight.ndim != 4 or weight._storage_offset() != 0:
        return False
    c, g1, kh, kw = map(int, weight.shape)
    if g1 != 1 or c <= 1 or kh * kw <= 1:
        return False
    strides = weight._storage_strides()
    if len(strides) != 4:
        return False
    return strides[0] == 1 and strides[2] == kw * c and strides[3] == c


def _depthwise_weight_khwc(weight):
    """Return `(weight_var, is_khwc)` using a one-time mutation-safe [KH, KW, C, 1] layout cache."""
    if not jt.flags.no_grad or jt.flags.amp_reg:
        return weight.contiguous(), False
    c, g1, kh, kw = map(int, weight.shape)
    if g1 != 1 or kh * kw <= 1:
        return weight.contiguous(), False
    state = getattr(weight, "__dict__", None)
    ver = None
    if state is not None:
        moved = state.get(_DW_KHWC)
        if moved is not None:
            if moved[0] == "copy":
                from jittor._runtime import step_capture
                if (not step_capture.tracing()
                        and jt.flags.keep_graph != 1
                        and not jt.core.graph_capture_active()):
                    ver = weight._host_cache_version()
                    if ver and moved[1] == ver:
                        return moved[2], True
                    state.pop(_DW_KHWC, None)
            elif moved[0] == weight.var_ptr:
                return moved[1], True
    if _is_khwc_storage(weight):
        return weight._storage_permute((2, 3, 0, 1)), True
    from jittor.autograd.checkpoint import _rematerializing
    from jittor._runtime import step_capture
    if step_capture.tracing() and not _rematerializing.get():
        source = weight
        while not source.is_finished and source._producer_is_view():
            source = source._input(0)
        if source.is_finished:
            return jt.contiguous(weight._storage_permute((2, 3, 0, 1))), True
        return weight.contiguous(), False
    if (state is None or not weight.is_finished
            or step_capture.tracing() or jt.flags.keep_graph
            or jt.core.graph_capture_active() or _rematerializing.get()):
        return weight.contiguous(), False
    dense = jt.contiguous(weight.transpose(2, 3, 0, 1)).stop_grad()
    if ver is None:
        ver = weight._host_cache_version()
    # Keep trainable parameters (and externally observed buffers) in their
    # original contiguous storage so post-eval training optimizers such as
    # fused_adamw remain eligible instead of falling back per-parameter.
    # Depthwise weights [C, 1, KH, KW] are tiny (tens of KB per layer), so a
    # version-guarded KHWC copy avoids both storage mutation and re-transposes.
    if not weight.is_stop_grad() or not ver:
        if ver:
            dense.sync(False, False)
            state[_DW_KHWC] = ("copy", ver, dense)
        return dense, True
    with jt.flag_scope(transpose_storage_view=1):
        view = dense.transpose(2, 3, 0, 1)
    view = view.stop_grad()
    jt.sync([view, dense], False, False)
    weight.update(view)
    state[_DW_KHWC] = (weight.var_ptr, dense)
    return dense, True


@lru_cache(maxsize=256)
def _source(n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, elem_bytes, has_bias, has_affine, silu, weight_khwc):
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    cv = c // 4
    # Adapt tile width & block size so small batch=1 maps saturate 128 SMs
    # while keeping 2-wide / 4-wide pixel & weight reuse.
    tile = 4 if ow >= 8 else (2 if ow >= 4 else 1)
    while tile > 1 and (n * oh * ((ow + tile - 1) // tile) * cv) < 128 * 64:
        tile //= 2
    width_tiles = (ow + tile - 1) // tile
    total = n * oh * width_tiles * cv
    span = (tile - 1) * sw + (kw - 1) * dw + 1
    threads = 64 if total < 128 * 128 else (128 if total < 128 * 256 else 256)
    blocks = (total + threads - 1) // threads
    k2 = kh * kw
    if elem_bytes == 4:
        align_mask = 15
        load_body = """
        if (aligned) return reinterpret_cast<const float4*>(p)[i];
        p += 4 * i;
        return make_float4(static_cast<float>(p[0]), static_cast<float>(p[1]),
                           static_cast<float>(p[2]), static_cast<float>(p[3]));
        """
        store_body = """
        if (aligned) { reinterpret_cast<float4*>(p)[i] = v; return; }
        p += 4 * i;
        p[0] = static_cast<T>(v.x); p[1] = static_cast<T>(v.y);
        p[2] = static_cast<T>(v.z); p[3] = static_cast<T>(v.w);
        """
    else:
        align_mask = 7
        load_body = """
        if (aligned) {
            uint2 raw = __ldg(&reinterpret_cast<const uint2*>(p)[i]);
            const T* vp = reinterpret_cast<const T*>(&raw);
            return make_float4(static_cast<float>(vp[0]), static_cast<float>(vp[1]),
                               static_cast<float>(vp[2]), static_cast<float>(vp[3]));
        }
        p += 4 * i;
        return make_float4(static_cast<float>(p[0]), static_cast<float>(p[1]),
                           static_cast<float>(p[2]), static_cast<float>(p[3]));
        """
        store_body = """
        if (aligned) {
            uint2 raw;
            T* op = reinterpret_cast<T*>(&raw);
            op[0] = static_cast<T>(v.x);
            op[1] = static_cast<T>(v.y);
            op[2] = static_cast<T>(v.z);
            op[3] = static_cast<T>(v.w);
            reinterpret_cast<uint2*>(p)[i] = raw;
            return;
        }
        p += 4 * i;
        p[0] = static_cast<T>(v.x);
        p[1] = static_cast<T>(v.y);
        p[2] = static_cast<T>(v.z);
        p[3] = static_cast<T>(v.w);
        """
    bias_param = "const T* __restrict__ bias," if has_bias else ""
    affine_params = (
        "const T* __restrict__ scale, const T* __restrict__ shift,"
        if has_affine else ""
    )
    bias_load = (
        "float4 b4 = dw_load4<T, false>(bias, ch);" if has_bias else ""
    )
    affine_load = (
        "float4 sc4 = dw_load4<T, false>(scale, ch); float4 sh4 = dw_load4<T, false>(shift, ch);"
        if has_affine else ""
    )
    if has_bias:
        epilogue = """
            result[t].x += b4.x;
            result[t].y += b4.y;
            result[t].z += b4.z;
            result[t].w += b4.w;
        """
    elif has_affine:
        epilogue = """
            auto apply_lane = [](float val, float sc, float sh) -> float {
                T r = static_cast<T>(val);
                T s = static_cast<T>(static_cast<float>(r) * sc);
                T a = static_cast<T>(static_cast<float>(s) + sh);
                float out = static_cast<float>(a);
                """ + (
            "out = out * (1.0f / (1.0f + expf(-out)));" if silu else ""
        ) + """
                return out;
            };
            result[t].x = apply_lane(result[t].x, sc4.x, sh4.x);
            result[t].y = apply_lane(result[t].y, sc4.y, sh4.y);
            result[t].z = apply_lane(result[t].z, sc4.z, sh4.z);
            result[t].w = apply_lane(result[t].w, sc4.w, sh4.w);
        """
    else:
        epilogue = ""
    if tile == 1:
        values_block = ""
        inner_mac = f"""
                int ix = col * {sw} - {pw} + kx * {dw};
                if ((unsigned)ix < {w}) {{
                    float4 v = dw_load4<T, aligned>(x, ((batch * {h} + iy) * {w} + ix) * {cv} + ch);
                    result[0].x = fmaf(v.x, k.x, result[0].x);
                    result[0].y = fmaf(v.y, k.y, result[0].y);
                    result[0].z = fmaf(v.z, k.z, result[0].z);
                    result[0].w = fmaf(v.w, k.w, result[0].w);
                }}"""
    elif elem_bytes == 2:
        values_block = f"""
            uint2 values[{span}];
            #pragma unroll
            for (int t = 0; t < {span}; ++t) {{
                int ix = col * {sw} - {pw} + t;
                if ((unsigned)ix < {w}) {{
                    int vidx = ((batch * {h} + iy) * {w} + ix) * {cv} + ch;
                    if (aligned) {{
                        values[t] = __ldg(&reinterpret_cast<const uint2*>(x)[vidx]);
                    }} else {{
                        const T* xp = x + 4 * vidx;
                        uint2 r; T* rp = reinterpret_cast<T*>(&r);
                        rp[0] = xp[0]; rp[1] = xp[1]; rp[2] = xp[2]; rp[3] = xp[3];
                        values[t] = r;
                    }}
                }} else {{
                    values[t] = make_uint2(0u, 0u);
                }}
            }}"""
        inner_mac = f"""
                #pragma unroll
                for (int t = 0; t < {tile}; ++t) {{
                    const T* vp = reinterpret_cast<const T*>(&values[t * {sw} + kx * {dw}]);
                    result[t].x = fmaf(static_cast<float>(vp[0]), k.x, result[t].x);
                    result[t].y = fmaf(static_cast<float>(vp[1]), k.y, result[t].y);
                    result[t].z = fmaf(static_cast<float>(vp[2]), k.z, result[t].z);
                    result[t].w = fmaf(static_cast<float>(vp[3]), k.w, result[t].w);
                }}"""
    else:
        values_block = f"""
            float4 values[{span}];
            #pragma unroll
            for (int t = 0; t < {span}; ++t) {{
                int ix = col * {sw} - {pw} + t;
                values[t] = (unsigned)ix < {w}
                    ? dw_load4<T, aligned>(x, ((batch * {h} + iy) * {w} + ix) * {cv} + ch)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }}"""
        inner_mac = f"""
                #pragma unroll
                for (int t = 0; t < {tile}; ++t) {{
                    float4 v = values[t * {sw} + kx * {dw}];
                    result[t].x = fmaf(v.x, k.x, result[t].x);
                    result[t].y = fmaf(v.y, k.y, result[t].y);
                    result[t].z = fmaf(v.z, k.z, result[t].z);
                    result[t].w = fmaf(v.w, k.w, result[t].w);
                }}"""
    if weight_khwc:
        weight_setup = ""
        weight_load = f"float4 k = dw_load4<T, aligned>(weight, ki * {cv} + ch);"
        align_check = f"((((uintptr_t)in0_p | (uintptr_t)in1_p | (uintptr_t)out0_p) & {align_mask}) == 0)"
    else:
        weight_setup = f"""
        const T* w0 = weight + (ch * 4 + 0) * {k2};
        const T* w1 = weight + (ch * 4 + 1) * {k2};
        const T* w2 = weight + (ch * 4 + 2) * {k2};
        const T* w3 = weight + (ch * 4 + 3) * {k2};"""
        weight_load = """float4 k = make_float4(
                    static_cast<float>(w0[ki]), static_cast<float>(w1[ki]),
                    static_cast<float>(w2[ki]), static_cast<float>(w3[ki]));"""
        align_check = f"((((uintptr_t)in0_p | (uintptr_t)out0_p) & {align_mask}) == 0)"
    header = f'''
    #include <type/fp16_compute.h>
    template<typename T, bool aligned>
    __device__ __forceinline__ float4 dw_load4(const T* p, int i) {{
        {load_body}
    }}
    template<typename T, bool aligned>
    __device__ __forceinline__ void dw_store4(T* p, int i, float4 v) {{
        {store_body}
    }}
    template<typename T, bool aligned>
    __global__ static void nhwc_depthwise_width_tile(
            const T* __restrict__ x,
            const T* __restrict__ weight,
            {bias_param}
            {affine_params}
            T* __restrict__ y) {{
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= {total}) return;
        int ch = idx % {cv};
        int pixel = idx / {cv};
        int col = (pixel % {width_tiles}) * {tile};
        int row = pixel / {width_tiles} % {oh};
        int batch = pixel / {width_tiles * oh};
        {weight_setup}
        float4 result[{tile}];
        #pragma unroll
        for (int t = 0; t < {tile}; ++t) result[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int ky = 0; ky < {kh}; ++ky) {{
            int iy = row * {sh} - {ph} + ky * {dh};
            if ((unsigned)iy >= {h}) continue;
            {values_block}
            #pragma unroll
            for (int kx = 0; kx < {kw}; ++kx) {{
                int ki = ky * {kw} + kx;
                {weight_load}
                {inner_mac}
            }}
        }}
        {bias_load}
        {affine_load}
        #pragma unroll
        for (int t = 0; t < {tile}; ++t) {{
            if (col + t < {ow}) {{
                {epilogue}
                dw_store4<T, aligned>(y, ((batch * {oh} + row) * {ow} + col + t) * {cv} + ch, result[t]);
            }}
        }}
    }}
    '''
    if has_bias:
        call_args = "in0_p, in1_p, in2_p, out0_p"
    elif has_affine:
        call_args = "in0_p, in1_p, in2_p, in3_p, out0_p"
    else:
        call_args = "in0_p, in1_p, out0_p"
    launch = f'''
    if ({align_check})
        nhwc_depthwise_width_tile<in0_type, true><<<{blocks}, {threads}>>>({call_args});
    else
        nhwc_depthwise_width_tile<in0_type, false><<<{blocks}, {threads}>>>({call_args});
    CHECK(cudaGetLastError() == cudaSuccess);
    '''
    return header, launch


def _use_spatial_tile(n, c, h, w, kh, kw, stride, dilation):
    # Each warp computes the same spatial tile across adjacent channels.
    # Require enough full tiles to hide the latency of the filter loads.
    return (kh * kw > 32 and tuple(stride) == tuple(dilation) == (1, 1)
            and c % 32 == 0 and n * c * (h // 4) * (w // 4) >= 128 * 128 * 8)


@lru_cache(maxsize=128)
def _spatial_source(n, c, h, w, kh, kw, ph, pw, has_bias, weight_khwc):
    oh, ow = h + 2 * ph - kh + 1, w + 2 * pw - kw + 1
    rows, cols = (oh + 3) // 4, (ow + 3) // 4
    blocks = (n * rows * cols * c + 127) // 128
    # Reuse one row of the input footprint across four output rows. Keep
    # filter traversal in row-major order for every output accumulator.
    header = f"""
    __global__ void depthwise_spatial(const float* x, const float* weight,
                                      const float* bias, float* y) {{
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned tile = i / {c};
        const int ch = i % {c};
        const int b = tile / {rows * cols};
        if (b >= {n}) return;
        const int row = tile / {cols} % {rows} * 4;
        const int col = tile % {cols} * 4;
        float acc[4][4] = {{}};
        #pragma unroll
        for (int r = 0; r < {kh + 3}; ++r) {{
            const int iy = row + r - {ph};
            if ((unsigned)iy >= {h}) continue;
            float pixels[{kw + 3}];
            #pragma unroll
            for (int j = 0; j < {kw + 3}; ++j) {{
                const int ix = col + j - {pw};
                pixels[j] = (unsigned)ix < {w} ? x[((b * {h} + iy) * {w} + ix) * {c} + ch] : 0.f;
            }}
            #pragma unroll
            for (int a = 0; a < 4; ++a) {{
                if (r < a || r >= a + {kh}) continue;
                #pragma unroll
                for (int k = 0; k < {kw}; ++k) {{
                    const int tap = (r - a) * {kw} + k;
                    const float f = weight[{'tap * ' + str(c) + ' + ch' if weight_khwc else 'ch * ' + str(kh * kw) + ' + tap'}];
                    #pragma unroll
                    for (int d = 0; d < 4; ++d)
                        acc[a][d] = fmaf(pixels[k + d], f, acc[a][d]);
                }}
            }}
        }}
        #pragma unroll
        for (int a = 0; a < 4; ++a) {{
            #pragma unroll
            for (int d = 0; d < 4; ++d) {{
                if (row + a < {oh} && col + d < {ow})
                    y[((b * {oh} + row + a) * {ow} + col + d) * {c} + ch] =
                        acc[a][d]{' + bias[ch]' if has_bias else ''};
            }}
        }}
    }}
    """
    launch = f"""
    depthwise_spatial<<<{blocks}, 128>>>(in0_p, in1_p, {'in2_p' if has_bias else 'nullptr'}, out0_p);
    CHECK(cudaGetLastError() == cudaSuccess);
    """
    return header, launch


def supports_depthwise_nhwc(x, weight, bias, stride, padding, dilation, groups, **kwargs):
    from jittor.nn.functional._layout import channels_last_source

    xd = dtype_name(x.dtype)
    eligible = (jt.flags.use_cuda and not jt.flags.amp_reg
            and kwargs.get('_depthwise_fast_path', True)
            and xd in ('float32', 'float16', 'bfloat16')
            and dtype_name(weight.dtype) == xd
            and (bias is None or (isinstance(bias, jt.Var) and dtype_name(bias.dtype) == xd))
            and not _output_requires_grad(x, weight, bias)
            and groups == int(x.shape[1]) == int(weight.shape[0])
            and int(x.shape[1]) >= 16 and int(x.shape[1]) % 4 == 0
            and int(weight.shape[1]) == 1
            and 4096 <= x.numel() <= 2147483647
            and all(1 <= int(k) <= 7 for k in weight.shape[-2:])
            and all(int(d) == 1 for d in dilation)
            and all(1 <= int(v) <= 2 for v in stride)
            and channels_last_source(x) is not None)
    if not eligible:
        return False
    n, c, h, w = map(int, x.shape)
    kh, kw = map(int, weight.shape[-2:])
    # A width tile reads four channels per lane for every filter tap.
    # With a large FP32 footprint and enough spatial work, the row kernel
    # amortizes its layout conversion and avoids repeated float4 loads.
    if (xd == "float32" and kh * kw > 32 and x.numel() >= (1 << 20)
            and not _use_spatial_tile(n, c, h, w, kh, kw, stride, dilation)):
        return False
    oh = (h + 2 * padding[0] - kh) // stride[0] + 1
    ow = (w + 2 * padding[1] - kw) // stride[1] + 1
    return oh > 0 and ow > 0 and n * c * oh * ow <= 2147483647


def _run_depthwise_nhwc(dense, weight_c, bias_c, stride, padding, dilation,
                        *, kh, kw, weight_khwc=False, affine=None, silu=False):
    n, h, w, c = map(int, dense.shape)
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    xd = dtype_name(dense.dtype)
    elem_bytes = 4 if xd == 'float32' else 2
    has_bias = bias_c is not None
    has_affine = affine is not None
    inputs = [dense, weight_c]
    if has_bias:
        inputs.append(bias_c)
    elif has_affine:
        inputs.extend(affine)
    if (elem_bytes == 4 and not has_affine and not silu
            and _use_spatial_tile(n, c, h, w, kh, kw, stride, dilation)):
        header, launch = _spatial_source(n, c, h, w, kh, kw, *padding, has_bias, weight_khwc)
    else:
        header, launch = _source(
            n, c, h, w, kh, kw, *stride, *padding, *dilation,
            elem_bytes, has_bias, has_affine, bool(silu), bool(weight_khwc),
        )
    return jt.code((n, oh, ow, c), dense.dtype, inputs,
                   cuda_header=header, cuda_src=launch).stop_grad()


def depthwise_nhwc(x, weight, bias, stride, padding, dilation, groups, **kwargs):
    from jittor.nn.functional._layout import channels_last_source, channels_last_view

    dense = channels_last_source(x)
    kh, kw = map(int, weight.shape[-2:])
    weight_c, weight_khwc = _depthwise_weight_khwc(weight)
    bias_c = bias.contiguous() if bias is not None else None
    y = _run_depthwise_nhwc(
        dense, weight_c, bias_c, stride, padding, dilation,
        kh=kh, kw=kw, weight_khwc=weight_khwc,
    )
    out = channels_last_view(y).stop_grad()
    xd = dtype_name(x.dtype)
    if (bias_c is None and jt.flags.no_grad and not jt.flags.amp_reg
            and xd in ("float16", "bfloat16")):
        operands = dense, weight_c
        stamps = tuple(value._saved_storage_version() for value in operands)

        def apply_affine(scale, shift, *, silu=False):
            if tuple(value._saved_storage_version() for value in operands) != stamps:
                return None
            if (dtype_name(scale.dtype) != xd or dtype_name(shift.dtype) != xd):
                return None
            return channels_last_view(_run_depthwise_nhwc(
                dense, weight_c, None, stride, padding, dilation,
                kh=kh, kw=kw, weight_khwc=weight_khwc,
                affine=(scale.contiguous(), shift.contiguous()), silu=silu,
            )).stop_grad()

        out._jt_depthwise_affine = (out.id, apply_affine)
    return out
