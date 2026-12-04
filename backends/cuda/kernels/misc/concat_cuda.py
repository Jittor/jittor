"""A vector copy for concatenating CUDA views with dense channels."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import optional_kernel


def _offset(shape, strides, offset, concat_axis, start=0):
    terms = [f"{offset - start * strides[concat_axis]}LL", "column"]
    span = 1
    for axis in range(len(shape) - 2, -1, -1):
        size, stride = shape[axis], strides[axis]
        if size > 1 and stride:
            terms.append(f"(row / {span} % {size}) * {stride}LL")
        span *= size
    return " + ".join(terms)


@lru_cache(maxsize=128)
def _source(shape, axis, left_axis, layouts):
    span = 1
    for size in shape[axis + 1:-1]:
        span *= size
    left = _offset(shape, *layouts[0], axis)
    right = _offset(shape, *layouts[1], axis, start=left_axis)
    return f"""
__global__ static void cat_strided_rows(const in0_type* a, const in1_type* b,
        out0_type* out, const int count) {{
    constexpr int pack_width = 16 / sizeof(out0_type);
    constexpr int row_packs = {shape[-1]} / pack_width;
    const int step = blockDim.x * gridDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < count; p += step) {{
        const int row = p / row_packs, column = p % row_packs * pack_width;
        const bool first = row / {span} % {shape[axis]} < {left_axis};
        const long long index = first ? ({left}) : ({right});
        const out0_type* source = first ? a : b;
        if (((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {{
            reinterpret_cast<uint4*>(out)[p] = *reinterpret_cast<const uint4*>(source + index);
        }} else {{
            #pragma unroll
            for (int i = 0; i < pack_width; ++i) out[p * pack_width + i] = source[index + i];
        }}
    }}
}}
constexpr int pack_width = 16 / sizeof(out0_type);
const int count = out0->num / pack_width;
cat_strided_rows<<<std::min((count + 255) / 256, 4096), 256>>>(in0_p, in1_p, out0_p, count);
CHECK(cudaGetLastError() == cudaSuccess);
"""


@optional_kernel("tensor.concat.strided_inference", "cuda")
def concat_strided_inference(values, axis):
    import jittor as jt
    from jittor.backends.cuda.kernels.nn.fused_attention_f32_cuda import _dense_storage_layout

    if not jt.flags.no_grad or len(values) != 2 or all(v._storage_is_contiguous() for v in values):
        return None
    a, b = values
    dtype = dtype_name(a.dtype)
    widths = {"bfloat16": 8, "float16": 8, "float32": 4}
    if dtype not in widths or b.dtype != a.dtype:
        return None
    if axis >= a.ndim - 1 or not (1 << 16 <= a.numel() + b.numel() <= 1 << 24):
        return None
    pack = widths[dtype]
    if int(a.shape[-1]) % pack:
        return None
    layouts = [_dense_storage_layout(v) for v in values]
    if any(layout is None for layout in layouts):
        return None
    if any(offset % pack or any(s % pack for s in stride[:-1])
           for _, stride, offset in layouts):
        return None
    shape = list(a.shape)
    shape[axis] += b.shape[axis]
    source = _source(tuple(shape), axis, a.shape[axis],
                     tuple((stride, offset) for _, stride, offset in layouts))
    return jt.code(shape, a.dtype, [root for root, _, _ in layouts], cuda_src=source).stop_grad()


_NHWC_MAX_INPUTS = 16


def _bsearch_spec(lo, hi, var_name, pixel_name, out_expr):
    """Generate a balanced binary-search copy over runtime `spec.off`/`spec.ch`."""
    if hi - lo == 1:
        k = lo
        local_expr = var_name if k == 0 else f"({var_name} - spec.off[{k}])"
        return f"{out_expr} = spec.ptrs[{k}][(int64_t){pixel_name} * spec.ch[{k}] + {local_expr}];"
    mid = (lo + hi) // 2
    left = _bsearch_spec(lo, mid, var_name, pixel_name, out_expr)
    right = _bsearch_spec(mid, hi, var_name, pixel_name, out_expr)
    return f"if ({var_name} < spec.off[{mid}]) {{ {left} }} else {{ {right} }}"


@lru_cache(maxsize=32)
def _nhwc_cat_source(k_num):
    """Shape-polymorphic NHWC channel-concat kernel keyed only by input count K."""
    body_2d = _bsearch_spec(0, k_num, "v", "pixel", "out_row[v]")
    body_1d = _bsearch_spec(0, k_num, "v", "pixel", "out[idx]")
    align_expr = " | ".join(
        [f"reinterpret_cast<uintptr_t>(in{k}_p)" for k in range(k_num)]
        + ["reinterpret_cast<uintptr_t>(out0_p)"]
    )
    vec_mod_checks = " && ".join(f"(in{k}->shape[3] % pack == 0)" for k in range(k_num))
    fill_vec = "\n".join(
        f"spec_v.ptrs[{k}] = reinterpret_cast<const uint4*>(in{k}_p); "
        f"spec_v.ch[{k}] = (int32_t)(in{k}->shape[3] / pack); "
        f"spec_v.off[{k}] = off_v; off_v += spec_v.ch[{k}];"
        for k in range(k_num)
    )
    fill_scalar = "\n".join(
        f"spec_s.ptrs[{k}] = in{k}_p; "
        f"spec_s.ch[{k}] = (int32_t)in{k}->shape[3]; "
        f"spec_s.off[{k}] = off_s; off_s += spec_s.ch[{k}];"
        for k in range(k_num)
    )

    header = f"""
    #include <type/fp16_compute.h>

    template<typename VecT, int K>
    struct JtNhwcCatSpec {{
        const VecT* ptrs[K];
        int32_t ch[K];
        int32_t off[K];
    }};

    template<typename VecT, int K>
    __global__ static void jt_nhwc_cat_2d_k(
            JtNhwcCatSpec<VecT, K> spec,
            VecT* __restrict__ out,
            int64_t pixels,
            int32_t v_total) {{
        const int64_t pixel = (int64_t)blockIdx.y;
        const int32_t v = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
        if (pixel >= pixels || v >= v_total) return;
        VecT* out_row = out + pixel * (int64_t)v_total;
        {body_2d}
    }}

    template<typename VecT, int K>
    __global__ static void jt_nhwc_cat_1d_k(
            JtNhwcCatSpec<VecT, K> spec,
            VecT* __restrict__ out,
            int64_t total,
            int32_t v_total) {{
        const bool use_u32 = (total <= 0x7fffffffLL);
        const uint32_t vt_u32 = (uint32_t)v_total;
        for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total;
             idx += (int64_t)gridDim.x * blockDim.x) {{
            int64_t pixel;
            int32_t v;
            if (use_u32) {{
                uint32_t u = (uint32_t)idx;
                uint32_t p = u / vt_u32;
                pixel = (int64_t)p;
                v = (int32_t)(u - p * vt_u32);
            }} else {{
                pixel = idx / (int64_t)v_total;
                v = (int32_t)(idx - pixel * (int64_t)v_total);
            }}
            {body_1d}
        }}
    }}
    """
    launch = f"""
    const int64_t pixels = (int64_t)out0->shape[0] * out0->shape[1] * out0->shape[2];
    if (pixels > 0) {{
        constexpr int pack = 16 / (int)sizeof(in0_type);
        const bool can_vec = (({align_expr}) & 15u) == 0 && ({vec_mod_checks});
        if (can_vec) {{
            JtNhwcCatSpec<uint4, {k_num}> spec_v;
            int32_t off_v = 0;
            {fill_vec}
            const int32_t v_total = off_v;
            if (pixels <= 65535 && v_total >= 32) {{
                int threads = 32;
                while (threads < v_total && threads < 256) threads <<= 1;
                const int bx = (v_total + threads - 1) / threads;
                jt_nhwc_cat_2d_k<uint4, {k_num}><<<dim3(bx, (unsigned)pixels), threads>>>(
                    spec_v, reinterpret_cast<uint4*>(out0_p), pixels, v_total);
            }} else {{
                const int64_t total = pixels * (int64_t)v_total;
                const int64_t raw_blocks = (total + 255) / 256;
                const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
                jt_nhwc_cat_1d_k<uint4, {k_num}><<<blocks, 256>>>(
                    spec_v, reinterpret_cast<uint4*>(out0_p), total, v_total);
            }}
        }} else {{
            JtNhwcCatSpec<in0_type, {k_num}> spec_s;
            int32_t off_s = 0;
            {fill_scalar}
            const int32_t c_total = off_s;
            const int64_t total = pixels * (int64_t)c_total;
            const int64_t raw_blocks = (total + 255) / 256;
            const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
            jt_nhwc_cat_1d_k<in0_type, {k_num}><<<blocks, 256>>>(
                spec_s, out0_p, total, c_total);
        }}
        CHECK(cudaGetLastError() == cudaSuccess);
    }}
    """
    return header, launch


def _concat_nhwc_sources(sources, dtype_str):
    import jittor as jt

    if len(sources) > _NHWC_MAX_INPUTS:
        chunks = [
            _concat_nhwc_sources(sources[i:i + _NHWC_MAX_INPUTS], dtype_str)
            if len(sources[i:i + _NHWC_MAX_INPUTS]) > 1 else sources[i]
            for i in range(0, len(sources), _NHWC_MAX_INPUTS)
        ]
        return _concat_nhwc_sources(chunks, dtype_str)
    n, h, w = int(sources[0].shape[0]), int(sources[0].shape[1]), int(sources[0].shape[2])
    total_c = sum(int(s.shape[3]) for s in sources)
    header, launch = _nhwc_cat_source(len(sources))
    return jt.code(
        (n, h, w, total_c),
        sources[0].dtype,
        list(sources),
        cuda_header=header,
        cuda_src=launch,
    ).stop_grad()


def try_concat_nhwc_channels_cuda(arr):
    """Concatenate 4-D NHWC channels-last views along dim=1 directly in NHWC storage."""
    import jittor as jt
    from jittor._core.var import device_scope_like
    from jittor._runtime.core_api import _output_requires_grad
    from jittor._runtime.dispatch import dispatch_context
    from jittor.nn.functional._layout import channels_last_source, channels_last_view

    if not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg:
        return None
    first = arr[0]
    dname = dtype_name(first.dtype)
    if dname not in ("float16", "bfloat16", "float32"):
        return None
    n, _, h, w = (int(s) for s in first.shape)
    if n <= 0 or h <= 0 or w <= 0:
        return None
    sources = []
    nhwc_count = 0
    for value in arr:
        if (not isinstance(value, jt.Var) or value.ndim != 4
                or dtype_name(value.dtype) != dname
                or int(value.shape[0]) != n or int(value.shape[2]) != h
                or int(value.shape[3]) != w or int(value.shape[1]) <= 0):
            return None
        src = channels_last_source(value)
        if src is not None:
            sources.append(src)
            nhwc_count += 1
        elif value._storage_is_contiguous():
            sources.append(None)
        else:
            return None
    if nhwc_count == 0 or _output_requires_grad(*arr) or dispatch_context(*arr).backend != "cuda":
        return None
    with device_scope_like(first):
        for i, src in enumerate(sources):
            if src is None:
                val = arr[i]
                cached = None
                state = getattr(val, "__dict__", None)
                if state is not None and not val.is_finished:
                    entry = state.get("_jt_nhwc_cat_copy")
                    if entry is not None and entry[0] == val.id and entry[1] == val._saved_storage_version():
                        cached = entry[2]
                if cached is None:
                    cached = val._storage_permute((0, 2, 3, 1)).contiguous().stop_grad()
                    if state is not None and not val.is_finished:
                        state["_jt_nhwc_cat_copy"] = (val.id, val._saved_storage_version(), cached)
                sources[i] = cached
        out = _concat_nhwc_sources(sources, dname)
    return channels_last_view(out).stop_grad()
