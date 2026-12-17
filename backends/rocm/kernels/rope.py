"""Vectorized inference rotary embeddings for native ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor.backends.cuda.kernels.nn.rope_cuda import (
    _interleaved_offset, _interleaved_rope_contract, _interleaved_rope_storage,
    _partial_rotary_embedding_contract, _rotary_embedding_contract,
)

from .pointwise import _HEADER

_PACK = r'''
namespace jittor {
template<class T, int N> struct RopeVector { T lanes[N]; };

template<int N, class T>
__device__ __forceinline__ RopeVector<T, N> rope_read(const T* p) {
    RopeVector<T, N> a;
    if constexpr (N * sizeof(T) == 16) {
        const uint4 bits = *reinterpret_cast<const uint4*>(p);
        __builtin_memcpy(&a, &bits, 16);
    } else if constexpr (N * sizeof(T) == 32) {
        const uint4 lo = reinterpret_cast<const uint4*>(p)[0];
        const uint4 hi = reinterpret_cast<const uint4*>(p)[1];
        __builtin_memcpy(a.lanes, &lo, 16);
        __builtin_memcpy(a.lanes + N / 2, &hi, 16);
    } else {
        #pragma unroll
        for (int k = 0; k < N; ++k) a.lanes[k] = p[k];
    }
    return a;
}

template<int N, class T>
__device__ __forceinline__ void rope_write(T* p, const RopeVector<T, N>& a) {
    if constexpr (N * sizeof(T) == 16) {
        uint4 bits;
        __builtin_memcpy(&bits, &a, 16);
        *reinterpret_cast<uint4*>(p) = bits;
    } else {
        #pragma unroll
        for (int k = 0; k < N; ++k) p[k] = a.lanes[k];
    }
}

template<class T> __device__ __forceinline__ T rope_mul_add(T x, T c, T a, T s, bool neg) {
    const float p = __fmul_rn(float(x), float(c));
    const float q = __fmul_rn(neg ? -float(a) : float(a), float(s));
    // The split-half expression exposes both products at the public dtype.
    return T(__fadd_rn(float(T(p)), float(T(q))));
}
}
'''


def _alignment(count):
    return ' | '.join(f'reinterpret_cast<uintptr_t>(in{i}_p)' for i in range(count))


@lru_cache(maxsize=128)
def _concat_source(shape, prefix, layouts, factors):
    _, heads, length, width = shape
    half = width // 2
    (p_strides, p_off), (x_strides, x_off) = layouts
    vector_condition = ' && '.join(f'{s} % lanes == 0' for s in
                                   (half, p_off, x_off, *p_strides[:3], *x_strides[:3]))
    header = f'''
namespace jittor {{
using T = out0_type;
template<int N> __global__ static void hip_neox_rope_concat(
        const T* p, const T* x, const T* c, const T* s, T* y, int64_t n) {{
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N; i < n; i += stride * N) {{
        const int64_t row = i / {half}, j = i % {half};
        T* dst = y + row * {width} + j;
        const int64_t token = row % {length};
        const int64_t head = row / {length} % {heads}, batch = row / {length * heads};
        if (token < {prefix}) {{
            const T* src = p + {p_off}LL + batch * {p_strides[0]}LL
                + head * {p_strides[1]}LL + token * {p_strides[2]}LL + j;
            rope_write(dst, rope_read<N>(src));
            rope_write(dst + {half}, rope_read<N>(src + {half}));
            continue;
        }}
        const int64_t t = token - {prefix};
        const T* src = x + {x_off}LL + batch * {x_strides[0]}LL
            + head * {x_strides[1]}LL + t * {x_strides[2]}LL + j;
        const int64_t cs = (batch * {int(factors[0] > 1) * factors[1] * factors[2]}LL
            + head * {int(factors[1] > 1) * factors[2]}LL + t * {int(factors[2] > 1)}) * {width} + j;
        const auto lo = rope_read<N>(src), hi = rope_read<N>(src + {half});
        const auto c0 = rope_read<N>(c + cs), c1 = rope_read<N>(c + cs + {half});
        const auto s0 = rope_read<N>(s + cs), s1 = rope_read<N>(s + cs + {half});
        RopeVector<T, N> y0, y1;
        #pragma unroll
        for (int k = 0; k < N; ++k) {{
            y0.lanes[k] = rope_mul_add(lo.lanes[k], c0.lanes[k], hi.lanes[k], s0.lanes[k], true);
            y1.lanes[k] = rope_mul_add(hi.lanes[k], c1.lanes[k], lo.lanes[k], s1.lanes[k], false);
        }}
        rope_write(dst, y0);
        rope_write(dst + {half}, y1);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = 16 / sizeof(out0_type);
const int64_t n = out0->num / 2;
if (n) {{
    const uintptr_t ptrs = {_alignment(4)} | reinterpret_cast<uintptr_t>(out0_p);
    if ((ptrs & 15) == 0 && {vector_condition}) {{
        const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
        hip_neox_rope_concat<lanes><<<blocks, threads>>>(in0_p, in1_p, in2_p, in3_p, out0_p, n);
    }} else {{
        const auto blocks = std::min<int64_t>((n + threads - 1) / threads, 65535);
        hip_neox_rope_concat<1><<<blocks, threads>>>(in0_p, in1_p, in2_p, in3_p, out0_p, n);
    }}
    CHECK(hipGetLastError() == hipSuccess);
}}
'''
    return _HEADER + _PACK + header, launch


@lru_cache(maxsize=64)
def _neox_core_source(width, float32, seq_major, b, h, l):
    half = width // 2
    vec2 = int(not float32 and half % 8 == 0)
    vec4 = int(float32 and half % 4 == 0)
    half_vec2 = max(1, half // 8)
    half_vec4 = max(1, half // 4)
    # The source key includes the broadcast pattern, not the extents.
    # Preserve live dimensions for replay while eliminating unused coordinates.
    source = r"""
    __device__ __forceinline__ static void neox_rows(Index row, int H, int S,
            Index& input_row, Index& factor_row) {
        const Index bh = (%(seq_major)d || %(c0_gt1)d || %(c1_gt1)d) ? row / S : 0;
        const Index bi = (%(seq_major)d || %(c0_gt1)d) ? bh / H : 0;
        const Index hi = (%(seq_major)d || %(c1_gt1)d) ? bh %% H : 0;
        const Index si = (%(seq_major)d || %(c2_gt1)d) ? row %% S : 0;
        input_row = %(seq_major)d ? (bi * S + si) * H + hi : row;
        factor_row = ((%(c0_gt1)d ? bi : 0) * (%(c1_gt1)d ? H : 1)
            + (%(c1_gt1)d ? hi : 0)) * (%(c2_gt1)d ? S : 1) + (%(c2_gt1)d ? si : 0);
    }
    __device__ __forceinline__ static out0_type rocm_neox_elem(
            in0_type a, in1_type c, in0_type b, in2_type s, bool neg) {
#pragma clang fp contract(off)
        if constexpr (std::is_same<out0_type, float16>::value) {
            const out0_type bb = neg ? -out0_type(b) : out0_type(b);
            const out0_type pa = out0_type(a) * out0_type(c);
            const out0_type pb = bb * out0_type(s);
            return pa + pb;
        } else if constexpr (sizeof(out0_type) == 2) {
            const float af = static_cast<float>(a);
            const float bf = static_cast<float>(b);
            const out0_type pa = out0_type(af * static_cast<float>(c));
            const out0_type pb = out0_type((neg ? -bf : bf) * static_cast<float>(s));
            return out0_type(static_cast<float>(pa) + static_cast<float>(pb));
        } else {
            const float af = static_cast<float>(a);
            const float bf = static_cast<float>(b);
            return out0_type(af * static_cast<float>(c) + (neg ? -bf : bf) * static_cast<float>(s));
        }
    }
    __device__ __forceinline__ static uint32_t rocm_neox_pair(
            uint32_t a2, uint32_t c2, uint32_t b2, uint32_t s2, bool neg) {
        if constexpr (sizeof(out0_type) == 2) {
            uint16_t alo = a2 & 0xffffu, ahi = a2 >> 16;
            uint16_t clo = c2 & 0xffffu, chi = c2 >> 16;
            uint16_t blo = b2 & 0xffffu, bhi = b2 >> 16;
            uint16_t slo = s2 & 0xffffu, shi = s2 >> 16;
            in0_type al, ah, bl, bh;
            in1_type cl, ch;
            in2_type sl, sh;
            __builtin_memcpy(&al, &alo, 2); __builtin_memcpy(&ah, &ahi, 2);
            __builtin_memcpy(&cl, &clo, 2); __builtin_memcpy(&ch, &chi, 2);
            __builtin_memcpy(&bl, &blo, 2); __builtin_memcpy(&bh, &bhi, 2);
            __builtin_memcpy(&sl, &slo, 2); __builtin_memcpy(&sh, &shi, 2);
            out0_type yl = rocm_neox_elem(al, cl, bl, sl, neg);
            out0_type yh = rocm_neox_elem(ah, ch, bh, sh, neg);
            uint16_t ylo, yhi;
            __builtin_memcpy(&ylo, &yl, 2); __builtin_memcpy(&yhi, &yh, 2);
            return uint32_t(ylo) | (uint32_t(yhi) << 16);
        }
        return 0u;
    }
    __global__ __launch_bounds__(256) static void neox_rope_vec2(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ cos_p,
            const in2_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            int B, int H, int S, int c0, int c1, int c2) {
        if constexpr (sizeof(in0_type) == 2 && %(vec2)d) {
            constexpr int kHalfVec = %(half_vec2)d;
            constexpr int kFullVec = kHalfVec * 2;
            Index total_vecs = Index(B) * H * S * kHalfVec;
            Index stride = Index(blockDim.x) * gridDim.x;
            const uint4* x8 = reinterpret_cast<const uint4*>(x);
            const uint4* c8 = reinterpret_cast<const uint4*>(cos_p);
            const uint4* s8 = reinterpret_cast<const uint4*>(sin_p);
            uint4* y8 = reinterpret_cast<uint4*>(y);
            for (Index idx = Index(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total_vecs; idx += stride) {
                int v = int(idx %% kHalfVec);
                Index row = idx / kHalfVec, in_row, cs_row;
                neox_rows(row, H, S, in_row, cs_row);
                uint4 xr1 = x8[in_row * kFullVec + v];
                uint4 xr2 = x8[in_row * kFullVec + kHalfVec + v];
                uint4 cr1 = c8[cs_row * kFullVec + v];
                uint4 cr2 = c8[cs_row * kFullVec + kHalfVec + v];
                uint4 sr1 = s8[cs_row * kFullVec + v];
                uint4 sr2 = s8[cs_row * kFullVec + kHalfVec + v];
                uint4 yr1, yr2;
                yr1.x = rocm_neox_pair(xr1.x, cr1.x, xr2.x, sr1.x, true);
                yr1.y = rocm_neox_pair(xr1.y, cr1.y, xr2.y, sr1.y, true);
                yr1.z = rocm_neox_pair(xr1.z, cr1.z, xr2.z, sr1.z, true);
                yr1.w = rocm_neox_pair(xr1.w, cr1.w, xr2.w, sr1.w, true);
                yr2.x = rocm_neox_pair(xr2.x, cr2.x, xr1.x, sr2.x, false);
                yr2.y = rocm_neox_pair(xr2.y, cr2.y, xr1.y, sr2.y, false);
                yr2.z = rocm_neox_pair(xr2.z, cr2.z, xr1.z, sr2.z, false);
                yr2.w = rocm_neox_pair(xr2.w, cr2.w, xr1.w, sr2.w, false);
                y8[row * kFullVec + v] = yr1;
                y8[row * kFullVec + kHalfVec + v] = yr2;
            }
        }
        return;
    }
    __global__ __launch_bounds__(256) static void neox_rope_vec4(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ cos_p,
            const in2_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            int B, int H, int S, int c0, int c1, int c2) {
        if constexpr (sizeof(in0_type) == 4 && %(vec4)d) {
            constexpr int kHalfVec = %(half_vec4)d;
            constexpr int kFullVec = kHalfVec * 2;
            Index total_vecs = Index(B) * H * S * kHalfVec;
            Index stride = Index(blockDim.x) * gridDim.x;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const float4* c4 = reinterpret_cast<const float4*>(cos_p);
            const float4* s4 = reinterpret_cast<const float4*>(sin_p);
            float4* y4 = reinterpret_cast<float4*>(y);
            for (Index idx = Index(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total_vecs; idx += stride) {
                int v = (int)(idx %% kHalfVec);
                long long row = idx / kHalfVec;
                int si = (int)(row %% S);
                long long bh = row / S;
                int hi = (int)(bh %% H);
                int bi = (int)(bh / H);
                long long in_row = %(seq_major)d
                    ? (((long long)bi * S + si) * H + hi)
                    : row;
                long long cs_row = ((long long)(c0 > 1 ? bi : 0) * c1 + (c1 > 1 ? hi : 0)) * c2
                    + (c2 > 1 ? si : 0);
                float4 x1 = x4[in_row * kFullVec + v];
                float4 x2 = x4[in_row * kFullVec + kHalfVec + v];
                float4 c1v = c4[cs_row * kFullVec + v];
                float4 c2v = c4[cs_row * kFullVec + kHalfVec + v];
                float4 s1v = s4[cs_row * kFullVec + v];
                float4 s2v = s4[cs_row * kFullVec + kHalfVec + v];
                y4[row * kFullVec + v] = make_float4(
                    x1.x * c1v.x + (-x2.x) * s1v.x,
                    x1.y * c1v.y + (-x2.y) * s1v.y,
                    x1.z * c1v.z + (-x2.z) * s1v.z,
                    x1.w * c1v.w + (-x2.w) * s1v.w);
                y4[row * kFullVec + kHalfVec + v] = make_float4(
                    x2.x * c2v.x + x1.x * s2v.x,
                    x2.y * c2v.y + x1.y * s2v.y,
                    x2.z * c2v.z + x1.z * s2v.z,
                    x2.w * c2v.w + x1.w * s2v.w);
            }
        }
        return;
    }
    __global__ __launch_bounds__(256) static void neox_rope_scalar(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ cos_p,
            const in2_type* __restrict__ sin_p,
            out0_type* __restrict__ y,
            int B, int H, int S, int c0, int c1, int c2) {
        constexpr int kHalf = %(half)d;
        constexpr int kD = %(d)d;
        Index total = Index(B) * H * S * kHalf;
        Index stride = Index(blockDim.x) * gridDim.x;
        for (Index idx = Index(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += stride) {
            int j = int(idx %% kHalf);
            Index row = idx / kHalf, in_row, cs_row;
            neox_rows(row, H, S, in_row, cs_row);
            in0_type a1 = x[in_row * kD + j];
            in0_type a2 = x[in_row * kD + kHalf + j];
            y[row * kD + j] = rocm_neox_elem(a1, cos_p[cs_row * kD + j], a2, sin_p[cs_row * kD + j], true);
            y[row * kD + kHalf + j] = rocm_neox_elem(a2, cos_p[cs_row * kD + kHalf + j], a1, sin_p[cs_row * kD + kHalf + j], false);
        }
        return;
    }
    __global__ __launch_bounds__(256) static void neox_rope_rows(
            const in0_type* __restrict__ x, const in1_type* __restrict__ c,
            const in2_type* __restrict__ s, out0_type* __restrict__ y, int H, int S) {
        const unsigned row = blockIdx.x, j = threadIdx.x;
        unsigned in_row, cs_row;
        neox_rows_i32(row, H, S, in_row, cs_row);
        if (j < %(half)d) {
            const int a = in_row * %(d)d + j, f = cs_row * %(d)d + j;
            const int o = row * %(d)d + j;
            const auto lo = x[a], high = x[a + %(half)d];
            y[o] = rocm_neox_elem(lo, c[f], high, s[f], true);
            y[o + %(half)d] = rocm_neox_elem(high, c[f + %(half)d], lo, s[f + %(half)d], false);
        }
        return;
    }
    int B = (int)out0->shape[0];
    int H = (int)out0->shape[1];
    int S = (int)out0->shape[2];
    int c0 = %(c0_gt1)d ? B : 1;
    int c1 = %(c1_gt1)d ? H : 1;
    int c2 = %(c2_gt1)d ? S : 1;
    uintptr_t align = (uintptr_t)in0_p | (uintptr_t)in1_p | (uintptr_t)in2_p | (uintptr_t)out0_p;
    const long long rows = (long long)B * H * S;
    const bool narrow_index = out0->num <= 2147483647LL;
    if (sizeof(in0_type) == 2 && !std::is_same<in0_type, float16>::value &&
        rows > 0 && rows <= 256 && %(half)d <= 256) {
        constexpr int threads = %(half)d <= 64 ? 64 : %(half)d <= 128 ? 128 : 256;
        neox_rope_rows<<<rows, threads>>>(in0_p, in1_p, in2_p, out0_p, H, S);
    } else if (sizeof(in0_type) == 2 && %(vec2)d && (align & 15) == 0) {
        long long tv = (long long)B * H * S * %(half_vec2)d;
        int blocks = (int)std::min((tv + 255) / 256, 4096LL);
        if (tv > 0) {
            if (narrow_index && rows >= 4096) neox_rope_vec2_i32<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, B, H, S, c0, c1, c2);
            else neox_rope_vec2<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, B, H, S, c0, c1, c2);
        }
    } else if (sizeof(in0_type) == 4 && %(vec4)d && (align & 15) == 0) {
        long long tv = (long long)B * H * S * %(half_vec4)d;
        int blocks = (int)std::min((tv + 255) / 256, 4096LL);
        if (tv > 0) neox_rope_vec4<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, B, H, S, c0, c1, c2);
    } else {
        long long total = (long long)B * H * S * %(half)d;
        int blocks = (int)std::min((total + 255) / 256, 4096LL);
        if (total > 0) neox_rope_scalar<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, B, H, S, c0, c1, c2);
    }
    CHECK(hipGetLastError() == hipSuccess);
    """ % dict(
        d=width, half=half, vec2=vec2, vec4=vec4,
        half_vec2=half_vec2, half_vec4=half_vec4,
        seq_major=int(seq_major), c0_gt1=int(b), c1_gt1=int(h), c2_gt1=int(l),
    )
    # CodeOp separates device functions from launch statements; emit concrete
    # functions instead of templates in its mixed source string.
    start = source.index('    __device__ __forceinline__ static void neox_rows')
    end = source.index('    __device__ __forceinline__ static out0_type', start)
    rows32 = source[start:end].replace('Index', 'unsigned').replace('neox_rows', 'neox_rows_i32')
    start = source.index('    __global__ __launch_bounds__(256) static void neox_rope_vec2(')
    end = source.index('    __global__ __launch_bounds__(256) static void neox_rope_vec4(', start)
    vec32 = (source[start:end].replace('Index', 'unsigned')
             .replace('neox_rows(', 'neox_rows_i32(').replace('neox_rope_vec2(', 'neox_rope_vec2_i32('))
    source = source[:end] + vec32 + source[end:]
    return rows32 + source.replace('Index(', '(long long)(').replace('Index', 'long long')


def neox(x, cos, sin):
    from jittor._runtime.amp_context import torch_autocast_active
    if jt.flags.amp_reg and not torch_autocast_active():
        return None
    out = jt.core._neox_rope(x, cos, sin, _neox_core_source)
    if out is not None and jt.flags.keep_graph == 2:
        _, c, s = out._inputs()
        operands = x, c, s
        out._jt_pending_neox_rope = out.var_ptr, operands, tuple(
            t._saved_storage_version() for t in operands)
    return out


def bind_eager(tensor_type):
    # Bind the published lazy callable, not a currently selected override.
    from . import _neox, _concat, _supports_concat, concatenation
    from jittor._runtime import dispatch
    from jittor.ops import concatenation as primitive
    checks = tuple((vars(module), name, getattr(module, name))
                   for module, names in (
                       (dispatch, ('try_dispatch', 'select_kernel', 'dispatch_context', '_NATIVE_SELECT')),
                       (jt, ('code',)),
                   ) for name in names)
    checks += tuple((globals(), name, globals()[name]) for name in ('neox', '_neox_core_source'))
    import inspect
    cat_slots = tuple((name, inspect.getattr_static(tensor_type, name, None)) for name in (
        'dtype', 'shape', 'ndim', 'numel', '_storage_is_contiguous', 'placement_backend',
        'device_id', '_jittor_torch_force_cpu', '_has_view_provenance', '_autograd_version',
        '_storage_offset', '_storage_strides', 'setitem', 'stop_grad', '__getattribute__', '__torch_function__'))
    cat_checks = tuple((vars(module), name, getattr(module, name))
                       for module, names in (
                           (concatenation, ('concat', 'supported', '_geometry', '_source', '_copy',
                                            '_MAX_INPUTS', '_MAX_NUMEL', 'DTYPES', '_channel_join',
                                            '_CL_MIN_ELEMENTS', '_MEAN_MIN_ELEMENTS', '_dense_channels_last')),
                           (primitive, ('select_kernel', '_detect_rotate_half_source')),
                       ) for name in names)
    jt.core._bind_eager_neox_rope(_neox, None, (_neox_core_source, checks, cat_checks,
                                             _concat, _supports_concat, cat_slots))


def neox_concat(prefix, rotated):
    from jittor._runtime.amp_context import torch_autocast_active
    tag = getattr(rotated, '_jt_pending_neox_rope', None)
    if tag is None or rotated.is_finished or rotated.var_ptr != tag[0] or (jt.flags.amp_reg and not torch_autocast_active()):
        return None
    _, operands, versions = tag
    x, c, s = operands
    if (prefix.ndim != 4 or prefix.dtype != x.dtype or prefix.shape[:2] != x.shape[:2]
            or prefix.shape[-1] != x.shape[-1] or not prefix.numel()
            or _output_requires_grad(prefix, *operands)
            or tuple(t._saved_storage_version() for t in operands) != versions):
        return None
    views = [_interleaved_rope_storage(t) for t in (prefix, x)]
    if any(v is None for v in views):
        return None
    bases, strides, offsets = zip(*views)
    layouts = tuple((stride or tuple(t._storage_strides()), off)
                    for t, stride, off in zip((prefix, x), strides, offsets))
    factors = (1,) * (4 - c.ndim) + tuple(c.shape)
    shape = (*x.shape[:2], prefix.shape[2] + x.shape[2], x.shape[3])
    header, launch = _concat_source(shape, prefix.shape[2], layouts, factors)
    return _stop_grad_outputs(jt.code(shape, x.dtype, [*bases, c, s], backend='rocm',
                                      cuda_header=header, cuda_src=launch))


@lru_cache(maxsize=128)
def _interleaved_source(shape, strides, offset, freq_strides, pairs, lanes):
    width = shape[-1]
    x_pos = _interleaved_offset(shape, strides, offset) if strides else 'i'
    ci, si = (_interleaved_offset(shape, fs) for fs in freq_strides)
    # Factors of mixed dtype still have aligned 16-byte pieces. FP32 factors
    # paired with eight BF16 values are read as two independent packs.
    condition = all(s % lanes == 0 for s in (width, offset, *strides[:-1]))
    compute = (r'''
            const float c0 = float(c.lanes[k]), s1 = float(s.lanes[k + 1]);
            const float ac = float(in1_type(__fmul_rn(a, c0)));
            const float bs = float(in1_type(__fmul_rn(b, s1)));
            const float as = float(in1_type(__fmul_rn(a, s1)));
            const float bc = float(in1_type(__fmul_rn(b, c0)));
            o.lanes[k] = T(__fsub_rn(ac, bs));
            o.lanes[k + 1] = T(__fadd_rn(as, bc));
        ''' if pairs else r'''
            o.lanes[k] = T(__fadd_rn(__fmul_rn(a, float(c.lanes[k])), __fmul_rn(-b, float(s.lanes[k]))));
            o.lanes[k + 1] = T(__fadd_rn(__fmul_rn(b, float(c.lanes[k + 1])), __fmul_rn(a, float(s.lanes[k + 1]))));
        ''')
    header = f'''
namespace jittor {{
using T = in0_type;
template<int N> __global__ static void hip_interleaved_rope(
        const T* x, const in1_type* cos, const in2_type* sin, T* y, int64_t n) {{
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N; i < n; i += stride * N) {{
        const int64_t row = i / {width}, col = i % {width};
        const auto a0 = rope_read<N>(x + ({x_pos}));
        const auto c = rope_read<N>(cos + ({ci})), s = rope_read<N>(sin + ({si}));
        RopeVector<T, N> o;
        #pragma unroll
        for (int k = 0; k < N; k += 2) {{
            const float a = float(a0.lanes[k]), b = float(a0.lanes[k + 1]);
            {compute}
        }}
        rope_write(y + i, o);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = {lanes};
const int64_t n = out0->num;
const uintptr_t ptrs = {_alignment(3)} | reinterpret_cast<uintptr_t>(out0_p);
if ({int(condition)} && (ptrs & 15) == 0) {{
    const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
    hip_interleaved_rope<lanes><<<blocks, threads>>>(in0_p, in1_p, in2_p, out0_p, n);
}} else {{
    const auto blocks = std::min<int64_t>((n / 2 + threads - 1) / threads, 65535);
    hip_interleaved_rope<2><<<blocks, threads>>>(in0_p, in1_p, in2_p, out0_p, n);
}}
CHECK(hipGetLastError() == hipSuccess);
'''
    return _HEADER + _PACK + header, launch


def interleaved(x, cos, sin, *, pair_coefficients=False):
    contract = _interleaved_rope_contract(x, cos, sin, pair_coefficients)
    if contract is None:
        return None
    (base, strides, offset), freq_strides = contract
    lanes = 4 if dtype_name(x.dtype) == 'float32' else 8
    header, launch = _interleaved_source(tuple(x.shape), strides, offset, freq_strides,
                                          pair_coefficients, lanes)
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [base, cos, sin], backend='rocm',
                                      cuda_header=header, cuda_src=launch))


@lru_cache(maxsize=128)
def _indexed_source(width, span, length, prefix, table_width, cache_rows=0, q_pitch=0, k_pitch=0):
    indexed = cache_rows != 0
    half = span // 2
    pairs = 'in1_p, in2_p, in3_p' if indexed else 'in0_p, in1_p, in2_p, in3_p'
    more_args = ', const in0_type* positions, IndexFault* fault' if indexed else ''
    extra = ', in0_p, device_index_fault()' if indexed else ''
    inputs = ('const T* q, const T* k, const T* cache' if indexed
              else 'const T* q, const T* k, const T* cos, const T* sin')
    index = f'''
        const int64_t token = i / (key ? {k_pitch} : {q_pitch});
        const int64_t row = bounded_index(int64_t(positions[token]), {cache_rows}, 0, fault);
        const int64_t cs = row * {table_width} + dim % {half};
        const auto c = rope_read<N>(cache + cs), s = rope_read<N>(cache + cs + {half});
    ''' if indexed else f'''
        const int64_t token = (i / {width}) % {length};
        if (token < {prefix}) {{ rope_write(out + i, a); continue; }}
        const int64_t cs = (token - {prefix}) * {table_width} + dim;
        const auto c = rope_read<N>(cos + cs), s = rope_read<N>(sin + cs);
    '''
    op = ('sizeof(T) == 4 ? '
          '(dim < span_half ? fmaf(float(a.lanes[j]), float(c.lanes[j]), '
          '-float(b.lanes[j]) * float(s.lanes[j])) : '
          'fmaf(float(b.lanes[j]), float(s.lanes[j]), float(a.lanes[j]) * float(c.lanes[j]))) : '
          'float(rope_mul_add(a.lanes[j], c.lanes[j], b.lanes[j], s.lanes[j], dim < span_half))'
          if indexed else 'float(rope_mul_add(a.lanes[j], c.lanes[j], b.lanes[j], s.lanes[j], dim < span_half))')
    kernel = 'hip_indexed_rotary_embedding' if indexed else 'hip_partial_rotary_embedding'
    header = f'''
namespace jittor {{
using T = out0_type;
template<int N> __global__ static void {kernel}({inputs}, T* q_out, T* k_out,
        int64_t q_count, int64_t count{more_args}) {{
    constexpr int span_half = {half};
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N;
         idx < count; idx += stride * N) {{
        const bool key = idx >= q_count;
        const int64_t i = key ? idx - q_count : idx;
        const T* x = key ? k : q;
        T* out = key ? k_out : q_out;
        const auto a = rope_read<N>(x + i);
        const int dim = i % {width};
        if (dim >= {span}) {{ rope_write(out + i, a); continue; }}
        {index}
        const auto b = rope_read<N>(x + i + (dim < span_half ? span_half : -span_half));
        RopeVector<T, N> value;
        #pragma unroll
        for (int j = 0; j < N; ++j) value.lanes[j] = T({op});
        rope_write(out + i, value);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = 16 / sizeof(out0_type);
const int64_t q_count = out0->num, count = q_count + out1->num;
if (count) {{
    const uintptr_t ptrs = {_alignment(4)} | reinterpret_cast<uintptr_t>(out0_p)
        | reinterpret_cast<uintptr_t>(out1_p);
    if ((ptrs & 15) == 0 && {width} % lanes == 0 && {half} % lanes == 0 && {table_width} % lanes == 0) {{
        int blocks = std::min<int64_t>((count / lanes + threads - 1) / threads, 65535);
        {kernel}<lanes><<<blocks, threads>>>({pairs}, out0_p, out1_p, q_count, count{extra});
    }} else {{
        int blocks = std::min<int64_t>((count + threads - 1) / threads, 65535);
        {kernel}<1><<<blocks, threads>>>({pairs}, out0_p, out1_p, q_count, count{extra});
    }}
    CHECK(hipGetLastError() == hipSuccess);
}}
'''
    bounds = '#include <ops/composite/index_bounds.h>\n' if indexed else ''
    return _HEADER + bounds + _PACK + header, launch


def rotary(positions, q, k, cache, *, head_size, rotary_dim, is_neox_style):
    from jittor._runtime.amp_context import torch_autocast_active
    info = _rotary_embedding_contract(positions, q, k, cache, head_size=head_size,
                                     rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    inputs = [positions, q, k, cache]
    if info is None or (jt.flags.amp_reg and not torch_autocast_active()) or not all(t._storage_is_contiguous() for t in inputs):
        return None
    q_shape, k_shape, cache_shape, width, span = info
    if not q_shape[1] or not k_shape[1]:
        return None
    header, launch = _indexed_source(width, span, 0, 0, cache_shape[1], cache_shape[0],
                                     q_shape[1], k_shape[1])
    return tuple(_stop_grad_outputs(jt.code([q.shape, k.shape], [q.dtype, k.dtype], inputs,
                                           cuda_header=header, cuda_src=launch, backend='rocm')))


def partial(q, k, cos, sin, *, prefix_tokens, rotary_dim=None):
    from jittor._runtime.amp_context import torch_autocast_active
    info = _partial_rotary_embedding_contract(q, k, cos, sin, prefix_tokens=prefix_tokens,
                                              rotary_dim=rotary_dim)
    inputs = [q, k, cos, sin]
    if (info is None or not q.numel() or (jt.flags.amp_reg and not torch_autocast_active())
            or not all(t._storage_is_contiguous() for t in inputs)):
        return None
    width, length, prefix, span, table_width = info
    header, launch = _indexed_source(width, span, length, prefix, table_width)
    return tuple(_stop_grad_outputs(jt.code([q.shape, k.shape], [q.dtype, k.dtype], inputs,
                                           cuda_header=header, cuda_src=launch, backend='rocm')))
