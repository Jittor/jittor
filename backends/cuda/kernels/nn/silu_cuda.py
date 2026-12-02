"""Single-rounding vectorized CUDA SiLU forward for gradient-free dense inputs."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import optional_kernel


def _supports_silu_no_grad(x, inplace=False):
    if jt.flags.amp_reg or int(x.numel()) <= 0 or not x._storage_is_contiguous():
        return False
    fast_silu = getattr(jt.core.ops, "fast_silu", None)
    if fast_silu is not None and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False):
        return True
    return not _output_requires_grad(x)


_SILU_CUDA_SRC = r'''
__device__ __forceinline__ float jt_silu_scalar(float v) {
    return v / (1.0f + expf(-v));
}
__global__ static void jt_silu_vec16(const in0_type* __restrict__ x,
                                     out0_type* __restrict__ y, long long n) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long nvec = n / VEC;
    long long stride = (long long)gridDim.x * blockDim.x;
    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
    uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvec; idx += stride) {
        uint4 in_raw = xv[idx];
        uint4 out_raw;
        const in0_type* in_e = reinterpret_cast<const in0_type*>(&in_raw);
        out0_type* out_e = reinterpret_cast<out0_type*>(&out_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            out_e[k] = static_cast<out0_type>(jt_silu_scalar(static_cast<float>(in_e[k])));
        }
        yv[idx] = out_raw;
    }
    long long tail = nvec * VEC;
    for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        y[i] = static_cast<out0_type>(jt_silu_scalar(static_cast<float>(x[i])));
    }
}
__global__ static void jt_silu_forward(const in0_type* __restrict__ x,
                                       out0_type* __restrict__ y, long long n) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        y[i] = static_cast<out0_type>(jt_silu_scalar(static_cast<float>(x[i])));
    }
}
long long n = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {
    int blocks = (int)std::min(((n / VEC) + 255) / 256, 65535LL);
    jt_silu_vec16<<<blocks, 256>>>(in0_p, out0_p, n);
} else {
    int blocks = (int)std::min((n + 255) / 256, 65535LL);
    jt_silu_forward<<<blocks, 256>>>(in0_p, out0_p, n);
}
'''


@optional_kernel("nn.silu", "cuda", dtypes={"float32", "float16", "bfloat16"},
                 supports=_supports_silu_no_grad)
def _silu_no_grad_cuda(x, inplace=False):
    fast_silu = getattr(jt.core.ops, "fast_silu", None)
    if fast_silu is not None and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False):
        out = fast_silu(x)
    else:
        out = jt.code(x.shape, x.dtype, [x], cuda_src=_SILU_CUDA_SRC).stop_grad()
    if jt.flags.no_grad and not jt.flags.amp_reg and x.placement_backend == 1 and not out.is_finished:
        out._jt_silu_operand = (x, x.var_ptr, x._saved_storage_version(), out.var_ptr, out._saved_storage_version())
    return out


_SWIGLU_FWD_CUDA_SRC = r'''
__device__ __forceinline__ float jt_swiglu_exp(float x) {
    if (sizeof(in0_type) == 2) return __expf(x);
    return expf(x);
}
__device__ __forceinline__ float jt_swiglu_rcp(float x) {
    if (sizeof(in0_type) == 2) return __fdividef(1.0f, x);
    return 1.0f / x;
}
__global__ __launch_bounds__(256) static void jt_swiglu_fwd_vec16(
        const in0_type* __restrict__ gate,
        const in1_type* __restrict__ up,
        out0_type* __restrict__ out,
        long long nvec) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    const uint4* __restrict__ gv = reinterpret_cast<const uint4*>(gate);
    const uint4* __restrict__ uv = reinterpret_cast<const uint4*>(up);
    uint4* __restrict__ ov = reinterpret_cast<uint4*>(out);
    for (; idx < nvec; idx += stride) {
        uint4 g_raw = gv[idx];
        uint4 u_raw = uv[idx];
        uint4 o_raw;
        const in0_type* ge = reinterpret_cast<const in0_type*>(&g_raw);
        const in1_type* ue = reinterpret_cast<const in1_type*>(&u_raw);
        out0_type* oe = reinterpret_cast<out0_type*>(&o_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            float g = static_cast<float>(ge[k]);
            float u = static_cast<float>(ue[k]);
            float sig = jt_swiglu_rcp(1.0f + jt_swiglu_exp(-g));
            float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
            oe[k] = out0_type(s * u);
        }
        ov[idx] = o_raw;
    }
}
__global__ __launch_bounds__(256) static void jt_swiglu_fwd_scalar(
        const in0_type* __restrict__ gate,
        const in1_type* __restrict__ up,
        out0_type* __restrict__ out,
        long long start,
        long long n) {
    long long idx = start + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float g = static_cast<float>(gate[idx]);
        float u = static_cast<float>(up[idx]);
        float sig = jt_swiglu_rcp(1.0f + jt_swiglu_exp(-g));
        float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
        out[idx] = out0_type(s * u);
    }
}
long long n = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15u) == 0)) {
    long long nvec = n / VEC;
    int blocks = (int)std::min((nvec + 255LL) / 256LL, 65535LL);
    jt_swiglu_fwd_vec16<<<blocks, 256>>>(in0_p, in1_p, out0_p, nvec);
    long long tail = nvec * VEC;
    if (tail < n) {
        jt_swiglu_fwd_scalar<<<1, 256>>>(in0_p, in1_p, out0_p, tail, n);
    }
} else if (n > 0) {
    int blocks = (int)std::min((n + 255LL) / 256LL, 65535LL);
    jt_swiglu_fwd_scalar<<<blocks, 256>>>(in0_p, in1_p, out0_p, 0, n);
}
CHECK(0 == cudaGetLastError());
'''

_SWIGLU_BWD_CUDA_SRC = r'''
__device__ __forceinline__ float jt_swiglu_bwd_exp(float x) {
    if (sizeof(in0_type) == 2) return __expf(x);
    return expf(x);
}
__device__ __forceinline__ float jt_swiglu_bwd_rcp(float x) {
    if (sizeof(in0_type) == 2) return __fdividef(1.0f, x);
    return 1.0f / x;
}
__global__ __launch_bounds__(256) static void jt_swiglu_bwd_vec16(
        const in0_type* __restrict__ dy_ptr,
        const in1_type* __restrict__ gate,
        const in2_type* __restrict__ up,
        out0_type* __restrict__ dgate,
        out1_type* __restrict__ dup,
        long long nvec) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    const uint4* __restrict__ dyv = reinterpret_cast<const uint4*>(dy_ptr);
    const uint4* __restrict__ gv = reinterpret_cast<const uint4*>(gate);
    const uint4* __restrict__ uv = reinterpret_cast<const uint4*>(up);
    uint4* __restrict__ dgv = reinterpret_cast<uint4*>(dgate);
    uint4* __restrict__ duv = reinterpret_cast<uint4*>(dup);
    for (; idx < nvec; idx += stride) {
        uint4 dy_raw = dyv[idx];
        const unsigned dy_bits = dy_raw.x | dy_raw.y | dy_raw.z | dy_raw.w;
        const unsigned dy_mag = (sizeof(in0_type) == 2) ? (dy_bits & 0x7fff7fffu) : (dy_bits & 0x7fffffffu);
        if (dy_mag == 0u) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dgv[idx] = z;
            duv[idx] = z;
            continue;
        }
        uint4 g_raw = gv[idx];
        uint4 u_raw = uv[idx];
        uint4 dg_raw, du_raw;
        const in0_type* dye = reinterpret_cast<const in0_type*>(&dy_raw);
        const in1_type* ge = reinterpret_cast<const in1_type*>(&g_raw);
        const in2_type* ue = reinterpret_cast<const in2_type*>(&u_raw);
        out0_type* dge = reinterpret_cast<out0_type*>(&dg_raw);
        out1_type* due = reinterpret_cast<out1_type*>(&du_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            float dy = static_cast<float>(dye[k]);
            float g = static_cast<float>(ge[k]);
            float u = static_cast<float>(ue[k]);
            float sig = jt_swiglu_bwd_rcp(1.0f + jt_swiglu_bwd_exp(-g));
            float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
            float dsilu = (g < -88.0f) ? 0.0f : (sig * (1.0f + g * (1.0f - sig)));
            float ds = static_cast<float>(out0_type(dy * u));
            dge[k] = out0_type(ds * dsilu);
            due[k] = out1_type(dy * s);
        }
        dgv[idx] = dg_raw;
        duv[idx] = du_raw;
    }
}
__global__ __launch_bounds__(256) static void jt_swiglu_bwd_scalar(
        const in0_type* __restrict__ dy_ptr,
        const in1_type* __restrict__ gate,
        const in2_type* __restrict__ up,
        out0_type* __restrict__ dgate,
        out1_type* __restrict__ dup,
        long long start,
        long long n) {
    long long idx = start + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float dy = static_cast<float>(dy_ptr[idx]);
        float g = static_cast<float>(gate[idx]);
        float u = static_cast<float>(up[idx]);
        float sig = jt_swiglu_bwd_rcp(1.0f + jt_swiglu_bwd_exp(-g));
        float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
        float dsilu = (g < -88.0f) ? 0.0f : (sig * (1.0f + g * (1.0f - sig)));
        float ds = static_cast<float>(out0_type(dy * u));
        dgate[idx] = out0_type(ds * dsilu);
        dup[idx] = out1_type(dy * s);
    }
}
long long n = in1->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)in2_p | (size_t)out0_p | (size_t)out1_p) & 15u) == 0)) {
    long long nvec = n / VEC;
    int blocks = (int)std::min((nvec + 255LL) / 256LL, 65535LL);
    jt_swiglu_bwd_vec16<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, out1_p, nvec);
    long long tail = nvec * VEC;
    if (tail < n) {
        jt_swiglu_bwd_scalar<<<1, 256>>>(in0_p, in1_p, in2_p, out0_p, out1_p, tail, n);
    }
} else if (n > 0) {
    int blocks = (int)std::min((n + 255LL) / 256LL, 65535LL);
    jt_swiglu_bwd_scalar<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, out1_p, 0, n);
}
CHECK(0 == cudaGetLastError());
'''


def _swiglu_forward_cuda(gate, up):
    return jt.code(gate.shape, gate.dtype, [gate, up], cuda_src=_SWIGLU_FWD_CUDA_SRC)


def _swiglu_backward_cuda(grad_out, gate, up):
    if grad_out.dtype != gate.dtype:
        grad_out = grad_out.cast(gate.dtype)
    if not grad_out._storage_is_contiguous():
        grad_out = grad_out.contiguous()
    return jt.code(
        [gate.shape, up.shape],
        [gate.dtype, up.dtype],
        [grad_out, gate, up],
        cuda_src=_SWIGLU_BWD_CUDA_SRC,
    )


_SWIGLU_FWD_INTERLEAVED_SRC = r'''
__device__ __forceinline__ float jt_swiglu_i_exp(float x) {
    if (sizeof(in0_type) == 2) return __expf(x);
    return expf(x);
}
__device__ __forceinline__ float jt_swiglu_i_rcp(float x) {
    if (sizeof(in0_type) == 2) return __fdividef(1.0f, x);
    return 1.0f / x;
}
__global__ __launch_bounds__(256) static void jt_swiglu_fwd_interleaved_vec16(
        const in0_type* __restrict__ gu,
        out0_type* __restrict__ out,
        long long rows,
        int inter_vec) {
    constexpr int VEC = 16 / sizeof(in0_type);
    const long long total_vec = rows * (long long)inter_vec;
    const long long stride_vec = 2LL * inter_vec;
    const uint4* __restrict__ guv = reinterpret_cast<const uint4*>(gu);
    uint4* __restrict__ ov = reinterpret_cast<uint4*>(out);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec; idx += (long long)gridDim.x * blockDim.x) {
        const long long r = idx / inter_vec;
        const int c = (int)(idx - r * inter_vec);
        const long long base = r * stride_vec + c;
        uint4 g_raw = guv[base];
        uint4 u_raw = guv[base + inter_vec];
        uint4 o_raw;
        const in0_type* ge = reinterpret_cast<const in0_type*>(&g_raw);
        const in0_type* ue = reinterpret_cast<const in0_type*>(&u_raw);
        out0_type* oe = reinterpret_cast<out0_type*>(&o_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            float g = static_cast<float>(ge[k]);
            float u = static_cast<float>(ue[k]);
            float sig = jt_swiglu_i_rcp(1.0f + jt_swiglu_i_exp(-g));
            float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
            oe[k] = out0_type(s * u);
        }
        ov[idx] = o_raw;
    }
}
const long long rows = %(rows)dLL;
const int inter = %(inter)d;
constexpr int VEC = 16 / sizeof(in0_type);
const int inter_vec = inter / VEC;
const long long total_vec = rows * (long long)inter_vec;
if (total_vec > 0) {
    int blocks = (int)std::min((total_vec + 255LL) / 256LL, 65535LL);
    jt_swiglu_fwd_interleaved_vec16<<<blocks, 256>>>(in0_p, out0_p, rows, inter_vec);
}
CHECK(0 == cudaGetLastError());
'''

_SWIGLU_BWD_INTERLEAVED_SRC = r'''
__device__ __forceinline__ float jt_swiglu_bi_exp(float x) {
    if (sizeof(in0_type) == 2) return __expf(x);
    return expf(x);
}
__device__ __forceinline__ float jt_swiglu_bi_rcp(float x) {
    if (sizeof(in0_type) == 2) return __fdividef(1.0f, x);
    return 1.0f / x;
}
__global__ __launch_bounds__(256) static void jt_swiglu_bwd_interleaved_vec16(
        const in0_type* __restrict__ dy_ptr,
        const in1_type* __restrict__ gu,
        out0_type* __restrict__ dgu,
        long long rows,
        int inter_vec) {
    constexpr int VEC = 16 / sizeof(in0_type);
    const long long total_vec = rows * (long long)inter_vec;
    const long long stride_vec = 2LL * inter_vec;
    const uint4* __restrict__ dyv = reinterpret_cast<const uint4*>(dy_ptr);
    const uint4* __restrict__ guv = reinterpret_cast<const uint4*>(gu);
    uint4* __restrict__ dguv = reinterpret_cast<uint4*>(dgu);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec; idx += (long long)gridDim.x * blockDim.x) {
        const long long r = idx / inter_vec;
        const int c = (int)(idx - r * inter_vec);
        const long long base = r * stride_vec + c;
        uint4 dy_raw = dyv[idx];
        const unsigned dy_bits = dy_raw.x | dy_raw.y | dy_raw.z | dy_raw.w;
        const unsigned dy_mag = (sizeof(in0_type) == 2) ? (dy_bits & 0x7fff7fffu) : (dy_bits & 0x7fffffffu);
        if (dy_mag == 0u) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dguv[base] = z;
            dguv[base + inter_vec] = z;
            continue;
        }
        uint4 g_raw = guv[base];
        uint4 u_raw = guv[base + inter_vec];
        uint4 dg_raw, du_raw;
        const in0_type* dye = reinterpret_cast<const in0_type*>(&dy_raw);
        const in1_type* ge = reinterpret_cast<const in1_type*>(&g_raw);
        const in1_type* ue = reinterpret_cast<const in1_type*>(&u_raw);
        out0_type* dge = reinterpret_cast<out0_type*>(&dg_raw);
        out0_type* due = reinterpret_cast<out0_type*>(&du_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            float dy = static_cast<float>(dye[k]);
            float g = static_cast<float>(ge[k]);
            float u = static_cast<float>(ue[k]);
            float sig = jt_swiglu_bi_rcp(1.0f + jt_swiglu_bi_exp(-g));
            float s = (g < -88.0f) ? 0.0f : static_cast<float>(out0_type(g * sig));
            float dsilu = (g < -88.0f) ? 0.0f : (sig * (1.0f + g * (1.0f - sig)));
            float ds = static_cast<float>(out0_type(dy * u));
            dge[k] = out0_type(ds * dsilu);
            due[k] = out0_type(dy * s);
        }
        dguv[base] = dg_raw;
        dguv[base + inter_vec] = du_raw;
    }
}
const long long rows = %(rows)dLL;
const int inter = %(inter)d;
constexpr int VEC = 16 / sizeof(in0_type);
const int inter_vec = inter / VEC;
const long long total_vec = rows * (long long)inter_vec;
if (total_vec > 0) {
    int blocks = (int)std::min((total_vec + 255LL) / 256LL, 65535LL);
    jt_swiglu_bwd_interleaved_vec16<<<blocks, 256>>>(in0_p, in1_p, out0_p, rows, inter_vec);
}
CHECK(0 == cudaGetLastError());
'''


def _swiglu_fwd_interleaved_cuda(gu, out_shape, rows, inter):
    return jt.code(
        out_shape, gu.dtype, [gu],
        cuda_src=_SWIGLU_FWD_INTERLEAVED_SRC % {"rows": int(rows), "inter": int(inter)},
    )


def _swiglu_bwd_interleaved_cuda(grad_out, gu, rows, inter):
    return jt.code(
        [int(rows), 2 * int(inter)], gu.dtype, [grad_out, gu],
        cuda_src=_SWIGLU_BWD_INTERLEAVED_SRC % {"rows": int(rows), "inter": int(inter)},
    )


def _supports_swiglu_training(gate, value):
    return (
        isinstance(gate, jt.Var)
        and isinstance(value, jt.Var)
        and not jt.flags.amp_reg
        and _output_requires_grad(gate, value)
        and gate.dtype == value.dtype
        and dtype_name(gate.dtype) in ("float16", "bfloat16", "float32")
        and tuple(gate.shape) == tuple(value.shape)
        and int(gate.numel()) > 0
        and gate._storage_is_contiguous()
        and value._storage_is_contiguous()
        and int(gate.placement_backend) == 1
        and int(value.placement_backend) == 1
        and (gate.device_id < 0 or value.device_id < 0 or gate.device_id == value.device_id)
    )


_BATCHED_SWIGLU_CACHE = {}
_BATCHED_SWIGLU_CACHE_MAX = 8


@optional_kernel("nn.silu_and_mul.split", "cuda", priority=10,
                 supports=_supports_swiglu_training)
def _swiglu_training_cuda(gate, value):
    from jittor.nn.functional.activation import (
        _SwiGLUTrainingFunction,
        lt_swiglu_gate_up_train_cuda,
    )

    g_tag = getattr(gate, "_jt_batched_slice", None)
    u_tag = getattr(value, "_jt_batched_slice", None)
    if (g_tag is not None and u_tag is not None
            and g_tag[1] == u_tag[1] and g_tag[2] == u_tag[2]):
        G, idx, E, g_ver = g_tag
        U, _, _, u_ver = u_tag
        if (G._saved_storage_version() == g_ver
                and U._saved_storage_version() == u_ver
                and G._storage_is_contiguous() and U._storage_is_contiguous()
                and tuple(G.shape) == tuple(U.shape) and G.dtype == U.dtype):
            ckey = (G.id, tuple(g_ver), U.id, tuple(u_ver))
            entry = _BATCHED_SWIGLU_CACHE.get(ckey)
            if entry is None:
                from jittor.nn.functional.matrix import unbind_axis0_batched

                H = _SwiGLUTrainingFunction.apply(G, U)
                g_orig = getattr(G, "_jt_shared_a_origin", None)
                u_orig = getattr(U, "_jt_shared_a_origin", None)
                if (g_orig is not None and u_orig is not None
                        and not g_orig[2] and not u_orig[2]
                        and g_orig[3] == g_ver and u_orig[3] == u_ver
                        and g_orig[0].var_ptr == u_orig[0].var_ptr
                        and g_orig[0]._saved_storage_version() == g_orig[4]
                        and u_orig[0]._saved_storage_version() == u_orig[4]):
                    H._jt_batched_swiglu_origin = (
                        g_orig[0], g_orig[1], u_orig[1], G, U, H._saved_storage_version(),
                        g_orig[4], g_orig[1]._saved_storage_version(), u_orig[1]._saved_storage_version(),
                    )
                slices = unbind_axis0_batched(H)
                if len(_BATCHED_SWIGLU_CACHE) >= _BATCHED_SWIGLU_CACHE_MAX:
                    _BATCHED_SWIGLU_CACHE.pop(next(iter(_BATCHED_SWIGLU_CACHE)))
                entry = [slices, (1 << E) - 1]
                _BATCHED_SWIGLU_CACHE[ckey] = entry
            out = entry[0][idx]
            entry[1] &= ~(1 << idx)
            if entry[1] == 0:
                _BATCHED_SWIGLU_CACHE.pop(ckey, None)
            return out

    g_lin = getattr(gate, "_jt_lt_linear_origin", None)
    u_lin = getattr(value, "_jt_lt_linear_origin", None)
    if (g_lin is not None and u_lin is not None
            and not gate.is_finished and not value.is_finished
            and g_lin[2] == gate.var_ptr and u_lin[2] == value.var_ptr
            and tuple(gate._saved_storage_version()) == g_lin[3]
            and tuple(value._saved_storage_version()) == u_lin[3]
            and g_lin[0].var_ptr == u_lin[0].var_ptr
            and tuple(g_lin[0]._saved_storage_version()) == g_lin[4] == u_lin[4]
            and tuple(g_lin[1]._saved_storage_version()) == g_lin[5]
            and tuple(u_lin[1]._saved_storage_version()) == u_lin[5]):
        x, w_gate, w_up = g_lin[0], g_lin[1], u_lin[1]
        inter, hidden = int(w_gate.shape[0]), int(w_gate.shape[1])
        rows = int(gate.numel()) // inter if inter > 0 else 0
        if (rows >= 512 and inter >= 512 and hidden >= 256
                and (inter % 8) == 0 and (hidden % 8) == 0
                and tuple(w_gate.shape) == tuple(w_up.shape)
                and dtype_name(x.dtype) in ("bfloat16", "float16")
                and x._storage_is_contiguous()
                and w_gate._storage_is_contiguous() and w_up._storage_is_contiguous()):
            from jittor._runtime import step_capture
            if step_capture.active():
                return lt_swiglu_gate_up_train_cuda(x, w_gate, w_up)
    return _SwiGLUTrainingFunction.apply(gate, value)
