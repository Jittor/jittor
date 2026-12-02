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
        return fast_silu(x)
    return jt.code(x.shape, x.dtype, [x], cuda_src=_SILU_CUDA_SRC).stop_grad()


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


@optional_kernel("nn.silu_and_mul.split", "cuda", priority=10,
                 supports=_supports_swiglu_training)
def _swiglu_training_cuda(gate, value):
    from jittor.nn.functional.activation import _SwiGLUTrainingFunction

    return _SwiGLUTrainingFunction.apply(gate, value)
