"""Vectorized CUDA GELU with a shared training and inference forward loop."""

from jittor._core.dtypes import dtype_name


_gelu_training_cuda = None
_gelu_inference_cuda = None

_GELU_FWD = r"""
__global__ static void __launch_bounds__(GELU_VECTOR_THREADS) gelu_forward_vec16(
        const in0_type* __restrict__ x, out0_type* __restrict__ y, long long n) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long nvec = n / VEC;
    long long stride = (long long)blockDim.x * gridDim.x;
    if constexpr (sizeof(in0_type) == 4 && sizeof(out0_type) == 4) {
        const float4* __restrict__ xv = reinterpret_cast<const float4*>(x);
        float4* __restrict__ yv = reinterpret_cast<float4*>(y);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            float4 v = xv[idx];
            yv[idx] = make_float4(jt_gelu_fwd(v.x), jt_gelu_fwd(v.y),
                                  jt_gelu_fwd(v.z), jt_gelu_fwd(v.w));
        }
    } else {
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            uint4 in_raw = xv[idx];
            uint4 out_raw;
            const in0_type* ie = reinterpret_cast<const in0_type*>(&in_raw);
            out0_type* oe = reinterpret_cast<out0_type*>(&out_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                oe[k] = out0_type(jt_gelu_fwd(static_cast<float>(ie[k])));
            }
            yv[idx] = out_raw;
        }
    }
    long long tail = nvec * VEC;
    for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        y[i] = out0_type(jt_gelu_fwd(static_cast<float>(x[i])));
    }
}
__global__ static void gelu_forward(
        const in0_type* __restrict__ x, out0_type* __restrict__ y, long long n) {
    long long start = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = start; i < n; i += stride) {
        y[i] = out0_type(jt_gelu_fwd(static_cast<float>(x[i])));
    }
}
long long n = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {
    constexpr int threads = GELU_VECTOR_THREADS;
    long long blocks = ((n / VEC) + threads - 1) / threads;
    if (blocks > 65536) blocks = 65536;
    gelu_forward_vec16<<<(unsigned)blocks, threads>>>(in0_p, out0_p, n);
} else {
    long long blocks = (n + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    gelu_forward<<<(unsigned)blocks, 256>>>(in0_p, out0_p, n);
}
"""

_GELU_EXACT = r"""
__device__ __forceinline__ float jt_gelu_fwd(float v) {
    return (0.5f * v) * (1.0f + erff(v * 0.7071067811865476f));
}
"""
_GELU_EXACT_FWD = _GELU_EXACT + _GELU_FWD.replace("GELU_VECTOR_THREADS", "256")
_GELU_FP16_INFERENCE_FWD = _GELU_EXACT + _GELU_FWD.replace("GELU_VECTOR_THREADS", "128")

_GELU_TANH_INFERENCE_FWD = r"""
__device__ __forceinline__ float jt_gelu_fwd(float v) {
    float cubic = v * v * v;
    float inner = 0.7978845608028654f * (v + 0.044715f * cubic);
    return (0.5f * v) * (1.0f + tanhf(inner));
}
""" + _GELU_FWD.replace("GELU_VECTOR_THREADS", "256")

_GELU_EXACT_DERIVATIVE = r"""
__device__ __forceinline__ float jt_gelu_exact_bwd(float dy, float v) {
    float cdf = 0.5f * (1.0f + erff(v * 0.7071067811865476f));
    float pdf = 0.3989422804014327f
        * ((sizeof(in0_type) == 2) ? __expf(-0.5f * v * v) : expf(-0.5f * v * v));
    return dy * fmaf(v, pdf, cdf);
}
"""

_GELU_EXACT_BWD = _GELU_EXACT_DERIVATIVE + r"""
__global__ static void __launch_bounds__(256) gelu_backward_vec16(
        const in0_type* __restrict__ grad_y, const in1_type* __restrict__ x,
        out0_type* __restrict__ grad_x, long long n) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long nvec = n / VEC;
    long long stride = (long long)blockDim.x * gridDim.x;
    if constexpr (sizeof(in0_type) == 4 && sizeof(in1_type) == 4 && sizeof(out0_type) == 4) {
        const float4* __restrict__ gyv = reinterpret_cast<const float4*>(grad_y);
        const float4* __restrict__ xv = reinterpret_cast<const float4*>(x);
        float4* __restrict__ gxv = reinterpret_cast<float4*>(grad_x);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            float4 gy = gyv[idx];
            float4 xv4 = xv[idx];
            gxv[idx] = make_float4(
                jt_gelu_exact_bwd(gy.x, xv4.x), jt_gelu_exact_bwd(gy.y, xv4.y),
                jt_gelu_exact_bwd(gy.z, xv4.z), jt_gelu_exact_bwd(gy.w, xv4.w));
        }
    } else {
        const uint4* __restrict__ gyv = reinterpret_cast<const uint4*>(grad_y);
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ gxv = reinterpret_cast<uint4*>(grad_x);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            uint4 gy_raw = gyv[idx];
            uint4 x_raw = xv[idx];
            uint4 gx_raw;
            const in0_type* gye = reinterpret_cast<const in0_type*>(&gy_raw);
            const in1_type* xe = reinterpret_cast<const in1_type*>(&x_raw);
            out0_type* gxe = reinterpret_cast<out0_type*>(&gx_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                gxe[k] = out0_type(jt_gelu_exact_bwd(
                    static_cast<float>(gye[k]), static_cast<float>(xe[k])));
            }
            gxv[idx] = gx_raw;
        }
    }
    long long tail = nvec * VEC;
    for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        grad_x[i] = out0_type(jt_gelu_exact_bwd(
            static_cast<float>(grad_y[i]), static_cast<float>(x[i])));
    }
}
__global__ static void gelu_backward(
        const in0_type* __restrict__ grad_y, const in1_type* __restrict__ x,
        out0_type* __restrict__ grad_x, long long n) {
    long long start = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = start; i < n; i += stride) {
        grad_x[i] = out0_type(jt_gelu_exact_bwd(
            static_cast<float>(grad_y[i]), static_cast<float>(x[i])));
    }
}
long long n = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15) == 0)) {
    long long blocks = ((n / VEC) + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    gelu_backward_vec16<<<(unsigned)blocks, 256>>>(in0_p, in1_p, out0_p, n);
} else {
    long long blocks = (n + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    gelu_backward<<<(unsigned)blocks, 256>>>(in0_p, in1_p, out0_p, n);
}
"""

_GELU_BIAS_BACKWARD_BODY = r"""
__global__ static void gelu_backward_with_bias_vec16(const in0_type* __restrict__ dy,
        const in1_type* __restrict__ x, out0_type* __restrict__ dx,
        float* __restrict__ partial, int64_t rows, int64_t columns) {
    constexpr int VEC = 16 / (int)sizeof(in0_type);
    constexpr int tile_rows = 64;
    const int64_t col_vec = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t cols_vec = columns / VEC;
    if (col_vec >= cols_vec) return;
    const int64_t begin = (int64_t)blockIdx.y * tile_rows;
    const int64_t end = min(begin + tile_rows, rows);
    float sum[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; ++k) sum[k] = 0.0f;
    const uint4* __restrict__ dyv = reinterpret_cast<const uint4*>(dy);
    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
    uint4* __restrict__ dxv = reinterpret_cast<uint4*>(dx);
    for (int64_t row = begin; row < end; ++row) {
        const int64_t vidx = row * cols_vec + col_vec;
        uint4 dy_raw = dyv[vidx];
        uint4 x_raw = xv[vidx];
        uint4 dx_raw;
        const in0_type* dye = reinterpret_cast<const in0_type*>(&dy_raw);
        const in1_type* xe = reinterpret_cast<const in1_type*>(&x_raw);
        out0_type* dxe = reinterpret_cast<out0_type*>(&dx_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const float grad = GELU_BWD_FN(static_cast<float>(dye[k]), static_cast<float>(xe[k]));
            dxe[k] = out0_type(grad);
            sum[k] += grad;
        }
        dxv[vidx] = dx_raw;
    }
    float* pout = partial + (int64_t)blockIdx.y * columns + col_vec * VEC;
    if (VEC == 4) {
        *reinterpret_cast<float4*>(pout) = make_float4(sum[0], sum[1], sum[2], sum[3]);
    } else if (VEC == 8) {
        reinterpret_cast<float4*>(pout)[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
        reinterpret_cast<float4*>(pout)[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
    } else {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) pout[k] = sum[k];
    }
}
__global__ static void gelu_backward_with_bias(const in0_type* __restrict__ dy,
        const in1_type* __restrict__ x, out0_type* __restrict__ dx,
        float* __restrict__ partial, int64_t rows, int64_t columns) {
    constexpr int tile_rows = 64;
    const int64_t column = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    const int64_t begin = (int64_t)blockIdx.y * tile_rows;
    const int64_t end = min(begin + tile_rows, rows);
    float sum = 0.0f;
    for (int64_t row = begin; row < end; ++row) {
        const int64_t index = row * columns + column;
        const float grad = GELU_BWD_FN(static_cast<float>(dy[index]), static_cast<float>(x[index]));
        dx[index] = out0_type(grad);
        sum += grad;
    }
    partial[(int64_t)blockIdx.y * columns + column] = sum;
}
const int64_t columns = out1->shape[1];
const int64_t rows = out0->num / columns;
constexpr int VEC = 16 / (int)sizeof(in0_type);
if (VEC > 1 && (columns % VEC) == 0
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p | (size_t)out1_p) & 15) == 0)) {
    const int64_t cols_vec = columns / VEC;
    gelu_backward_with_bias_vec16<<<dim3((cols_vec + 255) / 256, out1->shape[0]), 256>>>(
        in0_p, in1_p, out0_p, out1_p, rows, columns);
} else {
    gelu_backward_with_bias<<<dim3((columns + 255) / 256, out1->shape[0]), 256>>>(
        in0_p, in1_p, out0_p, out1_p, rows, columns);
}
"""

_GELU_BIAS_BACKWARD = (_GELU_EXACT_DERIVATIVE
                       + _GELU_BIAS_BACKWARD_BODY.replace("GELU_BWD_FN", "jt_gelu_exact_bwd"))

_GELU_TANH_DERIVATIVE = r"""
__device__ __forceinline__ float jt_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && !defined(IS_ROCM)
    if constexpr (sizeof(in0_type) == 2) {
        float y;
        asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
    return tanhf(x);
}
__device__ __forceinline__ float jt_gelu_tanh_bwd(float dy, float v) {
    float v2 = v * v;
    float inner = 0.7978845608028654f * fmaf(0.044715f * v2, v, v);
    float t = jt_fast_tanhf(inner);
    float sech2 = fmaf(-t, t, 1.0f);
    float d_inner = fmaf(0.10703222430381376f, v2, 0.7978845608028654f);
    return dy * fmaf(0.5f * v * sech2, d_inner, 0.5f * (1.0f + t));
}
"""

_GELU_TANH_BIAS_BACKWARD = (_GELU_TANH_DERIVATIVE
                            + _GELU_BIAS_BACKWARD_BODY.replace("GELU_BWD_FN", "jt_gelu_tanh_bwd"))


def _gelu_backward_bias_cuda(grad):
    """Collect column sums while evaluating a pending CUDA GELU (exact or tanh) VJP."""
    import jittor as jt

    dt = dtype_name(grad.dtype)
    if dt not in ("float32", "float16", "bfloat16"):
        return None
    if jt.core._pending_cuda_code_is(grad, _GELU_EXACT_BWD, ""):
        src = _GELU_BIAS_BACKWARD
    elif jt.core._pending_cuda_code_is(grad, _GELU_TANH_BWD, ""):
        src = _GELU_TANH_BIAS_BACKWARD
    else:
        return None
    columns = grad.shape[-1]
    if not columns:
        return None
    tiles = (grad.numel() // columns + 63) // 64
    if not 0 < tiles <= 65535:
        return None
    dx, partial = jt.code([grad.shape, (tiles, columns)], [dt, "float32"],
                          grad._inputs(), cuda_src=src)
    db = partial.sum(0)
    if dt != "float32":
        db = db.cast(dt)
    return dx, db

_GELU_TANH_FWD = r"""
__device__ __forceinline__ float jt_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && !defined(IS_ROCM)
    if constexpr (sizeof(in0_type) == 2) {
        float y;
        asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
#endif
    return tanhf(x);
}
__device__ __forceinline__ float jt_gelu_fwd(float v) {
    float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
    return 0.5f * v * (1.0f + jt_fast_tanhf(inner));
}
""" + _GELU_FWD.replace("GELU_VECTOR_THREADS", "256")

_GELU_TANH_BWD = _GELU_TANH_DERIVATIVE + r"""
__global__ static void __launch_bounds__(256) gelu_tanh_backward_vec16(
        const in0_type* __restrict__ grad_y, const in1_type* __restrict__ x,
        out0_type* __restrict__ grad_x, long long n) {
    constexpr int VEC = 16 / sizeof(in0_type);
    long long nvec = n / VEC;
    long long stride = (long long)blockDim.x * gridDim.x;
    if constexpr (sizeof(in0_type) == 4 && sizeof(in1_type) == 4 && sizeof(out0_type) == 4) {
        const float4* __restrict__ gyv = reinterpret_cast<const float4*>(grad_y);
        const float4* __restrict__ xv = reinterpret_cast<const float4*>(x);
        float4* __restrict__ gxv = reinterpret_cast<float4*>(grad_x);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            float4 gy = gyv[idx];
            float4 xv4 = xv[idx];
            gxv[idx] = make_float4(
                jt_gelu_tanh_bwd(gy.x, xv4.x), jt_gelu_tanh_bwd(gy.y, xv4.y),
                jt_gelu_tanh_bwd(gy.z, xv4.z), jt_gelu_tanh_bwd(gy.w, xv4.w));
        }
    } else {
        const uint4* __restrict__ gyv = reinterpret_cast<const uint4*>(grad_y);
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ gxv = reinterpret_cast<uint4*>(grad_x);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < nvec; idx += stride) {
            uint4 gy_raw = gyv[idx];
            uint4 x_raw = xv[idx];
            uint4 gx_raw;
            const in0_type* gye = reinterpret_cast<const in0_type*>(&gy_raw);
            const in1_type* xe = reinterpret_cast<const in1_type*>(&x_raw);
            out0_type* gxe = reinterpret_cast<out0_type*>(&gx_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                gxe[k] = out0_type(jt_gelu_tanh_bwd(
                    static_cast<float>(gye[k]), static_cast<float>(xe[k])));
            }
            gxv[idx] = gx_raw;
        }
    }
    long long tail = nvec * VEC;
    for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        grad_x[i] = out0_type(jt_gelu_tanh_bwd(
            static_cast<float>(grad_y[i]), static_cast<float>(x[i])));
    }
}
__global__ static void gelu_tanh_backward(
        const in0_type* __restrict__ grad_y, const in1_type* __restrict__ x,
        out0_type* __restrict__ grad_x, long long n) {
    long long start = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = start; i < n; i += stride) {
        grad_x[i] = out0_type(jt_gelu_tanh_bwd(
            static_cast<float>(grad_y[i]), static_cast<float>(x[i])));
    }
}
long long n = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15) == 0)) {
    long long blocks = ((n / VEC) + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    gelu_tanh_backward_vec16<<<(unsigned)blocks, 256>>>(in0_p, in1_p, out0_p, n);
} else {
    long long blocks = (n + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    gelu_tanh_backward<<<(unsigned)blocks, 256>>>(in0_p, in1_p, out0_p, n);
}
"""


_GELU_DTYPES = ("float32", "float16", "bfloat16")
_GELU_MATERIALIZING_OPS = {"code", "cublas_matmul", "cublas_batched_matmul", "cublas_acc_matmul"}


def _has_gelu_input_boundary(x):
    # A dense reshape can hide either a GEMM or a fusable elementwise chain.
    while (not x.is_finished and not x.is_stop_fuse()
           and x._producer_name() in ("reshape", "clone")):
        x = x._input(0)
    return x.is_finished or x.is_stop_fuse() or x._producer_name() in _GELU_MATERIALIZING_OPS


def _install_gelu_training_cuda(jt, output_requires_grad, optional_kernel):
    """Register the kernels without adding this module to Jittor's import cycle."""

    def supports(x, approximate="none"):
        return (
            approximate in ("none", "tanh")
            and isinstance(x, jt.Var)
            and output_requires_grad(x)
            and x.numel() > 0
            and x._storage_is_contiguous()
        )

    class GeluTrainingCUDA(jt.Function):
        def execute(self, x):
            self.x = x
            return jt.code(x.shape, x.dtype, [x], cuda_src=_GELU_EXACT_FWD)

        def grad(self, grad_y):
            x = self.x
            if not grad_y._storage_is_contiguous():
                grad_y = grad_y.contiguous()
            return jt.code(x.shape, x.dtype, [grad_y, x], cuda_src=_GELU_EXACT_BWD)

    class GeluTanhTrainingCUDA(jt.Function):
        def execute(self, x):
            self.x = x
            return jt.code(x.shape, x.dtype, [x], cuda_src=_GELU_TANH_FWD)

        def grad(self, grad_y):
            x = self.x
            if not grad_y._storage_is_contiguous():
                grad_y = grad_y.contiguous()
            return jt.code(x.shape, x.dtype, [grad_y, x], cuda_src=_GELU_TANH_BWD)

    @optional_kernel(
        "nn.gelu.training",
        "cuda",
        dtypes=_GELU_DTYPES,
        supports=supports,
    )
    def gelu_training_cuda(x, approximate="none"):
        if approximate == "tanh":
            return GeluTanhTrainingCUDA.apply(x)
        return GeluTrainingCUDA.apply(x)

    def supports_inference(x, approximate="none"):
        if (approximate not in ("none", "tanh") or not isinstance(x, jt.Var) or jt.flags.amp_reg
                or output_requires_grad(x) or not x._storage_is_contiguous()):
            return False
        dtype = dtype_name(x.dtype)
        if dtype == "float32":
            # One full block of vectors before choosing a standalone launch.
            return x.numel() >= 256 * 4 and _has_gelu_input_boundary(x)
        # Pending narrow activations can fuse into their consumers, including
        # gated products. A CodeOp inserts an extra launch and rounding boundary.
        # Narrow elementwise kernels already do well at smaller sizes.
        return (x.numel() >= (1 << 20)
                and (x.is_finished or (dtype == "float16" and approximate == "none"
                                       and _has_gelu_input_boundary(x))))

    @optional_kernel(
        "nn.gelu.inference", "cuda", dtypes=_GELU_DTYPES, supports=supports_inference,
    )
    def gelu_inference_cuda(x, approximate="none"):
        fast = jt.core._cuda_inference_gelu(x, approximate == "tanh")
        if fast is not None:
            return fast
        if approximate == "tanh":
            source = _GELU_TANH_INFERENCE_FWD
        elif dtype_name(x.dtype) == "float16":
            source = _GELU_FP16_INFERENCE_FWD
        else:
            source = _GELU_EXACT_FWD
        return jt.code(x.shape, x.dtype, [x], cuda_src=source).stop_grad()

    global _gelu_training_cuda, _gelu_inference_cuda
    _gelu_training_cuda = gelu_training_cuda
    _gelu_inference_cuda = gelu_inference_cuda
    return gelu_training_cuda
