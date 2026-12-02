"""CUDA special-function kernels; shared CPU mathematics stays with math_util."""

from pathlib import Path

from jittor._core.function import Function
from jittor._runtime.dispatch import cuda_fast_ops, register_kernel


# Templated on the element type. Hard-coded `float*` meant a float64 Var could
# not use this kernel at all: it was registered for float32 only and fell back
# to the primitive-op Lanczos composite, whose series is accurate to about 1e-7
# by construction -- so `lgamma` on CUDA was 5.95e-7 from scipy where the CPU
# path, which calls `::lgamma` at the Var's own precision, is 1.1e-16. CUDA has
# a double overload of `::lgamma`; there was nothing to approximate.
LGAMMA_CUDA_HEADER = '''
        template <typename T>
        __device__ static inline T _jt_lgamma_scalar(T v) { return ::lgamma(v); }
        template <>
        __device__ inline float _jt_lgamma_scalar<float>(float v) { return ::lgammaf(v); }

        template <typename T>
        __global__ void lgamma_cuda(const T* __restrict__ x,
                                    T* __restrict__ out,
                                    int64_t elements)
        {
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                 i < elements;
                 i += (int64_t)gridDim.x * blockDim.x) {
                out[i] = _jt_lgamma_scalar<T>(x[i]);
            }
        }
        '''


_GAMMA_CUDA_GRID = '''
        const int64_t elements = (int64_t)in0->num;
        if (elements <= 0) return;
        constexpr int threads = 256;
        const int64_t raw_blocks = (elements + threads - 1) / threads;
        const int blocks = (int)(raw_blocks > 65535 ? 65535 : raw_blocks);
        '''


LGAMMA_CUDA_SRC = _GAMMA_CUDA_GRID + '''
        lgamma_cuda<<<blocks, threads>>>(in0_p, out0_p, elements);
        '''


def polygamma_cuda_header(cpu_header):
    return "#define C10_HOST_DEVICE __host__ __device__\n" + cpu_header + '''
        __global__ void polygamma_cuda(const float* __restrict__ x,
                        float* __restrict__ out,
                        int n,
                        int64_t elements)
        {
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                 i < elements;
                 i += (int64_t)gridDim.x * blockDim.x) {
                out[i] = ((n % 2) ? 1.0 : -1.0) * ::exp(::lgamma(static_cast<scalar_t>(n) + 1.0)) *
                    zeta<scalar_t>(static_cast<scalar_t>(n + 1), x[i]);
            }
        }
        '''


DIGAMMA_CUDA_HEADER = '''
        #define C10_HOST_DEVICE __host__ __device__

        template <typename T>
        C10_HOST_DEVICE static inline T polevl(const T x, const T A[], size_t len) {
        T result = 0;
        for (size_t i = 0; i <= len; i++) {
            result = result * x + A[i];
        }
        return result;
        }

        __device__ static inline float _jt_trunc(float v) { return ::truncf(v); }
        __device__ static inline double _jt_trunc(double v) { return ::trunc(v); }
        __device__ static inline float _jt_modf(float v, float* q) { return ::modff(v, q); }
        __device__ static inline double _jt_modf(double v, double* q) { return ::modf(v, q); }
        __device__ static inline float _jt_tan(float v) { return ::tanf(v); }
        __device__ static inline double _jt_tan(double v) { return ::tan(v); }
        __device__ static inline float _jt_log(float v) { return ::logf(v); }
        __device__ static inline double _jt_log(double v) { return ::log(v); }

        template <typename T>
        __device__ static inline T calc_digamma(T x) {
        // See [C++ Standard Reference: Gamma Function]
        const T PSI_10 = T(2.25175258906672110764);
        if (x == 0) {
            return std::copysign(std::numeric_limits<T>::infinity(), -x);
        }

        bool x_is_integer = x == _jt_trunc(x);
        if (x < 0) {
            if (x_is_integer) {
                return std::numeric_limits<T>::quiet_NaN();
            }
            T q, r;
            r = _jt_modf(x, &q);
            T pi_over_tan_pi_x = T(M_PI) / _jt_tan(T(M_PI) * r);
            return calc_digamma<T>(T(1) - x) - pi_over_tan_pi_x;
        }

        // Push x to be >= 10
        T result = 0;
        while (x < 10) {
            result -= T(1) / x;
            x += 1;
        }
        if (x == 10) {
            return result + PSI_10;
        }

        // Compute asymptotic digamma
        static const T A[] = {
            T(8.33333333333333333333E-2),
            T(-2.10927960927960927961E-2),
            T(7.57575757575757575758E-3),
            T(-4.16666666666666666667E-3),
            T(3.96825396825396825397E-3),
            T(-8.33333333333333333333E-3),
            T(8.33333333333333333333E-2),
        };

        T y = 0;
        if (x < T(1.0e17)) {
            T z = T(1) / (x * x);
            y = z * polevl(z, A, 6);
        }
        return result + _jt_log(x) - (T(0.5) / x) - y;
        }

        template <typename T>
        __global__ void digamma_cuda(const T* __restrict__ x,
                                     T* __restrict__ out,
                                     int64_t elements)
        {
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                 i < elements;
                 i += (int64_t)gridDim.x * blockDim.x) {
                out[i] = calc_digamma<T>(x[i]);
            }
        }
        '''


DIGAMMA_CUDA_SRC = _GAMMA_CUDA_GRID + '''
        digamma_cuda<<<blocks, threads>>>(in0_p, out0_p, elements);
        '''


def _gamma_cuda(owner, x):
    import jittor as jt
    return jt.code(x.shape, x.dtype, [x],
                   cuda_header=owner.cuda_header, cuda_src=owner.cuda_src)


def _digamma_cuda(owner, x):
    result = _gamma_cuda(owner, x)
    result.compile_options = {"FLAGS: --expt-relaxed-constexpr": 1}
    return result


def _polygamma_cuda(owner, x, n):
    import jittor as jt
    source = _GAMMA_CUDA_GRID + f'''
        polygamma_cuda<<<blocks, threads>>>(in0_p, out0_p, {n}, elements);
    '''
    return jt.code(x.shape, x.dtype, [x], cuda_header=owner.cuda_header, cuda_src=source)


def gamma_grad(x, alpha):
    import jittor as jt
    cuda_header = (Path(__file__).parent / "src" / "gamma_grad.h").read_text(encoding="utf8")
    cuda_src = '''
    @alias(x, in0)
    @alias(di_x, out0)
    int block_num = x_stride0 == 1 ? 1 : x_shape0;
    int batch_shape = x_stride0 == 1 ? x_shape0: x_stride0;
    float alpha = data["alpha"];
    gamma_grad_kenrel<<<block_num, 16>>>(x_p, di_x_p, alpha, batch_shape);
    '''
    grad = jt.code(x.shape, x.dtype, [x], cuda_header=cuda_header, cuda_src=cuda_src, data={"alpha":alpha})
    return grad


_SAMPLE_GAMMA_HEADER = r"""
#include <curand_kernel.h>

__device__ double draw_gamma(double alpha, curandStatePhilox4_32_10_t* state) {
    // Boost concentrations below one into the Marsaglia-Tsang sampler's range.
    double scale = 1.0;
    if (alpha < 1.0) {
        scale = exp(log(curand_uniform_double(state)) / alpha);
        alpha += 1.0;
    }
    double d = alpha - 1.0 / 3.0;
    double c = rsqrt(9.0 * d);
    for (;;) {
        double z = curand_normal_double(state);
        double v = 1.0 + c * z;
        if (v <= 0.0) continue;
        v = v * v * v;
        double u = curand_uniform_double(state);
        double z2 = z * z;
        if (u < 1.0 - 0.0331 * z2 * z2 ||
            log(u) < 0.5 * z2 + d * (1.0 - v + log(v))) {
            return scale * d * v;
        }
    }
}

template <typename T>
__global__ void sample_gamma_batch(const T* alpha, const double* seed_parts,
                                   T* out, int64_t total) {
    // Use a seed from Jittor's device RNG and a separate subsequence per sample.
    constexpr double two_to_32 = 4294967296.0;
    uint32_t low = static_cast<uint64_t>(seed_parts[0] * two_to_32);
    uint32_t high = static_cast<uint64_t>(seed_parts[1] * two_to_32);
    uint64_t seed = (static_cast<uint64_t>(high) << 32) | low;
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; index < total; index += stride) {
        double a = alpha[index];
        if (isnan(a) || a == INFINITY) {
            out[index] = a;
            continue;
        }
        curandStatePhilox4_32_10_t state;
        curand_init(seed, index, 0, &state);
        out[index] = draw_gamma(fmax(a, 1e-8), &state);
    }
}
"""


_SAMPLE_GAMMA_GRAD_HEADER = r"""
template <typename T>
__global__ void sample_gamma_batch_grad(const T* alpha, const T* sample,
                                        const T* dout, T* out, int64_t total) {
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; index < total; index += stride) {
        double a = alpha[index];
        double x = sample[index];
        double grad = a > 0 && x > 0
            ? standard_gamma_grad_one<double, double>(a, x) : 0;
        out[index] = dout[index] * (isfinite(grad) ? grad : 0);
    }
}
"""


class _CudaGammaSampler(Function):
    def execute(self, alpha):
        import jittor as jt
        from jittor._core.var import device_scope_like

        self.alpha = jt.contiguous(alpha)
        with device_scope_like(alpha), jt.flag_scope(amp_reg=0):
            seed = jt.random((2,), dtype="float64")
        self.sample = jt.code(alpha.shape, alpha.dtype, [self.alpha, seed],
                              cuda_header=_SAMPLE_GAMMA_HEADER, cuda_src=r"""
            int64_t total = out0->num;
            int blocks = (int)std::min<int64_t>((total + 255) / 256, 4096);
            if (total) sample_gamma_batch<<<blocks, 256>>>(in0_p, in1_p, out0_p, total);
            CHECK(0 == cudaGetLastError());
        """)
        return self.sample

    def grad(self, dout):
        import jittor as jt

        header = (Path(__file__).parent / "src" / "gamma_grad.h").read_text(encoding="utf8")
        return jt.code(self.alpha.shape, self.alpha.dtype,
                       [self.alpha, self.sample, jt.contiguous(dout)],
                       cuda_header=header + _SAMPLE_GAMMA_GRAD_HEADER, cuda_src=r"""
            int64_t total = out0->num;
            int blocks = (int)std::min<int64_t>((total + 255) / 256, 4096);
            if (total) {
                sample_gamma_batch_grad<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, total);
            }
            CHECK(0 == cudaGetLastError());
        """)


register_kernel("math.sample_gamma", "cuda", _CudaGammaSampler.apply, dtypes={"float32", "float64"})


def _fast_lgamma_cuda(owner, x):
    ops = cuda_fast_ops(x, dtypes=("float32", "float16", "bfloat16"))
    if ops is not None:
        fast_uext = getattr(ops, "fast_unary_ext", None)
        if fast_uext is not None:
            return fast_uext(x, 25, 0.0, 0.0, 0)
    return _gamma_cuda(owner, x)


def _fast_digamma_cuda(owner, x):
    ops = cuda_fast_ops(x, dtypes=("float32", "float16", "bfloat16"))
    if ops is not None:
        fast_uext = getattr(ops, "fast_unary_ext", None)
        if fast_uext is not None:
            return fast_uext(x, 26, 0.0, 0.0, 0)
    return _digamma_cuda(owner, x)


register_kernel("math.lgamma", "cuda", _fast_lgamma_cuda, dtypes={"float32", "float16", "bfloat16"})
register_kernel("math.lgamma", "cuda", _gamma_cuda, dtypes={"float64"})
register_kernel("math.digamma", "cuda", _fast_digamma_cuda, dtypes={"float32", "float16", "bfloat16"})
register_kernel("math.digamma", "cuda", _digamma_cuda, dtypes={"float64"})
register_kernel("math.polygamma", "cuda", _polygamma_cuda, dtypes={"float32"})

for _backend in ("rocm_legacy", "corex_legacy"):
    # float64 as well, now that both kernels follow the Var's element type. It
    # used to fall through to the primitive-op composite, which is a ~1e-7
    # series; these call the device's own double-precision `::lgamma`/series.
    register_kernel("math.lgamma", _backend, _gamma_cuda, dtypes={"float32", "float64"})
    register_kernel("math.digamma", _backend, _digamma_cuda, dtypes={"float32", "float64"})
    register_kernel("math.polygamma", _backend, _polygamma_cuda, dtypes={"float32"})
del _backend
