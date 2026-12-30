"""Private CUDA Fast Walsh-Hadamard Transform (FWHT) inference kernels."""
import math
import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

_MAX_SINGLE_PASS_WIDTH = 2048
_MAX_TWO_PASS_WIDTH = _MAX_SINGLE_PASS_WIDTH * _MAX_SINGLE_PASS_WIDTH
_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32", "float64")


def _cuda_placement_ok(tensor):
    if not isinstance(tensor, jt.Var):
        return False
    placement = getattr(tensor, "placement_backend", -1)
    return placement in (-1, 1)


_HADAMARD_CUDA_HEADER = r"""
#include <math.h>
#include <stdint.h>
#include <stdexcept>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace jittor_hadamard_cuda {

inline void check_cuda(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename InT>
struct LoadDouble {
    __device__ __forceinline__ static double load(InT v) {
        return static_cast<double>(static_cast<float>(v));
    }
};

template <>
struct LoadDouble<double> {
    __device__ __forceinline__ static double load(double v) {
        return v;
    }
};

template <typename InT>
struct NeedsFp64Guard {
    static constexpr bool value = false;
};

template <>
struct NeedsFp64Guard<double> {
    static constexpr bool value = true;
};

__device__ __forceinline__ uint16_t double_to_fp16_bits(double v) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000ULL);
    const int exp = static_cast<int>((bits >> 52) & 0x7FFULL);
    const uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
    if (exp == 0x7FF) {
        if (mant == 0ULL) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 42));
    }
    if (exp == 0) {
        return sign;
    }
    const int e = exp - 1023;
    const int h_exp = e + 15;
    if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (h_exp >= 1) {
        uint16_t res = static_cast<uint16_t>((static_cast<uint16_t>(h_exp) << 10) | static_cast<uint16_t>(mant >> 42));
        const uint64_t rem = mant & ((1ULL << 42) - 1ULL);
        const uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (res & 1u))) {
            res = static_cast<uint16_t>(res + 1u);
        }
        return static_cast<uint16_t>(sign | res);
    }
    if (e < -25) {
        return sign;
    }
    if (e == -25) {
        return (mant != 0ULL) ? static_cast<uint16_t>(sign | 1u) : sign;
    }
    const int shift = 1 - h_exp;
    const int total_shift = 42 + shift;
    const uint64_t sig = (1ULL << 52) | mant;
    uint64_t kept = sig >> total_shift;
    const uint64_t rem = sig & ((1ULL << total_shift) - 1ULL);
    const uint64_t half = 1ULL << (total_shift - 1);
    if (rem > half || (rem == half && (kept & 1ULL))) {
        kept += 1ULL;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(kept));
}

__device__ __forceinline__ uint16_t double_to_bf16_bits(double v) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000ULL);
    const int exp = static_cast<int>((bits >> 52) & 0x7FFULL);
    const uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
    if (exp == 0x7FF) {
        if (mant == 0ULL) {
            return static_cast<uint16_t>(sign | 0x7F80u);
        }
        return static_cast<uint16_t>(sign | 0x7FC0u | static_cast<uint16_t>(mant >> 45));
    }
    if (exp == 0) {
        return sign;
    }
    const int e = exp - 1023;
    const int bf_exp = e + 127;
    if (bf_exp >= 255) {
        return static_cast<uint16_t>(sign | 0x7F80u);
    }
    if (bf_exp >= 1) {
        uint16_t res = static_cast<uint16_t>((static_cast<uint16_t>(bf_exp) << 7) | static_cast<uint16_t>(mant >> 45));
        const uint64_t rem = mant & ((1ULL << 45) - 1ULL);
        const uint64_t half = 1ULL << 44;
        if (rem > half || (rem == half && (res & 1u))) {
            res = static_cast<uint16_t>(res + 1u);
        }
        return static_cast<uint16_t>(sign | res);
    }
    if (e < -134) {
        return sign;
    }
    if (e == -134) {
        return (mant != 0ULL) ? static_cast<uint16_t>(sign | 1u) : sign;
    }
    const int shift = 1 - bf_exp;
    const int total_shift = 45 + shift;
    const uint64_t sig = (1ULL << 52) | mant;
    uint64_t kept = sig >> total_shift;
    const uint64_t rem = sig & ((1ULL << total_shift) - 1ULL);
    const uint64_t half = 1ULL << (total_shift - 1);
    if (rem > half || (rem == half && (kept & 1ULL))) {
        kept += 1ULL;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(kept));
}

template <typename OutT>
struct StoreOut {
    __device__ __forceinline__ static OutT store(double v) {
        return static_cast<OutT>(static_cast<float>(v));
    }
};

template <>
struct StoreOut<__half> {
    __device__ __forceinline__ static __half store(double v) {
        return __ushort_as_half(double_to_fp16_bits(v));
    }
};

template <>
struct StoreOut<__nv_bfloat16> {
    __device__ __forceinline__ static __nv_bfloat16 store(double v) {
        return __ushort_as_bfloat16(double_to_bf16_bits(v));
    }
};

template <>
struct StoreOut<double> {
    __device__ __forceinline__ static double store(double v) {
        return v;
    }
};

__device__ __forceinline__ double shfl_xor_double(double v, int lane_mask) {
    int lo = __double2loint(v);
    int hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double apply_post_scale(
    double val,
    double scale_d,
    double width_d,
    int prescale
) {
    if (prescale) {
        if (fabs(scale_d) <= 1.0) {
            return val * (scale_d * width_d);
        }
        return (val * width_d) * scale_d;
    }
    return val * scale_d;
}

template <typename InT, typename OutT, int WIDTH>
__global__ void hadamard_warp_kernel(
    const InT* __restrict__ in_ptr,
    const double* __restrict__ scale_ptr,
    OutT* __restrict__ out_ptr,
    int64_t rows
) {
    const double scale_d = scale_ptr[0];
    const int rows_per_block = 256 / WIDTH;
    const int local_row = static_cast<int>(threadIdx.x) / WIDTH;
    const int lane_in_row = static_cast<int>(threadIdx.x) & (WIDTH - 1);
    constexpr double kWidth = static_cast<double>(WIDTH);
    constexpr double kInvWidth = 1.0 / kWidth;
    // Exact 2^1022 / WIDTH: any row with max(|x|) <= kThresh cannot overflow float64.
    constexpr double kThresh = 4.4942328371557898e+307 / kWidth;
    for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * rows_per_block;
         base_row < rows;
         base_row += static_cast<int64_t>(gridDim.x) * rows_per_block) {
        const int64_t r = base_row + local_row;
        double val = (r < rows)
            ? LoadDouble<InT>::load(in_ptr[r * WIDTH + lane_in_row])
            : 0.0;
        int prescale = 0;
        if (NeedsFp64Guard<InT>::value) {
            prescale = (r < rows && fabs(val) > kThresh) ? 1 : 0;
            #pragma unroll
            for (int step = 1; step < WIDTH; step <<= 1) {
                prescale |= __shfl_xor_sync(0xFFFFFFFFu, prescale, step);
            }
            if (prescale) {
                val *= kInvWidth;
            }
        }
        #pragma unroll
        for (int step = 1; step < WIDTH; step <<= 1) {
            double other = shfl_xor_double(val, step);
            val = (lane_in_row & step) ? (other - val) : (val + other);
        }
        if (r < rows) {
            out_ptr[r * WIDTH + lane_in_row] =
                StoreOut<OutT>::store(apply_post_scale(val, scale_d, kWidth, prescale));
        }
    }
}

template <typename InT, typename OutT, int WIDTH, int THREADS>
__global__ void hadamard_smem_kernel(
    const InT* __restrict__ in_ptr,
    const double* __restrict__ scale_ptr,
    OutT* __restrict__ out_ptr,
    int64_t rows
) {
    __shared__ double smem[WIDTH];
    __shared__ int s_prescale;
    const double scale_d = scale_ptr[0];
    const int half_w = WIDTH >> 1;
    constexpr double kWidth = static_cast<double>(WIDTH);
    constexpr double kInvWidth = 1.0 / kWidth;
    constexpr double kThresh = 4.4942328371557898e+307 / kWidth;
    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < rows;
         r += static_cast<int64_t>(gridDim.x)) {
        if (NeedsFp64Guard<InT>::value && threadIdx.x == 0) {
            s_prescale = 0;
        }
        if (NeedsFp64Guard<InT>::value) {
            __syncthreads();
        }
        const int64_t row_off = r * WIDTH;
        int local_big = 0;
        for (int i = static_cast<int>(threadIdx.x); i < WIDTH; i += THREADS) {
            const double v = LoadDouble<InT>::load(in_ptr[row_off + i]);
            smem[i] = v;
            if (NeedsFp64Guard<InT>::value && fabs(v) > kThresh) {
                local_big = 1;
            }
        }
        if (NeedsFp64Guard<InT>::value && local_big) {
            atomicOr(&s_prescale, 1);
        }
        __syncthreads();
        const int prescale = NeedsFp64Guard<InT>::value ? s_prescale : 0;
        if (prescale) {
            for (int i = static_cast<int>(threadIdx.x); i < WIDTH; i += THREADS) {
                smem[i] *= kInvWidth;
            }
            __syncthreads();
        }
        for (int step = 1; step < WIDTH; step <<= 1) {
            for (int idx = static_cast<int>(threadIdx.x); idx < half_w; idx += THREADS) {
                const int grp = idx / step;
                const int off = idx - grp * step;
                const int i0 = grp * (step << 1) + off;
                const int i1 = i0 + step;
                const double a = smem[i0];
                const double b = smem[i1];
                smem[i0] = a + b;
                smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = static_cast<int>(threadIdx.x); i < WIDTH; i += THREADS) {
            out_ptr[row_off + i] =
                StoreOut<OutT>::store(apply_post_scale(smem[i], scale_d, kWidth, prescale));
        }
        __syncthreads();
    }
}

template <typename InT, typename OutT, int WIDTH, bool IsWarp = (WIDTH <= 32)>
struct LaunchHadamard;

template <typename InT, typename OutT, int WIDTH>
struct LaunchHadamard<InT, OutT, WIDTH, true> {
    static void run(
        const InT* in_ptr,
        const double* scale_ptr,
        OutT* out_ptr,
        int64_t rows
    ) {
        if (rows <= 0) return;
        const int rows_per_block = 256 / WIDTH;
        const int64_t blocks = (rows + rows_per_block - 1) / rows_per_block;
        const unsigned grid_x = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
        hadamard_warp_kernel<InT, OutT, WIDTH>
            <<<grid_x, 256>>>(in_ptr, scale_ptr, out_ptr, rows);
        check_cuda(cudaGetLastError());
    }
};

template <typename InT, typename OutT, int WIDTH>
struct LaunchHadamard<InT, OutT, WIDTH, false> {
    static void run(
        const InT* in_ptr,
        const double* scale_ptr,
        OutT* out_ptr,
        int64_t rows
    ) {
        if (rows <= 0) return;
        constexpr int THREADS = (WIDTH / 2 < 512) ? (WIDTH / 2) : 512;
        const unsigned grid_x = static_cast<unsigned>(rows < 65535 ? rows : 65535);
        hadamard_smem_kernel<InT, OutT, WIDTH, THREADS>
            <<<grid_x, THREADS>>>(in_ptr, scale_ptr, out_ptr, rows);
        check_cuda(cudaGetLastError());
    }
};

}  // namespace jittor_hadamard_cuda
"""


def _launch_single_pass(work, width, out_dtype, scale_v):
    src = (
        "jittor_hadamard_cuda::LaunchHadamard<in0_type, out0_type, %d>::run("
        "in0_p, in1_p, out0_p, static_cast<int64_t>(in0_shape0));"
        % width
    )
    return jt.code(
        work.shape,
        out_dtype,
        [work, scale_v],
        cuda_header=_HADAMARD_CUDA_HEADER,
        cuda_src=src,
    )


@optional_kernel("nn.hadamard_transform.inference", ("cuda",),
                 dtypes={"float16", "bfloat16", "float32", "float64"})
def _hadamard_transform_cuda(x, *, scale=1.0):
    """Out-of-place CUDA Fast Walsh-Hadamard Transform across all CUDA architectures."""
    if not _cuda_placement_ok(x):
        return None
    if _output_requires_grad((x,)):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in _SUPPORTED_DTYPES:
        return None
    try:
        shape = tuple(int(d) for d in x.shape)
        if isinstance(scale, bool):
            return None
        scale_f = float(scale)
    except Exception:
        return None
    if not shape or not math.isfinite(scale_f):
        return None
    width = shape[-1]
    if width <= 1 or width > _MAX_TWO_PASS_WIDTH or (width & (width - 1)) != 0:
        return None
    numel = 1
    for d in shape:
        numel *= d
    if numel <= 0:
        return None

    rows = numel // width
    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)

    with jt.flag_scope(auto_convert_64_to_32=0, amp_reg=amp_off), \
         device_scope_like(x, prefer_reference=True):
        work = x if x._storage_is_contiguous() else x.contiguous()
        if _jittor_dtype_name(work.dtype) != dtype:
            work = work.cast(dtype)
        scale_v = jt.array(np.asarray([scale_f], dtype=np.float64))

        if width <= _MAX_SINGLE_PASS_WIDTH:
            out = _launch_single_pass(
                work.reshape((rows, width)), width, dtype, scale_v
            ).reshape(shape)
        else:
            # Kronecker factorization: H_{w2 * w1} = (H_{w2} x I_{w1})(I_{w2} x H_{w1})
            log_w = width.bit_length() - 1
            w1 = 1 << (log_w // 2)
            w2 = width // w1
            scale_one = jt.array(np.asarray([1.0], dtype=np.float64))
            work_2d = work.reshape((rows, width))
            prescaled = None
            if dtype == "float64":
                thresh = jt.array(np.asarray([[math.ldexp(1.0, 1022 - log_w)]], dtype=np.float64))
                prescaled = jt.abs(work_2d).max(dim=1, keepdims=True) > thresh
                inv_w = jt.array(np.asarray([[math.ldexp(1.0, -log_w)]], dtype=np.float64))
                one = jt.array(np.asarray([[1.0]], dtype=np.float64))
                work_2d = work_2d * jt.ternary(prescaled, inv_w, one)
            pass1 = _launch_single_pass(
                work_2d.reshape((rows * w2, w1)), w1, "float64", scale_one
            ).reshape((rows, w2, w1))
            t_in = pass1.transpose((0, 2, 1)).contiguous().reshape((rows * w1, w2))
            pass2_scale = scale_one if prescaled is not None else scale_v
            pass2 = _launch_single_pass(
                t_in, w2, dtype, pass2_scale
            ).reshape((rows, w1, w2))
            out_2d = pass2.transpose((0, 2, 1)).contiguous().reshape((rows, width))
            if prescaled is not None:
                scale_2d = jt.array(np.asarray([[scale_f]], dtype=np.float64))
                if abs(scale_f) <= 1.0:
                    scale_w = jt.array(np.asarray([[scale_f * float(width)]], dtype=np.float64))
                    out_2d = out_2d * jt.ternary(prescaled, scale_w, scale_2d)
                else:
                    w_v = jt.array(np.asarray([[float(width)]], dtype=np.float64))
                    one = jt.array(np.asarray([[1.0]], dtype=np.float64))
                    out_2d = (out_2d * jt.ternary(prescaled, w_v, one)) * scale_2d
            out = out_2d.reshape(shape)

        return _stop_grad_outputs(out)
