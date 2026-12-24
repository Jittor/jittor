"""Fused first-dimension weight normalization on CUDA."""

from functools import lru_cache

import jittor as jt
from jittor._runtime.dispatch import optional_kernel


_HEADER = """
// Keep Torch's 256 logical accumulators, even when one thread owns several.
// Reassociating the reduction (including horizontal sums within a float4)
// can change the rounded reciprocal and every element of a row.
__device__ __forceinline__ float wn_warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

__device__ __forceinline__ float wn_finish(const float* p) {
    // Each warp finishes the same sum, so no second block barrier is needed.
    int i = threadIdx.x & 31;
    float a = (p[i] + p[i+128]) + (p[i+64] + p[i+192]);
    float b = (p[i+32] + p[i+160]) + (p[i+96] + p[i+224]);
    return wn_warp_sum(a + b);
}

using T = in0_type;
constexpr int N = PACK_SIZE;
struct alignas(sizeof(T)*N) Pack { T v[N]; };

// A contiguous view can start at an unaligned storage offset.
__device__ __forceinline__ Pack wn_load(const T* p) {
    if (!(size_t(p) % sizeof(Pack)))
        return *reinterpret_cast<const Pack*>(p);
    Pack x;
    #pragma unroll
    for (int j = 0; j < N; ++j) x.v[j] = p[j];
    return x;
}

__device__ __forceinline__ void wn_store(T* p, Pack x) {
    if (!(size_t(p) % sizeof(Pack))) {
        *reinterpret_cast<Pack*>(p) = x;
    } else {
        #pragma unroll
        for (int j = 0; j < N; ++j) p[j] = x.v[j];
    }
}
"""

_ENTRY = """
__global__ void wn_rows(@ARGS_DEF) {
    const T* v = in0_p;
    const T* g = in1_p;
    T* y = out0_p;
    int64_t width = int64_t(1) @for(j, 1, in0_dim, * in0_shape@j);
"""

_SHORT = """
    int rows = in0_shape0;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int64_t base = int64_t(row) * width;
    constexpr int Items = N == 4 ? 8 : 4;
    float x[Items], s[Items];
    #pragma unroll
    for (int k = 0; k < Items; k += N) {
        int col = k * 32 + lane * N;
        Pack val = {};
        if (col < width) val = wn_load(v + base + col);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            float z = float(val.v[j]);
            x[k+j] = z;
            s[k+j] = __fmaf_rn(z, z, 0.f);
        }
    }
    float sum;
    if (N == 1) {
        sum = wn_warp_sum((s[0] + s[2]) + (s[1] + s[3]));
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = wn_warp_sum(s[j] + s[j+4]);
        sum = (s[0] + s[2]) + (s[1] + s[3]);
    }
    float inv = __fdiv_rn(1.f, __fsqrt_rn(sum));
    float scale = float(g[row]);
    #pragma unroll
    for (int k = 0; k < Items; k += N) {
        int col = k * 32 + lane * N;
        if (col < width) {
            Pack val;
            #pragma unroll
            for (int j = 0; j < N; ++j)
                val.v[j] = T((scale * x[k+j]) * inv);
            wn_store(y + base + col, val);
        }
    }
}
wn_rows<<<((int64_t)in0_shape0 + 3) / 4, 128>>>(@ARGS);
"""

_BLOCK = """
    constexpr int Cache = CACHE_SIZE;
    int64_t base = int64_t(blockIdx.x) * width;
    int col = threadIdx.x * N;
    float sum[N] = {};
    Pack cached[Cache ? Cache : 1];

    // Unroll fixed-size register tiles. Cache == 0 streams arbitrarily wide
    // rows in two passes without growing the register footprint.
    #pragma unroll
    for (int k = 0; k < (Cache ? Cache : 1); ++k) {
        #if PACK_SIZE == 1 && CACHE_SIZE == 0
        #pragma unroll 16
        #endif
        for (int64_t i = col + 256*k; i < width; i += 256) {
            Pack x = wn_load(v + base + i);
            if (Cache) cached[k] = x;
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                float z = float(x.v[j]);
                sum[j] = __fmaf_rn(z, z, sum[j]);
            }
            if (Cache) break;
        }
    }

    __shared__ float partial[256];
    #pragma unroll
    for (int j = 0; j < N; ++j) partial[col+j] = sum[j];
    __syncthreads();
    float inv = __fdiv_rn(1.f, __fsqrt_rn(wn_finish(partial)));
    float scale = float(g[blockIdx.x]);

    #pragma unroll
    for (int k = 0; k < (Cache ? Cache : 1); ++k) {
        #if PACK_SIZE == 1 && CACHE_SIZE == 0
        #pragma unroll 16
        #endif
        for (int64_t i = col + 256*k; i < width; i += 256) {
            Pack x = Cache ? cached[k] : wn_load(v + base + i);
            Pack out;
            #pragma unroll
            for (int j = 0; j < N; ++j)
                out.v[j] = T((scale * float(x.v[j])) * inv);
            wn_store(y + base + i, out);
            if (Cache) break;
        }
    }
}
wn_rows<<<in0_shape0, THREADS>>>(@ARGS);
"""


@lru_cache(maxsize=None)
def _kernel(pack, cache):
    # Only fixed launch variants enter the compiler. Actual sizes come from
    # @ARGS so the NVRTC path handles convolution weights without reshapes.
    body = _SHORT if cache is None else (
        _BLOCK.replace("CACHE_SIZE", str(cache)).replace("THREADS", str(256 // pack)))
    return jt.compile_code(cuda_header=_HEADER.replace("PACK_SIZE", str(pack)),
                           cuda_src=_ENTRY + body.replace("PACK_SIZE", str(pack)))


def _supports_weight_norm_rows(direction, gain):
    if jt.flags.amp_reg or (not jt.flags.no_grad and (direction.requires_grad or gain.requires_grad)):
        return False
    shape = direction.shape
    return (
        len(shape) > 1
        and direction.dtype == gain.dtype
        and 0 < shape[0] <= 2147483647
        and direction.numel() > 0
        and tuple(gain.shape) == (shape[0],) + (1,) * (len(shape) - 1)
        and direction._storage_is_contiguous()
        and gain._storage_is_contiguous()
    )


@optional_kernel("weight_norm_rows", "cuda", dtypes={"float32", "float16", "bfloat16"},
                 supports=_supports_weight_norm_rows)
def weight_norm_rows(direction, gain):
    shape = direction.shape
    width = direction.numel() // shape[0]
    if width <= 128 or (width <= 256 and width % 4 == 0):
        kernel = _kernel(4 if width % 4 == 0 else 1, None)
    elif direction.dtype == "float32" and 512 < width <= 16384:
        # Keep 256 lanes busy on long rows. Four adjacent accumulators per
        # thread here would require up to 256 cached floats per thread.
        if width <= 4096:
            cache = 4 if width <= 1024 else 16
        else:
            cache = 32 if width <= 8192 else 64
        kernel = _kernel(1, cache)
    else:
        pack = 4 if direction.dtype == "float32" else 2
        if width % pack:
            pack = 1
        if width <= 1024:
            cache = 1 if width <= 256 else 4
        else:
            cache = 16 if width <= 4096 else 0
        # With few streaming rows the extra lanes and independent loads
        # hide more memory latency than using wider vector instructions.
        if not cache and shape[0] < 256:
            pack = 1
        kernel = _kernel(pack, cache)
    return kernel(shape, direction.dtype, [direction, gain])
