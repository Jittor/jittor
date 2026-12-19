#include "decode.h"
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>

namespace jittor {
namespace rocm_decode {
namespace {

constexpr int threads = 256;
constexpr int wave = 64;

__device__ float mask_bias(const void* mask, int64_t i, Type type) {
    switch (type) {
        case Type::Float: return static_cast<const float*>(mask)[i];
        case Type::Half: return float(static_cast<const __half*>(mask)[i]);
        case Type::BFloat: return float(static_cast<const hip_bfloat16*>(mask)[i]);
        case Type::Bool: return static_cast<const bool*>(mask)[i] ? 0.f : -INFINITY;
        default: return 0.f;
    }
}

// Split-K: each block computes the maximum, denominator, and normalized
// value sum for a contiguous token tile. Only the split statistics (not a
// batch/head-sized score tensor) are written to global memory.
template <typename T, bool unit_stride>
__global__ __launch_bounds__(threads) void sdpa_tile(
    const T* q, const T* k, const T* v, const void* mask, T* out, float* scratch,
    Attention a) {
    const int head = blockIdx.x, b = head / a.heads, h = head % a.heads;
    const int g = h / a.group;
    const auto* query = q + b * a.q.stride[0] + h * a.q.stride[1];
    const auto* key = k + b * a.k.stride[0] + g * a.k.stride[1];
    const auto* value = v + b * a.v.stride[0] + g * a.v.stride[1];
    const int first = blockIdx.y * a.chunk;
    const int count = min(a.chunk, a.length - first);
    const int t = threadIdx.x;
    constexpr int group_width = 16;
    const int lane = t % group_width;
    __shared__ float scores[token_tile], maxima[threads / wave], sums[threads / wave];
    const int64_t qs = unit_stride ? 1 : a.q.stride[3];
    const int64_t ks = unit_stride ? 1 : a.k.stride[3];
    const int64_t vs = unit_stride ? 1 : a.v.stride[3];
    for (int j = t / group_width; j < count; j += threads / group_width) {
        const int pos = first + j;
        const auto* row = key + pos * a.k.stride[2];
        float dot = 0.f;
        for (int d = lane; d < a.width; d += group_width)
            dot = fmaf(float(query[d * qs]) * a.q_scale, float(row[d * ks]) * a.k_scale, dot);
        #pragma unroll
        for (int delta = group_width / 2; delta; delta /= 2)
            dot += __shfl_down(dot, delta, group_width);
        if (lane == 0) {
            dot *= a.score_scale;
            if (mask)
                dot += mask_bias(mask, b * a.mask.stride[0] + h * a.mask.stride[1]
                                      + pos * a.mask.stride[3], a.mask_type);
            if (a.causal && pos != 0) dot = -INFINITY;
            scores[j] = dot;
        }
    }
    __syncthreads();

    float m = t < count ? scores[t] : -INFINITY;
    #pragma unroll
    for (int delta = wave / 2; delta; delta /= 2)
        m = fmaxf(m, __shfl_down(m, delta, wave));
    if (t % wave == 0) maxima[t / wave] = m;
    __syncthreads();
    m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < threads / wave; ++i) m = fmaxf(m, maxima[i]);
    float prob = t < count ? expf(scores[t] - (isinf(m) ? 0.f : m)) : 0.f;
    if (t < count) scores[t] = prob;
    #pragma unroll
    for (int delta = wave / 2; delta; delta /= 2) prob += __shfl_down(prob, delta, wave);
    if (t % wave == 0) sums[t / wave] = prob;
    __syncthreads();
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < threads / wave; ++i) sum += sums[i];
    float* partial = scratch ? scratch + (int64_t(head) * a.splits + blockIdx.y) * (a.value_width + 2) : nullptr;
    if (partial && t == 0) {
        partial[0] = m;
        partial[1] = sum;
    }
    if (t < count) scores[t] *= sum > 0.f ? 1.f / sum : 1.f;
    __syncthreads();
    for (int d = t; d < a.value_width; d += threads) {
        float acc = 0.f;
        for (int j = 0; j < count; ++j)
            acc = fmaf(scores[j], float(value[(first + j) * a.v.stride[2] + d * vs]), acc);
        if (partial) partial[2 + d] = acc;
        else out[int64_t(head) * a.value_width + d] = T(acc);
    }
    return;
}

template <typename T>
__global__ __launch_bounds__(threads) void sdpa_combine(
    const float* scratch, T* out, int width, int splits) {
    const int head = blockIdx.x, t = threadIdx.x;
    const int stride = width + 2;
    const float* base = scratch + int64_t(head) * splits * stride;
    __shared__ float factors[max_splits];
    if (t == 0) {
        float m = -INFINITY;
        for (int i = 0; i < splits; ++i) m = fmaxf(m, base[i * stride]);
        float total = 0.f;
        for (int i = 0; i < splits; ++i) {
            const float local = base[i * stride];
            // Keep NaNs from masked/nonfinite products even if a tile has
            // zero softmax mass. A finite fully masked output remains zero.
            const float factor = isinf(m) ? 1.f : expf(local - m);
            factors[i] = factor * base[i * stride + 1];
            total += factors[i];
        }
        const float inverse = total > 0.f ? 1.f / total : 1.f;
        for (int i = 0; i < splits; ++i) factors[i] *= inverse;
    }
    __syncthreads();
    for (int d = t; d < width; d += threads) {
        float acc = 0.f;
        for (int i = 0; i < splits; ++i) acc = fmaf(factors[i], base[i * stride + 2 + d], acc);
        out[int64_t(head) * width + d] = T(acc);
    }
    return;
}

template <typename T>
void launch_sdpa(const void* q, const void* k, const void* v, const void* mask,
                 void* out, float* scratch, int heads, const Attention& a, hipStream_t stream) {
    const dim3 grid(heads, a.splits);
    auto fn = a.q.stride[3] == 1 && a.k.stride[3] == 1 && a.v.stride[3] == 1
        ? sdpa_tile<T, true> : sdpa_tile<T, false>;
    fn<<<grid, threads, 0, stream>>>(static_cast<const T*>(q), static_cast<const T*>(k),
        static_cast<const T*>(v), mask, static_cast<T*>(out), scratch, a);
    if (scratch && hipPeekAtLastError() == hipSuccess)
        sdpa_combine<T><<<heads, threads, 0, stream>>>(scratch, static_cast<T*>(out), a.value_width, a.splits);
    return;
}

template <typename T>
__global__ __launch_bounds__(threads) void cat_dense(
    const T* a, const T* b, T* out, uint32_t count, uint32_t left, uint32_t right) {
    const uint32_t width = left + right;
    for (uint32_t i = blockIdx.x * threads + threadIdx.x; i < count; i += gridDim.x * threads) {
        const uint32_t row = i / width, col = i - row * width;
        out[i] = col < left ? a[row * left + col] : b[row * right + col - left];
    }
    return;
}

template <typename T>
__global__ __launch_bounds__(threads) void cat_strided(
    const T* a, const T* b, T* out, Cat p) {
    for (uint32_t i = blockIdx.x * threads + threadIdx.x; i < p.count; i += gridDim.x * threads) {
        uint32_t rem = i;
        int64_t oa = 0, ob = 0;
        bool take_left = false;
        #pragma unroll
        for (int d = 3; d >= 0; --d) {
            const uint32_t at = rem % p.extent[d];
            rem /= p.extent[d];
            if (d == p.dim) take_left = at < p.left;
            oa += at * p.a.stride[d];
            ob += (int64_t(at) - (d == p.dim ? p.left : 0)) * p.b.stride[d];
        }
        out[i] = take_left ? a[oa] : b[ob];
    }
    return;
}

template <typename T>
void launch_cat(const void* a, const void* b, void* out, const Cat& p,
                bool dense, int bytes, hipStream_t stream) {
    const uint32_t pack = sizeof(T) / bytes;
    const uint32_t count = p.count / pack;
    const uint32_t blocks = std::min(4096u, (count + threads - 1) / threads);
    const auto* x = static_cast<const T*>(a);
    const auto* y = static_cast<const T*>(b);
    auto* z = static_cast<T*>(out);
    if (dense) cat_dense<<<blocks, threads, 0, stream>>>(x, y, z, count, p.left / pack, p.right / pack);
    else cat_strided<<<blocks, threads, 0, stream>>>(x, y, z, p);
    return;
}

// Match the prepared provider's reduction tree and its BF16 rounding
// boundary between normalization and the affine multiply.
__global__ __launch_bounds__(threads) void rms_bf16(
    const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* out, int width, float eps) {
    const int t = threadIdx.x;
    const int64_t start = int64_t(blockIdx.x) * width;
    float sum = 0.f;
    for (int d = t; d < width; d += blockDim.x) {
        const float z = float(x[start + d]);
        sum += z * z;
    }
    __shared__ float partial[threads];
    if (blockDim.x > wave) {
        partial[t] = sum;
        __syncthreads();
        for (int delta = blockDim.x / 2; delta >= wave; delta /= 2) {
            if (t < delta) partial[t] += partial[t + delta];
            __syncthreads();
        }
        sum = partial[t];
    }
    for (int delta = min(int(blockDim.x), wave) / 2; delta; delta /= 2)
        sum += __shfl_down(sum, delta, wave);
    if (t == 0) partial[0] = rsqrtf(sum / width + eps);
    __syncthreads();
    const float inverse = partial[0];
    for (int d = t; d < width; d += blockDim.x) {
        const float z = float(hip_bfloat16(float(x[start + d]) * inverse));
        out[start + d] = hip_bfloat16(z * float(w[d]));
    }
    return;
}

} // namespace

void sdpa(const void* q, const void* k, const void* v, const void* mask,
          void* out, float* scratch, int heads, Type type, Attention a, hipStream_t stream) {
    if (type == Type::Float) launch_sdpa<float>(q, k, v, mask, out, scratch, heads, a, stream);
    else if (type == Type::Half) launch_sdpa<__half>(q, k, v, mask, out, scratch, heads, a, stream);
    else launch_sdpa<hip_bfloat16>(q, k, v, mask, out, scratch, heads, a, stream);
    return;
}

void cat2(const void* a, const void* b, void* out, int bytes, bool dense, Cat p, hipStream_t stream) {
    if (dense) {
        const auto align = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
                         | reinterpret_cast<uintptr_t>(out) | (uint64_t(p.left | p.right) * bytes);
        if (!(align & 15)) return launch_cat<uint4>(a, b, out, p, true, bytes, stream);
        if (!(align & 7)) return launch_cat<uint64_t>(a, b, out, p, true, bytes, stream);
        if (!(align & 3)) return launch_cat<uint32_t>(a, b, out, p, true, bytes, stream);
    }
    if (bytes == 2) launch_cat<uint16_t>(a, b, out, p, dense, bytes, stream);
    else if (bytes == 4) launch_cat<uint32_t>(a, b, out, p, dense, bytes, stream);
    else launch_cat<uint64_t>(a, b, out, p, dense, bytes, stream);
    return;
}

void rms(const void* x, const void* w, void* out, int rows, int width, float eps, hipStream_t stream) {
    int block = wave;
    while (block < std::min(threads, width)) block *= 2;
    rms_bf16<<<rows, block, 0, stream>>>(static_cast<const hip_bfloat16*>(x),
        static_cast<const hip_bfloat16*>(w), static_cast<hip_bfloat16*>(out), width, eps);
    return;
}

} // namespace rocm_decode
} // namespace jittor
