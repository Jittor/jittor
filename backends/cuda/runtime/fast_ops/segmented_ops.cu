// One block per (segment, feature tile). Lanes cover adjacent features,
// remaining threads stripe rows. No table of token-to-segment IDs is needed.
#include "common.cuh"
#include <type_traits>

namespace jittor {
namespace {
using namespace fast_ops_detail;

template<class T, int K>
struct alignas(sizeof(T) * K) Pack {
    T v[K];
};

template<class A>
struct Partial {
    A value, mass;

    // Softmax carries (maximum, sum of exponentials relative to maximum).
    // Equal maxima include two -inf prefixes. A later finite value gives
    // these prefixes zero weight, without ever evaluating -inf - -inf.
    __device__ __forceinline__ void merge(Partial other, int mode) {
        if (mode == SegSoftmax) {
            if (other.value > value) {
                mass = other.mass + mass * exp(value - other.value);
                value = other.value;
            } else {
                mass += other.value == value ? other.mass :
                    other.mass * exp(other.value - value);
            }
        } else if (mode == SegMax) {
            if (other.value > value || isnan(other.value)) value = other.value;
        } else if (mode == SegMin) {
            if (other.value < value || isnan(other.value)) value = other.value;
        } else {
            value += other.value;
        }
    }
};

template<class A>
__device__ __forceinline__ Partial<A> reduce_rows(Partial<A> p, int mode,
                                                  Partial<A>* scratch) {
    const int columns = blockDim.x;
    for (int delta = 16; delta >= columns; delta >>= 1) {
        Partial<A> peer{__shfl_xor_sync(0xffffffff, p.value, delta),
                        __shfl_xor_sync(0xffffffff, p.mass, delta)};
        p.merge(peer, mode);
    }
    const int warps = columns * blockDim.y / 32;
    if (warps == 1) return p;

    // All lanes for a column in a warp hold the same partial. Publish one
    // copy, then broadcast a fixed-order fold to all rows for the write pass.
    const int tid = threadIdx.y * columns + threadIdx.x;
    if ((tid & 31) < columns) scratch[tid] = p;
    __syncthreads();
    p = scratch[threadIdx.x];
    for (int w = 1; w < warps; ++w)
        p.merge(scratch[32 * w + threadIdx.x], mode);
    __syncthreads();
    return p;
}

template<class A>
__device__ __forceinline__ bool wins(A value, A best) {
    return value == best || (isnan(value) && isnan(best));
}

struct Layout {
    const void* offsets;
    int64_t tokens, segments, width;
    bool wide_offsets;
    __device__ int64_t offset(int64_t s) const {
        return wide_offsets ? static_cast<const int64_t*>(offsets)[s]
                            : static_cast<const int32_t*>(offsets)[s];
    }
};

template<class T, int K, bool Backward>
__global__ void segmented_kernel(Layout layout, const Pack<T,K>* input,
        const Pack<T,K>* x, const Pack<T,K>* y, Pack<T,K>* result, int mode) {
    using A = typename std::conditional<std::is_same<T,double>::value, double, float>::type;
    using Vec = Pack<T,K>;
    __shared__ Partial<A> scratch[256];
    const int64_t width = layout.width / K;
    const int64_t tiles = (width + blockDim.x - 1) / blockDim.x;
    const bool soft = mode == SegSoftmax;
    const bool extrema = mode == SegMax || mode == SegMin;
    for (int64_t tile = blockIdx.x; tile < layout.segments * tiles; tile += gridDim.x) {
        const int64_t s = tile / tiles;
        const int64_t d = (tile % tiles) * blockDim.x + threadIdx.x;
        const int64_t first = layout.offset(s), last = layout.offset(s+1);
        if (first < 0 || first > last || last > layout.tokens ||
            (s == 0 && first != 0) || (s+1 == layout.segments && last != layout.tokens)) {
            if (!threadIdx.x && !threadIdx.y) {
                printf("segmented: invalid offsets at segment %lld\n", (long long)s);
                __trap();
            }
            return;
        }
        if ((Backward || soft) && first == last) continue;
        const bool active = d < width;
        const int64_t k = s * width + d;
        const int64_t begin = first + threadIdx.y;
        Vec upstream{}, best{};
        if (Backward && active && !soft) {
            upstream = input[k];
            if (extrema) best = y[k];
        }
        if (Backward && !extrema && !soft) {
            if (active) {
                if (mode == SegMean) {
                    #pragma unroll
                    for (int j = 0; j < K; ++j)
                        upstream.v[j] = T(A(upstream.v[j]) / A(last - first));
                }
                for (int64_t r = begin; r < last; r += blockDim.y)
                    result[r * width + d] = upstream;
            }
            continue;
        }

        const int fold = Backward ? SegSum : mode;
        Partial<A> acc[K];
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            acc[j] = {fold == SegMin ? A(INFINITY) :
                      fold == SegMax || fold == SegSoftmax ? A(-INFINITY) : A(0), A(0)};
        }
        if (active) {
            for (int64_t r = begin; r < last; r += blockDim.y) {
                const int64_t i = r * width + d;
                Vec data = Backward && extrema ? x[i] : input[i];
                Vec prob{};
                if (Backward && soft) prob = y[i];
                #pragma unroll
                for (int j = 0; j < K; ++j) {
                    A v = A(data.v[j]);
                    if (Backward)
                        v = soft ? v * A(prob.v[j]) : A(wins(v, A(best.v[j])));
                    acc[j].merge({v, A(1)}, fold);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < K; ++j)
            acc[j] = reduce_rows(acc[j], fold, scratch);

        if (!active) continue;
        if (!Backward && !soft) {
            if (!threadIdx.y) {
                Vec dst;
                #pragma unroll
                for (int j = 0; j < K; ++j) {
                    A v = acc[j].value;
                    if (mode == SegMean && last > first) v /= A(last - first);
                    dst.v[j] = T(v);
                }
                result[k] = dst;
            }
            continue;
        }
        for (int64_t r = begin; r < last; r += blockDim.y) {
            const int64_t i = r * width + d;
            Vec data = Backward && extrema ? x[i] : input[i];
            Vec dst, prob{};
            if (Backward && soft) prob = y[i];
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                A v = A(data.v[j]), a = acc[j].value;
                if (!Backward)
                    v = isfinite(a) ? exp(v - a) / acc[j].mass : A(NAN);
                else if (soft)
                    v = A(prob.v[j]) * (v - a);
                else
                    v = wins(v, A(best.v[j])) ? A(upstream.v[j]) / a : A(0);
                dst.v[j] = T(v);
            }
            result[i] = dst;
        }
    }
}

template<class T, int K>
void launch(Layout layout, const void* input, const void* x, const void* y,
            void* result, int mode, bool backward) {
    using Vec = Pack<T,K>;
    const int64_t width = layout.width / K;
    int columns = 1;
    while (columns < 32 && columns < width) columns *= 2;
    // A few dozen segments may not even occupy one block per SM. Split
    // feature tiles until there are enough blocks, retaining at least four
    // adjacent packs per row to keep the memory accesses coalesced.
    while (columns > 4 && layout.segments * ((width + columns - 1) / columns) < 256)
        columns /= 2;
    const int64_t blocks = layout.segments * ((width + columns - 1) / columns);
    const int threads = layout.tokens <= 32 * layout.segments && blocks >= 512 ? 32 : 256;
    const dim3 block(columns, threads / columns);
    auto kernel = backward ? segmented_kernel<T,K,true> : segmented_kernel<T,K,false>;
    kernel<<<grid_blocks(blocks, 1), block, 0, fast_ops_stream()>>>(layout,
        static_cast<const Vec*>(input), static_cast<const Vec*>(x),
        static_cast<const Vec*>(y), static_cast<Vec*>(result), mode);
    checkCudaErrors(cudaGetLastError());
}

template<class T>
void dispatch(Layout layout, const void* input, const void* x, const void* y,
              void* result, int mode, bool backward) {
    constexpr int K = 16 / sizeof(T);
    if (layout.width >= 16 && layout.width % K == 0 && is_aligned16(input) &&
        is_aligned16(result) && is_aligned16(x) && is_aligned16(y))
        launch<T,K>(layout, input, x, y, result, mode, backward);
    else
        launch<T,1>(layout, input, x, y, result, mode, backward);
}

} // namespace

void cuda_fast_segmented(const void* input, const void* offsets,
        const void* x, const void* y, void* result, int64_t tokens, int64_t segments,
        int64_t width, int dtype, bool wide_offsets, int mode, bool backward) {
    if (!segments || !width) return;
    Layout layout{offsets, tokens, segments, width, wide_offsets};
    auto run = dtype == 0 ? dispatch<float> : dtype == 1 ? dispatch<__half> :
               dtype == 2 ? dispatch<__nv_bfloat16> : dispatch<double>;
    run(layout, input, x, y, result, mode, backward);
}

} // namespace jittor
