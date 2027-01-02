// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Single-pass CUDA tuple / monoid reductions:
//   - Welford (mean, var) via parallel Chan/Welford monoid
//   - Online LogSumExp (max_val, logsumexp) via online softmax monoid
//   - ArgMax / ArgMin (values, int64 indices) with first-index & NaN parity
// Supports both contiguous (inner == 1, vectorized 128-bit loads + warp/block
// reduction) and strided (inner > 1, coalesced 2D feature tiles) layouts.
#include "common.cuh"
#include <type_traits>

namespace jittor {
namespace {
using namespace fast_ops_detail;

template <class T, int K>
struct alignas(sizeof(T) * K) TPack {
    T v[K];
};

template <class T>
struct TupleAccType { using type = T; };
template <> struct TupleAccType<__half> { using type = float; };
template <> struct TupleAccType<__nv_bfloat16> { using type = float; };

template <class T>
__device__ __forceinline__ typename TupleAccType<T>::type to_acc(T v) {
    return static_cast<typename TupleAccType<T>::type>(v);
}
template <>
__device__ __forceinline__ float to_acc<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ float to_acc<__nv_bfloat16>(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
    return __bfloat162float(v);
#else
    uint16_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bf16_bits_to_f32(bits);
#endif
}

template <class T>
__device__ __forceinline__ T from_acc(typename TupleAccType<T>::type v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ __half from_acc<__half>(float v) {
    return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_acc<__nv_bfloat16>(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
    return __float2bfloat16_rn(v);
#else
    uint16_t bits = f32_to_bf16_bits(v);
    __nv_bfloat16 out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

template <class A>
__device__ __forceinline__ bool is_nan_dev(A v) {
    if constexpr (std::is_floating_point<A>::value) {
        return isnan(v);
    } else {
        (void)v;
        return false;
    }
}

template <class V>
__device__ __forceinline__ V shfl_xor_val(V v, int delta) {
    if constexpr (sizeof(V) < 4) {
        int tmp = static_cast<int>(v);
        return static_cast<V>(__shfl_xor_sync(0xffffffffu, tmp, delta));
    } else if constexpr (std::is_same<V, int64_t>::value || std::is_same<V, uint64_t>::value) {
        long long tmp = static_cast<long long>(v);
        return static_cast<V>(__shfl_xor_sync(0xffffffffu, tmp, delta));
    } else {
        return __shfl_xor_sync(0xffffffffu, v, delta);
    }
}

// ---------- Monoid 1: Welford / Chan (count, mean, m2) ----------
template <class A>
struct WelfordState {
    int64_t count;
    A mean;
    A m2;

    __device__ __forceinline__ static WelfordState identity() {
        return {0, A(0), A(0)};
    }
    __device__ __forceinline__ void update(A v) {
        if (count == 0) {
            count = 1;
            mean = v;
            m2 = A(0);
            return;
        }
        ++count;
        if (isfinite(mean) && isfinite(v)) {
            A delta = v - mean;
            mean += delta / A(count);
            A delta2 = v - mean;
            m2 += delta * delta2;
        } else if (mean == v) {
            m2 = A(NAN);
        } else {
            mean = mean + v;
            m2 = A(NAN);
        }
    }
    __device__ __forceinline__ void merge(const WelfordState& o) {
        if (o.count == 0) return;
        if (count == 0) { *this = o; return; }
        int64_t n = count + o.count;
        if (isfinite(mean) && isfinite(o.mean)) {
            A delta = o.mean - mean;
            A ob_over_n = A(o.count) / A(n);
            mean += delta * ob_over_n;
            m2 = m2 + o.m2 + delta * delta * (A(count) * ob_over_n);
        } else if (mean == o.mean) {
            m2 = A(NAN);
        } else {
            mean = mean + o.mean;
            m2 = A(NAN);
        }
        count = n;
    }
    __device__ __forceinline__ WelfordState shfl_xor(int delta) const {
        return {shfl_xor_val(count, delta),
                shfl_xor_val(mean, delta),
                shfl_xor_val(m2, delta)};
    }
};

// ---------- Monoid 2: Online LogSumExp (m, s) ----------
template <class A>
struct LseState {
    A m;
    A s;

    __device__ __forceinline__ static LseState identity() {
        return {A(-INFINITY), A(0)};
    }
    __device__ __forceinline__ void update(A v) {
        if (isnan(v) || isnan(m)) {
            m = A(NAN);
            s = A(NAN);
        } else if (isinf(v) && v < A(0)) {
            // -inf adds zero mass
        } else if (s == A(0) && isinf(m) && m < A(0)) {
            m = v;
            s = A(1);
        } else if (v == m) {
            s += A(1);
        } else if (v > m) {
            if (isinf(v)) {
                m = v;
                s = A(1);
            } else {
                s = A(1) + s * exp(m - v);
                m = v;
            }
        } else if (!isinf(m)) {
            s += exp(v - m);
        }
    }
    __device__ __forceinline__ void merge(const LseState& o) {
        if (o.s == A(0) && isinf(o.m) && o.m < A(0)) return;
        if (s == A(0) && isinf(m) && m < A(0)) { *this = o; return; }
        if (isnan(m) || isnan(o.m)) { m = A(NAN); s = A(NAN); return; }
        if (m == o.m) {
            s += o.s;
            return;
        }
        if (o.m > m) {
            if (isinf(o.m)) {
                m = o.m;
                s = o.s;
            } else {
                s = o.s + s * exp(m - o.m);
                m = o.m;
            }
        } else if (!isinf(m)) {
            s = s + o.s * exp(o.m - m);
        }
    }
    __device__ __forceinline__ LseState shfl_xor(int delta) const {
        return {shfl_xor_val(m, delta), shfl_xor_val(s, delta)};
    }
};

// ---------- Monoid 3: ArgMax / ArgMin (val, int64_t idx) ----------
template <class A, bool IsMin>
struct ArgState {
    A val;
    int64_t idx;

    __device__ __forceinline__ static ArgState identity() {
        return {A(0), -1};
    }
    __device__ __forceinline__ void merge(const ArgState& o) {
        if (o.idx < 0) return;
        if (idx < 0) { *this = o; return; }
        const bool a_nan = is_nan_dev(val);
        const bool b_nan = is_nan_dev(o.val);
        if (a_nan || b_nan) {
            if (a_nan && b_nan) {
                if (o.idx < idx) { val = o.val; idx = o.idx; }
            } else if (b_nan) {
                val = o.val; idx = o.idx;
            }
            return;
        }
        const bool better = IsMin ? (o.val < val) : (o.val > val);
        if (better || (o.val == val && o.idx < idx)) {
            val = o.val;
            idx = o.idx;
        }
    }
    __device__ __forceinline__ ArgState shfl_xor(int delta) const {
        return {shfl_xor_val(val, delta), shfl_xor_val(idx, delta)};
    }
};

template <class State>
__device__ __forceinline__ State warp_reduce_state(State st) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        State peer = st.shfl_xor(d);
        st.merge(peer);
    }
    return st;
}

template <class State>
__device__ __forceinline__ State block_reduce_state(State st, State* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    st = warp_reduce_state(st);
    if (nwarps == 1) return st;
    if (lane == 0) smem[warp] = st;
    __syncthreads();
    if (warp == 0) {
        st = (lane < nwarps) ? smem[lane] : State::identity();
        st = warp_reduce_state(st);
    }
    __syncthreads();
    return st;
}

template <class State>
__device__ __forceinline__ State reduce_strided_tile(State st, State* smem) {
    const int cols = blockDim.x;
    for (int d = 16; d >= cols; d >>= 1) {
        State peer = st.shfl_xor(d);
        st.merge(peer);
    }
    const int warps = (cols * blockDim.y) >> 5;
    if (warps == 1) return st;
    const int tid = threadIdx.y * cols + threadIdx.x;
    if ((tid & 31) < cols) smem[tid] = st;
    __syncthreads();
    if (threadIdx.y == 0) {
        st = smem[threadIdx.x];
        for (int w = 1; w < warps; ++w)
            st.merge(smem[32 * w + threadIdx.x]);
    }
    __syncthreads();
    return st;
}

// ---------- Finalizers ----------
template <class T, class A>
__device__ __forceinline__ void write_welford(T* out0, T* out1, int64_t dst,
                                              const WelfordState<A>& st,
                                              int64_t dim_size, bool unbiased) {
    if (dim_size == 0) {
        out0[dst] = from_acc<T>(A(NAN));
        out1[dst] = from_acc<T>(A(NAN));
        return;
    }
    out0[dst] = from_acc<T>(st.mean);
    const int64_t denom = dim_size - (unbiased ? 1 : 0);
    out1[dst] = denom <= 0 ? from_acc<T>(A(NAN)) : from_acc<T>(st.m2 / A(denom));
}

template <class T, class A>
__device__ __forceinline__ void write_lse(T* out0, T* out1, int64_t dst,
                                          const LseState<A>& st, int64_t dim_size) {
    if (dim_size == 0) {
        out0[dst] = from_acc<T>(A(-INFINITY));
        out1[dst] = from_acc<T>(A(-INFINITY));
        return;
    }
    out0[dst] = from_acc<T>(st.m);
    if (isnan(st.m) || isnan(st.s)) {
        out1[dst] = from_acc<T>(A(NAN));
    } else if (st.s == A(0) && isinf(st.m) && st.m < A(0)) {
        out1[dst] = from_acc<T>(A(-INFINITY));
    } else if (isinf(st.m) && st.m > A(0)) {
        out1[dst] = from_acc<T>(st.m);
    } else {
        out1[dst] = from_acc<T>(st.m + log(st.s));
    }
}

// ---------- Contiguous (inner == 1) Kernels ----------
template <class T, int K, bool IsLse, bool WarpPerRow>
__global__ void tuple_float_contig_kernel(
        const T* __restrict__ x, T* __restrict__ out0, T* __restrict__ out1,
        int64_t rows, int64_t width, bool unbiased) {
    using A = typename TupleAccType<T>::type;
    using State = typename std::conditional<IsLse, LseState<A>, WelfordState<A>>::type;
    using Vec = TPack<T, K>;
    __shared__ State smem[32];

    const int64_t vec_w = width / K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int step = WarpPerRow ? 32 : blockDim.x;
    const int tid = WarpPerRow ? lane : threadIdx.x;
    const int rows_per_blk = WarpPerRow ? (blockDim.x >> 5) : 1;

    for (int64_t row = int64_t(blockIdx.x) * rows_per_blk + (WarpPerRow ? warp : 0);
         row < rows; row += int64_t(gridDim.x) * rows_per_blk) {
        State st = State::identity();
        const T* row_ptr = x + row * width;
        if constexpr (K > 1) {
            const Vec* vptr = reinterpret_cast<const Vec*>(row_ptr);
            for (int64_t j = tid; j < vec_w; j += step) {
                Vec pk = vptr[j];
                #pragma unroll
                for (int l = 0; l < K; ++l) st.update(to_acc(pk.v[l]));
            }
        } else {
            for (int64_t j = tid; j < width; j += step)
                st.update(to_acc(row_ptr[j]));
        }
        if constexpr (WarpPerRow) {
            st = warp_reduce_state(st);
            if (lane == 0) {
                if constexpr (IsLse) write_lse<T, A>(out0, out1, row, st, width);
                else write_welford<T, A>(out0, out1, row, st, width, unbiased);
            }
        } else {
            st = block_reduce_state(st, smem);
            if (threadIdx.x == 0) {
                if constexpr (IsLse) write_lse<T, A>(out0, out1, row, st, width);
                else write_welford<T, A>(out0, out1, row, st, width, unbiased);
            }
        }
    }
}

template <class T, int K, bool IsMin, bool WarpPerRow>
__global__ void tuple_arg_contig_kernel(
        const T* __restrict__ x, T* __restrict__ out_val, int64_t* __restrict__ out_idx,
        int64_t rows, int64_t width) {
    using A = typename TupleAccType<T>::type;
    using State = ArgState<A, IsMin>;
    using Vec = TPack<T, K>;
    __shared__ State smem[32];

    const int64_t vec_w = width / K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int step = WarpPerRow ? 32 : blockDim.x;
    const int tid = WarpPerRow ? lane : threadIdx.x;
    const int rows_per_blk = WarpPerRow ? (blockDim.x >> 5) : 1;

    for (int64_t row = int64_t(blockIdx.x) * rows_per_blk + (WarpPerRow ? warp : 0);
         row < rows; row += int64_t(gridDim.x) * rows_per_blk) {
        State st = State::identity();
        const T* row_ptr = x + row * width;
        if constexpr (K > 1) {
            const Vec* vptr = reinterpret_cast<const Vec*>(row_ptr);
            for (int64_t j = tid; j < vec_w; j += step) {
                Vec pk = vptr[j];
                const int64_t base_idx = j * K;
                #pragma unroll
                for (int l = 0; l < K; ++l)
                    st.merge({to_acc(pk.v[l]), base_idx + l});
            }
        } else {
            for (int64_t j = tid; j < width; j += step)
                st.merge({to_acc(row_ptr[j]), j});
        }
        if constexpr (WarpPerRow) {
            st = warp_reduce_state(st);
            if (lane == 0) {
                out_val[row] = from_acc<T>(st.val);
                out_idx[row] = st.idx;
            }
        } else {
            st = block_reduce_state(st, smem);
            if (threadIdx.x == 0) {
                out_val[row] = from_acc<T>(st.val);
                out_idx[row] = st.idx;
            }
        }
    }
}

// ---------- Strided (inner > 1) Kernels ----------
template <class T, bool IsLse>
__global__ void tuple_float_strided_kernel(
        const T* __restrict__ x, T* __restrict__ out0, T* __restrict__ out1,
        int64_t outer, int64_t dim_size, int64_t inner, bool unbiased) {
    using A = typename TupleAccType<T>::type;
    using State = typename std::conditional<IsLse, LseState<A>, WelfordState<A>>::type;
    __shared__ State smem[256];

    const int64_t tiles = (inner + blockDim.x - 1) / blockDim.x;
    for (int64_t tile = blockIdx.x; tile < outer * tiles; tile += gridDim.x) {
        const int64_t o = tile / tiles;
        const int64_t c = (tile % tiles) * blockDim.x + threadIdx.x;
        const bool active = c < inner;
        State st = State::identity();
        if (active) {
            const int64_t base = o * dim_size * inner + c;
            for (int64_t r = threadIdx.y; r < dim_size; r += blockDim.y)
                st.update(to_acc(x[base + r * inner]));
        }
        st = reduce_strided_tile(st, smem);
        if (active && threadIdx.y == 0) {
            const int64_t dst = o * inner + c;
            if constexpr (IsLse) write_lse<T, A>(out0, out1, dst, st, dim_size);
            else write_welford<T, A>(out0, out1, dst, st, dim_size, unbiased);
        }
    }
}

template <class T, bool IsMin>
__global__ void tuple_arg_strided_kernel(
        const T* __restrict__ x, T* __restrict__ out_val, int64_t* __restrict__ out_idx,
        int64_t outer, int64_t dim_size, int64_t inner) {
    using A = typename TupleAccType<T>::type;
    using State = ArgState<A, IsMin>;
    __shared__ State smem[256];

    const int64_t tiles = (inner + blockDim.x - 1) / blockDim.x;
    for (int64_t tile = blockIdx.x; tile < outer * tiles; tile += gridDim.x) {
        const int64_t o = tile / tiles;
        const int64_t c = (tile % tiles) * blockDim.x + threadIdx.x;
        const bool active = c < inner;
        State st = State::identity();
        if (active) {
            const int64_t base = o * dim_size * inner + c;
            for (int64_t r = threadIdx.y; r < dim_size; r += blockDim.y)
                st.merge({to_acc(x[base + r * inner]), r});
        }
        st = reduce_strided_tile(st, smem);
        if (active && threadIdx.y == 0) {
            const int64_t dst = o * inner + c;
            out_val[dst] = from_acc<T>(st.val);
            out_idx[dst] = st.idx;
        }
    }
}

// ---------- Backward Kernels ----------
template <class T>
__global__ void tuple_welford_bwd_mean_kernel(
        const T* __restrict__ dmean, T* __restrict__ dx,
        int64_t outer, int64_t dim_size, int64_t inner) {
    using A = typename TupleAccType<T>::type;
    const int64_t total = outer * dim_size * inner;
    const A inv_n = A(1) / A(dim_size);
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t c = idx % inner;
        const int64_t o = idx / (dim_size * inner);
        dx[idx] = from_acc<T>(to_acc(dmean[o * inner + c]) * inv_n);
    }
}

template <class T>
__global__ void tuple_welford_bwd_var_kernel(
        const T* __restrict__ dvar, const T* __restrict__ x, const T* __restrict__ mean,
        T* __restrict__ dx, int64_t outer, int64_t dim_size, int64_t inner, bool unbiased) {
    using A = typename TupleAccType<T>::type;
    const int64_t total = outer * dim_size * inner;
    const int64_t denom = dim_size - (unbiased ? 1 : 0);
    const A scale = denom > 0 ? (A(2) / A(denom)) : A(NAN);
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t c = idx % inner;
        const int64_t o = idx / (dim_size * inner);
        const int64_t s = o * inner + c;
        dx[idx] = denom > 0
            ? from_acc<T>(to_acc(dvar[s]) * scale * (to_acc(x[idx]) - to_acc(mean[s])))
            : from_acc<T>(A(NAN));
    }
}

template <class T>
__global__ void tuple_lse_bwd_lse_kernel(
        const T* __restrict__ dlse, const T* __restrict__ x, const T* __restrict__ lse,
        T* __restrict__ dx, int64_t outer, int64_t dim_size, int64_t inner) {
    using A = typename TupleAccType<T>::type;
    const int64_t total = outer * dim_size * inner;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += int64_t(gridDim.x) * blockDim.x) {
        const int64_t c = idx % inner;
        const int64_t o = idx / (dim_size * inner);
        const int64_t s = o * inner + c;
        dx[idx] = from_acc<T>(exp(to_acc(x[idx]) - to_acc(lse[s])) * to_acc(dlse[s]));
    }
}

template <class T>
__global__ void tuple_lse_bwd_max_kernel(
        const T* __restrict__ dmax, const T* __restrict__ x, const T* __restrict__ max_val,
        T* __restrict__ dx, int64_t outer, int64_t dim_size, int64_t inner) {
    using A = typename TupleAccType<T>::type;
    __shared__ int64_t smem[256];
    const int64_t tiles = (inner + blockDim.x - 1) / blockDim.x;
    for (int64_t tile = blockIdx.x; tile < outer * tiles; tile += gridDim.x) {
        const int64_t o = tile / tiles;
        const int64_t c = (tile % tiles) * blockDim.x + threadIdx.x;
        const bool active = c < inner;
        const int64_t s = o * inner + c;
        const int64_t base = o * dim_size * inner + c;
        const A best = active ? to_acc(max_val[s]) : A(0);
        const A up = active ? to_acc(dmax[s]) : A(0);
        auto wins = [best](A v) {
            return v == best || (isnan(v) && isnan(best));
        };
        int64_t cnt = 0;
        if (active) {
            for (int64_t r = threadIdx.y; r < dim_size; r += blockDim.y)
                cnt += wins(to_acc(x[base + r * inner])) ? 1 : 0;
        }
        const int cols = blockDim.x;
        for (int d = 16; d >= cols; d >>= 1)
            cnt += shfl_xor_val(cnt, d);
        const int warps = (cols * blockDim.y) >> 5;
        if (warps > 1) {
            const int tid = threadIdx.y * cols + threadIdx.x;
            if ((tid & 31) < cols) smem[tid] = cnt;
            __syncthreads();
            cnt = smem[threadIdx.x];
            for (int w = 1; w < warps; ++w)
                cnt += smem[32 * w + threadIdx.x];
            __syncthreads();
        }
        if (active) {
            const A g = cnt > 0 ? (up / A(cnt)) : A(0);
            for (int64_t r = threadIdx.y; r < dim_size; r += blockDim.y) {
                const int64_t idx = base + r * inner;
                dx[idx] = wins(to_acc(x[idx])) ? from_acc<T>(g) : from_acc<T>(A(0));
            }
        }
    }
}

template <class T>
__global__ void tuple_arg_bwd_scatter_kernel(
        const T* __restrict__ dval, const int64_t* __restrict__ indices,
        T* __restrict__ dx, int64_t outer, int64_t dim_size, int64_t inner) {
    const int64_t slices = outer * inner;
    for (int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         s < slices; s += int64_t(gridDim.x) * blockDim.x) {
        const int64_t o = s / inner;
        const int64_t c = s % inner;
        const int64_t win = indices[s];
        if (win >= 0 && win < dim_size)
            dx[(o * dim_size + win) * inner + c] = dval[s];
    }
}

// ---------- Dispatch helpers ----------
static inline dim3 strided_block(int64_t outer, int64_t dim_size, int64_t inner, int64_t& blocks) {
    int cols = 1;
    while (cols < 32 && cols < inner) cols <<= 1;
    while (cols > 4 && outer * ((inner + cols - 1) / cols) < 256) cols >>= 1;
    blocks = outer * ((inner + cols - 1) / cols);
    int threads = (dim_size <= 32 && blocks >= 512) ? 32 : 256;
    if (threads < cols) threads = cols;
    return dim3(cols, threads / cols);
}

template <class T, bool IsLse>
void launch_float_fwd(const void* x, void* out0, void* out1,
                      int64_t outer, int64_t dim_size, int64_t inner, bool unbiased) {
    cudaStream_t stream = fast_ops_stream();
    const T* xp = static_cast<const T*>(x);
    T* o0 = static_cast<T*>(out0);
    T* o1 = static_cast<T*>(out1);
    if (inner == 1) {
        constexpr int K = 16 / sizeof(T);
        const bool vec = (K > 1) && (dim_size >= K) && (dim_size % K == 0) && is_aligned16(x);
        const bool warp_row = (outer >= 32 && dim_size <= 256) || (dim_size <= 64);
        if (warp_row) {
            constexpr int threads = 256;
            const int64_t blks = (outer + 7) / 8;
            if (vec)
                tuple_float_contig_kernel<T, K, IsLse, true><<<grid_blocks(blks, 1), threads, 0, stream>>>(xp, o0, o1, outer, dim_size, unbiased);
            else
                tuple_float_contig_kernel<T, 1, IsLse, true><<<grid_blocks(blks, 1), threads, 0, stream>>>(xp, o0, o1, outer, dim_size, unbiased);
        } else {
            constexpr int threads = 256;
            if (vec)
                tuple_float_contig_kernel<T, K, IsLse, false><<<grid_blocks(outer, 1), threads, 0, stream>>>(xp, o0, o1, outer, dim_size, unbiased);
            else
                tuple_float_contig_kernel<T, 1, IsLse, false><<<grid_blocks(outer, 1), threads, 0, stream>>>(xp, o0, o1, outer, dim_size, unbiased);
        }
    } else {
        int64_t blocks = 1;
        dim3 blk = strided_block(outer, dim_size, inner, blocks);
        tuple_float_strided_kernel<T, IsLse><<<grid_blocks(blocks, 1), blk, 0, stream>>>(
            xp, o0, o1, outer, dim_size, inner, unbiased);
    }
    checkCudaErrors(cudaGetLastError());
}

template <class T, bool IsMin>
void launch_arg_fwd(const void* x, void* out_val, void* out_idx,
                    int64_t outer, int64_t dim_size, int64_t inner) {
    cudaStream_t stream = fast_ops_stream();
    const T* xp = static_cast<const T*>(x);
    T* vp = static_cast<T*>(out_val);
    int64_t* ip = static_cast<int64_t*>(out_idx);
    if (inner == 1) {
        constexpr int K = (sizeof(T) <= 8) ? (16 / sizeof(T)) : 1;
        const bool vec = (K > 1) && (dim_size >= K) && (dim_size % K == 0) && is_aligned16(x);
        const bool warp_row = (outer >= 32 && dim_size <= 256) || (dim_size <= 64);
        if (warp_row) {
            constexpr int threads = 256;
            const int64_t blks = (outer + 7) / 8;
            if (vec)
                tuple_arg_contig_kernel<T, K, IsMin, true><<<grid_blocks(blks, 1), threads, 0, stream>>>(xp, vp, ip, outer, dim_size);
            else
                tuple_arg_contig_kernel<T, 1, IsMin, true><<<grid_blocks(blks, 1), threads, 0, stream>>>(xp, vp, ip, outer, dim_size);
        } else {
            constexpr int threads = 256;
            if (vec)
                tuple_arg_contig_kernel<T, K, IsMin, false><<<grid_blocks(outer, 1), threads, 0, stream>>>(xp, vp, ip, outer, dim_size);
            else
                tuple_arg_contig_kernel<T, 1, IsMin, false><<<grid_blocks(outer, 1), threads, 0, stream>>>(xp, vp, ip, outer, dim_size);
        }
    } else {
        int64_t blocks = 1;
        dim3 blk = strided_block(outer, dim_size, inner, blocks);
        tuple_arg_strided_kernel<T, IsMin><<<grid_blocks(blocks, 1), blk, 0, stream>>>(
            xp, vp, ip, outer, dim_size, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

template <class T>
void launch_float_bwd(const void* dout, const void* saved0, const void* saved1, void* dx,
                      int64_t outer, int64_t dim_size, int64_t inner,
                      int mode, int out_slot, bool unbiased) {
    cudaStream_t stream = fast_ops_stream();
    const int64_t total = outer * dim_size * inner;
    if (total == 0) return;
    const T* dp = static_cast<const T*>(dout);
    T* dxp = static_cast<T*>(dx);
    if (mode == TupleWelford) {
        if (out_slot == 0) {
            tuple_welford_bwd_mean_kernel<T><<<grid_blocks(total, 256), 256, 0, stream>>>(
                dp, dxp, outer, dim_size, inner);
        } else {
            tuple_welford_bwd_var_kernel<T><<<grid_blocks(total, 256), 256, 0, stream>>>(
                dp, static_cast<const T*>(saved0), static_cast<const T*>(saved1),
                dxp, outer, dim_size, inner, unbiased);
        }
    } else if (mode == TupleLogSumExp) {
        if (out_slot == 1) {
            tuple_lse_bwd_lse_kernel<T><<<grid_blocks(total, 256), 256, 0, stream>>>(
                dp, static_cast<const T*>(saved0), static_cast<const T*>(saved1),
                dxp, outer, dim_size, inner);
        } else {
            int64_t blocks = 1;
            dim3 blk = strided_block(outer, dim_size, inner, blocks);
            tuple_lse_bwd_max_kernel<T><<<grid_blocks(blocks, 1), blk, 0, stream>>>(
                dp, static_cast<const T*>(saved0), static_cast<const T*>(saved1),
                dxp, outer, dim_size, inner);
        }
    } else {
        checkCudaErrors(cudaMemsetAsync(dxp, 0, size_t(total) * sizeof(T), stream));
        const int64_t slices = outer * inner;
        tuple_arg_bwd_scatter_kernel<T><<<grid_blocks(slices, 256), 256, 0, stream>>>(
            dp, static_cast<const int64_t*>(saved0), dxp, outer, dim_size, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace

void cuda_fast_tuple_reduce_fwd(
        const void* x, void* out0, void* out1,
        int64_t outer, int64_t dim_size, int64_t inner,
        int dtype, int mode, bool unbiased) {
    if (outer == 0 || inner == 0) return;
    if (mode == TupleWelford) {
        switch (dtype) {
            case 0: return launch_float_fwd<float, false>(x, out0, out1, outer, dim_size, inner, unbiased);
            case 1: return launch_float_fwd<__half, false>(x, out0, out1, outer, dim_size, inner, unbiased);
            case 2: return launch_float_fwd<__nv_bfloat16, false>(x, out0, out1, outer, dim_size, inner, unbiased);
            case 3: return launch_float_fwd<double, false>(x, out0, out1, outer, dim_size, inner, unbiased);
            default: return;
        }
    }
    if (mode == TupleLogSumExp) {
        switch (dtype) {
            case 0: return launch_float_fwd<float, true>(x, out0, out1, outer, dim_size, inner, false);
            case 1: return launch_float_fwd<__half, true>(x, out0, out1, outer, dim_size, inner, false);
            case 2: return launch_float_fwd<__nv_bfloat16, true>(x, out0, out1, outer, dim_size, inner, false);
            case 3: return launch_float_fwd<double, true>(x, out0, out1, outer, dim_size, inner, false);
            default: return;
        }
    }
    auto dispatch_arg = [&](auto tag) {
        constexpr bool is_min = decltype(tag)::value;
        switch (dtype) {
            case 0: return launch_arg_fwd<float, is_min>(x, out0, out1, outer, dim_size, inner);
            case 1: return launch_arg_fwd<__half, is_min>(x, out0, out1, outer, dim_size, inner);
            case 2: return launch_arg_fwd<__nv_bfloat16, is_min>(x, out0, out1, outer, dim_size, inner);
            case 3: return launch_arg_fwd<double, is_min>(x, out0, out1, outer, dim_size, inner);
            case 4: return launch_arg_fwd<int8_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 5: return launch_arg_fwd<uint8_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 6: return launch_arg_fwd<int16_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 7: return launch_arg_fwd<uint16_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 8: return launch_arg_fwd<int32_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 9: return launch_arg_fwd<uint32_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 10: return launch_arg_fwd<int64_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 11: return launch_arg_fwd<uint64_t, is_min>(x, out0, out1, outer, dim_size, inner);
            case 12: return launch_arg_fwd<uint8_t, is_min>(x, out0, out1, outer, dim_size, inner);
            default: return;
        }
    };
    if (mode == TupleArgMin) dispatch_arg(std::true_type{});
    else dispatch_arg(std::false_type{});
}

void cuda_fast_tuple_reduce_bwd(
        const void* dout, const void* saved0, const void* saved1, void* dx,
        int64_t outer, int64_t dim_size, int64_t inner,
        int dtype, int mode, int out_slot, bool unbiased) {
    switch (dtype) {
        case 0: return launch_float_bwd<float>(dout, saved0, saved1, dx, outer, dim_size, inner, mode, out_slot, unbiased);
        case 1: return launch_float_bwd<__half>(dout, saved0, saved1, dx, outer, dim_size, inner, mode, out_slot, unbiased);
        case 2: return launch_float_bwd<__nv_bfloat16>(dout, saved0, saved1, dx, outer, dim_size, inner, mode, out_slot, unbiased);
        case 3: return launch_float_bwd<double>(dout, saved0, saved1, dx, outer, dim_size, inner, mode, out_slot, unbiased);
        default: return;
    }
}

} // namespace jittor
