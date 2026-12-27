#pragma once

#ifdef __CUDACC__
// Only positive, live shape products reach a nonempty loop. Zero extents
// can still reach the host launch expression for an empty loop.
inline unsigned jt_cuda_reciprocal(int d) {
    return d > 0 ? 0xffffffffu / unsigned(d) : 0;
}

// m = floor((2^32-1)/d), so 0 < 2^32-md <= d. For n < 2^32 the
// underestimate n/d - nm/2^32 is strictly less than one, even for d=1.
// q*d <= n, so neither the correction nor the remainder can wrap.
__device__ __forceinline__ unsigned jt_cuda_div(unsigned n, unsigned d, unsigned m) {
    const unsigned q = __umulhi(n, m);
    return q + (n - q*d >= d);
}

__device__ __forceinline__ int jt_cuda_div(int n, int d, unsigned m) {
    const unsigned mag = n < 0 ? 0u - unsigned(n) : unsigned(n);
    const unsigned q = jt_cuda_div(mag, unsigned(d), m);
    return n < 0 ? int(0u - q) : int(q);
}

template<class T>
__device__ __forceinline__ T jt_cuda_mod(T n, T d, unsigned m) {
    return n - jt_cuda_div(n, d, m) * d;
}
#endif
