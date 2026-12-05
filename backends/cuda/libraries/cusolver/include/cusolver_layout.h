// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
// Moving matrices between Jittor's row-major buffers and the column-major
// ones cuSOLVER works in, on the op's stream. Only the JIT units, which nvcc
// compiles, include the kernels.
#ifdef JIT_cuda
#include <cuComplex.h>
#include "core/common.h"

namespace jittor {

template <class T> __host__ __device__ inline T cusolver_one();
template <> __host__ __device__ inline float cusolver_one<float>() { return 1.f; }
template <> __host__ __device__ inline double cusolver_one<double>() { return 1.; }
template <> __host__ __device__ inline cuComplex cusolver_one<cuComplex>() { return make_cuComplex(1.f, 0.f); }
template <> __host__ __device__ inline cuDoubleComplex cusolver_one<cuDoubleComplex>() {
    return make_cuDoubleComplex(1., 0.);
}

template <class T> __host__ __device__ inline T cusolver_conj(T v) { return v; }
template <> __host__ __device__ inline cuComplex cusolver_conj<cuComplex>(cuComplex v) {
    return cuConjf(v);
}
template <> __host__ __device__ inline cuDoubleComplex cusolver_conj<cuDoubleComplex>(cuDoubleComplex v) {
    return cuConj(v);
}

template <class Tc, class Tr> __host__ __device__ inline Tc cusolver_from_real(Tr v);
template <> __host__ __device__ inline float cusolver_from_real<float, float>(float v) { return v; }
template <> __host__ __device__ inline double cusolver_from_real<double, double>(double v) { return v; }
template <> __host__ __device__ inline cuComplex cusolver_from_real<cuComplex, float>(float v) {
    return make_cuComplex(v, 0.f);
}
template <> __host__ __device__ inline cuDoubleComplex cusolver_from_real<cuDoubleComplex, double>(double v) {
    return make_cuDoubleComplex(v, 0.);
}

// dst(i, j) = (conj ? conj(src(i, j)) : src(i, j)) for a rows x cols matrix,
// each addressed by its own row and column strides; tri_mode: 0 = full,
// 1 = upper only (zero j < i), 2 = lower only (zero j > i).
template <class T>
__global__ void cusolver_copy2d_ext_kernel(int64 rows, int64 cols,
                                           const T* __restrict__ src, int64 src_rs, int64 src_cs,
                                           T* __restrict__ dst, int64 dst_rs, int64 dst_cs,
                                           int tri_mode, bool do_conj) {
    int64 total = rows * cols;
    for (int64 idx = blockIdx.x * (int64)blockDim.x + threadIdx.x; idx < total;
         idx += (int64)blockDim.x * gridDim.x) {
        int64 i = idx / cols, j = idx - i * cols;
        bool zero = (tri_mode == 1 && j < i) || (tri_mode == 2 && j > i);
        if (zero) {
            dst[i * dst_rs + j * dst_cs] = T();
        } else {
            T val = src[i * src_rs + j * src_cs];
            dst[i * dst_rs + j * dst_cs] = do_conj ? cusolver_conj<T>(val) : val;
        }
    }
}

template <class T>
inline void cusolver_copy2d_ext(int64 rows, int64 cols, const T* src, int64 src_rs, int64 src_cs,
                                T* dst, int64 dst_rs, int64 dst_cs, int tri_mode, bool do_conj,
                                cudaStream_t stream) {
    int64 total = rows * cols;
    if (!total) return;
    int threads = 256;
    int64 blocks = (total + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    cusolver_copy2d_ext_kernel<T><<<(unsigned)blocks, threads, 0, stream>>>(
        rows, cols, src, src_rs, src_cs, dst, dst_rs, dst_cs, tri_mode, do_conj);
    checkCudaErrors(cudaGetLastError());
}

template <class T>
inline void cusolver_copy2d(int64 rows, int64 cols, const T* src, int64 src_rs, int64 src_cs,
                            T* dst, int64 dst_rs, int64 dst_cs, bool upper_only,
                            cudaStream_t stream) {
    cusolver_copy2d_ext<T>(rows, cols, src, src_rs, src_cs, dst, dst_rs, dst_cs,
                           upper_only ? 1 : 0, false, stream);
}

template <class Tc, class Tr>
__global__ void cusolver_real_to_elem_kernel(int64 n, const Tr* __restrict__ src,
                                             Tc* __restrict__ dst) {
    for (int64 idx = blockIdx.x * (int64)blockDim.x + threadIdx.x; idx < n;
         idx += (int64)blockDim.x * gridDim.x) {
        dst[idx] = cusolver_from_real<Tc, Tr>(src[idx]);
    }
}

template <class Tc, class Tr>
inline void cusolver_real_to_elem(int64 n, const Tr* src, Tc* dst, cudaStream_t stream) {
    if (!n) return;
    int threads = 256;
    int64 blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    cusolver_real_to_elem_kernel<Tc, Tr><<<(unsigned)blocks, threads, 0, stream>>>(n, src, dst);
    checkCudaErrors(cudaGetLastError());
}

template <class T>
__global__ void cusolver_identity_kernel(int64 n, T* __restrict__ dst) {
    int64 total = n * n;
    for (int64 idx = blockIdx.x * (int64)blockDim.x + threadIdx.x; idx < total;
         idx += (int64)blockDim.x * gridDim.x)
        dst[idx] = idx % (n + 1) == 0 ? cusolver_one<T>() : T();
}

template <class T>
inline void cusolver_identity(int64 n, T* dst, cudaStream_t stream) {
    int64 total = n * n;
    if (!total) return;
    int threads = 256;
    int64 blocks = (total + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    cusolver_identity_kernel<T><<<(unsigned)blocks, threads, 0, stream>>>(n, dst);
    checkCudaErrors(cudaGetLastError());
}

} // jittor
#endif // JIT_cuda
