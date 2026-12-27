#pragma once
#include "ops/composite/index_bounds.h"
namespace jittor {
struct IndexedStorageLayout {
    int64 shape[16], stride[16];
    const void* indices[16];
    int axes[16], free_axes[16], is64[16];
    int rank, nindex, nfree;
    bool strict_bounds;  // index_copy_ rejects negative indices, advanced indexing wraps them.
    int64 count, row_size;
    int src_axis;     // -1: leading-axis values [rows, *free]; >=0: rank-preserving values [*pre, rows, *post]
    int dst_contig;   // 1 when dst is standard C-contiguous
    int64 outer_size, inner_size, index_rows;
};

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(JIT_cuda)
// `bounded_index` implements Python's negative-index wrapping.  index_copy_
// uses the same kernel layout, but its contract rejects every negative index.
// Keep the strict check here so the JIT fallback has exactly the same behavior
// as the precompiled CUDA kernels.
__device__ __forceinline__ int64 indexed_storage_index(
        int64 v, int64 size, int dim, IndexFault* fault, bool strict_bounds) {
    if (!strict_bounds)
        return ::jittor::bounded_index(v, size, dim, fault);
    if (v >= 0 && v < size)
        return v;
    if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
        fault->index = v;
        fault->size = size;
        __threadfence_system();
        fault->dim = dim;
        __threadfence_system();
    } else {
        printf("[jittor] index %lld is out of bounds for dimension %d "
               "with size %lld\n", (long long)v, dim, (long long)size);
    }
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __builtin_trap();
#else
    __trap();
#endif
    return 0;
}

template<class T>
__global__ void indexed_storage_write_cuda(T* dst, const T* src,
                                      IndexedStorageLayout layout, IndexFault* fault) {
    if (layout.src_axis >= 0) {
        const int axis = layout.src_axis;
        const int64 dst_axis_len = layout.shape[axis];
        const int64 inner = layout.inner_size;
        const int64 rows = layout.index_rows;
        if (layout.dst_contig) {
            constexpr int64 VEC = 16 / (int64)sizeof(T);
            if (VEC > 1 && (inner % VEC) == 0 &&
                (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0) {
                const int64 inner_v = inner / VEC;
                const int64 total_v = layout.outer_size * rows * inner_v;
                uint4* dst_v = reinterpret_cast<uint4*>(dst);
                const uint4* src_v = reinterpret_cast<const uint4*>(src);
                for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
                        linear < total_v; linear += int64(blockDim.x) * gridDim.x) {
                    const int64 iv = linear % inner_v;
                    const int64 tmp = linear / inner_v;
                    const int64 r = tmp % rows;
                    const int64 o = tmp / rows;
                    const int64 idx = layout.is64[0]
                        ? static_cast<const int64*>(layout.indices[0])[r]
                        : static_cast<const int32*>(layout.indices[0])[r];
                    const int64 b = indexed_storage_index(idx, dst_axis_len, axis, fault,
                                                          layout.strict_bounds);
                    dst_v[(o * dst_axis_len + b) * inner_v + iv] = src_v[linear];
                }
                return;
            }
            for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
                    linear < layout.count; linear += int64(blockDim.x) * gridDim.x) {
                const int64 i = linear % inner;
                const int64 tmp = linear / inner;
                const int64 r = tmp % rows;
                const int64 o = tmp / rows;
                const int64 idx = layout.is64[0]
                    ? static_cast<const int64*>(layout.indices[0])[r]
                    : static_cast<const int32*>(layout.indices[0])[r];
                const int64 b = indexed_storage_index(idx, dst_axis_len, axis, fault,
                                                      layout.strict_bounds);
                dst[(o * dst_axis_len + b) * inner + i] = src[linear];
            }
            return;
        }
        for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
                linear < layout.count; linear += int64(blockDim.x) * gridDim.x) {
            int64 i = linear % inner;
            const int64 tmp = linear / inner;
            const int64 r = tmp % rows;
            int64 o = tmp / rows;
            int64 offset = 0;
            for (int d = layout.rank - 1; d > axis; --d) {
                offset += (i % layout.shape[d]) * layout.stride[d];
                i /= layout.shape[d];
            }
            for (int d = axis - 1; d >= 0; --d) {
                offset += (o % layout.shape[d]) * layout.stride[d];
                o /= layout.shape[d];
            }
            const int64 idx = layout.is64[0]
                ? static_cast<const int64*>(layout.indices[0])[r]
                : static_cast<const int32*>(layout.indices[0])[r];
            offset += indexed_storage_index(idx, dst_axis_len, axis, fault,
                                            layout.strict_bounds) * layout.stride[axis];
            dst[offset] = src[linear];
        }
        return;
    }
    for (int64 linear=int64(blockIdx.x)*blockDim.x+threadIdx.x;
            linear<layout.count;linear+=int64(blockDim.x)*gridDim.x) {
        int64 row=linear/layout.row_size, rest=linear%layout.row_size, offset=0;
        for (int d=layout.nfree-1;d>=0;--d) {
            int axis=layout.free_axes[d];
            offset+=(rest%layout.shape[axis])*layout.stride[axis];
            rest/=layout.shape[axis];
        }
        for (int k=0;k<layout.nindex;++k) {
            int axis=layout.axes[k];
            int64 index=layout.is64[k]
                ? static_cast<const int64*>(layout.indices[k])[row]
                : static_cast<const int32*>(layout.indices[k])[row];
            offset+=indexed_storage_index(index,layout.shape[axis],axis,fault,
                                          layout.strict_bounds)*layout.stride[axis];
        }
        dst[offset]=src[linear];
    }
}
#endif
}
