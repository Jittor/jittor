// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Xiangli Li <1905692338@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "cub_where_op.h"
#ifdef JIT_cuda
#include "core/executor.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include <cuda_runtime.h>
#include "helper_cuda.h"
#include <assert.h>
#include <cub/cub.cuh>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif

namespace jittor {

#ifndef JIT
CubWhereOp::CubWhereOp(Var* cond, NanoString dtype) : cond(cond) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    auto ndim = cond->shape.size();
    outs.reset(new Var*[ndim]);
    for (uint i=0; i<ndim; i++)
        outs[i] = create_output(nullptr, dtype);
}

void CubWhereOp::infer_shape() {
    auto ndim = cond->shape.size();
    auto num = -std::abs(cond->num);
    for (uint i=0; i<ndim; i++)
        outs[i]->set_shape({num});
}

void CubWhereOp::jit_prepare(JK& jk) {
    jk << "«Ti:" << cond->dtype();
    jk << "«To:" << outs[0]->dtype();
    jk << "«NDIM=" << JK::hex(cond->shape.size());
}

#else // JIT
#ifdef JIT_cuda

template<typename T>
struct NonZeroOp
{
    __host__ __device__ __forceinline__ bool operator()(const T& a) const {
      return (a!=T(0));
    }
};

__global__ static void where_kernel(
    int64 n, 
    To* input
    @for(i, 0, NDIM, 1, ,index_t shape_@i, To* out_@i)
) {
    int64 tid = int64(threadIdx.x) + int64(blockIdx.x) * blockDim.x;
    int64 tnum = int64(gridDim.x) * blockDim.x;
    for (int64 i=tid; i<n; i+=tnum) {
        To x = input[i];
        @for(j, NDIM-1, 0, -1, 
            To i@j = x % shape_@j;
            out_@j[i] = i@j;
            x /= shape_@j;
        )
        out_0[i] = x;
        (void)shape_0;
    }
}

template <int BLOCK_THREADS>
__global__ static void where_small_block_kernel(
    const Ti* __restrict__ cond,
    int64 n,
    To* __restrict__ num_nonzeros
    @for(i, 0, NDIM, 1, ,index_t shape_@i, To* out_@i)
) {
    typedef cub::BlockScan<int, BLOCK_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage;
    int running = 0;
    for (int64 base = 0; base < n; base += BLOCK_THREADS) {
        int64 idx = base + threadIdx.x;
        int flag = (idx < n && cond[idx] != Ti(0)) ? 1 : 0;
        int offset = 0;
        int block_total = 0;
        BlockScan(temp_storage).ExclusiveSum(flag, offset, block_total);
        if (flag) {
            int pos = running + offset;
            To x = (To)idx;
            @for(j, NDIM-1, 0, -1,
                To i@j = x % shape_@j;
                out_@j[pos] = i@j;
                x /= shape_@j;
            )
            out_0[pos] = x;
            (void)shape_0;
        }
        running += block_total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *num_nonzeros = (To)running;
    }
}

void CubWhereOp::jit_run(){
    // Every count here is int64 because `To` is (an index is int64, like
    // torch's). It used to be `int`/`index_t`, which was invisible while To was
    // int32 and would have silently truncated the nonzero count once it was
    // not -- and `std::min(1024, num_nonzeros_h)` would not even compile.
    int64 N = cond->num;
    if (N == 0) {
        @for(i, 0, NDIM, outs[@i]->set_shape({0});)
        return;
    }
    size_t num_nonzeros_allocation;
    auto num_nonzeros = runtime_executor().temp_allocator->alloc(sizeof(To), num_nonzeros_allocation);
    if (N <= 8192) {
        where_small_block_kernel<256><<<1, 256>>>(
            cond->ptr<Ti>(), N, (To*)num_nonzeros
            @for(i, 0, NDIM, 1, , cond->shape[@i], outs[@i]->ptr<To>())
        );
        To num_nonzeros_h;
        backend_copy(&num_nonzeros_h, {BackendId::Cpu, 0}, num_nonzeros,
                     {accelerator_backend_id(), current_device()}, sizeof(To));
        @for(i, 0, NDIM, outs[@i]->set_shape({(int64)num_nonzeros_h});)
        runtime_executor().temp_allocator->free(num_nonzeros, sizeof(To), num_nonzeros_allocation);
        return;
    }
    size_t temp_storage_bytes=0;

    size_t temp_storage_allocation;
    void* temp_storage;
    
    To* out_temp = outs[0]->ptr<To>();

    thrust::counting_iterator<To> counting_itr(0);
    auto itr = thrust::make_transform_iterator(cond->ptr<Ti>(), NonZeroOp<Ti>());
    temp_storage_bytes = 0;
    checkCudaErrors(cub::DeviceSelect::Flagged(nullptr, temp_storage_bytes, counting_itr, itr, out_temp, (To*)num_nonzeros, N));
    temp_storage = runtime_executor().temp_allocator->alloc(temp_storage_bytes, temp_storage_allocation);
    checkCudaErrors(cub::DeviceSelect::Flagged(temp_storage, temp_storage_bytes, counting_itr, itr,out_temp, (To*)num_nonzeros, N));
    runtime_executor().temp_allocator->free(temp_storage, temp_storage_bytes, temp_storage_allocation);

    To num_nonzeros_h;
    backend_copy(&num_nonzeros_h, {BackendId::Cpu, 0}, num_nonzeros,
                 {accelerator_backend_id(), current_device()}, sizeof(To));
    @for(i, 0, NDIM, outs[@i]->set_shape({(int64)num_nonzeros_h});)

    if (num_nonzeros_h > 0 && NDIM > 1) {
        int thread_num = (int)std::min((int64)1024, (int64)num_nonzeros_h);
        // Cap the grid instead of asking for one block per 1024 outputs: the
        // kernel is a grid-stride loop, and a count that no longer fits an int
        // would otherwise ask for a grid CUDA cannot launch.
        int block_num = (int)std::min((int64)65535,
            std::max((int64)1, (int64)num_nonzeros_h/1024));
        where_kernel<<<block_num, thread_num>>>(
            (int64)num_nonzeros_h, 
            out_temp
            @for(i, 0, NDIM, 1, , cond->shape[@i], outs[@i]->ptr<To>())
        );
    }
    // sizeof(To), matching the alloc above. It said sizeof(int), which was the
    // same number only while To was int32.
    runtime_executor().temp_allocator->free(num_nonzeros, sizeof(To), num_nonzeros_allocation);
    
}
#endif
#endif // JIT

} // jittor
