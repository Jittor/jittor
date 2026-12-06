#include "ops/composite/where_op.h"
#include "core/var.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include <hip/hip_runtime.h>

namespace jittor {
#ifdef JIT_cuda
namespace {
constexpr int where_threads = 256;

// Stable C-order compaction, with a block-local scan independent of wave size.
// Small and irregular masks also avoid a full-sized prefix-sum workspace.
__global__ static void rocm_where_kernel(
    uint64_t count,
    @for(i, 0, NDIM, 1, uint64_t shape@i, )
    const Ti* condp,
    @for(i, 0, NDIM, 1, To* outs@i@@p, )
    uint64_t* selected_count
) {
    __shared__ unsigned prefixes[where_threads];
    unsigned tid = threadIdx.x;
    uint64_t total = 0;
    for (uint64_t base = 0; base < count; base += where_threads) {
        uint64_t linear = base + tid;
        bool present = linear < count && !!condp[linear];
        prefixes[tid] = present;
        __syncthreads();
        for (int step = 1; step < where_threads; step *= 2) {
            unsigned previous = tid >= step ? prefixes[tid-step] : 0;
            __syncthreads();
            prefixes[tid] += previous;
            __syncthreads();
        }
        if (present) {
            const uint64_t dst = total + prefixes[tid] - 1;
            @for(i, NDIM-1, -1, -1, outs@i@@p[dst] = To(linear % shape@i); linear /= shape@i;)
        }
        total += prefixes[where_threads-1];
        // Every lane must consume the last prefix before the next tile starts.
        __syncthreads();
    }
    if (!tid) *selected_count = total;
}
} // namespace

void WhereOp::jit_run() {
    if (!cond->num) {
        @for(i, 0, NDIM, outs[@i]->set_shape({0});)
        return;
    }
    CHECK(cond->num > 0);
    auto* condp = cond->ptr<Ti>();
    @for(i, 0, NDIM, auto* outs@i@@p = outs[@i]->ptr<To>();)
    Allocation selected(runtime_executor().temp_allocator, sizeof(uint64_t));
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(current_device()));
    rocm_where_kernel<<<1, where_threads, 0, stream>>>(
        uint64_t(cond->num),
        @for(i, 0, NDIM, 1, uint64_t(cond->shape[@i]), )
        condp,
        @for(i, 0, NDIM, 1, outs@i@@p, )
        static_cast<uint64_t*>(selected.ptr));
    CHECK(hipGetLastError() == hipSuccess) << "ROCm where launch failed";
    uint64_t count = 0;
    backend_copy(&count, {BackendId::Cpu, 0}, selected.ptr,
                 {BackendId::Rocm, current_device()}, sizeof(count));
    CHECK(count <= uint64_t(cond->num));
    @for(i, 0, NDIM, outs[@i]->set_shape({int64(count)});)
}
#endif
} // namespace jittor
