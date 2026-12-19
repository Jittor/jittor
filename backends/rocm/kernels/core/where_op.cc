#include "ops/composite/where_op.h"
#include "core/var.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
@if(NDIM==1,
#if __has_include(<rocprim/device/device_select.hpp>) && __has_include(<rocprim/iterator/counting_iterator.hpp>)
#include <rocprim/device/device_select.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#define JT_ROCM_WHERE_SELECT 1
#endif
)
// Keep the last include unconditional: JIT dtype and shape definitions
// are inserted immediately after it.
#include <hip/hip_runtime.h>

namespace jittor {
#ifdef JIT_cuda
namespace {
constexpr int where_threads = 256;

// Stable C-order compaction, with a block-local scan independent of wave size.
// Small and irregular masks also avoid a full-sized prefix-sum workspace.
__global__ __launch_bounds__(where_threads) static void rocm_where_kernel(
    uint64_t count,
    @for(i, 0, NDIM, 1, uint64_t shape@i, )
    @for(i, 0, NDIM, 1, int64_t stride@i, )
    bool contiguous,
    const Ti* condp,
    @for(i, 0, NDIM, 1, To* outs@i@@p, )
    uint64_t* selected_count
) {
    __shared__ unsigned prefixes[where_threads];
    unsigned tid = threadIdx.x;
    uint64_t total = 0;
    for (uint64_t base = 0; base < count; base += where_threads) {
        uint64_t linear = base + tid;
        bool present = false;
        if (linear < count) {
            if (contiguous) {
                present = !!condp[linear];
            } else {
                uint64_t rem = linear;
                int64_t offset = 0;
                @for(i, NDIM-1, -1, -1, offset += int64_t(rem % shape@i) * stride@i; rem /= shape@i;)
                present = !!condp[offset];
            }
        }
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
            @if(NDIM==1, outs0p[dst] = To(linear);,
                @for(i, NDIM-1, -1, -1, outs@i@@p[dst] = To(linear % shape@i); linear /= shape@i;)
            )
        }
        total += prefixes[where_threads-1];
        // Every lane must consume the last prefix before the next tile starts.
        __syncthreads();
    }
    if (!tid) *selected_count = total;
    return;
}

#ifdef JT_ROCM_WHERE_SELECT
struct WhereNonzero {
    const Ti* mask;
    __device__ bool operator()(uint64_t i) const { return !!mask[i]; }
};
#endif
} // namespace

void WhereOp::jit_run() {
    USER_CHECK(!graph_capture_active())
        << "WhereOp with data-dependent output shape cannot be captured in a device graph";
    if (!cond->num) {
        @for(i, 0, NDIM, outs[@i]->set_shape({0});)
        return;
    }
    CHECK(cond->num > 0);
    const bool contiguous = cond->is_contiguous();
    auto* condp = cond->ptr<Ti>();
    @for(i, 0, NDIM, auto* outs@i@@p = outs[@i]->ptr<To>();)
    Allocation selected(runtime_executor().temp_allocator, sizeof(uint64_t));
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(current_device()));
    auto* count_ptr = static_cast<uint64_t*>(selected.ptr);
#ifdef JT_ROCM_WHERE_SELECT
    // The coordinates of a 1-D mask are just stable selected linear offsets.
    // For large vectors rocPRIM distributes compaction across workgroups;
    // neither a generated iota buffer nor a second coordinates pass is needed.
    if (cond->num >= 4096 && contiguous) {
        const size_t n = cond->num;
        size_t bytes = 0;
        auto ids = rocprim::counting_iterator<uint64_t>(0);
        auto status = rocprim::select(nullptr, bytes, ids, outs0p, count_ptr, n,
                                      WhereNonzero{condp}, stream);
        CHECK(status == hipSuccess) << "ROCm where workspace: " << hipGetErrorString(status);
        Allocation workspace(runtime_executor().temp_allocator, std::max(size_t(1), bytes));
        status = rocprim::select(workspace.ptr, bytes, ids, outs0p, count_ptr, n,
                                 WhereNonzero{condp}, stream);
        CHECK(status == hipSuccess) << "ROCm where select: " << hipGetErrorString(status);
    } else
#endif
    {
        rocm_where_kernel<<<1, where_threads, 0, stream>>>(
            uint64_t(cond->num),
            @for(i, 0, NDIM, 1, uint64_t(cond->shape[@i]), )
            @for(i, 0, NDIM, 1, int64_t(cond->storage_stride(@i)), )
            contiguous,
            condp,
            @for(i, 0, NDIM, 1, outs@i@@p, )
            count_ptr);
        CHECK(hipGetLastError() == hipSuccess) << "ROCm where launch failed";
    }
    uint64_t count = 0;
    backend_copy(&count, {BackendId::Cpu, 0}, selected.ptr,
                 {BackendId::Rocm, current_device()}, sizeof(count));
    CHECK(count <= uint64_t(cond->num));
    @for(i, 0, NDIM, outs[@i]->set_shape({int64(count)});)
}
#endif
} // namespace jittor
