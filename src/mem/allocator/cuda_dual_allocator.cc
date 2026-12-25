// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef HAS_ACCELERATOR
#include "runtime/device.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "core/event_queue.h"

namespace jittor {

// Select raw pools without probing a driver during static initialization.
SFRLAllocator cuda_dual_host_allocator(
    backend_ops(accelerator_backend_id()).allocator(0, BackendMemoryKind::Pinned), 0.3, 1<<28);
SFRLAllocator cuda_dual_device_allocator(
    backend_ops(accelerator_backend_id()).allocator(0, BackendMemoryKind::Device), 0.3, 1<<28);
CudaDualAllocator cuda_dual_allocator;
DelayFree delay_free;

namespace cuda_dual_local {

std::mutex allocations_mutex;
list<Allocation> allocations;

static void free_caller() {
    list<Allocation> to_free;
    {
        std::lock_guard<std::mutex> guard(allocations_mutex);
        if (allocations.empty()) return;
        to_free.splice(to_free.end(), allocations, allocations.begin());
    }
    // `to_free` releases outside `allocations_mutex`.
}

}

void to_free_allocation(void* user_data) {
    using namespace cuda_dual_local;
    event_queue.push(free_caller);
}

}

#endif
