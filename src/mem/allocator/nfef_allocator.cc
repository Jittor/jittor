// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "mem/allocator/nfef_allocator.h"
#include "core/var.h"

namespace jittor {

DEFINE_FLAG(int, use_nfef_allocator, 0, "Enable never free exact fit allocator");

void NFEFAllocator::setup(Allocator* underlying) {
    this->underlying = underlying;
}

const char* NFEFAllocator::name() const {return "nfef";}

void* NFEFAllocator::alloc(size_t size, size_t& allocation) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto iter = freed.find(size);
        if (iter != freed.end() && !iter->second.empty()) {
            auto ptr = iter->second.front();
            iter->second.pop_front();
            // Recycled pointers never reach the underlying allocator, so the allocation
            // handle has to be written here too -- otherwise the caller keeps whatever
            // stale value it passed in, and two different buffers compare "same
            // allocation" in the getitem/setitem aliasing check.
            allocation = (size_t)ptr;
            return ptr;
        }
    }
    return underlying->alloc(size, allocation);
}

void NFEFAllocator::free(void* mem_ptr, size_t size, const size_t& allocation) {
    std::lock_guard<std::mutex> lock(mutex);
    freed[size].push_front(mem_ptr);
}

} // jittor