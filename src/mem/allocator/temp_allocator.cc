// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************

#include <memory>
#include "mem/allocator/temp_allocator.h"
#include "runtime/profiler/step_trace.h"

namespace jittor {

DEFINE_FLAG(int, use_temp_allocator, 1, "Enable temp allocator");
vector<TempAllocator*> TempAllocator::temp_allocators;

TempAllocator::~TempAllocator() {
    while (!cached_blocks.empty()) {
        auto it = cached_blocks.begin();
        TempCachingBlock* block = it->second;
        cached_blocks.erase(it);
        delete block;
    }
}

const char* TempAllocator::name() const {return "temp";}

void TempAllocator::setup(Allocator* underlying) {
    this->underlying = underlying;
}

size_t TempAllocator::align_size(size_t size) {
    return (size + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
}

unsigned long long TempAllocator::get_key(TempCachingBlock* block) {
    return ((unsigned long long)block->size) * ID_LIMIT + block->id;
}

void* TempAllocator::alloc(size_t size, size_t& allocation) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    size = align_size(size);

    if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr)) {
        // The block never left `occupied_id_mapper`: a held free was not
        // performed, so it is handed straight back under the same id.
        size_t id = 0;
        if (reuse_held_for_capture(this, [&](size_t held) -> int64 {
                auto* block = occupied_id_mapper[held];
                return block->size >= size ? (int64)block->size : -1;
            }, id)) {
            allocation = id;
            return occupied_id_mapper[id]->memory_ptr;
        }
    }

    auto temp = TempCachingBlock(size);
    auto it = cached_blocks.lower_bound(get_key(&temp));
    TempCachingBlock* block = nullptr;
    bool newly_issued_id = false;
    if (it != cached_blocks.end()) {
        // Reserve rollback capacity before mutating `cached_blocks` so
        // `step_trace_mem` rollback cannot allocate or lose the block id.
        block_ids.reserve(block_ids.size() + 1);
        block = it->second;
        cached_blocks.erase(it);
        unused_memory -= block->size;
    } else {
        // Release `mutex` across `underlying->alloc()` and OOM `gc_all()` so
        // `gc_all()` -> `async_exec_wait()` cannot deadlock with worker threads
        // waiting on `TempAllocator::alloc()` / `TempAllocator::free()`.
        lock.unlock();
        void* ptr = nullptr;
        size_t under_allocation = 0;
        bool from_cache = false;
        try {
            ptr = underlying->alloc(size, under_allocation);
        } catch (...) {
            // Temporary workspaces use a distinct allocator. Another caching
            // allocator may own most free device memory, so reclaim all idle
            // pools and retry just as SFRLAllocator does on allocation failure.
            gc_all();
            lock.lock();
            auto retry_it = cached_blocks.lower_bound(get_key(&temp));
            if (retry_it != cached_blocks.end()) {
                block_ids.reserve(block_ids.size() + 1);
                block = retry_it->second;
                cached_blocks.erase(retry_it);
                unused_memory -= block->size;
                from_cache = true;
            } else {
                lock.unlock();
                ptr = underlying->alloc(size, under_allocation);
            }
        }
        if (!from_cache) {
            struct UnderlyingReleaseGuard {
                Allocator* underlying;
                void* ptr;
                size_t size;
                size_t allocation;
                bool committed = false;
                ~UnderlyingReleaseGuard() noexcept {
                    if (!committed && ptr) {
                        try { underlying->free(ptr, size, allocation); } catch (...) {}
                    }
                }
            } ptr_guard{underlying, ptr, size, under_allocation, false};

            auto new_block = std::make_unique<TempCachingBlock>(size, ptr);
            // keep the underlying handle so release can hand it back unchanged
            new_block->allocation = under_allocation;
            lock.lock();
            const bool reuse_id = !block_ids.empty();
            size_t id = 0;
            if (reuse_id) {
                id = block_ids.back();
            } else {
                ASSERT(tot_block_id < ID_LIMIT - 1) << "block id limit extended.";
                id = tot_block_id + 1;
            }
            if (occupied_id_mapper.size() <= id)
                occupied_id_mapper.resize(id + 1, nullptr);
            // No-throw commit: all throwing allocations completed above.
            if (reuse_id) {
                block_ids.pop_back();
            } else {
                tot_block_id = id;
                newly_issued_id = true;
            }
            new_block->id = id;
            block = new_block.release();
            ptr_guard.committed = true;
        }
    }

    ASSERT(block->id < occupied_id_mapper.size());
    used_memory += block->size;
    occupied_id_mapper[block->id] = block;
    allocation = block->id;
    try {
        step_trace_mem(stm_temp, is_cuda() ? device() : -1, block->size, this, allocation);
    } catch (...) {
        used_memory -= block->size;
        occupied_id_mapper[block->id] = nullptr;
        void* free_ptr = block->memory_ptr;
        size_t free_size = block->size;
        size_t free_alloc = block->allocation;
        size_t free_id = block->id;
        delete block;
        if (newly_issued_id && free_id == tot_block_id) {
            --tot_block_id;
        } else {
            // Either `block_ids` had capacity reserved before taking a cached
            // block or we just popped an id above, so push_back cannot allocate.
            block_ids.push_back(free_id);
        }
        lock.unlock();
        if (free_ptr) {
            try { underlying->free(free_ptr, free_size, free_alloc); } catch (...) {}
        }
        throw;
    }
    return block->memory_ptr;
}

void TempAllocator::free(void* mem_ptr, size_t size, const size_t& allocation) {
    if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr)
        && hold_free_for_capture(this, mem_ptr, size, allocation))
        return;
    std::unique_lock<std::recursive_mutex> lock(mutex);
    size = align_size(size);
    // validate the id before indexing the table, not after dereferencing it
    ASSERT(allocation > 0 && allocation < ID_LIMIT && allocation < occupied_id_mapper.size())
        << "allocation id out of range:" << allocation;
    ASSERT(occupied_id_mapper[allocation] != nullptr) << "allocation not found:" << allocation;
    TempCachingBlock* block = occupied_id_mapper[allocation];
    occupied_id_mapper[allocation] = nullptr;
    used_memory -= block->size;
    step_trace_mem(stm_temp, is_cuda() ? device() : -1, -(int64)block->size, this, allocation);
    unused_memory += block->size;
    bool can_add = true;
    if (cached_blocks.size() > cache_blocks_limit-1) {
        ASSERT(cached_blocks.size() == cache_blocks_limit);
        auto it = cached_blocks.lower_bound(get_key(block));
        if (it == cached_blocks.begin()) {
            can_add = false;
            // hand back the underlying allocation, not 0: a nested caching
            // allocator below would be asked to release block id 0.
            underlying->free((void*)block->memory_ptr, block->size, block->allocation);
            unused_memory -= block->size;
            block_ids.push_back(block->id);
            delete block;
        } else {
            --it;
            TempCachingBlock* block = it->second;
            underlying->free((void*)block->memory_ptr, block->size, block->allocation);
            unused_memory -= block->size;
            block_ids.push_back(block->id);
            cached_blocks.erase(it);
            delete block;
        }
    }
    if (can_add) {
        cached_blocks[get_key(block)] = block;
    }
}

void TempAllocator::gc() {
    // never block: see SFRLAllocator::gc for why this is try_lock
    std::unique_lock<std::recursive_mutex> lock(mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    while (!cached_blocks.empty()) {
        auto it = cached_blocks.begin();
        TempCachingBlock* block = it->second;
        underlying->free((void*)block->memory_ptr, block->size, block->allocation);
        unused_memory -= block->size;
        block_ids.push_back(block->id);
        cached_blocks.erase(it);
        delete block;
    }
}

bool TempAllocator::share_with(size_t size, size_t allocation, size_t offset) {
    ASSERT(false);
    return true;
}

} // jittor
