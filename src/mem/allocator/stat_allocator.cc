// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <mutex>
#include "mem/allocator/stat_allocator.h"
#include "core/var.h"

namespace jittor {

DEFINE_FLAG_WITH_SETTER(int, use_stat_allocator, 0, "Enable stat allocator");
DEFINE_FLAG(size_t, stat_allocator_total_alloc_call, 0, "Number of alloc function call");
DEFINE_FLAG(size_t, stat_allocator_total_alloc_byte, 0, "Total alloc byte");
DEFINE_FLAG(size_t, stat_allocator_total_free_call, 0, "Number of alloc function call");
DEFINE_FLAG(size_t, stat_allocator_total_free_byte, 0, "Total alloc byte");

namespace {
// Pure leaf mutex protecting the global stat counters against concurrent
// SharedAllocator -> StatAllocator alloc/free calls. Never held across
// `underlying->alloc()` / `underlying->free()`.
std::mutex& stat_allocator_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}
} // namespace

void setter_use_stat_allocator(const int& old_value, const int& value) {
    // if enabled, clean prev records -- "was it off before" now reads the old
    // value it was always asking for, not the flag it happens to run before.
    if (!old_value && value) {
        std::lock_guard<std::mutex> lock(stat_allocator_mutex());
        stat_allocator_total_alloc_call = 0;
        stat_allocator_total_alloc_byte = 0;
        stat_allocator_total_free_call = 0;
        stat_allocator_total_free_byte = 0;
    }
}

void StatAllocator::setup(Allocator* underlying) {
    this->underlying = underlying;
}

const char* StatAllocator::name() const {return "stat";}

void* StatAllocator::alloc(size_t size, size_t& allocation) {
    {
        std::lock_guard<std::mutex> lock(stat_allocator_mutex());
        stat_allocator_total_alloc_call++;
        stat_allocator_total_alloc_byte += size;
    }
    return underlying->alloc(size, allocation);
}

void StatAllocator::free(void* mem_ptr, size_t size, const size_t& allocation) {
    {
        std::lock_guard<std::mutex> lock(stat_allocator_mutex());
        stat_allocator_total_free_call++;
        stat_allocator_total_free_byte += size;
    }
    underlying->free(mem_ptr, size, allocation);
}

size_t get_stat_allocator_total_alloc_call() {
    std::lock_guard<std::mutex> lock(stat_allocator_mutex());
    return stat_allocator_total_alloc_call;
}

size_t get_stat_allocator_total_alloc_byte() {
    std::lock_guard<std::mutex> lock(stat_allocator_mutex());
    return stat_allocator_total_alloc_byte;
}

size_t get_stat_allocator_total_free_call() {
    std::lock_guard<std::mutex> lock(stat_allocator_mutex());
    return stat_allocator_total_free_call;
}

size_t get_stat_allocator_total_free_byte() {
    std::lock_guard<std::mutex> lock(stat_allocator_mutex());
    return stat_allocator_total_free_byte;
}

void get_stat_allocator_stats(
        size_t& alloc_call, size_t& alloc_byte,
        size_t& free_call, size_t& free_byte) {
    std::lock_guard<std::mutex> lock(stat_allocator_mutex());
    alloc_call = stat_allocator_total_alloc_call;
    alloc_byte = stat_allocator_total_alloc_byte;
    free_call = stat_allocator_total_free_call;
    free_byte = stat_allocator_total_free_byte;
}

} // jittor
