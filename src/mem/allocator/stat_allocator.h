// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "mem/allocator.h"

namespace jittor {

struct StatAllocator : Allocator {
    Allocator* underlying;

    void setup(Allocator* underlying);
    uint64 flags() const override { return underlying->flags(); }
    int device() const override { return underlying->device(); }
    const char* name() const override;
    void* alloc(size_t size, size_t& allocation) override;
    void free(void* mem_ptr, size_t size, const size_t& allocation) override;
};

DECLARE_FLAG(int, use_stat_allocator);
DECLARE_FLAG(size_t, stat_allocator_total_alloc_call);
DECLARE_FLAG(size_t, stat_allocator_total_alloc_byte);
DECLARE_FLAG(size_t, stat_allocator_total_free_call);
DECLARE_FLAG(size_t, stat_allocator_total_free_byte);

EXTERN_LIB size_t get_stat_allocator_total_alloc_call();
EXTERN_LIB size_t get_stat_allocator_total_alloc_byte();
EXTERN_LIB size_t get_stat_allocator_total_free_call();
EXTERN_LIB size_t get_stat_allocator_total_free_byte();
EXTERN_LIB void get_stat_allocator_stats(
    size_t& alloc_call, size_t& alloc_byte,
    size_t& free_call, size_t& free_byte);

} // jittor