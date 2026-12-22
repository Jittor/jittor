// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var_storage.h"

namespace jittor {

JT_DEFINE_NODE_POOL(VarStorage)

namespace {
std::atomic<int64> g_var_storage_promotions{0};
std::atomic<int64> g_var_storage_live{0};
std::atomic<int64> g_var_storage_final_releases{0};
} // namespace

VarStorage* VarStorage::create(
        Allocator* allocator,
        void* base_ptr,
        size_t allocation,
        size_t alloc_span_bytes,
        int64 capacity_bytes) {
    ASSERT(allocator != nullptr);
    ASSERT(capacity_bytes >= 0);
    VarStorage* storage = new VarStorage(
        allocator, base_ptr, allocation, alloc_span_bytes, capacity_bytes);
    g_var_storage_promotions.fetch_add(1, std::memory_order_relaxed);
    g_var_storage_live.fetch_add(1, std::memory_order_relaxed);
    return storage;
}

void VarStorage::destroy() noexcept {
    g_var_storage_live.fetch_sub(1, std::memory_order_relaxed);
    g_var_storage_final_releases.fetch_add(1, std::memory_order_relaxed);
    if (allocator && (base_ptr != nullptr || allocation != 0)) {
        allocator->free(base_ptr, alloc_span_bytes, allocation);
    }
    delete this;
}

int64 var_storage_promotions() {
    return g_var_storage_promotions.load(std::memory_order_relaxed);
}

int64 var_storage_live_count() {
    return g_var_storage_live.load(std::memory_order_relaxed);
}

int64 var_storage_final_releases() {
    return g_var_storage_final_releases.load(std::memory_order_relaxed);
}

} // namespace jittor
