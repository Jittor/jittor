// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions in LICENSE.txt.
#pragma once
#include <mutex>
#include <unordered_map>
#include "mem/allocator.h"
#include "runtime/public_streams.h"

namespace jittor {

// Preserve the underlying allocation's exact release tuple. The outer token
// counts every Var/view/data-owner reference, so record_stream is fenced at
// LAST RELEASE, including work enqueued after the record_stream call.
struct StreamOrderedAllocator final : Allocator {
    struct Block {
        void* pointer;
        size_t size, allocation, owners;
        vector<StreamUse> streams;
    };
    Allocator* underlying = nullptr;
    std::unordered_map<size_t, Block> blocks;
    size_t next_allocation = 0;
    std::recursive_mutex mutex;
    void setup(Allocator* value) { underlying = value; }
    uint64 flags() const override { return underlying->flags(); }
    int device() const override { return underlying->device(); }
    // This layer changes lifetime ownership, not the underlying pool policy.
    // Preserve that policy's real name for allocator/workspace inspection.
    const char* name() const override { return underlying->name(); }
    bool can_share() const override { return true; }
    void* alloc(size_t size, size_t& allocation) override {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        size_t token = 0;
        void* pointer = underlying->alloc(size, token);
        if (!pointer) {
            CHECK(!size) << "Underlying allocator returned null storage";
            allocation = 0;
            return nullptr;
        }
        try {
            CHECK(next_allocation != size_t(-1)) << "Stream allocation token exhausted";
            allocation = ++next_allocation;
            blocks.emplace(allocation, Block{pointer, size, token, 1, {}});
        } catch (...) { underlying->free(pointer, size, token); throw; }
        return pointer;
    }
    bool share_with(size_t size, size_t allocation, size_t offset = 0) override {
        if (!allocation) return !size;
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto found = blocks.find(allocation);
        CHECK(found != blocks.end()) << "Unknown stream allocation";
        auto& value = found->second;
        if (offset > value.size || size > value.size-offset) return false;
        CHECK(value.owners != size_t(-1)) << "Stream allocation owner count exhausted";
        ++value.owners;
        return true;
    }
    bool record_stream(size_t allocation, const StreamUse& use) override {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto found = blocks.find(allocation);
        CHECK(found != blocks.end()) << "Unknown record_stream allocation";
        CHECK(BackendOps::owns_public_streams(use.stream.device.backend)
            && use.stream.device.index == device() && use.stream.handle && use.owner)
            << "record_stream requires an owned same-device public stream";
        auto& uses = found->second.streams;
        for (const auto& previous : uses)
            if (previous.stream.handle == use.stream.handle) return true;
        uses.push_back(use);
        return true;
    }
    void free(void* pointer, size_t size, const size_t& allocation) override {
        if (!allocation) {
            CHECK(!pointer && !size) << "Invalid empty stream allocation release";
            return;
        }
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto found = blocks.find(allocation);
        CHECK(found != blocks.end()) << "Unknown stream allocation release";
        auto& value = found->second;
        auto base = reinterpret_cast<uintptr_t>(value.pointer);
        auto address = reinterpret_cast<uintptr_t>(pointer);
        CHECK(address >= base && address-base <= value.size
            && size <= value.size-(address-base)) << "Stream view exceeds its allocation";
        if (value.owners > 1) { --value.owners; return; }
        // Keep the live block unchanged on failure. A failed event record must
        // never make its storage available for reuse.
        if (value.streams.empty())
            underlying->free(value.pointer, value.size, value.allocation);
        else
            public_stream_defer_free(underlying, value.pointer, value.size,
                value.allocation, value.streams);
        blocks.erase(found);
    }
    void gc() override {
        std::unique_lock<std::recursive_mutex> lock(mutex, std::try_to_lock);
        if (lock.owns_lock()) underlying->gc();
    }
};
} // namespace jittor
