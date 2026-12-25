// Physical ownership contracts independent of allocator-level sharing.
#include <limits>
#include <mutex>
#include <vector>

#include "core/var.h"
#include "mem/allocator/aligned_allocator.h"

namespace jittor {
namespace {

// Each scenario owns one raw allocation at a time. Give callers an opaque
// token distinct from the aligned allocator's token and check all three fields.
struct CountingRawAllocator final : Allocator {
    size_t alloc_calls = 0, share_calls = 0, free_calls = 0;
    size_t live_blocks = 0, freed_bytes_total = 0;
    void* base = nullptr;
    size_t bytes = 0, token = 0, raw_token = 0;

    const char* name() const override { return "counting_raw"; }
    bool can_share() const override { return false; }
    bool share_with(size_t, size_t, size_t) override {
        ++share_calls;
        return false;
    }
    void* alloc(size_t size, size_t& allocation) override {
        ASSERT(!live_blocks);
        base = aligned_allocator.alloc(size, raw_token);
        bytes = size;
        token = 0x1234 + ++alloc_calls;
        allocation = token;
        ++live_blocks;
        return base;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override {
        ASSERT(live_blocks == 1);
        ASSERT(ptr == base && size == bytes && allocation == token);
        aligned_allocator.free(ptr, size, raw_token);
        ++free_calls;
        --live_blocks;
        freed_bytes_total += size;
        base = nullptr;
    }
    void check_released() const {
        ASSERT(alloc_calls == 1 && share_calls == 0);
        ASSERT(free_calls == 1 && live_blocks == 0 && freed_bytes_total == 4096);
    }
};

bool try_reuse(Var* out, Var* src, uint32_t owners) {
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    return bind_reused_storage_locked(out, src, owners);
}

void check_rejected_alias(Var* view, Var* src, int64 offset) {
    auto version = view->storage_version_token();
    ASSERT(!materialize_shared_storage_alias(view, src, offset));
    ASSERT(!view->mem_ptr && !view->allocator && !view->allocation && !view->storage);
    ASSERT(!view->share_prev && !view->share_next && !view->share_src);
    ASSERT(view->storage_offset_bytes == 0 && view->storage_capacity_bytes == -1);
    ASSERT(view->peek_storage_version() == version);
}
} // namespace

JIT_TEST(var_storage_singleton_zero_promotion) {
    CountingRawAllocator raw;
    const auto promotions = var_storage_promotions();
    const auto live = var_storage_live_count();
    {
        VarPtr v({1024}, "float32");
        ASSERT(v->alloc(&raw));
        ASSERT(!v->storage && raw.live_blocks == 1);
    }
    raw.check_released();
    ASSERT(var_storage_promotions() == promotions && var_storage_live_count() == live);
}

JIT_TEST(var_storage_fanout_256_views_non_sharing_allocator) {
    CountingRawAllocator raw;
    const auto live = var_storage_live_count();
    const auto promotions = var_storage_promotions();
    VarPtr root({1024}, "float32");
    ASSERT(root->alloc(&raw));
    std::vector<VarPtr> views;
    views.reserve(256);
    for (int i = 0; i < 256; ++i) {
        const bool empty = i % 17 == 0;
        VarPtr v({empty ? 0 : 2, 4}, "float32");
        v->set_storage_strides(std::vector<int64>{12, 2});
        size_t offset = (i + 1) * sizeof(float);
        ASSERT(materialize_shared_storage_alias(v.ptr, root.ptr, offset));
        ASSERT(v->storage_offset_bytes == offset && v->storage_capacity_bytes == 4096);
        ASSERT(v->mem_ptr == static_cast<char*>(raw.base) + (empty ? 0 : offset));
        ASSERT(v->same_backing_storage(root.ptr) && v->shares_allocation_with(root.ptr));
        if (i) {
            ASSERT(v->same_backing_storage(views.back().ptr));
            ASSERT(v->shares_allocation_with(views.back().ptr));
        }
        views.emplace_back(std::move(v));
    }
    ASSERT(raw.alloc_calls == 1 && raw.share_calls == 0);
    ASSERT(var_storage_promotions() == promotions + 1);
    ASSERT(var_storage_live_count() == live + 1 && root->storage->ref_count() == 257);
    root.free_liveness();
    for (int i = 0; i < 256; i += 2) views[i].free_liveness();
    ASSERT(views[1]->storage->ref_count() == 128);
    ASSERT(views[1]->shares_allocation_with(views[255].ptr));
    // Release odd indices from alternating ends, leaving an empty view last.
    for (int i = 1; i < 128; i += 2) {
        for (int index : {i, 256 - i}) {
            if (index != 255) views[index].free_liveness();
        }
    }
    ASSERT(raw.free_calls == 0 && views[255]->storage->ref_count() == 1);
    ASSERT(!views[255]->share_next && views[255]->mem_ptr == raw.base);
    views[255].free_liveness();
    raw.check_released();
    ASSERT(var_storage_live_count() == live);
}

JIT_TEST(var_storage_dynamic_shrink_exact_release) {
    for (int mode = 0; mode < 3; ++mode) {
        CountingRawAllocator raw;
        VarPtr root({1024}, "float32"), view({4}, "float32");
        ASSERT(root->alloc(&raw));
        if (mode == 2) ASSERT(materialize_shared_storage_alias(view.ptr, root.ptr));
        root->set_shape({4});
        ASSERT(root->storage_span_bytes() == 16 && root->storage_capacity_bytes == 4096);
        if (mode == 1) ASSERT(materialize_shared_storage_alias(view.ptr, root.ptr));
        if (mode) {
            ASSERT(root->storage && root->storage->alloc_span_bytes == 4096);
        } else {
            ASSERT(!root->storage);
        }
        root.free_liveness();
        ASSERT(raw.free_calls == (mode ? 0u : 1u));
        view.free_liveness();
        raw.check_released();
    }
}

JIT_TEST(var_storage_pin_and_reused_storage_contract) {
    for (uint32_t owners : {1u, 2u}) {
        CountingRawAllocator raw;
        VarPtr src({1024}, "float32"), peer({1024}, "float32"), out({1024}, "float32");
        ASSERT(src->alloc(&raw));
        static_cast<float*>(src->mem_ptr)[17] = 42.f;
        if (owners == 2) {
            ASSERT(materialize_shared_storage_alias(peer.ptr, src.ptr));
            ASSERT(src->shares_allocation_with(peer.ptr));
        }
        auto pin = pin_var_storage(src.ptr);
        ASSERT(pin && pin->ref_count() == owners + 1);
        ASSERT(!try_reuse(out.ptr, src.ptr, owners));
        ASSERT(!out->storage && !out->mem_ptr && !out->share_next);
        pin.reset();
        ASSERT(src->storage->ref_count() == owners);
        ASSERT(try_reuse(out.ptr, src.ptr, owners));
        ASSERT(out->same_backing_storage(src.ptr) && !out->shares_allocation_with(src.ptr));
        ASSERT(!out->share_prev && !out->share_next);
        src.free_liveness();
        peer.free_liveness();
        ASSERT(out->storage->ref_count() == 1 && raw.free_calls == 0);
        ASSERT(static_cast<float*>(out->mem_ptr)[17] == 42.f);
        out.free_liveness();
        raw.check_released();
    }
}

JIT_TEST(var_storage_bounds_and_borrowed_scratch_guards) {
    CountingRawAllocator raw;
    VarPtr src({1024}, "float32"), child({4}, "float32"), view({4}, "float32");
    VarPtr empty({0, 4}, "float32");
    ASSERT(src->alloc(&raw));
    src->borrowed_storage = true;
    VarStorage* borrowed;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        borrowed = ensure_var_storage_locked(src.ptr);
    }
    auto pin = pin_var_storage(src.ptr);
    const bool aliased = materialize_shared_storage_alias(view.ptr, src.ptr);
    const bool reused = try_reuse(view.ptr, src.ptr, 1);
    src->borrowed_storage = false;
    ASSERT(!borrowed && !pin && !aliased && !reused && !src->storage);
    check_rejected_alias(view.ptr, src.ptr, -1);
    ASSERT(materialize_shared_storage_alias(child.ptr, src.ptr, 4));
    check_rejected_alias(view.ptr, child.ptr, std::numeric_limits<int64>::max());
    check_rejected_alias(view.ptr, src.ptr, 4096 - 15);
    ASSERT(src->storage->ref_count() == 2);
    ASSERT(materialize_shared_storage_alias(empty.ptr, src.ptr, 8192));
    ASSERT(empty->mem_ptr == raw.base && empty->storage_offset_bytes == 8192);
    ASSERT(empty->storage_capacity_bytes == 4096 && empty->storage_span_bytes() == 0);
    src.free_liveness();
    child.free_liveness();
    empty.free_liveness();
    raw.check_released();
}

} // namespace jittor
