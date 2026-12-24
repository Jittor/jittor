// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Dun Liang <randonlang@gmail.com>
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <stdio.h>
#include <memory>
#include <random>
#include <thread>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#include "core/var.h"
#include "mem/swap.h"
#include "mem/mem_info.h"
#include "runtime/backend.h"

namespace jittor {

int64 swap_timestamp;
int64 swap_total;
constexpr int64 SWAP_BUF_SIZE = 1<<23; // 8M
extern string cache_path;

// Swap file names used to be built from a pid captured at static-init time, so
// a forked child kept writing the *parent's* file names -- and var ids collide
// across a fork too, because total_node is inherited. Read the pid at call
// time and mix in a per-process random token: the token also keeps a stale file
// left by a dead process with a recycled pid from being picked up.
static string swap_file_prefix() {
    static int cached_pid = -1;
    static string prefix;
    int pid = getpid();
    if (pid != cached_pid) {
        std::random_device rd;
        uint64 token = ((uint64)rd() << 32) | rd();
        cached_pid = pid;
        prefix = cache_path + "/tmp/swap-" + S(pid) + "-" + S(token) + "-";
    }
    return prefix;
}

static string swap_file_path(Var* x) {
    return swap_file_prefix() + S(x->id) + ".bin";
}

DEFINE_FLAG(int64, cpu_mem_limit, -1, "cpu_mem_limit");
DEFINE_FLAG(int64, device_mem_limit, -1, "device_mem_limit");

struct Swap {
    map<pair<int64,int64>, Var*> lived;
    unordered_map<int64, int64> key_by_id;

    void insert(Var* x) {
        int64 bytes = x->storage_capacity_bytes > 0
            ? x->storage_capacity_bytes : x->storage_span_bytes();
        auto it = key_by_id.find(x->id);
        if (it != key_by_id.end()) {
            if (it->second == bytes) {
                lived[{bytes, x->id}] = x;
                return;
            }
            lived.erase({it->second, x->id});
            it->second = bytes;
        } else {
            key_by_id.emplace(x->id, bytes);
        }
        lived[{bytes, x->id}] = x;
    }

    bool erase(Var* x) {
        auto it = key_by_id.find(x->id);
        if (it == key_by_id.end()) return false;
        lived.erase({it->second, x->id});
        key_by_id.erase(it);
        return true;
    }
};

unordered_map<Allocator*, Swap> swaps;

static inline bool is_swappable_var_locked(const Var* x) noexcept {
    if (!x || !x->mem_ptr || !x->allocator || x->borrowed_storage) return false;
    if (x->share_next != nullptr) return false;
    if (x->storage != nullptr && x->storage->ref_count() > 1) return false;
    if (x->storage_offset_bytes != 0) return false;
    if (x->storage_span_bytes() <= 0) return false;
    return true;
}

static inline bool is_swappable_var(const Var* x) noexcept {
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    return is_swappable_var_locked(x);
}

// Swap-out is allocator bookkeeping: the flags, alias links and sizes come
// from the Var/Allocator, and the swap file path is built here. A failure is
// environment or framework state, never a caller-supplied value, so these
// checks stay ASSERT/CHECK.
void swap_to_disk(Var* x, Swap& swap) {
    ASSERT(!x->flag(VarFlags::_is_swapped));
    // A var that shares a backing block with another var or an external pin
    // (.data / DLPack / async copy) cannot be swapped out on its own.
    ASSERT(is_swappable_var(x)) << "cannot swap out an aliased or externally pinned var" << x;
    const int64 span_bytes = x->storage_span_bytes();
    string path = swap_file_path(x);
    struct SwapFileGuard {
        FILE* fp = nullptr;
        const string* path = nullptr;
        bool committed = false;

        int close_checked() noexcept {
            if (!fp) return 0;
            FILE* f = fp;
            fp = nullptr;
            const int had_err = ferror(f);
            const int flush_rc = fflush(f);
            const int close_rc = fclose(f);
            return (had_err == 0 && flush_rc == 0 && close_rc == 0) ? 0 : -1;
        }

        ~SwapFileGuard() noexcept {
            if (fp) {
                fclose(fp);
                fp = nullptr;
            }
            if (!committed && path) {
                remove(path->c_str());
            }
        }
    };
    FILE* raw_fd = fopen(path.c_str(), "wb");
    CHECK(raw_fd) << "swap file open failed:" << path << x;
    SwapFileGuard fd{raw_fd, &path, false};
    #ifdef HAS_ACCELERATOR
    if (x->allocator->is_cuda()) {
        // was a function-local `static char* buffer = new char[8MB]`: leaked,
        // and two threads swapping at once trampled each other's staging area
        int64 buf_size = std::min(span_bytes, SWAP_BUF_SIZE);
        std::unique_ptr<char[]> buf(new char[buf_size]);
        char* buffer = buf.get();
        auto* memptr = (char*)x->mem_ptr;
        for (int64 i=0; i<span_bytes; i+=SWAP_BUF_SIZE) {
            int64 cp_size = std::min(span_bytes-i, SWAP_BUF_SIZE);
            // the return value used to be dropped: a failed D2H copy wrote the
            // staging buffer's previous contents to disk as if it were the var
            backend_copy(buffer, {}, memptr+i, allocation_device(x->allocator), cp_size);
            auto res = fwrite(buffer, cp_size, 1, fd.fp);
            CHECK(res == 1) << "swap file write failed" << path << x;
        }
    } else
    #endif
    {
        auto res = fwrite(x->mem_ptr, span_bytes, 1, fd.fp);
        CHECK(res == 1) << "failed to write swap file" << path << res << span_bytes << x;
    }
    // Verify buffered stdio writes actually flushed and closed cleanly BEFORE
    // discarding original tensor storage or marking the var as swapped.
    CHECK(fd.close_checked() == 0) << "swap file flush/close failed:" << path << x;
    DetachedVarStorage detached;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        ASSERT(is_swappable_var_locked(x))
            << "cannot swap out an aliased or externally pinned var" << x;
        ASSERT(swap.erase(x));
        detached = detach_var_storage_locked(x);
    }
    x->set_flag(VarFlags::_is_swapped);
    fd.committed = true;
    swap_total += span_bytes;
}

bool alloc_with_swap(Var* x, Allocator* allocator, bool force) {

    auto& swap = swaps[allocator];
    // "allocator is set" used to mean either of two things: already allocated,
    // or a pending share_with whose Var* was parked in that field. Both skip
    // the limit/swap machinery below, so both are spelled out here.
    if (x->mem_ptr || x->is_sharing()) {
        // shared memory, no need alloc
        if (x->alloc(allocator)) {
            swap.insert(x);
            return true;
        }
    }
    bool is_cpu = !allocator->is_cuda();
    int64 limit = is_cpu ? cpu_mem_limit : device_mem_limit;
    if (limit < 0) limit = 1ll<<60;
    if (allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() > limit)
        allocator->gc();
    if (force && allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() > limit) {
        auto iter = swap.lived.upper_bound({x->storage_span_bytes(), -1});
        auto unused_target = allocator->unused_memory + x->storage_span_bytes();
        while (iter != swap.lived.end()) {
            auto* var = iter->second;
            iter++;
            if (var->tflag == swap_timestamp || !is_swappable_var(var))
                continue;
            ASSERT(var->mem_ptr) << var->exist() << (void*)var << iter->first << (display_memory_info(), 1);
            if (!is_cpu) {
                // try move to cpu
                if (!move_with_swap(var, cpu_allocator, false))
                    swap_to_disk(var, swap);
            } else
                swap_to_disk(var, swap);
            if (allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() <= limit || allocator->unused_memory >= unused_target) break;
        }
        // if still no space, swap other smaller var
        if (!(allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() <= limit || allocator->unused_memory >= unused_target)) {
            auto iter = swap.lived.end();
            if (swap.lived.size()) iter = std::prev(iter);
            while (iter != swap.lived.end()) {
                auto var = iter->second;
                iter = iter==swap.lived.begin() ? swap.lived.end() : std::prev(iter);
                if (var->tflag == swap_timestamp || !is_swappable_var(var))
                    continue;
                ASSERT(var->mem_ptr) << x << var;
                if (!is_cpu) {
                    // try move to cpu
                    if (!move_with_swap(var, cpu_allocator, false))
                        swap_to_disk(var, swap);
                } else
                    swap_to_disk(var, swap);
                allocator->gc();
                if (allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() <= limit || allocator->unused_memory >= unused_target) break;
            }
            if (!(allocator->used_memory + allocator->unused_memory + x->storage_span_bytes() <= limit || allocator->unused_memory >= unused_target)) {
                display_memory_info();
                LOGw << "unable to alloc var" << x;
            }
        }
    }
    if (x->alloc(allocator)) {
        swap.insert(x);
        return true;
    }
    return false;
}

void free_with_swap(Var* x) {
    if (x->flag(VarFlags::_is_swapped)) {
        string path = swap_file_path(x);
        if (remove(path.c_str()) != 0)
            LOGe << "failed to remove swap file" << path << x->shape << x->dtype();
        if (x->share_next || x->storage) {
            DetachedVarStorage detached;
            std::lock_guard<std::mutex> guard(share_ring_mutex());
            detached = detach_var_storage_locked(x);
        }
    } else {
        if (x->allocator) {
            swaps[x->allocator].erase(x);
        }
        DetachedVarStorage detached;
        {
            std::lock_guard<std::mutex> guard(share_ring_mutex());
            detached = detach_var_storage_locked(x);
        }
    }
}

bool move_with_swap(Var* x, Allocator* allocator, bool force) {
    if (allocator == x->allocator) return true;
    const bool was_swapped = x->flag(VarFlags::_is_swapped);
    const int64 span_bytes = x->storage_span_bytes();
    DetachedVarStorage old_storage;
    void* old_ptr = nullptr;
    Allocator* old_allocator = nullptr;
    if (!was_swapped) {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (!is_swappable_var_locked(x)) {
            if (!force) return false;
            ASSERT(false) << "cannot move an aliased or externally pinned var with swap" << x;
        }
        old_ptr = x->mem_ptr;
        old_allocator = x->allocator;
        old_storage = detach_var_storage_locked(x);
    }
    bool committed = false;
    // Declared AFTER `old_storage` so rollback executes before `old_storage`
    // can be released on both `return false` and exception paths.
    struct MoveRollback {
        Var* x;
        bool was_swapped;
        DetachedVarStorage& old_storage;
        bool& committed;
        ~MoveRollback() noexcept {
            if (committed) return;
            DetachedVarStorage failed_target;
            if (x->allocator) {
                swaps[x->allocator].erase(x);
            }
            {
                std::lock_guard<std::mutex> guard(share_ring_mutex());
                if (x->mem_ptr || x->storage || x->allocator)
                    failed_target = detach_var_storage_locked(x);
                if (!was_swapped && !old_storage.empty()) {
                    if (old_storage.storage) {
                        VarStorage* s = old_storage.storage.release_raw();
                        atomic_store_release_ptr(&x->storage, s);
                        x->mem_ptr = s->base_ptr;
                        x->allocator = s->allocator;
                        x->allocation = s->allocation;
                        x->storage_offset_bytes = 0;
                        x->storage_capacity_bytes = s->capacity_bytes;
                    } else if (old_storage.allocator) {
                        x->mem_ptr = old_storage.base_ptr;
                        x->allocator = old_storage.allocator;
                        x->allocation = old_storage.allocation;
                        x->storage_offset_bytes = 0;
                        x->storage_capacity_bytes = static_cast<int64>(old_storage.alloc_span_bytes);
                        old_storage.allocator = nullptr;
                        old_storage.base_ptr = nullptr;
                        old_storage.allocation = 0;
                        old_storage.alloc_span_bytes = 0;
                    }
                }
            }
            // `failed_target` releases here, outside `share_ring_mutex()`.
        }
    } rollback{x, was_swapped, old_storage, committed};

    swap_total += span_bytes;
    if (!alloc_with_swap(x, allocator, force)) {
        return false;
    }
    if (was_swapped) {
        struct FileCloser {
            void operator()(FILE* f) const noexcept { if (f) fclose(f); }
        };
        string path = swap_file_path(x);
        #ifdef HAS_ACCELERATOR
        if (x->allocator->is_cuda()) {
            int64 buf_size = std::min(x->storage_span_bytes(), SWAP_BUF_SIZE);
            std::unique_ptr<char[]> buf(new char[buf_size]);
            char* buffer = buf.get();
            auto* memptr = (char*)x->mem_ptr;
            std::unique_ptr<FILE, FileCloser> fd(fopen(path.c_str(), "rb"));
            CHECK(fd) << "swap file open failed:" << path << x;
            for (int64 i=0; i<x->storage_span_bytes(); i+=SWAP_BUF_SIZE) {
                int64 cp_size = std::min(x->storage_span_bytes()-i, SWAP_BUF_SIZE);
                auto res = fread(buffer, cp_size, 1, fd.get());
                if (res != 1) {
                    LOGf << "swap file read failed" << path << x;
                }
                backend_copy(memptr+i, allocation_device(x->allocator), buffer, {}, cp_size);
            }
            fd.reset();
        } else
        #endif
        {
            std::unique_ptr<FILE, FileCloser> fd(fopen(path.c_str(), "rb"));
            CHECK(fd) << "swap file open failed:" << path << x;
            auto res = fread(x->mem_ptr, x->storage_span_bytes(), 1, fd.get());
            CHECK(res==1);
            fd.reset();
        }

        if (remove(path.c_str()) != 0)
            LOGe << "failed to remove swap file" << path << x->shape << x->dtype();
        x->set_flag(VarFlags::_is_swapped, 0);
    } else {
        backend_copy(x->mem_ptr, allocation_device(x->allocator), old_ptr,
                     allocation_device(old_allocator), span_bytes);
    }
    committed = true;
    if (old_ptr && old_allocator) {
        swaps[old_allocator].erase(x);
    }
    return true;
}

void registe_swap(Var* x) {
    swaps[x->allocator].insert(x);
}

}
