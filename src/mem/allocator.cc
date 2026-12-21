// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <typeinfo>
#include "runtime/device.h"
#include "runtime/backend.h"

#ifdef HAS_ACCELERATOR
#include "mem/allocator/cuda_dual_allocator.h"
#endif
#include "mem/allocator/shared_allocator.h"
#include "mem/allocator/stat_allocator.h"
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/nfef_allocator.h"
#include "mem/allocator/temp_allocator.h"
#include "mem/swap.h"
#include "runtime/async_exec.h"
#include "runtime/traversal_epoch.h"
#include "runtime/graph_pool.h"
#include "runtime/launch_diagnostics.h"
#include <mutex>
#include <algorithm>

#include "core/var.h"
#include "core/op.h"

namespace jittor {


struct pair_hash {
	template <class T1, class T2>
	std::size_t operator() (const std::pair<T1, T2> &pair) const {
		return std::hash<T1>()(pair.first) ^ std::hash<T2>()(pair.second);
	}
};


std::unordered_map<
    pair<string, Allocator*>, 
    unique_ptr<Allocator>,
    pair_hash> allocators;

// Guards `allocators`: read on every allocation (`setup_allocator`), written
// when a new (type, underlying) pair first appears, and walked by `gc_all`,
// which runs from a background thread. Unsynchronised those interleave into a
// corrupted node chain, and the damage is not reported where it happens -- it
// surfaces at static destruction, as glibc's "corrupted double-linked list"
// inside ~unordered_map, long after the racing access.
//
// The lock is held for a lookup or a single insertion, not across `gc()`: that
// is the one part that can be slow, and it is why `gc_all` copies the
// allocators out first.
// Lock order: allocators_setup_mutex -> SFRLAllocator::sfrl_allocators_mu ->
// SFRLAllocator::mutex -> {allocators_mutex, capture_held_mutex}.
// `allocators_mutex` is a strict leaf lock so `gc_all()` (called under
// `SFRLAllocator::mutex` on OOM retry) can never deadlock with allocator setup.
static std::mutex allocators_mutex;
static std::mutex allocators_setup_mutex;

template <class T>
static inline void setup_allocator_before_insert(
    T* a, Allocator* underlying, list<SFRLAllocator*>&
) {
    a->setup(underlying);
}
static inline void setup_allocator_before_insert(
    SFRLAllocator* a, Allocator* underlying, list<SFRLAllocator*>& pending_node
) {
    a->setup_unregistered(underlying);
    if (underlying) pending_node.push_front(a);
}
static inline void setup_allocator_commit(
    Allocator*, unique_ptr<Allocator>& a, unique_ptr<Allocator>* slot_ptr,
    list<SFRLAllocator*>&
) {
    std::lock_guard<std::mutex> guard(allocators_mutex);
    *slot_ptr = move(a);
}
static inline void setup_allocator_commit(
    SFRLAllocator* p, unique_ptr<Allocator>& a, unique_ptr<Allocator>* slot_ptr,
    list<SFRLAllocator*>& pending_node
) {
    // Acquire Level 1 (`sfrl_allocators_mu`) then Level 3 (`allocators_mutex`)
    // before performing the two noexcept state transitions (`list::splice` and
    // `unique_ptr` move-assign) atomically. Neither lock is acquired inside a
    // noexcept function, and no throw can occur between publication and
    // ownership transfer.
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    std::lock_guard<std::mutex> guard(allocators_mutex);
    p->register_global_node_locked(pending_node);
    *slot_ptr = move(a);
}

template <class T>
Allocator* setup_allocator_keyed(const string& key_name, Allocator* underlying) {
    pair<string, Allocator*> key{key_name, underlying};
    {
        std::lock_guard<std::mutex> guard(allocators_mutex);
        auto iter = allocators.find(key);
        if (iter != allocators.end() && iter->second) return iter->second.get();
    }
    std::lock_guard<std::mutex> setup_guard(allocators_setup_mutex);
    {
        std::lock_guard<std::mutex> guard(allocators_mutex);
        auto iter = allocators.find(key);
        if (iter != allocators.end() && iter->second) return iter->second.get();
    }
    auto a = std::make_unique<T>();
    list<SFRLAllocator*> pending_node;
    setup_allocator_before_insert(a.get(), underlying, pending_node);
    T* p = a.get();
    unique_ptr<Allocator> owned(move(a));
    // Pre-allocate the map slot before committing publication and ownership.
    unique_ptr<Allocator>* slot_ptr = nullptr;
    {
        std::lock_guard<std::mutex> guard(allocators_mutex);
        slot_ptr = &allocators[key];
    }
    setup_allocator_commit(p, owned, slot_ptr, pending_node);
    return p;
}

template <class T>
Allocator* setup_allocator(Allocator* underlying) {
    return setup_allocator_keyed<T>(typeid(T).name(), underlying);
}

Allocator* cpu_allocator = setup_allocator<SFRLAllocator>(
    backend_raw_allocator({BackendId::Cpu, 0}, BackendMemoryKind::Device));

DEFINE_FLAG(int, use_cuda_managed_allocator, 0, "Enable cuda_managed_allocator");

DEFINE_FLAG_WITH_SETTER(int, use_cuda_host_allocator, 1, "use cuda host allocator for cpu memory globally");

void setter_use_cuda_host_allocator(const int& old_value, const int& value) {
    #ifdef HAS_ACCELERATOR
    // `use_cuda_host_allocator = value;` used to be here so that the
    // get_allocator() below could see the new value. The macro assigns first
    // now, so it already does.
    auto use_cuda_bk = runtime_use_cuda();
    runtime_device_state().use_cuda = 0;
    cpu_allocator = get_allocator();
    runtime_device_state().use_cuda = use_cuda_bk;
    #endif
}

bool use_pinned_host_memory() {
    // A pinned allocation activates the CUDA primary context. Keep ordinary
    // CPU construction pageable until the process actually submits GPU work.
    if (use_cuda_host_allocator) {
#ifdef HAS_ACCELERATOR
        if (accelerator_backend_id() == BackendId::Cuda)
            return launched_device_mask(BackendId::Cuda) != 0;
#endif
        return true;
    }
#ifdef HAS_ACCELERATOR
    if (runtime_use_cuda())
        return backend_ops(accelerator_backend_id()).execution.requires_pinned_host_storage;
#endif
    return false;
}

Allocator* get_array_host_allocator() {
#ifdef HAS_ACCELERATOR
    if (use_pinned_host_memory())
        return get_allocator(-1, false);
#endif
    return cpu_allocator;
}

static Allocator* layered_allocator(Allocator* allocator, bool temp_allocator, const char* key_prefix = "");

static std::mutex pinned_gc_hooks_mutex;
static vector<void (*)()> pinned_gc_hooks;

void register_pinned_gc_hook(void (*cb)()) {
    if (!cb) return;
    std::lock_guard<std::mutex> lock(pinned_gc_hooks_mutex);
    for (auto existing : pinned_gc_hooks) {
        if (existing == cb) return;
    }
    pinned_gc_hooks.push_back(cb);
}

static void run_pinned_gc_hooks() {
    vector<void (*)()> hooks;
    {
        std::lock_guard<std::mutex> lock(pinned_gc_hooks_mutex);
        hooks = pinned_gc_hooks;
    }
    for (auto cb : hooks) cb();
}

static std::mutex explicit_pinned_allocators_mutex;
static vector<const Allocator*> explicit_pinned_allocators;
static std::atomic<size_t> explicit_pinned_allocators_count{0};

static void record_explicit_pinned_host_allocator(const Allocator* allocator) {
    if (!allocator) return;
    std::lock_guard<std::mutex> lock(explicit_pinned_allocators_mutex);
    for (const Allocator* existing : explicit_pinned_allocators) {
        if (existing == allocator) return;
    }
    explicit_pinned_allocators.push_back(allocator);
    explicit_pinned_allocators_count.store(
        explicit_pinned_allocators.size(), std::memory_order_release);
}

bool is_explicit_pinned_host_allocator(const Allocator* allocator) {
#ifdef HAS_ACCELERATOR
    if (!allocator || explicit_pinned_allocators_count.load(std::memory_order_acquire) == 0)
        return false;
    std::lock_guard<std::mutex> lock(explicit_pinned_allocators_mutex);
    for (const Allocator* existing : explicit_pinned_allocators) {
        if (existing == allocator) return true;
    }
    return false;
#else
    (void)allocator;
    return false;
#endif
}

Allocator* get_pinned_host_allocator() {
#ifdef HAS_ACCELERATOR
    if (use_cuda_host_allocator && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda
            && backend_ops(BackendId::Cuda).device_count() > 0) {
        Allocator* raw = backend_raw_allocator(
            {BackendId::Cpu, 0}, BackendMemoryKind::Pinned);
        Allocator* pageable = backend_raw_allocator(
            {BackendId::Cpu, 0}, BackendMemoryKind::Device);
        if (raw && raw != pageable) {
            Allocator* alloc = layered_allocator(raw, false, "explicit_pinned_host:");
            record_explicit_pinned_host_allocator(alloc);
            return alloc;
        }
    }
#endif
    return nullptr;
}

vector<Allocation>* capture_held_frees = nullptr;
std::atomic<bool> capture_hold_active{false};
static std::mutex capture_held_mutex;

bool hold_free_for_capture(Allocator* allocator, void* mem_ptr, size_t size,
                           size_t allocation) {
    std::lock_guard<std::mutex> lock(capture_held_mutex);
    if (!capture_held_frees) return false;
    capture_held_frees->emplace_back(mem_ptr, allocation, size, allocator);
    return true;
}

bool reuse_held_for_capture(Allocator* allocator,
                            const std::function<int64(size_t allocation)>& cost,
                            size_t& allocation) {
    std::lock_guard<std::mutex> lock(capture_held_mutex);
    if (!capture_held_frees) return false;
    auto& held = *capture_held_frees;
    int best = -1;
    int64 best_cost = 0;
    for (int i = 0; i < (int)held.size(); i++) {
        if (!held[i].ptr || held[i].allocator != allocator) continue;
        int64 c = cost(held[i].allocation);
        if (c < 0 || (best >= 0 && c >= best_cost)) continue;
        best = i;
        best_cost = c;
    }
    if (best < 0) return false;
    allocation = held[best].allocation;
    // Still owned, now by the caller: a null entry frees nothing.
    held[best].ptr = nullptr;
    return true;
}

void begin_capture_hold() {
    std::lock_guard<std::mutex> lock(capture_held_mutex);
    ASSERT(!capture_held_frees && !capture_hold_active.load(std::memory_order_acquire))
        << "a device graph is already being recorded";
    capture_held_frees = new vector<Allocation>();
    capture_hold_active.store(true, std::memory_order_release);
}

void sfrl_fence_capture(vector<Allocation>& held);

vector<Allocation> end_capture_hold() {
    unique_ptr<vector<Allocation>> held;
    {
        std::lock_guard<std::mutex> lock(capture_held_mutex);
        held.reset(capture_held_frees);
        capture_held_frees = nullptr;
    }
    struct ClearCaptureHoldActive {
        ~ClearCaptureHoldActive() noexcept {
            capture_hold_active.store(false, std::memory_order_release);
        }
    } clear_active;
    if (held) sfrl_fence_capture(*held);
    vector<Allocation> result;
    if (held) result = std::move(*held);
    return result;
}

Allocator* get_allocator(bool temp_allocator) {
    int device = -1;
#ifdef HAS_ACCELERATOR
    if (execution_target_backend() != BackendId::Cpu && runtime_use_cuda())
        device = current_device();
#endif
    return get_allocator(device, temp_allocator);
}

Allocator* get_allocator(int device, bool temp_allocator) {
    Device target{BackendId::Cpu, 0};
#ifdef HAS_ACCELERATOR
    if (execution_target_backend() != BackendId::Cpu && runtime_use_cuda() && device >= 0)
        target = {accelerator_backend_id(), device};
#endif
    return get_allocator(target, temp_allocator);
}

// The allocator a device's memory comes from before any policy layer: the
// backend's own, device or managed or pinned as the flags say.
static Allocator* raw_allocator(Device device, bool& temp_allocator) {
#ifndef HAS_ACCELERATOR
    USER_CHECK(device.backend == BackendId::Cpu)
        << "Accelerator tensor placement requires a registered accelerator backend";
#endif
    if (device.backend != BackendId::Cpu) {
        // A device workspace -- cuDNN's, cuBLASLt's, a sort's -- comes out of
        // the same pool as the tensors, as PyTorch's does. A separate caching
        // layer on the raw driver allocator kept every workspace it had ever
        // handed out beside the pool that already held the step's freed
        // activations: 285 MB on a ResNet-50 batch-64 inference, which is the
        // whole distance from PyTorch's process peak (1.18 GB against 1.03).
        temp_allocator = false;
    }
#ifdef HAS_ACCELERATOR
    if (device.backend != BackendId::Cpu) {
        LOGvv << "Using accelerator allocator of device" << device.index;
        return backend_raw_allocator(device,
            use_cuda_managed_allocator ? BackendMemoryKind::Managed : BackendMemoryKind::Device);
    }
#endif
    return backend_raw_allocator({BackendId::Cpu, 0},
        use_pinned_host_memory() ? BackendMemoryKind::Pinned : BackendMemoryKind::Device);
}

// The policy layers the flags ask for, on top of `allocator`.
static Allocator* layered_allocator(Allocator* allocator, bool temp_allocator, const char* key_prefix) {
    auto key_for = [&](const char* type_name) -> string {
        return (key_prefix && key_prefix[0]) ? (string(key_prefix) + type_name) : string(type_name);
    };
    if (use_stat_allocator==1) {
        LOGvv << "Using stat_allocator";
        allocator = setup_allocator_keyed<StatAllocator>(key_for(typeid(StatAllocator).name()), allocator);
    }
    if (use_nfef_allocator) {
        LOGvv << "Using use_nfef_allocator";
        allocator = setup_allocator_keyed<NFEFAllocator>(key_for(typeid(NFEFAllocator).name()), allocator);
        return setup_allocator_keyed<SharedAllocator>(key_for(typeid(SharedAllocator).name()), allocator);
    }
    if (temp_allocator && use_temp_allocator) {
        LOGvv << "Using temp_allocator";
        allocator = setup_allocator_keyed<TempAllocator>(key_for(typeid(TempAllocator).name()), allocator);
    } else if (use_sfrl_allocator) {
        LOGvv << "Using sfrl_allocator";
        allocator = setup_allocator_keyed<SFRLAllocator>(key_for(typeid(SFRLAllocator).name()), allocator);
    }
    if (use_stat_allocator==2) {
        LOGvv << "Using stat_allocator at last";
        allocator = setup_allocator_keyed<StatAllocator>(key_for(typeid(StatAllocator).name()), allocator);
    }
    // Storage views require shared ownership even when caching is disabled.
    // Keep the selected allocation policy and add only ownership bookkeeping.
    if (!allocator->can_share())
        allocator = setup_allocator_keyed<SharedAllocator>(key_for(typeid(SharedAllocator).name()), allocator);
    return allocator;
}

// The executor asks this twice per operator. The layers on top of the
// backend's allocator depend only on it, the kind and the allocator flags,
// and a chain once built is never torn down, so the last few chains are kept
// per thread, each with the flag values it was built under. Building one took
// a lock and a lookup keyed by a string for every layer. The backend's own
// allocator is asked every time: a backend table can be replaced (the
// registry tests install a probe), and that has to take effect at once.
Allocator* get_allocator(Device device, bool temp_allocator) {
    if (auto* pool = graph_pool_allocator(device)) return pool;
    return get_regular_allocator(device, temp_allocator);
}

Allocator* get_regular_allocator(Device device, bool temp_allocator) {
    Allocator* raw = raw_allocator(device, temp_allocator);
    struct Entry {
        Allocator* raw = nullptr;
        Allocator* allocator = nullptr;
        int temp = 0, flags[4];
    };
    thread_local Entry cache[4];
    thread_local int next = 0;
    int flags[4] = {use_stat_allocator, use_nfef_allocator, use_temp_allocator,
                    use_sfrl_allocator};
    for (auto& e : cache)
        if (e.allocator && e.raw == raw && e.temp == (int)temp_allocator
                && std::equal(flags, flags + 4, e.flags))
            return e.allocator;
    Allocator* allocator = layered_allocator(raw, temp_allocator);
    auto& e = cache[next];
    next = (next + 1) % 4;
    e.raw = raw;
    e.allocator = allocator;
    e.temp = temp_allocator;
    std::copy(flags, flags + 4, e.flags);
    return allocator;
}

static void collect_allocators(bool device_only, int device = -1) {
    run_pinned_gc_hooks();
    // After the batch on the worker thread, if any (runtime/async_exec.h): it
    // allocates and frees as it goes.
    async_exec_wait();
    // Copy under the lock, collect outside it: `gc()` walks and releases memory
    // and must not hold up every other thread's allocations while it does.
    vector<Allocator*> all;
    {
        std::lock_guard<std::mutex> guard(allocators_mutex);
        all.reserve(allocators.size());
        for (auto& kv : allocators) {
            // Setup can reserve a slot before publishing its allocator.
            if (!kv.second) continue;
            if (device_only && !kv.second->is_cuda()) continue;
            if (device >= 0 && kv.second->device() != device) continue;
            all.push_back(kv.second.get());
        }
    }
    for (auto* allocator : all) allocator->gc();
    #ifdef HAS_ACCELERATOR
    // Fetch staging lives outside the registry. SFRL caches the physical
    // device of its underlying allocator, even for a cross-device fetch.
    if (device < 0 || cuda_dual_device_allocator.device() == device)
        cuda_dual_device_allocator.gc();
    if (!device_only) cuda_dual_host_allocator.gc();
    #endif
    if (!device_only) notify_device_storage_gc();
}

void gc_all() { collect_allocators(false); }

void empty_device_cache() {
    // Leave host caches and live graph storage alone. Only completely free
    // blocks can be returned to the driver by the device pools.
    collect_allocators(true);
}

void gc_device_cache(int device) {
    const int count = get_device_count();
    USER_CHECK(count > 0) << "No accelerator device available for cache collection";
    USER_CHECK(device >= 0 && device < count)
        << "Invalid accelerator device for cache collection:" << device
        << "visible device count:" << count;
    collect_allocators(true, device);
}

static void migrate_empty_var(Var* var, Allocator* allocator) {
    // a zero-sized var carries no data, so leaving its share group *is* the
    // whole migration; the free below drops its reference to the parent block
    if (PREDICT_BRANCH_NOT_TAKEN(var->share_next != nullptr))
        share_group_unlink(var);
    Allocation target(allocator, 0);
    if (var->mem_ptr && var->allocator)
        var->allocator->free(var->mem_ptr, var->storage_span_bytes(), var->allocation);
    var->mem_ptr = target.ptr;
    var->storage_capacity_bytes = 0;
    var->allocation = target.allocation;
    var->allocator = target.allocator;
    target.ptr = nullptr;
}

#ifdef HAS_ACCELERATOR
// Move every var that shares one allocation, in one step.
//
// Var::alloc's share_with branch leaves a child indistinguishable from its
// parent, so the single-var path below -- fresh block, memcpy, free the old
// one -- gives the migrated var a private copy and drops the alias without a
// word: an in-place write through either var stops being visible through the
// other. The ring built in var.cc is what makes the group visible here; the
// group moves into one new block that keeps every member's relative offset.
static bool migrate_group(Var* var, Allocator* allocator, bool to_gpu) {
    // The caller hands us a live Var; pin it for the ring walks below. Taking
    // the pin here, outside the ring lock, keeps the documented order: the
    // ring lock never waits for the graph mutation lock.
    VarPtr var_hold(var);
    auto member_end = [](Var* m) -> char* {
        char* mp = (char*)m->mem_ptr;
        size_t span = static_cast<size_t>(m->storage_span_bytes());
        if (span > 0) return mp + span;
        size_t cap = m->storage_capacity_bytes > 0
            ? static_cast<size_t>(m->storage_capacity_bytes) : 0;
        return mp + cap;
    };
    for (;;) {
        Allocator* old_allocator;
        size_t old_allocation;
        char* base;
        size_t total;
        {
            // The whole decision is taken under the lock: no member may join,
            // leave or change storage between collecting the ring and
            // snapshotting the block that is about to be copied.
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            if (!var->share_next) return false;
            old_allocator = var->allocator;
            old_allocation = var->allocation;
            vector<Var*> members;
            {
                // Collect the ring before pruning it: unlinking rewires what
                // we walk.
                vector<Var*> ring;
                Var* p = var;
                do { ring.push_back(p); p = p->share_next; } while (p != var);
                for (auto* v : ring) {
                    if (v->mem_ptr && v->allocator == old_allocator
                            && v->allocation == old_allocation) {
                        members.push_back(v);
                        continue;
                    }
                    // A var's memory can be replaced without going through
                    // free_var_mem -- ArrayOp::run does exactly that -- and
                    // such a var left the group when that happened; only the
                    // ring still says otherwise. It is not an alias any more,
                    // so drop it.
                    LOGvvvv << "share ring: dropping stale member" << v;
                    share_group_unlink_locked(v);
                }
            }
            if (members.size() < 2) {
                // nothing is actually aliased: let the caller take the plain path
                share_group_unlink_locked(var);
                return false;
            }
            if (!allocator->can_share()) {
                // The target cannot express one block held by several vars, so
                // this group cannot survive the move at all. That is what has
                // always happened here; the difference is that it no longer
                // happens quietly. Only the debug allocator configurations
                // reach this (use_sfrl_allocator=0, use_nfef_allocator=1): the
                // default stack and cpu_allocator are both SFRL, which can share.
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    LOGw << "allocator" << allocator->name() << "cannot hold a share"
                        << "group, so migrating an aliased var breaks the alias:"
                        << "this allocator configuration cannot represent"
                        << "Var::share_with. Writes through one alias will not be"
                        << "visible through the other.";
                }
                share_group_unlink_locked(var);
                return false;
            }
            base = (char*)var->mem_ptr;
            char* end = member_end(var);
            for (auto* v : members) {
                char* vp = (char*)v->mem_ptr;
                if (vp < base) base = vp;
                char* ve = member_end(v);
                if (ve > end) end = ve;
            }
            total = end - base;
            // Pin the old block's bytes across the unlocked copy below. One
            // reference on the block covers every member: they all point into
            // it, and a pool with share_times > 0 keeps the block occupied and
            // its bytes in place. Var liveness alone would not do it --
            // `_update` frees a var's memory directly and a holder rebind
            // drops the last reference -- so the two releases at commit and on
            // retry below are what let the block go.
            CHECK(old_allocator->share_with(var->storage_span_bytes(), old_allocation))
                << "allocator" << old_allocator->name()
                << "cannot pin a share group for migration";
        }
        struct OldBlockPin {
            Allocator* alloc;
            void* ptr;
            size_t span;
            size_t token;
            bool active = true;
            ~OldBlockPin() {
                if (active) alloc->free(ptr, span, token);
            }
            void release() {
                if (active) {
                    active = false;
                    alloc->free(ptr, span, token);
                }
            }
        } pin{old_allocator, base, var->storage_span_bytes(), old_allocation, true};

        // The blocking copy, outside the ring lock. `backend_copy` releases the
        // GIL while it waits for the device, and a writer that holds the GIL on
        // its way out of a freed alias takes the ring lock in
        // `share_group_unlink`; holding the ring lock here is that inversion.
        Allocation a(allocator, total);
        backend_copy(a.ptr, allocation_device(allocator), base,
                     allocation_device(old_allocator), total);

        // Revalidate under the lock. A concurrent free may have removed a
        // member while the copy ran; any member the ring names now has to lie
        // inside the range just copied, or the copy does not describe the
        // group and has to be redone.
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        bool alive = var->share_next != nullptr;
        bool valid = alive && var->mem_ptr && var->allocator == old_allocator
            && var->allocation == old_allocation;
        vector<Var*> members;
        if (alive) {
            vector<Var*> ring;
            Var* p = var;
            do { ring.push_back(p); p = p->share_next; } while (p != var);
            for (auto* v : ring) {
                if (v->mem_ptr && v->allocator == old_allocator
                        && v->allocation == old_allocation) {
                    char* vp = (char*)v->mem_ptr;
                    if (vp < base || member_end(v) > base + total) {
                        // The ring grew past the block that was copied (or a
                        // member moved): the copy cannot describe it.
                        valid = false;
                    } else {
                        members.push_back(v);
                    }
                    continue;
                }
                if (v == var) {
                    // The Var we were asked to migrate no longer points into
                    // that block; start again from its current state.
                    valid = false;
                    continue;
                }
                LOGvvvv << "share ring: dropping stale member" << v;
                share_group_unlink_locked(v);
            }
        }
        if (!alive || !valid || members.size() < 2) {
            // Drop the pin and, unless the group is simply gone, let the next
            // iteration collect whatever the ring is now.
            pin.release();
            if (!alive) return false;
            if (!valid) continue;
            // Only one span is left: nothing is aliased any more.
            if (var->share_next) share_group_unlink_locked(var);
            return false;
        }
        // Commit. Every member still points into the block that was copied, so
        // the offsets are the ones the copy used.
        vector<size_t> offsets(members.size());
        for (size_t i=0; i<members.size(); i++)
            offsets[i] = (char*)members[i]->mem_ptr - base;
        // Take one reference per extra member before touching any var, so a
        // target that cannot express sharing fails with the group still intact.
        for (size_t i=1; i<members.size(); i++)
            CHECK(allocator->share_with(members[i]->storage_span_bytes(), a.allocation))
                << "allocator" << allocator->name()
                << "cannot hold a share group; migrating one var of an aliased "
                   "group would silently unshare it";
        for (size_t i=0; i<members.size(); i++) {
            auto* v = members[i];
            v->mem_ptr = (char*)a.ptr + offsets[i];
            if (v->storage_span_bytes() > 0)
                v->storage_offset_bytes = offsets[i];
            v->storage_capacity_bytes = static_cast<int64>(a.size);
            v->allocation = a.allocation;
            v->allocator = allocator;
        }
        if (old_allocator && old_allocator->is_cuda() && base)
            notify_device_storage_invalidated(old_allocator->device(), base, total);
        for (size_t i=0; i<members.size(); i++)
            old_allocator->free(base + offsets[i], members[i]->storage_span_bytes(), old_allocation);
        // Drop the copy's pin on the old block.
        pin.release();
        a.ptr = nullptr;
        return true;
    }
}
#endif

void migrate_to_cpu(Var* var, Allocator* allocator) {
    var->require_storage("storage migration");
    #ifdef HAS_ACCELERATOR
    if (!var->allocator || !var->allocator->is_managed())
        allocator = cpu_allocator;
    #endif
    if (!save_mem) {
        #ifdef HAS_ACCELERATOR
        if (!var->allocator || !var->allocator->is_cuda()) return;
        if (var->allocator != &delay_free && var->allocator->is_managed()) return;
        #else
        return;
        #endif
    }
    if (save_mem) {
        if (var->storage_span_bytes() == 0) {
            migrate_empty_var(var, allocator);
            return;
        }
        if (swap_timestamp != var->tflag) {
            TraversalEpoch epoch("migrate_to_cpu");
            swap_timestamp = epoch.stamp;
            epoch.mark(var);
            move_with_swap(var, cpu_allocator, true);
            return;
        }
        move_with_swap(var, cpu_allocator, true);
        return;
    }
    #ifdef HAS_ACCELERATOR
    // An aliased var (including a backed empty view) can only move together
    // with the rest of its group; if it turns out not to be aliased after all,
    // migrate_group says so and the plain path below runs instead.
    if (PREDICT_BRANCH_NOT_TAKEN(var->share_next != nullptr)
        && var->mem_ptr && var->allocator && var->allocator->is_cuda()
        && (var->allocator == &delay_free || !var->allocator->is_managed())
        && migrate_group(var, allocator, false))
        return;
    const bool backed_empty = var->storage_span_bytes() == 0
        && var->mem_ptr && var->storage_capacity_bytes > 0;
    if (var->storage_span_bytes() == 0 && !backed_empty) {
        migrate_empty_var(var, allocator);
        return;
    }
    const size_t move_bytes = backed_empty
        ? static_cast<size_t>(var->storage_capacity_bytes)
        : static_cast<size_t>(var->storage_span_bytes());
    if (var->allocator == &delay_free) {
        if (var->allocator->is_cuda() && var->mem_ptr)
            notify_device_storage_invalidated(var->allocator->device(), var->mem_ptr, move_bytes);
        delay_free.migrate_to_cpu(
            var->mem_ptr, var->allocation, move_bytes, allocator
        );
        if (!backed_empty)
            var->storage_offset_bytes = 0;
        var->storage_capacity_bytes = static_cast<int64>(move_bytes);
        var->allocator = allocator;
    } else
    if (!var->allocator->is_managed()) {
        if (!var->allocator->is_cuda()) return;
        // must be a device allocator. Issue the copy with the var's own
        // device current, so it is ordered after the kernels that produced it
        // rather than after whatever the current device happens to be running.
        Allocation a(allocator, move_bytes);
        // backend_copy releases the GIL only for its blocking SDK call;
        // allocation and release bookkeeping stay under the GIL.
        backend_copy(a.ptr, allocation_device(allocator), var->mem_ptr,
                     allocation_device(var->allocator), move_bytes);
        notify_device_storage_invalidated(var->allocator->device(), var->mem_ptr, move_bytes);
        var->allocator->free(var->mem_ptr, var->storage_span_bytes(), var->allocation);
        var->mem_ptr = a.ptr;
        if (!backed_empty)
            var->storage_offset_bytes = 0;
        var->storage_capacity_bytes = static_cast<int64>(a.size);
        var->allocation = a.allocation;
        var->allocator = a.allocator;
        a.ptr = nullptr;
    }
    #endif
}


void migrate_to_gpu(Var* var, Allocator* allocator) {
    var->require_storage("storage migration");
    #ifdef HAS_ACCELERATOR
    // only happend when not using use_cuda_managed_allocator
    if (!save_mem && var->allocator && var->allocator->is_cuda()
            && var->allocator == allocator)
        return;
    if (save_mem) {
        if (var->storage_span_bytes() == 0) {
            migrate_empty_var(var, allocator);
            return;
        }
        if (swap_timestamp != var->tflag) {
            TraversalEpoch epoch("migrate_to_gpu");
            swap_timestamp = epoch.stamp;
            epoch.mark(var);
            move_with_swap(var, allocator, true);
            return;
        }
        move_with_swap(var, allocator, true);
        return;
    }
    // aliased: all or nothing (see migrate_group), including backed empty views
    if (PREDICT_BRANCH_NOT_TAKEN(var->share_next != nullptr)
        && var->mem_ptr && migrate_group(var, allocator, true))
        return;
    const bool backed_empty = var->storage_span_bytes() == 0
        && var->mem_ptr && var->storage_capacity_bytes > 0;
    if (var->storage_span_bytes() == 0 && !backed_empty) {
        migrate_empty_var(var, allocator);
        return;
    }
    const size_t move_bytes = backed_empty
        ? static_cast<size_t>(var->storage_capacity_bytes)
        : static_cast<size_t>(var->storage_span_bytes());
    Allocation a(allocator, move_bytes);
    // Upload onto the pool's own device: a cache hit inside the pool skips
    // cudaMalloc, so the current device is not guaranteed to be right here.
    backend_copy(a.ptr, allocation_device(allocator), var->mem_ptr,
                 allocation_device(var->allocator), move_bytes);
    var->allocator->free(var->mem_ptr, var->storage_span_bytes(), var->allocation);
    var->mem_ptr = a.ptr;
    if (!backed_empty)
        var->storage_offset_bytes = 0;
    var->storage_capacity_bytes = static_cast<int64>(a.size);
    var->allocation = a.allocation;
    var->allocator = a.allocator;
    a.ptr = nullptr;
    #endif
}

} // jittor
