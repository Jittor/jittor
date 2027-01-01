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
    const BackendId accelerator = accelerator_backend_id();
    if (!use_cuda_host_allocator || !runtime_use_cuda()
            || (accelerator != BackendId::Cuda && accelerator != BackendId::Acl)
            || backend_ops(accelerator).device_count() <= 0)
        return nullptr;
    static std::mutex pinned_allocator_mutex;
    static Allocator* pinned_allocator = nullptr;
    static BackendId cached_backend = BackendId::Cpu;
    std::lock_guard<std::mutex> guard(pinned_allocator_mutex);
    if (pinned_allocator && cached_backend == accelerator)
        return pinned_allocator;
    // ACL uses the same page-locked host allocation contract as CUDA. Keep
    // this allocator opt-in, but make it available to every accelerator that
    // can issue asynchronous host transfers. Previously ACL always returned
    // pageable storage and paid an extra runtime staging copy.
    Allocator* raw = backend_raw_allocator(
        {BackendId::Cpu, 0}, BackendMemoryKind::Pinned);
    Allocator* pageable = backend_raw_allocator(
        {BackendId::Cpu, 0}, BackendMemoryKind::Device);
    if (raw && raw != pageable) {
        Allocator* alloc = layered_allocator(raw, false, "explicit_pinned_host:");
        record_explicit_pinned_host_allocator(alloc);
        pinned_allocator = alloc;
        cached_backend = accelerator;
        return pinned_allocator;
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
    if (use_nfef_allocator && !allocator->is_cuda()) {
        // NFEFAllocator lacks stream ownership tracking, record_stream fencing,
        // and CUDA graph capture holds; enabling it on an accelerator bypasses
        // SFRL and can recycle device memory still in flight on another stream.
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
    // Wait for any in-flight async worker batch BEFORE pinned GC hooks
    // release backend scratch/workspaces that the worker may be using.
    async_exec_wait();
    run_pinned_gc_hooks();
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
    // A zero-sized var carries no data, so detaching from any ring/storage and
    // installing a fresh 0-byte allocation on `allocator` is the whole migration;
    // preserve its logical storage_offset_bytes (e.g. unbacked empty views).
    const size_t preserved_offset = var->storage_offset_bytes;
    Allocation target(allocator, 0);
    if (save_mem) {
        free_with_swap(var);
    }
    DetachedVarStorage detached;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (!save_mem)
            detached = detach_var_storage_locked(var);
        var->storage_offset_bytes = preserved_offset;
        var->storage_capacity_bytes = 0;
        var->allocation = target.allocation;
        var->allocator = target.allocator;
        var->mem_ptr = target.ptr;
    }
    target.ptr = nullptr;
    target.allocator = nullptr;
    target.allocation = 0;
    target.size = 0;
}

#ifdef HAS_ACCELERATOR
// Transactionally migrate a promoted `VarStorage` (whether a single pinned Var
// or a persistent share ring) onto `allocator` in one step.
//
// Invariants:
//   * Pins BOTH `var` (`VarPtr`) and `old_storage` (`VarStoragePtr`) across the
//     unlocked `backend_copy`, so the source bytes cannot be reclaimed while
//     copying and external pins (.data, DLPack, async copies, FetchOp) keep
//     seeing the intact `old_storage` even after `var` and its aliases move.
//   * Allocates ONE fresh block on `allocator` and wraps it in ONE `VarStorage`
//     (zero `allocator->share_with()` calls), so alias groups survive migration
//     even onto non-sharing allocators.
//   * All `VarStorage` / `Allocator::free` releases execute strictly OUTSIDE
//     `share_ring_mutex()`.
static bool migrate_storage_group(Var* var, Allocator* allocator, bool to_gpu) {
    VarPtr var_hold(var);
    for (;;) {
        VarStoragePtr old_storage;
        size_t total = 0;
        Allocator* old_allocator = nullptr;
        void* old_base = nullptr;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            if (!var->mem_ptr || !var->allocator) return false;
            if (!to_gpu) {
                if (!var->allocator->is_cuda()) return true;
                if (var->allocator != &delay_free && var->allocator->is_managed())
                    return true;
            } else {
                if (var->allocator->is_cuda() && var->allocator == allocator)
                    return true;
            }
            if (!var->storage) {
                // Unpromoted singleton or legacy synthetic ring: let the plain
                // singleton path handle unpromoted singletons.
                if (var->share_next) share_group_unlink_locked(var);
                return false;
            }
            old_storage = VarStoragePtr::retain(var->storage);
            old_allocator = old_storage->allocator;
            old_base = old_storage->base_ptr;
            total = old_storage->capacity_bytes > 0
                ? static_cast<size_t>(old_storage->capacity_bytes) : 0;
        }

        // Allocate and copy the full verified storage capacity outside
        // `share_ring_mutex()` (avoiding GIL/ring lock inversion during blocking
        // device transfers).
        Allocation fresh(allocator, total);
        if (total > 0) {
            backend_copy(fresh.ptr, allocation_device(allocator), old_base,
                         allocation_device(old_allocator), total);
        }
        VarStoragePtr new_storage;
        if (fresh.ptr != nullptr) {
            new_storage = VarStoragePtr::adopt(VarStorage::create(
                fresh.allocator, fresh.ptr, fresh.allocation,
                fresh.size, static_cast<int64>(fresh.size)));
            fresh.ptr = nullptr;
            fresh.allocator = nullptr;
            fresh.allocation = 0;
            fresh.size = 0;
        }

        // Declare `displaced` BEFORE `ring_guard` so all displaced old_storage
        // releases execute strictly AFTER unlocking `share_ring_mutex()`.
        DetachedVarStorage displaced;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            if (!var->mem_ptr || var->storage != old_storage.get()) {
                // Concurrent rebind/migration changed `var`: drop speculative
                // `new_storage` and `old_storage` outside the lock, then retry.
                continue;
            }
            vector<Var*> members;
            if (var->share_next != nullptr) {
                vector<Var*> ring;
                Var* p = var;
                do {
                    ring.push_back(p);
                    p = p->share_next;
                } while (p != var);
                for (Var* v : ring) {
                    if (v->mem_ptr && v->storage == old_storage.get()) {
                        members.push_back(v);
                    } else {
                        LOGvvvv << "share ring: dropping stale member" << v;
                        share_group_unlink_locked(v);
                    }
                }
            } else {
                members.push_back(var);
            }
            if (members.empty())
                continue;

            if (new_storage) {
                // Validate every member BEFORE releasing ownership out of `new_storage`.
                for (Var* v : members) {
                    const int64 v_span = v->storage_span_bytes();
                    const bool empty_v = (v_span == 0);
                    ASSERT(empty_v || (v_span > 0
                        && v->storage_offset_bytes <= total
                        && static_cast<size_t>(v_span) <= total - v->storage_offset_bytes))
                        << "Migrated member exceeds VarStorage capacity:" << v;
                }
                VarStorage* ns = new_storage.release_raw();
                if (members.size() > 1)
                    ns->retain(static_cast<uint32_t>(members.size() - 1));
                for (Var* v : members) {
                    const bool empty_v = (v->storage_span_bytes() == 0);
                    v->mem_ptr = empty_v
                        ? ns->base_ptr
                        : static_cast<void*>(static_cast<char*>(ns->base_ptr) + v->storage_offset_bytes);
                    v->storage_capacity_bytes = ns->capacity_bytes;
                    v->allocation = ns->allocation;
                    v->allocator = ns->allocator;
                    atomic_store_release_ptr(&v->storage, ns);
                }
            } else {
                // Zero-byte allocation returned nullptr: unlink ring and bind
                // all 0-span members to the unbacked empty target allocation.
                for (Var* v : members) {
                    if (v->share_next) share_group_unlink_locked(v);
                    v->mem_ptr = nullptr;
                    v->storage_capacity_bytes = 0;
                    v->allocation = fresh.allocation;
                    v->allocator = fresh.allocator;
                    atomic_store_release_ptr(&v->storage, static_cast<VarStorage*>(nullptr));
                }
                fresh.ptr = nullptr;
                fresh.allocator = nullptr;
                fresh.allocation = 0;
                fresh.size = 0;
            }
            displaced = DetachedVarStorage::from_storage(
                old_storage.get(), static_cast<uint32_t>(members.size()));
            return true;
        }
    }
}
static bool needs_storage_group_migration(Var* var) {
    if (!var->mem_ptr) return false;
    if (var->share_next != nullptr) return true;
    VarStorage* st = atomic_load_acquire_ptr(&var->storage);
    if (!st) return false;
    // Keep external pins (.data, DLPack, async copy, FetchOp) on an intact
    // old_storage while moving `var` onto a new VarStorage of full capacity.
    if (st->ref_count() > 1) return true;
    // A sole-owner promoted backed-empty view must preserve its logical
    // offset and verified physical backing capacity across device migration.
    if (var->storage_span_bytes() == 0 && var->storage_capacity_bytes > 0)
        return true;
    return false;
}

// Migrate a sole non-empty owner (unpromoted singleton or demotable VarStorage
// with ref_count == 1): copy only its live span, rebase offset to 0, and
// revalidate under `share_ring_mutex()` before commit. If a concurrent alias or
// external pin arrived while `backend_copy` released the GIL, drop speculative
// buffers outside the lock and fall back to transactional `migrate_storage_group`.
static void migrate_sole_owner(Var* var, Allocator* allocator, size_t move_bytes, bool to_gpu) {
    VarPtr var_hold(var);
    bool fallback_group = false;
    for (;;) {
        VarStoragePtr pin;
        void* src_ptr = nullptr;
        Allocator* src_alloc = nullptr;
        size_t src_token = 0;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            if (!var->mem_ptr || !var->allocator) return;
            if (!to_gpu) {
                if (!var->allocator->is_cuda()) return;
                if (var->allocator != &delay_free && var->allocator->is_managed()) return;
            } else {
                if (var->allocator->is_cuda() && var->allocator == allocator) return;
            }
            if (needs_storage_group_migration(var)) {
                fallback_group = true;
                break;
            }
            if (var->storage) pin = VarStoragePtr::retain(var->storage);
            src_ptr = var->mem_ptr;
            src_alloc = var->allocator;
            src_token = var->allocation;
        }
        Allocation fresh(allocator, move_bytes);
        backend_copy(fresh.ptr, allocation_device(allocator), src_ptr,
                     allocation_device(src_alloc), move_bytes);
        DetachedVarStorage detached;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            const bool unchanged = var->mem_ptr == src_ptr
                && var->allocator == src_alloc
                && var->allocation == src_token
                && var->storage == pin.get()
                && var->share_next == nullptr
                && (!pin || pin->ref_count() == 2u);
            if (!unchanged) {
                if (needs_storage_group_migration(var)) {
                    fallback_group = true;
                    break;
                }
                continue;
            }
            detached = detach_var_storage_locked(var);
            var->storage_offset_bytes = 0;
            var->storage_capacity_bytes = static_cast<int64>(fresh.size);
            var->allocation = fresh.allocation;
            var->allocator = fresh.allocator;
            var->mem_ptr = fresh.ptr;
        }
        fresh.ptr = nullptr;
        fresh.allocator = nullptr;
        fresh.allocation = 0;
        fresh.size = 0;
        return;
    }
    if (fallback_group)
        migrate_storage_group(var, allocator, to_gpu);
}
#endif

void migrate_to_cpu(Var* var, Allocator* allocator) {
    var->require_storage("storage migration");
    ASSERT(!var->borrowed_storage) << "Cannot migrate borrowed scratch var" << var;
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
    // Any share ring, externally pinned VarStorage, or backed-empty VarStorage
    // migrates transactionally preserving full capacity and offsets.
    if (PREDICT_BRANCH_NOT_TAKEN(needs_storage_group_migration(var))
        && var->allocator && var->allocator->is_cuda()
        && (var->allocator == &delay_free || !var->allocator->is_managed())
        && migrate_storage_group(var, allocator, false))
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
    if (var->allocator == &delay_free || !var->allocator->is_managed()) {
        if (!var->allocator->is_cuda()) return;
        migrate_sole_owner(var, allocator, move_bytes, false);
    }
    #endif
}


void migrate_to_gpu(Var* var, Allocator* allocator) {
    var->require_storage("storage migration");
    ASSERT(!var->borrowed_storage) << "Cannot migrate borrowed scratch var" << var;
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
    // Any share ring, externally pinned VarStorage, or backed-empty VarStorage
    // migrates transactionally preserving full capacity and offsets.
    if (PREDICT_BRANCH_NOT_TAKEN(needs_storage_group_migration(var))
        && migrate_storage_group(var, allocator, true))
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
    migrate_sole_owner(var, allocator, move_bytes, true);
    #endif
}

} // jittor
