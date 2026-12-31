// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <limits>
#include "runtime/tensor_placement.h"
#include "core/common.h"
#include "core/node.h"
#include "core/node_pool.h"
#include "core/storage_version.h"
#include "core/var_storage.h"
#include "utils/cstr.h"
#include "utils/fast_shared_ptr.h"

namespace jittor {

constexpr size_t alignment = 32;
struct VarHolder;
struct GradCallback;

template <class T>
inline T* atomic_load_acquire_ptr(T* const* addr) noexcept {
#ifdef _MSC_VER
    T* val = *reinterpret_cast<T* const volatile*>(addr);
    std::atomic_thread_fence(std::memory_order_acquire);
    return val;
#else
    return __atomic_load_n(addr, __ATOMIC_ACQUIRE);
#endif
}

template <class T>
inline void atomic_store_release_ptr(T** addr, T* val) noexcept {
#ifdef _MSC_VER
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<T* volatile*>(addr) = val;
#else
    __atomic_store_n(addr, val, __ATOMIC_RELEASE);
#endif
}

// Autograd view provenance is independent of both graph-node liveness and the
// weak storage writeback owner. Keeping only small policy objects here lets an
// alias outlive its source's Python wrapper without keeping any Var alive.
struct AutogradAliasState {
    std::shared_ptr<AutogradAliasState> source;
    std::shared_ptr<uint64> version = std::make_shared<uint64>(0);
    // Creation epoch for unrecorded views; last observed history epoch for
    // recorded views. Physical refresh never consumes this epoch.
    uint64 creation_version = 0;
    bool own_requires_grad = false;
    bool inherit_requires_grad = false;
    bool created_without_grad = false;
    bool recorded_view_history = false;
    bool custom_backward_view = false;
    bool multi_output_view = false;
    // Set only by _physical_storage_window, never inferred from size or strides.
    bool physical_window = false;
    // Source eligibility of the real producer built by the latest refresh.
    bool source_edge_enabled = false;
    bool requires_grad() const {
        for (auto* state = this; state; state = state->source.get()) {
            if (state->own_requires_grad) return true;
            if (!state->inherit_requires_grad) return false;
        }
        return false;
    }
    inline uint64 load_version() const noexcept {
        if (!version) return 0;
#ifdef _MSC_VER
        uint64 val = *reinterpret_cast<const volatile uint64*>(version.get());
        std::atomic_thread_fence(std::memory_order_acquire);
        return val;
#else
        return __atomic_load_n(version.get(), __ATOMIC_ACQUIRE);
#endif
    }
    inline uint64 bump_version() noexcept {
        if (!version) return 0;
#ifdef _MSC_VER
        std::atomic_thread_fence(std::memory_order_release);
        uint64 val = static_cast<uint64>(
            _InterlockedIncrement64(reinterpret_cast<volatile long long*>(version.get())));
        std::atomic_thread_fence(std::memory_order_acquire);
        return val;
#else
        return __atomic_add_fetch(version.get(), uint64(1), __ATOMIC_ACQ_REL);
#endif
    }
    bool stale_unrecorded_view() const {
        return created_without_grad && source && source->requires_grad()
            && load_version() != creation_version;
    }
};

struct Var final : Node {
    JT_DECLARE_NODE_POOL()
    // Metadata-only tensors never own or materialize a storage allocation.
    bool is_meta = false;
    // Set while Tier-0 scratch (`TempVarGuard`) temporarily lends an external
    // `Allocation` to this Var's cached pointers; blocks promotion, export,
    // aliasing, and migration until restored. Fits in padding after `is_meta`.
    bool borrowed_storage = false;
    void require_storage(const char* action) const {
        USER_CHECK(!is_meta) << action << "is unavailable for a meta tensor: no data storage";
    }
    NanoVector shape;
    // Element strides; empty means the canonical dense layout. Offset remains
    // represented by mem_ptr relative to the shared allocation's base.
    NanoVector storage_strides;
    size_t storage_offset_bytes = 0;
    // Verified physical allocation size in bytes propagated across shared views,
    // independent of whether a logical writeback VarView is attached.
    int64 storage_capacity_bytes = -1;
    int64 storage_stride(uint axis) const;
    int64 storage_span_bytes() const;
    bool is_contiguous() const;
    // Bit `d` is set when axis `d` advances the physical index, i.e. its stride
    // is not zero. A kernel that walks this var by unflattening a linear index
    // needs neither the modulo nor the division belonging to a cleared bit, so
    // this belongs in the JIT key: it is the shape of the index arithmetic, and
    // unlike the stride values themselves it takes only a handful of values.
    uint stride_pattern() const;
    void set_storage_strides(NanoVector strides);
    void set_storage_strides(const vector<int64>& strides);
    cstr name;
    fast_shared_ptr<loop_options_t> loop_options;
    // Tensor hooks act on the complete gradient of this node, including
    // when the node itself is a requested differentiation target.
    std::shared_ptr<GradCallback> grad_hook;
    std::shared_ptr<AutogradAliasState> autograd_alias;
    // A .data storage replacement may change visible shape without changing
    // the recorded producer/accumulator's gradient contract. Allocated only
    // on that exceptional transition; ordinary Vars carry no shape copy.
    std::shared_ptr<const NanoVector> recorded_gradient_shape;
    void refresh_alias_requires_grad();
    void check_alias_history() const;
    // Atomic: constructed and released from the compile workers too.
    static std::atomic<int64> number_of_lived_vars;

    // this var will be generated after alloc.
    void* mem_ptr = nullptr;
    Allocator* allocator = nullptr;
    // Handle the allocator hands back from alloc(); its meaning belongs to
    // `allocator` and to nothing else. It used to have no initializer at all --
    // the only member of Var that had none -- so before alloc() it held stack
    // or heap residue, which the "already shared in place" checks in
    // getitem_op/setitem_op compare for equality.
    size_t allocation = 0;
    // Allocation identity is (allocator, allocation); mem_ptr names the first
    // logical element, at storage_offset_bytes from that allocation's origin.
    // storage_strides maps logical indices to physical elements, including
    // zero strides. size remains logical bytes; allocation/copy/free accounting
    // uses storage_span_bytes(), never the expanded logical footprint.
    //
    // `share_src` and `share_offset` are that base and that byte offset while
    // the alias is still a *request*; alloc() serves it and clears them, and
    // from then on the established relationship is the ring below. These two
    // used to be stored in `allocator` and `allocation`, the
    // Var* reinterpreted as an Allocator*, told apart from a real allocator
    // only by mem_ptr == nullptr. So every `var->allocator->is_cuda()` that
    // could be reached between share_with() and alloc() was a virtual call on a
    // Var, and no caller could ask "is this var sharing?" without knowing that
    // unwritten rule.
    Var* share_src = nullptr;
    int64 share_offset = 0;
    AtomicStorageVersionPtr storage_mutation_version;
    inline StorageVersionPtr peek_storage_version() const {
        return storage_mutation_version.load();
    }
    inline StorageVersionPtr storage_version_token() {
        return storage_mutation_version.get_or_create(id);
    }
    inline void set_storage_version(StorageVersionPtr token) {
        storage_mutation_version.store(move(token));
    }
    inline void note_storage_mutation() {
        storage_version_token()->value.fetch_add(1, std::memory_order_relaxed);
    }
    // Caller must hold graph_mutation_mutex() whenever async_exec_inflight != 0:
    // graph_mutation_mutex() is the synchronization contract protecting both
    // autograd_alias shared_ptr publication and *version updates between the
    // async worker and main-thread bindings (GraphEntryScope).
    inline void note_autograd_alias_mutation(Var* other = nullptr) {
        if (autograd_alias) autograd_alias->bump_version();
        if (other && other != this && other->autograd_alias
                && (!autograd_alias
                    || other->autograd_alias->version != autograd_alias->version)) {
            other->autograd_alias->bump_version();
        }
    }
    int64 size, num;
    // A live representative of the exact-Var holder ring, or nullptr when
    // no holder is published. VarHolder owns its non-owning ring links.
    VarHolder* holder = nullptr;
    // The CUDA device this Var lives on, or will be computed on; -1 when no
    // CUDA device exists. Fixed when the Var is created: an op's outputs take
    // their inputs' device (Op::propagate_device), a source op takes the
    // current device. Host residency is a different axis -- a Var migrated to
    // the CPU keeps its device_id and goes back to that device.
    int device_id = -1;
    // How many of the holders owning this Var are a step capture's record of
    // it as state (`state_capture_end`): the Var the captured graph reads, put
    // back under its holder after every replay. Such a record adopts whatever
    // the holder holds before the graph runs again (`_adopt` in
    // step_capture.py), so it does not need the bytes to stay as they are --
    // an in-place update may write them (see setitem_inplace). Maintained by
    // VarHolder::capture_record.
    uint16_t capture_owners = 0;
    TensorPlacement placement;
    // Circular list of the vars that currently point into one allocation.
    // `share_src` above is only the *request*, and alloc() clears it once it
    // is served; from then on a child is indistinguishable from its parent
    // (same allocator, same allocation, a mem_ptr inside the parent's block),
    // so without this ring nothing can tell that moving one var's memory would
    // break another var's view of it -- see migrate_group in mem/allocator.cc.
    // Both null means "not shared"; a var is never alone in a ring.
    Var* share_prev = nullptr;
    Var* share_next = nullptr;
    // Promoted physical storage owner shared across aliases, export pins,
    // async copies, or executor takeover; null for an unpromoted singleton.
    VarStorage* storage = nullptr;
    // The Var-private half of the flag word. Reaching these needs a Var*, so
    // a bare Node* cannot read a bit whose meaning depends on being a Var --
    // which is the invariant the flag layout has always assumed and never
    // enforced (see NodeFlags in node.h).
    inline void set_flag(VarFlags::Flags f, int a=1, int nbits=1)
        { flags.set_bit((int)f, a, nbits); }
    inline NodeFlags::nf_t flag(VarFlags::Flags f, int nbits=1) const
        { return flags.get_bit((int)f, nbits); }

    inline bool is_float() const { CHECK_EXIST; return ns.is_float(); }
    inline int dsize() const { CHECK_EXIST; return ns.dsize(); }
    inline NanoString dtype() const { CHECK_EXIST; return ns; }
    inline NanoString& dtype() { CHECK_EXIST; return ns; }
    // True when this Var still carries an unresolved negative dynamic extent
    // (including shapes like [-N, 0] where `num == 0`). By `Var::numel()`, any
    // negative extent forces `num <= 0`, so `num > 0` guarantees concrete shape.
    inline bool has_dynamic_shape() const noexcept {
        if (PREDICT_BRANCH_NOT_TAKEN(num <= 0)) {
            if (num < 0) return true;
            for (size_t i = 0; i < shape.size(); ++i)
                if (shape[i] < 0) return true;
        }
        return false;
    }
    // True when this Var's physical storage layout (strides / offset / aliasing)
    // is still provisional because its producer has unresolved dynamic inputs or
    // layout-dependent shape inference pending (even when logical shape is concrete).
    bool has_unresolved_storage_layout_slow() const;
    inline bool has_unresolved_storage_layout() const {
        if (PREDICT_BRANCH_NOT_TAKEN(!is_finished() && !_inputs.empty()))
            return has_unresolved_storage_layout_slow();
        return false;
    }
    template <typename T>
    inline T* ptr() { CHECK_EXIST; require_storage("data access"); check_backward_storage_read(this); return (T*)mem_ptr; }
    inline Op* input() { CHECK_EXIST; return _inputs.size() ? (Op*)_inputs.front() : (Op*)nullptr; }
    // Whether anything will read this var's value: a downstream op on a path to
    // a requested result, or a holder (a Python reference, a sync target). This
    // is the backward liveness the executor already tracks (node.h, b2 var
    // holder / b3 output with b>0), valid while the producing op runs -- the var
    // is not freed until its last reader has. A multi-output op whose k-th output
    // is not wanted (a conv backward asked for the weight gradient only, its input
    // gradient discarded) reads false here and can skip that output's work; one
    // output being wanted is why the op runs at all. A result the caller keeps --
    // `jt.grad(loss, [x])` held in Python -- is wanted through its holder, so this
    // stays true for it.
    inline bool is_result_needed() const { CHECK_EXIST; return liveness.backward.active(); }
    inline Caster<Op*, Node::output_t> outputs()  { CHECK_EXIST; return &_outputs; }
    inline Caster<Node::var_output_t, Node::output_t> outputs_with_index() { CHECK_EXIST; return &_outputs; }
    inline Op* input(uint i) { return Node::input(i)->op(); }
    inline Op* output(uint i) { return Node::output(i)->op(); }

    Var(NanoVector shape, NanoString dtype);
    // Lightweight eager accelerator Var constructor: skips ambient
    // PyContextVar placement lookup, current_device(), and compile_options copy.
    Var(NanoVector shape, NanoString dtype, Device dev, bool is_scalar);

    string to_string();
    int64 numel();
    void set_shape(NanoVector shape);
    bool alloc(Allocator* allocator);
    void share_with(Var* x, int64 offset = 0);
    // Whether alloc() still owes this var an aliased buffer.
    inline bool is_sharing() const {
        CHECK_EXIST;
        return atomic_load_acquire_ptr(&share_src) != nullptr;
    }
    // Synchronized read of storage_offset_bytes when an async batch may be in flight.
    size_t current_storage_offset_bytes() const;
    // Whether two distinct vars are members of the same established share ring.
    bool shares_allocation_with(const Var* other) const;
    // Whether two distinct vars point into the same promoted physical backing
    // (including temporary executor takeover outside the persistent share ring).
    bool same_backing_storage(const Var* other) const;
};

// Maintain the share ring described above. Linking happens once, in
// Var::alloc / materialize_shared_storage_alias, when the underlying allocator
// accepts the share; unlinking happens wherever a var stops pointing at that
// allocation.
void share_group_link(Var* parent, Var* child);
void share_group_unlink(Var* v);
// Held by every change to and walk of a share ring (see var.cc).
EXTERN_LIB std::mutex& share_ring_mutex();
// share_group_link / share_group_unlink for a caller that holds share_ring_mutex().
void share_group_link_locked(Var* parent, Var* child);
void share_group_unlink_locked(Var* v);
// Transfer a fresh `Allocation` into an unpromoted singleton `Var`, recording
// its exact requested release size (`storage_capacity_bytes`) and zero offset.
// Clears `alloc` on transfer.
EXTERN_LIB void adopt_var_allocation(Var* v, Allocation& alloc);
// Caller holds `share_ring_mutex()`. Promotes an eligible materialized
// singleton `Var` to a pooled immutable `VarStorage` (refcount=1), or returns
// its existing `VarStorage*`. Returns nullptr if unbacked or borrowed scratch.
EXTERN_LIB VarStorage* ensure_var_storage_locked(Var* v);
// Atomically promotes (if needed) and acquires a retained `VarStoragePtr` pin
// on `v`'s current physical backing under `share_ring_mutex()`.
EXTERN_LIB VarStoragePtr pin_var_storage(Var* v);
// Caller holds `share_ring_mutex()`. Unlinks `v` from its share ring, clears
// its storage/cached pointer fields, and returns a `DetachedVarStorage` whose
// destructor MUST run after `share_ring_mutex()` is released.
EXTERN_LIB DetachedVarStorage detach_var_storage_locked(Var* v);
// Atomically detaches `v`'s existing storage (released outside the ring lock)
// and installs a fresh singleton `Allocation`.
EXTERN_LIB void replace_var_allocation(Var* v, Allocation& fresh);
// Caller holds `share_ring_mutex()`. Binds `out` to `dying_source`'s physical
// backing for temporary executor takeover WITHOUT linking `out` into the
// persistent share ring. Rejects externally pinned storage (`refs != expected_owners`).
EXTERN_LIB bool bind_reused_storage_locked(
    Var* out, Var* dying_source, uint32_t expected_owners = 1);
// Bind `view` directly to `source`'s already-materialized storage allocation at
// byte offset `rel_offset_bytes` relative to `source`'s logical origin. Atomically
// promotes `source` to a `VarStorage` if needed, validates checked bounds,
// retains `VarStorage`, propagates cached fields/placement, and links the share
// ring under one `share_ring_mutex()` hold. Leaves `view` unmodified on failure.
EXTERN_LIB bool materialize_shared_storage_alias(
    Var* view,
    Var* source,
    int64 rel_offset_bytes = 0,
    bool share_version = true,
    bool inherit_placement = false);

struct VarPtr {
    Var* ptr;
    
    inline
    VarPtr(Var* ptr=nullptr) : ptr(ptr) {
        if (ptr) {
            ptr->own_both_liveness();
        }
    }
    
    inline
    VarPtr(VarPtr&& other) {
        ptr = other.ptr;
        other.ptr = nullptr;
    }
    
    inline
    VarPtr(const VarPtr& other) : VarPtr(other.ptr) {
    }
    
    inline
    VarPtr(NanoVector shape, NanoString dtype) {
        ptr = new Var(shape, dtype);
        ptr->own_both_liveness();
    }
    
    inline
    ~VarPtr() { free_liveness(); }
    
    inline
    void free_liveness() {
        if (ptr) {
            auto tmp = ptr;
            ptr = nullptr;
            tmp->release_both_liveness();
        }
    }
    
    inline Var* operator->() { return ptr; }
    inline operator Var*() { return ptr; }
    inline operator bool() { return ptr; }
    
    inline VarPtr& operator=(VarPtr&& other) {
        free_liveness();
        ptr = other.ptr;
        other.ptr = nullptr;
        return *this;
    }

    void set_stop_grad(bool stop_grad);
};

// RAII owner for a batch of Vars: takes graph_mutation_mutex() once per bulk
// own or bulk release instead of once per VarPtr. Individual slots may be
// released early (and nulled) via release_indices / release_index; clear() and
// destruction batch-release all remaining non-null pointers and preserve
// vector capacity for BatchState reuse.
struct VarPtrBatch {
    SmallVector<Var*, 4> vars;

    VarPtrBatch() = default;
    ~VarPtrBatch() { clear(); }
    VarPtrBatch(const VarPtrBatch&) = delete;
    VarPtrBatch& operator=(const VarPtrBatch&) = delete;
    VarPtrBatch(VarPtrBatch&& other) noexcept : vars(move(other.vars)) {
        other.vars.clear();
    }
    VarPtrBatch& operator=(VarPtrBatch&& other) noexcept {
        if (this != &other) {
            clear();
            vars = move(other.vars);
            other.vars.clear();
        }
        return *this;
    }

    inline bool empty() const { return vars.empty(); }
    inline size_t size() const { return vars.size(); }
    inline void reserve(size_t n) { vars.reserve(n); }
    inline Var* operator[](size_t i) const { return vars[i]; }

    inline void own_all(const vector<Var*>& src) {
        const size_t n = src.size();
        if (n == 0) return;
        vars.reserve(vars.size() + n);
        own_both_liveness_batch(src.data(), n);
        for (size_t i = 0; i < n; ++i) vars.push_back(src[i]);
    }

    inline void own_all_locked(const vector<Var*>& src) {
        const size_t n = src.size();
        if (n == 0) return;
        vars.reserve(vars.size() + n);
        own_both_liveness_batch_locked(src.data(), n);
        for (size_t i = 0; i < n; ++i) vars.push_back(src[i]);
    }

    inline void push(Var* v) {
        if (!v) {
            vars.push_back(nullptr);
            return;
        }
        vars.reserve(vars.size() + 1);
        v->own_both_liveness();
        vars.push_back(v);
    }

    inline void release_index(int idx) {
        Var* v = vars[idx];
        if (!v) return;
        vars[idx] = nullptr;
        v->release_both_liveness();
    }

    inline void release_indices(const vector<int>& indices) {
        const size_t m = indices.size();
        if (m == 0) return;
        if (m == 1) {
            release_index(indices[0]);
            return;
        }
        if (m <= 64) {
            Var* buf[64];
            size_t count = 0;
            for (size_t i = 0; i < m; ++i) {
                int idx = indices[i];
                Var* v = vars[idx];
                if (v) {
                    vars[idx] = nullptr;
                    buf[count++] = v;
                }
            }
            if (count) release_both_liveness_batch(buf, count);
            return;
        }
        vector<Var*> buf;
        buf.reserve(m);
        for (int idx : indices) {
            Var* v = vars[idx];
            if (v) {
                vars[idx] = nullptr;
                buf.push_back(v);
            }
        }
        if (!buf.empty()) release_both_liveness_batch(buf.data(), buf.size());
    }

    inline void release_indices_locked(const vector<int>& indices) {
        const size_t m = indices.size();
        if (m == 0) return;
        if (m == 1) {
            Var* v = vars[indices[0]];
            if (v) {
                vars[indices[0]] = nullptr;
                release_both_liveness_batch_locked(&v, 1);
            }
            return;
        }
        if (m <= 64) {
            Var* buf[64];
            size_t count = 0;
            for (size_t i = 0; i < m; ++i) {
                int idx = indices[i];
                Var* v = vars[idx];
                if (v) {
                    vars[idx] = nullptr;
                    buf[count++] = v;
                }
            }
            if (count) release_both_liveness_batch_locked(buf, count);
            return;
        }
        vector<Var*> buf;
        buf.reserve(m);
        for (int idx : indices) {
            Var* v = vars[idx];
            if (v) {
                vars[idx] = nullptr;
                buf.push_back(v);
            }
        }
        if (!buf.empty()) release_both_liveness_batch_locked(buf.data(), buf.size());
    }

    inline void clear() {
        if (vars.empty()) return;
        struct ClearOnExit {
            SmallVector<Var*, 4>& v;
            ~ClearOnExit() { v.clear(); }
        } guard{vars};
        release_both_liveness_batch(vars.begin(), vars.size());
    }

    inline void clear_locked() {
        if (vars.empty()) return;
        struct ClearOnExit {
            SmallVector<Var*, 4>& v;
            ~ClearOnExit() { v.clear(); }
        } guard{vars};
        release_both_liveness_batch_locked(vars.begin(), vars.size());
    }
};

// Some constructors only decide to forward: from their arguments alone they
// build another value and hand it on (`Op::forward`), and the op itself is
// deleted unused -- one operator in seven in a DeepMill detect loop, each paying
// for a full construction. An operator type that can make that decision first
// declares `static VarPtr forward_before_construct(...)` taking its
// constructor's arguments, returning the value it would forward to, or null
// when it has to be constructed after all. Its op maker asks before `new`;
// for any other operator type this is a null VarPtr and costs nothing.
template<class OpT, class... Args>
inline auto forward_before_construct(int, Args&&... args)
    -> decltype(OpT::forward_before_construct(std::forward<Args>(args)...)) {
    return OpT::forward_before_construct(std::forward<Args>(args)...);
}
template<class OpT, class... Args>
inline VarPtr forward_before_construct(long, Args&&...) { return VarPtr(); }

std::ostream& operator<<(std::ostream& os, const Var& var);
std::ostream& operator<<(std::ostream& os, const Var* var);
std::ostream& operator<<(std::ostream& os, const VarPtr& v);

VarPtr contiguous_storage(Var* value);
/**
 * Cast a floating operand to the dtype an operator will compute it in.
 *
 * `dtype` is the operator's chosen compute (and output) dtype -- for a
 * convolution, `dtype_infer(x->ns, w->ns)`. Under the auto-mixed-precision
 * register that can be narrower than the operand: with ``amp_prefer16`` a
 * float32 convolution is asked for a float16 result. An elementwise kernel
 * absorbs that (its generated code converts on store), but a library that
 * needs one dtype for every operand -- cuDNN -- has no algorithm for
 * "float32 in, float16 out" and the operator dies on ``best_algo_idx == -1``.
 * Torch's autocast casts the operands *before* building the operator; this is
 * that cast, for the operators whose compute dtype is not simply their
 * inputs' (see ``conv`` and its backward ops).
 *
 * Returns an owner only when a cast is needed, nullptr otherwise. The caller
 * must keep it alive until the operator that consumes the cast has recorded
 * it as an input -- the ``forward``ed-op pattern does this.
 */
VarPtr cast_operand_to_compute_dtype(Var* value, NanoString dtype);
// The constructor arguments a CPU-scalar adaptation may replace. Every
// construction of an operator that accepts such operands builds one -- every
// binary op does -- so its usual handful of slots stays inline rather than
// costing a heap allocation and a free per op.
using PlacementInputs = SmallVector<Var**, 4>;
void adapt_cpu_scalar_operands(const PlacementInputs& inputs, vector<VarPtr>& owners);
inline void collect_placement_inputs(Var*& value, PlacementInputs& inputs) { inputs.push_back(&value); }
inline void collect_placement_inputs(vector<Var*>& values, PlacementInputs& inputs) {
    for (auto*& value : values) inputs.push_back(&value);
}
template<class Operator>
void adapt_storage_input(Var*& value, vector<VarPtr>& owners) {
    if (Operator::accepts_storage_strides || !value || value->is_contiguous()) return;
    USER_CHECK(!Operator::mutates_storage_inputs)
        << "Writable kernel inputs require contiguous storage";
    owners.emplace_back(contiguous_storage(value));
    value = owners.back().ptr;
}
template<class Operator>
void adapt_storage_input(vector<Var*>& values, vector<VarPtr>& owners) {
    for (auto*& value : values) adapt_storage_input<Operator>(value, owners);
}

// While a batch is in flight, the vars whose storage `free_var_mem` released
// while it ran; null the rest of the time, so the ordinary free path pays one
// predictable branch and no allocation. Phase 7 of `run_exec_plan` reads it:
// what it needs to know about a var with no memory is whether the release
// happened *during this batch*, and that is a fact about an event rather than
// about a counter (KI-EXEC-005). Written only under `graph_mutation_mutex()`,
// which is the lock `Node::free()` -- the one caller of `free_var_mem` -- is
// already holding.
EXTERN_LIB vector<Var*>* batch_released_vars;

// Release a var's storage: unlink it from any share ring, clear `mem_ptr`,
// `allocator` and `allocation`, and only then hand the block back. Clearing
// first is what makes a concurrent second release a no-op instead of a double
// free (the shared-parameter storage race), so every path that drops a var's storage goes through
// here rather than calling `allocator->free` itself.
void free_var_mem(Var* v);

} // jittor
