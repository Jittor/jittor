// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/composite/array_op.h"
#include "ops/composite/fetch_op.h"
#include "mem/allocator.h"
#include "mem/allocator/cuda_dual_allocator.h"
// migration_device() calls current_device(); without this the declaration
// only arrives through cuda_dual_allocator.h, whose whole body is inside
// #ifdef HAS_ACCELERATOR, so a CPU-only core does not compile.
#include "runtime/device.h"
#include "runtime/holder_state.h"
#include <unordered_set>

namespace jittor {

inline bool var_has_dynamic_shape(const Var* v) noexcept {
    return v && v->has_dynamic_shape();
}

struct VarHolder;
struct GradCallback;
// A caller with a successful device-synchronous receipt may publish the
// existing bytes through an inputless, finished storage owner. No sync here.
VarPtr ready_storage_alias(VarHolder* source);
VarPtr ready_storage_alias_var(Var* original, std::shared_ptr<uint64> alias_version);
// @pyjt(submit_pending_fetches)
void submit_pending_fetches();
VarPtr make_meta_empty_var(vector<int64> shape, NanoString dtype=ns_float32,
    vector<int64> strides=vector<int64>());
// @pyjt(meta_empty)
VarHolder* meta_empty(vector<int64> shape, NanoString dtype=ns_float32,
    vector<int64> strides=vector<int64>());
// Metadata-only detached view. Offset is in elements from base's logical
// origin; the requested physical window must fit inside base's own span.
// @pyjt(meta_strided_view)
VarHolder* meta_strided_view(VarHolder* base, vector<int64> shape,
    vector<int64> strides, int64 offset=0);
// Metadata-only conversion to meta device. Records a graph-only autograd edge
// when grad is enabled and `src` requires gradients; otherwise returns a
// detached leaf so real storage is never pinned.
// @pyjt(meta_to)
VarHolder* meta_to(VarHolder* src, NanoString dtype=ns_void,
    vector<int64> strides=vector<int64>());

// Return the previous setting so nested frontend scopes restore it exactly.
// @pyjt(_set_meta_construction)
bool set_meta_construction(bool enabled);
VarPtr detach(Var* x);
VarPtr device_copy(Var* x, int device);

/** What ``v = y[expr]`` records, so that a later write through ``v`` can reach
 * ``y``.
 *
 * A ``Var`` is a graph node and a ``VarHolder`` is the name bound to one, so
 * "write in place" cannot mean "store into a buffer" here the way it does in
 * an eager framework: the base's *name* is rebound to a ``setitem`` over this
 * slice expression. What a caller can observe is the same either way, and the
 * storage underneath genuinely is shared whenever the slice is contiguous (see
 * getitem_contiguous_inplace).
 *
 * This used to be inferred instead of recorded. The old ancestry query walked
 * the producing op graph backwards looking for getitem ops, which could only
 * ever answer for the cases it could recognise: at most ten levels, and every
 * level a single integer. ``y[1:4].assign(...)`` fell outside that and was
 * silently dropped. A record costs one allocation per basic index and answers
 * for every depth and every basic-index expression.
 *
 * ``base`` is weak on purpose. Owning it would make ``y`` outlive every slice
 * ever taken of it, which changes every lived-Var count in the tree and buys
 * nothing observable: a base no one names can only be read back through this
 * view. ``~VarHolder`` clears the pointer in each of its views instead, and a
 * view whose base is gone assigns locally.
 *
 * That is only affordable because a view of a view is *flattened* when it is
 * recorded: ``steps`` runs from a root holder all the way down, so the
 * intermediates in ``y[1][2]`` need not survive the expression that produced
 * them -- and the one holder the record does depend on is the one the caller
 * named. Write-through rebuilds each intermediate from the root with a
 * ``getitem``, which is exactly the value it had.
 *
 * Only basic indexing is recorded, which is torch's rule too. An advanced index
 * is a gather, its result is a copy, and its ``VarSlice``s hold ``Var*``s that
 * this record would outlive.
 */
struct VarViewStep {
    enum Kind { Slice, Transpose, Expand, Reshape, Reinterpret, Strided, Conj } kind;
    VarSlices slices;
    NanoVector axes;
    NanoVector strides;
    int64 storage_offset = 0;
    NanoString dtype = ns_void;
    bool preserve_grad = false;
    explicit VarViewStep(Kind kind)
        : kind(kind), slices(0) {}
    explicit VarViewStep(VarSlices&& value)
        : kind(Slice), slices(move(value)) {}
    explicit VarViewStep(NanoVector value)
        : kind(Transpose), slices(0), axes(move(value)) {}
    VarViewStep(Kind kind, NanoVector value)
        : kind(kind), slices(0), axes(move(value)) {}
    VarViewStep(NanoVector shape, NanoString dtype, bool preserve_grad = false)
        : kind(Reinterpret), slices(0), axes(move(shape)), dtype(dtype),
          preserve_grad(preserve_grad) {}
    VarViewStep(NanoVector shape, NanoVector strides, int64 storage_offset,
                NanoString dtype = ns_void)
        : kind(Strided), slices(0), axes(move(shape)), strides(move(strides)),
          storage_offset(storage_offset), dtype(dtype) {}
};

struct VarView {
    VarHolder* base;
    VarHolder* owner;
    // Index expressions from `base` down to this view, outermost first.
    vector<VarViewStep> steps;
    // Siblings in `base->views`, so that base's destructor can find us.
    VarView* prev = nullptr;
    VarView* next = nullptr;
    // Logical transpose/writeback provenance need not share an allocation.
    // Keep the actual physical relationship after a temporary base expires.
    bool physical_storage = false;
    // When `!physical_storage`, the number of leading logical steps up to the
    // nearest materialized physical allocation and that allocation's size in bytes.
    size_t physical_step_offset = 0;
    int64 physical_root_bytes = -1;
    // Optional frontend ownership of the actual Python root. The native
    // writeback pointer above remains weak and may be severed by .data.
    PyObject* base_owner = nullptr;
    // CPython weakref to `base->python_owner` so cyclic GC weakref callbacks
    // observe expiry before `tp_clear`/`tp_dealloc` run on `base`.
    PyObject* base_weakref = nullptr;
    // CPython weakref mirroring `base_owner` so cyclic GC weakref callbacks
    // also observe expiry before `tp_clear` drops the strong `base_owner`.
    PyObject* base_owner_weakref = nullptr;
    // Detached storage aliases (e.g. x.conj().detach()) keep writeback &
    // coherence against `base` without exposing it via public `_base`.
    bool detached_base = false;
    // Views derived from a detached storage alias preserve that detached leaf
    // in `base_owner` / `base_owner_weakref` and record how many leading steps
    // belong to the detached alias itself so refresh/autograd never cross detach().
    bool has_detached_grad_base = false;
    size_t grad_step_offset = 0;
    // Cached conjugation flags over `steps` so hot paths are O(1).
    bool has_conj = false;
    bool conj_parity = false;
    // Last base storage/alias versions reflected by a conjugated view's Var.
    StorageVersionPtr conj_base_token;
    uint64 conj_sync_version = 0;
    uint64 conj_alias_version = 0;
    inline void recompute_conj_flags() {
        bool found = false;
        bool parity = false;
        for (const auto& step : steps) {
            if (step.kind == VarViewStep::Conj) {
                found = true;
                parity = !parity;
            }
        }
        has_conj = found;
        conj_parity = parity;
    }
    ~VarView();
};

struct DataView {
    VarHolder* vh;
    void* ptr;
    NanoVector shape;
    NanoString dtype;
    NanoVector storage_strides;
};

/** The base object for the numpy array `Var.data` returns.
 *
 * It holds three claims, for different reasons:
 *
 *  - an allocator reference to the exact exported allocation. A later device
 *    consumer can migrate the Var and replace its storage while the ndarray
 *    still points at the old host block; Var liveness alone cannot pin it.
 *  - extra liveness on the Var that was current when `.data` was taken, even
 *    after the holder is rebound. The base used to be
 *    the VarHolder's PyObject, which pins the python wrapper but not the
 *    memory: `assign` keeps the wrapper and swaps a *different* Var into it,
 *    releasing the old one.  `a = v.data; v.assign(other); a[0]` then read
 *    freed memory while its base object was still perfectly alive.
 *  - a reference to the VarHolder's PyObject, because `Var.data`'s documented
 *    lifetime is that the view keeps the whole Var alive
 *    (tests/core/test_array.py::TestArray::test_data asserts exactly that:
 *    `del a` must not change liveness_info() while the view is held).
 *
 * Returns a new reference, or nullptr with the python error set.
 */
PyObject* new_var_data_owner(VarHolder* vh);

struct ItemData {
    // Widened from a flat int64 (8 bytes) to fit complex128 (16 bytes)
    // without the memcpy in VarHolder::item() overflowing into `dtype`.
    // `data` keeps its old name/type for every existing 8-byte-or-narrower
    // dtype's read sites; `bytes` is only for the complex128 (16-byte) path.
    union {
        int64 data;
        char bytes[16];
    };
    NanoString dtype;
};

typedef struct _object PyObject;

// @pyjt(Var)
// @attrs(heaptype)
struct VarHolder {
    Var* var;
    // Borrowed, set only once the holder really occupies a Python wrapper.
    // C++ construction temporaries never pretend to have a PyObject header.
    PyObject* python_owner = nullptr;
    // Lazily populated CPython weakref when this holder is observed as an
    // input to a storage-view op, so cyclic-GC weakref callbacks cannot
    // recover a dying owner through `_grad_storage_view_input()`.
    PyObject* python_owner_weakref = nullptr;
    bool retain_view_base_owner = false;
    void bind_python_owner(PyObject* owner, bool retain_view_base);
    void retain_python_view_base();
    inline PyObject* collectable_view_base() {
        return view ? view->base_owner : nullptr;
    }
    void clear_collectable_view_base();
    // @pyjt(_view_base_object)
    PyObject* view_base_object();
    // Live native writeback/storage carrier (`view->base`), never a stale
    // provenance grandparent after `.data` replacement.
    // @pyjt(_storage_view_base_object)
    PyObject* storage_view_base_object();
    // Walk one step up a live differentiable storage-view producer without
    // synchronizing or mutating device state.
    // @pyjt(_grad_storage_view_input)
    PyObject* grad_storage_view_input(VarHolder* anchor = nullptr);
    // Construct a reshape storage view without invoking
    // `schedule_pending_from_python()`, so read-only root canonicalization
    // never triggers implicit execution or synchronization.
    // @pyjt(_reshape_view_no_schedule)
    PyObject* reshape_view_no_schedule(NanoVector shape);

    // @pyjt(_input_no_schedule)
    PyObject* input_no_schedule(int i);
    // Flat 1-D view starting at allocation byte offset 0 through this var's
    // storage reach (`storage_offset_bytes + storage_span_bytes()`).
    // @pyjt(_storage_flat_view)
    VarHolder* storage_flat_view();
    // Re-anchor existing views of this root tensor onto a shared 1-D flat view
    // before changing this tensor's own shape/layout metadata in place.
    // @pyjt(_reanchor_views_to_flat)
    bool reanchor_views_to_flat(VarHolder* flat);
    HolderLink holder_link;
    HolderLink pending_link;
    // Non-owning ring of holders of this exact Var. Independent of the
    // runtime's all/pending lists: one Var can have several Python wrappers.
    // Null links mean this holder has explicitly released that membership.
    VarHolder* var_holder_prev = nullptr;
    VarHolder* var_holder_next = nullptr;
    // Set when this holder is a view of another one; see VarView.
    VarView* view = nullptr;
    // Head of the list of views onto this holder, so that destruction can tell
    // them their base is gone.
    VarView* views = nullptr;
    // Pre-mutation leaf Vars kept alive only while external forward graph ops
    // still consume them after a legal no_grad() in-place metadata mutation.
    vector<unique_ptr<VarHolder>> prior_leaf_vars;
    void prune_prior_leaf_vars();
    // Original pre-mutation producer Var preserved across chained no_grad()
    // metadata mutations on a non-leaf root (e.g. h.t_(); h.t_()), so backward
    // validates the final shape directly against the original producer.
    unique_ptr<VarHolder> nograd_root_origin;
    // Original hook-bearing Var preserved across grad-mode metadata-only view
    // mutations (e.g. h.t_()) when a hook already existed prior to the mutation,
    // kept distinct from `nograd_root_origin` so subsequent no_grad() ops never
    // bypass the intermediate differentiable view edge.
    unique_ptr<VarHolder> hook_origin;
    // Pre-rebase hook-bearing Var retained lazily when a hooked view is
    // refreshed by a base, sibling, or indexed-subview mutation rather than
    // a direct whole-tensor mutation. Cleared on the next history query or
    // grad-mode read (`observe_alias_history`), matching PyTorch's lazy
    // DifferentiableViewMeta rebase timing.
    unique_ptr<VarHolder> deferred_hook_origin;
    // This holder is a step capture's record of `var` as state, counted in
    // `var->capture_owners` until it lets go of the Var.
    bool capture_record = false;
    VarHolder(Var* v);
    VarHolder(VarPtr&& v);
    // will move and delete v
    VarHolder(VarHolder* v);
    // @pyjt(__init__)
    VarHolder(PyObject* v, NanoString dtype=ns_void);
    VarHolder(const VarHolder&) = delete;
    VarHolder& operator=(const VarHolder&) = delete;
    VarHolder(VarHolder&&) = delete;
    VarHolder& operator=(VarHolder&&) = delete;
    // @pyjt(__dealloc__)
    ~VarHolder();
    string to_string();
    // @pyjt(sync)
    // @attrs(return_self)
    VarHolder* sync(bool device_sync = false, bool weak_sync = true);
    void resolve_dynamic_shape();
    void resolve_dynamic_layout();

    /**
     * Returns a numpy array copy of the Var.
     */
    // @pyjt(fetch_sync,numpy)
    ArrayArgs fetch_sync();
    ArrayArgs read_array(bool weak_sync);

    inline void release_holder() {
        if (!var_holder_prev) return;
        if (var_holder_next == this) {
            var->holder = nullptr;
        } else {
            var_holder_prev->var_holder_next = var_holder_next;
            var_holder_next->var_holder_prev = var_holder_prev;
            if (var->holder == this) var->holder = var_holder_next;
        }
        var_holder_prev = var_holder_next = nullptr;
    }
    inline void own_holder() {
        if (!var_holder_prev) {
            auto* head = var->holder;
            if (head) {
                var_holder_prev = head->var_holder_prev;
                var_holder_next = head;
                var_holder_prev->var_holder_next = this;
                head->var_holder_prev = this;
            } else {
                var_holder_prev = var_holder_next = this;
            }
        }
        var->holder = this;
    }
    inline void track_pending() {
        if (var && !var->is_finished() && holder_link.linked() && !pending_link.linked())
            runtime_holder_state().mark_pending(holder_link, pending_link, this);
    }

    /**
     * assign the data from another Var.
     */
    // @pyjt(assign)
    // @attrs(return_self)
    VarHolder* assign(VarHolder* v);
    // @pyjt(_assign_indexed_view)
    // @attrs(return_self)
    VarHolder* assign_indexed_view(VarHolder* v);
    VarHolder* assign_impl(VarHolder* v, bool preserve_grad_policy, bool detached = false,
        bool defer_self_rebase = false);
    // Detach any view relationship and rebind this holder in place without
    // writing through to a former view's base (used by Module.to/cpu/cuda).
    // @pyjt(_rebind_detached)
    // @attrs(return_self)
    VarHolder* rebind_detached(VarHolder* v);
    // Rebind this holder in place to a storage-sharing view result of itself
    // (t_, transpose_, squeeze_, unsqueeze_) without copying storage or
    // writing through to a base tensor.
    // @pyjt(_apply_inplace_view)
    // @attrs(return_self)
    VarHolder* apply_inplace_view(VarHolder* v);

    /**
     * update parameter and global variable,
     * different from assign, it will
     * stop grad between origin var and assigned var, and
     * will update in the background
     */
    // @pyjt(update)
    // @attrs(return_self)
    VarHolder* update(VarHolder* v);

    /**
     * update parameter without set attribute.
     */
    // @pyjt(_update)
    // @attrs(return_self)
    VarHolder* _update(VarHolder* v, bool logical_write = true);

    /**
     * swap the data with another Var.
     */ 
    // @pyjt(swap)
    // @attrs(return_self)
    inline VarHolder* swap(VarHolder* v) {
        if (v == this) return this;
        if (var->flag(VarFlags::_placement_published) || v->var->flag(VarFlags::_placement_published)) {
            var->set_flag(VarFlags::_placement_published);
            v->var->set_flag(VarFlags::_placement_published);
        }
        const bool this_owned = var_holder_prev != nullptr;
        const bool v_owned = v->var_holder_prev != nullptr;
        release_holder(); v->release_holder();
        if (var != v->var) {
            if (view) view->physical_root_bytes = -1;
            if (v->view) v->view->physical_root_bytes = -1;
        }
        std::swap(var, v->var);
        std::swap(nograd_root_origin, v->nograd_root_origin);
        std::swap(hook_origin, v->hook_origin);
        std::swap(deferred_hook_origin, v->deferred_hook_origin);
        if (this_owned) own_holder();
        if (v_owned) v->own_holder();
        track_pending(); v->track_pending();
        return this; 
    };

    // A factory result (`jt.ones`/`zeros`/`full`) is a tensor, not the Python
    // number it was built from: leaving `_is_scalar` set made it promote as a
    // wrapped number, so `jt.ones(4).float16() * 0.1` came back float32
    // `_is_constant` is set so placement still lets an
    // unsynced constant follow its operand's device; only dtype promotion
    // stops seeing the result as a scalar.
    // @pyjt(_as_tensor)
    // @attrs(return_self)
    inline VarHolder* as_tensor() {
        var->set_flag(VarFlags::_is_constant);
        var->set_flag(VarFlags::_is_scalar, 0);
        return this;
    }

    /**
     * The CUDA device index this Var lives on, or will be computed on; -1
     * when there is no CUDA device. Host residency is a different question
     * (see ``location``): a Var migrated to host memory keeps the device it
     * belongs to and goes back to it.
     */
    // Native read-only state, independent of Python attributes.
    // @pyjt(__get___is_meta)
    inline bool is_meta() { return var->is_meta; }

    // @pyjt(__get__device_id)
    inline int device_id() { return var->device_id; }

    // Explicit graph placement (-1 means native FollowRuntime policy).
    // @pyjt(__get__placement_backend)
    inline int placement_backend() {
        return var->placement.explicit_backend ? int(var->placement.device.backend) : -1;
    }

    /**
     * Return this Var on CUDA device ``device``, copying it there when it
     * lives somewhere else -- the equivalent of torch's ``tensor.to("cuda:N")``.
     * Ops on the result run on that device, and gradients flow back to this
     * one. This is the only way data changes device.
     */
    // @pyjt(to_device)
    inline VarHolder* to_device(int device) {
        return new VarHolder(jittor::device_copy(var, device));
    }

    // @pyjt(location)
    inline string location() {
        if (var->is_meta) return "meta";
        if (var->flag(VarFlags::_is_swapped))
            return "disk";
        if (var->mem_ptr == nullptr)
            return "none";
        if (var->allocator->is_cuda())
            return "device";
        return "cpu";
    }

    // DLPack export (this Var -> a foreign framework's capsule). Implemented
    // in bindings/pyjt/dlpack.cc, not inline here, since the implementation
    // needs the vendored DLPack ABI structs (bindings/pyjt/dlpack.h) and
    // CPython capsule APIs this header does not otherwise pull in.
    //
    // Bound under a plain name, not __dlpack__/__dlpack_device__ directly:
    // pyjt_compiler.py treats any "__xxx__" @pyjt name as a CPython type slot
    // and only recognizes a fixed whitelist -- an unrecognized one is a hard
    // compile error, not a fallback to a plain method. python/jittor/__init__.py
    // aliases Var.__dlpack__ = Var.dlpack (same pattern already used for the
    // other dunder-shaped @pyjt methods in this codebase).
    //
    // `stream`/`max_version`/`dl_device`/`copy` mirror the modern
    // __dlpack__(self, *, stream=None, max_version=None, dl_device=None,
    // copy=None) protocol signature so this is a real drop-in any DLPack
    // consumer can call with (not just the legacy DLPack 0.x `stream`-only
    // form) -- see dlpack.cc for what each parameter actually does.
    // @pyjt(dlpack)
    PyObject* dlpack(PyObject* stream=nullptr, PyObject* max_version=nullptr,
                      PyObject* dl_device=nullptr, PyObject* copy=nullptr);
    // @pyjt(dlpack_device)
    PyObject* dlpack_device();

    // @pyjt(migrate_to_cpu)
    // @attrs(return_self)
    VarHolder* migrate_to_cpu_();

    // @pyjt(migrate_to_gpu)
    // @attrs(return_self)
    inline VarHolder* migrate_to_gpu_() {
        sync(true, false);
        #ifdef HAS_ACCELERATOR
        migrate_to_gpu(var, device_migration_allocator());
        #endif
        return this;
    }
    
    void operator=(VarPtr&& v);
    void rebind_view_result(VarPtr&& v, bool preserve_grad_policy, bool preserve_copy_storage=false,
        VarHolder* direct_mutated_owner = nullptr);


    /** 
     * set the name of the Var.
     */
    // @pyjt(name)
    // @attrs(return_self)
    inline VarHolder* name(const char* s) {
        var->name = s;
        return this;
    }

    /** 
     * return the name of the Var.
     */
    // @pyjt(name)
    inline const char* name() {
        return var->name.c_str();
    }

    /** 
     * return the number of elements in the Var.
     */
    // @pyjt(numel)
    inline int64 numel() {
        if (PREDICT_BRANCH_NOT_TAKEN(var_has_dynamic_shape(var))) resolve_dynamic_shape();
        return var->num;
    }

    /** 
     * return the number of bytes of this Var.
     */
    // @pyjt(__get__nbytes)
    inline int64 nbytes() {
        if (PREDICT_BRANCH_NOT_TAKEN(var_has_dynamic_shape(var))) resolve_dynamic_shape();
        return var->num * var->dsize();
    }

    /** 
     * return id of this Var.
     */
    // @pyjt(__get__id)
    inline int64 id() {
        return var->id;
    }

    // Tracked in-place aliases share this epoch. Reading it does not create
    // alias state or execute a graph. Raw external pointer writes are untracked.
    // @pyjt(_autograd_version)
    inline uint64 autograd_version() {
        return var->autograd_alias ? *var->autograd_alias->version : 0;
    }

    // Detached aliases share a version even before either holder has storage.
    // @pyjt(_shares_autograd_version)
    inline bool shares_autograd_version() {
        return var->autograd_alias && var->autograd_alias->version.use_count() > 1;
    }

    // @pyjt(__get__var_ptr)
    inline int64 var_ptr() {
        return (int64)var;
    }

    // The address of this Var's bytes as it stands -- 0 if it has none --
    // without materializing it the way `raw_ptr` does. For asking whether two
    // executed Vars share storage.
    // @pyjt(__get___mem_ptr_now)
    inline int64 mem_ptr_now() {
        return (int64)var->mem_ptr;
    }

    // Exact physical region and layout, including a pending zero-offset alias.
    // @pyjt(_same_step_storage)
    bool same_step_storage(VarHolder* other);

    // @pyjt(__get__flags)
    inline int32 flags() {
        return (int32)(var->flags.flags);
    }

    /**
     * Whether the executor has finished this Var's node.
     *
     * A finished node has released its pending liveness and will not be
     * executed again. That is the normal end of a graph's single use, but it
     * is exactly what a `keep_graph` caller must not let happen behind its
     * back: reading a value out of a kept graph finishes it, and so does any
     * other work that finishes a node the kept graph shares. The graph then
     * still answers -- with the values it last computed -- so a replay has to
     * be able to ask.
     */
    // @pyjt(__get__is_finished)
    inline bool is_finished() {
        return var->is_finished();
    }

    /** 
     * disable the gradient calculation for the Var.
     */
    // @pyjt(stop_grad)
    // @attrs(return_self)
    inline VarHolder* stop_grad() {
        if (var->autograd_alias) {
            var->autograd_alias->own_requires_grad = false;
        }
        var->set_stop_grad();
        var->set_flag(VarFlags::_requires_grad_disabled, 0);
        var->set_flag(VarFlags::_first_order_only, 0);
        return this;
    }

    /**
     * return True if the gradient is stopped.
     */
    // @pyjt(is_stop_grad)
    inline bool is_stop_grad() {
        return var->is_stop_grad();
    }

    // @pyjt(_set_first_order_only)
    // @attrs(return_self)
    inline VarHolder* set_first_order_only() {
        var->set_flag(VarFlags::_first_order_only);
        return this;
    }

    /* detach the grad */
    // @pyjt(detach)
    inline VarHolder* detach() {
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            return detach_conj_view();
        return new VarHolder(jittor::detach(var));
    }
    VarHolder* detach_conj_view();
    // @pyjt(_has_conj_in_view)
    inline bool has_conj_in_view() const {
        return PREDICT_BRANCH_NOT_TAKEN(view != nullptr) && view->has_conj;
    }
    void record_conj_sync_version();
    // @pyjt(_refresh_conj_if_stale)
    void refresh_conj_if_stale();
    uint64 conj_storage_address();
    int64 conj_storage_offset();
    NanoVector conj_storage_strides();
    bool conj_storage_is_contiguous();
    // @pyjt(_conj_view)
    VarHolder* conj_view();
    // @pyjt(_is_conj_view)
    inline bool is_conj_view() const {
        return PREDICT_BRANCH_NOT_TAKEN(view != nullptr) && view->conj_parity && var->dtype().is_complex();
    }
    // @pyjt(_is_neg_view)
    bool is_neg_view() const;


    /**
     * stop operator fusion.
     */
    // @pyjt(stop_fuse)
    // @attrs(return_self)
    inline VarHolder* stop_fuse() {
        var->set_flag(VarFlags::_stop_fuse);
        return this;
    }

    /**
     * return True if operator fusion is stopped.
     */ 
    // @pyjt(is_stop_fuse)
    inline bool is_stop_fuse() {
        return var->flag(VarFlags::_stop_fuse);
    }

    /**
     * output hint for training optimization
     */
    // @pyjt(out_hint)
    // @attrs(return_self)
    inline VarHolder* out_hint() {
        var->set_flag(VarFlags::_out_hint);
        return this;
    }

    /** 
     * return the shape of the Var.
     */
    // @pyjt(__get__shape)
    inline NanoVector shape() {
        if (PREDICT_BRANCH_NOT_TAKEN(var_has_dynamic_shape(var))) resolve_dynamic_shape();
        return var->shape;
    }

    // @pyjt(release_from_holders)
    void release_from_holders();

    /** 
     * return True if the Var requires gradient calculation.
     * @see is_stop_grad
     */
    // @pyjt(__get__requires_grad)
    inline bool get_requires_grad() {
        var->refresh_alias_requires_grad();
        return !var->is_stop_grad()
            && !var->flag(VarFlags::_requires_grad_disabled);
    }

    // @pyjt(_has_gradient_edge)
    inline bool has_gradient_edge() {
        return get_requires_grad() && !var->flag(VarFlags::_unrecorded_view);
    }
    // Registration is metadata-only; unlike the public history query it must
    // not consume a pending view epoch merely because requires_grad_ ran.
    // @pyjt(_has_leaf_accumulator)
    bool has_leaf_accumulator();

    /**
     * enable or disable gradient calculation.
     * @see stop_grad
     */ 
    // @pyjt(__set__requires_grad)
    void set_requires_grad(bool flag);
    void set_requires_grad_impl(bool flag);

    /**
     * Reversible flag change for a tensor that only mirrors another's policy.
     *
     * The frontend keeps a frozen FSDP parameter's shard views in step with
     * the parameter; a view is not a backward leaf, so the public setter,
     * which enforces Torch's leaf rule, refuses it. The mirror is a policy
     * change on the view, not a new gradient edge.
     */
    // @pyjt(_set_requires_grad_mirrored)
    void set_requires_grad_mirrored(bool flag) { set_requires_grad_impl(flag); }
    std::shared_ptr<AutogradAliasState> ensure_autograd_alias();
    // Read the shared native logical version without executing a tensor.
    // @pyjt(__get__inplace_version)
    inline uint64 inplace_version() {
        return *ensure_autograd_alias()->version;
    }
    // Count an additional logical operation combined into a completed store.
    // The store already recorded the physical mutation and ordered its readers.
    // @pyjt(_bump_inplace_version)
    inline void bump_inplace_version() {
        ++*ensure_autograd_alias()->version;
    }
    // @pyjt(_check_inplace_autograd)
    // @attrs(return_self)
    VarHolder* check_inplace_autograd();
    // @pyjt(_mark_custom_backward_view)
    void mark_custom_backward_view(VarHolder* base);
    // @pyjt(_mark_multi_output_view)
    void mark_multi_output_view();
    // A dispatch override may complete a write without using a native store.
    // @pyjt(_record_inplace_write)
    void record_inplace_write();
    // Capture a supported indexed store as a mutation of its root storage.
    // False asks the frontend to use its ordinary indexed assignment.
    // @pyjt(_try_indexed_storage_write)
    bool try_indexed_storage_write(VarHolder* values, vector<VarHolder*>&& indices,
                                   NanoVector axes, bool strict_bounds=false);
    // Fast single-axis in-place index_copy_ path for CUDA tensors.
    // @pyjt(_try_index_copy_inplace)
    bool try_index_copy_inplace(int64 dim, VarHolder* index, VarHolder* source);
    // @pyjt(_try_slice_fill_write)
    bool try_slice_fill_write(NanoVector starts, NanoVector lens, NanoVector steps,
                              float64 fill_val);
private:
    // One logical user copy may update several retained physical view buffers.
    // The ledger is local to that transaction, never shared by reentrant calls.
    void record_inplace_write_impl(
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions,
        std::unordered_set<StorageMutationVersion*>* storage_versions = nullptr);
    void copy_into_impl(VarHolder* src, bool sync_src,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions,
        bool check_autograd = true,
        bool refresh_conj = true,
        std::unordered_set<StorageMutationVersion*>* storage_versions = nullptr);
    static bool metadata_write(VarHolder* target, VarHolder* source,
        bool check_autograd = true,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions = nullptr,
        std::unordered_set<StorageMutationVersion*>* storage_versions = nullptr);
    bool copy_view_into_impl(VarHolder* src, bool check_autograd = true,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions = nullptr,
        std::unordered_set<StorageMutationVersion*>* storage_versions = nullptr);
    VarHolder* resolve_detached_grad_root();
    void refresh_detached_derived_views(VarHolder* base, bool policy, bool preserve_storage,
        VarHolder* direct_mutated_owner = nullptr);
    void commit_detached_diff_result(
        VarHolder* base, VarPtr&& result, Var* extra_value,
        bool preserve_policy, bool preserve_storage,
        std::unordered_set<std::shared_ptr<uint64>>& logical_versions,
        std::unordered_set<StorageMutationVersion*>& storage_versions,
        VarHolder* direct_mutated_owner = nullptr);
public:
    void observe_alias_history();
    Var* grad_input();
    // @pyjt(_storage_data_alias)
    VarHolder* storage_data_alias();
    // @pyjt(_strided_view)
    VarHolder* strided_view(NanoVector shape, NanoVector strides, int64 storage_offset);
    // @pyjt(_strided_view_from)
    VarHolder* strided_view_from(
        VarHolder* grad_src, NanoVector shape, NanoVector strides, int64 storage_offset,
        NanoVector self_strides, int64 self_offset);
    // @pyjt(_strided_view_in_allocation)
    VarHolder* strided_view_in_allocation(
        NanoVector shape, NanoVector strides, int64 storage_offset,
        NanoVector self_strides, int64 self_offset, int64 allocation_numel);
    // Exact logical backing extent in bytes, before dtype element rounding.
    // @pyjt(_physical_storage_nbytes)
    int64 physical_storage_nbytes();
    // @pyjt(_physical_storage_numel)
    int64 physical_storage_numel();

    /** 
     * enable the gradient calculation for the Var.
     */
    // @pyjt(start_grad)
    // @attrs(return_self)
    VarHolder* start_grad();

    /**
     * Whether this Var is a leaf of the backward graph: it requires gradient
     * and no differentiable predecessor can send it one. Always equal to
     * ``grad_fn_node_id == -1``.
     *
     * This is the graph fact ``torch.Tensor.is_leaf`` reports; the
     * compatibility layer is what maps torch's spelling onto it. See
     * ``jittor::backward_grad_fn`` in grad.h for the exact rule and for why
     * this costs the producer's arity rather than a graph walk.
     */
    // @pyjt(__get__is_backward_leaf)
    bool is_backward_leaf();

    /**
     * Identity of the op a gradient would flow into on its way to this Var, as
     * a ``Node`` id, or -1 when this Var is a backward leaf. Two Vars produced
     * by the same op share it; it is what a ``grad_fn`` object's identity
     * would be built on.
     */
    // @pyjt(__get__grad_fn_node_id)
    int64 grad_fn_node_id();

    // @pyjt(_set_grad_hook)
    void set_grad_hook(GradCallback&& callback);
    // @pyjt(_clear_grad_hook)
    void clear_grad_hook();
    // @pyjt(_has_grad_hook)
    bool has_grad_hook() const;
    // @pyjt(_inplace_view_receiver)
    PyObject* inplace_view_receiver();
    // GC may follow the native callback only when its single holder is also
    // its sole graph owner. An active consumer must keep its callback alive.
    PyObject* collectable_grad_hook_slow();
    inline PyObject* collectable_grad_hook() {
        if (PREDICT_BRANCH_NOT_TAKEN(
                (var && var->grad_hook)
                || (deferred_hook_origin && deferred_hook_origin->var
                    && deferred_hook_origin->var->grad_hook)
                || (hook_origin && hook_origin->var
                    && hook_origin->var->grad_hook)
                || (nograd_root_origin && nograd_root_origin->var
                    && nograd_root_origin->var->grad_hook)))
            return collectable_grad_hook_slow();
        return nullptr;
    }
    void clear_collectable_grad_hook();

    /**
     * Which *kind* of op that is, as the registration-time operator id (see
     * ``Op::type_id``), or -1 when this Var is a backward leaf. 0 means the op
     * never reached the registry -- an out-of-tree op, or one a C++ unit test
     * built -- because a query must answer rather than raise.
     *
     * Callers deciding on operator identity compare this, never a name. 2.17
     * took the last string comparison of an operator's name out of the core and
     * this must not bring one back.
     */
    // @pyjt(__get__grad_fn_op_id)
    int64 grad_fn_op_id();

    /**
     * That op's name, for diagnostics only -- the fused spelling
     * (``binary.multiply``), and the empty string for a backward leaf.
     * Identity decisions belong to ``grad_fn_op_id``.
     */
    // @pyjt(__get__grad_fn_name)
    string grad_fn_name();

    // @pyjt(__get__uncertain_shape)
    inline NanoVector uncertain_shape() {
        return var->shape;
    }

    /**
     * return the data type of the Var.
     */
    // @pyjt(__get__dtype)
    inline NanoString dtype() {
        return var->dtype();
    }

    // @pyjt(__get__compile_options)
    inline loop_options_t compile_options() {
        return var->loop_options;
    }

    // @pyjt(__set__compile_options)
    inline void set_compile_options(loop_options_t&& options) {
        var->loop_options = move(options);
    }

    /**
     * get a numpy array which shares the data with the Var. 
     */
    // @pyjt(__get__data)
    DataView data();
    
    // Identity of a saved value; reading it never materializes a tensor.
    // @pyjt(_saved_storage_version)
    inline vector<uint64> saved_storage_version() {
        auto token = var->storage_version_token();
        return {uint64(var->id), token->identity, token->value.load(std::memory_order_relaxed)};
    }

    // Lightweight version-checking handle owning only StorageMutationVersion
    // (never owns Var, VarHolder, Op, or TapeOp, preventing autograd cycles).
    // @pyjt(_storage_version_handle)
    PyObject* storage_version_handle();

    // Resolve provisional dynamic shape or deferred storage layout before
    // capturing an external Python saved-version snapshot (no-op for static tensors).
    // @pyjt(_resolve_dynamic_layout_if_needed)
    inline void resolve_dynamic_layout_if_needed() {
        if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
            resolve_dynamic_layout();
    }

    // Pending views and expressions can be tagged before materialization.
    // An empty guard never matches a saved_storage_version().
    // @pyjt(_host_cache_version)
    inline vector<uint64> host_cache_version() {
        auto token = var->storage_version_token();
        if (token->externally_visible.load(std::memory_order_relaxed)) return {};
        return {uint64(var->id), token->identity, token->value.load(std::memory_order_relaxed)};
    }

    // @pyjt(_step_guarded_storage_version)
    vector<uint64> step_guarded_storage_version();

    // @pyjt(__get__raw_ptr)
    uint64 raw_ptr();

    // @pyjt(__get___storage_address)
    inline uint64 storage_address() {
        if (var->is_meta) return 0;
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            return conj_storage_address();
        // Materialize the tensor in its current placement without migrating
        // it or stalling unrelated streams with a device-wide synchronize
        // merely to observe the first element's address.
        sync(false, false);
        var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
        return var->mem_ptr
            ? reinterpret_cast<uint64>(var->mem_ptr)
                + (var->storage_span_bytes() == 0 ? var->storage_offset_bytes : 0)
            : 0;
    }

    /**
     * The device a host-resident Var should be migrated to.
     *
     * `get_allocator()` with no device picks the *ambient* one
     * (`allocator.cc: get_allocator(bool) -> current_device()`), and `to_device`
     * does not move the ambient -- it belongs to the caller, and `run_sync`
     * restores it. So on a rank whose device is not the process default a
     * migration target taken from the ambient puts the operand on one device and
     * the caller then hands that pointer to a kernel launched on another: a
     * cross-device access with nothing to reject it, i.e. an illegal address.
     * The Var's own device is where its consumers run, so that is the target;
     * a Var with no device of its own (still unplaced) falls back to the
     * ambient one.
     */
    inline int migration_device() {
        if (var->placement.explicit_backend) {
            if (var->placement.device.backend == BackendId::Cpu) return -1;
            return var->placement.device.index;
        }
        int device = (int)var->device_id;
        return device < 0 ? current_device() : device;
    }

    inline Allocator* device_migration_allocator() {
        #ifdef HAS_ACCELERATOR
        if (var->placement.explicit_backend) {
            USER_CHECK(var->placement.device.backend != BackendId::Cpu)
                << "Cannot acquire accelerator device pointer for an explicitly CPU tensor";
            return get_allocator(var->placement.device, false);
        }
        int dev = migration_device();
        USER_CHECK(dev >= 0) << "No active accelerator device for device pointer";
        return get_allocator({accelerator_backend_id(), dev}, false);
        #else
        USER_ERROR << "Accelerator backend is unavailable";
        return nullptr;
        #endif
    }

    inline bool resident_on_target_accelerator() {
        #ifdef HAS_ACCELERATOR
        if (!var->allocator || !var->allocator->is_cuda()) return false;
        if (var->placement.explicit_backend && var->placement.device.backend == BackendId::Cpu)
            return false;
        int expected = migration_device();
        return expected < 0 || var->allocator->device() < 0
            || var->allocator->device() == expected;
        #else
        return false;
        #endif
    }

    // @pyjt(__get__device_raw_ptr)
    inline uint64 device_raw_ptr() {
        sync(true, false);
        #ifdef HAS_ACCELERATOR
        if (var->size > 0 && !resident_on_target_accelerator())
            migrate_to_gpu(var, device_migration_allocator());
        if (var->size > 0)
            USER_CHECK(resident_on_target_accelerator())
                << "Tensor storage is not resident on the target accelerator device";
        #endif
        var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
        return (uint64)var->mem_ptr;
    }

    /**
     * Device pointer without the synchronisation ``device_raw_ptr`` performs.
     *
     * Only meaningful once the caller has materialised the graph (``sync`` /
     * ``sync_all``) and this Var's memory is on the accelerator; the migration
     * below still happens, because a host-resident Var must never be handed to
     * a device kernel. Triton's bridge syncs once per launch and then reads one
     * pointer per operand, so the syncing accessor repeated that sync for every
     * argument of every launch.
     *
     * ``allocator`` is null until this Var is allocated (see ``var.h``), and the
     * residency test below dereferences it. So a holder that has never been
     * materialised -- freshly built, or waiting on a producer that has not run
     * -- must materialise here: reading the pointer of such a holder is a null
     * dereference, which is exactly how this accessor first failed when the
     * bridge started preferring it.  ``device_raw_ptr`` never met that case
     * because its own ``sync`` always allocates first.
     *
     * The test is ``mem_ptr`` rather than ``allocator``: allocation and pointer
     * are set together, and a freed Var may keep the allocator while its
     * pointer is gone.  Either way the answer is "materialise once" -- true for
     * at most one read, because allocation is fixed once it has happened.  A
     * zero-element Var, whose pointer stays null, simply answers 0.
     */
    // @pyjt(__get__device_ptr_ready)
    inline uint64 device_ptr_ready() {
        if (!var->mem_ptr) sync(true, false);
        #ifdef HAS_ACCELERATOR
        if (var->size > 0 && !resident_on_target_accelerator())
            migrate_to_gpu(var, device_migration_allocator());
        if (var->size > 0)
            USER_CHECK(resident_on_target_accelerator())
                << "Tensor storage is not resident on the target accelerator device";
        #endif
        var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
        return (uint64)var->mem_ptr;
    }

    /**
     * returns the Python number if the Var contains only one element.
     * For other cases, see data().
     */
    // @pyjt(item)
    ItemData item();
    // @pyjt(_item_without_migration)
    ItemData item_without_migration();
    ItemData read_item(bool migrate);

    // @pyjt(_step_guarded_scalar)
    PyObject* step_guarded_scalar(int64 epoch);

    // @pyjt(_step_guarded_array)
    PyObject* step_guarded_array(int64 epoch);

    // @pyjt(_step_guarded_predicate)
    PyObject* step_guarded_predicate(int64 epoch);

    /**
     * return the number of dimensions.
     */
    // @pyjt(__get__ndim, dim)
    inline int ndim() {
        return var->shape.size();
    }

    // @pyjt(__set__data)
    void set_data(ArrayArgs&& array);

    /** Overwrite this Var's existing buffer, leaving it where it already is.

        `set_data` migrates the Var to the host first, so feeding a
        device-resident input costs a device-to-host move and then a move back
        on the next kernel that reads it. That is the wrong shape for the one
        case this exists for: re-running a kept graph (`keep_graph`) with new
        input each step, where the buffer is already on the device and only its
        contents change.

        Requires an allocated, dense Var of matching dtype and size: this
        writes bytes into a buffer a graph may already point at, so it refuses
        anything it cannot describe rather than writing somewhere wrong.
     */
    // @pyjt(_write_inplace)
    void write_inplace(ArrayArgs&& array);

    /**
        Overwrite this Var's buffer with another Var's contents, in place.

        The device-resident twin of `_write_inplace`: the source stays where
        it is and the bytes move straight across, so feeding a kept graph
        from a Var that is already on the accelerator costs one ordered
        device-to-device copy rather than a round trip through the host.

        The source is materialized densely when necessary. Positive-stride,
        non-overlapping destinations are copied in contiguous runs without
        replacing their graph or storage. Expanded destinations and partially
        overlapping dense source/destination spans are refused before writing.
     */
    /**
        `sync_src=false` copies the source's bytes WITHOUT resolving it first.

        That is the difference between reading a kept graph's answer and
        re-running the kept graph to produce it again. After the graph has
        been replayed -- through the executor or as a recorded device graph --
        its output buffer already holds the current bytes, and syncing it
        would execute the whole thing a second time. The caller is then
        promising that the bytes are current and that the copy is ordered
        behind whatever produced them, which stream order gives.
     */
    // Admission only: may materialize, never writes bytes or logical versions.
    // @pyjt(_validate_copy_from)
    void validate_copy_from(VarHolder* src);
    // Commit a differentiable copy while retaining real destination storage.
    // @pyjt(_update_copy_result)
    // @attrs(return_self)
    VarHolder* update_copy_result(VarHolder* value);

    // @pyjt(_copy_into)
    void copy_into(VarHolder* src, bool sync_src=true);

    // Keep contiguous CUDA bool storage and its physical aliases in place.
    // @pyjt(_try_fill_bool_cuda)
    bool try_fill_bool_cuda(bool value);

    // Zero contiguous CUDA numeric/bool storage and its physical aliases in place
    // via a stream-ordered memset without constructing a temporary source Var.
    // @pyjt(_try_fill_zero_cuda)
    bool try_fill_zero_cuda();

    /**
        No-grad frontend writeback when retained views include materialized
        permutations. Stage the existing view-assignment mathematics and all
        materialized sibling values, then copy into the original storage.
        Return false when the ordinary physical-storage fast path suffices.
        The caller must resolve pending readers before invoking this helper.
     */
    // @pyjt(_copy_view_into)
    bool copy_view_into(VarHolder* src);

    /**
        Give back a graph that was kept with `keep_graph`.

        `keep_graph` marks every node it leaves unfinished, and a marked node
        is never finished -- not by the batch that built it and not by any
        later batch that collects it, which is what lets a kept graph survive
        an ordinary `sync_all`. The mark therefore has to be taken off
        deliberately: this walks back from the Var through everything that
        produced it and clears it, after which a normal sync finishes them and
        the memory is reclaimed. Without it a kept graph leaks for the life of
        the process.
     */
    // @pyjt(_release_kept)
    void release_kept();

    /**
     * Mark this pending Var as part of a kept graph, which only its owner
     * runs (see `keep_graph`): a node added to a graph that has already run
     * kept, and so was not marked by that run. Unmarked, a bystander's sync
     * -- `sync_all` -- ran it on its own and finished it.
     */
    // @pyjt(_mark_kept)
    inline void mark_kept() { var->set_flag(VarFlags::_kept); }

    // @pyjt(share_with)
    // @attrs(return_self)
    inline VarHolder* share_with(VarHolder* other) {
        USER_CHECK(!var->allocator && !var->is_sharing())
            << "This var is already executed or shared.";
        var->share_with(other->var);
        return this;
    }

    /**
     * print the information of the Var to debug.
     */
    // @pyjt(debug_msg)
    string debug_msg();

    /* Jittor Var doesn't have this interface, please change your code as below::

    model = Model()
    optimizer = SGD(model.parameters())
    ...
    optimizer.backward(loss)
    
    for p in model.parameters():
        # prev code:
        # grad = p.grad

        # change to:
        grad = p.opt_grad(optimizer)
     */
    // @pyjt(__get__grad)
    int grad();

    // A second holder of this same Var. `jt.Function` rebinds an input it
    // saved onto the caller's Var with it once the tape in between has run,
    // when `_input` can no longer reach across.
    // @pyjt(_alias)
    inline VarHolder* _alias() {
        return new VarHolder(var);
    }

    // @pyjt(_input)
    inline VarHolder* _input(int i) {
        USER_CHECK(!var->is_finished()) << "_input requires an unexecuted tensor";
        USER_CHECK(i >= 0 && i < (int)var->input()->inputs().size()) << "_input index out of range" << i;
        return new VarHolder(var->input()->input(i));
    }

    // Every input of the producer, in `_input` order and including dependency
    // edges, read in one call; empty once the var has executed. Two `_input`
    // calls are two graph entries, and leaving the first may submit an
    // auto-flushed batch that executes the var before the second.
    // @pyjt(_inputs)
    inline vector<VarHolder*> _inputs() {
        vector<VarHolder*> inputs;
        if (var->is_finished()) return inputs;
        for (Var* input : var->input()->inputs())
            inputs.push_back(new VarHolder(input));
        return inputs;
    }

    /* Add dependency, make var computed after vars
    */
    // @pyjt(_add_dependency)
    // @attrs(return_self)
    inline VarHolder* _add_dependency(vector<VarHolder*>&& vars) {
        vector<Node*> b(vars.size());
        for (int i=0; i<vars.size(); i++)
            b[i] = vars[i]->var;
        USER_CHECK(!var->is_finished()) << "_add_dependency requires an unexecuted tensor";
        auto a = var->input();
        var->input()->add_inputs(b);
        {
            std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
            auto edge = a->_inputs.end();
            for (int i=0; i<b.size(); i++) {
                edge = std::prev(edge);
                // set -1 mean this is a control dependency edge
                edge->mark_control();
            }
        }
        return this;
    }

    /**
     * Record that this holder is the view ``base[slices]`` produced by basic
     * indexing, so that assigning to it writes through to ``base``.
     *
     * Called by ``Var.__getitem__`` -- the tensor-level index -- and not by the
     * ``getitem`` op binding, because the op is the gather and the view is a
     * claim about the two *names*. Recording nothing is always a valid outcome:
     * an advanced index (any ``Var`` among the slices) is a copy in torch too,
     * and a self-view is meaningless.
     */
    // @pyjt(_set_view_of)
    // @attrs(return_self)
    VarHolder* set_view_of(VarHolder* base, VarSlices&& slices,
                          bool inherit_requires_grad=false);

    // @pyjt(_set_transpose_view_of)
    // @attrs(return_self)
    VarHolder* set_transpose_view_of(VarHolder* base, NanoVector axes);
    // @pyjt(_set_storage_view_of)
    // @attrs(return_self)
    VarHolder* set_storage_view_of(VarHolder* base, bool expand);
    // @pyjt(_set_dtype_view_of)
    // @attrs(return_self)
    VarHolder* set_dtype_view_of(VarHolder* base, bool preserve_grad=false);
    // @pyjt(_storage_is_contiguous)
    bool storage_is_contiguous() {
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            return conj_storage_is_contiguous();
        return var->is_contiguous();
    }
    // Whether a step capture holds this Var as the state it replays; an
    // in-place update then writes into it rather than beside it.
    // @pyjt(_capture_owned)
    bool capture_owned() { return var->capture_owners != 0; }
    // Mark a GraphReplay / StepCapture / GraphedModule dynamic input leaf so
    // backend static-weight layout caches never freeze its storage.
    // @pyjt(_mark_capture_dynamic)
    void mark_capture_dynamic() { var->set_flag(VarFlags::_capture_dynamic_input, 1); }
    // Read-only operand for a native kernel that honors the original strides.
    // @pyjt(_physical_storage_window)
    VarHolder* physical_storage_window();

    // @pyjt(_storage_offset)
    int64 storage_offset() {
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            return conj_storage_offset();
        if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
            resolve_dynamic_layout();
        return var->storage_offset_bytes / var->dsize();
    }
    // @pyjt(_storage_strides)
    NanoVector get_storage_strides() {
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            return conj_storage_strides();
        if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
            resolve_dynamic_layout();
        NanoVector strides;
        for (uint i=0; i<var->shape.size(); ++i) strides.push_back(var->storage_stride(i));
        return strides;
    }

    // @pyjt(_is_last2_transpose_view)
    bool is_last2_transpose_view();

    // @pyjt(_transpose_view_base)
    VarHolder* transpose_view_base();

    // @pyjt(_is_pending_last2_transpose)
    bool is_pending_last2_transpose();

    // @pyjt(_pending_last2_transpose_base)
    VarHolder* pending_last2_transpose_base();

    /**
     * The axes of this view's last step when it is a transpose, else empty.
     */
    // @pyjt(_transpose_view_axes)
    NanoVector transpose_view_axes();

    /**
     * What this transpose view was before its last transpose: a new holder,
     * itself a view of the same root one step shorter, so that a write to it
     * still reaches the root. A kernel that can read the untransposed layout
     * takes this instead of materializing the transpose, and a transpose of
     * this view composes with it rather than stacking a second one.
     */
    // @pyjt(_transpose_view_source)
    VarHolder* transpose_view_source();

    /**
     * The axes of the transpose that will compute this Var, else empty: the
     * graph's answer where the view record is gone -- `q = proj(x).view(...)
     * .transpose(1, 2)` drops the projection's holder, and a view's record
     * lives only as long as its root's holder. ``_input(0)`` is the source.
     */
    // @pyjt(_producer_transpose_axes)
    NanoVector producer_transpose_axes();

    /**
     * Whether an assignment to this holder writes through to some base.
     */
    /**
     * This tensor permuted by ``axes`` as a view of the same storage: no
     * copy, and no Python ``transpose`` wrapper on the way. What the
     * channels-last helpers move between NCHW and NHWC with.
     */
    // @pyjt(_storage_permute)
    VarHolder* storage_permute(NanoVector axes);

    /**
     * Whether this tensor costs nothing to read where it is: already in
     * memory, or a view of storage that is. For `concat`, which folds such
     * inputs into the kernel that consumes its result.
     */
    // @pyjt(_producer_is_view)
    bool producer_is_view();

    /**
     * The elementwise unary op that is still to compute this tensor from one
     * of the same shape -- its name, or the dtype for a cast -- or "".
     */
    // @pyjt(_producer_unary)
    string producer_unary();

    /**
     * Whether this tensor is a dense copy still to be made (a pending
     * `contiguous`); `_input(0)` is then what it copies. A consumer that reads
     * strided input can read that instead, and the copy is never made.
     */
    // @pyjt(_is_pending_contiguous)
    bool is_pending_contiguous();

    /**
     * The name of the op still to compute this tensor ("reshape",
     * "broadcast_to", "getitem", ...), or "" once it is computed. For a
     * consumer that can read what a pending chain of views and copies would
     * produce from its source, without the chain ever running; `_input(i)`
     * walks it.
     */
    // @pyjt(_producer_name)
    string producer_name();

    /**
     * The same, with the operation spelled out ("binary.add", "unary.relu"),
     * or "" once the tensor is computed.
     */
    // @pyjt(_producer_op)
    string producer_op();

    // Whether this unfinished tensor is produced by an untransposed, unit-alpha
    // batched matmul (`A @ B`).
    // @pyjt(_producer_is_plain_bmm)
    bool producer_is_plain_bmm();

    inline bool is_view() { return view && view->base; }

    // A view stays a view after its weak writeback owner has died.
    // @pyjt(_is_view,_has_view_provenance)
    inline bool has_view_provenance() { return view != nullptr; }

    // @pyjt(_is_inference)
    inline bool is_inference() const { return var && var->flag(VarFlags::_inference_tensor); }

    // Read-only storage migration precondition, including pending views.
    // @pyjt(_has_storage_aliases)
    bool has_storage_aliases();

    // @pyjt(_storage_view_is_physical)
    bool storage_view_is_physical();

    // A readonly query of existing view provenance and backward identities.
    // @pyjt(_view_base_is_trainable_leaf)
    bool view_base_is_trainable_leaf();

    /**
     * ``id`` of the Var this view currently writes through to, or -1. For
     * tests and introspection; identity decisions belong upstream of this.
     */
    // @pyjt(_view_base_id)
    inline int64 view_base_id() { return is_view() ? view->base->var->id : -1; }

    // Rebind the root this view was taken from to itself with `value` written
    // into the recorded slice. Returns false when there is nothing to write
    // through -- not a view, or a base that has since been destroyed.
    bool write_through_view(Var* value, bool preserve_grad_policy = true,
        bool defer_self_rebase = false);
    // Stop being a view; stop being a base. Both are needed at destruction, and
    // the first one alone when a holder is re-pointed.
    void drop_view();
    void orphan_views();
    void detach_for_dealloc();
    void attach_view(VarHolder* base, VarViewStep step, VarHolder* grad_source = nullptr);
    void refresh_transpose_views(bool preserve_grad_policy = true, VarView* only = nullptr,
        bool preserve_copy_storage=false, VarHolder* direct_mutated_owner = nullptr);
};

/**
    How many times the host has read a Var's value so far (`numpy`, `item`,
    `data`, a fetch). Compared across a traced call, it says whether the call
    read one.
 */
// @pyjt(_host_readback_count)
int64 host_readback_count();
// @pyjt(_step_scalar_epoch)
int64 step_scalar_epoch();
// An implicit dynamic-shape read can make a trace ineligible before the
// optimizer runs, just as an explicit value read does.
// @pyjt(_state_capture_active)
bool state_capture_active();
void note_shape_readback();
// @pyjt(_eager_other_dispatch_count)
int64 eager_other_dispatch_count();
// @pyjt(_eager_storage_view_count)
int64 eager_storage_view_count();
// @pyjt(_precompiled_in_plan_dispatch_count)
int64 precompiled_in_plan_dispatch_count();
// @pyjt(_precompiled_direct_dispatch_count)
int64 precompiled_direct_dispatch_count();

// Enroll CPython weakrefs on live Python holders of a differentiable
// storage-view input so later root discovery can verify wrapper liveness.
void mark_storage_view_input_holders(Var* input);

/**
    Start recording which live holders get rebound to a different Var.

    A step that updates state -- an optimizer writing parameters and moments,
    a norm layer its running statistics -- does it by rebinding the holder the
    caller keeps (`update`, `assign`, an in-place op) to the Var that computes
    the new value. A capture of that step has to know every such holder: the
    graph it keeps reads the state's *old* Var, so a replay must write each new
    value back there. Asking the holders themselves is the only way that does
    not depend on knowing which modules and optimizers the step touched.
 */
// @pyjt(_state_capture_begin)
void state_capture_begin();

/**
    Stop recording and return `[(holder, old, new), ...]` for every holder
    still alive that now holds a different Var than when it was first
    rebound, and whose first Var was already executed then. `old` and `new`
    are fresh holders of those two Vars; `holder` is the caller's own object.
 */
// @pyjt(_state_capture_end)
PyObject* state_capture_end();

// @pyjt(sync)
void sync(const vector<VarHolder*>& vh=vector<VarHolder*>(), bool device_sync=false, bool weak_sync=true);
// @pyjt(_sync_async)
void sync_async(const vector<VarHolder*>& vh);
// @pyjt(_sync_before_backward)
void sync_before_backward(const vector<VarHolder*>& vh, VarHolder* loss);
// @pyjt(_flush_after_step)
void flush_after_step(const vector<VarHolder*>& vh);
// @pyjt(fetch_sync)
vector<ArrayArgs> fetch_sync(const vector<VarHolder*>& vh);

// @pyjt(sync_all)
void sync_all(bool device_sync=false);

/**
 * Submit pending asynchronous fetches and deliver completed callbacks.
 * This does not wait for the device or submit unrelated pending operations.
 */
// @pyjt(poll_fetches)
void poll_fetches();

/**
 * Deliver already-completed asynchronous fetch callbacks without submitting
 * or executing any unsubmitted lazy fetch graphs.
 */
// @pyjt(flush_fetch_events)
void flush_fetch_events();

/**
 * Submit asynchronous fetches whose inputs are already materialized and
 * deliver completed callbacks without executing unready lazy graphs.
 */
// @pyjt(submit_ready_fetches)
void submit_ready_fetches();

// @pyjt(_latest_fetch_id)
uint64 latest_fetch_id_py();

// @pyjt(_create_fetch)
uint64 create_fetch_py(const vector<VarHolder*>& inputs, FetchFunc&& func, bool submit_now=false);

// @pyjt(_submit_fetch)
bool submit_fetch_py(uint64 fetch_id);

// @pyjt(_retire_fetch)
bool retire_fetch_py(uint64 fetch_id);

// @pyjt(_complete_fetch)
// @attrs(no_graph_entry)
bool complete_fetch_py(uint64 fetch_id);

/**
 * Index of the first of `vars` already computed, or -1. A captured step checks
 * its roots with this before every replay: 1,400 of them for a UNet training
 * step, a Python attribute read each, 0.15 ms a replay.
 */
// @pyjt(_first_finished)
int first_finished(const vector<VarHolder*>& vars);

/**
 * Copy equal byte counts between materialized, contiguous, non-overlapping
 * storages without a graph node. Shape/dtype are not converted. CPU copies
 * are synchronous; H2D, D2H and same-device D2D use the copy stream. Different
 * accelerator devices and graph/state capture are rejected.
 *
 * Use fresh eagerly allocated empty destination storage, or finish every
 * prior reader/writer of it before calling. Submitted device source producers
 * are ordered before the transfer. Do not mutate the source or access/reuse
 * the destination until copy_wait. Allocations survive holder deletion or
 * rebinding; keep an alias of the original destination for the wait. Binding
 * destination views does not execute/wait for the copy. Pair every enqueue
 * with a wait. Pinned host memory is needed for reliable overlap; pageable
 * transfers may block in the driver. This non-differentiable byte write
 * updates mutation versions so saved backward values cannot silently change.
 */
// @pyjt(_copy_into_async)
void copy_into_async(VarHolder* dst, VarHolder* src);

// @pyjt(_copy_prefix_async)
void copy_prefix_async(VarHolder* dst, VarHolder* src);

/** Host-wait for copies into dst's allocation, including aliases, then release
 * retained storage. Does not synchronize unrelated compute or a whole device.
 */
// @pyjt(_copy_wait)
void copy_wait(VarHolder* dst);

/**
 * Index of the first holder no longer holding the Var `olds` holds at the
 * same position, or -1. See `_first_finished`.
 */
// @pyjt(_first_rebound)
int first_rebound(const vector<VarHolder*>& holders, const vector<VarHolder*>& olds);

// Check the same holder identity and native requires_grad descriptor used by
// Python, without crossing that boundary once for every captured leaf.
// @pyjt(_first_changed_step_leaf)
int first_changed_step_leaf(const vector<VarHolder*>& holders,
                           const vector<int64>& pointers, const vector<bool>& gradients);

/**
    Execute the backward-saved readers of `storages` before a replay writes
    them.

    A differentiable graph built while a capture is warm -- an unrelated
    forward from a parameter, left pending -- saves activations whose inputs
    are the very storages the captured step updates. Its write-back node
    ordered itself when the graph was built, before those readers existed, and
    a kept graph does not rebuild its edges, so a replay wrote the new
    parameter value underneath them: the old forward's backward then used the
    forward-time-plus-one value. Running the saved readers here commits them
    against the forward-time bytes, the same way `copy_into` does for a write
    it can see (`saved_storage_readers`).
 */
// @pyjt(_preserve_step_readers)
int preserve_step_readers(const vector<VarHolder*>& storages);

// Complete new readouts against this call's already-executed kept values.
// Does not finish or alter the original graph needed by later replays.
void materialize_step_values(const vector<Var*>& roots, bool device_sync=false);
// @pyjt(_materialize_step_readouts)
void materialize_step_readouts(const vector<VarHolder*>& roots, bool device_sync=false);

/**
    Commit already-executed, dense updates that alias their destinations.
    Return false, without writing or advancing versions, if any pair needs
    the ordinary frontend write path. Successful batches use copy_into's
    reader, alias and mutation checks for every pair, in the supplied order.
 */
// Stage disjoint inference inputs on their CUDA compute stream. Replay can
// materialize independent pending sources together before copying their bytes.
// @pyjt(_try_stage_cuda_step_inputs)
bool try_stage_cuda_step_inputs(const vector<VarHolder*>& targets,
                               const vector<VarHolder*>& sources, bool resolve_pending=false);

// @pyjt(_try_stage_padded_step_inputs)
bool try_stage_padded_step_inputs(const vector<VarHolder*>& targets,
                                  const vector<VarHolder*>& sources,
                                  const vector<VarHolder*>& tails,
                                  const vector<int>& axes,
                                  bool resolve_pending=false);

// @pyjt(_commit_shared_updates)
bool commit_shared_updates(const vector<VarHolder*>& targets,
                           const vector<VarHolder*>& sources);

// Called after a complete VarHolder has crossed into a Python object.
void schedule_pending_from_python(VarHolder* holder);

// Start this Var's pending subgraph without a device synchronization.
// @pyjt(submit_pending)
void submit_pending(VarHolder* holder);

// Fast check whether any pending graph work, async execution, or fetch is active.
// @pyjt(_has_pending_graph)
bool has_pending_graph();

inline vector<Var*> convert(const vector<VarHolder*>& vhs) {
    vector<Var*> v;
    v.reserve(vhs.size());
    for (uint i=0; i<vhs.size(); i++) v.emplace_back(vhs[i]->var);
    return v;
}

// Operand conversion consumes view history only at a real differentiable
// operation. The generic convert() above also serves metadata-only queries.
inline vector<Var*> prepare_grad_inputs(const vector<VarHolder*>& vhs) {
    vector<Var*> values;
    values.reserve(vhs.size());
    for (auto* holder : vhs) values.emplace_back(holder->grad_input());
    return values;
}

inline vector<VarHolder*> make_vh_vector(vector<VarPtr>&& vps) {
    vector<VarHolder*> a;
    a.reserve(vps.size());
    for (auto& vp : vps)
        // a.emplace_back(move(vp));
        a.emplace_back(new VarHolder(move(vp)));
    return a;
}

// @pyjt(ternary_out_hint)
VarHolder* ternary_out_hint(VarHolder* cond, VarHolder* x, VarHolder* y);

// @pyjt(migrate_all_to_cpu)
void migrate_all_to_cpu();

// @pyjt(wrap_var_addr)
inline VarHolder* wrap_var_addr(int64 addr) {
    return new VarHolder((Var*)addr);
}

// @pyjt(reuse_np_array)
VarHolder* reuse_np_array(PyObject* obj);

// Returns true iff the StorageMutationVersion snapshot captured by
// VarHolder._storage_version_handle() has not been mutated since capture.
// @pyjt(_storage_version_unchanged)
bool storage_version_unchanged(PyObject* handle);

// Diagnostic counters for pooled VarStorage lifecycle:
// [promotions, live_count, final_releases].
// @pyjt(_var_storage_stats)
inline vector<int64> _var_storage_stats() {
    return {
        var_storage_promotions(),
        var_storage_live_count(),
        var_storage_final_releases(),
    };
}

EXTERN_LIB vector<VarPtr> grad_with_prior_leaves(
    VarHolder* loss,
    const vector<VarHolder*>& targets,
    bool retain_graph,
    bool keep_unused_null,
    bool preserve_hook_results
);

} // jittor
