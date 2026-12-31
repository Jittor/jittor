// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <type_traits>

#include "core/var.h"
#include "runtime/profiler/step_trace.h"
#include "core/op.h"
#include "core/grad.h"
#include "mem/allocator.h"
#include "bindings/pybind/py_var_tracer.h"
#include "mem/swap.h"
#include "runtime/device.h"
#include "runtime/async_exec.h"
#include "ops/op_register.h"

namespace jittor {

std::atomic<int64> Var::number_of_lived_vars{0};
JT_DEFINE_NODE_POOL(Var)

StorageMutationVersion::StorageMutationVersion(int64 origin_var_id)
    : origin_var_id(origin_var_id) {
    static std::atomic<uint64> next{1};
    identity = next.fetch_add(1, std::memory_order_relaxed);
}


// Scoped by the frontend around native module/factory construction. Thread
// local so another Python thread never inherits a temporary meta destination.
thread_local bool meta_construction = false;

void Var::refresh_alias_requires_grad() {
    if (autograd_alias && autograd_alias->inherit_requires_grad)
        set_flag(VarFlags::_requires_grad_disabled,
                 !autograd_alias->requires_grad());
}

void Var::check_alias_history() const {
    if (autograd_alias && autograd_alias->custom_backward_view) {
        USER_CHECK(*autograd_alias->version == autograd_alias->creation_version)
            << "A custom backward view or another view of its base has been modified inplace "
            << "(view shape" << shape << ", dtype" << dtype()
            << ", created at storage version" << autograd_alias->creation_version
            << ", current version" << *autograd_alias->version
            >> "). Avoid modifying tensors needed for backward in place, or clone before mutating.";
    }
    if (autograd_alias && autograd_alias->multi_output_view) {
        USER_CHECK(*autograd_alias->version == autograd_alias->creation_version)
            << "Output of a function that returns multiple views is a view and its base "
               "or another view of its base has been modified inplace "
            << "(view shape" << shape << ", dtype" << dtype()
            << ", created at storage version" << autograd_alias->creation_version
            << ", current version" << *autograd_alias->version
            >> "). Such functions do not allow the output views to be modified inplace. "
               "You should replace the inplace operation by an out-of-place one.";
    }
    USER_CHECK(!autograd_alias || !autograd_alias->stale_unrecorded_view())
        << "A view was created in no_grad mode and its base or another view "
           "of its base has been modified inplace (view shape" << shape << ", dtype" << dtype()
        << ", created at storage version" << (autograd_alias ? autograd_alias->creation_version : 0)
        << ", current version" << (autograd_alias && autograd_alias->version ? *autograd_alias->version : 0)
        >> "). This use of the view is ambiguous; create the view and perform the inplace operation "
           "in the same grad mode.";
}

VarPtr contiguous_storage(Var* value) {
    if (value->is_contiguous()) return value;
    static auto make_contiguous = op_constructor<VarPtr, Var*>("contiguous");
    return make_contiguous(value);
}

VarPtr cast_operand_to_compute_dtype(Var* value, NanoString dtype) {
    // Only a floating operand can meet the preference, and only a floating
    // target is a compute dtype this cast can move to.
    if (!value->dtype().is_float() || !dtype.is_float()) return nullptr;
    if (value->dtype() == dtype) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    return make_unary(value, dtype);
}

DEFINE_FLAG(fast_shared_ptr<loop_options_t>, compile_options, {}, 
    "Override the default loop transfrom options");
static bool default_no_grad_value() {
    static bool val = jittor::get_from_env<bool>("no_grad", 0);
    return val;
}
thread_local bool tls_no_grad_inited = false;
thread_local bool tls_no_grad = false;
bool& runtime_flag_no_grad() {
    if (!tls_no_grad_inited) {
        tls_no_grad = default_no_grad_value();
        tls_no_grad_inited = true;
    }
    return tls_no_grad;
}
void setter_no_grad(const bool& /*old_value*/, const bool& new_value) {
    if (PREDICT_BRANCH_NOT_TAKEN(
            step_backward_probe_active_count.load(std::memory_order_relaxed) != 0))
        note_step_backward_probe_no_grad_changed(new_value);
}
DEFINE_RUNTIME_FLAG_WITH_SETTER(bool, no_grad, 0,
    "No grad for all jittor Var creation");
DEFINE_FLAG(bool, no_fuse, 0, 
    "No fusion optimization for all jittor Var creation");
uint8 node_order = 0;
thread_local ConstructionOrderContext worker_node_order;
uint8& runtime_flag_node_order() { return construction_node_order(); }
DEFINE_RUNTIME_FLAG(uint8, node_order, 0, "id prior");
// TODO: fuse multiple flags
DEFINE_FLAG(int, amp_reg, 0, "Auto mixed-precision control registers, bit 0: prefer 32; bit 1: prefer 16; bit 2: keep reduce type; bit 3 keep white list type; bit 4: array like op prefer too; bit 5, reduce16 intermediate not use 32; bit 6: prefer bfloat16");

DEFINE_FLAG_WITH_SETTER(int, auto_mixed_precision_level, 0, "Auto mixed-precision optimization level, 0: not use fp16, 1-3: preserve level, not use fp16 for now; 4: perfer fp16, but some ops use fp32 e.g. sum,exp; 5: simular with 4, and array op will automatically convert to fp16; 6: all ops prefer fp16");

void (*_var_free_hook)(Var*);

// A var joins its parent's ring the moment the allocator agrees to share, and
// leaves it the moment it stops pointing into that allocation. A ring never
// holds a single var: the last two leave together.
// The rings are changed from two threads at once: the async worker allocates
// a batch's outputs -- linking a child into its parent's ring -- without the
// graph lock, while the Python thread frees vars, which unlinks them, under
// it. A link and an unlink in one ring rewrite the same neighbours' pointers,
// and the race left a dangling neighbour that a later unlink followed
// (signal 11 in share_group_unlink, from DeferredGraphWork::apply on the
// worker, about one pure-eager qwen3_decode_static run in three). Every ring
// change and walk holds this lock. It is only taken for vars that share an
// allocation, and is never held while taking another lock except the
// allocator's, by migrate_group.
std::mutex& share_ring_mutex() {
    static std::mutex* mutex = new std::mutex();
    return *mutex;
}

void share_group_link_locked(Var* parent, Var* child) {
    if (PREDICT_BRANCH_NOT_TAKEN(child->share_next != nullptr))
        share_group_unlink_locked(child);
    if (!parent->share_next) {
        parent->share_prev = parent;
        atomic_store_release_ptr(&parent->share_next, parent);
    }
    child->share_prev = parent;
    atomic_store_release_ptr(&child->share_next, parent->share_next);
    parent->share_next->share_prev = child;
    atomic_store_release_ptr(&parent->share_next, child);
}

void share_group_link(Var* parent, Var* child) {
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    share_group_link_locked(parent, child);
}

void share_group_unlink(Var* v) {
    // Only short bookkeeping is under this lock: the one operation that can
    // block for a long time -- the device copy in migrate_group -- runs
    // outside it (see mem/allocator.cc), so a waiter here is not held up by a
    // GIL-releasing transfer. The GIL must stay held: `Node::free` holds the
    // graph mutation lock across free_var, and dropping the GIL here would let
    // a Python thread that holds the GIL wait for that lock while this one
    // waits for the GIL back -- the inversion the readback probe hit.
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    share_group_unlink_locked(v);
}

void share_group_unlink_locked(Var* v) {
    if (!v->share_next) return;
    Var* nxt = v->share_next;
    Var* prv = v->share_prev;
    v->share_prev = nullptr;
    atomic_store_release_ptr(&v->share_next, static_cast<Var*>(nullptr));
    if (nxt == v) return;
    atomic_store_release_ptr(&prv->share_next, nxt);
    nxt->share_prev = prv;
    if (nxt->share_next == nxt) {
        nxt->share_prev = nullptr;
        atomic_store_release_ptr(&nxt->share_next, static_cast<Var*>(nullptr));
    }
}

static inline bool checked_add_i64(int64 a, int64 b, int64& out) noexcept {
    if (b > 0 && a > std::numeric_limits<int64>::max() - b) return false;
    if (b < 0 && a < std::numeric_limits<int64>::min() - b) return false;
    out = a + b;
    return true;
}

static inline bool checked_mul_nonneg_i64(int64 a, int64 b, int64& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<int64>::max() / b) return false;
    out = a * b;
    return true;
}

// Exact byte size to pass to `allocator->free(...)` for an unpromoted singleton.
// Materialized singletons record their original requested `alloc.size` in
// `storage_capacity_bytes` so dynamic shape shrinks (e.g. WhereOp/CandidateOp)
// never release a smaller span than was allocated.
static inline size_t singleton_release_span_bytes(const Var* v) noexcept {
    if (v->storage_capacity_bytes >= 0)
        return static_cast<size_t>(v->storage_capacity_bytes);
    int64 span = v->storage_span_bytes();
    return span > 0 ? static_cast<size_t>(span) : 0;
}

void adopt_var_allocation(Var* v, Allocation& alloc) {
    CHECK(v);
    ASSERT(!v->borrowed_storage) << "Cannot adopt allocation into borrowed scratch var" << v;
    ASSERT(!v->storage && !v->share_next)
        << "adopt_var_allocation requires an unpromoted, unlinked singleton var" << v;
    ASSERT(alloc.size <= static_cast<size_t>(std::numeric_limits<int64>::max()))
        << "Allocation size exceeds int64 capacity limit:" << alloc.size;
    const bool async_inflight = async_exec_inflight.load(std::memory_order_acquire) != 0;
    auto commit = [&]() {
        v->storage_offset_bytes = 0;
        v->storage_capacity_bytes = static_cast<int64>(alloc.size);
        v->allocation = alloc.allocation;
        v->allocator = alloc.allocator;
        atomic_store_release_ptr(&v->storage, static_cast<VarStorage*>(nullptr));
        atomic_store_release_ptr(&v->share_src, static_cast<Var*>(nullptr));
        v->share_offset = 0;
        v->mem_ptr = alloc.ptr;
    };
    if (PREDICT_BRANCH_NOT_TAKEN(async_inflight)) {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        commit();
    } else {
        commit();
    }
    alloc.ptr = nullptr;
    alloc.allocator = nullptr;
    alloc.allocation = 0;
    alloc.size = 0;
}

DetachedVarStorage detach_var_storage_locked(Var* v) {
    if (!v) return {};
    ASSERT(!v->borrowed_storage) << "Cannot detach borrowed scratch storage" << v;
    if (PREDICT_BRANCH_NOT_TAKEN(v->share_next != nullptr))
        share_group_unlink_locked(v);
    atomic_store_release_ptr(&v->share_src, static_cast<Var*>(nullptr));
    v->share_offset = 0;
    if (VarStorage* s = v->storage) {
        atomic_store_release_ptr(&v->storage, static_cast<VarStorage*>(nullptr));
        v->mem_ptr = nullptr;
        v->allocator = nullptr;
        v->allocation = 0;
        v->storage_offset_bytes = 0;
        v->storage_capacity_bytes = -1;
        return DetachedVarStorage::from_storage(s, 1);
    }
    void* ptr = v->mem_ptr;
    Allocator* alloc = v->allocator;
    size_t token = v->allocation;
    size_t span_bytes = (ptr && alloc) ? singleton_release_span_bytes(v) : 0;
    v->mem_ptr = nullptr;
    v->allocator = nullptr;
    v->allocation = 0;
    v->storage_offset_bytes = 0;
    v->storage_capacity_bytes = -1;
    if (ptr != nullptr && alloc != nullptr)
        return DetachedVarStorage::from_singleton(alloc, ptr, span_bytes, token);
    return {};
}

void replace_var_allocation(Var* v, Allocation& fresh) {
    CHECK(v);
    ASSERT(!v->borrowed_storage) << "Cannot replace storage of borrowed scratch var" << v;
    ASSERT(fresh.size <= static_cast<size_t>(std::numeric_limits<int64>::max()))
        << "Allocation size exceeds int64 capacity limit:" << fresh.size;
    // Declare detached BEFORE the ring lock so release executes AFTER unlocking.
    DetachedVarStorage detached;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        detached = detach_var_storage_locked(v);
        v->storage_offset_bytes = 0;
        v->storage_capacity_bytes = static_cast<int64>(fresh.size);
        v->allocation = fresh.allocation;
        v->allocator = fresh.allocator;
        v->mem_ptr = fresh.ptr;
    }
    fresh.ptr = nullptr;
    fresh.allocator = nullptr;
    fresh.allocation = 0;
    fresh.size = 0;
}

VarStorage* ensure_var_storage_locked(Var* v) {
    if (!v || v->is_meta || v->borrowed_storage || !v->mem_ptr || !v->allocator)
        return nullptr;
    if (v->storage)
        return v->storage;
    // A materialized var in a synthetic manual ring without VarStorage cannot
    // safely promote a single member in isolation.
    if (PREDICT_BRANCH_NOT_TAKEN(v->share_next != nullptr))
        return nullptr;
    const int64 span = v->storage_span_bytes();
    if (span < 0)
        return nullptr;
    void* base = v->mem_ptr;
    if (PREDICT_BRANCH_NOT_TAKEN(v->storage_offset_bytes != 0)) {
        if (span > 0)
            base = static_cast<char*>(v->mem_ptr) - v->storage_offset_bytes;
    }
    const size_t alloc_span = singleton_release_span_bytes(v);
    int64 cap = v->storage_capacity_bytes;
    if (cap < 0) {
        if (v->storage_offset_bytes > static_cast<size_t>(std::numeric_limits<int64>::max()))
            return nullptr;
        int64 off = static_cast<int64>(v->storage_offset_bytes);
        if (!checked_add_i64(off, span, cap))
            return nullptr;
    }
    if (cap < 0)
        return nullptr;
    VarStorage* s = VarStorage::create(
        v->allocator, base, v->allocation, alloc_span, cap);
    atomic_store_release_ptr(&v->storage, s);
    v->storage_capacity_bytes = cap;
    return s;
}

VarStoragePtr pin_var_storage(Var* v) {
    if (!v || v->is_meta) return {};
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    VarStorage* s = ensure_var_storage_locked(v);
    if (!s) return {};
    return VarStoragePtr::retain(s);
}

bool bind_reused_storage_locked(
        Var* out, Var* dying_source, uint32_t expected_owners) {
    if (!out || !dying_source || out == dying_source) return false;
    if (out->is_meta || dying_source->is_meta) return false;
    if (out->mem_ptr || out->allocator || out->storage || out->borrowed_storage)
        return false;
    if (!dying_source->mem_ptr || !dying_source->allocator || dying_source->borrowed_storage)
        return false;
    if (dying_source->storage_offset_bytes != 0)
        return false;
    const int64 out_span = out->storage_span_bytes();
    if (out_span < 0)
        return false;
    VarStorage* s = ensure_var_storage_locked(dying_source);
    if (!s)
        return false;
    // Refuse overwrite whenever an external consumer (.data, DLPack, async copy,
    // FetchOp) or another owner pins this backing storage.
    if (s->ref_count() != expected_owners)
        return false;
    if (s->capacity_bytes < out_span)
        return false;
    s->retain();
    out->storage_offset_bytes = 0;
    out->storage_capacity_bytes = s->capacity_bytes;
    out->allocation = s->allocation;
    out->allocator = s->allocator;
    atomic_store_release_ptr(&out->storage, s);
    atomic_store_release_ptr(&out->share_src, static_cast<Var*>(nullptr));
    out->share_offset = 0;
    out->mem_ptr = s->base_ptr;
    return true;
}

void free_var(Var* v) {
    if (PREDICT_BRANCH_NOT_TAKEN(v->flag(VarFlags::_had_backward_producer)
            || v->flag(VarFlags::_graph_freed)))
        erase_released_var_targets(v->id);
    if (PREDICT_BRANCH_NOT_TAKEN((bool)_var_free_hook)) _var_free_hook(v);
    Var::number_of_lived_vars.fetch_sub(1, std::memory_order_relaxed);
    if (save_mem) {
        free_with_swap(v);
        return;
    }
    const bool needs_ring_lock =
        async_exec_inflight.load(std::memory_order_acquire) != 0
        || atomic_load_acquire_ptr(&v->share_next) != nullptr
        || atomic_load_acquire_ptr(&v->storage) != nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(needs_ring_lock)) {
        DetachedVarStorage detached;
        {
            std::lock_guard<std::mutex> guard(share_ring_mutex());
            detached = detach_var_storage_locked(v);
        }
        return;
    }
    if (v->mem_ptr != nullptr && v->allocator != nullptr) {
        ASSERT(!v->borrowed_storage) << "Cannot free var while borrowed scratch is active" << v;
        auto mem_ptr = v->mem_ptr;
        auto allocation = v->allocation;
        auto allocator = v->allocator;
        auto span_bytes = singleton_release_span_bytes(v);
        v->mem_ptr = nullptr;
        v->allocator = nullptr;
        v->allocation = 0;
        v->storage_offset_bytes = 0;
        v->storage_capacity_bytes = -1;
        allocator->free(mem_ptr, span_bytes, allocation);
    }
}

vector<Var*>* batch_released_vars = nullptr;
void free_var_mem(Var* v) {
    // See var.h. The executor asks "did this var's storage go while my batch
    // was running", and the only place that can answer is here.
    if (PREDICT_BRANCH_NOT_TAKEN(batch_released_vars != nullptr))
        batch_released_vars->push_back(v);
    if (save_mem) {
        free_with_swap(v);
        return;
    }
    const bool needs_ring_lock =
        async_exec_inflight.load(std::memory_order_acquire) != 0
        || atomic_load_acquire_ptr(&v->share_next) != nullptr
        || atomic_load_acquire_ptr(&v->storage) != nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(needs_ring_lock)) {
        DetachedVarStorage detached;
        {
            std::lock_guard<std::mutex> guard(share_ring_mutex());
            detached = detach_var_storage_locked(v);
        }
        return;
    }
    if (v->mem_ptr != nullptr && v->allocator != nullptr) {
        ASSERT(!v->borrowed_storage) << "Cannot free var storage while borrowed scratch is active" << v;
        auto mem_ptr = v->mem_ptr;
        auto allocation = v->allocation;
        auto allocator = v->allocator;
        auto span_bytes = singleton_release_span_bytes(v);
        v->mem_ptr = nullptr;
        v->allocator = nullptr;
        v->allocation = 0;
        v->storage_offset_bytes = 0;
        v->storage_capacity_bytes = -1;
        allocator->free(mem_ptr, span_bytes, allocation);
    }
}

void setter_auto_mixed_precision_level(const int& old_value, const int& value) {
    if (value <= 2) amp_reg = 0; else
    if (value == 3) amp_reg = amp_keep_reduce | amp_keep_white; else
    if (value == 4) amp_reg = amp_prefer16; else
    if (value == 5) amp_reg = amp_prefer16 | amp_array_prefer; else
    if (value == 6) amp_reg = amp_prefer16 | amp_array_prefer | amp_keep_reduce | amp_keep_white;
}

// Per-axis masks (reduce, broadcast, strided-input patterns) are 32-bit.
static inline void check_tensor_rank(const NanoVector& shape) {
    USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
        << "Jittor tensors support at most" << (int)NanoVector::max_tensor_rank
        << "dimensions, got shape" << shape;
}

Var::Var(NanoVector shape, NanoString dtype)
    : is_meta(meta_construction), shape(shape),
      loop_options(compile_options) {
    check_tensor_rank(shape);
    flags.set(NodeFlags::_var, 1);
    if (PREDICT_BRANCH_NOT_TAKEN(is_meta)) {
        device_id = -1;
        placement = TensorPlacement{};
    } else {
        placement = current_tensor_placement();
        if (placement.explicit_backend)
            device_id = placement.device.backend == BackendId::Cpu ? -1 : placement.device.index;
        else
            device_id = current_device();
    }
    // complex dtypes are differentiable too (Wirtinger autograd), so they must not be
    // auto-stop_grad like integer/bool vars are. Only non-float AND non-complex stops grad.
    const bool no_grad_now = runtime_flag_no_grad();
    flags.set(NodeFlags::_stop_grad, (!dtype.is_float() && !dtype.is_complex()) || no_grad_now);
    if (PREDICT_BRANCH_NOT_TAKEN(is_inference_mode_enabled()))
        set_flag(VarFlags::_inference_tensor);
    set_flag(VarFlags::_stop_fuse, no_fuse);
    ns = dtype;
    ASSERT(ns.is_dtype());
    number_of_lived_vars.fetch_add(1, std::memory_order_relaxed);
    numel();
    if (PREDICT_BRANCH_NOT_TAKEN(
            step_backward_probe_active_count.load(std::memory_order_relaxed) != 0)
            && !no_grad_now)
        note_step_backward_probe_grad_enabled_work();
    notify_node_created(this);
}

Var::Var(NanoVector shape, NanoString dtype, Device dev, bool is_scalar)
    : shape(shape) {
    check_tensor_rank(shape);
    flags.set(NodeFlags::_var, 1);
    flags.set(NodeFlags::_stop_grad, 1);
    flags.set(NodeFlags::_finished, 1);
    device_id = (dev.backend == BackendId::Cpu) ? -1 : dev.index;
    placement = TensorPlacement(dev);
    set_flag(VarFlags::_stop_fuse, 1);
    set_flag(VarFlags::_placement_published, 1);
    if (PREDICT_BRANCH_NOT_TAKEN(is_inference_mode_enabled()))
        set_flag(VarFlags::_inference_tensor);
    if (is_scalar) set_flag(VarFlags::_is_scalar, 1);
    ns = dtype;
    ASSERT(ns.is_dtype());
    number_of_lived_vars.fetch_add(1, std::memory_order_relaxed);
    numel();
    if (PREDICT_BRANCH_NOT_TAKEN(
            step_backward_probe_active_count.load(std::memory_order_relaxed) != 0)
            && !runtime_flag_no_grad())
        note_step_backward_probe_grad_enabled_work();
    notify_node_created(this);
}
    
string Var::to_string() {
    string s = dtype().to_cstring();
    s += shape.to_string();
    return s;
}

int64 Var::numel() {
    const int64 itemsize = static_cast<int64>(dsize());
    if (PREDICT_BRANCH_NOT_TAKEN(is_meta)) {
        bool negtive = false;
        int64 total = 1;
        constexpr int64 max_i64 = std::numeric_limits<int64>::max();
        for (auto k : shape) {
            int64 mag;
            if (k < 0) {
                negtive = true;
                USER_CHECK(k > std::numeric_limits<int64>::min())
                    << "Storage size calculation overflowed for shape " << shape;
                mag = -k;
            } else {
                mag = k;
            }
            if (total > 0 && mag > 0) {
                USER_CHECK(mag <= max_i64 / total)
                    << "numel: integer multiplication overflow for shape " << shape;
            }
            total *= mag;
        }
        if (itemsize > 0) {
            USER_CHECK(total <= max_i64 / itemsize)
                << "Storage size calculation overflowed for shape " << shape;
        }
        size = total * itemsize;
        num = negtive ? -total : total;
        return num;
    }
    bool negtive = false;
    int64 total = 1;
    for (int i = 0; i < shape.size(); ++i) {
        int64 k = shape[i];
        if (PREDICT_BRANCH_NOT_TAKEN(k < 0)) {
            negtive = true;
            k = -k;
        }
        total *= k;
    }
    size = total * itemsize;
    num = negtive ? -total : total;
    return num;
}

void Var::set_shape(NanoVector shape) {
    check_tensor_rank(shape);
    this->shape = shape;
    storage_strides.clear();
    numel();
}

int64 Var::storage_stride(uint axis) const {
    if (storage_strides.size()) return storage_strides[axis];
    int64 stride = 1;
    for (uint i=axis+1; i<shape.size(); ++i) {
        int64 extent = std::abs(shape[i]);
        stride *= (is_meta && extent == 0) ? 1 : extent;
    }
    return stride;
}

int64 Var::storage_span_bytes() const {
    if (!storage_strides.size() || !num) return size;
    int64 span = 1;
    for (uint i = 0; i < shape.size(); ++i) {
        int64 dim = shape[i];
        if (dim == std::numeric_limits<int64>::min()) return -1;
        int64 extent = std::abs(dim);
        if (extent == 0) return 0;
        int64 term = 0;
        if (!checked_mul_nonneg_i64(extent - 1, storage_strides[i], term)
                || !checked_add_i64(span, term, span))
            return -1;
    }
    int64 bytes = 0;
    if (!checked_mul_nonneg_i64(span, static_cast<int64>(dsize()), bytes))
        return -1;
    return bytes;
}

bool Var::has_unresolved_storage_layout_slow() const {
    if (is_finished() || _inputs.empty()) return false;
    const Op* prod = static_cast<const Op*>(_inputs.front().node);
    return prod && prod->has_unresolved_storage_layout();
}

bool Var::is_contiguous() const {
    if (shape.size() == 0) return true;
    // Unresolved view-capable producers (deferred slicing, broadcasting,
    // strided/reinterpret views, transpose views, or reshape/clone over an
    // unresolved layout) may materialize non-contiguous storage strides once
    // shape re-inference completes; never elide contiguous() before layout is
    // concrete. Dense-output ops remain contiguous even while dynamic.
    if (has_unresolved_storage_layout()) return false;
    if (!storage_strides.size() || !num) return true;
    int64 expected = 1;
    for (int i=int(shape.size())-1; i>=0; --i) {
        if (shape[i] != 1 && storage_strides[i] != expected) return false;
        expected *= std::abs(shape[i]);
    }
    return true;
}

uint Var::stride_pattern() const {
    uint mask = 0;
    for (uint i=0; i<shape.size(); ++i)
        if (shape[i] != 1 && storage_stride(i) != 0) mask |= 1u << i;
    return mask;
}

// A view whose strides are exactly the contiguous ones needs no vector:
// `storage_stride` derives those from the shape, and the empty vector is
// already the "contiguous" sentinel every reader tests for. Storing them anyway
// is redundant and, past a point, costs a heap block -- the packed NanoVector
// holds 64 value bits, while the strides of a 5-D view of a large tensor (the
// video VAE decodes into `[1, 3, 28, 288, 512]`) need 75 and spill. Every
// value is identical either way, so dropping the vector changes no layout,
// only whether it is materialized.
static bool is_contiguous_strides(const NanoVector& shape, const int64* strides, int n,
                                  bool zero_as_one = false) {
    int64 expected = 1;
    for (int i = n - 1; i >= 0; --i) {
        if (strides[i] != expected) return false;
        int64 extent = std::abs(shape[i]);
        expected *= (zero_as_one && extent == 0) ? 1 : extent;
    }
    return true;
}

void Var::set_storage_strides(const vector<int64>& strides) {
    USER_CHECK((int)strides.size() == shape.size()) << "Storage stride rank must match shape";
    for (auto stride : strides)
        USER_CHECK(stride >= 0) << "Negative storage strides require an explicit offset view";
    if (is_contiguous_strides(shape, strides.data(), strides.size(), is_meta)) {
        storage_strides.clear();
        return;
    }
    storage_strides = NanoVector::make(strides.data(), strides.size());
}

void Var::set_storage_strides(NanoVector strides) {
    USER_CHECK(strides.size() == shape.size()) << "Storage stride rank must match shape";
    for (auto stride : strides)
        USER_CHECK(stride >= 0) << "Negative storage strides require an explicit offset view";
    vector<int64> expanded(strides.size());
    for (int i = 0; i < strides.size(); ++i) expanded[i] = strides[i];
    set_storage_strides(expanded);
}

void Var::share_with(Var* x, int64 offset) {
    CHECK_EXIST;
    if (x->is_meta) {
        USER_CHECK(!mem_ptr && !allocator) << "Cannot alias meta tensor into real storage";
        is_meta = true;
    }
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    int64 new_offset = 0;
    CHECK(x->storage_offset_bytes <= static_cast<size_t>(std::numeric_limits<int64>::max())
          && checked_add_i64(static_cast<int64>(x->storage_offset_bytes), offset, new_offset)
          && new_offset >= 0) << "share_with invalid storage offset" << offset;
    set_storage_version(x->storage_version_token());
    if (x->flag(VarFlags::_capture_dynamic_input))
        set_flag(VarFlags::_capture_dynamic_input, 1);
    set_flag(VarFlags::_inference_tensor, x->flag(VarFlags::_inference_tensor));
    atomic_store_release_ptr(&share_src, x);
    share_offset = offset;
    storage_offset_bytes = static_cast<size_t>(new_offset);
    int64 src_cap = x->storage_capacity_bytes;
    if (src_cap < 0 && x->num >= 0) {
        int64 span = x->storage_span_bytes();
        int64 off = static_cast<int64>(x->storage_offset_bytes);
        if (span > 0 && off >= 0 && off <= std::numeric_limits<int64>::max() - span)
            src_cap = off + span;
    }
    if (src_cap >= 0 && src_cap > storage_capacity_bytes)
        storage_capacity_bytes = src_cap;
}

size_t Var::current_storage_offset_bytes() const {
    CHECK_EXIST;
    if (async_exec_inflight.load(std::memory_order_acquire) == 0)
        return storage_offset_bytes;
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    return storage_offset_bytes;
}

bool Var::shares_allocation_with(const Var* other) const {
    CHECK_EXIST;
    if (!other || other == this) return false;
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    if (!share_next || !other->share_next) return false;
    if (storage && other->storage) return storage == other->storage;
    if (storage || other->storage) return false;
    // Legacy ring-walk fallback only for synthetic unpromoted rings (storage == nullptr).
    auto* member = share_next;
    while (member != this) {
        if (member == other) return true;
        member = member->share_next;
    }
    return false;
}

bool Var::same_backing_storage(const Var* other) const {
    CHECK_EXIST;
    if (!other || other == this) return false;
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    if (storage && other->storage) return storage == other->storage;
    if (storage || other->storage) return false;
    if (!share_next || !other->share_next) return false;
    auto* member = share_next;
    while (member != this) {
        if (member == other) return true;
        member = member->share_next;
    }
    return false;
}

bool materialize_shared_storage_alias(
        Var* view, Var* source, int64 rel_offset_bytes,
        bool share_version, bool inherit_placement) {
    if (!view || !source || view == source) return false;
    CHECK_NODE_EXIST(view);
    CHECK_NODE_EXIST(source);
    if (view->is_meta || source->is_meta) return false;
    const int64 span_i64 = view->storage_span_bytes();
    if (span_i64 < 0) return false;
    const bool empty_view = (span_i64 == 0);

    // Prepare mutation version token outside `share_ring_mutex()` to preserve
    // lock ordering; install on `view` only after atomic bind commits.
    StorageVersionPtr src_ver;
    if (share_version) {
        auto cur_ver = view->peek_storage_version();
        auto peek_src = source->peek_storage_version();
        if (!cur_ver || cur_ver != peek_src)
            src_ver = source->storage_version_token();
    }

    {
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        if (view->mem_ptr || view->allocator || view->storage || view->borrowed_storage)
            return false;
        if (!source->mem_ptr || !source->allocator || source->borrowed_storage)
            return false;
        if (source->storage_offset_bytes > static_cast<size_t>(std::numeric_limits<int64>::max()))
            return false;
        int64 abs_offset = 0;
        if (!checked_add_i64(static_cast<int64>(source->storage_offset_bytes),
                             rel_offset_bytes, abs_offset)
                || abs_offset < 0)
            return false;

        VarStorage* s = ensure_var_storage_locked(source);
        if (!s || s->capacity_bytes < 0)
            return false;
        if (!empty_view && (abs_offset > s->capacity_bytes || span_i64 > s->capacity_bytes - abs_offset))
            return false;

        s->retain();
        view->storage_offset_bytes = static_cast<size_t>(abs_offset);
        view->storage_capacity_bytes = s->capacity_bytes;
        view->allocation = s->allocation;
        view->allocator = s->allocator;
        atomic_store_release_ptr(&view->storage, s);
        atomic_store_release_ptr(&view->share_src, static_cast<Var*>(nullptr));
        view->share_offset = 0;
        view->mem_ptr = empty_view
            ? s->base_ptr
            : static_cast<void*>(static_cast<char*>(s->base_ptr) + abs_offset);
        if (inherit_placement) {
            view->placement = source->placement;
            view->device_id = source->device_id;
            view->set_flag(VarFlags::_host_resident, source->flag(VarFlags::_host_resident));
            if (source->flag(VarFlags::_capture_dynamic_input))
                view->set_flag(VarFlags::_capture_dynamic_input, 1);
            view->set_flag(VarFlags::_inference_tensor, source->flag(VarFlags::_inference_tensor));
        }
        share_group_link_locked(source, view);
    }

    if (share_version && src_ver)
        view->set_storage_version(std::move(src_ver));
    return true;
}

bool Var::alloc(Allocator* allocator) {
    require_storage("allocation");
    if (auto* x = atomic_load_acquire_ptr(&share_src))
        x->require_storage("storage alias allocation");
    if (mem_ptr) return true;
    const bool async_inflight = async_exec_inflight.load(std::memory_order_acquire) != 0;
    if (auto* x = atomic_load_acquire_ptr(&share_src)) {
        // x->allocator used to be dereferenced unconditionally: sharing with a
        // var that has not been allocated yet (nothing forces the source to be
        // allocated first) called a virtual function through a null pointer.
        // With the request in its own field the source's state can be asked
        // about, and an unusable source simply falls through to a real alloc.
        int64 rel_offset = 0;
        {
            std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
            if (async_inflight) ring_lock.lock();
            rel_offset = share_offset;
        }
        if (materialize_shared_storage_alias(
                this, x, rel_offset,
                /*share_version=*/false, /*inherit_placement=*/false))
            return true;

        // Preserve the unbacked empty-view path (source->mem_ptr == nullptr and
        // span == 0) where the allocator still accepts a zero-byte share.
        const int64 span_i64 = storage_span_bytes();
        const bool empty_view = (span_i64 == 0);
        if (empty_view) {
            size_t x_storage_offset = 0;
            int64 abs_offset = -1;
            Allocator* x_alloc = nullptr;
            size_t x_allocation = 0;
            void* x_mem_ptr = nullptr;
            int64 x_storage_cap = -1;
            {
                std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
                if (async_inflight) ring_lock.lock();
                x_storage_offset = x->storage_offset_bytes;
                if (x_storage_offset <= static_cast<size_t>(std::numeric_limits<int64>::max()))
                    checked_add_i64(static_cast<int64>(x_storage_offset), rel_offset, abs_offset);
                x_alloc = x->allocator;
                x_allocation = x->allocation;
                x_mem_ptr = x->mem_ptr;
                x_storage_cap = x->storage_capacity_bytes;
            }
            if (!x_mem_ptr && abs_offset >= 0 && x_alloc
                    && x_alloc->share_with(0, x_allocation, 0)) {
                std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
                storage_offset_bytes = static_cast<size_t>(abs_offset);
                storage_capacity_bytes = x_storage_cap >= 0 ? x_storage_cap : -1;
                allocation = x_allocation;
                this->allocator = x_alloc;
                atomic_store_release_ptr(&share_src, static_cast<Var*>(nullptr));
                share_offset = 0;
                mem_ptr = nullptr;
                return true;
            }
        }
        {
            std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
            if (async_inflight) ring_lock.lock();
            atomic_store_release_ptr(&share_src, static_cast<Var*>(nullptr));
            share_offset = 0;
            storage_offset_bytes = 0;
            storage_capacity_bytes = -1;
        }
        // Independent storage gets an independent mutation version token so
        // writes here do not bump the untouched source's saved version.
        set_storage_version(StorageVersionPtr::make(id));
        USER_CHECK(size == 0 || (is_contiguous() && (!input() || !input()->is_storage_view())))
            << "Allocator cannot represent shared strided storage";
    }
    const int64 span_bytes = storage_span_bytes();
    USER_CHECK(span_bytes >= 0) << "Storage span calculation overflowed for shape" << shape;
    void* new_ptr = nullptr;
    size_t new_allocation = 0;
    {
        StepTraceVarScope trace_var(this);
        new_ptr = allocator->alloc(static_cast<size_t>(span_bytes), new_allocation);
    }
    auto commit = [&]() {
        storage_offset_bytes = 0;
        storage_capacity_bytes = span_bytes;
        allocation = new_allocation;
        this->allocator = allocator;
        atomic_store_release_ptr(&storage, static_cast<VarStorage*>(nullptr));
        mem_ptr = new_ptr;
    };
    if (async_inflight) {
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        commit();
    } else {
        commit();
    }
    // A failed allocation throws (see AlignedAllocator::alloc and
    // CudaDeviceAllocator::alloc), so a null pointer here only means a
    // zero-sized var, which is allocated as far as callers are concerned.
    return mem_ptr != nullptr || size == 0;
}

VarPtr clone(Var* x);
void VarPtr::set_stop_grad(bool stop_grad) {
    if (stop_grad == ptr->is_stop_grad()) return;
    if (stop_grad)
        ptr->set_stop_grad();
    else {
        bool no_grad_bk = runtime_flag_no_grad();
        AutogradPolicyOverride policy_guard({});
        runtime_flag_no_grad() = 0;
        *this = clone(ptr);
        runtime_flag_no_grad() = no_grad_bk;
    }
}

std::ostream& operator<<(std::ostream& os, const Var& var) {
    os << "Var" << '(' << var.id
        << ':' << var.liveness.forward.count()
        << ':' << var.liveness.backward.count()
        << ':' << var.liveness.pending.count()
        << ":i" << var._inputs.size()
        << ":o" << var._outputs.size()
        << ":s" << var.is_finished()
        << ":n" << var.flag(VarFlags::_needed_by_backward)
        << ":g" << !var.is_stop_grad()
        << ',' 
        << var.dtype().to_cstring() << ',' << var.name << ',' << std::hex <<(uint64)var.mem_ptr << std::dec
        << ')' << var.shape;
    if (trace_py_var) {
        os << '{';
        print_node_trace(&var, os);
        os << '}';
    }
    return os;
}
std::ostream& operator<<(std::ostream& os, const Var* var) {
    return os << *var;
}
std::ostream& operator<<(std::ostream& os, const VarPtr& v) { return os << v.ptr; }

} // jittor
