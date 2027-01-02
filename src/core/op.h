// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include "core/common.h"
#include "core/node.h"
#include "core/storage_version.h"
#include "core/var.h"  // VarPtr held inline by outputs_holder
#include "codegen/jit_key.h"
#include "utils/jit_cache_map.h"
#include "ops/composite/op_dispatch.h"
#include "runtime/tensor_placement.h"
#include "runtime/float32_precision.h"

namespace jittor {

enum OpType {other=0, element=1, broadcast=2, reduce=3};
enum class FusionRole : uint8_t { kOpaque = 0, kFusible = 1, kEpilogueFusible = 2 };

// Read the current producer without synchronizing. A leaf has no role (-1).
// @pyjt(_fusion_role)
int producer_fusion_role(VarHolder* value);

// Selection belongs to the execution plan / compiler invocation, never to an
// operator's capability flags. Nested preparation restores its caller's target.
BackendId execution_target_backend();
BackendId construction_target_backend(const Var* input=nullptr);
struct ExecutionBackendScope {
    int previous;
    explicit ExecutionBackendScope(BackendId backend);
    ~ExecutionBackendScope();
    ExecutionBackendScope(const ExecutionBackendScope&) = delete;
    ExecutionBackendScope& operator=(const ExecutionBackendScope&) = delete;
};
// Every op the calling thread runs meanwhile resolves to its CPU
// implementation, whatever it is placed on. For a backend's host fallback
// (ACL's `fallback_cpu`): an op explicitly placed on the device -- a torch
// tensor on the NPU -- resolved to the device implementation again under a
// CPU `ExecutionBackendScope`, which fell back again, until the stack ran out.
struct HostExecutionScope {
    bool previous;
    HostExecutionScope();
    ~HostExecutionScope();
    HostExecutionScope(const HostExecutionScope&) = delete;
    HostExecutionScope& operator=(const HostExecutionScope&) = delete;
};
// Live count of initialized Ops whose `Op::init()` completed with
// `has_unresolved_storage_layout() == true`. While zero, no published output
// of an initialized Op can report an unresolved storage layout, letting hot
// construction and dispatch paths skip per-input virtual checks.
EXTERN_LIB std::atomic<int64> g_unresolved_layout_ops;
// Active `HostExecutionScope` nesting count across threads. While zero,
// `Op::execution_backend_for()` skips thread-local lookup completely.
EXTERN_LIB std::atomic<int32> g_host_execution_scope_depth;
// Live count of unfinished, initialized Ops whose `is_collective() == true`.
// While zero, single-rank and non-collective graphs skip collective-hazard
// checks in implicit flushes and weak-sync widening in O(1).
EXTERN_LIB std::atomic<int64> g_pending_collective_ops;
inline bool has_active_unresolved_storage_layouts() noexcept {
    return g_unresolved_layout_ops.load(std::memory_order_acquire) != 0;
}
inline bool has_pending_collective_ops() noexcept {
    return g_pending_collective_ops.load(std::memory_order_acquire) != 0;
}
struct Op : Node {
    Float32PrecisionPolicy float32_precision;
    uint64 launch_origin = 0;
    // The Python stack that built this op, while the memory history records
    // stacks (runtime/profiler/memory_history.h); 0 otherwise.
    uint32 memory_stack = 0;
    // Non-retained backward differentiated this op and read at least one of its
    // forward input/output Vars (consumed saved backward state). Fits in the
    // natural alignment padding before `rematerialization_owner`.
    bool saved_state_released = false;
    // Set when Op::init() ran with at least one unresolved dynamic input;
    // stays true until resolve_dynamic_inputs re-runs infer_shape() with
    // concrete inputs (even when the op's own output shape is concrete, e.g.
    // scalar max/min empty-reduction validation). Fits in alignment padding.
    bool pending_dynamic_inputs = false;
    // Cached result of Op::is_meta(): -1 = unset (before Op::init() or ops
    // such as FusedOp that do not call Op::init()), 0 = non-meta, 1 = meta.
    // Fits in the natural alignment padding before `rematerialization_owner`.
    int8_t cached_meta_state = -1;
    // Compact bitset fitting in the remaining alignment byte before
    // `rematerialization_owner`:
    //   bit 0: this op incremented `g_unresolved_layout_ops` in Op::init()
    //   bit 1: the inline disabled-gradient edge below is an unrecorded view
    //   bit 2: an opaque op explicitly accepts a fused epilogue
    //   bit 3: a saved-tensor hook packed state for this op
    //   bit 4: this op incremented `g_pending_collective_ops` in Op::init()
    //          and has not yet finished or been destroyed
    static constexpr uint8_t kTrackedPendingCollective = 1u << 4;
    static constexpr uint8_t kTrackedPackedSaved = 1u << 3;
    static constexpr uint8_t kEpilogueFusible = 1u << 2;
    static constexpr uint8_t kTrackedUnresolvedLayout = 1u << 0;
    static constexpr uint8_t kInlineDisabledUnrecorded = 1u << 1;
    uint8_t init_tracking_flags = 0;
    bool has_packed_saved_tensors() const { return init_tracking_flags & kTrackedPackedSaved; }
    inline void release_pending_collective_tracking() noexcept {
        if (PREDICT_BRANCH_NOT_TAKEN(init_tracking_flags & kTrackedPendingCollective)) {
            init_tracking_flags &= ~kTrackedPendingCollective;
            g_pending_collective_ops.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    // Functional construction provenance; temporary fused wrappers never
    // replace the ownership of their original member producers.
    uint64 rematerialization_owner = 0;
    // Dense-only kernels receive explicit contiguous graph inputs at the
    // generated construction boundary, before storing their Var members.
    static constexpr bool accepts_storage_strides = false;
    static constexpr bool mutates_storage_inputs = false;
    static constexpr bool accepts_cpu_scalar_operands = false;
    virtual bool is_storage_view() const { return false; }
    // True when executing this op synchronizes across ranks (NCCL/HCCL/MPI
    // collectives and point-to-point comm). Rank-local implicit flushes and
    // weak-sync widening must not speculatively submit unfinished collective
    // graphs, and the async worker must not execute collectives off-thread.
    virtual bool is_collective() const { return false; }
    // Positive opt-in for eager storage-view materialization at the tail of
    // Op::init(). Must only return true when the op performs no kernel or copy,
    // has already established view->share_with(source, offset) in infer_shape(),
    // and requires no deferred gopt or execution-time side effect.
    virtual bool supports_eager_storage_view() const { return false; }
    virtual bool needs_shape_reinfer() const { return pending_dynamic_inputs; }
    // True when this op may materialize or inherit non-contiguous storage
    // strides once dynamic shape re-inference completes. Dense-output ops
    // (BinaryOp, UnaryOp, ReduceOp, WhereOp, ContiguousOp, etc.) stay false
    // even while shapes are dynamic so they do not spawn redundant copies.
    virtual bool has_unresolved_storage_layout() const { return false; }
    // True if constructing this op's backward VJP requires concrete shapes
    // (e.g. dynamic broadcast reduction axes, setitem value-gradient reduction,
    // reshape target shape) while dynamic inputs/inference are still pending.
    virtual bool needs_concrete_shapes_for_grad() const { return false; }
    // True if backward w.r.t. any currently-differentiable input of this op
    // reads input slot `input_idx` as saved state. Overridden by ops with
    // operand-specific backward dependencies to reject inference tensors eagerly
    // without false-positiving on non-saved operands (e.g. `where` data branches).
    virtual bool saves_input_for_backward(int input_idx) const {
        (void)input_idx;
        return false;
    }
    static constexpr uint32 backend_mask = OpBackendAny;
    // The outputs until the op maker takes them over. Inline: almost every op
    // has exactly one, and a heap vector here was an allocation per operator.
    SmallVector<VarPtr, 1> outputs_holder;
    SmallVector<SavedStorageVersion, 4> saved_storage_versions;
    // Atomic: the parallel compiler constructs and destroys ops on its
    // worker threads, and these are read from the main thread.
    static std::atomic<int64> number_of_lived_ops;
    // Monotone count of every operator ever constructed; the auto-flush
    // pipeline measures how much graph was built since it last launched.
    static std::atomic<int64> number_of_created_ops;
    static constexpr uint32_t kDisabledEdgeSpilled = 0xffffffffu;
    mutable OpId registered_op_id = 0;
    // Compact 1-entry inline snapshot for frozen requires-grad-disabled /
    // unrecorded-view input edges, placed in the 4-byte alignment gap after
    // `registered_op_id` (+0 bytes to `sizeof(Op)`):
    //   0                -> no disabled edges
    //   1 .. 0xfffffffe  -> single distinct source with `source->id == id - delta`
    //   0xffffffff       -> spilled to `requires_grad_disabled_edges()`
    uint32_t inline_disabled_edge_delta = 0;
    mutable shared_ptr<const OpDef> registered_definition;
    // The last `implementation()` answer and the backend it was for, packed in
    // one word (the entry's address, whose low three bits are zero, or-ed with
    // the backend id) so that the planner and the async worker -- both of
    // which ask, and may ask for different backends -- can never read an
    // address with another call's backend. Asked for an op's key, kernel and
    // codegen, and for every sub-op of a fused op, each time it runs; the
    // entry lives in the bound definition, which this op holds, and a
    // definition's table is complete before it is published.
    mutable std::atomic<uintptr_t> implementation_cache{0};
    
    inline Caster<Var*, Node::input_t> inputs() { CHECK_EXIST; return &_inputs; }
    inline Caster<Var*, Node::output_t> outputs() { CHECK_EXIST; return &_outputs; }
    inline Var* input(uint i) { return Node::input(i)->var(); }
    inline Var* output(uint i) { return Node::output(i)->var(); }
    // The Op-private half of the flag word; see Var::set_flag and NodeFlags.
    inline void set_flag(OpFlags::Flags f, int a=1, int nbits=1)
        { flags.set_bit((int)f, a, nbits); }
    inline NodeFlags::nf_t flag(OpFlags::Flags f, int nbits=1) const
        { return flags.get_bit((int)f, nbits); }
    inline uint type() const { CHECK_EXIST; return flag(OpFlags::_op_type, OpFlags::_op_type_nbits); }
    inline void set_type(OpType t) { CHECK_EXIST; set_flag(OpFlags::_op_type, t, OpFlags::_op_type_nbits); }
    inline FusionRole fusion_role() const noexcept {
        if (type() != OpType::other) return FusionRole::kFusible;
        return (init_tracking_flags & kEpilogueFusible)
            ? FusionRole::kEpilogueFusible : FusionRole::kOpaque;
    }
    // Constructor opt-in only. The op remains an opaque boundary to count_fuse.
    inline void enable_fused_epilogue() noexcept { init_tracking_flags |= kEpilogueFusible; }
    inline bool has_inline_unrecorded_view_edge() const noexcept {
        return (init_tracking_flags & kInlineDisabledUnrecorded) != 0;
    }
    inline bool matches_inline_disabled_edge(int64 source_id) const noexcept {
        return id - static_cast<int64>(inline_disabled_edge_delta) == source_id;
    }
    inline bool has_spilled_disabled_edges() const noexcept {
        return inline_disabled_edge_delta == kDisabledEdgeSpilled;
    }
    bool is_meta_slow() const;
    inline bool is_meta() const {
        if (PREDICT_BRANCH_NOT_TAKEN(cached_meta_state < 0))
            return is_meta_slow();
        return cached_meta_state != 0;
    }
    virtual bool allows_real_inputs_in_meta() const { return false; }
    inline OpId type_id() const {
        if (PREDICT_BRANCH_NOT_TAKEN(!registered_definition)) bind_definition();
        return registered_op_id;
    }
    void bind_definition(bool required = true) const;
    inline const OpDef& definition() const {
        if (PREDICT_BRANCH_NOT_TAKEN(!registered_definition)) bind_definition();
        return *registered_definition;
    }
    BackendId execution_backend() const;
    BackendId execution_backend_for_slow(BackendId requested) const;
    // `execution_backend()` for a caller that already knows this op's
    // `requested_backend()` -- every op of a fused segment shares it.
    inline BackendId execution_backend_for(BackendId requested) const {
        if (PREDICT_BRANCH_NOT_TAKEN(
                g_host_execution_scope_depth.load(std::memory_order_relaxed) != 0))
            return execution_backend_for_slow(requested);
        return (requested != BackendId::Cpu && flag(OpFlags::_cuda))
            ? requested : BackendId::Cpu;
    }
    // Non-virtual placement read for unfused ops (only FusedOp overrides
    // `graph_placement()`).
    inline TensorPlacement own_graph_placement() const {
        if (!explicit_tensor_placement_made.load(std::memory_order_relaxed)) return {};
        const size_t n = _outputs.size();
        if (!PREDICT_BRANCH_NOT_TAKEN(n != 1)) {
            const auto& p = _outputs.front().node->var()->placement;
            return p.explicit_backend ? p : TensorPlacement{};
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& p = _outputs[i].node->var()->placement;
            if (p.explicit_backend) return p;
        }
        return {};
    }
    virtual BackendId requested_backend() const;
    virtual TensorPlacement graph_placement() const;
    bool executes_on_accelerator() const { return execution_backend() != BackendId::Cpu; }
    const OpImplementation& implementation() const;
    const OpImplementation& implementation_on_slow(BackendId backend) const;
    // The implementation for `backend`, which must be `execution_backend()`.
    inline const OpImplementation& implementation_on(BackendId backend) const {
        const uintptr_t cached = implementation_cache.load(std::memory_order_relaxed);
        if (PREDICT_BRANCH_NOT_TAKEN(!cached || (cached & 7) != (uintptr_t)backend))
            return implementation_on_slow(backend);
        return *reinterpret_cast<const OpImplementation*>(cached & ~uintptr_t(7));
    }
    const Codegen& codegen() const;
    void prepare_fragment(JK& key);
    // `prepare_fragment` with `execution_backend()` already in hand.
    void prepare_fragment_on(JK& key, BackendId backend);
    void optimize_generated_source(string& source);
    bool uses_int64_index();
    void prepare_codegen_key(JK& key, bool fused_member=false);
    void prepare_execution(JK& key);
    void execute_prepared(JK& key);
    // The two above for a caller that has `execution_backend()` in hand: the
    // executor asks it once per operator and hands it down.
    void prepare_execution_on(JK& key, BackendId backend);
    void execute_prepared_on(JK& key, BackendId backend);
    void run_registered();
    // Graph inspection also visits unregistered diagnostic nodes. Zero is
    // reserved for an unresolved definition and never matches an operator.
    // Execution still requires type_id() or definition() to resolve strictly.
    inline OpId type_id_if_registered() const {
        if (!registered_definition) bind_definition(false);
        return registered_op_id;
    }
    inline bool is_op(OpId id) const { return id && type_id_if_registered() == id; }
    
    Var* create_output(NanoVector shape, NanoString dtype);
    void init();
    // Give every output the device its inputs are on, and refuse a mix of
    // two devices the way torch does. See Var::device_id.
    void propagate_device();

    // Op::forward should be call in constructor
    // A forwarded operator will suicide in after constructor
    void forward(Var* input);
    static string get_filename_from_jit_key(const string& jit_key, const string& suffix);
    static string op_name_to_file_name(const string& s);
    static string file_name_to_class_name(const string& s);
    Op();
    ~Op();
    
    virtual VarPtr grad(Var* out, Var* dout, Var* v, int v_index);
    virtual void grads(Var** douts, VarPtr* dins);
    virtual void infer_shape();
    virtual void run();
    virtual void jit_prepare(JK& jk);
    virtual void do_jit_prepare(JK& jk);
    virtual const char* name() const = 0;
    virtual string grad_fn_name() const { return ""; }
    virtual bool is_plain_batched_matmul() const { return false; }
    virtual void statistics(uint64_t& in, uint64_t& out, uint64_t& compute);
    virtual void do_prepare(JK& jk);
    virtual void do_run_after_prepare(JK& jk);
    virtual void do_run();
    virtual VarPtr duplicate();
    virtual void compile_optimize(string& src);
    virtual void graph_optimize();
    void jit_run(JK& jk);

    string name_ex() const;
    string get_jit_key(JK& jk);
    vector<pair<string,string>> get_jit_define(bool fused_member=false);
    string get_hash_name();
};

std::ostream& operator<<(std::ostream& os, const Op* var);

// For an op that writes some of its inputs in place -- outputs that share
// their storage (`fused_sgd`, `fused_adamw`): order it after every other
// pending op that reads one of them, through control edges, which also bring
// those readers into the batch the op runs in. Execution is lazy, so a reader
// built before the update but not upstream of it -- a forward output the
// gradients do not depend on -- could otherwise run after it and read the
// new values.
// The nearest unmaterialized saved values downstream of a storage write.
// Independent allocations stop traversal; kept graphs retain their own owner.
EXTERN_LIB vector<Var*> saved_storage_readers(const vector<Var*>& written, Op* writer=nullptr);
EXTERN_LIB bool is_pure_view_op(Op* op);
EXTERN_LIB bool finished_view_op_blocks_inplace_write(Op* op, bool& saw_saved_ver, int depth = 0);
void order_after_readers(Op* op, const vector<Var*>& written);

// The two process-wide kernel caches for non-fused ops: the compiled entry
// point by jit key, and the map from the key an op prepares to the key its
// tuned kernel was actually compiled under.
//
// Bounded, and keyed by owned strings. They used to be `string_view_map`s,
// which had neither property: see utils/jit_cache_map.h.
EXTERN_LIB jit_cache_map<jit_op_entry_t> jit_ops;
EXTERN_LIB jit_cache_map<string> jit_key_mapper;

// Monotonic count of publications into `jit_key_mapper`. Unlike
// `jit_key_mapper.size()`, which plateaus once the bounded cache reaches
// `jit_cache_size`, this generation advances on every publication so
// `parallel_compile_all_ops` reliably wakes up after a quiet window.
EXTERN_LIB uint64_t jit_key_mapper_publish_generation();
EXTERN_LIB void publish_jit_key_mapping(const string& prev_key, const string& new_key);

#ifdef JIT
    #define DECLARE_jit_run void jit_run();
#else
    #define DECLARE_jit_run void jit_prepare(JK& jk) override;
#endif

} // jittor
