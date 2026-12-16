// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "core/exec_plan.h"
#include "codegen/opt/var_relay.h"
#include "runtime/node_index.h"

namespace jittor {

struct VarInfo {
    Var* var;
    // 0: input, 1: intermediate, 2: output
    int type;
};
std::ostream& operator<<(std::ostream& os, const VarInfo& vi);

// Everything a compiled fused kernel needs that outlives the FusedOp it was
// compiled from. It is kept in the cache below and reused by every later batch
// whose fusion produces the same jit key, so it must not refer to the FusedOp
// that happened to be current when it was built: `setup` copies the numbering
// out, and `VarRelayManager` no longer keeps a `FusedOp*` at all (it used to,
// pointing at a `run_sync` stack frame or at a compile-worker temporary that
// was already gone -- see opt/var_relay.h).
struct NvrtcFusedKernel;

struct FusedOpContext {
    VarRelayManager vrm;
    jit_op_entry_t entry;
    shared_ptr<NvrtcFusedKernel> nvrtc_kernel;
    // Node -> index within the fusion this context was compiled from. Read
    // during code generation only; the pointers are not dereferenced and mean
    // nothing after that fusion is gone.
    unordered_map<Node*, int> node_id;
    void setup(FusedOp* fop);
};

// The compiled fused kernels, by jit key. Bounded (utils/jit_cache_map.h) and
// owning: two keys map to one context -- the key the fusion prepares and the
// key its tuned kernel was compiled under -- so dropping either of them must
// not free it, and dropping both must. It was a raw `FusedOpContext*` that
// nothing ever freed.
EXTERN_LIB jit_cache_map<shared_ptr<FusedOpContext>> jit_fused_ops;

struct FusedKernelHeader {
    uint8_t on_accelerator = 0;
    uint8_t cuda_math_tag = 0;
    uint8_t use_int64_t = 0;
    uint8_t use_nvrtc_flag = 0;
    uint8_t loop_opt_tag = 0;
    uint8_t pad0 = 0;
    uint16_t n_ops = 0;
    uint16_t n_vars = 0;
    uint16_t pad1 = 0;
    uint32_t n_edges = 0;
    bool operator==(const FusedKernelHeader& o) const noexcept {
        return std::memcmp(this, &o, sizeof(FusedKernelHeader)) == 0;
    }
};

struct PackedOpKey {
    uint8_t kind = 0;   // 1=unary, 2=binary, 3=ternary, 4=broadcast_to, 5=reduce, 6=array_scalar, 7=contiguous, 8=fuse_transpose, 9=index, 10=safe_clip
    uint8_t dim = 0;
    uint8_t flags = 0;
    uint8_t pad = 0;
    uint16_t op_ns = 0;
    uint16_t dt0 = 0;
    uint16_t dt1 = 0;
    uint16_t dt2 = 0;
    uint16_t dt3 = 0;
    uint16_t pad2 = 0;
    uint32_t mask0 = 0;
    uint32_t mask1 = 0;
    uint32_t mask2 = 0;
};

struct CachedSegmentKernel {
    FusedKernelHeader hdr;
    vector<PackedOpKey> ops;
    vector<uint8_t> var_ranks;
    // Non-owning weak reference to the FusedOpContext managed by `jit_fused_ops`:
    // zero extra lifetime extension, zero GPU VRAM retention, auto-invalidates on eviction.
    std::weak_ptr<FusedOpContext> ctx_weak;
    size_t approx_bytes = 0;

    size_t compute_approx_bytes() const noexcept {
        return sizeof(CachedSegmentKernel) + 64u
            + (ops.capacity() ? ops.capacity() * sizeof(PackedOpKey) + 32u : 0u)
            + (var_ranks.capacity() ? var_ranks.capacity() * sizeof(uint8_t) + 32u : 0u);
    }
};

struct FusedOp final : Op {
    vector<Op*> ops;
    // Stable numbering owned by this fusion across load/update, relay and
    // code-generation stages. This replaces Node::custom_data bit-packing.
    // A `NodeIndex` rather than an `unordered_map`: both are rebuilt for every
    // segment of every batch, and the node-per-entry hash map was half of
    // `update_ops`; this one is reset in O(1) and allocates only when it grows.
    NodeIndex op_index;
    NodeIndex var_index;
    // edges: [[i,j,k,l], ...] represents opi.output(j) == opk.input(l)
    vector<std::tuple<uint,uint,uint,uint>> edges;
    vector<VarInfo> vars;
    loop_options_t loop_options_merged, loop_options_tuned;
    loop_options_t* loop_options, * loop_options_origin;
    loop_options_t& get_loop_options_tuned();
    // The generated kernel reads `context->vrm...` by that name, so this stays
    // a raw pointer. `context_owner` holds the cache's reference for as long
    // as this op exists, so an eviction cannot free the context underneath a
    // running kernel; it is null when the context is not the cache's --
    // src/tests/test_op_relay.cc puts one on the stack.
    FusedOpContext* context = nullptr;
    shared_ptr<FusedOpContext> context_owner;
    // Bit k: this run reads `vars[k]` for the last time, so its CUDA kernel
    // loads it evict-first (StreamLoadPass) and it does not push out of the
    // cache the lines that are about to be read. An argument of the kernel,
    // not part of the jit key: one compiled kernel serves every run.
    uint64 streamed_inputs = 0;

    // The batch's fusion verdict, borrowed from the run_sync frame that built
    // this group: 1 the var has to stay in memory, 0 it may be fused away,
    // indexed by Node::batch_index. It used to arrive as bit 0 of the same
    // Node::custom_data int update_ops() packs its own var indices into, which
    // meant the executor and this op wrote to one field and neither could say
    // "not classified".
    const vector<int>* batch_var_fused = nullptr;
    // The stamp of that batch; a node's batch_index means something only while
    // Node::batch_stamp matches it.
    int64 batch_stamp_wanted = 0;
    // The batch's recorded edges, borrowed from the same `ExecPlan` frame. The
    // planner used to read an op's live `_inputs`/`_outputs` here, which a
    // concurrent `Node::free()` on another thread can clear (see section 29 of
    // the results doc): `update_ops` then saw a segment with no outputs, and
    // `load_fused_op` would have built incomplete `edges`. Reading the batch's
    // own snapshot makes both independent of that.
    const ExecPlan* batch_plan = nullptr;

    // A run of the snapshot, or of a copy of the live list when there is no
    // batch to borrow from -- a `FusedOp` built outside `run_sync` (the relay
    // test). The fast path is a bare pointer pair with a null `own`, avoiding
    // per-call vector construction/destruction and cross-TU calls.
    template <class T>
    struct Snapshot {
        const T* first = nullptr;
        const T* last = nullptr;
        unique_ptr<vector<T>> own;
        Snapshot() = default;
        Snapshot(const T* f, const T* l) : first(f), last(l) {}
        explicit Snapshot(unique_ptr<vector<T>> owned)
            : first(owned->data()), last(owned->data() + owned->size()), own(move(owned)) {}
        const T* begin() const { return first; }
        const T* end() const { return last; }
    };
    Snapshot<Var*> snapshot_outputs_slow(Op* op) const;
    Snapshot<pair<Var*, int>> snapshot_inputs_slow(Op* op) const;
    pair<Op*, int> snapshot_producer_slow(Var* v) const;

    inline Snapshot<Var*> snapshot_outputs(Op* op) const {
        if (PREDICT_BRANCH_NOT_TAKEN(!batch_plan || op->batch_stamp != batch_stamp_wanted))
            return snapshot_outputs_slow(op);
        int idx = op->batch_index_at(batch_stamp_wanted);
        if (PREDICT_BRANCH_NOT_TAKEN(idx < 0 || idx + 1 >= (int)batch_plan->op_outputs_begin.size()))
            return snapshot_outputs_slow(op);
        auto* base = batch_plan->op_outputs.data();
        return Snapshot<Var*>(
            base + batch_plan->op_outputs_begin[idx],
            base + batch_plan->op_outputs_begin[idx + 1]);
    }

    inline Snapshot<pair<Var*, int>> snapshot_inputs(Op* op) const {
        if (PREDICT_BRANCH_NOT_TAKEN(!batch_plan || op->batch_stamp != batch_stamp_wanted))
            return snapshot_inputs_slow(op);
        int idx = op->batch_index_at(batch_stamp_wanted);
        if (PREDICT_BRANCH_NOT_TAKEN(idx < 0 || idx + 1 >= (int)batch_plan->op_inputs_begin.size()))
            return snapshot_inputs_slow(op);
        auto* base = batch_plan->op_inputs.data();
        return Snapshot<pair<Var*, int>>(
            base + batch_plan->op_inputs_begin[idx],
            base + batch_plan->op_inputs_begin[idx + 1]);
    }

    // {producing op, slot in its output list}
    inline pair<Op*, int> snapshot_producer(Var* v) const {
        if (PREDICT_BRANCH_NOT_TAKEN(!batch_plan))
            return snapshot_producer_slow(v);
        // Any var not belonging to this batch is an external boundary input;
        // its producer cannot be inside this fused segment, and reading live
        // `_inputs` here would race with concurrent graph mutations.
        if (v->batch_stamp != batch_stamp_wanted)
            return {nullptr, 0};
        int idx = v->batch_index_at(batch_stamp_wanted);
        if (PREDICT_BRANCH_NOT_TAKEN(idx < 0 || idx >= (int)batch_plan->var_producer.size()
                || batch_plan->all_vars[idx] != v))
            return {nullptr, 0};
        return batch_plan->var_producer[idx];
    }

    // A var the batch classified as fusable may be fused away. A var that is
    // not in the batch -- a multi-output op only one of whose outputs this
    // execution needs -- has no verdict, and the only safe answer there is
    // "keep it": materialising a var that could have been fused away costs
    // memory, dropping one that could not costs the value. The bit-packed
    // field had no way to say "not classified"; it returned whatever bit 0
    // happened to hold from an earlier batch (the commented-out block in
    // load_fused_op is somebody meeting the same case, with a comment that
    // contradicts its own code).
    inline bool var_stays_in_memory(Node* v) const {
        if (!batch_var_fused) return false;
        if (v->batch_stamp != batch_stamp_wanted) return true;
        return (*batch_var_fused)[v->batch_index_at(batch_stamp_wanted)] == 1;
    }

    int get_node_id(Node* node);
    int has(Node* node);
    bool indices_valid = false;
    bool edges_valid = false;
    void update_ops();
    void update_ops_and_edges();
    void ensure_indices();
    bool load_from_wire(const ExecPlan& plan, const CachedSegmentWire& wire);
    bool try_resolve_cached_kernel(
        BackendId seg_backend, bool uniform_backend, BackendId requested_backend,
        CachedExecPlan* cached_plan, size_t rid, const CachedSegmentWire* wire);
    void store_resolved_kernel(
        BackendId seg_backend, bool uniform_backend, BackendId requested_backend,
        CachedExecPlan* cached_plan, size_t rid, const CachedSegmentWire* wire);
    TensorPlacement graph_placement() const override {
        // Compiler copies borrow the constituent graph but intentionally do
        // not copy Node edges. Their placement must still match the segment.
        return ops.empty() ? TensorPlacement{} : ops.back()->graph_placement();
    }
    FusedOp();
    FusedOp(const FusedOp& other);
    ~FusedOp();

    int get_loop_option(const string& key, const int& _default=0);
    void add_loop_option_candidate(const string& key, int x);
    void update_jit_key();
    
    const char* name() const override { return "fused"; }
    void statistics(uint64_t& in, uint64_t& out, uint64_t& compute) override;
    void infer_shape() override;
    void prepare_fused_key(JK& jk);
    void execute_fused_prepared(JK& jk);
#ifdef JIT
    void jit_run();
#endif
};

}
