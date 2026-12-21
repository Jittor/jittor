// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/fused_op.h"
#include "core/var.h"
#include "codegen/op_compiler.h"
#include "codegen/nvrtc_compiler.h"
#include "runtime/profiler/profiler.h"
#include "utils/fast_shared_ptr.h"
#include "runtime/device.h"
#include "runtime/jit_policy.h"
#include "runtime/tier0_ops.h"
#include "runtime/traversal_state.h"
#include "ops/op_register.h"
#include "utils/graph_build_profile.h"
#include <cstdlib>
#include <sstream>
#ifndef JIT
#include <cstring>
#include <mutex>
#include "ops/unary_op.h"
#include "ops/binary_op.h"
#include "ops/ternary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/reduce_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/contiguous_op.h"
#include "ops/composite/fuse_transpose_op.h"
#include "ops/composite/index_op.h"
#include "ops/composite/safe_clip_op.h"
#endif

namespace jittor {

#ifndef JIT

DECLARE_FLAG(int, jit_search_kernel);
DECLARE_FLAG(int, profiler_enable);

jit_cache_map<shared_ptr<FusedOpContext>> jit_fused_ops;

std::ostream& operator<<(std::ostream& os, const VarInfo& vi) {
    return os << vi.var << " type:" << vi.type;
}

// A fused kernel reads a strided or broadcast operand by recovering each axis'
// coordinate from the flat index, one division and one modulo per axis that
// moves it, for every such operand of every op. Over a [2]*20 state with
// broadcasts along different axes that was ~700 runtime divisions per element
// (a 50-op Ising-energy backward: 9.3 ms for 2^20 floats). With the shapes
// compiled in, every divisor is a constant -- a power of two here, so a shift
// -- at the price of one kernel per distinct shape, which a high-rank operand
// (a state, not a batch) rarely varies.
EXTERN_LIB int para_opt_level;

DEFINE_FLAG(int, auto_compile_shapes_rank, 8,
    "Compile the shapes into an accelerator kernel that reads a strided or "
    "broadcast operand of at least this rank, so its index arithmetic folds. "
    "0 disables it.");

int FusedOp::get_loop_option(const string& key, const int& _default) {
    auto iter = loop_options->find(key);
    return iter == loop_options->end() ? _default : iter->second;
}

loop_options_t& FusedOp::get_loop_options_tuned() {
    loop_options_tuned = *loop_options_origin;
    loop_options = &loop_options_tuned;
    return loop_options_tuned;
}

void FusedOp::update_jit_key() {
    JT_GBP_SCOPE(gbp_jit_key);
    JK& jk = get_jk();
    jk.clear();
    do_jit_prepare(jk);
}

FusedOp::Snapshot<Var*> FusedOp::snapshot_outputs_slow(Op* op) const {
    unique_ptr<vector<Var*>> owned(new vector<Var*>());
    for (Var* o : op->outputs()) owned->push_back(o);
    return Snapshot<Var*>(move(owned));
}

FusedOp::Snapshot<pair<Var*, int>> FusedOp::snapshot_inputs_slow(Op* op) const {
    unique_ptr<vector<pair<Var*, int>>> owned(new vector<pair<Var*, int>>());
    for (auto ve : op->_inputs) owned->emplace_back(ve.node->var(), ve.reverse().index);
    return Snapshot<pair<Var*, int>>(move(owned));
}

pair<Op*, int> FusedOp::snapshot_producer_slow(Var* v) const {
    int slot = 0;
    if (!v->_inputs.empty()) slot = v->_inputs.front().reverse().index;
    return {v->input(), slot};
}

static void update_ops_impl(FusedOp& fop, bool build_edges) {
    const uint n_ops = fop.ops.size();
    if (n_ops) {
        fop.float32_precision = fop.ops.back()->float32_precision;
        fop.launch_origin = fop.ops.back()->launch_origin;
    }
    if (!fop.loop_options_merged.empty()) fop.loop_options_merged.clear();
    if (!fop.loop_options_tuned.empty()) fop.loop_options_tuned.clear();
    fop.loop_options = fop.loop_options_origin = nullptr;
    if (fop.context_owner) {
        fop.context_owner.reset();
        fop.context = nullptr;
    }
    fop.streamed_inputs = 0;

    fop._inputs.clear();
    fop._outputs.clear();
    fop.vars.clear();
    fop.op_index.reset(n_ops);
    // Every var indexed below is an edge of one of these ops, so the edge
    // count bounds them.
    size_t var_bound = 0;
    for (uint i = 0; i < n_ops; i++) {
        Op* op = fop.ops[i];
        fop.op_index[op] = i;
        auto ins = fop.snapshot_inputs(op);
        var_bound += ins.end() - ins.begin();
        auto outs = fop.snapshot_outputs(op);
        var_bound += outs.end() - outs.begin();
        for (Var* o : outs) {
            if (o->loop_options) {
                if (fop.loop_options_origin == nullptr)
                    fop.loop_options_origin = &o->loop_options.data();
                else if (fop.loop_options_origin != &o->loop_options.data()) {
                    // merge loop options
                    for (auto& kv : o->loop_options.data())
                        fop.loop_options_merged[kv.first] = kv.second;
                }
            }
            // A var that has to stay in memory is an output of the fused op.
            // The verdict comes from the batch now; it used to be bit 0 of
            // o->custom_data, written there by the executor.
            if (fop.var_stays_in_memory((Node*)o))
                fop._outputs.emplace_back((Node*)o, 0);
        }
    }

    if (fop.loop_options_origin) {
        if (fop.loop_options_merged.size()) {
            // merge loop_options_origin into loop_options_merged
            for (auto& kv : *fop.loop_options_origin)
                fop.loop_options_merged.emplace(kv);
            fop.loop_options_origin = &fop.loop_options_merged;
        }
    } else {
        fop.loop_options_origin = &fop.loop_options_merged;
    }
    fop.loop_options = fop.loop_options_origin;

    if (PREDICT_BRANCH_NOT_TAKEN(fop.outputs().size() == 0)) {
        // This segment was classified with no output that has to stay in
        // memory, so the assertion below is about to fire. Dump the batch
        // verdict and the marks the planner read it out of: an op or var whose
        // tflag is not this batch's stamp means the traversal that built the
        // verdict was looking at a different one.
        auto& tstate = runtime_traversal_state();
        std::ostringstream os;
        os << "fused segment with no in-memory output: ops=" << fop.ops.size()
           << " batch_stamp_wanted=" << fop.batch_stamp_wanted
           << " batch_var_fused=" << (fop.batch_var_fused ? "set" : "null")
           << " stamp_count=" << tstate.stamp_count()
           << " active_epochs=" << tstate.active_epochs();
        for (Op* op : fop.ops) {
            os << "\n  op " << op->name() << " addr=" << (void*)op
               << " tflag=" << op->tflag
               << " batch_stamp=" << op->batch_stamp
               << " outputs=" << op->outputs().size()
               << " holder=" << op->outputs_holder.size()
               << " inputs=" << op->inputs().size();
            for (Var* o : op->outputs()) {
                os << "\n     out tflag=" << o->tflag
                   << " batch_stamp=" << o->batch_stamp
                   << " stays=" << (int)fop.var_stays_in_memory((Node*)o);
                if (fop.batch_var_fused && o->batch_stamp == fop.batch_stamp_wanted) {
                    int idx = o->batch_index_at(fop.batch_stamp_wanted);
                    os << " batch_index=" << idx;
                    if (idx >= 0 && (uint)idx < fop.batch_var_fused->size())
                        os << " var_fused=" << (*fop.batch_var_fused)[idx];
                }
            }
        }
        LOGw << os.str();
    }
    ASSERT(fop.outputs().size());
    LOGvvvv << "set fused output" << fop.outputs();

    fop.var_index.reset(var_bound);
    for (uint fid1 = 0; fid1 < n_ops; fid1++) {
        Op* opi = fop.ops[fid1];
        int iid = 0;
        for (auto& in : fop.snapshot_inputs(opi)) {
            Var* i = in.first;
            auto inserted = fop.var_index.try_emplace(i, (int32)fop.vars.size());
            if (inserted.second) {
                fop.vars.push_back({i, 0});
                fop._inputs.emplace_back((Node*)i);
            }
            if (build_edges && in.second >= 0) {
                int iop_id;
                int iv_id;
                int producer_id = -1;
                pair<Op*, int> producer{nullptr, 0};
                if (n_ops > 1) {
                    producer = fop.snapshot_producer(i);
                    if (producer.first) producer_id = fop.op_index.get(producer.first);
                }
                if (producer_id >= 0) {
                    iop_id = producer_id;
                    iv_id = producer.second;
                } else {
                    iv_id = inserted.first;
                    // add iv_id, prevent iv_id jit key overflow
                    iop_id = n_ops + iv_id;
                }
                fop.edges.emplace_back(iop_id, iv_id, fid1, iid++);
            }
        }
        for (Var* o : fop.snapshot_outputs(opi)) {
            auto inserted = fop.var_index.try_emplace(o, (int32)fop.vars.size());
            if (inserted.second) {
                // intermediate(can fuse) or output
                fop.vars.push_back({o, fop.var_stays_in_memory((Node*)o) ? 2 : 1});
            }
        }
    }
    fop.indices_valid = true;
    fop.edges_valid = build_edges;
    LOGvvvv << "Var info" << fop.vars;
}

void FusedOp::update_ops() { update_ops_impl(*this, false); }
void FusedOp::update_ops_and_edges() { update_ops_impl(*this, true); }


FusedOp::FusedOp() {
    Op::number_of_lived_ops--;
    set_flag(OpFlags::_cpu, 1);
    set_flag(OpFlags::_cuda, 1);
}

FusedOp::FusedOp(const FusedOp& other) {
    float32_precision = other.float32_precision;
    launch_origin = other.launch_origin;
    Op::number_of_lived_ops--;
    set_flag(OpFlags::_cpu, other.flag(OpFlags::_cpu));
    set_flag(OpFlags::_cuda, other.flag(OpFlags::_cuda));
    registered_definition = other.registered_definition;
    registered_op_id = other.registered_op_id;
    ops = other.ops;
    op_index = other.op_index;
    var_index = other.var_index;
    edges = other.edges;
    vars = other.vars;
    loop_options_merged = other.loop_options_merged;
    loop_options_tuned = other.loop_options_tuned;
    // Rebind internal option pointers to this copy's own maps. In parallel
    // compilation the caller reuses one stack FusedOp across segments; shallow
    // copying raw pointers left every queued copy reading the caller's
    // loop_options_merged, so a later segment enabling compile_shapes silently
    // hardcoded shapes into an earlier segment compiled under a shape-agnostic
    // key.
    auto rebind_options = [&](loop_options_t* ptr) -> loop_options_t* {
        if (ptr == &other.loop_options_merged) return &loop_options_merged;
        if (ptr == &other.loop_options_tuned) return &loop_options_tuned;
        return ptr;
    };
    loop_options_origin = rebind_options(other.loop_options_origin);
    loop_options = rebind_options(other.loop_options);
    context = other.context;
    context_owner = other.context_owner;
    indices_valid = other.indices_valid;
    edges_valid = other.edges_valid;
    // Deliberately not copied: it borrows a vector owned by the run_sync frame
    // that made `other`, and the copy is only kept for the compiler threads.
    // Anything that needed the verdict read it in update_ops(), before this.
    batch_var_fused = nullptr;
    batch_plan = nullptr;
    batch_stamp_wanted = 0;
}

FusedOp::~FusedOp() {
    _inputs.clear();
    _outputs.clear();
    Op::number_of_lived_ops++;
}

void FusedOp::infer_shape() {
    for (Op* op : ops) {
        op->init();
    }
}

void FusedOp::statistics(uint64_t& in, uint64_t& out, uint64_t& compute) {
    in = out = compute = 0;
    for (auto& vi : vars) {
        compute = std::max(compute, (uint64_t)vi.var->num);
        if (vi.type == 0) in += vi.var->size;
        if (vi.type == 2) out += vi.var->size;
    }
}

void FusedOp::prepare_fused_key(JK& jk) {
    JT_GBP_SCOPE(gbp_jit_key);
    jk.clear();
    // While no tensor has an explicit placement, every op's requested backend
    // is this thread's execution target -- `graph_placement` has nothing to
    // say -- so it is asked once here, not three calls deep in the fragment of
    // every member and again for the segment.
    const bool uniform = !explicit_tensor_placement_made.load(std::memory_order_relaxed);
    const BackendId requested = uniform ? execution_target_backend() : BackendId::Cpu;
    for (uint i=0; i<ops.size(); i++) {
        Op* op = ops[i];
        jk << "«opkey" << i << JK::val;
        jk << op->name();
        const auto backend = uniform ? op->execution_backend_for(requested) : op->execution_backend();
        if ((backend == BackendId::Cpu || backend == BackendId::Cuda || backend == BackendId::Rocm)
                && ops.size() == 1 && op->is_op(op_ids::array())
                && op->output(0)->num == 1) {
            // ArrayOp's scalar fragment on these backends is just its output dtype.
            jk << "«T:" << op->output(0)->dtype();
        } else {
            op->prepare_fragment_on(jk, backend);
        }
        const auto& identity = op->definition().compile_identity;
        if (!identity.empty()) add_jit_define(jk, "op_definition", i, identity);
    }
    jk << "«JIT:1";
    const bool on_accelerator = uniform
        ? execution_backend_for(requested) != BackendId::Cpu : executes_on_accelerator();
    // SharedReducePass reads the thread split's `rangeN` names, which compiled
    // shapes replace with numbers; a kernel it will rewrite keeps its ranges.
    const bool has_loop_options = !loop_options->empty();
    const int shared_reduce = has_loop_options ? get_loop_option("use_shared_reduce", 1) : 1;
    const bool shared_reduce_runs = shared_reduce != 0
        && (para_opt_level >= 4 || shared_reduce == 2);
    if (on_accelerator && auto_compile_shapes_rank > 0 && !shared_reduce_runs
            && !(has_loop_options && loop_options->count("compile_shapes"))) {
        bool high_rank_strided = false;
        for (auto& vi : vars)
            if (vi.type == 0 && (int)vi.var->shape.size() >= auto_compile_shapes_rank
                    && !vi.var->is_contiguous()) {
                high_rank_strided = true;
                break;
            }
        // Pure elementwise/broadcast CUDA graphs eligible for NVRTC already
        // handle dynamic strided/broadcast shapes with __umulhi fast-divmod
        // and vec4/vec8 vectorization without per-shape nvcc recompilation.
        // Standalone ROCm ContiguousOp on 2/4-byte rank 2..6 tensors dispatches
        // at runtime through try_rocm_contiguous_copy without reading compiled
        // shapes, so specializing shapes only triggers per-seqlen hipcc storms.
        bool rocm_runtime_contiguous = false;
#ifdef IS_ROCM
        if (high_rank_strided && ops.size() == 1
                && ops[0]->is_op(op_ids::contiguous())
                && (uniform ? execution_backend_for(requested) : execution_backend()) == BackendId::Rocm) {
            for (auto& vi : vars) {
                if (vi.type == 0) {
                    int rank = (int)vi.var->shape.size();
                    if (rank > 1 && rank <= 6 && (vi.var->dsize() == 2 || vi.var->dsize() == 4))
                        rocm_runtime_contiguous = true;
                    break;
                }
            }
        }
#endif
        if (high_rank_strided && !rocm_runtime_contiguous && !nvrtc_can_compile(this)) {
            if (loop_options_origin != &loop_options_merged) {
                for (auto& kv : *loop_options_origin) loop_options_merged.emplace(kv);
                loop_options_origin = &loop_options_merged;
            }
            loop_options_merged["compile_shapes"] = 1;
            if (loop_options == &loop_options_tuned) loop_options_tuned["compile_shapes"] = 1;
            else loop_options = loop_options_origin;
        }
    }
    if (!on_accelerator) {
        // only cpu
        jk << "«JIT_cpu:1";
    } else {
        jk << "«JIT_cuda:1";
        add_cuda_math_jit_define(jk);
    }
    jk << "«graph:";
    for (auto& t : edges) {
        uint i,j,k,l;
        std::tie(i,j,k,l) = t;
        // Variable-width edge encoding.
        //
        // i is the producer: an op index for an edge internal to the fusion, or
        // ops.size()+var_index for a var coming from outside it (executor.cc).
        // j is the producer's output slot, k the consumer op index, l its input
        // slot. These four used to be written as hex2/hex1/hex2/hex1 -- 8 bits
        // for the op ids and 4 for the slots -- so a fusion holding more than
        // 255 ops plus external input vars wrapped: two structurally different
        // fusions produced the same jit key, the kernel cache lookup hit, and an
        // unrelated compiled kernel ran, giving a silently wrong result. That
        // was not a theoretical limit: F.interpolate(mode="bicubic") builds a
        // fusion of 292 ops over 296 vars, whose edge ids reach 462.
        //
        // JK::hex is variable length with no leading zeros, and '.' and ',' are
        // outside the hex alphabet, so each field is the maximal run of hex
        // digits between two delimiters and each edge the run between two
        // commas. The encoding is therefore injective for any field width: two
        // different edge sequences cannot produce the same string. ('«' must not
        // be used as a delimiter here -- it separates jit key entries.)
        jk << JK::hex(i) << '.' << JK::hex(j) << '.'
           << JK::hex(k) << '.' << JK::hex(l) << ',';
    }
    jk << "«var_info:" << JK::val;
    bool use_int64_t = false;
    for (auto& vi : vars) {
        // Rank can exceed one hex digit, so each entry is delimited.
        jk << JK::hex(vi.type) << JK::hex(vi.var->shape.size()) << ',';
        if (vi.var->num >= std::numeric_limits<int32_t>::max()
                || (vi.type != 1 && vi.var->storage_strides.size() && vi.var->num
                    && vi.var->storage_span_bytes() / vi.var->dsize() >= std::numeric_limits<int32_t>::max()))
            use_int64_t = true;
    }
    if (use_int64_t)
        jk << "«index_t:int64";
    else
        jk << "«index_t:int32";
    if (loop_options->size()) {
        if (get_loop_option("compile_shapes")) {
            jk << "«shapes:";
            for (auto& vi : vars) {
                jk << '[';
                for (auto a : vi.var->shape)
                    jk << a << ',';
                jk << "],";
            }
        }
        jk << "«choices:";
        // Every option, including the ones whose name starts with '_'.
        //
        // Those used to be skipped, which made two configurations that differ
        // only in an underscore-prefixed option share one compiled product --
        // and the key is the only thing that decides that. Nothing reads such
        // an option today, so nothing needed the exemption; the cost of the
        // exemption was that the day something did, the wrong kernel would run
        // and nothing would say so. (The other half of the plan's remedy,
        // refusing them where they are set, is not enough on its own: the
        // tuners write straight into `loop_options_tuned`, which no setter
        // sees.)
        for (auto& kv : *loop_options) {
            if (kv.first.size())
                jk << kv.first << ':' << kv.second << ',';
        }
    }
    jk.finilize();
}

void FusedOp::execute_fused_prepared(JK& jk) {
    // Always clear any prior segment's resolved context on this reused FusedOp
    // before executing so Tier-0 cannot leave a stale context_owner behind.
    context_owner.reset();
    context = nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(jit_tier_mode() == 0) && tier0_try_execute_fused(this, jk))
        return;
    if (jit_fused_ops.find_copy(jk.to_cstring(), (size_t)jk.size, context_owner)
            && (use_nvrtc || !context_owner->nvrtc_kernel)) {
        // Take a reference under the cache lock, not a bare pointer: the cache
        // is bounded, and concurrent inserts or relay compiles may rehash or
        // evict entries.
        context = context_owner.get();
        if (PREDICT_BRANCH_NOT_TAKEN(profiler_enable)) {
            // Own the key before running: relay ops may overwrite `jk`.
            string jit_key = jk.to_string();
            LOGvvv <<  "Jit fused op key found:" << jit_key << "jit op entry:" << (void*)context;
            Profiler::record_and_run(context->entry, this, jit_key.c_str());
            return;
        }
        LOGvvv <<  "Jit fused op key found:" << jk.to_cstring() << "jit op entry:" << (void*)context;
        // This used to also do `context->vrm.fop = this`, repointing the
        // cached context at the current stack FusedOp on every hit. That was
        // the only thing keeping that field from being read stale, and it
        // dangled again the moment run_sync returned. Nothing needs it: the
        // relay manager takes the FusedOp as an argument now.
        context->entry(this);
        return;
    }
    if (tier0_try_execute_fused(this, jk))
        return;
    // NVRTC can compile and execute the miss without reaching OpCompiler.
    LOGvv << "Jit op key not found:" << jk.to_cstring();
    if (nvrtc_try_compile_and_run(this, jk))
        return;
    string jit_key = jk.to_string();
    // compile JIT op
    context_owner = std::make_shared<FusedOpContext>();
    context = context_owner.get();
    context->setup(this);
    string prev_jit_key = jit_key;
    context->entry = OpCompiler::do_compile(this);
    string new_jit_key = get_jit_key(jk);
    // A shape-specialized kernel must never be indexed under a shape-agnostic
    // key, or any later call with a different shape will reuse the hardcoded
    // bounds and read/write out of bounds.
    const bool new_compiled_shapes = get_loop_option("compile_shapes") != 0;
    const bool prev_had_shapes = prev_jit_key.find("«shapes:") != string::npos;
    CHECK(!new_compiled_shapes || prev_had_shapes)
        << "Shape-specialized fused kernel cannot be cached under a shape-agnostic key";
    // Thread-safe locked writes (background Tier-1 promotion may insert concurrently).
    jit_fused_ops.set(prev_jit_key, context_owner);
    jit_fused_ops.set(new_jit_key, context_owner);
    jit_key_mapper.set(prev_jit_key, new_jit_key);
    LOGvv << "Get jit op entry:" << (void*)(context->entry);
    Profiler::record_and_run(context->entry, this, new_jit_key.c_str());
}

void FusedOpContext::setup(FusedOp* fop) {
    // Copies the numbering out of `fop`; keeps no reference to it.
    node_id.clear();
    for (int i=0; i<fop->ops.size(); i++)
        node_id[fop->ops[i]] = i;
    for (int i=0; i<fop->vars.size(); i++)
        node_id[fop->vars[i].var] = i;
}

int FusedOp::get_node_id(Node* node) {
    ASSERT(context);
    return context->node_id.at(node);
}

int FusedOp::has(Node* node) {
    ASSERT(context);
    return context->node_id.count(node);
}


namespace {

static constexpr size_t kMaxFusedKernelCacheBytes = 16ull * 1024 * 1024;
static constexpr size_t kMaxCachedFusedOps = 256;

struct FusedKernelKey {
    FusedKernelHeader hdr;
    vector<PackedOpKey> ops;
    vector<uint16_t> var_type_rank;
    vector<uint32_t> edges_flat;

    bool operator==(const FusedKernelKey& o) const noexcept {
        if (!(hdr == o.hdr)) return false;
        if (ops.size() != o.ops.size()
                || var_type_rank.size() != o.var_type_rank.size()
                || edges_flat.size() != o.edges_flat.size())
            return false;
        if (!ops.empty() && std::memcmp(ops.data(), o.ops.data(), ops.size() * sizeof(PackedOpKey)) != 0)
            return false;
        if (!var_type_rank.empty() && std::memcmp(var_type_rank.data(), o.var_type_rank.data(), var_type_rank.size() * sizeof(uint16_t)) != 0)
            return false;
        if (!edges_flat.empty() && std::memcmp(edges_flat.data(), o.edges_flat.data(), edges_flat.size() * sizeof(uint32_t)) != 0)
            return false;
        return true;
    }

    size_t approx_bytes() const noexcept {
        return sizeof(FusedKernelKey)
            + (ops.capacity() ? ops.capacity() * sizeof(PackedOpKey) + 32u : 0u)
            + (var_type_rank.capacity() ? var_type_rank.capacity() * sizeof(uint16_t) + 32u : 0u)
            + (edges_flat.capacity() ? edges_flat.capacity() * sizeof(uint32_t) + 32u : 0u);
    }
};

static inline uint64_t fk_hash_mix(uint64_t h, const void* raw, size_t len) noexcept {
    const uint64_t m = 0xc6a4a7935bd1e995ULL;
    const int r = 47;
    h ^= uint64_t(len) * m;
    const char* p = static_cast<const char*>(raw);
    const char* end = p + (len & ~size_t(7));
    while (p != end) {
        uint64_t k;
        std::memcpy(&k, p, sizeof(k));
        p += 8;
        k *= m;
        k ^= k >> r;
        k *= m;
        h ^= k;
        h *= m;
    }
    const unsigned char* tail = reinterpret_cast<const unsigned char*>(p);
    switch (len & 7) {
        case 7: h ^= uint64_t(tail[6]) << 48; // fallthrough
        case 6: h ^= uint64_t(tail[5]) << 40; // fallthrough
        case 5: h ^= uint64_t(tail[4]) << 32; // fallthrough
        case 4: h ^= uint64_t(tail[3]) << 24; // fallthrough
        case 3: h ^= uint64_t(tail[2]) << 16; // fallthrough
        case 2: h ^= uint64_t(tail[1]) << 8;  // fallthrough
        case 1: h ^= uint64_t(tail[0]);
                h *= m;
        default: break;
    }
    h ^= h >> r;
    h *= m;
    h ^= h >> r;
    return h;
}

static inline uint64_t hash_fused_kernel_key(const FusedKernelKey& k) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = fk_hash_mix(h, &k.hdr, sizeof(FusedKernelHeader));
    if (!k.ops.empty())
        h = fk_hash_mix(h, k.ops.data(), k.ops.size() * sizeof(PackedOpKey));
    if (!k.var_type_rank.empty())
        h = fk_hash_mix(h, k.var_type_rank.data(), k.var_type_rank.size() * sizeof(uint16_t));
    if (!k.edges_flat.empty())
        h = fk_hash_mix(h, k.edges_flat.data(), k.edges_flat.size() * sizeof(uint32_t));
    return h;
}

// Bounded O(1) LRU open-addressing cache: FusedKernelKey -> weak_ptr<FusedOpContext>.
// Leaf lock only -- zero Var*/Op*/Node* retention, zero extra VRAM/lifetime.
struct FusedKernelCache {
    struct Entry {
        FusedKernelKey key;
        std::weak_ptr<FusedOpContext> ctx_weak;
        uint64_t hash = 0;
        size_t bytes = 0;
        int32_t prev = -1;
        int32_t next = -1;
    };
    struct Bucket {
        uint64_t hash = 0;
        int32_t idx = -1;
    };
    static constexpr int32_t kEmpty = -1;

    std::mutex mu;
    vector<Entry> entries;
    vector<Bucket> buckets;
    int32_t head = -1;
    int32_t tail = -1;
    size_t total_bytes = 0;

    static FusedKernelCache& instance() {
        static auto* cache = new FusedKernelCache();
        return *cache;
    }

    inline size_t max_entries() const noexcept {
        int lim = fused_kernel_cache_size.load(std::memory_order_relaxed); return lim > 0 ? (size_t)lim : 1;
    }

    inline int32_t find_index_unlocked(const FusedKernelKey& key, uint64_t h) const noexcept {
        const size_t cap = buckets.size();
        if (!cap) return kEmpty;
        const size_t mask = cap - 1;
        size_t pos = (size_t)h & mask;
        for (;;) {
            const Bucket& b = buckets[pos];
            if (b.idx == kEmpty) return kEmpty;
            if (b.hash == h && entries[b.idx].key == key)
                return b.idx;
            pos = (pos + 1) & mask;
        }
    }

    inline void unlink_unlocked(int32_t idx) noexcept {
        int32_t p = entries[idx].prev;
        int32_t n = entries[idx].next;
        if (p >= 0) entries[p].next = n; else head = n;
        if (n >= 0) entries[n].prev = p; else tail = p;
        entries[idx].prev = -1;
        entries[idx].next = -1;
    }

    inline void push_front_unlocked(int32_t idx) noexcept {
        entries[idx].prev = -1;
        entries[idx].next = head;
        if (head >= 0) entries[head].prev = idx; else tail = idx;
        head = idx;
    }

    inline void touch_unlocked(int32_t idx) noexcept {
        if (idx == head) return;
        unlink_unlocked(idx);
        push_front_unlocked(idx);
    }

    inline void insert_bucket_unlocked(uint64_t h, int32_t idx) noexcept {
        const size_t mask = buckets.size() - 1;
        size_t pos = (size_t)h & mask;
        while (buckets[pos].idx != kEmpty) pos = (pos + 1) & mask;
        buckets[pos].hash = h;
        buckets[pos].idx = idx;
    }

    void rehash_unlocked(size_t new_cap) {
        vector<Bucket> new_buckets(new_cap, Bucket{0, kEmpty});
        const size_t mask = new_cap - 1;
        for (int32_t i = 0; i < (int32_t)entries.size(); ++i) {
            size_t pos = (size_t)entries[i].hash & mask;
            while (new_buckets[pos].idx != kEmpty) pos = (pos + 1) & mask;
            new_buckets[pos].hash = entries[i].hash;
            new_buckets[pos].idx = i;
        }
        buckets.swap(new_buckets);
    }

    void erase_bucket_unlocked(uint64_t h, int32_t idx) noexcept {
        const size_t mask = buckets.size() - 1;
        size_t pos = (size_t)h & mask;
        while (buckets[pos].idx != idx) pos = (pos + 1) & mask;
        size_t hole = pos;
        size_t cur = (hole + 1) & mask;
        while (buckets[cur].idx != kEmpty) {
            size_t ideal = (size_t)buckets[cur].hash & mask;
            if (((hole - ideal) & mask) < ((cur - ideal) & mask)) {
                buckets[hole] = buckets[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        buckets[hole].idx = kEmpty;
        buckets[hole].hash = 0;
    }

    void update_bucket_idx_unlocked(uint64_t h, int32_t old_idx, int32_t new_idx) noexcept {
        const size_t mask = buckets.size() - 1;
        size_t pos = (size_t)h & mask;
        while (buckets[pos].idx != old_idx) pos = (pos + 1) & mask;
        buckets[pos].idx = new_idx;
    }

    void evict_lru_one_unlocked() {
        if (tail < 0) return;
        int32_t victim = tail;
        unlink_unlocked(victim);
        erase_bucket_unlocked(entries[victim].hash, victim);
        total_bytes -= entries[victim].bytes;
        int32_t last = (int32_t)entries.size() - 1;
        if (victim != last) {
            entries[victim] = std::move(entries[last]);
            if (entries[victim].prev >= 0) entries[entries[victim].prev].next = victim;
            else head = victim;
            if (entries[victim].next >= 0) entries[entries[victim].next].prev = victim;
            else tail = victim;
            update_bucket_idx_unlocked(entries[victim].hash, last, victim);
        }
        entries.pop_back();
    }

    shared_ptr<FusedOpContext> lookup(const FusedKernelKey& key, uint64_t h) {
        std::lock_guard<std::mutex> lock(mu);
        int32_t idx = find_index_unlocked(key, h);
        if (idx == kEmpty) return nullptr;
        auto ctx = entries[idx].ctx_weak.lock();
        if (!ctx) return nullptr;
        touch_unlocked(idx);
        return ctx;
    }

    inline size_t effective_bytes_unlocked() const noexcept {
        return total_bytes
            + (entries.capacity() ? entries.capacity() * sizeof(Entry) + 32u : 0u)
            + (buckets.capacity() ? buckets.capacity() * sizeof(Bucket) + 32u : 0u);
    }

    void shrink_tables_if_oversized_unlocked() noexcept {
        if (entries.empty()) {
            vector<Entry>().swap(entries);
            vector<Bucket>().swap(buckets);
            head = tail = -1;
            return;
        }
        if (buckets.size() > 256 && entries.size() * 8 < buckets.size()) {
            size_t new_cap = 128;
            while (entries.size() * 2 > new_cap) new_cap *= 2;
            try {
                rehash_unlocked(new_cap);
                entries.shrink_to_fit();
            } catch (const std::bad_alloc&) {
                // Optional compaction failed: retain existing valid table intact.
            }
        }
    }

    void enforce_limits_unlocked() noexcept {
        const size_t limit = max_entries();
        bool evicted = false;
        while (!entries.empty()
                && (entries.size() > limit
                    || effective_bytes_unlocked() > kMaxFusedKernelCacheBytes)) {
            evict_lru_one_unlocked();
            evicted = true;
        }
        if (evicted) shrink_tables_if_oversized_unlocked();
    }

    void insert(const FusedKernelKey& key_in, uint64_t h, const shared_ptr<FusedOpContext>& ctx) {
        FusedKernelKey key = key_in;
        key.ops.shrink_to_fit();
        key.var_type_rank.shrink_to_fit();
        key.edges_flat.shrink_to_fit();
        const size_t bytes = key.approx_bytes() + sizeof(Entry);
        if (bytes > kMaxFusedKernelCacheBytes) return;
        std::lock_guard<std::mutex> lock(mu);
        const size_t limit = max_entries();
        int32_t idx = find_index_unlocked(key, h);
        if (idx != kEmpty) {
            entries[idx].ctx_weak = ctx;
            touch_unlocked(idx);
            enforce_limits_unlocked();
            return;
        }
        while (!entries.empty()
                && (entries.size() >= limit
                    || effective_bytes_unlocked() + bytes > kMaxFusedKernelCacheBytes))
            evict_lru_one_unlocked();
        if (buckets.empty() || (entries.size() + 1) * 2 > buckets.size()) {
            size_t new_cap = buckets.empty() ? 128 : buckets.size() * 2;
            while ((entries.size() + 1) * 2 > new_cap) new_cap *= 2;
            rehash_unlocked(new_cap);
        }
        if (effective_bytes_unlocked() + bytes > kMaxFusedKernelCacheBytes) {
            while (!entries.empty() && effective_bytes_unlocked() + bytes > kMaxFusedKernelCacheBytes)
                evict_lru_one_unlocked();
            if (effective_bytes_unlocked() + bytes > kMaxFusedKernelCacheBytes) return;
        }
        idx = (int32_t)entries.size();
        entries.push_back(Entry{std::move(key), ctx, h, bytes, -1, -1});
        total_bytes += bytes;
        insert_bucket_unlocked(h, idx);
        push_front_unlocked(idx);
        // Enforce strict cap AFTER entries.push_back() capacity growth too.
        enforce_limits_unlocked();
    }

    void trim_to_limits() {
        std::lock_guard<std::mutex> lock(mu);
        enforce_limits_unlocked();
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mu);
        return entries.size();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu);
        vector<Entry>().swap(entries);
        vector<Bucket>().swap(buckets);
        head = tail = -1;
        total_bytes = 0;
    }
};

static inline uint8_t current_cuda_math_tag_checked() noexcept {
    const string& m = runtime_flag_cuda_kernel_math();
    if (m == "strict") return 1;
    if (m == "fast") return 2;
    if (m == "backend") return 3;
    if (m == "default") return 4;
    return 255;
}

// Classifies a loop_options map into a collision-free compact tag for common
// runtime-generated single-option maps (e.g. BinaryOp scalar/comparison
// "FLAGS: -O3 ":1 and high-rank FuseTransposeOp "max_parallel_depth":D).
// Any custom option, compile_shapes, or multi-entry map returns 255 -> bypass.
static inline uint8_t classify_loop_options(const loop_options_t* opts) noexcept {
    if (!opts || opts->empty()) return 0;
    if (opts->size() == 1) {
        const auto& kv = *opts->begin();
        if (kv.second == 1 && kv.first == "FLAGS: -O3 ") return 1;
        if (kv.first == "max_parallel_depth" && kv.second >= 1 && kv.second <= 32)
            return (uint8_t)(16 + kv.second);
    }
    return 255;
}

static inline bool pack_single_op_key(
        Op* op,
        BackendId seg_backend,
        bool uniform_backend,
        BackendId requested_backend,
        PackedOpKey& out) noexcept {
    if (PREDICT_BRANCH_NOT_TAKEN(!op->definition().compile_identity.empty()))
        return false;
    const BackendId ob = uniform_backend
        ? op->execution_backend_for(requested_backend)
        : op->execution_backend();
    if (PREDICT_BRANCH_NOT_TAKEN(ob != seg_backend))
        return false;

    static const OpId kUnary = op_ids::unary();
    static const OpId kBinary = op_ids::binary();
    static const OpId kTernary = get_op_id("ternary");
    static const OpId kBcast = op_ids::broadcast_to();
    static const OpId kReduce = op_ids::reduce();
    static const OpId kArray = op_ids::array();
    static const OpId kContig = op_ids::contiguous();
    static const OpId kFuseTrans = get_op_id("fuse_transpose");
    static const OpId kIndex = get_op_id("index");
    static const OpId kSafeClip = get_op_id("safe_clip");

    const OpId tid = op->type_id();
    out = PackedOpKey{};
    if (tid == kBinary) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (PREDICT_BRANCH_NOT_TAKEN(bop->layout_value != 0)) return false;
        const size_t dim = bop->z->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        const bool xs = !bop->x->is_contiguous();
        const bool ys = !bop->y->is_contiguous();
        out.kind = 2;
        out.dim = (uint8_t)dim;
        out.flags = (uint8_t)((xs ? 1 : 0) | (ys ? 2 : 0));
        out.op_ns = bop->ns.data;
        out.dt0 = bop->x->dtype().data;
        out.dt1 = bop->y->dtype().data;
        out.dt2 = bop->z->dtype().data;
        out.mask0 = xs ? bop->x->stride_pattern() : 0u;
        out.mask1 = ys ? bop->y->stride_pattern() : 0u;
        return true;
    }
    if (tid == kUnary) {
        auto* uop = static_cast<UnaryOp*>(op);
        if (PREDICT_BRANCH_NOT_TAKEN(uop->layout_value != 0)) return false;
        const size_t dim = uop->x->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        const bool strided = !uop->x->is_contiguous();
        out.kind = 1;
        out.dim = (uint8_t)dim;
        out.flags = strided ? 1 : 0;
        out.op_ns = uop->ns.data;
        out.dt0 = uop->x->dtype().data;
        out.dt1 = uop->y->dtype().data;
        out.mask0 = strided ? uop->x->stride_pattern() : 0u;
        return true;
    }
    if (tid == kBcast) {
        auto* bc = static_cast<BroadcastToOp*>(op);
        if (PREDICT_BRANCH_NOT_TAKEN(bc->expand_is_view)) return false;
        const size_t dim = bc->z->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        out.kind = 4;
        out.dim = (uint8_t)dim;
        out.dt0 = bc->x->dtype().data;
        out.mask0 = bc->bcast_mask;
        return true;
    }
    if (tid == kReduce) {
        auto* rop = static_cast<ReduceOp*>(op);
        const size_t dim = rop->x->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        const bool empty_mean = (rop->x->num == 0 && rop->ns == ns_mean);
        const bool xstrided = !rop->x->is_contiguous();
        out.kind = 5;
        out.dim = (uint8_t)dim;
        out.flags = (uint8_t)((empty_mean ? 1 : 0) | (xstrided ? 2 : 0));
        out.op_ns = rop->ns.data;
        out.dt0 = rop->x->dtype().data;
        out.dt1 = rop->y->dtype().data;
        out.mask0 = rop->reduce_mask;
        return true;
    }
    if (tid == kArray) {
        auto* aop = static_cast<ArrayOp*>(op);
        if (PREDICT_BRANCH_NOT_TAKEN(aop->output->num != 1)) return false;
        out.kind = 6;
        out.flags = 1;
        out.dt0 = aop->output->dtype().data;
        return true;
    }
    if (tid == kTernary) {
        auto* top = static_cast<TernaryOp*>(op);
        const size_t dim = top->z->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        const bool cs = !top->cond->is_contiguous();
        const bool xs = !top->x->is_contiguous();
        const bool ys = !top->y->is_contiguous();
        out.kind = 3;
        out.dim = (uint8_t)dim;
        out.flags = (uint8_t)((cs ? 1 : 0) | (xs ? 2 : 0) | (ys ? 4 : 0));
        out.dt0 = top->cond->dtype().data;
        out.dt1 = top->x->dtype().data;
        out.dt2 = top->y->dtype().data;
        out.dt3 = top->z->dtype().data;
        out.mask0 = cs ? top->cond->stride_pattern() : 0u;
        out.mask1 = xs ? top->x->stride_pattern() : 0u;
        out.mask2 = ys ? top->y->stride_pattern() : 0u;
        return true;
    }
    if (tid == kContig) {
        auto* cop = static_cast<ContiguousOp*>(op);
        const size_t dim = cop->x->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255 || cop->cuda_copy_width < 0)) return false;
        out.kind = 7;
        out.dim = (uint8_t)dim;
        out.dt0 = cop->x->dtype().data;
        out.mask0 = cop->x->stride_pattern();
        out.mask1 = (uint32_t)cop->cuda_copy_width;
        return true;
    }
    if (tid == kFuseTrans) {
        auto* ftop = static_cast<FuseTransposeOp*>(op);
        const size_t dim = ftop->axes.size();
        if (PREDICT_BRANCH_NOT_TAKEN(dim > 255)) return false;
        out.kind = 8;
        out.dim = (uint8_t)dim;
        out.flags = (op->type() == OpType::broadcast) ? 1 : 0;
        out.dt0 = ftop->x->dtype().data;
        return true;
    }
    if (tid == kIndex) {
        auto* iop = static_cast<IndexOp*>(op);
        if (PREDICT_BRANCH_NOT_TAKEN(!iop->x || !iop->x[0])) return false;
        const size_t xdim = iop->x[0]->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(xdim > 255 || iop->dim < 0 || iop->dim > 255)) return false;
        out.kind = 9;
        out.dim = (uint8_t)xdim;
        out.dt0 = iop->x[0]->dtype().data;
        out.mask0 = (uint32_t)iop->dim;
        return true;
    }
    if (tid == kSafeClip) {
        auto* sop = static_cast<SafeClipOp*>(op);
        out.kind = 10;
        out.dt0 = sop->x->dtype().data;
        return true;
    }
    return false;
}

static inline bool build_fused_kernel_key(
        const FusedOp& fop,
        BackendId seg_backend,
        bool uniform_backend,
        BackendId requested_backend,
        const vector<std::tuple<uint,uint,uint,uint>>& edges_src,
        FusedKernelKey& key) {
    if (!exec_plan_cache_enable.load(std::memory_order_relaxed) || profiler_enable || jit_search_kernel
            || jit_tier_mode() == 0 || fop.ops.empty()
            || fop.ops.size() > kMaxCachedFusedOps)
        return false;
    if (seg_backend != BackendId::Cpu && seg_backend != BackendId::Cuda && seg_backend != BackendId::Rocm)
        return false;
    const uint8_t loop_opt_tag = classify_loop_options(fop.loop_options);
    if (PREDICT_BRANCH_NOT_TAKEN(loop_opt_tag == 255))
        return false;

    const bool on_accel = (seg_backend != BackendId::Cpu);
    uint8_t math_tag = 0;
    if (on_accel) {
        math_tag = current_cuda_math_tag_checked();
        if (math_tag == 255) return false;
    }
    const uint8_t nvrtc_flag = (on_accel && use_nvrtc != 0) ? 1 : 0;
    const bool check_high_rank = on_accel && auto_compile_shapes_rank > 0 && !(para_opt_level >= 4);

    const size_t n_vars = fop.vars.size();
    if (n_vars > 65535) return false;
    key.var_type_rank.resize(n_vars);
    uint8_t use_int64 = 0;
    for (size_t k = 0; k < n_vars; ++k) {
        const auto& vi = fop.vars[k];
        const size_t r = vi.var->shape.size();
        if (PREDICT_BRANCH_NOT_TAKEN(r > 255)) return false;
        if (PREDICT_BRANCH_NOT_TAKEN(check_high_rank && vi.type == 0
                && (int)r >= auto_compile_shapes_rank && !vi.var->is_contiguous()))
            return false;
        key.var_type_rank[k] = (uint16_t)(((uint16_t)vi.type << 8) | (uint16_t)r);
        if (PREDICT_BRANCH_NOT_TAKEN(vi.var->num >= std::numeric_limits<int32_t>::max()
                || (vi.type != 1 && vi.var->storage_strides.size() && vi.var->num
                    && vi.var->storage_span_bytes() / vi.var->dsize() >= std::numeric_limits<int32_t>::max())))
            use_int64 = 1;
    }

    const size_t n_ops = fop.ops.size();
    key.ops.resize(n_ops);
    for (size_t i = 0; i < n_ops; ++i) {
        if (!pack_single_op_key(fop.ops[i], seg_backend, uniform_backend, requested_backend, key.ops[i]))
            return false;
    }

    const size_t n_edges = edges_src.size();
    key.edges_flat.resize(n_edges * 4);
    for (size_t e = 0; e < n_edges; ++e) {
        uint i, j, k, l;
        std::tie(i, j, k, l) = edges_src[e];
        key.edges_flat[e * 4 + 0] = i;
        key.edges_flat[e * 4 + 1] = j;
        key.edges_flat[e * 4 + 2] = k;
        key.edges_flat[e * 4 + 3] = l;
    }

    FusedKernelHeader hdr;
    hdr.on_accelerator = static_cast<uint8_t>(seg_backend);
    hdr.cuda_math_tag = math_tag;
    hdr.use_int64_t = use_int64;
    hdr.use_nvrtc_flag = nvrtc_flag;
    hdr.loop_opt_tag = loop_opt_tag;
    hdr.n_ops = (uint16_t)n_ops;
    hdr.n_vars = (uint16_t)n_vars;
    hdr.n_edges = (uint32_t)n_edges;
    key.hdr = hdr;
    return true;
}

} // namespace

size_t fused_kernel_cache_entry_count() noexcept {
    return FusedKernelCache::instance().size();
}

void fused_kernel_cache_clear() {
    FusedKernelCache::instance().clear();
}

void fused_kernel_cache_trim() {
    FusedKernelCache::instance().trim_to_limits();
}

void FusedOp::ensure_indices() {
    if (indices_valid) return;
    const uint n_ops = ops.size();
    op_index.reset(n_ops);
    for (uint i = 0; i < n_ops; ++i) op_index[ops[i]] = (int32)i;
    const uint n_vars = vars.size();
    var_index.reset(n_vars);
    for (uint i = 0; i < n_vars; ++i) var_index[vars[i].var] = (int32)i;
    indices_valid = true;
}

bool FusedOp::load_from_wire(const ExecPlan& plan, const CachedSegmentWire& wire) {
    if (!wire.is_fused_segment || wire.output_edge_indices.empty())
        return false;
    loop_options_t* single_opt_ptr = nullptr;
    uint8_t opt_tag = 0;
    for (uint32_t oe : wire.all_out_edge_indices) {
        auto& lo = plan.op_outputs[oe]->loop_options;
        if (PREDICT_BRANCH_NOT_TAKEN(lo)) {
            loop_options_t& m = lo.data();
            if (m.empty()) continue;
            uint8_t t = classify_loop_options(&m);
            if (PREDICT_BRANCH_NOT_TAKEN(t == 255))
                return false;
            if (opt_tag == 0) {
                opt_tag = t;
                single_opt_ptr = &m;
            } else if (PREDICT_BRANCH_NOT_TAKEN(opt_tag != t)) {
                return false;
            }
        }
    }
    const int n_ops = wire.rr - wire.ll;
    ops.resize(n_ops);
    for (int i = 0; i < n_ops; ++i)
        ops[i] = plan.ops[plan.fuse_ops[wire.ll + i]];
    if (n_ops) {
        float32_precision = ops.back()->float32_precision;
        launch_origin = ops.back()->launch_origin;
    }
    if (!loop_options_merged.empty()) loop_options_merged.clear();
    if (!loop_options_tuned.empty()) loop_options_tuned.clear();
    loop_options = loop_options_origin = single_opt_ptr ? single_opt_ptr : &loop_options_merged;
    context_owner.reset();
    context = nullptr;
    streamed_inputs = 0;

    _outputs.clear();
    for (uint32_t oe : wire.output_edge_indices)
        _outputs.emplace_back((Node*)plan.op_outputs[oe], 0);
    _inputs.clear();
    for (uint32_t ie : wire.input_edge_indices)
        _inputs.emplace_back((Node*)plan.op_inputs[ie].first);
    vars.resize(wire.vars_plan.size());
    for (size_t k = 0; k < wire.vars_plan.size(); ++k) {
        const auto& ref = wire.vars_plan[k];
        Var* v = ref.from_input ? plan.op_inputs[ref.edge_idx].first
                                : plan.op_outputs[ref.edge_idx];
        vars[k] = VarInfo{v, (int)ref.var_type};
    }
    edges.clear();
    indices_valid = false;
    edges_valid = false;
    exec_plan_cache_note_seg_wire_hit();
    return true;
}

bool FusedOp::try_resolve_cached_kernel(
        BackendId seg_backend, bool uniform_backend, BackendId requested_backend,
        CachedExecPlan* cached_plan, size_t rid, const CachedSegmentWire* wire) {
    if (!exec_plan_cache_enable.load(std::memory_order_relaxed) || profiler_enable || jit_search_kernel
            || jit_tier_mode() == 0 || ops.empty() || ops.size() > kMaxCachedFusedOps)
        return false;
    // Neither structured cache includes the fused definition's generation.
    // A replacement needs the full key, as does a request to log cache hits.
    if (PREDICT_BRANCH_NOT_TAKEN(!definition().compile_identity.empty()) || V_ON(100))
        return false;
    if (seg_backend != BackendId::Cpu && seg_backend != BackendId::Cuda && seg_backend != BackendId::Rocm)
        return false;
    const uint8_t loop_opt_tag = classify_loop_options(loop_options);
    if (PREDICT_BRANCH_NOT_TAKEN(loop_opt_tag == 255))
        return false;

    const bool on_accel = (seg_backend != BackendId::Cpu);
    uint8_t math_tag = 0;
    if (on_accel) {
        math_tag = current_cuda_math_tag_checked();
        if (math_tag == 255) return false;
    }
    const uint8_t nvrtc_flag = (on_accel && use_nvrtc != 0) ? 1 : 0;
    const bool check_high_rank = on_accel && auto_compile_shapes_rank > 0 && !(para_opt_level >= 4);

    // Tier 2A: Zero-hash, zero-lock inline per-segment slot on CachedExecPlan.
    if (cached_plan && wire) {
        auto sk = cached_plan->load_seg_kernel(rid);
        if (sk && sk->hdr.on_accelerator == static_cast<uint8_t>(seg_backend)
                && sk->hdr.cuda_math_tag == math_tag
                && sk->hdr.use_nvrtc_flag == nvrtc_flag
                && sk->hdr.loop_opt_tag == loop_opt_tag
                && sk->hdr.n_ops == ops.size()
                && sk->hdr.n_vars == vars.size()) {
            auto ctx = sk->ctx_weak.lock();
            if (ctx) {
                bool match = true;
                uint8_t use_int64 = 0;
                for (size_t k = 0; k < vars.size(); ++k) {
                    const auto& vi = vars[k];
                    const size_t r = vi.var->shape.size();
                    if (r != (size_t)sk->var_ranks[k]) { match = false; break; }
                    if (PREDICT_BRANCH_NOT_TAKEN(check_high_rank && vi.type == 0
                            && (int)r >= auto_compile_shapes_rank && !vi.var->is_contiguous())) {
                        match = false;
                        break;
                    }
                    if (PREDICT_BRANCH_NOT_TAKEN(vi.var->num >= std::numeric_limits<int32_t>::max()
                            || (vi.type != 1 && vi.var->storage_strides.size() && vi.var->num
                                && vi.var->storage_span_bytes() / vi.var->dsize() >= std::numeric_limits<int32_t>::max())))
                        use_int64 = 1;
                }
                if (match && use_int64 == sk->hdr.use_int64_t) {
                    for (size_t i = 0; i < ops.size(); ++i) {
                        PackedOpKey tmp;
                        if (!pack_single_op_key(ops[i], seg_backend, uniform_backend, requested_backend, tmp)
                                || std::memcmp(&tmp, &sk->ops[i], sizeof(PackedOpKey)) != 0) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        context_owner = std::move(ctx);
                        context = context_owner.get();
                        exec_plan_cache_note_seg_kernel_inline_hit();
                        return true;
                    }
                }
            }
        }
    }

    // Tier 2B: Standalone bounded structural kernel table (serves dynamic graphs
    // and first-time population of CachedExecPlan inline slots).
    try {
        const auto& edges_src = (wire && !edges_valid) ? wire->edges_plan : edges;
        thread_local FusedKernelKey tl_key;
        if (!build_fused_kernel_key(*this, seg_backend, uniform_backend, requested_backend, edges_src, tl_key))
            return false;
        const uint64_t h = hash_fused_kernel_key(tl_key);
        auto ctx = FusedKernelCache::instance().lookup(tl_key, h);
        if (!ctx) {
            exec_plan_cache_note_seg_kernel_miss();
            return false;
        }
        if (cached_plan && wire) {
            auto sk = std::make_shared<CachedSegmentKernel>();
            sk->hdr = tl_key.hdr;
            sk->ops = tl_key.ops;
            sk->ops.shrink_to_fit();
            sk->var_ranks.resize(vars.size());
            for (size_t k = 0; k < vars.size(); ++k)
                sk->var_ranks[k] = (uint8_t)vars[k].var->shape.size();
            sk->var_ranks.shrink_to_fit();
            sk->ctx_weak = ctx;
            sk->approx_bytes = sk->compute_approx_bytes();
            const size_t new_b = sk->approx_bytes;
            auto delta = cached_plan->swap_seg_kernel(rid, std::move(sk), new_b);
            exec_plan_cache_account_inline_kernel_bytes(cached_plan, delta.first, delta.second);
        }
        context_owner = std::move(ctx);
        context = context_owner.get();
        exec_plan_cache_note_seg_kernel_table_hit();
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

void FusedOp::store_resolved_kernel(
        BackendId seg_backend, bool uniform_backend, BackendId requested_backend,
        CachedExecPlan* cached_plan, size_t rid, const CachedSegmentWire* wire) {
    if (!context_owner || context != context_owner.get()) return;
    if (PREDICT_BRANCH_NOT_TAKEN(!definition().compile_identity.empty())) return;
    // Never cache if prepare_fused_key enabled compile_shapes or any custom loop option.
    if (classify_loop_options(loop_options) == 255) return;
    try {
        const auto& edges_src = (wire && !edges_valid) ? wire->edges_plan : edges;
        thread_local FusedKernelKey tl_key;
        if (!build_fused_kernel_key(*this, seg_backend, uniform_backend, requested_backend, edges_src, tl_key))
            return;
        const uint64_t h = hash_fused_kernel_key(tl_key);
        FusedKernelCache::instance().insert(tl_key, h, context_owner);
        if (cached_plan && wire) {
            auto sk = std::make_shared<CachedSegmentKernel>();
            sk->hdr = tl_key.hdr;
            sk->ops = tl_key.ops;
            sk->ops.shrink_to_fit();
            sk->var_ranks.resize(vars.size());
            for (size_t k = 0; k < vars.size(); ++k)
                sk->var_ranks[k] = (uint8_t)vars[k].var->shape.size();
            sk->var_ranks.shrink_to_fit();
            sk->ctx_weak = context_owner;
            sk->approx_bytes = sk->compute_approx_bytes();
            const size_t new_b = sk->approx_bytes;
            auto delta = cached_plan->swap_seg_kernel(rid, std::move(sk), new_b);
            exec_plan_cache_account_inline_kernel_bytes(cached_plan, delta.first, delta.second);
        }
    } catch (const std::bad_alloc&) {
        // Optional cache insertion: ignore OOM and continue normally.
    }
}

#else // JIT
void FusedOp::jit_run() {
    for (uint i=0; i<ops.size(); i++) {
        LOGvvvv << "fuse run:" << ops[i] << ops[i]->inputs() << ops[i]->outputs();
        ops[i]->run_registered();
    }
}
#endif // JIT

}
