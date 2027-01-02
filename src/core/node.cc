// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "mem/allocator.h"
#include "core/node.h"
#include "core/op.h"
#include "core/var.h"
#include <algorithm>
#include <cstdlib>
#include <functional>

namespace jittor {

// TEMP DIAGNOSTIC: see Node::erase_output. Cached because the erase path runs
// for every edge of every node the liveness drain frees.
static inline bool propagates_pending_to_inputs(const Node* n) {
    return n->is_var() || !static_cast<const Op*>(n)->flag(OpFlags::_no_input_storage);
}

static bool h3_fuse_dump_on() {
    static const bool on = getenv("H3_FUSE_DUMP") != nullptr;
    return on;
}

// See graph.cc: check_graph turns this on so that the dangling-node half of
// do_graph_check has something to sweep in a build without NODE_MEMCHECK.
int node_track_lived = 0;
static thread_local bool tls_inference_mode = false;
bool is_inference_mode_enabled() { return tls_inference_mode; }
bool set_inference_mode_enabled(bool enabled) {
    bool prev = tls_inference_mode;
    tls_inference_mode = enabled;
    return prev;
}
unordered_map<void*, int64> lived_nodes;
unordered_map<int64, Node*> lived_nodes_id;
std::atomic<int64> total_node{0};
NodeLifecycleObserver* node_lifecycle_observer = nullptr;

namespace {

thread_local vector<Node*>* tl_free_buffer = nullptr;
thread_local bool tl_free_buffer_destroyed = false;
thread_local int tl_free_buffer_depth = 0;

// Reclaims a thread's deferred-delete vector on thread exit. On the main
// thread at process exit, TLS destructors run before namespace-scope static
// destructors (`~VarRelayGroup` -> `~VarPtr` -> `release_both_liveness` ->
// `Node::free`). After `ThreadFreeBufferCleanup` marks the trivial POD
// `tl_free_buffer_destroyed` flag, any late static destructor on that thread
// lazily allocates a fresh thread-private vector without re-registering TLS
// teardown, avoiding both use-after-destroy and cross-thread buffer sharing.
struct ThreadFreeBufferCleanup {
    ~ThreadFreeBufferCleanup() noexcept {
        if (tl_free_buffer) {
            if (!tl_free_buffer->empty()) {
                std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
                ++tl_free_buffer_depth;
                for (size_t i = 0; i < tl_free_buffer->size(); ++i)
                    delete (*tl_free_buffer)[i];
                tl_free_buffer->clear();
                --tl_free_buffer_depth;
            }
            delete tl_free_buffer;
            tl_free_buffer = nullptr;
        }
        tl_free_buffer_destroyed = true;
    }
};

} // namespace

int& free_buffer_depth() {
    return tl_free_buffer_depth;
}

bool free_buffer_empty() {
    return !tl_free_buffer || tl_free_buffer->empty();
}

vector<Node*>& free_buffer() {
    if (PREDICT_BRANCH_NOT_TAKEN(!tl_free_buffer)) {
        if (!tl_free_buffer_destroyed) {
            thread_local ThreadFreeBufferCleanup cleanup;
            (void)cleanup;
        }
        tl_free_buffer = new vector<Node*>();
    }
    return *tl_free_buffer;
}

NodeLifecycleObserver* set_node_lifecycle_observer(NodeLifecycleObserver* observer) {
    NodeLifecycleObserver* previous = node_lifecycle_observer;
    node_lifecycle_observer = observer;
    return previous;
}

extern void free_var(Var* v);
extern void free_var_mem(Var* v);

// ---------------------------------------------------------------------------
// The three liveness counters
// ---------------------------------------------------------------------------
// Node carries three reference counts (see node.h for what contributes to
// each). Ownership changes propagate along graph edges, and a propagation step
// can create further propagation steps -- releasing forward liveness of a var
// can release the backward liveness of the same var, which frees it, which
// releases the liveness of all its inputs, and so on.
//
// Doing that recursively would blow the stack on long chains, so every step is
// pushed onto this queue instead and the queue is drained iteratively at the
// few entry points that are allowed to observe a consistent graph
// (own/release_both_liveness, finish_pending_liveness, release_inputs,
// set_inputs, add_inputs, set_stop_grad).
//
// Invariants:
//   * A callback running out of the queue may append to the queue. It must
//     therefore never hold a reference or iterator into it across the call.
//   * The queue is drained to completion by whoever started the drain, so
//     `liveness_queue_front` is 0 whenever a drain begins. It is a file static
//     rather than a local so that the "already draining" state is visible to
//     the whole file.
//   * Nodes deleted during a drain go to `free_buffer` and are destroyed by
//     the outermost SetupFreeBuffer, never in the middle of the drain.
//
// NOTE: one deliberate deviation from the shipped object. It stored these as
// `void (*)(Node*)`, casting `&Node::release_forward_liveness` -- a pointer to
// member -- to a plain function pointer and calling `op(node)`. That cast is
// undefined behaviour that happens to work on the Itanium ABI. Every operation
// in the queue is a non-virtual member of Node taking no arguments, so a real
// pointer to member expresses the same thing and `(node->*op)()` compiles to the
// same call. No symbol changes: the queue is a file static.
enum class LivenessStep : uint8_t {
    own_forward, own_backward, own_pending,
    release_forward, release_backward, release_pending,
};
struct LivenessEntry {
    Node* node;
    LivenessStep step;
};
// A growable array with the push written out. Every graph edit pushes here,
// and both spellings through `std::vector` cost more than the work queued:
// `push_back({node, step})` builds the entry on the stack and copies it in as
// one 16-byte load of two narrower stores -- the store-forwarding stall again
// -- and `emplace_back` is not inlined, so each push was a call through the
// PLT. Here a push is two stores and an increment; only growing is a call.
class LivenessQueue {
    LivenessEntry* data_ = nullptr;
    size_t size_ = 0, capacity_ = 0;
    __attribute__((noinline)) void grow() {
        size_t capacity = capacity_ ? capacity_ * 2 : 256;
        auto* data = (LivenessEntry*)realloc(data_, capacity * sizeof(LivenessEntry));
        CHECK(data) << "out of memory growing the liveness queue";
        data_ = data;
        capacity_ = capacity;
    }
public:
    inline void push(Node* node, LivenessStep step) {
        if (PREDICT_BRANCH_NOT_TAKEN(size_ == capacity_)) grow();
        data_[size_].node = node;
        data_[size_].step = step;
        ++size_;
    }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    const LivenessEntry& operator[](size_t i) const { return data_[i]; }
    void clear() { size_ = 0; }
};
static LivenessQueue& liveness_queue = *new LivenessQueue();

static inline void enqueue_liveness(Node* node, LivenessStep step) {
    liveness_queue.push(node, step);
}
static size_t liveness_queue_front = 0;

// Leaked on purpose: this is taken from an atexit handler and from static
// destructors, where a function-local static may already be gone.
GraphMutationMutex& graph_mutation_mutex() {
    static GraphMutationMutex* mutex = new GraphMutationMutex();
    return *mutex;
}

// Only used for logging: turns one of the six propagation steps back into a
// readable name.
static const char* liveness_step_name(LivenessStep step) {
    static const char* const names[] = {
        "own_forward_liveness", "own_backward_liveness", "own_pending_liveness",
        "release_forward_liveness", "release_backward_liveness",
        "release_pending_liveness",
    };
    return names[(int)step];
}

// Run every pending propagation step, including the ones the steps themselves
// append. `caller` only names the entry point in the log.
// Caller must already hold `graph_mutation_mutex()`.
static void run_liveness_queue_locked(const char* caller) {
    if (liveness_queue_front >= liveness_queue.size()) return;
    LOGvvvv << "run liveness queue from" << caller << "size" << liveness_queue.size();
    // A step can throw: the counters assert their own invariants and `free`
    // reaches the allocator. Leaving the queue half-drained would make the
    // *next* drain resume at a stale front index, over entries naming nodes
    // that the unwinding caller has already let go -- a use-after-free
    // attributed to whoever drains next. The drain owns the queue, so it
    // hands it back empty on either path.
    struct Reset {
        ~Reset() {
            liveness_queue.clear();
            liveness_queue_front = 0;
        }
    } reset;
    for (; liveness_queue_front < liveness_queue.size();) {
        // Copy the entry out before calling: the call may append to the
        // queue and reallocate it, invalidating any reference into it.
        Node* node = liveness_queue[liveness_queue_front].node;
        LivenessStep step = liveness_queue[liveness_queue_front].step;
        liveness_queue_front++;
        LOGvvvv << "liveness" << liveness_step_name(step) << (void*)node;
        switch (step) {
            case LivenessStep::own_forward:      node->own_forward_liveness(); break;
            case LivenessStep::own_backward:     node->own_backward_liveness(); break;
            case LivenessStep::own_pending:      node->own_pending_liveness(); break;
            case LivenessStep::release_forward:  node->release_forward_liveness(); break;
            case LivenessStep::release_backward: node->release_backward_liveness(); break;
            case LivenessStep::release_pending:  node->release_pending_liveness(); break;
        }
    }
}

// The cold half of Node::batch_index_at (node.h): a batch index read while the
// node carries a different batch's stamp is somebody else's number, which is
// exactly what the shared `custom_data` used to hand out silently.
void Node::batch_index_mismatch(int64 stamp) const {
    LOGf << "batch_index of" << this << "was written by batch" << batch_stamp
        << "but read as batch" << stamp >> ". A traversal is reading another"
        << "traversal's numbering.";
}

// Can this var's value only be got back by running its producer again?
//
// A var the fuser inlined holds no storage of its own: the kernel recomputes
// it from its producer on every use. Three readings say so together, and all
// three are needed -- the counts below are from a retained bilinear
// `interpolate` graph differentiated twice, logged at the moment its `index` op was freed.
//
//   * `mem_ptr == nullptr`: nothing to read. A materialised var fails here,
//     which is what keeps this from firing on the ordinary case; testing only
//     backward liveness is what retained 92k ops when this was first tried.
//   * `_needed_by_backward`: the *value* will be read again. Without it this
//     also fires on a var whose storage was dropped precisely because no
//     gradient wants it -- in that graph, `broadcast_to`'s output had no
//     storage and backward liveness 2 from its consumers, with the flag clear,
//     and freeing its producer is correct.
//   * `backward.active()`: it is not about to be freed along with the op.
//     `free()` below takes an output with no backward liveness out with it, so
//     a var in that state needs no producer to survive.
//
// Note what is *not* here: pending liveness. The var that exposed this had
// forward 1, backward 9 and pending 5 when its producer was freed, so a test
// for "not pending" never fired. Pending is a reason to keep the op, not to
// let it go -- the op is what the pending work is waiting for.
static bool needs_recompute(Var* v) {
    return v->mem_ptr == nullptr
        && v->flag(VarFlags::_needed_by_backward)
        && v->liveness.backward.active();
}

// ... for any output of this op. An op kept with only some of its outputs is a
// half-op: its jit source still names the vars that were freed, and
// `fix_op_member` in the code generator then reports an op that "names 4 vars
// in its jit source but has 0 inputs and 2 outputs". So the whole output tuple
// stands or goes together.
static bool outputs_need_recomputing(Node* op) {
    for (auto out : op->_outputs)
        if (out.node->is_var() && needs_recompute((Var*)out.node))
            return true;
    return false;
}

// Whether `op` read an output of a graph that a backward already consumed and
// released. Only such history keeps a producer-less var from being a leaf;
// native vars whose producer simply ran keep Jittor's leaf semantics.
static bool produced_from_released_output(Node* op) {
    if (!op || op->is_var() || op->is_stop_grad()) return false;
    for (auto& e : op->_inputs) {
        if (!e.node->is_var()) continue;
        Var* in = e.node->var();
        if (in->flag(VarFlags::_had_backward_producer) && !in->is_stop_grad())
            return true;
    }
    return false;
}

void Node::free() {
    CHECK_EXIST;
    // Same lock as the drain: this appends to `liveness_queue` and erases this
    // node from its neighbours' edge lists, and those neighbours may belong to
    // another worker's relay.
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    // already scheduled for deletion in this free_buffer round
    if (flags.get(NodeFlags::_queued_for_free)) return;
    // A var that still has an input op and is either alive forward or still
    // going to be written is not garbage.
    //
    // The second clause used to read `!is_finished()`, a proxy for "is going
    // to be written" that is wrong for one class of var: one the fuser
    // inlined. `exec_runner.cc`'s fused branch calls `finish_pending_liveness`
    // on `op->outputs()`, and a var internal to a `FusedOp` is not one of
    // them, so it never becomes finished however many times its value is
    // produced -- and an unfinished var is never freed, which is the retention
    // cycle this fix would otherwise create. `liveness.pending.active()` says
    // "going to be written" directly and says it correctly here. The clause is
    // only reached for an unfinished var (for a finished one both spellings
    // reduce to `forward.active()`), so nothing changes for a materialised one.
    //
    // The third clause is the one that keeps the op's output tuple whole. Its
    // absence is how the first version of this fix failed: the op was kept, a
    // sibling output that nothing needed backward was freed anyway, and the
    // generated kernel then named four vars for an op that had two left
    // ("op 10 index names 4 vars in its jit source but has 0 inputs and 2
    // outputs"). It terminates because the var that forced the retention drops
    // its own backward liveness before reaching `free()`, so by then the
    // producer no longer needs recomputing and the whole group goes together.
    if (is_var() && _inputs.size() &&
        (liveness.forward.active() ||
         (!is_finished() && liveness.pending.active()) ||
         outputs_need_recomputing(_inputs.front().node))) {
        return;
    }
    // The same statement from the op's side: freeing this op would erase the
    // only producer edge and leave a var alive, unbacked and unrecomputable --
    // which reached the launch as a null allocator until
    // `check_input_is_backed` gave it a name.
    if (!is_var() && outputs_need_recomputing(this)) {
        return;
    }
    // NOTE: an op with a live or unfinished output reaches this point, and
    // clearing the edges below is what takes its segment out from under a
    // batch the executor is still planning (`FusedOp::update_ops` classifies a
    // segment by walking `op->outputs()`). Returning early here is NOT the fix:
    // `free()` is also the point where this node releases the liveness it holds
    // on its inputs, so skipping it makes the counters underflow later
    // ("backward liveness release without a matching owner", node.h:279).
    // Measured: the early return removed the `outputs().size()` assert over 12
    // loader-race runs and replaced it with that underflow in 3 of them. The
    // fix has to keep the planning thread and this one from overlapping at all
    // -- `graph_mutation_mutex()` -- not keep this node alive.
    flags.set(NodeFlags::_queued_for_free);
    free_buffer().push_back(this);
    // An op freed under live outputs takes their producer edge with it below;
    // record which of them still had a backward edge while it can be asked
    // (see VarFlags::_had_backward_producer).
    if (!is_var() && produced_from_released_output(this))
        for (auto out : _outputs)
            if (out.node->is_var())
                ((Var*)out.node)->set_flag(VarFlags::_had_backward_producer);
    for (auto in : _inputs) {
        in.node->erase_output(in.back_index);
        if (liveness.backward.active()) {
            enqueue_liveness(in.node, LivenessStep::release_backward);
        }
        if (liveness.pending.active() && !is_finished() && propagates_pending_to_inputs(this))
            enqueue_liveness(in.node, LivenessStep::release_pending);
    }
    _inputs.clear();
    for (auto out : _outputs) {
        out.node->erase_input(out.back_index);
        if (!is_stop_grad()) {
            if (liveness.forward.active())
                enqueue_liveness(out.node, LivenessStep::release_forward);
        }
        // an output var that nothing needs backward has just lost its only
        // producer, so it can go with us
        if (out.node->is_var() && !out.node->liveness.backward.active()) out.node->free();
    }
    _outputs.clear();
    if (is_var()) free_var((Var*)this);
}

void Node::__release() {
    if (is_var())
        Var::number_of_lived_vars.fetch_sub(1, std::memory_order_relaxed);
    else
        Op::number_of_lived_ops.fetch_sub(1, std::memory_order_relaxed);
    flags.set(NodeFlags::_released);
}

// Empty in the shipped object too, not lost in the restoration. The memory
// checker it belongs to is `exist()` plus the `lived_nodes` maps above, all of
// which compile to nothing unless NODE_MEMCHECK is defined (node.h); this is the
// out-of-line half and it has no body on either side of that #ifdef. The single
// caller is Op::do_jit_prepare in op.cc. Left as it was found: what it should assert
// under NODE_MEMCHECK is not recoverable from the object.
void Node::memcheck_all_exist() const {
}

void Node::own_pending_liveness() {
    CHECK_EXIST;
    bool became_live = liveness.pending.own();
    // p2: an unfinished node with pending liveness keeps its inputs pending
    if (became_live && !is_finished() && propagates_pending_to_inputs(this))
        for (auto* in : inputs())
            enqueue_liveness(in, LivenessStep::own_pending);
}

void Node::release_pending_liveness() {
    CHECK_EXIST;
    if (flags.get(NodeFlags::_queued_for_free)) return;
    bool became_dead = liveness.pending.release();
    if (became_dead && !is_finished() && propagates_pending_to_inputs(this)) {
        for (auto* in : inputs())
            enqueue_liveness(in, LivenessStep::release_pending);
    }
    // Nothing is waiting to compute from this var any more. Its memory can go
    // even though the var itself stays alive, unless backward still needs it.
    if (became_dead && is_var()) {
        // _needed_by_backward is a Var flag, so it takes a Var* to read -- the
        // is_var() test above is now what makes the read well typed, not a
        // convention.
        Var* v = (Var*)this;
        if (v->mem_ptr != nullptr && v->flag(VarFlags::_needed_by_backward) == 0)
            free_var_mem(v);
    }
}

void Node::release_forward_liveness() {
    CHECK_EXIST;
    if (flags.get(NodeFlags::_queued_for_free)) return;
    bool became_dead = liveness.forward.release();
    if (became_dead) {
        // Snapshot the outputs: the propagation below can erase edges, and on
        // the second loop we may enqueue an operation on ourselves.
        int n = outputs().size(), i = 0;
        STACK_ALLOC(Node*, outs, n);
        for (auto* out : outputs()) {
            outs[i++] = out;
        }
        // f3: outputs lose the forward liveness we contributed
        if (!is_stop_grad()) {
            for (int i = 0; i < n; i++) {
                auto out = outs[i];
                enqueue_liveness(out, LivenessStep::release_forward);
            }
        }
        // b3: a finished output var can no longer produce a gradient for us,
        // so the backward liveness it contributed goes away too.
        //
        // The contribution is exactly "this output's backward is live": each
        // output owns one backward liveness on its producer when its own count
        // crosses 0 -> 1 (own_backward_liveness), and withdraws it when that
        // count crosses 1 -> 0. So an output whose backward is already zero has
        // already withdrawn its contribution; releasing it here is a second
        // release against one owner.
        //
        // That is reachable with `tapes` (a multi-output Function whose user
        // keeps only some outputs): one output's backward dies when the caller
        // stops the exposed result, the other's is still live, and the op's
        // count is 1. Measured on that shape: `op_b 1`, one output `out_b 0`,
        // the other `out_b 1`. The old loop counted both finished non-stop-grad
        // outputs, so the second release was unmatched. Whether it aborted
        // depended on whether the first release could free the op on the spot
        // (`_queued_for_free` then absorbed the second) or `free` was deferred
        // by a retained output -- hence the environment-dependent report.
        if (liveness.backward.active()) {
            for (int i = 0; i < n; i++) {
                auto out = outs[i];
                if (!out->is_var() || !out->is_finished()) continue;
                if (!out->liveness.backward.active()) continue;
                if (out->is_stop_grad()) continue;
                enqueue_liveness(this, LivenessStep::release_backward);
            }
        }
    }
}

void Node::own_forward_liveness() {
    CHECK_EXIST;
    bool became_live = liveness.forward.own();
    if (became_live) {
        if (!is_stop_grad())
            for (auto* out : outputs())
                enqueue_liveness(out, LivenessStep::own_forward);
    }
}

void Node::release_backward_liveness() {
    CHECK_EXIST;
    if (flags.get(NodeFlags::_queued_for_free)) return;
    // The counter asserts this too, but from inside a template that knows only
    // a number. Say which node, in what state: an underflow here is always a
    // node that was released more times than it was owned, and the counts are
    // what identify the missing owner.
    if (PREDICT_BRANCH_NOT_TAKEN(!liveness.backward.active()))
        LOGf << "backward liveness release without a matching owner on" << this
            << "var" << is_var() << "finished" << is_finished()
            << "f" << liveness.forward.count()
            << "p" << liveness.pending.count()
            << "inputs" << _inputs.size() << "outputs" << _outputs.size();
    bool became_dead = liveness.backward.release();
    if (became_dead) {
        int n = inputs().size(), i = 0;
        STACK_ALLOC(Node*, is, n);
        for (auto* in : inputs()) {
            is[i++] = in;
        }
        for (int j = 0; j < n; j++) {
            auto in = is[j];
            // a finished var whose input is already forward-dead cannot be
            // recomputed, so it never contributed backward liveness
            if (!in->liveness.forward.active() && is_finished() && is_var()) continue;
            if (is_finished() && is_stop_grad()) continue;
            enqueue_liveness(in, LivenessStep::release_backward);
        }
        LOGvvvv << "Free backward_liveness=0" << this;
        free();
    }
}

void Node::own_backward_liveness() {
    CHECK_EXIST;
    bool became_live = liveness.backward.own();
    if (became_live) {
        if (!is_finished() || !is_stop_grad())
            for (auto* in : inputs()) {
                enqueue_liveness(in, LivenessStep::own_backward);
            }
    }
}

// One acquisition: each entry point below takes the graph lock once, first,
// and holds it to the end. The drain and `Node::free` take it again, which is
// a depth count on a lock this thread already owns, and the steps are queued
// under it rather than before it. A SetupFreeBuffer is declared after the
// guard, so its delete round runs inside the same hold.
//
// Taking or dropping one more hold on a node that stays alive on all three
// counts propagates nothing: each step below only moves its counter, and only
// a move across zero reaches a neighbour. The executor's batch hold and every
// VarHolder copy are that case, and going through the queue for them costs a
// lock, three pushes and three indirect calls per var per batch. So when no
// drain is in progress and the counters say no step can cross zero, move the
// counters directly -- the state afterwards is the one the queue would leave.
// An empty free buffer is part of the condition for the release: the queue
// path's SetupFreeBuffer would otherwise delete what is waiting in it.
//
// Taking the first hold on a node with no edges at all -- every output an op
// creates, before the op is wired to it -- is the same case: the steps that
// would cross zero have no neighbour to reach.
void Node::own_both_liveness() {
    CHECK_EXIST;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    if (liveness_queue.empty() && ((liveness.forward.active()
            && liveness.backward.active() && liveness.pending.active())
            || (_inputs.empty() && _outputs.empty()))) {
        liveness.forward.own();
        liveness.backward.own();
        liveness.pending.own();
        return;
    }
    enqueue_liveness(this, LivenessStep::own_forward);
    enqueue_liveness(this, LivenessStep::own_backward);
    enqueue_liveness(this, LivenessStep::own_pending);
    run_liveness_queue_locked("own_both_liveness");
}

void Node::release_both_liveness() {
    CHECK_EXIST;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    if (liveness_queue.empty() && free_buffer_empty()
            && !flags.get(NodeFlags::_queued_for_free)) {
        if (liveness.forward.count() > 1 && liveness.backward.count() > 1
                && liveness.pending.count() > 1) {
            liveness.forward.release();
            liveness.backward.release();
            liveness.pending.release();
            return;
        }
        if (free_buffer_depth() == 0 && is_var() && is_finished()
                && _inputs.empty() && _outputs.empty()
                && liveness.forward.count() == 1 && liveness.backward.count() == 1
                && liveness.pending.count() == 1
                && !((Var*)this)->flag(VarFlags::_kept)) {
            liveness.forward.release();
            liveness.backward.release();
            liveness.pending.release();
            flags.set(NodeFlags::_queued_for_free);
            free_var((Var*)this);
            delete this;
            return;
        }
    }
    SetupFreeBuffer setup_free_buffer;
    enqueue_liveness(this, LivenessStep::release_forward);
    enqueue_liveness(this, LivenessStep::release_backward);
    enqueue_liveness(this, LivenessStep::release_pending);
    run_liveness_queue_locked("release_both_liveness");
}

void own_both_liveness_batch_locked(Var* const* vars, size_t n) {
    if (n == 0) return;
    const bool queue_was_empty = liveness_queue.empty();
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        Var* v = vars[i];
        if (!v) continue;
        CHECK_NODE_EXIST(v);
        if (queue_was_empty && ((v->liveness.forward.active()
                && v->liveness.backward.active() && v->liveness.pending.active())
                || (v->_inputs.empty() && v->_outputs.empty()))) {
            v->liveness.forward.own();
            v->liveness.backward.own();
            v->liveness.pending.own();
        } else {
            enqueue_liveness(v, LivenessStep::own_forward);
            enqueue_liveness(v, LivenessStep::own_backward);
            enqueue_liveness(v, LivenessStep::own_pending);
            queued = true;
        }
    }
    if (PREDICT_BRANCH_NOT_TAKEN(queued))
        run_liveness_queue_locked("own_both_liveness_batch");
}

void own_both_liveness_batch(Var* const* vars, size_t n) {
    if (n == 0) return;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    own_both_liveness_batch_locked(vars, n);
}

void release_both_liveness_batch_locked(Var* const* vars, size_t n) {
    if (n == 0) return;
    int& depth = free_buffer_depth();
    const bool outer_setup = (depth > 0);
    bool entered_buffer = false;
    bool free_buf_ok = outer_setup || free_buffer_empty();
    struct BatchFreeCleanup {
        int& depth;
        bool& entered;
        bool outer;
        ~BatchFreeCleanup() {
            if (entered) {
                if (!outer && !free_buffer_empty()) {
                    auto& buf = free_buffer();
                    for (size_t i = 0; i < buf.size(); ++i)
                        delete buf[i];
                    buf.clear();
                }
                --depth;
            }
        }
    } cleanup{depth, entered_buffer, outer_setup};

    for (size_t i = 0; i < n; ++i) {
        Var* v = vars[i];
        if (!v) continue;
        CHECK_NODE_EXIST(v);
        if (liveness_queue.empty()
                && free_buf_ok
                && !v->flags.get(NodeFlags::_queued_for_free)
                && v->liveness.forward.count() > 1
                && v->liveness.backward.count() > 1
                && v->liveness.pending.count() > 1) {
            v->liveness.forward.release();
            v->liveness.backward.release();
            v->liveness.pending.release();
            continue;
        }
        if (!entered_buffer) {
            ++depth;
            entered_buffer = true;
            free_buf_ok = true;
        }
        enqueue_liveness(v, LivenessStep::release_forward);
        enqueue_liveness(v, LivenessStep::release_backward);
        enqueue_liveness(v, LivenessStep::release_pending);
        run_liveness_queue_locked("release_both_liveness_batch");
    }
}

void release_both_liveness_batch(Var* const* vars, size_t n) {
    if (n == 0) return;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    release_both_liveness_batch_locked(vars, n);
}

void Node::finish_pending_liveness() {
    CHECK_EXIST;
    if (is_finished()) return;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    SetupFreeBuffer setup_free_buffer;
    flags.set(NodeFlags::_finished);
    if (!is_var()) op()->release_pending_collective_tracking();
    // p1 no longer holds once we are finished
    if (liveness.pending.active() && propagates_pending_to_inputs(this))
        for (auto* in : inputs()) {
            enqueue_liveness(in, LivenessStep::release_pending);
        }
    // b3 withdrawn: a finished var whose producer is not forward-alive can no
    // longer be recomputed, so the backward liveness it contributed to that
    // producer goes away. `release_backward_liveness` knows about this
    // withdrawal and skips its own when it sees a finished var, so the two
    // must not both run -- and what decides which one applies is whether this
    // node still holds the contribution at all. b3 is "output(b>0) contrib
    // backward_liveness", so with `b == 0` there is nothing here to withdraw
    // and this is a second release against one owner.
    //
    // Reaching that state needs a var that goes backward-dead and is then
    // finished, in that order, which cannot happen while such a var is freed
    // on the spot. Keeping a fused-away var alive for a retained graph
    // is exactly what makes it possible: `index`'s output
    // withdrew at 4 -> 3 -> 2 -> 1 -> 0 as the gradients ran, and then
    // withdrew a fifth time at teardown, aborting the process.
    if ((is_var() || is_stop_grad()) && liveness.backward.active()) {
        int n = inputs().size(), i = 0;
        STACK_ALLOC(Node*, is, n);
        for (auto* in : inputs()) {
            is[i++] = in;
        }
        for (int j = 0; j < n; j++) {
            auto in = is[j];
            if (!in->liveness.forward.active() || is_stop_grad()) {
                enqueue_liveness(in, LivenessStep::release_backward);
            }
        }
    }
    run_liveness_queue_locked("finish_pending_liveness");
}

bool finish_eager_storage_view_fast(Op* op, Var* source, Var* view) {
    CHECK_NODE_EXIST(op);
    CHECK_NODE_EXIST(source);
    CHECK_NODE_EXIST(view);
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    if (!liveness_queue.empty() || !free_buffer_empty()
            || op->is_finished() || view->is_finished()
            || op->flags.get(NodeFlags::_queued_for_free)
            || view->flags.get(NodeFlags::_queued_for_free)
            || op->is_stop_grad() || view->is_stop_grad()
            || op->flag(OpFlags::_no_input_storage)
            || !op->liveness.forward.active()
            || op->_inputs.size() != 1 || op->_outputs.size() != 1
            || op->_inputs[0].node != source
            || op->_outputs[0].node != view
            || source->liveness.pending.count() <= 1
            || op->liveness.pending.count() != 1
            || view->liveness.pending.count() != 1
            || !view->liveness.backward.active())
        return false;
    // Exact state transition of finish_unfused(op) when neither node crosses
    // zero on forward/backward and source's pending count stays active:
    // 1) op becomes finished and drops 1 pending count on source.
    // 2) view becomes finished and drops 1 pending count on op (op is already
    //    finished, so no further propagation; b3 is retained because op is
    //    forward-active and view is not stop_grad).
    op->flags.set(NodeFlags::_finished);
    op->release_pending_collective_tracking();
    source->liveness.pending.release();
    view->flags.set(NodeFlags::_finished);
    op->liveness.pending.release();
    return true;
}

bool finish_single_op_fast(Op* op) {
    CHECK_NODE_EXIST(op);
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    if (op->_outputs.size() != 1) return false;
    Var* out = op->_outputs[0].node->var();
    CHECK_NODE_EXIST(out);
    if (out->flag(VarFlags::_kept)) return true;
    // O(1) zero-queue fast path for differentiable 1..3 input single-output ops
    // whose finished inputs stay pending-active (accounting for duplicate
    // input edges like add(x, x) or where(b, b, b)) and whose op stays
    // forward-alive.
    if (liveness_queue.empty() && free_buffer_empty()
            && !op->is_finished() && !out->is_finished()
            && !op->flags.get(NodeFlags::_queued_for_free)
            && !out->flags.get(NodeFlags::_queued_for_free)
            && !op->is_stop_grad() && !out->is_stop_grad()
            && !op->flag(OpFlags::_no_input_storage)
            && op->liveness.forward.active()
            && op->liveness.pending.count() == 1
            && out->liveness.pending.active()
            && out->_inputs.size() == 1 && out->_inputs[0].node == op
            && out->liveness.backward.active()
            && op->_inputs.size() >= 1 && op->_inputs.size() <= 3) {
        bool all_inputs_safe = true;
        for (auto& edge : op->_inputs) {
            if (edge.is_control() || !edge.node->is_finished()) {
                all_inputs_safe = false;
                break;
            }
            int mult = 0;
            for (auto& other : op->_inputs) {
                if (!other.is_control() && other.node == edge.node)
                    ++mult;
            }
            if (edge.node->liveness.pending.count() <= mult) {
                all_inputs_safe = false;
                break;
            }
        }
        if (all_inputs_safe) {
            op->flags.set(NodeFlags::_finished);
            op->release_pending_collective_tracking();
            for (auto& edge : op->_inputs)
                edge.node->liveness.pending.release();
            out->flags.set(NodeFlags::_finished);
            op->liveness.pending.release();
            return true;
        }
    }
    // Single-lock general path: identical state transitions to finish_unfused,
    // sharing one GraphMutationMutex acquisition and one SetupFreeBuffer.
    SetupFreeBuffer setup_free_buffer;
    const bool out_need_free = out->need_free();
    if (out_need_free)
        out->flags.set(NodeFlags::_finished);
    if (!op->is_finished()) {
        op->flags.set(NodeFlags::_finished);
        op->release_pending_collective_tracking();
        if (op->liveness.pending.active() && propagates_pending_to_inputs(op)) {
            for (auto* in : op->inputs())
                enqueue_liveness(in, LivenessStep::release_pending);
        }
        if (op->is_stop_grad() && op->liveness.backward.active()) {
            int n = op->inputs().size(), i = 0;
            STACK_ALLOC(Node*, is, n);
            for (auto* in : op->inputs()) is[i++] = in;
            for (int j = 0; j < n; ++j) {
                auto* in = is[j];
                if (!in->liveness.forward.active() || op->is_stop_grad())
                    enqueue_liveness(in, LivenessStep::release_backward);
            }
        }
        run_liveness_queue_locked("finish_single_op_fast:op");
    }
    if (!out_need_free && !out->is_finished()
            && !out->flags.get(NodeFlags::_queued_for_free)) {
        out->flags.set(NodeFlags::_finished);
        if (out->liveness.pending.active() && propagates_pending_to_inputs(out)) {
            for (auto* in : out->inputs())
                enqueue_liveness(in, LivenessStep::release_pending);
        }
        if (out->liveness.backward.active()) {
            int n = out->inputs().size(), i = 0;
            STACK_ALLOC(Node*, is, n);
            for (auto* in : out->inputs()) is[i++] = in;
            for (int j = 0; j < n; ++j) {
                auto* in = is[j];
                if (!in->liveness.forward.active() || out->is_stop_grad())
                    enqueue_liveness(in, LivenessStep::release_backward);
            }
        }
        run_liveness_queue_locked("finish_single_op_fast:out");
    }
    return true;
}

void Node::release_inputs() {
    CHECK_EXIST;
    if (!_inputs.size()) return;
    // Decide before the edges go: a var computed from an output of a graph a
    // backward already consumed inherits that history (see
    // VarFlags::_had_backward_producer), e.g. `running = 0 + loss`.
    if (is_var() && produced_from_released_output(_inputs.front().node))
        ((Var*)this)->set_flag(VarFlags::_had_backward_producer);
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    SetupFreeBuffer setup_free_buffer;
    for (auto in : _inputs) {
        if (!in.node->is_stop_grad() && in.node->liveness.forward.active())
            enqueue_liveness(this, LivenessStep::release_forward);
        in.node->erase_output(in.back_index);
        bool backward_already_released = is_finished() && (is_var() || is_stop_grad())
            && (!in.node->liveness.forward.active() || is_stop_grad());
        if (liveness.backward.active() && !backward_already_released) {
            enqueue_liveness(in.node, LivenessStep::release_backward);
        }
        if (!is_finished() && liveness.pending.active() && propagates_pending_to_inputs(this))
            enqueue_liveness(in.node, LivenessStep::release_pending);
    }
    _inputs.clear();
    run_liveness_queue_locked("release_inputs");
}

void Node::erase_input(uint index) {
    ASSERT(index < _inputs.size());
    _inputs.erase(_inputs.begin() + index);
    for (uint i = index; i < _inputs.size(); ++i)
        _inputs[i].reverse().back_index = i;
}

void Node::erase_output(uint index) {
    ASSERT(index < _outputs.size());
    _outputs.erase(_outputs.begin() + index);
    for (uint i = index; i < _outputs.size(); ++i)
        _outputs[i].reverse().back_index = i;
    // TEMP DIAGNOSTIC (H3_FUSE_DUMP): an Op's `_outputs` is the list of Vars it
    // produces, and FusedOp::update_ops() classifies a fused segment by walking
    // exactly that list. Erasing the last entry leaves the op with nothing to
    // classify, which is the "no in-memory output" assert this is hunting. The
    // `addr` matches the one the fused_op dump prints for the same op, so the
    // dump can be attributed to the erase that caused it.
    if (h3_fuse_dump_on() && !is_var() && _outputs.size() == 0) {
        LOGw << "H3FUSE erase_output emptied producer op" << this
             << "tflag" << tflag << "batch_stamp" << batch_stamp
             << "erased_index" << index;
    }
}

void Node::set_inputs(Node* const* nodes, size_t count) {
    CHECK_EXIST;
    LOGvvvv << "Set inputs of" << this << "to" << vector<Node*>(nodes, nodes + count);
    ASSERT(!is_finished());
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    // Take the new liveness before dropping the old edges, so that a node that
    // appears in both the old and the new input list never drops to zero.
    const bool b_active = liveness.backward.active();
    const bool p_active = liveness.pending.active() && propagates_pending_to_inputs(this);
    for (size_t i = 0; i < count; i++) {
        Node* node = nodes[i];
        if (!node->is_stop_grad() && node->liveness.forward.active())
            enqueue_liveness(this, LivenessStep::own_forward);
        if (b_active) {
            enqueue_liveness(node, LivenessStep::own_backward);
        }
        if (p_active)
            enqueue_liveness(node, LivenessStep::own_pending);
    }
    run_liveness_queue_locked("set_inputs");
    if (!_inputs.empty()) release_inputs();
    bool is_var = this->is_var();
    // A new producer replaces the history; the new edges answer for it.
    if (is_var) ((Var*)this)->set_flag(VarFlags::_had_backward_producer, 0);
    for (size_t i = 0; i < count; i++) {
        Node* node = nodes[i];
        uint output_index = node->_outputs.size();
        _inputs.emplace_back(node, output_index);
        // For an op the output index is the argument position; for a var it is
        // the position in the producer's output list.
        node->_outputs.emplace_back(this,
            is_var ? output_index : i, _inputs.size() - 1);
    }
}

void Node::add_inputs(const vector<Node*>& nodes) {
    CHECK_EXIST;
    LOGvvvv << "add inputs" << nodes << "to" << this;
    ASSERT(!is_finished());
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    const bool b_active = liveness.backward.active();
    const bool p_active = liveness.pending.active() && propagates_pending_to_inputs(this);
    for (Node* node : nodes) {
        if (!node->is_stop_grad() && node->liveness.forward.active())
            enqueue_liveness(this, LivenessStep::own_forward);
        if (b_active) {
            enqueue_liveness(node, LivenessStep::own_backward);
        }
        if (p_active)
            enqueue_liveness(node, LivenessStep::own_pending);
    }
    run_liveness_queue_locked("add_inputs");
    bool is_var = this->is_var();
    auto iter = nodes.begin();
    uint n_old_inputs = _inputs.size();
    for (size_t i = 0; i < nodes.size(); i++, iter++) {
        Node* node = *iter;
        uint output_index = node->_outputs.size();
        _inputs.emplace_back(node, output_index);
        node->_outputs.emplace_back(this,
            is_var ? output_index : i + n_old_inputs, _inputs.size() - 1);
    }
}

void Node::add_inputs(const vector<Var*>& nodes) {
    add_inputs((const vector<Node*>&)nodes);
}

void Node::set_stop_grad() {
    CHECK_EXIST;
    if (is_stop_grad()) return;
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    SetupFreeBuffer setup_free_buffer;
    flags.set(NodeFlags::_stop_grad, 1);
    int had_backward_liveness = liveness.backward.count();
    int n = inputs().size(), i = 0;
    STACK_ALLOC(Node*, is, n);
    for (auto* in : inputs()) {
        is[i++] = in;
    }
    // f3 stops propagating through a stop_grad node
    if (liveness.forward.active())
        for (Node* out : outputs()) {
            enqueue_liveness(out, LivenessStep::release_forward);
        }
    if (had_backward_liveness) {
        for (int j = 0; j < n; j++) {
            auto in = is[j];
            if (!in->liveness.forward.active() && is_var() && is_finished()) {
                continue;
            }
            if (!is_finished()) continue;
            enqueue_liveness(in, LivenessStep::release_backward);
        }
    }
    run_liveness_queue_locked("set_stop_grad");
}

std::ostream& operator<<(std::ostream& os, const Node* node) {
    return node->is_var() ? os << (const Var*)node : os << (const Op*)node;
}

} // jittor
