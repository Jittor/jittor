// ***************************************************************
// Copyright (c) 2023 Jittor.
// All Rights Reserved. 
// Maintainers:
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "runtime/device.h"
#include "nccl_wrapper.h"
#include "nccl_all_gather_op.h"
#include "nccl_all_reduce_deferred_op.h"
#include "nccl_all_reduce_many_op.h"
#include "nccl_wait_many_op.h"
#include "ops/binary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/setitem_op.h"
#include "ops/composite/tape_op.h"
#include "ops/unary_op.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/profiler/step_trace.h"
#include <mutex>
#ifndef IS_ROCM
#include "stream_compat.h"
#include "ops/indexing/fast_scatter_op.h"
#endif
#include "core/var.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "ops/op_register.h"
#include "runtime/collective_dtype.h"
#include "runtime/file_rendezvous.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <unordered_set>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sched.h>

#ifndef IS_ROCM
const char *_cudaGetErrorEnum(ncclResult_t error) {
    return ncclGetErrorString(error);
}
#endif

namespace jittor {

// The one NCCL dtype table, expanded from the canonical list in
// runtime/collective_dtype.h. NCCL has no 16-bit integer type, so int16 is
// declared as a hole rather than quietly missing from the table.
static ncclDataType_t nccl_dtype_unsupported(NanoString dtype) {
    USER_VALUE_ERROR << "NCCL collectives do not support dtype " >> dtype
        >> " (supported dtypes: float16, bfloat16, float32, float64, int32, int64, uint8).";
    return ncclFloat;
}

#define JT_NCCL_DTYPE_float16  ncclHalf
#define JT_NCCL_DTYPE_bfloat16 ncclBfloat16
#define JT_NCCL_DTYPE_float32  ncclFloat
#define JT_NCCL_DTYPE_float64  ncclFloat64
#define JT_NCCL_DTYPE_int16    nccl_dtype_unsupported(dtype)
#define JT_NCCL_DTYPE_int32    ncclInt
#define JT_NCCL_DTYPE_int64    ncclInt64
#define JT_NCCL_DTYPE_uint8    ncclUint8

ncclDataType_t nccl_dtype(NanoString dtype) {
    #define JT_NCCL_DTYPE_CASE(T) if (dtype == ns_##T) return JT_NCCL_DTYPE_##T;
    JT_COLLECTIVE_DTYPES(JT_NCCL_DTYPE_CASE)
    #undef JT_NCCL_DTYPE_CASE
    return nccl_dtype_unsupported(dtype);
}

ncclUniqueId id;
int nccl_device_id = 0;
static vector<int> nccl_pending_unique_id;
static bool nccl_world_pending = false;
static void nccl_init_on_device(int device, bool defer_device);
static void nccl_ensure_world_ready(int device);

static void unpack_nccl_unique_id(const vector<int>& bytes, ncclUniqueId& target) {
    if (bytes.size() != sizeof(target))
        LOGf << "NCCL store returned" << bytes.size() << "unique-id bytes; expected" << sizeof(target);
    for (int i=0; i<(int)bytes.size(); ++i) {
        if (bytes[i] < 0 || bytes[i] > 255)
            LOGf << "NCCL store unique-id byte" << i << "is outside unsigned byte range";
        ((unsigned char*)&target)[i] = (unsigned char)bytes[i];
    }
}

// ---------------------------------------------------------------- 8.02
// Bucket scope state. All of it is per-process and only touched from the
// executor thread and the Python calls that bracket a bucket, in that order.

// Between nccl_bucket_begin() and nccl_bucket_end().
static bool nccl_bucket_open = false;
// ncclGroupStart() was issued and still needs its ncclGroupEnd().
static bool nccl_group_opened = false;
// This bucket is allowed to leave the join outstanding. Cleared the moment any
// block cannot be pinned, because holding the block is what makes running
// ahead of the collective safe.
static bool nccl_bucket_defer = false;
static bool nccl_bucket_joins_in_graph = false;
// Device the collectives in this bucket ran on. nccl_bucket_end() records the
// done event there, and it is not necessarily whatever device is current when
// Python closes the scope.
static int nccl_bucket_device = -1;

struct NcclBucketCompletion {
    NcclEvent event = nullptr;
    NcclStream stream = nullptr;
    bool recorded = false;
    bool recorded_in_capture = false;
    vector<Allocation> held;

    ~NcclBucketCompletion() {
        if (!event) return;
        // A discarded gradient can take its completion node with it. Keep
        // the reduction buffers reserved until NCCL has finished with them.
        if (!held.empty()) {
            if (!recorded_in_capture) {
                DeviceWaitScope wait;
                auto status = recorded ? JT_NCCL_RUNTIME(EventSynchronize)(event)
                                       : JT_NCCL_RUNTIME(StreamSynchronize)(stream);
                if (status != JT_NCCL_RUNTIME(Success))
                    LOGe << "NCCL bucket completion failed:" << JT_NCCL_RUNTIME(GetErrorString)(status);
            }
            held.clear();
        }
        JT_NCCL_RUNTIME(EventDestroy)(event);
    }
};

static NcclBucketCompletion* nccl_bucket_completion = nullptr;

void nccl_wait_bucket(NcclBucketCompletion& completion) {
    if (!completion.recorded) return;
    if (graph_capture_active() && !completion.recorded_in_capture) {
        // This event was recorded by an earlier eager backward. Finish that
        // live dependency before the captured graph uses the storage.
        DeviceWaitScope wait;
        checkNcclErrors(JT_NCCL_RUNTIME(EventSynchronize)(completion.event));
    } else {
        auto compute = reinterpret_cast<NcclStream>(backend_stream(
            {accelerator_backend_id(), current_device()}, BackendStreamKind::Compute).handle);
        checkNcclErrors(JT_NCCL_RUNTIME(StreamWaitEvent)(compute, completion.event, 0));
    }
    completion.recorded = false;
    completion.recorded_in_capture = false;
    completion.held.clear();
}

void nccl_deferred_all_reduce(Var* x, Var* y, int group_id, bool mean,
                              NcclBucketCompletion* completion) {
    auto dtype = nccl_dtype(x->dtype());
    if (!x->num) return;
    int device = current_device();
    const bool same_storage = (x->mem_ptr == y->mem_ptr
        && x->allocation == y->allocation && x->allocator == y->allocator);
    bool share = x->allocator && y->allocator
        && x->allocator->can_share() && y->allocator->can_share();
    if (completion) {
        if (!completion->event)
            checkNcclErrors(JT_NCCL_RUNTIME(EventCreateWithFlags)(&completion->event, JT_NCCL_RUNTIME(EventDisableTiming)));
        if (share) {
            bool held_ok = x->allocator->share_with(x->size, x->allocation, x->storage_offset_bytes);
            if (held_ok) {
                completion->held.emplace_back(x->mem_ptr, x->allocation, x->size, x->allocator);
                if (!same_storage) {
                    held_ok = y->allocator->share_with(y->size, y->allocation, y->storage_offset_bytes);
                    if (held_ok)
                        completion->held.emplace_back(y->mem_ptr, y->allocation, y->size, y->allocator);
                }
            }
            share = held_ok;
            if (!share) completion->held.clear();
        }
        auto stream = nccl_stream_begin();
        completion->stream = stream;
        checkNcclErrors(ncclAllReduce(x->mem_ptr, y->mem_ptr, x->num, dtype,
            mean ? ncclAvg : ncclSum, nccl_process_group_comm(group_id), stream));
        if (share) {
            checkNcclErrors(JT_NCCL_RUNTIME(EventRecord)(completion->event, stream));
            completion->recorded = true;
            completion->recorded_in_capture = graph_capture_active();
        } else {
            cuda_default_stream_wait_side(CUDA_COMMUNICATION_STREAM, device, device);
        }
        return;
    }
    if (share) {
        // A lazy graph may release either Var before the consumer-side join.
        // Keep the allocation(s) reserved, including graph-pool scratch.
        auto hold_one = [&](Var* value) -> bool {
            if (!value->allocator->share_with(value->size, value->allocation, value->storage_offset_bytes))
                return false;
            return cuda_side_stream_hold_block(CUDA_COMMUNICATION_STREAM, device,
                value->mem_ptr, value->allocation, value->size, value->allocator);
        };
        bool held_ok = hold_one(x);
        if (held_ok && !same_storage) held_ok = hold_one(y);
        share = held_ok;
    }
    auto stream = nccl_stream_begin();
    checkNcclErrors(ncclAllReduce(x->mem_ptr, y->mem_ptr, x->num, dtype,
        mean ? ncclAvg : ncclSum, nccl_process_group_comm(group_id), stream));
    if (share) {
        // No host group is left open. Subsequent buckets use the same ordered
        // stream and append their pins until nccl_wait_many joins all of them.
        cuda_side_stream_defer_join(CUDA_COMMUNICATION_STREAM, device);
    } else {
        nccl_stream_end(x, same_storage ? nullptr : y);
        nccl_comm_wait();
    }
}

static bool nccl_hold(int device, Var* v) {
    if (!v || !v->mem_ptr || !v->allocator) return false;
    if (!v->allocator->can_share()) return false;
    // Take the extra reference first; cuda_side_stream_hold_block owns it and
    // drops it when the join resolves.
    if (!v->allocator->share_with(v->size, v->allocation, v->storage_offset_bytes))
        return false;
    if (nccl_bucket_completion) {
        nccl_bucket_completion->held.emplace_back(v->mem_ptr, v->allocation, v->size, v->allocator);
        return true;
    }
    return cuda_side_stream_hold_block(
        CUDA_COMMUNICATION_STREAM, device,
        v->mem_ptr, v->allocation, v->size, v->allocator);
}

NcclStream nccl_stream_begin(bool wait_for_compute) {
    // A bucket that already ordered the compute stream can reuse its device
    // for the subsequent inputs, including an empty group restarted below.
    int device = !wait_for_compute && nccl_bucket_open && nccl_bucket_device >= 0
        ? nccl_bucket_device : current_device();
    // Establish the communicator before opening an NCCL launch group.
    nccl_ensure_world_ready(device);
    if (wait_for_compute)
        cuda_side_stream_wait_default(CUDA_COMMUNICATION_STREAM, device, device);
    if (nccl_bucket_open) {
        nccl_bucket_device = device;
        if (!nccl_group_opened) {
            checkNcclErrors(ncclGroupStart());
            nccl_group_opened = true;
        }
    }
    auto stream = reinterpret_cast<NcclStream>(backend_stream(
        {accelerator_backend_id(), device}, BackendStreamKind::Communication).handle);
    if (nccl_bucket_completion) nccl_bucket_completion->stream = stream;
    return stream;
}

void nccl_stream_end(Var* x, Var* y) {
    if (!nccl_bucket_open) {
        int device = current_device();
        cuda_default_stream_wait_side(
            CUDA_COMMUNICATION_STREAM, device, device);
        return;
    }
    const int device = nccl_bucket_device;
    // Inside a bucket the join belongs to nccl_bucket_end(), for both join
    // policies. Joining here would record a done event on a communication
    // stream that has nothing on it yet -- ncclGroupEnd() has not run, so none
    // of the collectives are submitted -- and order nothing at all. That is
    // not a missed optimisation but a silent race, and it is exactly what the
    // first version of this did: the profiler showed compute overlapping the
    // collective even with defer_join=False, which should be impossible.
    //
    // Grouping also means the buffers have to stay reserved until
    // ncclGroupEnd(), whatever the join policy: NCCL captured the pointers,
    // and the default stream is free to run ahead and have the allocator hand
    // those blocks to something else in the meantime. A point-to-point
    // operator may have only one of the two (a send has no output buffer, a
    // recv has no input), which is why either argument may be null.
    bool held = true;
    if (x) held = held && nccl_hold(device, x);
    if (y) held = held && nccl_hold(device, y);
    if (held)
        return;
    // An allocator that cannot hand one block to two owners leaves no way to
    // keep the default stream off it. Submit what the group has so far and
    // order it now, rather than keep grouping over a buffer that may be
    // recycled underneath us. Correctness over both grouping and overlap --
    // the same trade fetch_op makes.
    LOGw << "nccl bucket cannot reserve its buffers; submitting this"
         << "collective without grouping or overlap";
    if (nccl_group_opened) {
        checkNcclErrors(ncclGroupEnd());
        nccl_group_opened = false;
    }
    nccl_bucket_defer = false;
    // Joins and releases whatever the bucket had already reserved; the join
    // covers them because the communication stream runs in order.
    cuda_side_stream_resolve_join(CUDA_COMMUNICATION_STREAM);
    cuda_default_stream_wait_side(
        CUDA_COMMUNICATION_STREAM, device, device);
    if (nccl_bucket_completion) nccl_bucket_completion->held.clear();
}

static void begin_bucket(bool defer_join, bool joins_in_graph,
                         NcclBucketCompletion* completion = nullptr) {
    if (nccl_bucket_open)
        LOGf << "nccl_bucket_begin inside another bucket";
    nccl_bucket_open = true;
    nccl_bucket_defer = defer_join;
    nccl_bucket_joins_in_graph = joins_in_graph;
    nccl_bucket_completion = completion;
    nccl_bucket_device = -1;
    // ncclGroupStart is issued lazily, at the first collective, so a bucket
    // that ends up containing none (the graph was already synced, say) does
    // not leave a group open.
    nccl_group_opened = false;
}

void nccl_bucket_begin(bool defer_join) {
    if (cuda_side_stream_any_join_pending(CUDA_COMMUNICATION_STREAM))
        LOGf << "nccl_bucket_begin with a join still outstanding:"
             << "call nccl_comm_wait() before opening the next bucket";
    begin_bucket(defer_join, false);
}

void nccl_bucket_begin_deferred(NcclBucketCompletion* completion) {
    if (completion && !completion->event)
        checkNcclErrors(JT_NCCL_RUNTIME(EventCreateWithFlags)(&completion->event, JT_NCCL_RUNTIME(EventDisableTiming)));
    begin_bucket(true, true, completion);
}

void nccl_bucket_end() {
    if (!nccl_bucket_open)
        LOGf << "nccl_bucket_end without nccl_bucket_begin";
    nccl_bucket_open = false;
    auto* completion = nccl_bucket_completion;
    nccl_bucket_completion = nullptr;
    ncclResult_t status = ncclSuccess;
    if (nccl_group_opened) {
        // Everything the bucket recorded is submitted to the communication
        // stream here, as one group. Only after this is there anything on the
        // stream for a join to order against.
        status = ncclGroupEnd();
        nccl_group_opened = false;
    }
    bool defer = nccl_bucket_defer && status == ncclSuccess;
    nccl_bucket_defer = false;
    if (nccl_bucket_device < 0) return;   // the bucket held no collectives
    if (completion) {
        if (defer) {
            checkNcclErrors(JT_NCCL_RUNTIME(EventRecord)(completion->event, completion->stream));
            completion->recorded = true;
            completion->recorded_in_capture = graph_capture_active();
        } else {
            cuda_default_stream_wait_side(
                CUDA_COMMUNICATION_STREAM, nccl_bucket_device, nccl_bucket_device);
            completion->held.clear();
        }
        checkNcclErrors(status);
        return;
    }
    if (defer) {
        // Graph buckets have reserved blocks. The final join will record
        // the completion event once, after all of those groups are queued.
        if (!nccl_bucket_joins_in_graph)
            cuda_side_stream_defer_join(
                CUDA_COMMUNICATION_STREAM, nccl_bucket_device);
        return;
    }
    // Synchronous bucket: group the launches but keep the old ordering, so the
    // default stream is behind the collectives when the scope closes. Also
    // releases the blocks the grouping had to reserve.
    cuda_side_stream_resolve_join(CUDA_COMMUNICATION_STREAM);
    checkNcclErrors(status);
}

bool nccl_comm_wait() {
    return cuda_side_stream_resolve_join(CUDA_COMMUNICATION_STREAM) > 0;
}

static int nccl_local_host_shm_cached = -1;

static bool compute_local_host_shm() {
    if (mpi_world_size <= 1 || mpi_local_size != mpi_world_size) return false;
    const char* p2p_disabled = std::getenv("NCCL_P2P_DISABLE");
    if (p2p_disabled && std::strcmp(p2p_disabled, "1") == 0) return true;
    int count = get_device_count();
    if (count < 2) return false;
    int dev = nccl_device_id;
    int peer = (dev == 0) ? 1 : 0;
    int can_access = 0;
    if (JT_NCCL_RUNTIME(DeviceCanAccessPeer)(&can_access, dev, peer) == JT_NCCL_RUNTIME(Success) && can_access == 0)
        return true;
    return false;
}

bool nccl_is_local_host_shm() {
    if (nccl_local_host_shm_cached < 0)
        nccl_local_host_shm_cached = compute_local_host_shm() ? 1 : 0;
    return nccl_local_host_shm_cached == 1;
}

static constexpr int HOST_SYNC_MAX_RANKS = 64;
static constexpr int HOST_SYNC_MAX_VALS = 64;

struct alignas(64) NcclHostSyncShm {
    std::atomic<uint32_t> arrived;
    std::atomic<uint32_t> sense;
    uint32_t pad[14];
    int64_t slots[2][HOST_SYNC_MAX_RANKS][HOST_SYNC_MAX_VALS];
};

static NcclHostSyncShm* nccl_host_sync_shm = nullptr;
static int nccl_host_sync_fd = -1;
static uint32_t nccl_host_sync_sense = 0;
static string nccl_host_sync_path;

static void nccl_host_sync_cleanup() {
    if (nccl_host_sync_shm) {
        munmap(nccl_host_sync_shm, sizeof(NcclHostSyncShm));
        nccl_host_sync_shm = nullptr;
    }
    if (nccl_host_sync_fd >= 0) {
        close(nccl_host_sync_fd);
        nccl_host_sync_fd = -1;
    }
    nccl_host_sync_sense = 0;
    if (!nccl_host_sync_path.empty()) {
        if (mpi_world_rank == 0) unlink(nccl_host_sync_path.c_str());
        nccl_host_sync_path.clear();
    }
}

static void nccl_host_sync_prepare_rank0(const char* rootinfo, int world_size) {
    if (world_size <= 1 || world_size > HOST_SYNC_MAX_RANKS
            || mpi_local_size != world_size || !rootinfo || !rootinfo[0])
        return;
    string path = string(rootinfo) + ".host_sync";
    string tmp = path + ".tmp";
    int fd = open(tmp.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, (off_t)sizeof(NcclHostSyncShm)) != 0) {
        close(fd);
        unlink(tmp.c_str());
        return;
    }
    void* mem = mmap(nullptr, sizeof(NcclHostSyncShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        unlink(tmp.c_str());
        return;
    }
    std::memset(mem, 0, sizeof(NcclHostSyncShm));
    std::atomic_thread_fence(std::memory_order_release);
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        munmap(mem, sizeof(NcclHostSyncShm));
        close(fd);
        unlink(tmp.c_str());
        return;
    }
    nccl_host_sync_shm = static_cast<NcclHostSyncShm*>(mem);
    nccl_host_sync_fd = fd;
    nccl_host_sync_sense = 0;
    nccl_host_sync_path = path;
}

static void nccl_host_sync_attach_peer(const char* rootinfo, int world_size) {
    if (nccl_host_sync_shm || world_size <= 1 || world_size > HOST_SYNC_MAX_RANKS
            || mpi_local_size != world_size || !rootinfo || !rootinfo[0])
        return;
    string path = string(rootinfo) + ".host_sync";
    int fd = -1;
    for (int tries = 0; tries < 200; ++tries) {
        fd = open(path.c_str(), O_RDWR);
        if (fd >= 0) break;
        struct timespec ts{0, 5000000L}; // 5ms
        nanosleep(&ts, nullptr);
    }
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(NcclHostSyncShm)) {
        close(fd);
        return;
    }
    void* mem = mmap(nullptr, sizeof(NcclHostSyncShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        close(fd);
        return;
    }
    nccl_host_sync_shm = static_cast<NcclHostSyncShm*>(mem);
    nccl_host_sync_fd = fd;
    nccl_host_sync_sense = 0;
    nccl_host_sync_path = path;
}

vector<int64> nccl_host_allgather_int64(const vector<int64>& local_vals) {
    if (!nccl_host_sync_shm || local_vals.empty()
            || (int)local_vals.size() > HOST_SYNC_MAX_VALS
            || mpi_world_size <= 1 || mpi_world_size > HOST_SYNC_MAX_RANKS
            || mpi_world_rank < 0 || mpi_world_rank >= mpi_world_size)
        return {};
    const uint32_t cur = nccl_host_sync_sense;
    const int buf = (int)(cur & 1u);
    const int k = (int)local_vals.size();
    for (int i = 0; i < k; ++i)
        nccl_host_sync_shm->slots[buf][mpi_world_rank][i] = local_vals[i];
    std::atomic_thread_fence(std::memory_order_release);
    const uint32_t prev = nccl_host_sync_shm->arrived.fetch_add(1u, std::memory_order_acq_rel);
    if (prev + 1u == (uint32_t)mpi_world_size) {
        nccl_host_sync_shm->arrived.store(0u, std::memory_order_relaxed);
        nccl_host_sync_shm->sense.store(cur + 1u, std::memory_order_release);
    } else {
        int spins = 0;
        while (nccl_host_sync_shm->sense.load(std::memory_order_acquire) < cur + 1u) {
            if (++spins > 4096) {
                sched_yield();
                spins = 0;
            }
        }
    }
    vector<int64> out((size_t)mpi_world_size * (size_t)k);
    for (int r = 0; r < mpi_world_size; ++r) {
        for (int i = 0; i < k; ++i)
            out[(size_t)r * (size_t)k + (size_t)i] = nccl_host_sync_shm->slots[buf][r][i];
    }
    nccl_host_sync_sense = cur + 1u;
    return out;
}

vector<VarHolder*> nccl_all_reduce_buckets_sparse(
        const vector<VarHolder*>& gradients,
        const vector<int>& bucket_sizes,
        const vector<VarHolder*>& sparse_idx,
        const vector<VarHolder*>& sparse_val,
        bool inplace) {
    static auto reduce = op_constructor<vector<VarPtr>, vector<Var*>&&, int, bool, bool, bool>(
        "nccl_all_reduce_many");
    static auto gather = op_constructor<VarPtr, Var*, int, bool>("nccl_all_gather");
    static auto join = op_constructor<vector<VarPtr>, vector<Var*>&&, bool>("nccl_wait_many");
    USER_CHECK(sparse_idx.size() == sparse_val.size())
        << "sparse_idx and sparse_val must have matching lengths";
    struct OrderScope {
        uint8& order = construction_node_order();
        uint8 previous = order;
        ~OrderScope() { order = previous; }
    } scope;
    scope.order = 1;
    // Local host-staged transfers leave a long enough window for consumers
    // to use early gradients. A single join keeps short plans inexpensive.
    size_t total_dense_bytes = 0;
    for (auto* g : gradients)
        if (g && g->var && g->var->size > 0) total_dense_bytes += (size_t)g->var->size;
    const char* p2p_disabled = std::getenv("NCCL_P2P_DISABLE");
    const bool explicit_p2p_disabled = p2p_disabled && std::strcmp(p2p_disabled, "1") == 0;
    const bool local_host_transport = explicit_p2p_disabled
        || (nccl_is_local_host_shm() && total_dense_bytes >= (16ull << 20));
    const bool per_bucket = local_host_transport
        && bucket_sizes.size() >= 4u
        && !graph_capture_active();
    const size_t total_out = gradients.size() + 2 * sparse_idx.size();
    vector<VarPtr> futures, joined;
    futures.reserve(total_out);
    if (per_bucket) joined.reserve(total_out);
    Var* prev_wait = nullptr;
    for (int size : bucket_sizes) {
        USER_CHECK(size > 0 && size_t(size) <= gradients.size() - futures.size())
            << "invalid gradient bucket length" << size;
        vector<Var*> inputs;
        inputs.reserve(size);
        for (int i = 0; i < size; ++i)
            inputs.push_back(gradients[futures.size() + i]->grad_input());
        auto values = reduce(move(inputs), 0, true, true, inplace);
        if (!futures.empty()) {
            Op* producer = values.front()->input();
            producer->add_inputs(vector<Node*>{futures.back().ptr});
            producer->_inputs.back().reverse().index = -1;
        }
        if (per_bucket) {
            auto completion = std::make_shared<NcclBucketCompletion>();
            static_cast<NcclAllReduceManyOp*>(values.front()->input())->completion = completion;
            vector<Var*> pending;
            pending.reserve(values.size());
            for (const auto& value : values) pending.push_back(value.ptr);
            scope.order = 2;
            auto outputs = join(move(pending), false);
            auto* wait_op = static_cast<NcclWaitManyOp*>(outputs.front()->input());
            wait_op->completion = move(completion);
            if (prev_wait) {
                wait_op->add_inputs(vector<Node*>{prev_wait});
                wait_op->_inputs.back().reverse().index = -1;
            }
            prev_wait = outputs.front().ptr;
            for (auto& value : outputs) joined.emplace_back(move(value));
            scope.order = 1;
        }
        for (auto& value : values) futures.emplace_back(move(value));
    }
    USER_CHECK(futures.size() == gradients.size())
        << "gradient buckets must include every input";
    for (size_t s = 0; s < sparse_idx.size(); ++s) {
        VarHolder* pair[2] = {sparse_idx[s], sparse_val[s]};
        for (int p = 0; p < 2; ++p) {
            auto value = gather(pair[p]->grad_input(), 0, true);
            if (!futures.empty()) {
                Op* producer = value->input();
                producer->add_inputs(vector<Node*>{futures.back().ptr});
                producer->_inputs.back().reverse().index = -1;
            }
            if (per_bucket) {
                auto completion = std::make_shared<NcclBucketCompletion>();
                static_cast<NcclAllGatherOp*>(value->input())->completion = completion;
                vector<Var*> pending{value.ptr};
                scope.order = 2;
                auto outputs = join(move(pending), false);
                auto* wait_op = static_cast<NcclWaitManyOp*>(outputs.front()->input());
                wait_op->completion = move(completion);
                if (prev_wait) {
                    wait_op->add_inputs(vector<Node*>{prev_wait});
                    wait_op->_inputs.back().reverse().index = -1;
                }
                prev_wait = outputs.front().ptr;
                joined.emplace_back(move(outputs.front()));
                scope.order = 1;
            }
            futures.emplace_back(move(value));
        }
    }
    if (futures.empty()) return {};
    if (per_bucket) {
        // Issue the full sequence even when one rank only reads a subset
        // of its gradients. The pending aliases order those reads later.
        scope.order = scope.previous;
        VarHolder last(VarPtr(futures.back().ptr));
        sync({&last}, false, false);
    } else {
        scope.order = 2;
        vector<Var*> pending;
        pending.reserve(futures.size());
        for (const auto& future : futures) pending.push_back(future.ptr);
        auto completion = join(move(pending), true);
        scope.order = scope.previous;
        VarHolder ready(move(completion.front()));
        sync({&ready}, false, false);
        joined.swap(futures);
    }
    vector<VarHolder*> result;
    result.reserve(joined.size());
    for (auto& value : joined) result.push_back(new VarHolder(move(value)));
    return result;
}

vector<VarHolder*> nccl_all_reduce_buckets(const vector<VarHolder*>& gradients,
        const vector<int>& bucket_sizes, bool inplace) {
    return nccl_all_reduce_buckets_sparse(gradients, bucket_sizes, {}, {}, inplace);
}

vector<VarHolder*> nccl_wait_buckets(const vector<VarHolder*>& futures) {
    static auto join = op_constructor<vector<VarPtr>, vector<Var*>&&, bool>("nccl_wait_many");
    if (futures.empty()) return {};
    struct Bucket {
        Op* producer;
        vector<Var*> vars;
    };
    vector<Bucket> buckets;
    bool supported = true;
    for (auto* holder : futures) {
        Var* v = holder->var;
        Op* prod = v ? v->input() : nullptr;
        auto* deferred = dynamic_cast<NcclAllReduceDeferredOp*>(prod);
        auto* many = dynamic_cast<NcclAllReduceManyOp*>(prod);
        auto* gather = dynamic_cast<NcclAllGatherOp*>(prod);
        if (!deferred && !(many && many->defer_join) && !(gather && gather->defer_join)) {
            supported = false;
            break;
        }
        if (buckets.empty() || buckets.back().producer != prod)
            buckets.push_back({prod, {v}});
        else
            buckets.back().vars.push_back(v);
    }
    struct OrderScope {
        uint8& order = construction_node_order();
        uint8 previous = order;
        ~OrderScope() { order = previous; }
    } scope;
    scope.order = 2;
    if (!supported || buckets.size() <= 1) {
        vector<Var*> pending;
        pending.reserve(futures.size());
        for (auto* holder : futures) pending.push_back(holder->var);
        auto outputs = join(move(pending), false);
        vector<VarHolder*> result;
        result.reserve(outputs.size());
        for (auto& value : outputs) result.push_back(new VarHolder(move(value)));
        return result;
    }
    vector<VarHolder*> result;
    result.reserve(futures.size());
    Var* prev_wait = nullptr;
    Var* last_launch = futures.back()->var;
    for (size_t i = 0; i < buckets.size(); ++i) {
        auto completion = std::make_shared<NcclBucketCompletion>();
        if (auto* deferred = dynamic_cast<NcclAllReduceDeferredOp*>(buckets[i].producer))
            deferred->completion = completion;
        else if (auto* many = dynamic_cast<NcclAllReduceManyOp*>(buckets[i].producer))
            many->completion = completion;
        else if (auto* gather = dynamic_cast<NcclAllGatherOp*>(buckets[i].producer))
            gather->completion = completion;
        auto outputs = join(move(buckets[i].vars), false);
        auto* wait_op = static_cast<NcclWaitManyOp*>(outputs.front()->input());
        wait_op->completion = move(completion);
        Var* dep = (i == 0) ? last_launch : prev_wait;
        if (dep) {
            wait_op->add_inputs(vector<Node*>{dep});
            wait_op->_inputs.back().reverse().index = -1;
        }
        prev_wait = outputs.front().ptr;
        for (auto& value : outputs) result.push_back(new VarHolder(move(value)));
    }
    return result;
}

static bool is_pending_zero_broadcast(Var* v);

static bool is_ready_non_collective_base(Var* v) {
    if (!v) return false;
    if (v->is_finished()) return true;
    if (is_pending_zero_broadcast(v)) return true;
    Var* cur = v;
    for (int depth = 0; depth < 6 && cur; ++depth) {
        if (cur->is_finished()) return true;
        Op* prod = cur->input();
        if (!prod) return false;
        if (prod->is_storage_view() || dynamic_cast<TapeOp*>(prod)) {
            if (prod->inputs().size() != 1) return false;
            cur = prod->input(0);
            continue;
        }
        if (prod->is_op(op_ids::broadcast_to())) {
            if (prod->inputs().size() == 0) return false;
            cur = prod->input(0);
            continue;
        }
        if (prod->is_op(op_ids::unary())) {
            auto* u = static_cast<UnaryOp*>(prod);
            if (!u->ns.is_dtype() || u->inputs().size() != 1) return false;
            cur = u->input(0);
            continue;
        }
        if (prod->is_op(op_ids::array())) return true;
        return false;
    }
    return false;
}

vector<int64> nccl_gradient_ready_order(const vector<VarHolder*>& gradients,
                                        const vector<VarHolder*>& written) {
    ExecutorEntryScope entry;
    auto unwrap_views = [](Var* v) -> Var* {
        Var* cur = v;
        for (int depth = 0; depth < 6 && cur && !cur->is_finished(); ++depth) {
            Op* prod = cur->input();
            if (!prod) break;
            if (dynamic_cast<NcclWaitManyOp*>(prod)) return cur;
            if ((prod->is_storage_view() || dynamic_cast<TapeOp*>(prod))
                    && prod->inputs().size() == 1) {
                cur = prod->input(0);
                continue;
            }
            break;
        }
        return cur;
    };
    auto wait_id_of = [&](Var* v) -> int64 {
        Var* cur = unwrap_views(v);
        if (!cur || cur->is_finished()) return -1;
        auto* wait = dynamic_cast<NcclWaitManyOp*>(cur->input());
        if (!wait || !wait->completion) return -1;
        return wait->id;
    };
    vector<int64> order;
    order.reserve(gradients.size());
    for (auto* gradient : gradients) {
        auto* value = unwrap_views(gradient->var);
        int64 wid = wait_id_of(value);
        if (wid >= 0) {
            order.push_back(wid);
            continue;
        }
        if (!value || value->is_finished()) return {};
        auto* si = dynamic_cast<SetitemOp*>(value->input());
        if (!si || si->op != ns_add || si->vs.n != 1 || !si->vs.slices[0].is_var()
                || si->inputs().size() < 3)
            return {};
        Var* base = si->input(0);
        Var* val = si->input(1);
        Var* idx = si->vs.slices[0].var;
        int64 w_val = wait_id_of(val);
        int64 w_idx = wait_id_of(idx);
        if (w_val < 0 || w_idx < 0) return {};
        int64 max_w = std::max(w_val, w_idx);
        int64 w_base = wait_id_of(base);
        if (w_base >= 0) {
            max_w = std::max(max_w, w_base);
        } else if (!is_ready_non_collective_base(base)) {
            return {};
        }
        order.push_back(max_w + 1);
    }
    // Rebatching is safe for updates to distinct physical ranges. Decline
    // pending state initialization and externally supplied overlapping views.
    vector<std::pair<uintptr_t, size_t>> ranges;
    ranges.reserve(written.size());
    for (auto* holder : written) {
        auto* value = holder->var;
        if (!value->is_finished() || !value->mem_ptr) return {};
        ranges.emplace_back(reinterpret_cast<uintptr_t>(value->mem_ptr), value->size);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first - ranges[i - 1].first < ranges[i - 1].second) return {};
    return order;
}

static bool is_pending_zero_broadcast(Var* v) {
    if (!v || v->is_finished()) return false;
    Var* cur = v;
    for (int depth = 0; depth < 4; ++depth) {
        Op* prod = cur->input();
        if (!prod) return false;
        if (prod->is_op(op_ids::unary())) {
            auto* u = static_cast<UnaryOp*>(prod);
            if (!u->ns.is_dtype() || u->inputs().size() != 1) return false;
            cur = u->input(0);
            if (!cur || cur->is_finished()) return false;
            continue;
        }
        if (prod->is_op(op_ids::broadcast_to())) {
            if (prod->inputs().size() == 0) return false;
            cur = prod->input(0);
            if (!cur || cur->is_finished()) return false;
            continue;
        }
        if (prod->is_op(op_ids::array())) {
            auto* arr = static_cast<ArrayOp*>(prod);
            if (cur->num != 1 || !arr->host_value_known()) return false;
            int dsize = cur->dtype().dsize();
            if (dsize <= 0 || dsize > 8) return false;
            uint64_t raw = 0;
            std::memcpy(&raw, arr->ptr<char>(), dsize);
            if (cur->dtype() == ns_float32) {
                float f = 0.0f;
                std::memcpy(&f, &raw, sizeof(f));
                return f == 0.0f;
            }
            if (cur->dtype() == ns_float64) {
                double d = 0.0;
                std::memcpy(&d, &raw, sizeof(d));
                return d == 0.0;
            }
            return raw == 0;
        }
        return false;
    }
    return false;
}

static int count_data_readers(Var* v) {
    int count = 0;
    for (auto out : v->outputs_with_index()) {
        if (out.index >= 0) ++count;
    }
    return count;
}

static Var* unwrap_passthrough(Var* v) {
    static OpId clone_id = get_op_id("clone");
    static OpId reshape_id = get_op_id("reshape");
    Var* cur = v;
    for (int depth = 0; depth < 4 && cur && !cur->is_finished(); ++depth) {
        Op* prod = cur->input();
        if (!prod) break;
        if ((dynamic_cast<TapeOp*>(prod) || prod->is_op(reshape_id) || prod->is_op(clone_id))
                && prod->inputs().size() == 1) {
            Var* src = prod->input(0);
            if (src && !src->is_finished() && src->shape == cur->shape
                    && src->dtype() == cur->dtype() && count_data_readers(src) == 1
                    && cur->is_contiguous() && src->is_contiguous()) {
                cur = src;
                continue;
            }
        }
        break;
    }
    return cur;
}

static bool match_row_scatter_shape(Var* v, Var* idx, Var* val) {
    if (!idx || !val) return false;
    if (v->shape.size() < 2) return false;
    if (val->dtype() != v->dtype()) return false;
    if (idx->dtype() != ns_int32 && idx->dtype() != ns_int64) return false;
    if (idx->shape.size() < 1 || idx->num <= 0 || val->num <= 0) return false;
    if (val->shape.size() != idx->shape.size() + v->shape.size() - 1) return false;
    for (size_t i = 0; i < idx->shape.size(); ++i)
        if (val->shape[i] != idx->shape[i]) return false;
    for (size_t j = 1; j < v->shape.size(); ++j)
        if (val->shape[idx->shape.size() + j - 1] != v->shape[j]) return false;
    return true;
}

static bool match_row_scatter_setitem(
    Var* v, Var*& out_base, Var*& out_idx, Var*& out_val, bool& out_zero_base
) {
    v = unwrap_passthrough(v);
    if (!v || v->is_finished()) return false;
    if (auto* si = dynamic_cast<SetitemOp*>(v->input())) {
        if (si->op != ns_add || si->has_const_val) return false;
        if (si->vs.n != 1 || !si->vs.slices[0].is_var()) return false;
        if (si->inputs().size() < 3) return false;
        Var* base = si->input(0);
        Var* val = si->input(1);
        Var* idx = si->vs.slices[0].var;
        if (!base || !match_row_scatter_shape(v, idx, val)) return false;
        if (base->shape != v->shape || base->dtype() != v->dtype()) return false;
        out_base = base;
        out_idx = idx;
        out_val = val;
        out_zero_base = is_pending_zero_broadcast(base);
        return true;
    }
#ifndef IS_ROCM
    if (auto* fs = dynamic_cast<FastScatterOp*>(v->input())) {
        if (fs->mode != 2 || fs->dim != 0 || fs->alpha != 1.0 || fs->in_place)
            return false;
        Var* idx = fs->idx;
        Var* val = fs->src;
        Var* base = fs->x;
        if (!match_row_scatter_shape(v, idx, val)) return false;
        if (fs->zero_base || !base) {
            out_base = nullptr;
            out_zero_base = true;
        } else {
            if (base->shape != v->shape || base->dtype() != v->dtype()) return false;
            out_base = base;
            out_zero_base = is_pending_zero_broadcast(base);
        }
        out_idx = idx;
        out_val = val;
        return true;
    }
#endif
    return false;
}

vector<VarHolder*> nccl_decompose_sparse_scatter(VarHolder* gradient, int world_size) {
    ExecutorEntryScope entry;
    if (!gradient || !gradient->var || world_size <= 1) return {};
    Var* g = unwrap_passthrough(gradient->var);
    if (g->is_finished() || g->num <= 0 || g->size <= 0) return {};
    NanoString dt = g->dtype();
    if (dt != ns_float32 && dt != ns_bfloat16 && dt != ns_float16) return {};
    if (g->shape.size() < 2) return {};

    Var* base = nullptr;
    Var* idx = nullptr;
    Var* val = nullptr;
    bool zero_base = false;
    if (match_row_scatter_setitem(g, base, idx, val, zero_base)) {
        // matched directly
    } else if (auto* bin = dynamic_cast<BinaryOp*>(g->input())) {
        if (bin->ns != ns_add || bin->inputs().size() < 2) return {};
        Var* bx = bin->input(0);
        Var* by = bin->input(1);
        Var* sb = nullptr;
        bool sb_zero = false;
        if (match_row_scatter_setitem(by, sb, idx, val, sb_zero) && sb_zero) {
            base = unwrap_passthrough(bx);
            zero_base = is_pending_zero_broadcast(base);
        } else if (match_row_scatter_setitem(bx, sb, idx, val, sb_zero) && sb_zero) {
            base = unwrap_passthrough(by);
            zero_base = is_pending_zero_broadcast(base);
        } else {
            return {};
        }
    } else {
        return {};
    }

    if (!zero_base) {
        if (!base || base->is_finished() || base->shape != g->shape || base->dtype() != dt)
            return {};
        if (count_data_readers(base) != 1) return {};
    }

    // Require at least 8 MiB table and >= 2x communication volume reduction
    // (AllGather of idx + val vs dense AllReduce of the full table).
    const size_t table_bytes = static_cast<size_t>(g->size);
    const size_t val_bytes = static_cast<size_t>(val->num) * static_cast<size_t>(val->dsize());
    const size_t idx_bytes = static_cast<size_t>(idx->num) * static_cast<size_t>(idx->dsize());
    const size_t gather_bytes = static_cast<size_t>(world_size) * (val_bytes + idx_bytes);
    if (table_bytes < (8u << 20) || gather_bytes * 2 > table_bytes) return {};

    vector<VarHolder*> out;
    out.reserve(zero_base ? 2 : 3);
    out.push_back(new VarHolder(idx));
    out.push_back(new VarHolder(val));
    if (!zero_base) out.push_back(new VarHolder(base));
    return out;
}

VarHolder* nccl_scatter_add_inplace(VarHolder* base, VarHolder* idx, VarHolder* val) {
    static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
    USER_CHECK(base && base->var && idx && idx->var && val && val->var)
        << "nccl_scatter_add_inplace requires non-null tensors";
    struct OrderScope {
        uint8& order = construction_node_order();
        uint8 previous = order;
        ~OrderScope() { order = previous; }
    } scope;
    scope.order = 2;
    VarSlices vs(1);
    vs.slices[0].set_var(idx->var);
    VarPtr out = make_setitem(base->var, move(vs), val->var, ns_add);
    Var* b = base->var;
    if (b && !b->is_finished() && b->num >= 0 && !b->mem_ptr
            && b->is_contiguous() && count_data_readers(b) == 1) {
        out->share_with(b);
    }
    return new VarHolder(move(out));
}

void nccl_p2p_sync() {
    // Same-fate as the collectives' join: the side stream is process-global
    // per device but the default stream is `cudaStreamPerThread`, so the wait
    // has to be recorded on the calling thread's stream, and the caller has
    // to sync that same stream. Point-to-point callers run on the Python
    // thread -- `Var::sync` never hands a batch to the async worker -- so the
    // two are the same thread here.
    int device = current_device();
    cuda_default_stream_wait_side(CUDA_COMMUNICATION_STREAM, device, device);
    auto compute = backend_stream({accelerator_backend_id(), device}, BackendStreamKind::Compute);
    backend_ops(accelerator_backend_id()).stream_synchronize(compute);
}
#ifdef JT_NCCL_NO_MPI
// Normally defined by mpi_wrapper.cc; provide them for the MPI-free build (the
// NCCL env/file rendezvous path / other nccl ops reference these). Only defined
// here when MPI is excluded, so there is no duplicate symbol in the MPI build.
int mpi_world_size = 1;
int mpi_world_rank = 0;
int mpi_local_size = 1;
int mpi_local_rank = 0;
bool inside_mpi = false;
bool use_device_mpi = false;
#endif


struct NcclProcessGroupState {
    ncclComm_t communicator = nullptr;
    vector<int> ranks;
    int local_rank = -1;
    bool owns_communicator = false;
};

static vector<NcclProcessGroupState> nccl_process_groups;
static bool nccl_comm_created = false;

static NcclProcessGroupState& nccl_process_group(int group_id) {
    if (group_id < 0 || group_id >= (int)nccl_process_groups.size())
        LOGf << "NCCL process group" << group_id << "does not exist";
    return nccl_process_groups[group_id];
}

ncclComm_t nccl_process_group_comm(int group_id) {
    if (nccl_world_pending) nccl_ensure_world_ready(current_device());
    auto& group = nccl_process_group(group_id);
    if (group.local_rank < 0 || !group.communicator)
        LOGf << "global rank" << mpi_world_rank << "is not a member of NCCL"
             << "process group" << group_id;
    return group.communicator;
}

int nccl_process_group_size(int group_id) {
    return (int)nccl_process_group(group_id).ranks.size();
}

int nccl_process_group_rank(int group_id) {
    return nccl_process_group(group_id).local_rank;
}

// NCCL's p2p transport treats a refused peer access as fatal, and the error it
// raises -- "unhandled cuda error" -- names neither the cause nor the cure. Name
// both before it escapes: NCCL's own explanation goes to stderr, which a test
// runner capturing output turns into a bare SIGABRT with nothing to go on.
static ncclComm_t init_nccl_comm(int world_size, int world_rank,
                                 const ncclUniqueId& unique_id) {
    ncclComm_t communicator = nullptr;
    auto result = ncclCommInitRank(
        &communicator, world_size, unique_id, world_rank);
    if (result == ncclSuccess) return communicator;
    // `result` is an ncclResult_t. Feeding it to checkCudaErrors reported it as
    // a *CUDA* error ("unhandled cuda error") and dropped NCCL's own string, so
    // the one piece of information that names the failure never reached the log.
    LOGe << "ncclCommInitRank failed:" << ncclGetErrorString(result)
         << "\n  If NCCL reports that peer access is unsupported, this machine"
            " cannot do direct GPU-to-GPU transfers. Set NCCL_P2P_DISABLE=1 to"
            " route the collectives through shared memory instead."
         << "\n  Set NCCL_DEBUG=INFO for NCCL's own account of the failure.";
    // No communicator means the group cannot be used at all; carry NCCL's string
    // rather than a CUDA code that points at the wrong subsystem.
    LOGf << "ncclCommInitRank failed:" << ncclGetErrorString(result);
    return nullptr;
}


// ---------------------------------------------------------------------------
// Watchdog: notice that a peer has died, instead of waiting for it forever.
//
// When a rank dies, the survivors stay parked in the collective they were
// running -- no message, no exit, GPUs at 100%. Measured on two 4090s: kill
// rank 1 mid-all_reduce and rank 0 was still sitting there two minutes later
// with nothing printed since the step before. Neither ncclCommGetAsyncError
// nor ncclCommAbort appeared anywhere in this tree.
//
// Two detectors, because one is not enough:
//
// * ncclCommGetAsyncError. This is the documented way, and it is what catches
//   a network transport dropping a connection. It did NOT catch the case
//   above: with both ranks on one host and no peer access (NCCL_P2P_DISABLE=1,
//   which this box needs), the transport is shared memory, there is no socket
//   to break, and the communicator stays in ncclSuccess while the kernel spins.
// * Peer heartbeats. Every rank touches <rootinfo>.hb<rank> once per interval
//   in this same thread; a rank whose file has not changed for
//   JT_NCCL_WATCHDOG_STALE_S is gone. This works whatever the transport is,
//   and unlike the async error it can say WHICH rank stopped -- the thing the
//   operator actually needs, and something NCCL's API never reports. It needs
//   the shared-file rendezvous, which already requires storage every rank can
//   see; under mpirun there is no such file and the launcher kills the job
//   itself, so only the async check runs there.
//
// Staleness is judged by "this file has not changed in N seconds of MY clock",
// never by comparing a file's mtime to my clock, so a shared filesystem whose
// clock differs from this host's does not make every peer look dead.
//
// Either detector then calls ncclCommAbort, which raises the flag NCCL's
// device kernels poll: the stuck collective returns an error instead of
// spinning, and the rank dies the ordinary way, through checkCudaErrors, with
// a traceback naming the operator.
//
// JT_NCCL_WATCHDOG_INTERVAL_S: poll/heartbeat period, default 5s; <= 0
// disables the thread. JT_NCCL_WATCHDOG_STALE_S: how long a peer's heartbeat
// may stand still before it counts as dead, default 4x the interval.
// JT_NCCL_WATCHDOG_GRACE_S: how long to wait after the abort for this rank to
// die on its own before the thread ends the process, default 30s; <= 0 means
// never, which is the pre-8.09 behavior of hanging indefinitely.
// ---------------------------------------------------------------------------
static std::thread nccl_watchdog_thread;
static std::atomic<bool> nccl_watchdog_stop{false};
static pid_t nccl_watchdog_pid = 0;

static double nccl_env_seconds(const char* name, double fallback) {
    if (const char* env = getenv(name)) {
        char* end = nullptr;
        double v = strtod(env, &end);
        if (end != env) return v;
        LOGw << "NCCL:" << name << "is not a number (" >> env >> "), using"
             << fallback;
    }
    return fallback;
}

// Sleep up to `seconds`, waking early if asked to stop. False means stop.
static bool nccl_watchdog_sleep(double seconds) {
    const double slice = 0.05;
    for (double slept = 0; slept < seconds; slept += slice) {
        if (nccl_watchdog_stop.load(std::memory_order_relaxed)) return false;
        struct timespec ts{0, (long)(slice * 1e9)};
        nanosleep(&ts, nullptr);
    }
    return !nccl_watchdog_stop.load(std::memory_order_relaxed);
}

static string nccl_heartbeat_path(const string& rootinfo, int rank) {
    return rootinfo + ".hb" + S(rank);
}

// Touch our own heartbeat. Creating it when absent covers the first round and
// an operator who cleaned the directory mid-run.
static void nccl_heartbeat_touch(const string& path) {
    if (utimensat(AT_FDCWD, path.c_str(), nullptr, 0) == 0) return;
    FILE* f = fopen(path.c_str(), "wb");
    if (f) { fclose(f); return; }
    static bool complained = false;
    if (!complained) {
        complained = true;
        LOGw << "NCCL watchdog: cannot write heartbeat" << path >> ":"
             << strerror(errno)
             << "-- peers will consider this rank dead. Only the async-error"
                " check is left here.";
    }
}

// One peer's heartbeat as this rank has observed it. `stalled_for` is measured
// on the local steady clock, so the shared filesystem's clock is never
// compared with this host's.
struct nccl_peer_beat {
    bool seen = false;
    struct timespec mtime {0, 0};
    std::chrono::steady_clock::time_point last_change;
};

static void nccl_watchdog_die(int world_rank, double grace, const string& why) {
    LOGe << "NCCL watchdog: rank" << world_rank >> ":" << why
         << "\n  Every surviving rank would otherwise wait for the missing one"
            " indefinitely -- no error, no exit, GPUs at 100%. Aborting the"
            " communicator, so the collective in flight fails instead of"
            " spinning."
         << "\n  The first failing rank's log is the cause; this message is"
            " only the consequence."
         << "\n  JT_NCCL_WATCHDOG_INTERVAL_S=0 disables this check.";
    auto& world = nccl_process_group(0);
    ncclCommAbort(world.communicator);
    world.communicator = nullptr;
    // An aborted communicator must not then be destroyed; tell nccl_shutdown
    // there is nothing left to tear down.
    nccl_comm_created = false;
    if (grace <= 0) return;
    // The abort should let this rank die through its own error path. If it
    // does not, it is stuck somewhere NCCL cannot reach, and the choice is
    // between ending it and hanging forever -- hanging forever is the thing
    // being removed.
    if (!nccl_watchdog_sleep(grace)) return;
    LOGe << "NCCL watchdog: rank" << world_rank << "still alive" << grace
         << "s after the abort; exiting the process.";
    flush_log();
    std::_Exit(1);
}

static void nccl_watchdog_loop(double interval, double stale, double grace,
                               int world_size, int world_rank, string rootinfo,
                               vector<int> monitored_ranks) {
    const bool beats = rootinfo.size();
    const string own = beats ? nccl_heartbeat_path(rootinfo, world_rank) : "";
    vector<nccl_peer_beat> peers(beats ? world_size : 0);
    auto now = std::chrono::steady_clock::now();
    for (auto& p : peers) p.last_change = now;

    while (nccl_watchdog_sleep(interval)) {
        if (beats) nccl_heartbeat_touch(own);

        ncclResult_t async = ncclSuccess;
        // A failure of the query itself is not a peer failure; only the stop
        // flag ends this loop.
        if (ncclCommGetAsyncError(nccl_process_group_comm(0), &async) == ncclSuccess &&
            async != ncclSuccess && async != ncclInProgress) {
            nccl_watchdog_die(world_rank, grace,
                string("the communicator reports ") + ncclGetErrorString(async) +
                ", which means a peer connection failed");
            return;
        }
        if (!beats) continue;

        now = std::chrono::steady_clock::now();
        string dead;
        for (int r : monitored_ranks) {
            if (r == world_rank) continue;
            auto& p = peers[r];
            struct stat st;
            if (stat(nccl_heartbeat_path(rootinfo, r).c_str(), &st) == 0) {
                if (!p.seen || st.st_mtim.tv_sec != p.mtime.tv_sec ||
                        st.st_mtim.tv_nsec != p.mtime.tv_nsec) {
                    p.seen = true;
                    p.mtime = st.st_mtim;
                    p.last_change = now;
                    continue;
                }
            }
            double stalled = std::chrono::duration<double>(
                now - p.last_change).count();
            if (stalled > stale)
                dead += (dead.size() ? ", " : "") + S(r) +
                        " (silent for " + S((int)stalled) + "s)";
        }
        if (dead.size()) {
            nccl_watchdog_die(world_rank, grace,
                "rank(s) " + dead + " stopped updating their heartbeat, so"
                " they are gone");
            return;
        }
    }
}

static string nccl_watchdog_own_beat;

static void nccl_watchdog_start(int world_size, int world_rank,
                                const char* rootinfo) {
    if (world_size <= 1) return;   // no peer to lose
    double interval = nccl_env_seconds("JT_NCCL_WATCHDOG_INTERVAL_S", 5.0);
    if (interval <= 0) {
        LOGv << "NCCL watchdog disabled by JT_NCCL_WATCHDOG_INTERVAL_S";
        return;
    }
    double stale = nccl_env_seconds("JT_NCCL_WATCHDOG_STALE_S", 4 * interval);
    double grace = nccl_env_seconds("JT_NCCL_WATCHDOG_GRACE_S", 30.0);
    string rf = (rootinfo && rootinfo[0]) ? string(rootinfo) : string();
    vector<int> monitored_ranks;
    if (const char* peers = getenv("JT_NCCL_LOCAL_WORLD_RANKS")) {
        // Multi-node agents supervise remote nodes through TCPStore. These
        // files are local: never treat a missing remote file as a dead rank.
        const char* cursor = peers;
        unordered_set<int> seen;
        while (*cursor) {
            char* end = nullptr;
            long rank = strtol(cursor, &end, 10);
            if (end == cursor || rank < 0 || rank >= world_size ||
                    !seen.insert((int)rank).second || (*end && *end != ','))
                LOGf << "invalid JT_NCCL_LOCAL_WORLD_RANKS" << peers;
            monitored_ranks.push_back((int)rank);
            if (!*end) break;
            cursor = end + 1;
            if (!*cursor) LOGf << "invalid trailing comma in JT_NCCL_LOCAL_WORLD_RANKS";
        }
        if (!seen.count(world_rank))
            LOGf << "JT_NCCL_LOCAL_WORLD_RANKS does not include this rank" << world_rank;
    } else {
        for (int rank=0; rank<world_size; ++rank) monitored_ranks.push_back(rank);
    }
    if (rf.size()) nccl_watchdog_own_beat = nccl_heartbeat_path(rf, world_rank);
    nccl_watchdog_pid = getpid();
    nccl_watchdog_thread = std::thread(nccl_watchdog_loop, interval, stale,
                                       grace, world_size, world_rank, rf, monitored_ranks);
    LOGv << "NCCL watchdog: every" << interval >> "s, peers stale after"
         << stale >> "s, heartbeats" << (rf.size() ? "on" : "off");
}

static void nccl_watchdog_join() {
    if (!nccl_watchdog_thread.joinable()) return;
    if (getpid() != nccl_watchdog_pid) {
        // A fork()ed child (jittor's dataset workers fork). Only the calling
        // thread survives a fork, so this handle names a thread that does not
        // exist here: joining it is undefined, and ~std::thread on a joinable
        // handle is std::terminate. Detach is neither.
        nccl_watchdog_thread.detach();
        return;
    }
    nccl_watchdog_stop.store(true, std::memory_order_relaxed);
    nccl_watchdog_thread.join();
    // Leaving a stale heartbeat behind would make the next job started against
    // the same rootinfo path see a peer that is not there.
    if (nccl_watchdog_own_beat.size()) {
        remove(nccl_watchdog_own_beat.c_str());
        nccl_watchdog_own_beat.clear();
    }
}

// See cublas_shutdown: report, never raise, and idempotent. A rank that is
// already failing is exactly the one whose communicator will refuse to be
// destroyed, and it must still be able to print why it failed.
static void destroy_nccl_communicator(ncclComm_t communicator) {
    const auto status = ncclCommDestroy(communicator);
    if (status != ncclSuccess)
        std::fprintf(stderr, "NCCL communicator destroy failed: %s\n", ncclGetErrorString(status));
}

void nccl_shutdown() {
    nccl_world_pending = false;
    nccl_pending_unique_id.clear();
    // The watchdog polls the WORLD communicator; it has to be gone before any
    // process-group communicator is destroyed.
    nccl_watchdog_join();
    nccl_host_sync_cleanup();
    nccl_local_host_shm_cached = -1;
    for (int i=(int)nccl_process_groups.size()-1; i>=1; --i) {
        auto& group = nccl_process_groups[i];
        if (group.owns_communicator && group.communicator) {
            destroy_nccl_communicator(group.communicator);
            group.communicator = nullptr;
        }
    }
    if (!nccl_comm_created) {
        nccl_process_groups.clear();
        return;
    }
    nccl_comm_created = false;
    auto& world = nccl_process_group(0);
    if (world.communicator)
        destroy_nccl_communicator(world.communicator);
    world.communicator = nullptr;
    nccl_process_groups.clear();
}

bool nccl_cancel_pending_init() {
    if (!nccl_world_pending) return false;
    nccl_shutdown();
    inside_mpi = false;
    use_device_mpi = false;
    mpi_world_rank = mpi_local_rank = 0;
    mpi_world_size = mpi_local_size = 1;
    return true;
}

int nccl_comm_device() {
    if (!nccl_comm_created || nccl_world_pending) return -1;
    return nccl_device_id;
}

static void register_nccl_world_group(ncclComm_t communicator,
                                      int world_size, int world_rank) {
    NcclProcessGroupState group;
    group.communicator = communicator;
    group.local_rank = world_rank;
    group.ranks.reserve(world_size);
    for (int rank=0; rank<world_size; ++rank) group.ranks.push_back(rank);
    nccl_process_groups.clear();
    nccl_process_groups.push_back(group);
    nccl_comm_created = communicator != nullptr;
}

static int create_nccl_process_group(vector<int> ranks, const vector<int>* supplied_id) {
    if (nccl_world_pending) nccl_ensure_world_ready(current_device());
    if (!nccl_comm_created || nccl_process_groups.empty())
        LOGf << "NCCL WORLD communicator must be initialized before creating"
                " a process group";
    if (ranks.empty()) LOGf << "NCCL process group ranks cannot be empty";

    unordered_set<int> seen;
    int local_rank = -1;
    for (int i=0; i<(int)ranks.size(); ++i) {
        int rank = ranks[i];
        if (rank < 0 || rank >= mpi_world_size)
            LOGf << "NCCL process group rank" << rank << "is outside world size"
                 << mpi_world_size;
        if (!seen.insert(rank).second)
            LOGf << "NCCL process group contains duplicate rank" << rank;
        if (rank == mpi_world_rank) local_rank = i;
    }

    int group_id = (int)nccl_process_groups.size();
    ncclUniqueId group_unique_id;
    const int root = ranks[0];
    if (supplied_id) {
        unpack_nccl_unique_id(*supplied_id, group_unique_id);
    } else {
#ifdef JT_NCCL_NO_MPI
    const char* rootinfo = getenv("JT_NCCL_ROOTINFO_FILE");
    if (!rootinfo || !rootinfo[0])
        LOGf << "NCCL process groups require JT_NCCL_ROOTINFO_FILE in"
                " MPI-free mode";
    string group_path = string(rootinfo) + ".pg" + S(group_id);
    rendezvous_require_unlocked((int)ranks.size(), "NCCL ProcessGroup(env)");
    if (mpi_world_rank == root) {
        checkNcclErrors(ncclGetUniqueId(&group_unique_id));
        if (ranks.size() > 1)
            rendezvous_write(group_path, &group_unique_id,
                             sizeof(group_unique_id));
    } else if (local_rank >= 0) {
        rendezvous_read(group_path, &group_unique_id, sizeof(group_unique_id),
                        mpi_world_rank, "the NCCL process-group unique id");
    }
#else
    // new_group is collective over WORLD even for non-members. Broadcasting
    // the new id on MPI_COMM_WORLD gives every rank the same group sequence;
    // only members then enter ncclCommInitRank.
    rendezvous_require_unlocked(mpi_world_size, "NCCL ProcessGroup(MPI)");
    if (mpi_world_rank == root)
        checkNcclErrors(ncclGetUniqueId(&group_unique_id));
    nccl_mpi_bcast((void*)&group_unique_id, sizeof(group_unique_id), root);
#endif
    }

    NcclProcessGroupState group;
    group.ranks = ranks;
    group.local_rank = local_rank;
    if (local_rank >= 0) {
        // `ncclCommInitRank` builds the communicator on the *current* device.
        // The world path selects this rank's device explicitly (see nccl_init,
        // where `nccl_device_id` is derived from the local rank); this path used
        // to inherit whatever the process last set. Rank 0 was right by accident
        // because its device is already 0, and every other rank created its
        // group communicator against the wrong device -- the first collective on
        // it then failed on that rank alone (illegal address, unhandled CUDA
        // error, invalid resource handle, depending on what the broken launch
        // hit). Match the world path.
        set_current_device(nccl_device_id);
        checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(nccl_device_id));
        group.communicator = init_nccl_comm(
            (int)ranks.size(), local_rank, group_unique_id);
        group.owns_communicator = true;
    }
    nccl_process_groups.push_back(group);
    return group_id;
}

int nccl_create_process_group(vector<int> ranks) {
    return create_nccl_process_group(move(ranks), nullptr);
}

int nccl_create_process_group_with_unique_id(vector<int> ranks, vector<int> unique_id) {
    return create_nccl_process_group(move(ranks), &unique_id);
}

// See nccl_wrapper.h for why this is a function called from Python rather than
// the static constructor it used to be. nccl_comm_created (set by
// init_nccl_comm, cleared by nccl_shutdown) is the "already done" flag, so
// there is one piece of state rather than two that can disagree.
static void nccl_init_on_device(int device, bool defer_device) {
    if (nccl_comm_created) return;
    int device_count = get_device_count();
    if (!device_count) return;
    // ---- MPI-free env/file rendezvous (torchrun-style; NO mpirun) ----
    // The launcher sets JT_NCCL_WORLD_SIZE/RANK/LOCAL_RANK/ROOTINFO_FILE per rank.
    // rank 0 writes ncclGetUniqueId to the file; others poll+read it; then all call
    // ncclCommInitRank. Mirrors the Ascend HCCL env path so NVIDIA multi-card DDP
    // works without MPI too (constraint: both backends supported).
    if (const char* env_ws = getenv("JT_NCCL_WORLD_SIZE")) {
        int world_size = std::atoi(env_ws);
        const char* env_r = getenv("JT_NCCL_RANK");
        const char* env_lr = getenv("JT_NCCL_LOCAL_RANK");
        const char* rf = getenv("JT_NCCL_ROOTINFO_FILE");
        int world_rank = env_r ? std::atoi(env_r) : 0;
        int local_rank = env_lr ? std::atoi(env_lr) : 0;
        mpi_world_size = world_size;
        mpi_world_rank = world_rank;
        const char* env_ls = getenv("LOCAL_WORLD_SIZE");
        mpi_local_size = env_ls ? std::atoi(env_ls) : world_size;
        if (mpi_local_size < 1 || mpi_local_size > world_size)
            LOGf << "NCCL(env): invalid LOCAL_WORLD_SIZE" << mpi_local_size;
        mpi_local_rank = local_rank;
        inside_mpi = true;
        // Validate rank and world size before accepting defer_device or mutating device state.
        if (world_size < 1 || world_rank < 0 || world_rank >= world_size)
            LOGf << "NCCL(env): JT_NCCL_RANK=" >> world_rank
                 << "is not a rank of a JT_NCCL_WORLD_SIZE=" >> world_size << "job.";
        if (defer_device) {
            // Rank and size remain available before the first CUDA collective without
            // clobbering any preselected CUDA device on multi-GPU ranks.
            int cur_dev = current_device();
            nccl_device_id = device >= 0 ? device : (cur_dev >= 0 ? cur_dev : (local_rank % device_count));
            use_device_mpi = true;
            register_nccl_world_group(nullptr, world_size, world_rank);
            nccl_world_pending = true;
            return;
        }
        USER_CHECK(!graph_capture_active())
            << "Cannot initialize pending NCCL communicator inside CUDA graph capture.";
        rendezvous_require_unlocked(world_size, "NCCL(env)");
        nccl_device_id = device >= 0 ? device : (local_rank % device_count);
        // Through the placement runtime rather than straight to the driver, so
        // the memory pools and the library handles agree with it about which
        // device this rank is on.
        set_current_device(nccl_device_id);
        checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(nccl_device_id));
        bool supplied_unique_id = !nccl_pending_unique_id.empty();
        if (supplied_unique_id) {
            unpack_nccl_unique_id(nccl_pending_unique_id, id);
        }
        if (!supplied_unique_id && world_size > 1 && (!rf || !rf[0]))
            LOGf << "NCCL(env): JT_NCCL_WORLD_SIZE=" >> world_size
                 << "but JT_NCCL_ROOTINFO_FILE is not set. Every rank needs the"
                    " same path, on a filesystem all of them share, to exchange"
                    " the NCCL unique id.";
        if (world_rank == 0)
            nccl_host_sync_prepare_rank0(rf, world_size);
        if (!supplied_unique_id && world_rank == 0) {
            checkNcclErrors(ncclGetUniqueId(&id));
            if (rf && rf[0])
                rendezvous_write(rf, &id, sizeof(id));
        } else if (!supplied_unique_id) {
            rendezvous_read(rf, &id, sizeof(id), world_rank, "the NCCL unique id");
        }
        if (world_rank != 0)
            nccl_host_sync_attach_peer(rf, world_size);
        nccl_local_host_shm_cached = -1;
        use_device_mpi = true;
        register_nccl_world_group(
            init_nccl_comm(world_size, world_rank, id),
            world_size, world_rank);
        nccl_pending_unique_id.clear();
        nccl_world_pending = false;
        nccl_watchdog_start(world_size, world_rank, rf);
        LOGi << "NCCL(env) init success dev" << nccl_device_id
             << "rank" << world_rank << "/" << world_size;
        return;
    }
#ifndef JT_NCCL_NO_MPI
    // MPI bootstrap (mpirun path). Compiled out in the MPI-free env/file build.
    if (!inside_mpi) return;
    nccl_device_id = mpi_local_rank;
    if (mpi_local_rank >= device_count) {
        LOGw << "mpi_local_rank(">>mpi_local_rank>>") is larger than device_count("
            >>device_count>>")";
        nccl_device_id = nccl_device_id % device_count;
    }
    LOGv << "NCCL init in device" << nccl_device_id << "local_rank" << mpi_local_rank;
    set_current_device(nccl_device_id);
    checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(nccl_device_id));
    if (mpi_local_size > device_count) {
        // NCCL not support multiple process on one GPU,
        // failback use MPI
        return;
    }
    nccl_local_host_shm_cached = -1;
    if (nccl_is_local_host_shm() && !std::getenv("NCCL_SHM_USE_CUDA_MEMCPY")) {
        setenv("NCCL_SHM_USE_CUDA_MEMCPY", "1", 0);
    }
    use_device_mpi = true;
    rendezvous_require_unlocked(mpi_world_size, "NCCL(MPI)");
    if (mpi_world_rank == 0)
        checkNcclErrors(ncclGetUniqueId(&id));
    nccl_mpi_bcast((void *)&id, sizeof(id), 0);
    register_nccl_world_group(
        init_nccl_comm(mpi_world_size, mpi_world_rank, id),
        mpi_world_size, mpi_world_rank);
    nccl_watchdog_start(mpi_world_size, mpi_world_rank, nullptr);
#endif
}

void nccl_init() {
    nccl_init_on_device(-1, false);
}

static void nccl_ensure_world_ready(int device) {
    if (nccl_world_pending) nccl_init_on_device(device, false);
}

vector<int> nccl_get_unique_id() {
    ncclUniqueId generated;
    checkNcclErrors(ncclGetUniqueId(&generated));
    vector<int> result(sizeof(generated));
    for (int i=0; i<(int)result.size(); ++i)
        result[i] = ((unsigned char*)&generated)[i];
    return result;
}

void nccl_init_with_unique_id(vector<int> unique_id, bool defer_device) {
    nccl_pending_unique_id = move(unique_id);
    nccl_init_on_device(-1, defer_device);
    if (!nccl_world_pending) nccl_pending_unique_id.clear();
}

namespace {
bool nccl_direct_dtype_supported(NanoString dtype, ncclDataType_t& out) {
    if (dtype == ns_float32) { out = ncclFloat; return true; }
    if (dtype == ns_float16) { out = ncclHalf; return true; }
    if (dtype == ns_bfloat16) { out = ncclBfloat16; return true; }
    if (dtype == ns_float64) { out = ncclFloat64; return true; }
    if (dtype == ns_int32) { out = ncclInt; return true; }
    if (dtype == ns_int64) { out = ncclInt64; return true; }
    if (dtype == ns_uint8) { out = ncclUint8; return true; }
    return false;
}

bool nccl_direct_reduce_op(const string& op, NanoString /*dtype*/, ncclRedOp_t& out) {
    if (op == "sum") { out = ncclSum; return true; }
    if (op == "prod" || op == "product") { out = ncclProd; return true; }
    if (op == "max") { out = ncclMax; return true; }
    if (op == "min") { out = ncclMin; return true; }
    return false;
}

bool nccl_direct_mutable_ok(VarHolder* h, bool no_grad, int& dev_out) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!h || !h->var) return false;
    Var* dst = h->var;
    if (dst->num <= 0 || !dst->mem_ptr || !dst->is_finished()
            || !dst->allocator || !dst->allocator->is_cuda()
            || !dst->is_contiguous()
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed))
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != accelerator_backend_id())
        return false;
    if (!no_grad) {
        if (!dst->is_stop_grad()) return false;
        if (h->view && h->view->base && h->view->base->var && !h->view->base->var->is_stop_grad())
            return false;
    }
    if (h->view && !h->storage_view_is_physical()) return false;
    VarHolder* view_base = (h->view && h->view->base) ? h->view->base : h;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }
    const int dev_id = dst->device_id < 0 ? allocation_device(dst->allocator).index : dst->device_id;
    if (dev_id < 0 || dev_id != current_device()) return false;
    if (!nccl_world_pending && nccl_comm_created && dev_id != nccl_device_id) return false;

    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst->mem_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    bool saw_saved_ver = false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto check_member = [&](Var* m) -> bool {
            if (!m) return true;
            bool overlaps = (m == dst);
            if (!overlaps && m->mem_ptr && m->allocator == dst->allocator
                    && m->allocation == dst->allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return true;
            if (m->capture_owners) return false;
            if (m->input() && !m->input()->saved_storage_versions.empty()) {
                if (!(m->is_finished() && m->mem_ptr && m->input()->is_finished()))
                    return false;
                saw_saved_ver = true;
            }
            for (Op* out_op : m->_outputs) {
                if (finished_view_op_blocks_inplace_write(out_op, saw_saved_ver))
                    return false;
            }
            return true;
        };
        if (!check_member(dst)) return false;
        if (dst->share_next) {
            for (Var* m = dst->share_next; m != dst; m = m->share_next)
                if (!check_member(m)) return false;
        }
    }
    if (saw_saved_ver && !saved_storage_readers({dst}).empty())
        return false;
    dev_out = dev_id;
    return true;
}

// Outputs and persistent views can share both a storage token and a logical
// view version. Record each counter once across the entire collective.
void nccl_direct_note_written(VarHolder* h, vector<const void*>* written = nullptr) {
    vector<const void*> local_written;
    if (!written) {
        local_written.reserve(16);
        written = &local_written;
    }
    auto first_write = [&](const void* token) {
        if (std::find(written->begin(), written->end(), token) != written->end())
            return false;
        written->push_back(token);
        return true;
    };
    Var* dst = h->var;
    auto version = dst->storage_version_token();
    if (first_write(version.get()))
        version->value.fetch_add(1, std::memory_order_relaxed);
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst->mem_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto invalidate_peer = [&](Var* m) {
            if (!m || m == dst) return;
            bool overlaps = false;
            if (m->mem_ptr && m->allocator == dst->allocator
                    && m->allocation == dst->allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return;
            auto peer = m->peek_storage_version();
            if (peer && peer != version)
                peer->externally_visible.store(true, std::memory_order_relaxed);
        };
        if (dst->share_next) {
            for (Var* m = dst->share_next; m != dst; m = m->share_next)
                invalidate_peer(m);
        }
    }
    auto ver = h->ensure_autograd_alias()->version;
    if (first_write(ver.get())) ++*ver;
    if (h->view && h->view->base) {
        auto bver = h->view->base->ensure_autograd_alias()->version;
        if (bver != ver && first_write(bver.get())) ++*bver;
    }
}
} // namespace

bool nccl_direct_all_reduce(VarHolder* dst_h, int group_id, string op, bool no_grad) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!dst_h || !dst_h->var) return false;
    ncclDataType_t dt;
    ncclRedOp_t red_op;
    if (!nccl_direct_dtype_supported(dst_h->var->dtype(), dt)) return false;
    if (!nccl_direct_reduce_op(op, dst_h->var->dtype(), red_op)) return false;
    if (!dst_h->var->is_finished()) dst_h->sync(false, false);
    int dev_id = -1;
    if (!nccl_direct_mutable_ok(dst_h, no_grad, dev_id)) return false;
    auto comm = nccl_process_group_comm(group_id);
    if (!comm) return false;
    ExecutorEntryScope entry;
    nccl_direct_note_written(dst_h);
    backend_compute_stream_acquire();
    auto stream = nccl_stream_begin();
    {
        StepTraceDirectOpScope trace("nccl_direct_all_reduce", dev_id, dst_h->var->size);
        checkNcclErrors(ncclAllReduce(
            dst_h->var->mem_ptr, dst_h->var->mem_ptr,
            dst_h->var->num, dt, red_op, comm, stream));
    }
    nccl_stream_end(dst_h->var, nullptr);
    backend_compute_stream_release(1ull << dev_id);
    return true;
}

bool nccl_direct_broadcast(VarHolder* dst_h, int root, int group_id, bool no_grad) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!dst_h || !dst_h->var || group_id < 0 || group_id >= (int)nccl_process_groups.size())
        return false;
    const int world_size = nccl_process_group_size(group_id);
    if (world_size <= 1 || nccl_process_group_rank(group_id) < 0
            || root < 0 || root >= world_size) return false;
    ncclDataType_t dt;
    const auto dtype = dst_h->var->dtype();
    if (dtype == ns_bool) dt = nccl_broadcast_dtype(dtype);
    else if (!nccl_direct_dtype_supported(dtype, dt)) return false;
    if (!dst_h->var->is_finished()) dst_h->sync(false, false);
    // The graph path copies back on the source rank too. Preserve its write
    // semantics even when only one rank has to fall back for a pending reader.
    int dev_id = -1;
    if (!nccl_direct_mutable_ok(dst_h, no_grad, dev_id)) return false;
    auto comm = nccl_process_group_comm(group_id);
    if (!comm) return false;
    ExecutorEntryScope entry;
    nccl_direct_note_written(dst_h);
    backend_compute_stream_acquire();
    auto stream = nccl_stream_begin();
    {
        Var* dst = dst_h->var;
        StepTraceDirectOpScope trace("nccl_direct_broadcast", dev_id, dst->size);
        checkNcclErrors(ncclBroadcast(
            dst->mem_ptr, dst->mem_ptr, dst->num, dt, root, comm, stream));
    }
    nccl_stream_end(dst_h->var, nullptr);
    backend_compute_stream_release(1ull << dev_id);
    return true;
}

bool nccl_direct_all_gather_packed(const vector<VarHolder*>& dsts, VarHolder* in_h,
                                   int group_id, bool no_grad) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!in_h || !in_h->var || group_id < 0 || group_id >= (int)nccl_process_groups.size())
        return false;
    const int world_size = nccl_process_group_size(group_id);
    const int rank = nccl_process_group_rank(group_id);
    if (world_size <= 1 || rank < 0 || (int)dsts.size() != world_size) return false;
    ncclDataType_t dt;
    if (in_h->var->num <= 0 || !nccl_direct_dtype_supported(in_h->var->dtype(), dt))
        return false;
    for (auto* h : dsts) {
        if (!h || !h->var || h->var->dtype() != in_h->var->dtype()
                || h->var->num != in_h->var->num || h->var->size != in_h->var->size)
            return false;
    }
    if (!in_h->var->is_finished()) in_h->sync(false, false);
    for (auto* h : dsts)
        if (!h->var->is_finished()) h->sync(false, false);

    Var* in = in_h->var;
    if (!in->mem_ptr || !in->is_finished() || !in->allocator || !in->allocator->is_cuda()
            || !in->is_contiguous() || in->flag(VarFlags::_execution_failed))
        return false;
    const int dev_id = in->device_id < 0 ? allocation_device(in->allocator).index : in->device_id;
    Var* base = dsts.front()->var;
    const auto base_lo = reinterpret_cast<uintptr_t>(base->mem_ptr);
    const size_t chunk_bytes = static_cast<size_t>(in->size);
    if (!chunk_bytes || chunk_bytes > (UINTPTR_MAX - base_lo) / world_size) return false;
    const size_t total_bytes = chunk_bytes * world_size;
    for (int r = 0; r < world_size; ++r) {
        Var* dst = dsts[r]->var;
        if (dst->allocator != base->allocator || dst->allocation != base->allocation
                || reinterpret_cast<uintptr_t>(dst->mem_ptr) != base_lo + r * chunk_bytes)
            return false;
    }
    const auto in_lo = reinterpret_cast<uintptr_t>(in->mem_ptr);
    if (in_lo < base_lo + total_bytes && base_lo < in_lo + chunk_bytes
            && in_lo != base_lo + rank * chunk_bytes) return false;

    // The slices partition the receive span. Together their share-ring checks
    // also cover readers of the parent and any partially overlapping views.
    for (auto* h : dsts) {
        int dst_dev = -1;
        if (!nccl_direct_mutable_ok(h, no_grad, dst_dev) || dst_dev != dev_id) return false;
    }
    auto comm = nccl_process_group_comm(group_id);
    if (!comm) return false;
    ExecutorEntryScope entry;
    vector<const void*> written;
    written.reserve(dsts.size() * 2 + 2);
    for (auto* h : dsts) nccl_direct_note_written(h, &written);
    backend_compute_stream_acquire();
    auto stream = nccl_stream_begin();
    {
        StepTraceDirectOpScope trace("nccl_direct_all_gather_packed", dev_id, total_bytes);
        checkNcclErrors(ncclAllGather(in->mem_ptr, base->mem_ptr, in->num, dt, comm, stream));
    }
    nccl_stream_end(in, base);
    backend_compute_stream_release(1ull << dev_id);
    return true;
}

bool nccl_direct_all_gather(VarHolder* out_h, VarHolder* in_h, int group_id, bool no_grad) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!out_h || !out_h->var || !in_h || !in_h->var) return false;
    if (out_h->var->dtype() != in_h->var->dtype()) return false;
    ncclDataType_t dt;
    if (!nccl_direct_dtype_supported(in_h->var->dtype(), dt)) return false;
    const int world_size = nccl_process_group_size(group_id);
    const int rank = nccl_process_group_rank(group_id);
    if (world_size <= 1 || rank < 0) return false;
    if (in_h->var->num <= 0 || out_h->var->num != in_h->var->num * world_size) return false;
    if (!in_h->var->is_finished()) in_h->sync(false, false);
    if (!out_h->var->is_finished()) out_h->sync(false, false);
    int dev_id = -1;
    if (!nccl_direct_mutable_ok(out_h, no_grad, dev_id)) return false;
    Var* in = in_h->var;
    Var* out = out_h->var;
    if (!in->mem_ptr || !in->is_finished() || !in->allocator || !in->allocator->is_cuda()
            || !in->is_contiguous() || in->flag(VarFlags::_execution_failed))
        return false;
    const int in_dev = in->device_id < 0 ? allocation_device(in->allocator).index : in->device_id;
    if (in_dev != dev_id) return false;
    if (in->allocator == out->allocator && in->allocation == out->allocation) {
        auto in_lo = reinterpret_cast<uintptr_t>(in->mem_ptr);
        auto in_hi = in_lo + static_cast<size_t>(in->size);
        auto out_lo = reinterpret_cast<uintptr_t>(out->mem_ptr);
        auto out_hi = out_lo + static_cast<size_t>(out->size);
        bool overlaps = !(in_hi <= out_lo || out_hi <= in_lo);
        bool inplace_slot = (in_lo == out_lo + static_cast<size_t>(rank) * static_cast<size_t>(in->size));
        if (overlaps && !inplace_slot) return false;
    }
    auto comm = nccl_process_group_comm(group_id);
    if (!comm) return false;
    ExecutorEntryScope entry;
    nccl_direct_note_written(out_h);
    backend_compute_stream_acquire();
    auto stream = nccl_stream_begin();
    {
        StepTraceDirectOpScope trace("nccl_direct_all_gather", dev_id, out->size);
        checkNcclErrors(ncclAllGather(
            in->mem_ptr, out->mem_ptr, in->num, dt, comm, stream));
    }
    nccl_stream_end(in, out);
    backend_compute_stream_release(1ull << dev_id);
    return true;
}

bool nccl_direct_reduce_scatter(VarHolder* out_h, VarHolder* in_h, int group_id, string op, bool no_grad) {
    if (graph_capture_active() || nccl_bucket_open
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!out_h || !out_h->var || !in_h || !in_h->var) return false;
    if (out_h->var->dtype() != in_h->var->dtype()) return false;
    ncclDataType_t dt;
    ncclRedOp_t red_op;
    if (!nccl_direct_dtype_supported(in_h->var->dtype(), dt)) return false;
    if (!nccl_direct_reduce_op(op, in_h->var->dtype(), red_op)) return false;
    const int world_size = nccl_process_group_size(group_id);
    const int rank = nccl_process_group_rank(group_id);
    if (world_size <= 1 || rank < 0) return false;
    if (out_h->var->num <= 0 || in_h->var->num != out_h->var->num * world_size) return false;
    if (!in_h->var->is_finished()) in_h->sync(false, false);
    if (!out_h->var->is_finished()) out_h->sync(false, false);
    int dev_id = -1;
    if (!nccl_direct_mutable_ok(out_h, no_grad, dev_id)) return false;
    Var* in = in_h->var;
    Var* out = out_h->var;
    if (!in->mem_ptr || !in->is_finished() || !in->allocator || !in->allocator->is_cuda()
            || !in->is_contiguous() || in->flag(VarFlags::_execution_failed))
        return false;
    const int in_dev = in->device_id < 0 ? allocation_device(in->allocator).index : in->device_id;
    if (in_dev != dev_id) return false;
    if (in->allocator == out->allocator && in->allocation == out->allocation) {
        auto in_lo = reinterpret_cast<uintptr_t>(in->mem_ptr);
        auto in_hi = in_lo + static_cast<size_t>(in->size);
        auto out_lo = reinterpret_cast<uintptr_t>(out->mem_ptr);
        auto out_hi = out_lo + static_cast<size_t>(out->size);
        bool overlaps = !(in_hi <= out_lo || out_hi <= in_lo);
        bool inplace_slot = (out_lo == in_lo + static_cast<size_t>(rank) * static_cast<size_t>(out->size));
        if (overlaps && !inplace_slot) return false;
    }
    auto comm = nccl_process_group_comm(group_id);
    if (!comm) return false;
    ExecutorEntryScope entry;
    nccl_direct_note_written(out_h);
    backend_compute_stream_acquire();
    auto stream = nccl_stream_begin();
    {
        StepTraceDirectOpScope trace("nccl_direct_reduce_scatter", dev_id, out->size);
        checkNcclErrors(ncclReduceScatter(
            in->mem_ptr, out->mem_ptr, out->num, dt, red_op, comm, stream));
    }
    nccl_stream_end(in, out);
    backend_compute_stream_release(1ull << dev_id);
    return true;
}

// The communicator is built by nccl_init() now, but something still has to
// tear it down at exit, so what used to be nccl_initer's destructor lives on
// by itself.
struct nccl_finalizer {
    ~nccl_finalizer() { nccl_shutdown(); }
};

static nccl_finalizer nccl_final;

} // jittor
