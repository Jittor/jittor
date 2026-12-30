// ***************************************************************
// Copyright (c) 2025 Jittor.
// All Rights Reserved. 
// Maintainers:
//     Jiapeng Zhang <zjp24@mails.tsinghua.edu.cn>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************

#include "hccl_wrapper.h"
#include "core/event_queue.h"
#include "core/executor.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "aclops/matmul_op_acl.h"
#include "runtime/collective_dtype.h"
#include "runtime/file_rendezvous.h"
#include "runtime/graph_capture.h"
#include <acl/acl.h>
#include <aclnnop/aclnn_mul.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#include <ctime>

namespace jittor {
DECLARE_FLAG(int, keep_graph);

// The one HCCL dtype table, expanded from the canonical list in
// runtime/collective_dtype.h. bfloat16 maps to CANN's BFP16 enum; int16
// remains unsupported until its device execution has been validated.
static HcclDataType hccl_dtype_unsupported(NanoString dtype) {
    LOGf << "HCCL collectives do not support dtype" << dtype;
    return HcclDataType::HCCL_DATA_TYPE_FP32;
}

#define JT_HCCL_DTYPE_float16  HcclDataType::HCCL_DATA_TYPE_FP16
// Ascend 910B supports bf16 collectives natively (HCCL_DATA_TYPE_BFP16).
// The table used to reject it only because no CANN build had been exercised;
// the MiniMax-H3 text encoder's TP all_reduce is bf16.
#define JT_HCCL_DTYPE_bfloat16 HcclDataType::HCCL_DATA_TYPE_BFP16
#define JT_HCCL_DTYPE_float32  HcclDataType::HCCL_DATA_TYPE_FP32
#define JT_HCCL_DTYPE_float64  HcclDataType::HCCL_DATA_TYPE_FP64
#define JT_HCCL_DTYPE_int16    hccl_dtype_unsupported(dtype)
#define JT_HCCL_DTYPE_int32    HcclDataType::HCCL_DATA_TYPE_INT32
#define JT_HCCL_DTYPE_int64    HcclDataType::HCCL_DATA_TYPE_INT64
#define JT_HCCL_DTYPE_uint8    HcclDataType::HCCL_DATA_TYPE_UINT8

HcclDataType hccl_dtype(NanoString dtype) {
    #define JT_HCCL_DTYPE_CASE(T) if (dtype == ns_##T) return JT_HCCL_DTYPE_##T;
    JT_COLLECTIVE_DTYPES(JT_HCCL_DTYPE_CASE)
    #undef JT_HCCL_DTYPE_CASE
    return hccl_dtype_unsupported(dtype);
}

bool hccl_collective_full_sync() {
    // Read once: this sits in every collective's jit_run, and the answer
    // cannot change mid-run without making the ordering incoherent.
    static const bool full = []() {
        const char* mode = getenv("JT_HCCL_COLLECTIVE_SYNC");
        if (!mode || !*mode) return false;
        if (!strcmp(mode, "stream-order")) return false;
        if (!strcmp(mode, "full")) return true;
        LOGf << "JT_HCCL_COLLECTIVE_SYNC must be 'full' or 'stream-order',"
             << "got" << mode;
        return false;
    }();
    return full;
}

HcclRootInfo root_info;
static HcclComm world_comm;
uint32_t hccl_device_id = 0;
static bool hccl_inited = false;

struct HcclProcessGroupState {
    HcclComm communicator = nullptr;
    vector<int> ranks;
    int local_rank = -1;
    bool owns_communicator = false;
};

static vector<HcclProcessGroupState> hccl_process_groups;

bool hccl_is_initialized() {
    if (!hccl_inited || !world_comm || hccl_process_groups.empty())
        return false;
    const auto& group = hccl_process_groups[0];
    return group.communicator == world_comm && group.local_rank >= 0
        && group.local_rank < (int)group.ranks.size();
}

static HcclProcessGroupState& hccl_process_group(int group_id) {
    if (group_id < 0 || group_id >= (int)hccl_process_groups.size())
        LOGf << "HCCL process group" << group_id << "does not exist";
    return hccl_process_groups[group_id];
}

HcclComm hccl_process_group_comm(int group_id) {
    auto& group = hccl_process_group(group_id);
    if (group.local_rank < 0 || !group.communicator)
        LOGf << "global rank" << mpi_world_rank << "is not a member of HCCL"
             << "process group" << group_id;
    return group.communicator;
}

int hccl_process_group_size(int group_id) {
    return (int)hccl_process_group(group_id).ranks.size();
}

int hccl_process_group_rank(int group_id) {
    return hccl_process_group(group_id).local_rank;
}

static void register_hccl_world_group(int world_size, int world_rank) {
    HcclProcessGroupState group;
    group.communicator = world_comm;
    group.local_rank = world_rank;
    group.ranks.reserve(world_size);
    for (int rank=0; rank<world_size; ++rank) group.ranks.push_back(rank);
    hccl_process_groups.clear();
    hccl_process_groups.push_back(group);
    hccl_inited = true;
}

#ifdef JT_HCCL_NO_MPI
// In MPI-free builds these globals are owned here (the mpi module isn't loaded).
int mpi_world_size = 1;
int mpi_world_rank = 0;
int mpi_local_rank = 0;
bool inside_mpi = false;
bool use_device_mpi = false;
#endif

// File-based rootinfo rendezvous, used when launched WITHOUT MPI (the conda
// OpenMPI + CANN combo crashes at MPI_Init on this box). The launcher sets:
//   JT_HCCL_WORLD_SIZE, JT_HCCL_RANK, JT_HCCL_LOCAL_RANK, JT_HCCL_ROOTINFO_FILE
// rank 0 writes its HcclRootInfo to the file; every rank reads it back, so no
// MPI_Bcast is needed. Returns true if env-driven mode was used.
static bool hccl_init_envfile() {
    const char* ws = getenv("JT_HCCL_WORLD_SIZE");
    const char* rk = getenv("JT_HCCL_RANK");
    const char* lr = getenv("JT_HCCL_LOCAL_RANK");
    const char* rf = getenv("JT_HCCL_ROOTINFO_FILE");
    // JT_HCCL_WORLD_SIZE unset means the launcher did not ask for env mode, so
    // fall through to the MPI bootstrap. But once it IS set, compile_extern has
    // already turned MPI off (use_mpi=0) and compiled this module with
    // JT_HCCL_NO_MPI, so there is nothing to fall back to: a missing rank id or
    // rootinfo path can only end as a silent single-card run. 8.09.
    if (!ws) return false;
    if (!rk || !rf)
        LOGf << "HCCL(env): JT_HCCL_WORLD_SIZE is set but"
             << (rk ? "JT_HCCL_ROOTINFO_FILE" : "JT_HCCL_RANK") << "is not."
                " Every rank needs its own rank id, and one rootinfo path on a"
                " filesystem all of them share.";

    int world_size = atoi(ws);
    int world_rank = atoi(rk);
    int local_rank = lr ? atoi(lr) : world_rank;
    mpi_world_size = world_size;
    mpi_world_rank = world_rank;
    mpi_local_rank = local_rank;
    inside_mpi = true;
    if (world_size < 1 || world_rank < 0 || world_rank >= world_size)
        LOGf << "HCCL(env): JT_HCCL_RANK=" >> world_rank
             << "is not a rank of a JT_HCCL_WORLD_SIZE=" >> world_size << "job.";

    uint32_t device_count = 0;
    ACLCHECK(aclrtGetDeviceCount(&device_count));
    if (!device_count) return false;
    hccl_device_id = local_rank % device_count;
    ACLCHECK(aclrtSetDevice(hccl_device_id));

    // Shared rendezvous helper (runtime/file_rendezvous.h), which throws on a
    // failed write or a timeout. What it replaces logged at LOGe and returned
    // false for both, and this function's caller reads false as "env mode not
    // in use": a rank whose peers never appeared went on to a silent
    // single-card run instead of failing the job. 8.09.
    rendezvous_require_unlocked(world_size, "HCCL(env)");
    if (world_rank == 0) {
        HCCLCHECK(HcclGetRootInfo(&root_info));
        rendezvous_write(rf, &root_info, HCCL_ROOT_INFO_BYTES);
    } else {
        rendezvous_read(rf, &root_info, HCCL_ROOT_INFO_BYTES, world_rank,
                        "the HCCL root info");
    }
    LOGv << "HCCL(env) init dev" << hccl_device_id << "rank" << world_rank << "/" << world_size;
    HCCLCHECK(HcclCommInitRootInfo((uint32_t)world_size, &root_info,
                                     (uint32_t)world_rank, &world_comm));
    use_device_mpi = true;
    register_hccl_world_group(world_size, world_rank);
    LOGi << "HCCL(env) init success dev" << hccl_device_id
         << "rank" << world_rank << "/" << world_size;
    return true;
}

// Explicit HCCL communicator init. Decoupled from module load: doing a
// blocking collective (HcclCommInitRootInfo) inside a static constructor at
// dlopen time hung the `import jittor` path. Instead Python calls this once,
// after import completes and the device is fully live.
void hccl_init() {
    if (hccl_inited) return;
    // Prefer the MPI-free env/file rendezvous if the launcher set it up.
    if (hccl_init_envfile()) return;
#ifndef JT_HCCL_NO_MPI
    uint32_t device_count = 0;
    ACLCHECK(aclrtGetDeviceCount(&device_count));
    if (!device_count) return;
    if (!inside_mpi) return;
    hccl_device_id = mpi_local_rank;
    if (mpi_local_rank >= device_count) {
        LOGw << "mpi_local_rank(">>mpi_local_rank>>") is larger than device_count("
            >>device_count>>")";
        hccl_device_id = hccl_device_id % device_count;
    }
    LOGv << "HCCL init on device" << hccl_device_id << "local_rank" << mpi_local_rank
         << "world" << mpi_world_rank << "/" << mpi_world_size;
    // The acl initer already bound this process to hccl_device_id via
    // aclrtSetDevice(local_rank); re-assert it to be safe.
    ACLCHECK(aclrtSetDevice(hccl_device_id));
    use_device_mpi = true;
    rendezvous_require_unlocked(mpi_world_size, "HCCL(MPI)");
    if (mpi_world_rank == 0)
        HCCLCHECK(HcclGetRootInfo(&root_info));
    hccl_mpi_bcast(&root_info, HCCL_ROOT_INFO_BYTES, 0);
    // Rank count / rank id for the collective communicator must come from
    // the MPI world, NOT the local device_count (which broke multi-node and
    // any run where ranks != visible devices).
    HCCLCHECK(HcclCommInitRootInfo(
        mpi_world_size, &root_info, mpi_world_rank, &world_comm));
    // NOTE: do NOT recreate aclstream here -- the acl initer already created
    // the global stream that all ops (incl. these collectives) run on.
    register_hccl_world_group(mpi_world_size, mpi_world_rank);
    LOGi << "HCCL init success on device" << hccl_device_id
         << "rank" << mpi_world_rank << "/" << mpi_world_size;
#else
    LOGw << "HCCL: JT_HCCL_* env not set and MPI disabled; cannot init.";
#endif
}

int hccl_create_process_group(vector<int> ranks) {
    if (!hccl_inited || hccl_process_groups.empty())
        LOGf << "HCCL WORLD communicator must be initialized before creating"
                " a process group";
    if (ranks.empty()) LOGf << "HCCL process group ranks cannot be empty";

    unordered_set<int> seen;
    int local_rank = -1;
    for (int i=0; i<(int)ranks.size(); ++i) {
        int rank = ranks[i];
        if (rank < 0 || rank >= mpi_world_size)
            LOGf << "HCCL process group rank" << rank << "is outside world size"
                 << mpi_world_size;
        if (!seen.insert(rank).second)
            LOGf << "HCCL process group contains duplicate rank" << rank;
        if (rank == mpi_world_rank) local_rank = i;
    }

    int group_id = (int)hccl_process_groups.size();
    HcclRootInfo group_root_info;
    const int root = ranks[0];
#ifdef JT_HCCL_NO_MPI
    const char* rootinfo_path = getenv("JT_HCCL_ROOTINFO_FILE");
    if (!rootinfo_path || !rootinfo_path[0])
        LOGf << "HCCL process groups require JT_HCCL_ROOTINFO_FILE in"
                " MPI-free mode";
    string group_path = string(rootinfo_path) + ".pg" + S(group_id);
    rendezvous_require_unlocked((int)ranks.size(), "HCCL ProcessGroup(env)");
    if (mpi_world_rank == root) {
        HCCLCHECK(HcclGetRootInfo(&group_root_info));
        if (ranks.size() > 1)
            rendezvous_write(group_path, &group_root_info,
                             HCCL_ROOT_INFO_BYTES);
    } else if (local_rank >= 0) {
        rendezvous_read(group_path, &group_root_info, HCCL_ROOT_INFO_BYTES,
                        mpi_world_rank, "the HCCL process-group root info");
    }
#else
    rendezvous_require_unlocked(mpi_world_size, "HCCL ProcessGroup(MPI)");
    if (mpi_world_rank == root)
        HCCLCHECK(HcclGetRootInfo(&group_root_info));
    hccl_mpi_bcast(&group_root_info, HCCL_ROOT_INFO_BYTES, root);
#endif

    HcclProcessGroupState group;
    group.ranks = ranks;
    group.local_rank = local_rank;
    if (local_rank >= 0) {
        HCCLCHECK(HcclCommInitRootInfo(
            (uint32_t)ranks.size(), &group_root_info, (uint32_t)local_rank,
            &group.communicator));
        group.owns_communicator = true;
    }
    hccl_process_groups.push_back(group);
    return group_id;
}

namespace {

struct HcclDdpSlot {
    void* flat_buf = nullptr;
    size_t flat_cap = 0;
    void* ws_buf = nullptr;
    size_t ws_cap = 0;
    aclrtEvent pack_done = nullptr;
    aclrtEvent comm_done = nullptr;
};

struct HcclDdpDeviceState {
    static constexpr int kNumSlots = 3;
    bool poisoned = false;
    bool in_flight = false;
    aclrtStream comm_stream = nullptr;
    HcclDdpSlot slots[kNumSlots];
};

struct HcclDdpManager {
    std::mutex mu;
    std::unordered_map<int, HcclDdpDeviceState> by_device;
    // Process-lifetime quarantine for gradient Vars whose comm_stream sync failed
    // during error unwind: pinning VarPtr prevents SFRL from freeing/reusing
    // buffers while an in-flight async DMA unpack may still write to them.
    std::vector<VarPtr> quarantined_vars;
};

HcclDdpManager& hccl_ddp_manager() {
    static auto* mgr = new HcclDdpManager();
    return *mgr;
}

void hccl_ddp_cleanup_all() noexcept {
    auto& mgr = hccl_ddp_manager();
    std::lock_guard<std::mutex> lk(mgr.mu);
    const bool alive = acl_backend_is_alive();
    int32_t prev_dev = -1;
    const bool have_prev = alive && (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
    for (auto& kv : mgr.by_device) {
        auto& st = kv.second;
        if (st.poisoned) {
            // Leave stream/events/buffers quarantined until process exit so
            // any un-synchronized async DMA/collective cannot UAF.
            continue;
        }
        if (alive && aclrtSetDevice(kv.first) == ACL_SUCCESS) {
            if (st.comm_stream) aclrtSynchronizeStream(st.comm_stream);
            if (aclrtStream cs = acl_current_stream()) aclrtSynchronizeStream(cs);
            for (int i = 0; i < HcclDdpDeviceState::kNumSlots; ++i) {
                if (st.slots[i].pack_done) aclrtDestroyEvent(st.slots[i].pack_done);
                if (st.slots[i].comm_done) aclrtDestroyEvent(st.slots[i].comm_done);
                if (st.slots[i].flat_buf) aclrtFree(st.slots[i].flat_buf);
                if (st.slots[i].ws_buf) aclrtFree(st.slots[i].ws_buf);
            }
            if (st.comm_stream) aclrtDestroyStream(st.comm_stream);
        }
        st.comm_stream = nullptr;
        for (int i = 0; i < HcclDdpDeviceState::kNumSlots; ++i) {
            st.slots[i] = HcclDdpSlot{};
        }
    }
    mgr.by_device.clear();
    if (have_prev && prev_dev >= 0) {
        aclrtSetDevice(prev_dev);
    }
}

struct AclDevMemGuard {
    void* ptr = nullptr;
    ~AclDevMemGuard() {
        if (ptr) aclrtFree(ptr);
    }
    void* release() {
        void* p = ptr;
        ptr = nullptr;
        return p;
    }
};

struct ScopedAclTensor {
    aclTensor* ptr = nullptr;
    ~ScopedAclTensor() {
        if (ptr) aclDestroyTensor(ptr);
    }
};

struct ScopedAclScalar {
    aclScalar* ptr = nullptr;
    ~ScopedAclScalar() {
        if (ptr) aclDestroyScalar(ptr);
    }
};

bool ensure_ddp_device_state(HcclDdpDeviceState& st) {
    if (!st.comm_stream) {
        if (aclrtCreateStream(&st.comm_stream) != ACL_SUCCESS || !st.comm_stream)
            return false;
    }
    for (int i = 0; i < HcclDdpDeviceState::kNumSlots; ++i) {
        if (!st.slots[i].pack_done) {
            if (aclrtCreateEvent(&st.slots[i].pack_done) != ACL_SUCCESS)
                return false;
        }
        if (!st.slots[i].comm_done) {
            if (aclrtCreateEvent(&st.slots[i].comm_done) != ACL_SUCCESS)
                return false;
        }
    }
    return true;
}

bool ensure_slot_flat_buf(HcclDdpDeviceState& st, HcclDdpSlot& slot, size_t needed) {
    const size_t alloc_bytes = std::max<size_t>((needed + 511u) & ~size_t(511u), 512u);
    if (alloc_bytes <= slot.flat_cap && slot.flat_buf)
        return true;
    AclDevMemGuard new_buf;
    if (aclrtMalloc(&new_buf.ptr, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !new_buf.ptr)
        return false;
    if (slot.flat_buf) {
        aclError sync_a = aclrtSynchronizeStream(aclstream);
        if (sync_a != ACL_SUCCESS) {
            st.poisoned = true;
            ACLCHECK(sync_a);
        }
        if (st.comm_stream) {
            aclError sync_c = aclrtSynchronizeStream(st.comm_stream);
            if (sync_c != ACL_SUCCESS) {
                st.poisoned = true;
                ACLCHECK(sync_c);
            }
        }
        aclrtFree(slot.flat_buf);
        slot.flat_buf = nullptr;
        slot.flat_cap = 0;
    }
    slot.flat_buf = new_buf.release();
    slot.flat_cap = alloc_bytes;
    return true;
}

bool ensure_slot_ws_buf(HcclDdpDeviceState& st, HcclDdpSlot& slot, size_t needed) {
    if (needed == 0) return true;
    const size_t alloc_bytes = std::max<size_t>((needed + 511u) & ~size_t(511u), 512u);
    if (alloc_bytes <= slot.ws_cap && slot.ws_buf)
        return true;
    AclDevMemGuard new_buf;
    if (aclrtMalloc(&new_buf.ptr, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !new_buf.ptr)
        return false;
    if (slot.ws_buf) {
        aclError sync_a = aclrtSynchronizeStream(aclstream);
        if (sync_a != ACL_SUCCESS) {
            st.poisoned = true;
            ACLCHECK(sync_a);
        }
        if (st.comm_stream) {
            aclError sync_c = aclrtSynchronizeStream(st.comm_stream);
            if (sync_c != ACL_SUCCESS) {
                st.poisoned = true;
                ACLCHECK(sync_c);
            }
        }
        aclrtFree(slot.ws_buf);
        slot.ws_buf = nullptr;
        slot.ws_cap = 0;
    }
    slot.ws_buf = new_buf.release();
    slot.ws_cap = alloc_bytes;
    return true;
}

aclDataType ddp_acl_dtype(NanoString dt) {
    if (dt == ns_float32) return ACL_FLOAT;
    if (dt == ns_float16) return ACL_FLOAT16;
    if (dt == ns_bfloat16) return ACL_BF16;
    return ACL_DT_UNDEFINED;
}

void scale_flat_inplace(HcclDdpDeviceState& st, HcclDdpSlot& slot,
                        int64_t total_elems, NanoString dt,
                        double inv_world, aclrtStream stream) {
    if (std::fabs(inv_world - 1.0) < 1e-12) return;
    const aclDataType acl_dt = ddp_acl_dtype(dt);
    int64_t dims[1] = { total_elems };
    int64_t strides[1] = { 1 };
    ScopedAclTensor t{aclCreateTensor(
        dims, 1, acl_dt, strides, 0, ACL_FORMAT_ND, dims, 1, slot.flat_buf)};
    if (!t.ptr) LOGf << "HCCL DDP scale: aclCreateTensor failed";
    float scale_f = static_cast<float>(inv_world);
    ScopedAclScalar s{aclCreateScalar(&scale_f, ACL_FLOAT)};
    if (!s.ptr) LOGf << "HCCL DDP scale: aclCreateScalar failed";
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ws_ret = aclnnInplaceMulsGetWorkspaceSize(t.ptr, s.ptr, &ws_size, &executor);
    if (ws_ret != ACL_SUCCESS)
        LOGf << "HCCL DDP aclnnInplaceMulsGetWorkspaceSize failed, retcode:" << ws_ret;
    if (ws_size > 0 && !ensure_slot_ws_buf(st, slot, static_cast<size_t>(ws_size)))
        LOGf << "HCCL DDP scale: workspace allocation failed";
    auto launch_ret = aclnnInplaceMuls(
        ws_size > 0 ? slot.ws_buf : nullptr, ws_size, executor, stream);
    if (launch_ret != ACL_SUCCESS)
        LOGf << "HCCL DDP aclnnInplaceMuls launch failed, retcode:" << launch_ret;
}

} // namespace

static thread_local bool g_hccl_ddp_last_call_overlapped = false;

bool hccl_ddp_last_call_overlapped() {
    return g_hccl_ddp_last_call_overlapped;
}

bool hccl_ddp_all_reduce_buckets(vector<VarHolder*> flat_grads, vector<int> bucket_sizes, double inv_world, int group_id) {
    g_hccl_ddp_last_call_overlapped = false;
    if (!hccl_inited)
        return false;
    if (keep_graph || graph_capture_active() || state_capture_active() || acl_live_graphs() > 0)
        return false;
    if (!std::isfinite(inv_world))
        return false;
    if (group_id < 0 || group_id >= static_cast<int>(hccl_process_groups.size()))
        return false;
    if (bucket_sizes.empty()) return flat_grads.empty();

    const int dev_id = acl_runtime_current_device();
    if (dev_id < 0) return false;

    struct ParsedBucket {
        vector<Var*> vars;
        vector<VarHolder*> holders;
        vector<VarHolder*> unfinished_holders;
        NanoString dt = ns_float32;
        int64_t total_elems = 0;
        size_t total_bytes = 0;
    };
    vector<ParsedBucket> parsed;
    parsed.reserve(bucket_sizes.size());
    vector<Var*> all_vars;
    all_vars.reserve(flat_grads.size());
    vector<VarHolder*> all_unfinished;
    std::unordered_set<Var*> seen_vars;
    seen_vars.reserve(flat_grads.size() * 2u);
    std::unordered_set<Var*> seen_chain_vars;
    seen_chain_vars.reserve(flat_grads.size() * 4u);
    // Acquire exclusive per-device ownership before any eligibility check or
    // early `false` return so a concurrent caller cannot fall through to the
    // Python collective fallback while an overlapped sequence is in flight.
    auto& mgr = hccl_ddp_manager();
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        auto& st = mgr.by_device[dev_id];
        if (st.poisoned) {
            LOGf << "HCCL DDP communication state on device " << dev_id
                 << " is poisoned after a prior stream synchronization failure; refusing reuse";
        }
        if (st.in_flight) {
            LOGf << "Concurrent hccl_ddp_all_reduce_buckets invocation on device " << dev_id
                 << " while a prior DDP collective sequence is still in flight";
        }
        st.in_flight = true;
    }
    struct InFlightGuard {
        HcclDdpManager& mgr;
        int dev_id;
        ~InFlightGuard() noexcept {
            std::lock_guard<std::mutex> lk(mgr.mu);
            auto it = mgr.by_device.find(dev_id);
            if (it != mgr.by_device.end())
                it->second.in_flight = false;
        }
    } in_flight_guard{mgr, dev_id};

    std::unordered_set<void*> finished_ptrs;
    finished_ptrs.reserve(flat_grads.size() * 2u);
    std::unordered_set<const Var*> finished_vars;
    finished_vars.reserve(flat_grads.size() * 2u);
    vector<Var*> finished_var_list;
    finished_var_list.reserve(flat_grads.size());
    vector<Var*> all_written_and_chain;
    all_written_and_chain.reserve(flat_grads.size() * 2u);

    const bool full_sync = hccl_collective_full_sync();
    // Per-bucket incremental sync overlaps bucket i's HcclAllReduce + scale +
    // unpack on comm_stream with bucket (i+1)'s backward compute on aclstream.
    // Pre-validate EVERY bucket's eligibility UP FRONT before launching bucket 0
    // so a later bucket can never reject after earlier collectives already started.
    bool can_overlap = !full_sync;
    size_t max_expected_bytes = 0;

    size_t cursor = 0;
    for (int bsz : bucket_sizes) {
        if (bsz < 0 || cursor + static_cast<size_t>(bsz) > flat_grads.size())
            return false;
        if (bsz == 0) continue;
        ParsedBucket pb;
        pb.vars.reserve(static_cast<size_t>(bsz));
        pb.holders.reserve(static_cast<size_t>(bsz));
        size_t est_bytes = 0;
        for (int i = 0; i < bsz; ++i) {
            VarHolder* vh = flat_grads[cursor++];
            if (!vh || !vh->var || vh->view || vh->views != nullptr) return false;
            Var* v = vh->var;
            // Reject exact-Var aliases (e.g., `g._alias()`): the Python fallback
            // rebinds `g` via `g.assign(piece)` without mutating external holders,
            // so in-place collective overwrite requires sole holder ownership.
            if (v->holder != vh || vh->var_holder_next != vh || vh->var_holder_prev != vh)
                return false;
            if (!seen_vars.insert(v).second) return false;
            if (!seen_chain_vars.insert(v).second) can_overlap = false;
            if (v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)) return false;
            if (v->storage_offset_bytes != 0) return false;
            const NanoString dt = v->dtype();
            if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
                return false;
            if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
                return false;
            if (pb.vars.empty()) pb.dt = dt;
            else if (dt != pb.dt) return false;
            if (v->num <= 0 || v->size <= 0) return false;
            if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Acl)
                return false;
            if (v->device_id >= 0 && v->device_id != dev_id) return false;
            if (v->is_finished()) {
                if (v->share_src || v->share_next || !v->_outputs.empty())
                    return false;
                if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda() || !v->is_contiguous())
                    return false;
                if (!finished_ptrs.insert(v->mem_ptr).second)
                    return false;
                finished_vars.insert(v);
                finished_var_list.push_back(v);
            } else {
                // Ambient CPU scope with implicit placement will materialize on CPU,
                // not ACL; fall back cleanly before launching any collective.
                if (!v->placement.explicit_backend && !runtime_device_state().use_cuda)
                    return false;
                // Pending gradients created via `gr.detach()` are wrapped in a
                // zero-copy CloneOp whose infer_shape calls `y->share_with(x)`,
                // leaving `v->share_src = x` until sync() runs and transfers the
                // allocation. Walk single-consumer pending share chains to verify
                // the gradient will materialize into a unique, contiguous ACL buffer.
                if (v->share_next || !v->_outputs.empty() || !v->is_contiguous()
                        || v->has_dynamic_shape() || v->has_unresolved_storage_layout())
                    can_overlap = false;
                Var* cur = v;
                int depth = 0;
                while (cur && !cur->is_finished() && depth < 8) {
                    if (cur->placement.explicit_backend && cur->placement.device.backend != BackendId::Acl)
                        return false;
                    if (cur->device_id >= 0 && cur->device_id != dev_id)
                        return false;
                    if (cur->has_dynamic_shape() || cur->has_unresolved_storage_layout()) {
                        can_overlap = false;
                        break;
                    }
                    Op* prod = cur->input();
                    if (!prod) { can_overlap = false; break; }
                    if (!prod->flag(OpFlags::_cuda)) {
                        can_overlap = false;
                    }
                    if (cur->share_src) {
                        Var* src = cur->share_src;
                        if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Acl)
                            return false;
                        if (src->device_id >= 0 && src->device_id != dev_id)
                            return false;
                        if (!seen_chain_vars.insert(src).second) {
                            can_overlap = false;
                            break;
                        }
                        if (src->is_finished() || src->holder != nullptr
                                || src->_outputs.size() != 1u
                                || src->_outputs.front().node != prod
                                || src->storage_offset_bytes != 0
                                || !src->is_contiguous()
                                || src->share_next != nullptr
                                || src->size != cur->size) {
                            can_overlap = false;
                            break;
                        }
                        all_written_and_chain.push_back(src);
                        cur = src;
                        ++depth;
                        continue;
                    }
                    if (prod->is_storage_view()) {
                        can_overlap = false;
                    }
                    break;
                }
                if (depth >= 8) can_overlap = false;
                pb.unfinished_holders.push_back(vh);
                all_unfinished.push_back(vh);
            }
            pb.vars.push_back(v);
            pb.holders.push_back(vh);
            all_vars.push_back(v);
            all_written_and_chain.push_back(v);
            est_bytes += static_cast<size_t>(v->size);
        }
        if (!pb.vars.empty()) {
            max_expected_bytes = std::max(max_expected_bytes, est_bytes);
            parsed.push_back(std::move(pb));
        }
    }
    if (cursor != flat_grads.size()) return false;
    if (parsed.empty()) return true;
    if (parsed.size() <= 1u || all_unfinished.empty())
        can_overlap = false;
    // Check saved storage readers up front before bucket 0 launches so a later
    // bucket cannot reject mid-overlap.
    // Note: pending `gr.detach()` vars hold a zero-copy CloneOp share_src link
    // to their single-consumer backward producer; pass `all_written_and_chain`
    // when overlapping so saved_storage_readers does not false-positive on the
    // gradient's own detach chain while still catching any external reader.
    if (can_overlap) {
        if (!saved_storage_readers(all_written_and_chain).empty())
            return false;
    } else if (!finished_var_list.empty()) {
        if (!saved_storage_readers(finished_var_list).empty())
            return false;
    }

    auto validate_bucket = [&](ParsedBucket& pb, std::unordered_set<void*>& seen_ptrs) -> bool {
        pb.total_elems = 0;
        pb.total_bytes = 0;
        for (size_t k = 0; k < pb.vars.size(); ++k) {
            Var* v = pb.vars[k];
            VarHolder* vh = pb.holders[k];
            if (!vh || vh->var != v || vh->view || vh->views != nullptr
                    || v->holder != vh || vh->var_holder_next != vh || vh->var_holder_prev != vh)
                return false;
            if (!v->is_finished() || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept))
                return false;
            if (v->share_src || v->share_next || !v->_outputs.empty() || v->storage_offset_bytes != 0)
                return false;
            if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda())
                return false;
            if (!v->is_contiguous() || v->size <= 0 || v->num <= 0)
                return false;
            if (v->device_id >= 0 && v->device_id != dev_id)
                return false;
            if (v->dtype() != pb.dt)
                return false;
            if (!seen_ptrs.insert(v->mem_ptr).second)
                return false;
            pb.total_elems += v->num;
            pb.total_bytes += static_cast<size_t>(v->size);
        }
        if (pb.total_elems <= 0 || pb.total_bytes == 0)
            return false;
        if (can_overlap && !saved_storage_readers(pb.vars).empty())
            return false;
        return true;
    };

    std::unordered_set<void*> seen_ptrs;
    seen_ptrs.reserve(all_vars.size() * 2u);
    if (can_overlap) {
        // Seed seen_ptrs with all already-finished vars across all buckets so any
        // newly materialized bucket that aliases an already-finished later bucket
        // is detected immediately (and validate fully-finished buckets up front).
        seen_ptrs.insert(finished_ptrs.begin(), finished_ptrs.end());
        for (auto& pb : parsed) {
            if (pb.unfinished_holders.empty()) {
                pb.total_elems = 0;
                pb.total_bytes = 0;
                for (Var* v : pb.vars) {
                    pb.total_elems += v->num;
                    pb.total_bytes += static_cast<size_t>(v->size);
                }
                if (pb.total_elems <= 0 || pb.total_bytes == 0)
                    return false;
            }
        }
    }
    if (!can_overlap) {
        // Materialize all pending backward grads before validating everything up front.
        if (!all_unfinished.empty()) {
            sync(all_unfinished, /*device_sync=*/false);
        }
        for (auto& pb : parsed) {
            if (!validate_bucket(pb, seen_ptrs))
                return false;
        }
        if (!saved_storage_readers(all_vars).empty())
            return false;
    }

    HcclComm comm = hccl_process_group_comm(group_id);

    auto pack_bucket = [](const ParsedBucket& pb, void* flat_buf, aclrtStream stream) {
        char* dst = static_cast<char*>(flat_buf);
        size_t off = 0;
        for (Var* v : pb.vars) {
            const size_t nbytes = static_cast<size_t>(v->size);
            ACLCHECK(aclrtMemcpyAsync(
                dst + off, pb.total_bytes - off,
                v->mem_ptr, nbytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
            off += nbytes;
        }
    };
    auto unpack_bucket = [](const ParsedBucket& pb, void* flat_buf, aclrtStream stream) {
        const char* src = static_cast<const char*>(flat_buf);
        size_t off = 0;
        for (Var* v : pb.vars) {
            const size_t nbytes = static_cast<size_t>(v->size);
            ACLCHECK(aclrtMemcpyAsync(
                v->mem_ptr, nbytes,
                src + off, nbytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
            off += nbytes;
        }
    };

    if (full_sync) {
        std::lock_guard<std::mutex> lk(mgr.mu);
        auto& st = mgr.by_device[dev_id];
        if (st.poisoned)
            LOGf << "HCCL DDP communication state on device " << dev_id << " is poisoned; refusing reuse";
        auto& slot = st.slots[0];
        for (const auto& pb : parsed) {
            if (!ensure_slot_flat_buf(st, slot, pb.total_bytes))
                LOGf << "HCCL DDP flat buffer allocation failed (" << pb.total_bytes << " bytes)";
            pack_bucket(pb, slot.flat_buf, aclstream);
            hccl_collective_begin();
            HCCLCHECK(HcclAllReduce(
                slot.flat_buf, slot.flat_buf,
                static_cast<uint64_t>(pb.total_elems),
                hccl_dtype(pb.dt), HcclReduceOp::HCCL_REDUCE_SUM,
                comm, aclstream));
            hccl_collective_end();
            scale_flat_inplace(st, slot, pb.total_elems, pb.dt, inv_world, aclstream);
            unpack_bucket(pb, slot.flat_buf, aclstream);
        }
    } else {
        // Initialize stream/events and pre-size all slot flat buffers before bucket 0
        // so growing a later bucket never forces a mid-backward aclrtSynchronizeStream.
        {
            std::lock_guard<std::mutex> lk(mgr.mu);
            auto& st = mgr.by_device[dev_id];
            if (st.poisoned)
                LOGf << "HCCL DDP communication state on device " << dev_id << " is poisoned; refusing reuse";
            if (!ensure_ddp_device_state(st))
                LOGf << "HCCL DDP comm_stream/event initialization failed on device " << dev_id;
            const size_t pre_slots = std::min<size_t>(parsed.size(), HcclDdpDeviceState::kNumSlots);
            for (size_t s = 0; s < pre_slots; ++s) {
                if (max_expected_bytes > 0 && !ensure_slot_flat_buf(st, st.slots[s], max_expected_bytes))
                    LOGf << "HCCL DDP flat buffer allocation failed (" << max_expected_bytes << " bytes)";
            }
        }

        auto quarantine_all_vars_locked = [&]() {
            mgr.quarantined_vars.reserve(mgr.quarantined_vars.size() + all_vars.size());
            for (Var* v : all_vars) {
                if (v) mgr.quarantined_vars.emplace_back(v);
            }
        };

        // RAII guard ensures any mid-loop or drain exception always synchronizes
        // comm_stream + aclstream and checks return codes BEFORE flat_grads unwinds.
        // If stream synchronization fails while DMA unpacks may still be in flight,
        // affected Vars are quarantined (pinned via VarPtr) so SFRL cannot free/reuse
        // their storage (preventing UAF) and the failure is surfaced explicitly.
        bool comm_needs_drain = false;
        bool comm_drained = false;
        struct CommDrainGuard {
            HcclDdpManager& mgr;
            int dev_id;
            const vector<Var*>& all_vars;
            bool& needs_drain;
            bool& drained;
            ~CommDrainGuard() noexcept(false) {
                if (!needs_drain || drained) return;
                aclError sync_err = ACL_SUCCESS;
                const char* err_op = nullptr;
                {
                    std::lock_guard<std::mutex> lk(mgr.mu);
                    auto it = mgr.by_device.find(dev_id);
                    if (it == mgr.by_device.end()) return;
                    auto& st = it->second;
                    if (st.comm_stream) {
                        aclError r = aclrtSynchronizeStream(st.comm_stream);
                        if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                            sync_err = r;
                            err_op = "aclrtSynchronizeStream(comm_stream)";
                        }
                    }
                    if (aclstream) {
                        aclError r = aclrtSynchronizeStream(aclstream);
                        if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                            sync_err = r;
                            err_op = "aclrtSynchronizeStream(aclstream)";
                        }
                    }
                    for (int s = 0; s < HcclDdpDeviceState::kNumSlots; ++s) {
                        if (st.slots[s].pack_done && st.comm_stream) {
                            aclError r = aclrtResetEvent(st.slots[s].pack_done, st.comm_stream);
                            if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                                sync_err = r;
                                err_op = "aclrtResetEvent(pack_done)";
                            }
                        }
                        if (st.slots[s].comm_done && aclstream) {
                            aclError r = aclrtResetEvent(st.slots[s].comm_done, aclstream);
                            if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                                sync_err = r;
                                err_op = "aclrtResetEvent(comm_done)";
                            }
                        }
                    }
                    if (st.comm_stream) {
                        aclError r = aclrtSynchronizeStream(st.comm_stream);
                        if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                            sync_err = r;
                            err_op = "aclrtSynchronizeStream(comm_stream, post-reset)";
                        }
                    }
                    if (aclstream) {
                        aclError r = aclrtSynchronizeStream(aclstream);
                        if (r != ACL_SUCCESS && sync_err == ACL_SUCCESS) {
                            sync_err = r;
                            err_op = "aclrtSynchronizeStream(aclstream, post-reset)";
                        }
                    }
                    if (sync_err != ACL_SUCCESS) {
                        st.poisoned = true;
                        mgr.quarantined_vars.reserve(mgr.quarantined_vars.size() + all_vars.size());
                        for (Var* v : all_vars) {
                            if (v) mgr.quarantined_vars.emplace_back(v);
                        }
                        LOGe << "HCCL DDP error-unwind drain failed in " << err_op
                             << " (retcode=" << sync_err << "); poisoned device " << dev_id
                             << " state and quarantined " << all_vars.size()
                             << " gradient buffers to prevent UAF";
                    }
                }
#if defined(__cpp_lib_uncaught_exceptions) && __cpp_lib_uncaught_exceptions >= 201411L
                const bool unwinding = (std::uncaught_exceptions() > 0);
#else
                const bool unwinding = std::uncaught_exception();
#endif
                if (sync_err != ACL_SUCCESS && !unwinding) {
                    LOGf << "HCCL DDP drain failed in " << err_op
                         << " (retcode=" << sync_err << "); gradient buffers quarantined";
                }
            }
        } drain_guard{mgr, dev_id, all_vars, comm_needs_drain, comm_drained};

        const size_t nb = parsed.size();
        for (size_t i = 0; i < nb; ++i) {
            auto& pb = parsed[i];
            if (can_overlap) {
                // Execute ONLY the backward subgraph producing bucket i's gradients
                // while prior buckets execute HcclAllReduce + scale + unpack on comm_stream.
                if (!pb.unfinished_holders.empty()) {
                    sync(pb.unfinished_holders, /*device_sync=*/false, /*weak_sync=*/false);
                    // For a bucket that had unfinished vars, validate newly materialized vars
                    // (skipping only originally-finished Var identities already seeded in seen_ptrs).
                    pb.total_elems = 0;
                    pb.total_bytes = 0;
                    bool ok = true;
                    for (size_t k = 0; k < pb.vars.size(); ++k) {
                        Var* v = pb.vars[k];
                        VarHolder* vh = pb.holders[k];
                        if (!vh || vh->var != v || vh->view || vh->views != nullptr
                                || v->holder != vh || vh->var_holder_next != vh || vh->var_holder_prev != vh
                                || !v->is_finished() || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)
                                || v->share_src || v->share_next || !v->_outputs.empty()
                                || v->storage_offset_bytes != 0
                                || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                                || !v->is_contiguous() || v->size <= 0 || v->num <= 0
                                || (v->device_id >= 0 && v->device_id != dev_id)
                                || v->dtype() != pb.dt) {
                            ok = false;
                            break;
                        }
                        if (!finished_vars.count(v) && !seen_ptrs.insert(v->mem_ptr).second) {
                            ok = false;
                            break;
                        }
                        pb.total_elems += v->num;
                        pb.total_bytes += static_cast<size_t>(v->size);
                    }
                    if (!ok || pb.total_elems <= 0 || pb.total_bytes == 0
                            || !saved_storage_readers(pb.vars).empty()) {
                        if (!comm_needs_drain) {
                            return false;
                        }
                        LOGf << "HCCL DDP overlapped bucket " << i
                             << " materialized an incompatible gradient tensor";
                    }
                }
            }

            std::lock_guard<std::mutex> lk(mgr.mu);
            auto& st = mgr.by_device[dev_id];
            if (st.poisoned)
                LOGf << "HCCL DDP communication state on device " << dev_id << " is poisoned; refusing reuse";
            const int s = static_cast<int>(i % HcclDdpDeviceState::kNumSlots);
            auto& slot = st.slots[s];
            if (i >= static_cast<size_t>(HcclDdpDeviceState::kNumSlots)) {
                ACLCHECK(aclrtStreamWaitEvent(aclstream, slot.comm_done));
                ACLCHECK(aclrtResetEvent(slot.comm_done, aclstream));
            }
            if (!ensure_slot_flat_buf(st, slot, pb.total_bytes))
                LOGf << "HCCL DDP flat buffer allocation failed (" << pb.total_bytes << " bytes)";
            pack_bucket(pb, slot.flat_buf, aclstream);
            comm_needs_drain = true;
            ACLCHECK(aclrtRecordEvent(slot.pack_done, aclstream));
            ACLCHECK(aclrtStreamWaitEvent(st.comm_stream, slot.pack_done));
            ACLCHECK(aclrtResetEvent(slot.pack_done, st.comm_stream));
            HCCLCHECK(HcclAllReduce(
                slot.flat_buf, slot.flat_buf,
                static_cast<uint64_t>(pb.total_elems),
                hccl_dtype(pb.dt), HcclReduceOp::HCCL_REDUCE_SUM,
                comm, st.comm_stream));
            scale_flat_inplace(st, slot, pb.total_elems, pb.dt, inv_world, st.comm_stream);
            // Unpack directly on comm_stream while aclstream runs subsequent backward ops;
            // flat_grads holds every VarHolder alive until after the final drain below.
            unpack_bucket(pb, slot.flat_buf, st.comm_stream);
            ACLCHECK(aclrtRecordEvent(slot.comm_done, st.comm_stream));
        }

        {
            std::lock_guard<std::mutex> lk(mgr.mu);
            auto& st = mgr.by_device[dev_id];
            const size_t drain_start = (nb > static_cast<size_t>(HcclDdpDeviceState::kNumSlots))
                ? (nb - static_cast<size_t>(HcclDdpDeviceState::kNumSlots)) : 0u;
            aclError first_err = ACL_SUCCESS;
            const char* first_err_op = nullptr;
            for (size_t j = drain_start; j < nb; ++j) {
                const int s = static_cast<int>(j % HcclDdpDeviceState::kNumSlots);
                auto& slot = st.slots[s];
                aclError r1 = aclrtStreamWaitEvent(aclstream, slot.comm_done);
                if (r1 != ACL_SUCCESS && first_err == ACL_SUCCESS) {
                    first_err = r1;
                    first_err_op = "aclrtStreamWaitEvent(aclstream, slot.comm_done)";
                }
                aclError r2 = aclrtResetEvent(slot.comm_done, aclstream);
                if (r2 != ACL_SUCCESS && first_err == ACL_SUCCESS) {
                    first_err = r2;
                    first_err_op = "aclrtResetEvent(slot.comm_done, aclstream)";
                }
            }
            if (first_err == ACL_SUCCESS) {
                comm_drained = true;
            } else {
                aclError sync_c = st.comm_stream ? aclrtSynchronizeStream(st.comm_stream) : ACL_SUCCESS;
                aclError sync_a = aclstream ? aclrtSynchronizeStream(aclstream) : ACL_SUCCESS;
                if (sync_c != ACL_SUCCESS || sync_a != ACL_SUCCESS) {
                    st.poisoned = true;
                    quarantine_all_vars_locked();
                    comm_drained = true;
                    LOGf << "acl error in " << first_err_op << " retcode: " << first_err
                         << " and error-drain stream sync failed (comm=" << sync_c
                         << ", acl=" << sync_a << "); poisoned device " << dev_id
                         << " state and quarantined " << all_vars.size()
                         << " gradient buffers";
                }
                LOGf << "acl error in " << first_err_op << " retcode: " << first_err;
            }
        }
    }

    for (Var* v : all_vars) {
        v->note_storage_mutation();
    }
    if (runtime_device_state().sync_run) {
        ACLCHECK(aclrtSynchronizeStream(aclstream));
    }
    g_hccl_ddp_last_call_overlapped = can_overlap;
    return true;
}

struct hccl_finalizer {
    ~hccl_finalizer() {
        hccl_ddp_cleanup_all();
        if (!hccl_inited) return;
        for (int i=(int)hccl_process_groups.size()-1; i>=1; --i) {
            auto& group = hccl_process_groups[i];
            if (group.owns_communicator && group.communicator)
                HCCLCHECK_PEEK(HcclCommDestroy(group.communicator));
        }
        // HCCLCHECK throws now; a throw from a destructor is std::terminate.
        HCCLCHECK_PEEK(HcclCommDestroy(world_comm));
    }
};
static hccl_finalizer hccl_finalizer;
}
