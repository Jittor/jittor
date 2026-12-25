// ***************************************************************
// Copyright (c) 2023 Jittor.
// All Rights Reserved. 
// Maintainers:
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
// Collective rank/world globals are declared directly here without pulling in
// mpi_wrapper.h or <mpi.h>, so MPI-free builds (JT_NCCL_NO_MPI) need no MPI
// headers or stub mpi.h at all. In MPI builds, nccl_mpi_bcast() is supplied by
// nccl_mpi_bootstrap.cc.
#include "core/common.h"
namespace jittor {
    EXTERN_LIB int mpi_world_size;
    EXTERN_LIB int mpi_world_rank;
    EXTERN_LIB int mpi_local_size;
    EXTERN_LIB int mpi_local_rank;
    EXTERN_LIB bool inside_mpi;
    EXTERN_LIB bool use_device_mpi;
#ifndef JT_NCCL_NO_MPI
    void nccl_mpi_bcast(void* buf, int count, int root);
#endif
}

#include "utils/log.h"
#ifdef IS_ROCM
#include <hip/hip_runtime.h>
#include <rccl.h>
#define JT_NCCL_RUNTIME(name) hip##name
#else
#include <cuda_runtime.h>
#include <nccl.h>
#include "helper_cuda.h"
#define JT_NCCL_RUNTIME(name) cuda##name
#endif
// nccl_dtype() below takes a NanoString; in the JT_NCCL_NO_MPI build we do not
// pull in mpi_wrapper.h, so include it here rather than rely on that path.
#include "type/nano_string.h"
#include "runtime/device.h"
#include "runtime/cuda_streams.h"
#ifndef JIT
#include "core/var_holder.h"
#endif

// helper_cuda.h guards this overload behind `#ifdef NCCL_H_`, so it only appears
// when nccl.h was included BEFORE it. Its own include guard makes the include
// above a no-op in any translation unit that already pulled it in earlier -- a
// JIT'd nccl op does, through the generated preamble -- and then
// `checkCudaErrors(ncclResult_t)` resolves against the cudaError_t overload and
// fails to compile. Declaring it here, after nccl.h, holds either way: the call
// in `check` is dependent, so ADL finds this at the point of instantiation.
#ifndef IS_ROCM
const char *_cudaGetErrorEnum(ncclResult_t error);
#endif

namespace jittor {

using NcclStream = JT_NCCL_RUNTIME(Stream_t);
using NcclEvent = JT_NCCL_RUNTIME(Event_t);

#ifdef IS_ROCM
inline const char* nccl_error_string(ncclResult_t error) {
    return ncclGetErrorString(error);
}
inline const char* nccl_error_string(hipError_t error) {
    return hipGetErrorString(error);
}
#define checkNcclErrors(expr) do { \
    auto result = (expr); \
    CHECK(int(result) == 0) << #expr << nccl_error_string(result); \
} while (false)
#else
#define checkNcclErrors(expr) checkCudaErrors(expr)
#endif

// Destroys the communicator, reporting a failure instead of raising. Idempotent.
void nccl_shutdown();
EXTERN_LIB ncclUniqueId id;
EXTERN_LIB int nccl_device_id;

struct Var;
struct VarHolder;

/**
Put the collective on this device's communication stream, ordered after the
default-stream work that produced its input.

Inside a bucket scope this is also where `ncclGroupStart()` is issued, on the
first collective of the bucket: a group has to be open around the NCCL calls
themselves, and the calls happen here, during graph execution, not while the
Python-level scope object is being constructed.
*/
// Skip the wait only if the communication stream already depends on every
// producer of the current collective on this device.
NcclStream nccl_stream_begin(bool wait_for_compute = true);

/**
Close out one collective. Takes the operator's input and output because the
deferred-join path has to keep both blocks reserved -- see
`cuda_side_stream_defer_join`. Either may be null for a point-to-point
operator, which has a buffer on only one side (a send reads, a recv writes).

Outside a bucket scope (and inside a synchronous one) this joins the default
stream back immediately, which is the conservative behaviour every collective
had before 8.02: correct, but it also means nothing can overlap with the
collective.
*/
void nccl_stream_end(Var* x=nullptr, Var* y=nullptr);

/**
Bucket several collectives into one NCCL group, and optionally let the default
stream run ahead of them.

Two independent things, deliberately behind one scope because they are only
useful together:

* **Grouping** (`ncclGroupStart`/`ncclGroupEnd`) submits the whole bucket in
  one go instead of one launch per tensor. This is what makes gradient
  bucketing worth doing: N small all-reduces cost N launches otherwise.
* **`defer_join`** leaves the comm->compute event unwaited when the bucket
  closes, so default-stream compute enqueued afterwards overlaps with the
  collectives. `nccl_comm_wait()` is what orders the default stream behind
  them again, and it must be called before the results are read.

**Contract, because violating it is silent.** A group defers the NCCL calls
until `ncclGroupEnd()`, so nothing executed inside the scope may consume a
collective's output -- it has not run yet. In practice that means the scope
should contain the collectives and a single `jt.sync` of exactly those
collective outputs, so the collectives are the sinks of the graph being
executed. Producers of the inputs are fine; they run on the default stream and
touch none of the outputs.

`nccl_bucket_begin` refuses to open a second bucket while a previous deferred
join is still outstanding, rather than quietly stacking held blocks.
*/
// @pyjt(nccl_bucket_begin)
void nccl_bucket_begin(bool defer_join=true);
// Start another group on the same ordered stream before the graph's join.
struct NcclBucketCompletion;
void nccl_bucket_begin_deferred(NcclBucketCompletion* completion = nullptr);
void nccl_wait_bucket(NcclBucketCompletion& completion);
void nccl_deferred_all_reduce(Var* x, Var* y, int group_id, bool mean,
                              NcclBucketCompletion* completion = nullptr);
// @pyjt(nccl_bucket_end)
void nccl_bucket_end();

/**
Order the default stream behind every outstanding collective and release the
blocks the deferred join was holding. No-op when nothing is outstanding.
Returns whether it actually joined anything, so a test can prove the overlap
window existed rather than assuming it.
*/
// @pyjt(nccl_comm_wait)
bool nccl_comm_wait();

// Submit ordered reductions. Large eager plans publish a completion per
// bucket so that consumers can run before the later reductions finish.
// @pyjt(nccl_all_reduce_buckets)
vector<VarHolder*> nccl_all_reduce_buckets(const vector<VarHolder*>& gradients,
                                         const vector<int>& bucket_sizes,
                                         bool inplace=false);
// Submit ordered dense gradient buckets followed by deferred sparse index/value
// all-gathers in one eager plan with per-bucket completions.
// @pyjt(nccl_all_reduce_buckets_sparse)
vector<VarHolder*> nccl_all_reduce_buckets_sparse(
    const vector<VarHolder*>& gradients,
    const vector<int>& bucket_sizes,
    const vector<VarHolder*>& sparse_idx,
    const vector<VarHolder*>& sparse_val,
    bool inplace=false);
// Whether all ranks are local on one host and lack GPU-to-GPU P2P access
// (host-staged SHM transport).
// @pyjt(nccl_is_local_host_shm)
bool nccl_is_local_host_shm();
// Lock-free host-memory all-gather of small int64 metadata vectors across
// local ranks (0 GPU stream sync). Returns {} if local host SHM is unavailable.
// @pyjt(nccl_host_allgather_int64)
vector<int64> nccl_host_allgather_int64(const vector<int64>& local_vals);
// Attach per-bucket completion events to deferred all-reduce outputs and
// return ordered wait nodes (one per bucket), keeping rank-stable launch order.
// @pyjt(nccl_wait_buckets)
vector<VarHolder*> nccl_wait_buckets(const vector<VarHolder*>& futures);
// Return rank-stable completion order for independent updates, or an empty
// vector if a gradient has other producers or the writes may overlap.
// @pyjt(nccl_gradient_ready_order)
vector<int64> nccl_gradient_ready_order(const vector<VarHolder*>& gradients,
                                        const vector<VarHolder*>& written);
// Inspect a pending gradient for a profitable sparse row scatter-add:
//   g = setitem(base, [idx], val, add)  or  g = base + setitem(zeros, [idx], val, add).
// Returns {} if ineligible, {idx, val} if base is zero (untied), or
// {idx, val, base} if base is a private computed tensor (e.g. tied lm_head).
// @pyjt(nccl_decompose_sparse_scatter)
vector<VarHolder*> nccl_decompose_sparse_scatter(VarHolder* gradient, int world_size);
// Build an additive row scatter setitem(base, [idx], val, add), aliasing
// `base` in place whenever `base` is pending and has no other data readers.
// @pyjt(nccl_scatter_add_inplace)
VarHolder* nccl_scatter_add_inplace(VarHolder* base, VarHolder* idx, VarHolder* val);

/**
Wait on the host until every point-to-point operation already issued on this
device's communication stream has completed.

``ncclSend``/``ncclRecv`` return as soon as the operation is enqueued; the
GPU stream blocks until the peer posts the matching operation, but the host
does not. torch's blocking ``send``/``recv`` promise the data is in flight by
the time they return, so the process-group wrappers call this after the
operator's flush. It orders the calling thread's default stream behind the
communication stream first (the same join order a collective uses) and then
synchronizes that stream, which is what makes it wait for the NCCL work rather
than only for the host-side launch.
*/
// @pyjt(nccl_p2p_sync)
void nccl_p2p_sync();

// Direct eager in-place / direct-destination NCCL collectives for materialized
// contiguous CUDA tensors without pending destination readers. Return false to
// fall back to the lazy collective op path.
// @pyjt(nccl_direct_all_reduce)
bool nccl_direct_all_reduce(VarHolder* dst, int group_id=0, string op="sum", bool no_grad=false);
// @pyjt(nccl_direct_broadcast)
bool nccl_direct_broadcast(VarHolder* dst, int root, int group_id=0, bool no_grad=false);
// @pyjt(nccl_direct_all_gather_packed)
bool nccl_direct_all_gather_packed(const vector<VarHolder*>& dsts, VarHolder* in, int group_id=0, bool no_grad=false);
// @pyjt(nccl_direct_all_gather)
bool nccl_direct_all_gather(VarHolder* out, VarHolder* in, int group_id=0, bool no_grad=false);
// @pyjt(nccl_direct_reduce_scatter)
bool nccl_direct_reduce_scatter(VarHolder* out, VarHolder* in, int group_id=0, string op="sum", bool no_grad=false);

/**
Map a jittor dtype to the NCCL datatype used to send it.

This is the only NCCL dtype table; the five collective operators all go
through it. It is expanded from the same canonical dtype list as MPI's and
HCCL's tables (runtime/collective_dtype.h), so the three cannot drift apart --
they already had: before this, nccl_all_reduce_op.cc was the one operator of
the five whose table had no bfloat16 entry, so a bf16 all-reduce failed to
compile while bf16 broadcast/reduce/all_gather/reduce_scatter worked.

Raises (LOGf) on a dtype NCCL has no type for, instead of expanding to nothing.
*/
ncclDataType_t nccl_dtype(NanoString dtype);

// Broadcast copies bytes without arithmetic. Boolean masks use the canonical
// uint8 transport while retaining their boolean Var dtype and storage. Keep
// nccl_dtype() unchanged: uint8 SUM is not a boolean reduction.
inline ncclDataType_t nccl_broadcast_dtype(NanoString dtype) {
    return nccl_dtype(dtype == ns_bool ? ns_uint8 : dtype);
}

// Generate/expose the opaque bootstrap id as bytes. Store transport belongs
// to Python; the NCCL wrapper only consumes the exact binary payload.
// @pyjt(nccl_get_unique_id)
vector<int> nccl_get_unique_id();
// @pyjt(nccl_init_with_unique_id)
void nccl_init_with_unique_id(vector<int> unique_id, bool defer_device=false);
// @pyjt(nccl_cancel_pending_init)
bool nccl_cancel_pending_init();
// @pyjt(nccl_comm_device)
int nccl_comm_device();

/**
Create and query NCCL process groups.

Group 0 is the communicator built by nccl_init(). Every later group owns an
independent communicator whose local rank order follows `ranks`. All world
ranks must call nccl_create_process_group in the same order, matching
torch.distributed.new_group's collective contract.
*/
// @pyjt(nccl_create_process_group)
int nccl_create_process_group(vector<int> ranks);
// Store transport supplies the same opaque id to every participant. The
// existing owner still validates ranks and creates the communicator.
// @pyjt(nccl_create_process_group_with_unique_id)
int nccl_create_process_group_with_unique_id(vector<int> ranks, vector<int> unique_id);
// @pyjt(nccl_process_group_size)
int nccl_process_group_size(int group_id=0);
// @pyjt(nccl_process_group_rank)
int nccl_process_group_rank(int group_id=0);
ncclComm_t nccl_process_group_comm(int group_id=0);

/**
Build this rank's NCCL communicator. Call once, after `import jittor` has
loaded this module; safe to call again (it returns immediately).

This used to be a static constructor (`static nccl_initer nccl_init;`), so it
ran during dlopen. HCCL moved off that shape and its wrapper says why: a
blocking rendezvous plus a blocking communicator build at load time hangs
`import jittor` with no way to interrupt or report it. NCCL kept the static
constructor, and there it is worse -- a failure has nowhere to go. The
exception has to unwind through the C frames of the dynamic loader, finds no
handler, and the process dies in std::terminate; `import jittor` never gets to
raise anything a caller could catch or a traceback could point at. 8.09.
*/
// @pyjt(nccl_init)
void nccl_init();

} // jittor
