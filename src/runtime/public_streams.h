#pragma once
#include "runtime/backend.h"
#include <memory>

namespace jittor {
struct VarHolder;

// Public streams have a separate, generation-stable token space. Native
// handles are observations, never capabilities accepted from a caller.
// The first implementation admits ACL, one calling thread and async_execution=0.
// @pyjt(_public_stream_create)
uint64 public_stream_create(int device);
// @pyjt(_public_stream_default)
uint64 public_stream_default(int device);
// @pyjt(_public_stream_current)
uint64 public_stream_current(int device);
// @pyjt(_public_stream_info)
vector<uint64> public_stream_info(uint64 token);
// @pyjt(_public_stream_retain)
void public_stream_retain(uint64 token);
// @pyjt(_public_stream_release)
void public_stream_release(uint64 token);
// @pyjt(_public_stream_select)
void public_stream_select(uint64 token);
// @pyjt(_public_stream_query)
bool public_stream_query(uint64 token);
// @pyjt(_public_stream_synchronize)
void public_stream_synchronize(uint64 token);

// Events are device-lazy, as in the public NPU contract. An unrecorded event
// queries complete and waiting on it has no effect; recorded ones use ACL.
// @pyjt(_public_event_create)
uint64 public_event_create(bool timing=false);
// @pyjt(_public_event_info)
vector<int64> public_event_info(uint64 token);
// @pyjt(_public_event_retain)
void public_event_retain(uint64 token);
// @pyjt(_public_event_release)
void public_event_release(uint64 token);
// @pyjt(_public_event_record)
void public_event_record(uint64 event, uint64 stream);
// @pyjt(_public_event_wait)
void public_event_wait(uint64 event, uint64 stream);
// @pyjt(_public_event_query)
bool public_event_query(uint64 token);
// @pyjt(_public_event_synchronize)
void public_event_synchronize(uint64 token);
// @pyjt(_public_event_elapsed)
float public_event_elapsed(uint64 start, uint64 end);
// @pyjt(_public_stream_record_tensor)
void public_stream_record_tensor(VarHolder* holder, uint64 stream);

// The ACL backend installs one cold-path switch hook. The ordinary execution
// path keeps its existing fast compute-stream cache and BackendOps ABI.
using PublicStreamSwitch = void (*)(BackendStream previous, BackendStream next, bool owned);
EXTERN_LIB void register_public_stream_switch(PublicStreamSwitch callback);
EXTERN_LIB void check_public_stream_access();
EXTERN_LIB void public_stream_shutdown();
// @pyjt(_public_stream_reap_completed)
void public_stream_reap_completed();
} // namespace jittor
