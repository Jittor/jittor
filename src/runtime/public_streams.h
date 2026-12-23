#pragma once
#include "runtime/backend.h"
#include <memory>

namespace jittor {
struct VarHolder;
struct Allocator;

// A genuine native stream plus its owner. Allocators retain this lease until
// the last storage owner releases, then record completion on that stream.
struct StreamUse {
    BackendStream stream;
    std::shared_ptr<void> owner;
};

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

// Execution and allocator owners use these without constructing a registry or
// touching a driver on the ordinary/default path. A nondefault pool domain
// prevents cached blocks from being reused on a different physical stream.
EXTERN_LIB void* public_execution_stream(int device);
EXTERN_LIB uint64 public_allocation_domain(Device device);
EXTERN_LIB bool public_stream_selected();
// ACL workspace/ring owners retain the actual stream while caching its raw
// handle. No registry or driver is created on the ordinary default path.
EXTERN_LIB std::shared_ptr<void> public_stream_resource_lease(BackendStream stream);
EXTERN_LIB void public_stream_reap_allocations();
// @pyjt(_public_stream_reap_completed)
void public_stream_reap_completed();
EXTERN_LIB void public_stream_defer_free(Allocator* allocator, void* pointer,
    size_t size, size_t allocation, const vector<StreamUse>& streams);
EXTERN_LIB void public_stream_shutdown();
} // namespace jittor
