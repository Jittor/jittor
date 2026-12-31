#pragma once
#include "runtime/dispatch_context.h"
#include "runtime/backend_fallback.h"
#include "core/var_holder.h"

namespace jittor {

// @pyjt(dispatch_context)
inline DispatchContext dispatch_context(const vector<VarHolder*>& inputs) {
    return query_dispatch_context(convert(inputs));
}

// Python dispatchers can decline a device kernel before the executor
// sees an op. Check policy before creating a host callback or moving data.
// @pyjt(_check_cpu_fallback)
inline void check_cpu_fallback(const string& operation, const string& reason) {
    check_backend_fallback(operation, accelerator_backend_id(), BackendId::Cpu, reason);
}

} // namespace jittor
