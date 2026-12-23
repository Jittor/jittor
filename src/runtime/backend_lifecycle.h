#pragma once
#include "runtime/backend.h"

namespace jittor {

// A passive driver owner snapshot. PID is the process that completed native
// initialization; readiness is withdrawn by shutdown. Neither query initializes.
struct BackendInitializationState {
    int64 pid = 0;
    bool ready = false;
};

using BackendFrontendInitializer = void (*)();
EXTERN_LIB void register_backend_frontend_initializer(BackendFrontendInitializer callback);
EXTERN_LIB void backend_prepare_work(BackendId backend);
EXTERN_LIB void backend_frontend_initialized();
// @pyjt(_backend_initialization_state)
vector<int64> backend_initialization_state(const string& name);
// @pyjt(_backend_initialize)
void backend_initialize(const string& name);

} // namespace jittor
