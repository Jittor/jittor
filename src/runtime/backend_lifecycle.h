#pragma once
#include "core/common.h"

namespace jittor {

// Called only at native initialization and shutdown. A passive snapshot never
// selects a device, acquires an ACL lock or attempts to initialize the driver.
EXTERN_LIB void publish_acl_initialization(bool ready);
// @pyjt(_backend_initialization_state)
vector<int64> backend_initialization_state(const string& name);
// @pyjt(_backend_initialize)
void backend_initialize(const string& name);

} // namespace jittor
