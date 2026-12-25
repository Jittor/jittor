// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "runtime/async_exec.h"
#include "runtime/device.h"
#include "runtime/backend.h"

namespace jittor {

DEFINE_RUNTIME_FLAG_WITH_SETTER(int, use_cuda, 0,
    "Use cuda or not. 1 for trying to use cuda, 2 for forcing to use cuda.");
DEFINE_RUNTIME_FLAG_WITH_SETTER(int, device_id, -1,
    "Current accelerator device for new Vars; setting it switches device in place without restarting the process.");
// Diagnostic, off by default -- the accelerator analogue of
// CUDA_LAUNCH_BLOCKING. With it on, every ACL operator waits for its own
// launch, which attributes a device error to the operator that caused it but
// also removes all overlap between the host and the accelerator: on an
// Ascend950PR a 4 MB elementwise binary went from 6.2 us to 14.1 us and a
// four-layer transformer training step from 5.05 ms to 10.39 ms, for results
// that are bit-identical either way.
DEFINE_RUNTIME_FLAG(int, sync_run, 0,
    "Wait for each accelerator operator right after launching it. Diagnostic "
    "only: it makes a device error name the operator that raised it, at the "
    "cost of all host/device overlap.");

EXTERN_LIB void sync_all(bool device_sync);

namespace {
constexpr int kNoThreadDeviceOverride = -2;
thread_local int tl_execution_device_override = kNoThreadDeviceOverride;
} // namespace

int thread_execution_device_override() noexcept {
    return tl_execution_device_override;
}

bool thread_execution_device_isolated() noexcept {
    return tl_execution_device_override != kNoThreadDeviceOverride;
}

void set_thread_execution_device_override(int device) noexcept {
    if (tl_execution_device_override != kNoThreadDeviceOverride)
        tl_execution_device_override = device;
}

ScopedThreadDeviceOverride::ScopedThreadDeviceOverride(int initial_device) noexcept
    : previous(tl_execution_device_override) {
    tl_execution_device_override = initial_device >= 0 ? initial_device : -1;
}

ScopedThreadDeviceOverride::~ScopedThreadDeviceOverride() noexcept {
    tl_execution_device_override = previous;
}

#ifdef HAS_ACCELERATOR
int get_device_count() { return backend_ops(accelerator_backend_id()).device_count(); }
int current_device() { return backend_ops(accelerator_backend_id()).current_device(); }
void set_current_device(int device) { backend_ops(accelerator_backend_id()).set_device(device); }
void set_device_public(int device) {
    if (!on_async_worker() && async_exec_inflight.load(std::memory_order_acquire))
        async_exec_wait();
    set_current_device(device);
}
void enable_peer_access(int from, int to) { backend_ops(accelerator_backend_id()).enable_peer(from, to); }
void sync_devices(uint64 devices) { backend_ops(accelerator_backend_id()).synchronize(devices); }

void add_device_switch_hook(device_switch_hook_t hook) {
    if (!get_device_count()) return;
    runtime_device_state().switch_hooks.push_back(hook);
    int device = current_device();
    if (device >= 0) hook(device);
}
#endif

void setter_use_cuda(const int& old_value, const int& requested) {
    if (old_value == requested) return;
    int value = requested;
#ifdef HAS_ACCELERATOR
    if (value) {
        if (backend_ops(accelerator_backend_id()).device_count() == 0) {
            user_warning("use_cuda=1 was requested, but no CUDA device is "
                         "available; running on the CPU (use_cuda=0).");
            value = 0;
        } else {
            LOGi << "CUDA enabled.";
            current_device();
        }
    } else {
        LOGv << "CUDA disabled.";
    }
#else
    USER_CHECK(value == 0) << "This Jittor build has no accelerator support: nvcc "
        "was not found when the core was compiled, so it was built for CPU only. "
        "Install the CUDA toolchain (pip install jittor[cuda12]) or point "
        "JT_BUILD_NVCC_PATH at an nvcc, then restart Python so the core is rebuilt.";
#endif
    // Only with something to sync: the flag is also set from the environment
    // while the library is being loaded, before the executor's own globals
    // (the fetch list) are constructed, and a sweep then walked one of them
    // unconstructed -- which object files come first decides whether it does.
    if (old_value != value && Var::number_of_lived_vars > 0) {
        // Pending graphs were prepared for the old backend. The generated
        // setter rolls back to this value if submission throws.
        runtime_device_state().use_cuda = old_value;
        sync_all(false);
    }
    runtime_device_state().use_cuda = value;
}

void setter_device_id(const int& old_value, const int& value) {
#ifdef HAS_ACCELERATOR
    if (value < 0) return;
    if (!get_device_count()) {
        LOGw << "No CUDA device available; ignoring device_id" << value;
        return;
    }
    set_current_device(value);
#else
    USER_CHECK(value < 0) << "No CUDA found.";
#endif
}

} // namespace jittor
