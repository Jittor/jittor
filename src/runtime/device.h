// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "runtime/device_state.h"

namespace jittor {

// Private flag_scope rollback protocol. The caller cannot supply an unchecked
// device mode: only the saved, previously valid state can be restored.
// @pyjt(_push_device_mode_scope)
uint64 push_device_mode_scope();
// @pyjt(_pop_device_mode_scope)
void pop_device_mode_scope(uint64 token, bool restore);

// Thread-local execution-device override.
// While a `ScopedThreadDeviceOverride` is active on a thread, backend queries
// and switches (`current_device()`, `set_current_device()`, and driver
// `on_device()` scopes) operate on this thread's own binding without mutating
// the process-global default `RuntimeDeviceState::{current_device, device_id}`
// observed by other threads.
// Values returned by `thread_execution_device_override()`:
//   -2 : no override active (use process-global RuntimeDeviceState)
//   -1 : override active, device not yet resolved on this thread
//  >=0 : override active, pinned to this device ordinal
EXTERN_LIB int thread_execution_device_override() noexcept;
EXTERN_LIB bool thread_execution_device_isolated() noexcept;
EXTERN_LIB void set_thread_execution_device_override(int device) noexcept;

struct ScopedThreadDeviceOverride {
    int previous;
    explicit ScopedThreadDeviceOverride(int initial_device = -1) noexcept;
    ~ScopedThreadDeviceOverride() noexcept;
    ScopedThreadDeviceOverride(const ScopedThreadDeviceOverride&) = delete;
    ScopedThreadDeviceOverride& operator=(const ScopedThreadDeviceOverride&) = delete;
};

} // namespace jittor


#ifdef HAS_ACCELERATOR

namespace jittor {

inline int runtime_use_cuda() { return runtime_device_state().use_cuda; }

// @pyjt(get_device_count)
int get_device_count();

// ---- Device placement -------------------------------------------------
// One process uses every visible device of the selected backend. `device_id` is the *current*
// device: new Vars are placed on it (Var::device_id) and kernels launch on
// it until an op says otherwise. Setting it calls the backend and lets
// every library wrapper swap in that device's handle; it never restarts the
// process, and the other devices stay visible and usable.

// The current device, or -1 when no accelerator is visible.
// @pyjt(current_device)
int current_device();
// Make `device` current through the backend and every registered switch hook.
void set_current_device(int device);
// Public Python entry point: drains any in-flight async worker batch first
// so an explicit device switch never races with or gets reverted by the worker.
// @pyjt(set_device)
void set_device_public(int device);

// Registered by the cuDNN/cuBLAS/cuRAND/... wrappers so the one global handle
// their ops read always belongs to the current device. A hook is called once
// on registration for the device that is current then, and after every switch.
void add_device_switch_hook(device_switch_hook_t hook);

// Let `to` read `from`'s memory directly, once per ordered pair. Where the
// hardware cannot peer this does nothing and copies fall back to staging
// through the backend's supported staging path.
void enable_peer_access(int from, int to);

// Synchronize every device in the bitmask (bit d = device d),
// restoring the current device afterwards. An empty mask means "the current
// device only".
void sync_devices(uint64 devices);

// Pre-armed device switch guard: records `previous` BEFORE invoking
// `set_current_device(target)` so that if a device switch hook throws after
// the underlying runtime device has already moved, stack unwinding still
// restores `previous`.
struct ScopedDeviceSwitchGuard {
    int restore_dev = -1;
    void switch_to(int target, int previous) {
        if (target != previous) {
            restore_dev = previous;
            set_current_device(target);
        }
    }
    ~ScopedDeviceSwitchGuard() noexcept {
        if (restore_dev >= 0) {
            const int prev = restore_dev;
            restore_dev = -1;
            try {
                set_current_device(prev);
            } catch (...) {}
        }
    }
    ScopedDeviceSwitchGuard() = default;
    ScopedDeviceSwitchGuard(const ScopedDeviceSwitchGuard&) = delete;
    ScopedDeviceSwitchGuard& operator=(const ScopedDeviceSwitchGuard&) = delete;
};

} // jittor

#else

namespace jittor {

constexpr int runtime_use_cuda() { return 0; }

inline int get_device_count() { return 0; }
inline int current_device() { return -1; }
inline void set_current_device(int) {}
inline void set_device_public(int) {}
inline void add_device_switch_hook(device_switch_hook_t) {}
inline void enable_peer_access(int, int) {}
inline void sync_devices(uint64) {}

struct ScopedDeviceSwitchGuard {
    int restore_dev = -1;
    void switch_to(int, int) {}
    ~ScopedDeviceSwitchGuard() noexcept = default;
    ScopedDeviceSwitchGuard() = default;
    ScopedDeviceSwitchGuard(const ScopedDeviceSwitchGuard&) = delete;
    ScopedDeviceSwitchGuard& operator=(const ScopedDeviceSwitchGuard&) = delete;
};

} // jittor
#endif
