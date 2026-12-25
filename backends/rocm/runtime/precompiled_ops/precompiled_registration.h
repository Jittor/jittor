#pragma once
#include "precompiled.h"

// C symbol consumed by precompiled.py after loading the extension. The core
// never resolves a HIP symbol or links device code itself.
extern "C" __attribute__((visibility("default"))) uint64_t jittor_rocm_precompiled_launcher() {
    return reinterpret_cast<uintptr_t>(&jittor::rocm_precompiled_dispatch);
}
