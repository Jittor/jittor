#pragma once
#include "runtime/rocm_precompiled_ops.h"

namespace jittor {
int rocm_precompiled_dispatch(const RocmPrecompiledCall& call, void* stream);
}
