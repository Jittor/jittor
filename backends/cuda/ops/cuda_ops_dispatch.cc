// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Coordinator for per-domain CUDA BackendOpSlot dispatchers under
// backends/cuda/ops/*/*_dispatch.cc. Referencing each domain anchor guarantees
// linker retention of all domain registration TUs.

#include "ops/dispatch_common.h"

namespace jittor {
namespace {

struct CudaOpsDispatchAnchor {
    CudaOpsDispatchAnchor() {
        cuda_dispatch::register_elementwise_ops();
        cuda_dispatch::register_nn_ops();
        cuda_dispatch::register_optim_ops();
        cuda_dispatch::register_optim_eager_adamw();
        cuda_dispatch::register_optim_eager_clip();
        cuda_dispatch::register_gather_bridge();
        cuda_dispatch::register_reduce_scan_ops();
        cuda_dispatch::register_sorting_ops();
        cuda_dispatch::register_indexing_ops();
        cuda_dispatch::register_vision_ops();
        cuda_dispatch::register_linalg_ops();
    }
};

CudaOpsDispatchAnchor g_cuda_ops_dispatch_anchor;

} // namespace
} // namespace jittor
