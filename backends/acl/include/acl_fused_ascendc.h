// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// AscendC fused-kernel path for float32 elementwise groups.
//
// The generic ACL path walks a fused group and issues one aclnn launch per
// node. This path generates one AscendC kernel for the whole group, compiles
// it with ccec (the device compiler the CUDA backend calls nvcc) and launches
// it once. It handles only what it can prove correct -- float32, contiguous,
// identical element counts, unary/binary nodes with a bit-exact AscendC
// intrinsic -- and reports failure for everything else so the caller keeps
// using the per-node path. It never falls back to another backend.
#pragma once
#include "core/common.h"

namespace jittor
{
    struct FusedOp;
    struct Var;

    // A private, versioned Philox4x32-10 raw32 stream. Unlike the optional
    // fusion optimization, this entry must succeed natively or throw. It
    // never uses the default CANN RNG or a host-generated output.
    void exec_acl_private_uniform(Var *output, uint64 seed, int64 offset, int64 span);

    // Runs `fop` as a single generated AscendC kernel. Returns false without
    // any side effect when the group is not eligible or the feature is off,
    // in which case the caller must run its normal per-node path.
    bool exec_fused_ascendc(FusedOp *fop);

    // Number of groups this path has executed, for tests and benchmarks.
    // Reachable from python through the core library's jt_acl_ascendc_*
    // C entry points; see bench/asc_bench.py.
    int64 acl_ascendc_fused_count();

    // Nodes inside those groups: the launches this path removed is
    // (nodes - groups).
    int64 acl_ascendc_fused_node_count();

    // "<count>\t<reason>" per line, for the groups this path declined while
    // the acl_ascendc_report environment variable was set.
    string acl_ascendc_reject_report();

    // Compile (or reuse from the JITTOR_HOME disk/memory cache) an AscendC
    // kernel source with ccec and resolve `symbol_name`. Returns nullptr if
    // the toolchain is unavailable or compilation fails so callers can keep
    // their ACLNN path.
    EXTERN_LIB void *acl_compile_ascendc_kernel(const string &tag_prefix,
                                     const string &src,
                                     const char *symbol_name);

    // Compile (or reuse from the JITTOR_HOME disk/memory cache) an AscendC
    // MIX (Cube+Vector) kernel source with bisheng and resolve `symbol_name`.
    EXTERN_LIB void *acl_compile_ascendc_mix_kernel(const string &tag_prefix,
                                     const string &src,
                                     const char *symbol_name);

    // Number of AI vector cores on the active Ascend SoC.
    EXTERN_LIB int acl_ascendc_vector_cores();

    // Synchronize aclstream when diagnostic sync_run mode is enabled.
    EXTERN_LIB void acl_ascendc_maybe_sync();

} // jittor
