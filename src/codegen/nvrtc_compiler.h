// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <memory>
#include <string>
#include <vector>
#include "core/common.h"
#include "codegen/jit_key.h"

namespace jittor {

struct Op;
struct FusedOp;
struct FusedOpContext;
struct VarHolder;

DECLARE_FLAG(int, use_nvrtc);

enum class NvrtcDType : uint8_t {
    F32 = 0,
    F64 = 1,
    F16 = 2,
    BF16 = 3,
    I32 = 4,
    I64 = 5,
    I8 = 6,
    U8 = 7,
    BOOL = 8,
    I16 = 9,
    U16 = 10,
    U32 = 11,
    U64 = 12,
    INVALID = 255,
};

struct NvrtcInputBinding {
    int fop_var_idx = -1;
    NvrtcDType dtype = NvrtcDType::INVALID;
    bool is_strided = false;
    bool is_scalar = false;
    uint32_t stride_mask = 0;
    int transpose_op_idx = -1;
    bool before_transform = false;
};

struct NvrtcOutputBinding {
    int fop_var_idx = -1;
    NvrtcDType dtype = NvrtcDType::INVALID;
    bool is_scalar = false;
};

struct NvrtcScalarArrayBinding {
    int fop_op_idx = -1;
    NvrtcDType dtype = NvrtcDType::INVALID;
};

struct NvrtcKernelPlan {
    int rank = 0;
    // The first of up to four sibling reductions, or a single reindex.
    int transform_op = -1;
    int reduction_count = 0;
    bool reduction = false;
    bool column_write_through = false;
    bool tiled_reindex = false;
    bool any_strided = false;
    bool fixed_coordinates = false;
    int vec_width = 1;
    uint32_t coordinate_mask = 0; // axes used for strided loads or IndexOp values
    std::vector<NvrtcInputBinding> inputs;
    std::vector<NvrtcOutputBinding> outputs;
    std::vector<NvrtcScalarArrayBinding> scalar_arrays;
};

// Self-contained compilation snapshot with ZERO Op* or Var* pointers.
// Safe to hand off to an asynchronous background compilation thread.
struct NvrtcCompileSnapshot {
    std::string jit_key;
    std::string cuda_source;
    std::string math_policy;
    int sm_arch = 0;
    int test_compile_delay_ms = 0;
#ifdef IS_ROCM
    std::string hip_arch;
#endif
    NvrtcKernelPlan plan;
};

struct NvrtcFusedKernel;
struct NvrtcRawKernel;

// Whether native runtime compilation and module loading are available (NVRTC/HIPRTC).
bool nvrtc_is_available();

// Fast check whether a CUDA FusedOp is eligible for in-process NVRTC compilation.
bool nvrtc_can_compile(FusedOp* fop);

// Build a self-contained snapshot (ZERO Op*/Var* pointers) synchronously on the
// calling thread while fop and its vars are live.
bool nvrtc_build_snapshot(FusedOp* fop, const std::string& jit_key, NvrtcCompileSnapshot& out);

// Compile (or load from disk cache) a snapshot into an executable NvrtcFusedKernel.
// Pure CPU work (no CUDA driver context required); safe on any background thread.
std::shared_ptr<NvrtcFusedKernel> nvrtc_compile_snapshot(const NvrtcCompileSnapshot& snap);

// Compile an eligible CUDA FusedOp directly into `ctx` (used by parallel_compiler).
bool nvrtc_try_compile(FusedOp* fop, FusedOpContext& ctx, const std::string& jit_key);

// Eagerly load an NVRTC kernel's CUmodule into the calling thread's current
// CUDA context (if one is active and not recording a CUDA Graph).
void nvrtc_preload_kernel(NvrtcFusedKernel& kernel);

// Compile (or load from disk cache), cache into jit_fused_ops/jit_key_mapper,
// and execute an eligible CUDA FusedOp immediately.
bool nvrtc_try_compile_and_run(FusedOp* fop, JK& jk);

// Generic jit_op_entry_t trampoline for launching an NVRTC-compiled FusedOp.
void nvrtc_fused_entry(Op* op);

// Compile any self-contained CUDA `__global__` source in-process via NVRTC
// (with .nvrtc.cubin disk cache and per-CUcontext CUmodule cache).
std::shared_ptr<NvrtcRawKernel> nvrtc_compile_raw_kernel(
    const std::string& cuda_source,
    const std::string& kernel_name,
    const std::vector<std::string>& extra_options = {},
    const std::string& cache_key_hint = "",
    bool include_prelude = true,
    std::string* error_log = nullptr,
    int target_sm_arch = 0);

// Transparent in-process NVRTC compilation for qualifying single-kernel CUDA CodeOps.
// Returns &nvrtc_code_op_entry on success or nullptr to fall back silently to nvcc.
jit_op_entry_t nvrtc_try_compile_code_op(Op* op, const std::string& jit_key);

// Generic jit_op_entry_t trampoline for launching an NVRTC-compiled CodeOp.
void nvrtc_code_op_entry(Op* op);

// Look up a compiled NVRTC CodeOp kernel by jit_key (nullptr if not found).
const void* nvrtc_find_code_kernel(const char* jit_key, size_t len);

// Internal diagnostic counters for tests/benchmarks:
// [available, compile_count, disk_cache_hit_count, launch_count, fallback_count]
// @pyjt(_nvrtc_stats)
vector<int64> nvrtc_stats();

// In-memory NVRTC binary deduplication cache counters:
// [unique_binaries, retained_source_bytes, retained_image_bytes,
//  singleflight_owners, singleflight_waiters]
// @pyjt(_nvrtc_binary_cache_stats)
vector<int64> nvrtc_binary_cache_stats();

// Internal diagnostic helper exercising `nvrtc_compile_snapshot` directly
// (empty `jit_key` bypasses persistent disk cache for isolated singleflight tests).
// @pyjt(_nvrtc_compile_snapshot_for_test)
bool py_nvrtc_compile_snapshot_for_test(
    const string& cuda_source,
    const string& math_policy = "strict",
    const string& jit_key = "",
    int test_hold_ms = 0);

// Validate whether a serialized jit_key `choices` string permits NVRTC compilation.
// @pyjt(_nvrtc_choices_allowed)
bool nvrtc_choices_allowed(const string& choices);

// CodeOp auto-NVRTC diagnostic counters:
// [code_compile_count, code_disk_hit_count, code_launch_count, code_fallback_count]
// @pyjt(_nvrtc_code_stats)
vector<int64> nvrtc_code_stats();

// Most recent CodeOp auto-NVRTC fallback reason (empty if none recorded yet).
// @pyjt(_nvrtc_code_last_fallback)
string nvrtc_code_last_fallback();

// Dry-run explanation of whether an unexecuted jt.code output Var would run on
// cpu, nvrtc, or nvcc without compiling or executing it. Returns [backend, reason].
// @pyjt(_nvrtc_code_explain_var)
vector<string> py_nvrtc_code_explain_var(VarHolder* vh);

// Pure source-level dry-run explanation of CodeOp auto-NVRTC eligibility
// (works in both CPU-only and CUDA builds without a GPU).
// Returns ["nvrtc", ""] if eligible, else ["nvcc", reason].
// @pyjt(_nvrtc_code_explain_source)
vector<string> py_nvrtc_code_explain_source(
    const string& cuda_header,
    const string& cuda_src,
    const vector<int>& in_dims,
    const vector<string>& in_dtypes,
    const vector<int>& out_dims,
    const vector<string>& out_dtypes);

// Compile raw CUDA source in-process via NVRTC and return [handle_id, sm_arch, is_cubin].
// @pyjt(_nvrtc_compile_raw_kernel)
vector<int64> py_nvrtc_compile_raw_kernel(
    const string& source,
    const string& kernel_name,
    vector<string>&& options = {},
    bool include_prelude = true);

// Resolve an NVRTC raw kernel handle for the target (or active) CUDA context:
// returns [cu_function_u64, cu_context_u64, device_id].
// @pyjt(_nvrtc_raw_kernel_func)
vector<uint64> py_nvrtc_raw_kernel_func(int64 handle_id, int device_id = -1);

} // namespace jittor
