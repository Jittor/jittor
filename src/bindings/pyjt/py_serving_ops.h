#pragma once

#include <Python.h>
#include "core/common.h"

namespace jittor {

// The selected CUDA RMSNorm provider's FP32 no-grad construction path.
// Consult the live backend source generator and construct a fresh CodeOp;
// retain no tensors, graph, execution plan or source callback. Unsupported
// inputs return None for the provider's general Python implementation.
// @pyjt(_try_rms_norm_cuda)
PyObject* try_rms_norm_cuda(PyObject* x, PyObject* weight, PyObject* epsilon,
                           PyObject* source_fn);

// Try an independent, stopped-gradient copy of a materialized ROCm tensor.
// @pyjt(_try_eager_rocm_clone)
PyObject* try_eager_rocm_clone_tensor(PyObject* source);

// Bind the exact Torch Tensor type and its Python clone fallback.
// @pyjt(_bind_rocm_clone)
PyObject* bind_rocm_clone(PyObject* tensor_type, PyObject* fallback);

// Build a batched FP32 ROCm norm and publish the scaled gradients.
// @pyjt(_try_rocm_clip_grad_l2)
PyObject* try_rocm_clip_grad_l2(PyObject* grads, PyObject* tensor_type,
                               double max_norm, PyObject* source);

// Copy a materialized graph output into caller-owned CUDA storage, or return
// a zero-copy VarHolder referencing the static output buffer when `allow_direct`
// is set (e.g. under `torch.compiler.cudagraph_mark_step_begin()`).
// @pyjt(_try_snapshot_cuda_step_output)
PyObject* try_snapshot_cuda_step_output(PyObject* source, bool allow_grad=false, bool allow_direct=false);

// Mark the beginning of a new CUDA-graph step on the current thread
// (`torch.compiler.cudagraph_mark_step_begin()`).
// @pyjt(_step_cudagraph_mark_step_begin)
void step_cudagraph_mark_step_begin();

// Current thread's CUDA-graph step mark epoch (0 if never marked).
// @pyjt(_step_cudagraph_mark_epoch)
uint64 step_cudagraph_mark_epoch();

// Create shared direct-output tracking state for a recorded CUDA graph so
// Python StepCapture and C++ FastCudaStepReplay coordinate COW detachment
// and pending lazy-reader materialization across launches.
// @pyjt(_create_cuda_step_direct_out_state)
PyObject* create_cuda_step_direct_out_state(PyObject* graph_outs, uint64 creation_epoch);

// Materialize pending lazy readers of `graph_outs`, COW-detach any live
// external aliases on same-epoch relaunches (or when `force_detach` is true),
// bump storage mutation versions, and return whether direct-output aliasing is
// enabled for the upcoming launch.
// @pyjt(_prepare_cuda_step_direct_outputs)
bool prepare_cuda_step_direct_outputs(PyObject* state_capsule, PyObject* graph_outs,
                                      bool force_detach=false);

// Return the raw CUDA device pointer of a kept step output if it safely owns
// contiguous regular-allocator storage (non-view, non-graph_pool, disjoint from
// `protected_vars`) and can serve directly as a CUDA-graph output without an
// in-graph readout copy; returns 0 otherwise.
// @pyjt(_cuda_graph_direct_output_ptr)
uint64 cuda_graph_direct_output_ptr(PyObject* output, PyObject* protected_vars);

// Wrap a materialized step output as a finished, frontend-typed VarHolder
// sharing the same storage (used after recording a direct CUDA-graph output).
// @pyjt(_make_ready_cuda_graph_output)
PyObject* make_ready_cuda_graph_output(PyObject* output);

// Attach a backward-raising Tapes edge from `sources` to `value` without
// constructing per-input TapeOps.
// @pyjt(_tag_replayed_result)
PyObject* tag_replayed_result(PyObject* value, PyObject* sources);

// Build an opaque fast-replay descriptor for a device-graph StepCapture
// (supports both stateless inference and stateful training/decode steps).
// Returns None when the signature/output layout should use the general path.
// @pyjt(_build_fast_cuda_step_replay)
PyObject* build_fast_cuda_step_replay(
    int64 graph_handle, int64 pool_handle, bool guard_external_backward,
    bool expect_no_grad, PyObject* pos_args, PyObject* kwargs, PyObject* targets,
    PyObject* pending_roots, PyObject* folded_leaves, PyObject* grad_leaves,
    PyObject* const_inputs, PyObject* state_holders, PyObject* state_olds,
    PyObject* guards, PyObject* prologue_hooks, PyObject* out_requires_grad,
    PyObject* diff_leaves, PyObject* graph_outs, int output_kind,
    PyObject* object_arguments=nullptr, PyObject* scalar_guards=nullptr,
    PyObject* leaf_ptr_guards=nullptr, PyObject* direct_out_state=nullptr,
    PyObject* fast_module_modes=nullptr, bool direct_inputs=false);

// Check whether `(args, kwargs)` matches the captured signature of a
// FastCudaStepReplay capsule without executing the replay.
// @pyjt(_match_fast_cuda_step_replay_args)
bool match_fast_cuda_step_replay_args(PyObject* capsule, PyObject* args, PyObject* kwargs);

// Execute a device-graph StepCapture replay in a single C++ call:
// validate signature/guards/state/leaves, run prologue, stage inputs, launch
// device graph, and snapshot outputs on one compute-stream acquisition.
// Returns None on any miss so the Python fallback handles it.
// @pyjt(_try_fast_cuda_step_replay)
PyObject* try_fast_cuda_step_replay(PyObject* capsule, PyObject* args, PyObject* kwargs);

// Try a list or tuple of direct-input fast replay capsules in C++, returning
// the first matching replay result or None if none match the caller's inputs.
// @pyjt(_try_fast_cuda_step_replay_any)
PyObject* try_fast_cuda_step_replay_any(PyObject* capsules, PyObject* args, PyObject* kwargs);

// Mark a fast replay capsule as retired so no in-flight or subsequent lookup
// launches its graph (even if a Python guard triggers reentrant invalidation).
// @pyjt(_retire_fast_cuda_step_replay)
void retire_fast_cuda_step_replay(PyObject* capsule);

// Build an opaque fast-replay descriptor for an inference GraphReplay
// recording (supports both CUDA and ACL device graphs). Returns None when
// any binding/argument layout requires the general Python path.
// @pyjt(_build_fast_graph_replay)
PyObject* build_fast_graph_replay(
    int64 graph_handle, PyObject* pos_args, PyObject* kwargs,
    PyObject* targets, PyObject* cap_outputs, PyObject* graph_outs,
    PyObject* params, PyObject* binding_entries, PyObject* binding_containers,
    PyObject* module_cls, PyObject* autocast_state,
    int expected_amp_reg, bool expected_autocast,
    int64 output_bytes, int output_kind);

// Validate all GraphReplay guards (arguments, unfinished outputs, AMP/autocast,
// module bindings, and parameter versions) in one C++ call for auto_replay_for.
// @pyjt(_check_fast_graph_replay_auto)
bool check_fast_graph_replay_auto(PyObject* capsule, PyObject* args, PyObject* kwargs);

// Execute a GraphReplay device-graph replay in a single C++ call: validate
// guards, stage inputs, launch device graph, allocate fresh caller-owned
// output buffers and copy outputs on one compute-stream acquisition.
// Returns None on any miss so the Python fallback handles it.
// @pyjt(_try_fast_graph_replay)
PyObject* try_fast_graph_replay(PyObject* capsule, PyObject* args, PyObject* kwargs);

// C++ fast path for optimizer `_effective_device(var)`: returns -1 for CPU
// or the device index for accelerator placement/dispatch.
// @pyjt(_effective_device_fast)
PyObject* effective_device_fast(PyObject* var_obj);

// Attach C++ Tapes backward routing for a float MappedMatmulOp whose operand(s)
// were replaced by their untransposed base(s), preserving 1st- and 2nd-order
// derivatives wrt transposed views with zero Python Function overhead.
// Returns None if the operands require the general Python fallback.
// @pyjt(_wrap_mapped_matmul_operand_grads)
PyObject* wrap_mapped_matmul_operand_grads(
    PyObject* product_obj, PyObject* a_obj, PyObject* b_obj,
    PyObject* aa_obj, PyObject* bb_obj);

// General C++ batch helpers for Optimizer host loops (100% backend-agnostic).
// @pyjt(_optim_params_plain)
bool optim_params_plain(PyObject* params, PyObject* exact_var_type, bool require_trainable);

// @pyjt(_optim_state_buffers_aligned)
bool optim_state_buffers_aligned(PyObject* params, PyObject* state_lists, PyObject* var_type);

// @pyjt(_optim_batch_update_vars)
bool optim_batch_update_vars(PyObject* targets, PyObject* values, PyObject* exact_var_type);

// @pyjt(_optim_batch_store_grads)
bool optim_batch_store_grads(PyObject* slots, PyObject* grads, PyObject* exact_var_type);

// @pyjt(_optim_batch_zero_grad)
bool optim_batch_zero_grad(PyObject* grads, PyObject* zeros, PyObject* exact_var_type);

// @pyjt(_optim_fused_sgd_acl_fast)
PyObject* optim_fused_sgd_acl_fast(
    PyObject* params, PyObject* velocities, PyObject* gradients,
    double lr, double momentum, double weight_decay, double dampening,
    bool nesterov, bool first_step);

} // namespace jittor
