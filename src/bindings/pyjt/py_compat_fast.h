#pragma once

#include <Python.h>
#include "core/common.h"
#include "core/var_holder.h"

namespace jittor {

// Eager shortcuts must yield to Python only on threads with a visible mode.
extern thread_local bool torch_dispatch_mode_active;
// @pyjt(_set_torch_dispatch_mode_active)
void set_torch_dispatch_mode_active(bool active);

// @pyjt(_cuda_direct_launch_guard)
PyObject* cuda_direct_launch_guard();


// @pyjt(_make_plain_data_metadata)
PyObject* make_plain_data_metadata(PyObject* types);
// @pyjt(_plain_data_metadata)
PyObject* plain_data_metadata(PyObject* value);
// @pyjt(_cuda_record_var_stream)
void cuda_record_var_stream(VarHolder* holder, uint64 stream_handle);
// @pyjt(_cuda_fast_slice_write_vec16_count)
uint64 cuda_fast_slice_write_vec16_count();
// @pyjt(_cuda_fast_ops_test_scratch_wait_event_count)
int cuda_fast_ops_test_scratch_wait_event_count_py();
// @pyjt(_fast_cublas_eager_cached_handle_count)
uint64 fast_cublas_eager_cached_handle_count();
// @pyjt(_sfrl_cached_block_owner_tag)
PyObject* sfrl_cached_block_owner_tag_py(int device, uint64 ptr);

// Native fast paths for the torch frontend's per-tensor accessors: each
// replaces a Python function on a path every operator of a model takes.

// `Tensor.dtype` on a frontend tensor: the frontend's dtype object for the
// native dtype, from the `_frontend_dtype_objects` table its type carries, or
// the native name where the table has none (`method_api._dtype_get`).
// @pyjt(_frontend_dtype)
PyObject* frontend_dtype(PyObject* self);

// Differentiate once, preserving missing targets. If every result already
// has its target's dtype, prepare ordinary stopped gradients in native code;
// otherwise return the untouched results for the frontend's normalization.
// A hook result dictionary populated during grad() also needs the original
// Var IDs. The tuple is (gradients, prepared); create_graph keeps derivative edges.
// @pyjt(_grad_optional_prepare)
PyObject* grad_optional_prepare(VarHolder* loss,
    const vector<VarHolder*>& targets, bool retain_graph, bool create_graph,
    PyObject* hook_results=nullptr);

// Batch the existing imperative storage writes after the optimizer has
// resolved its group readers. False leaves every destination untouched.
// Only materialized, dense CUDA tensors outside capture are accepted.
// @pyjt(_try_optimizer_copies)
bool try_optimizer_copies(PyObject* targets, PyObject* values);

// Read current canonical holder metadata as one batch. None leaves observable
// Python descriptors, subclasses and container iteration to the caller.
// @pyjt(_try_optimizer_shape_changes)
PyObject* try_optimizer_shape_changes(PyObject* params, PyObject* moments,
    PyObject* variances, PyObject* canonical_types);

// Fresh Adam entries or independently advanced, unexposed integer counters.
// None leaves custom descriptors, counters and containers untouched. The
// caller keeps provider selection between these two separate operations.
// @pyjt(_try_optimizer_adam_entries)
PyObject* try_optimizer_adam_entries(PyObject* group, PyObject* gradients,
    PyObject* steps, PyObject* canonical_types, PyObject* protocol, bool advance);

// Fresh optimizer update metadata only: unknown Python protocols stay on the
// caller's ordinary path. No holder, value or eligibility survives the call.
// @pyjt(_try_pack_optimizer_updates)
PyObject* try_pack_optimizer_updates(PyObject* active, PyObject* updates,
    PyObject* canonical_types, PyObject* writer, PyObject* protocol);

// True/False for ordinary class attributes; None preserves Python descriptors.
// @pyjt(_try_optimizer_writers)
PyObject* try_optimizer_writers(PyObject* targets, PyObject* writer,
    PyObject* protocol);

// Publish this backward's fresh stopped gradients into empty ordinary slots.
// False leaves custom accessors, accumulation and shared targets to Python.
// All eligibility and holder metadata are read anew on every call.
// @pyjt(_try_publish_fresh_gradients)
bool try_publish_fresh_gradients(PyObject* groups, PyObject* gradients,
    PyObject* filled, PyObject* canonical_types, PyObject* metadata_protocol,
    PyObject* state_protocol);


// Defer the binary update of an unallocated, unaliased result. The caller
// may opt in for a cast when the update is its own temporary, which can be
// assigned without copying an externally owned RHS. False keeps the store.
// @pyjt(_try_defer_unaliased_inplace)
bool try_defer_unaliased_inplace(PyObject* self, PyObject* value, bool fresh_result = false,
                                 bool fresh_basic_result = false);

// An already allocated, unaliased CUDA destination can be updated by a fresh
// write_back op. Its reader dependencies preserve snapshots without draining
// unrelated pending work; its output retains the original storage.
// @pyjt(_try_ordered_unaliased_inplace)
bool try_ordered_unaliased_inplace(PyObject* self, PyObject* value);

// What the fast paths below call back to decide: `tracing()`, whether a
// step is being captured (`jittor._runtime.step_capture.tracing`). The optional
// concat continuation resumes after provider selection; selector_state keeps
// the Python selection owners so an override leaves the native short path.
// @pyjt(_compat_fast_bind)
void compat_fast_bind(PyObject* tracing, PyObject* concat_fallback=nullptr,
                      PyObject* selector_state=nullptr, PyObject* getitem_selector_state=nullptr);

// @pyjt(_rocm_join_bind)
void rocm_join_bind(PyObject* state);
// @pyjt(_scatter_add_bind)
void scatter_add_bind(PyObject* bindings, PyObject* types, PyObject* setitem_owner);
// @pyjt(_jt_scatter_add_update)
PyObject* jt_scatter_add_update(PyObject* self, PyObject* dim, PyObject* index, PyObject* src);
void gather_fast_bind(PyObject* bindings, PyObject* getitem_owner);
PyObject* jt_gather(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend);
// @pyjt(_gather_fast_bind)
void gather_dispatch_bind(PyObject* bindings, PyObject* getitem_owner);
// @pyjt(_jt_gather)
PyObject* gather_dispatch(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend);
// @pyjt(_clamp_tensor_bind)
void clamp_tensor_bind(PyObject* bindings, PyObject* types);

// `torch.cat(tensors, dim)` for the common case -- two to 64 non-empty Vars
// of one dtype, same rank, on the current device -- calls the selected backend
// provider once, or builds `empty` plus `setitem` when none is registered.
// A declining provider resumes the Python concat after selection. Anything
// outside this contract answers NotImplemented for the Python `cat`.
// @pyjt(_fast_cat)
PyObject* fast_cat(PyObject* tensors, int64 dim);

// Recognize the two complementary storage slices in rotate-half while the
// graph is locked. Return their source or None.
// @pyjt(_rotate_half_source)
PyObject* rotate_half_source(PyObject* negative, PyObject* positive, int64 dim);

// Read the other factor of a pending multiplication by source, including
// the paired transpose form used by strided rotary embedding inputs.
// @pyjt(_neox_rope_cosine)
PyObject* neox_rope_cosine(PyObject* product, PyObject* source);

// Unified C++ NeoX RoPE provenance validate-and-tag bindings shared across
// CUDA, ROCm, ACL, and Python compatibility/native paths.
// @pyjt(_try_tag_rotate_half)
PyObject* try_tag_rotate_half_py(PyObject* result, PyObject* negative, PyObject* positive, int64 dim);

// @pyjt(_try_tag_rope_sin_mul)
PyObject* try_tag_rope_sin_mul_py(PyObject* left, PyObject* right, PyObject* result,
                                  PyObject* concat_ok_cb=nullptr);

// @pyjt(_try_neox_rope_operands)
PyObject* try_neox_rope_operands_py(PyObject* cos_term, PyObject* sin_term,
                                    PyObject* concat_ok_cb=nullptr);

// Validate a fused NeoX rotation from live graph metadata. With a source
// function, build the CodeOp in the same graph entry. A support query omits
// that function and never creates new graph nodes.
// @pyjt(_neox_rope)
PyObject* neox_rope(PyObject* x, PyObject* cos, PyObject* sin, PyObject* source_fn=nullptr);

// @pyjt(_bind_eager_neox_rope)
void bind_eager_neox_rope(PyObject* provider, PyObject* supports, PyObject* source);

// CUDA inference providers sometimes have a single same-shaped input and
// no saved tensors. Build that CodeOp without the general Python overload.
// @pyjt(_cuda_inference_unary_code)
VarHolder* cuda_inference_unary_code(VarHolder* input, PyObject* source, PyObject* header,
                                    bool plain_row_softmax=false, PyObject* scaled_source=nullptr);

// @pyjt(_cuda_inference_gelu)
PyObject* cuda_inference_gelu(PyObject* input, bool tanh);

PyObject* cuda_inference_layer_norm(PyObject* like, Var* input, Var* weight, Var* bias,
                                    int64 width, double eps);
VarPtr cuda_inference_row_linear(Var* input, Var* weight);
VarPtr cuda_inference_row_linear_bias(Var* input, Var* weight, Var* bias);

// Built-in inference providers can share interned source across calls with
// different inputs or extents without copying the Python source strings.
// @pyjt(_cuda_inference_code)
VarHolder* cuda_inference_code(NanoVector shape, NanoString dtype,
                              vector<VarHolder*>&& inputs, PyObject* source, PyObject* header);

// Build a dense unmasked inference attention operator when its provider
// supports the operand geometry.
// @pyjt(_cuda_dense_attention_code)
PyObject* cuda_dense_attention_code(PyObject* query, PyObject* key, PyObject* value,
                                    PyObject* scale, bool grouped, PyObject* prepare);

// @pyjt(_bind_masked_row_softmax)
void bind_masked_row_softmax(const string& header, const string& source, const string& project);

// Combine a pending masked row softmax with a compatible value product.
VarPtr try_masked_attention_value(Var* probabilities, Var* value);

// `tensor[index]` for a basic index -- ints, slices, None and Ellipsis,
// alone or in a tuple -- on a frontend tensor that carries no CPU residency
// hint and no `.data` ownership record. A registered provider is tried once
// for no-grad, static positive-step indexing, then a decline continues with
// native getitem. New views record `self`; an existing provider view retains
// its recorded owner. Unsupported spellings use the Python path.
// @pyjt(_fast_getitem)
PyObject* fast_getitem(PyObject* self, PyObject* index);

// Build regular slices in one graph entry. None leaves specialized and
// empty splits with the Python slicing dispatcher.
// @pyjt(_fast_split_slices)
PyObject* fast_split_slices(PyObject* self, PyObject* sizes, int64 dim, int gopt_disable);

// The native operators the binary fast path calls: `natives` holds the
// jittor Var's own `__add__`, `__radd__`, `__sub__`, `__rsub__`, `__mul__`,
// `__rmul__`, `__truediv__` and `__rtruediv__` as captured before the frontend
// replaced them (slot wrappers; anything else leaves that operator on the
// Python path), and `mark_cpu_like` is the frontend's `_mark_cpu_like`.
// `widen_scalar_division`: take a floating tensor over a Python float here,
// widened as `_true_division` does (everywhere but ACL).
// @pyjt(_compat_fast_bind_binary)
void compat_fast_bind_binary(PyObject* natives, PyObject* mark_cpu_like,
                             bool widen_scalar_division=false);

// Install native entry points for the plain eager CUDA case and retain the
// frontend implementations for promotion, overrides and autograd.
// @pyjt(_compat_eager_arithmetic)
PyObject* compat_eager_arithmetic(PyObject* tensor_type, PyObject* operators,
                                  PyObject* autocast_order, PyObject* cat);

// `tensor <op> other` for the common case of `method_api._promoting_binary`
// and `_true_division`: a Var of the same dtype (not unsigned; floating for a
// division), or a Python float against a floating tensor or a Python int
// against a floating or signed-integer one, which keep the tensor's dtype.
// `code` indexes the operators above. None for anything else, and the Python
// operator takes the call.
// @pyjt(_fast_binary)
PyObject* fast_binary(PyObject* self, PyObject* other, int code);

// @pyjt(_cuda_half_scalar_product)
PyObject* cuda_half_scalar_product(PyObject* self, PyObject* scalar);

// @pyjt(_autocast_tensor_binary)
PyObject* autocast_tensor_binary(PyObject* self, PyObject* other, int code);

// `nn.gelu(x)` (exact) as its Python body builds it, operator for operator:
// `0.5 * x * (1.0 + erf(x * 0.7071067811865476))`, x widened to float32 for a
// half type and the result cast back, each product and sum taken as
// `_fast_binary` takes it. None when the binary operators are not bound, x is
// not floating, a kernel is registered for "nn.gelu", or any step declines.
// @pyjt(_fast_gelu)
PyObject* fast_gelu(PyObject* x);

// Build the CUDA half-precision SiLU fallback in one binding while keeping
// its FP32 intermediate nodes available to the elementwise fuser.
// @pyjt(_fast_silu)
PyObject* fast_silu(PyObject* x);

// Match a specified pending CodeOp before forwarding its inputs to a fusion.
// @pyjt(_pending_cuda_code_is)
bool pending_cuda_code_is(VarHolder* value, const string& source, const string& header);

// @pyjt(_pending_cuda_code_data_eq)
bool pending_cuda_code_data_eq(VarHolder* value, const string& key, int64 expected);

// Native HIP device properties query using named hipDeviceProp_t fields and
// hipDeviceAttribute_t enums (returns None on non-ROCm builds).
// @pyjt(_rocm_device_properties)
PyObject* rocm_device_properties(int device);

// Read the host-known numeric value of a pending 1-element ArrayOp (optionally
// wrapped by clone/broadcast_to/cast) without syncing or recording a host read.
// Returns None if the value is not a known host literal.
// @pyjt(_pending_host_scalar)
PyObject* pending_host_scalar(VarHolder* value);

// `tensor.view(*shape)` / `reshape(*shape)` of a dense tensor, shape given as
// ints or one tuple or list of them: the reshape op, recorded as a storage
// view of `self`, as `jittor.view` does. None for anything else.
// @pyjt(_fast_view)
PyObject* fast_view(PyObject* self, PyObject* shape);

// Materialize a CPU/CUDA storage view under its frontend owner's type and
// its own explicit placement. None for legacy placement or other backends.
// @pyjt(_fast_contiguous)
PyObject* fast_contiguous(PyObject* self, PyObject* tensor_type);

// Torch's two-axis transpose as a physical storage view, retaining the
// immediate input's autograd history. Exact integer axes only; other spellings
// and invalid axes return None for the Python API's validation.
// @pyjt(_fast_storage_transpose)
PyObject* fast_storage_transpose(PyObject* self, PyObject* dims);

// @pyjt(_diagonal_view)
PyObject* diagonal_view(VarHolder* input, int64 offset, int64 dim1, int64 dim2);

// @pyjt(_fast_storage_permute)
PyObject* fast_storage_permute(PyObject* self, PyObject* axes);

// `tensor.unsqueeze(dim)` of a dense tensor, as the reshape above.
// @pyjt(_fast_unsqueeze)
PyObject* fast_unsqueeze(PyObject* self, int64 dim);

// `tensor.transpose(dim0, dim1)`, as `jittor.transpose` builds it: composed
// with the transpose this tensor is a view of, or is computed by, and
// recorded as a transpose view. None when a transpose kernel is registered.
// @pyjt(_fast_transpose)
PyObject* fast_transpose(PyObject* self, int64 dim0, int64 dim1);

// `tensor.permute(axes)` / `transpose(*axes)` for a permutation of exact,
// in-range, distinct non-negative ints, built as `_fast_transpose` builds it.
// None for anything else, and `jittor.transpose` reports it.
// @pyjt(_fast_permute)
PyObject* fast_permute(PyObject* self, PyObject* axes);

// `jittor.Var.clamp(min_v, max_v)` for a plain Var of a float or integer
// dtype between Python int/float bounds (either may be None, not both): the
// graph `_clamp_cpu` builds, op for op -- each bound converted the way the
// generated bindings convert a Python number, the integer path's maximum and
// minimum, the general path's select and NaN keep -- built in one call
// instead of sixteen. NotImplemented for anything else, and for an empty or
// dynamically shaped Var, which `_clamp_cpu` answers itself.
// @pyjt(_fast_clamp)
PyObject* fast_clamp(PyObject* self, PyObject* min_v, PyObject* max_v);

// `jittor.any(x, dims, keepdims)` (`all` when `is_and`) of a bool Var on CPU
// or CUDA: the logical reduction with a bool result, where `any_`/`all_`
// reduce a bool input into int32 and the caller then casts that back -- a
// second kernel for every truth test. NotImplemented for any other dtype or
// backend, for `dims` other than an int or a sequence of in-range ints,
// and `any_(...).bool()` takes the call.
// @pyjt(_logical_reduce)
PyObject* logical_reduce(PyObject* self, PyObject* dims, bool keepdims, bool is_and);

// `_fast_getitem` and `_fast_cat` as jittor's own `getitem` and `concat`
// reach them: each Var operand is first read the way a generated binding
// reads it (`VarHolder::grad_input`, which brings an aliased view up to date
// with its source's in-place writes while gradients are recorded), so the
// native path sees what the Python path it stands in for would have built on.
//
// `gather`: also answer the index forms holding index Vars -- a lone bool
// mask, a lone index Var, a tuple with index Vars in it -- as jittor's
// `_fast_getitem` answers them. The caller passes whether that path applies,
// i.e. whether `Var.getitem` is still jittor's own.
// @pyjt(_jt_basic_getitem)
PyObject* jt_basic_getitem(PyObject* self, PyObject* index, bool gather=false);
// @pyjt(_jt_concat)
PyObject* jt_concat(PyObject* tensors, int64 dim);

// `x[index] = value` as jittor's `setitem` and `var_setitem` together build
// it, for a plain Var `x` (not complex64, not on ACL) and a Var or exact
// Python int, float or bool `value`: an index of ints, slices, None,
// Ellipsis and index Vars, or a lone bool mask -- the `ternary` a mask of
// `x`'s own shape becomes under a scalar or one-element value, its `where()`
// coordinates otherwise. Returns `x`, assigned. NotImplemented for anything
// else, and the Python path takes the call. The caller has checked that no
// setitem kernel is registered and that `Var.setitem` is still jittor's own.
// @pyjt(_jt_setitem)
PyObject* jt_setitem(PyObject* self, PyObject* index, PyObject* value);

// Direct eager precompiled CUDA float32 fast paths for already-materialized
// contiguous CUDA tensors under no_grad / stop_grad outside graph capture.
// Each returns None whenever any guard declines so the caller falls through
// to the standard lazy/autograd/multi-dtype implementation.
// @pyjt(_cuda_eager_unary)
PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0=0.0, double p1=0.0, int flags=0);
// @pyjt(_cuda_eager_binary)
PyObject* cuda_eager_binary(PyObject* x, PyObject* y, int op_id);
// @pyjt(_cuda_eager_bitwise)
PyObject* cuda_eager_bitwise(PyObject* x, PyObject* y, int op_id);
// @pyjt(_cuda_eager_predicate)
PyObject* cuda_eager_predicate(PyObject* x, int op_id);
// @pyjt(_cuda_eager_bool_reduce)
PyObject* cuda_eager_bool_reduce(PyObject* x, bool is_all);
// @pyjt(_cuda_eager_compare)
PyObject* cuda_eager_compare(PyObject* x, PyObject* y, int op_id);
// @pyjt(_cuda_eager_var_std_fast)
PyObject* cuda_eager_var_std_fast(PyObject* x, PyObject* dim_obj, double correction, bool keepdim, bool take_sqrt);
// @pyjt(_cuda_eager_sum_lastdim)
PyObject* cuda_eager_sum_lastdim(PyObject* x, int64 dim, bool keepdim);
// @pyjt(_cuda_eager_prod)
PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim);
// @pyjt(_cuda_eager_layer_norm)
PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps);
// @pyjt(_cuda_eager_silu)
PyObject* cuda_eager_silu(PyObject* x);
// @pyjt(_cuda_eager_histc)
PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val);
// @pyjt(_cuda_eager_where)
PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b);
// @pyjt(_cuda_eager_stack)
PyObject* cuda_eager_stack(PyObject* tensors, int dim);
// @pyjt(_cuda_eager_rms_norm)
PyObject* cuda_eager_rms_norm(PyObject* x, PyObject* weight, double eps, bool round_before_weight);
// @pyjt(_cuda_eager_arange_i64)
PyObject* cuda_eager_arange_i64(int64 start, int64 length, int64 step,
    PyObject* tensor_type, int dev_id);
// @pyjt(_cuda_fast_empty)
PyObject* cuda_fast_empty(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id);
// @pyjt(_cuda_fast_zeros)
PyObject* cuda_fast_zeros(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id);
// @pyjt(_make_fast_empty)
PyObject* make_fast_empty(PyObject* fallback, PyObject* tensor_type,
    PyObject* factories_dict, PyObject* orig_fresh_empty,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype = nullptr);
// @pyjt(_make_fast_zeros)
PyObject* make_fast_zeros(PyObject* fallback, PyObject* tensor_type,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype = nullptr);
// @pyjt(_make_fast_zeros_like)
PyObject* make_fast_zeros_like(PyObject* fallback, PyObject* tensor_type,
    PyObject* namespace_dict, PyObject* default_impl, PyObject* ctx_state);
// @pyjt(_cuda_fast_copy)
bool cuda_fast_copy(PyObject* dst_obj, PyObject* src_obj, bool non_blocking = false);
// @pyjt(_total_node_id)
int64 total_node_id();
// @pyjt(_empty_pinned_host)
PyObject* empty_pinned_host(NanoVector shape, NanoString dtype, PyObject* tensor_type);
// @pyjt(_pin_host_tensor)
PyObject* pin_host_tensor(PyObject* src_obj, PyObject* tensor_type);
// @pyjt(_is_pinned_host_var)
bool is_pinned_host_var(PyObject* var_obj);
// @pyjt(_cuda_fast_inplace_add)
bool cuda_fast_inplace_add(PyObject* dst_obj, PyObject* src_obj, double alpha = 1.0);
// @pyjt(_cuda_fast_inplace_mul_scalar)
bool cuda_fast_inplace_mul_scalar(PyObject* dst_obj, PyObject* scale_obj);
// @pyjt(_cuda_fast_inplace_div_scalar)
bool cuda_fast_inplace_div_scalar(PyObject* dst_obj, PyObject* divisor_obj);
// @pyjt(_cuda_fast_narrow)
PyObject* cuda_fast_narrow(PyObject* self_obj, int64 dim, int64 start, int64 length);
// @pyjt(_nvtx_range_push_fast)
int64 nvtx_range_push_fast(PyObject* msg_obj);
// @pyjt(_nvtx_range_pop_fast)
int64 nvtx_range_pop_fast();
// @pyjt(_fast_sdpa_decode)
PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
    double dropout_p, bool is_causal, PyObject* scale_obj, bool enable_gqa,
    PyObject* default_impl);

// Check whether a pending no-grad tensor can be replaced in-place by an
// equivalent multi-output kernel output without affecting any external readers,
// views, or storage aliases. An optional unmaterialized consumer tensor whose
// producer op is the sole pending reader of `x` may be ignored.
// @pyjt(_can_replace_pending_var)
bool can_replace_pending_var(PyObject* x, PyObject* ignore_consumer=nullptr);

// Atomically re-verify `can_replace_pending_var` and swap `target` with
// `replacement`, preserving storage version metadata.
// @pyjt(_replace_pending_var)
bool replace_pending_var(PyObject* target, PyObject* replacement, PyObject* ignore_consumer=nullptr);

// Training-mode counterparts of _can_replace_pending_var / _replace_pending_var
// for fusing a sole-handle pending residual add `x = a + b` into a following
// differentiable multi-output kernel `(y, s) = fused_add_norm(a, b, ...)`.
// @pyjt(_can_replace_pending_var_training)
bool can_replace_pending_var_training(PyObject* x);

// @pyjt(_replace_pending_var_training)
bool replace_pending_var_training(PyObject* target, PyObject* replacement);

// @pyjt(_cuda_eager_index_add_inplace)
PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
    PyObject* src_obj, double alpha);
// Direct eager precompiled CUDA in-place scatter/scatter_add fast paths.
// @pyjt(_cuda_eager_scatter_inplace)
PyObject* cuda_eager_scatter_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
    PyObject* src_obj, bool is_add);
// Backend-owned HIP launch table; the core never links HIP device code.
// @pyjt(_bind_rocm_eager_launchers)
void bind_rocm_eager_launchers(PyObject* capsule);
// @pyjt(_rocm_eager_gelu)
PyObject* rocm_eager_gelu(PyObject* input, bool tanh);
// @pyjt(_rocm_eager_softmax)
PyObject* rocm_eager_softmax(PyObject* input, int64 dim, bool zero_neg_inf);
// @pyjt(_rocm_eager_layer_norm)
PyObject* rocm_eager_layer_norm(PyObject* input, NanoVector normalized, PyObject* weight,
                                PyObject* bias, double eps);
// @pyjt(_rocm_eager_gather)
PyObject* rocm_eager_gather(PyObject* x, int64 dim, PyObject* index);
// @pyjt(_rocm_eager_scatter_inplace)
PyObject* rocm_eager_scatter_inplace(PyObject* x, int64 dim, PyObject* index, PyObject* src, bool add);

// Direct eager ACL operator fast paths (no_grad / stop-grad contiguous vars).
// @pyjt(_acl_eager_matmul)
PyObject* acl_eager_matmul_py(PyObject* a_obj, PyObject* b_obj,
    bool trans_a, bool trans_b, bool allow_hf32);
// Internal C++ entry point called from py_matmul.cc fast_matmul_dispatch on ACL.
PyObject* acl_eager_matmul_fast(PyObject* a_obj, PyObject* b_obj,
    bool is_bmm, PyObject* tensor_type);
// Internal C++ entry point called from gather_dispatch on ACL.
PyObject* acl_eager_gather_py(PyObject* x_obj, int64 dim, PyObject* idx_obj);
// @pyjt(_acl_eager_topk)
PyObject* acl_eager_topk_py(PyObject* x_obj, int64 k, int64 dim, bool largest, bool sorted);
// @pyjt(_acl_eager_sort)
PyObject* acl_eager_sort_py(PyObject* x_obj, int64 dim, bool descending, bool stable);
// @pyjt(_acl_eager_group_norm)
PyObject* acl_eager_group_norm_py(PyObject* x_obj, int64 num_groups,
                                  PyObject* weight_obj, PyObject* bias_obj, double eps);
// @pyjt(_acl_eager_arg_reduce)
PyObject* acl_eager_arg_reduce_py(PyObject* x_obj, int64 dim, bool keepdim, bool is_min);
// @pyjt(_acl_eager_sdpa)
PyObject* acl_eager_sdpa_py(PyObject* q_obj, PyObject* k_obj, PyObject* v_obj,
                            double scale, bool is_causal);
// @pyjt(_acl_eager_conv_transpose2d)
PyObject* acl_eager_conv_transpose2d_py(
    PyObject* x_obj, PyObject* w_obj, PyObject* bias_obj,
    int64 sh, int64 sw, int64 ph, int64 pw, int64 oph, int64 opw,
    int64 dh, int64 dw, int64 groups, bool allow_hf32);
PyObject* acl_eager_linear_dispatch(PyObject* x_obj, PyObject* w_obj,
                                    PyObject* bias_obj, bool allow_hf32);
bool acl_eager_autocast_clear();
bool acl_dispatch_owners_unchanged();
bool acl_matmul_runner_unchanged();
// Direct eager precompiled CUDA multi-tensor in-place AdamW step.
// Returns true if the entire active batch was executed in-place on CUDA.
// @pyjt(_try_cuda_eager_fused_adamw)
bool try_cuda_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
    double beta2, double weight_decay, double eps, bool torch_foreach=false, bool scalar_recip=false);
// Direct eager in-place ACL multi-tensor AdamW step via aclnnApplyAdamWV2.
// @pyjt(_try_acl_eager_fused_adamw)
bool try_acl_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
    double beta2, double weight_decay, double eps);
// Read-only count of retained ACL AdamW graph-capture descriptor allocations.
// @pyjt(_acl_adamw_graph_desc_count)
int64 acl_adamw_graph_desc_count_py();
// Successful launches: AscendC BatchNorm inference, convolution backward without dx.
// @pyjt(_acl_conv_bn_launch_counts)
vector<int64> acl_conv_bn_launch_counts_py();
// Successful fast BatchNorm backward and 2x bilinear launches.
// @pyjt(_acl_training_resize_launch_counts)
vector<int64> acl_training_resize_launch_counts_py();
// Read-only ACL workspace byte/count telemetry:
// [eager_bytes, capture_bytes, retired_bytes, retired_count].
// @pyjt(_acl_workspace_stats)
vector<int64> acl_workspace_stats_py();
// Direct eager precompiled CUDA multi-tensor clip_grad_norm_.
// Returns (total_norm_scalar, out_dtype_kind) on success, or None to fall back.
// @pyjt(_try_cuda_eager_clip_grad_norm)
PyObject* try_cuda_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
    double eps, PyObject* result_type, double order=2.0);
// Direct eager ACL multi-tensor L2 clip_grad_norm_ via aclnnForeachNorm + aclnnForeachMulScalar.
// Returns (total_norm_scalar, out_dtype_kind) on success, or None to fall back.
// @pyjt(_try_acl_eager_clip_grad_norm)
PyObject* try_acl_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
    double eps, PyObject* result_type);
// Inspect a lazy 2-D logits Var for an unmaterialized Linear -> [Cast] -> Reshape
// producer chain so ACL large-vocab cross-entropy can fuse & chunk without
// ever allocating the full [N, V] logits/logProb/dlogits tensors.
// @pyjt(_try_extract_acl_linear_ce_inputs)
PyObject* try_extract_acl_linear_ce_inputs(PyObject* logits_obj);
// Direct eager CUDA contiguous tensor clone via stream-ordered D2D memcpy.
// @pyjt(_cuda_eager_clone)
PyObject* cuda_eager_clone(PyObject* x_obj, PyObject* result_type);
// @pyjt(_module_attr_pairs)
PyObject* module_attr_pairs(PyObject* attrs, PyObject* cls);

// @pyjt(_module_training_matches)
bool module_training_matches(PyObject* root, PyObject* mode, PyObject* module_cls,
    PyObject* methods, PyObject* setters, PyObject* seq_dfs);

// Fast C++ DFS collection of deduplicated Module parameter Vars matching
// Module._iter_param_vars() semantics. Returns a list of parameter Vars (or
// (params, unregistered) when leaf_reg is provided and has missing entries),
// or None when any visited module uses custom dfs/_var_roles/_var_attrs.
// @pyjt(_try_collect_module_params)
PyObject* try_collect_module_params(PyObject* root, bool recurse,
    PyObject* module_cls, PyObject* module_dfs, PyObject* seq_dfs,
    PyObject* default_roles, PyObject* default_attrs, PyObject* leaf_reg, PyObject* dict_attrs);
// @pyjt(_cuda_upload_packed_slices_i64)
PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
    PyObject* tensor_type, int dev_id);

// Validate a ModuleRegions `_ModuleState` snapshot (module tree attributes,
// list/dict containers, and parameter var pointers / requires_grad flags)
// without per-submodule Python tuple allocations.
// @pyjt(_module_state_valid)
bool module_state_valid(PyObject* members, PyObject* list_containers,
    PyObject* dict_containers, PyObject* parameters, PyObject* pointers,
    PyObject* grads);

// Build the contiguous tensor signature tuple for ModuleRegions `_Arguments`
// in one C++ pass; returns None if any tensor is non-contiguous.
// @pyjt(_region_tensor_specs)
PyObject* region_tensor_specs(PyObject* tensors);

// Install METH_FASTCALL C++ descriptors directly on `tensor_type` for hot
// shape/view methods (view, reshape, transpose, permute, unsqueeze, squeeze,
// contiguous), keeping original Python methods as fallbacks for subclasses,
// wrapper metadata, kwargs, or exotic inputs.
// @pyjt(_install_fast_tensor_views)
void install_fast_tensor_views(PyObject* tensor_type, PyObject* param_type,
                               PyObject* jt_dict, PyObject* native_contiguous);

// C++ METH_FASTCALL dispatchers for hot top-level Torch compat operations.
// Each validates exact frontend types, thread-local autocast, and AMP state,
// delegating any non-standard call to `fallback`.
// @pyjt(_make_fast_add)
PyObject* make_fast_add(PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order);
// @pyjt(_make_fast_clamp)
PyObject* make_fast_clamp(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order);
// @pyjt(_make_fast_where)
PyObject* make_fast_where(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order);
// @pyjt(_make_fast_stack)
PyObject* make_fast_stack(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order);
// @pyjt(_make_fast_unbind)
PyObject* make_fast_unbind(PyObject* fallback, PyObject* tensor_type, PyObject* split);
// @pyjt(_make_fast_chunk)
PyObject* make_fast_chunk(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type);
// @pyjt(_make_fast_split)
PyObject* make_fast_split(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type);
// @pyjt(_make_fast_is_tensor)
PyObject* make_fast_is_tensor(PyObject* owner);
// @pyjt(_make_fast_grad_mode)
PyObject* make_fast_grad_mode(PyObject* decorate, int mode);
// @pyjt(_torch_grad_enabled)
bool torch_grad_enabled();
// @pyjt(_set_current_grad_create_graph)
bool set_current_grad_create_graph(bool enabled);
// @pyjt(_set_inference_grad_enabled)
void set_inference_grad_enabled(bool enabled);
// @pyjt(_is_inference_mode_enabled)
bool is_inference_mode_enabled();
// @pyjt(_set_inference_mode_enabled)
bool set_inference_mode_enabled(bool enabled);

// Install METH_FASTCALL `__call__` on `NativeOperation` for hot native-backed
// torch.* ops (matmul, bmm, mul, sub, chunk, split, shape views, unary/binary).
// @pyjt(_install_fast_native_ops)
void install_fast_native_ops(PyObject* native_op_cls, PyObject* tensor_type,
                             PyObject* param_type, PyObject* autocast_order,
                             PyObject* cublas_matmul_provider,
                             PyObject* cublas_bmm_provider,
                             PyObject* native_torch_ops = Py_None);

// Direct METH_FASTCALL wrappers for Tensor.__matmul__, F.linear, and hot
// torch.nn.functional operators.
// @pyjt(_make_fast_tensor_matmul)
PyObject* make_fast_tensor_matmul(PyObject* fallback, PyObject* tensor_type,
                                  PyObject* param_type, PyObject* autocast_order,
                                  PyObject* cublas_matmul_provider,
                                  PyObject* cublas_bmm_provider);
// @pyjt(_make_fast_linear)
PyObject* make_fast_linear(PyObject* fallback, PyObject* tensor_type,
                           PyObject* param_type, PyObject* autocast_order,
                           PyObject* cublas_matmul_provider,
                           PyObject* lt_linear_header,
                           PyObject* lt_linear_source);
// @pyjt(_make_fast_functional_dispatch)
PyObject* make_fast_functional_dispatch(PyObject* name, PyObject* fallback,
                                        PyObject* tensor_type, PyObject* param_type,
                                        PyObject* autocast_order,
                                        PyObject* extra=nullptr);

} // namespace jittor
