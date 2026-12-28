"""One operator for a whole parameter list's AdamW update on CUDA.

The per-parameter update is about ten graph nodes: decay, two moment updates,
two bias corrections, a square root, a division, the step, and the casts
between them. A diffusers UNet has 450 parameter tensors, so an AdamW step
built 4500 nodes in Python and sent them through the executor every
iteration -- more host time than the whole forward pass. PyTorch's default
AdamW on CUDA is a ``foreach`` kernel: a handful of launches for the list.

This hands the list to ``fused_adamw`` (src/ops/composite/fused_adamw_op.cc),
whose CUDA kernel updates every tensor of a launch from one argument table.
The arithmetic is the one ``optimizer_api._adam_step`` uses per parameter.
"""

from contextlib import nullcontext
from functools import lru_cache

import jittor as jt
from jittor._core.var import device_scope_like
from jittor._runtime.backend_libraries import get_library
from jittor._runtime.dispatch import register_kernel
from jittor.optim.base import _effective_device

_DTYPES = frozenset(("float32", "float16", "bfloat16"))
# Chunk sizes for the graph FusedAdamwOp path (src/ops/composite/fused_adamw_op.cc),
# which launches up to 256 tensors per kernel on CUDA 12.1+ (64 on older CUDA
# toolkits, and 64 in the precompiled eager fast path `kAdamwMaxTensors`).
# When DDP bucket overlap `order` is active, keep 64-tensor chunks so earlier
# buckets launch promptly; otherwise batch up to 256 entries per single launch.
_MAX_FUSED_ENTRIES = 64
_MAX_SINGLE_LAUNCH_ENTRIES = 256
_NATIVE_DTYPE_GETTER = None
_ALLOWED_NATIVE_DTYPES = None
_STORAGE_IS_CONTIGUOUS = lambda value: value._storage_is_contiguous()


def _dense(t):
    return t if t._storage_is_contiguous() else t.contiguous()


_SCALAR_MOMENTS = """
    #include "ops/composite/adamw_lerp.h"

    __global__ static void adamw_moments(
            const float* g, const float* m, const float* v, float* mean,
            float* variance, int64_t n, float w, float beta2, float a2) {
        const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float grad = g[i];
        if (mean) mean[i] = jittor::adamw_lerp(m[i], grad, w);
        if (variance) variance[i] = fmaf(a2, __fmul_rn(grad, grad), __fmul_rn(beta2, v[i]));
    }
"""


@lru_cache(maxsize=3)
def _moment_kernel(args):
    return jt.compile_code(
        backend="cuda", scalar_names=("weight", "beta2", "a2"),
        cuda_header=_SCALAR_MOMENTS, cuda_src=f"""
            const int64_t n = out0->num;
            if (n) adamw_moments<<<(n + 255) / 256, 256>>>(
                in0_p, {args}, n, weight, beta2, a2);
        """)


def scalar_moments(grad, momentum, variance, beta1, beta2):
    """Combine independent FP32 moments. Omit one input for ordered writes."""
    if momentum is None:
        inputs, args = [grad, variance], "nullptr, in1_p, nullptr, out0_p"
    elif variance is None:
        inputs, args = [grad, momentum], "in1_p, nullptr, out0_p, nullptr"
    else:
        inputs, args = [grad, momentum, variance], "in1_p, in2_p, out0_p, out1_p"
    count = len(inputs) - 1
    with device_scope_like(grad):
        return _moment_kernel(args)(
            [grad.shape] * count, ["float32"] * count, [_dense(t) for t in inputs],
            scalars=(1 - beta1, beta2, 1 - beta2))


@lru_cache(maxsize=1)
def _addcdiv_kernel():
    return jt.compile_code(
        backend="cuda", scalar_names=("inv_correction", "eps", "scale"),
        cuda_src="""
            __global__ static void adamw_addcdiv(
                    const float* p, const float* m, const float* v, float* out,
                    int64_t n, float inv_correction, float eps, float scale) {
                const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                if (i >= n) return;
                const float denom = __fmul_rn(__fsqrt_rn(v[i]), inv_correction) + eps;
                out[i] = fmaf(scale, __fdiv_rn(m[i], denom), p[i]);
            }
            const int64_t n = out0->num;
            if (n) adamw_addcdiv<<<(n + 255) / 256, 256>>>(
                in0_p, in1_p, in2_p, out0_p, n, inv_correction, eps, scale);
        """)


def scalar_addcdiv(param, momentum, variance, inv_correction, eps, scale):
    """Round the reciprocal on the host and the quotient before addcdiv_."""
    with device_scope_like(param):
        return _addcdiv_kernel()(
            param.shape, "float32", [_dense(t) for t in (param, momentum, variance)],
            scalars=(inv_correction, eps, scale))


def _bind_native_dtypes():
    global _NATIVE_DTYPE_GETTER, _ALLOWED_NATIVE_DTYPES, _STORAGE_IS_CONTIGUOUS
    cls = jt.core.Var
    getter = getattr(cls, "_frontend_native_dtype", None) or cls.__dict__["dtype"]
    _NATIVE_DTYPE_GETTER = getter.__get__
    _STORAGE_IS_CONTIGUOUS = cls._storage_is_contiguous
    _ALLOWED_NATIVE_DTYPES = (
        jt.core.NanoString("float32"),
        jt.core.NanoString("float16"),
        jt.core.NanoString("bfloat16"),
    )


def _supports(entries, *args, **kwargs):
    """Dense tensors of one supported dtype per entry: the kernel writes raw pointers."""
    if not entries:
        return False
    get_dtype = _NATIVE_DTYPE_GETTER
    if get_dtype is None:
        _bind_native_dtypes()
        get_dtype = _NATIVE_DTYPE_GETTER
    f32, f16, bf16 = _ALLOWED_NATIVE_DTYPES
    is_contig = _STORAGE_IS_CONTIGUOUS
    for parameter, moment, variance, gradient, _ in entries:
        dtype = get_dtype(parameter)
        if dtype != f32 and dtype != f16 and dtype != bf16:
            return False
        if (not is_contig(parameter)
                or get_dtype(moment) != dtype or not is_contig(moment)
                or get_dtype(variance) != dtype or not is_contig(variance)
                or get_dtype(gradient) != dtype):
            return False
    return True


def _cuda_fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps, *, torch_foreach=False, scalar_recip=False):
    """(new parameter, new moment, new variance) per entry, in entry order.

    An entry is (parameter, moment, variance, gradient, steps taken so far);
    this is the update for step ``steps + 1``, as the per-parameter path
    computes it. Entries are grouped by step and dtype, one operator each.

    ``lr`` may instead be a two-element Var ``[step, lr]``, which the
    kernel reads on the device and which then stands for every entry's step:
    what a captured step passes, so that a replay advances the count and
    follows the learning rate without the optimizer running.
    A seven-element header also carries found-inf, both betas, weight decay
    and epsilon, allowing schedulers to change them without recapture.
    """
    hyper = lr if isinstance(lr, jt.Var) else None
    results = [None] * len(entries)
    get_dtype = _NATIVE_DTYPE_GETTER
    if get_dtype is None:
        _bind_native_dtypes()
        get_dtype = _NATIVE_DTYPE_GETTER
    f32, f16, bf16 = _ALLOWED_NATIVE_DTYPES
    groups = {}
    for index, entry in enumerate(entries):
        dt = get_dtype(entry[0])
        dt_key = 0 if dt == f32 else (1 if dt == f16 else (2 if dt == bf16 else str(dt)))
        dev_key = _effective_device(entry[0])
        key = (dev_key, 0 if hyper is not None else int(entry[4]), dt_key)
        bucket = groups.get(key)
        if bucket is None:
            groups[key] = [index]
        else:
            bucket.append(index)
    order = ()
    if hyper is None and len(entries) > _MAX_FUSED_ENTRIES and len({k[0] for k in groups}) == 1:
        ready_order = getattr(get_library("nccl"), "nccl_gradient_ready_order", None)
        if ready_order is not None:
            order = ready_order([entry[3] for entry in entries],
                                [value for entry in entries for value in entry[:3]])

    bytes_after = {}
    if order:
        sizes = [entry[3].nbytes for entry in entries]
        bucket_bytes = {}
        for ready, size in zip(order, sizes):
            bucket_bytes[ready] = bucket_bytes.get(ready, 0) + size
        remaining = 0
        for ready in sorted(bucket_bytes, reverse=True):
            bytes_after[ready] = remaining
            remaining += bucket_bytes[ready]

    for (dev_key, steps, _), indices in groups.items():
        if order:
            indices.sort(key=order.__getitem__)
        # Launch a ready update before the executor queues a wait for a later
        # gradient bucket. Graph edges still order every read and write.
        with device_scope_like(entries[indices[0]][0]), (
                jt.flag_scope(node_order=1) if order else nullcontext()):
            if hyper is not None:
                if dev_key >= 0 and int(getattr(hyper, "device_id", -1)) != dev_key:
                    step = hyper.to_device(dev_key)
                else:
                    step = hyper
                lr_val = 0.0
            else:
                step = jt.array(float(steps + 1), dtype="float64").stop_grad()
                lr_val = float(lr)
            if order:
                overlap_step = jt.array(float(steps + 1), dtype="float64").stop_grad()
                overlap_step.compile_options = {"adamw_collective_overlap": 1}
            batch_limit = _MAX_FUSED_ENTRIES if order else _MAX_SINGLE_LAUNCH_ENTRIES
            for start in range(0, len(indices), batch_limit):
                batch = indices[start:start + batch_limit]
                count = len(batch)
                batch_step = step
                # Leave full bandwidth for updates with little communication
                # left, including the optimizer work after the final bucket.
                if order and bytes_after[order[batch[-1]]] >= sum(sizes[i] for i in batch):
                    batch_step = overlap_step
                out = jt.fused_adamw(
                    [entries[i][0] for i in batch], [entries[i][1] for i in batch],
                    [entries[i][2] for i in batch],
                    [entries[i][3] if entries[i][3]._storage_is_contiguous() else entries[i][3].contiguous()
                     for i in batch],
                    batch_step, float(lr_val), float(beta1), float(beta2), float(weight_decay), float(eps),
                    torch_foreach=torch_foreach, scalar_recip=scalar_recip)
                for position, index in enumerate(batch):
                    results[index] = (out[position], out[count + position], out[2 * count + position])
    return results


#: Takes ``[step, lr]`` as a device Var in place of the learning rate.
_cuda_fused_adamw_updates.accepts_live_step = True
_cuda_fused_adamw_updates.accepts_live_hyperparameters = True
_cuda_fused_adamw_updates.live_hyperparameter_dtype = "float64"
_cuda_fused_adamw_updates._is_builtin_cuda_fused_adamw = True
_cuda_fused_adamw_updates._builtin_cuda_fused_adamw_identity = _cuda_fused_adamw_updates

register_kernel("optim.adamw_fused", "cuda", _cuda_fused_adamw_updates, supports=_supports)


def _advance_step_counters(param_steps, indices, prepared):
    for idx, (_, _, _, _, cur_step) in zip(indices, prepared):
        old = param_steps[idx]
        if (getattr(old, "counter", 1) is None
                and getattr(old, "_capture_epoch", None) is None
                and type(getattr(old, "_value", None)) is int):
            old._value += 1
        else:
            param_steps[idx] = cur_step + 1


_EAGER_CUDA_ADAMW = getattr(jt.core, "_try_cuda_eager_fused_adamw", None)


def _step_counter_var(old):
    """Extract the underlying step counter Var whether stored directly or in _AdamStep."""
    if isinstance(old, jt.Var):
        return old
    cnt = getattr(old, "counter", None)
    # Frontend Tensor wrappers retain the native Var protocol used below.
    return cnt if isinstance(cnt, jt.Var) or hasattr(cnt, "var_ptr") else None


def _tensor_span_key(t, is_contig):
    """Return ``(space, lo, hi)`` for a finished contiguous non-empty Var,
    ``None`` for empty Vars, or ``False`` if unfinished/non-contiguous/unaddressable."""
    if t.numel() <= 0:
        return None
    if not t.is_finished or not is_contig(t):
        return False
    addr = int(t._storage_address)
    if addr <= 0:
        return False
    nbytes = int(t.nbytes)
    space = 0 if t.placement_backend == 0 else (1 + max(0, _effective_device(t)))
    return (space, addr, addr + nbytes)


def _spans_overlap(sorted_spans, span):
    """Return True if ``(space, lo, hi)`` overlaps any entry in sorted disjoint ``sorted_spans``."""
    g_space, g_lo, g_hi = span
    lo, hi = 0, len(sorted_spans)
    while lo < hi:
        mid = (lo + hi) >> 1
        ms, _, me = sorted_spans[mid]
        if ms < g_space or (ms == g_space and me <= g_lo):
            lo = mid + 1
        else:
            hi = mid
    if lo < len(sorted_spans):
        ws, wlo, _ = sorted_spans[lo]
        if ws == g_space and wlo < g_hi:
            return True
    return False


def _has_shared_step_counters(param_steps, indices):
    """Return True if any two active entries share a step wrapper or counter storage."""
    if len(indices) <= 1:
        return False
    is_contig = _STORAGE_IS_CONTIGUOUS
    seen_steps = set()
    seen_vars = set()
    seen_ptrs = set()
    spans = []
    for idx in indices:
        old = param_steps[idx]
        if type(old) is not int:
            oid = id(old)
            if oid in seen_steps:
                return True
            seen_steps.add(oid)
        cnt = _step_counter_var(old)
        if cnt is not None:
            cid = id(cnt)
            vp = cnt.var_ptr
            if cid in seen_vars or vp in seen_ptrs:
                return True
            seen_vars.add(cid)
            seen_ptrs.add(vp)
            span = _tensor_span_key(cnt, is_contig)
            if span is False:
                return True
            if span is not None:
                spans.append(span)
    if len(spans) > 1:
        spans.sort()
        for i in range(1, len(spans)):
            if spans[i - 1][0] == spans[i][0] and spans[i - 1][2] > spans[i][1]:
                return True
    return False


def _has_aliased_adamw_tensors(prepared, param_steps=None, indices=None):
    """Return True if any writable (p, m, v, step_counter) aliases another target or any grad g."""
    is_contig = _STORAGE_IS_CONTIGUOUS
    written_ids = set()
    written_vptrs = set()
    written_spans = []
    for p, m, v, _, _ in prepared:
        for t in (p, m, v):
            tid = id(t)
            vp = t.var_ptr
            if tid in written_ids or vp in written_vptrs:
                return True
            written_ids.add(tid)
            written_vptrs.add(vp)
            span = _tensor_span_key(t, is_contig)
            if span is False:
                return True
            if span is not None:
                written_spans.append(span)
    # Include all writable step counter Vars BEFORE checking gradients so any
    # step-counter <-> grad/param/moment alias reverses-order hazard is rejected.
    has_step_var = False
    if param_steps is not None and indices is not None:
        for idx in indices:
            cnt = _step_counter_var(param_steps[idx])
            if cnt is not None:
                has_step_var = True
                cid = id(cnt)
                vp = cnt.var_ptr
                if cid in written_ids or vp in written_vptrs:
                    return True
                written_ids.add(cid)
                written_vptrs.add(vp)
                span = _tensor_span_key(cnt, is_contig)
                if span is False:
                    return True
                if span is not None:
                    written_spans.append(span)
    if len(written_spans) > 1:
        written_spans.sort()
        for i in range(1, len(written_spans)):
            if (written_spans[i - 1][0] == written_spans[i][0]
                    and written_spans[i - 1][2] > written_spans[i][1]):
                return True
    for _, _, _, g, _ in prepared:
        if id(g) in written_ids or g.var_ptr in written_vptrs:
            return True
        if g.numel() > 0:
            if not g.is_finished:
                # Pending view ops (or any unfinished grad when a step Var is
                # exposed) may alias a writable state/param/step buffer.
                if has_step_var or g._producer_name() in (
                    "reshape", "getitem", "get_item", "clone", "transpose",
                    "broadcast_to", "reindex", "broadcast_var",
                ):
                    return True
                continue
            g_span = _tensor_span_key(g, is_contig)
            if g_span is False:
                return True
            if g_span is not None and written_spans and _spans_overlap(written_spans, g_span):
                return True
    return False


def _try_cuda_adamw_foreach_false(
    pg, grads, param_steps, lr, b0, b1, weight_decay, eps,
    writers_intact_fn, write_scope_fn, batch_update_fn, update_dtype_fn,
    *, group_decoupled=True,
):
    """Run zero-extra-memory CUDA AdamW for ``foreach=False`` (default ``fused=None``).

    Tries the precompiled C++ eager kernel directly when tensors are ready (syncing
    pending inputs first); otherwise runs the in-place graph ``FusedAdamwOp``
    directly without invoking the ``optim.adamw_fused`` hook and commits shared
    updates in one C++ call.
    """
    if (not jt.flags.use_cuda or jt.flags.keep_graph or jt.core.graph_capture_active()
            or jt.core._state_capture_active()):
        return False
    active = []
    indices = []
    for i, (p, g, v, m) in enumerate(zip(
            pg["params"], grads, pg["values"], pg["m"])):
        if not p.requires_grad or not isinstance(g, jt.Var) or g.shape != p.shape:
            continue
        indices.append(i)
        old = param_steps[i]
        counter = _step_counter_var(old)
        if counter is None:
            step = int(old)
        else:
            # Native Var.item() can move the backing allocation to the host.
            value = counter.copy().item() if type(counter) is jt.Var else counter.item()
            if not (0 <= value < 2 ** 63 - 1) or value != int(value):
                return False
            step = int(value)
        active.append((p, m, v, g, step))
    if not active or not writers_intact_fn(active):
        return False
    get_dtype = _NATIVE_DTYPE_GETTER
    if get_dtype is None:
        _bind_native_dtypes()
        get_dtype = _NATIVE_DTYPE_GETTER
    f32, f16, bf16 = _ALLOWED_NATIVE_DTYPES
    is_contig = _STORAGE_IS_CONTIGUOUS
    if _has_shared_step_counters(param_steps, indices):
        return False
    # Inspect step counters before calling eager_adamw:
    # on the common path (int / unobserved _AdamStep / finished CPU scalar), avoid
    # _storage_address queries on GPU tensors; whenever an exposed non-CPU or
    # pending step Var is present, reject any alias/overlap with (p, m, v, orig_g)
    # so PyTorch's increment-step-before-reading-grad order is preserved.
    has_cpu_counters = False
    has_non_cpu_step_var = False
    for idx in indices:
        old = param_steps[idx]
        cnt = _step_counter_var(old)
        if cnt is not None:
            if (not isinstance(old, jt.Var) and cnt.is_finished
                    and cnt.placement_backend == 0 and cnt.numel() == 1
                    and is_contig(cnt) and getattr(old, "_capture_epoch", None) is None):
                has_cpu_counters = True
            else:
                has_non_cpu_step_var = True
    if has_non_cpu_step_var and _has_aliased_adamw_tensors(active, param_steps, indices):
        return False
    unfinished_state = []
    for p, m, v, g, _ in active:
        dt = get_dtype(p)
        if (dt != f32 and dt != f16 and dt != bf16) or get_dtype(m) != dt or get_dtype(v) != dt or get_dtype(g) != dt:
            return False
        if not is_contig(p) or not is_contig(m) or not is_contig(v):
            return False
        # C++ checks original byte ranges after resolving pending inputs.
        # A contiguous copy here would hide overlaps with earlier writers.
        if not is_contig(g):
            return False
        if not p.is_finished:
            unfinished_state.append(p)
        if not m.is_finished:
            unfinished_state.append(m)
        if not v.is_finished:
            unfinished_state.append(v)
    def _bump_post_write_versions(v_before):
        for (p, _, v, _, _), vb in zip(active, v_before):
            if group_decoupled and weight_decay != 0:
                p._bump_inplace_version()
            if group_decoupled and v._autograd_version() == vb + 1:
                if v.__dict__.pop("_adam_variance_relocation", None) != vb:
                    v._bump_inplace_version()

    eager_adamw = _EAGER_CUDA_ADAMW
    if eager_adamw is not None:
        if unfinished_state:
            jt.sync(unfinished_state, False, False)
        v_before = [v._autograd_version() for _, _, v, _, _ in active]
        # When an AdamStep has an exposed finished CPU scalar counter, pass it
        # into C++ so the host scalar is updated in place without fill_() GPU sync.
        if has_cpu_counters:
            eager_entries = []
            updated_direct = []
            for idx, (p, m, v, g, cur_step) in zip(indices, active):
                old = param_steps[idx]
                cnt = _step_counter_var(old)
                if (cnt is not None and not isinstance(old, jt.Var)
                        and cnt.is_finished and cnt.placement_backend == 0
                        and cnt.numel() == 1 and is_contig(cnt)
                        and getattr(old, "_capture_epoch", None) is None):
                    eager_entries.append((p, m, v, g, (cur_step, cnt)))
                    updated_direct.append(True)
                else:
                    eager_entries.append((p, m, v, g, cur_step))
                    updated_direct.append(False)
            with jt.no_grad():
                if eager_adamw(
                    eager_entries, float(lr), float(b0), float(b1),
                    float(weight_decay), float(eps), True, bool(group_decoupled),
                ):
                    _bump_post_write_versions(v_before)
                    for idx, direct, (_, _, _, _, cur_step) in zip(indices, updated_direct, active):
                        old = param_steps[idx]
                        if direct:
                            old._value = cur_step + 1
                        elif (getattr(old, "counter", 1) is None
                                and getattr(old, "_capture_epoch", None) is None
                                and type(getattr(old, "_value", None)) is int):
                            old._value += 1
                        else:
                            param_steps[idx] = cur_step + 1
                    return True
        else:
            with jt.no_grad():
                if eager_adamw(
                    active, float(lr), float(b0), float(b1),
                    float(weight_decay), float(eps), True, bool(group_decoupled),
                ):
                    _bump_post_write_versions(v_before)
                    _advance_step_counters(param_steps, indices, active)
                    return True
    # Graph fallback must reject aliased/overlapping targets or grads so
    # sequential per-parameter semantics are preserved (M-P1-3).
    if _has_aliased_adamw_tensors(active, param_steps, indices):
        return False
    dev0 = _effective_device(active[0][0])
    if dev0 < 0 or jt.core.dispatch_context([active[0][0]])[0] != "cuda":
        return False
    for p, m, v, g, _ in active:
        if (_effective_device(p) != dev0 or _effective_device(m) != dev0
                or _effective_device(v) != dev0 or _effective_device(g) != dev0):
            return False
    updates = _cuda_fused_adamw_updates(
        active, float(lr), b0, b1, weight_decay, eps,
        torch_foreach=True, scalar_recip=bool(group_decoupled))
    v_before = [v._autograd_version() for _, _, v, _, _ in active]
    with write_scope_fn():
        copied = batch_update_fn(active, updates)
        if not copied:
            commit_shared = getattr(jt.core, "_commit_shared_updates", None)
            if commit_shared is not None:
                targets = []
                values = []
                for (p, m, v, _, _), (new_p, new_m, new_v) in zip(active, updates):
                    targets.extend((p, m, v))
                    values.extend((new_p, new_m, new_v))
                with jt.no_grad():
                    copied = bool(commit_shared(targets, values))
        for (p, m, v, _, _), (new_p, new_m, new_v) in zip(active, updates):
            if not copied:
                update_dtype_fn(p, new_p)
                update_dtype_fn(m, new_m)
                update_dtype_fn(v, new_v)
            if p.is_stop_grad():
                p.start_grad()
        _bump_post_write_versions(v_before)
    _advance_step_counters(param_steps, indices, active)
    return True
