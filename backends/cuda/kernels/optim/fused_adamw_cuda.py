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
_STORAGE_IS_CONTIGUOUS = None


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


def _cuda_fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps):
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
                    batch_step, float(lr_val), float(beta1), float(beta2), float(weight_decay), float(eps))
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


def _try_cuda_adamw_foreach_false(
    pg, grads, param_steps, lr, b0, b1, weight_decay, eps,
    writers_intact_fn, write_scope_fn, batch_update_fn, update_dtype_fn,
):
    """Run zero-extra-memory CUDA AdamW for ``foreach=False`` (default ``fused=None``).

    Tries the precompiled C++ eager kernel directly when tensors are ready (syncing
    pending multi-tensor inputs first); otherwise runs the in-place graph
    ``FusedAdamwOp`` directly without invoking the ``optim.adamw_fused`` hook and
    commits shared updates in one C++ call.
    """
    if not jt.flags.use_cuda:
        return False
    active = []
    indices = []
    for i, (p, g, v, m) in enumerate(zip(
            pg["params"], grads, pg["values"], pg["m"])):
        if not p.requires_grad or not isinstance(g, jt.Var) or g.shape != p.shape:
            continue
        indices.append(i)
        active.append((p, m, v, g, int(param_steps[i])))
    if not active or not writers_intact_fn(active):
        return False
    get_dtype = _NATIVE_DTYPE_GETTER
    if get_dtype is None:
        _bind_native_dtypes()
        get_dtype = _NATIVE_DTYPE_GETTER
    f32, f16, bf16 = _ALLOWED_NATIVE_DTYPES
    is_contig = _STORAGE_IS_CONTIGUOUS
    dev0 = _effective_device(active[0][0])
    if dev0 < 0 or jt.core.dispatch_context([active[0][0]])[0] != "cuda":
        return False
    prepared = []
    unfinished = []
    for p, m, v, g, cur_step in active:
        dt = get_dtype(p)
        if (dt != f32 and dt != f16 and dt != bf16) or get_dtype(m) != dt or get_dtype(v) != dt or get_dtype(g) != dt:
            return False
        if not is_contig(p) or not is_contig(m) or not is_contig(v):
            return False
        if (_effective_device(p) != dev0 or _effective_device(m) != dev0
                or _effective_device(v) != dev0 or _effective_device(g) != dev0):
            return False
        g_exec = g if is_contig(g) else g.contiguous()
        if not p.is_finished:
            unfinished.append(p)
        if not m.is_finished:
            unfinished.append(m)
        if not v.is_finished:
            unfinished.append(v)
        if not g_exec.is_finished:
            unfinished.append(g_exec)
        prepared.append((p, m, v, g_exec, cur_step))
    eager_adamw = getattr(jt.core, "_try_cuda_eager_fused_adamw", None)
    if eager_adamw is not None:
        if unfinished and len(prepared) > 1:
            jt.sync(unfinished)
            unfinished.clear()
        if not unfinished:
            with jt.no_grad():
                if eager_adamw(
                    prepared, float(lr), float(b0), float(b1),
                    float(weight_decay), float(eps),
                ):
                    _advance_step_counters(param_steps, indices, prepared)
                    return True
    updates = _cuda_fused_adamw_updates(
        prepared, float(lr), b0, b1, weight_decay, eps)
    with write_scope_fn():
        copied = batch_update_fn(prepared, updates)
        if not copied:
            commit_shared = getattr(jt.core, "_commit_shared_updates", None)
            if commit_shared is not None:
                targets = []
                values = []
                for (p, m, v, _, _), (new_p, new_m, new_v) in zip(prepared, updates):
                    targets.extend((p, m, v))
                    values.extend((new_p, new_m, new_v))
                with jt.no_grad():
                    copied = bool(commit_shared(targets, values))
        for (p, m, v, _, _), (new_p, new_m, new_v) in zip(prepared, updates):
            if not copied:
                update_dtype_fn(p, new_p)
                update_dtype_fn(m, new_m)
                update_dtype_fn(v, new_v)
            if p.is_stop_grad():
                p.start_grad()
    _advance_step_counters(param_steps, indices, prepared)
    return True
