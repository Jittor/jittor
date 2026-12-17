"""ROCm multi-tensor optimizer kernels (FP32 AdamW, BF16 Torch AdamW, FP32 SGD)."""

import math

import jittor as jt


_MAX_ENTRIES = 32
_BF16_BATCH = 16
_MAX_NUM = (1 << 31) - 1
_dtype_getter = None
_float32 = None


def _supports_adamw(entries, *args, **kwargs):
    if not entries:
        return False
    global _dtype_getter, _float32
    if _dtype_getter is None:
        cls = jt.core.Var
        getter = getattr(cls, "_frontend_native_dtype", None) or cls.__dict__["dtype"]
        _dtype_getter = getter.__get__
        _float32 = jt.core.NanoString("float32")
    for p, m, v, g, _ in entries:
        if (not p._storage_is_contiguous()
                or any(_dtype_getter(t) != _float32 for t in (p, m, v, g))):
            return False
    return True


def _dense(tensor):
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


def _one_minus_pow(beta, step):
    beta = float(beta)
    if 0.0 < beta < 1.0:
        return -math.expm1(float(step) * math.log1p(-(1.0 - beta)))
    return 1.0 - (beta ** step)


def _adamw_header(step, lr, betas, decay, eps):
    # Compute the bias corrections in host FP64 and pass their FP32 values
    # to the same kernel on eager calls and on executor replay.
    beta1, beta2 = float(betas[0]), float(betas[1])
    step = float(step)
    lr = float(lr)
    decay = float(decay)
    eps = float(eps)
    return [step, lr, 0., beta1, beta2, decay, eps,
            lr / _one_minus_pow(beta1, step),
            math.sqrt(_one_minus_pow(beta2, step))]


def _adamw_live_header(step, lr, betas, decay, eps):
    beta1, beta2 = float(betas[0]), float(betas[1])
    return [*_adamw_header(step, lr, (beta1, beta2), decay, eps),
            1.0 - beta1, 1.0 - beta2]


def fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps):
    """Return the three updated tensors for each entry in input order."""
    from jittor._core.var import device_scope_like
    from jittor.optim.base import _effective_device
    live = False
    if isinstance(lr, jt.Var):
        from jittor._core.dtypes import dtype_name
        from jittor._runtime import step_capture
        live = (step_capture.active() and lr.ndim == 1 and lr.shape[0] in (9, 11)
                and dtype_name(lr.dtype) == 'float32')
    rate = 0. if live else float(lr)
    beta1, beta2 = float(beta1), float(beta2)
    decay, eps = float(weight_decay), float(eps)
    buckets = {}
    results = [None] * len(entries)
    for index, entry in enumerate(entries):
        dev_key = _effective_device(entry[0])
        buckets.setdefault((dev_key, 0 if live else int(entry[4]) + 1), []).append(index)
    for (dev_key, step), indices in buckets.items():
        with device_scope_like(entries[indices[0]][0]):
            if live:
                header = (lr.to_device(dev_key)
                          if dev_key >= 0 and int(getattr(lr, "device_id", -1)) != dev_key
                          else lr)
            else:
                header = jt.array(
                    _adamw_live_header(step, rate, (beta1, beta2), decay, eps),
                    dtype="float32").stop_grad()
            for start in range(0, len(indices), _MAX_ENTRIES):
                batch = indices[start:start + _MAX_ENTRIES]
                count = len(batch)
                out = jt.fused_adamw(
                    [entries[i][0] for i in batch],
                    [_dense(entries[i][1]) for i in batch],
                    [_dense(entries[i][2]) for i in batch],
                    [_dense(entries[i][3]) for i in batch],
                    header, rate, beta1, beta2, decay, eps)
                for pos, index in enumerate(batch):
                    results[index] = (out[pos], out[count + pos], out[2 * count + pos])
    return results


fused_adamw_updates.accepts_live_step = True
fused_adamw_updates.accepts_live_hyperparameters = True
fused_adamw_updates.pack_live_adam_hyperparameters = _adamw_live_header


def _storage_root(tensor):
    # Grad publication creates a lazy CloneOp (a storage alias of its input).
    # Follow only a short chain of one-input, same-geometry dense aliases,
    # and reject other pending views. Do not materialize tensors in a guard.
    for _ in range(8):
        if tensor._mem_ptr_now or not tensor._producer_is_view():
            return tensor
        if tensor._producer_name() != 'clone':
            return None
        inputs = tensor._inputs()
        if (len(inputs) != 1 or inputs[0]._storage_offset()
                or not inputs[0]._storage_is_contiguous()
                or inputs[0].numel() != tensor.numel()):
            return None
        tensor = inputs[0]
    return None


def _supports_bf16_adamw(entries):
    from jittor._runtime.amp_context import torch_autocast_active
    from jittor._runtime import step_capture
    if not entries or (jt.flags.amp_reg and not torch_autocast_active()):
        return False
    from jittor._core.dtypes import dtype_name
    # A later entry must not read a parameter or optimizer state
    # written by an earlier one; retain the sequential owner for tied views.
    writers, readers = set(), set()
    # Validate stable dense storage relationships before batching; the key
    # check also covers distinct detached holders sharing live allocations.
    regions = []
    has_bf16 = False
    has_fp32 = False
    for p, m, v, grad, _ in entries:
        if (getattr(getattr(p, '_jittor_gradient_hooks', None), 'hooks', None)
                or getattr(p, '_torch_post_accumulate_hooks', None)
                or hasattr(p, '_jittor_ddp_state') or hasattr(p, '_jittor_fsdp2_entry')):
            return False
        if not isinstance(p, jt.Var):
            return False
        p_dt = dtype_name(p.dtype)
        if p_dt not in ('bfloat16', 'float32'):
            return False
        if p_dt == 'bfloat16':
            has_bf16 = True
        else:
            has_fp32 = True
        elem_bytes = 2 if p_dt == 'bfloat16' else 4
        shape = tuple(p.shape)
        for i, tensor in enumerate((p, m, v, grad)):
            if (not isinstance(tensor, jt.Var) or dtype_name(tensor.dtype) != p_dt
                    or tuple(tensor.shape) != shape or not 0 < tensor.numel() <= _MAX_NUM
                    or getattr(tensor, '_jittor_torch_force_cpu', False)
                    or tensor._has_view_provenance() or tensor._storage_offset()
                    or not tensor._storage_is_contiguous()):
                return False
            root = _storage_root(tensor)
            if root is None:
                return False
            key = root.var_ptr
            write = i != 3
            if key in writers or (write and key in readers):
                return False
            (writers if write else readers).add(key)
            ptr = root._mem_ptr_now
            if ptr:
                regions.append((ptr, ptr + elem_bytes * tensor.numel(), write))
    if not has_bf16:
        return False
    if has_fp32 and (step_capture.active() or step_capture.tracing()):
        return False
    read_end = write_end = 0
    for lo, hi, write in sorted(regions):
        if lo < write_end or (write and lo < read_end):
            return False
        if write:
            write_end = hi
        else:
            read_end = max(read_end, hi)
    return True


def _bf16_packed_header(step, lr, betas, decay, eps):
    # Python eager computes these scalar products and pow in host double.
    # Passing their FP32 representations (not powf on rounded betas) keeps
    # bias correction exact at BF16 rounding boundaries on gfx928.
    b1, b2 = float(betas[0]), float(betas[1])
    step = float(step)
    lr = float(lr)
    decay = float(decay)
    eps = float(eps)
    return [b1, 1. - b1, b2, 1. - b2, 1. - lr * decay,
            lr / _one_minus_pow(b1, step), math.sqrt(_one_minus_pow(b2, step)), eps]


def bf16_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps):
    """Batched BF16 (and optional FP32) Torch AdamW preserving unfused rounds."""
    from jittor._core.dtypes import dtype_name
    live = isinstance(lr, jt.Var)
    bf16_groups = {}
    fp32_indices = []
    for i, entry in enumerate(entries):
        if dtype_name(entry[0].dtype) == 'bfloat16':
            bf16_groups.setdefault(0 if live else int(entry[4]) + 1, []).append(i)
        else:
            fp32_indices.append(i)
    results = [None] * len(entries)
    for step, indices in bf16_groups.items():
        header = lr if live else jt.array(
            _bf16_packed_header(step, lr, (beta1, beta2), weight_decay, eps),
            dtype='float32').stop_grad()
        for offset in range(0, len(indices), _BF16_BATCH):
            batch = indices[offset:offset + _BF16_BATCH]
            n = len(batch)
            params, moments, variances, gradients = (
                [entries[i][j] for i in batch] for j in range(4))
            out = jt.fused_adamw(params, moments, variances, gradients, header,
                                 0., beta1, beta2, weight_decay, eps, True)
            for j, i in enumerate(batch):
                results[i] = (out[j], out[n + j], out[2 * n + j])
    if fp32_indices:
        fp32_out = fused_adamw_updates(
            [entries[i] for i in fp32_indices], lr, beta1, beta2, weight_decay, eps)
        for i, res in zip(fp32_indices, fp32_out):
            results[i] = res
    return results


bf16_adamw_updates.accepts_live_step = True
bf16_adamw_updates.accepts_live_hyperparameters = True
bf16_adamw_updates.pack_live_adam_hyperparameters = _bf16_packed_header


def _supports_sgd(tensors):
    # SGD supplies flat (parameter, gradient, velocity) triplets. The
    # multi-tensor kernel stores through raw pointers, so reject views and any
    # overlapping writable storage before changing the first parameter.
    if not tensors or len(tensors) % 3:
        return False
    from jittor._core.dtypes import dtype_name
    from jittor._runtime import step_capture

    nodes = {}
    pending_views = []
    for index, tensor in enumerate(tensors):
        writable = index % 3 != 1
        if (not isinstance(tensor, jt.Var) or dtype_name(tensor.dtype) != 'float32'
                or not tensor._storage_is_contiguous() or tensor._has_view_provenance()
                or tensor._storage_offset()):
            return False
        if index % 3 and tensor.shape != tensors[index - index % 3].shape:
            return False
        node = tensor.var_ptr
        if node in nodes and (writable or nodes[node]):
            return False
        nodes[node] = writable
        if tensor.numel() and not tensor._mem_ptr_now and tensor._producer_is_view():
            pending_views.append(tensor)

    # Torch parameter and gradient clones can alias a pending device copy.
    # Resolve those storage identities in one graph submission before checking
    # for overlaps. During capture the portable update keeps the writes lazy.
    if pending_views:
        if step_capture.active() or step_capture.tracing():
            return False
        jt.sync(pending_views, False, False)
        if any(not tensor._mem_ptr_now for tensor in pending_views):
            return False

    regions = []
    for index, tensor in enumerate(tensors):
        start = tensor._mem_ptr_now
        size = tensor.numel() * 4
        if start and size:
            regions.append((start, start + size, index % 3 != 1))
    read_end = write_end = 0
    for start, end, writable in sorted(regions):
        if start < write_end or (writable and start < read_end):
            return False
        if writable:
            write_end = end
        else:
            read_end = max(read_end, end)
    return True


def fused_sgd_updates(entries, lr, momentum, weight_decay, dampening, nesterov, step=1):
    """Use the native multi-tensor SGD op with its HIP JIT compiler."""
    params, grads, velocities = map(list, zip(*entries))
    live_rate = [lr] if isinstance(lr, jt.Var) else []
    outputs = jt.fused_sgd(params, velocities, grads, 0.0 if live_rate else float(lr),
                           float(momentum), float(weight_decay), float(dampening),
                           bool(nesterov), False, step <= 1, live_rate)
    count = len(params)
    updated_velocities = velocities if momentum == 0 else outputs[count:]
    return list(zip(outputs[:count], updated_velocities))


fused_sgd_updates.accepts_live_lr = True


def install_kernels():
    from jittor._runtime.dispatch import register_kernel
    register_kernel("optim.adamw_fused", "rocm", fused_adamw_updates,
                    supports=_supports_adamw, priority=100)
    register_kernel("optim.torch_adamw_bf16", "rocm", bf16_adamw_updates,
                    supports=_supports_bf16_adamw, priority=100)
    register_kernel("optim.sgd_fused", "rocm", fused_sgd_updates,
                    dtypes=("float32",), supports=_supports_sgd, priority=100)
