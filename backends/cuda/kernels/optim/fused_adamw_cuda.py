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
_STORAGE_IS_CONTIGUOUS = None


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


def _cuda_fused_adamw_updates(entries, lr, beta1, beta2, weight_decay, eps, *, torch_foreach=False):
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
                    torch_foreach=torch_foreach)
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
