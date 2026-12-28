"""Gradient mode and gradient clipping.

Automatic mixed precision used to live here too; it is now owned by
:mod:`jittor.compat.torch.amp` and :mod:`jittor.compat.torch.grad_scaler`, and
re-exported at the bottom of this module so every historical import path keeps
resolving to the same objects.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import backend_op as _backend_op
from jittor.optim.base import _update_preserve_dtype

_BACKEND_MT_L2_NORM = _backend_op("multi_tensor_l2_norm")
_BACKEND_MT_CLIP_SCALE = _backend_op("multi_tensor_clip_scale")

import numpy as np
from typing import Any, Dict, List, cast
import jittor as jt
from .. import collectives as _collectives


import collections.abc as _collections_abc
import functools as _functools
import inspect as _inspect
import threading as _threading


class _ScopedGenerator(_collections_abc.Generator):
    """Generator wrapper that activates ``scope_factory()`` on every resume/throw/close."""

    def __init__(self, gen, scope_factory):
        self._gen = gen
        self._scope_factory = scope_factory

    def __next__(self):
        with self._scope_factory():
            return next(self._gen)

    def send(self, value):
        with self._scope_factory():
            return self._gen.send(value)

    def throw(self, typ, val=None, tb=None):
        with self._scope_factory():
            if val is None and tb is None:
                return self._gen.throw(typ)
            if tb is None:
                return self._gen.throw(typ, val)
            return self._gen.throw(typ, val, tb)

    def close(self):
        with self._scope_factory():
            return self._gen.close()


_JT_FLAGS = jt.flags


class _GradDecoratorCtx:
    """Mimics torch.no_grad/enable_grad: usable as a context manager, a bare
    decorator (@torch.no_grad), and a called decorator (@torch.no_grad())."""

    def __init__(self, scope_factory, func=None, _no_grad_target=None):
        self._scope_factory = scope_factory
        self._func = func if callable(func) else None
        self._no_grad_target = _no_grad_target
        self._scope_stacks = _threading.local()
        if self._func is not None:
            # Outer tracing decorators inspect the callable before binding it.
            # Keep the scope factory and function private to this descriptor.
            _functools.update_wrapper(self, self._func, updated=())

    def _wrap_func(self, func):
        if _inspect.isgeneratorfunction(func):
            scope_factory = self._scope_factory
            @_functools.wraps(func)
            def gen_wrapped(*a, **k):
                return _ScopedGenerator(func(*a, **k), scope_factory)
            return gen_wrapped
        target = self._no_grad_target
        if target is not None:
            jt_flags = _JT_FLAGS
            @_functools.wraps(func)
            def fast_wrapped(*a, **k):
                prev = jt_flags.no_grad
                if prev != target:
                    jt_flags.no_grad = target
                try:
                    return func(*a, **k)
                finally:
                    if jt_flags.no_grad != prev:
                        jt_flags.no_grad = prev
            return fast_wrapped
        @_functools.wraps(func)
        def wrapped(*a, **k):
            with self._scope_factory():
                return func(*a, **k)
        return wrapped

    def __call__(self, *args, **kwargs):
        # used as @torch.no_grad() returning a decorator, then applied to a func
        if self._func is None and len(args) == 1 and callable(args[0]) and not kwargs:
            return self._wrap_func(args[0])
        # used as @torch.no_grad (bare): self._func was set at construction
        if self._func is not None:
            if _inspect.isgeneratorfunction(self._func):
                return self._wrap_func(self._func)(*args, **kwargs)
            target = self._no_grad_target
            if target is not None:
                jt_flags = _JT_FLAGS
                prev = jt_flags.no_grad
                if prev != target:
                    jt_flags.no_grad = target
                try:
                    return self._func(*args, **kwargs)
                finally:
                    if jt_flags.no_grad != prev:
                        jt_flags.no_grad = prev
            with self._scope_factory():
                return self._func(*args, **kwargs)
        raise TypeError("no_grad/enable_grad misuse")

    def __get__(self, obj, objtype=None):
        # Descriptor protocol: when @torch.no_grad wraps a *method*, this instance
        # replaces the method in the class dict. Without __get__, `inst.method`
        # returns this object unbound, so `self` is never passed and the first
        # real arg wrongly binds to the method's `self` (e.g. transformers'
        # @torch.no_grad ConversionOps.convert -> "missing 'input_dict'"). Bind
        # the instance like a normal function descriptor. Plain context-manager
        # instances (no wrapped func) are never class attributes -> return self.
        if self._func is None or obj is None:
            return self
        import types as _types
        return _types.MethodType(self, obj)

    def __enter__(self):
        target = self._no_grad_target
        if target is not None:
            jt_flags = _JT_FLAGS
            prev = jt_flags.no_grad
            scopes = getattr(self._scope_stacks, "items", None)
            if scopes is None:
                scopes = []
                self._scope_stacks.items = scopes
            scopes.append(prev)
            if prev != target:
                jt_flags.no_grad = target
            return None
        scopes = getattr(self._scope_stacks, "items", None)
        if scopes is None:
            scopes = []
            self._scope_stacks.items = scopes
        scope = self._scope_factory()
        scopes.append(scope)
        try:
            return scope.__enter__()
        except BaseException:
            scopes.pop()
            raise

    def __exit__(self, *exc):
        scopes = getattr(self._scope_stacks, "items", None)
        if not scopes:
            return False
        if self._no_grad_target is not None:
            prev = scopes.pop()
            if _JT_FLAGS.no_grad != prev:
                _JT_FLAGS.no_grad = prev
            return False
        return scopes.pop().__exit__(*exc)




def _reduce_norm_group(value, how, group):
    if group is None or group.size() == 1:
        return value
    if group.ranks is None:
        return _collectives._reduce_scalar(value, how)
    if group.rank() < 0:
        raise RuntimeError("gradient norm called by a process-group nonmember")
    kind = group._get_backend_name()
    ops = getattr(jt.compile_extern, kind + "_ops", None)
    gather = getattr(ops, kind + "_all_gather", None)
    if gather is None or group._backend_handle is None:
        raise RuntimeError("gradient norm requires the mesh communicator")
    gathered = gather(value.reshape((1,)), group._backend_handle)
    return getattr(gathered, how)()


def _norm_to_placement(value, source, target):
    if source == target:
        return value
    if target[0] == "cpu":
        return value._copy_to_cpu()
    return value.to_device(target[1])


def _get_total_norm_device(grads, norm_type=2.0, error_if_nonfinite=False,
                           shard_reduce=False):
    """Compute the total norm for a list of gradient Vars on device.

    ``shard_reduce`` says these gradients are *shards*: each rank holds a
    different slice of the same logical gradient, so the norm has to be
    combined across ranks before the root is taken. Without it every rank
    clipped by its own slice's norm -- always smaller than the true one -- so
    each rank scaled by a different, too-large coefficient and the training
    trajectory silently diverged from torch's.

    It must stay off for DDP, where every rank already holds the *same*
    averaged gradient: reducing there would count the same norm N times.
    """
    import math as _math

    grads = [g for g in grads if isinstance(g, jt.Var)]
    if not grads:
        return jt.array(0.0)

    # Each shard set has its own communicator. Replicated gradients and
    # ordinary parameters are counted once; combining all through WORLD
    # would duplicate the replica axis and mix independent meshes.
    if shard_reduce is True and any(hasattr(g, "_fsdp_norm_group") for g in grads):
        groups: Dict[Any, List[Any]] = {}
        for grad in grads:
            group = getattr(grad, "_fsdp_norm_group", None)
            groups.setdefault(group, []).append(grad)
        norms = [_get_total_norm_device(values, norm_type, False,
                                       shard_reduce=group if group is not None else False)
                 for group, values in groups.items()]
        values = jt.concat([norm.reshape((1,)) for norm in norms])
        p = float(norm_type)
        if p == float("inf"):
            total = values.max()
        elif p == float("-inf"):
            total = values.min()
        elif p == 0:
            total = values.sum()
        else:
            total = (values ** p).sum() ** (1 / p)
        if error_if_nonfinite and not _math.isfinite(float(total.item())):
            raise RuntimeError("The total norm for gradients is non-finite")
        return total

    def _across(value, how):
        if not shard_reduce:
            return value
        if shard_reduce is not True:
            return _reduce_norm_group(value, how, shard_reduce)
        return _collectives._reduce_scalar(value, how)
    p = float(norm_type)
    if p < 0.0 and any(int(g.numel()) == 0 for g in grads):
        raise RuntimeError(
            "linalg.vector_norm cannot compute the %s norm on an empty tensor "
            "because the operation does not have an identity" % norm_type
        )
    real_dtypes = {
        "float64" if name == "complex128" else "float32" if name == "complex64" else name
        for name in (_jittor_dtype_name(g.dtype) for g in grads)
    }
    acc_dtype = "float64" if "float64" in real_dtypes else "float32"
    out_dtype = next(iter(real_dtypes)) if real_dtypes in ({"float16"}, {"bfloat16"}) else acc_dtype

    device_groups = {}
    for g in grads:
        placement = tuple(jt.core.dispatch_context([g]))
        device_groups.setdefault(placement, []).append(g)
    if len(device_groups) > 1:
        anchor = grads[0]
        target = next(iter(device_groups))
        if p == 0.0 and shard_reduce:
            local_indicators = []
            for g in grads:
                src = tuple(jt.core.dispatch_context([g]))
                with _device_scope_like(g):
                    x = g.abs() if "complex" in _jittor_dtype_name(g.dtype) else g
                    ind = ((x != 0).sum() != 0).cast(acc_dtype)
                local_indicators.append(_norm_to_placement(ind, src, target))
            with _device_scope_like(anchor):
                nonempty = [(_across(ind, "max") != 0).reshape((1,)) for ind in local_indicators]
                total = jt.concat(nonempty).sum().cast(acc_dtype)
        else:
            per_dev_norms = []
            for placement, dev_grads in device_groups.items():
                n_d = _get_total_norm_device(
                    dev_grads, norm_type, error_if_nonfinite=False, shard_reduce=False)
                n_d = _norm_to_placement(n_d, placement, target)
                per_dev_norms.append(n_d.cast(acc_dtype).reshape((1,)))
            with _device_scope_like(anchor):
                stacked = jt.concat(per_dev_norms)
                if p == float("inf"):
                    total = _across(stacked.max(), "max")
                elif p == float("-inf"):
                    total = _across(stacked.min(), "min")
                elif p == 0.0:
                    total = _across(stacked.sum(), "sum")
                elif p == 2.0:
                    total = jt.sqrt(_across((stacked * stacked).sum(), "sum"))
                else:
                    total = _across((stacked ** p).sum(), "sum") ** (1.0 / p)
        if out_dtype != acc_dtype:
            total = total.cast(out_dtype)
        if error_if_nonfinite:
            total_value = float(total.item())
            if not _math.isfinite(total_value):
                raise RuntimeError(
                    "The total norm of order %s for gradients is non-finite, so it "
                    "cannot be clipped. To disable this error set "
                    "error_if_nonfinite=False." % norm_type
                )
        return total

    mt_val = None
    if (p in (1.0, 2.0, float("inf"))
            and real_dtypes <= {"float32", "float16", "bfloat16", "float64"}
            and (p != 2.0 or shard_reduce or _use_clip_slot(0))):
        take_sqrt = p == 2.0 and not shard_reduce
        mt_val = _BACKEND_MT_L2_NORM(grads, acc_dtype == "float64", take_sqrt, p)
        if mt_val is None and len(grads) > 1 and getattr(grads[0], "is_cuda", False):
            # A strided outlier must not force a full-model concatenation.
            if any(not g._storage_is_contiguous() for g in grads):
                dense = [g if g._storage_is_contiguous() else g.contiguous() for g in grads]
                mt_val = _BACKEND_MT_L2_NORM(dense, acc_dtype == "float64", take_sqrt, p)
    provider_norm = None
    if mt_val is None and p == 2.0 and not shard_reduce:
        from jittor._runtime.dispatch import select_kernel
        provider = select_kernel('nn.grad_norm.l2_squared', grads)
        if provider is not None:
            squared_norm = provider(grads)
            if squared_norm is not None:
                with _device_scope_like(grads[0]):
                    provider_norm = jt.sqrt(squared_norm)
        else:
            provider = select_kernel('nn.grad_norm.narrow_l2', grads)
            if provider is not None:
                provider_norm = provider(grads)
    if provider_norm is not None:
        total = provider_norm
    else:
        if mt_val is not None:
            total = _across(mt_val, "max" if p == float("inf") else "sum")
            if p == 2.0 and shard_reduce:
                total = jt.sqrt(total)
        else:
            with _device_scope_like(grads[0]):
                total = _portable_total_norm(grads, p, _across, acc_dtype)
        if out_dtype != acc_dtype:
            total = total.cast(out_dtype)
    if error_if_nonfinite:
        total_value = float(total.item())
        if not _math.isfinite(total_value):
            raise RuntimeError(
                "The total norm of order %s for gradients is non-finite, so it "
                "cannot be clipped. To disable this error set "
                "error_if_nonfinite=False." % norm_type
            )
    return total


def _portable_total_norm(grads, p, _across, acc_dtype):
    # Reduce each tensor first. This avoids materializing a flat copy of the
    # entire model in the accumulation dtype when a fused kernel declines.
    parts = []
    for grad in grads:
        x = grad.abs() if "complex" in _jittor_dtype_name(grad.dtype) else grad
        if p == 0.0:
            # Count tensors with any nonzero shard, once per logical tensor.
            present = _across((x != 0).sum(), "max") != 0
            parts.append(present.cast(acc_dtype))
            continue
        x = x.cast(acc_dtype)
        if p == 2.0:
            parts.append((x * x).sum())
        elif p == 1.0:
            parts.append(x.abs().sum())
        elif p == float("inf"):
            parts.append(x.abs().max() if x.numel() else x.sum())
        elif p == float("-inf"):
            # Negative orders reject empty tensors at the public boundary.
            parts.append(x.abs().min())
        else:
            parts.append((x.abs() ** p).sum())

    # Pairwise reduction bounds graph depth. A shard collective must see
    # the sum of powers before applying the final root.
    if p == float("inf"):
        how, combine = "max", jt.maximum
    elif p == float("-inf"):
        how, combine = "min", jt.minimum
    else:
        how, combine = "sum", jt.add
    while len(parts) > 1:
        partial = [combine(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            partial.append(parts[-1])
        parts = partial
    total = parts[0] if p == 0.0 else _across(parts[0], how)
    if p == 2.0:
        total = jt.sqrt(total)
    elif p not in (0.0, 1.0, float("inf"), float("-inf")):
        total = total ** (1.0 / p)
    return total


def _preserve_grad_readers(grads):
    # Independent DLPack imports may overlap even when they have unrelated
    # storage tokens. Resolve pending readers across the entire batch before
    # the first write, then apply the writes in parameter order.
    if len(grads) > 1:
        from jittor._runtime import step_capture
        if not step_capture.active() and not step_capture.tracing():
            jt.core._preserve_step_readers(grads)


def _clip_grads_with_norm_device(grads, max_norm, total_norm):
    """Scale gradient Vars using an already-computed total norm."""
    grads = [g for g in grads if isinstance(g, jt.Var)]
    if not grads:
        return

    device_groups = {}
    for g in grads:
        placement = tuple(jt.core.dispatch_context([g]))
        device_groups.setdefault(placement, []).append(g)
    source = tuple(jt.core.dispatch_context([total_norm]))
    if len(device_groups) > 1:
        for placement, dev_grads in device_groups.items():
            tn = _norm_to_placement(total_norm, source, placement)
            _clip_grads_with_norm_device(dev_grads, max_norm, tn)
        return

    # A precomputed norm may be on the accelerator while all gradients
    # are offloaded. Only move the scalar, using the actual gradient device.
    total_norm = _norm_to_placement(total_norm, source, next(iter(device_groups)))
    with _device_scope_like(grads[0]):
        scaled = (_BACKEND_MT_CLIP_SCALE(grads, total_norm, float(max_norm), 1e-6)
                  if _use_clip_slot(1) else None)
        if scaled is not None:
            for g, ng in zip(grads, scaled):
                # The fused writer already aliases the destination storage.
                g.update(ng)
            return

        _preserve_grad_readers(grads)
        if len(grads) > 1 and getattr(grads[0], "is_cuda", False):
            # Keep the original write order for aliases. Batch contiguous
            # runs and let view writeback handle strided destinations.
            from itertools import groupby
            runs = [list(run) for _, run in groupby(grads, lambda g: g._storage_is_contiguous())]
            if len(runs) > 1:
                for run in runs:
                    _clip_grads_with_norm_device(run, max_norm, total_norm)
                return

        acc_dtype = "float64" if _jittor_dtype_name(total_norm.dtype) == "float64" else "float32"
        limit = float(max_norm)
        norm_val = total_norm if _jittor_dtype_name(total_norm.dtype) == acc_dtype else total_norm.cast(acc_dtype)
        scalar_type = np.float64 if acc_dtype == "float64" else np.float32
        raw_coef = scalar_type(limit) / (norm_val + scalar_type(1e-6))
        coef = jt.minimum(cast(Any, raw_coef), jt.ones_like(norm_val))
        # CUDA fmin-style minimum may select the finite operand for NaN. Torch
        # propagates a NaN total norm into every gradient when errors are disabled.
        coef = jt.ternary(jt.isnan(raw_coef), raw_coef, coef)
        if jt.compiler.has_rocm and len(grads) > 1:
            from .context import get_install_context
            from jittor._runtime.core_api import _output_requires_grad
            from jittor._runtime.dispatch import select_kernel

            # A tensor subclass may customize arithmetic or the update itself.
            context = get_install_context(jt, required=False)
            tensor = context.target_namespace.Tensor if context is not None else jt.core.Var
            if (not _output_requires_grad(grads, total_norm)
                    and all(type(g) in (jt.core.Var, tensor) and 'update' not in getattr(g, '__dict__', ())
                            for g in grads)):
                # The native clamp literal can carry a default grad flag. The
                # coefficient has no differentiable inputs on this path.
                scale = coef.detach()
                provider = select_kernel('nn.clip_grad.scale', grads, scale)
                if provider is not None and provider(grads, scale):
                    return
        target = next(iter(device_groups))
        source = tuple(jt.core.dispatch_context([coef]))
        target_coef = coef if target == source else _norm_to_placement(coef, source, target)
        cast_cache = {}
        for g in grads:
            g_dtype = _jittor_dtype_name(g.dtype)
            scale_dtype = "float64" if g_dtype == "complex128" else "float32" if g_dtype == "complex64" else g_dtype
            c = cast_cache.get(scale_dtype)
            if c is None:
                c = target_coef if _jittor_dtype_name(target_coef.dtype) == scale_dtype else target_coef.cast(scale_dtype)
                cast_cache[scale_dtype] = c
            _update_preserve_dtype(g, g * c)


_ROCM_CLIP_OPS = ('nn.grad_norm.l2_squared', 'nn.clip_grad.scale')
_rocm_clip_bindings = None


def _bind_rocm_clip_l2():
    """Remember the stock dispatch entries at Torch installation time."""
    global _rocm_clip_bindings
    from jittor._runtime import dispatch
    from jittor.backends.rocm import kernels

    _rocm_clip_bindings = None
    entries = []
    providers = ((kernels._grad_norm_l2, kernels._supports_grad_norm_l2),
                 (kernels._grad_clip_scale, kernels._supports_grad_clip_scale))
    for op, (implementation, supports) in zip(_ROCM_CLIP_OPS, providers):
        candidates = dispatch._candidates(op, 'rocm')
        if (len(candidates) != 1 or candidates[0].implementation is not implementation
                or candidates[0].supports is not supports or candidates[0].runtime_modes is not None
                or 'float32' not in (candidates[0].dtypes or ())):
            return
        entries.append(candidates[0])
    _rocm_clip_bindings = dispatch.select_kernel, dispatch.dispatch_context, tuple(entries)


def _use_clip_slot(index):
    # Respect explicit overrides of the older ROCm provider hooks. Hardware
    # graph capture is supported by the slots, not a reason to bypass them.
    if not jt.compiler.has_rocm:
        return True
    if _rocm_clip_bindings is None:
        return False
    from jittor._runtime import dispatch

    selector, context_query, entries = _rocm_clip_bindings
    if dispatch.select_kernel is not selector or dispatch.dispatch_context is not context_query:
        return False
    candidates = dispatch._candidates(_ROCM_CLIP_OPS[index], 'rocm')
    return len(candidates) == 1 and candidates[0] is entries[index]


def _try_rocm_clip_l2(grads, max_norm):
    from jittor._runtime import step_capture
    if not (_use_clip_slot(0) and _use_clip_slot(1)):
        return None
    if step_capture.active() or step_capture.tracing():
        return None
    from .context import get_install_context
    from jittor.backends.rocm.kernels.grad_ops import _clip_l2_source

    context = get_install_context(jt, required=False)
    tensor_type = context.target_namespace.Tensor if context is not None else jt.core.Var
    return jt.core._try_rocm_clip_grad_l2(grads, tensor_type, max_norm, _clip_l2_source(len(grads)))


_CLIP_STEP_CAPTURE = None
_CLIP_CTX_FN = None


def _clip_grad_norm_device(grads, max_norm, norm_type=2.0,
                           error_if_nonfinite=False, shard_reduce=False):
    """Clip a list of gradient Vars without a host-side coefficient branch.

    CUDA batches L1, L2 and infinity norms without concatenating gradients.
    Capture and pending readers use graph operators. Only the explicit
    non-finite check needs to read the norm back before scaling.
    """
    # Keep the single-op eager route for ordinary FP32 batches on ROCm:
    # separate outputs on the two slots add graph construction and versioning overhead.
    if (jt.compiler.has_rocm and type(grads) is list and 2 <= len(grads) <= 128
            and not error_if_nonfinite
            and not shard_reduce and type(norm_type) in (int, float) and norm_type == 2
            and type(max_norm) in (int, float)):
        fast = _try_rocm_clip_l2(grads, float(max_norm))
        if fast is not None:
            return fast
    global _CLIP_STEP_CAPTURE, _CLIP_CTX_FN
    grads = [g for g in grads if isinstance(g, jt.Var)]
    order = float(norm_type) if grads else None
    if (not shard_reduce and not error_if_nonfinite
            and order in (1.0, 2.0, float("inf"))):
        acl_clip = getattr(jt.core, "_try_acl_eager_clip_grad_norm", None)
        cuda_clip = getattr(jt.core, "_try_cuda_eager_clip_grad_norm", None)
        if acl_clip is not None or cuda_clip is not None:
            sc = _CLIP_STEP_CAPTURE
            if sc is None:
                from jittor._runtime import step_capture as sc
                _CLIP_STEP_CAPTURE = sc
            if not sc.active() and not sc.tracing():
                get_ctx = _CLIP_CTX_FN
                if get_ctx is None:
                    from .context import get_install_context as get_ctx
                    _CLIP_CTX_FN = get_ctx
                target_var = get_ctx(jt).target_namespace.Var
                res = None
                if acl_clip is not None and order == 2.0:
                    res = acl_clip(grads, float(max_norm), 1e-6, target_var)
                if res is None and cuda_clip is not None:
                    res = cuda_clip(grads, float(max_norm), 1e-6, target_var, order)
                if res is not None:
                    total, out_kind = res
                    if out_kind == 1:
                        return total.cast("float16")
                    if out_kind == 2:
                        return total.cast("bfloat16")
                    return total
    total = _get_total_norm_device(grads, norm_type, error_if_nonfinite,
                                   shard_reduce=shard_reduce)
    _clip_grads_with_norm_device(grads, max_norm, total)
    return total


def _gradcheck_outputs(value):
    if isinstance(value, jt.Var):
        return [value]
    if isinstance(value, (tuple, list)) and value and all(
            isinstance(item, jt.Var) for item in value):
        return list(value)
    raise TypeError("gradcheck expects func to return a Tensor or a tuple of Tensors")


def _gradcheck_numpy(tensor):
    return np.array(tensor.detach().numpy(), dtype=np.float64, copy=True)


def _gradcheck_real_vector(tensor):
    arr = np.asarray(tensor.detach().numpy())
    if np.iscomplexobj(arr):
        return np.concatenate([
            np.array(arr.real, dtype=np.float64, copy=True).reshape(-1),
            np.array(arr.imag, dtype=np.float64, copy=True).reshape(-1),
        ])
    return np.array(arr, dtype=np.float64, copy=True).reshape(-1)


def _gradcheck_var(array, like):
    from .frontend import tensor_frontend
    name = _jittor_dtype_name(like.dtype)
    with tensor_frontend(type(like), device=like.device):
        out = jt.array(array, dtype=name)
        return out if _jittor_dtype_name(out.dtype) == name else out.cast(name)


def _gradcheck_perturbed(inputs, positions, column, element, delta):
    perturbed = list(inputs)
    position = positions[column]
    array = _gradcheck_numpy(inputs[position])
    array.reshape(-1)[element] += delta
    perturbed[position] = _gradcheck_var(array, inputs[position])
    return tuple(perturbed)


def _gradcheck_evaluate(func, inputs, checked_indices=None):
    with jt.no_grad():
        all_outputs = _gradcheck_outputs(func(*inputs))
    selected = all_outputs if checked_indices is None else [all_outputs[i] for i in checked_indices]
    if not selected:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate([_gradcheck_real_vector(item) for item in selected])


def _gradcheck_unit_weights(part):
    from jittor._core.var import device_scope_like
    numel = int(part.numel())
    dt = _jittor_dtype_name(part.dtype)
    with device_scope_like(part):
        if numel == 1:
            return [jt.ones(part.shape, dt)]
        weights = []
        for flat_index in range(numel):
            flat = jt.zeros(numel, dtype=dt)
            flat[flat_index] = 1.0
            weights.append(flat.reshape(tuple(part.shape)))
        return weights


def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True,
              check_undefined_grad=True, nondet_tol=0.0, check_grad_dtypes=False,
              check_batched_grad=False, check_forward_ad=False, check_backward_ad=True,
              fast_mode=False, masked=None):
    """Finite-difference gradient check against torch.autograd.grad."""
    from .autograd import grad as _autograd_grad
    if masked is not None:
        raise NotImplementedError("gradcheck(masked=...) is not implemented")
    if check_forward_ad:
        raise NotImplementedError("gradcheck(check_forward_ad=True) is not implemented")
    if check_batched_grad:
        raise NotImplementedError("gradcheck(check_batched_grad=True) is not implemented")
    if not check_backward_ad:
        raise NotImplementedError("gradcheck(check_backward_ad=False) is not implemented")
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    inputs = tuple(inputs)
    if not all(isinstance(item, jt.Var) or np.isscalar(item) for item in inputs):
        raise TypeError("gradcheck inputs must be tensors or scalars")
    positions = [index for index, tensor in enumerate(inputs)
                 if isinstance(tensor, jt.Var) and bool(tensor.requires_grad)
                 and "float" in _jittor_dtype_name(tensor.dtype)]
    if not positions:
        raise RuntimeError("gradcheck expects at least one floating-point input that requires grad")
    all_outputs = _gradcheck_outputs(func(*inputs))
    float_indices = [
        i for i, output in enumerate(all_outputs)
        if _jittor_dtype_name(output.dtype).startswith(("float", "bfloat", "complex"))
    ]
    diff_indices = [i for i in float_indices if all_outputs[i]._has_gradient_edge()]
    # Match PyTorch gradcheck: when any output is differentiable, compare only
    # those outputs' Jacobians; only when NO output has a gradient edge do we
    # verify numerical derivatives are zero across all floating/complex outputs.
    checked_indices = diff_indices if diff_indices else float_indices
    outputs = [all_outputs[i] for i in checked_indices]
    zero_row = lambda: [np.zeros(int(inputs[index].numel())) for index in positions]
    checked = tuple(inputs[index] for index in positions)
    analytic = []
    for output in outputs:
        numel = int(output.numel())
        is_complex = _jittor_dtype_name(output.dtype).startswith("complex")
        if numel == 0:
            continue
        if not output._has_gradient_edge():
            for _ in range(2 * numel if is_complex else numel):
                analytic.append(zero_row())
            continue
        parts = (output.real, output.imag) if is_complex else (output,)
        for part in parts:
            for weight in _gradcheck_unit_weights(part):
                grads = _autograd_grad(part, checked, grad_outputs=weight,
                                       retain_graph=True, allow_unused=True)
                row = []
                for index, gradient in zip(positions, grads):
                    size = int(inputs[index].numel())
                    row.append(np.zeros(size) if gradient is None
                               else _gradcheck_numpy(gradient).reshape(-1))
                analytic.append(row)
    total = len(analytic)
    if total == 0:
        return True
    numeric = [[np.zeros(int(inputs[index].numel())) for index in positions]
               for _ in range(total)]
    for column, index in enumerate(positions):
        size = int(inputs[index].numel())
        for element in range(size):
            plus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, eps),
                checked_indices=checked_indices)
            minus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, -eps),
                checked_indices=checked_indices)
            difference = (plus - minus) / (2.0 * eps)
            for row in range(total):
                numeric[row][column][element] = difference[row]
    mismatches = []
    for row in range(total):
        for column in range(len(positions)):
            for element in range(int(inputs[positions[column]].numel())):
                actual = analytic[row][column][element]
                expected = numeric[row][column][element]
                # NaNs must fail even when both Jacobians contain them;
                # subtract-and-compare alone accepts NaN because NaN > tol
                # is false. isclose also rejects finite-vs-infinite entries.
                if np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False):
                    continue
                difference = abs(actual - expected)
                if np.isfinite(difference) and nondet_tol and difference <= nondet_tol:
                    continue
                tolerance = atol + rtol * abs(expected)
                mismatches.append((row, column, element, actual, expected,
                                   difference, tolerance))

    if mismatches:
        detail = "; ".join(
            "output %d input %d element %d: analytic %r vs numeric %r (diff %r > %r)"
            % item for item in mismatches[:5])
        if raise_exception:
            raise RuntimeError("Jacobian mismatch for gradcheck: " + detail)
        return False
    return True


#: The automatic-mixed-precision family moved to :mod:`jittor.compat.torch.amp`
#: when its stubs were replaced by real implementations (this module has an
#: 800-line budget and the family is ~800 lines on its own). Every historical
#: import path keeps working: these are the same objects, not copies.
from .amp import (                     # noqa: E402, F401
    OptState,
    autocast,
    autocast_cache_enabled,
    autocast_configured_dtype,
    autocast_decorator,
    autocast_decrement_nesting,
    autocast_dtype,
    autocast_increment_nesting,
    autocast_is_enabled,
    autocast_nesting,
    amp_definitely_not_available,
    clear_autocast_cache,
    cuda_custom_bwd,
    cuda_custom_fwd,
    custom_bwd,
    custom_fwd,
    is_autocast_available,
    set_autocast_cache_enabled_state,
    set_autocast_dtype_state,
    set_autocast_enabled_state,
    GradScaler,
    _amp_cast,
    _AutocastContext,
    _CpuAutocast,
    _CpuGradScaler,
    _CudaAutocast,
    _CudaGradScaler,
    _GradScaler,
)
