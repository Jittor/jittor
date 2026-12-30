"""First-order activation rematerialization shared by native and Torch APIs.

The function must reproduce its tensor computation from its inputs and captured
module parameters. Container structure is fixed between forward and replay.
Registered buffers are replayed on copies; other Python side effects run twice.
Higher-order differentiation and non-reentrant early-stop replay are unsupported.
"""

import os
import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from jittor._core.function import Function
from ._checkpoint_capture import Capture, flatten, unflatten, structure


_replay_accumulator = ContextVar("jittor_checkpoint_accumulator", default=None)
_rematerializing = ContextVar("jittor_checkpoint_rematerializing", default=False)
_checkpoint_forward = ContextVar("jittor_checkpoint_forward", default=False)


@contextmanager
def _rematerialization_scope():
    token = _rematerializing.set(True)
    try:
        yield
    finally:
        _rematerializing.reset(token)


@contextmanager
def _checkpoint_forward_scope():
    token = _checkpoint_forward.set(True)
    try:
        yield
    finally:
        _checkpoint_forward.reset(token)


def _active_accelerator_devices(values=()):
    import jittor as jt

    cur = int(jt.current_device()) if jt.flags.use_cuda else -1
    devices = None
    for value in values or ():
        backend = int(getattr(value, "placement_backend", -1))
        if backend > 0:
            dev_id = int(getattr(value, "device_id", -1))
            if dev_id < 0:
                dev_id = cur if cur >= 0 else int(jt.current_device())
            if cur >= 0 and dev_id == cur and devices is None:
                continue
            if devices is None:
                devices = {cur} if cur >= 0 else set()
            devices.add(dev_id)
    if devices is not None:
        return tuple(sorted(devices))
    return (cur,) if cur >= 0 else ()


def _rng_library():
    import jittor as jt

    return (jt.compile_extern.get_library("curand", load=True)
            or jt.compile_extern.get_library("hiprand", load=True))


def _ordered_cuda_rng(devices):
    import jittor as jt

    # On the default compute stream the executor has advanced all RNG
    # cursors by submission time. Keep the device barrier for other streams
    # and cross-device replay.
    return (jt.has_cuda and jt.flags.use_cuda and not jt.compiler.has_acl
            and devices == (int(jt.current_device()),)
            and not jt.core._cuda_user_stream_get_current(devices[0]))


def _rng_snapshot(devices=None):
    import jittor as jt

    if devices is None:
        devices = (int(jt.current_device()),) if jt.flags.use_cuda else ()
    cpu = (jt.core._checkpoint_cpu_rng_state() if _ordered_cuda_rng(devices)
           else jt.core.rng_state("cpu"))
    if devices and jt.compiler.has_acl:
        return cpu, "acl", tuple((dev, jt.core.rng_state("acl", dev)) for dev in devices)
    if devices and jt.has_cuda:
        backend = _rng_library()
        payload = tuple(
            (dev, int(backend.curand_generator_seed(dev)), int(backend.curand_generator_offset(dev)))
            for dev in devices
        )
        return cpu, "cuda", payload
    return cpu, "cpu", ()


def _rng_restore(state):
    import jittor as jt

    cpu, backend, payload = state
    if backend == "cuda" and _ordered_cuda_rng(tuple(item[0] for item in payload)):
        jt.core._set_checkpoint_cpu_rng_state(cpu)
    else:
        jt.core.set_rng_state("cpu", cpu)
    if backend == "acl":
        for device, data in payload:
            jt.core.set_rng_state("acl", data, device)
    elif backend == "cuda":
        lib = _rng_library()
        for device, seed, offset in payload:
            lib.curand_restore_state(device, seed & ((1 << 64) - 1), offset)


def _is_differentiable_dtype(dtype):
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    return bool(dtype.is_float() or _jittor_dtype_name(dtype).startswith("complex"))


_NATIVE_DETACH_FN = None


def _get_native_detach(jt):
    global _NATIVE_DETACH_FN
    if _NATIVE_DETACH_FN is not None:
        return _NATIVE_DETACH_FN
    # A plain checkpoint must not load the optional Torch frontend. A later
    # installation can still provide the fast detach path on the next call.
    if "jittor.compat.torch.context" not in sys.modules:
        return None
    from jittor.compat.torch.context import get_install_context
    ctx = get_install_context(jt, required=False)
    if ctx is not None:
        _NATIVE_DETACH_FN = ctx.state.get("tensor_native_api", {}).get("_native_detach")
    return _NATIVE_DETACH_FN


def _make_detached_leaves(capture, needs_grad):
    import jittor as jt

    parameter_ids = {key for _, _, key in capture.slots}
    managed_ids = {key for owner, _, key in capture.slots
                   if vars(owner).get("_forward_pre_hooks") and vars(owner).get("_forward_hooks")}
    leaves = []
    set_ft = jt.core._set_tensor_frontend_type
    reset_ft = jt.core._reset_tensor_frontend_type
    native_detach = _get_native_detach(jt)
    cur_type = None
    first_token = None
    try:
        for value, enabled in zip(capture.values, needs_grad):
            if (value.id in parameter_ids and value.is_backward_leaf
                    and (value.numel() == 0 or (value.id in managed_ids
                         and value.__dict__.get("_torch_post_accumulate_hooks")))):
                leaves.append(value)
                continue
            if not enabled and value.id in parameter_ids and not value.requires_grad:
                leaves.append(value)
                continue
            vt = type(value)
            if vt is not cur_type:
                tok = set_ft(vt)
                if first_token is None:
                    first_token = tok
                cur_type = vt
            sd = value.__dict__
            if (native_detach is not None
                    and "_torch_wrapper_meta" not in sd
                    and "_torch_shared_memory_handle" not in sd
                    and "_torch_shared_memory_view_owner" not in sd):
                try:
                    leaf = native_detach(value)
                except Exception:
                    leaf = value.detach()
            else:
                leaf = value.detach()
            leaf.start_grad() if enabled else leaf.stop_grad()
            leaves.append(leaf)
    finally:
        if first_token is not None:
            reset_ft(first_token)
    return leaves


class _Rematerialize(Function):
    def execute(self, *values):
        return self.__dict__.pop("_boundary")

    def _rebind_saved_inputs(self, taped_inputs, input_sources=None):
        # execute only hands off the precomputed boundary. Capture already
        # holds the original inputs and never sees Function's temporary tapes.
        pass

    def forward_boundary(self):
        import jittor as jt

        boundary = None
        if self.site:
            from jittor._runtime.checkpoint_replay import run
            boundary = run(self)
        need_sync = boundary is None
        if need_sync:
            boundary = self._forward(_make_detached_leaves(self.capture, self.needs_grad))
        for output, diff in zip(boundary, self.output_diff):
            if diff:
                output.start_grad()
            else:
                output.stop_grad()
        if need_sync and boundary:
            # Submit the unrecorded forward in one batch (async worker when
            # eligible) after flag_scope/bind_parameters exit so nothing stalls
            # the worker right after handoff.
            jt.core._sync_async(boundary)
        return tuple(boundary)

    def _forward(self, leaves):
        import jittor as jt

        args, kwargs = unflatten(self.capture.spec, leaves)
        # Run forward with detached probe leaves under enable_grad so genuine
        # .detach()/no_grad() outputs stay non-differentiable, while nested
        # checkpoints stay un-taped and no forward activations survive sync().
        with _rematerialization_scope(), _checkpoint_forward_scope(), jt.enable_grad(), jt.flag_scope(
            auto_graph_replay=0
        ), self.capture.bind_parameters(leaves) as fn:
            outputs = fn(*args, **kwargs)
            flat = []
            self.output_spec = flatten(outputs, flat, {})
            self.output_diff = [
                bool(_is_differentiable_dtype(v.dtype) and not v.is_stop_grad())
                for v in flat
            ]
            self.output_meta = [(tuple(v.shape), str(v.dtype)) for v in flat]
            # Function.tape_together stops execute's outputs. Never lend it an
            # original input/parameter returned by an identity function.
            boundary = [output.detach() for output in flat]
            del outputs, flat, leaves, args, kwargs
            return boundary

    def grad(self, *grad_outputs):
        import jittor as jt

        if ([(value.id, value._autograd_version()) for value in self.capture.values]
                != self.input_versions):
            raise RuntimeError("checkpoint input or captured parameter was modified before backward")
        current_rng = _rng_snapshot(self.rng_devices) if self.preserve_rng_state else None
        try:
            if self.preserve_rng_state and current_rng != self.rng_before:
                _rng_restore(self.rng_before)
            if self.site:
                from jittor._runtime.checkpoint_replay import run
                result = run(self, grad_outputs)
                if result is not None:
                    for g in result:
                        if g is not None:
                            g._set_first_order_only()
                    return tuple(result)
            leaves = _make_detached_leaves(self.capture, self.needs_grad)
            result = self._vjp(leaves, grad_outputs)
            sync_grads = [g for g in result if g is not None]
            # Reentrant backward can publish hook-managed leaves now.
            # Do not also return those gradients to the outer engine.
            accumulate = _replay_accumulator.get()
            need_accumulate = accumulate is not None and (
                not getattr(accumulate, "_jittor_hook_only", False)
                or any(
                    leaf is param and param.__dict__.get("_torch_post_accumulate_hooks")
                    for param, leaf in zip(self.capture.values, leaves)
                )
            )
            if need_accumulate:
                if sync_grads:
                    jt.sync(sync_grads, False, False)
                accumulate(self.capture.values, leaves, result)
            elif sync_grads:
                jt.core._sync_async(sync_grads)
            return tuple(result)
        finally:
            if self.preserve_rng_state and _rng_snapshot(self.rng_devices) != current_rng:
                _rng_restore(current_rng)

    def _vjp(self, leaves, grad_outputs):
        import jittor as jt

        # A managed holder may be empty again by the time backward reads
        # the weight. Only the private VJP uses dispatch-local leaves. The
        # caller still accumulates on the original holder exactly once.
        leaves = self.capture.replay_leaves(leaves)
        with _rematerialization_scope(), jt.enable_grad(), jt.flag_scope(
            auto_graph_replay=0, **self.amp_flags
        ), self.context_fn(), self.capture.replay(leaves) as fn:
            args, kwargs = unflatten(self.capture.spec, leaves)
            outputs = fn(*args, **kwargs)
            flat = []
            spec = flatten(outputs, flat, {})
            if structure(spec) != structure(self.output_spec):
                raise RuntimeError("checkpoint replay changed the output container structure")
            if [(tuple(v.shape), str(v.dtype)) for v in flat] != self.output_meta:
                raise RuntimeError("checkpoint replay changed output shapes or dtypes")
            terms = [(out * grad.detach()).sum() for out, grad in zip(flat, grad_outputs)
                     if grad is not None and _is_differentiable_dtype(out.dtype) and not out.is_stop_grad()]
            if not terms:
                raise RuntimeError("checkpoint replay has no differentiable output")
            loss = terms[0]
            for term in terms[1:]:
                loss = loss + term
            indices = [i for i, enabled in enumerate(self.needs_grad) if enabled]
            # Missing (unused) captures are ordinary zero derivatives, not
            # parameters to accumulate into as a side effect of this VJP.
            # Only the outer tape can be replayed. Keep no graph edges
            # from its first-order results into this private VJP, including
            # custom Functions whose contexts own saved activations.
            computed = jt.core.grad_optional(loss, [leaves[i] for i in indices], False)
            result = [None] * len(leaves)
            for index, gradient in zip(indices, computed):
                if gradient is not None:
                    gradient = gradient.detach()
                    gradient._set_first_order_only()
                result[index] = gradient
            return result


def checkpoint(function, *args, preserve_rng_state=True, context_fn=None, **kwargs):
    """Run an unrecorded forward and replay it during first-order backward.

    Differentiable tensors in nested positional/keyword arguments, bound or
    closure-captured modules and Python function tensor captures are taped once
    per unique tensor. ``context_fn`` optionally creates a fresh context manager
    for each backward replay (e.g. a frontend's autocast context).

    Pure, static CUDA training modules can use graph replay by default with
    auto_graph_replay and RNG preservation enabled. A hit skips the Python
    body entirely. Set JITTOR_CHECKPOINT_REPLAY=0 for callables with side
    effects or changing Python state. Default torch.compile leaves this
    policy unchanged. An active whole-step capture takes precedence.
    Dropout uses the eager CUDA RNG stream on both passes.
    """
    import jittor as jt

    if jt.flags.no_grad or _checkpoint_forward.get():
        return function(*args, **kwargs)
    replay = (
        jt.flags.use_cuda
        and jt.flags.auto_graph_replay
        and os.environ.get("JITTOR_CHECKPOINT_REPLAY", "1") != "0"
    )
    capture = Capture(function, args, kwargs, track_modules=replay)
    needs_grad = [_is_differentiable_dtype(value.dtype) and bool(value.requires_grad)
                  for value in capture.values]
    if not any(needs_grad):
        return function(*args, **kwargs)
    capture.prepare_buffers()
    op = _Rematerialize()
    op.capture = capture
    op.needs_grad = needs_grad
    op.input_versions = [(value.id, value._autograd_version()) for value in capture.values]
    op.context_fn = context_fn or nullcontext
    op.preserve_rng_state = bool(preserve_rng_state)
    op.rng_devices = _active_accelerator_devices(capture.values) if preserve_rng_state else ()
    op.rng_before = _rng_snapshot(op.rng_devices) if preserve_rng_state else None
    op.amp_flags = {key: int(getattr(jt.flags, key))
                    for key in ("amp_reg", "auto_mixed_precision_level")}
    ctx = op._new_call_context()
    ctx.site = None
    if replay:
        from jittor._runtime.checkpoint_replay import _site
        ctx.site = _site(ctx)
    # Let module hooks establish each parameter's real gradient shape
    # before Function creates input tapes. Otherwise the temporary tape
    # is a consumer of an empty placeholder when the first gather runs.
    ctx._boundary = ctx.forward_boundary()
    flat = list(ctx._run_call(*capture.values))
    for i, diff in enumerate(ctx.output_diff):
        if not diff:
            v = flat[i].detach()
            v.stop_grad()
            flat[i] = v
    return unflatten(ctx.output_spec, flat)


__all__ = ["checkpoint"]
