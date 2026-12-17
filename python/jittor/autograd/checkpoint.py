"""First-order activation rematerialization shared by native and Torch APIs.

The function must reproduce its tensor computation from its inputs and captured
module parameters. Container structure is fixed between forward and replay.
Registered buffers are replayed on copies; other Python side effects run twice.
Higher-order differentiation and non-reentrant early-stop replay are unsupported.
"""

import os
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

    devices = set()
    if jt.flags.use_cuda:
        devices.add(int(jt.current_device()))
    for value in values or ():
        backend = int(getattr(value, "placement_backend", -1))
        if backend > 0:
            dev_id = int(getattr(value, "device_id", -1))
            devices.add(dev_id if dev_id >= 0 else int(jt.current_device()))
    return tuple(sorted(devices))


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


def _make_detached_leaves(capture, needs_grad):
    import jittor as jt

    parameter_ids = {key for _, _, key in capture.slots}
    managed_ids = {key for owner, _, key in capture.slots
                   if vars(owner).get("_forward_pre_hooks") and vars(owner).get("_forward_hooks")}
    leaves = []
    for value, enabled in zip(capture.values, needs_grad):
        if (value.id in parameter_ids and value.is_backward_leaf
                and (value.numel() == 0 or (value.id in managed_ids
                     and value.__dict__.get("_torch_post_accumulate_hooks")))):
            # A pre-forward hook may materialize storage on the original
            # holder. This includes prefetched storage which is full at
            # capture time but may be released before replay.
            leaves.append(value)
            continue
        if not enabled and value.id in parameter_ids and not value.requires_grad:
            # Frozen parameters do not need new autograd leaves. Reuse
            # their holders so replay can read subtype metadata.
            leaves.append(value)
            continue
        # Parameter operations normally return plain frontend Tensors.
        # A functional parameter binding must retain its actual subtype,
        # without invoking a constructor or copying hooks/runtime caches.
        token = jt.core._set_tensor_frontend_type(type(value))
        try:
            leaf = value.detach()
        finally:
            jt.core._reset_tensor_frontend_type(token)
        leaf.start_grad() if enabled else leaf.stop_grad()
        leaves.append(leaf)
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
        if boundary is None:
            boundary = self._forward(_make_detached_leaves(self.capture, self.needs_grad))
            for output in boundary:
                output.sync()
        for output, diff in zip(boundary, self.output_diff):
            if diff:
                output.start_grad()
            else:
                output.stop_grad()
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
            return boundary

    def grad(self, *grad_outputs):
        import jittor as jt

        if ([(value.id, value._autograd_version()) for value in self.capture.values]
                != self.input_versions):
            raise RuntimeError("checkpoint input or captured parameter was modified before backward")
        current_rng = _rng_snapshot(self.rng_devices) if self.preserve_rng_state else None
        try:
            if self.preserve_rng_state:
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
            jt.sync([g for g in result if g is not None], False, False)
            # Reentrant backward can publish hook-managed leaves now.
            # Do not also return those gradients to the outer engine.
            accumulate = _replay_accumulator.get()
            if accumulate is not None:
                accumulate(self.capture.values, leaves, result)
            return tuple(result)
        finally:
            if self.preserve_rng_state:
                _rng_restore(current_rng)

    def _vjp(self, leaves, grad_outputs):
        import jittor as jt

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
