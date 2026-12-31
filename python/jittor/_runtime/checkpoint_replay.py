"""CUDA Graphs for static, pure checkpoint modules."""

import functools
import weakref

import jittor as jt
from jittor._core.module import Module
from jittor._core.var import amp_flags
from jittor._runtime.graph_replay import (
    _capture_barriers, _dense, _element_size, _empty_like, _native_dtype, _training,
)
from jittor._runtime.step_capture import _GraphPool, _pool_scope, active
from jittor.autograd._checkpoint_capture import _read_slot, flatten

_sites = weakref.WeakKeyDictionary()
_arenas = weakref.WeakValueDictionary()
_SCALAR_TYPES = frozenset((bool, int, float, complex, str, bytes, type(None)))


def _meta(v):
    return (
        type(v),
        tuple(v.shape),
        str(v.dtype),
        v.placement_backend,
        v.device_id,
        tuple(v._storage_strides()),
        bool(v.requires_grad),
    )


def _unsafe(value):
    attrs = value.__dict__
    return (
        "ds_id" in attrs
        or "_is_fsdp_module" in attrs
        or "_fsdp_state" in attrs
        or "_hf_hook" in attrs
        or "_jittor_fsdp2_state" in attrs
        or "_jittor_fsdp2_entry" in attrs
        or attrs.get("_forward_hooks")
        or attrs.get("_forward_pre_hooks")
        or attrs.get("_backward_hooks")
        or attrs.get("_backward_pre_hooks")
        or attrs.get("_grad_hooks")
        or attrs.get("_torch_post_accumulate_hooks")
    )


def _static_spec(spec):
    # flatten() keeps opaque constants by reference. Comparing them may
    # invoke user equality or miss an in-place update (e.g. a NumPy array).
    if spec[0] == "constant":
        return type(spec[1]) in _SCALAR_TYPES
    if spec[0] == "tensor":
        return True
    if spec[0] == "dict" and any(type(key) not in _SCALAR_TYPES for key in spec[2]):
        return False
    return all(_static_spec(child) for child in spec[-1])


def _buffer_signature(slots, device):
    """Only read-only, versioned device storage can be bound to a recording.

    _step_guarded_storage_version rejects unfinished, foreign and externally
    writable storage. Keep no strong references to modules in the site cache.
    """
    entries = []
    for owner, name, key, buf in slots:
        try:
            current = _read_slot(owner, name)
        except KeyError:
            return None
        if (current is not buf or buf.requires_grad or _unsafe(buf)
                or not buf.numel() or not buf.placement_backend
                or buf.device_id not in (-1, device)):
            return None
        version = buf._step_guarded_storage_version()
        if not version or version[0] != key:
            return None
        entries.append((id(owner), name, tuple(version), _meta(buf)))
    return tuple(entries)


def _site(ctx):
    c = ctx.capture
    amp = ctx.amp_flags["amp_reg"]
    if (
        not jt.flags.use_cuda
        or not jt.compiler.is_cuda
        or not jt.flags.auto_graph_replay
        or jt.flags.keep_graph
        or active()
        or jt.core.graph_capture_active()
        or jt.core._state_capture_active()
        # Staged masks compare FP32 draws. Eager random() rounds first here.
        or (amp & amp_flags.array_prefer and not amp & amp_flags.prefer32
            and amp & (amp_flags.prefer16 | amp_flags.prefer_bfloat16))
        or not ctx.preserve_rng_state
        or jt.core._cuda_user_stream_get_current(jt.current_device())
        or c.attr_slots
        or not c.slots
    ):
        return
    f = c.function
    bound = ()
    if isinstance(f, functools.partial):
        bound = flatten((f.args, f.keywords), [], dict(c.memo))
        f = f.func
    module = f if isinstance(f, Module) else getattr(f, "__self__", None)
    if not isinstance(module, Module) or not _training(module):
        return
    if not _static_spec(c.spec) or (bound and not _static_spec(bound)):
        return
    modules = []
    for m in c.modules:
        if Module._has_hooks(m) or _unsafe(m) or not _training(m):
            return
        # Replay skips Python, so changing a scalar such as a dropout
        # probability or residual scale must invalidate both recordings.
        scalars = tuple(
            (name, type(value), value) for name, value in m.__dict__.items()
            if type(value) in _SCALAR_TYPES
        )
        modules.append((id(m), scalars))
    device = jt.current_device()
    buffers = _buffer_signature(c.buffer_slots, device)
    if buffers is None:
        # A freshly replaced buffer can still be lazy. Discard both plans
        # immediately without forcing its allocation or retaining old storage.
        previous = _sites.get(module)
        if previous is not None:
            previous.plans.clear()
        return
    params = {key for _, _, key in c.slots}
    if any(
        _unsafe(v)
        or not v.numel()
        or v.placement_backend == 0
        or v.device_id not in (-1, device)
        for v in c.values
    ):
        return
    moving = [i for i, v in enumerate(c.values) if v.id not in params]
    if not moving or any(not c.values[i]._storage_is_contiguous() for i in moving):
        return
    signature = (
        getattr(f, "__func__", type(module)),
        getattr(f, "__name__", None),
        c.spec,
        bound,
        device, tuple(modules),
        tuple((id(owner), name, key) for owner, name, key in c.slots),
        tuple(map(_meta, c.values)),
        tuple(ctx.amp_flags.items()),
    )
    site = _sites.get(module)
    if site is None or site.signature != signature or site.buffers != buffers:
        _sites[module] = _Site(signature, moving, buffers)
        return
    return site


class _Site:
    def __init__(self, signature, moving, buffers):
        self.buffers = buffers
        self.signature = signature
        self.moving = moving
        self.plans = {}


class _StagingSlot:
    """Weak cache entry shared by the plans using a non-weakrefable native Var."""

    __slots__ = ("var", "__weakref__")

    def __init__(self, var):
        self.var = var


class _Arena:
    def __init__(self):
        # Recordings share scratch only. Staging lives in the ordinary allocator
        # and the caller receives a fresh snapshot before another launch.
        self.pool = _GraphPool()
        self.buffers = weakref.WeakValueDictionary()

    def staging(self, role, i, v, slots=None):
        key = (role, i, _meta(v))
        slot = self.buffers.get(key)
        if slot is None:
            with jt.flag_scope(keep_graph=0):
                slot = _StagingSlot(_empty_like(v))
            slot.var._mark_capture_dynamic()
            self.buffers[key] = slot
        # Only plans pin cache entries. Standalone callers own the Var directly.
        if slots is not None:
            slots.append(slot)
        return slot.var


class _MaskBatch:
    """Refresh staged masks from one contiguous piece of the eager cuRAND stream.

    Uniform float draws consume exactly numel positions, including odd sizes.
    Bind the existing mask storage as CodeOp outputs. Only the float draw is
    temporary, and no comparison result needs a second device copy.
    """

    def __init__(self, draws):
        self.buffers = [buf for buf, _, _ in draws]
        self.size = 0
        arguments = []
        params = []
        branches = []
        for i, (buf, _, prob) in enumerate(draws):
            params.append(f"bool* dst{i}")
            arguments.append(f"out{i}_p")
            start = self.size
            self.size += buf.numel()
            branches.append(
                f"if (i < {self.size}) {{ dst{i}[i - {start}] = x[i] > {float(prob):.17e}f; return; }}"
            )
        self.header = f"""
        __global__ void checkpoint_keep(const float* x, {', '.join(params)}) {{
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            {' '.join(branches)}
        }}
        """
        self.source = f"""
        checkpoint_keep<<<{(self.size + 255) // 256}, 256>>>(in0_p, {', '.join(arguments)});
        """

    def refresh(self):
        from jittor._core.var import ops

        uniform = ops.random((self.size,), "float32", "uniform", None)
        masks = jt.code([uniform], self.buffers, cuda_header=self.header, cuda_src=self.source)
        jt.sync(masks, False, False)


def _physical_staging_base(root, buffers):
    # Tensor.data has an independent version but shares bytes. Staging is
    # dense, so the first element of any nonempty alias falls in its range.
    # Unlike raw_ptr, _mem_ptr_now neither migrates nor marks storage exposed.
    ptr = root._mem_ptr_now
    if not ptr:
        return None
    for buf in buffers:
        start = buf._mem_ptr_now
        if (start and 0 <= ptr - start < buf.numel() * _element_size(buf.dtype)
                and buf.device_id == root.device_id and buf.location() == root.location()):
            return buf
    return None


def _typed_staging_base(base, root):
    """Expose the complete, aligned prefix of a private copy in the view's dtype."""
    if base.dtype == root.dtype:
        return base
    # Complex storage can only be reinterpreted through real component pairs.
    if str(_native_dtype(base)) in ("complex64", "complex128"):
        base = jt.nn.view_as_real(base)
        if base.dtype == root.dtype:
            return base
    source_size = _element_size(base.dtype)
    target_size = _element_size(root.dtype)
    count, remainder = divmod(base.numel() * source_size, target_size)
    if remainder:
        # A wider dtype view may cover only a slice of the staging allocation.
        prefix = count * target_size // source_size
        base = base._strided_view((prefix,), (1,), 0)
    dtype = str(_native_dtype(root))
    if dtype in ("complex64", "complex128"):
        real = "float32" if dtype == "complex64" else "float64"
        return jt.nn.view_as_complex(jt.reinterpret_view(base, (count, 2), real))
    return jt.reinterpret_view(base, (count,), dtype)


class _Plan:
    def __init__(self, values):
        device = jt.current_device()
        self.device = device
        self.arena = _arenas.get(device)
        if self.arena is None:
            self.arena = _arenas[device] = _Arena()
        self._staging_slots = []
        self.inputs = [self._stage("input", i, v) for i, v in enumerate(values)]
        self.handle = 0
        self.replays = 0

    def _stage(self, role, i, v):
        return self.arena.staging(role, i, v, self._staging_slots)

    def record(self, outputs):
        if self.handle:
            raise RuntimeError("checkpoint plan already recorded")
        core = jt.core
        self.indices = [i for i, v in enumerate(outputs) if v is not None]
        roots = [_dense(outputs[i]) for i in self.indices]
        if core.graph_host_work(roots):
            return
        self.out = [self._stage("out", i, v) for i, v in enumerate(roots)]
        with _pool_scope(self.arena.pool, allocate=True):
            jt.sync(roots, False, False)
            if any(v.is_finished for v in roots) or not core.graph_capture_begin():
                return
            completed = False
            try:
                jt.sync(roots, False, False)
                for buf, v in zip(self.out, roots):
                    buf._copy_into(v, False)
                completed = True
            finally:
                handle = core.graph_capture_end()
                if handle and not completed:
                    core.graph_release(handle)
            if not handle:
                return
            weakref.finalize(self, core.graph_release, handle)
            self.handle = handle
            core.graph_bind_leaves(self.handle, roots)
        self.count = len(outputs)
        # Bound kernel arguments and temporary storage for very large modules.
        self.batch = None
        if 1 < len(self.draws) <= 32 and 0 < sum(v.numel() for v, _, _ in self.draws) <= 1 << 24:
            self.batch = _MaskBatch(self.draws)

    def fallback_outputs(self, roots):
        jt.sync([v for v in roots if v is not None], False, False)
        # A rejected recording can still return views of shared inputs or
        # masks. Copy each affected base once so sibling views stay aliases.
        staging = {v._saved_storage_version()[1]: v for v in self.inputs}
        staging.update((v._saved_storage_version()[1], v) for v, _, _ in self.draws)
        copies = {}
        aliases = {}
        result = list(roots)
        for i, root in enumerate(roots):
            if root is None:
                continue
            key = root._saved_storage_version()[1]
            base = staging.get(key)
            if base is None:
                base = _physical_staging_base(root, staging.values())
                if base is None:
                    continue
            if base.id not in copies:
                copies[base.id] = _empty_like(base)
                copies[base.id]._copy_into(base, False)
            private = copies[base.id]
            offset = root._storage_offset()
            if key not in staging:
                if key not in aliases:
                    aliases[key] = private._storage_data_alias()
                private = aliases[key]
                offset = (root._mem_ptr_now - base._mem_ptr_now) // _element_size(root.dtype)
            private = _typed_staging_base(private, root)
            view = private._strided_view(root.shape, root._storage_strides(), offset)
            view.sync(False, False)
            if root.requires_grad:
                view.start_grad()
            result[i] = view
        return result

    def launch(self):
        jt.core.graph_launch(self.handle)
        result = [None] * self.count
        for i, buf in zip(self.indices, self.out):
            v = jt.core._try_snapshot_cuda_step_output(buf, False, False)
            if v is None:
                v = _empty_like(buf)
                v._copy_into(buf, False)
            result[i] = v
        self.replays += 1
        return result


def run(ctx, grads=None):
    from jittor._core.var import _checkpoint_draw, ops
    from jittor.autograd.checkpoint import _make_detached_leaves

    site = ctx.site
    backward = grads is not None
    values = ctx.capture.values
    sources = [values[i] for i in site.moving]
    if backward:
        forward = site.plans.get(False)
        if (not forward or forward.device != jt.current_device()
                or active() or jt.core.graph_capture_active() or jt.core._state_capture_active()
                or jt.core._cuda_user_stream_get_current(forward.device)):
            return
        # A forward may be waiting for backward when the live buffer
        # changes. Eager rematerialization still owns the original snapshot.
        if site.buffers and _buffer_signature(ctx.capture.buffer_slots, forward.device) != site.buffers:
            return
        sources.extend(v for v in grads if v is not None)
    sig = tuple(_meta(v) if v is not None else None for v in grads or ())
    plan = site.plans.get(backward)
    if backward in site.plans and plan is None:
        return
    if plan is not None and (sig != plan.sig or jt.core.graph_leaves_moved(plan.handle)):
        site.plans[backward] = None
        if not backward:
            # Backward replay requires a live forward recording.
            site.plans[True] = None
        return
    if plan is None:
        jt.sync(values, False, False)
        plan = _Plan(sources)
        plan.sig = sig
        plan.draws = []
    with _pool_scope(plan.arena.pool), jt.no_grad():
        for dst, src in zip(plan.inputs, sources):
            dst._copy_into(src, not src.is_finished)
        if plan.handle:
            if plan.batch is not None:
                plan.batch.refresh()
            else:
                for dst, shape, prob in plan.draws:
                    dst._copy_into(ops.random(shape, "float32", "uniform", None) > prob)
            if not backward:
                ctx.output_spec, ctx.output_diff, ctx.output_meta = plan.meta
            return plan.launch()

        # Keep the actual mask outside the graph. Regenerate it from the
        # checkpoint RNG cursor on both forward and rematerialization.
        def draw(shape, prob):
            with jt.flag_scope(keep_graph=0):
                v = ops.random(shape, "float32", "uniform", None) > prob
                buf = plan._stage("draw", len(plan.draws), v)
                with jt.no_grad():
                    buf._copy_into(v)
            plan.draws.append((buf, tuple(shape), prob))
            return buf

        leaves = _make_detached_leaves(ctx.capture, ctx.needs_grad)
        for i, v in zip(site.moving, plan.inputs):
            leaf = v.detach()
            leaf.start_grad() if ctx.needs_grad[i] else leaf.stop_grad()
            leaves[i] = leaf
        before = jt.core._host_readback_count()
        with (
            jt.flag_scope(keep_graph=2, auto_flush_ops=0, async_flush_ops=0),
            _capture_barriers() as barriers,
        ):
            token = _checkpoint_draw.set(draw)
            try:
                if backward:
                    inputs = iter(plan.inputs[len(site.moving) :])
                    g = tuple(next(inputs) if v is not None else None for v in grads)
                    roots = ctx._vjp(leaves, g)
                else:
                    roots = ctx._forward(leaves)
                    plan.meta = ctx.output_spec, ctx.output_diff, ctx.output_meta
            finally:
                _checkpoint_draw.reset(token)
            # Snapshots are dense. Preserve the caller-visible layout of views.
            if (not barriers and before == jt.core._host_readback_count()
                    and (backward or all(v._storage_is_contiguous() for v in roots))
                    and (not site.buffers or
                         _buffer_signature(ctx.capture.buffer_slots, plan.device) == site.buffers)):
                plan.record(roots)

        site.plans[backward] = plan if plan.handle else None
        if plan.handle:
            return plan.launch()
        return plan.fallback_outputs(roots)
