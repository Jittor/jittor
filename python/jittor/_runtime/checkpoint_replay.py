"""CUDA Graphs for static, pure checkpoint modules."""

import functools
import weakref

import jittor as jt
from jittor._core.module import Module
from jittor._core.var import amp_flags
from jittor._runtime.graph_replay import _capture_barriers, _empty_like, _dense, _training
from jittor._runtime.step_capture import _GraphPool, _pool_scope, active
from jittor.autograd._checkpoint_capture import flatten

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
        or c.buffer_slots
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
    if site is None or site.signature != signature:
        _sites[module] = _Site(signature, moving)
        return
    return site


class _Site:
    def __init__(self, signature, moving):
        self.signature = signature
        self.moving = moving
        self.plans = {}


class _Arena:
    def __init__(self):
        # Recordings share scratch only. Staging lives in the ordinary allocator
        # and the caller receives a fresh snapshot before another launch.
        self.pool = _GraphPool()
        self.buffers = weakref.WeakValueDictionary()

    def staging(self, role, i, v):
        key = (role, i, _meta(v))
        buf = self.buffers.get(key)
        if buf is None:
            with jt.flag_scope(keep_graph=0):
                buf = self.buffers[key] = _empty_like(v)
            buf._mark_capture_dynamic()
        return buf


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


class _Plan:
    def __init__(self, values):
        device = jt.current_device()
        self.device = device
        self.arena = _arenas.get(device)
        if self.arena is None:
            self.arena = _arenas[device] = _Arena()
        self.inputs = [self.arena.staging("input", i, v) for i, v in enumerate(values)]
        self.handle = 0
        self.replays = 0

    def record(self, outputs):
        core = jt.core
        self.indices = [i for i, v in enumerate(outputs) if v is not None]
        roots = [_dense(outputs[i]) for i in self.indices]
        if core.graph_host_work(roots):
            return
        self.out = [self.arena.staging("out", i, v) for i, v in enumerate(roots)]
        with _pool_scope(self.arena.pool, allocate=True):
            jt.sync(roots, False, False)
            if any(v.is_finished for v in roots) or not core.graph_capture_begin():
                return
            try:
                jt.sync(roots, False, False)
                for buf, v in zip(self.out, roots):
                    buf._copy_into(v, False)
            finally:
                self.handle = core.graph_capture_end()
            if not self.handle:
                return
            weakref.finalize(self, core.graph_release, self.handle)
            core.graph_bind_leaves(self.handle, roots)
        self.count = len(outputs)
        # Bound kernel arguments and temporary storage for very large modules.
        self.batch = None
        if 1 < len(self.draws) <= 32 and 0 < sum(v.numel() for v, _, _ in self.draws) <= 1 << 24:
            self.batch = _MaskBatch(self.draws)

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
        sources.extend(v for v in grads if v is not None)
    sig = tuple(_meta(v) if v is not None else None for v in grads or ())
    plan = site.plans.get(backward)
    if backward in site.plans and plan is None:
        return
    if plan is not None and (sig != plan.sig or jt.core.graph_leaves_moved(plan.handle)):
        site.plans[backward] = None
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
                buf = plan.arena.staging("draw", len(plan.draws), v)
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
                    and (backward or all(v._storage_is_contiguous() for v in roots))):
                plan.record(roots)

        site.plans[backward] = plan if plan.handle else None
        if plan.handle:
            return plan.launch()
        jt.sync([v for v in roots if v is not None], False, False)
        return roots
