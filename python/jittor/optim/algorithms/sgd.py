"""Stochastic gradient descent optimizer."""

from functools import lru_cache
from operator import attrgetter

import jittor as jt

from ..._core.dtypes import dtype_name
from ..._runtime.dispatch import dispatch_context, register_kernel, select_kernel

from ..base import (
    Optimizer,
    _EFFECTIVE_DEVICE_FAST,
    _OPTIM_PARAMS_PLAIN,
    _OPTIM_STATE_BUFFERS_ALIGNED,
    _effective_device,
    _grad_matches_param,
    _normalize_param_group,
    _param_requires_grad,
    _state_buffer,
    _update_many_preserve_dtype,
    _update_preserve_dtype,
)

#: Per-parameter list, parallel to ``params``: whether that parameter's
#: momentum buffer has had its first real update. It rides along in the
#: param-group dict, so native ``state_dict``/``load_state_dict`` carry it.
MOMENTUM_INITIALIZED = "momentum_initialized"


def momentum_initialized_flags(pg):
    """The group's first-touch flags, created (all False) and kept aligned.

    The first momentum update of a buffer is a property of that buffer, not
    of the optimizer or the param group: a parameter unfrozen late, one that
    had no gradient in earlier steps, or any parameter when momentum is
    switched on mid-training all reach their first momentum update after the
    group has already stepped. Keying the seeding on the group's step count
    sent those buffers through the dampened recurrence from zero.
    """
    params = pg.get("params", [])
    flags = pg.get(MOMENTUM_INITIALIZED)
    if not isinstance(flags, list):
        flags = pg[MOMENTUM_INITIALIZED] = [False] * len(params)
    while len(flags) < len(params):
        flags.append(False)
    del flags[len(params) :]
    return flags


def _torch_scaled_product(value, alpha):
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        coefficient = jt.array(alpha, dtype="float32").stop_grad()
        return (value.float32() * coefficient).cast(value.dtype).stop_fuse()


def _torch_scaled_add(value, other, alpha, *, round_alpha=False):
    """Scaled add with one output cast; optionally round alpha to the tensor dtype."""
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        coefficient = jt.array(alpha, dtype="float32").stop_grad()
        if round_alpha:
            coefficient = coefficient.cast(value.dtype).float32().stop_grad()
        return (value.float32() + other.float32() * coefficient).cast(value.dtype).stop_fuse()


def sgd_update(
    param,
    grad,
    velocity,
    *,
    lr,
    momentum=0,
    weight_decay=0,
    dampening=0,
    nesterov=False,
    maximize=False,
    momentum_initialized=False,
    torch_math=False,
):
    """Native SGD arithmetic shared by full parameters and FSDP shards.

    ``momentum_initialized`` says whether ``velocity`` already holds a
    momentum buffer (see ``momentum_initialized_flags``). Dampening is a
    PyTorch "dampening for momentum" knob -- meaningless without momentum, so
    it must not scale the update when momentum is off. And momentum's buffer
    is *seeded* from the raw gradient on its first real touch, not folded
    into the zero-initialized buffer via the dampened recurrence: that
    recurrence is only correct from the second update onward. The caller
    marks the buffer initialized after any update that used momentum.

    ``torch_math`` selects single-rounding CUDA float16/bfloat16 updates. It
    does not change native defaults, CPU arithmetic or float32 fused kernels.
    """
    if maximize:
        grad = -grad
    backend = dispatch_context(param).backend
    cpu_bfloat16 = dtype_name(param.dtype) == "bfloat16" and backend == "cpu"
    low_precision = cpu_bfloat16 or (
        torch_math and dtype_name(param.dtype) in ("float16", "bfloat16") and backend == "cuda"
    )
    dp = (
        grad
        if weight_decay == 0
        else _torch_scaled_add(grad, param, weight_decay, round_alpha=cpu_bfloat16)
        if low_precision
        else param * weight_decay + grad
    )
    # Without momentum torch.optim.SGD neither reads nor writes the buffer,
    # whatever `nesterov` says: pausing momentum keeps it for the resume.
    if momentum == 0:
        return (
            _torch_scaled_add(param, dp, -lr, round_alpha=cpu_bfloat16)
            if low_precision
            else param - dp * lr
        )
    if not momentum_initialized:
        _update_preserve_dtype(velocity, dp)
    else:
        if low_precision:
            previous = _torch_scaled_product(velocity, momentum)
            _update_preserve_dtype(
                velocity,
                _torch_scaled_add(previous, dp, 1 - dampening, round_alpha=cpu_bfloat16),
            )
        else:
            _update_preserve_dtype(velocity, momentum * velocity + dp * (1 - dampening))
    if low_precision:
        direction = (
            _torch_scaled_add(dp, velocity, momentum, round_alpha=cpu_bfloat16)
            if nesterov
            else velocity
        )
        return _torch_scaled_add(param, direction, -lr, round_alpha=cpu_bfloat16)
    return param - (dp + momentum * velocity if nesterov else velocity) * lr


def _momentum_buffer(param):
    """A real, contiguous zero buffer.

    `jt.zeros` is a broadcast of a scalar and carries no storage of its own,
    which the fused optimizer kernels reject: they write their inputs in place
    and so require contiguous storage. Paying one materialisation at
    construction keeps the hot path free of the copy.

    It is also built on the *parameter's* device rather than the ambient one
    (`_state_buffer` -> `zeros_like`): an optimizer created for a model that
    is already on cuda:1 used to put its velocity on cuda:0 and fail in the
    fused kernel on the first step.
    """
    return _state_buffer(param).contiguous().stop_grad()


_FUSED_SGD_ACL_FN = None


def _get_fused_sgd_acl():
    global _FUSED_SGD_ACL_FN
    if _FUSED_SGD_ACL_FN is None:
        from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl
        _FUSED_SGD_ACL_FN = fused_sgd_acl
    return _FUSED_SGD_ACL_FN


def _acl_fused_sgd_updates(entries, lr, momentum, weight_decay, dampening, nesterov, step=1):
    """One op for the whole parameter list.

    The portable update is five elementwise passes per parameter, and on ACL
    every pass is its own graph node and its own launch, so the optimizer --
    not the model -- was the bulk of a training step.
    """
    fused_sgd_acl = _get_fused_sgd_acl()

    parameters = [entry[0] for entry in entries]
    gradients = [entry[1] for entry in entries]
    velocities = [entry[2] for entry in entries]
    new_parameters, new_velocities = fused_sgd_acl(
        parameters, velocities, gradients, lr, momentum, weight_decay, dampening, nesterov, step
    )
    return list(zip(new_parameters, new_velocities))


# float32 only: the ACL runner hands the CANN foreach operators their
# coefficients as float32 device scalars, which is the pairing those kernels
# accept for float32 and bfloat16 parameters but not for float16. Restricting
# the registration is what makes an unsupported dtype fall back to the portable
# update instead of failing, and bfloat16 stays out until its parity with the
# portable update is measured rather than assumed.
register_kernel("optim.sgd_fused", "acl", _acl_fused_sgd_updates, dtypes=("float32",))


_sgd_address = attrgetter("_mem_ptr_now")
_sgd_nbytes = attrgetter("nbytes")


def _supports_sgd_storage(tensors):
    """Check the flat (parameter, gradient, velocity) list without materializing it."""
    if not tensors or len(tensors) % 3 or not all(map(jt.core.Var._storage_is_contiguous, tensors)):
        return False
    addresses = tuple(map(_sgd_address, tensors))
    if 0 in addresses:
        pending = {}
        for i, start in enumerate(addresses):
            if start:
                continue
            # Pending views may acquire aliases on execution. Never sync to find out.
            value = tensors[i]
            if value._producer_is_view() or value._has_view_provenance():
                return False
            node = value.var_ptr
            writable = i % 3 != 1
            if node in pending and (writable or pending[node]):
                return False
            pending[node] = writable
        sizes = tuple(t.nbytes if start else 0 for start, t in zip(addresses, tensors))
    else:
        sizes = tuple(map(_sgd_nbytes, tensors))
    return _sgd_regions_disjoint(addresses, sizes)


@lru_cache(maxsize=8)
def _sgd_regions_disjoint(addresses, sizes):
    # Recheck addresses and byte lengths every step. Only the sort is reused,
    # without retaining any Var or relying on holder identities across updates.
    regions = [(start, start + sizes[i], i % 3 != 1)
               for i, start in enumerate(addresses) if start and sizes[i]]
    # Multiple gradients can share bytes. A writer must be disjoint from both
    # other writers and all readers, including those in another launch chunk.
    read_end = write_end = 0
    regions.sort()
    for start, end, writable in regions:
        if start < write_end or (writable and start < read_end):
            return False
        if writable:
            write_end = end
        elif end > read_end:
            read_end = end
    return True


def _supports_fused_sgd_cpu(tensors, *args, **kwargs):
    cls = jt.core.Var
    if not tensors or len(tensors) % 3 or not all(isinstance(t, cls) for t in tensors):
        return False
    dtype = (getattr(cls, "_frontend_native_dtype", None) or cls.__dict__["dtype"]).__get__
    f32, f64 = jt.core.NanoString("float32"), jt.core.NanoString("float64")
    for i in range(0, len(tensors), 3):
        dt = dtype(tensors[i])
        if ((dt != f32 and dt != f64)
                or dtype(tensors[i + 1]) != dt or dtype(tensors[i + 2]) != dt):
            return False
    return _supports_sgd_storage(tensors)


def _sgd_rate_disjoint(tensors, lr):
    """The rate is read by every block, including after other blocks write."""
    start = lr._mem_ptr_now
    if not start:
        # A pending view has no reliable byte range yet. Do not force a sync.
        if lr._producer_is_view() or lr._has_view_provenance():
            return False
        node = lr.var_ptr
        return all(t.var_ptr != node for i, t in enumerate(tensors) if i % 3 != 1)

    end = start + lr.nbytes
    for i, tensor in enumerate(tensors):
        if i % 3 == 1:  # Gradients and the rate are both read-only.
            continue
        other = tensor._mem_ptr_now
        if other and other < end and start < other + tensor.nbytes:
            return False
    return True


def _sgd_dispatchable(tensors, lr):
    # An unplaced Var follows the runtime device, even when staged on the host.
    device = _EFFECTIVE_DEVICE_FAST or _effective_device
    if len(set(map(device, tensors))) != 1:
        return False
    return not isinstance(lr, jt.Var) or (
        lr.numel() == 1 and dtype_name(lr.dtype) == "float32"
        and device(lr) == device(tensors[0]) and _sgd_rate_disjoint(tensors, lr)
    )


def _sgd_rate_key(rate):
    # update() rebinds the holder. Writes into the same Var stay live on replay.
    return (id(rate), rate.var_ptr) if isinstance(rate, jt.Var) else rate


def _fused_sgd_cpu(entries, lr, momentum, weight_decay, dampening, nesterov, step=1, maximize=False):
    live = [lr] if isinstance(lr, jt.Var) else []
    params = [e[0] for e in entries]
    grads = [e[1] for e in entries]
    vels = [e[2] for e in entries]
    outs = jt.fused_sgd(
        params,
        vels,
        grads,
        0.0 if live else float(lr),
        float(momentum),
        float(weight_decay),
        float(dampening),
        bool(nesterov),
        bool(maximize),
        bool(step <= 1),
        live,
    )
    plain = momentum == 0
    return list(zip(outs[: len(entries)], vels if plain else outs[len(entries) :]))


_fused_sgd_cpu.accepts_live_lr = True
_fused_sgd_cpu.supports_maximize = True
register_kernel(
    "optim.sgd_fused",
    "cpu",
    _fused_sgd_cpu,
    dtypes=("float32", "float64"),
    supports=_supports_fused_sgd_cpu,
)

# Registers the CUDA entry for the same operator. Imported for its side effect
# and last, so that a build without the CUDA kernels still gets the ACL one.
from jittor.backends.cuda.kernels.optim import fused_sgd_cuda as _fused_sgd_cuda  # noqa: E402,F401


class SGD(Optimizer):
    """SGD Optimizer.

    Example::

        optimizer = nn.SGD(model.parameters(), lr, momentum=0.9)
        optimizer.step(loss)
    """

    def __init__(
        self,
        params,
        lr,
        momentum=0,
        weight_decay=0,
        dampening=0,
        nesterov=False,
        fused=None,
        torch_math=False,
        maximize=False,
    ):
        super().__init__(params, lr)
        # None lets the backend select a supported fused update. False opts out.
        self.fused = fused
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.dampening = dampening
        self.nesterov = nesterov
        self.maximize = bool(maximize)
        # Explicit frontend precision policy; native SGD keeps its historical
        # expression and fused-kernel selection unless requested by a caller.
        self.torch_math = torch_math

        # initialize required arguments
        for pg in self.param_groups:
            pg.setdefault("maximize", self.maximize)
            values = pg["values"] = []
            for p in pg["params"]:
                values.append(_momentum_buffer(p))
            pg[MOMENTUM_INITIALIZED] = [False] * len(pg["params"])

    def add_param_group(self, group):
        _normalize_param_group(group)
        self._apply_group_defaults(group)
        group.setdefault("maximize", self.maximize)
        values = group["values"] = []
        for p in group["params"]:
            values.append(_momentum_buffer(p))
        group[MOMENTUM_INITIALIZED] = [False] * len(group["params"])
        self.param_groups.append(group)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        defaults = state.get("defaults") if isinstance(state, dict) else None
        if not isinstance(defaults, dict):
            # Not the native layout (e.g. a torch-format dict under the
            # compatibility layer, which sets the flags from its own state).
            return
        saved_groups = defaults.get("param_groups") or []
        for pg, saved in zip(self.param_groups, saved_groups):
            if MOMENTUM_INITIALIZED in saved:
                momentum_initialized_flags(pg)
                continue
            # A state written before the per-buffer flags existed. It cannot
            # say which buffers were ever touched (a zero buffer may be
            # untouched or a legitimate result), so resume exactly as the
            # writing version would have: it seeded only when the group's
            # own step counter was about to reach 1 (``n_step`` saved as 0),
            # and before ``n_step`` existed it never seeded at all.
            legacy = int(saved.get("n_step", 1)) >= 1
            pg[MOMENTUM_INITIALIZED] = [legacy] * len(pg.get("params", []))

    def step(self, loss=None, retain_graph=False):
        from jittor._runtime import step_capture

        self.pre_step(loss, retain_graph=retain_graph)
        jt.flags.node_order = 1
        for pg in self.param_groups:
            # Counts optimizer steps (not backward calls), like Adam's own
            # bias-correction counter (Optimizer._advance_step_count). Kept for
            # state compatibility; whether a buffer's update is its first is
            # decided per parameter by `initialized` below, not by this count.
            # Nothing reads it into the update, so unlike
            # `_advance_step_count` it does not refuse step capture.
            pg["n_step"] = int(pg.get("n_step", 0)) + 1
            initialized = momentum_initialized_flags(pg)
            # get arguments from each param_groups
            lr = pg.get("lr", self.lr)
            momentum = pg.get("momentum", self.momentum)
            weight_decay = pg.get("weight_decay", self.weight_decay)
            dampening = pg.get("dampening", self.dampening)
            nesterov = pg.get("nesterov", self.nesterov)
            maximize = bool(pg.get("maximize", getattr(self, "maximize", False)))

            # optimize main body
            # Without momentum the velocity buffer holds nothing the step needs:
            # `v` comes out equal to `dp` and is read back only to be scaled by
            # lr. Keeping it costs a full write and read of every parameter, and
            # this is the default configuration -- on a ViT training step the
            # fused update kernel was 17% of the whole step, against 6% for the
            # same update in PyTorch. `v` is then left at whatever it held;
            # turning momentum on later resumes from zeros, which is what this
            # optimizer has always started from.
            # A parameter the loss never reached is skipped outright, as
            # torch.optim.SGD skips a None .grad: no weight decay, and no
            # momentum buffer seeded from a zero that was never a gradient.
            absent = getattr(self, "_absent_grads", ())
            grads = pg.get("grads")
            if not grads:
                continue
            params = pg["params"]
            velocities = pg["values"]
            # In a dense native group the batched checks already establish Var
            # types, trainability and per-triplet placement. Still check shapes.
            plain_group = (
                not absent and _OPTIM_PARAMS_PLAIN is not None
                and _OPTIM_STATE_BUFFERS_ALIGNED is not None
                and _OPTIM_PARAMS_PLAIN(params, jt.Var, True)
                and _OPTIM_PARAMS_PLAIN(grads, jt.Var, False)
                and _OPTIM_STATE_BUFFERS_ALIGNED(params, [grads, velocities], jt.Var)
                and all(p.shape == g.shape for p, g in zip(params, grads))
            )
            if plain_group:
                active_index = range(len(params))
                active = list(zip(params, grads, velocities))
            else:
                active_index = [
                    i
                    for i, (p, g) in enumerate(zip(params, grads))
                    if _param_requires_grad(p) and _grad_matches_param(p, g) and id(p) not in absent
                ]
                active = [(params[i], grads[i], velocities[i]) for i in active_index]
            if not active_index:
                continue
            uses_momentum = momentum != 0
            if not uses_momentum:
                # Dampening only scales momentum's recurrence. The fused ACL
                # kernel applied it to the plain update as well.
                dampening = 0
            fused = None
            requested_fused = pg.get("fused", getattr(self, "fused", None))
            requested_foreach = pg.get("foreach", getattr(self, "foreach", None))
            # Torch checks the constructor defaults, but a per-group override
            # may request both. In that case the fused path takes precedence.
            if requested_fused and requested_foreach and not self.torch_math:
                raise RuntimeError("`fused` and `foreach` cannot be `True` together.")
            if requested_fused is not False and (
                requested_fused is True or requested_foreach is not False
            ):
                # Momentum-free is considered too. That shortcut is a single
                # pass, but it is a single pass *per parameter*: two elementwise
                # ops and a holder rebind, 96 times for an 8-layer transformer,
                # which measured 1.11 ms of a 7.41 ms training step. A fused
                # kernel does the whole list in one launch, which is what
                # PyTorch's `foreach` SGD does.
                # Dispatch on everything the kernel reads. Under AMP, even
                # float32 parameters can have float16 gradients.
                fused_vars = [var for item in active for var in item]
                if ((plain_group or all(isinstance(var, jt.Var) for var in fused_vars))
                        and _sgd_dispatchable(fused_vars, lr)):
                    fused = select_kernel("optim.sgd_fused", fused_vars)
                    # ACL and older overrides only implement minimization.
                    if maximize and getattr(fused, "supports_maximize", False) is not True:
                        fused = None
            if fused is not None:
                rate = lr
                if step_capture.active():
                    def read_lr(pg=pg):
                        return pg.get("lr", self.lr)

                    def frozen(pg=pg):
                        return (pg.get("momentum", self.momentum),
                                pg.get("weight_decay", self.weight_decay),
                                pg.get("dampening", self.dampening),
                                pg.get("nesterov", self.nesterov),
                                bool(pg.get("maximize", getattr(self, "maximize", False))))

                    # The live scalar slot is float32. Retain a double rate
                    # verbatim and recapture if the scheduler changes it.
                    if isinstance(rate, jt.Var):
                        step_capture.guard(frozen)
                        step_capture.guard(lambda read=read_lr: _sgd_rate_key(read()))
                    elif any(dtype_name(p.dtype) == "float64" for p, _, _ in active):
                        step_capture.guard(frozen)
                        step_capture.guard(read_lr)
                    else:
                        rate = step_capture.live_rate(fused, read_lr, frozen)
                # The fused kernels take one first-step switch per launch, so
                # buffers seeding now and buffers continuing their recurrence
                # go in separate launches (`step` 1 and 2). Without momentum
                # the switch is unused and the list stays one launch.
                if not uses_momentum:
                    batches = ((1, active),)
                elif all(initialized):
                    batches = ((2, active),)
                else:
                    first, continuing = [], []
                    for i, entry in zip(active_index, active):
                        (continuing if initialized[i] else first).append(entry)
                    batches = ((1, first), (2, continuing))
                for step, entries in batches:
                    if not entries:
                        continue
                    if (
                        fused is _acl_fused_sgd_updates
                        and len(entries) == len(pg["params"])
                        and type(rate) in (float, int)
                    ):
                        params_b = pg["params"]
                        grads_b = pg["grads"]
                        vels_b = pg["values"]
                        new_params, new_vels = _get_fused_sgd_acl()(
                            params_b, vels_b, grads_b, rate, momentum, weight_decay, dampening, nesterov, step
                        )
                        if momentum != 0:
                            _update_many_preserve_dtype(vels_b, new_vels)
                        _update_many_preserve_dtype(params_b, new_params)
                        continue
                    if maximize:
                        updates = fused(entries, rate, momentum, weight_decay, dampening,
                                        nesterov, step, maximize=True)
                    else:
                        updates = fused(entries, rate, momentum, weight_decay, dampening,
                                        nesterov, step)
                    targets = []
                    values = []
                    for (p, _, v), (new_p, new_v) in zip(entries, updates):
                        # Without momentum the velocity buffer holds nothing
                        # the step needs, and a kernel that keeps it updates it
                        # in place, so it is handed back as the same Var:
                        # rebinding it would be a holder write per parameter
                        # for no reason.
                        if new_v is not v:
                            targets.append(v)
                            values.append(new_v)
                        targets.append(p)
                        values.append(new_p)
                    _update_many_preserve_dtype(targets, values)
            else:
                # Baked into the graph as numbers; a captured step re-captures
                # when they change.
                step_capture.guard(
                    lambda pg=pg: (
                        _sgd_rate_key(pg.get("lr", self.lr)),
                        pg.get("momentum", self.momentum),
                        pg.get("weight_decay", self.weight_decay),
                        pg.get("dampening", self.dampening),
                        pg.get("nesterov", self.nesterov),
                        bool(pg.get("maximize", getattr(self, "maximize", False))),
                        self.torch_math,
                    )
                )
                for i, (p, g, v) in zip(active_index, active):
                    # `p * 0 + g` is a whole extra pass over the parameter.
                    _update_preserve_dtype(
                        p,
                        sgd_update(
                            p,
                            g,
                            v,
                            lr=lr,
                            momentum=momentum,
                            weight_decay=weight_decay,
                            dampening=dampening,
                            nesterov=nesterov,
                            maximize=maximize,
                            momentum_initialized=initialized[i],
                            torch_math=self.torch_math,
                        ),
                    )
            if uses_momentum:
                # Whether a buffer seeds is baked into the step too (which
                # launch it is in, or which formula): a captured seeding step
                # must not be replayed once the buffers are initialized. Read
                # before the flags flip, so the next step re-captures.
                step_capture.guard(lambda pg=pg: tuple(momentum_initialized_flags(pg)))
                for i in active_index:
                    initialized[i] = True
        self.post_step()
