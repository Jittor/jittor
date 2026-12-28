"""Native data-parallel wrapper for Jittor modules."""

import hashlib
import itertools
import weakref

import jittor as jt
from jittor import Module


_DDP_SEQUENCE = itertools.count()
_PROBE_SEQUENCE = itertools.count(1)
_SIGNATURE_WORDS = 16
_SIGNATURE_VARIANCE_TOLERANCE = 5e-2


class _GroupWrappers:
    def __init__(self, cacheable=True):
        # Monotonic registration ordinal owned by the communicator lifetime,
        # never reset by rank-local wrapper garbage collection.
        self.count = 0
        self.first = None
        self.cacheable = cacheable

    def disable_caching(self):
        self.cacheable = False
        first = self.first() if self.first is not None else None
        if first is not None:
            first.verified_step_signature = None

    def register(self, state):
        state.group_wrappers = self
        if not self.cacheable:
            state.wrapper_index = 0
            return
        self.count += 1
        state.wrapper_index = self.count
        if self.count == 1:
            self.first = weakref.ref(state)
        elif self.count == 2:
            # Only the first wrapper could have cached an exclusive step.
            first = self.first()
            if first is not None:
                first.verified_step_signature = None


def _release_owner_wrappers(table, key, expected):
    entry = table.get(key)
    if entry is not None and entry[1] is expected:
        table.pop(key, None)


def _wrappers_for_owner(table, key, owner):
    entry = table.get(key)
    if entry is not None:
        owner_ref, wrappers = entry
        if owner_ref() is owner:
            return wrappers
    wrappers = _GroupWrappers()
    try:
        owner_ref = weakref.ref(owner)
        weakref.finalize(owner, _release_owner_wrappers, table, key, wrappers)
    except TypeError:
        return _GroupWrappers(cacheable=False)
    table[key] = (owner_ref, wrappers)
    return wrappers


def _canonical_comm_descriptor(obj, pg_mod):
    if isinstance(obj, pg_mod.ProcessGroup):
        gloo_comm = getattr(obj, "_gloo_comm", None)
        if gloo_comm is not None:
            return ("gloo_comm", id(gloo_comm), gloo_comm)
        backend = obj._collective_backend()
        if backend == "gloo":
            return None
        handle = getattr(obj, "_backend_handle", None)
        if handle is None or (handle == 0 and getattr(obj, "ranks", None) is not None):
            return None
        return ("handle", (backend, handle), None)
    from jittor.distributed.gloo import GlooCommunicator
    if isinstance(obj, GlooCommunicator):
        return ("gloo_comm", id(obj), obj)
    return None


def _lookup_comm_wrappers(descriptor, comm_state):
    kind, key, owner = descriptor
    if kind == "gloo_comm":
        return _wrappers_for_owner(comm_state, ("gloo_comm", key), owner)
    wrappers = comm_state.get(key)
    if wrappers is None:
        wrappers = _GroupWrappers()
        comm_state[key] = wrappers
    return wrappers


def _group_wrappers(process_group, observed=()):
    from jittor.distributed import process_group as pg_mod

    comm_state = pg_mod._STATE["comm_state"]
    descriptors = {}
    for candidate in (process_group, *observed):
        desc = _canonical_comm_descriptor(candidate, pg_mod)
        if desc is not None:
            descriptors[(desc[0], desc[1])] = desc
    if not descriptors:
        # Foreign/unbound group touching no canonical Jittor communicator.
        return _GroupWrappers(cacheable=False)
    if len(descriptors) > 1:
        # Wrapper touched multiple communicators during construction: disable
        # exclusive caching on each observed communicator without affecting others.
        for desc in descriptors.values():
            _lookup_comm_wrappers(desc, comm_state).disable_caching()
        return _GroupWrappers(cacheable=False)
    desc = next(iter(descriptors.values()))
    return _lookup_comm_wrappers(desc, comm_state)


class _ReducerState:
    def __init__(self, wrapper, group, world_size, parameters, placement):
        self.wrapper = wrapper
        self.group = group
        self.world_size = world_size
        self.parameters = tuple(parameters)
        self.placement = placement
        self.initial_signature = _module_signature(wrapper.module)
        self.verified_step_signature = None
        self.sync_enabled = True
        self.has_unsynced_grads = False
        self.sequence = next(_DDP_SEQUENCE)


def _distributed_api():
    from jittor import distributed
    required = (
        "is_initialized", "get_world_size", "get_default_group",
        "all_reduce", "broadcast",
    )
    missing = [name for name in required if not callable(getattr(distributed, name, None))]
    if missing:
        raise getattr(jt, "JittorError", RuntimeError)(
            "native DistributedDataParallel requires jittor.distributed APIs: "
            + ", ".join(missing)
        )
    return distributed


def _group_size(distributed, group):
    if group is None:
        return int(distributed.get_world_size())
    size = getattr(group, "size", None)
    if not callable(size):
        raise getattr(jt, "JittorTypeError", TypeError)("process_group must provide size()")
    return int(size())


def _module_signature(module, state=None):
    parameters = []
    for index, (name, parameter) in enumerate(module.named_parameters()):
        # Parameter identities and device ordinals are rank-local. A replacement
        # with identical metadata would leave the optimizer bound to a stale Var.
        if state is not None and (
            index >= len(state.parameters) or parameter is not state.parameters[index][1]
            or _value_placement(parameter) != state.placement
        ):
            return None
        parameters.append((
            name,
            tuple(int(dim) for dim in parameter.shape),
            str(parameter.dtype),
            str(getattr(parameter, "placement_backend", "unknown")),
            bool(parameter.requires_grad),
        ))
    buffers = []
    for name, buffer in module.named_buffers():
        if state is not None and _value_placement(buffer) != state.placement:
            return None
        buffers.append((
            name,
            tuple(int(dim) for dim in buffer.shape),
            str(buffer.dtype),
            str(getattr(buffer, "placement_backend", "unknown")),
        ))
    return tuple(parameters), tuple(buffers)


def _value_placement(value):
    # Read placement only, without computing dtype metadata a second time.
    return jt.core.dispatch_context([value])


def _module_placements(parameters, buffers):
    placements = {
        _value_placement(value)
        for _, value in list(parameters) + list(buffers)
    }
    if len(placements) > 1:
        raise ValueError(
            "native DistributedDataParallel requires all module parameters and "
            "buffers on one device per process"
        )
    return next(iter(placements), None)


def _signature_check(distributed, group, payload, description, placement,
                     observe_comm=None):
    """Reject mismatched rank metadata before issuing per-parameter collectives."""
    digest = hashlib.sha256(repr(payload).encode("utf-8")).digest()
    words = []
    for byte in digest[:8]:
        words.extend(((byte & 15) * 16, (byte >> 4) * 16))
    squares = [word * word for word in words]
    if observe_comm is not None:
        # Encode a unique 32-bit process-local invocation ID into the exact
        # low 2 float32 mantissa bits (k * 2^-16) of the 16 word lanes while
        # keeping squares unperturbed (so equal-rank variance stays <= 0.0
        # while mismatched nibbles still yield variance >= 63.9).
        probe_id = next(_PROBE_SEQUENCE) & 0xFFFFFFFF
        encoded_words = [
            word + (((probe_id >> (2 * idx)) & 3) * (2.0 ** -16))
            for idx, word in enumerate(words)
        ]
        payload_words = encoded_words + squares
    else:
        payload_words = words + squares
    values = jt.array(payload_words, dtype="float32").stop_grad()
    backend, device_id = placement
    if backend == "cuda":
        values = values.cuda(device_id)
    elif backend == "npu":
        values = values.npu(device_id)
    elif backend == "cpu":
        values = values.cpu()
    if observe_comm is not None:
        import numpy as np
        from jittor.distributed import process_group as pg_mod

        try:
            object.__setattr__(values, "_jittor_ddp_comm_sink", observe_comm)
        except (AttributeError, TypeError):
            pass
        probe_bytes = np.asarray(payload_words, dtype=np.float32).tobytes()
        with pg_mod._observe_communicators(observe_comm, probe_bytes=probe_bytes):
            reduced = distributed.all_reduce(values, op="mean", group=group)
    else:
        reduced = distributed.all_reduce(values, op="mean", group=group)
    observed = reduced.numpy().reshape(-1)
    for index in range(_SIGNATURE_WORDS):
        mean = float(observed[index])
        variance = float(observed[index + _SIGNATURE_WORDS]) - mean * mean
        if variance > _SIGNATURE_VARIANCE_TOLERANCE:
            raise getattr(jt, "JittorError", RuntimeError)(
                "DistributedDataParallel ranks have different " + description
            )


def _collective_result(result, original):
    return original if result is None else result


def _chain_dependency(value, dependency, *, through_input=True):
    # A mean reduction wraps the collective with scaling. A broadcast
    # is already the target. Eager backends can finish either before
    # assignment, so retain the previous lazy tail in that case.
    targets = value._inputs()[:1] if through_input else [value]
    if targets and targets[0]._try_add_dependency(dependency):
        return targets
    return dependency


class DistributedDataParallel(Module):
    """Synchronize a native Jittor module across data-parallel ranks.

    The first native implementation uses Jittor's ``optimizer.backward(loss)``
    training contract. Parameters and buffers are broadcast when the wrapper is
    constructed. Gradient buffers are averaged before ``optimizer.step`` reads
    them. ``no_sync`` leaves local accumulation untouched until a later synced
    backward.

    Every rank must retain the original module structure and include each
    trainable parameter exactly once. After the first synced backward, a
    local violation is a fatal training error: let the launcher stop peers
    that may already be entering gradient collectives.

    This wrapper uses one device per process. ``device_ids`` may be omitted or
    contain the single local device id; it does not move the wrapped module.
    ``output_device`` is accepted as a Torch-style alias for that same device.
    """

    def __init__(self, module, device_ids=None, output_device=None,
                 process_group=None, broadcast_buffers=True):
        if not isinstance(module, Module):
            raise getattr(jt, "JittorTypeError", TypeError)("module must be a native jittor.nn.Module")
        if device_ids is not None:
            if isinstance(device_ids, int):
                device_ids = [device_ids]
            else:
                device_ids = list(device_ids)
            if len(device_ids) != 1:
                raise ValueError(
                    "native DistributedDataParallel supports one device per process"
                )
        if output_device is not None:
            if device_ids is None or int(output_device) != int(device_ids[0]):
                raise ValueError(
                    "output_device must match the single device in device_ids"
                )

        super().__init__()
        self.module = module
        self.device_ids = device_ids
        self.output_device = output_device
        self.process_group = process_group

        distributed = _distributed_api()
        if process_group is None:
            process_group = distributed.get_default_group()
        world_size = _group_size(distributed, process_group)
        if world_size < 1:
            raise ValueError("process_group must contain at least one rank")
        if world_size > 1 and not distributed.is_initialized():
            raise getattr(jt, "JittorError", RuntimeError)(
                "initialize jittor.distributed before constructing a multi-rank DDP"
            )
        self.process_group = process_group

        parameters = list(module.named_parameters())
        buffers = list(module.named_buffers())
        placement = _module_placements(parameters, buffers)
        if world_size > 1 and placement is None:
            raise ValueError(
                "multi-rank DistributedDataParallel requires a parameter or buffer "
                "to select its collective device"
            )
        if device_ids is not None:
            if placement is None or placement[0] not in ("cuda", "npu"):
                raise ValueError(
                    "device_ids requires the wrapped module to be on an accelerator"
                )
            if int(device_ids[0]) != placement[1]:
                raise ValueError(
                    "device_ids must match the wrapped module's device id"
                )
        state = _ReducerState(self, process_group, world_size, parameters, placement)
        for _, parameter in parameters:
            existing = getattr(parameter, "_jittor_ddp_state", None)
            if existing is not None:
                raise ValueError(
                    "a parameter cannot be registered with multiple native DDP wrappers"
                )

        if world_size > 1:
            from jittor.distributed import process_group as pg_mod

            observed = []
            with pg_mod._observe_communicators(observed):
                _signature_check(
                    distributed, process_group, state.initial_signature,
                    "module parameter/buffer metadata or wrapper registration order",
                    placement=state.placement,
                    observe_comm=observed,
                )
                ranks = getattr(process_group, "ranks", None)
                src = int(ranks[0]) if ranks else 0
                for _, parameter in parameters:
                    result = distributed.broadcast(parameter, src=src, group=process_group)
                    result = _collective_result(result, parameter)
                    if result is not parameter:
                        parameter.assign(result)
                if broadcast_buffers:
                    for _, buffer in buffers:
                        result = distributed.broadcast(buffer, src=src, group=process_group)
                        result = _collective_result(result, buffer)
                        if result is not buffer:
                            buffer.assign(result)
            jt.sync_all()
            wrappers = _group_wrappers(process_group, observed)
            wrappers.register(state)

        for _, parameter in parameters:
            object.__setattr__(parameter, "_jittor_ddp_state", state)
        object.__setattr__(self, "_jittor_ddp_state", state)

    def execute(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def buffers(self, recurse=True):
        return [buffer for _, buffer in self.named_buffers(recurse=recurse)]

    def no_sync(self):
        return _NoSync(self)


class _NoSync:
    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.previous = None

    def __enter__(self):
        state = self.wrapper._jittor_ddp_state
        self.previous = state.sync_enabled
        state.sync_enabled = False
        return self.wrapper

    def __exit__(self, exc_type, exc_value, traceback):
        self.wrapper._jittor_ddp_state.sync_enabled = self.previous
        return False


def _sync_optimizer_gradients(entries):
    """Reduce DDP-managed optimizer buffers once, in module parameter order.

    ``entries`` contains ``(parameter, accumulated_gradient)`` pairs after the
    optimizer has added the current local gradient. Unmanaged parameters are
    returned to the optimizer so its legacy MPI path can continue handling them.
    """
    grouped = {}
    owned_parameter_ids = set()
    for parameter, gradient in entries:
        state = getattr(parameter, "_jittor_ddp_state", None)
        if state is None:
            continue
        owned_parameter_ids.add(id(parameter))
        group = grouped.setdefault(state, {})
        group.setdefault(id(parameter), []).append(gradient)

    if not grouped:
        return owned_parameter_ids, []

    distributed = _distributed_api()
    dependencies = []
    for state in sorted(grouped, key=lambda item: item.sequence):
        by_parameter = grouped[state]
        if state.world_size <= 1:
            current = _module_signature(state.wrapper.module, state)
            if current != state.initial_signature:
                raise getattr(jt, "JittorError", RuntimeError)(
                    "DistributedDataParallel module parameters or buffers changed "
                    "after construction"
                )
            continue
        if not state.sync_enabled:
            state.has_unsynced_grads = True
            continue

        current_signature = _module_signature(state.wrapper.module, state)
        coverage = tuple(
            len(by_parameter.get(id(parameter), ()))
            if parameter.requires_grad else 0
            for _, parameter in state.parameters
        )
        step_signature = (current_signature, coverage)
        # Equal-shaped wrappers can be synchronized in opposite orders, e.g.
        # via no_sync(). Shared groups must agree on the group-local wrapper
        # ordinal before every gradient reduction. Never use the process-wide
        # sequence here, since ranks can participate in different subgroups.
        if state.verified_step_signature is None:
            step_payload = (
                (state.wrapper_index, state.group_wrappers.count, step_signature)
                if state.group_wrappers.cacheable else step_signature
            )
            _signature_check(
                distributed, state.group,
                step_payload,
                "DDP module structure or optimizer parameter coverage or wrapper order",
                placement=state.placement,
            )
        if step_signature != state.verified_step_signature:
            if current_signature != state.initial_signature:
                raise getattr(jt, "JittorError", RuntimeError)(
                    "DistributedDataParallel module parameters or buffers changed "
                    "after construction"
                )
            for (name, parameter), count in zip(state.parameters, coverage):
                if parameter.requires_grad and count == 0:
                    raise getattr(jt, "JittorError", RuntimeError)(
                        "trainable DDP parameter {!r} is missing from the optimizer".format(name)
                    )
                if count > 1:
                    raise getattr(jt, "JittorError", RuntimeError)(
                        "DDP parameter {!r} appears more than once in the optimizer".format(name)
                    )
            # With fixed requires_grad flags there is exactly one valid
            # coverage: one entry per trainable parameter, zero otherwise.
            if state.group_wrappers.cacheable and state.group_wrappers.count == 1:
                state.verified_step_signature = step_signature

        gradients = [
            by_parameter[id(parameter)][0]
            for _, parameter in state.parameters
            if parameter.requires_grad
        ]
        # The NCCL backend already provides a grouped collective scope.  Keep
        # the outputs as the graph sinks while the group is open, then publish
        # them into the optimizer's gradient holders after the synchronous
        # join.  This reduces one stream join and one host launch per DDP
        # parameter without changing the optimizer.backward contract.
        use_bucket = getattr(state.group, "_backend_kind", None) == "nccl"
        if use_bucket and gradients:
            from jittor.distributed.bucket import bucket_scope
            reduced_pairs = []
            with bucket_scope(defer_join=False):
                for gradient in gradients:
                    reduced = distributed.all_reduce(
                        gradient, op="mean", group=state.group
                    )
                    reduced_pairs.append((gradient, reduced))
                jt.sync([reduced for _, reduced in reduced_pairs])
            for gradient, reduced in reduced_pairs:
                if reduced is not gradient:
                    gradient.assign(reduced)
        else:
            for gradient in gradients:
                reduced = distributed.all_reduce(
                    gradient, op="mean", group=state.group
                )
                if reduced is not gradient:
                    gradient.assign(reduced)
                    dependencies = _chain_dependency(gradient, dependencies)
        state.has_unsynced_grads = False

    return owned_parameter_ids, dependencies


def _assert_ddp_step_ready(optimizer):
    """Refuse an optimizer update if DDP gradients were only accumulated locally."""
    checked = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = getattr(parameter, "_jittor_ddp_state", None)
            if state is None or id(state) in checked:
                continue
            checked.add(id(state))
            if state.world_size > 1 and state.has_unsynced_grads:
                raise getattr(jt, "JittorError", RuntimeError)(
                    "DistributedDataParallel gradients are still local; run a synced "
                    "optimizer.backward(loss) before optimizer.step()"
                )


__all__ = ["DistributedDataParallel"]
