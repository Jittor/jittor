"""Private FULL checkpoint transforms for the existing FSDP2 shard owner."""

import numpy as np

import jittor as jt

from . import common, shard


def _checkpoint_entries(module):
    exported_keys = {}
    for key, value in module.state_dict().items():
        state, entry = shard._fsdp_param_entry(value)
        if state is not None and entry is not None:
            exported_keys.setdefault((id(state), id(entry)), key)
    module_names = {id(child): name for name, child in module.named_modules()}
    for child in shard._iter_fsdp_modules(module, recurse=True):
        state = getattr(child, "_fsdp_state", None)
        if state is None or not getattr(state, "true_fsdp_initialized", False):
            continue
        prefix = module_names.get(id(child), "")
        for entry in state.true_fsdp_params:
            name = exported_keys.get((id(state), id(entry)))
            if name is None:
                name = "{}.{}".format(prefix, entry.name) if prefix else entry.name
            yield name, state, entry


def _optimizer_checkpoint_parameter_names(module):
    names = {}
    for name, state, entry in _checkpoint_entries(module):
        if entry.full_param is not None:
            names[id(entry.full_param)] = name
        if entry.shard is not None:
            names[id(entry.shard)] = name
    return names


def _checkpoint_tensor(value, reference, *, preserve_dtype=False):
    from ..torch.context import get_install_context

    g = get_install_context(jt).target_namespace
    backend, device = jt.core.dispatch_context([reference])
    if backend in ("cuda", "rocm"):
        target = "cuda:{}".format(device)
    elif backend == "acl":
        target = "npu:{}".format(device)
    else:
        target = backend
    return g.tensor(value, dtype=value.dtype if preserve_dtype else reference.dtype, device=target).detach()


def _iter_full_tensors(params, device):
    """Read contiguous runs of flat FSDP shards from the same gather."""
    from .dtensor import DTensor

    # The caller owns a fresh state dict. Never keep a gather across exports,
    # different flat buffers, groups, or a transition to an ordinary tensor.
    last_state = last_buffer = last_group = full = None
    for name, param in params.items():
        distributed = isinstance(param, DTensor)
        value = param.to(device, non_blocking=True) if distributed else param
        method = value.full_tensor if distributed else None
        if (type(method) is shard._ShardTensorMethod and method.role == "shard"
                and method.function is shard._fsdp_var_full_tensor and method.entry is not None):
            state, entry = method.state(), method.entry()
            if (state is not None and entry is not None and state.true_fsdp_initialized
                    and state.true_fsdp_flat and not state.true_fsdp_unsharded
                    and state.true_fsdp_world_size == 2 and value.device.type == "cuda"
                    and entry.shard is value):
                buf = state.true_fsdp_flat_shard
                group = getattr(state, "shard_group", None)
                if state is not last_state or buf is not last_buffer or group is not last_group:
                    full = None
                    full = common._all_gather_shards(buf, group)
                    last_state, last_buffer, last_group = state, buf, group
                yield name, common._slice_flat(full, entry.flat_offset, entry.numel).reshape(entry.shape)
                continue
        last_state = last_buffer = last_group = full = None
        yield name, method() if distributed else value


def _get_full_state_dict(module):
    result = {}
    flat_cache = {}
    for name, value in module.state_dict().items():
        state, entry = shard._fsdp_param_entry(value)
        if state is not None and entry is not None:
            with common._frontend_scope(state):
                if getattr(state, "true_fsdp_flat", False):
                    if id(state) not in flat_cache:
                        flat_cache[id(state)] = common._all_gather_shards(
                            state.true_fsdp_flat_shard, getattr(state, "shard_group", None))
                    value = common._slice_flat(flat_cache[id(state)], entry.flat_offset, entry.numel).reshape(entry.shape)
                else:
                    value = common._all_gather_shards(entry.shard, getattr(state, "shard_group", None))
                    value = common._slice_flat(value, 0, entry.numel).reshape(entry.shape)
        result[name] = value.detach().clone()
    return result


def _gather_optimizer_state_dict(module, state_dict, rank_metadata):
    from ..torch.context import get_install_context

    g = get_install_context(jt).target_namespace
    metadata = {}
    for rank in rank_metadata:
        for name, fields in rank.items():
            target = metadata.setdefault(name, {})
            for field, spec in fields.items():
                old = target.get(field)
                if spec[0] == "step" and old is not None:
                    spec = ("step", max(spec[1], old[1]))
                elif old is not None and old != spec:
                    raise ValueError("FSDP optimizer state metadata differs across ranks")
                target[field] = spec
    result = {name: dict(entry) for name, entry in state_dict["state"].items()}
    entries = list(_checkpoint_entries(module))
    grouped = {}
    for name, state, entry in entries:
        grouped.setdefault(id(state), (state, []))[1].append((name, entry))
        if name in metadata:
            target = result.setdefault(name, {})
            for field, spec in metadata[name].items():
                if spec[0] == "step":
                    target[field] = g.tensor(np.asarray(spec[1], dtype=np.float32), device="cpu")
                elif spec[0] == "value":
                    target[field] = spec[1]
    for state, named_entries in grouped.values():
        fields = sorted({field for name, _ in named_entries
                         for field, spec in metadata.get(name, {}).items() if spec[0] == "tensor"})
        with common._frontend_scope(state):
            for field in fields:
                local_values = []
                for name, entry in named_entries:
                    value = state_dict["state"].get(name, {}).get(field)
                    if value is None:
                        spec = next(metadata[current][field]
                                    for current, _ in named_entries if field in metadata.get(current, {}))
                        value = common._zeros_like_shape(entry.shard, entry.shard.shape, dtype=spec[1]).stop_grad()
                    if tuple(value.shape) != tuple(entry.shard.shape):
                        raise ValueError("FSDP optimizer state is not parameter-shaped: {}.{}".format(name, field))
                    local_values.append(common._flatten_var(value))
                if getattr(state, "true_fsdp_flat", False):
                    local = jt.concat(local_values, dim=0)
                    local = common._pad_flat(local, state.true_fsdp_flat_shard_numel)
                    full = common._all_gather_shards(local, getattr(state, "shard_group", None))
                    for name, entry in named_entries:
                        if field in metadata.get(name, {}):
                            result[name][field] = common._slice_flat(full, entry.flat_offset, entry.numel).reshape(entry.shape).detach().clone()
                else:
                    for (name, entry), local in zip(named_entries, local_values):
                        if field in metadata.get(name, {}):
                            full = common._all_gather_shards(local, getattr(state, "shard_group", None))
                            result[name][field] = common._slice_flat(full, 0, entry.numel).reshape(entry.shape).detach().clone()
    return {"state": result, "param_groups": state_dict["param_groups"]}


def _shard_optimizer_state_dict(module, state_dict):
    entries = {name: (state, entry) for name, state, entry in _checkpoint_entries(module)}
    result = {}
    for name, fields in state_dict["state"].items():
        if name not in entries:
            result[name] = dict(fields)
            continue
        state, entry = entries[name]
        result[name] = {}
        with common._frontend_scope(state):
            for field, value in fields.items():
                if field == "step" or not isinstance(value, (jt.Var, np.ndarray)):
                    result[name][field] = value
                    continue
                if tuple(value.shape) != tuple(entry.shape):
                    raise ValueError("FULL FSDP optimizer tensor has wrong shape: {}.{}".format(name, field))
                full = common._flatten_var(_checkpoint_tensor(value, entry.shard, preserve_dtype=True))
                if getattr(state, "true_fsdp_flat", False):
                    start = min(max(int(state.true_fsdp_rank) * int(state.true_fsdp_flat_shard_numel)
                                    - int(entry.flat_offset), 0), int(entry.numel))
                    local = common._slice_flat(full, start, entry.shard_numel)
                else:
                    full = common._pad_flat(full, entry.padded_numel)
                    local = common._slice_flat(full, int(state.true_fsdp_rank) * entry.shard_numel, entry.shard_numel)
                result[name][field] = local.detach().clone()
    return {"state": result, "param_groups": state_dict["param_groups"]}


def _checkpoint_value(value, reference):
    shape = getattr(value, "_dtensor_global_shape", None)
    if shape is None:
        return _checkpoint_tensor(value, reference)
    local = value.to_local()
    mesh = value._dtensor_device_mesh
    if mesh.size() > 1 and tuple(local.shape) != tuple(shape):
        from jittor.distributed import all_gather
        local = all_gather(local, group=mesh.get_group())
        # Every rank must finish the gather, including ranks with no local
        # overlap in a flat group. Otherwise lazy execution reorders NCCL.
        local.sync()
        # The caller may retain its source mapping through initialization.
        # Evict the consumed input while preserving its logical device.
        if value.placement_backend > 0:
            value.migrate_to_cpu()
    return _checkpoint_tensor(local.reshape(shape), reference)


def _write_local_parameter(state, entry, full, *, from_host=False):
    flat = common._flatten_var(full)
    if state.true_fsdp_flat:
        start, length = shard._flat_local_overlap(state, entry)
        if not length:
            return
        offset = state.true_fsdp_rank * state.true_fsdp_flat_shard_numel + start - entry.flat_offset
        target = common._slice_flat(state.true_fsdp_flat_shard, start, length)
        source = common._slice_flat(flat, offset, length)
    else:
        target = entry.shard
        padded = common._pad_flat(flat, entry.padded_numel)
        source = common._slice_flat(padded, state.true_fsdp_rank * entry.shard_numel,
                                    entry.shard_numel)
    if from_host:
        source = _checkpoint_tensor(source, target)
    target.sync()
    source.sync()
    target._copy_into(source)


def _load_full_state_dict(module, state_dict, strict=True, *, already_replicated=False):
    """Write a caller-broadcast FULL state dict to the existing local shards."""
    current = module.state_dict()
    exported_keys = {}
    for key, value in current.items():
        state, entry = shard._fsdp_param_entry(value)
        if state is not None:
            exported_keys.setdefault(id(entry), []).append((state, key))
    missing = set(current) - set(state_dict)
    unexpected = set(state_dict) - set(current)
    if strict and (missing or unexpected):
        raise RuntimeError("FSDP state dict keys mismatch: missing={} unexpected={}".format(sorted(missing), sorted(unexpected)))
    consumed = set()
    for fsdp_module in shard._iter_fsdp_modules(module, recurse=True):
        state = getattr(fsdp_module, "_fsdp_state", None)
        if state is None or not getattr(state, "true_fsdp_initialized", False):
            continue
        for entry in state.true_fsdp_params:
            # State-dict hooks define the portable namespace. Resolve the key
            # through the exported mapping and the managed parameter identity;
            # reconstructing it from named_modules() would reintroduce wrapper
            # internals such as CheckpointWrapper's private child name.
            key = next((name for owner, name in exported_keys.get(id(entry), ())
                        if owner is state), None)
            if key is None:
                raise KeyError(
                    "missing exported FSDP parameter for state-dict entry: {}".format(entry.name))
            if key not in state_dict:
                continue
            value = state_dict[key]
            # A replicated host tensor can be partitioned before transfer.
            # DTensor inputs and rank-zero-only loads still need collective
            # reconstruction in the original order on every rank.
            from_host = (already_replicated and isinstance(value, jt.Var)
                         and value.placement_backend == 0 and entry.shard.placement_backend > 0
                         and getattr(value, "_dtensor_global_shape", None) is None)
            full = value.detach() if from_host else _checkpoint_value(value, entry.shard)
            if tuple(full.shape) != tuple(entry.shape):
                raise RuntimeError("FSDP checkpoint parameter shape mismatch: {}".format(key))
            # set_model_state_dict is authoritative on rank 0: torch's own
            # pattern fills the full dict on rank 0 only. The caller here does
            # not broadcast, so without this a rank-divergent full dict leaves
            # non-zero ranks writing their stale local values into their shard.
            if common._world_size() > 1 and not already_replicated:
                full = full.mpi_broadcast(0)
                full.sync()
            with common._frontend_scope(state), jt.no_grad():
                _write_local_parameter(state, entry, full, from_host=from_host)
            del full
            consumed.add(key)
        state.true_fsdp_unsharded = False
        shard._bind_parameter_aliases(state, "shard")
        shard._release_full_params(state)
    for key in current:
        if key in consumed or key not in state_dict:
            continue
        state, entry = shard._fsdp_param_entry(current[key])
        if state is not None and entry is not None:
            # Aliases of an owned parameter have already been loaded above.
            continue
        value = _checkpoint_value(state_dict[key], current[key])
        if tuple(value.shape) != tuple(current[key].shape):
            raise RuntimeError("FSDP checkpoint buffer shape mismatch: {}".format(key))
        current[key].assign(value)
    return consumed
