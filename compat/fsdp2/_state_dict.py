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
        if getattr(entry, "public_param", None) is not None:
            names[id(entry.public_param)] = name
        if entry.shard is not None:
            names[id(entry.shard)] = name
    return names


def _target_device_for_state(state, *, offload=True):
    if offload and getattr(state, "offload_params", False):
        return "cpu"
    device_type = getattr(getattr(state, "mesh", None), "device_type", None)
    if not device_type:
        device_type = "cuda" if getattr(jt, "has_cuda", 0) else "cpu"
    if device_type in ("cuda", "rocm"):
        return "cuda:{}".format(int(jt.current_device()))
    if device_type in ("acl", "npu"):
        return "npu:{}".format(int(jt.current_device()))
    return str(device_type)


def _materialize_meta_storage(shape, dtype, device):
    from ..torch.context import get_install_context

    g = get_install_context(jt).target_namespace
    out = g.zeros(tuple(int(d) for d in shape), dtype=dtype, device=device).detach()
    out.sync()
    return out


def _materialize_meta_flat_shard(state):
    device = _target_device_for_state(state)
    dtype = state.true_fsdp_flat_shard.dtype
    with common._frontend_scope(state), jt.no_grad():
        flat_shard = _materialize_meta_storage(
            (state.true_fsdp_flat_shard_numel,), dtype, device)
    with common._frontend_scope(state):
        state.true_fsdp_flat_shard = shard._mark_fsdp_param_var(
            flat_shard, state, None, "flat_shard")
        if any(entry.requires_grad for entry in state.true_fsdp_params):
            flat_shard.start_grad()
        else:
            flat_shard.stop_grad()
        shard._refresh_flat_entry_shards(state)


def _materialize_meta_entry_shard(state, entry):
    device = _target_device_for_state(state)
    with common._frontend_scope(state), jt.no_grad():
        real_shard = _materialize_meta_storage(
            (entry.shard_numel,), entry.dtype, device)
    with common._frontend_scope(state):
        entry.shard = shard._mark_fsdp_param_var(
            real_shard, state, entry, "shard")
        if entry.requires_grad:
            real_shard.start_grad()
        else:
            real_shard.stop_grad()


def _replace_meta_state_entry(module, key, target, value):
    from ..torch.context import get_install_context

    g = get_install_context(jt).target_namespace
    if "." in key:
        parent_name, attr = key.rsplit(".", 1)
        owner = module.get_submodule(parent_name)
    else:
        owner = module
        attr = key
    params = getattr(owner, "_parameters", None)
    is_param = (
        (isinstance(params, dict) and attr in params)
        or isinstance(target, g.nn.Parameter)
    )
    if is_param:
        param = g.nn.Parameter(
            value, requires_grad=bool(getattr(target, "requires_grad", True))
        )
        if hasattr(owner, "register_parameter"):
            owner.register_parameter(attr, param)
        else:
            object.__setattr__(owner, attr, param)
        return
    if hasattr(owner, "register_buffer"):
        non_persistent = getattr(owner, "_non_persistent_buffers_set", ())
        owner.register_buffer(attr, value, persistent=attr not in non_persistent)
    else:
        object.__setattr__(owner, attr, value)


def _checkpoint_tensor(value, reference, *, preserve_dtype=False, device=None):
    from ..torch.context import get_install_context

    g = get_install_context(jt).target_namespace
    if device is not None:
        target = device
    else:
        backend, dev_index = jt.core.dispatch_context([reference])
        if backend in ("cuda", "rocm"):
            target = "cuda:{}".format(dev_index)
        elif backend == "acl":
            target = "npu:{}".format(dev_index)
        else:
            target = backend
    return g.tensor(value, dtype=value.dtype if preserve_dtype else reference.dtype, device=target).detach()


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
                    value = common._unpack_flat_param(state, flat_cache[id(state)], entry)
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
                            result[name][field] = common._unpack_flat_param(state, full, entry).detach().clone()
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
                full = common._pad_flat(full, entry.padded_numel)
                local = common._slice_flat(
                    full, int(state.true_fsdp_rank) * entry.shard_numel, entry.shard_numel)
                result[name][field] = local.detach().clone()
    return {"state": result, "param_groups": state_dict["param_groups"]}


def _checkpoint_value(value, reference, *, device=None):
    shape = getattr(value, "_dtensor_global_shape", None)
    if shape is None:
        return _checkpoint_tensor(value, reference, device=device)
    local = value.to_local()
    mesh = value._dtensor_device_mesh
    if shape and shape[0] % mesh.size():
        return _checkpoint_tensor(value.full_tensor().detach(), reference, device=device)
    if mesh.size() > 1 and tuple(local.shape) != tuple(shape):
        from jittor.distributed import all_gather
        group = mesh.get_group()
        gather_in = local.detach()
        if (getattr(gather_in, "placement_backend", None) == 0
                and group._get_backend_name() in ("nccl", "hccl")):
            with jt.no_grad():
                gather_in = gather_in.cuda(jt.current_device())
        local = all_gather(gather_in, group=group)
        # Every rank must finish the gather, including ranks with no local
        # overlap in a flat group. Otherwise lazy execution reorders NCCL.
        local.sync()
        # The caller may retain its source mapping through initialization.
        # Evict the consumed input while preserving its logical device.
        if value.placement_backend > 0:
            value.migrate_to_cpu()
    return _checkpoint_tensor(local.reshape(shape), reference, device=device)


def _write_local_parameter(state, entry, full, *, from_host=False):
    flat = common._flatten_var(full)
    target = entry.shard
    padded = common._pad_flat(flat, entry.padded_numel)
    source = common._slice_flat(padded, state.true_fsdp_rank * entry.shard_numel,
                                entry.shard_numel)
    if from_host:
        if state.true_fsdp_flat:
            count = max(0, min(entry.shard_numel,
                               entry.numel - state.true_fsdp_rank * entry.shard_numel))
            source = common._slice_flat(source, 0, count)
        source = common._pad_flat(_checkpoint_tensor(source, target), entry.shard_numel)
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
    default_buffer_device = None
    for fsdp_module in shard._iter_fsdp_modules(module, recurse=True):
        state = getattr(fsdp_module, "_fsdp_state", None)
        if state is None or not getattr(state, "true_fsdp_initialized", False):
            continue
        if default_buffer_device is None:
            default_buffer_device = _target_device_for_state(state, offload=False)
        if (getattr(state, "true_fsdp_flat", False)
                and getattr(getattr(state, "true_fsdp_flat_shard", None), "_is_meta", False)
                and any(
                    next((name for owner, name in exported_keys.get(id(entry), ())
                          if owner is state), None) in state_dict
                    for entry in state.true_fsdp_params
                )):
            _materialize_meta_flat_shard(state)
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
            if not getattr(state, "true_fsdp_flat", False) and getattr(entry.shard, "_is_meta", False):
                _materialize_meta_entry_shard(state, entry)
            value = state_dict[key]
            source_state, source_entry = shard._fsdp_param_entry(value)
            if (already_replicated and source_entry is not None
                    and source_entry.shape == entry.shape
                    and source_state.true_fsdp_rank == state.true_fsdp_rank
                    and source_state.true_fsdp_world_size == state.true_fsdp_world_size):
                # Matching FSDP layouts can copy a local shard directly,
                # including its padding, without reconstructing full tensors.
                with common._frontend_scope(state), jt.no_grad():
                    source = _checkpoint_tensor(source_entry.shard.detach(), entry.shard)
                    entry.shard.sync()
                    source.sync()
                    entry.shard._copy_into(source)
                consumed.add(key)
                continue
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
        target = current[key]
        if getattr(target, "_is_meta", False):
            buf_device = default_buffer_device
            if buf_device is None:
                src_dev = getattr(state_dict[key], "device", None)
                buf_device = "cpu" if src_dev is None or str(src_dev) == "meta" else str(src_dev)
            value = _checkpoint_value(state_dict[key], target, device=buf_device)
            if tuple(value.shape) != tuple(target.shape):
                raise RuntimeError("FSDP checkpoint buffer shape mismatch: {}".format(key))
            _replace_meta_state_entry(module, key, target, value)
        else:
            value = _checkpoint_value(state_dict[key], target)
            if tuple(value.shape) != tuple(target.shape):
                raise RuntimeError("FSDP checkpoint buffer shape mismatch: {}".format(key))
            target.assign(value)
    return consumed
