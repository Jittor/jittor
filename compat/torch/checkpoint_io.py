"""PyTorch-compatible ``torch.distributed.checkpoint`` save/load and resharding."""

from collections.abc import Mapping
import io
import json
import os
from pathlib import Path
import pickle
import sys
import traceback

import jittor as jt

from .checkpoint_metadata import (
    BytesStorageMetadata,
    CheckpointException,
    ChunkStorageMetadata,
    DefaultLoadPlanner,
    DefaultSavePlanner,
    FileSystemReader,
    FileSystemWriter,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
    _StorageInfo,
    dump_torch_metadata,
    serialize_bytes_to_torch_zip,
    serialize_tensor_to_torch_zip,
)
from .context import get_install_context
from .. import fsdp_hooks

_METADATA_NAME = ".metadata"
_SUFFIX = ".distcp"
_DTENSOR_HINT_PREFIX = "__jt_dtensor_v2__:"
_SAVE_KWARGS = frozenset(("async_staging", "dedup_save", "no_dist", "use_collectives"))
_LOAD_KWARGS = frozenset(("dedup_load",))
_PLAN_ERRORS = (ValueError, KeyError, RuntimeError, OSError, AssertionError, pickle.UnpicklingError)


class Stateful:
    """Protocol for objects that checkpoint themselves."""

    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state_dict):
        raise NotImplementedError


def _torch():
    return get_install_context(jt).target_namespace


def _dist():
    return _torch().distributed


def _context(no_dist, process_group):
    if process_group is not None:
        raise NotImplementedError(
            "torch.distributed.checkpoint only supports the default process "
            "group; subgroup rank mapping is not implemented"
        )
    dist = _dist()
    if no_dist or not dist.is_initialized():
        return 1, 0
    return dist.get_world_size(), dist.get_rank()


def _validate_options(kwargs, storage, planner, operation, allowed,
                      allowed_storage_cls, allowed_planner_cls):
    if planner is not None and not isinstance(planner, allowed_planner_cls):
        raise NotImplementedError(
            "torch.distributed.checkpoint.%s: custom planner= is not implemented; "
            "use None or %s" % (operation, allowed_planner_cls.__name__)
        )
    if storage is not None and not isinstance(storage, allowed_storage_cls):
        raise NotImplementedError(
            "torch.distributed.checkpoint.%s: caller-supplied storage %s is not "
            "implemented; use checkpoint_id= or %s"
            % (operation, type(storage).__name__, allowed_storage_cls.__name__)
        )
    unknown = set(kwargs) - allowed
    if unknown:
        raise TypeError(
            "torch.distributed.checkpoint.%s() got unexpected keyword argument(s): %s"
            % (operation, ", ".join(sorted(unknown)))
        )
    unsupported = sorted(
        name for name in ("async_staging", "dedup_save", "dedup_load")
        if kwargs.get(name) not in (None, False)
    )
    if unsupported:
        raise NotImplementedError(
            "torch.distributed.checkpoint.%s: unsupported option(s): %s"
            % (operation, ", ".join(unsupported))
        )


def _resolve_checkpoint_dir(checkpoint_id, storage, operation):
    if checkpoint_id is None and storage is None:
        raise RuntimeError(
            f"torch.distributed.checkpoint.{operation}: Missing checkpoint_id and storage"
        )
    if storage is not None:
        if checkpoint_id is not None:
            storage.reset(checkpoint_id)
        return os.fspath(storage.checkpoint_id)
    return os.fspath(checkpoint_id)


def _is_stateful(value):
    if isinstance(value, Stateful):
        return True
    module = sys.modules.get("torch.distributed.checkpoint.stateful")
    protocol = getattr(module, "Stateful", None) if module is not None else None
    return protocol is not None and isinstance(value, protocol)


def _stateful_to_state_dict(state_dict):
    """Convert top-level Stateful entries; calls ``.items()`` like PyTorch."""
    converted = {}
    for key, elem in state_dict.items():
        converted[key] = elem.state_dict() if _is_stateful(elem) else elem
    return converted


def _flatten_with_paths(state_dict):
    """Flatten nested mappings into ``(flat_dict, path_dict)`` rejecting duplicate keys."""
    flat = {}
    paths = {}

    def visit(value, prefix, key_path):
        if _is_stateful(value):
            value = value.state_dict()
        if isinstance(value, Mapping):
            for key, item in value.items():
                new_fqn = f"{prefix}.{key}" if prefix else str(key)
                visit(item, new_fqn, key_path + (key,))
        else:
            if not prefix:
                raise ValueError("checkpoint state_dict must be a mapping")
            if prefix in flat:
                raise ValueError(f"duplicated flatten key {prefix}")
            flat[prefix] = value
            paths[prefix] = key_path

    for top_k, top_v in state_dict.items():
        visit(top_v, str(top_k), (top_k,))
    return flat, paths


def _dtensor_api():
    provider = fsdp_hooks.provider()
    if provider is None:
        raise RuntimeError(
            "torch.distributed.checkpoint: DTensor operations require jittor.compat.fsdp2"
        )
    return provider


def _is_dtensor_leaf(value):
    if getattr(value, "_jittor_fsdp2_entry", None) is not None:
        return False
    return (
        getattr(type(value), "_is_dtensor_class", False)
        or getattr(value, "_dtensor_placements", None) is not None
    )


def _dtensor_local_box(dt_val):
    fsdp2 = _dtensor_api()
    mesh = getattr(dt_val, "device_mesh", None) or getattr(dt_val, "_dtensor_device_mesh", None)
    pls = tuple(getattr(dt_val, "placements", None) or getattr(dt_val, "_dtensor_placements", ()))
    global_shape = tuple(int(s) for s in dt_val.size())
    local = getattr(dt_val, "_local_tensor", None)
    if local is None:
        local = dt_val.to_local() if hasattr(dt_val, "to_local") else dt_val
    local_shape, global_offset = fsdp2.compute_local_shape_and_global_offset(global_shape, mesh, pls)
    # Use actual local shard dimensions in case of explicit custom shapes
    actual_local = tuple(int(s) for s in local.shape)
    return local, global_shape, global_offset, actual_local, mesh, pls


def _encode_dtensor_hint(mesh, placements, global_shape):
    pls = []
    for p in placements:
        if getattr(p, "is_shard", None) and p.is_shard():
            pls.append({"type": "shard", "dim": int(p.dim)})
        elif getattr(p, "is_replicate", None) and p.is_replicate():
            pls.append({"type": "replicate"})
        else:
            raise NotImplementedError(f"Unsupported DTensor placement in checkpoint: {p!r}")
    ranks = getattr(mesh, "mesh", None)
    mesh_info = None
    if ranks is not None:
        mesh_info = {
            "device_type": getattr(mesh, "device_type", "cpu"),
            "ranks": [int(r) for r in list(ranks.reshape(-1)) if hasattr(ranks, "reshape")]
            if hasattr(ranks, "reshape")
            else [int(r) for r in list(ranks)],
            "shape": [int(s) for s in getattr(mesh, "shape", ())],
            "mesh_dim_names": list(getattr(mesh, "mesh_dim_names", None) or ()),
        }
    return {"placements": pls, "mesh": mesh_info, "global_shape": list(global_shape)}


def _decode_dtensor_from_hint(full_tensor, hint):
    fsdp2 = _dtensor_api()
    mesh_info = hint.get("mesh") or {}
    ranks = mesh_info.get("ranks") or [0]
    world = fsdp2.common._world_size()
    if any(r >= world for r in ranks):
        ranks = list(range(world))
    dim_names = tuple(mesh_info.get("mesh_dim_names") or ()) or None
    mesh = fsdp2.DeviceMesh(mesh_info.get("device_type", "cpu"), ranks, mesh_dim_names=dim_names)
    pls = []
    for item in hint.get("placements") or ():
        if item["type"] == "shard":
            pls.append(fsdp2.Shard(int(item["dim"])))
        else:
            pls.append(fsdp2.Replicate())
    return fsdp2.distribute_tensor(full_tensor, mesh, tuple(pls), src_data_rank=None)


def _describe_local_items(flat, paths):
    """Build per-rank item specs and local payload map."""
    t = _torch()
    sz_cls = t.Size
    specs = []
    payloads = {}
    dtensor_hints = {}
    for fqn, value in flat.items():
        if _is_dtensor_leaf(value):
            local, global_shape, offset, sizes, mesh, pls = _dtensor_local_box(value)
            props = TensorProperties.create_from_tensor(local)
            nbytes = int(local.numel()) * int(props.dtype.itemsize)
            specs.append({
                "fqn": fqn,
                "kind": "tensor",
                "is_dtensor": True,
                "path": paths[fqn],
                "global_size": global_shape,
                "chunk_offset": offset,
                "chunk_size": sizes,
                "props": props,
                "nbytes": max(1, nbytes),
            })
            payloads[(fqn, offset)] = ("tensor", local)
            dtensor_hints[fqn] = _encode_dtensor_hint(mesh, pls, global_shape)
        elif isinstance(value, jt.Var):
            shape = tuple(int(s) for s in value.shape)
            offset = tuple(0 for _ in shape)
            props = TensorProperties.create_from_tensor(value)
            nbytes = int(value.numel()) * int(props.dtype.itemsize)
            specs.append({
                "fqn": fqn,
                "kind": "tensor",
                "is_dtensor": False,
                "path": paths[fqn],
                "global_size": shape,
                "chunk_offset": offset,
                "chunk_size": shape,
                "props": props,
                "nbytes": max(1, nbytes),
            })
            payloads[(fqn, offset)] = ("tensor", value)
        else:
            specs.append({
                "fqn": fqn,
                "kind": "bytes",
                "is_dtensor": False,
                "path": paths[fqn],
                "nbytes": 1,
            })
            payloads[(fqn, None)] = ("bytes", value)
    return specs, payloads, dtensor_hints, sz_cls


def _build_global_plan(all_specs, save_to_lowest_rank=False):
    """Deduplicate replicated items across ranks with PyTorch's size-balanced rule."""
    world = len(all_specs)
    ref_keys = {item["fqn"] for item in all_specs[0]}
    for r, r_specs in enumerate(all_specs):
        r_keys = {item["fqn"] for item in r_specs}
        if r_keys != ref_keys:
            missing = sorted(ref_keys - r_keys)
            extra = sorted(r_keys - ref_keys)
            raise RuntimeError(
                f"rank {r} has a different state-dict key set (missing={missing[:5]}, extra={extra[:5]})"
            )

    item_to_ranks = {}
    item_spec_map = {}
    for r, r_specs in enumerate(all_specs):
        for sp in r_specs:
            item_key = (sp["fqn"], sp.get("chunk_offset") if sp["kind"] == "tensor" else None)
            item_to_ranks.setdefault(item_key, []).append(r)
            if item_key not in item_spec_map:
                item_spec_map[item_key] = sp

    rank_bytes = [0] * world
    assigned_by_rank = [[] for _ in range(world)]
    for item_key, candidate_ranks in item_to_ranks.items():
        sp = item_spec_map[item_key]
        if save_to_lowest_rank:
            chosen = min(candidate_ranks)
        else:
            chosen = min(candidate_ranks, key=lambda r: rank_bytes[r])
        rank_bytes[chosen] += int(sp["nbytes"])
        assigned_by_rank[chosen].append(item_key)

    return assigned_by_rank, item_spec_map


def _raise_failures(failures):
    raise CheckpointException(
        f"CheckpointException ranks:{dict.fromkeys(sorted(failures)).keys()}",
        failures,
    )


def _gather_and_check_failures(local_exc, world, rank):
    local_pair = (
        (local_exc, traceback.extract_tb(local_exc.__traceback__))
        if local_exc is not None
        else None
    )
    if world <= 1:
        if local_pair is not None:
            _raise_failures({0: local_pair})
        return
    gathered = [None] * world
    _dist().all_gather_object(gathered, local_pair)
    failures = {r: pair for r, pair in enumerate(gathered) if pair is not None}
    if failures:
        _raise_failures(failures)


def save(state_dict, *, checkpoint_id=None, storage_writer=None, planner=None,
         process_group=None, no_dist=False, use_collectives=True, **kwargs):
    _validate_options(
        kwargs, storage_writer, planner, "save", _SAVE_KWARGS,
        FileSystemWriter, DefaultSavePlanner,
    )
    checkpoint_dir = _resolve_checkpoint_dir(checkpoint_id, storage_writer, "save")
    # Match PyTorch: non-mapping state_dict fails on `.items()` with AttributeError
    root_sd = _stateful_to_state_dict(state_dict)
    world, rank = _context(no_dist or not use_collectives, process_group)
    writer = storage_writer if storage_writer is not None else FileSystemWriter(checkpoint_dir)
    if checkpoint_id is not None:
        writer.reset(checkpoint_id)
    save_to_lowest = bool(getattr(planner, "dedup_save_to_lowest_rank", False))

    local_exc = None
    specs = []
    payloads = {}
    dtensor_hints = {}
    sz_cls = _torch().Size
    try:
        flat, paths = _flatten_with_paths(root_sd)
        specs, payloads, dtensor_hints, sz_cls = _describe_local_items(flat, paths)
    except _PLAN_ERRORS as exc:
        local_exc = exc
    _gather_and_check_failures(local_exc, world, rank)

    if world > 1:
        all_specs = [None] * world
        _dist().all_gather_object(all_specs, specs)
    else:
        all_specs = [specs]

    plan_exc = None
    assigned_by_rank = [[] for _ in range(world)]
    item_spec_map = {}
    try:
        assigned_by_rank, item_spec_map = _build_global_plan(all_specs, save_to_lowest_rank=save_to_lowest)
        os.makedirs(checkpoint_dir, exist_ok=True)
    except _PLAN_ERRORS as exc:
        plan_exc = exc
    _gather_and_check_failures(plan_exc, world, rank)

    if world > 1:
        _dist().barrier()

    write_exc = None
    local_written = []
    try:
        my_items = assigned_by_rank[rank]
        if my_items or (world == 1 and rank == 0):
            rel_name = f"__{rank}_0{_SUFFIX}"
            abs_file = os.path.join(checkpoint_dir, rel_name)
            cursor = 0
            with open(abs_file, "wb") as stream:
                for item_key in my_items:
                    kind, obj = payloads[item_key]
                    blob = (
                        serialize_tensor_to_torch_zip(obj)
                        if kind == "tensor"
                        else serialize_bytes_to_torch_zip(obj)
                    )
                    stream.write(blob)
                    local_written.append((
                        item_key,
                        _StorageInfo(relative_path=rel_name, offset=cursor, length=len(blob)),
                    ))
                    cursor += len(blob)
    except _PLAN_ERRORS as exc:
        write_exc = exc
    _gather_and_check_failures(write_exc, world, rank)

    if world > 1:
        all_written = [None] * world
        _dist().all_gather_object(all_written, local_written)
    else:
        all_written = [local_written]

    # Assemble global Metadata identically across ranks
    state_dict_metadata = {}
    planner_data = {}
    storage_data = {}
    chunks_by_fqn = {}
    chunk_idx_by_fqn = {}
    for item_key, sp in item_spec_map.items():
        fqn = sp["fqn"]
        planner_data[fqn] = sp["path"]
        if sp["kind"] == "tensor":
            chunks_list = chunks_by_fqn.setdefault(fqn, [])
            c_idx = len(chunks_list)
            chunk_idx_by_fqn[item_key] = c_idx
            chunks_list.append(
                ChunkStorageMetadata(
                    offsets=sz_cls(sp["chunk_offset"]),
                    sizes=sz_cls(sp["chunk_size"]),
                )
            )
            if fqn not in state_dict_metadata:
                state_dict_metadata[fqn] = TensorStorageMetadata(
                    properties=sp["props"],
                    size=sz_cls(sp["global_size"]),
                    chunks=chunks_list,
                )
        else:
            state_dict_metadata[fqn] = BytesStorageMetadata()

    for r_written in all_written:
        for item_key, sinfo in r_written:
            fqn, chunk_off = item_key
            if chunk_off is None:
                md_idx = MetadataIndex(fqn=fqn, offset=None, index=None)
            else:
                md_idx = MetadataIndex(
                    fqn=fqn,
                    offset=sz_cls(chunk_off),
                    index=chunk_idx_by_fqn[item_key],
                )
            storage_data[md_idx] = sinfo

    modules_list = []
    if dtensor_hints:
        modules_list.append(_DTENSOR_HINT_PREFIX + json.dumps(dtensor_hints, sort_keys=True))
    smeta = StorageMeta(
        checkpoint_id=Path(checkpoint_dir),
        save_id=writer.save_id,
        load_id=None,
        modules=modules_list,
    )
    global_meta = Metadata(
        state_dict_metadata=state_dict_metadata,
        planner_data=planner_data,
        storage_data=storage_data,
        storage_meta=smeta,
        version="1.0.0",
    )

    meta_exc = None
    if rank == 0:
        try:
            dump_torch_metadata(global_meta, os.path.join(checkpoint_dir, _METADATA_NAME))
        except _PLAN_ERRORS as exc:
            meta_exc = exc
    _gather_and_check_failures(meta_exc, world, rank)
    if world > 1:
        _dist().barrier()
    return global_meta


def _extract_dtensor_hints(metadata: Metadata) -> dict:
    smeta = getattr(metadata, "storage_meta", None)
    for entry in getattr(smeta, "modules", None) or ():
        if isinstance(entry, str) and entry.startswith(_DTENSOR_HINT_PREFIX):
            return json.loads(entry[len(_DTENSOR_HINT_PREFIX):])
    return {}


def _lookup_chunk_storage(storage_data: dict, fqn: str, chunk_offsets, chunk_idx: int):
    exact = MetadataIndex(fqn=fqn, offset=tuple(int(x) for x in chunk_offsets), index=chunk_idx)
    info = storage_data.get(exact)
    if info is not None:
        return info
    target_off = tuple(int(x) for x in chunk_offsets)
    for md_idx, sinfo in storage_data.items():
        if md_idx.fqn == fqn and md_idx.offset is not None and tuple(int(x) for x in md_idx.offset) == target_off:
            return sinfo
    raise KeyError(f"Missing storage entry for chunk {fqn} at offset {target_off}")


def _read_slice_object(checkpoint_dir: str, sinfo: _StorageInfo, *, is_tensor: bool, file_cache: dict):
    raw_file = file_cache.get(sinfo.relative_path)
    if raw_file is None:
        full_path = os.path.join(checkpoint_dir, sinfo.relative_path)
        with open(full_path, "rb") as handle:
            raw_file = handle.read()
        file_cache[sinfo.relative_path] = raw_file
    blob = raw_file[sinfo.offset : sinfo.offset + sinfo.length]
    stream = io.BytesIO(blob)
    if is_tensor:
        return _torch().load(stream, map_location="cpu", weights_only=True)
    return _torch().load(stream, weights_only=False)


def _assemble_tensor_box(checkpoint_dir: str, fqn: str, ts_meta: TensorStorageMetadata,
                         storage_data: dict, dest_offset, dest_sizes, file_cache: dict):
    t = _torch()
    global_size = tuple(int(s) for s in ts_meta.size)
    dest_offset = tuple(int(o) for o in dest_offset)
    dest_sizes = tuple(int(s) for s in dest_sizes)
    ndim = len(global_size)

    # Fast path: single exact chunk match
    if len(ts_meta.chunks) == 1:
        ch0 = ts_meta.chunks[0]
        c_off = tuple(int(o) for o in ch0.offsets)
        c_sz = tuple(int(s) for s in ch0.sizes)
        sinfo = _lookup_chunk_storage(storage_data, fqn, c_off, 0)
        chunk_tensor = _read_slice_object(checkpoint_dir, sinfo, is_tensor=True, file_cache=file_cache)
        if c_off == dest_offset and c_sz == dest_sizes:
            return chunk_tensor
        sl = tuple(slice(dest_offset[d] - c_off[d], dest_offset[d] - c_off[d] + dest_sizes[d]) for d in range(ndim))
        return chunk_tensor[sl].clone()

    out = t.empty(dest_sizes, dtype=ts_meta.properties.dtype, device="cpu")
    covered = 0
    for c_idx, ch in enumerate(ts_meta.chunks):
        c_off = tuple(int(o) for o in ch.offsets)
        c_sz = tuple(int(s) for s in ch.sizes)
        lo = [max(dest_offset[d], c_off[d]) for d in range(ndim)]
        hi = [min(dest_offset[d] + dest_sizes[d], c_off[d] + c_sz[d]) for d in range(ndim)]
        if any(lo[d] >= hi[d] for d in range(ndim)):
            continue
        sinfo = _lookup_chunk_storage(storage_data, fqn, c_off, c_idx)
        chunk_tensor = _read_slice_object(checkpoint_dir, sinfo, is_tensor=True, file_cache=file_cache)
        src_sl = tuple(slice(lo[d] - c_off[d], hi[d] - c_off[d]) for d in range(ndim))
        dst_sl = tuple(slice(lo[d] - dest_offset[d], hi[d] - dest_offset[d]) for d in range(ndim))
        out[dst_sl] = chunk_tensor[src_sl]
        vol = 1
        for d in range(ndim):
            vol *= (hi[d] - lo[d])
        covered += vol
    expected_vol = 1
    for s in dest_sizes:
        expected_vol *= s
    if covered != expected_vol:
        raise RuntimeError(f"Incomplete chunk coverage when loading {fqn}: {covered} != {expected_vol}")
    return out


def _copy_into_var(target, loaded):
    if tuple(int(s) for s in target.shape) != tuple(int(s) for s in loaded.shape):
        raise RuntimeError(
            f"Size mismatch between saved tensor {tuple(int(s) for s in loaded.shape)} "
            f"and placeholder {tuple(int(s) for s in target.shape)}"
        )
    if str(getattr(target, "device", "cpu")) != str(getattr(loaded, "device", "cpu")) and hasattr(loaded, "to"):
        loaded = loaded.to(device=target.device)
    if hasattr(target, "dtype") and hasattr(loaded, "to") and target.dtype != loaded.dtype:
        loaded = loaded.to(dtype=target.dtype)
    with jt.no_grad():
        target.update(loaded)
    return target


def _load_leaf_value(fqn: str, placeholder, metadata: Metadata, dtensor_hints: dict,
                     checkpoint_dir: str, file_cache: dict, allow_partial: bool):
    sd_meta = metadata.state_dict_metadata
    if fqn not in sd_meta:
        if allow_partial:
            return placeholder
        raise KeyError(f"Missing key in checkpoint state_dict: {fqn}.")
    item_meta = sd_meta[fqn]
    storage_data = metadata.storage_data or {}

    if isinstance(item_meta, BytesStorageMetadata):
        md_idx = MetadataIndex(fqn=fqn, offset=None, index=None)
        sinfo = storage_data.get(md_idx)
        if sinfo is None:
            sinfo = next((v for k, v in storage_data.items() if k.fqn == fqn), None)
        if sinfo is None:
            raise KeyError(f"Missing bytes storage entry for {fqn}")
        return _read_slice_object(checkpoint_dir, sinfo, is_tensor=False, file_cache=file_cache)

    global_size = tuple(int(s) for s in item_meta.size)
    if _is_dtensor_leaf(placeholder):
        local, target_global, dest_off, dest_sz, _, _ = _dtensor_local_box(placeholder)
        if target_global != global_size:
            raise RuntimeError(
                f"Size mismatch for {fqn}: saved global size {global_size} vs target {target_global}"
            )
        piece = _assemble_tensor_box(
            checkpoint_dir, fqn, item_meta, storage_data, dest_off, dest_sz, file_cache
        )
        _copy_into_var(local, piece)
        return placeholder

    if isinstance(placeholder, jt.Var):
        target_shape = tuple(int(s) for s in placeholder.shape)
        if target_shape != global_size:
            raise RuntimeError(
                f"Size mismatch for {fqn}: saved size {global_size} vs target {target_shape}"
            )
        full = _assemble_tensor_box(
            checkpoint_dir, fqn, item_meta, storage_data,
            tuple(0 for _ in global_size), global_size, file_cache,
        )
        return _copy_into_var(placeholder, full)

    if placeholder is None:
        full = _assemble_tensor_box(
            checkpoint_dir, fqn, item_meta, storage_data,
            tuple(0 for _ in global_size), global_size, file_cache,
        )
        if fqn in dtensor_hints:
            return _decode_dtensor_from_hint(full, dtensor_hints[fqn])
        return full

    raise TypeError(f"Cannot load tensor checkpoint entry {fqn!r} into {type(placeholder).__name__}")


def _populate_tree(tree, prefix: str, metadata: Metadata, dtensor_hints: dict,
                   checkpoint_dir: str, file_cache: dict, allow_partial: bool):
    if _is_stateful(tree):
        nested = tree.state_dict()
        restored = _populate_tree(
            nested, prefix, metadata, dtensor_hints, checkpoint_dir, file_cache, allow_partial
        )
        tree.load_state_dict(restored)
        return tree
    if isinstance(tree, Mapping):
        updated = {}
        for key, item in tree.items():
            child_fqn = f"{prefix}.{key}" if prefix else str(key)
            updated[key] = _populate_tree(
                item, child_fqn, metadata, dtensor_hints, checkpoint_dir, file_cache, allow_partial
            )
        if isinstance(tree, dict):
            tree.clear()
            tree.update(updated)
            return tree
        return updated
    return _load_leaf_value(
        prefix, tree, metadata, dtensor_hints, checkpoint_dir, file_cache, allow_partial
    )


def load(state_dict, *, checkpoint_id=None, storage_reader=None, planner=None,
         process_group=None, no_dist=False, **kwargs):
    _validate_options(
        kwargs, storage_reader, planner, "load", _LOAD_KWARGS,
        FileSystemReader, DefaultLoadPlanner,
    )
    checkpoint_dir = _resolve_checkpoint_dir(checkpoint_id, storage_reader, "load")
    if not isinstance(state_dict, Mapping):
        raise AttributeError(f"'{type(state_dict).__name__}' object has no attribute 'items'")
    world, rank = _context(no_dist, process_group)
    reader = storage_reader if storage_reader is not None else FileSystemReader(checkpoint_dir)
    if checkpoint_id is not None:
        reader.reset(checkpoint_id)
    allow_partial = bool(getattr(planner, "allow_partial_load", False))

    load_exc = None
    try:
        metadata = reader.read_metadata()
        if not isinstance(metadata, Metadata):
            raise RuntimeError(f"Unsupported checkpoint metadata object: {type(metadata).__name__}")
        dtensor_hints = _extract_dtensor_hints(metadata)
        file_cache = {}
        _populate_tree(
            state_dict, "", metadata, dtensor_hints, checkpoint_dir, file_cache, allow_partial
        )
    except _PLAN_ERRORS as exc:
        load_exc = exc
    _gather_and_check_failures(load_exc, world, rank)
    return None


save_state_dict = save
load_state_dict = load


_EXPORTS = (
    "Stateful", "save", "load", "save_state_dict", "load_state_dict",
)
